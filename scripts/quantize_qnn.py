#!/usr/bin/env python3
"""
QNN Hexagon HTP v73 (Snapdragon 8s Gen 3 / Poco F6) ONNX Dissect & Static QDQ Quantizer.

Pipeline per model:
  1. Download FP32 ONNX model from HuggingFace.
  2. Topologically sort graph nodes (fixes unsorted Cast nodes like graph_input_cast_0).
  3. Freeze all dynamic input dimensions to static shapes (required by QNN HTP).
  4. Simplify graph (onnxsim) + ONNX shape inference.
  5. Run ORT quant_pre_process + official QNN qnn_preprocess_model (HTP graph surgery).
  6. Calibrate with realistic manga/comic synthetic data (or custom images in calib_data/)
     matching the exact normalization range of each model.
  7. Static QDQ Quantization via get_qnn_qdq_config (W8A16: QUInt16 act + QUInt8 weight, or W8A8).
  8. Verify quantized model: static input check, NaN check, and cosine similarity vs FP32.
"""

from __future__ import annotations

import argparse
import traceback
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import (
    get_qnn_qdq_config,
    qnn_preprocess_model,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageDraw

MODELS: Dict[str, dict] = {
    "detector_yolo26s": {
        "repo_id": "Kiuyha/Manga-Bubble-YOLO",
        "filename": "onnx/yolo26s.onnx",
        "static_shape": [1, 3, 640, 640],
        "norm": "0_1",  # RGB / 255.0
        "out_stem": "yolo26s_npu",
        "kind": "detector",
    },
    "ocr_jp_ppocrv6": {
        "repo_id": "Kellenok/PP-OCRv6_manga",
        "filename": "rec/manga_rec.onnx",
        "static_shape": [1, 3, 48, 320],
        "norm": "neg1_1",  # (RGB / 255.0 - 0.5) / 0.5
        "out_stem": "ppocrv6_jp_manga_npu",
        "kind": "ocr",
    },
    "ocr_en_ppocrv6": {
        "repo_id": "PaddlePaddle/PP-OCRv6_small_rec_onnx",
        "filename": "inference.onnx",
        "static_shape": [1, 3, 48, 320],
        "norm": "neg1_1",  # (RGB / 255.0 - 0.5) / 0.5
        "out_stem": "ppocrv6_en_npu",
        "kind": "ocr",
    },
}


def topo_sort_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """Topologically sort nodes in model.graph.node (Kahn's algorithm)."""
    nodes = list(model.graph.node)
    if not nodes:
        return model

    producer: Dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = idx

    in_deg = [0] * len(nodes)
    adj: List[List[int]] = [[] for _ in range(len(nodes))]
    for idx, node in enumerate(nodes):
        seen_parents = set()
        for inp in node.input:
            if inp in producer:
                p = producer[inp]
                if p != idx and p not in seen_parents:
                    seen_parents.add(p)
                    adj[p].append(idx)
                    in_deg[idx] += 1

    q = deque(i for i, d in enumerate(in_deg) if d == 0)
    ordered_indices: List[int] = []
    while q:
        u = q.popleft()
        ordered_indices.append(u)
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    if len(ordered_indices) == len(nodes):
        sorted_nodes = [nodes[i] for i in ordered_indices]
        del model.graph.node[:]
        model.graph.node.extend(sorted_nodes)
        print(f"  [topo_sort] Sorted {len(sorted_nodes)} nodes cleanly")
    else:
        print(f"  [topo_sort] Warning: sorted {len(ordered_indices)}/{len(nodes)} nodes, keeping original order")
    return model


def make_synthetic_manga_page(h: int, w: int, seed: int) -> np.ndarray:
    """Generate a high-contrast manga-like RGB image (panels, bubbles, ink strokes)."""
    rng = np.random.default_rng(seed)
    bg_val = int(rng.choice([245, 250, 255, 230, 30]))
    img = Image.new("RGB", (w, h), (bg_val, bg_val, bg_val))
    draw = ImageDraw.Draw(img)

    for _ in range(rng.integers(2, 6)):
        x1 = int(rng.integers(0, max(1, w // 2)))
        y1 = int(rng.integers(0, max(1, h // 2)))
        x2 = int(rng.integers(x1 + 20, w))
        y2 = int(rng.integers(y1 + 20, h))
        shade = int(rng.integers(180, 255))
        draw.rectangle([x1, y1, x2, y2], fill=(shade, shade, shade), outline=(10, 10, 10), width=3)

    for _ in range(rng.integers(3, 10)):
        bx1 = int(rng.integers(10, max(11, w - 80)))
        by1 = int(rng.integers(10, max(11, h - 80)))
        bx2 = min(w - 2, bx1 + int(rng.integers(50, max(51, w // 3))))
        by2 = min(h - 2, by1 + int(rng.integers(50, max(51, h // 3))))
        draw.ellipse([bx1, by1, bx2, by2], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        for _ in range(rng.integers(4, 15)):
            lx1 = int(rng.integers(bx1 + 6, max(bx1 + 7, bx2 - 6)))
            ly1 = int(rng.integers(by1 + 6, max(by1 + 7, by2 - 6)))
            lx2 = min(bx2 - 4, lx1 + int(rng.integers(4, 24)))
            ly2 = min(by2 - 4, ly1 + int(rng.integers(4, 24)))
            draw.line([lx1, ly1, lx2, ly2], fill=(0, 0, 0), width=int(rng.integers(1, 4)))

    return np.asarray(img, dtype=np.uint8)


def make_synthetic_ocr_line(h: int, w: int, seed: int) -> np.ndarray:
    """Generate a high-contrast text-line crop (48x320) mimicking manga/comic dialogue."""
    rng = np.random.default_rng(seed)
    dark_bg = bool(rng.random() < 0.2)
    bg = int(rng.integers(10, 40)) if dark_bg else int(rng.integers(225, 255))
    fg = int(rng.integers(220, 255)) if dark_bg else int(rng.integers(0, 35))
    img = Image.new("RGB", (w, h), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    text_w = int(rng.integers(w // 4, w - 10))
    x = 6
    while x < text_w:
        cw = int(rng.integers(8, 22))
        ch = int(rng.integers(18, h - 8))
        y0 = (h - ch) // 2 + int(rng.integers(-3, 4))
        for _ in range(rng.integers(2, 6)):
            sx1 = x + int(rng.integers(0, max(1, cw)))
            sy1 = max(2, y0 + int(rng.integers(0, max(1, ch))))
            sx2 = min(w - 2, x + int(rng.integers(0, max(1, cw))))
            sy2 = min(h - 2, y0 + int(rng.integers(0, max(1, ch))))
            draw.line([sx1, sy1, sx2, sy2], fill=(fg, fg, fg), width=int(rng.integers(1, 4)))
        x += cw + int(rng.integers(2, 7))

    return np.asarray(img, dtype=np.uint8)


def preprocess_rgb(rgb: np.ndarray, h: int, w: int, norm: str) -> np.ndarray:
    if rgb.shape[0] != h or rgb.shape[1] != w:
        rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    arr = rgb.astype(np.float32) / 255.0
    if norm == "neg1_1":
        arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


class MangaCalibrationReader(CalibrationDataReader):
    def __init__(
        self,
        input_name: str,
        static_shape: List[int],
        norm: str,
        kind: str,
        calib_dir: Path | None,
        num_samples: int = 32,
    ):
        self.input_name = input_name
        _, _, h, w = static_shape
        self.samples: List[Dict[str, np.ndarray]] = []

        if calib_dir and calib_dir.exists():
            exts = {".png", ".jpg", ".jpeg", ".webp"}
            files = sorted(p for p in calib_dir.iterdir() if p.suffix.lower() in exts)
            for p in files[:num_samples]:
                rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                self.samples.append({input_name: preprocess_rgb(rgb, h, w, norm)})

        idx = 0
        while len(self.samples) < num_samples:
            if kind == "detector":
                rgb = make_synthetic_manga_page(h, w, seed=1000 + idx)
            else:
                rgb = make_synthetic_ocr_line(h, w, seed=2000 + idx)
            self.samples.append({input_name: preprocess_rgb(rgb, h, w, norm)})
            idx += 1

        self._iter = None

    def get_next(self):
        if self._iter is None:
            self._iter = iter(self.samples)
        return next(self._iter, None)

    def rewind(self):
        self._iter = None


def freeze_static_shape(src_path: Path, dst_path: Path, static_shape: List[int]) -> Tuple[str, List[int]]:
    model = onnx.load(str(src_path))
    model = topo_sort_graph(model)

    inp = model.graph.input[0]
    input_name = inp.name
    dims = inp.type.tensor_type.shape.dim
    if len(dims) != len(static_shape):
        raise ValueError(f"Expected rank {len(static_shape)}, got {len(dims)} for {input_name}")
    for d, val in zip(dims, static_shape):
        d.ClearField("dim_param")
        d.dim_value = int(val)

    while len(model.graph.value_info) > 0:
        model.graph.value_info.pop()
    for out in model.graph.output:
        for d in out.type.tensor_type.shape.dim:
            if d.HasField("dim_param"):
                d.ClearField("dim_param")

    try:
        import onnxsim

        model_simp, ok = onnxsim.simplify(
            model,
            overwrite_input_shapes={input_name: static_shape},
        )
        if ok:
            print(f"  [onnxsim] Simplified successfully with static shape {static_shape}")
            model = model_simp
        else:
            print("  [onnxsim] Simplify check returned False, falling back to onnx.shape_inference")
            model = onnx.shape_inference.infer_shapes(model)
    except Exception as e:
        print(f"  [onnxsim] Warning ({e}), falling back to onnx.shape_inference")
        model = onnx.shape_inference.infer_shapes(model)

    model = topo_sort_graph(model)
    onnx.save(model, str(dst_path))
    return input_name, static_shape


def verify_quantized(
    fp32_path: Path,
    qdq_path: Path,
    input_name: str,
    static_shape: List[int],
    norm: str,
    kind: str,
) -> dict:
    q_model = onnx.load(str(qdq_path))
    in_dims = [
        d.dim_value if d.HasField("dim_value") else d.dim_param
        for d in q_model.graph.input[0].type.tensor_type.shape.dim
    ]
    has_dynamic = any(isinstance(x, str) or int(x) <= 0 for x in in_dims)

    op_counts: Dict[str, int] = {}
    for node in q_model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
    q_nodes = op_counts.get("QuantizeLinear", 0)
    dq_nodes = op_counts.get("DequantizeLinear", 0)

    _, _, h, w = static_shape
    rgb = make_synthetic_manga_page(h, w, 9999) if kind == "detector" else make_synthetic_ocr_line(h, w, 9999)
    sample = {input_name: preprocess_rgb(rgb, h, w, norm)}

    s_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    s_qdq = ort.InferenceSession(str(qdq_path), providers=["CPUExecutionProvider"])

    out_fp32 = s_fp32.run(None, sample)[0].astype(np.float32).reshape(-1)
    out_qdq = s_qdq.run(None, sample)[0].astype(np.float32).reshape(-1)

    has_nan = bool(np.isnan(out_qdq).any() or np.isinf(out_qdq).any())
    denom = float(np.linalg.norm(out_fp32) * np.linalg.norm(out_qdq))
    cos_sim = float(np.dot(out_fp32, out_qdq) / denom) if denom > 1e-12 else 1.0

    size_fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    size_qdq_mb = qdq_path.stat().st_size / (1024 * 1024)

    return {
        "input_dims": in_dims,
        "has_dynamic_input": has_dynamic,
        "total_nodes": len(q_model.graph.node),
        "quantize_linear": q_nodes,
        "dequantize_linear": dq_nodes,
        "has_nan_or_inf": has_nan,
        "cosine_similarity": round(cos_sim, 5),
        "size_fp32_mb": round(size_fp32_mb, 2),
        "size_qdq_mb": round(size_qdq_mb, 2),
    }


def process_model(key: str, precision: str, work_dir: Path, out_dir: Path, calib_root: Path, num_samples: int) -> dict:
    spec = MODELS[key]
    print(f"\n==================== {key} ({precision.upper()}) ====================")

    dl_path = Path(
        hf_hub_download(
            repo_id=spec["repo_id"],
            filename=spec["filename"],
            local_dir=str(work_dir / "downloads" / key),
        )
    )
    print(f"[1/5] Downloaded: {dl_path} ({dl_path.stat().st_size / (1024 * 1024):.2f} MB)")

    static_path = work_dir / f"{key}_static.onnx"
    input_name, static_shape = freeze_static_shape(dl_path, static_path, spec["static_shape"])
    print(f"[2/5] Static frozen: input='{input_name}' shape={static_shape}")

    preproc_path = work_dir / f"{key}_preproc.onnx"
    try:
        quant_pre_process(str(static_path), str(preproc_path), skip_symbolic_shape=False)
    except Exception as e:
        print(f"  [quant_pre_process] Symbolic shape failed ({e}), retrying with skip_symbolic_shape=True")
        quant_pre_process(str(static_path), str(preproc_path), skip_symbolic_shape=True)

    qnn_preproc_path = work_dir / f"{key}_qnn_preproc.onnx"
    _m_clean = onnx.load(str(preproc_path))
    del _m_clean.metadata_props[:]
    onnx.save(_m_clean, str(preproc_path))
    try:
        model_changed = qnn_preprocess_model(str(preproc_path), str(qnn_preproc_path))
    except TypeError as e:
        print(f"  [qnn_preprocess_model] ORT metadata bug ({e}), using preproc_path directly")
        model_changed = False
    model_to_quantize = qnn_preproc_path if model_changed else preproc_path
    print(f"[3/5] QNN HTP preprocess: changed={model_changed} -> {model_to_quantize.name}")

    calib_dir = calib_root / spec["kind"]
    reader = MangaCalibrationReader(
        input_name=input_name,
        static_shape=static_shape,
        norm=spec["norm"],
        kind=spec["kind"],
        calib_dir=calib_dir,
        num_samples=num_samples,
    )

    if precision == "w8a16":
        act_type = QuantType.QUInt16
        wt_type = QuantType.QUInt8
    elif precision == "w8a8":
        act_type = QuantType.QUInt8
        wt_type = QuantType.QUInt8
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{spec['out_stem']}_{precision}_qdq.onnx"
    qnn_config = get_qnn_qdq_config(
        str(model_to_quantize),
        reader,
        activation_type=act_type,
        weight_type=wt_type,
    )
    quantize(str(model_to_quantize), str(out_path), qnn_config)
    print(f"[4/5] Quantized QDQ saved: {out_path}")

    stats = verify_quantized(static_path, out_path, input_name, static_shape, spec["norm"], spec["kind"])
    print(f"[5/5] Verification: {stats}")
    if stats["has_dynamic_input"] or stats["has_nan_or_inf"]:
        raise RuntimeError(f"Verification failed for {key}: {stats}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize ONNX models for Qualcomm Hexagon HTP v73 NPU")
    parser.add_argument(
        "--target",
        default="all",
        choices=["all", *MODELS.keys()],
        help="Which model to quantize",
    )
    parser.add_argument(
        "--precision",
        default="w8a16",
        choices=["w8a16", "w8a8"],
        help="QNN static QDQ precision (w8a16 recommended for accuracy)",
    )
    parser.add_argument("--samples", type=int, default=32, help="Number of calibration samples")
    parser.add_argument("--out-dir", default="output", help="Output directory for quantized ONNX files")
    args = parser.parse_args()

    work_dir = Path("work")
    out_dir = Path(args.out_dir)
    calib_root = Path("calib_data")
    work_dir.mkdir(parents=True, exist_ok=True)

    targets = list(MODELS.keys()) if args.target == "all" else [args.target]
    succeeded = []
    failed = []
    for key in targets:
        try:
            stats = process_model(key, args.precision, work_dir, out_dir, calib_root, args.samples)
            succeeded.append((key, stats))
        except Exception as e:
            print(f"[ERROR] {key} failed: {e}")
            traceback.print_exc()
            failed.append((key, str(e)))

    print("\n==================== SUMMARY ====================")
    for key, stats in succeeded:
        print(f"  OK   {key}: {stats}")
    for key, err in failed:
        print(f"  FAIL {key}: {err}")

    if not succeeded:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
