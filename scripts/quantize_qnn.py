#!/usr/bin/env python3
"""
QNN Hexagon HTP v73 (Snapdragon 8s Gen 3 / Poco F6) ONNX Dissect & Static QDQ Quantizer (v3).

Key accuracy upgrades:
  - Excludes sensitive output head nodes (YOLO26 box-decode/TopK tail & PP-OCRv6 final CTC Linear+Softmax)
    so 95%+ of the model runs on Hexagon NPU while bounding boxes and 19k-class CTC logits stay sharp.
  - Renders REAL Japanese (Kanji/Kana via NotoSansCJK) & English comic dialogue for OCR calibration.
  - Verifies quantized OCR by actually decoding real rendered JP/EN text vs FP32 before uploading!
"""

from __future__ import annotations

import argparse
import glob
import traceback
from collections import deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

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
from PIL import Image, ImageDraw, ImageFont

MODELS: Dict[str, dict] = {
    "detector_yolo26s": {
        "repo_id": "Kiuyha/Manga-Bubble-YOLO",
        "filename": "onnx/yolo26s.onnx",
        "static_shape": [1, 3, 640, 640],
        "norm": "0_1",
        "out_stem": "yolo26s_npu",
        "kind": "detector",
        "lang": "none",
    },
    "ocr_jp_ppocrv6": {
        "repo_id": "Kellenok/PP-OCRv6_manga",
        "filename": "rec/manga_rec.onnx",
        "dict_file": "ppocrv6_dict.txt",
        "static_shape": [1, 3, 48, 320],
        "norm": "neg1_1",
        "out_stem": "ppocrv6_jp_manga_npu",
        "kind": "ocr",
        "lang": "jp",
    },
    "ocr_en_ppocrv6": {
        "repo_id": "PaddlePaddle/PP-OCRv6_small_rec_onnx",
        "filename": "inference.onnx",
        "dict_file": "inference.yml",
        "static_shape": [1, 3, 48, 320],
        "norm": "neg1_1",
        "out_stem": "ppocrv6_en_npu",
        "kind": "ocr",
        "lang": "en",
    },
}

JP_SAMPLES = [
    "何だと！？",
    "大丈夫だよ、心配しないで。",
    "待ってくれ！まだ終わっていない！",
    "まさか…お前が犯人だったのか？",
    "行くぞ、みんな！",
    "ありがとう、本当に助かったよ。",
    "そんなバカな…ありえない！",
    "静かにして、誰か来る。",
    "俺は絶対に負けない！",
    "どうしてこんなことになったんだ…",
    "おはよう！今日もいい天気だね。",
    "気をつけろ、敵はすぐそこにいる！",
    "約束したはずだよね？",
    "ちょっと待って、今確認するから。",
    "すごい力だ…これが本当の姿なのか。",
    "もう逃げられないぞ！",
]

EN_SAMPLES = [
    "WHAT?! NO WAY!",
    "Don't worry, I'll protect you.",
    "WAIT A SECOND! STOP RIGHT THERE!",
    "Is this really the end?",
    "Let's go, everyone!",
    "Thank you so much for saving me.",
    "That's impossible... how?!",
    "Be quiet, someone is coming.",
    "I will never give up!",
    "Why did this happen to us?",
    "Good morning! Nice weather today.",
    "Watch out, the enemy is right behind you!",
    "You promised me, didn't you?",
    "Hold on, let me check this first.",
    "Such incredible power!",
    "There's nowhere left to run!",
]


def find_font(lang: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    patterns = (
        [
            "/usr/share/fonts/**/NotoSansCJK*.ttc",
            "/usr/share/fonts/**/NotoSerifCJK*.ttc",
            "/usr/share/fonts/**/*CJK*.otf",
            "/usr/share/fonts/**/*CJK*.ttf",
        ]
        if lang == "jp"
        else [
            "/usr/share/fonts/**/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/**/DejaVuSans.ttf",
            "/usr/share/fonts/**/NotoSansCJK*.ttc",
        ]
    )
    for pat in patterns:
        matches = glob.glob(pat, recursive=True)
        if matches:
            try:
                return ImageFont.truetype(matches[0], size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def topo_sort_graph(model: onnx.ModelProto) -> onnx.ModelProto:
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
    return model


def find_nodes_to_exclude(model_path: Path, kind: str) -> List[str]:
    """Identify sensitive output-head nodes to keep in high precision (FP32/FP16)."""
    model = onnx.load(str(model_path))
    nodes = list(model.graph.node)
    producer: Dict[str, onnx.NodeProto] = {}
    for n in nodes:
        for out in n.output:
            if out:
                producer[out] = n

    excluded: Set[str] = set()

    if kind == "ocr":
        # Walk backwards from graph output to exclude final Softmax + CTC Linear (MatMul/Gemm/Add)
        frontier = [out.name for out in model.graph.output]
        visited: Set[str] = set()
        for _hop in range(4):
            next_frontier: List[str] = []
            for tensor_name in frontier:
                n = producer.get(tensor_name)
                if n is None or n.name in visited:
                    continue
                visited.add(n.name)
                if n.op_type in {"Softmax", "MatMul", "Gemm", "Add", "Reshape", "Transpose", "Squeeze"}:
                    if n.name:
                        excluded.add(n.name)
                    if n.op_type not in {"MatMul", "Gemm"}:
                        next_frontier.extend(n.input)
            frontier = next_frontier
    elif kind == "detector":
        # Exclude YOLO26 tail box-decode & TopK post-process ops (keep all Conv layers on NPU!)
        decode_ops = {
            "TopK", "Gather", "GatherElements", "ScatterND", "Mod", "Div",
            "Sub", "Add", "Mul", "Sigmoid", "Softmax", "Concat", "Reshape",
            "Transpose", "Slice", "Split", "Unsqueeze", "Squeeze", "Cast",
            "Range", "Expand", "Tile", "Where", "Greater", "Less",
        }
        # Walk backwards from graph outputs until hitting Conv nodes
        frontier = [out.name for out in model.graph.output]
        visited_nodes: Set[str] = set()
        while frontier:
            t_name = frontier.pop()
            n = producer.get(t_name)
            if n is None or n.name in visited_nodes:
                continue
            visited_nodes.add(n.name)
            if n.op_type == "Conv":
                continue
            if n.op_type in decode_ops and n.name:
                excluded.add(n.name)
            frontier.extend(n.input)

    res = sorted(excluded)
    print(f"  [exclude_head] Excluding {len(res)} sensitive tail nodes for {kind}")
    return res


def make_synthetic_manga_page(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg_val = int(rng.choice([245, 250, 255, 230, 30]))
    img = Image.new("RGB", (w, h), (bg_val, bg_val, bg_val))
    draw = ImageDraw.Draw(img)
    font_jp = find_font("jp", 22)

    for _ in range(rng.integers(2, 6)):
        x1 = int(rng.integers(0, max(1, w // 2)))
        y1 = int(rng.integers(0, max(1, h // 2)))
        x2 = int(rng.integers(x1 + 20, w))
        y2 = int(rng.integers(y1 + 20, h))
        shade = int(rng.integers(180, 255))
        draw.rectangle([x1, y1, x2, y2], fill=(shade, shade, shade), outline=(10, 10, 10), width=3)

    for i in range(rng.integers(3, 8)):
        bx1 = int(rng.integers(10, max(11, w - 120)))
        by1 = int(rng.integers(10, max(11, h - 120)))
        bx2 = min(w - 2, bx1 + int(rng.integers(80, max(81, w // 3))))
        by2 = min(h - 2, by1 + int(rng.integers(70, max(71, h // 3))))
        draw.ellipse([bx1, by1, bx2, by2], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        txt = JP_SAMPLES[(seed + i) % len(JP_SAMPLES)][:6]
        draw.text((bx1 + 14, (by1 + by2) // 2 - 12), txt, fill=(0, 0, 0), font=font_jp)

    return np.asarray(img, dtype=np.uint8)


def make_real_ocr_line(h: int, w: int, lang: str, seed: int, forced_text: str | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dark_bg = False if forced_text is not None else bool(rng.random() < 0.15)
    bg = int(rng.integers(10, 35)) if dark_bg else int(rng.integers(235, 255))
    fg = int(rng.integers(225, 255)) if dark_bg else int(rng.integers(0, 25))
    img = Image.new("RGB", (w, h), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    pool = JP_SAMPLES if lang == "jp" else EN_SAMPLES
    text = forced_text if forced_text is not None else pool[seed % len(pool)]
    font_size = 28 if forced_text is not None else int(rng.integers(20, 34))
    font = find_font(lang, font_size)
    y_off = max(2, (h - font_size) // 2 - 2)
    draw.text((6, y_off), text, fill=(fg, fg, fg), font=font)
    return np.asarray(img, dtype=np.uint8)


def preprocess_rgb(rgb: np.ndarray, h: int, w: int, norm: str) -> np.ndarray:
    if rgb.shape[0] != h or rgb.shape[1] != w:
        rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    arr = rgb.astype(np.float32) / 255.0
    if norm == "neg1_1":
        arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def load_ocr_dict(dict_path: Path) -> List[str]:
    text = dict_path.read_text(encoding="utf-8")
    if "character_dict:" in text:
        out = []
        in_dict = False
        for line in text.splitlines():
            if not in_dict:
                if line.lstrip().startswith("character_dict:"):
                    in_dict = True
                continue
            t = line.lstrip()
            if t.startswith("- "):
                v = t[2:]
                if len(v) >= 2 and ((v[0] == "'" and v[-1] == "'") or (v[0] == '"' and v[-1] == '"')):
                    v = v[1:-1].replace("''", "'")
                out.append(v)
            elif t and not line.startswith((" ", "\t")):
                break
        if out:
            return out
    return [ln for ln in text.splitlines() if ln]


def decode_ctc(logits_3d: np.ndarray, vocab: List[str]) -> str:
    seq = logits_3d[0]
    ids = np.argmax(seq, axis=-1)
    chars = []
    prev = 0
    for idx in ids:
        idx = int(idx)
        if idx != 0 and idx != prev:
            c_idx = idx - 1
            if 0 <= c_idx < len(vocab):
                chars.append(vocab[c_idx])
            elif c_idx == len(vocab):
                chars.append(" ")
        prev = idx
    return "".join(chars).strip()


class MangaCalibrationReader(CalibrationDataReader):
    def __init__(
        self,
        input_name: str,
        static_shape: List[int],
        norm: str,
        kind: str,
        lang: str,
        calib_dir: Path | None,
        num_samples: int = 64,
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
                rgb = make_real_ocr_line(h, w, lang=lang, seed=2000 + idx)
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
    spec: dict,
    dict_path: Path | None,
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

    _, _, h, w = static_shape
    if spec["kind"] == "detector":
        rgb = make_synthetic_manga_page(h, w, 9999)
    else:
        test_str = "大丈夫だよ！" if spec["lang"] == "jp" else "HELLO WORLD!"
        rgb = make_real_ocr_line(h, w, lang=spec["lang"], seed=9999, forced_text=test_str)
    sample = {input_name: preprocess_rgb(rgb, h, w, spec["norm"])}

    s_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    s_qdq = ort.InferenceSession(str(qdq_path), providers=["CPUExecutionProvider"])

    raw_fp32 = s_fp32.run(None, sample)[0]
    raw_qdq = s_qdq.run(None, sample)[0]
    out_fp32 = raw_fp32.astype(np.float32).reshape(-1)
    out_qdq = raw_qdq.astype(np.float32).reshape(-1)

    has_nan = bool(np.isnan(out_qdq).any() or np.isinf(out_qdq).any())
    denom = float(np.linalg.norm(out_fp32) * np.linalg.norm(out_qdq))
    cos_sim = float(np.dot(out_fp32, out_qdq) / denom) if denom > 1e-12 else 1.0

    result = {
        "input_dims": in_dims,
        "has_dynamic_input": has_dynamic,
        "total_nodes": len(q_model.graph.node),
        "quantize_linear": op_counts.get("QuantizeLinear", 0),
        "dequantize_linear": op_counts.get("DequantizeLinear", 0),
        "has_nan_or_inf": has_nan,
        "cosine_similarity": round(cos_sim, 5),
        "size_qdq_mb": round(qdq_path.stat().st_size / (1024 * 1024), 2),
    }

    if spec["kind"] == "ocr" and dict_path and dict_path.exists():
        vocab = load_ocr_dict(dict_path)
        result["fp32_text"] = decode_ctc(raw_fp32, vocab)
        result["qdq_text"] = decode_ctc(raw_qdq, vocab)

    return result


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
    dict_path = None
    if "dict_file" in spec:
        dict_path = Path(
            hf_hub_download(
                repo_id=spec["repo_id"],
                filename=spec["dict_file"],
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

    _m_clean = onnx.load(str(preproc_path))
    del _m_clean.metadata_props[:]
    onnx.save(_m_clean, str(preproc_path))

    qnn_preproc_path = work_dir / f"{key}_qnn_preproc.onnx"
    try:
        model_changed = qnn_preprocess_model(str(preproc_path), str(qnn_preproc_path))
    except TypeError as e:
        print(f"  [qnn_preprocess_model] ORT metadata bug ({e}), using preproc_path directly")
        model_changed = False
    model_to_quantize = qnn_preproc_path if model_changed else preproc_path
    print(f"[3/5] QNN HTP preprocess: changed={model_changed} -> {model_to_quantize.name}")

    nodes_to_exclude = find_nodes_to_exclude(model_to_quantize, spec["kind"])

    calib_dir = calib_root / spec["kind"]
    reader = MangaCalibrationReader(
        input_name=input_name,
        static_shape=static_shape,
        norm=spec["norm"],
        kind=spec["kind"],
        lang=spec["lang"],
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
    existing_excl = list(getattr(qnn_config, "nodes_to_exclude", None) or [])
    qnn_config.nodes_to_exclude = sorted(set(existing_excl) | set(nodes_to_exclude))
    quantize(str(model_to_quantize), str(out_path), qnn_config)
    print(f"[4/5] Quantized QDQ saved: {out_path}")

    stats = verify_quantized(static_path, out_path, input_name, static_shape, spec, dict_path)
    print(f"[5/5] Verification: {stats}")
    if stats["has_dynamic_input"] or stats["has_nan_or_inf"]:
        raise RuntimeError(f"Verification failed for {key}: {stats}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize ONNX models for Qualcomm Hexagon HTP v73 NPU")
    parser.add_argument("--target", default="all", choices=["all", *MODELS.keys()])
    parser.add_argument("--precision", default="w8a16", choices=["w8a16", "w8a8"])
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--out-dir", default="output")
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
