# Quantization — Qualcomm Hexagon HTP v73 NPU Model Factory

Pipeline otomatis (GitHub Actions) untuk membongkar, mengunci shape statis, memproses graph khusus QNN HTP (`qnn_preprocess_model`), dan meng-quantize **Static QDQ (`W8A16` / `W8A8`)** untuk **Poco F6 (Snapdragon 8s Gen 3 / SM8635, HTP v73)**.

## Target Model
1. **`detector_yolo26s`** (`Kiuyha/Manga-Bubble-YOLO` `yolo26s.onnx`) → static `[1, 3, 640, 640]` → `yolo26s_npu_w8a16_qdq.onnx`
2. **`ocr_jp_ppocrv6`** (`Kellenok/PP-OCRv6_manga` `manga_rec.onnx`) → static `[1, 3, 48, 320]` → `ppocrv6_jp_manga_npu_w8a16_qdq.onnx`
3. **`ocr_en_ppocrv6`** (`PaddlePaddle/PP-OCRv6_small_rec_onnx` `inference.onnx`) → static `[1, 3, 48, 320]` → `ppocrv6_en_npu_w8a16_qdq.onnx`

## Cara Jalankan dari Termux
```bash
# Jalankan workflow untuk semua model sekaligus (W8A16)
gh workflow run quantize-npu.yml -f target=all -f precision=w8a16

# Pantau progress
gh run watch

# Download hasil model NPU ke /sdcard/vlm/engine/npu/
mkdir -p /sdcard/vlm/engine/npu
gh run download -D /sdcard/vlm/engine/npu
```

*(Opsional: taruh 10–30 gambar manga asli di `calib_data/detector/` dan potongan baris teks di `calib_data/ocr/` untuk kalibrasi lebih presisi.)*
