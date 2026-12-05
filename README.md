# VNTS-DIP — Ứng dụng Nhận dạng Biển báo Giao thông Việt Nam & Giả lập Camera Hành trình

> **Đề tài 19 (Môn Xử lý ảnh số):** Phân loại biển báo đường bộ Việt Nam theo quy chuẩn **QCVN 41:2019/BGTVT**, kết hợp xử lý ảnh số thích nghi (**Lecture 01–04:** Miền không gian, Miền tần số 2D-FFT, Màu HSV & Hình thái học) với mạng học sâu nhẹ (**SignNet-SE / MobileNetV3 ONNX**) và mở rộng **Giả lập Camera xe máy / xe hơi (Dashcam & Webcam ADAS HUD)**.

---

## 1. Bố cục Dự án (Senior Clean Architecture — Dễ trình bày khi Vấn đáp)

```text
VietnameseTrafficSign/
├── configs/
│   ├── pipeline_config.yaml           # Tập trung toàn bộ siêu tham số DIP, Model & Dashcam
│   └── vn_signs_metadata.json         # Chuẩn 52 lớp QCVN 41:2019 (mã, tên Việt, cờ cấm lật ngang)
├── src/                               # Mã nguồn lõi chia theo miền trách nhiệm rõ ràng
│   ├── config.py                      # Loader cấu hình & metadata tập trung
│   ├── dip/                           # [Lecture 01-04] Lõi Xử lý ảnh số thuần
│   │   ├── spatial_filters.py         # Auto-Gamma, CLAHE (kênh L), Gaussian/Median/Bilateral, Unsharp, PSNR/SSIM
│   │   ├── frequency_filters.py       # 2D-FFT Magnitude Spectrum, HF Blur Score, Butterworth, Homomorphic
│   │   ├── color_morphology.py        # Phân đoạn HSV (Đỏ 2 dải, Vàng, Xanh) + Open/Close + Contour ROI
│   │   ├── adaptive_pipeline.py       # AdaptiveDIPPipeline (trả về đủ 6 ảnh trung gian + timings)
│   │   └── corruptions.py             # 5 kịch bản suy giảm ảnh phục vụ Robustness Stress Test
│   ├── data/                          # [Rubric 2.1] Dữ liệu & Direction-Aware Augmentation
│   │   ├── qcvn_renderer.py           # Trình kết xuất chuẩn QCVN & cảnh đường phố Việt Nam
│   │   ├── dataset_builder.py         # Hỗ trợ Kaggle VNTS YOLO, Folder & QCVN Benchmark (chống leak)
│   │   └── augmentation.py            # CẤM Horizontal Flip với biển định hướng (rẽ trái/phải, tốc độ)
│   ├── models/                        # [Rubric 1.3-1.4] 4 tầng mô hình + Grad-CAM + ONNX
│   │   ├── classical_hog_svm.py       # M1 Baseline cổ điển: HOG + HSV ColorHist + RBF-SVM
│   │   ├── cnn_architectures.py       # M2 Raw CNN, M3 Raw SignNet-SE, M4 Proposed (SE-ResNet / MobileNetV3)
│   │   ├── explainability.py          # Grad-CAM heatmap & ONNX perturbation sensitivity
│   │   └── onnx_exporter.py           # Xuất ONNX & kiểm định sai số số học (< 1e-4) trên CPU
│   ├── evaluation/                    # [Rubric 2.2-2.5] Đánh giá khoa học & Biểu đồ 300 DPI
│   │   ├── metrics.py                 # Accuracy, Macro/Weighted F1, Top-3, IoU/Dice, FPS
│   │   └── report_charts.py           # Sinh tự động 7 biểu đồ 300 DPI vào reports/figures/
│   └── inference/                     # [Rubric 1.5 & Mở rộng] Engine chạy thực tế trên CPU
│       ├── predictor.py               # Suy luận hợp nhất M4 ONNX + M1/M2 Baseline + 6 ảnh trung gian
│       └── dashcam_engine.py          # Engine Dashcam/Webcam + Temporal Voting Smoothing 5 frame
├── backend/                           # FastAPI REST + WebSocket Server
│   ├── schemas.py                     # Pydantic DTO chuẩn OpenAPI/Swagger
│   └── main.py                        # Endpoints: /api/analyze-image, /api/stress-test, /api/dashcam/frame
├── frontend/                          # Web Demo Pro UI/UX (WCAG AA Dark/Light, Zero-build)
│   ├── index.html                     # 3 Phân hệ: DIP Inspector, Dashcam HUD, Stress Test & Metrics
│   ├── styles/                        # Design tokens (4px scale, QCVN palette) & responsive CSS
│   └── js/                            # Modular ES controllers (api.js, inspector.js, dashcam.js, lab.js)
├── scripts/                           # CLI chạy tuần tự từng giai đoạn
│   ├── 01_prepare_dataset.py
│   ├── 02_benchmark_dip_filters.py
│   ├── 03_train_all_models.py
│   ├── 04_run_evaluation_suite.py
│   └── 05_generate_demo_assets.py
├── notebooks/                         # Google Colab GPU Notebooks (dành cho bộ Kaggle VNTS đầy đủ)
├── artifacts/                         # Checkpoints (.pt, .onnx, .joblib) & JSON metrics
├── reports/                           # 7 Biểu đồ 300 DPI phục vụ đánh giá & Web Dashboard
└── tests/                             # Automated Test Suite (pytest)
```

---

## 2. Hướng dẫn Chạy Nhanh trên Máy Cá nhân (Windows PowerShell)

### Bước 1: Kích hoạt môi trường ảo (đã cài sẵn thư viện)
```powershell
cd VietnameseTrafficSign
.\.venv\Scripts\Activate.ps1
```
*(Nếu cài mới trên máy khác: `python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`)*

### Bước 2: Khởi chạy Web Demo & Giả lập Camera Hành trình (1 lệnh duy nhất)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Sau đó mở trình duyệt tại:
- **Giao diện Web Demo:** http://127.0.0.1:8000
- **Tài liệu API Swagger:** http://127.0.0.1:8000/docs

---

## 3. Tái chạy Toàn bộ Pipeline Nghiên cứu (Hoặc đổi sang Dataset Kaggle VNTS thật)

### Chạy với bộ dữ liệu chuẩn tích hợp (QCVN Benchmark):
```powershell
python scripts/01_prepare_dataset.py --source qcvn_benchmark
python scripts/02_benchmark_dip_filters.py
python scripts/03_train_all_models.py
python scripts/04_run_evaluation_suite.py
python scripts/05_generate_demo_assets.py
```

### Nạp bộ dữ liệu thật từ Kaggle (`maitam/vietnamese-traffic-signs`):
1. Tải dataset về thư mục `data/raw/vnts/` (gồm `images/` và `labels/`).
2. Chạy lệnh chuẩn hóa chống data leakage:
   ```powershell
   python scripts/01_prepare_dataset.py --source yolo --raw-dir data/raw/vnts
   ```
3. Mở [notebooks/01_train_deep_models_colab.ipynb](notebooks/01_train_deep_models_colab.ipynb) trên **Google Colab GPU (T4)** để huấn luyện với `--backbone mobilenet_v3_small` rồi giải nén file `vnts_colab_bundle.zip` vào thư mục dự án.

---

## 4. Chạy Kiểm thử Tự động (Automated Verification)
```powershell
.\.venv\Scripts\pytest.exe -v
```

## 5. Biểu đồ Thực nghiệm (300 DPI)
- Toàn bộ 7 biểu đồ thực nghiệm chuẩn 300 DPI nằm tại thư mục `reports/figures/` và được hiển thị trực tiếp trên Tab 3 của Web Demo.
