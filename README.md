# VNTS-DIP — Hệ thống Nhận dạng Biển báo Giao thông Việt Nam (52 lớp QCVN 41:2019)

> **Đề tài Xử lý ảnh số & Thị giác máy tính:** Nhận dạng **52 loại biển báo đường bộ Việt Nam** theo quy chuẩn **QCVN 41:2019/BGTVT** trên bộ ảnh đường phố thực tế **Kaggle VNTS (`7,466` mẫu)**, kết hợp **Xử lý ảnh số Thích nghi (Adaptive DIP)** với mạng học sâu nhẹ **MobileNetV3-Small ONNX**, **Hiệu chỉnh Độ tin cậy (Temperature Scaling & ECE)**, giải thích quyết định **Grad-CAM**, và mô phỏng **Camera hành trình (Dashcam HUD)**.

---

## 1. Điểm nổi bật & Kết quả Thực nghiệm (52 lớp ảnh thật Kaggle VNTS)

| Chỉ số đánh giá (Tập Test thật — 52 lớp) | Kết quả **Proposed M4** | So với **M3 MobileNetV3 gốc** *(không DIP)* |
| :--- | :---: | :---: |
| **Test Accuracy** | **`99.12%`** | `98.68%` *(+0.44%)* |
| **Test Macro-F1** *(cân bằng cả 52 lớp)* | **`99.03%`** | `96.91%` *(+2.12%)* |
| **Test Top-3 Accuracy** | **`99.82%`** | `99.82%` |
| **Stress-Test Avg F1** *(5 kịch bản: tối, nhiễu, mờ, xa)* | **`98.26%`** | `68.06%` *(**+30.20%**)* |
| **Chịu mờ chuyển động nặng (`Motion Blur s2`)** | **`95.72%`** | `52.90%` *(**+42.82%**)* |
| **Chịu nhiễu muối tiêu nặng (`Salt & Pepper s2`)** | **`99.14%`** | `45.34%` *(**+53.80%**)* |
| **Độ lệch tin cậy `Test ECE` (càng thấp càng chuẩn)** | **`0.43%`** | `0.92%` *(thấp nhất 4 mô hình)* |
| **Tốc độ suy luận CPU (ONNX `96×96`)** | **`3.25 ms`** *(~`308 FPS`)* | `6.75 ms` *(nhanh gấp **2.1×**)* |

![So sánh 4 mô hình](reports/figures/fig03_model_comparison.png)

---

## 2. Hệ thống Hoạt động như thế nào? (Dành cho người mới)

Khi bạn đưa một ảnh biển báo vào hệ thống, ảnh sẽ đi qua **4 giai đoạn nối tiếp**:

```text
Ảnh đầu vào
   │
   ▼  [Giai đoạn 1: Adaptive DIP — Tiền xử lý ảnh thích nghi]
   │  • Tự phát hiện nhiễu muối tiêu → dùng Median 3×3; nhiễu thường → dùng Bilateral giữ cạnh
   │  • Chuẩn hóa ánh sáng Auto-Gamma + tăng tương phản CLAHE chỉ trên kênh L (CIELAB) để giữ nguyên màu đỏ/vàng/xanh
   │  • Đo độ mờ bằng 2D-FFT (chuẩn hóa 128×128) + Laplacian → chỉ bật Unsharp Masking khi ảnh thực sự mờ
   │
   ▼  [Giai đoạn 2: Suy luận Học sâu siêu nhẹ]
   │  • Resize chống răng cưa về 96×96 → chạy MobileNetV3-Small qua ONNXRuntime CPU (~3 ms)
   │
   ▼  [Giai đoạn 3: Hiệu chỉnh Độ tin cậy & Cảnh báo Biển lạ (OOD)]
   │  • Áp dụng Temperature Scaling (T* = 0.7351) tính xác suất chuẩn xác cho 52 lớp
   │  • Kiểm tra ngưỡng tin cậy & độ chênh Top-1 / Top-2 để cảnh báo biển ngoài danh mục
   │
   ▼  [Giai đoạn 4: Trực quan hóa & Giải thích (XAI)]
      • Xuất mã QCVN, tên tiếng Việt, giải thích luật, 6 ảnh trung gian DIP và bản đồ nhiệt Grad-CAM
```

---

## 3. Hiểu rõ Cơ chế Độ tin cậy, Hiệu chỉnh xác suất & Cảnh báo Biển lạ

Đây là phần rất quan trọng để sử dụng và đánh giá mô hình đúng cách trong thực tế:

### 3.1. Độ tin cậy (`Confidence %`) có ý nghĩa gì?
- Mạng nơ-ron xuất ra **52 điểm số thô (logits)** tương ứng với 52 loại biển báo đã học, sau đó chuyển thành phần trăm xác suất (tổng bằng `100%`) qua hàm **Softmax**.
- Ví dụ: `P.130 (99.6%)` nghĩa là mô hình đánh giá khả năng đây là biển *Cấm dừng xe và đỗ xe* là `99.6%`, còn 51 biển khác cộng lại chỉ chiếm `0.4%`.

### 3.2. Tại sao phải dùng Hiệu chỉnh xác suất (*Post-hoc Temperature Scaling* & *ECE*)?
- **Vấn đề thường gặp ở mạng học sâu:**
  - Nếu train bình thường không điều chuẩn (như Baseline **M2**), mạng dễ bị **tự tin ảo (*over-confident*)**: đoán sai nhưng vẫn báo `85–95%`.
  - Ngược lại, khi dùng kỹ thuật chống học vẹt (`Label Smoothing = 0.03` + trọng số chống mất cân bằng lớp `Dampened Class Weights`), xác suất đầu ra lại hơi bị **nén thấp (*under-confident*)** so với tỷ lệ đoán đúng thực tế.
- **Giải pháp chuẩn công nghiệp áp dụng trong M4 (Guo et al., ICML 2017):**
  - Sau khi train xong, hệ thống **khóa nguyên trọng số mạng** và tối ưu duy nhất **1 tham số nhiệt độ $T^*$** trên **tập Validation** (tuyệt đối không chạm tập Test để tránh rò rỉ dữ liệu):
    $$\mathbf{p} = \text{softmax}\!\left(\frac{\mathbf{z}}{T^*}\right), \quad T^* = 0.7351$$
  - **Hiệu quả đo thực tế (`artifacts/models/calibration_m4.json`):**
    - Giữ nguyên `100%` độ chính xác phân loại (`Accuracy` & `Macro-F1` không đổi).
    - Giảm **NLL (Negative Log-Likelihood)** từ `0.0817` xuống `0.0523`.
    - Giảm **ECE (Expected Calibration Error — sai số giữa độ tin cậy báo ra và tỷ lệ đúng thật)** từ **`4.03%` xuống còn `0.39%`** trên tập Validation (giảm hơn **10 lần**) và đạt **`0.43%`** trên tập Test.

### 3.3. Cơ chế Cảnh báo Biển lạ / Độ tin cậy thấp (*OOD Uncertainty Rejection*)
- Mô hình phân loại có giám sát chỉ nhận diện được **đúng 52 loại biển** có trong bộ dữ liệu Kaggle VNTS (`configs/vn_signs_metadata.json`).
- Nếu bạn nạp một **ảnh không phải biển báo** hoặc một **biển báo ngoài 52 lớp** (ví dụ `R.122 STOP`, `P.112 Cấm người đi bộ`), hàm Softmax truyền thống vẫn buộc phải chọn 1 trong 52 lớp gần nhất.
- Để tránh báo sai gây hiểu nhầm, hệ thống tự kiểm tra **2 dấu hiệu bất định** trong `src/inference/predictor.py`:
  1. Xác suất cao nhất quá thấp: `Top-1 < 30%`, **hoặc**
  2. Mô hình phân vân giữa 2 lớp đầu: khoảng cách `Top-1 − Top-2 < 6%`.
- Khi chạm 1 trong 2 ngưỡng trên, giao diện Web tự động đổi nhãn sang **Cảnh báo màu vàng: `"CẢNH BÁO ĐỘ TIN CẬY THẤP"`** kèm ghi chú *"Nghi ngờ biển báo nằm ngoài danh mục đã học hoặc ảnh quá mờ"*.

### 3.4. Lưu ý quan trọng khi nạp ảnh vào Web Demo
- **Tab 1 (Phân tích ảnh đơn):** Thiết kế cho ảnh **biển báo đã cắt gần sát** (giống 6 ảnh mẫu 1-Click Demo). Nếu bạn nạp **ảnh đường phố chụp từ xa (toàn cảnh)**, hãy bật công tắc **`Tự động cắt ROI (HSV+Morph)`** ở cột bên trái — hoặc chuyển sang **Tab 2 (Dashcam HUD)** để hệ thống tự dò từng vùng biển báo trước khi đưa vào M4.

---

## 4. So sánh 4 Cấp độ Mô hình & Ablation Study

Dự án xây dựng 4 mô hình tăng dần trên cùng tập chia **Group-Stratified Split (70/15/15 — `0` rò rỉ dữ liệu giữa Train/Val/Test)** để chứng minh khoa học từng đóng góp:

| Mô hình | Mô tả kỹ thuật | Test Acc | Test Macro-F1 | Stress Avg F1 | Test ECE (↓) | Tốc độ CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M1 (Classical)** | HOG + HSV Color Histogram + RBF-SVM (`64×64`) | `97.62%` | `95.26%` | `61.00%` | `12.26%` | `11.54 ms` |
| **M2 (Raw CNN)** | CNN 4 tầng cơ bản, ảnh gốc (`96×96`, không DIP/Aug) | `93.84%` | `85.96%` | `47.62%` | `7.79%` | `7.35 ms` |
| **M3 (Raw Deep)** | Pretrained MobileNetV3-Small, ảnh gốc (`96×96`, không DIP/Aug) | `98.68%` | `96.91%` | `68.06%` | `0.92%` | `6.75 ms` |
| **M4 (Proposed)** | **Adaptive DIP + Safe Aug (khóa lật ngang & Motion Blur) + Dampened Weights + MobileNetV3-Small + Temperature Scaling + ONNX** | **`99.12%`** | **`99.03%`** | **`98.26%`** | **`0.43%`** | **`3.25 ms`** |

![Đường cong Stress Test 5 kịch bản](reports/figures/fig05_robustness_stress_test.png)

> Toàn bộ **7 biểu đồ thực nghiệm 300 DPI** (`fig01` đến `fig07`) nằm trong `reports/figures/` và được trình bày tương tác ngay tại **Tab 3 (Stress Test & Metrics)** trên Web Demo.

---

## 5. Hướng dẫn Cài đặt & Chạy Nhanh trên Máy (Chạy được NGAY)

> **Tiện lợi:** Repo đã đính kèm sẵn bộ weights cốt lõi (`~13 MB`: `proposed_m4.onnx`, `proposed_m4.pt`, `baseline_m2_raw_cnn.pt`, `calibration_m4.json`) và 6 ảnh chụp thật từ tập Test Kaggle. Bạn **không cần train lại** vẫn có thể chạy đầy đủ Web Demo ngay sau khi clone!

### Bước 1: Clone dự án & tạo môi trường ảo
**Windows (PowerShell):**
```powershell
git clone https://github.com/Bao0807/VN_TrafficSignDip.git
cd VN_TrafficSignDip
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

**macOS / Linux:**
```bash
git clone https://github.com/Bao0807/VN_TrafficSignDip.git
cd VN_TrafficSignDip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### Bước 2: Khởi chạy Web Demo (1 lệnh duy nhất)
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
*(Trên Windows có thể chạy nhanh bằng `.\run_demo.ps1`.)*

Sau đó mở trình duyệt tại:
- **Giao diện Web Demo:** http://127.0.0.1:8000
- **Tài liệu API Swagger:** http://127.0.0.1:8000/docs

### Bước 3: Chạy Kiểm thử Tự động (`pytest`)
```powershell
pytest -v
```

---

## 6. Tự Huấn luyện lại trên Bộ Dữ liệu Kaggle VNTS (Google Colab GPU)

Nếu bạn muốn tái lập toàn bộ quá trình huấn luyện 52 lớp từ đầu bằng bộ dữ liệu [`maitam/vietnamese-traffic-signs`](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs):
1. Mở [notebooks/01_train_deep_models_colab.ipynb](notebooks/01_train_deep_models_colab.ipynb) trên **Google Colab** và bật **Runtime → T4 GPU**.
2. Chạy tuần tự **Cell 1 → Cell 7** (~7–9 phút trên T4 GPU): notebook tự tải Kaggle VNTS, đồng bộ đủ 52 lớp QCVN với cờ khóa lật ngang `is_directional`, huấn luyện M1–M4, fit **Temperature Scaling ($T^*$)**, chạy **Full-Test Ablation & Stress Test**, xuất 7 biểu đồ 300 DPI và nén toàn bộ thành `vnts_colab_bundle_v2.zip`.
3. Giải nén file zip tải về vào thư mục gốc dự án để cập nhật weights, metrics và biểu đồ mới.

*(Hướng mở rộng: [notebooks/02_train_dashcam_detector_colab.ipynb](notebooks/02_train_dashcam_detector_colab.ipynb) hỗ trợ huấn luyện thêm YOLOv8n cho bước dò khung biển báo đa đối tượng trên video Dashcam.)*

---

## 7. Bố cục Dự án (Clean Modular Architecture)

```text
VN_TrafficSignDip/
├── configs/
│   ├── pipeline_config.yaml           # Toàn bộ siêu tham số DIP, Model (96px), Training & Dashcam
│   └── vn_signs_metadata.json         # Danh mục đầy đủ 52 lớp QCVN 41:2019 (mã, tên Việt, cờ cấm lật ngang)
├── src/
│   ├── config.py                      # Loader cấu hình & metadata tập trung
│   ├── dip/                           # Lõi Xử lý ảnh số thuần (Spatial, 2D-FFT, HSV + Morphology)
│   │   ├── spatial_filters.py         # Auto-Gamma, LAB-CLAHE, Bilateral/Median, detect_salt_pepper_ratio, PSNR/SSIM
│   │   ├── frequency_filters.py       # 2D-FFT Spectrum, HF Blur Score (128×128), Butterworth, Homomorphic
│   │   ├── color_morphology.py        # Phân đoạn HSV (Đỏ 2 dải, Vàng, Xanh) + Open/Close + Contour ROI
│   │   ├── adaptive_pipeline.py       # AdaptiveDIPPipeline (tự chuyển Median khi nhiễu muối tiêu + 6 ảnh trung gian)
│   │   └── corruptions.py             # 5 kịch bản suy giảm ảnh cho Stress Test
│   ├── data/                          # Xử lý dữ liệu & Augmentation an toàn
│   │   ├── dataset_builder.py         # Group-Stratified Split (chống data leakage theo ảnh gốc & lớp hiếm)
│   │   ├── augmentation.py            # Direction-Aware Safe Augmentation (cấm lật ngang + Motion Blur + Low-Res)
│   │   └── qcvn_renderer.py           # Trình kết xuất chuẩn QCVN hỗ trợ kiểm thử độc lập
│   ├── models/                        # Kiến trúc mô hình, Calibration, XAI & ONNX
│   │   ├── classical_hog_svm.py       # M1 Baseline cổ điển: HOG + HSV ColorHist + RBF-SVM
│   │   ├── cnn_architectures.py       # M2 Raw CNN, SignNet-SE & MobileNetV3-Small
│   │   ├── calibration.py             # Post-hoc Temperature Scaling (T*) & Expected Calibration Error (ECE)
│   │   ├── explainability.py          # Grad-CAM tối ưu CPU & ONNX perturbation sensitivity
│   │   └── onnx_exporter.py           # Xuất ONNX & kiểm định sai số số học (< 1e-4)
│   ├── evaluation/                    # Đánh giá khoa học & Biểu đồ 300 DPI
│   │   ├── metrics.py                 # Accuracy, Macro/Weighted F1, Top-3, IoU/Dice, FPS
│   │   └── report_charts.py           # Tự động vẽ 7 biểu đồ chuẩn học thuật 300 DPI
│   └── inference/                     # Engine chạy thực tế trên CPU
│       ├── predictor.py               # Suy luận hợp nhất M4 ONNX + Temperature Scaling + OOD Warning + Grad-CAM
│       └── dashcam_engine.py          # Engine Dashcam/Webcam + Temporal Voting Smoothing 5 khung hình
├── backend/                           # FastAPI REST + WebSocket Server (non-blocking threadpool)
├── frontend/                          # Web Demo Pro UI/UX (Dark/Light, 3 Tab tương tác, Zero-build)
├── scripts/                           # CLI chạy tuần tự từng giai đoạn (01 → 05)
├── notebooks/                         # Google Colab GPU Notebooks (52 lớp VNTS & mở rộng Dashcam)
├── data/
│   ├── processed/eda_summary.json     # Thống kê EDA thật 52 lớp (7,466 mẫu, leak_free=true)
│   └── samples/                       # 6 ảnh biển báo chụp thật từ tập Test Kaggle + video Dashcam mẫu
├── artifacts/
│   ├── models/                        # Weights cốt lõi (~13 MB: ONNX, PyTorch Grad-CAM, M2, calibration_m4.json)
│   └── metrics/                       # JSON kết quả thực nghiệm (evaluation, training, dip_benchmark)
├── reports/figures/                   # 7 Biểu đồ thực nghiệm 300 DPI
└── tests/                             # Automated Test Suite (pytest)
```
