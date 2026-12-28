# SMS Guard v2 — Nhận dạng và Phân loại Tin nhắn SMS Tiếng Việt Có Dấu hiệu Lừa đảo

**Tên tiếng Anh:** *Vietnamese SMS Scam Detection Using Machine Learning*

---

## 1. Tên đề tài và giới thiệu dự án

- **Đề tài môn học Nhận dạng mẫu:** Nhận dạng và phân loại tin nhắn SMS tiếng Việt có dấu hiệu lừa đảo bằng các thuật toán học máy.
- **Sản phẩm ứng dụng (Phiên bản v2):** **SMS Guard – Trợ lý kiểm tra tin nhắn đáng ngờ**, xây dựng theo phong cách **Modern SaaS hai cột** (`layout="wide"`, căn giữa `max-width: 1160px`, tối ưu hiển thị đồng thời ô nhập, nút kiểm tra và kết quả trên màn hình `1366×768` & `1280×800`, tự chuyển thành 1 cột trên điện thoại `390×844`).
- **Kiến trúc kiểm tra 2 lớp độc lập:**
  1. **Lớp 1 — Mô hình Học máy (`Char_wb TF-IDF (3,5) + LinearSVC`):** phân loại toàn văn bản SMS dựa trên dữ liệu đã kiểm định.
  2. **Lớp 2 — Bộ Phân tích Dấu hiệu Rủi ro (`src/risk_analyzer.py`):** rà soát 4 nhóm tổ hợp ngữ cảnh rủi ro nhằm khắc phục hạn chế của mô hình tuyến tính đối với **tin nhắn hỗn hợp** (ví dụ tin OTP hợp lệ bị nối thêm yêu cầu chuyển tiền nhận quà).

| Giao diện Desktop 2 cột (Sẵn sàng) | Mẫu giả mạo ngân hàng (`CÓ DẤU HIỆU ĐÁNG NGỜ`) |
|---|---|
| ![SMS Guard v2 — Desktop](reports/figures/sms_guard_v2_desktop.png) | ![SMS Guard v2 — Đáng ngờ](reports/figures/sms_guard_v2_suspicious.png) |

| Tin nhắn hỗn hợp OTP VCB + chuyển tiền nhận quà | Giao diện di động (`390×844`) |
|---|---|
| ![SMS Guard v2 — Tin nhắn hỗn hợp](reports/figures/sms_guard_v2_mixed_message.png) | ![SMS Guard v2 — Di động](reports/figures/sms_guard_v2_mobile.png) |

---

## 2. Vấn đề thực tế mà dự án giải quyết

Tại Việt Nam, người dùng điện thoại di động thường xuyên nhận được tin nhắn SMS giả mạo ngân hàng, ví điện tử, cơ quan nhà nước, đơn vị giao hàng hoặc thông báo trúng thưởng, việc làm nhẹ lương cao, đòi nợ đe dọa pháp lý. Người dùng phổ thông (đặc biệt là người không rành công nghệ) khó phân biệt nhanh giữa tin nhắn hợp lệ và tin nhắn chứa đường link giả mạo hoặc số điện thoại lừa đảo, dễ dẫn đến lộ mã OTP, mất tiền trong tài khoản hoặc bị chiếm quyền truy cập.

---

## 3. Mục tiêu và phạm vi dự án

- **Mục tiêu:** Xây dựng quy trình học máy chuẩn hóa (từ kiểm định dữ liệu, tiền xử lý tiếng Việt, trích xuất đặc trưng TF-IDF, huấn luyện & so sánh 3 thuật toán phân loại) và đóng gói thành ứng dụng Streamlit **SMS Guard** gọn nhẹ, ổn định, dễ hiểu và tôn trọng quyền riêng tư.
- **Bài toán phân loại nhị phân:**
  - `0` — Tin nhắn hợp lệ (*Chưa phát hiện dấu hiệu đáng ngờ* trên giao diện).
  - `1` — Tin nhắn rác hoặc có dấu hiệu lừa đảo (*Có dấu hiệu đáng ngờ* trên giao diện).
- **Ba trạng thái tổng hợp trên giao diện SMS Guard v2:**
  - `CÓ DẤU HIỆU ĐÁNG NGỜ` *(đỏ)*: mô hình học máy xếp lớp `1` hoặc `Risk Analyzer` phát hiện tổ hợp rủi ro cao.
  - `CẦN KIỂM TRA THÊM` *(vàng cam)*: mô hình học máy xếp lớp `0` nhưng `Risk Analyzer` phát hiện dấu hiệu mức vừa hoặc `Decision Score` nằm gần ranh giới phân loại (`|score| < 0.30`).
  - `CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ` *(xanh lá)*: mô hình xếp lớp `0`, khoảng cách biên `≥ 0.30` và `Risk Analyzer` không phát hiện tổ hợp rủi ro.
- **Tính năng trích xuất & minh bạch thông tin:**
  - Trích xuất trực tiếp **URL** (hiển thị dạng văn bản tĩnh, 0 thẻ `<a>`, tuyệt đối không tự động truy cập), **số điện thoại** (phân biệt rõ với mã OTP 6 số) và **số tiền**.
  - Hiển thị riêng kết quả của mô hình học máy và kết quả của `Risk Analyzer`; khi hai nguồn chưa thống nhất, giao diện làm nổi bật nhãn **`Hai nguồn đánh giá chưa thống nhất`** để người dùng hiểu rõ lý do cảnh báo.
  - Mục mở rộng **Chi tiết kỹ thuật & lưu ý bổ sung** hiển thị tên mô hình, nội dung SMS sau chuẩn hóa và `Decision Score` (chỉ báo hình học của `LinearSVC`, không phải phần trăm xác suất).
- **Phạm vi kỹ thuật:**
  - Chạy hoàn toàn trên **CPU** (Windows 10/11, Python 3.12.3), không yêu cầu GPU rời.
  - Sử dụng các thuật toán học máy truyền thống nhẹ và minh bạch (`MultinomialNB`, `LogisticRegression`, `LinearSVC` với `TfidfVectorizer`).
  - Không sử dụng Deep Learning / BERT, không gọi API bên ngoài, không thu thập dữ liệu người dùng.

---

## 4. Nguồn dữ liệu, nhóm tác giả và giấy phép sử dụng

- **Nguồn dữ liệu chính thức:** [`trannguyenthaituan/vietnamese_sms_dataset`](https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset) trên Hugging Face.
- **Nhóm tác giả:** Tran, Nguyen Thai Tuan; Le, Hoang Khang; Nguyen, Minh Tai; Nguyen, Van Thang; Mai, Hoang Dinh. Theo mục *Citation* trên Dataset Card, nhóm tác giả đề nghị trích dẫn bài báo đồng hành *Vietnamese SMS Dataset with Quality Assurance* trên IEEE Access (2026). Thông tin này được ghi nhận theo trích dẫn do nhà phát hành bộ dữ liệu cung cấp.
- **Giấy phép sử dụng dữ liệu:** **CC BY 4.0** (Creative Commons Attribution 4.0 International — cho phép chia sẻ và tái sử dụng cho mục đích nghiên cứu/giáo dục khi ghi nhận đúng nguồn tác giả).
- **Quy mô tệp dữ liệu gốc trong `data/raw/` (giữ nguyên bản, không chỉnh sửa):**
  - `full_dataset.csv`: `2.991` mẫu (`2.193` nhãn `0` — `73,32%`; `798` nhãn `1` — `26,68%`).
  - `train.csv`: `2.394` mẫu (`1.754` nhãn `0` — `73,27%`; `640` nhãn `1` — `26,73%`).
  - `test.csv`: `597` mẫu (`439` nhãn `0` — `73,53%`; `158` nhãn `1` — `26,47%`).
  - `full_dataset.csv` không được gộp thêm vào tập huấn luyện hay kiểm thử.

---

## 5. Cấu trúc thư mục dự án

```text
SMS-Scam-Detection/
├── .streamlit/
│   └── config.toml               # Cấu hình giao diện sáng & chỉ bind localhost (127.0.0.1)
├── app/
│   └── app.py                    # Ứng dụng Streamlit "SMS Guard v2" (Modern SaaS 2 cột)
├── data/
│   ├── raw/                      # Dữ liệu gốc từ Hugging Face (bất biến)
│   └── processed/                # train_official, test_official, train_dedup, test_unseen
├── models/
│   ├── best_model.joblib         # Pipeline baseline tốt nhất (Unseen Test winner)
│   ├── best_model_official.joblib  # Pipeline tốt nhất theo Official Benchmark
│   └── metadata.json             # Toàn bộ siêu tham số, phiên bản và kết quả đánh giá
├── notebooks/
│   ├── 01_data_exploration.ipynb # Khám phá dữ liệu & kiểm định chất lượng (Giai đoạn 2)
│   └── 02_model_training.ipynb   # Huấn luyện, so sánh 6 thí nghiệm & phân tích lỗi (Giai đoạn 4)
├── reports/
│   ├── figures/                  # Biểu đồ EDA, CV, Confusion Matrix, PR Curves & ảnh UI v1/v2
│   ├── metrics/                  # Các bảng CSV/JSON kiểm định, CV, Test, chẩn đoán & thử nghiệm v2
│   └── final_project_summary.md  # Báo cáo tổng kết nghiên cứu đầy đủ (gồm Chương 12 v2)
├── src/
│   ├── config.py                 # Đường dẫn dự án & random_state=42
│   ├── data_loader.py            # Tải và đọc dữ liệu gốc từ Hugging Face
│   ├── eda.py                    # Kiểm tra 8 hạng mục chất lượng dữ liệu & vẽ biểu đồ EDA
│   ├── preprocessing.py          # normalize_for_matching(), preprocess_sms(), extract_sms_entities()
│   ├── prepare_data.py           # Tạo 2 bộ đánh giá Official Benchmark và Unseen Test
│   ├── risk_analyzer.py          # Phân tích 4 nhóm dấu hiệu rủi ro ngữ cảnh (bổ sung ở v2)
│   ├── diagnostics_and_experiments.py # Chẩn đoán tin hỗn hợp, test Risk Analyzer & FeatureUnion
│   ├── evaluate.py               # Tính 9 chỉ số, phân tích lỗi và vẽ biểu đồ đánh giá
│   ├── train.py                  # Huấn luyện 6 thí nghiệm + StratifiedGroupKFold 5 folds
│   └── predictor.py              # Nạp Pipeline Joblib, kết hợp Risk Analyzer & tổng hợp 3 trạng thái
├── tests/
│   ├── test_preprocessing.py     # Kiểm thử đơn vị tiền xử lý và Regex
│   ├── test_processed_datasets.py  # Kiểm thử tính toàn vẹn 4 tệp dữ liệu đã xử lý
│   ├── test_training_and_predictor.py # Kiểm thử Joblib, CV không rò rỉ và tính tái lập
│   ├── test_risk_analyzer.py     # Kiểm thử Risk Analyzer và tin nhắn hỗn hợp (v2)
│   └── test_app_helpers.py       # Kiểm thử thực thể, ngưỡng biên, quyền riêng tư & AppTest v2
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 6. Công nghệ và thư viện sử dụng

- **Ngôn ngữ & nền tảng:** `Python 3.12.3` (Windows 10/11, CPU-only).
- **Các thư viện cố định phiên bản trong `requirements.txt`:**
  - `numpy==2.5.5`
  - `pandas==3.1.2`
  - `scikit-learn==1.10.0`
  - `matplotlib==3.11.2`
  - `seaborn==0.13.2`
  - `streamlit==1.68.0`
  - `joblib==1.6.0`

---

## 7. Quy trình tiền xử lý dữ liệu

Module `src/preprocessing.py` tách biệt rõ hai hàm với mục đích khác nhau:

1. **`normalize_for_matching(text)`** *(dùng riêng cho khử trùng lặp & phòng rò rỉ dữ liệu)*:
   - Chỉ chuẩn hóa Unicode về `NFC`, chuyển chữ thường và gom khoảng trắng/xuống dòng. Không thay thế thực thể.
   - Phát hiện `train.csv` gốc có `333` dòng trùng lặp nội bộ; `test.csv` có `31` dòng trùng nội bộ, `2` dòng (`1` nhóm) mâu thuẫn nhãn và `48` dòng (`8,04%`) trùng nội dung với `train.csv`.
   - Từ đó tạo 2 hướng đánh giá độc lập trong `data/processed/`:
     - **Official Benchmark:** `train_official.csv` (`2.394` mẫu) và `test_official.csv` (`597` mẫu) — giữ nguyên toàn bộ mẫu và nhãn gốc.
     - **Unseen Test:** `train_dedup.csv` (`2.061` mẫu) và `test_unseen.csv` (`536` mẫu) — loại bỏ trùng lặp nội bộ, loại mẫu mâu thuẫn nhãn và loại toàn bộ mẫu Test từng xuất hiện trong Train (`0` mẫu trùng lặp còn lại giữa hai tập).
2. **`preprocess_sms(text)`** *(tích hợp trực tiếp làm `preprocessor` trong `TfidfVectorizer`)*:
   - Chuẩn hóa Unicode `NFC`, gom xuống dòng/khoảng trắng thừa.
   - Bảo vệ các placeholder viết hoa có sẵn trong dữ liệu (`[MONEY]`, `[NUMBER]`, `[DATE]`, `[TIME]`, `[TB]`, `[QC]`, `[NAME]`, `[POINT]`).
   - Thay thế theo thứ tự ưu tiên: đường dẫn → `[URL]`, tiền tệ → `[MONEY]`, ngày tháng chắc chắn → `[DATE]`, giờ chắc chắn → `[TIME]`, số điện thoại VN / tổng đài `1800–1900` / dãy ≥ 6 chữ số → `[NUMBER]`.
   - Giữ nguyên dấu tiếng Việt, giữ nguyên đầu số ngắn (`198`, `191`, `199`), mã gói cước (`ST30K`, `3GB`, `20%`, `24h`) và chỉ chuyển chữ thường phần văn bản tự nhiên.

---

## 8. Trích xuất đặc trưng TF-IDF và ba thuật toán thử nghiệm

Mỗi thí nghiệm được đóng gói trong một `sklearn.pipeline.Pipeline([("tfidf", ...), ("clf", ...)])`, nhận trực tiếp cột `message` nguyên bản để tránh hoàn toàn sai lệch xử lý giữa lúc huấn luyện và lúc chạy ứng dụng.

- **Hai cấu hình `TfidfVectorizer` (đều dùng `min_df=2`, `sublinear_tf=True`, `preprocessor=preprocess_sms`):**
  - **Cấu hình A — Word TF-IDF:** `analyzer='word'`, `ngram_range=(1, 2)` (`11.327` đặc trưng trên Official Train; `10.542` trên Train Dedup).
  - **Cấu hình B — Character TF-IDF:** `analyzer='char_wb'`, `ngram_range=(3, 5)` (`21.536` đặc trưng trên Official Train; `20.771` trên Train Dedup).
- **Ba thuật toán phân loại baseline:**
  - `MultinomialNB(alpha=1.0)`
  - `LogisticRegression(max_iter=2000, random_state=42)`
  - `LinearSVC(C=1.0, random_state=42)`
- **Kiểm định chéo chống rò rỉ:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` với `groups = normalize_for_matching(message)`. TF-IDF chỉ được `fit` trên tập huấn luyện của từng fold; xác nhận **0 nhóm trùng lặp** giữa train và validation ở mọi fold.

---

## 9. Bảng so sánh sáu cấu hình mô hình (5-fold Cross-Validation)

![So sánh 6 thí nghiệm theo 5-fold StratifiedGroupKFold](reports/figures/07_cv_model_comparison.png)

### Hướng A — Official CV (`train_official.csv`, `2.394` mẫu, `2.061` nhóm)

| Mô hình | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Char_wb TF-IDF (3,5) + LinearSVC** | **0.9741** | 0.9452 | **0.9594** | **0.9520** | **0.9671** | **0.9842** | **0.9937** |
| Char_wb TF-IDF (3,5) + LogisticRegression | 0.9678 | 0.9450 | 0.9344 | 0.9396 | 0.9588 | 0.9794 | 0.9918 |
| Word TF-IDF (1,2) + LinearSVC | 0.9662 | 0.9341 | 0.9406 | 0.9370 | 0.9569 | 0.9827 | 0.9928 |
| Word TF-IDF (1,2) + LogisticRegression | 0.9574 | **0.9623** | 0.8750 | 0.9161 | 0.9438 | 0.9816 | 0.9928 |
| Word TF-IDF (1,2) + MultinomialNB | 0.9119 | 0.9243 | 0.7313 | 0.8156 | 0.8789 | 0.9400 | 0.9759 |
| Char_wb TF-IDF (3,5) + MultinomialNB | 0.9023 | 0.9095 | 0.7063 | 0.7938 | 0.8649 | 0.9249 | 0.9690 |

### Hướng B — Unseen CV (`train_dedup.csv`, `2.061` mẫu, `2.061` nhóm)

| Mô hình | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Char_wb TF-IDF (3,5) + LinearSVC** | **0.9685** | 0.9393 | **0.9532** | **0.9460** | **0.9619** | **0.9845** | **0.9932** |
| Char_wb TF-IDF (3,5) + LogisticRegression | 0.9675 | 0.9464 | 0.9415 | 0.9437 | 0.9604 | 0.9805 | 0.9908 |
| Word TF-IDF (1,2) + LinearSVC | 0.9602 | 0.9320 | 0.9314 | 0.9314 | 0.9517 | 0.9819 | 0.9917 |
| Word TF-IDF (1,2) + LogisticRegression | 0.9500 | **0.9563** | 0.8679 | 0.9095 | 0.9375 | 0.9813 | 0.9917 |
| Word TF-IDF (1,2) + MultinomialNB | 0.9049 | 0.9367 | 0.7207 | 0.8142 | 0.8751 | 0.9458 | 0.9761 |
| Char_wb TF-IDF (3,5) + MultinomialNB | 0.8918 | 0.9279 | 0.6805 | 0.7847 | 0.8562 | 0.9299 | 0.9684 |

---

## 10. Kết quả Official Test và Unseen Test

### Hướng A — Official Test (`test_official.csv`, `597` mẫu)

| Mô hình | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro F1 | PR-AUC | ROC-AUC | CM (`TN, FP, FN, TP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Char_wb TF-IDF (3,5) + LinearSVC** *(chọn từ CV)* | **0.9414** | 0.8555 | 0.9367 | **0.8943** | **0.9269** | 0.9581 | 0.9823 | `414, 25, 10, 148` |
| Word TF-IDF (1,2) + LinearSVC | 0.9296 | 0.8187 | **0.9430** | 0.8765 | 0.9136 | **0.9599** | **0.9837** | `406, 33, 9, 149` |
| Char_wb TF-IDF (3,5) + LogisticRegression | 0.9246 | 0.8304 | 0.8987 | 0.8632 | 0.9056 | 0.9357 | 0.9737 | `410, 29, 16, 142` |
| Word TF-IDF (1,2) + LogisticRegression | 0.9229 | **0.8590** | 0.8481 | 0.8535 | 0.9006 | 0.9496 | 0.9791 | `417, 22, 24, 134` |
| Word TF-IDF (1,2) + MultinomialNB | 0.8995 | 0.8224 | 0.7911 | 0.8065 | 0.8693 | 0.9131 | 0.9597 | `412, 27, 33, 125` |
| Char_wb TF-IDF (3,5) + MultinomialNB | 0.8593 | 0.7803 | 0.6519 | 0.7103 | 0.8087 | 0.8599 | 0.9326 | `410, 29, 55, 103` |

### Hướng B — Unseen Test (`test_unseen.csv`, `536` mẫu)

| Mô hình | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro F1 | PR-AUC | ROC-AUC | CM (`TN, FP, FN, TP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Char_wb TF-IDF (3,5) + LinearSVC** *(chọn từ CV)* | **0.9347** | 0.8031 | 0.9107 | **0.8536** | **0.9058** | 0.9326 | 0.9772 | `399, 25, 10, 102` |
| Word TF-IDF (1,2) + LinearSVC | 0.9235 | 0.7630 | **0.9196** | 0.8340 | 0.8922 | **0.9331** | **0.9778** | `392, 32, 9, 103` |
| Char_wb TF-IDF (3,5) + LogisticRegression | 0.9142 | 0.7619 | 0.8571 | 0.8067 | 0.8758 | 0.8989 | 0.9662 | `394, 30, 16, 96` |
| Word TF-IDF (1,2) + LogisticRegression | 0.9123 | **0.8037** | 0.7679 | 0.7854 | 0.8651 | 0.9136 | 0.9723 | `403, 21, 26, 86` |
| Word TF-IDF (1,2) + MultinomialNB | 0.8993 | 0.7959 | 0.6964 | 0.7429 | 0.8401 | 0.8546 | 0.9489 | `404, 20, 34, 78` |
| Char_wb TF-IDF (3,5) + MultinomialNB | 0.8675 | 0.7595 | 0.5357 | 0.6283 | 0.7738 | 0.7890 | 0.9200 | `405, 19, 52, 60` |

| Confusion Matrix — Official Test | Confusion Matrix — Unseen Test | Đường cong Precision–Recall |
|---|---|---|
| ![Confusion Matrix Official Test](reports/figures/08_confusion_matrix_official.png) | ![Confusion Matrix Unseen Test](reports/figures/09_confusion_matrix_unseen.png) | ![Precision-Recall Curves](reports/figures/10_precision_recall_curves.png) |

---

## 11. Giải thích mô hình được lựa chọn

- **Mô hình chính (`models/best_model.joblib`):** **`Char_wb TF-IDF (3,5) + LinearSVC`**, được lựa chọn dựa hoàn toàn trên kết quả **Unseen CV (5 folds)** trước khi xem tập Test và được huấn luyện trên `train_dedup.csv` (`2.061` mẫu, `20.771` đặc trưng).
- **Lý do phù hợp với bài toán SMS tiếng Việt:**
  - `char_wb` n-gram độ dài `3–5` xử lý hiệu quả đặc thù SMS tiếng Việt vốn pha trộn giữa tin nhắn có dấu, không dấu, viết tắt và các biến thể từ khóa lách bộ lọc.
  - `LinearSVC` tạo siêu phẳng phân tách tốt trong không gian thưa chiều cao, đạt đồng thời `F1 (1)` và `Macro F1` cao nhất trên cả CV lẫn Test ở cả hai hướng đánh giá.
- **Cách hiểu `Decision Score` trên ứng dụng:**
  - `LinearSVC.decision_function()` trả về **điểm quyết định có dấu**. Dấu của điểm xác định phía phân loại: `≥ 0` thuộc nhóm *Có dấu hiệu đáng ngờ*, `< 0` thuộc nhóm *Chưa phát hiện dấu hiệu đáng ngờ*.
  - Độ lớn tuyệt đối `|score|` được dùng để chia điểm thành các nhóm tham khảo: `< 0.30` (*Gần ranh giới theo thang điểm mô hình*), `0.30–0.80` (*Cách ranh giới ở mức vừa*), `≥ 0.80` (*Xa ranh giới theo thang điểm mô hình*).
  - `Decision Score` không phải xác suất và cũng không phải khoảng cách hình học đã chuẩn hóa. Các ngưỡng trên được quan sát từ thực nghiệm Unseen Test, không bảo đảm tỷ lệ chính xác tương ứng cho tin nhắn mới.

### Bổ sung ở v2: Risk Analyzer & Thử nghiệm `FeatureUnion`

- **Lý do giữ mô hình baseline (không thay bằng `FeatureUnion`):** Trong thí nghiệm bổ sung bằng `StratifiedGroupKFold` (5 folds) trên `train_dedup.csv` ([model_experiment_combined.csv](reports/metrics/model_experiment_combined.csv)), `FeatureUnion (Word+Char_wb) + LinearSVC` đạt `CV F1 (1) = 0.9411` và `Macro F1 = 0.9584`, thấp hơn nhẹ so với baseline `Char_wb TF-IDF (3,5) + LinearSVC` (`CV F1 (1) = 0.9460`, `Macro F1 = 0.9619`), đồng thời cả hai đều chỉ bắt được `3/10` ca tin nhắn hỗn hợp khi dùng ML thuần. Vì vậy dự án giữ nguyên `models/best_model.joblib` là baseline đã kiểm chứng.
- **Cách hoạt động của `Risk Analyzer` (`src/risk_analyzer.py`) và xử lý tin nhắn hỗn hợp:**
  - Phân tích độc lập từng câu/mệnh đề (không làm hỏng số tiền `5.000.000` hay URL), hỗ trợ tiếng Việt có dấu và không dấu, có bộ lọc ngữ cảnh phủ định/khuyến cáo bảo mật (không cảnh báo sai các câu như *"không chia sẻ OTP"*, *"ngân hàng khuyến cáo không cung cấp mật khẩu"*, nhưng vẫn bắt được mệnh đề đe dọa điều kiện như *"nếu không chuyển tiền"*).
  - Bốn nhóm tổ hợp quy tắc: **(A)** yêu cầu chuyển tiền/nộp phí để nhận quà/thưởng (`high`); **(B)** yêu cầu cung cấp thông tin bí mật qua kênh/tình huống khẩn cấp (`high`); **(C)** URL kèm hành vi rủi ro hoặc hành động khẩn cấp (`high`/`medium`, không cảnh báo chỉ vì có URL); **(D)** đe dọa pháp lý/khóa tài khoản/thông báo danh bạ kèm yêu cầu thanh toán (`high`).
  - Với tin nhắn hỗn hợp OTP VCB nối thêm câu *"Chuyển thêm 5.000.000 VND để nhận quà sắp gửi tới có giá trị hàng tỷ đồng."*, mô hình ML dự đoán `label = 0` (`-0.8950`) do phần nội dung hợp lệ lấn át đặc trưng túi n-gram, nhưng `Risk Analyzer` phát hiện Nhóm A (`high`), nên hệ thống hiển thị **`CÓ DẤU HIỆU ĐÁNG NGỜ`** kèm nhãn **`Hai nguồn đánh giá chưa thống nhất`**.
  - Lưu ý: `18/18` ca kiểm thử kịch bản của `Risk Analyzer` (`reports/metrics/risk_analyzer_test_results.csv`) là kiểm thử đơn vị theo kịch bản, **không phải** "Accuracy 100%" trên dữ liệu thực tế; bộ quy tắc không thể phát hiện toàn bộ mọi hình thức lừa đảo.

---

## 12. Hướng dẫn cài đặt môi trường

Yêu cầu **Python 3.12** (khuyến nghị `3.12.3`) trên Windows 10/11 (PowerShell):

```powershell
# 1. Tạo môi trường ảo .venv
python -m venv .venv

# 2. Kích hoạt môi trường ảo
.venv\Scripts\Activate.ps1

# 3. Cài đặt đúng các thư viện đã kiểm thử tương thích
pip install -r requirements.txt
```

---

## 13. Hướng dẫn khởi chạy ứng dụng

Từ thư mục gốc dự án (`SMS-Scam-Detection`), chạy:

```powershell
.venv\Scripts\python.exe -m streamlit run app/app.py
```

Ứng dụng sẽ mở tại địa chỉ cục bộ `http://localhost:8501` (cấu hình trong `.streamlit/config.toml` cố định bind trên `127.0.0.1` và tắt thống kê sử dụng).

*(Tùy chọn) Nếu muốn chạy lại toàn bộ pipeline chuẩn bị dữ liệu và huấn luyện lại mô hình từ đầu:*

```powershell
.venv\Scripts\python.exe -m src.eda
.venv\Scripts\python.exe -m src.prepare_data
.venv\Scripts\python.exe -m src.train
```

---

## 14. Hướng dẫn chạy kiểm thử

Chạy toàn bộ bộ kiểm thử tự động (**`36/36` tests PASS** — gồm tiền xử lý, tính toàn vẹn dữ liệu, lưu/tải Joblib, chống rò rỉ CV, `Risk Analyzer`, tin nhắn hỗn hợp, quyền riêng tư và luồng UI v2 qua `AppTest`):

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

*(Tùy chọn) Chạy lại bộ chẩn đoán tin nhắn hỗn hợp, kiểm thử kịch bản Risk Analyzer và thí nghiệm so sánh `FeatureUnion`:*

```powershell
.venv\Scripts\python.exe -m src.diagnostics_and_experiments
```

---

## 15. Hạn chế của hệ thống và lưu ý an toàn

- **Hạn chế kỹ thuật:**
  - Mô hình có thể gắn nhầm nhãn cảnh báo (**False Positive**) với một số tin nhắn hợp lệ chứa liên kết rút gọn hoặc nhắc lại từ khóa cảnh báo lừa đảo (ví dụ thông báo khuyến cáo của cơ quan chức năng, link tải ứng dụng thương mại điện tử).
  - Mô hình có thể bỏ sót (**False Negative**) các kịch bản lừa đảo mới hoặc tin giả mạo đòi nợ viết theo văn phong hành chính không dấu, hoặc cố tình thay thế ký tự bằng bảng chữ cái khác (như ký tự Hy Lạp).
  - **Hạn chế URL vẫn còn ở phiên bản hiện tại:** nếu có khoảng trắng hoặc xuống dòng ngay sau tiền tố `https://` (ví dụ `https:// \nexample.com`), bộ nhận diện có thể chuẩn hóa tên miền thành `[URL]` nhưng để sót phần giao thức `https://` trong văn bản đã xử lý. Trường hợp này chưa được khắc phục trong v2.
  - Kết quả phân loại chỉ mang tính hỗ trợ tham khảo; **chưa phát hiện dấu hiệu đáng ngờ** không đồng nghĩa tin nhắn chắc chắn an toàn.
- **Cam kết quyền riêng tư & an toàn:**
  - Ứng dụng chạy hoàn toàn cục bộ trên CPU, chỉ bind trên `127.0.0.1`.
  - Không gọi API bên ngoài, không gửi SMS lên dịch vụ bên thứ ba.
  - Không tự động truy cập các đường dẫn (URL) có trong tin nhắn; URL chỉ hiển thị dưới dạng văn bản tĩnh.
  - Không ghi nội dung SMS của người dùng ra CSV, database, file log, cache đĩa hay lưu lịch sử sau khi đóng phiên.
  - Luôn tuân thủ nguyên tắc: không chia sẻ OTP/mật khẩu, không bấm link lạ và tự xác minh qua ứng dụng hoặc tổng đài chính thức.
