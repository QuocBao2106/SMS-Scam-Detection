# Báo cáo Tổng kết Nghiên cứu Dự án: Nhận dạng và Phân loại Tin nhắn SMS Tiếng Việt Có Dấu hiệu Lừa đảo

**Tên tiếng Anh:** Vietnamese SMS Scam Detection Using Machine Learning  
**Ứng dụng triển khai:** SMS Guard – Trợ lý kiểm tra tin nhắn đáng ngờ  

---

## 1. Mục tiêu nghiên cứu

Dự án hướng tới việc xây dựng một quy trình nhận dạng mẫu hoàn chỉnh bằng học máy truyền thống (chạy hoàn toàn trên CPU, không sử dụng Deep Learning/BERT) để phân loại tin nhắn SMS tiếng Việt thành hai lớp:

- **Lớp 0:** Tin nhắn hợp lệ (*Chưa phát hiện dấu hiệu đáng ngờ*).
- **Lớp 1:** Tin nhắn rác hoặc có dấu hiệu lừa đảo (*Có dấu hiệu đáng ngờ*).

Trọng tâm của nghiên cứu là:
1. Kiểm định chặt chẽ chất lượng dữ liệu, phát hiện và xử lý trùng lặp, mâu thuẫn nhãn và rò rỉ dữ liệu giữa tập huấn luyện và tập kiểm thử.
2. Đánh giá công bằng và tách bạch giữa **Official Benchmark** (tập gốc của bộ dữ liệu) và **Unseen Test** (tập đã khử trùng lặp và loại bỏ hoàn toàn các mẫu trùng với tập huấn luyện).
3. Lựa chọn mô hình tốt nhất dựa trên Cross-validation chống rò rỉ và tích hợp vào ứng dụng **SMS Guard** thân thiện, minh bạch và bảo đảm quyền riêng tư.

---

## 2. Bộ dữ liệu sử dụng

- **Nguồn dữ liệu:** [`trannguyenthaituan/vietnamese_sms_dataset`](https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset)
- **Nhóm tác giả:** Tran, Nguyen Thai Tuan; Le, Hoang Khang; Nguyen, Minh Tai; Nguyen, Van Thang; Mai, Hoang Dinh. Theo mục *Citation* trên Dataset Card, nhóm tác giả đề nghị trích dẫn bài báo đồng hành *Vietnamese SMS Dataset with Quality Assurance* trên IEEE Access (2026); thông tin này được ghi nhận theo trích dẫn do nhà phát hành bộ dữ liệu cung cấp.
- **Giấy phép sử dụng:** **CC BY 4.0**.
- **Ba tệp dữ liệu gốc lưu bất biến tại `data/raw/`:**

| Tệp | Số dòng | Số cột | Cột dữ liệu | SHA-256 |
|---|---:|---:|---|---|
| `full_dataset.csv` | 2,991 | 4 | `message_id`, `date`, `message`, `label` | `8a29d50a6335c8938b8beef0a3daf57d276e880244394da453bc656f5a4c7847` |
| `train.csv` | 2,394 | 2 | `message`, `label` | `bf5c34567685fcb9d73e5087289fbc64a196d39fd63d43d027bb68737786da32` |
| `test.csv` | 597 | 2 | `message`, `label` | `166c27e44e90c6648df07c1bf03b7106a909d62d2b5122a727405a3ba8c68391` |

`train.csv` (80.04%) và `test.csv` (19.96%) ghép lại khớp đúng `2,991` mẫu của `full_dataset.csv`; `full_dataset.csv` không được gộp thêm vào quá trình huấn luyện hay đánh giá.

---

## 3. Kết quả Khám phá và Kiểm định Dữ liệu (EDA)

Số liệu trích xuất từ [data_quality_report.json](metrics/data_quality_report.json) và [dataset_summary.csv](metrics/dataset_summary.csv):

1. **Phân bố nhãn (mất cân bằng vừa phải ~73% / ~27%):**
   - `full_dataset.csv`: `2,193` nhãn `0` (`73.32%`), `798` nhãn `1` (`26.68%`).
   - `train.csv`: `1,754` nhãn `0` (`73.27%`), `640` nhãn `1` (`26.73%`).
   - `test.csv`: `439` nhãn `0` (`73.53%`), `158` nhãn `1` (`26.47%`).
2. **Giá trị thiếu và tin nhắn rỗng:** `0` giá trị thiếu hay rỗng ở cột `message` và `label` trên cả 3 tệp (chỉ cột `date` trong `full_dataset.csv` có `15` giá trị thiếu).
3. **Trùng lặp nội bộ trong từng tập:**
   - `full_dataset.csv`: `361` dòng trùng nguyên bản (`393` dòng dư sau chuẩn hóa NFC + chữ thường + khoảng trắng, thuộc `183` nội dung lặp).
   - `train.csv`: `303` dòng trùng nguyên bản (`333` dòng dư sau chuẩn hóa, thuộc `162` nội dung lặp).
   - `test.csv`: `31` dòng trùng nguyên bản (`32` dòng dư sau chuẩn hóa, thuộc `17` nội dung lặp).
4. **Trùng lặp giữa `train.csv` và `test.csv`:**
   - Trùng nguyên bản: `27` văn bản duy nhất (`51` dòng Train, `47` dòng Test = `7.87%` tập Test).
   - Trùng sau chuẩn hóa NFC + chữ thường + khoảng trắng: `28` văn bản duy nhất (`53` dòng Train, `48` dòng Test = `8.04%` tập Test), `0` xung đột nhãn giữa hai tập.
5. **Mâu thuẫn nhãn nội bộ:** `train.csv` có `0` nhóm mâu thuẫn; `test.csv` và `full_dataset.csv` có `1` nhóm (`2` dòng) mang cả hai nhãn `0` và `1` (cùng nội dung thông báo mở khóa thiết bị Ezviz).
6. **Phân bố độ dài & thẻ ẩn danh:**
   - Trên `full_dataset.csv`: độ dài trung vị là `186` ký tự / `34` từ (`mean = 210.81` ký tự). Tin nhắn hợp lệ (`median = 229` ký tự) dài hơn tin lừa đảo (`median = 138.5` ký tự).
   - Dữ liệu gốc đã ẩn danh một phần bằng thẻ viết hoa như `[MONEY]`, `[NUMBER]`, `[TIME]`, `[DATE]`, `[NAME]`, nhưng phần lớn URL vẫn còn nguyên dạng tên miền/link thực tế.

Các biểu đồ EDA chi tiết được lưu tại `reports/figures/01_*.png` đến `04_*.png`.

---

## 4. Phương pháp Tiền xử lý và Hai Bộ Dữ liệu Đánh giá

Module `src/preprocessing.py` tách biệt hai quy trình:
- **`normalize_for_matching()`:** Chỉ chuẩn hóa Unicode `NFC`, chuyển chữ thường và gom khoảng trắng/xuống dòng. Dùng riêng để phát hiện trùng lặp và xung đột nhãn (không thay thế placeholder).
- **`preprocess_sms()`:** Chuẩn hóa Unicode `NFC`, gom khoảng trắng, bảo vệ placeholder viết hoa sẵn có (`[MONEY]`, `[NUMBER]`, `[TB]`, `[QC]`, ...), chuẩn hóa thực thể theo thứ tự ưu tiên (`URL → [URL]`, tiền tệ → `[MONEY]`, ngày tháng chắc chắn → `[DATE]`, giờ chắc chắn → `[TIME]`, SĐT Việt Nam / tổng đài `1800–1900` / dãy ≥ 6 chữ số → `[NUMBER]`), giữ nguyên dấu tiếng Việt và các số ngắn có nghĩa (`198`, `191`, `ST30K`, `3GB`, `20%`, `24h`). Trên bộ Official, `preprocess_sms()` đã chuẩn hóa mới thêm `1,574` `[URL]`, `241` `[NUMBER]`, `107` `[DATE]`, `30` `[TIME]` và `9` `[MONEY]`.

Từ dữ liệu gốc, `src/prepare_data.py` tạo 2 bộ đánh giá độc lập trong `data/processed/` (thống kê tại [preprocessing_report.json](metrics/preprocessing_report.json)):

| Hướng đánh giá | Tệp dữ liệu | Số mẫu | Nhãn `0` | Nhãn `1` | Xử lý áp dụng |
|---|---|---:|---:|---:|---|
| **Official Benchmark** | `train_official.csv` | 2,394 | 1,754 (73.27%) | 640 (26.73%) | Giữ nguyên số dòng & nhãn gốc |
| **Official Benchmark** | `test_official.csv` | 597 | 439 (73.53%) | 158 (26.47%) | Giữ nguyên số dòng & nhãn gốc |
| **Unseen Test** | `train_dedup.csv` | 2,061 | 1,463 (70.98%) | 598 (29.02%) | Loại `333` dòng trùng nội bộ |
| **Unseen Test** | `test_unseen.csv` | 536 | 424 (79.10%) | 112 (20.90%) | Loại `2` dòng mâu thuẫn nhãn, `31` trùng nội bộ, `28` trùng Train |

Xác minh sau xử lý: số mẫu trùng giữa `train_dedup.csv` và `test_unseen.csv` bằng **`0`**; số dòng rỗng sau tiền xử lý bằng **`0`**.

---

## 5. Sáu Cấu hình Thí nghiệm và Quy trình Cross-Validation

- **Pipeline thống nhất:** `Pipeline([("tfidf", TfidfVectorizer(..., preprocessor=preprocess_sms)), ("clf", classifier)])` nhận trực tiếp văn bản SMS gốc (`message`).
- **Hai cấu hình TF-IDF** (`min_df=2`, `sublinear_tf=True`):
  - `Word TF-IDF`: `analyzer='word'`, `ngram_range=(1, 2)`
  - `Char_wb TF-IDF`: `analyzer='char_wb'`, `ngram_range=(3, 5)`
- **Ba thuật toán baseline:** `MultinomialNB(alpha=1.0)`, `LogisticRegression(max_iter=2000, random_state=42)`, `LinearSVC(C=1.0, random_state=42)`.
- **Phòng tránh rò rỉ dữ liệu:** Sử dụng `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` với `groups = normalize_for_matching(message)`. Toàn bộ TF-IDF chỉ `fit` trên tập train của từng fold; kiểm tra khẳng định `0` nhóm trùng lặp giữa train và validation ở mọi fold.

---

## 6. Kết quả Cross-Validation (5 folds)

### Hướng A — Official CV (`train_official.csv`, `2,394` mẫu, `2,061` nhóm)

| Mô hình | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro F1 | Weighted F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Char_wb TF-IDF (3,5) + LinearSVC** | **0.9741** | 0.9452 | **0.9594** | **0.9520** | **0.9671** | **0.9742** | **0.9842** | **0.9937** |
| Char_wb TF-IDF (3,5) + LogisticRegression | 0.9678 | 0.9450 | 0.9344 | 0.9396 | 0.9588 | 0.9678 | 0.9794 | 0.9918 |
| Word TF-IDF (1,2) + LinearSVC | 0.9662 | 0.9341 | 0.9406 | 0.9370 | 0.9569 | 0.9662 | 0.9827 | 0.9928 |
| Word TF-IDF (1,2) + LogisticRegression | 0.9574 | **0.9623** | 0.8750 | 0.9161 | 0.9438 | 0.9566 | 0.9816 | 0.9928 |
| Word TF-IDF (1,2) + MultinomialNB | 0.9119 | 0.9243 | 0.7313 | 0.8156 | 0.8789 | 0.9083 | 0.9400 | 0.9759 |
| Char_wb TF-IDF (3,5) + MultinomialNB | 0.9023 | 0.9095 | 0.7063 | 0.7938 | 0.8649 | 0.8979 | 0.9249 | 0.9690 |

### Hướng B — Unseen CV (`train_dedup.csv`, `2,061` mẫu, `2,061` nhóm)

| Mô hình | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro F1 | Weighted F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Char_wb TF-IDF (3,5) + LinearSVC** | **0.9685** | 0.9393 | **0.9532** | **0.9460** | **0.9619** | **0.9685** | **0.9845** | **0.9932** |
| Char_wb TF-IDF (3,5) + LogisticRegression | 0.9675 | 0.9464 | 0.9415 | 0.9437 | 0.9604 | 0.9675 | 0.9805 | 0.9908 |
| Word TF-IDF (1,2) + LinearSVC | 0.9602 | 0.9320 | 0.9314 | 0.9314 | 0.9517 | 0.9602 | 0.9819 | 0.9917 |
| Word TF-IDF (1,2) + LogisticRegression | 0.9500 | **0.9563** | 0.8679 | 0.9095 | 0.9375 | 0.9492 | 0.9813 | 0.9917 |
| Word TF-IDF (1,2) + MultinomialNB | 0.9049 | 0.9367 | 0.7207 | 0.8142 | 0.8751 | 0.9007 | 0.9458 | 0.9761 |
| Char_wb TF-IDF (3,5) + MultinomialNB | 0.8918 | 0.9279 | 0.6805 | 0.7847 | 0.8562 | 0.8862 | 0.9299 | 0.9684 |

---

## 7. Kết quả Đánh giá trên Hai Tập Test Độc lập

### Hướng A — Official Test (`test_official.csv`, `597` mẫu)

| Mô hình | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro F1 | Weighted F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Char_wb TF-IDF (3,5) + LinearSVC** | **0.9414** | 0.8555 | 0.9367 | **0.8943** | **0.9269** | **0.9422** | 0.9581 | 0.9823 |
| Word TF-IDF (1,2) + LinearSVC | 0.9296 | 0.8187 | **0.9430** | 0.8765 | 0.9136 | 0.9311 | **0.9599** | **0.9837** |
| Char_wb TF-IDF (3,5) + LogisticRegression | 0.9246 | 0.8304 | 0.8987 | 0.8632 | 0.9056 | 0.9255 | 0.9357 | 0.9737 |
| Word TF-IDF (1,2) + LogisticRegression | 0.9229 | **0.8590** | 0.8481 | 0.8535 | 0.9006 | 0.9228 | 0.9496 | 0.9791 |
| Word TF-IDF (1,2) + MultinomialNB | 0.8995 | 0.8224 | 0.7911 | 0.8065 | 0.8693 | 0.8989 | 0.9131 | 0.9597 |
| Char_wb TF-IDF (3,5) + MultinomialNB | 0.8593 | 0.7803 | 0.6519 | 0.7103 | 0.8087 | 0.8550 | 0.8599 | 0.9326 |

### Hướng B — Unseen Test (`test_unseen.csv`, `536` mẫu)

| Mô hình | Accuracy | Precision (1) | Recall (1) | F1 (1) | Macro F1 | Weighted F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Char_wb TF-IDF (3,5) + LinearSVC** | **0.9347** | 0.8031 | 0.9107 | **0.8536** | **0.9058** | **0.9362** | 0.9326 | 0.9772 |
| Word TF-IDF (1,2) + LinearSVC | 0.9235 | 0.7630 | **0.9196** | 0.8340 | 0.8922 | 0.9260 | **0.9331** | **0.9778** |
| Char_wb TF-IDF (3,5) + LogisticRegression | 0.9142 | 0.7619 | 0.8571 | 0.8067 | 0.8758 | 0.9160 | 0.8989 | 0.9662 |
| Word TF-IDF (1,2) + LogisticRegression | 0.9123 | **0.8037** | 0.7679 | 0.7854 | 0.8651 | 0.9116 | 0.9136 | 0.9723 |
| Word TF-IDF (1,2) + MultinomialNB | 0.8993 | 0.7959 | 0.6964 | 0.7429 | 0.8401 | 0.8967 | 0.8546 | 0.9489 |
| Char_wb TF-IDF (3,5) + MultinomialNB | 0.8675 | 0.7595 | 0.5357 | 0.6283 | 0.7738 | 0.8586 | 0.7890 | 0.9200 |

Nhận xét quan trọng: Khi loại bỏ `48` dòng Test trùng với Train (phần lớn là các tin lừa đảo lặp lại), `F1 (1)` của mô hình tốt nhất giảm thực chất từ `0.8943` (Official Test) xuống `0.8536` (Unseen Test). Điều này khẳng định việc thiết kế song song hướng đánh giá **Unseen Test** giúp tránh đánh giá quá lạc quan do rò rỉ trùng lặp.

---

## 8. Confusion Matrix của Mô hình Tốt nhất

- **Official Test (`597` mẫu — [08_confusion_matrix_official.png](figures/08_confusion_matrix_official.png)):**
  - `TN = 414` (`94.3%` lớp 0), `FP = 25` (`5.7%` lớp 0)
  - `FN = 10` (`6.3%` lớp 1), `TP = 148` (`93.7%` lớp 1)
- **Unseen Test (`536` mẫu — [09_confusion_matrix_unseen.png](figures/09_confusion_matrix_unseen.png)):**
  - `TN = 399` (`94.1%` lớp 0), `FP = 25` (`5.9%` lớp 0)
  - `FN = 10` (`8.9%` lớp 1), `TP = 102` (`91.1%` lớp 1)

---

## 9. Mô hình được Lựa chọn

- **Cấu hình được chọn:** `Char_wb TF-IDF (3,5) + LinearSVC` lưu tại `models/best_model.joblib`, huấn luyện trên `train_dedup.csv` (`2,061` mẫu, `20,771` đặc trưng).
- **Lý do lựa chọn:** Đạt điểm cao nhất trên Unseen CV ở cả `F1 (1) = 0.9460` và `Macro F1 = 0.9619` (và giữ vị trí số 1 trên cả hai tập Test). N-gram ký tự `(3, 5)` bắt tốt cấu trúc hình thái tiếng Việt có dấu lẫn không dấu và biến thể lách từ khóa mà không cần bộ tách từ phức tạp.
- **Đặc điểm `decision_function` trên Unseen Test:** Giá trị điểm quyết định có dấu nằm trong khoảng `[-2.136, +1.405]`. Phân tích thực nghiệm cho thấy tỷ lệ dự đoán sai đạt `35.0%` ở nhóm điểm có độ lớn nhỏ (`|score| < 0.30`, `n=60`), `6.6%` ở nhóm vừa (`0.30 ≤ |score| < 0.80`, `n=151`), và `1.2%` ở nhóm điểm có độ lớn lớn (`|score| ≥ 0.80`, `n=325`). Các nhóm này là cách diễn giải tham khảo theo thang điểm của mô hình trên Unseen Test, không phải xác suất hoặc khoảng cách hình học đã chuẩn hóa và không bảo đảm tỷ lệ chính xác tương ứng cho SMS mới.

---

## 10. Phân tích Lỗi (False Positive & False Negative trên Unseen Test)

Từ [preprocessing_error_analysis.csv](metrics/preprocessing_error_analysis.csv) (`35` lỗi trên `536` mẫu Unseen Test):

1. **False Negative (`10` mẫu — lừa đảo bị bỏ sót):**
   - Nhóm tin **giả mạo đòi nợ / hù dọa pháp lý** viết không dấu theo văn phong trang trọng (`AN NINH NGAN HANG`, `PHONG PHAP LY tu UBND BEN TRE`, `CANH CAO LAN CUOI`, `PHONG DIEU TRA TIN DUNG`), có mẫu chèn ký tự Hy Lạp (`ΝΟ XAU`).
   - Một vài tin **cá độ / tặng thưởng** chứa tên miền mới (`Qh88-vip.biz`, `v8abwc.com/0xe`, `a8858.com/index?id=[NUMBER]`) và `1` tin `[QC]` vay tiêu dùng gắn nhãn `1`.
2. **False Positive (`25` mẫu — nhãn gốc `0` bị dự đoán thành `1`):**
   - **Nhiễu nhãn trong dữ liệu gốc:** Một số mẫu được gán nhãn `0` trong tập dữ liệu gốc nhưng nội dung mang dấu hiệu đáng ngờ/giả mạo rõ rệt (ví dụ `vletcombank.com`, `techcombank.shop/com.vn`, quảng cáo casino `pkwin`, `fg68888.com`).
   - **Tin hợp lệ chứa link hoặc từ khóa nhạy cảm:** Thông báo khuyến cáo phòng chống lừa đảo của Công an TP.HCM (nhắc tới *"lừa đảo"*, *"chuyển tiền"*, *"link"*), tin tải app (`Tiki`, `Ahamove`, `VinID`, `Cốc Cốc`, `Telegram`), theo dõi đơn hàng (`Be`) và vài tin giao hàng ngắn.
   - **Trường hợp biên tiền xử lý URL (vẫn còn ở v2):** Một số ít tin có dấu xuống dòng hoặc khoảng trắng ngay sau `https://` (ví dụ `https:// \ntechcombank.shop/com.vn`), khiến sau bước gom khoảng trắng còn sót tiền tố `https:// ` trước `[URL]`. Đã đối chiếu với regex trong `src/preprocessing.py`; giới hạn này chưa được khắc phục.

---

## 11. Ưu điểm, Hạn chế và Hướng phát triển

- **Ưu điểm:** Nhẹ, tốc độ huấn luyện và suy luận cực nhanh trên CPU; Pipeline khép kín chống rò rỉ dữ liệu; đánh giá tách bạch giữa Official Benchmark và Unseen Test; giao diện **SMS Guard** trực quan, được thiết kế xử lý cục bộ và không gửi nội dung SMS tới dịch vụ bên ngoài trong quy trình kiểm tra đã rà soát.
- **Hạn chế:** Khó phân biệt tuyệt đối các tin hợp lệ có chứa link rút gọn thương mại với tin lừa đảo nếu chỉ dựa vào nội dung văn bản ngắn; nhạy với văn phong hành chính giả mạo không dấu hoặc ký tự thay thế khác bảng mã (homoglyph).
- **Hướng phát triển tương lai:** Bổ sung danh sách kiểm tra tên miền chính thức của ngân hàng/nhà mạng Việt Nam (theo danh mục tĩnh cục bộ, không gọi mạng), chuẩn hóa các ký tự homoglyph phổ biến (như Hy Lạp/Cyrillic giống chữ Latin), xử lý dấu xuống dòng ngay sau `https://`, và tiếp tục mở rộng dữ liệu SMS hợp lệ đa dạng hơn từ các ngân hàng/ứng dụng giao hàng.

---

## 12. Nâng cấp Phiên bản SMS Guard v2 (Giao diện hai cột & Xử lý tin nhắn hỗn hợp)

Phần này ghi nhận đợt nâng cấp bổ sung cho **SMS Guard v2** mà **không thay đổi hoặc xóa** bất kỳ số liệu nghiên cứu nào ở các chương 1–11.

### 12.1. Hạn chế của phiên bản v1

1. **Hạn chế giao diện:** Bố cục một cột hẹp (`max-width: 820px`) xếp ô nhập và kết quả theo chiều dọc nên trên màn hình laptop phổ thông (`1366×768` / `1280×800`), người dùng phải cuộn trang mới xem được kết quả nhận dạng; header chiếm nhiều chiều cao.
2. **Hạn chế nhận dạng tin nhắn hỗn hợp:** Khi người dùng ghép một câu lừa đảo ngắn vào một tin nhắn OTP/ngân hàng hợp lệ dài (ví dụ tin OTP VCB nối thêm *"Chuyển thêm 5.000.000 VND để nhận quà sắp gửi tới có giá trị hàng tỷ đồng."*), mô hình `Char_wb TF-IDF (3,5) + LinearSVC` dự đoán toàn bộ tin nhắn là lớp `0` (hợp lệ).

### 12.2. Kết quả chẩn đoán 16 kịch bản tin nhắn hỗn hợp

Chi tiết lưu tại [mixed_message_diagnostics.csv](metrics/mixed_message_diagnostics.csv):

| Mã ca | Nhóm kịch bản | ML (`label` / `score`) | Risk Analyzer | Trạng thái tổng hợp v2 |
|---|---|---:|---|---|
| `A_otp_valid` | A - OTP hợp lệ gốc | `0` (`-1.196496`) | `none` | `CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ` |
| `B_scam_tail_only` | B - Chỉ câu đáng ngờ | `1` (`+0.429305`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` |
| `C_otp_plus_scam_end` | C - Hỗn hợp (cuối) | `0` (`-0.895033`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` *(chưa thống nhất)* |
| `D_scam_start_plus_otp` | D - Hỗn hợp (đầu) | `0` (`-0.895033`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` *(chưa thống nhất)* |
| `E_scam_middle_otp` | E - Hỗn hợp (giữa) | `0` (`-0.895033`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` *(chưa thống nhất)* |
| `F1_scam_tail_no_accent` | F - Không dấu (câu đáng ngờ) | `0` (`-0.124432`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` *(chưa thống nhất)* |
| `F2_otp_plus_scam_no_accent` | F - Không dấu (hỗn hợp) | `0` (`-1.156464`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` *(chưa thống nhất)* |
| `G1_transfer_reward_variant` | G - Chuyển khoản nhận thưởng | `0` (`-0.559568`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` *(chưa thống nhất)* |
| `G2_pay_fee_gift_variant` | G - Nộp phí nhận quà | `0` (`-0.849255`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` *(chưa thống nhất)* |
| `G3_payment_fee_bonus_variant` | G - Thanh toán phí nhận thưởng | `1` (`+0.554066`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` |
| `G4_send_money_activate_gift` | G - Gửi tiền kích hoạt quà | `1` (`+0.754242`) | `high` (`transfer_for_reward`) | `CÓ DẤU HIỆU ĐÁNG NGỜ` |
| `L1_transfer_success` | Hợp lệ - Chuyển khoản thành công | `0` (`-0.174989`) | `none` | `CẦN KIỂM TRA THÊM` *(gần biên)* |
| `L2_no_share_otp_advisory` | Hợp lệ - Khuyến cáo OTP | `0` (`-0.483929`) | `none` | `CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ` |
| `L3_data_package_register` | Hợp lệ - Đăng ký gói cước | `0` (`-0.467651`) | `none` | `CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ` |
| `L4_bill_payment_success` | Hợp lệ - Thanh toán thành công | `1` (`+0.156769`) | `none` | `CÓ DẤU HIỆU ĐÁNG NGỜ` *(gần biên)* |
| `L5_normal_transaction_alert` | Hợp lệ - Biến động số dư | `0` (`-0.966048`) | `none` | `CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ` |

**Nguyên nhân kỹ thuật:** Ba trường hợp **C (cuối), D (đầu) và E (giữa)** cho **đúng cùng một giá trị `Decision Score = -0.895033`**. Điều này chứng minh lỗi xảy ra không phải do bước tiền xử lý hay vị trí đặt câu, mà do bản chất biểu diễn túi n-gram của `TF-IDF + LinearSVC`: phần văn bản OTP hợp lệ dài (`-1.1965`) chiếm đa số đặc trưng nên lấn át hoàn toàn tín hiệu của câu yêu cầu chuyển tiền nhận quà ngắn (`+0.4293`).

### 12.3. Kiến trúc Risk Analyzer & 4 nhóm dấu hiệu rủi ro

Module độc lập `src/risk_analyzer.py` bổ sung lớp rà soát tổ hợp ngữ cảnh theo từng câu/mệnh đề (không làm thay đổi `preprocess_sms()`, không gọi mạng, không ghi log):
- **Xử lý câu & hỗ trợ có dấu/không dấu:** Tách mệnh đề tại `!`, `?`, `\n`, hoặc `. ` (không cắt hỏng `5.000.000` hay URL), chuẩn hóa bản sao bỏ dấu chỉ để khớp quy tắc.
- **Bộ lọc phủ định / khuyến cáo bảo mật:** Không cảnh báo sai các câu như *"không chia sẻ OTP"*, *"ngân hàng khuyến cáo không cung cấp mật khẩu"*, *"công an khuyến cáo không gọi điện..."*; đồng thời loại trừ các câu đe dọa điều kiện (như *"nếu không chuyển tiền hôm nay"*) khỏi bộ lọc phủ định để tránh bỏ sót đòi nợ.
- **Bốn nhóm dấu hiệu rủi ro:**
  1. **Nhóm A (`transfer_for_reward` — `high`):** tổ hợp yêu cầu chuyển tiền/nộp phí/thanh toán phí/gửi tiền để nhận quà, tiền thưởng hoặc kích hoạt phần quà.
  2. **Nhóm B (`secret_info_request` — `high`):** yêu cầu đọc, gửi, nhập hoặc cung cấp OTP, mật khẩu, mã PIN, thông tin thẻ qua kênh hoặc tình huống khẩn cấp.
  3. **Nhóm C (`url_with_action_combo` — `high`/`medium`):** URL đi kèm ngữ cảnh rủi ro (tài khoản bị khóa, trúng thưởng, đóng phí, đăng nhập xác minh) hoặc lời kêu gọi thao tác gấp (không cảnh báo chỉ vì có URL).
  4. **Nhóm D (`threat_with_payment` — `high`):** đe dọa pháp lý/công an/khóa tài khoản/thông báo danh bạ đi kèm yêu cầu thanh toán gấp hoặc chuyển tiền.
- **Cơ chế tổng hợp 3 trạng thái minh bạch (`src/predictor.py`):** Tách bạch hoàn toàn kết quả riêng của **Mô hình học máy** và **Risk Analyzer**, tổng hợp thành `CÓ DẤU HIỆU ĐÁNG NGỜ` (đỏ), `CẦN KIỂM TRA THÊM` (vàng cam), `CHƯA PHÁT HIỆN DẤU HIỆU ĐÁNG NGỜ` (xanh lá). Khi hai nguồn chưa thống nhất, giao diện hiển thị rõ nhãn **`Hai nguồn đánh giá chưa thống nhất`** và giữ nguyên kết quả dự đoán của mô hình học máy.

### 12.4. Kết quả kiểm thử Risk Analyzer (`risk_analyzer_test_results.csv`)

- **Kết quả kiểm thử kịch bản:** `18 / 18` ca kiểm thử PASS (gồm `10` ca dương tính thuộc Nhóm A–D cả có dấu và không dấu, và `8` ca âm tính hợp lệ như *"Chuyển khoản thành công"*, *"Không chia sẻ OTP"*, *"Ngân hàng khuyến cáo không cung cấp mật khẩu"*, khuyến cáo công an, thông báo Viettel có URL, gói cước, thanh toán thành công, đầu tin OTP).
- **Lưu ý phân biệt đánh giá:** Con số `18/18` là kết quả của **bộ ca kiểm thử đơn vị do nhóm thiết kế cho các quy tắc ngữ cảnh** — **không phải** "Accuracy 100%" trên dữ liệu thực tế và không đồng nghĩa hệ thống có khả năng phát hiện toàn bộ các tin nhắn SMS lừa đảo ngoài đời. Đánh giá tổng quát hóa của mô hình học máy vẫn căn cứ trên các bảng Cross-validation, Official Test (`F1 (1) = 0.8943`) và Unseen Test (`F1 (1) = 0.8536`) ở các chương 6–7.

### 12.5. Thí nghiệm `FeatureUnion (Word + Char_wb) + LinearSVC` & Lý do giữ baseline

Thực nghiệm so sánh trên `train_dedup.csv` (`2,061` mẫu) bằng `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` (chi tiết tại [model_experiment_combined.csv](metrics/model_experiment_combined.csv)):

| Cấu hình mô hình | CV F1 (1) | CV Recall (1) | CV Macro F1 | CV PR-AUC | Unseen Test F1 (1) | Unseen Test Macro F1 | Ca hỗn hợp (ML) | Kiểm soát hợp lệ (ML) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline: Char_wb TF-IDF (3,5) + LinearSVC** | **0.9460** | **0.9532** | **0.9619** | **0.9845** | **0.8536** | **0.9058** | 3/10 | 5/6 |
| Baseline: Word TF-IDF (1,2) + LinearSVC | 0.9314 | 0.9314 | 0.9517 | 0.9819 | 0.8340 | 0.8922 | 3/10 | 6/6 |
| Candidate: FeatureUnion (Word+Char_wb) + LinearSVC | 0.9411 | 0.9482 | 0.9584 | 0.9833 | 0.8477 | 0.9016 | 3/10 | 6/6 |

**Quyết định:** Cấu hình `FeatureUnion` giảm nhẹ so với baseline trên mọi thước đo Cross-validation (`CV F1 (1)`, `CV Recall (1)`, `CV Macro F1`, `CV PR-AUC`) và **không** cải thiện khả năng phát hiện tin nhắn hỗn hợp khi chỉ dùng ML thuần (cùng dừng ở `3/10`). Do đó dự án giữ nguyên mô hình chính `models/best_model.joblib` là baseline `Char_wb TF-IDF (3,5) + LinearSVC`.

### 12.6. Kết quả kiểm thử toàn dự án, giao diện v2 và hạn chế còn tồn tại

- **Kiểm thử tự động:** `36 / 36` tests PASS (`python -m unittest discover -s tests -v`), bổ sung thêm [tests/test_risk_analyzer.py](../tests/test_risk_analyzer.py) và mở rộng [tests/test_app_helpers.py](../tests/test_app_helpers.py) cho giao diện v2, tin nhắn hỗn hợp, quyền riêng tư và không tải CDN ngoài.
- **Giao diện SMS Guard v2:** Xác minh trực quan trên `1366×768` và `1280×800` (`allPrimaryVisible: True`, không phải cuộn để xem kết quả), trên mobile `390×844` (`stackedVertically: True`, `0px` tràn ngang), `urlAnchors: 0`, `externalAssets: []`:
  - [sms_guard_v2_desktop.png](figures/sms_guard_v2_desktop.png)
  - [sms_guard_v2_suspicious.png](figures/sms_guard_v2_suspicious.png)
  - [sms_guard_v2_mixed_message.png](figures/sms_guard_v2_mixed_message.png)
  - [sms_guard_v2_mobile.png](figures/sms_guard_v2_mobile.png)
- **Hạn chế còn tồn tại:**
  - Bộ quy tắc ngữ cảnh `Risk Analyzer` chỉ bao phủ 4 nhóm tổ hợp phổ biến và không thể bắt hết mọi biến thể diễn đạt lừa đảo mới ngoài kịch bản.
  - Ở lớp mô hình ML thuần, một số tin hợp lệ ngắn như `L4_bill_payment_success` (`+0.1568`) hoặc `L1_transfer_success` (`-0.1750`) vẫn có điểm số sát ranh giới quyết định (khiến kết quả tổng hợp có thể báo cần kiểm tra hoặc cảnh báo thận trọng).
  - Hệ thống chưa kiểm tra uy tín tên miền trực tuyến (do yêu cầu bảo mật quyền riêng tư và không gửi request ra ngoài).
