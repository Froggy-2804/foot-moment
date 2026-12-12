# foot-moment

Tìm ảnh khoảnh khắc bóng đá từ truy vấn tiếng Anh. Dự án so sánh bốn pipeline trên cùng một bộ 50 ảnh tĩnh.
Repo Github: https://github.com/Froggy-2804/foot-moment

## Các pipeline tìm kiếm

| Pipeline | Dữ liệu so khớp | Cách xếp hạng |
| --- | --- | --- |
| Cross-modal (`cross_modal`) | Truy vấn và ảnh | [SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-256) mã hóa ảnh và văn bản trong cùng không gian. Vector ảnh lưu trong `data/siglip2-index.npz`; khi tìm chỉ mã hóa truy vấn và xếp theo độ tương đồng cosine. |
| Keyword (`keyword`) | Truy vấn và caption BLIP | BM25 khớp từ đơn và cặp từ liền nhau, không phân biệt hoa thường. Ảnh không chia sẻ từ hoặc cặp từ với truy vấn không được xếp hạng, nên có thể trả ít hơn 5 ảnh. |
| Dense vector (`dense`) | Truy vấn và cùng bộ caption BLIP | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) mã hóa văn bản thành vector 384 chiều và xếp hạng theo cosine. Không cần trùng từ, nhưng pipeline không xem ảnh trực tiếp. |
| Cross + Dense (`cross_dense`) | Hai bảng xếp hạng từ Cross-modal và Dense | Reciprocal Rank Fusion (RRF) cộng `1 / (rank_offset + hạng)` từ mỗi bảng, với hạng bắt đầu từ 1 và `rank_offset` mặc định là 10. Gộp hai bảng đầy đủ rồi mới cắt top 5; không dùng BM25. |

Keyword và Dense là đối chứng trên **cùng caption**: khác nhau ở cách khớp từ hay ngữ nghĩa, không khác nguồn dữ liệu. Cross-modal không đọc caption. Các pipeline phá hòa điểm theo mã ảnh.

## Dataset và cách lấy

Bộ tìm kiếm gồm **50 ảnh JPEG trong 25 nhóm tình huống**, mỗi nhóm hai ảnh. Ví dụ: thủ môn cản phá, phạt góc, thẻ vàng, thay người và ăn mừng. `collection_group` dùng để kiểm kê, không phải nhãn đúng/sai của truy vấn. [31 ảnh dự phòng](data/reserve/manifest.jsonl) không được lập chỉ mục tìm kiếm hoặc tính trong benchmark.

- **Nguồn:** 49 ảnh từ Wikimedia Commons; `F081` lấy từ [bài đăng OneFootball trên Instagram](https://www.instagram.com/p/DNEQpzbSBVy/). [Manifest](data/manifest.jsonl) ghi mã ảnh, đường dẫn, trang nguồn, tác giả, giấy phép, cách xử lý và SHA-256 của từng JPEG. Xem toàn bộ bộ ảnh qua [contact sheet](data/contact-sheet.jpg).
- **Dùng bộ có sẵn:** ảnh đã nằm trong [`data/images/`](data/images/), không cần tải dataset riêng. Giữ nguyên các JPEG và mã `image_id` để tái lập kết quả.
- **Lấy lại từ nguồn:** mở `source_url` trong manifest để kiểm tra ảnh và giấy phép; dùng `download_url` hoặc `source_image_url` khi có. Đối chiếu `processing` để dùng đúng khung hình, kích thước và định dạng JPEG. Tải hoặc mã hóa lại có thể đổi byte; lệnh dựng chỉ mục kiểm tra SHA-256, nên ảnh tải lại không mặc nhiên thay thế được bản trong repo.

`F081` chưa xác minh tác giả gốc hoặc quyền sử dụng; không dùng ảnh này khi phát hành lại dataset nếu chưa có quyền.

## Back-end

Yêu cầu Python 3.13. Từ thư mục gốc, chạy trong PowerShell (bỏ qua dòng tạo `.venv` nếu đã có):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m backend.build_index
.\.venv\Scripts\python.exe -m uvicorn backend.main:app
```

### Tạo mô tả ảnh bằng BLIP

Từ thư mục gốc, sau khi cài dependency backend:

```powershell
.\.venv\Scripts\python.exe -m backend.generate_captions
```

Lệnh dùng [BLIP Image Captioning Base](https://huggingface.co/Salesforce/blip-image-captioning-base) để tạo mô tả tiếng Anh cho 50 ảnh trong manifest. Lần đầu tải khoảng 990 MB; lệnh tự dùng CUDA nếu có. Khi tạo đủ caption, lệnh thay `data/captions.jsonl`, bộ mô tả dùng chung của API và benchmark. Khởi động lại API và chạy lại benchmark để nạp kết quả mới; không cần lập lại chỉ mục SigLIP 2.

## Benchmark

Tab **Benchmark** hiển thị lần đo đã lưu, không chạy lại mô hình khi mở. [Bộ 10 câu Q01–Q10](data/benchmark/queries.json) được chọn để làm rõ khác biệt giữa các pipeline, không phải tập kiểm định độc lập. Nhãn ảnh đúng dựa trên ảnh và nguồn ảnh.

Bảng tổng hợp lấy trung bình theo truy vấn:

- **Hit@5:** tỷ lệ câu có ít nhất một ảnh đúng trong top 5.
- **Precision@5:** số ảnh đúng trong top 5 chia cho 5, kể cả khi pipeline trả ít hơn 5 ảnh.
- **Recall@5:** số ảnh đúng trong top 5 chia cho tổng số ảnh đúng của câu.
- **MRR:** trung bình nghịch đảo hạng của ảnh đúng đầu tiên trên toàn danh sách; câu không có ảnh đúng được tính 0.

Ô **Truy vấn benchmark** trên trang tìm ảnh và phần **Per Query Breakdown** đều dùng đúng 10 câu này.

### Kết quả đã lưu

Kết quả từ [báo cáo benchmark](data/benchmark/report.json), đo trên CPU với 50 ảnh và 10 truy vấn:

| Pipeline | Hit@5 | Precision@5 | Recall@5 | MRR | Trung bình (ms) | Trung vị (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross-modal | 9/10 | 22% | 85% | **0,7112** | 640,38 | 363,92 | 3190,70 |
| Keyword | 2/10 | 4% | 15% | 0,0948 | 0,18 | 0,20 | 0,36 |
| Dense vector | 5/10 | 10% | 40% | 0,3645 | 47,11 | 32,08 | 95,42 |
| Cross + Dense | **10/10** | 22% | **90%** | 0,6583 | 619,00 | 402,88 | 2203,12 |

Cross + Dense đưa ảnh đúng cho **Q01 — Cristiano Ronaldo** từ hạng 35 lên hạng 4, nên có thêm một câu đạt top 5 so với Cross-modal. Nhưng Cross-modal có MRR cao hơn: với **Q03 — thẻ đỏ**, ảnh đúng đứng đầu ở Cross-modal và xuống hạng 3 sau khi gộp. Thời gian trên là của lần đo đã lưu, không phải cam kết độ trễ.

### Chạy lại benchmark

Từ thư mục gốc, với chỉ mục SigLIP 2 đã tạo, chạy:

```powershell
.\.venv\Scripts\python.exe -m backend.benchmark
```

Lệnh ghi `data/benchmark/report.json`. Mỗi pipeline dùng cùng một câu truy vấn tiếng Anh cho mỗi lần so sánh. Mỗi cặp truy vấn–pipeline được đo tuần tự ba lần sau khi làm nóng, không tính HTTP, nạp mô hình hoặc tải ảnh. Bảng tổng hợp tính trung bình, trung vị và p95 trên 30 mẫu của từng pipeline. Chạy lại khi thay ảnh, mô tả, truy vấn hoặc logic xếp hạng.

## Front-end

Giữ FastAPI chạy ở `127.0.0.1:8000`. Dùng Node.js 22.12+ và mở terminal thứ hai:

```bash
cd frontend
npm ci
npm run dev
```

Mở [http://localhost:5173](http://localhost:5173). Nhập truy vấn tiếng Anh hoặc chọn một câu trong ô **Truy vấn benchmark** để điền vào thanh tìm kiếm. Có thể chọn nhiều pipeline rồi bấm **Tìm ảnh** để đối chiếu kết quả.

Tab **Gallery** hiển thị toàn bộ 50 ảnh trong bộ tìm kiếm, kèm caption, nguồn và giấy phép. Bấm vào ảnh để mở bản đầy đủ.