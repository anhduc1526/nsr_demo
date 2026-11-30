# G-NSR · In motion

Demo Streamlit gồm 10 cảnh inference, timeline 60 giây, phát/tạm dừng, tốc độ 0.5×–2×, nút kéo được và chuyển Local/Global. Từ và ô số chuyển động qua từng phép biến đổi; đường nối được vẽ theo thứ tự. Mỗi cảnh có nút **Xem lại bước**. Workspace tự vừa chiều cao cửa sổ; pipeline, sân khấu, chi tiết và input cùng hiện, không cuộn trang. Không cần Node.js, build frontend hay tải thư viện JS qua CDN.

Nút mặt trời / mặt trăng trên thanh đầu đổi giao diện sáng–tối và ghi nhớ lựa chọn trên trình duyệt. Dark mode dùng nền than chì, màu xanh xám và đất nung dịu; cả sân khấu SVG, thẻ input và hộp thoại cùng đổi màu. Đường nối và dữ liệu đang di chuyển nằm dưới lớp component để tránh đè lên nhãn.

## Chạy nhanh trên Windows

Mở PowerShell tại thư mục `gnsr_demo`:

```powershell
.\run.ps1
```

Launcher PowerShell dùng ASCII để tương thích cả Windows PowerShell 5.1 và PowerShell 7. Nếu muốn mở bằng cách nhấp đúp, có thể dùng `run.bat` (khi `.venv` đã được cài). Giữ cửa sổ terminal mở trong lúc dùng demo; đóng cửa sổ hoặc bấm Ctrl+C sẽ dừng server.

Nếu PowerShell không cho chạy script, dùng các lệnh trực tiếp (Python 3.10–3.12, khuyến nghị 3.12):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Mở http://localhost:8501. Lần đầu cài thư viện cần mạng; chế độ học sau đó chạy offline, không cần API key. Nếu máy dùng `uv`, có thể tạo môi trường bằng `uv venv --python 3.12 .venv`.

```powershell
.\run.ps1 -Install                 # cài/cập nhật dependencies giao diện
.\run.ps1 -WithModel               # thêm Torch và Transformers
.\run.ps1 -Port 8502 -Headless     # không tự mở browser
```

Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

## Hai backend được phân biệt rõ

- **Checkpoint G-NSR / NSR**: chạy toàn bộ mạng thật bằng Torch. Hỗ trợ cả hai định dạng checkpoint:
  - **NSR (`nsr/main.py`, ví dụ `../nsr_server/seed_0.pt`)**: khóa `model` + `args` + `source_split` + `dev_metrics`, tầng gate bottleneck (`4.72M` tham số), tự dùng tokenizer/config offline trong `data/tokenizers/<encoder_tag>/` (đã đóng gói sẵn cho `google-bert/bert-base-cased`).
  - **CS221_GNSR (`best.pt`)**: khóa `model_state_dict` + `args`, tầng gate FeedForward (`302M` tham số), đọc từ `tokenizer/` nằm cạnh `best.pt`.
- **Học trực quan**: chạy được ngay với NumPy, encoder từ khóa và phép chiếu minh họa cố định. Điểm không phải kết quả paper. Không có trọng số huấn luyện giả hoặc fallback tự động.

Khi có sẵn `../nsr_server/seed_0.pt` (hoặc đặt `GNSR_CHECKPOINT`, hoặc đặt file `.pt` trong `./checkpoints/`) cùng `torch` + `transformers`, app sẽ **tự động nhận diện và khởi chạy ở chế độ Checkpoint** ngay khi mở. Có thể ép về chế độ học bằng biến môi trường `GNSR_DEFAULT_BACKEND=teaching`, hoặc đổi trực tiếp trong **Thiết lập**.

Nếu chưa cài dependencies cho model:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
```

Nếu dùng checkpoint mới có thư mục tokenizer riêng cạnh checkpoint:

```text
seed_0/
  best.pt
  tokenizer/
    config.json
    tokenizer_config.json
    special_tokens_map.json
    vocab.txt
    ... các file được tokenizer.save_pretrained tạo ra
```

Mở **Thiết lập** (biểu tượng thanh trượt ở góc trên), chọn **Checkpoint G-NSR**, chọn hoặc nhập đường dẫn `.pt` (`seed_0.pt` hoặc `best.pt`), chọn CPU/CUDA rồi bấm **Áp dụng & chạy**. Chỉ nạp checkpoint đầy đủ `ablation=none`.

Checkpoint được nạp với `weights_only=True`, `strict=True`, không thực thi pickle tùy ý. Bộ kiểm tra Zero-shot đối chiếu danh sách nhãn ứng viên với `train_labels` (hoặc `source_split["train_relations"]`); huy hiệu trên thanh đầu hiển thị **Checkpoint · Zero-shot** nếu toàn bộ nhãn ứng viên chưa xuất hiện khi train, hoặc **Checkpoint · Đã học** nếu có nhãn trùng tập train. Kiến trúc không tương thích sẽ báo lỗi rõ ràng.

Repo `../nsr` hoặc `../CS221_GNSR` bên cạnh có thể huấn luyện tạo thêm checkpoint. Với `../nsr_server/seed_0.pt` (train trên 75 quan hệ FewRel, `dev F1 = 98.98%` trên 5 quan hệ `dev` unseen), 3 hồ sơ đầu tiên trong app đều được xác minh Zero-shot 100%:
1. **Zero-Shot · Quan hệ chưa học (FewRel)**: `mountain range`, `operator`, `heritage designation` (FewRel dev5 unseen).
2. **Zero-Shot · Tin tức & Doanh nghiệp (NYT)**: `author`, `stock exchange`, `director of photography`, `employer` (cross-domain).
3. **Zero-Shot · Y sinh học (PubMed)**: `causative_agent_of`, `ingredient_of`, `is_normal_tissue_origin_of_disease` (cross-domain).

## Hai chế độ giao diện kết hợp

Thanh đầu cho phép chuyển tức thì giữa hai góc nhìn dùng chung cùng một phiên checkpoint:

- **Thử nghiệm I/O** *(mặc định khi mở)*: bảng điều khiển live demo 2 cột gọn nhẹ:
  - Nhập câu tiếng Anh thuần trực tiếp; chọn bút **`HEAD`** (xanh) hoặc **`TAIL`** (tím) rồi bấm hoặc kéo qua các từ ngay trên sân khấu câu để đánh dấu thực thể kèm cung nối SVG động giữa `HEAD → TAIL`. Quản lý nhanh nhiều câu qua thanh pill `E1, E2, …` hoặc **`Chỉ giữ câu này`**.
  - Bấm **`+ Thêm quan hệ`** để tìm trong 107 schema (FewRel / NYT / PubMed, lọc **Chỉ chưa học** cho Zero-shot) hoặc gõ tên quan hệ mới để tạo nhanh quan hệ Zero-shot trong 1 cú bấm. Thử nghiệm trực tiếp **Schema Alchemy**: bật/tắt **`Ràng buộc kiểu (...)`** (chạy lại checkpoint với template đã bỏ cụm `(...)`) và **`Đối ngẫu (±)`** (so sánh `s⁺ − s⁻` với chỉ nhánh `s⁺` kèm trạng thái *Đồng thuận ±* / *Xung đột ±*).
  - Chuyển linh hoạt giữa **`Thẻ`** (bộ ba dự đoán + bảng điểm xếp hạng + hộp **Chẩn đoán lỗi** khi có nhãn chuẩn hoặc cảnh báo điểm âm/xung đột), **`Đồ thị`** (Mini Knowledge Graph tự gộp thực thể trùng tên, tô đỏ cạnh sai kèm đường nét đứt `★ Chuẩn`), và **`Hồ sơ Lỗi`** (số liệu suy thoái F1 theo `m` từ log thực nghiệm, cặp nhầm lẫn phổ biến kèm nút **Thử ngay ▶**, và 5 hạn chế kiến trúc).
- **10 bước suy luận**: sân khấu animation 60 giây trực quan hóa từng bước từ chọn thực thể → BERT → Sign → đồ thị liên kết → tổng bằng chứng → gate → classifier → kết quả. Ở **Bước 06 (Liên kết)**, **`Ma trận X-Ray`** hỗ trợ hai góc nhìn **`Dự đoán (T̂/F̂)`** và **`Nhãn chuẩn (T*/F*)`** để làm nổi bật các ô vi phạm `T → F` màu đỏ hồng khi mô hình sụp đổ logic (*Confirmation Bias*). Thanh chi tiết bên phải đồng thời hiển thị giải thích hạn chế theo từng bước nếu câu đang xét bị đoán sai.

## Phân tích lỗi & 5 hạn chế kiến trúc từ Log thực nghiệm

Ngoài 3 hồ sơ Zero-shot thành công, menu chọn hồ sơ tích hợp thêm nhóm **Phân tích lỗi thực tế (từ Log)** trích thẳng từ log đánh giá `seed_0.pt` (`nsr_server/logs_crossdomain` và `nsr_server/logs_improve03`):
1. **Lỗi Log · Y sinh: Đồng kiểu & Hố đen (PubMed)** (`m=10`, F1 `48.83%`).
2. **Lỗi Log · Tin tức: Nhiễu ngữ cảnh & Ép chọn (NYT)** (`m=10`, F1 `85.02%`).
3. **Lỗi Log · Phủ định, Chữ thường & Ngoài tập nhãn (FewRel + OOD)**.

Người dùng có thể gán hoặc đổi **`Nhãn chuẩn`** (kể cả `∅ Không có quan hệ (OOD)`) trực tiếp dưới khung đánh dấu thực thể để kiểm chứng 5 hạn chế cốt lõi: (1) nút cổ chai 6 vị trí biên của `EntityRep`, (2) đồ thị hạng 2 thiếu loại trừ nội câu & Confirmation Bias trên `X-Ray T*/F*`, (3) gate bottleneck bão hòa `λ ≈ 1.0`, (4) BCE từng mệnh đề tạo nhãn "hố đen", và (5) `argmax` thế giới đóng không có ngưỡng từ chối No-Relation.

## Kịch bản trình bày 3 phút

1. Khi có `../nsr_server/seed_0.pt`, trang mở sẵn hồ sơ **Zero-Shot · Quan hệ chưa học (FewRel)** và suy luận thật bằng checkpoint. Huy hiệu trên cùng luôn ghi rõ **Checkpoint · Zero-shot**, **Checkpoint · Đã học** hoặc **Mô phỏng**.
2. Bấm Play để phát 10 công đoạn: thực thể → schema ± → BERT/token → EntityRep/Relation → Sign/vector mệnh đề → liên kết → tổng bằng chứng → gate → classifier → hiệu điểm/argmax.
3. Bấm tên cảnh để phát riêng bước đó rồi tự dừng ở hình hoàn chỉnh. **Xem lại bước** chạy lại cảnh hiện tại; Play chạy tiếp cả pipeline. Kéo timeline để dừng tại bất kỳ phép biến đổi nào. Dùng +/− để đổi nhánh.
4. Ở **Đặc trưng**, bấm H / T / Schema để theo dõi các đầu vào. **Liên kết** có hai góc nhìn: **Một liên kết** cho thấy hai phép chiếu, tích vô hướng và sigmoid; **Cả mạng** cho phép kéo và chọn nút. Chọn nguồn ở bảng bên cạnh để xem cặp khác. Biểu tượng bốn ô mở ma trận.
5. Ở **Bằng chứng**, bấm một ô số của vector: từng nguồn được nhân trọng số, rồi các phần đóng góp di chuyển vào tổng; các nguồn còn lại được cộng đầy đủ. **Gate** tiếp tục cùng ô số, lấy một phần thông tin riêng và chung rồi cộng. Các phép tính dùng số chưa làm tròn; nhãn trên hình hiển thị 2–3 chữ số thập phân. Dấu … chỉ các chiều còn lại; checkpoint có vector được gộp chiều để hiển thị.
6. Bật/tắt công tắc trên từng câu hoặc bấm **Sửa**. App tự chạy lại Python, cập nhật số nút và điểm số. Nút + thêm câu, menu hồ sơ chọn ví dụ khác.
7. **Công thức & chi tiết** mở phần kỹ thuật của cảnh hiện tại. **Thiết lập** chứa checkpoint, nhãn và nhập schema JSON. Biểu tượng tải xuống lưu toàn bộ trace; trên panel hẹp nút này được ẩn để dành chỗ cho sân khấu.

Giao diện giữ màu trung tính và chỉ hiển thị nhãn chức năng. Không có hero, khẩu hiệu hay footer mô tả. Dấu +/− không biểu thị đúng/sai. Câu đang xét được giữ trên sân khấu, bảng bên cạnh theo bước hiện tại; nội dung kỹ thuật đầy đủ nằm trong **Công thức & chi tiết**. Cách đọc ngắn của giả thuyết không thay thế schema đầy đủ.

Thanh trái cho thấy toàn bộ 10 công đoạn. Nút trước/sau, timeline hoặc phím trái/phải chuyển cảnh. Biểu tượng toàn màn hình ở header dùng browser Fullscreen API; nếu browser không cho phép, có thể dùng F11. Thêm nhiều hơn 3–4 câu sẽ chia input thành các nhóm điều khiển bằng nút trước/sau, vẫn giữ trang không cuộn. Câu dài được rút gọn trong thẻ, xem nguyên văn qua tooltip hoặc Sửa.

Phím tắt: Space phát/tạm dừng; trái/phải phát riêng cảnh trước/sau. Animation gắn trực tiếp với timeline, nên pause và kéo timeline giữ đúng vị trí từ/ô số. Khi hệ điều hành bật reduced motion, app hiển thị hình hoàn chỉnh và tắt chuyển động. Chuyển Local/Global dùng hai trace tính sẵn của cùng hồ sơ; đổi bằng chứng/input/schema gửi yêu cầu thực về Python qua Streamlit component.

Thử nghiệm có thể không đổi nhãn, có thể tăng hoặc giảm chất lượng. Không đặt sẵn kết quả “global luôn tốt hơn”.

## Input và schema riêng

```text
The [H]Luma River[/H] flows into the [T]Azure Sea[/T].
```

Mỗi câu có đúng một head và một tail, marker không lồng nhau. Đánh dấu bằng vị trí giúp phân biệt khi tên thực thể xuất hiện nhiều lần. Tối đa 8 câu và 15 nhãn. Câu/schema quá dài làm mất marker khi tokenizer truncation sẽ được báo lỗi, không suy luận sai âm thầm.

Trong **Thiết lập**, chọn **Nhập schema JSON** với danh sách:

```json
[
  {
    "relation": "example relation",
    "positive_template": "[HEAD] has an example relation with [TAIL] .",
    "negative_template": "[HEAD] does not have an example relation with [TAIL] ."
  }
]
```

Mỗi template có đúng một `[HEAD]` và `[TAIL]`. App cần chọn ít nhất hai nhãn để chạy phân loại. Schema tiếng Anh/type constraints nên phù hợp dữ liệu và hướng head/tail.

## Tính đúng đắn và giới hạn diễn giải

- Kiến trúc gốc được giữ nguyên trong `vendor/modeling.py`; không sửa repo huấn luyện. `engines.forward_trace` tái hiện đường inference để lấy các tensor trung gian.
- Thứ tự input là toàn bộ mệnh đề dương, rồi toàn bộ mệnh đề âm; schema `[SEP]` câu, đúng như `CS221_GNSR/utils.py`.
- Theo code gốc: `W = sigmoid(proj1(V) @ proj2(V).T)`, xóa đường chéo; `global = W @ V`. Vì vậy hàng `i` là mệnh đề được cập nhật, cột `j` là vector nguồn được cộng. Giữ nguyên quy ước này khi vẽ cạnh, không tự chuyển vị theo cách đọc tên projection.
- Hàng của W không được chuẩn hóa thành tổng 1. Thay đổi số câu ảnh hưởng tổng vector; kết quả phụ thuộc tập mệnh đề trong batch.
- Chế độ **ngắt liên kết giữa câu** mask các ô khác nhóm câu trước khi tổng hợp. Các ứng viên và hai nhánh trong cùng câu vẫn tương tác. Đây là can thiệp inference trên cùng checkpoint, không tương đương ablation đã train riêng.
- Gate là hệ số trộn vector, không phải tỷ lệ giải thích nhân quả. Trọng số cạnh không tự chứng minh logic đúng và không chắc làm tăng logit.
- Classifier chấm hai nhánh; chọn `argmax(logit_positive - logit_negative)`. Điểm không phải xác suất đã hiệu chỉnh.
- Hình vector gộp các chiều bằng trung bình để dễ đọc; inference checkpoint dùng tensor đầy đủ. Top-k chỉ lọc cạnh hiển thị.
- Khi chờ chạy lại, sân khấu mờ và hiển thị trạng thái cập nhật. Khi chạy lỗi, app khôi phục cấu hình đã chạy thành công và báo lỗi; không tự chuyển từ checkpoint sang minh họa. Trace trước vẫn nằm trong JSON xuất ra.
- App không nhận diện thực thể tự động, không tự thêm nhãn ngoài tập ứng viên, không có bộ phát hiện `no relation`, không tính F1 khi không có nhãn vàng.

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest tests -q
```

Các test kiểm tra marker, phép can thiệp, khởi tạo component, bridge bật/tắt bằng chứng, lỗi checkpoint và parity với forward gốc bằng BERT nhỏ khởi tạo ngẫu nhiên. Fixture này chỉ dùng trong test; không được trình bày như checkpoint đã train. Test checkpoint tự skip nếu chưa cài Torch/Transformers. Animation, kéo nút và điều khiển trực tiếp được kiểm tra bằng browser.

## Cấu trúc

```text
app.py                   host Streamlit và trạng thái phiên
studio.py                bridge kiểm tra input và chạy hai chế độ
frontend/index.html      giao diện component
frontend/style.css       hệ màu trung tính, phân cấp chữ, bố cục responsive
frontend/studio.js        animation SVG, kéo nút, timeline, giao tiếp Python
frontend/pipeline.js      10 cảnh inference và phần giải thích theo từng công đoạn
core.py                  kiểm tra input, schema, trace JSON
engines.py               backend học trực quan / checkpoint + trace token/đặc trưng thật
data/cases.json          hồ sơ minh họa hư cấu
data/relation_schemas.json schema FewRel từ repo hiện có
vendor/modeling.py       bản sao nguyên trạng kiến trúc G-NSR
tests/                   kiểm tra số học và tương tác giao diện
run.ps1                  launcher Windows
```

Thư mục có thể di chuyển độc lập; không cần import Python từ các repo bên cạnh. Chỉ tính năng gợi ý đường dẫn checkpoint dò thêm thư mục `../CS221_GNSR/checkpoints` nếu có.

## Nguồn

- [From Local Perspective to Global Reasoning: A Neuro-Symbolic Framework for Zero-Shot Relation Extraction](https://aclanthology.org/2026.findings-acl.1492/), Kailun Lyu, Fu Zhang, Zehan Li, Jingwei Cheng, Findings ACL 2026.
- [Repository tác giả](https://github.com/LyuKaiLun/G-NSR).
- Kiến trúc được chép nguyên trạng từ `../CS221_GNSR/modeling.py`; schema từ `../CS221_GNSR/Datasets/fewrel/fewrel_prompts.json` trong workspace này. Tôn trọng giấy phép/điều kiện sử dụng của nguồn gốc khi phân phối lại các phần này.

Ô số có khoảng đệm và cỡ chữ được đo theo font thực tế; dãy dài chỉ hiện các ô đầu và dấu … để giữ dễ đọc. Màu tập trung vào dữ liệu: xanh lam cho nhánh +, màu đất nung cho nhánh − và xanh ngọc cho bằng chứng; nền và khối biến đổi giữ phẳng, không gradient. Header gọn lại để tăng chiều cao sân khấu.

Đồ thị +/− là góc nhìn mặc định của Liên kết. Nút dựng lên theo nhóm, cạnh xuất hiện theo thứ tự, rồi dữ liệu truyền vào trọng tâm; bấm nút đổi trọng tâm với chuyển động bố cục. Token chạy theo đường cong qua BERT, vector dựng từng chiều và phép cộng hiển thị tổng tạm theo thời điểm các đóng góp đến. Các chuyển động bám timeline, có thể pause/tua lại; reduced motion vẫn hiển thị hình hoàn chỉnh.

## Research UI (đồng bộ 01–10)

- Nền Zinc #09090B, panel #111113, nội dung elevated #18181B, divider #27272A; nhãn phụ #A1A1AA. Màu HEAD #3B82F6, TAIL #A855F7, khẳng định #10B981, phủ định #F59E0B.
- Font Inter và JetBrains Mono được đóng gói trong `frontend/fonts/`, gồm giấy phép OFL, chạy offline. Chỉ số, token và số liệu dùng monospace.
- 01–05 dùng các tầng CSS Grid cách nhau 24px. Các điểm neo được tính lại theo kích thước thật của token/khối, đường cong chỉ nằm trong khoảng trống giữa các tầng.
- 06 giữ đồ thị +/−, kéo/chọn nút và ma trận; liên kết dùng đường cong. 07 giữ phép nhân trọng số và tổng bằng chứng từ trace.
- 08 hiển thị tỷ lệ Gate và thanh số có chung mốc 0; 09 có hai cột ± đối xứng; 10 hiển thị bảng toàn bộ quan hệ ứng viên, hai logits và hiệu điểm.
- Control bar gồm phát/tạm dừng, scrubber, tốc độ, chọn nhánh ± và số token. Input mặc định thu gọn; nút +/− cạnh Input mở rộng để sửa câu. Cả hồ sơ làm nổi toàn bộ câu đang bật; Từng câu chỉ làm nổi câu đang xét.
- Công thức & chi tiết dùng cùng một phụ lục MathML (trình duyệt hiển thị toán học native, không cần CDN). Dữ liệu, checkpoint, schema và tính toán Python được giữ nguyên.

Kiểm chứng bố cục research UI: ở viewport 1280×720, canvas cao 501px (xấp xỉ 70% chiều cao), cả 10 bước không cuộn trang; các gap tầng 01–05 đo được 24px. Đã kiểm tra 3 hồ sơ mẫu, đổi nhánh ±, chọn token/chiều vector, phạm vi Từng câu/Cả hồ sơ, ma trận 144 ô của hồ sơ mặc định, mở rộng Input, phụ lục toán học và phát lại. Bộ kiểm thử Python: 15 passed.
