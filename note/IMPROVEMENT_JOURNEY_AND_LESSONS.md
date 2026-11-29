# Tổng Hợp Quá Trình Nghiên Cứu, Cải Tiến Mô Hình G-NSR & Những Kinh Nghiệm Sai Sót Thực Chiến

> **Phạm vi tài liệu:** Tổng kết toàn bộ hành trình nghiên cứu, thử nghiệm, vấp ngã và đúc kết cho mô hình **G-NSR** (*ACL Findings 2026*) — từ kiểm toán paper & log gốc, hai lần thử nghiệm cải tiến bị tụt điểm (`87.39%` và `89.82%`), tối ưu hệ thống Phiên bản 6 (`1D DP + Auto-VRAM Prefix Checkpointing + Pre-tok O(1) + gate 4.72M`), bản nâng cấp `CG-2Hop-GNSR` (Phiên bản 7 từng ghi nhận `+1.24%` trên `1 seed, ep0`), cho đến **kiểm chứng đa seed thực tế trong `logs/271126/`** phơi bày hiện tượng V7 bị overfit và tụt điểm trên `FewRel m=15` (`-1.34%` best F1), từ đó giải phẫu 4 bẫy toán học của V7, lỗ hổng tái lập Seed/Eval và lộ trình thay thế.  
> **Mã nguồn hiện tại của dự án:** [config.py](file:///d:/2026.1/NLP/ALL/nsr/config.py) | [utils.py](file:///d:/2026.1/NLP/ALL/nsr/utils.py) | [modeling.py](file:///d:/2026.1/NLP/ALL/nsr/modeling.py) | [training.py](file:///d:/2026.1/NLP/ALL/nsr/training.py) | [main.py](file:///d:/2026.1/NLP/ALL/nsr/main.py)  
> **Tài liệu chuyên sâu đi kèm:** [LOSSLESS_OPTIMIZATION_LECTURE_GUIDE.md](file:///d:/2026.1/NLP/ALL/nsr/note/LOSSLESS_OPTIMIZATION_LECTURE_GUIDE.md) | [G_NSR_IMPROVEMENT_PROPOSALS.md](file:///d:/2026.1/NLP/ALL/nsr/note/G_NSR_IMPROVEMENT_PROPOSALS.md) | [ZSRE_UNIFIED_IMPROVEMENT_METHODS.md](file:///d:/2026.1/NLP/ALL/nsr/note/ZSRE_UNIFIED_IMPROVEMENT_METHODS.md) | [CERTAINTY_GUIDED_2HOP_REPORT.md](file:///d:/2026.1/NLP/ALL/nsr/note/CERTAINTY_GUIDED_2HOP_REPORT.md)

---

## Tổng Quan Dòng Thời Gian Cải Tiến

```mermaid
flowchart LR
    S1["1. Kiểm toán Paper,\nCode gốc & /logs"] --> S2["2. Thử nghiệm 1: Split-BERT 6/6\n+ chia /16.0\n-> Lỗi v5 & Tụt F1 (87.39%)"]
    S2 --> S3["3. Hướng 1 cũ: BucketedBatchSampler\n-> OOM step 16; Full Checkpointing\n-> Quá chậm (1.39 s/it)"]
    S3 --> S4["4. Thử nghiệm 2: COMBO A+B\n(LSD + Sound-GNSR)\n-> Tụt F1 (89.82% ep0)"]
    S4 --> S5["5. Giải phẫu 2 bẫy đại số:\nl^- = -l^+ & temp[Sai] == temp[Đúng]"]
    S5 --> S6["6. Tối ưu tốc độ V6:\nPre-tok O(1) + 1D DP + Prefix Ckpt\n+ gate 4.72M -> 2x Train / 4-5x Eval"]
    S6 --> S7["7. Thử nghiệm V7 (CG-2Hop):\nZI-2Hop + P2 + graph_scale\n-> 89.73% F1 (chỉ đo 1 seed ep0)"]
    S7 --> S8["8. Kiểm chứng đa seed (logs/271126):\nV7 overfit & tụt FewRel m=15 (-1.34%)\n-> Giải phẫu 4 bẫy V7 & lỗi Seed/Eval"]
```

---

## Phần 1: Tổng Hợp Chi Tiết Những Gì Đã Thực Hiện & Tự Đính Chính

### 1.1. Đọc hiểu Paper, Kiểm toán Mã nguồn & Đính chính Ghi chú cũ trong `/note`

Khi đối chiếu trực tiếp bài báo gốc ([2026.findings-acl.1492.pdf](file:///d:/2026.1/NLP/ALL/nsr/2026.findings-acl.1492.pdf)) với mã nguồn thực thi và toàn bộ 12 file kết quả trong [logs/](file:///d:/2026.1/NLP/ALL/nsr/logs), chúng ta đã xác nhận được các sự thật sau:

1. **Các điểm nghẽn có thật đã được xác nhận 100%:**
   * **Cổng `self.gate` phình đại bất hợp lý (`302,026,753` tham số):** Trong bài báo (Mục 3.5, Công thức 11), $\lambda_i$ chỉ là một tầng chiếu tuyến tính (`6,145` tham số). Tuy nhiên mã nguồn gốc lại dùng `FeedForward(8 * 768)` (`6144 -> 24576 -> 6144`) cộng `Linear(6144, 1)`, đẩy tổng phần Head lên **`457.82M` tham số** (gấp **4.18 lần** `bert-base-uncased` `109.49M`), chiếm **`53.24%`** tham số toàn mô hình (`4.50 GiB` VRAM tĩnh).
   * **Lỗi `TrainCollator.get_negative()`:** Không loại nhãn đúng `b['relation']` khỏi danh sách lấy mẫu âm, làm ~11–12% mẫu train bị co ngẫu nhiên từ $M=4$ xuống còn $M=3$ quan hệ ứng viên.
   * **Nhánh cục bộ bỏ sót ngữ cảnh vị từ & tương tác chéo:** Chỉ trích xuất 6 vị trí biên (`[H], [T], [HEAD], [/HEAD], [TAIL], [/TAIL]`) rồi ghép nối cộng tính, gây nhầm lẫn giữa các quan hệ cùng kiểu thực thể hoặc ngược chiều (`employer` $\to$ `educated at`: **585 lỗi** ở `Wiki-ZSL m=15`; `owned by` $\to$ `subsidiary`: **373 lỗi** ở `FewRel m=10`; `follows` $\to$ `opposite of`: **461 lỗi** ở `Wiki-ZSL m=10`).
   * **Cơ chế hoạt động thật của `torch.matmul(weights, triplet_embeds)` ở Reasoner (Tự đính chính quan trọng):** Ở [modeling.py](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L239), ma trận nhãn kéo theo `imply_labels[r, c]` giám sát chiều $p_r \to p_c$ (`0` khi `y[r]=1, y[c]=0`), còn phép nhân `matmul(weights, triplet_embeds)` cộng theo **hàng** không chuẩn hóa tổng. Ban đầu ta từng coi đây là lỗi đơn thuần cần chuyển vị và chia tổng (`/` sum). Tuy nhiên qua thực nghiệm thất bại ở Thử nghiệm 2 (`89.82%`), ta rút ra nhận thức sâu hơn: phép cộng **không chuẩn hóa** theo hàng gốc tạo ra tín hiệu phân tách cực mạnh — với mệnh đề Đúng ($y_i = 1$), hàng $i$ chỉ cộng các cột Đúng (`1 -> 1 = 1, 1 -> 0 = 0`), còn với mệnh đề Sai ($y_i = 0$), hàng $i$ cộng toàn bộ các cột (`0 -> * = 1`, khiến nửa Dương và nửa Âm triệt tiêu lẫn nhau), tạo ra sự khác biệt rõ rệt cả về **hướng lẫn biên độ chuẩn** của `temp`!

2. **Các điểm đính chính sai sót từ ghi chú cũ trong `/note`:**
   * Code gốc trong `training.py` ban đầu **không hề bật** `gradient_checkpointing_enable()`, và `evaluate()` chạy ở **FP32** (thiếu `autocast`). Đây là nguyên nhân trực tiếp khiến [gnsr_fewrel_m15.log](file:///d:/2026.1/NLP/ALL/nsr/logs/gnsr_fewrel_m15.log) sập giữa chừng tại Seed 3 vì **`CUDA OutOfMemoryError`**.
   * Toàn bộ 6 file `.log` thực tế có **0 lần xuất hiện `NaN loss`**, nhưng lại bị **sụp đổ độ chính xác ở epoch cuối** do overfit trên khối tham số thừa (ví dụ `seed 4` trong [gnsr_wikizsl_m5.jsonl](file:///d:/2026.1/NLP/ALL/nsr/logs/gnsr_wikizsl_m5.jsonl) rơi từ **`84.57%` F1** ở epoch 1 xuống **`69.34%` F1** ở epoch 2).

---

### 1.2. Tài liệu Đề xuất Học thuật Ban đầu

Báo cáo đề xuất 4 phương án học thuật được lưu tại [G_NSR_IMPROVEMENT_PROPOSALS.md](file:///d:/2026.1/NLP/ALL/nsr/note/G_NSR_IMPROVEMENT_PROPOSALS.md) (chưa chỉnh sửa công thức gốc trong bản chốt hiện tại để ưu tiên giữ nguyên 100% điểm gốc trước).

---

### 1.3. Kiến Trúc Mã Nguồn Thành Công Hiện Tại (**Đồng Hình Toán Học 100% — `92.33%` F1 ở Epoch 0**)

Sau hai lần thử thay đổi kiến trúc bị tụt F1 (`87.39%` và `89.82%`) và một bản Hướng 1 bật checkpoint toàn phần quá chậm (`1.39 s/it`), chúng ta đã chốt lại cấu hình **Đồng hình Toán học 100%** trên 3 file ([config.py](file:///d:/2026.1/NLP/ALL/nsr/config.py) và [main.py](file:///d:/2026.1/NLP/ALL/nsr/main.py) giữ nguyên 100% so với bản gốc):

* **Trong [utils.py](file:///d:/2026.1/NLP/ALL/nsr/utils.py):**
  * **Offline Pre-Tokenization ([dòng 91–136](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L91-L136)):** `BaseDataset` tokenize trước toàn bộ câu đã gắn marker đúng 1 lần theo lô `4,096` câu, lưu tuple số nguyên `(sent_ids, hs, he, ts, te)` trong `self.encoded_sents` (vẫn giữ `self.data` cho `main.py`).
  * **Prefix-Sum Offset $O(1)$ ([dòng 151–210](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L151-L210)):** `BaseCollator` tokenize sẵn toàn bộ schema Dương & Âm trong `__init__`; `_build_pair` và `_pack_pairs` ghép ID và tính thẳng 6 tọa độ `boundaries` bằng phép cộng $O(1)$ — xóa bỏ hoàn toàn `self.tokenizer(...)` và 6 lệnh `.nonzero()` trong cả `TrainCollator` và `EvalCollator`.
  * **Sửa lỗi lấy mẫu âm ([dòng 219–222](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L219-L222)):** `TrainCollator.get_negative()` loại bỏ `gold_rel` trước khi `random.sample`, đồng thời giữ nguyên `shuffle=True` ở `DataLoader` (không dùng `BucketedBatchSampler`).

* **Trong [modeling.py](file:///d:/2026.1/NLP/ALL/nsr/modeling.py):**
  * **Intra-Batch 1D DP + Early Gather (`_dp_partition` & `_encode_boundaries`, [dòng 87–198](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L87-L198)):** Làm tròn độ dài thực lên bội của `8` (`align8`), sắp xếp nội bộ từng batch, dùng Quy hoạch động 1D (có chia trần `max_c = budget // L` cho `K = 960`) gom thành các chùm đồng đều độ dài (`budget = 16,384` khi Train, `12,288` khi Eval), rút ngay `(n_g, 6, 768)` sau mỗi chùm để giải phóng activation, rồi khôi phục đúng thứ tự gốc qua `inv_perm`.
  * **Auto-VRAM Prefix-Budget Checkpointing ([dòng 166–188](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L166-L188)):** Tự động tính ngân sách token không cần checkpoint dựa trên dung lượng VRAM GPU (`unckpt_budget = int(max(0.0, total_gib - 6.2) * 1600)` — trên T4 `14.56 GiB` bằng `13,376` token), cho phép các chùm đầu (~65–70% token) chạy tốc độ tối đa không checkpoint, chỉ bật checkpoint ở chùm cuối vượt ngưỡng.
  * **Thu gọn `self.gate` (`302.03M` $\to$ `4.72M`, [dòng 140–146](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L140-L146)):** Mạng Bottleneck Scalar (`6144 -> 768 -> 1`), giải phóng `~4.43 GiB` VRAM tĩnh và bảo toàn cấu trúc 1 scalar.
  * **Batched Signer Fusion & In-place Eval ([dòng 220–238](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L220-L238)):** Gộp batch gọi `pos_signer` / `neg_signer`, giữ nguyên 100% công thức Reasoner & Loss gốc (thay `clamp` bằng phép so sánh Boole `<=`).

* **Trong [training.py](file:///d:/2026.1/NLP/ALL/nsr/training.py):**
  * **Đường ống Zero-Sync & Eval Cache ([dòng 20, 37–58, 96–123](file:///d:/2026.1/NLP/ALL/nsr/training.py#L37-L123)):** Dùng `zero_grad(set_to_none=True)`, `non_blocking=True`, bỏ `torch.isnan(loss).any()` và `torch.cuda.empty_cache()` trong vòng lặp từng step, cập nhật `tqdm` mỗi `20` steps, bật `AdamW(..., fused=use_cuda)`, cache `self._eval_loaders` tránh đọc lại JSON, và bọc `evaluate()` bằng `torch.inference_mode()` + `torch.amp.autocast('cuda', dtype=torch.float16)`.

### 1.4. Nâng Cấp Học Thuật Tăng Metrics Không Dùng Tập `dev`: Sàng Lọc Lý Thuyết ZSRE & Kiến Trúc `CG-2Hop-GNSR` (Phiên bản 7)

Sau khi cố định xong bài toán VRAM và tốc độ ở Phiên bản 6, giai đoạn tiếp theo tập trung **tăng metrics học thuật trên bài toán Zero-Shot Relation Extraction (ZSRE)** với hai ràng buộc cứng: **100% không sử dụng `dev.json` (*Dev-Free Protocol*)** và **tránh toàn bộ 8 sai lầm thực chiến** đã rút ra:

* **Phân tích lỗi hệ thống từ toàn bộ `logs/` & đồ thị tập kiểm thử `Datasets/`:**
  * Trên `Wiki-ZSL m=15` (5 seeds), `mean_best F1 = 83.36%`, `mean_last F1 = 82.60%`, ghi nhận `10,698 / 65,061` lỗi (`16.44%`) và **`8,434` mẫu sai nhất quán ở cả 3 epochs (`85.6%`)** — tức lỗi mang tính cấu trúc do mô hình 1-hop bị giới hạn tầm nhìn chứ không phải nhiễu ngẫu nhiên.
  * Đo độ liên thông 2-hop trong batch ngẫu nhiên `N = 32` ở `unseen_15/seed_0/test.json`: `FewRel m=15` có trung bình `2.03` đồng minh cùng quan hệ và **`587 / 3,200` (`18.3%`)** ca mở khóa đồng minh mới ở bước 2-hop; `Wiki-ZSL m=15` có trung bình `2.26` đồng minh và **`987 / 3,200` (`30.8%`)** ca mở khóa đồng minh mới ở 2-hop (ví dụ ca `seed=0 idx=31` trong [gnsr_fewrel_m15.jsonl](file:///d:/2026.1/NLP/ALL/nsr/logs/gnsr_fewrel_m15.jsonl): `High Raise` ở `Lake District` bị nhiễu `Haweswater Reservoir` nên đoán nhầm `mountain range` thành `located in or next to body of water`).
  * Lúc Eval `m = 15` (`K = 960`), `graph_scale = 255 / 959 = 0.266` bị co nhỏ **`3.75 lần`** so với lúc Train (`1.000`).
* **Sàng lọc nghiêm ngặt các ý tưởng xung đột ZSRE / 8 Sai lầm (chủ động loại bỏ trước khi code):**
  * Tổng hợp đầy đủ tại [ZSRE_UNIFIED_IMPROVEMENT_METHODS.md](file:///d:/2026.1/NLP/ALL/nsr/note/ZSRE_UNIFIED_IMPROVEMENT_METHODS.md).
  * **Chủ động loại bỏ** 3 ý tưởng dù phổ biến nhưng đụng chạm bản chất ZSRE hoặc 8 sai lầm: (1) *Entity Masking* trong câu (phá hủy *Type Constraints* làm rớt `-4.14%` theo Table 4); (2) *Entity-Clustering Micro-Batch* (vi phạm Sai lầm 4 — ép giữ `shuffle=True`); (3) *`output_hidden_states=True` trong BERT* (vi phạm Sai lầm 3 — gây đỉnh VRAM).
* **Kiến trúc chốt `CG-2Hop-GNSR` (`P1: ZI-2Hop` + `P2: Hop1-Certainty-Gate`) trong [modeling.py](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L148-L329):**
  1. **`P1` (`ZI-2Hop` — `self.bridge_mlp`, [L148–L155](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L148-L155)):** Dùng MLP nút cổ chai `3072 -> 768 -> 3072` (`4,722,432` tham số, `~4.72M`), khởi tạo lớp cuối **Zero-Init (`W2 = 0, b2 = 0`)**, kết hợp **`F.layer_norm(v1.float(), ...)`** trước cầu nối residual `v_bridge = v0 + bridge_mlp(u1)`, sau đó **tái cảm ứng đồ thị đối ngẫu mới** ở Hop 2 qua `_reason_step(v_bridge, ...)` (giữ trọn đối xứng phản đảo `roll((batch_size, batch_size))`, tránh bẫy $W^2$ và tràn `FP16`).
  2. **`P2` (`Hop1-Certainty-Gate`, [L287–L292](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L287-L292)):** Tính độ chắc chắn theo cặp `cert = 0.25 + 0.75 * |p1_T - p1_F|`, chuẩn hóa theo trung bình batch `cert / cert.mean()`, nhân đối xứng vào cả hai nhánh True/False (`speak_w = concat(cert, cert)` trong `torch.no_grad()`), giữ chính xác `True_sum == False_sum` và bảo toàn hệ số từ chối `0.05` (tránh Sai lầm 7).
  3. **Hàm mất mát tổ hợp lồi ([L316–L321](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L316-L321)):** `loss = (1/3) * loss1 + (2/3) * loss2` giữ nguyên thang Learning Rate, vừa giám sát Hop 1 vừa tối ưu đầu ra Hop 2.
* **Kiểm chứng & Kết quả ban đầu (`Wiki-ZSL, m = 15, seed = 0, epoch = 0` — chỉ 1 seed):**
  * **5 Unit Tests CPU (`DummyEncoder`)** kiểm tra gradient cầu nối (`3.0419e+01`), đối xứng phản đảo (`max_err = 0.00e+00`), cân bằng `P2` (`True_sum = 32.0000 == False_sum = 32.0000`), chế độ Eval `m = 15` + 4 ablation, và tách `bridge_mlp` khỏi `encoder_parameters`: đạt toàn bộ.
  * **Chạy thử 1 seed GPU:** đạt `Precision = 89.66%`, `Recall = 89.80%`, `F1 = 89.73%` (khi đó đối chiếu với con số `88.49%` ghi nhận ở [CERTAINTY_GUIDED_2HOP_REPORT.md](file:///d:/2026.1/NLP/ALL/nsr/note/CERTAINTY_GUIDED_2HOP_REPORT.md)). *(Lưu ý đính chính ở Mục 1.5 dưới đây: kết quả đa seed sau đó cho thấy đánh giá dựa trên `1 seed × ep0` là sai lệch do nhiễu hạt giống.)*

### 1.5. Tự Đính Chính Sau Kiểm Chứng Đa Seed ([logs/271126/](file:///d:/2026.1/NLP/ALL/nsr/logs/271126)): Vì Sao V7 Tụt Điểm & Ranh Giới Thực Của V6

Khi chạy đầy đủ nhiều seed cho phiên bản V7 (chạy trên nền tối ưu tốc độ V6) trong [logs/271126/](file:///d:/2026.1/NLP/ALL/nsr/logs/271126) và đối chiếu lại trực tiếp với [logs/](file:///d:/2026.1/NLP/ALL/nsr/logs) của bản gốc, chúng ta phát hiện những sự thật trái ngược hoàn toàn với nhận định ở Mục 1.3 và 1.4:

1. **Đối chiếu số liệu đa seed thực tế (Baseline gốc vs V7 trên hạ tầng V6):**

| Cấu hình | Baseline: Best / Last (`Best -> Last`) | V7 (`271126`): Best / Last (`Best -> Last`) | Chênh lệch Best | Median Train Loss Ep 2 (Gốc → V7) | Hiện tượng ghi nhận từ log |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`FewRel m=15`** *(seeds 0–2)* | `89.39%` / `89.29%` (`-0.10%`) | **`88.05%`** / **`87.53%`** (`-0.52%`) | **`-1.34%`** | `0.0297` $\to$ **`0.0221`** (`-26%`) | Recall giảm sâu hơn Precision (`P - R = +0.8%..+1.7%` ở mọi seed); thua gốc ngay cả tại `ep0` (`85.07 / 86.58 / 87.16` vs `87.51 / 88.11 / 87.62`). |
| **`Wiki-ZSL m=10`** *(5 seeds)* | `89.27%` / `88.79%` (`-0.48%`) | `89.37%` / **`88.44%`** (`-0.93%`) | `+0.10%` | `0.0330` $\to$ **`0.0262`** (`-21%`) | Độ tụt `Best -> Last` tăng gần gấp đôi; trên seed 0–1, độ lệch phân bố dự đoán (`mean \|pred/gold - 1\|`) tăng gấp đôi (`0.029 -> 0.075` và `0.041 -> 0.080`). |
| **`Wiki-ZSL m=5`** *(seeds 1–3 chạy mới)* | `94.91%` / `94.60%` (`-0.31%`) | **`93.24%`** / **`92.59%`** (`-0.65%`) | **`-1.67%`** | `0.0462` $\to$ **`0.0344`** (`-26%`) | Tách riêng seeds 1–3 chạy mới (vì `seed 0` ở [gnsr_wikizsl_m5.jsonl](file:///d:/2026.1/NLP/ALL/nsr/logs/271126/gnsr_wikizsl_m5.jsonl) được `--resume` từ jsonl cũ và `seed 4` ở bản gốc từng sập `55.6% -> 84.6% -> 69.3%`). |

   * **Tín hiệu bệnh lý nhất quán:** Train loss tại Epoch 2 giảm sâu hơn **`21%–26%`**, nhưng F1 tập kiểm thử `unseen` lại **giảm** ở `FewRel m=15` & `Wiki-ZSL m=5`, đồng thời mức tụt từ `Best` xuống `Last Epoch` tăng gấp **`1.9×–5.2×`** ở cả 3 cấu hình $\implies$ **V7 làm mô hình overfit mạnh hơn lên quan hệ đã thấy (`seen`)**, trái ngược với kỳ vọng kéo Recall ở `m=15`.

2. **Tốc độ thực tế đạt được từ hạ tầng V6 (đo trực tiếp từ log):**
   * **Train nhanh hơn ~2×:** `3.1–3.5 it/s` $\to$ **`6.1–6.6 it/s`** (`~13.5` phút/epoch xuống **`~6.5`** phút/epoch trên `Wiki-ZSL`).
   * **Eval nhanh hơn ~4–5×:** `1.4–4.9 it/s` $\to$ **`6.6–19 it/s`** (`FewRel m=15` từ `3.9` phút xuống **`0.8`** phút).
   * Trong đó **Intra-Batch 1D DP** chỉ đóng góp khoảng **`1.2–1.4×`** (cắt 22.4% token train, 34.3% token eval và chặn đỉnh VRAM để tránh phải checkpoint 100%); phần tăng tốc lớn còn lại đến từ **`eval FP16`**, bỏ các điểm đồng bộ CPU–GPU mỗi step, thu gọn `gate` (`302M -> 4.72M`) + `AdamW(fused=True)`, và Pre-tokenization.

3. **Hai đính chính quan trọng về lịch sử code:**
   * **V6 không hoàn toàn "100% đồng hình toán học":** Chỉ nhóm `1D DP + Early Gather + Auto-VRAM Prefix Ckpt + Pre-tok O(1) + Zero-Sync` mới không làm thay đổi score toán học (chỉ gây sai số dấu phẩy động rất nhỏ như đổi seed). Ngược lại, **3 thay đổi** còn lại trong V6 — **`self.gate` (`302M -> 4.72M`)**, **sửa `TrainCollator.get_negative()`** (luôn đủ 4 ứng viên thay vì 11–12% bị co còn 3), và **`eval()` chuyển sang FP16** — **có thể thay đổi metrics** và chưa từng được chạy ablation đa seed riêng.
   * **`graph_scale = 255.0 / (total_size - 1)` là thay đổi do V7 tự thêm vào cả Hop 1:** Mục 1.4 từng coi mức co `3.75×` là đặc điểm của Baseline, nhưng thực tế cả Baseline gốc lẫn V6 **không hề có `graph_scale`**; chính commit V7 (`69cf31c`) đã đưa `graph_scale` vào [`_reason_step`](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L224-L225), áp dụng cho **cả Hop 1 lẫn Hop 2** mà chưa ablation.

---

## Phần 2: 14 Sai Sót Thực Tế & Bài Học Kinh Nghiệm Xương Máu

### Sai lầm 1 (Học thuật): Áp dụng máy móc `Split-BERT (6/6)` từ bài toán MNLI sang kiến trúc G-NSR gây tụt nặng ~4.5% – 5% F1

* **Chuyện gì đã xảy ra:** Khi chạy thử **Cách A + B** (tách 6 tầng đầu của BERT đọc riêng Schema và Câu, ghép ở tầng 7–12) trên `Wiki-ZSL m=5`, kết quả thực tế bị tụt xuống:
  $$\text{Precision} = \mathbf{88.84\%}, \quad \text{Recall} = \mathbf{85.97\%}, \quad \text{F1} = \mathbf{87.39\%}$$
  (so với mức `91.94%` ở epoch 0 và `92.54%` ở epoch 1 của log gốc trên `seed 0`).
* **Tại sao dự đoán lý thuyết lại sai lệch so với thực tế?**
  1. Trong bài báo *DeFormer* (MNLI/QQP), toàn bộ từ đầu vào đều thuộc từ vựng đã được Google pre-train sẵn và đầu phân loại đặt trực tiếp trên `[CLS]`.
  2. Ngược lại, G-NSR thêm **6 token đặc biệt hoàn toàn mới** (`[H], [T], [HEAD], [/HEAD], [TAIL], [/TAIL]`) với **embedding khởi tạo ngẫu nhiên 100%** ở đầu buổi train!
  3. Tầng Head phía trên BERT của G-NSR **không hề có phép nhân tương tác (`r * e`)** giữa Schema và Câu, mà chỉ nối ghép cộng tính `cat([relation, entity]) -> Linear`. Nghĩa là **100% gánh nặng so khớp chéo giữa `[H]/[T]` (Schema) và `[HEAD]/[TAIL]` (Câu) dồn hoàn toàn lên 12 tầng Cross-Attention bên trong BERT**. Chặt mất 6 tầng Cross-Attention đầu khiến 6 thẻ mới mất nửa chiều sâu mạng để học đối chiếu chéo trong 3 epochs!
* **Bài học rút ra:**  
  > *Không bao giờ sao chép kỹ thuật cắt/nén Encoder từ một bài báo khác mà không kiểm tra 2 điều kiện: (i) mô hình có dùng special tokens mới khởi tạo ngẫu nhiên hay không, và (ii) tầng Head phía trên có cơ chế đối sánh tương tác bù đắp hay đang phụ thuộc 100% vào Cross-Attention của Encoder.*

---

### Sai lầm 2 (Toán học Tối ưu hóa): Tự ý thêm hệ số chia chuẩn `/ 16.0` và đổi chiều đầu ra `self.gate` làm lệch động lực hội tụ trong 3 epochs

* **Chuyện gì đã xảy ra:** Trong bản thử nghiệm `Split-BERT`, để "tránh bão hòa Sigmoid", chúng ta đã chia `imply_logits` cho `16.0`, đổi `self.gate` từ xuất **`1` số vô hướng** sang vector **`3072` chiều**, và thêm `scaler.unscale_(optimizer)` trước `clip_grad_norm_`.
* **Nguyên nhân gây mất điểm:**
  * Code gốc không chia chuẩn khi tính tích vô hướng `imply_logits`. Việc chia cho `16.0` làm **đạo hàm truyền ngược về `proj1, proj2` bị thu nhỏ đi 16 lần**. Chỉ với 3 epochs, ma trận kéo theo `weights` chưa kịp hội tụ về `0/1` sắc nét mà kẹt quanh `0.5`, bơm nhiễu đều lên mọi câu!
  * Đổi `self.gate` từ `1` scalar sang `3072` chiều làm thay đổi cấu trúc pha trộn lồi chuẩn của Công thức (11) bài báo.
* **Bài học rút ra:**  
  > *Khi mục tiêu là **Lossless Speedup (tăng tốc bảo toàn 100% điểm gốc)**, tuyệt đối không tự ý thay đổi tỷ lệ scale của logit hay cấu trúc toán học của hàm mục tiêu/cổng trộn nếu không tune lại toàn bộ lịch Learning Rate.*

---

### Sai lầm 3 (Kỹ thuật Bộ nhớ): Hiệu ứng "Đỉnh bộ nhớ cục bộ" (*Worst-Case Bucket Spike*) của `BucketedBatchSampler` trên GPU `14.56 GiB`

* **Chuyện gì đã xảy ra:** Khi chạy `Wiki-ZSL` trên **Google Colab Tesla T4 (`14.56 GiB` VRAM)** với `BucketedBatchSampler` (chưa bật checkpointing), 16 bước đầu tiên chạy rất nhanh (`1.11 it/s`), nhưng đến đúng **`step 16`** thì sập lỗi:
  `torch.OutOfMemoryError: Tried to allocate 36.00 MiB. GPU 0 has a total capacity of 14.56 GiB...`
* **Nguyên nhân gốc rễ:** `BucketedBatchSampler` **gom toàn bộ 32 câu dài nhất của siêu lô (`L ~ 105` token) vào chung một mini-batch**. Đúng tại batch dài nhất đó, activation của 12 tầng BERT trên `256` chuỗi chạm trần `14.55 GiB` và thiếu đúng `36 MiB`.
* **Bài học rút ra:**  
  > *Trên GPU tầm trung (12–16 GB), phải tính ngưỡng an toàn VRAM theo **batch dài nhất (Worst-Case Batch)** chứ không tính theo độ dài trung bình.*

---

### Sai lầm 4 (Bẫy Dữ liệu ngầm): Nguy cơ phá vỡ tính ngẫu nhiên của `test.json` khi sắp xếp độ dài liên lô

* **Phát hiện quan trọng:** Trong cả `FewRel` và `Wiki-ZSL`, file `test.json` gốc xếp các câu **nhóm liền kề theo từng quan hệ** (trên `10,500` câu test của `FewRel m=15`, chỉ có đúng `14` lần đổi nhãn!).
* **Bẫy kỹ thuật:** Nếu sort thẳng `test.json` theo độ dài câu để giảm padding, các câu cùng độ dài và nằm cạnh nhau sẽ gom thành batch chỉ chứa `1–2` quan hệ giống nhau, làm mất tính đa dạng câu neo (*Anchor Diversity*) của Global Reasoner.
* **Cách giải quyết triệt để hiện tại:** **Bỏ hoàn toàn việc sắp xếp liên lô**, giữ `shuffle=True` chuẩn của `DataLoader` và chỉ hoán vị **nội bộ từng batch** trong `_encode_boundaries` rồi hoàn trả qua `inv_perm` — miễn nhiễm 100% với sai lầm này!

---

### Sai lầm 5 (Kỹ thuật Phần mềm & Phiên bản): Phụ thuộc API nội bộ `transformers` và bản sửa gộp nhiều giả thuyết

* **Chuyện gì đã xảy ra:** Ở bản sửa đầu tiên, import trực tiếp `from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask_for_sdpa` gây `ModuleNotFoundError` trên Colab (`transformers` v5 / Python 3.13); đồng thời sửa gộp nhiều giả thuyết cùng lúc làm không thể cô lập nguyên nhân khi F1 giảm.
* **Bài học rút ra:**  
  > *1. Luôn tuân thủ nguyên tắc **Minimal Diff**: chỉ đổi một giả thuyết độc lập mỗi lần thử.*  
  > *2. Chỉ dùng **Public API** của PyTorch / `transformers` (`self.encoder(input_ids, attention_mask)`, `gradient_checkpointing_enable`).*

---

### Sai lầm 6 (Học thuật — Mới phát hiện): Sự suy biến đại số $l^-(\mathbf{x}^+) \equiv -l^+(\mathbf{x}^+)$ trong *Latent-Space Logical Duality* (`LSD-GNSR`) gây tụt `-2.12%` F1

* **Chuyện gì đã xảy ra:** Để tăng tốc gấp đôi, chúng ta thử nghiệm **Phương án A (`LSD-GNSR`)** — chỉ chạy BERT 1 lần trên `positive_template` (`128` chuỗi thay vì `256`), bỏ `negative_template` (với lý luận rằng `100%` template âm chứa ràng buộc kiểu ở `FewRel` `78/78` và `Wiki-ZSL` `106/106` vi phạm Định luật De Morgan), rồi dùng `pos_signer` và `neg_signer` tổng hợp cả hai nhánh từ cùng đầu ra BERT. Kết quả chạy `Wiki-ZSL m=5, seed 0, epoch 0` bị tụt xuống **`89.82%` F1** (`P = 88.84%, R = 90.83%`, giảm `-2.12%` so với `91.94%` của log gốc!).
* **Nguyên nhân toán học gốc rễ:**
  1. Ở bản gốc, nhánh dương đọc $\mathbf{x}^+ = \text{BERT}(\tau_r^+, s)$ và nhánh âm đọc **một văn bản khác** $\mathbf{x}^- = \text{BERT}(\tau_r^-, s)$. Khi sang tập **Zero-Shot chưa từng gặp lúc train**, hiệu $l^+(\mathbf{x}^+) - l^-(\mathbf{x}^-)$ hoạt động như **Prompt Ensembling hai góc nhìn đối nghịch của 12 tầng Cross-Attention BERT** (tận dụng tri thức pre-train của BERT về phủ định `"not"`, `"neither...nor"`).
  2. Khi bỏ `neg_template` khỏi BERT, cả nhánh dương (học nhãn $y$) lẫn nhánh âm (học nhãn $1 - y$) đều nhận **cùng một biến đầu vào duy nhất $\mathbf{x}^+$**. Tối ưu $\min \text{BCE}(l^+(\mathbf{x}^+), y) + \text{BCE}(l^-(\mathbf{x}^+), 1 - y)$ trên cùng $\mathbf{x}^+$ có nghiệm tầm thường là **$l^-(\mathbf{x}^+) \approx -l^+(\mathbf{x}^+)$**, làm biên đối ngẫu $l^+ - l^- \approx 2l^+(\mathbf{x}^+)$ **suy biến y hệt cấu hình `- w/o. Duality`** (vốn tụt **`-2.49%`** ở Bảng 7 của bài báo gốc tại $m=5$!).
* **Bài học rút ra:**  
  > *Trong Zero-Shot NLP, hai lượt chạy Encoder trên Prompt Khẳng định và Prompt Phủ định không đơn thuần là dư thừa thông tin — chúng là **2 góc nhìn Cross-Attention độc lập** giúp chống sai số tổng quát hóa trên nhãn chưa biết. Không được bỏ nhánh âm khỏi BERT nếu muốn giữ nguyên điểm F1.*

---

### Sai lầm 7 (Toán học Suy luận — Mới phát hiện): Bẫy giản ước hệ số bác bỏ khi chuẩn hóa `topk_vals / topk_vals.sum()` + `LayerNorm` trong `Sound-GNSR`

* **Chuyện gì đã xảy ra:** Trong cùng lần thử nghiệm **COMBO A + B** (`89.82%`), khối `Sound-GNSR` nhân trọng số kéo theo với độ tin cậy tiền đề $c_j = \hat{p}_j^+(1 - \hat{p}_j^-)$, chọn **Top-12** tiền đề rồi **chia chuẩn cho tổng** `topk_vals / topk_vals.sum()` và đi qua `LayerNorm` (`evidence_norm`).
* **Phép chứng minh số học cho thấy lý do phản tác dụng:**
  * Gọi $\mathcal{T}$ là tập mệnh đề Đúng ($c_j \approx 0.90$) và $\mathcal{F}$ là tập mệnh đề Sai ($c_j \approx 0.002$).
  * Khi xét một **mệnh đề đích SAI $i^-$** ($y_{i^-} = 0$): mạng học $w_{j \to i^-} \approx 0.05$ với $j \in \mathcal{T}$ ($1 \to 0$ bị cấm) và $w_{j \to i^-} \approx 0.95$ với $j \in \mathcal{F}$ ($0 \to 0 = 1$).
  * Khi nhân với $c_j$: điểm của tập Đúng là $0.05 \times 0.90 = \mathbf{0.045}$, lớn hơn gấp **23 lần** điểm của tập Sai là $0.95 \times 0.002 = \mathbf{0.0019}$!
  * Hệ quả chết người: **`topk(12)` của mệnh đề SAI $i^-$ vẫn chọn đúng 12 mệnh đề ĐÚNG $\mathcal{T}$** giống hệt mệnh đề ĐÚNG $i^+$, và phép chia `topk_vals / topk_vals.sum()` tính ra $\frac{0.045}{12 \times 0.045} = \frac{1}{12}$, **triệt tiêu sạch hệ số bác bỏ `0.05`**, làm vector chứng cứ $\text{temp}[i^-] \approx \text{temp}[i^+]$!
* **Bài học rút ra:**  
  > *Trước khi chia chuẩn hóa theo hàng (`softmax` hay `v / sum(v)`) cho một bộ tổng hợp chứng cứ logic, phải kiểm tra xem phép chia đó có **vô tình giản ước mất trọng số nhỏ đang dùng để bác bỏ mệnh đề sai** hay không — và tuyệt đối không gộp thử 2 thay đổi học thuật chưa kiểm chứng trong cùng một lần chạy.*

---

### Sai lầm 8 (Hiệu năng Hệ thống — Mới phát hiện): Bật `gradient_checkpointing` toàn thời gian (`1.39 s/it`) & Sort nhầm biến có phương sai nhỏ

* **Chuyện gì đã xảy ra:**
  1. Ở bản Hướng 1 trong [notebook.ipynb](file:///d:/2026.1/NLP/ALL/nsr/notebook.ipynb), bật `gradient_checkpointing` cho cả 12 tầng BERT ở **100% số batch** làm tốc độ trên T4 chậm xuống **`1.39 s/it` (~62 phút/epoch trên `Wiki-ZSL`)**, trong khi `BERT` chiếm tới **`93.77%` tổng FLOPs** nên tính lại toàn bộ Forward làm tăng ~40% tổng thời gian.
  2. Đo đạc thực tế trên `Datasets/` cho thấy độ dài cặp đầu vào có **phương sai của Schema ($\sigma = 8.7$) lớn hơn phương sai của Câu ($\sigma = 6.0$)**. Vì vậy `BucketedBatchSampler` (sort theo độ dài câu giữa các batch) chỉ cắt được **`7.2%`–`8.5%`** token padding mà lại gây ra đỉnh OOM ở `step 16`.
  3. Ngoài ra, vòng lặp train gốc trong `training.py` chứa **3 điểm đồng bộ CPU–GPU ở mọi step** (`if torch.isnan(loss).any():`, `torch.cuda.empty_cache()`, `loss.item()`).
* **Cách giải quyết triệt để hiện tại:** Thay bằng **Intra-Batch 1D DP** trên *tổng độ dài cặp thực tế* (cắt **`22.4%` token Train**, **`34.3%` token Eval**, **`39.8%–55.3%` chi phí $L^2$** mà giữ nguyên 100% batch) + **Auto-VRAM Prefix-Budget Checkpointing** (chỉ bật checkpoint cho chùm cuối vượt ngưỡng VRAM, ~65–70% token chạy tốc độ gốc không checkpoint) + **Zero-Sync Loop**.

### Bài học 9 (Toán học Multi-Hop & Zero-Shot RE): Multi-Hop muốn thắng ở ZSRE phải tái cảm ứng đối ngẫu (`LayerNorm + Zero-Init`) và cân bằng `1:1` theo cặp

* **Vì sao các biến thể Multi-Hop ngây thơ thất bại:**
  1. Nhân trực tiếp ma trận kề $W^2$ phá vỡ tính chất triệt tiêu bằng chứng giả `1:1` giữa nửa True và nửa False (gây tỷ lệ lệch `2:1`).
  2. Đưa thẳng đầu ra `v1` chưa chuẩn hóa vào phép nhân `proj1 @ proj2.T` ở Hop 2 dễ làm phình chuẩn vector `20x–50x` -> bùng nổ bình phương `400x–2500x` trong `FP16` và phá phân phối ngay `epoch 0`.
  3. Đánh trọng số nguồn theo hàng (`row-sum`) làm mất hệ số từ chối `0.05` (lặp lại Sai lầm 7).
  4. Dùng các thủ thuật phá vỡ thông tin thực thể như *Entity Masking* làm giảm *Type Constraints* (`-4.14%`), hay gom cụm *Entity-MicroBatch* phá vỡ `shuffle=True` ở Eval (lặp lại Sai lầm 4).
* **Nguyên lý vàng từng đúc kết (`CG-2Hop-GNSR`):** Muốn suy luận 2-hop tương thích `FP16` và giữ đối xứng phản đảo, ta đã chuẩn hóa `v1` bằng `F.layer_norm` trước cầu nối **Zero-Init Residual (`bridge_mlp`)**, tái cảm ứng đồ thị ở Hop 2 bằng `_reason_step`, và nhân `cert` đối xứng theo cặp `|p1_T - p1_F|`. *(Tuy nhiên, kiểm chứng đa seed ở Mục 1.5 và Sai lầm 10–13 bên dưới cho thấy bản thân 4 giả định toán học đằng sau thiết kế này vẫn còn lỗ hổng khiến V7 bị overfit và tụt điểm.)*

---

### Sai lầm 10 (Phương pháp Thực nghiệm & Tái lập): Kết luận từ `1 seed × ep0` trong khi RNG không cố định theo seed & Eval bị shuffle ngẫu nhiên

* **Chuyện gì đã xảy ra:** Các mốc `92.33%` (V6) và `89.73%` (V7) đều được kết luận chỉ từ `1 seed × epoch 0`, trong khi thực tế ngay trên **cùng một bộ code và cùng một split `seed`**, hai lần chạy lặp lại trong log cho độ lệch tới **`2.7%–4.5%` F1**:
  * Bản mới `Wiki-ZSL m=5, seed 2` (best): `94.42%` vs `91.05%` (`±3.4%`).
  * Bản gốc `Wiki-ZSL m=10, seed 4` (`ep1`): `87.41%` vs `83.82%` (`±3.6%`).
  * Bản gốc `FewRel m=15, seed 3` (`ep0`): `80.46%` vs `84.96%` (`±4.5%`).
  * Bản gốc `Wiki-ZSL m=15, seed 3` (`ep0`): `78.01%` vs `80.70%` (`±2.7%`).
* **Nguyên nhân gốc rễ trong code ([main.py](file:///d:/2026.1/NLP/ALL/nsr/main.py), [utils.py](file:///d:/2026.1/NLP/ALL/nsr/utils.py)):**
  1. `set_seed(42)` chỉ được gọi **đúng 1 lần lúc import** ([main.py#L43-L52](file:///d:/2026.1/NLP/ALL/nsr/main.py#L43-L52)); biến `args.seed = s` ([main.py#L388](file:///d:/2026.1/NLP/ALL/nsr/main.py#L388)) chỉ dùng để mở thư mục split dữ liệu. Vì vậy khởi tạo head, 6 embedding token mới, thứ tự shuffle và mẫu âm của seed `k` phụ thuộc vào số seed đã chạy trước đó — hễ crash và `--resume` là seed `k` chạy bằng một luồng RNG hoàn toàn khác.
  2. `Eval` dùng `DataLoader(..., shuffle=True)` ([utils.py#L34](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L34)) không cố định `generator`: vì Reasoner suy luận chéo giữa 32 câu trong batch, mỗi lần eval là một lần bốc thăm tổ hợp câu neo khác nhau.
  3. Chưa tách ablation mà đã gộp **8 thay đổi** (3 thay đổi của V6 + 4 thay đổi của V7 + `eval FP16`) vào cùng một lần chạy `271126/`, đồng thời file gốc [gnsr_wikizsl_m15.jsonl](file:///d:/2026.1/NLP/ALL/nsr/logs/gnsr_wikizsl_m15.jsonl) đang `0 byte` nên không còn mốc đối chiếu `seed 0` gốc.
* **Bài học rút ra:**  
  > *1. Bắt buộc gọi `set_seed(1000 + s)` ngay đầu mỗi vòng lặp seed trước `Trainer(args)`, và truyền `generator` cố định cho `DataLoader` tập Eval (vẫn giữ `shuffle=True` để tránh Sai lầm 4).*  
  > *2. Tuyệt đối không kết luận từ `1 seed × ep0`; phải đo tối thiểu `3–5` seed trên epoch cố định (hoặc chọn epoch trên `dev.json`) và tách ablation từng thay đổi một.*

---

### Sai lầm 11 (Học thuật — Sai giả thuyết đồ thị): Nhầm `imply_labels` là đồ thị bắc cầu ngữ nghĩa `A → B → C` trong khi thực chất nó là đồ thị hạng 2 có đường kính bằng `1`

* **Chuyện gì đã xảy ra:** Động lực của V7 là con số `18.3%–30.8%` câu cần 2-hop để chạm đồng minh cùng quan hệ (`Mont Blanc → Scafell Pike → High Raise`). Tuy nhiên khi chạy đa seed, `FewRel m=15` giảm `-1.34%` F1 và Recall giảm sâu hơn Precision.
* **Nguyên nhân toán học gốc rễ ([modeling.py#L314-L315](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L314-L315)):**
  * Ma trận giám sát kéo theo là $Y_{r, c} = \mathbb{I}[y_r \le y_c] = 1 - y_r(1 - y_c)$ — hoàn toàn **không chứa thông tin quan hệ hay thực thể**.
  * Mọi mệnh đề Đúng ($y_r = 1$) được ép nối `1` trực tiếp tới **tất cả** $K/2$ mệnh đề Đúng khác trong batch (kể cả phủ định $\neg p$ của những quan hệ không hề liên quan). Về mặt đại số, ma trận $Y$ chỉ có **hạng 2** và **đường kính đồ thị bằng `1`** — không tồn tại cấu trúc đồ thị thưa cần "mở khóa 2-hop".
  * Vì vậy Hop 2 không thực hiện tam đoạn luận ngữ nghĩa, mà chỉ lặp lại phép phân tách nhị phân Đúng/Sai thêm một lần nữa trên toàn batch $\implies$ tăng công suất khớp tập Train (train loss ep2 tụt thêm `21%–26%`) nhưng tăng overfit sang `unseen`.
* **Bài học rút ra:**  
  > *Trước khi thiết kế Multi-Hop trên một ma trận kề học được, phải kiểm tra **hàm mục tiêu giám sát ma trận đó có thực sự tạo ra đồ thị thưa nhiều bước (đường kính $\ge 2$) hay chỉ là phân hoạch nhị phân đường kính `1`**.*

---

### Sai lầm 12 (Toán học Suy luận — Bẫy phân phối `m=15`): `Hop1-Certainty-Gate (P2)` khuếch đại ~`88%` mẫu Âm hiển nhiên và gây *Confirmation Bias*

* **Chuyện gì đã xảy ra:** Trên ví dụ tay `B = 4` cặp ở [CERTAINTY_GUIDED_2HOP_REPORT.md](file:///d:/2026.1/NLP/ALL/nsr/note/CERTAINTY_GUIDED_2HOP_REPORT.md#L141-L163), `P2` làm nổi bật câu Dương rõ (`1.30×`) và hạ câu mơ hồ (`0.40×`). Nhưng trong batch thật ở `m = 15` (`N = 32, B = 480, K = 960`), phân phối lại đảo chiều hoàn toàn.
* **Chứng minh định lượng trên phân phối batch thật (`m = 15`):**
  1. Ở `m = 15`, có tới **`448 / 480` (`93.3%`)** cặp là quan hệ sai, trong đó phần lớn (~80%) là **Easy Negatives** sai hẳn kiểu thực thể nên cực kỳ dễ phân biệt ($p_1^+ \approx 0.01, p_1^- \approx 0.99 \implies |p_1^+ - p_1^-| \approx 0.98$).
  2. Do đó `P2` gán `speak_w` **cao nhất** cho chính các **Easy Negatives** (`~1.11×`), cao hơn cả các câu Dương rõ (`~0.96×`), đẩy tỷ trọng thông điệp từ nhánh $\neg p$ của Easy Negatives trong tập đỉnh Đúng $\mathcal{T}$ lên tới **`~87.8%`**, còn toàn bộ câu Dương thật chỉ chiếm **`~5.2%`**. Đồng thời các câu cầu nối/hard negatives bị nén xuống `0.41×–0.49×`, và trị trung bình `mean(cert)` bị dịch từ Train (`M=4`, `~0.81`) sang Eval (`M=15`, `~0.89`).
  3. Nghiêm trọng hơn, trong Zero-Shot RE các nhãn "hố đen" (`opposite of`, `field of work`, `member of sports team`) thường đoán **sai rất tự tin** ($|p_1^+ - p_1^-| \approx 0.9$). `P2` không phân biệt được "tự tin đúng" với "tự tin sai", nên khuếch đại chính những ca sai tự tin này sang Hop 2 (*Confirmation Bias*) — khớp với việc `Pred/Gold Imbalance` ở `Wiki-ZSL m=10` seed 0–1 tăng gấp đôi (`0.029 -> 0.075` và `0.041 -> 0.080`).
* **Bài học rút ra:**  
  > *Không bao giờ thiết kế trọng số phân phối từ một ví dụ tay `B = 4` có tỷ lệ cân bằng rồi áp thẳng sang batch thật `B = 480` ở `m = 15` nơi `93.3%` là cặp âm — và đừng bao giờ dùng `|p+ - p-|` thô làm trọng số truyền tin khi mô hình Zero-Shot có lỗi tự tin sai cao.*

---

### Sai lầm 13 (Kiến trúc & Đại số): `LayerNorm(v1)` xóa tín hiệu biên độ, xung đột trọng số dùng chung, đường tắt Hop 2 và `graph_scale` chưa kiểm chứng

* **Bốn cơ chế cộng hưởng làm V7 yếu đi ngay từ `ep0` và làm V6 khó tách bạch:**
  1. **`F.layer_norm(v1)` ([modeling.py#L295](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L295)) xóa tín hiệu chuẩn `||v1||`:** Theo đính chính ở Mục 1.1(4), Reasoner gốc tách mệnh đề Đúng và Sai chủ yếu qua **biên độ vector `temp`** (hàng Đúng cộng đồng dấu nên chuẩn lớn, hàng Sai bị triệt tiêu nên chuẩn nhỏ). `F.layer_norm(v1)` chia cho độ lệch chuẩn đã **xóa sạch thông tin biên độ này** trước khi đưa vào `bridge_mlp`.
  2. **Xung đột trọng số dùng chung & đường tắt khuếch đại:** Hop 1 (`v0`) và Hop 2 (`v_bridge = v0 + bridge_mlp(u1)`) có phân phối và chuẩn khác nhau nhưng lại dùng chung `proj1, proj2, gate, classifier`. Khi Hop 1 đạt ~98–99% trên tập Train từ Epoch 1, `bridge_mlp` (`4.72M` tham số) học nhanh đường tắt *"khuếch đại thêm dự đoán Hop 1"* để ép `loss2` xuống `0.02`, nhưng khi sang Test Zero-Shot đường tắt này khóa chặt lỗi Hop 1; đồng thời việc giảm giám sát Hop 1 xuống `1/3 * loss1` khiến biểu diễn nền học chậm hơn ngay từ Epoch 0 (`FewRel m=15` ep0 thua ở cả 3 seeds).
  3. **`graph_scale = 255.0 / (total_size - 1)` ([modeling.py#L224-L225](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L224-L225)) chưa ablation:** Không có ở Baseline/V6 mà do V7 tự thêm vào **cả Hop 1**; tại `m=15` (`K=960`), hệ số `0.266` bóp tổng đóng góp của 32 mệnh đề Dương đúng từ `32` xuống còn `8.5` (**yếu đi `3.76×`**) trong khi 448 mệnh đề phủ định $\neg p$ tăng từ `96` lên `119.2`.
  4. **Đánh đồng V6 là "lossless 100%":** Trong V6, chỉ `1D DP + Prefix Ckpt + Pre-tok + Zero-Sync` là bảo toàn toán học; còn thu nhỏ `gate` (`302M -> 4.72M`), sửa `get_negative()` và chuyển `eval()` sang FP16 đều **có** khả năng làm thay đổi điểm số và động lực hội tụ (`AdamW` trên `302M` vs `4.72M` tham số).
* **Bài học rút ra:**  
  > *1. Không dùng `LayerNorm` xóa chuẩn của một vector mà cơ chế phân loại của mô hình đang dùng chính chuẩn đó để tách lớp.*  
  > *2. Không ép hai tầng có phân phối đầu vào khác nhau (`v0` vs `v_bridge`) dùng chung một bộ `proj1/proj2/gate/classifier`, và luôn tách bạch rõ thay đổi nào là **lossless hệ thống** vs thay đổi nào **đụng vào toán học/kiến trúc**.*

---

### Sai lầm 14 (Cảnh báo Rò rỉ Dữ liệu Tiềm ẩn — *Zero-Shot Data Leakage*): Lấy bù mẫu âm từ `self.pos_schemas` làm lộ tập nhãn `unseen`

* **Chuyện gì đã xảy ra:** Trong tài liệu đề xuất [ZSRE_UNIFIED_IMPROVEMENT_METHODS.md#L250](file:///d:/2026.1/NLP/ALL/nsr/note/ZSRE_UNIFIED_IMPROVEMENT_METHODS.md#L250), đoạn code dự thảo sửa `TrainCollator.get_negative()` khi một batch có ít hơn `M` quan hệ duy nhất đã viết:
  `extra = [r for r in self.pos_schemas if r != gold_rel and r not in neg_pool]`
* **Vì sao cực kỳ nguy hiểm trong Zero-Shot RE:** `BaseCollator` nạp `self.pos_schemas` từ file `*_prompts.json` chứa **toàn bộ 80 quan hệ (`FewRel`) hoặc 113 quan hệ (`Wiki-ZSL`)**, bao gồm cả **$m$ quan hệ `unseen` của tập `dev` và `test`**! Dù đoạn code này chưa đưa vào `utils.py` hiện tại, nếu sử dụng nguyên văn sẽ gây **rò rỉ nhãn `unseen` vào lúc Train**, vi phạm điều kiện $R^s \cap R^u = \emptyset$.
* **Bài học rút ra:**  
  > *Mọi thao tác lấy mẫu âm bổ sung trong lúc Train bắt buộc phải lấy từ danh sách quan hệ có trong `train.json` (`train_labels`), tuyệt đối không lấy từ `self.pos_schemas` hoặc `*_prompts.json`.*

---

## Phần 3: Bảng Đối Chiếu Toàn Bộ 7 Phiên Bản & Định Hướng Tiếp Theo

| Phiên bản | Thiết kế cốt lõi | Kết quả Metrics thực tế | Đỉnh VRAM T4 (`14.56 GiB`) | Tốc độ Train trên T4 / Server | Trạng thái & Kết luận |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. G-NSR Gốc (Repo ban đầu)** | `gate` **302M** + `eval` FP32 + no ckpt | `FewRel m=15`: `89.39%` *(3 seeds)*; `Wiki m=10`: `89.27%` *(5 seeds)* | `> 17.5 GiB` ❌ | `~3.1–3.5 it/s` *(OOM T4 / GPU 24GB ở m15)* | Mốc Baseline gốc; mất ổn định ở `Wiki m=5 s4` (`55.6% -> 69.3%`) |
| **2. Thử nghiệm 1 (`Split-BERT 6/6`)** | Cắt `6/6` BERT + chia `/16.0` + `gate` 3072d | `Wiki-ZSL m=5`: **`87.39%`** (`-4.55%` ❌) | `~6–7 GiB` | Nhanh nhưng mất F1 | **Loại** — Cắt mất 6 tầng Cross-Attention |
| **3. Hướng 1 cũ (Chưa ckpt)** | 12L BERT + `gate` `4.72M` + `BucketedBatchSampler` | Bảo toàn | `14.59 GiB` ❌ | `~0.90 s/it` (`1.11 it/s`) | **OOM ở step 16** tại bucket toàn câu dài |
| **4. Hướng 1 cũ (Full 12L ckpt)** | 12L BERT + `gate` `4.72M` + Full 12L ckpt | Bảo toàn | `~5.5 GiB` | **`1.39 s/it`** (`~62 p/ep`) | An toàn VRAM nhưng quá chậm vì ckpt 100% |
| **5. Thử nghiệm 2 (`COMBO A + B`)** | `LSD` bỏ `neg_template` + `Sound` chuẩn hóa `topk` | `Wiki-ZSL m=5`: **`89.82%`** (`-2.12%` ❌) | `~9.5 GiB` | Nhanh | **Loại** — Dính 2 bẫy đại số (Sai lầm 6 & 7) |
| **6. Hạ tầng Tối ưu Tốc độ (`V6`)** | **Lossless hệ thống:** `Pre-tok O(1) + 1D DP + Prefix Ckpt + Zero-Sync`<br>**Cần kiểm chứng riêng:** `gate 4.72M` + sửa `get_negative` + `eval FP16` | `Wiki-ZSL m=5`: `92.33%` *(mới đo 1 seed ep0; chưa chạy đa seed độc lập)* | **`~9.5–10.5 GiB`** *(Tự điều chỉnh theo GPU)* | **`~6.1–6.6 it/s`** *(~2× train, ~4–5× eval; trong đó DP góp ~1.2–1.4×)* | **Nền tảng tốc độ/VRAM cần chốt mốc đa seed riêng** *(trước đây ngộ nhận lossless 100%)* |
| **7. Thử nghiệm V7 (`CG-2Hop-GNSR`)** | **Hạ tầng V6 + `P1` (`bridge_mlp` `4.72M` Zero-Init + `LayerNorm`) + `P2` (`cert` gate) + `graph_scale` + `(1/3)L1 + (2/3)L2`** | `Wiki m=15 s0 ep0`: `89.73%` *(1 seed)*<br>**Đa seed (`271126/`):** `FewRel m=15` **`88.05%`** (`-1.34%`); `Wiki m=10` `89.37%` (last `88.44%`); `Wiki m=5` s1–3 **`93.24%`** (`-1.67%`) | Tương đương V6 | Tương đương V6 | **Loại / Cần sửa ❌** — Overfit tập train (`loss -21..26%`), tụt `Best->Last` mạnh hơn và dính Sai lầm 10–13 |

### Định hướng kế tiếp sau các bài học 10–14
1. **Bước 0 (Sửa chuẩn đo trước khi thử nghiệm tiếp):** Đặt `set_seed(1000 + s)` ngay đầu mỗi seed trong [main.py](file:///d:/2026.1/NLP/ALL/nsr/main.py#L388), cố định `generator` cho `Eval` `DataLoader` trong [utils.py](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L34), báo cáo điểm ở epoch cố định (hoặc chọn trên `dev.json` có sẵn trong `Datasets/`), và chạy tách riêng **V6 thuần** trên 5 seeds (kèm đối chiếu `gate 302M vs 4.72M`) để chốt nền sạch.
2. **Thay thế V7 bằng các hướng đánh đúng 3 nguồn lỗi thật trong `/logs`:**
   * *Độ ổn định & lệch mục tiêu Train–Test:* `Dual-Margin Listwise Loss + JSD Consistency` (0 tham số mới, giữ nguyên Reasoner 1-hop) + `CPU EMA` / `Seen-Schema Dropout` (bảo toàn 100% *Type Constraints*, `0` VRAM GPU).
   * *45% lỗi trùng kiểu thực thể & ngược chiều `[HEAD] <-> [TAIL]`:* Khởi tạo ngữ nghĩa 6 special tokens + `Between-Entity Predicate Pooling` (tính ngay trong vòng lặp DP trước khi giải phóng `out`) qua **Zero-Init Residual**.
   * *Đóng góp kiến trúc Logic thay cho 2-Hop toàn batch:* **Intra-Sentence Mutual-Exclusion Reasoner** (chỉ áp Self-Attention loại trừ giữa $M$ ứng viên của **cùng 1 câu** — đúng 100% với ZSRE đơn nhãn, không bị loãng bởi `93.3%` Easy Negatives như đồ thị toàn batch).
   * *25–49% lỗi hố đen bias dùng chung (`EM-NullCalib`):* Coi là bước hiệu chỉnh hậu xử lý bổ trợ (luôn báo cáo song song **Raw** và **+Calib**).

> **Ghi chú cuối:**  
> - Chi tiết phần tối ưu hệ thống (**Phiên bản 6**) xem tại [LOSSLESS_OPTIMIZATION_LECTURE_GUIDE.md](file:///d:/2026.1/NLP/ALL/nsr/note/LOSSLESS_OPTIMIZATION_LECTURE_GUIDE.md).  
> - Danh sách sàng lọc phương pháp ZSRE xem tại [ZSRE_UNIFIED_IMPROVEMENT_METHODS.md](file:///d:/2026.1/NLP/ALL/nsr/note/ZSRE_UNIFIED_IMPROVEMENT_METHODS.md) *(lưu ý tránh lỗi lấy bù mẫu âm từ `self.pos_schemas` ở Sai lầm 14)*.  
> - Báo cáo đề xuất **`CG-2Hop-GNSR` (Phiên bản 7)** cũ xem tại [CERTAINTY_GUIDED_2HOP_REPORT.md](file:///d:/2026.1/NLP/ALL/nsr/note/CERTAINTY_GUIDED_2HOP_REPORT.md) *(đã được kiểm chứng & đính chính tại Mục 1.5 và Sai lầm 10–13 của tài liệu này)*.
