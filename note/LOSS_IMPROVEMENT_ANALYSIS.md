# Giải Phẫu Bản Chất Code, Phản Biện Đa Phương Án & Xếp Hạng Cải Tiến Hàm Loss cho G-NSR (`improve/01`)

> **Tài liệu này khác gì so với việc chỉ đọc Paper?**  
> Bài báo gốc ([2026.findings-acl.1492.pdf](file:///d:/2026.1/NLP/ALL/nsr/2026.findings-acl.1492.pdf)) chỉ mô tả ý tưởng lý thuyết trên giấy, còn **hiệu quả thực sự của hàm Loss khi huấn luyện lại phụ thuộc vào cơ chế tensor thật** bên trong [modeling.py](file:///d:/2026.1/NLP/ALL/nsr/modeling.py), [utils.py](file:///d:/2026.1/NLP/ALL/nsr/utils.py) và [training.py](file:///d:/2026.1/NLP/ALL/nsr/training.py) trên nhánh `improve/01` (và tránh tuyệt đối 14 sai lầm đã đúc kết trong [IMPROVEMENT_JOURNEY_AND_LESSONS.md](file:///d:/2026.1/NLP/ALL/nsr/note/IMPROVEMENT_JOURNEY_AND_LESSONS.md)).  
> Khi đọc thẳng vào code thật, ta phát hiện ra **một phương án cải tiến hàm Loss cực kỳ đơn giản (chỉ 4 dòng code, `0` siêu tham số mới, `0` tham số mô hình mới)** nhưng đánh trúng đúng điểm yếu của code hiện tại.

---

## Phần 1: Giải Phẫu Bản Chất Thật Của Code `improve/01` (5 Sự Thật Không Có Trong Paper)

### Sự thật Code #1 ([`utils.py` gốc](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L219-L253)): Lý do lịch sử khiến tác giả gốc phải dùng BCE rời rạc — nay đã được gỡ bỏ trên `improve/01`

* **Ở code gốc (`9384039`):** Hàm `TrainCollator.get_negative()` lấy mẫu ngẫu nhiên trên cả `relations` rồi dùng `set(get_negative(relations) + [b['relation']])` mà **không loại nhãn đúng trước**. Hệ quả là ~11–12% số câu trong batch bị co từ `M = 4` xuống còn `M = 3` ứng viên! Khi tổng số mệnh đề trong batch dao động bất quy tắc (`122..128`), tác giả gốc **không thể reshape `.view(N, M)`**, nên buộc phải trải phẳng mọi mệnh đề thành 1D rồi dùng `BCE` rời rạc — dù sang lúc Eval ([training.py#L123-L125](file:///d:/2026.1/NLP/ALL/nsr/training.py#L123-L125)) vẫn dùng `.view(N, -1)` + `argmax`!
* **Trên nhánh `improve/01`:** Lỗi này đã được sửa triệt để ở [`TrainCollator.get_negative()`](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L219-L222) (`neg_pool = [r for r in relations if r != gold_rel]`). Mọi câu trong cùng một mini-batch bây giờ **luôn có cùng số lượng ứng viên $M_{\text{eff}}$ bằng nhau** $\implies$ ta hoàn toàn có thể gom nhóm theo từng câu `.view(N, M)` để tối ưu đúng phép thi thật mà không cần sửa kiến trúc mạng!

---

### Sự thật Code #2 ([modeling.py#L83](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L83), [#L232-L246](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L232-L246)): Chứng minh đại số vì sao `temp` chiếm `98.4%` biên độ logit và khiến nhánh cục bộ "ngủ quên"

Khác với hình vẽ trong Paper, code thực tế làm 3 việc:
1. Khối `Sign` kết thúc bằng `LayerNorm` ([modeling.py#L83](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L83)), nên mỗi vector mệnh đề cục bộ $\mathbf{v}_i$ có chuẩn cố định $\|\mathbf{v}_i\|_2 \approx \sqrt{3072} \approx 55.4$.
2. `temp = torch.matmul(weights, triplet_embeds)` ([modeling.py#L239](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L239)) **cộng trực tiếp theo hàng mà KHÔNG chia chuẩn cho tổng trọng số**.
3. Cuối cùng đi qua một tầng tuyến tính đơn `self.classifier` ($\mathbf{w}_{\text{cls}}^\top \mathbf{x} + b_{\text{cls}}$, [modeling.py#L246](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L246)).

Gọi điểm chiếu cục bộ $u_c = \mathbf{w}_{\text{cls}}^\top \mathbf{v}_c$ bằng $+a$ nếu $c$ là mệnh đề Đúng và $-a$ nếu $c$ là mệnh đề Sai ($a > 0$). Do tính tuyến tính, logit cuối cùng của mệnh đề $i$ là:

$$l_i = \lambda_i u_i + (1 - \lambda_i)\sum_{c \neq i} w_{i, c} u_c + b_{\text{cls}}$$

Với một batch có $B = N \cdot M$ mệnh đề Đúng ($128$ lúc Train) và $B$ mệnh đề Sai ($128$ lúc Train):
* **Hàng của mệnh đề Đúng ($y_i = 1$):** Bị `imply_loss` ép $w_{1 \to 1} \approx 1$ và $w_{1 \to 0} \approx 0$. Vậy hàng $i$ cộng $B - 1 = 127$ vector Đúng $\implies \mathbf{w}_{\text{cls}}^\top \text{temp}_i \approx \mathbf{+127a}$.
* **Hàng của mệnh đề Sai ($y_i = 0$):** Bị `imply_loss` ép $w_{0 \to 1} \approx 1$ và $w_{0 \to 0} \approx 1$ (*Principle of Explosion*). Vậy hàng $i$ cộng $128$ vector Đúng ($+a$) và $127$ vector Sai ($-a$), tự triệt tiêu gần sạch $\implies \mathbf{w}_{\text{cls}}^\top \text{temp}_i \approx \mathbf{+a}$.

> [!IMPORTANT]
> **Hai hệ quả sống còn rút ra trực tiếp từ phép toán trên:**
> 1. **Giải thích tận gốc Sai lầm 7 & 13:** Cả mệnh đề Đúng (`+127a`) và mệnh đề Sai (`+a`) đều có `temp` **cùng hướng dương**, chỉ khác nhau ở **độ lớn biên độ**! Bất kỳ phép `LayerNorm(temp)` hay chia cho tổng `weights` nào đều xóa bỏ chênh lệch `127 : 1` này và làm sập mô hình.
> 2. **Tại sao `BCE` làm nhánh cục bộ "đi nhờ xe" (`Free-Riding`):** Hiệu giữa Đúng và Sai ở $\lambda = 0.5$ lúc Train là:
>    $$l^{\text{True}} - l^{\text{False}} = \underbrace{2\lambda a}_{\text{Local: }\mathbf{1.56\%}} + \underbrace{126(1-\lambda)a}_{\text{Global: }\mathbf{98.44\%}}$$
>    *(Lúc Eval $m = 15$, $B = 480$, phần Global phình lên tới **`99.58%`**!).*  
>    Khi dùng `BCE` chấm từng mệnh đề với mốc `0`, chỉ cần biên cục bộ $a$ nhích lên rất nhỏ (`a ≈ 0.08–0.10`), phần `temp` khổng lồ đã tự đẩy $l^{\text{True}} \approx +6.4$ và đủ kéo `pred_loss` về gần `0`! Mô hình **thiếu động lực rèn độ sắc nét cục bộ** cho các cặp quan hệ rất giống nhau (nơi hai hàng `weights` đang gần giống hệt nhau $w_{r_1, c} \approx w_{r_2, c}$, nên phần nền `+127a` tự triệt tiêu khi so kè $l_{n, r_1} - l_{n, r_2}$!).

---

### Sự thật Code #3 ([modeling.py#L134-L135](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L134-L135), [#L258-L264](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L258-L264)): Hai mạng `Sign` độc lập bị lệch tỷ lệ phạt Âm : Dương = `3 : 1`

Khác với Paper (chỉ vẽ 1 khối `Fusion`), code dùng **2 mạng độc lập cực lớn** `pos_signer` và `neg_signer` (`113.3M` tham số — nhiều hơn cả `BERT-base` `109.5M`!).
* Với $M = 4$ ứng viên mỗi câu (1 đúng, 3 sai), trong hàm `BCE` gốc (`pos_loss` lẫn `neg_loss`), **75% số hạng dạy mô hình bác bỏ (từ chối), chỉ 25% dạy khẳng định (nhận diện đúng)**.
* Sự thiên lệch `3 : 1` này lý giải trực tiếp vì sao trong hầu hết các file `logs/` ở cấu hình khó `m=10, 15`, **Recall luôn thấp hơn Precision khoảng `0.8%–1.5%`** (mô hình bị "nhát tay", dễ bỏ sót các quan hệ có biên hẹp).

---

### Sự thật Code #4 ([training.py#L47-L49](file:///d:/2026.1/NLP/ALL/nsr/training.py#L47-L49)): Chuẩn hóa Gradient Toàn cục ngầm (`clip_grad_norm_` trước `unscale_`)

```python
scaler.scale(loss).backward()                                    # nhân gradient lên ~65,536x
torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)     # cắt tổng norm về 1.0
scaler.step(optimizer)                                           # chia trả lại 65,536x
```

Do `clip_grad_norm_` chạy **trước** `scaler.step()` (không gọi `unscale_`), tổng norm của toàn bộ gradient thực tế ở mọi step luôn bị ghim về một hằng số cố định `1.0 / scale` (**Normalized-Gradient AdamW**). *(Lưu ý: Theo **Sai lầm 2**, giữ nguyên cơ chế này để không làm lệch động lực hội tụ 3 epochs).*
* **Ý nghĩa quyết định khi thiết kế Loss:** Việc nhân toàn bộ `loss` với một hằng số là vô nghĩa. Để Loss mới thực sự tăng F1 mà không phá nhịp `imply_loss`, nó phải:
  1. **Phân bổ lại tỷ trọng đạo hàm bên trong `pred_loss`** (dồn lực từ mẫu dễ sang cặp đối thủ khó trong cùng câu).
  2. **Giữ chuẩn L1/L2 của $\nabla \mathcal{L}_{\text{task}}$ khớp sát `1:1` với $\mathcal{L}_{\text{pred}}$ gốc** để giữ nguyên sức nặng tương đối với `imply_loss` (`zeta_1=0.5, zeta_2=1.0`).

---

### Sự thật Code #5 (`Datasets/*_prompts.json` & [utils.py#L38-L69](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L38-L69)): Lỗi De Morgan ở `94%–97.5%` mẫu Âm & Độ nhạy kép của `compute_macro_PRF`

* **`78/80` (`97.5%`)** schema âm ở FewRel và **`106/113` (`93.8%`)** ở Wiki-ZSL nhét chữ `not` vào kiểu thực thể (`"(not a company) was not owned by..."`). Khi gặp cặp âm **đồng kiểu thực thể** (hai công ty thật nhưng không sở hữu nhau), việc ép `neg_labels = 1.0` trực tiếp lên mẫu âm này gây xung đột với tri thức pre-train của BERT.
* Một số ít quan hệ không có `(not ...)` ở mẫu âm (như `opposite of`, `part of`) có nền phân bố $l^-$ lệch chuẩn, dễ trở thành **"nhãn hố đen"** hút hàng trăm False Positives. Trong [`compute_macro_PRF`](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L38-L69), chỉ 1 nhãn hố đen bị hút quá nhiều FP sẽ vừa đánh tụt Precision của chính nó, vừa kéo sập Recall của nhiều nhãn khác cùng lúc!

> *Ghi chú ngắn về cách đọc [logs/](file:///d:/2026.1/NLP/ALL/nsr/logs):* Chỉ dùng `logs/` để xác nhận các triệu chứng cấu trúc chung (như `P > R`, `Best -> Last` tụt ở Ep 2, lỗi cặp đồng kiểu và nhãn hố đen); tuyệt đối **không** dựa vào tên nhãn trong `logs/` để đặt luật riêng hay tune siêu tham số trên `test.json` — mọi tinh chỉnh nếu cần phải thực hiện trên `dev.json`.

---

## Phần 2: Đặt 5 Phương Pháp Cải Tiến Loss Lên Bàn Cân Phản Biện

Thay vì chọn một công thức cảm tính, ta đặt **5 hướng tiếp cận** lên bàn cân và kiểm tra trực tiếp bằng **mô phỏng đạo hàm chính xác** trên 5 tình huống sinh tử trong một mini-batch.

### 2.1. Tổng quan 5 phương pháp

1. **`P1` — `DB-CE + BCE` (*Dual-Branch Intra-Sentence Cross-Entropy Hybrid*, `0` siêu tham số mới ⭐):**
   $$\mathcal{L}_{\text{db-ce}} = \frac{1}{2M}\Big[\text{CE}\big(\mathbf{l}_n^+,\, r_n^*\big) + \text{CE}\big(-\mathbf{l}_n^-,\, r_n^*\big)\Big], \qquad \mathcal{L}_{\text{task}} = \frac{1}{2}\mathcal{L}_{\text{pred}} + \frac{1}{2}\mathcal{L}_{\text{db-ce}}$$
   *(Khi `wo_duality`: dùng $\frac{1}{M}\text{CE}(\mathbf{l}_n^+, r_n^*)$).*

2. **`P2` — `P1` + Nhãn mềm nhẹ (`ε = 0.05`) trên nửa `BCE` + Mask bỏ đường chéo `imply_loss` (`1` siêu tham số chuẩn):**  
   Giữ nguyên toàn bộ `P1`, chỉ làm mềm mục tiêu của riêng nửa `BCE` về `{0.025, 0.975}` (tuyệt đối **không** làm mềm `imply_loss`!) và thêm mask $i \neq j$ cho `imply_loss` khớp Công thức (13) bài báo.

3. **`P3` — `DMC-Loss` (*Joint Dual-Margin CE* trên hiệu gộp $\bar{s}_{n,r} = \frac{l^+ - l^-}{2}$ + $\gamma = 0.5, \tau = 1.0, \epsilon = 0.05$):**  
   Đặt hàm `CrossEntropy` trực tiếp lên hiệu điểm $\bar{s}_{n,r}$ thay vì đặt riêng trên `l+` và `-l-`.

4. **`P4` — Hai phương án "Tưởng Đẹp Nhưng Bị Bóc Trần Khi Tính Đạo Hàm":**
   * **`P4a` (*ZLPR Loss thuần* — Su et al., 2022):** $\mathcal{L}_{\text{ZLPR}} = \ln(1 + e^{-l_{r^*}}) + \ln(1 + \sum_{r \neq r^*} e^{l_r})$.
   * **`P4b` (*Pure CE* — Xóa bỏ hoàn toàn `BCE`):** Chỉ giữ $\mathcal{L}_{\text{db-ce}}$ hoặc $\mathcal{L}_{\text{rank}}$ và bỏ $\mathcal{L}_{\text{pred}}$.

5. **`P5` — Hai phương án can thiệp sâu hơn (`Local Alignment` & `Implication Loss`):**
   * **`P5a` (*Local Schema–Entity Alignment*):** Thêm một loss phụ $\lambda \cdot \text{CE}(\cos(\mathbf{r}^+, \mathbf{e}^+) / \tau)$ ngay tại tầng `pos_signer` (dòng 221, trước Reasoner) để phá thế `98.4%` `temp` domination.
   * **`P5b` (*Sửa `imply_loss` bằng Focal Loss / Label Smoothing / Upweight cặp nội câu*):** Can thiệp trực tiếp vào ma trận $w_{j \to i}$.

---

### 2.2. Bảng Mô Phỏng Đạo Hàm Chính Xác Trên 5 Tình Huống Thực Tế (Chứng minh không nói suông)

Xét 1 câu $n$ có $M = 4$ ứng viên (vị trí `0` là `gold`, `1` là đối thủ khó `hard_neg`, `2, 3` là `easy_neg`). Dưới đây là **đạo hàm chính xác $\frac{\partial \mathcal{L}}{\partial l^+}$** tại các tình huống điển hình:

| Tình huống thực tế trong lúc Train | `Pure BCE` (Code hiện tại) | `Pure ZLPR` (`P4a`) | `Pure CE` (`P4b`, bỏ BCE) | **`P1`: `0.5 BCE + 0.5 DB-CE`** | Kết luận Phản biện |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Đối thủ khó đang THẮNG!**<br/>(`gold=+2.2, hard=+2.5, easy=-3.5`) | `[-0.025, +0.231, ...]`<br/>*(Đẩy gold cực yếu!)* | `[-0.025, +0.230, ...]`<br/>*(**Y hệt BCE!** ❌)* | `[-0.144, +0.143, ...]`<br/>*(Đẩy gold mạnh **5.8×**)* | **`[-0.084, +0.187, ...]`**<br/>*(Vừa đẩy gold **3.4×**, vừa đè hard)* ✅ | **Bóc trần ảo giác `ZLPR`:** Vì $\ln((1+A)(1+B)) = \ln(1+A) + \ln(1+B)$ tách rời đạo hàm, `gold` hoàn toàn **mù** trước việc `hard` đang vượt mặt! |
| **2. Câu mơ hồ, cả hai cùng âm**<br/>(`gold=-1.2, hard=-0.8, easy=-4.0`) | `[-0.192, +0.078, ...]`<br/>*(Phạt hard yếu!)* | `[-0.192, +0.076, ...]`<br/>*(Phạt hard yếu! ❌)* | `[-0.154, +0.143, ...]`<br/>*(Tách biên mạnh **2×**)* | **`[-0.173, +0.110, ...]`**<br/>*(Giữ lực đẩy gold + tăng phạt hard)* ✅ | `BCE` & `ZLPR` thấy `hard = -0.8 < 0` nên nương tay dù `hard` đang thắng `gold` (`-0.8 > -1.2`)! |
| **3. Batch toàn mẫu âm quá dễ**<br/>(`gold=-0.2, easy=-5.0`) | `[-0.138, +0.002, ...]` | `[-0.138, +0.002, ...]` | **`[-0.006, +0.002, ...]`**<br/>*(Tắt điện sớm! ❌)* | **`[-0.072, +0.002, ...]`** ✅ | **Điểm chết của `Pure CE`:** Thấy hơn mẫu dễ `4.8` điểm là ngừng học luôn dù `gold = -0.2` vẫn đang đoán Sai! |
| **4. Mẫu sai lọt lên Dương `> 0`**<br/>(`gold=+4.5, neg=+1.2, easy=-4.0`) | `[-0.003, +0.192, ...]` | `[-0.003, +0.191, ...]` | **`[-0.009, +0.009, ...]`**<br/>*(Bỏ lọt `neg > 0`! ❌)* | **`[-0.006, +0.101, ...]`** ✅ | **Điểm chết thứ 2 của `Pure CE`:** Phá hỏng mốc phân ranh `0` mà `Global Reasoner` đang dùng để tách `1` vs `0`! |
| **5. Câu Seen đã thuộc ở Ep 2**<br/>(`gold=+4.0, easy=-4.0`) | `L1 = 0.0180` | `L1 = 0.0350` | `L1 = 0.0006` | **`L1 = 0.0092` (`-49%`)** ✅ | Ngay cả khi chưa thêm Label Smoothing, `P1` tự giảm một nửa lực nhồi nhét ở Epoch 2! |

---

### 2.3. Vì sao `P1` (`DB-CE + BCE`) thắng cả `P3` (`Joint CE`), `P4` (`ZLPR` / `Pure CE`) và `P5`?

1. **Thắng `P3` (*Joint CE* trên $l^+ - l^-$) nhờ Định lý Cận trên Jensen — Chống bệnh "nhánh Âm lười biếng" (*View Lazy-Riding*):**  
   Vì `CrossEntropy` là hàm lồi, theo bất đẳng thức Jensen:
   $$\text{CE}\!\left(\frac{\mathbf{l}_n^+ - \mathbf{l}_n^-}{2},\; r_n^*\right) \;\le\; \frac{1}{2}\,\text{CE}\big(\mathbf{l}_n^+,\, r_n^*\big) + \frac{1}{2}\,\text{CE}\big(-\mathbf{l}_n^-,\, r_n^*\big)$$
   * Nếu chỉ tối ưu vế trái (`P3`), khi `pos_signer` đã đoán đúng dễ trên câu `seen`, hiệu $(l^+ - l^-)/2$ đã lớn $\implies$ `neg_signer` ngừng học sớm! Sang tập Zero-Shot, một trong hai góc nhìn bị yếu đi (**lặp lại tinh thần Sai lầm 6**).
   * Tối ưu vế phải (`P1`) vừa **chặn trên** để giảm chính hàm mục tiêu lúc Test, vừa ép **cả `pos_signer` lẫn `neg_signer` đều phải độc lập xếp hạng đúng quan hệ trong cùng 1 câu**.
   * **Thưởng thêm (Khử nhiễu De Morgan tự động):** Trong `CE(-l_n^-, gold)`, cụm sai sự thật `(not a company)` xuất hiện giống nhau ở cả hai ứng viên cùng kiểu thực thể (`owned by` và `subsidiary`), nên bị triệt tiêu trong `softmax(-l^-)`, ép `neg_signer` tập trung vào đúng phủ định vị từ (`was not owned by`)!

2. **Khớp chuẩn đạo hàm Step 0 gần `1:1` với `0` siêu tham số mới (Tuân thủ Sai lầm 2):**  
   * $\mathcal{L}_{\text{pred}}$ gốc tại Step 0 ($M = 4$): `L1 * N = 0.5000`, `L2 * N = 0.1768`.
   * $\mathcal{L}_{\text{db-ce}}$ chia cho $2M$: `L1 * N = 0.3750`, `L2 * N = 0.1531`.
   * **`P1` (`0.5 * L_pred + 0.5 * DB-CE`):** `L1 * N = 0.4375` (**`87.5%`**), `L2 * N = 0.1593` (**`90.1%`**).  
   Tỷ lệ $\zeta_1 : \zeta_2 = 0.5 : 1.0$, Learning Rate (`5e-5` / `1e-4`), và 3 epochs được bảo toàn nguyên vẹn.

3. **Bác bỏ `P5b` (Focal Loss / Label Smoothing trên `imply_loss`):**  
   Theo **Sự thật Code #2**, `temp` ở Eval $m=15$ cộng tới $480$ mệnh đề Đúng không chia chuẩn tổng. Nếu làm mềm nhãn cấm `0 -> 0.025` hoặc dùng Focal Loss làm $w_{1 \to 0}$ dừng ở `~0.15`, ta sẽ bơm **$12$ đến $72$ vector Đúng** vào hàng của mệnh đề Sai, xóa sổ khoảng cách `+479a` vs `+a`! Chỉ nên giữ đúng 1 sửa đổi an toàn trên `imply_loss` là lọc bỏ đường chéo $i = j$ (`off_diag`).

---

## Phần 3: Xếp Hạng Cuối Cùng, Dự Báo Biến Động Metrics & Code Mẫu Tối Giản

### 3.1. Bảng xếp hạng các phương án Loss (Xếp theo Hiệu quả / Độ đơn giản / An toàn)

| Hạng | Phương án | Thêm siêu tham số? | Đánh giá cốt lõi & Điều kiện dùng |
| :---: | :--- | :---: | :--- |
| **🥇 #1** | **`P1`: `0.5 BCE + 0.5 DB-CE`** | **0** | **Tiềm năng & tự nhiên nhất:** 4 dòng code, triệt tiêu lệch 3:1, ép cả 2 nhánh `Sign` so kè nội câu, giữ nguyên mốc `0` và cân bằng đạo hàm `1:1`. |
| **🥈 #2** | **`P2`: `P1 + Label Smoothing (0.05) + off_diag`** | **1** (`ε=0.05`) | Bản nâng cấp trực tiếp từ `P1` chuyên trị **tụt F1 ở Epoch 2** (`Best -> Last`) và **xung đột De Morgan** mà không đụng `imply_loss`. |
| **🥉 #3** | **`P5a`: `P2 + Local Cosine Alignment` (`λ=0.05..0.1`)** | **2** (`λ, τ_cos`) | Tiềm năng cho **vòng cải tiến thứ 2** (chỉ thử sau khi `P1/P2` đã chốt thắng) để phá thế `98.4%` `temp` domination, thúc đẩy nhánh cục bộ học tương tác $\mathbf{r} \odot \mathbf{e}$. |
| ❌ Loại | `P4a` (`ZLPR` thuần), `P4b` (`Pure CE`), `P5b` (Smooth/Focal `imply_loss`) | — | Đã chứng minh bằng phản biện đạo hàm ở Phần 2.2: mù đối thủ mạnh (`ZLPR`), mất mốc `0` (`Pure CE`), hoặc phá biên độ `temp` (`P5b`). |

### 3.2. Dự báo cụ thể các Metrics sẽ thay đổi như thế nào?

So với Baseline `improve/01` hiện tại, khi chạy **`P1` / `P2`** trên chuẩn đo sạch (đủ 5 seeds):

1. **Macro Recall (`R`) — Tăng mạnh nhất (dự kiến `+0.8%` đến `+1.8%` ở `m=10, 15`):**
   * Xóa tỷ lệ phạt âm `3 : 1` của BCE và cân bằng lực đẩy `1 : 1` giữa đáp án đúng và các đối thủ trong câu.
   * Giúp các quan hệ đặc thù đang bị "nuốt" sang nhãn gần nghĩa (`owned by -> subsidiary`, `movement -> field of work`, `follows -> opposite of`, `mouth of the watercourse -> located in or next to body of water`) kéo lại được điểm số vượt mặt đối thủ $\implies$ thu hẹp rõ rệt khoảng cách `Precision > Recall` hiện có trong `logs/`.
2. **Macro Precision (`P`) — Tăng ổn định (dự kiến `+0.3%` đến `+0.9%` ở `m=10, 15`):**
   * Nhánh `CE(-neg_logits)` khử nhiễu `(not a <type>)` theo từng câu và phân biệt rõ các quan hệ cùng kiểu, giảm mạnh lượng False Positives đổ dồn vào các nhãn "hố đen".
3. **Macro F1 (`Best` & `Last`) và Độ ổn định giữa các Epoch/Seed:**
   * **`m = 15` & `m = 10`:** Dự kiến `mean_best F1` tăng **`+0.6%` đến `+1.4%`**, đặc biệt **`mean_last F1` (Epoch 2) tăng `+0.8%` đến `+1.8%`** vì lực nhồi nhét trên mẫu `seen` đã thuộc giảm tới **49% (`P1`)** và được chặn hẳn tại ngưỡng $\pm 3.66$ khi thêm `ε = 0.05` (`P2`) — thu hẹp độ tụt `Best -> Last`.
   * **`m = 5`:** Do nền gốc đã rất cao (`93%–97.5%`), `mean_best F1` tăng nhẹ **`+0.2%` đến `+0.5%`**, nhưng **giảm mạnh hiện tượng sập điểm ở Epoch cuối** trên các seed nhạy cảm (như kiểu `Wiki-ZSL m=5 seed 4`).

---

### 3.3. Code minh họa siêu gọn trên `improve/01` (Chỉ 4 dòng cốt lõi cho `P1`, +2 dòng cho `P2`)

*(Tài liệu đối chiếu, **chưa** áp dụng vào mã nguồn `.py`)*:

1. **Trong [utils.py#L248-L253](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L248-L253) (`TrainCollator.__call__`):** thêm đúng 1 dòng `'num_sents': len(batch)` (`int` thuần Python $\implies$ `0` byte VRAM, `0` đồng bộ CPU–GPU theo **Sai lầm 8**, và an toàn tuyệt đối với batch lẻ cuối epoch).
2. **Trong [modeling.py#L256-L276](file:///d:/2026.1/NLP/ALL/nsr/modeling.py#L256-L276) (`RelationClassifier.forward`, nhận `num_sents=None`):**

```python
if labels is not None:
    eps = 0.05  # P1: dat eps=0.0 | P2: dat eps=0.05
    pos_targets = labels.float() * (1.0 - eps) + 0.5 * eps
    if use_duality:
        pos_loss = F.binary_cross_entropy_with_logits(pos_logits, pos_targets)
        neg_loss = F.binary_cross_entropy_with_logits(neg_logits, 1.0 - pos_targets)
        bce_loss = 0.5 * (pos_loss + neg_loss)
        imply_labels_vec = torch.cat([labels, 1 - labels], dim=0)
    else:
        bce_loss = F.binary_cross_entropy_with_logits(pos_logits, pos_targets)
        imply_labels_vec = labels

    # --- 4 dong cot loi của P1 (DB-CE) ---
    n_sent = num_sents if num_sents is not None else max(1, labels.numel() // self.args.max_relations)
    n_cand = labels.numel() // n_sent
    if n_cand > 1:
        gold_idx = labels.view(n_sent, n_cand).argmax(dim=-1)
        db_ce = F.cross_entropy(pos_logits.view(n_sent, n_cand), gold_idx) / n_cand
        if use_duality:
            db_ce = 0.5 * (db_ce + F.cross_entropy(-neg_logits.view(n_sent, n_cand), gold_idx) / n_cand)
        pred_loss = 0.5 * bce_loss + 0.5 * db_ce
    else:
        pred_loss = bce_loss

    if ablation in ('wo_reasoner', 'wo_implication_loss'):
        loss = self.args.zeta_1 * pred_loss
    else:
        imply_labels = (imply_labels_vec.unsqueeze(1) <= imply_labels_vec.unsqueeze(0)).to(imply_logits.dtype)
        # P2: them mask bo duong cheo (off_diag = ~torch.eye(...))
        off_diag = ~torch.eye(total_size, dtype=torch.bool, device=imply_logits.device)
        imply_loss = F.binary_cross_entropy_with_logits(imply_logits[off_diag], imply_labels[off_diag])
        loss = self.args.zeta_1 * pred_loss + self.args.zeta_2 * imply_loss
```

### 3.4. Quy trình kiểm chứng an toàn (Tránh Sai lầm 10 — nhiễu RNG `±2.7%–4.5%`)

1. **Bước 0 (Bắt buộc trước mọi thí nghiệm):** Sửa lỗi cố định RNG trong [main.py#L43-L52](file:///d:/2026.1/NLP/ALL/nsr/main.py#L43-L52) (`set_seed(1000 + s)` ngay đầu mỗi seed `s`) và truyền `generator` cố định cho `Eval DataLoader` ở [utils.py#L34](file:///d:/2026.1/NLP/ALL/nsr/utils.py#L34) để chốt điểm Baseline `improve/01` tái lập 100% trên đủ 5 seeds.
2. **Bước 1 (`P1` thuần — 4 dòng, `eps = 0.0`):** Đo độc lập trên `FewRel m=15` & `Wiki-ZSL m=15` (5 seeds) để xác nhận tăng `Recall` & `Macro-F1` từ riêng cơ chế `DB-CE`.
3. **Bước 2 (`P2` — bật `eps = 0.05` + `off_diag`):** Đo độc lập để xác nhận mức ổn định `Best -> Last` ở Epoch 2.
4. **Bước 3 (Chỉ nếu muốn tiến xa hơn — `P5a`):** Thử `Local Cosine Alignment` (`λ ∈ {0.05, 0.1}`) và chọn $\lambda$ trên **`dev.json`**, không chạm `test.json`.
