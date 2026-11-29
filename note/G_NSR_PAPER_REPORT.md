# Báo Cáo Chi Tiết & Hướng Dẫn Tái Dựng Paper: G-NSR (ACL Findings 2026)

> **Tên bài báo:** *From Local Perspective to Global Reasoning: A Neuro-Symbolic Framework for Zero-Shot Relation Extraction*  
> **Tác giả:** Kailun Lyu, Fu Zhang, Zehan Li, Jingwei Cheng (Northeastern University)  
> **Hội nghị:** Findings of the Association for Computational Linguistics: ACL 2026  
> **File bài báo gốc:** [2026.findings-acl.1492.pdf](file:///d:/2026.1/NLP/BTL/nsr/2026.findings-acl.1492.pdf)  
> **Mã nguồn trong dự án:** [main.py](file:///d:/2026.1/NLP/BTL/nsr/main.py) | [config.py](file:///d:/2026.1/NLP/BTL/nsr/config.py) | [utils.py](file:///d:/2026.1/NLP/BTL/nsr/utils.py) | [modeling.py](file:///d:/2026.1/NLP/BTL/nsr/modeling.py) | [training.py](file:///d:/2026.1/NLP/BTL/nsr/training.py)

---

## 1. Giới thiệu bài toán (Ngắn gọn)

* **Trích xuất quan hệ (Relation Extraction - RE):** Cho một câu văn $s_i$ chứa hai thực thể đã được xác định vị trí là thực thể đầu ($e_i^{\text{head}}$) và thực thể đuôi ($e_i^{\text{tail}}$), nhiệm vụ của mô hình là dự đoán mối quan hệ ngữ nghĩa $r_i \in R$ giữa hai thực thể đó để tạo thành bộ ba tri thức $(e_i^{\text{head}}, r_i, e_i^{\text{tail}})$.
* **Trích xuất quan hệ Zero-Shot (Zero-Shot Relation Extraction - ZSRE):** Mô hình chỉ được huấn luyện trên tập dữ liệu đã biết $D^s$ (chứa tập nhãn quan hệ $R^s$), nhưng khi kiểm thử phải dự đoán trên tập dữ liệu chưa biết $D^u$ (chứa tập nhãn quan hệ mới $R^u$) sao cho **hai tập nhãn quan hệ hoàn toàn rời nhau**:
  $$R^s \cap R^u = \emptyset$$

---

## 2. Hạn chế của các paper trước & Sự dẫn dắt đến G-NSR

### 2.1. Ba hướng tiếp cận truyền thống và điểm nghẽn chung
Các nghiên cứu ZSRE trước đây thường đi theo 3 hướng chính:
1. **So khớp độ tương đồng (Similarity Matching):** Điển hình như *ZS-BERT*, *RE-Matching*, *AlignRE*, *EMMA*, *CE-DA*, *GLiREL*. Các phương pháp này ánh xạ câu văn và mô tả quan hệ (prototype) vào chung một không gian vector rồi tính khoảng cách/độ tương đồng.
2. **Sinh dữ liệu tổng hợp (Data Synthesis):** Điển hình như *RelationPrompt*, *ZS-SKA*. Dùng mô hình sinh để tạo thêm câu mẫu cho các quan hệ chưa biết rồi huấn luyện bộ phân loại.
3. **Sử dụng Mô hình Ngôn ngữ Lớn (LLMs & Prompting):** Điển hình như *ChatIE*, *MICRE*, *RE-GAR-AD*. Đưa bài toán về dạng hỏi-đáp nhiều vòng hoặc In-Context Learning.

> **Điểm nghẽn cốt lõi — Góc nhìn cục bộ (Local Perspective):**  
> Tất cả các phương pháp trên đều dự đoán cho từng cặp `(câu, cặp thực thể)` **một cách độc lập, cô lập (in isolation)**. Khi câu văn có **cách diễn đạt mơ hồ (ambiguous phrasing)** và các quan hệ chưa biết trong $R^u$ lại **rất gần nghĩa nhau (semantically similar)** — ví dụ: phân biệt giữa `publisher` (nhà phát hành), `developer` (nhà phát triển) và `manufacturer` (nhà sản xuất) — mô hình chỉ nhìn vào một câu đơn lẻ sẽ rất dễ đoán sai.

### 2.2. Ý tưởng dẫn dắt đến G-NSR (Global Neuro-Symbolic Reasoning)
Hãy tưởng tượng một sinh viên đi thi gặp 3 câu trắc nghiệm liên quan đến cùng một nhóm kiến thức:
* **Câu 1 & Câu 2:** Cách viết cực kỳ rõ ràng ("...was originally built by..."), sinh viên dễ dàng xác định chắc chắn đâu là `developer`, đâu là `publisher`.
* **Câu 3:** Cách viết mơ hồ ("In North America, the release of the game Chrono Trigger was handled by Nintendo of America"). Nếu chỉ đọc riêng Câu 3, sinh viên dễ nhầm giữa `developer` và `publisher`. Nhưng nếu **đối chiếu chéo với Câu 2** ("Chrono Trigger was originally built by Square" $\to$ Square mới là `developer` của Chrono Trigger), sinh viên sẽ suy luận ra ngay: Nintendo of America ở Câu 3 phải là `publisher` chứ không thể là `developer`!

Từ trực giác đó, bài báo đề xuất **G-NSR (Global Neuro-Symbolic Reasoner)**:
1. Biến mỗi phán đoán `(câu, quan hệ ứng viên)` thành một cặp **Mệnh đề logic (Propositions)** đối ngẫu: một mệnh đề Khẳng định ($p$) và một mệnh đề Phủ định ($\neg p$).
2. Thay vì chấm điểm từng mệnh đề riêng rẽ, đưa toàn bộ tập mệnh đề của nhiều câu vào một bộ **Suy luận Logic Nơ-ron (Neuro-Symbolic Reasoner)**. Bộ suy luận này dùng mạng nơ-ron xấp xỉ các phép toán logic (**Phép kéo theo $\to$**, **Luật Modus Ponens $\land$**, **Phép tuyển $\lor$**), cho phép các mệnh đề có độ tự tin cao (câu dễ) làm **bằng chứng (evidence)** để truyền thông tin sang sửa lỗi cho các mệnh đề mơ hồ (câu khó), đảm bảo tính **nhất quán logic toàn cục**.

```mermaid
flowchart LR
    subgraph Local["1. Các phương pháp cũ: Local Perspective (Cô lập)"]
        direction TB
        L1["Câu 1 (Rõ) ──> Dự đoán riêng lẻ"]
        L2["Câu 2 (Rõ) ──> Dự đoán riêng lẻ"]
        L3["Câu 3 (Mơ hồ) ──> Đoán SAI vì thiếu ngữ cảnh đối chiếu"]
    end

    subgraph Global["2. Phương pháp G-NSR: Global Reasoning (Liên kết Logic)"]
        direction TB
        G1["Mệnh đề p1 (Câu 1 - Độ tự tin cao)"]
        G2["Mệnh đề p2 (Câu 2 - Độ tự tin cao)"]
        G3["Mệnh đề p3 (Câu 3 - Đang mơ hồ)"]
        G1 -- "Kéo theo (p1 -> p3)" --> G3
        G2 -- "Loại trừ / Bổ trợ (p2 -> p3)" --> G3
        G3 --> Out["Sửa lỗi thành ĐÚNG & Nhất quán logic"]
    end

    Local ==>|"Chuyển dịch tư duy"| Global
```

---

## 3. Mô phỏng chi tiết cách hoạt động của G-NSR (Kèm công thức & Ánh xạ Code)

Kiến trúc của G-NSR gồm **3 khối chính** hoạt động nối tiếp nhau, theo sau là cơ chế huấn luyện/suy luận đối ngẫu. Dưới đây là sơ đồ tổng thể toàn bộ luồng dữ liệu:

```mermaid
flowchart TD
    subgraph Step1["BƯỚC 1: Proposition Construction (Tạo mệnh đề đối ngẫu)"]
        S["N câu đầu vào\n(Đánh dấu [HEAD]..[/HEAD], [TAIL]..[/TAIL])"]
        R["M quan hệ ứng viên\n(Schema Dương τ+ và Schema Âm τ- chứa [H], [T])"]
        S & R --> Concat["Ghép chuỗi: [Schema] [SEP] [Sentence]\nTạo K = 2 × N × M mệnh đề (K/2 Dương p, K/2 Âm ¬p)"]
    end

    subgraph Step2["BƯỚC 2: Proposition Encoder (Mã hóa mệnh đề thành Vector)"]
        Concat --> BERT["BERT-base Encoder (d = 768)\nTrích xuất 6 vị trí token biên (boundaries)"]
        BERT --> Ent["EntityRep & Relation Module\n• Thực thể câu: [start; end; start⊙end; start-end] -> MLP + Residual\n• Thực thể Schema: [h_[H]; h_[T]] -> FFN + Residual"]
        Ent --> Sign["Fusion / Sign Layer (Gated Residual Network)\nCổng g = σ(F1(x)) ⊙ F2(x) -> F3 + LayerNorm\nGhép nối biểu diễn Schema (2d) và Câu (2d) -> Vector v_pi ∈ R^(4d = 3072)"]
    end

    subgraph Step3["BƯỚC 3: Global Neuro-Symbolic Reasoner (Suy luận Logic 3 bước)"]
        Sign --> Stage1["Giai đoạn 3.1 - Logic Implication Induction (Phép kéo theo p_j -> p_i)\nw_(j->i) = σ((W1 v_j + b1)^T (W2 v_i + b2))\n(Đặt đường chéo i = j bằng -∞ để không tự suy ra chính mình)"]
        Stage1 --> Stage2["Giai đoạn 3.2 - Soft Modus Ponens (Gom chứng cứ toàn cục ∃p_j: p_j ∧ (p_j -> p_i))\nv'_pi = Σ_(j≠i) w_(j->i) · v_pj  (Nhân ma trận W × V)"]
        Stage2 --> Stage3["Giai đoạn 3.3 - Soft Disjunction (Kiểm chứng chân lý p_i ∨ p'_i)\nCổng thích nghi λ_i = σ(Gate([v_pi ; v'_pi]))\nv''_pi = λ_i · v_pi + (1 - λ_i) · v'_pi"]
    end

    subgraph Step4["BƯỚC 4: Dự đoán & Tối ưu hàm Loss"]
        Stage3 --> Cls["Tầng phân loại Linear(4d -> 1)\nSinh Logit dương l+ và Logit âm l-"]
        Cls --> TrainLoss["Khi Train: L = ζ1·L_pred (BCE trên l_i) + ζ2·L_imp (BCE trên w_(j->i))"]
        Cls --> Infer["Khi Test: Chọn quan hệ r̂ = argmax_r (l_r+ - l_r-)"]
    end
```

---

### Bước 1: Xây dựng Mệnh đề bằng Schema Ràng buộc Kiểu Đối ngẫu (Proposition Construction)
*(Tương ứng Mục 3.3 trong bài báo & class [` BaseCollator `](file:///d:/2026.1/NLP/BTL/nsr/utils.py#L113-L127) trong [utils.py](file:///d:/2026.1/NLP/BTL/nsr/utils.py))*

Thay vì chỉ dùng tên quan hệ thô (như `"publisher"`), tác giả thiết kế cho mỗi quan hệ $r$ một bộ **Duality Type-Constrained Relation Schema** $\tau_r(\pi, \kappa_{\text{HEAD}}, \kappa_{\text{TAIL}})$ gồm 3 thành phần:
1. **$\pi$ (Relational Predicate):** Cụm vị từ mô tả hành động/mối quan hệ.
2. **$\kappa_{\text{HEAD}}, \kappa_{\text{TAIL}}$ (Fine-grained Type Constraints):** Ràng buộc kiểu thực thể chi tiết cho thực thể đầu và thực thể đuôi (giúp lọc ngay các cặp thực thể sai kiểu).
3. **Tính đối ngẫu (Duality):** Mỗi quan hệ có 2 mẫu câu đối lập nhau về mặt logic:
   * **Mẫu Khẳng định ($\tau_r^+$):** Dùng $(\pi^+, \kappa_{\text{HEAD}}^+, \kappa_{\text{TAIL}}^+)$. Ví dụ với quan hệ `publisher`:
     > `"[TAIL] (a publisher or game developer) was/is the publisher of [HEAD] (a book, video game or work)."`
   * **Mẫu Phủ định ($\tau_r^-$):** Dùng $(\pi^-, \kappa_{\text{HEAD}}^-, \kappa_{\text{TAIL}}^-)$ là phủ định trực tiếp của mẫu dương:
     > `"[TAIL] (not a publisher or game developer) was not/is not the publisher of [HEAD] (not a book, video game or work)."`

> [!NOTE]
> **Lưu ý quan trọng khi đọc code [utils.py](file:///d:/2026.1/NLP/BTL/nsr/utils.py) để tái dựng:**  
> Trong bài báo (Công thức 3), tác giả viết câu dùng thẻ `[H]`, `[/H]`, `[T]`, `[/T]` và schema dùng `[HEAD]`, `[TAIL]`. Tuy nhiên trong code thực tế ([`add_entity_markers`](file:///d:/2026.1/NLP/BTL/nsr/utils.py#L69-L87) và [`BaseCollator`](file:///d:/2026.1/NLP/BTL/nsr/utils.py#L120-L123)), tác giả quy ước ngược lại tên thẻ để tiện xử lý:
> * **Trong Schema ($\tau_r^+, \tau_r^-$):** Thực thể đầu và đuôi được ký hiệu bởi 2 token đơn `[H]` và `[T]`.
> * **Trong Câu văn ($s$):** Thực thể đầu được bọc bởi `[HEAD] ... [/HEAD]`, thực thể đuôi được bọc bởi `[TAIL] ... [/TAIL]`.
> * **Thứ tự ghép chuỗi:** Code ghép `[Schema] + " [SEP] " + [Sentence]`.

Với một lô (batch) gồm $N$ câu và mỗi câu xét $M$ quan hệ ứng viên, ta tạo ra tổng cộng:
$$K = 2 \times N \times M \text{ mệnh đề}$$
Trong đó $\frac{K}{2} = N \times M$ mệnh đề đầu là **mệnh đề dương ($p$)** và $\frac{K}{2} = N \times M$ mệnh đề sau là **mệnh đề âm ($\neg p$)**.

---

### Bước 2: Mã hóa Mệnh đề thành Vector (Proposition Encoder)
*(Tương ứng Mục 3.4, Phụ lục A trong bài báo & [`RelationClassifier.forward`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L113-L137) trong [modeling.py](file:///d:/2026.1/NLP/BTL/nsr/modeling.py))*

Mỗi mệnh đề văn bản $p_i$ đi qua `BERT-base` ($d = 768$). Thay vì lấy toàn bộ các từ, mô hình trích xuất đúng **6 vector ẩn tại 6 vị trí đánh dấu (`boundaries`)**:
* 2 vị trí trong phần Schema: $\mathbf{h}_{[\text{H}]}, \mathbf{h}_{[\text{T}]} \in \mathbb{R}^d$.
* 4 vị trí biên thực thể trong phần Câu: $\mathbf{h}_{[\text{HEAD}]}, \mathbf{h}_{[/\text{HEAD}]}, \mathbf{h}_{[\text{TAIL}]}, \mathbf{h}_{[/\text{TAIL}]} \in \mathbb{R}^d$.

#### 2.1. Biểu diễn Thực thể Câu qua module `EntityRep` (Class [`Entity`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L29-L49))
Để nắm bắt toàn diện ngữ nghĩa của một cụm thực thể từ điểm bắt đầu $\mathbf{h}_{\text{start}}$ và điểm kết thúc $\mathbf{h}_{\text{end}}$, mô hình tính 4 góc nhìn (Multi-View Feature Fusion):
$$\mathbf{z} = \big[\mathbf{h}_{\text{start}};\; \mathbf{h}_{\text{end}};\; \mathbf{h}_{\text{start}} \odot \mathbf{h}_{\text{end}};\; \mathbf{h}_{\text{start}} - \mathbf{h}_{\text{end}}\big] \in \mathbb{R}^{4d}$$
Sau đó chiếu tuyến tính về chiều $d$ và cộng kết nối tắt (Residual) là trung bình cộng hai biên:
$$\mathbf{h}_{\text{proj}} = \text{Dropout}\big(\text{GELU}(\mathbf{W}_e \mathbf{z} + \mathbf{b}_e)\big) \in \mathbb{R}^d$$
$$\mathbf{e}^{(s)} = \text{LayerNorm}\!\left(\mathbf{h}_{\text{proj}} + \frac{\mathbf{h}_{\text{start}} + \mathbf{h}_{\text{end}}}{2}\right) \in \mathbb{R}^d$$
Áp dụng riêng biệt cho thực thể đầu (`self.header`) và thực thể đuôi (`self.tailer`), rồi ghép lại ta được biểu diễn thực thể câu:
$$\mathbf{x}_s = \big[\mathbf{e}_h^{(s)};\; \mathbf{e}_t^{(s)}\big] \in \mathbb{R}^{2d} \quad (1536 \text{ chiều})$$

#### 2.2. Biểu diễn Thực thể Schema qua module [`Relation`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L51-L61)
Hai vector placeholder $[\mathbf{h}_{[\text{H}]}; \mathbf{h}_{[\text{T}]}] \in \mathbb{R}^{2d}$ được ghép nối và đưa qua một khối Feed-Forward có kết nối tắt + LayerNorm (`self.relationer`) để tạo ra $\mathbf{x}_\tau \in \mathbb{R}^{2d}$ ($1536$ chiều).

#### 2.3. Tầng Tích hợp Gated Residual Network (Class [`Sign`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L63-L85))
Để lọc nhiễu và phân biệt cực tính Dương/Âm, mô hình dùng mạng cổng có kết nối tắt $\Phi(\mathbf{x})$ gồm 3 mạng Feed-Forward $F_1, F_2, F_3$ (mỗi FFN mở rộng $2d \to 8d \to 2d$):
1. **Contextual Gating:** $\mathbf{g} = \sigma(F_1(\mathbf{x})), \quad \tilde{\mathbf{x}} = F_2(\mathbf{x}), \quad \mathbf{m} = \mathbf{g} \odot \tilde{\mathbf{x}}$
2. **Residual Refinement:** $\Phi(\mathbf{x}) = \text{LayerNorm}\big(\mathbf{m} + \text{Dropout}(F_3(\mathbf{m}))\big) \in \mathbb{R}^{2d}$

> *Chi tiết cài đặt trong [`modeling.py`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L128-L137):* Các mệnh đề dương đi qua `self.pos_signer` ($\Phi^+$), các mệnh đề âm đi qua `self.neg_signer` ($\Phi^-$). Cuối cùng, vector biểu diễn của mệnh đề $p_i$ là phép ghép nối:
$$\mathbf{v}_{p_i} = \big[\Phi(\mathbf{x}_\tau);\; \Phi(\mathbf{x}_s)\big] \in \mathbb{R}^{4d} \quad (d_p = 4 \times 768 = 3072 \text{ chiều})$$

---

### Bước 3: Suy luận Toàn cục qua Neuro-Symbolic Reasoner
*(Tương ứng Mục 3.5 trong bài báo & dòng [139–149](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L139-L149) trong [modeling.py](file:///d:/2026.1/NLP/BTL/nsr/modeling.py))*

Khi đã có tập $K$ vector mệnh đề $\mathbf{V} = [\mathbf{v}_{p_1}, \mathbf{v}_{p_2}, \dots, \mathbf{v}_{p_K}]^\top \in \mathbb{R}^{K \times 4d}$, bộ suy luận thực hiện **3 bước suy diễn logic mềm (differentiable logic)** hoàn toàn bằng các phép tính ma trận:

#### Giai đoạn 3.1: Logic Implication Induction (Xấp xỉ phép kéo theo $\exists p_j \in (P \setminus \{p_i\}) : p_j \to p_i$)
Mô hình kiểm tra xem mệnh đề $p_j$ có kéo theo mệnh đề $p_i$ hay không bằng cách chiếu $\mathbf{v}_{p_j}$ và $\mathbf{v}_{p_i}$ qua hai tầng tuyến tính `proj1` ($\mathbf{W}_1$) và `proj2` ($\mathbf{W}_2$) rồi nhân tích vô hướng:
$$z_{j \to i} = (\mathbf{W}_1 \mathbf{v}_{p_j} + \mathbf{b}_1)^\top (\mathbf{W}_2 \mathbf{v}_{p_i} + \mathbf{b}_2)$$
$$w_{j \to i} = \begin{cases} \sigma(z_{j \to i}) & \text{nếu } j \neq i \\ 0 & \text{nếu } j = i \text{ (gán } z_{i \to i} = -\infty \text{ trước khi qua } \sigma\text{)} \end{cases}$$
* **Ý nghĩa:** $w_{j \to i} \in (0, 1)$ đo độ mạnh của quy tắc logic *"Nếu $p_j$ đúng thì $p_i$ đúng"*. Việc gán đường chéo chính bằng $-\infty$ (`fill_diagonal_`) ngăn không cho một mệnh đề tự làm bằng chứng kéo theo chính nó.

#### Giai đoạn 3.2: Evidence Aggregation via Soft Modus Ponens (Gom chứng cứ toàn cục)
Trong logic học, quy tắc **Modus Ponens** phát biểu: Nếu có tiền đề $p_j$ và có phép kéo theo $(p_j \to p_i)$, ta suy ra kết luận $p_i$:
$$p'_i = \big\{p_j \;\big|\; \exists p_j \in (P \setminus \{p_i\}) : p_j \land (p_j \to p_i)\big\}$$
Mô hình xấp xỉ phép toán này bằng phép nhân ma trận giữa vector trọng số kéo theo $\mathbf{w}_i \in \mathbb{R}^{1 \times (K-1)}$ và ma trận các mệnh đề còn lại $\mathbf{V}_{\setminus i} \in \mathbb{R}^{(K-1) \times 4d}$:
$$\mathbf{v}'_{p_i} = \mathbf{w}_i \mathbf{V}_{\setminus i} = \sum_{j \neq i} w_{j \to i} \mathbf{v}_{p_j} \in \mathbb{R}^{4d}$$
* **Ý nghĩa:** Phép tổng có trọng số đóng vai trò như lượng từ tồn tại mềm ($\exists$), gom tất cả bằng chứng từ các mệnh đề liên quan trong toàn bộ mini-batch về thành một vector chứng cứ toàn cục $\mathbf{v}'_{p_i}$.

#### Giai đoạn 3.3: Truth Verification via Soft Disjunction (Kiểm chứng chân lý bằng phép Tuyển mềm $p''_i = p_i \lor p'_i$)
Một mệnh đề $p_i$ được xác nhận là đúng nếu nó được ủng hộ bởi **ngữ nghĩa nội tại của chính câu đó ($p_i$)** HOẶC được suy ra từ **bằng chứng toàn cục của các câu khác ($p'_i$)**. Mô hình dùng cơ chế cổng thích nghi (`self.gate`) để tính hệ số pha trộn $\lambda_i \in (0, 1)$:
$$\lambda_i = \sigma\big(\text{Gate}([\mathbf{v}_{p_i};\; \mathbf{v}'_{p_i}])\big)$$
$$\mathbf{v}''_{p_i} = \lambda_i \cdot \mathbf{v}_{p_i} + (1 - \lambda_i) \cdot \mathbf{v}'_{p_i} \in \mathbb{R}^{4d}$$
Cuối cùng, $\mathbf{v}''_{p_i}$ đi qua tầng phân loại tuyến tính `self.classifier` (`nn.Linear(4d, 1)`) để xuất ra điểm logit $l_i \in \mathbb{R}$:
$$l_i = \mathbf{w}_{\text{cls}}^\top \mathbf{v}''_{p_i} + b_{\text{cls}}$$

---

### Bước 4: Huấn luyện (Training) và Suy luận (Inference)
*(Tương ứng Mục 3.6 trong bài báo & dòng [150–175](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L150-L175) trong [modeling.py](file:///d:/2026.1/NLP/BTL/nsr/modeling.py))*

#### 4.1. Hàm mục tiêu kép (Composite Loss Function)
Với mỗi mệnh đề $p_i$, gọi nhãn sự thật (ground-truth truth value) là $y_i \in \{0, 1\}$:
* Nếu $r$ là quan hệ đúng của câu: Mệnh đề Dương $p$ có nhãn $y^+ = 1$, Mệnh đề Âm $\neg p$ có nhãn $y^- = 0$.
* Nếu $r$ là quan hệ sai (negative relation) của câu: Mệnh đề Dương $p$ có nhãn $y^+ = 0$, Mệnh đề Âm $\neg p$ có nhãn $y^- = 1$. (Do đó trong code: `neg_labels = 1 - pos_labels`).

Mô hình tối ưu đồng thời 2 hàm Loss:
1. **Prediction Loss ($\mathcal{L}_{\text{pred}}$):** Hàm Binary Cross-Entropy (BCE) trực tiếp giám sát độ chính xác của logit cuối cùng $l_i$:
   $$\mathcal{L}_{\text{pred}} = -\frac{1}{K} \sum_{i=1}^K \Big(y_i \log \sigma(l_i) + (1 - y_i) \log(1 - \sigma(l_i))\Big)$$
2. **Implication Loss ($\mathcal{L}_{\text{imp}}$):** Để ép mạng học đúng quy tắc suy diễn logic chứ không chỉ đoán mò, tác giả tạo nhãn chuẩn $y_{j \to i} \in \{0, 1\}$ cho mọi cặp mệnh đề $(p_j, p_i)$ dựa trên định nghĩa **Phép kéo theo hình thức (Material Implication)** trong logic mệnh đề:
   $$y_{j \to i} = \begin{cases} 0 & \text{nếu } y_j = 1 \text{ và } y_i = 0 \quad (\text{Đúng không thể kéo theo Sai}) \\ 1 & \text{trong mọi trường hợp còn lại } (1 \to 1,\; 0 \to 1,\; 0 \to 0) \end{cases}$$

   | Tiền đề $y_j$ | Kết luận $y_i$ | Phép kéo theo $y_{j \to i} = (p_j \to p_i)$ | Giải thích theo Logic học |
   | :---: | :---: | :---: | :--- |
   | **1 (Đúng)** | **1 (Đúng)** | **1 (Hợp lệ)** | Từ sự thật hiển nhiên suy ra được sự thật khác. |
   | **1 (Đúng)** | **0 (Sai)** | **0 (Vô lý / Cấm)** | Từ một tiền đề Đúng **không bao giờ** được phép suy ra kết luận Sai. |
   | **0 (Sai)** | **1 (Đúng)** | **1 (Hợp lệ)** | *Principle of Explosion*: Tiền đề sai có thể kéo theo kết luận đúng. |
   | **0 (Sai)** | **0 (Sai)** | **1 (Hợp lệ)** | Từ một mệnh đề sai kéo theo một mệnh đề sai khác là hợp lệ. |

   *(Trong code [`modeling.py`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L165), bảng chân trị này được viết cực kỳ ngắn gọn bằng công thức đại số: `imply_labels = (1 - imply_labels.unsqueeze(1) + imply_labels.unsqueeze(0)).clamp(max=1)`).*  
   Hàm $\mathcal{L}_{\text{imp}}$ là BCE trên toàn bộ $K(K-1)$ cặp kéo theo:
   $$\mathcal{L}_{\text{imp}} = -\frac{1}{K(K-1)} \sum_{i \neq j} \Big(y_{j \to i} \log(w_{j \to i}) + (1 - y_{j \to i}) \log(1 - w_{j \to i})\Big)$$
3. **Tổng hàm Loss:**
   $$\mathcal{L} = \zeta_1 \mathcal{L}_{\text{pred}} + \zeta_2 \mathcal{L}_{\text{imp}} \quad (\text{với } \zeta_1 = 0.5,\; \zeta_2 = 1.0)$$

#### 4.2. Chiến lược Suy luận (Inference Strategy)
Khi kiểm thử trên tập quan hệ chưa biết $R^u$, với mỗi câu và mỗi quan hệ ứng viên $r \in R^u$, mô hình tính được logit của mệnh đề khẳng định ($l_r^+$) và logit của mệnh đề phủ định ($l_r^-$). Quan hệ được chọn là quan hệ có **biên độ tương phản đối ngẫu (contrastive margin)** lớn nhất:
$$\hat{r} = \arg\max_{r \in R^u} \big(l_r^+ - l_r^-\big)$$
Cách chấm điểm $l_r^+ - l_r^-$ bắt buộc mô hình vừa phải **khẳng định mạnh mẽ mệnh đề dương ($l_r^+$ cao)**, vừa phải **bác bỏ dứt khoát mệnh đề phủ định ($l_r^-$ âm sâu)**, giúp biên quyết định sắc nét hơn hẳn so với việc chỉ dùng một nhánh đơn lẻ.

---

### 3.1. Ví dụ minh họa từng bước (Step-by-Step Walkthrough) & Cách chia Train/Test

#### A. Đưa một ví dụ cụ thể đi qua toàn bộ các bước của G-NSR

Để dễ hình dung nhất cho sinh viên, ta xét một lô nhỏ gồm **$N = 2$ câu** và **$M = 2$ quan hệ chưa biết** (`r1 = developer`, `r2 = publisher`) lấy từ ví dụ thực tế của bài báo:

* **Câu $s_1$ (Câu rõ nghĩa - Anchor):** *"The critically acclaimed video game Chrono Trigger was originally built by Square for the Super Nintendo Entertainment System."*
  * Thực thể đầu $e_1^{\text{head}}$: `Chrono Trigger` | Thực thể đuôi $e_1^{\text{tail}}$: `Square` | Nhãn thật: **`developer` ($r_1$)**.
* **Câu $s_2$ (Câu mơ hồ - Ambiguous):** *"In North America, the release of the game Chrono Trigger was handled by Nintendo of America."*
  * Thực thể đầu $e_2^{\text{head}}$: `Chrono Trigger` | Thực thể đuôi $e_2^{\text{tail}}$: `Nintendo of America` | Nhãn thật: **`publisher` ($r_2$)**. (Cụm *"was handled by"* rất mơ hồ, nếu đoán cô lập mô hình dễ nhầm thành `developer`).

---

##### 🔹 Bước 1: Tạo $K = 2 \times N \times M = 2 \times 2 \times 2 = 8$ mệnh đề
Ta có 4 mệnh đề Dương ($p_1, p_2, p_3, p_4$) và 4 mệnh đề Âm tương ứng ($\neg p_1, \neg p_2, \neg p_3, \neg p_4$):

| Ký hiệu | Cặp (Câu, Quan hệ) | Cực tính | Chuỗi văn bản đầu vào (Ghép `[Schema] [SEP] [Sentence]`) | Nhãn thật $y_i$ |
| :--- | :--- | :---: | :--- | :---: |
| **$p_1$** | $(s_1, r_1: \text{developer})$ | Dương ($+$) | `[T] (a game developer) was/is the developer of [H] (a video game). [SEP] ... game [HEAD] Chrono Trigger [/HEAD] was originally built by [TAIL] Square [/TAIL] ...` | **1 (Đúng)** |
| **$p_2$** | $(s_1, r_2: \text{publisher})$ | Dương ($+$) | `[T] (a publisher) was/is the publisher of [H] (a video game). [SEP] ... game [HEAD] Chrono Trigger [/HEAD] was originally built by [TAIL] Square [/TAIL] ...` | **0 (Sai)** |
| **$p_3$** | $(s_2, r_1: \text{developer})$ | Dương ($+$) | `[T] (a game developer) was/is the developer of [H] (a video game). [SEP] ... game [HEAD] Chrono Trigger [/HEAD] was handled by [TAIL] Nintendo of America [/TAIL].` | **0 (Sai)** |
| **$p_4$** | $(s_2, r_2: \text{publisher})$ | Dương ($+$) | `[T] (a publisher) was/is the publisher of [H] (a video game). [SEP] ... game [HEAD] Chrono Trigger [/HEAD] was handled by [TAIL] Nintendo of America [/TAIL].` | **1 (Đúng)** |
| **$\neg p_1$** | $(s_1, r_1: \text{developer})$ | Âm ($-$) | `[T] (not a game developer) was not/is not the developer of [H] ... [SEP] ... [HEAD] Chrono Trigger [/HEAD] ... [TAIL] Square [/TAIL] ...` | **0 (Sai)** |
| **$\neg p_2$** | $(s_1, r_2: \text{publisher})$ | Âm ($-$) | `[T] (not a publisher) was not/is not the publisher of [H] ... [SEP] ... [HEAD] Chrono Trigger [/HEAD] ... [TAIL] Square [/TAIL] ...` | **1 (Đúng)** |
| **$\neg p_3$** | $(s_2, r_1: \text{developer})$ | Âm ($-$) | `[T] (not a game developer) was not/is not the developer of [H] ... [SEP] ... [HEAD] Chrono Trigger [/HEAD] ... [TAIL] Nintendo of America [/TAIL].` | **1 (Đúng)** |
| **$\neg p_4$** | $(s_2, r_2: \text{publisher})$ | Âm ($-$) | `[T] (not a publisher) was not/is not the publisher of [H] ... [SEP] ... [HEAD] Chrono Trigger [/HEAD] ... [TAIL] Nintendo of America [/TAIL].` | **0 (Sai)** |

---

##### 🔹 Bước 2: Qua Proposition Encoder tạo 8 vector $\mathbf{v} \in \mathbb{R}^{3072}$
1. Đưa cả 8 chuỗi qua `BERT-base`. Với mỗi chuỗi, trích xuất đúng 6 vector ($768$ chiều) tại các token `[H]`, `[T]`, `[HEAD]`, `[/HEAD]`, `[TAIL]`, `[/TAIL]`.
2. Với mệnh đề $p_1$:
   * `header` trộn `[HEAD]` và `[/HEAD]` (quanh chữ *Chrono Trigger*) $\to \mathbf{e}_h^{(s)} \in \mathbb{R}^{768}$.
   * `tailer` trộn `[TAIL]` và `[/TAIL]` (quanh chữ *Square*) $\to \mathbf{e}_t^{(s)} \in \mathbb{R}^{768}$.
   * Ghép lại thành $\mathbf{x}_s \in \mathbb{R}^{1536}$ rồi đưa qua cổng `pos_signer` $\to \Phi^+(\mathbf{x}_s) \in \mathbb{R}^{1536}$.
   * Hai token `[H]`, `[T]` trong schema `developer` đi qua `relationer` và `pos_signer` $\to \Phi^+(\mathbf{x}_\tau) \in \mathbb{R}^{1536}$.
   * Ghép nối thu được $\mathbf{v}_{p_1} \in \mathbb{R}^{3072}$. Tương tự cho 7 mệnh đề còn lại (4 mệnh đề âm đi qua `neg_signer` $\Phi^-$).
3. **Trạng thái cục bộ (Nếu dừng ở đây mà không có Reasoner):**
   * Ở câu $s_1$: Nhờ cụm *"was originally built by"* khớp rõ với *"developer"*, vector $\mathbf{v}_{p_1}$ rất mạnh (tự tin $p_1$ Đúng), $\mathbf{v}_{\neg p_2}$ rất mạnh (tự tin $\neg p_2$ Đúng).
   * Ở câu $s_2$: Cụm *"the release ... was handled by"* gây phân vân giữa $p_3$ (`developer`) và $p_4$ (`publisher`). Điểm cục bộ có thể nghiêng nhầm sang $p_3$ (ví dụ xác suất cục bộ $p_3 = 0.55$, $p_4 = 0.45$).

---

##### 🔹 Bước 3: Đi qua Global Neuro-Symbolic Reasoner (3 giai đoạn sửa lỗi)

```mermaid
flowchart LR
    subgraph Anchor["Câu s1 (Rõ nghĩa - Anchor)"]
        P1["p1: Square là developer\ncủa Chrono Trigger (ĐÚNG RÕ)"]
        NP2["¬p2: Square KHÔNG phải\npublisher (ĐÚNG RÕ)"]
    end

    subgraph Ambiguous["Câu s2 (Mơ hồ - Cần sửa lỗi)"]
        NP3["¬p3: Nintendo KHÔNG phải\ndeveloper của Chrono Trigger"]
        P4["p4: Nintendo là publisher\ncủa Chrono Trigger"]
    end

    P1 -- "w_(p1 -> ¬p3) = 0.89\n(Đã có Square là developer thì\nNintendo không phải developer)" --> NP3
    P1 -- "w_(p1 -> p4) = 0.85\n(Làm rõ ranh giới ngữ nghĩa\ndeveloper vs publisher)" --> P4
    NP3 -- "w_(¬p3 -> p4) = 0.92\n(Không phải developer trong ngữ cảnh\n'release' -> chính là publisher)" --> P4
```

1. **Giai đoạn 3.1 (Implication Induction):** Mô hình nhân ma trận $(8 \times 3072) \times (3072 \times 8)$ tạo ra ma trận kéo theo $W \in \mathbb{R}^{8 \times 8}$.
   * Vì $p_1$ khẳng định *"Square là developer của Chrono Trigger"*, mô hình phát hiện mối liên hệ kéo theo rất mạnh từ $p_1$ sang $\neg p_3$ (*"Nintendo of America KHÔNG phải là developer của Chrono Trigger"*), cho trọng số $w_{p_1 \to \neg p_3} = 0.89$, và từ $p_1, \neg p_3$ kéo theo $p_4$ (*"Nintendo of America là publisher"*), cho $w_{p_1 \to p_4} = 0.85$.
2. **Giai đoạn 3.2 (Soft Modus Ponens):**
   * Mệnh đề $p_4$ và $\neg p_3$ của câu mơ hồ $s_2$ gom chứng cứ toàn cục bằng cách lấy tổng có trọng số các vector khác:
     $$\mathbf{v}'_{p_4} = 0.85\,\mathbf{v}_{p_1} + 0.92\,\mathbf{v}_{\neg p_3} + \dots$$
     $$\mathbf{v}'_{\neg p_3} = 0.89\,\mathbf{v}_{p_1} + \dots$$
3. **Giai đoạn 3.3 (Soft Disjunction Gate):**
   * Vì câu $s_2$ ban đầu có ngữ nghĩa cục bộ mơ hồ, cổng `self.gate` tự động giảm trọng số cục bộ $\lambda_4$ xuống thấp (ví dụ $\lambda_4 = 0.3$) và mở rộng cửa nhận bằng chứng toàn cục ($1 - \lambda_4 = 0.7$):
     $$\mathbf{v}''_{p_4} = 0.3\,\mathbf{v}_{p_4} + 0.7\,\mathbf{v}'_{p_4}$$
   * Ngược lại, với câu $s_1$ vốn đã rất rõ ràng, cổng giữ $\lambda_1 \approx 0.85$ để bảo toàn ngữ nghĩa gốc của nó.

---

##### 🔹 Bước 4: Ra quyết định cuối cùng (Contrastive Margin)
Sau khi đi qua tầng `self.classifier`, giả sử ta thu được các logit cho câu mơ hồ $s_2$:
* Với quan hệ $r_1$ (`developer`): Logit dương $l_{r_1}^+ (p_3) = -0.8$, Logit âm $l_{r_1}^- (\neg p_3) = +1.9$ (do $\neg p_3$ được $p_1$ bơm chứng cứ mạnh).
  $$\implies \text{Margin}(r_1) = l_{r_1}^+ - l_{r_1}^- = -0.8 - 1.9 = \mathbf{-2.7}$$
* Với quan hệ $r_2$ (`publisher`): Logit dương $l_{r_2}^+ (p_4) = +2.1$, Logit âm $l_{r_2}^- (\neg p_4) = -1.5$.
  $$\implies \text{Margin}(r_2) = l_{r_2}^+ - l_{r_2}^- = 2.1 - (-1.5) = \mathbf{+3.6}$$
* **Kết luận:** $\hat{r} = \arg\max(-2.7, +3.6) = r_2$ (**`publisher`**) $\to$ **Dự đoán chính xác!**

---

#### B. Cách chia Train / Dev / Test của Paper (Chi tiết để tái dựng thực nghiệm)

Trong bài toán Zero-Shot Relation Extraction, dữ liệu **không chia ngẫu nhiên theo từng câu** mà bắt buộc phải **chia theo nhãn quan hệ (Relation-level Disjoint Split)** để đảm bảo mô hình chưa từng nhìn thấy bất kỳ câu nào thuộc các quan hệ kiểm thử trong lúc train:
$$R_{\text{train}} \cap R_{\text{dev}} = \emptyset, \quad R_{\text{train}} \cap R_{\text{test}} = \emptyset, \quad R_{\text{dev}} \cap R_{\text{test}} = \emptyset$$

Cụ thể, trong thư mục [`Datasets/`](file:///d:/2026.1/NLP/BTL/nsr/Datasets) của dự án, tác giả thực hiện trên 2 bộ dữ liệu chuẩn với cấu trúc chia như sau:

| Thông số chia dữ liệu | Bộ dữ liệu **FewRel** | Bộ dữ liệu **Wiki-ZSL** |
| :--- | :--- | :--- |
| **Nguồn dữ liệu & Đặc điểm** | Wikipedia, được con người gán nhãn thủ công (chất lượng cao, cân bằng tuyệt đối: đúng 700 câu / 1 quan hệ). | Wikidata, tạo bằng giám sát từ xa (*distant supervision*, quy mô lớn, số câu mỗi quan hệ không đều). |
| **Tổng số câu & Tổng số quan hệ** | **56,000 câu** — **80 quan hệ** | **94,383 câu** — **113 quan hệ** |
| **Tập `dev` (Validation)** | Cố định **5 quan hệ** (3,500 câu) để tinh chỉnh siêu tham số. | Cố định **5 quan hệ** để tinh chỉnh siêu tham số. |
| **Tập `test` (Unseen Relations $m$)** | Thay đổi theo 3 cấu hình độ khó $m \in \{5, 10, 15\}$:<br>• $m = 5$: **5 quan hệ** (3,500 câu)<br>• $m = 10$: **10 quan hệ** (7,000 câu)<br>• $m = 15$: **15 quan hệ** (10,500 câu) | Thay đổi theo 3 cấu hình độ khó $m \in \{5, 10, 15\}$:<br>• $m = 5$: **5 quan hệ chưa biết**<br>• $m = 10$: **10 quan hệ chưa biết**<br>• $m = 15$: **15 quan hệ chưa biết** |
| **Tập `train` (Seen Relations)** | Toàn bộ các quan hệ còn lại ($80 - 5 - m$):<br>• Với $m=5$: **70 quan hệ** (49,000 câu)<br>• Với $m=10$: **65 quan hệ** (45,500 câu)<br>• Với $m=15$: **60 quan hệ** (42,000 câu) | Toàn bộ các quan hệ còn lại ($113 - 5 - m$):<br>• Với $m=5$: **103 quan hệ**<br>• Với $m=10$: **98 quan hệ**<br>• Với $m=15$: **93 quan hệ** |
| **Số lần lặp (Cross-Validation Folds)** | Chia bằng **5 random seeds (`seed_0` $\to$ `seed_4`)**. Mỗi seed bốc ngẫu nhiên một tập quan hệ $R_{\text{test}}$ khác nhau. Huấn luyện từ đầu trên từng seed và báo cáo **trung bình cộng Macro P / R / F1 của 5 seeds**. | Chia bằng **5 random seeds (`seed_0` $\to$ `seed_4`)** tương tự FewRel và lấy trung bình cộng kết quả trên 5 seeds. |

> [!IMPORTANT]
> **Sự khác biệt giữa cách tạo Batch lúc Train và lúc Test trong [`utils.py`](file:///d:/2026.1/NLP/BTL/nsr/utils.py):**
> * **Lúc Train ([`TrainCollator`](file:///d:/2026.1/NLP/BTL/nsr/utils.py#L129-L179)):** Tập train có tới 60–103 quan hệ. Nếu ghép mỗi câu với tất cả 100 quan hệ thì $K = 2 \times 32 \times 100 = 6400$ chuỗi (tràn bộ nhớ GPU ngay lập tức). Do đó, với mỗi câu trong mini-batch ($N = 32$), tác giả chỉ lấy **$M = 4$ quan hệ (`max_relations = 4`)**: gồm **1 quan hệ đúng** của câu đó + **3 quan hệ âm (negative relations)** được lấy mẫu ngẫu nhiên động (*dynamic in-batch negative sampling*) từ nhãn của các câu khác trong cùng mini-batch 32 câu. Như vậy lúc train mỗi bước có $K = 2 \times 32 \times 4 = 256$ mệnh đề.
> * **Lúc Test ([`EvalCollator`](file:///d:/2026.1/NLP/BTL/nsr/utils.py#L181-L221)):** Mô hình không biết nhãn nào đúng, nên mỗi câu trong batch ($N = 32$) được ghép với **toàn bộ $M = m \in \{5, 10, 15\}$ quan hệ chưa biết** trong `test_labels.json`. Do đó lúc test một batch có $K = 2 \times 32 \times m \in \{320, 640, 960\}$ mệnh đề.

---

## 4. Những gì bài báo đã cải thiện được (Đóng góp & Kết quả)

1. **Thiết lập kỷ lục SOTA mới trên mọi cấu hình (Vượt trội đặc biệt khi số quan hệ lớn):**
   * Trên cả hai bộ dữ liệu *Wiki-ZSL* và *FewRel* với $m \in \{5, 10, 15\}$, G-NSR đều đứng đầu bảng, tăng trung bình **+4.14% F1** so với các phương pháp trước.
   * Ở cấu hình thử thách nhất **$m = 15$**, G-NSR đạt **81.71% F1** trên Wiki-ZSL và **88.10% F1** trên FewRel (trung bình **84.91%**), bỏ xa phương pháp đứng thứ hai (*CE-DA*: 79.22% và *GLiREL*: 79.20%) tới **+5.69 điểm F1**.
2. **Đánh bại các Mô hình Ngôn ngữ Lớn (LLMs) với chi phí tham số nhỏ hơn hàng trăm lần:**
   * Dù chỉ sử dụng backbone `BERT-base` (**110M tham số**), G-NSR đạt F1 trung bình **90.24%** trên 6 cấu hình, vượt xa `ChatIE` dùng **Qwen3-235B** (77.09%) hay **GPT-5** (79.67%), `MICRE` dùng **LLaMA-7B** (77.65%), và `RE-GAR-AD` dùng **GPT-3.5-turbo** (81.37%).
3. **Khắc phục triệt để sự mơ hồ cục bộ nhờ cơ chế truyền chứng cứ (Anchor Propagation):**
   * Thực nghiệm Ablation (Bảng 4 bài báo) chứng minh sự cộng hưởng giữa hai góc nhìn: Nếu bỏ *Neuro-Symbolic Reasoner* thì F1 trên FewRel ($m=15$) tụt từ `88.10%` xuống `84.28%` (-3.82%); ngược lại nếu bỏ *Local Perspective* (chỉ lấy vector chứng cứ toàn cục $\mathbf{v}'_{p_i}$ mà vứt bỏ $\mathbf{v}_{p_i}$) thì F1 tụt sâu nhất xuống `83.12%` (-4.98%). Điều này chứng tỏ: **Ngữ nghĩa cục bộ tốt tạo ra các điểm neo (anchors) chuẩn xác, và suy luận toàn cục dùng các điểm neo đó để sửa lỗi cho các câu khó.**
4. **Hiệu năng tính toán (Throughput) nhanh nhất trong các baseline:**
   * Nhờ biểu diễn toàn bộ quy trình suy diễn logic thành các phép nhân ma trận dày (`matmul`) thân thiện với khả năng tính toán song song trên GPU, G-NSR đạt tốc độ xử lý (số câu/giây) cao hơn cả *CE-DA*, *GLiREL* và *RE-GAR-AD* trên mọi cấu hình $m \in \{5, 10, 15\}$.

---

## 5. Những điểm có thể cải thiện thêm (Hướng phát triển & Khắc phục điểm nghẽn)

Khi đọc kỹ bài báo kết hợp với việc đối chiếu trực tiếp mã nguồn thực tế trong [`modeling.py`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py), chúng ta có thể chỉ ra **2 nhóm cải thiện lớn** (rất hữu ích nếu muốn phát triển tiếp thành đồ án nâng cao hoặc bài báo mới):

### 5.1. Cải thiện về mặt Thuật toán & Lý thuyết Suy luận (Algorithmic Improvements)

1. **Chặn nhiễu "Nguyên lý bùng nổ" (Principle of Explosion) trong Soft Modus Ponens:**
   * *Vấn đề:* Theo định nghĩa Material Implication (Công thức 12), khi mệnh đề tiền đề $p_j$ là **Sai ($y_j = 0$)** thì phép kéo theo $p_j \to p_i$ luôn có nhãn **$y_{j \to i} = 1$** với mọi $p_i$ (mệnh đề sai kéo theo bất kỳ điều gì cũng hợp lệ). Trong Công thức 9 của bài báo ($\mathbf{v}'_{p_i} = \sum_{j \neq i} w_{j \to i} \mathbf{v}_{p_j}$), tác giả chỉ nhân trọng số kéo theo $w_{j \to i}$ với $\mathbf{v}_{p_j}$ mà **quên nhân với xác suất đúng $\hat{y}_j$ của chính tiền đề $p_j$**! Hệ quả là các mệnh đề sai (chiếm tới 50%–87.5% tổng số mệnh đề trong batch) lại có $w_{j \to i} \approx 1$ và bơm thẳng vector của chúng vào $\mathbf{v}'_{p_i}$, gây nhiễu chứng cứ toàn cục.
   * *Cách cải thiện:* Đưa độ tin cậy của tiền đề $\phi_j = \big(\sigma(l_j^{\text{local}})\big)^2$ vào công thức Modus Ponens:
     $$\alpha_{j \to i} \propto \phi_j \cdot w_{j \to i}$$
     Khi đó, chỉ những tiền đề **vừa có khả năng đúng cao ($\phi_j \approx 1$)**, **vừa có quan hệ kéo theo mạnh ($w_{j \to i} \approx 1$)** mới được phép truyền chứng cứ.
2. **Mở rộng từ Suy luận 1 bước (1-Hop) sang Suy luận Đa bước (Multi-Hop Reasoning):**
   * *Vấn đề:* G-NSR hiện tại chỉ thực hiện đúng 1 lần truyền chứng cứ ($p_j \to p_i$). Trong thực tế, có những câu rất khó không thể giải quyết trực tiếp từ câu dễ, mà cần một chuỗi bắc cầu: Câu cực dễ ($p_a$) làm rõ nghĩa cho câu trung bình ($p_b$), rồi câu trung bình ($p_b$) mới đủ độ tin cậy để giải quyết câu khó ($p_c$): $p_a \to p_b \to p_c$.
   * *Cách cải thiện:* Thiết kế vòng lặp suy luận $T = 2$ hoặc $3$ bước (dùng chung trọng số *shared weights* để không tăng tham số) kết hợp lọc **Top-$k$ tiền đề mạnh nhất** ở mỗi bước để tránh hiện tượng nhòe đặc trưng (*over-smoothing*).
3. **Bổ sung Ràng buộc Loại trừ Nội câu (Intra-Sentence Mutual Exclusivity) và Listwise Margin Loss:**
   * *Vấn đề:* Lúc đánh giá (Test), mô hình chọn `argmax` của hiệu $(l_r^+ - l_r^-)$ giữa $M$ quan hệ ứng viên của **cùng một câu**. Tuy nhiên lúc huấn luyện (Train), hàm $\mathcal{L}_{\text{pred}}$ chỉ tính BCE rời rạc trên từng mệnh đề mà không có hàm Loss nào ép biên $(l_{r_{\text{đúng}}}^+ - l_{r_{\text{đúng}}}^-)$ phải lớn hơn biên $(l_{r_{\text{sai}}}^+ - l_{r_{\text{sai}}}^-)$ của cùng câu đó.
   * *Cách cải thiện:* Thêm thành phần **Listwise Cross-Entropy Loss** (với nhiệt độ $\tau$) trực tiếp trên vector điểm biên $s_{n, r} = l_{n, r}^+ - l_{n, r}^-$ giữa $M$ quan hệ trong cùng một câu $n$.
4. **Giảm sự phụ thuộc vào mẫu Schema thủ công:**
   * *Vấn đề:* Hiện tại các mẫu *Duality Type-Constrained Schemas* trong `fewrel_prompts.json` và `wikizsl_prompts.json` phải được thiết kế trước cho từng quan hệ. Khi áp dụng vào miền dữ liệu thực tế mới hoàn toàn, có thể tự động hóa bước sinh Schema đối ngẫu bằng LLM nhỏ hoặc học các *Soft Relation Prompts* kết hợp kiểm tra kiểu thực thể tự động.

---

### 5.2. Cải thiện về mặt Kiến trúc Mạng & Code thực tế trong [`modeling.py`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py)

Khi kiểm tra kỹ mã nguồn [`modeling.py`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py), có **4 điểm nghẽn kỹ thuật** rất đáng giá có thể sửa ngay để mô hình nhẹ hơn, chạy ổn định hơn và tăng F1:

| Điểm nghẽn trong [`modeling.py`](file:///d:/2026.1/NLP/BTL/nsr/modeling.py) | Nguyên nhân cụ thể trong Code | Giải pháp nâng cấp khi tái dựng |
| :--- | :--- | :--- |
| **1. Nút thắt cổ chai ngữ cảnh & Thiếu tương tác chéo Câu–Schema** | Dòng [119–137](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L119-L137): Chỉ lấy đúng 6 token biên mà bỏ rơi token `[CLS]` (chứa ngữ cảnh động từ quan hệ & từ phủ định). Biểu diễn câu `entity_embeds` và biểu diễn schema `relation_embeds` đi qua hai nhánh độc lập rồi chỉ ghép nối tuyến tính (`torch.cat`), không hề có tích tương tác $\mathbf{r} \odot \mathbf{e}$ hay độ lệch $|\mathbf{r} - \mathbf{e}|$. | Trích xuất thêm vector `[CLS]` (`token_embeds[:, 0]`) hoặc Attention Pooling trên các từ nằm giữa hai thực thể; kết hợp đặc trưng tương tác chéo $[\mathbf{r};\; \mathbf{e};\; \mathbf{r} \odot \mathbf{e};\; |\mathbf{r} - \mathbf{e}|;\; \mathbf{h}_{[\text{CLS}]}]$ trước khi đưa vào Reasoner. |
| **2. Phình đại tham số tại cổng `self.gate` (302M tham số!)** | Dòng [103–109](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L103-L109): `self.gate` khởi tạo `FeedForward(2 * 4 * 768)` tức là tầng tuyến tính $6144 \to 24576 \to 6144$ tiêu tốn tới **302 triệu tham số** (nặng gấp gần 3 lần BERT-base!) chỉ để xuất ra đúng **1 số vô hướng** $\lambda_i \in (0, 1)^1$. | Thay bằng cổng **Bottleneck Channel-wise Gate**: `Linear(6144, 768) -> GELU -> Linear(768, 3072) -> Sigmoid()`. Vừa giảm được **~295 triệu tham số** (tiết kiệm VRAM, chống overfit), vừa cho phép điều chỉnh tỷ lệ pha trộn $\boldsymbol{\lambda}_i \in (0, 1)^{3072}$ riêng cho từng chiều đặc trưng! |
| **3. Ngược chiều nhân ma trận kéo theo** | Dòng [144](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L144) & [165](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L165): Tại dòng 165, `imply_labels[j, i]` giám sát chiều $p_j \to p_i$ ($j$ là hàng/tiền đề, $i$ là cột/kết luận). Nhưng tại dòng 144, `torch.matmul(weights, triplet_embeds)` lại nhân theo hàng ($\sum_c w_{i \to c} \mathbf{v}_c$ — gom các hệ quả do $p_i$ suy ra) thay vì gom các tiền đề $p_j$ suy ra $p_i$. | Chuyển vị ma trận trọng số `weights.transpose(-2, -1)` trước khi nhân với `triplet_embeds` để gom đúng các tiền đề $j \to i$ theo đúng công thức Modus Ponens. |
| **4. Lệch chuẩn quy mô (Scale Shift) theo $K$ và tràn số FP16** | Dòng [139](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L139) & [144](file:///d:/2026.1/NLP/BTL/nsr/modeling.py#L144): Tích vô hướng 3072 chiều không chia cho $\sqrt{3072}$ dễ làm bão hòa hàm Sigmoid và gây `NaN` khi chạy Mixed Precision FP16. Ngoài ra, tổng $\sum_{j \neq i} w_{j \to i} \mathbf{v}_{p_j}$ không được chuẩn hóa khiến độ lớn vector toàn cục lúc Test $m=15$ ($K=960$) phình gấp **3.75 lần** so với lúc Train ($K=256$). | Chia chuẩn $\sqrt{4d}$ khi tính `imply_logits`, chuẩn hóa tổng trọng số kéo theo bằng `1` (hoặc bọc `LayerNorm` quanh vector chứng cứ toàn cục `temp`) để biên độ vector bất biến với quy mô $K$. |

