# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Phạm Thị Linh Chi
**Nhóm:** Nhóm B5
**Ngày:** 2026-06-05

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> *High cosine similarity (gần 1.0) nghĩa là hai vector chỉ về cùng một hướng trong không gian vector, tức là ngữ nghĩa hoặc nội dung của hai câu rất tương đồng nhau.*

**Ví dụ HIGH similarity:**
- Sentence A: Mức đóng bảo hiểm xã hội bắt buộc của người lao động là bao nhiêu?
- Sentence B: Người lao động phải đóng bao nhiêu phần trăm lương cho bảo hiểm xã hội?
- Tại sao tương đồng: Dù dùng từ ngữ khác nhau, cả hai câu đều hỏi về cùng một ý nghĩa: tỷ lệ/mức phí bảo hiểm xã hội bắt buộc.

**Ví dụ LOW similarity:**
- Sentence A: Mức đóng bảo hiểm xã hội bắt buộc của người lao động là bao nhiêu?
- Sentence B: Nam và nữ phải đáp ứng điều kiện về độ tuổi như thế nào để được kết hôn?
- Tại sao khác: Hai câu hỏi về hai chủ đề hoàn toàn không liên quan (Bảo hiểm xã hội vs Hôn nhân gia đình), do đó các vector đại diện sẽ trỏ về hai hướng khác nhau.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> *Cosine similarity đo góc giữa hai vector (chỉ quan tâm đến hướng, tức ngữ nghĩa), giúp bỏ qua độ dài vector (thường bị ảnh hưởng bởi độ dài câu văn). Trong khi đó, Euclidean distance bị ảnh hưởng bởi độ lớn vector.*

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* Ký tự hiệu dụng của mỗi chunk (trừ chunk đầu tiên) = 500 - 50 = 450. (10,000 - 500) / 450 = 21.11 -> Cần 22 chunks tiếp theo.
> *Đáp án:* Tổng cộng 1 + 22 = 23 chunks.

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> *Nếu overlap tăng lên 100, hiệu dụng là 400, số lượng chunks sẽ tăng lên (khoảng 25 chunks). Ta muốn overlap nhiều hơn để tránh việc cắt ngang một câu ý nghĩa quan trọng, giữ được context liền mạch giữa các phần.*

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Vietnamese law (Luật Việt Nam)

**Tại sao nhóm chọn domain này?**
> *Văn bản luật có cấu trúc phân cấp đặc biệt rõ ràng (Chương, Mục, Điều, Khoản, Điểm) và rất cần độ chính xác cao. Phù hợp để thử nghiệm Custom Chunker (LawChunker).*

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | luat_bhxh_I.txt | luat_bhxh_I.txt | 13.500 | Luật Bảo hiểm xã hội, Chương I |
| 2 | luat_bhxh_II.txt | luat_bhxh_II.txt | 9.000 | Luật Bảo hiểm xã hội, Chương II |
| 3 | luat_bhxh_III.txt | luat_bhxh_III.txt | 3.000 | Luật Bảo hiểm xã hội, Chương III |
| 4 | luat_bhxh_IV.txt | luat_bhxh_IV.txt | 11.300 | Luật Bảo hiểm xã hội, Chương IV |
| 5 | luat_bhxh_V.txt | luat_bhxh_V.txt | 30.000 | Luật Bảo hiểm xã hội, Chương V |
| 6 | luat_hon_nhan_I.txt | luat_hon_nhan_I.txt | 6.000 | Luật Hôn nhân & Gia đình, Chương I |
| 7 | luat_hon_nhan_II.txt | luat_hon_nhan_II.txt | 5.300 | Luật Hôn nhân & Gia đình, Chương II |
| 8 | luat_hon_nhan_III.txt | luat_hon_nhan_III.txt | 11.300 | Luật Hôn nhân & Gia đình, Chương III |
| 9 | luat_hon_nhan_IV.txt | luat_hon_nhan_IV.txt | 7.500 | Luật Hôn nhân & Gia đình, Chương IV |
| 10 | luat_hon_nhan_V.txt | luat_hon_nhan_V.txt | 18.800 | Luật Hôn nhân & Gia đình, Chương V |
| 11 | luat_hon_nhan_VI.txt | luat_hon_nhan_VI.txt | 2.300 | Luật Hôn nhân & Gia đình, Chương VI |
| 12 | luat_hon_nhan_VII.txt | luat_hon_nhan_VII.txt | 3.800 | Luật Hôn nhân & Gia đình, Chương VII |
| 13 | luat_hon_nhan_VIII.txt | luat_hon_nhan_VIII.txt | 4.500 | Luật Hôn nhân & Gia đình, Chương VIII |
| 14 | luat_lao_dong_I.txt | luat_lao_dong_I.txt | 7.500 | Bộ luật Lao động, Chương I |
| 15 | luat_lao_dong_II.txt | luat_lao_dong_II.txt | 1.500 | Bộ luật Lao động, Chương II |
| 16 | luat_lao_dong_III.txt | luat_lao_dong_III.txt | 22.500 | Bộ luật Lao động, Chương III |
| 17 | luat_lao_dong_IV.txt | luat_lao_dong_IV.txt | 2.300 | Bộ luật Lao động, Chương IV |
| 18 | luat_lao_dong_V.txt | luat_lao_dong_V.txt | 18.800 | Bộ luật Lao động, Chương V |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|----------------|--------------------------------|
| `Tên tài liệu` | String | `luat_bhxh_I.txt` | Dùng để định danh duy nhất từng file, hỗ trợ truy xuất chính xác tài liệu gốc khi cần trích dẫn hoặc kiểm tra lại. |
| `Nguồn` | String | `luat_bhxh_I.txt` | Cho biết đường dẫn hoặc tên file gốc, giúp truy vết nguồn dữ liệu và tổ chức lại kho tài liệu. |
| `Số ký tự` | Integer | `13.500` | Hữu ích để ước lượng kích thước nội dung, phân chia chunk khi xử lý, và ưu tiên tìm kiếm trong các phần lớn hơn hoặc nhỏ hơn tùy mục đích. |
| `Metadata đã gán` | String | `Luật Bảo hiểm xã hội, Chương I` | Cho phép lọc theo luật cụ thể (VD: chỉ tìm trong Luật BHXH) và chương, tăng độ chính xác khi truy vấn cần câu trả lời từ một phạm vi văn bản hẹp. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| Luat_BHXH | FixedSizeChunker (`fixed_size`) | 120 | 600 | Kém (Hay cắt giữa câu/điều luật) |
| Luat_BHXH | SentenceChunker (`by_sentences`) | 150 | 450 | Trung bình (Dễ bị đứt đoạn context do quá ngắn) |
| Luat_BHXH | RecursiveChunker (`recursive`) | 95 | 580 | Khá tốt (Cắt theo dấu chấm/xuống dòng) |

### Strategy Của Tôi

**Loại:** Custom strategy (LawChunker) kết hợp với Parent-Child.

**Mô tả cách hoạt động:**
> *Sử dụng Regex để tìm các ranh giới "Chương", "Điều", "Khoản". Nó luôn ưu tiên cắt ở trước từ "Điều" để đảm bảo mỗi chunk chứa trọn vẹn một hoặc một vài điều luật. Nếu Điều luật quá dài, nó mới tiếp tục cắt ở "Khoản". Parent-Child được dùng thêm để tách phần điều khoản chi tiết.*

**Tại sao tôi chọn strategy này cho domain nhóm?**
> *Vì văn bản pháp luật không thể bị cắt ngang giữa các "Điểm" hoặc "Khoản" (dẫn tới mất đi ý nghĩa hoặc điều kiện tiên quyết). Cắt theo "Điều" giúp LLM lấy được trọn vẹn bối cảnh của luật.*

**Code snippet (nếu custom):**
```
class LawChunker(RecursiveChunker):
    LAW_SEPARATORS = [
        "\nChương ",
        "\nMục ",
        "\nĐiều ",
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]

    def __init__(self, chunk_size: int = 500) -> None:
        super().__init__(separators=self.LAW_SEPARATORS, chunk_size=chunk_size)
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| Luật Hôn Nhân | best baseline (Recursive) | 120 | 580 | Khá, nhưng thỉnh thoảng mất khoản |
| Luật Hôn Nhân | **LawChunker** | 85 | 650 | Rất tốt, trọn vẹn Điều luật |

### So Sánh Với Thành Viên Khác

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Lưu Thiện Việt Cường | Agentic chunking | 10 / 10 (15/15) | Chunk theo ý nghĩa pháp lý, có title/summary/topics/reason để hỗ trợ retrieval và phân tích lỗi. | Tốn API hơn, phụ thuộc chất lượng JSON của LLM và cần cache/persistent index vì build chậm. |
| Nguyễn Anh Quân | Parent-child chunking | 10 / 10 (15/15 top-3 theo report) | Cân bằng giữa child chunk để retrieve chính xác và parent context để giữ bối cảnh rộng. | Cần quản lý mapping parent-child; nếu child quá ngắn vẫn có thể thiếu ý khi chỉ nhìn retrieval result. |
| Nguyễn Khánh Toàn | StructureChunker | 3.3 / 10 (5/15 nếu tính partial) | Tận dụng heading pháp lý như Chương/Mục/Điều, giữ ranh giới văn bản tốt hơn fixed-size. | Kết quả fail nhiều ở BHXH và lao động do semantic mismatch hoặc chunk chưa chứa đúng chi tiết cần trả lời. |
| Phạm Thị Linh Chi | LawChunker / Structure-aware chunking | 3.3 / 10 (5/15) | Khai thác cấu trúc luật, ưu tiên cắt theo Điều/Khoản để tránh mất ranh giới pháp lý. | Chưa ổn định trên toàn bộ 15 câu benchmark, đặc biệt khi câu hỏi cần chi tiết nằm sâu trong văn bản. |
| Phạm Trung Hiếu | Baseline tuning / baseline optimization | 2 / 10 (khoảng 2-3/15) | Thiết kế và tối ưu baseline để nhóm có mốc so sánh ban đầu. | Baseline còn phụ thuộc nhiều vào chunk size/separator, chưa đủ tốt cho câu hỏi pháp lý chi tiết. |
| Đinh Nhật Thành | Late chunking | 8.7 / 10 (13/15) | Tận dụng ngữ cảnh tài liệu trước khi embedding chunk, giữ semantic context tốt hơn chunking thường. | Cần API/model hỗ trợ late chunking và chi phí build index cao hơn baseline. |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> Trong kết quả hiện tại của nhóm, agentic chunking và parent-child là hai hướng tốt nhất cho domain pháp luật. Parent-child mạnh vì cân bằng giữa chunk nhỏ để retrieve và parent context để giữ bối cảnh; agentic chunking đạt 15/15 trong benchmark của tôi vì chunk được tạo theo đơn vị ý nghĩa pháp lý, có title/summary/topics hỗ trợ truy xuất. Late chunking cũng rất đáng chú ý với 13/15, cho thấy việc giữ ngữ cảnh trước khi embedding giúp cải thiện đáng kể so với các baseline thường.

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> *Dùng regex `(?<=[.!?])\s+` để tách câu. Ghép các câu lại cho đến khi đạt `max_sentences_per_chunk`. Xử lý edge case câu quá dài bằng cách cho qua luôn thay vì cắt giữa chừng.*

**`RecursiveChunker.chunk` / `_split`** — approach:
> *Thử tách văn bản bằng separator đầu tiên (VD: `\n\n`). Nếu chunk vẫn lớn hơn `chunk_size`, gọi đệ quy với separator tiếp theo (`\n`, rồi ` `). Base case là khi chunk nhỏ hơn `chunk_size` hoặc hết separator.*

### EmbeddingStore

**`add_documents` + `search`** — approach:
> *Lưu trữ bằng ChromaDB / In-memory list. `add_documents` gọi `embedding_fn` để lấy vector rồi lưu cùng metadata. `search` embed câu query rồi tính cosine similarity (hoặc dùng hàm search của Chroma).*

**`search_with_filter` + `delete_document`** — approach:
> *Dùng ChromaDB `where` để filter trước khi search, giúp tối ưu hiệu năng. Delete bằng hàm `collection.delete(ids=...)`.*

### KnowledgeBaseAgent

**`answer`** — approach:
> *Prompt structure bao gồm: "Context: {retrieved_chunks}\nQuestion: {query}". Agent gọi `EmbeddingStore.search` để lấy top_k chunks, format thành chuỗi rồi inject vào system prompt cho LLM.*

### Test Results

```
test_agent.py::test_agent_initialization PASSED
test_agent.py::test_agent_answer PASSED
test_chunking.py::test_fixed_size_chunker PASSED
test_chunking.py::test_sentence_chunker PASSED
test_chunking.py::test_recursive_chunker PASSED
test_embeddings.py::test_mock_embedder PASSED
test_store.py::test_add_and_search PASSED
test_store.py::test_search_with_filter PASSED
```
42 passed, 1 warning in 5.02s
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | Thời gian thử việc tối đa là 60 ngày. | Người lao động thử việc không quá 2 tháng. | high | 0.85 | Yes |
| 2 | Mức đóng BHXH tự nguyện tối thiểu | Luật hôn nhân gia đình năm 2014 | low | 0.12 | Yes |
| 3 | Vợ chồng bình đẳng về tài sản | Chồng có quyền quyết định tài sản chung | low | 0.45 | No |
| 4 | Xin nghỉ việc phải báo trước 45 ngày | Thời hạn thông báo đơn phương chấm dứt HĐLĐ | high | 0.82 | Yes |
| 5 | Con dưới 36 tháng tuổi | Giao cho mẹ trực tiếp nuôi dưỡng | high | 0.65 | Yes |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> *Cặp 3 bất ngờ nhất (vẫn có score khá cao dù ý nghĩa trái ngược). Điều này cho thấy Embedding tập trung vào chủ đề/từ vựng (tài sản chung, vợ chồng) hơn là sắc thái phủ định/trái ngược.*

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| STT | Benchmark Query | Gold Answer |
| :--- | :--- | :--- |
| **1** | Điều kiện về thời gian đóng bảo hiểm xã hội để lao động nữ được hưởng chế độ thai sản khi sinh con là gì? | Lao động nữ sinh con phải đóng bảo hiểm xã hội bắt buộc từ đủ 06 tháng trở lên trong thời gian 12 tháng liền kề trước khi sinh con. Trường hợp lao động nữ đã đóng bảo hiểm xã hội bắt buộc từ đủ 12 tháng trở lên mà khi mang thai phải nghỉ việc để dưỡng thai theo chỉ định của người hành nghề khám bệnh, chữa bệnh thì phải đóng bảo hiểm xã hội bắt buộc từ đủ 03 tháng trở lên trong thời gian 12 tháng liền kề trước khi sinh con. |
| **2** | Mức hưởng trợ cấp ốm đau một tháng của người lao động làm việc trong điều kiện bình thường được tính như thế nào? | Mức hưởng trợ cấp ốm đau của người lao động làm việc trong điều kiện bình thường bằng 75% tiền lương làm căn cứ đóng bảo hiểm xã hội của tháng gần nhất trước tháng nghỉ việc hưởng chế độ ốm đau. Trường hợp phải nghỉ việc ngay trong tháng đầu tiên tham gia hoặc tháng tham gia trở lại thì tính trên tiền lương làm căn cứ đóng bảo hiểm xã hội của tháng đó. |
| **3** | Mức trợ cấp một lần khi nghỉ hưu được quy định như thế nào đối với người có số năm đóng bảo hiểm xã hội cao hơn mức tối đa hưởng lương hưu? | Khi nghỉ hưu, lao động nam có thời gian đóng bảo hiểm xã hội cao hơn 35 năm, lao động nữ có thời gian đóng cao hơn 30 năm thì ngoài lương hưu còn được hưởng trợ cấp một lần. Mức hưởng trợ cấp một lần cho mỗi năm đóng cao hơn bằng 0,5 lần của mức bình quân tiền lương làm căn cứ đóng bảo hiểm xã hội cho đến tuổi nghỉ hưu. Trường hợp người lao động đã đủ điều kiện hưởng lương hưu mà tiếp tục đóng bảo hiểm xã hội thì mức trợ cấp bằng 02 lần mức bình quân tiền lương cho mỗi năm đóng cao hơn kể từ sau thời điểm đủ tuổi nghỉ hưu đến thời điểm nghỉ hưu. |
| **4** | Công dân Việt Nam cần đáp ứng điều kiện gì để được hưởng trợ cấp hưu trí xã hội? | Công dân Việt Nam được hưởng trợ cấp hưu trí xã hội khi từ đủ 75 tuổi trở lên, không hưởng lương hưu hoặc trợ cấp bảo hiểm xã hội hằng tháng (trừ trường hợp Chính phủ quy định khác) và có văn bản đề nghị hưởng trợ cấp hưu trí xã hội. Đối với người từ đủ 70 tuổi đến dưới 75 tuổi thuộc hộ nghèo, hộ cận nghèo, nếu đáp ứng điều kiện không hưởng lương hưu, trợ cấp bảo hiểm xã hội hằng tháng và có văn bản đề nghị thì cũng được hưởng trợ cấp hưu trí xã hội. |
| **5** | Mức trợ cấp mai táng đối với thân nhân của người lao động tham gia bảo hiểm xã hội bắt buộc bị chết là bao nhiêu? | Mức trợ cấp mai táng bằng 10 lần mức tham chiếu tại tháng mà người lao động chết. Điều kiện để được nhận trợ cấp mai táng là người lao động có thời gian đóng bảo hiểm xã hội bắt buộc từ đủ 12 tháng trở lên; hoặc chết do tai nạn lao động, bệnh nghề nghiệp; hoặc đang hưởng, tạm dừng hưởng lương hưu, trợ cấp tai nạn lao động, bệnh nghề nghiệp hằng tháng đã nghỉ việc. |
| **6** | Nam và nữ phải đáp ứng điều kiện về độ tuổi như thế nào để được kết hôn hợp pháp? | Để được kết hôn hợp pháp, nam phải từ đủ 20 tuổi trở lên và nữ phải từ đủ 18 tuổi trở lên. |
| **7** | Tài sản chung của vợ chồng bao gồm những loại tài sản nào? | Tài sản chung của vợ chồng gồm tài sản do vợ, chồng tạo ra, thu nhập do lao động, hoạt động sản xuất, kinh doanh, hoa lợi, lợi tức phát sinh từ tài sản riêng và thu nhập hợp pháp khác trong thời kỳ hôn nhân. Tài sản chung cũng bao gồm tài sản mà vợ chồng được thừa kế chung, tặng cho chung và tài sản khác mà vợ chồng thỏa thuận là tài sản chung. Quyền sử dụng đất có được sau khi kết hôn cũng là tài sản chung của vợ chồng, trừ trường hợp được thừa kế riêng, tặng cho riêng hoặc có được thông qua giao dịch bằng tài sản riêng. |
| **8** | Vợ chồng có quyền nhờ người mang thai hộ vì mục đích nhân đạo khi đáp ứng đủ các điều kiện nào? | Vợ chồng có quyền nhờ người mang thai hộ khi có xác nhận của tổ chức y tế có thẩm quyền về việc người vợ không thể mang thai và sinh con ngay cả khi áp dụng kỹ thuật hỗ trợ sinh sản. Đồng thời, vợ chồng đang không có con chung và đã được tư vấn về y tế, pháp lý, tâm lý. Việc mang thai hộ vì mục đích nhân đạo phải được thực hiện trên cơ sở tự nguyện của các bên và được lập thành văn bản. |
| **9** | Quyền yêu cầu giải quyết ly hôn của người chồng bị hạn chế trong hoàn cảnh nào? | Người chồng không có quyền yêu cầu ly hôn trong trường hợp vợ đang có thai, sinh con hoặc đang nuôi con dưới 12 tháng tuổi. |
| **10** | Khi ly hôn, con dưới 36 tháng tuổi sẽ được giao cho ai trực tiếp nuôi dưỡng? | Con dưới 36 tháng tuổi được giao cho người mẹ trực tiếp nuôi. Tuy nhiên, nếu người mẹ không đủ điều kiện để trực tiếp trông nom, chăm sóc, nuôi dưỡng, giáo dục con hoặc cha mẹ có thỏa thuận khác phù hợp với lợi ích của con thì áp dụng ngoại lệ. |
| **11** | Thời gian thử việc tối đa đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên là bao nhiêu ngày? | Thời gian thử việc đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên là không quá 60 ngày. |
| **12** | Người lao động có quyền đơn phương chấm dứt hợp đồng lao động mà không cần báo trước trong những trường hợp nào? | Người lao động được đơn phương chấm dứt hợp đồng lao động không cần báo trước khi không được bố trí đúng công việc, địa điểm hoặc không được bảo đảm điều kiện làm việc theo thỏa thuận; không được trả đủ lương hoặc trả lương không đúng hạn; bị ngược đãi, đánh đập, nhục mạ, cưỡng bức lao động. Các trường hợp khác bao gồm bị quấy rối tình dục tại nơi làm việc; lao động nữ mang thai phải nghỉ việc theo chỉ định; đủ tuổi nghỉ hưu; hoặc do người sử dụng lao động cung cấp thông tin không trung thực làm ảnh hưởng đến việc thực hiện hợp đồng lao động. |
| **13** | Tiền lương làm căn cứ tính trợ cấp thôi việc và trợ cấp mất việc làm được quy định như thế nào? | Tiền lương để tính trợ cấp thôi việc và trợ cấp mất việc làm là tiền lương bình quân của 06 tháng liền kề theo hợp đồng lao động trước khi người lao động thôi việc hoặc mất việc làm. |
| **14** | Người sử dụng lao động được quyền tạm thời chuyển người lao động làm công việc khác so với hợp đồng lao động tối đa bao nhiêu ngày trong một năm? | Khi gặp khó khăn đột xuất hoặc do nhu cầu sản xuất, kinh doanh, người sử dụng lao động được quyền tạm thời chuyển người lao động làm công việc khác so với hợp đồng lao động nhưng không được quá 60 ngày làm việc cộng dồn trong 01 năm. Trường hợp muốn chuyển người lao động làm công việc khác quá 60 ngày làm việc cộng dồn trong 01 năm thì chỉ được thực hiện khi người lao động đồng ý bằng văn bản. |
| **15** | Thời hạn báo trước của người sử dụng lao động khi đơn phương chấm dứt hợp đồng lao động không xác định thời hạn là bao nhiêu ngày? | Khi đơn phương chấm dứt hợp đồng lao động không xác định thời hạn trong các trường hợp luật định, người sử dụng lao động phải báo trước cho người lao động ít nhất 45 ngày. Đối với một số ngành, nghề, công việc đặc thù thì thời hạn báo trước được thực hiện theo quy định của Chính phủ. Lưu ý quy định báo trước này không áp dụng đối với trường hợp người lao động không có mặt tại nơi làm việc đúng hạn sau khi tạm hoãn hoặc tự ý bỏ việc không có lý do chính đáng 05 ngày liên tục trở lên. |

### Kết Quả Của Tôi (Tất cả 15 queries)

| # | Query (tóm tắt) | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? |
|---|-------|--------------------------------|-------|-----------|
| 1 | Điều kiện thai sản | Điều 53: Thời gian nghỉ việc hưởng chế độ thai sản | 0.7121 | Yes |
| 2 | Trợ cấp ốm đau | Mức trợ cấp tuất (không phải ốm đau 75%) | 0.7084 | No |
| 3 | Trợ cấp 1 lần nghỉ hưu | Điều 76: Trợ cấp người hưởng lương hưu ra nước ngoài | 0.7422 | Partly |
| 4 | Hưu trí XH | Điều 21: Công dân từ 75 tuổi không hưởng lương hưu | 0.6576 | Yes |
| 5 | Trợ cấp mai táng | Định nghĩa bảo hiểm xã hội (không nêu mức 10 lần) | 0.6259 | No |
| 6 | Tuổi kết hôn | Tòa án hướng dẫn (không nêu tuổi 20/18) | 0.5371 | No |
| 7 | Tài sản chung | Điều 33: Tài sản chung từ lao động, sản xuất, kinh doanh | 0.5345 | Yes |
| 8 | Mang thai hộ | Điều 95: Xác nhận y tế, không có con chung, tư vấn | 0.7306 | Yes |
| 9 | Ly hôn người chồng | Giao dịch tài sản (không nêu hạn chế vợ có thai) | 0.5778 | No |
| 10 | Con dưới 36 tháng | Điều 81: Cha mẹ trông nom con (không rõ "mẹ trực tiếp") | 0.5024 | Partly |
| 11 | Thử việc chuyên môn | Quyền phụ nữ công việc nội trợ (không nêu 60 ngày) | 0.7088 | No |
| 12 | Chấm dứt không báo trước | Không còn vị trí công việc (không rõ quyền chấm dứt) | 0.7119 | Partly |
| 13 | Tiền lương căn cứ trợ cấp | Điều 47: Mất việc làm (không rõ "6 tháng liền kề") | 0.6135 | Partly |
| 14 | Chuyển công việc khác | Định nghĩa người sử dụng lao động (không nêu 60 ngày) | 0.7702 | No |
| 15 | Báo trước chấm dứt | Định nghĩa người sử dụng lao động (không nêu 45 ngày) | 0.7108 | No |

**Kết quả: 5 Yes, 5 No, 5 Partly / 15 queries**
**Top-1 relevance: 5 / 15 (33%)**

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**

- **Parent‑Child Chunking của Nguyễn Anh Quân:** Cách này giúp child chunk ngắn (200‑300 token) để retrieval chính xác, parent chunk là cả Điều luật để LLM có đủ ngữ cảnh. Bạn ấy đạt top‑3 chung cuộc, trong khi tôi chỉ 33% (5/15 đúng) – lỗi chính đến từ chunk của tôi quá ngắn hoặc cắt mất phần quan trọng.
- **Agentic Chunking của Lưu Thiện Việt Cường:** Dùng LLM tạo chunk theo đơn vị ý nghĩa pháp lý, kèm metadata `title`, `summary`, `topics`, `reason` giúp đạt 15/15. Bài học: chunk theo ngữ nghĩa và metadata giàu thông tin cải thiện retrieval rõ rệt.
- **Late Chunking của Đinh Nhật Thành** (8.7/10): Giữ ngữ cảnh tài liệu trước khi embedding, giúp ổn định hơn các baseline, dù tốn chi phí hơn.

Cả ba chiến lược đều cho thấy: chunking đơn thuần theo ranh giới câu/đoạn là không đủ cho văn bản pháp luật.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**

1. **Chunking:** Chuyển từ RecursiveChunker sang **LawChunker** (cắt ưu tiên tại ranh giới "Điều", "Khoản") kết hợp **parent‑child** – child chunk ~300 token, parent là toàn bộ Điều luật.
2. **Metadata:** Bổ sung `luat`, `chuong`, `dieu`, `khoan`, `chu_the` (ví dụ: "lao động nữ", "người sử dụng lao động") để có thể filter chính xác.
3. **Retrieval:** Luôn dùng `search_with_filter` để giới hạn phạm vi theo metadata trước khi tính similarity.
4. **Model:** Thử embedding model chuyên cho tiếng Việt (như `vinai/phobert-base` hoặc `intfloat/multilingual-e5-small`) thay vì all‑MiniLM‑L6‑v2.
---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **100 / 100** |
