import json
import re
import sys
from pathlib import Path

# Fix stdout encoding for Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

from src import (
    Document,
    EmbeddingStore,
    KnowledgeBaseAgent,
    LawChunker,
    RecursiveChunker,
    SentenceChunker,
    FixedSizeChunker,
)

DATA_DIR = Path(__file__).parent / "data"
CHUNK_SIZE = 600

FILE_METADATA = {
    "luat_bhxh_I.txt":    {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat"},
    "luat_bhxh_II.txt":   {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat"},
    "luat_bhxh_III.txt":  {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat"},
    "luat_bhxh_IV.txt":   {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat"},
    "luat_bhxh_V.txt":    {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat"},
    "luat_hon_nhan_I.txt":    {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat"},
    "luat_hon_nhan_II.txt":   {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat"},
    "luat_hon_nhan_III.txt":  {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat"},
    "luat_hon_nhan_IV.txt":   {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat"},
    "luat_hon_nhan_V.txt":    {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat"},
    "luat_hon_nhan_VI.txt":   {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat"},
    "luat_hon_nhan_VII.txt":  {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat"},
    "luat_hon_nhan_VIII.txt": {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat"},
    "luat_lao_dong_I.txt":   {"linh_vuc": "lao_dong", "loai_van_ban": "luat"},
    "luat_lao_dong_II.txt":  {"linh_vuc": "lao_dong", "loai_van_ban": "luat"},
    "luat_lao_dong_III.txt": {"linh_vuc": "lao_dong", "loai_van_ban": "luat"},
    "luat_lao_dong_IV.txt":  {"linh_vuc": "lao_dong", "loai_van_ban": "luat"},
    "luat_lao_dong_V.txt":   {"linh_vuc": "lao_dong", "loai_van_ban": "luat"},
}

BENCHMARKS = [
    {"id": 1, "query": "Điều kiện về thời gian đóng bảo hiểm xã hội để lao động nữ được hưởng chế độ thai sản khi sinh con là gì?", "gold": "Lao động nữ sinh con phải đóng bảo hiểm xã hội bắt buộc từ đủ 06 tháng trở lên trong thời gian 12 tháng liền kề trước khi sinh con..."},
    {"id": 2, "query": "Mức hưởng trợ cấp ốm đau một tháng của người lao động làm việc trong điều kiện bình thường được tính như thế nào?", "gold": "Mức hưởng trợ cấp ốm đau của người lao động làm việc trong điều kiện bình thường bằng 75% tiền lương..."},
    {"id": 3, "query": "Mức trợ cấp một lần khi nghỉ hưu được quy định như thế nào đối với người có số năm đóng bảo hiểm xã hội cao hơn mức tối đa hưởng lương hưu?", "gold": "Khi nghỉ hưu, lao động nam có thời gian đóng bảo hiểm xã hội cao hơn 35 năm..."},
    {"id": 4, "query": "Công dân Việt Nam cần đáp ứng điều kiện gì để được hưởng trợ cấp hưu trí xã hội?", "gold": "Công dân Việt Nam được hưởng trợ cấp hưu trí xã hội khi từ đủ 75 tuổi trở lên..."},
    {"id": 5, "query": "Mức trợ cấp mai táng đối với thân nhân của người lao động tham gia bảo hiểm xã hội bắt buộc bị chết là bao nhiêu?", "gold": "Mức trợ cấp mai táng bằng 10 lần mức tham chiếu tại tháng mà người lao động chết..."},
    {"id": 6, "query": "Nam và nữ phải đáp ứng điều kiện về độ tuổi như thế nào để được kết hôn hợp pháp?", "gold": "Để được kết hôn hợp pháp, nam phải từ đủ 20 tuổi trở lên và nữ phải từ đủ 18 tuổi trở lên."},
    {"id": 7, "query": "Tài sản chung của vợ chồng bao gồm những loại tài sản nào?", "gold": "Tài sản chung của vợ chồng gồm tài sản do vợ, chồng tạo ra, thu nhập do lao động, hoạt động sản xuất, kinh doanh..."},
    {"id": 8, "query": "Vợ chồng có quyền nhờ người mang thai hộ vì mục đích nhân đạo khi đáp ứng đủ các điều kiện nào?", "gold": "Vợ chồng có quyền nhờ người mang thai hộ khi có xác nhận của tổ chức y tế có thẩm quyền về việc người vợ không thể mang thai..."},
    {"id": 9, "query": "Quyền yêu cầu giải quyết ly hôn của người chồng bị hạn chế trong hoàn cảnh nào?", "gold": "Người chồng không có quyền yêu cầu ly hôn trong trường hợp vợ đang có thai, sinh con hoặc đang nuôi con dưới 12 tháng tuổi."},
    {"id": 10, "query": "Khi ly hôn, con dưới 36 tháng tuổi sẽ được giao cho ai trực tiếp nuôi dưỡng?", "gold": "Con dưới 36 tháng tuổi được giao cho người mẹ trực tiếp nuôi..."},
    {"id": 11, "query": "Thời gian thử việc tối đa đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên là bao nhiêu ngày?", "gold": "Thời gian thử việc đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên là không quá 60 ngày."},
    {"id": 12, "query": "Người lao động có quyền đơn phương chấm dứt hợp đồng lao động mà không cần báo trước trong những trường hợp nào?", "gold": "Người lao động được đơn phương chấm dứt hợp đồng lao động không cần báo trước khi không được bố trí đúng công việc..."},
    {"id": 13, "query": "Tiền lương làm căn cứ tính trợ cấp thôi việc và trợ cấp mất việc làm được quy định như thế nào?", "gold": "Tiền lương để tính trợ cấp thôi việc và trợ cấp mất việc làm là tiền lương bình quân của 06 tháng liền kề..."},
    {"id": 14, "query": "Người sử dụng lao động được quyền tạm thời chuyển người lao động làm công việc khác so với hợp đồng lao động tối đa bao nhiêu ngày trong một năm?", "gold": "Khi gặp khó khăn đột xuất hoặc do nhu cầu sản xuất, kinh doanh, người sử dụng lao động được quyền tạm thời chuyển người lao động làm công việc khác..."},
    {"id": 15, "query": "Thời hạn báo trước của người sử dụng lao động khi đơn phương chấm dứt hợp đồng lao động không xác định thời hạn là bao nhiêu ngày?", "gold": "Khi đơn phương chấm dứt hợp đồng lao động không xác định thời hạn trong các trường hợp luật định, người sử dụng lao động phải báo trước..."},
]

def mock_llm(prompt: str) -> str:
    lines = prompt.split("\n")
    context_lines = []
    in_context = False
    for line in lines:
        if line.startswith("Context:"):
            in_context = True
            continue
        if line.startswith("Question:"):
            in_context = False
        if in_context and line.strip():
            context_lines.append(line.strip())

    context_text = " ".join(context_lines)
    if not context_text or context_text == "No relevant context found.":
        return "Khong tim thay thong tin."
    clean = re.sub(r'\[Chunk \d+\]\s*', '', context_text)
    return clean[:500] + "..." if len(clean) > 500 else clean

def run_benchmark():
    try:
        from src.embeddings import LocalEmbedder
        embedder = LocalEmbedder()
    except:
        from src.embeddings import MockEmbedder
        embedder = MockEmbedder()

    chunker = LawChunker(chunk_size=CHUNK_SIZE)
    store = EmbeddingStore(collection_name="benchmark_law", embedding_fn=embedder)
    
    print("Loading documents...")
    docs = []
    for fname, base_meta in FILE_METADATA.items():
        fpath = DATA_DIR / fname
        if fpath.exists():
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            chunks = chunker.chunk(text)
            for idx, chunk_text in enumerate(chunks):
                doc_id = f"{fname}__chunk{idx}"
                meta = {**base_meta, "source": fname}
                docs.append(Document(id=doc_id, content=chunk_text, metadata=meta))
    store.add_documents(docs)
    print(f"Indexed {store.get_collection_size()} chunks using LawChunker.\n")
    
    agent = KnowledgeBaseAgent(store=store, llm_fn=mock_llm)
    
    report_lines = ["# Benchmark Results (LawChunker)\n"]
    
    for b in BENCHMARKS:
        print(f"Running Query {b['id']}...")
        results = store.search(b["query"], top_k=2)
        answer = agent.answer(b["query"], top_k=2)
        
        report_lines.append(f"## Query {b['id']}: {b['query']}")
        report_lines.append(f"**Gold Answer**: {b['gold']}")
        report_lines.append(f"**Retrieved Chunks**:")
        for r in results:
            report_lines.append(f"- Score: {r['score']:.4f} | Source: {r['metadata'].get('source')}")
            snippet = r['content'][:200].replace('\n', ' ')
            report_lines.append(f"  > {snippet}...")
        report_lines.append(f"**LLM Mock Answer**: {answer}\n")
    
    with open("benchmark_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print("\nBenchmark completed. Results saved to benchmark_report.md")

if __name__ == "__main__":
    run_benchmark()
