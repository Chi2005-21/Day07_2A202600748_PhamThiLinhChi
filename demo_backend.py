"""
Demo Backend -- Vietnamese Law Chatbot RAG
==========================================
Run: python demo_backend.py
     No API key needed. Uses LocalEmbedder (sentence-transformers).
     Fallback: MockEmbedder if model cannot be loaded.
"""

import json
import os
import re
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

# Fix stdout encoding for Windows consoles (cp1252 -> utf-8)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# -- Load src package ----------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

from src import (
    Document,
    EmbeddingStore,
    KnowledgeBaseAgent,
    LawChunker,
    RecursiveChunker,
    SentenceChunker,
    FixedSizeChunker,
    ChunkingStrategyComparator,
)

# Load advanced chunkers
from parent_childchunker import ParentChildChunker

class ParentChildAdapter:
    def chunk(self, text):
        pc = ParentChildChunker(parent_chunk_size=600, child_chunk_size=150)
        res = pc.chunk(text)
        out = []
        # Group children by parent
        for i, p in enumerate(res["parents"]):
            children = [c for c, m in zip(res["children"], res["mapping"]) if i in m["parent_indices"]]
            out.append(f"[PARENT]\n{p}\n\n[CHILDREN]\n" + "\n---\n".join(children))
        if not out and res["parents"]:
            out = res["parents"]
        return out


# -- Config --------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
CHUNK_SIZE = 600
DEMO_CHUNKER_NAME = "law_chunker"

# File -> metadata mapping
FILE_METADATA = {
    # BHXH (Bao hiem xa hoi)
    "luat_bhxh_I.txt":    {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat", "so_hieu": "41/2024/QH15", "chuong": "Chuong I",   "chu_de": "quy_dinh_chung",    "nam": "2024"},
    "luat_bhxh_II.txt":   {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat", "so_hieu": "41/2024/QH15", "chuong": "Chuong II",  "chu_de": "om_dau_thai_san",   "nam": "2024"},
    "luat_bhxh_III.txt":  {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat", "so_hieu": "41/2024/QH15", "chuong": "Chuong III", "chu_de": "huu_tri",           "nam": "2024"},
    "luat_bhxh_IV.txt":   {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat", "so_hieu": "41/2024/QH15", "chuong": "Chuong IV",  "chu_de": "tu_tuat_tro_cap",   "nam": "2024"},
    "luat_bhxh_V.txt":    {"linh_vuc": "bao_hiem_xa_hoi", "loai_van_ban": "luat", "so_hieu": "41/2024/QH15", "chuong": "Chuong V",   "chu_de": "to_chuc_thuc_hien", "nam": "2024"},
    # Hon nhan gia dinh
    "luat_hon_nhan_I.txt":    {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat", "so_hieu": "52/2014/QH13", "chuong": "Chuong I",    "chu_de": "quy_dinh_chung",     "nam": "2014"},
    "luat_hon_nhan_II.txt":   {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat", "so_hieu": "52/2014/QH13", "chuong": "Chuong II",   "chu_de": "ket_hon",            "nam": "2014"},
    "luat_hon_nhan_III.txt":  {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat", "so_hieu": "52/2014/QH13", "chuong": "Chuong III",  "chu_de": "tai_san_vo_chong",   "nam": "2014"},
    "luat_hon_nhan_IV.txt":   {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat", "so_hieu": "52/2014/QH13", "chuong": "Chuong IV",   "chu_de": "quan_he_cha_me_con", "nam": "2014"},
    "luat_hon_nhan_V.txt":    {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat", "so_hieu": "52/2014/QH13", "chuong": "Chuong V",    "chu_de": "cap_duong",          "nam": "2014"},
    "luat_hon_nhan_VI.txt":   {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat", "so_hieu": "52/2014/QH13", "chuong": "Chuong VI",   "chu_de": "mang_thai_ho",       "nam": "2014"},
    "luat_hon_nhan_VII.txt":  {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat", "so_hieu": "52/2014/QH13", "chuong": "Chuong VII",  "chu_de": "ly_hon",             "nam": "2014"},
    "luat_hon_nhan_VIII.txt": {"linh_vuc": "hon_nhan_gia_dinh", "loai_van_ban": "luat", "so_hieu": "52/2014/QH13", "chuong": "Chuong VIII", "chu_de": "quan_he_nuoc_ngoai", "nam": "2014"},
    # Lao dong
    "luat_lao_dong_I.txt":   {"linh_vuc": "lao_dong", "loai_van_ban": "luat", "so_hieu": "45/2019/QH14", "chuong": "Chuong I",   "chu_de": "quy_dinh_chung",    "nam": "2019"},
    "luat_lao_dong_II.txt":  {"linh_vuc": "lao_dong", "loai_van_ban": "luat", "so_hieu": "45/2019/QH14", "chuong": "Chuong II",  "chu_de": "viec_lam",          "nam": "2019"},
    "luat_lao_dong_III.txt": {"linh_vuc": "lao_dong", "loai_van_ban": "luat", "so_hieu": "45/2019/QH14", "chuong": "Chuong III", "chu_de": "hop_dong_lao_dong", "nam": "2019"},
    "luat_lao_dong_IV.txt":  {"linh_vuc": "lao_dong", "loai_van_ban": "luat", "so_hieu": "45/2019/QH14", "chuong": "Chuong IV",  "chu_de": "hoc_nghe_tap_nghe", "nam": "2019"},
    "luat_lao_dong_V.txt":   {"linh_vuc": "lao_dong", "loai_van_ban": "luat", "so_hieu": "45/2019/QH14", "chuong": "Chuong V",   "chu_de": "tien_luong",        "nam": "2019"},
}

# -- Embedder ------------------------------------------------------------------
print("[INFO] Loading embedding model...")
try:
    from src.embeddings import LocalEmbedder
    embedder = LocalEmbedder()
    print(f"[INFO] Using embedder: {embedder._backend_name}")
except Exception as e:
    print(f"[WARN] LocalEmbedder failed ({e}). Falling back to MockEmbedder.")
    from src.embeddings import MockEmbedder
    embedder = MockEmbedder()

# -- Chunkers ------------------------------------------------------------------
CHUNKERS = {
    "law_chunker":  LawChunker(chunk_size=CHUNK_SIZE),
    "recursive":    RecursiveChunker(chunk_size=CHUNK_SIZE),
    "by_sentences": SentenceChunker(max_sentences_per_chunk=4),
    "fixed_size":   FixedSizeChunker(chunk_size=CHUNK_SIZE, overlap=80),
    "parent_child": ParentChildAdapter(),
}

# -- Load & index documents ----------------------------------------------------
stores: dict[str, EmbeddingStore] = {}


def load_documents(chunker_name: str) -> EmbeddingStore:
    print(f"\n[BUILD] Building store with chunker='{chunker_name}'...")
    chunker = CHUNKERS[chunker_name]
    store = EmbeddingStore(collection_name=f"law_{chunker_name}", embedding_fn=embedder, clear_existing=False)
    
    if store.get_collection_size() > 0:
        print(f"[BUILD] Found {store.get_collection_size()} chunks already in DB. Skipping re-indexing.")
        return store
        
    docs: list[Document] = []
    for fname, base_meta in FILE_METADATA.items():
        fpath = DATA_DIR / fname
        if not fpath.exists():
            print(f"  [SKIP] {fname} not found")
            continue
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        chunks = chunker.chunk(text)
        for idx, chunk_text in enumerate(chunks):
            doc_id = f"{fname.replace('.txt', '')}__chunk{idx:03d}"
            meta = {**base_meta, "source": fpath.name, "chunk_index": idx, "doc_id": doc_id}
            docs.append(Document(id=doc_id, content=chunk_text, metadata=meta))
        print(f"  [OK] {fname} -> {len(chunks)} chunks")
    store.add_documents(docs)
    print(f"[BUILD] Done! Total {store.get_collection_size()} chunks in store '{chunker_name}'.")
    return store


# Build default store on startup; others are lazy-loaded
stores[DEMO_CHUNKER_NAME] = load_documents(DEMO_CHUNKER_NAME)


def get_store(chunker_name: str) -> EmbeddingStore:
    if chunker_name not in stores:
        stores[chunker_name] = load_documents(chunker_name)
    return stores[chunker_name]


# -- Mock LLM (no API key needed) ----------------------------------------------
def mock_llm(prompt: str) -> str:
    """
    Extracts retrieved context from the prompt and returns it as the answer.
    No LLM API required — purely context-based response.
    """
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
        return "Khong tim thay thong tin lien quan trong co so du lieu phap luat."

    clean = re.sub(r'\[Chunk \d+\]\s*', '', context_text)
    suffix = "..." if len(clean) > 1200 else ""
    return f"Theo quy dinh phap luat:\n\n{clean[:1200]}{suffix}"


# -- HTTP Server ---------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # suppress access log

    def send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path == "/":
            ui_path = Path(__file__).parent / "demo_ui.html"
            content = ui_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif self.path == "/status":
            info = {name: stores[name].get_collection_size() for name in stores}
            self.send_json({"status": "ok", "embedder": embedder._backend_name, "stores": info})
        else:
            self.send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))

        # ── /ask ─────────────────────────────────────────────────────────────
        if self.path == "/ask":
            question = body.get("question", "").strip()
            chunker_name = body.get("chunker", DEMO_CHUNKER_NAME)
            top_k = int(body.get("top_k", 3))
            metadata_filter = body.get("filter") or None

            if not question:
                self.send_json({"error": "Missing question"}, 400)
                return

            store = get_store(chunker_name)
            agent = KnowledgeBaseAgent(store=store, llm_fn=mock_llm)

            if metadata_filter:
                results = store.search_with_filter(question, top_k=top_k, metadata_filter=metadata_filter)
            else:
                results = store.search(question, top_k=top_k)

            answer = agent.answer(question, top_k=top_k)

            self.send_json({
                "answer": answer,
                "chunks": [
                    {
                        "content": r["content"][:400] + ("..." if len(r["content"]) > 400 else ""),
                        "score": round(r["score"], 4),
                        "metadata": {k: v for k, v in r["metadata"].items()
                                     if k in ("source", "chuong", "chu_de", "linh_vuc", "chunk_index")},
                    }
                    for r in results
                ],
                "chunker_used": chunker_name,
                "total_chunks_in_store": store.get_collection_size(),
            })

        # ── /chunk_demo ───────────────────────────────────────────────────────
        elif self.path == "/chunk_demo":
            text = body.get("text", "").strip()
            chunker_name = body.get("chunker", "law_chunker")
            if not text:
                self.send_json({"error": "Missing text"}, 400)
                return
            chunker = CHUNKERS.get(chunker_name)
            if not chunker:
                self.send_json({"error": f"Unknown chunker: {chunker_name}"}, 400)
                return
            chunks = chunker.chunk(text)
            self.send_json({
                "chunker": chunker_name,
                "chunk_count": len(chunks),
                "chunks": [{"index": i, "length": len(c), "text": c} for i, c in enumerate(chunks)],
            })

        # ── /compare ──────────────────────────────────────────────────────────
        elif self.path == "/compare":
            text = body.get("text", "").strip()
            if not text:
                self.send_json({"error": "Missing text"}, 400)
                return
            comp = ChunkingStrategyComparator()
            result = comp.compare(text, chunk_size=CHUNK_SIZE)
            
            for name in ["parent_child"]:
                chunks = CHUNKERS[name].chunk(text)
                avg_len = sum(len(c) for c in chunks) / len(chunks) if chunks else 0
                result[name] = {
                    "count": len(chunks),
                    "avg_length": round(avg_len, 2),
                    "chunks": chunks[:3]
                }
            
            self.send_json(result)

        else:
            self.send_json({"error": "Not found"}, 404)


# -- Entry point ---------------------------------------------------------------
if __name__ == "__main__":
    HOST, PORT = "localhost", 8765
    print(f"\n{'=' * 55}")
    print(f"  Vietnamese Law Chatbot -- RAG Demo")
    print(f"{'=' * 55}")
    print(f"  Open browser: http://{HOST}:{PORT}")
    print(f"  Embedder    : {embedder._backend_name}")
    print(f"  Press Ctrl+C to stop")
    print(f"{'=' * 55}\n")
    server = HTTPServer((HOST, PORT), Handler)
    server.serve_forever()
