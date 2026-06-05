from __future__ import annotations

import os
import pickle
from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    _active_collections: set[str] = set()

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
        clear_existing: bool = False,          # Mặc định là False để giữ dữ liệu
        persist_directory: str = "./chroma_db",  # Cho ChromaDB
        fallback_pickle_path: str = "vector_store.pkl",  # Cho in-memory
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._persist_directory = persist_directory
        self._fallback_pickle_path = fallback_pickle_path
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        # Thử dùng ChromaDB
        try:
            import chromadb
            client = chromadb.PersistentClient(path=persist_directory)
            if clear_existing or collection_name in EmbeddingStore._active_collections:
                try:
                    client.delete_collection(name=collection_name)
                except Exception:
                    pass
            self._collection = client.get_or_create_collection(name=collection_name)
            self._use_chroma = True
            EmbeddingStore._active_collections.add(collection_name)
            # Phục hồi _next_index từ metadata của collection (nếu có)
            self._restore_next_index_from_chroma()
        except Exception:
            self._use_chroma = False
            self._load_from_pickle()  # Load in-memory store từ file

    def _restore_next_index_from_chroma(self) -> None:
        """Lấy _next_index lớn nhất từ các ID hiện có trong ChromaDB."""
        if self._collection is None:
            return
        try:
            all_ids = self._collection.get()["ids"]
            if all_ids:
                # ID có dạng "doc_id_number", lấy phần số sau dấu _
                numbers = []
                for idx in all_ids:
                    if "_" in idx:
                        try:
                            num = int(idx.split("_")[-1])
                            numbers.append(num)
                        except ValueError:
                            pass
                self._next_index = max(numbers) + 1 if numbers else 0
        except Exception:
            self._next_index = 0

    def _load_from_pickle(self) -> None:
        """Load in-memory store từ file pickle."""
        if os.path.exists(self._fallback_pickle_path):
            try:
                with open(self._fallback_pickle_path, "rb") as f:
                    data = pickle.load(f)
                    self._store = data.get("store", [])
                    self._next_index = data.get("next_index", 0)
            except Exception:
                self._store = []
                self._next_index = 0
        else:
            self._store = []
            self._next_index = 0

    def _save_to_pickle(self) -> None:
        """Lưu in-memory store và next_index ra file pickle."""
        if not self._use_chroma:
            data = {
                "store": self._store,
                "next_index": self._next_index,
            }
            with open(self._fallback_pickle_path, "wb") as f:
                pickle.dump(data, f)

    def _make_record(self, doc: Document) -> dict[str, Any]:
        embedding = self._embedding_fn(doc.content)
        record = {
            "id": doc.id,
            "content": doc.content,
            "embedding": embedding,
            "metadata": dict(doc.metadata) if doc.metadata else {},
        }
        record["metadata"]["doc_id"] = doc.id
        return record

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        query_embedding = self._embedding_fn(query)
        scored = []
        for record in records:
            score = _dot(query_embedding, record["embedding"])
            scored.append({
                "id": record["id"],
                "content": record["content"],
                "metadata": record["metadata"],
                "score": score,
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def add_documents(self, docs: list[Document]) -> None:
        if self._use_chroma and self._collection is not None:
            ids = []
            documents = []
            embeddings = []
            metadatas = []
            for doc in docs:
                embedding = self._embedding_fn(doc.content)
                meta = dict(doc.metadata) if doc.metadata else {}
                meta["doc_id"] = doc.id
                ids.append(f"{doc.id}_{self._next_index}")
                self._next_index += 1
                documents.append(doc.content)
                embeddings.append(embedding)
                metadatas.append(meta)
            self._collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
        else:
            for doc in docs:
                record = self._make_record(doc)
                self._store.append(record)
            self._save_to_pickle()

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if self._use_chroma and self._collection is not None:
            query_embedding = self._embedding_fn(query)
            n_results = min(top_k, self._collection.count())
            if n_results == 0:
                return []
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
            )
            output = []
            for i, doc_content in enumerate(results["documents"][0]):
                output.append({
                    "id": results["ids"][0][i],
                    "content": doc_content,
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "score": 1 - results["distances"][0][i] if results.get("distances") else 0.0,
                })
            return output
        else:
            return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        if self._use_chroma and self._collection is not None:
            return self._collection.count()
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        if metadata_filter is None:
            return self.search(query, top_k=top_k)

        if self._use_chroma and self._collection is not None:
            query_embedding = self._embedding_fn(query)
            where = {k: {"$eq": v} for k, v in metadata_filter.items()} if len(metadata_filter) == 1 else {"$and": [{k: {"$eq": v}} for k, v in metadata_filter.items()]}
            count = self._collection.count()
            if count == 0:
                return []
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, count),
                where=where,
            )
            output = []
            for i, doc_content in enumerate(results["documents"][0]):
                output.append({
                    "id": results["ids"][0][i],
                    "content": doc_content,
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "score": 1 - results["distances"][0][i] if results.get("distances") else 0.0,
                })
            return output
        else:
            filtered = [
                record for record in self._store
                if all(record["metadata"].get(k) == v for k, v in metadata_filter.items())
            ]
            return self._search_records(query, filtered, top_k)

    def delete_document(self, doc_id: str) -> bool:
        if self._use_chroma and self._collection is not None:
            results = self._collection.get(where={"doc_id": {"$eq": doc_id}})
            ids_to_delete = results.get("ids", [])
            if not ids_to_delete:
                return False
            self._collection.delete(ids=ids_to_delete)
            return True
        else:
            before = len(self._store)
            self._store = [r for r in self._store if r["metadata"].get("doc_id") != doc_id]
            deleted = len(self._store) < before
            if deleted:
                self._save_to_pickle()
            return deleted