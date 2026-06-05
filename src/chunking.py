from __future__ import annotations

import math
import re


class FixedSizeChunker:
    """
    Split text into fixed-size chunks with optional overlap.

    Rules:
        - Each chunk is at most chunk_size characters long.
        - Consecutive chunks share overlap characters.
        - The last chunk contains whatever remains.
        - If text is shorter than chunk_size, return [text].
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size]
            chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker:
    """
    Split text into chunks of at most max_sentences_per_chunk sentences.

    Sentence detection: split on ". ", "! ", "? " or ".\n".
    Strip extra whitespace from each chunk.
    """

    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        # Split on sentence-ending punctuation followed by space or newline
        # Keep the punctuation attached to the sentence
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        # Filter out empty strings
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return []

        chunks: list[str] = []
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            group = sentences[i : i + self.max_sentences_per_chunk]
            chunk = " ".join(group).strip()
            if chunk:
                chunks.append(chunk)
        return chunks


class RecursiveChunker:
    """
    Recursively split text using separators in priority order.

    Default separator priority:
        ["\\n\\n", "\\n", ". ", " ", ""]
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, separators: list[str] | None = None, chunk_size: int = 500) -> None:
        self.separators = self.DEFAULT_SEPARATORS if separators is None else list(separators)
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        return self._split(text, self.separators)

    def _split(self, current_text: str, remaining_separators: list[str]) -> list[str]:
        # Base case: text fits within chunk_size — return as-is
        if len(current_text) <= self.chunk_size:
            return [current_text]

        # No more separators to try — force-split by character (FixedSize fallback)
        if not remaining_separators:
            chunks = []
            for start in range(0, len(current_text), self.chunk_size):
                chunks.append(current_text[start : start + self.chunk_size])
            return chunks

        sep = remaining_separators[0]
        rest = remaining_separators[1:]

        # Split by current separator
        if sep == "":
            # Split every character
            parts = list(current_text)
        else:
            parts = current_text.split(sep)

        result: list[str] = []
        current_buffer = ""

        for part in parts:
            # Reconstruct the piece with the separator (except for "" sep)
            piece = part if sep == "" else (part + sep if sep else part)
            piece = piece.rstrip(sep) if sep else piece  # avoid double sep at end

            candidate = (current_buffer + sep + part) if (current_buffer and sep) else (current_buffer + part)

            if len(candidate) <= self.chunk_size:
                current_buffer = candidate
            else:
                # Flush current buffer
                if current_buffer:
                    result.extend(self._split(current_buffer, rest))
                # Start fresh with this part
                current_buffer = part

        if current_buffer:
            result.extend(self._split(current_buffer, rest))

        return [r for r in result if r]


class LawChunker(RecursiveChunker):
    """
    Custom chunking strategy cho các văn bản Pháp luật Việt Nam.
    Khai thác cấu trúc của văn bản luật bằng cách ưu tiên cắt ở các
    từ khóa đặc trưng như 'Chương', 'Mục', 'Điều', 'Khoản', sau đó
    mới dùng đến các khoảng trắng thông thường.
    """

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



def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Returns 0.0 if either vector has zero magnitude.
    """
    dot = _dot(vec_a, vec_b)
    mag_a = math.sqrt(sum(x * x for x in vec_a))
    mag_b = math.sqrt(sum(x * x for x in vec_b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


class ChunkingStrategyComparator:
    """Run all built-in chunking strategies and compare their results."""

    def compare(self, text: str, chunk_size: int = 200) -> dict:
        strategies = {
            "fixed_size": FixedSizeChunker(chunk_size=chunk_size, overlap=0),
            "by_sentences": SentenceChunker(max_sentences_per_chunk=3),
            "recursive": RecursiveChunker(chunk_size=chunk_size),
            "law_chunker": LawChunker(chunk_size=chunk_size),
        }

        result = {}
        for name, chunker in strategies.items():
            chunks = chunker.chunk(text)
            count = len(chunks)
            avg_length = (sum(len(c) for c in chunks) / count) if count > 0 else 0.0
            result[name] = {
                "count": count,
                "avg_length": round(avg_length, 2),
                "chunks": chunks,
            }
        return result