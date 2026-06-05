from src.chunking import FixedSizeChunker

class ParentChildChunker:
    """
    Create hierarchical chunks with parent-child relationships.

    Child chunks: smaller, detailed chunks used for retrieval (e.g., 300 chars).
    Parent chunks: larger chunks providing context (e.g., 1500 chars).

    Returns a dict with:
        - "parents": list of parent chunks
        - "children": list of child chunks
        - "mapping": list of dicts mapping each child to its parent index
    """

    def __init__(
        self,
        child_chunk_size: int = 300,
        parent_chunk_size: int = 1500,
        child_overlap: int = 50,
        parent_overlap: int = 100,
    ) -> None:
        self.child_chunk_size = child_chunk_size
        self.parent_chunk_size = parent_chunk_size
        self.child_overlap = child_overlap
        self.parent_overlap = parent_overlap

    def chunk(self, text: str) -> dict:
        """
        Create parent and child chunks with mapping.

        Returns:
            dict with keys: "parents", "children", "mapping"
        """
        if not text:
            return {"parents": [], "children": [], "mapping": []}

        # Create parent chunks first
        parent_chunker = FixedSizeChunker(
            chunk_size=self.parent_chunk_size, overlap=self.parent_overlap
        )
        parents = parent_chunker.chunk(text)

        # Create child chunks
        child_chunker = FixedSizeChunker(
            chunk_size=self.child_chunk_size, overlap=self.child_overlap
        )
        children = child_chunker.chunk(text)

        # Map each child to its parent(s)
        mapping = []
        for child_idx, child in enumerate(children):
            # Find which parent(s) contain this child
            parent_indices = []
            for parent_idx, parent in enumerate(parents):
                if child in parent:
                    parent_indices.append(parent_idx)

            if not parent_indices:
                # If child not found in any parent (rare edge case),
                # assign to closest parent by character position
                child_start = text.find(child)
                best_parent = 0
                best_distance = float("inf")
                for parent_idx, parent in enumerate(parents):
                    parent_start = text.find(parent)
                    distance = abs(child_start - parent_start)
                    if distance < best_distance:
                        best_distance = distance
                        best_parent = parent_idx
                parent_indices = [best_parent]

            mapping.append(
                {
                    "child_idx": child_idx,
                    "child": child[:50] + "..." if len(child) > 50 else child,
                    "parent_indices": parent_indices,
                }
            )

        return {
            "parents": parents,
            "children": children,
            "mapping": mapping,
        }