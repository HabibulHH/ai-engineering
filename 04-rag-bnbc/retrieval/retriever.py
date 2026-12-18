"""
Steps 2-4: Embed the query, run similarity search, clean the results.

Reuses Embedder and VectorStore from the ingestion package, so the query is
embedded with the SAME model (and BGE query instruction) used for the chunks.
"""
from ingestion.embedder import Embedder
from ingestion.vector_store import VectorStore
from retrieval.schemas import RetrievedChunk


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        # Step 2: query -> 384-dim normalized vector
        query_vector = self.embedder.embed_query(query)

        # Step 3: nearest neighbours in Chroma (cosine distance, HNSW index)
        raw = self.store.query(query_vector, top_k=top_k)

        # Chroma returns lists-of-lists (one inner list per query). We sent one query.
        ids = raw.get("ids", [[]])[0]
        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        # Step 4: convert, filter weak matches, drop duplicates
        chunks: list[RetrievedChunk] = []
        seen_hashes: set[str] = set()

        for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
            meta = meta or {}
            score = 1.0 - float(distance)  # cosine similarity

            if score < min_score:
                continue

            content_hash = meta.get("content_hash")
            if content_hash and content_hash in seen_hashes:
                continue
            if content_hash:
                seen_hashes.add(content_hash)

            chunks.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=text,
                    score=round(score, 4),
                    distance=round(float(distance), 4),
                    source=meta.get("source"),
                    page_numbers=meta.get("page_numbers"),
                    section=meta.get("section"),
                    content_hash=content_hash,
                )
            )

        # Chroma already sorts by distance, but be explicit.
        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks
