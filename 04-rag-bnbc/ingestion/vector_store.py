from pathlib import Path

import chromadb

from ingestion.schemas import ChunkRecord


class VectorStore:
    def __init__(self, path: str | Path, collection_name: str):
        self.client = chromadb.PersistentClient(path=str(path))
        # Cosine distance is explicit; don't rely on Chroma's default L2.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_records(
        self,
        records: list[ChunkRecord],
        embeddings,
        batch_size: int = 100,
    ) -> int:
        if len(records) != len(embeddings):
            raise ValueError(
                f"Record/embedding mismatch: {len(records)} != {len(embeddings)}"
            )

        print(
            f"Upserting {len(records)} records in batches of {batch_size}..."
        )
        inserted = 0
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            batch_embeddings = embeddings[start : start + batch_size]

            self.collection.upsert(
                ids=[record.id for record in batch_records],
                documents=[record.text for record in batch_records],
                metadatas=[record.chroma_metadata() for record in batch_records],
                embeddings=batch_embeddings.tolist(),
            )
            inserted += len(batch_records)
            print(f"Upserted {inserted}/{len(records)} records.")

        return inserted

    def count(self) -> int:
        return self.collection.count()

    def query(self, query_embedding, top_k: int = 5, where: dict | None = None):
        kwargs = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        return self.collection.query(**kwargs)
