from ingestion.config import settings
from ingestion.embedder import Embedder
from ingestion.vector_store import VectorStore


SAMPLE_QUERIES = [
    "What does HIGH RISE BUILDING mean here?",
]


def main():
    store = VectorStore(settings.chroma_path, settings.collection_name)
    count = store.count()
    print(f"Collection: {settings.collection_name}")
    print(f"Stored records: {count}")

    if count == 0:
        raise SystemExit(
            "The collection is empty. Run `python main.py` first."
        )

    embedder = Embedder(settings.embedding_model, settings.device)

    for query in SAMPLE_QUERIES:
        print("\n" + "=" * 80)
        print(f"QUERY: {query}")

        vector = embedder.embed_query(query)
        results = store.query(vector, top_k=settings.top_k)

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for rank, (text, metadata, distance) in enumerate(
            zip(documents, metadatas, distances), start=1
        ):
            print(f"\n--- Result {rank} | cosine distance: {distance:.4f} ---")
            print(
                "Source:", metadata.get("source"),
                "| Pages:", metadata.get("page_numbers", "not available"),
                "| Section:", metadata.get("section", "not available"),
            )
            print(text[:1200])


if __name__ == "__main__":
    main()
