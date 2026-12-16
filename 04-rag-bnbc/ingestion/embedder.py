from sentence_transformers import SentenceTransformer


QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: list[str], batch_size: int = 16):
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

    def embed_query(self, query: str):
        instructed_query = QUERY_INSTRUCTION + query
        return self.model.encode(
            [instructed_query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
