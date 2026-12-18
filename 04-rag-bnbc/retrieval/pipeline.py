"""
The whole online path, start to finish:

question -> process -> embed -> search -> filter -> build context -> LLM -> answer + sources
"""
from ingestion.embedder import Embedder
from ingestion.vector_store import VectorStore
from retrieval.config import RetrievalSettings
from retrieval.context_builder import build_context
from retrieval.query_processor import process_query
from retrieval.retriever import Retriever
from retrieval.schemas import RAGAnswer, RetrievedChunk

NOT_FOUND = "I could not find this in the provided BNBC passages."


class RAGPipeline:
    def __init__(self, settings: RetrievalSettings, use_llm: bool = True):
        self.settings = settings

        # Load once, reuse for every question (model loading is the slow part).
        print(f"Loading embedding model: {settings.embedding_model} ...")
        embedder = Embedder(settings.embedding_model, settings.device)
        store = VectorStore(settings.chroma_path, settings.collection_name)

        if store.count() == 0:
            raise SystemExit("The collection is empty. Run `python main.py` first.")
        print(f"Connected to '{settings.collection_name}' ({store.count()} chunks).")

        self.retriever = Retriever(embedder, store)

        self.generator = None
        if use_llm:
            from retrieval.generator import Generator  # only import when needed
            self.generator = Generator(settings.openrouter_api_key, settings.llm_models)

    def search(self, question: str) -> tuple[str, list[RetrievedChunk]]:
        query = process_query(question, self.settings.max_query_chars)
        chunks = self.retriever.retrieve(
            query,
            top_k=self.settings.top_k,
            min_score=self.settings.min_score,
        )
        return query, chunks

    def answer(self, question: str) -> RAGAnswer:
        query, chunks = self.search(question)

        # Nothing relevant enough? Don't call the LLM at all - it would just guess.
        if not chunks:
            return RAGAnswer(question=query, answer=NOT_FOUND, sources=[])

        context, used = build_context(chunks, self.settings.max_context_tokens)

        if self.generator is None:
            return RAGAnswer(question=query, answer="(LLM skipped: --retrieve-only)", sources=used)

        text = self.generator.generate(query, context)
        return RAGAnswer(question=query, answer=text, sources=used)
