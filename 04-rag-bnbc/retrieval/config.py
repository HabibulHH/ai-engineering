"""
Retrieval settings.

We reuse the ingestion settings (Chroma path, collection, embedding model)
because retrieval MUST use the same embedding model and the same collection
that ingestion wrote to. Different model = different vector space = garbage results.
"""
from dataclasses import dataclass
import os

from dotenv import load_dotenv

from ingestion.config import settings as ingestion_settings

load_dotenv()


@dataclass(frozen=True)
class RetrievalSettings:
    # Shared with ingestion
    chroma_path: str = str(ingestion_settings.chroma_path)
    collection_name: str = ingestion_settings.collection_name
    embedding_model: str = ingestion_settings.embedding_model
    device: str = ingestion_settings.device

    # Retrieval knobs
    top_k: int = int(os.getenv("TOP_K", "5"))
    # Cosine similarity = 1 - cosine distance. Chunks below this are dropped.
    # 0.45 is a starting point for BGE-small, not a proven value. Tune it.
    min_score: float = float(os.getenv("MIN_SCORE", "0.45"))
    # Rough budget for the context we paste into the prompt.
    max_context_tokens: int = int(os.getenv("MAX_CONTEXT_TOKENS", "2000"))
    max_query_chars: int = int(os.getenv("MAX_QUERY_CHARS", "500"))

    # Generation: free model on OpenRouter (https://openrouter.ai/models?variant=free)
    openrouter_api_key: str | None = os.getenv("OPENROUTER_API_KEY")
    llm_model: str = os.getenv("LLM_MODEL", "google/gemma-4-31b-it:free")
    # Tried in order if the main model is busy (comma-separated).
    llm_fallback_models: str = os.getenv(
        "LLM_FALLBACK_MODELS",
        "nvidia/nemotron-3.5-lightning:free,z-ai/glm-5.3:free",
    )

    @property
    def llm_models(self) -> list[str]:
        fallbacks = [m.strip() for m in self.llm_fallback_models.split(",") if m.strip()]
        return [self.llm_model] + [m for m in fallbacks if m != self.llm_model]

retrieval_settings = RetrievalSettings()
