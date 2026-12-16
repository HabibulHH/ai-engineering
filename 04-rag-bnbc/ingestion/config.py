from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _as_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class Settings:
    pdf_path: Path = Path(os.getenv("PDF_PATH", "data/BNBC_2020.pdf"))
    document_id: str = os.getenv("DOCUMENT_ID", "bnbc-2020")
    document_version: str = os.getenv("DOCUMENT_VERSION", "2020")
    collection_name: str = os.getenv("COLLECTION_NAME", "bnbc_2020")
    chroma_path: Path = Path(os.getenv("CHROMA_PATH", "storage/chroma_db"))

    do_ocr: bool = _as_bool("DO_OCR", True)
    table_mode: str = os.getenv("TABLE_MODE", "accurate").lower()

    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
    )
    max_chunk_tokens: int = int(os.getenv("MAX_CHUNK_TOKENS", "450"))
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))
    upsert_batch_size: int = int(os.getenv("UPSERT_BATCH_SIZE", "100"))
    device: str = os.getenv("DEVICE", "cpu")
    top_k: int = int(os.getenv("TOP_K", "5"))


settings = Settings()
