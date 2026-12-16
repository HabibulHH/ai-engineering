from pathlib import Path

from ingestion.parser import parse_pdf
from ingestion.normalizer import sha256_file
from ingestion.chunker import build_chunk_records
from ingestion.embedder import Embedder
from ingestion.vector_store import VectorStore


def run_ingestion(settings):
    pdf_path = Path(settings.pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at {pdf_path}. Put BNBC_2020.pdf in data/ "
            "or update PDF_PATH in .env."
        )

    print(f"[1/4] Parsing: {pdf_path}")
    document = parse_pdf(pdf_path, do_ocr=settings.do_ocr)

    print("[2/4] Calculating source hash, then chunking and preserving provenance...")
    file_hash = sha256_file(pdf_path)
    versioned_document_id = f"{settings.document_id}-{file_hash[:12]}"

    records = build_chunk_records(
        document=document,
        pdf_path=pdf_path,
        document_id=versioned_document_id,
        document_version=settings.document_version,
        embedding_model_name=settings.embedding_model,
        max_tokens=settings.max_chunk_tokens,
    )
    if not records:
        raise RuntimeError("No usable chunks were produced.")

    print(f"Created {len(records)} usable chunks.")

    print(f"[3/4] Loading embedding model: {settings.embedding_model}...")
    embedder = Embedder(settings.embedding_model, settings.device)
    print("Embedding model ready; generating embeddings...")
    texts = [record.text for record in records]
    embeddings = embedder.embed_documents(
        texts,
        batch_size=settings.embedding_batch_size,
    )
    print(f"Generated embeddings for {embeddings.shape[0]} chunks.")

    if embeddings.shape[0] != len(records):
        raise RuntimeError("Embedding count does not match chunk count.")
    if embeddings.shape[1] != 384:
        raise RuntimeError(
            f"Expected 384 dimensions for BGE-small, got {embeddings.shape[1]}."
        )

    print(f"[4/4] Connecting to persistent ChromaDB at {settings.chroma_path}...")
    store = VectorStore(settings.chroma_path, settings.collection_name)
    stored = store.upsert_records(
        records,
        embeddings,
        batch_size=settings.upsert_batch_size,
    )

    print("\nIngestion completed.")
    print(f"Source SHA-256: {file_hash}")
    print(f"Document identity: {versioned_document_id}")
    print(f"Chunks upserted: {stored}")
    print(f"Collection record count: {store.count()}")
    print(f"Chroma path: {settings.chroma_path}")

    return store, embedder, records
