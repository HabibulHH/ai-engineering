from hashlib import sha256

from docling.chunking import HybridChunker

from ingestion.normalizer import normalize_text, compact_metadata_text
from ingestion.schemas import ChunkRecord


def _get_page_numbers(chunk) -> list[int]:
    """Read page numbers from Docling chunk provenance without guessing."""
    pages = set()
    meta = getattr(chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", []) or []

    for item in doc_items:
        provenance = getattr(item, "prov", []) or []
        for prov in provenance:
            page_no = getattr(prov, "page_no", None)
            if page_no is not None:
                try:
                    pages.add(int(page_no))
                except (TypeError, ValueError):
                    pass

    return sorted(pages)


def _get_element_type(chunk) -> str:
    meta = getattr(chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", []) or []
    labels = []

    for item in doc_items:
        label = getattr(item, "label", None)
        if label is not None:
            labels.append(getattr(label, "value", str(label)))

    # Keep a simple type label; mixed chunks are explicitly marked.
    unique = sorted(set(labels))
    if not unique:
        return "text"
    return unique[0].lower() if len(unique) == 1 else "mixed"


def _get_headings(chunk) -> str | None:
    meta = getattr(chunk, "meta", None)
    headings = getattr(meta, "headings", None)
    return compact_metadata_text(headings)


def _get_section(headings: str | None) -> str | None:
    # Preserve the heading text rather than attempting to infer a clause number.
    return headings


def build_chunk_records(
    document,
    pdf_path,
    document_id: str,
    document_version: str,
    embedding_model_name: str,
    max_tokens: int = 450,
) -> list[ChunkRecord]:
    """
    Chunk a DoclingDocument using its hierarchy and the embedding tokenizer.
    Contextualized text is stored for retrieval; provenance is retained separately.
    """
    chunker = HybridChunker(
        tokenizer=embedding_model_name,
        max_tokens=max_tokens,
        merge_peers=True, 
        repeat_table_header=True,
    )

    records = []
    source = pdf_path.name

    for index, chunk in enumerate(chunker.chunk(document)):
        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1} candidate chunks; "
                f"{len(records)} usable chunks so far."
            )

        contextualized = normalize_text(chunker.contextualize(chunk))
        if not contextualized:
            continue

        pages = _get_page_numbers(chunk)
        headings = _get_headings(chunk)
        element_type = _get_element_type(chunk)
        content_hash = sha256(contextualized.encode("utf-8")).hexdigest()

        # Include source version, order, and content so IDs are deterministic
        # for an unchanged source and chunking configuration.
        identity = (
            f"{document_id}|{document_version}|{index}|{content_hash}"
        )
        chunk_id = sha256(identity.encode("utf-8")).hexdigest()

        records.append(
            ChunkRecord(
                id=chunk_id,
                document_id=document_id,
                document_version=document_version,
                source=source,
                chunk_index=index,
                text=contextualized,
                content_hash=content_hash,
                page_start=pages[0] if pages else None,
                page_end=pages[-1] if pages else None,
                page_numbers=",".join(map(str, pages)) if pages else None,
                headings=headings,
                section=_get_section(headings),
                element_type=element_type,
            )
        )

    return records
