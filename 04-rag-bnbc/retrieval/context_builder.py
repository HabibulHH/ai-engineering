"""
Step 5: Turn retrieved chunks into the context block the LLM will read.

Each chunk gets a number [1], [2], ... plus its source and page, so the
model can cite, and we can show the user where the answer came from.
"""
from retrieval.schemas import RetrievedChunk


def estimate_tokens(text: str) -> int:
    # Rough rule of thumb for English: ~4 characters per token.
    # Good enough for a budget; not exact for any specific model.
    return max(1, len(text) // 4)


def format_chunk(number: int, chunk: RetrievedChunk) -> str:
    header = (
        f"[{number}] Source: {chunk.source or 'unknown'}"
        f" | Pages: {chunk.page_numbers or 'n/a'}"
        f" | Section: {chunk.section or 'n/a'}"
    )
    return f"{header}\n{chunk.text}"


def build_context(
    chunks: list[RetrievedChunk],
    max_tokens: int = 2000,
) -> tuple[str, list[RetrievedChunk]]:
    """
    Add chunks best-first until the token budget is full.
    Returns the context string AND the chunks actually used (for citations).
    """
    blocks: list[str] = []
    used: list[RetrievedChunk] = []
    total = 0

    for chunk in chunks:
        block = format_chunk(len(used) + 1, chunk)
        cost = estimate_tokens(block)
        if used and total + cost > max_tokens:
            break  # budget full; lower-ranked chunks are dropped
        blocks.append(block)
        used.append(chunk)
        total += cost

    return "\n\n---\n\n".join(blocks), used
