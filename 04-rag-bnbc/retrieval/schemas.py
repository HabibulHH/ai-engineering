from typing import Optional

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """One search hit, with everything we need to cite it."""

    id: str
    text: str
    score: float = Field(description="Cosine similarity, higher = closer")
    distance: float = Field(description="Cosine distance from Chroma, lower = closer")
    source: Optional[str] = None
    page_numbers: Optional[str] = None
    section: Optional[str] = None
    content_hash: Optional[str] = None


class RAGAnswer(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedChunk]
