from typing import Optional

from pydantic import BaseModel, Field


class ChunkRecord(BaseModel):
    """A normalized, traceable chunk ready for embedding and storage."""

    id: str
    document_id: str
    document_version: str
    source: str
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    content_hash: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    page_numbers: Optional[str] = None
    headings: Optional[str] = None
    section: Optional[str] = None
    element_type: str = "text"

    def chroma_metadata(self) -> dict:
        """Chroma metadata must contain scalar values, not None or lists."""
        data = self.model_dump(exclude={"id", "text"}, exclude_none=True)
        return {
            key: value
            for key, value in data.items()
            if isinstance(value, (str, int, float, bool))
        }
