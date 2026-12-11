
from pydantic import BaseModel, Field


class SourceResponse(BaseModel):
    citationIndex: int | None = None
    fileName: str
    pageNumber: int
    chunkId: int
    text: str


class ChatResponse(BaseModel):
    answer: str
    sessionId: int | None = None
    sources: list[SourceResponse] = Field(default_factory=list)
