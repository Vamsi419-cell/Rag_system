from pydantic import BaseModel


class ChatRequest(BaseModel):
    query: str
    userId: int
    sessionId: int | None = None
    documentId: int | None = None