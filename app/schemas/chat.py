"""
Chat Schemas
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from uuid import UUID


class ChatRequest(BaseModel):
    """Chat request"""
    message: str = Field(..., description="User message", min_length=1, max_length=10000)
    conversation_id: Optional[str] = Field(None, description="Conversation ID (creates new if not provided)")
    context_limit: Optional[int] = Field(5, description="Number of context documents to retrieve", ge=1, le=10)
    temperature: Optional[float] = Field(0.7, description="LLM temperature", ge=0.0, le=1.0)


class SourceDocument(BaseModel):
    """Source document in response"""
    document_name: str
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    relevance_score: float
    content_snippet: str


class MemoryStatus(BaseModel):
    """Memory status"""
    current_pairs: int
    max_pairs: int
    summarized: bool


class ChatResponse(BaseModel):
    """Chat response"""
    conversation_id: str
    response: str
    sources: List[SourceDocument]
    memory_status: MemoryStatus
    timestamp: str


class Message(BaseModel):
    """Chat message"""
    role: str = Field(..., description="Message role (user/assistant)")
    content: str = Field(..., description="Message content")
    timestamp: str = Field(..., description="Message timestamp")
