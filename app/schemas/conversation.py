"""
Conversation Schemas
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class ConversationPreview(BaseModel):
    """Conversation preview in list"""
    conversation_id: str
    created_at: str
    last_updated: str
    expires_at: str
    message_count: int
    preview: str


class ConversationsListResponse(BaseModel):
    """List of conversations response"""
    conversations: List[ConversationPreview]
    total: int
    active: int


class ConversationMessage(BaseModel):
    """Conversation message"""
    role: str
    content: str
    timestamp: str


class ConversationDetail(BaseModel):
    """Detailed conversation"""
    conversation_id: str
    employeeID: str
    tenantId: str
    messages: List[ConversationMessage]
    summary: Optional[str] = None
    created_at: str
    last_updated: str
    expires_at: str


class DeleteResponse(BaseModel):
    """Delete operation response"""
    success: bool
    message: str
    deleted_count: Optional[int] = None
