"""
Database models and data classes
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List, Dict, Any
from uuid import UUID


@dataclass
class Conversation:
    """Conversation model"""
    conversation_id: UUID
    employeeID: str
    tenantId: str
    messages: List[Dict[str, Any]]
    summary: Optional[str]
    created_at: datetime
    last_updated: datetime
    expires_at: datetime
    
    @property
    def message_count(self) -> int:
        """Get message count"""
        return len(self.messages)
    
    @property
    def conversation_pairs(self) -> int:
        """Get number of conversation pairs"""
        return self.message_count // 2


@dataclass
class DocumentChunk:
    """Document chunk from vector DB"""
    id: UUID
    tenantId: str
    document_name: str
    section_title: Optional[str]
    block_type: str
    content: str
    page_number: Optional[int]
    metadata: Dict[str, Any]
    similarity_score: Optional[float] = None
