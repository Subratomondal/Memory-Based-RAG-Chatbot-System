"""
Knowledge Base Schemas
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class SearchRequest(BaseModel):
    """Knowledge base search request"""
    query: str = Field(..., description="Search query", min_length=1)
    limit: Optional[int] = Field(10, description="Maximum results", ge=1, le=50)
    document_name: Optional[str] = Field(None, description="Filter by document name")
    block_type: Optional[str] = Field(None, description="Filter by block type")


class SearchResult(BaseModel):
    """Search result"""
    id: str
    document_name: str
    content: str
    similarity_score: float
    page_number: Optional[int] = None
    block_type: str


class SearchResponse(BaseModel):
    """Search response"""
    results: List[SearchResult]
    total: int
    query_time_ms: float


class DocumentInfo(BaseModel):
    """Document information"""
    document_name: str
    total_chunks: int
    created_at: str
    block_types: List[str]


class DocumentsListResponse(BaseModel):
    """Documents list response"""
    documents: List[DocumentInfo]
    total: int


class KnowledgeStats(BaseModel):
    """Knowledge base statistics"""
    total_documents: int
    total_chunks: int
    vector_dimension: int
    block_type_distribution: Dict[str, int]


class UploadResponse(BaseModel):
    """Document upload response"""
    success: bool
    message: str
    document_name: str
    chunks_created: int
    file_size_bytes: int
    processing_time_ms: float


class UploadError(BaseModel):
    """Upload error response"""
    success: bool = False
    error: str
    detail: Optional[str] = None
