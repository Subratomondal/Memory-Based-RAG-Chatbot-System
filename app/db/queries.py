"""
Database queries
"""

from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from uuid import UUID, uuid4
import json
from psycopg2.extras import Json
from app.config import settings
from app.db.connection import get_db_cursor
from app.db.models import Conversation, DocumentChunk
from app.utils.logger import log_info, log_error


# =====================================================
# Conversation Queries
# =====================================================

def create_conversation(employee_id: str, tenant_id: str = settings.TENANT_ID) -> UUID:
    """Create new conversation"""
    conversation_id = uuid4()
    created_at = datetime.now()
    expires_at = created_at + timedelta(days=settings.CONVERSATION_EXPIRY_DAYS)
    
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO chat_short_term_memory 
            (conversation_id, employeeID, tenantId, messages, summary, created_at, last_updated, expires_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING conversation_id
            """,
            (str(conversation_id), employee_id, tenant_id, Json([]), None, created_at, created_at, expires_at)
        )
        result = cursor.fetchone()
        log_info(f"Created conversation {conversation_id} for employee {employee_id}")
        return UUID(result['conversation_id'])


def get_conversation(conversation_id: UUID, employee_id: str) -> Optional[Conversation]:
    """Get conversation by ID"""
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            SELECT * FROM chat_short_term_memory
            WHERE conversation_id = %s AND employeeID = %s
            """,
            (str(conversation_id), employee_id)
        )
        row = cursor.fetchone()
        
        if not row:
            return None
        
        return Conversation(
            conversation_id=UUID(row['conversation_id']),
            employeeID=row['employeeid'],
            tenantId=row['tenantid'],
            messages=row['messages'],
            summary=row['summary'],
            created_at=row['created_at'],
            last_updated=row['last_updated'],
            expires_at=row['expires_at']
        )


def get_all_conversations(employee_id: str, tenant_id: str = settings.TENANT_ID) -> List[Dict[str, Any]]:
    """Get all conversations for an employee"""
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            SELECT 
                conversation_id,
                created_at,
                last_updated,
                expires_at,
                messages,
                summary
            FROM chat_short_term_memory
            WHERE employeeID = %s AND tenantId = %s
            ORDER BY last_updated DESC
            """,
            (employee_id, tenant_id)
        )
        rows = cursor.fetchall()
        
        conversations = []
        for row in rows:
            messages = row['messages']
            message_count = len(messages)
            preview = messages[0]['content'][:100] + "..." if messages else "No messages"
            
            conversations.append({
                "conversation_id": row['conversation_id'],
                "created_at": row['created_at'].isoformat(),
                "last_updated": row['last_updated'].isoformat(),
                "expires_at": row['expires_at'].isoformat(),
                "message_count": message_count,
                "preview": preview
            })
        
        return conversations


def update_conversation_messages(
    conversation_id: UUID,
    messages: List[Dict[str, Any]],
    summary: Optional[str] = None
) -> None:
    """Update conversation messages and summary"""
    last_updated = datetime.now()
    expires_at = last_updated + timedelta(days=settings.CONVERSATION_EXPIRY_DAYS)
    
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            UPDATE chat_short_term_memory
            SET messages = %s, summary = %s, last_updated = %s, expires_at = %s
            WHERE conversation_id = %s
            """,
            (Json(messages), summary, last_updated, expires_at, str(conversation_id))
        )
        log_info(f"Updated conversation {conversation_id}")


def delete_conversation(conversation_id: UUID, employee_id: str) -> bool:
    """Delete a conversation"""
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            DELETE FROM chat_short_term_memory
            WHERE conversation_id = %s AND employeeID = %s
            """,
            (str(conversation_id), employee_id)
        )
        deleted = cursor.rowcount > 0
        if deleted:
            log_info(f"Deleted conversation {conversation_id}")
        return deleted


def delete_expired_conversations() -> int:
    """Delete expired conversations"""
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            DELETE FROM chat_short_term_memory
            WHERE expires_at < NOW()
            """
        )
        deleted_count = cursor.rowcount
        log_info(f"Deleted {deleted_count} expired conversations")
        return deleted_count


# =====================================================
# Vector Search Queries
# =====================================================

def vector_search(
    query_embedding: List[float],
    tenant_id: str = settings.TENANT_ID,
    limit: int = 5,
    similarity_threshold: float = 0.1
) -> List[DocumentChunk]:
    """Perform vector similarity search with corrected similarity calculation"""
    from app.utils.logger import log_info, log_error
    
    # Validate input
    if not query_embedding or len(query_embedding) != settings.VECTOR_DIM:
        log_error(f"❌ Invalid query embedding: expected {settings.VECTOR_DIM} dimensions, got {len(query_embedding) if query_embedding else 0}")
        return []
    
    with get_db_cursor() as cursor:
        try:
            # Use proper cosine similarity calculation
            # For normalized vectors: similarity = 1 - cosine_distance
            cursor.execute(
                """
                SELECT 
                    id,
                    tenantid,
                    document_name,
                    section_title,
                    block_type,
                    content,
                    page_number,
                    metadata,
                    1 - (embedding <=> %s::vector) as similarity_score
                FROM capabilities_embeddings
                WHERE tenantid = %s 
                  AND (1 - (embedding <=> %s::vector)) >= %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_embedding, tenant_id, query_embedding, similarity_threshold, query_embedding, limit)
            )
            rows = cursor.fetchall()
            
            log_info(f"🔍 Vector DB query executed: {len(rows)} rows returned for tenant {tenant_id}")
            
            if not rows:
                # Debug: Check if any embeddings exist for this tenant
                cursor.execute(
                    "SELECT COUNT(*) as total FROM capabilities_embeddings WHERE tenantid = %s",
                    (tenant_id,)
                )
                total_count = cursor.fetchone()['total']
                log_error(f"⚠️ No results above threshold {similarity_threshold}. Total embeddings for tenant: {total_count}")
                
                if total_count == 0:
                    log_error(f"❌ No embeddings found for tenant {tenant_id}. Check ingestion process.")
            
        except Exception as e:
            log_error(f"❌ Vector search DB error: {str(e)}")
            log_error(f"🔍 Query params - Tenant: {tenant_id}, Limit: {limit}, Threshold: {similarity_threshold}")
            return []
        
        chunks = []
        for row in rows:
            try:
                chunks.append(DocumentChunk(
                    id=UUID(row['id']),
                    tenantId=row['tenantid'],
                    document_name=row['document_name'],
                    section_title=row['section_title'],
                    block_type=row['block_type'],
                    content=row['content'],
                    page_number=row['page_number'],
                    metadata=row['metadata'] or {},
                    similarity_score=float(row['similarity_score'])
                ))
            except Exception as e:
                log_error(f"⚠️ Failed to parse row {row.get('id', 'unknown')}: {str(e)}")
                continue
        
        log_info(f"✅ Successfully parsed {len(chunks)} document chunks")
        return chunks


def get_all_document_chunks(tenant_id: str = settings.TENANT_ID) -> List[DocumentChunk]:
    """Get all document chunks from knowledge base (for BM25 indexing)"""
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            SELECT 
                id,
                tenantid,
                document_name,
                section_title,
                block_type,
                content,
                page_number,
                metadata
            FROM capabilities_embeddings
            WHERE tenantid = %s
            ORDER BY document_name, page_number
            """,
            (tenant_id,)
        )
        rows = cursor.fetchall()
        
        chunks = []
        for row in rows:
            chunks.append(DocumentChunk(
                id=UUID(row['id']),
                tenantId=row['tenantid'],
                document_name=row['document_name'],
                section_title=row['section_title'],
                block_type=row['block_type'],
                content=row['content'],
                page_number=row['page_number'],
                metadata=row['metadata'],
                similarity_score=0.0  # Will be set by search
            ))
        
        return chunks


def get_all_documents(tenant_id: str = settings.TENANT_ID) -> List[Dict[str, Any]]:
    """Get all documents in knowledge base"""
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            SELECT 
                document_name,
                COUNT(*) as total_chunks,
                MIN(created_at) as created_at,
                array_agg(DISTINCT block_type) as block_types
            FROM capabilities_embeddings
            WHERE tenantId = %s
            GROUP BY document_name
            ORDER BY document_name
            """,
            (tenant_id,)
        )
        rows = cursor.fetchall()
        
        documents = []
        for row in rows:
            documents.append({
                "document_name": row['document_name'],
                "total_chunks": row['total_chunks'],
                "created_at": row['created_at'].isoformat(),
                "block_types": row['block_types']
            })
        
        return documents


def get_knowledge_stats(tenant_id: str = settings.TENANT_ID) -> Dict[str, Any]:
    """Get knowledge base statistics"""
    with get_db_cursor() as cursor:
        # Total stats
        cursor.execute(
            """
            SELECT 
                COUNT(DISTINCT document_name) as total_documents,
                COUNT(*) as total_chunks
            FROM capabilities_embeddings
            WHERE tenantId = %s
            """,
            (tenant_id,)
        )
        stats = cursor.fetchone()
        
        # Block type distribution
        cursor.execute(
            """
            SELECT block_type, COUNT(*) as count
            FROM capabilities_embeddings
            WHERE tenantId = %s
            GROUP BY block_type
            ORDER BY count DESC
            """,
            (tenant_id,)
        )
        block_types = {row['block_type']: row['count'] for row in cursor.fetchall()}
        
        return {
            "total_documents": stats['total_documents'],
            "total_chunks": stats['total_chunks'],
            "vector_dimension": settings.VECTOR_DIM,
            "block_type_distribution": block_types
        }
