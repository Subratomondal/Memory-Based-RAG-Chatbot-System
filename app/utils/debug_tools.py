"""
Debug Tools for RAG System Troubleshooting
"""

from typing import Dict, List, Any
from app.db.queries import get_db_cursor
from app.core.vector_search import embed_text, get_embedding_model
from app.config import settings
from app.utils.logger import log_info, log_error
import numpy as np


def check_embeddings_exist(tenant_id: str = settings.TENANT_ID) -> Dict[str, Any]:
    """Check if embeddings exist in database"""
    with get_db_cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) as total, COUNT(DISTINCT document_name) as docs FROM capabilities_embeddings WHERE tenantid = %s",
            (tenant_id,)
        )
        result = cursor.fetchone()
        
        cursor.execute(
            "SELECT document_name, COUNT(*) as chunks FROM capabilities_embeddings WHERE tenantid = %s GROUP BY document_name",
            (tenant_id,)
        )
        docs = cursor.fetchall()
        
        return {
            "total_embeddings": result['total'],
            "total_documents": result['docs'],
            "documents": [{"name": doc['document_name'], "chunks": doc['chunks']} for doc in docs]
        }


def test_embedding_consistency(test_text: str = "test query") -> Dict[str, Any]:
    """Test embedding generation consistency"""
    try:
        model = get_embedding_model()
        
        # Generate embedding twice
        embedding1 = embed_text(test_text)
        embedding2 = embed_text(test_text)
        
        # Check consistency
        similarity = np.dot(embedding1, embedding2)
        
        return {
            "embedding_dimension": len(embedding1),
            "expected_dimension": settings.VECTOR_DIM,
            "consistency_score": float(similarity),
            "is_normalized": abs(np.linalg.norm(embedding1) - 1.0) < 0.01,
            "model_name": settings.EMBEDDING_MODEL
        }
    except Exception as e:
        return {"error": str(e)}


def test_vector_search_direct(query: str, tenant_id: str = settings.TENANT_ID) -> Dict[str, Any]:
    """Test vector search directly"""
    try:
        query_embedding = embed_text(query)
        
        with get_db_cursor() as cursor:
            # Test without similarity threshold
            cursor.execute(
                """
                SELECT 
                    document_name,
                    content[:100] as content_preview,
                    1 - (embedding <=> %s::vector) as similarity_score
                FROM capabilities_embeddings
                WHERE tenantid = %s
                ORDER BY embedding <=> %s::vector
                LIMIT 5
                """,
                (query_embedding, tenant_id, query_embedding)
            )
            results = cursor.fetchall()
            
            return {
                "query": query,
                "results_count": len(results),
                "results": [
                    {
                        "document": r['document_name'],
                        "similarity": float(r['similarity_score']),
                        "preview": r['content_preview']
                    }
                    for r in results
                ]
            }
    except Exception as e:
        return {"error": str(e)}


def diagnose_retrieval_issues(query: str, tenant_id: str = settings.TENANT_ID) -> Dict[str, Any]:
    """Comprehensive diagnosis of retrieval issues"""
    diagnosis = {
        "query": query,
        "tenant_id": tenant_id,
        "checks": {}
    }
    
    # Check 1: Embeddings exist
    diagnosis["checks"]["embeddings_exist"] = check_embeddings_exist(tenant_id)
    
    # Check 2: Embedding model consistency
    diagnosis["checks"]["embedding_consistency"] = test_embedding_consistency()
    
    # Check 3: Direct vector search
    diagnosis["checks"]["direct_search"] = test_vector_search_direct(query, tenant_id)
    
    # Check 4: Database connection
    try:
        with get_db_cursor() as cursor:
            cursor.execute("SELECT 1")
            diagnosis["checks"]["database_connection"] = {"status": "ok"}
    except Exception as e:
        diagnosis["checks"]["database_connection"] = {"status": "error", "error": str(e)}
    
    return diagnosis