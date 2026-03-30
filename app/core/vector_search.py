"""
Vector Search Engine with Enhanced Error Handling
"""

from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import settings
from app.db.models import DocumentChunk
from app.db.queries import vector_search
from app.utils.logger import log_info, log_error

# Global embedding model
_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    """Get or initialize embedding model with validation"""
    global _embedding_model
    
    if _embedding_model is None:
        try:
            log_info(f"🔄 Loading embedding model: {settings.EMBEDDING_MODEL}")
            _embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
            
            # Validate model dimensions
            test_embedding = _embedding_model.encode("test", normalize_embeddings=True)
            if len(test_embedding) != settings.VECTOR_DIM:
                raise ValueError(f"Model dimension {len(test_embedding)} != expected {settings.VECTOR_DIM}")
            
            log_info(f"✅ Embedding model loaded successfully (dim: {len(test_embedding)})")
        except Exception as e:
            log_error(f"❌ Failed to load embedding model: {str(e)}")
            raise
    
    return _embedding_model


def embed_text(text: str) -> List[float]:
    """
    Generate normalized embedding for text with validation
    
    Args:
        text: Input text
        
    Returns:
        Normalized embedding vector
    """
    if not text or not text.strip():
        log_error("❌ Empty text provided for embedding")
        raise ValueError("Text cannot be empty")
    
    try:
        model = get_embedding_model()
        # Ensure consistent normalization (same as ingestion)
        embedding = model.encode(text.strip(), normalize_embeddings=True)
        
        # Validate embedding
        if len(embedding) != settings.VECTOR_DIM:
            raise ValueError(f"Embedding dimension mismatch: {len(embedding)} != {settings.VECTOR_DIM}")
        
        # Ensure it's normalized
        norm = np.linalg.norm(embedding)
        if abs(norm - 1.0) > 0.01:  # Allow small floating point errors
            log_error(f"⚠️ Embedding not properly normalized: norm = {norm}")
            embedding = embedding / norm
        
        return embedding.tolist()
    except Exception as e:
        log_error(f"❌ Failed to generate embedding: {str(e)}")
        raise


def search_similar_documents(
    query: str,
    limit: int = settings.DEFAULT_CONTEXT_LIMIT,
    tenant_id: str = settings.TENANT_ID,
    similarity_threshold: float = 0.1
) -> List[DocumentChunk]:
    """
    Search for similar documents using vector similarity with enhanced error handling
    
    Args:
        query: Search query
        limit: Maximum number of results
        tenant_id: Tenant identifier
        similarity_threshold: Minimum similarity score to include
        
    Returns:
        List of similar document chunks
    """
    try:
        log_info(f"🔍 Starting vector search for query: '{query[:50]}...'")
        
        # Generate query embedding with validation
        query_embedding = embed_text(query)
        log_info(f"📊 Query embedding generated (dim: {len(query_embedding)})")
        
        # Perform vector search with enhanced error handling
        results = vector_search(
            query_embedding=query_embedding, 
            tenant_id=tenant_id, 
            limit=limit,
            similarity_threshold=similarity_threshold
        )
        
        log_info(f"✅ Vector search completed: {len(results)} documents found")
        
        # Log similarity scores for debugging
        if results:
            scores = [r.similarity_score for r in results if r.similarity_score]
            if scores:
                log_info(f"📈 Similarity scores: min={min(scores):.3f}, max={max(scores):.3f}, avg={sum(scores)/len(scores):.3f}")
        else:
            log_error(f"⚠️ No results found for query. Check if embeddings exist for tenant: {tenant_id}")
        
        return results
        
    except Exception as e:
        log_error(f"❌ Vector search failed: {str(e)}")
        log_error(f"🔍 Debug info - Query: '{query}', Tenant: {tenant_id}, Limit: {limit}")
        return []
