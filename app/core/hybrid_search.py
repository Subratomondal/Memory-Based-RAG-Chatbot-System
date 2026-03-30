"""
Hybrid Search Engine - Combines Dense (Vector) + Sparse (BM25) Retrieval with Reranking
"""

from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from app.db.models import DocumentChunk
from app.db.queries import get_all_document_chunks, vector_search
from app.core.vector_search import embed_text
from app.config import settings
from app.utils.logger import log_info, log_error

# Global instances
_bm25_index = None
_reranker = None
_corpus_chunks = None


def initialize_bm25_index(tenant_id: str = settings.TENANT_ID):
    """Initialize BM25 index from all document chunks"""
    global _bm25_index, _corpus_chunks
    
    if _bm25_index is not None:
        log_info("✓ BM25 index already initialized")
        return
    
    try:
        log_info("🔍 Building BM25 index from knowledge base...")
        
        # Get all chunks from database
        _corpus_chunks = get_all_document_chunks(tenant_id)
        
        if not _corpus_chunks or len(_corpus_chunks) == 0:
            raise ValueError("No document chunks found in database")
        
        log_info(f"📚 Loaded {len(_corpus_chunks)} document chunks")
        
        # Tokenize corpus for BM25
        tokenized_corpus = [
            chunk.content.lower().split()
            for chunk in _corpus_chunks
        ]
        
        _bm25_index = BM25Okapi(tokenized_corpus)
        log_info(f"✅ BM25 index built successfully with {len(_corpus_chunks)} documents")
        
    except Exception as e:
        log_error(f"❌ Failed to initialize BM25 index: {str(e)}")
        raise


def get_reranker() -> CrossEncoder:
    """Get or initialize cross-encoder reranker"""
    global _reranker
    
    if _reranker is None:
        log_info("🔄 Loading cross-encoder reranker model...")
        _reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        log_info("✅ Reranker model loaded")
    
    return _reranker


def bm25_search(
    query: str,
    top_k: int = 20
) -> List[DocumentChunk]:
    """
    BM25 keyword-based search
    
    Args:
        query: Search query
        top_k: Number of results to return
        
    Returns:
        List of document chunks ranked by BM25 score
    """
    global _bm25_index, _corpus_chunks
    
    # Initialize if needed
    if _bm25_index is None:
        initialize_bm25_index()
    
    # Tokenize query
    tokenized_query = query.lower().split()
    
    # Get BM25 scores
    scores = _bm25_index.get_scores(tokenized_query)
    
    # Get top-k indices
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    
    # Return chunks with scores
    results = []
    for idx in top_indices:
        chunk = _corpus_chunks[idx]
        chunk.similarity_score = float(scores[idx])
        results.append(chunk)
    
    return results


def hybrid_search(
    query: str,
    top_k_vector: int = 20,
    top_k_bm25: int = 20,
    final_top_k: int = 10,
    tenant_id: str = settings.TENANT_ID
) -> List[DocumentChunk]:
    """
    Hybrid search combining vector + BM25 with reciprocal rank fusion
    
    Args:
        query: Search query
        top_k_vector: Top K results from vector search
        top_k_bm25: Top K results from BM25 search
        final_top_k: Final number of results after fusion
        tenant_id: Tenant ID
        
    Returns:
        List of fused and ranked document chunks
    """
    log_info("🔍 Performing hybrid search (Vector + BM25)...")
    
    # Process query for better retrieval
    from app.core.query_processor import query_processor
    query_info = query_processor.process_query(query)
    
    vector_results = []
    bm25_results = []
    
    # 1. Dense retrieval (vector search) with query variations
    try:
        from app.core.vector_search import search_similar_documents
        
        # Try multiple query variations
        for variation in query_info['variations'][:2]:  # Limit to 2 variations
            results = search_similar_documents(
                query=variation,
                limit=top_k_vector // len(query_info['variations'][:2]),
                tenant_id=tenant_id,
                similarity_threshold=0.1
            )
            vector_results.extend(results)
        
        # Remove duplicates and keep top results
        seen_ids = set()
        unique_vector_results = []
        for result in sorted(vector_results, key=lambda x: x.similarity_score or 0, reverse=True):
            if result.id not in seen_ids:
                unique_vector_results.append(result)
                seen_ids.add(result.id)
                if len(unique_vector_results) >= top_k_vector:
                    break
        
        vector_results = unique_vector_results
        log_info(f"📊 Vector search: {len(vector_results)} unique results")
        
    except Exception as e:
        log_error(f"❌ Vector search failed: {str(e)}")
        vector_results = []
    
    # 2. Sparse retrieval (BM25) with enhanced query
    try:
        # Use keywords for BM25 search
        bm25_query = " ".join(query_info['keywords']) if query_info['keywords'] else query
        bm25_results = bm25_search(bm25_query, top_k_bm25)
        log_info(f"📊 BM25 search: {len(bm25_results)} results")
    except Exception as e:
        log_error(f"❌ BM25 search failed: {str(e)}")
        bm25_results = []
    
    if len(vector_results) == 0 and len(bm25_results) == 0:
        log_error("❌ Both search methods returned 0 results!")
        return []
    
    # 3. Reciprocal Rank Fusion (RRF) with adaptive weighting
    rrf_scores = {}
    k = 60  # RRF constant
    
    # Weight vector search higher for semantic queries
    vector_weight = 0.7 if len(query_info['keywords']) > 2 else 0.5
    bm25_weight = 1.0 - vector_weight
    
    # Add vector search scores
    for rank, chunk in enumerate(vector_results, start=1):
        chunk_id = str(chunk.id)
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + vector_weight * (1 / (k + rank))
    
    # Add BM25 scores
    for rank, chunk in enumerate(bm25_results, start=1):
        chunk_id = str(chunk.id)
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + bm25_weight * (1 / (k + rank))
    
    # 4. Merge and deduplicate results
    unique_chunks = {}
    for chunk in vector_results + bm25_results:
        chunk_id = str(chunk.id)
        if chunk_id not in unique_chunks:
            unique_chunks[chunk_id] = chunk
    
    # 5. Sort by RRF score and get top results
    sorted_chunk_ids = sorted(
        rrf_scores.keys(),
        key=lambda x: rrf_scores[x],
        reverse=True
    )[:final_top_k * 2]  # Get 2x for reranking
    
    fused_results = []
    for chunk_id in sorted_chunk_ids:
        chunk = unique_chunks[chunk_id]
        chunk.similarity_score = rrf_scores[chunk_id]  # Update with RRF score
        fused_results.append(chunk)
    
    log_info(f"📊 Hybrid fusion: {len(vector_results)} vector + {len(bm25_results)} BM25 → {len(fused_results)} candidates")
    
    return fused_results


def rerank_results(
    query: str,
    candidates: List[DocumentChunk],
    top_k: int = 10
) -> List[DocumentChunk]:
    """
    Rerank candidate results using cross-encoder
    
    Args:
        query: Search query
        candidates: Candidate document chunks
        top_k: Final number of results
        
    Returns:
        Reranked list of document chunks
    """
    if len(candidates) == 0:
        return []
    
    log_info(f"🎯 Reranking {len(candidates)} candidates with cross-encoder...")
    
    reranker = get_reranker()
    
    # Prepare query-document pairs
    pairs = [[query, chunk.content] for chunk in candidates]
    
    # Get reranking scores
    scores = reranker.predict(pairs)
    
    # Sort by score and get top-k
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]
    
    # Update similarity scores and return
    reranked_results = []
    for idx in ranked_indices:
        chunk = candidates[idx]
        chunk.similarity_score = float(scores[idx])
        reranked_results.append(chunk)
    
    log_info(f"✅ Reranked to top {len(reranked_results)} results")
    return reranked_results


def hybrid_search_with_reranking(
    query: str,
    top_k: int = 10,
    tenant_id: str = settings.TENANT_ID
) -> List[DocumentChunk]:
    """
    Complete hybrid search pipeline with reranking
    
    Args:
        query: Search query
        top_k: Final number of results
        tenant_id: Tenant ID
        
    Returns:
        Reranked list of top document chunks
    """
    # Step 1: Hybrid search (vector + BM25 fusion)
    candidates = hybrid_search(
        query=query,
        top_k_vector=20,
        top_k_bm25=20,
        final_top_k=top_k * 2,  # Get 2x candidates for reranking
        tenant_id=tenant_id
    )
    
    # Step 2: Rerank with cross-encoder
    final_results = rerank_results(query, candidates, top_k)
    
    return final_results
