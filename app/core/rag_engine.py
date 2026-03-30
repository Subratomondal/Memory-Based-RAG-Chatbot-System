"""
RAG (Retrieval-Augmented Generation) Engine with Enhanced Error Handling
"""

from typing import List, Dict, Any, Optional
from app.core.hybrid_search import hybrid_search_with_reranking
from app.llm.gemini_client import gemini_client
from app.llm.prompts import build_rag_prompt
from app.db.models import DocumentChunk
from app.config import settings
from app.utils.logger import log_info, log_error


class RAGEngine:
    """RAG Engine for context-aware responses with hybrid retrieval"""
    
    def __init__(self):
        """Initialize RAG engine"""
        self.gemini = gemini_client
    
    def generate_response(
        self,
        user_query: str,
        conversation_summary: Optional[str] = None,
        recent_messages: Optional[List[Dict[str, str]]] = None,
        context_limit: int = settings.DEFAULT_CONTEXT_LIMIT,
        temperature: float = settings.DEFAULT_TEMPERATURE,
        use_hybrid: bool = True
    ) -> Dict[str, Any]:
        """
        Generate RAG response with enhanced hybrid retrieval
        """
        if not user_query or not user_query.strip():
            log_error("❌ Empty user query provided")
            return {
                "response": "I need a question to help you with.",
                "sources": [],
                "context_documents_used": 0,
                "error": "Empty query"
            }
        
        log_info(f"🔍 Retrieving top {context_limit} documents using {'hybrid' if use_hybrid else 'vector-only'} search...")
        
        similar_docs = []
        retrieval_method = "none"
        
        if use_hybrid:
            try:
                similar_docs = hybrid_search_with_reranking(
                    query=user_query,
                    top_k=context_limit,
                    tenant_id=settings.TENANT_ID
                )
                retrieval_method = "hybrid"
                log_info(f"✅ Hybrid search returned {len(similar_docs)} results")
            except Exception as e:
                log_error(f"⚠️ Hybrid search failed: {str(e)}")
                log_info("📋 Falling back to vector-only search")
                use_hybrid = False
        
        if not use_hybrid or len(similar_docs) == 0:
            try:
                from app.core.vector_search import search_similar_documents
                similar_docs = search_similar_documents(
                    query=user_query,
                    limit=context_limit,
                    tenant_id=settings.TENANT_ID,
                    similarity_threshold=0.1
                )
                retrieval_method = "vector_only"
                log_info(f"📊 Vector search returned {len(similar_docs)} results")
            except Exception as e:
                log_error(f"❌ Vector search also failed: {str(e)}")
                return {
                    "response": "I'm having trouble accessing the knowledge base right now. Please try again later.",
                    "sources": [],
                    "context_documents_used": 0,
                    "error": "Retrieval failed"
                }
        
        if not similar_docs:
            log_error("⚠️ No relevant documents found in knowledge base")
            return {
                "response": "I couldn't find relevant information in the knowledge base for your question. Could you try rephrasing or asking about a different topic?",
                "sources": [],
                "context_documents_used": 0,
                "retrieval_method": retrieval_method
            }
        
        # Format document context
        context_documents = [
            {
                "document_name": doc.document_name,
                "content": doc.content,
                "page_number": doc.page_number,
                "similarity_score": doc.similarity_score,
                "block_type": doc.block_type
            }
            for doc in similar_docs
        ]
        
        # Build RAG prompt
        try:
            prompt = build_rag_prompt(
                user_query=user_query,
                context_documents=context_documents,
                conversation_summary=conversation_summary,
                recent_messages=recent_messages
            )
        except Exception as e:
            log_error(f"❌ Failed to build RAG prompt: {str(e)}")
            return {
                "response": "I encountered an error while processing your question. Please try again.",
                "sources": [],
                "context_documents_used": 0,
                "error": "Prompt building failed"
            }
        
        # Generate response
        log_info("💬 Generating AI response...")
        try:
            response_text = self.gemini.generate_response(
                prompt=prompt,
                temperature=temperature
            )
        except Exception as e:
            log_error(f"❌ Failed to generate AI response: {str(e)}")
            return {
                "response": "I'm having trouble generating a response right now. Please try again later.",
                "sources": [],
                "context_documents_used": len(similar_docs),
                "error": "LLM generation failed"
            }
        
        # Format sources
        sources = [
            {
                "document_name": doc.document_name,
                "section_title": doc.section_title,
                "page_number": doc.page_number,
                "relevance_score": round(doc.similarity_score, 3) if doc.similarity_score else 0,
                "content_snippet": doc.content[:200] + "..." if len(doc.content) > 200 else doc.content
            }
            for doc in similar_docs
        ]
        
        log_info(f"✅ Successfully generated response using {len(similar_docs)} context documents")
        
        return {
            "response": response_text,
            "sources": sources,
            "context_documents_used": len(similar_docs),
            "retrieval_method": retrieval_method
        }


# Global RAG engine instance
rag_engine = RAGEngine()
