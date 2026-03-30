"""
Knowledge Base API Routes
"""

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from psycopg2.extras import Json
import time
import uuid
from app.schemas.knowledge import (
    SearchRequest,
    SearchResponse,
    SearchResult,
    DocumentsListResponse,
    DocumentInfo,
    KnowledgeStats,
    UploadResponse,
    UploadError
)
from app.middleware.auth_middleware import get_current_employee_id
from app.core.vector_search import search_similar_documents
from app.db.queries import get_all_documents, get_knowledge_stats
from app.db.connection import get_db_cursor
from app.utils.logger import log_info, log_error
from app.utils.debug_tools import diagnose_retrieval_issues, check_embeddings_exist, test_embedding_consistency
from app.utils.document_processor import DocumentProcessor
from app.config import settings

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge Base"])


@router.post("/search", response_model=SearchResponse)
async def search_knowledge_base(
    request: SearchRequest,
    employee_id: str = Depends(get_current_employee_id)
):
    """
    Search knowledge base using semantic search
    
    Args:
        request: Search request
        employee_id: Authenticated employee ID
        
    Returns:
        Search results
    """
    try:
        start_time = time.time()
        
        # Perform vector search
        chunks = search_similar_documents(
            query=request.query,
            limit=request.limit
        )
        
        # Filter by document name if specified
        if request.document_name:
            chunks = [c for c in chunks if c.document_name == request.document_name]
        
        # Filter by block type if specified
        if request.block_type:
            chunks = [c for c in chunks if c.block_type == request.block_type]
        
        # Format results
        results = [
            SearchResult(
                id=str(chunk.id),
                document_name=chunk.document_name,
                content=chunk.content,
                similarity_score=chunk.similarity_score,
                page_number=chunk.page_number,
                block_type=chunk.block_type
            )
            for chunk in chunks
        ]
        
        query_time_ms = (time.time() - start_time) * 1000
        
        return SearchResponse(
            results=results,
            total=len(results),
            query_time_ms=round(query_time_ms, 2)
        )
    
    except Exception as e:
        log_error(f"Knowledge search failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Knowledge base search failed"
        )


@router.get("/documents", response_model=DocumentsListResponse)
async def list_documents(
    employee_id: str = Depends(get_current_employee_id)
):
    """
    List all documents in knowledge base
    
    Args:
        employee_id: Authenticated employee ID
        
    Returns:
        List of documents
    """
    try:
        documents_data = get_all_documents()
        
        documents = [
            DocumentInfo(**doc)
            for doc in documents_data
        ]
        
        return DocumentsListResponse(
            documents=documents,
            total=len(documents)
        )
    
    except Exception as e:
        log_error(f"Failed to list documents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve documents"
        )


@router.get("/stats", response_model=KnowledgeStats)
async def get_knowledge_base_stats(
    employee_id: str = Depends(get_current_employee_id)
):
    """
    Get knowledge base statistics
    
    Args:
        employee_id: Authenticated employee ID
        
    Returns:
        Knowledge base statistics
    """
    try:
        stats = get_knowledge_stats()
        return KnowledgeStats(**stats)
    
    except Exception as e:
        log_error(f"Failed to get stats: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve statistics"
        )


@router.post("/debug/diagnose")
async def diagnose_retrieval(
    request: SearchRequest,
    employee_id: str = Depends(get_current_employee_id)
):
    """Diagnose retrieval issues for debugging"""
    try:
        diagnosis = diagnose_retrieval_issues(query=request.query)
        return diagnosis
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Diagnosis failed: {str(e)}")


@router.get("/debug/embeddings")
async def check_embeddings(
    employee_id: str = Depends(get_current_employee_id)
):
    """Check if embeddings exist in database"""
    try:
        result = check_embeddings_exist()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding check failed: {str(e)}")


@router.get("/debug/embedding-model")
async def test_embedding_model(
    employee_id: str = Depends(get_current_employee_id)
):
    """Test embedding model consistency"""
    try:
        result = test_embedding_consistency()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model test failed: {str(e)}")


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    employee_id: str = Depends(get_current_employee_id)
):
    """
    Upload document or image to knowledge base
    
    Supports: PDF, DOCX, DOC, TXT, PNG, JPG, JPEG
    
    Args:
        file: Uploaded file
        employee_id: Authenticated employee ID
        
    Returns:
        Upload response with processing details
    """
    start_time = time.time()
    
    try:
        # Read file content
        content = await file.read()
        file_size = len(content)
        
        log_info(f"📤 Upload request from {employee_id}: {file.filename} ({file_size} bytes)")
        
        # Initialize processor
        processor = DocumentProcessor()
        
        # Validate file
        is_valid, error_msg = processor.validate_file(file.filename, content)
        if not is_valid:
            log_error(f"❌ File validation failed: {error_msg}")
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Process file and extract blocks
        blocks = processor.process_file(file.filename, content)
        
        if not blocks:
            raise HTTPException(
                status_code=400,
                detail="No content could be extracted from the file"
            )
        
        # Generate embeddings
        blocks_with_embeddings = processor.generate_embeddings(blocks)
        
        # Insert into database
        chunks_created = 0
        with get_db_cursor(dict_cursor=False) as cur:
            for block in blocks_with_embeddings:
                cur.execute(
                    """
                    INSERT INTO capabilities_embeddings (
                        id,
                        tenantId,
                        document_name,
                        section_title,
                        block_type,
                        content,
                        embedding,
                        page_number,
                        metadata
                    )
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        str(uuid.uuid4()),
                        settings.TENANT_ID,
                        file.filename,
                        None,  # section_title
                        block["block_type"],
                        block["content"],
                        block["embedding"],
                        block.get("page_number"),
                        Json({
                            "source": "upload",
                            "uploaded_by": employee_id,
                            "file_size_bytes": file_size
                        })
                    )
                )
                chunks_created += 1
        
        processing_time_ms = (time.time() - start_time) * 1000
        
        log_info(f"✅ Upload successful: {file.filename} - {chunks_created} chunks created")
        
        return UploadResponse(
            success=True,
            message=f"Successfully uploaded and processed {file.filename}",
            document_name=file.filename,
            chunks_created=chunks_created,
            file_size_bytes=file_size,
            processing_time_ms=round(processing_time_ms, 2)
        )
    
    except HTTPException:
        raise
    
    except Exception as e:
        log_error(f"❌ Upload failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process upload: {str(e)}"
        )
