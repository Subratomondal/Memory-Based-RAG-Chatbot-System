"""
Chat API Routes
"""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from datetime import datetime
from uuid import UUID
from app.schemas.chat import ChatRequest, ChatResponse, SourceDocument, MemoryStatus
from app.middleware.auth_middleware import get_current_employee_id
from app.core.rag_engine import rag_engine
from app.core.memory_manager import memory_manager
from app.utils.logger import log_info, log_error
from app.utils.streaming import create_streaming_response

router = APIRouter(prefix="/api/chat", tags=["Chat"])


@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    employee_id: str = Depends(get_current_employee_id)
):
    """Streaming chat endpoint like ChatGPT"""
    try:
        # Get conversation context
        if request.conversation_id:
            conversation_id = UUID(request.conversation_id)
        else:
            conversation_id = memory_manager.create_new_conversation(employee_id)
        
        # Add user message
        memory_manager.add_message_to_conversation(
            conversation_id=conversation_id,
            employee_id=employee_id,
            role="user",
            content=request.message
        )
        
        # Get context and generate response
        context = memory_manager.get_conversation_context(conversation_id, employee_id)
        rag_result = rag_engine.generate_response(
            user_query=request.message,
            conversation_summary=context['summary'],
            recent_messages=context['recent_messages'][:-1],
            context_limit=request.context_limit,
            temperature=request.temperature
        )
        
        # Add assistant response to memory
        memory_manager.add_message_to_conversation(
            conversation_id=conversation_id,
            employee_id=employee_id,
            role="assistant",
            content=rag_result['response']
        )
        
        # Return streaming response
        return create_streaming_response(rag_result['response'])
        
    except Exception as e:
        log_error(f"Streaming chat error: {str(e)}")
        raise HTTPException(status_code=500, detail="Streaming failed")
@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    employee_id: str = Depends(get_current_employee_id)
):
    """
    Main chat endpoint with RAG and memory management
    
    Args:
        request: Chat request
        employee_id: Authenticated employee ID
        
    Returns:
        Chat response with sources and memory status
    """
    try:
        # Step 1: Get or create conversation
        if request.conversation_id:
            try:
                conversation_id = UUID(request.conversation_id)
                log_info(f"Using existing conversation: {conversation_id}")
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid conversation_id format"
                )
        else:
            conversation_id = memory_manager.create_new_conversation(employee_id)
            log_info(f"Created new conversation: {conversation_id}")
        
        # Step 2: Add user message to conversation
        messages, was_summarized = memory_manager.add_message_to_conversation(
            conversation_id=conversation_id,
            employee_id=employee_id,
            role="user",
            content=request.message
        )
        
        # Step 3: Get conversation context for RAG
        context = memory_manager.get_conversation_context(conversation_id, employee_id)
        
        # Step 4: Generate RAG response
        rag_result = rag_engine.generate_response(
            user_query=request.message,
            conversation_summary=context['summary'],
            recent_messages=context['recent_messages'][:-1],  # Exclude current user message
            context_limit=request.context_limit,
            temperature=request.temperature
        )
        
        # Step 5: Add assistant response to conversation
        messages, _ = memory_manager.add_message_to_conversation(
            conversation_id=conversation_id,
            employee_id=employee_id,
            role="assistant",
            content=rag_result['response']
        )
        
        # Step 6: Get memory status
        memory_status = memory_manager.get_memory_status(conversation_id, employee_id)
        
        # Step 7: Format response
        sources = [
            SourceDocument(**source)
            for source in rag_result['sources']
        ]
        
        return ChatResponse(
            conversation_id=str(conversation_id),
            response=rag_result['response'],
            sources=sources,
            memory_status=MemoryStatus(
                current_pairs=memory_status['current_pairs'],
                max_pairs=memory_status['max_pairs'],
                summarized=memory_status['summarized']
            ),
            timestamp=datetime.now().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        log_error(f"Chat error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Chat processing failed: {str(e)}"
        )
