"""
Conversations API Routes
"""

from fastapi import APIRouter, Depends, HTTPException
from uuid import UUID
from typing import List
from app.schemas.conversation import (
    ConversationsListResponse,
    ConversationPreview,
    ConversationDetail,
    ConversationMessage,
    DeleteResponse
)
from app.middleware.auth_middleware import get_current_employee_id
from app.db.queries import get_all_conversations, get_conversation, delete_conversation
from app.utils.logger import log_info, log_error

router = APIRouter(prefix="/api/conversations", tags=["Conversations"])


@router.post("/create")
async def create_new_conversation(
    employee_id: str = Depends(get_current_employee_id)
):
    """
    Create a new conversation
    
    Args:
        employee_id: Authenticated employee ID
        
    Returns:
        New conversation ID
    """
    try:
        from app.core.memory_manager import memory_manager
        conversation_id = memory_manager.create_new_conversation(employee_id)
        
        return {
            "success": True,
            "conversation_id": str(conversation_id),
            "message": "New conversation created"
        }
    
    except Exception as e:
        log_error(f"Failed to create conversation: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Failed to create conversation"
        )


@router.get("", response_model=ConversationsListResponse)
async def list_conversations(
    employee_id: str = Depends(get_current_employee_id)
):
    """
    Get all conversations for authenticated user
    
    Args:
        employee_id: Authenticated employee ID
        
    Returns:
        List of conversations with previews
    """
    try:
        conversations_data = get_all_conversations(employee_id)
        
        conversations = [
            ConversationPreview(**conv)
            for conv in conversations_data
        ]
        
        return ConversationsListResponse(
            conversations=conversations,
            total=len(conversations),
            active=len(conversations)
        )
    
    except Exception as e:
        log_error(f"Failed to list conversations: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve conversations"
        )


@router.get("/{conversation_id}", response_model=ConversationDetail)
async def get_conversation_detail(
    conversation_id: str,
    employee_id: str = Depends(get_current_employee_id)
):
    """
    Get detailed conversation by ID
    
    Args:
        conversation_id: Conversation UUID
        employee_id: Authenticated employee ID
        
    Returns:
        Detailed conversation with all messages
    """
    try:
        conv_uuid = UUID(conversation_id)
        conversation = get_conversation(conv_uuid, employee_id)
        
        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found"
            )
        
        messages = [
            ConversationMessage(**msg)
            for msg in conversation.messages
        ]
        
        return ConversationDetail(
            conversation_id=str(conversation.conversation_id),
            employeeID=conversation.employeeID,
            tenantId=conversation.tenantId,
            messages=messages,
            summary=conversation.summary,
            created_at=conversation.created_at.isoformat(),
            last_updated=conversation.last_updated.isoformat(),
            expires_at=conversation.expires_at.isoformat()
        )
    
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID format"
        )
    except HTTPException:
        raise
    except Exception as e:
        log_error(f"Failed to get conversation: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve conversation"
        )


@router.delete("/{conversation_id}", response_model=DeleteResponse)
async def delete_conversation_endpoint(
    conversation_id: str,
    employee_id: str = Depends(get_current_employee_id)
):
    """
    Delete a specific conversation
    
    Args:
        conversation_id: Conversation UUID
        employee_id: Authenticated employee ID
        
    Returns:
        Delete confirmation
    """
    try:
        conv_uuid = UUID(conversation_id)
        deleted = delete_conversation(conv_uuid, employee_id)
        
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found"
            )
        
        return DeleteResponse(
            success=True,
            message="Conversation deleted successfully",
            deleted_count=1
        )
    
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID format"
        )
    except HTTPException:
        raise
    except Exception as e:
        log_error(f"Failed to delete conversation: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Failed to delete conversation"
        )
