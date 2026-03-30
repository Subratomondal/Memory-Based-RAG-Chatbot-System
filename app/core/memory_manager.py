"""
Memory Manager - Handles 20-pair conversation limit with summarization
"""

from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from uuid import UUID
from app.config import settings
from app.db.queries import (
    get_conversation,
    create_conversation,
    update_conversation_messages
)
from app.core.summarizer import summarize_conversation
from app.utils.logger import log_info, log_warning


class MemoryManager:
    """Manages conversation memory with 20-pair limit and summarization"""
    
    def __init__(self, max_pairs: int = settings.MAX_CONVERSATION_PAIRS):
        """
        Initialize memory manager
        
        Args:
            max_pairs: Maximum conversation pairs to keep (default: 20)
        """
        self.max_pairs = max_pairs
        self.max_messages = max_pairs * 2  # 20 pairs = 40 messages
    
    def add_message_to_conversation(
        self,
        conversation_id: UUID,
        employee_id: str,
        role: str,
        content: str
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Add message to conversation with automatic summarization
        
        Args:
            conversation_id: Conversation UUID
            employee_id: Employee ID
            role: Message role ('user' or 'assistant')
            content: Message content
            
        Returns:
            Tuple of (updated_messages, was_summarized)
        """
        # Get existing conversation
        conversation = get_conversation(conversation_id, employee_id)
        
        if not conversation:
            raise ValueError(f"Conversation {conversation_id} not found")
        
        messages = conversation.messages.copy()
        
        # Add new message
        new_message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        messages.append(new_message)
        
        # Check if summarization is needed
        was_summarized = False
        current_summary = conversation.summary
        
        if len(messages) > self.max_messages:
            log_info(f"Conversation exceeds {self.max_messages} messages, triggering summarization...")
            messages, current_summary = self._summarize_and_compress(messages, current_summary)
            was_summarized = True
        
        # Update conversation in database
        update_conversation_messages(
            conversation_id=conversation_id,
            messages=messages,
            summary=current_summary
        )
        
        return messages, was_summarized
    
    def _summarize_and_compress(
        self,
        messages: List[Dict[str, Any]],
        existing_summary: Optional[str] = None
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        Summarize old messages and keep recent ones
        
        Strategy:
        - Summarize messages 0-29 (first 15 pairs)
        - Keep messages 30-39 (last 5 pairs)
        - Append new message
        
        Args:
            messages: Current message list
            existing_summary: Existing conversation summary
            
        Returns:
            Tuple of (compressed_messages, new_summary)
        """
        # Calculate split point (keep last 10 messages = 5 pairs)
        keep_recent_count = 10
        split_point = len(messages) - keep_recent_count
        
        # Messages to summarize
        messages_to_summarize = messages[:split_point]
        
        # Generate new summary
        if existing_summary:
            # Prepend existing summary to messages for context
            summary_context = [
                {"role": "system", "content": f"Previous summary: {existing_summary}"}
            ] + messages_to_summarize
            new_summary = summarize_conversation(summary_context)
        else:
            new_summary = summarize_conversation(messages_to_summarize)
        
        # Keep only recent messages
        compressed_messages = messages[-keep_recent_count:]
        
        log_info(f"Summarized {len(messages_to_summarize)} messages, keeping {len(compressed_messages)} recent")
        
        return compressed_messages, new_summary
    
    def get_conversation_context(
        self,
        conversation_id: UUID,
        employee_id: str
    ) -> Dict[str, Any]:
        """
        Get conversation context for RAG
        
        Args:
            conversation_id: Conversation UUID
            employee_id: Employee ID
            
        Returns:
            Dictionary with summary and recent messages
        """
        conversation = get_conversation(conversation_id, employee_id)
        
        if not conversation:
            return {
                "summary": None,
                "recent_messages": [],
                "message_count": 0
            }
        
        return {
            "summary": conversation.summary,
            "recent_messages": conversation.messages,
            "message_count": len(conversation.messages)
        }
    
    def get_memory_status(
        self,
        conversation_id: UUID,
        employee_id: str
    ) -> Dict[str, Any]:
        """
        Get memory status for a conversation
        
        Args:
            conversation_id: Conversation UUID
            employee_id: Employee ID
            
        Returns:
            Memory status dictionary
        """
        conversation = get_conversation(conversation_id, employee_id)
        
        if not conversation:
            return {
                "current_pairs": 0,
                "max_pairs": self.max_pairs,
                "messages_count": 0,
                "has_summary": False,
                "summarized": False
            }
        
        message_count = len(conversation.messages)
        current_pairs = message_count // 2
        
        return {
            "current_pairs": current_pairs,
            "max_pairs": self.max_pairs,
            "messages_count": message_count,
            "has_summary": bool(conversation.summary),
            "summarized": bool(conversation.summary)
        }
    
    def create_new_conversation(self, employee_id: str) -> UUID:
        """
        Create new conversation
        
        Args:
            employee_id: Employee ID
            
        Returns:
            New conversation UUID
        """
        conversation_id = create_conversation(
            employee_id=employee_id,
            tenant_id=settings.TENANT_ID
        )
        log_info(f"Created new conversation {conversation_id}")
        return conversation_id


# Global memory manager instance
memory_manager = MemoryManager()
