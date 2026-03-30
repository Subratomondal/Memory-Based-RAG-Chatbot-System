"""
Conversation Summarization
"""

from typing import List, Dict
from app.llm.gemini_client import gemini_client
from app.llm.prompts import build_summarization_prompt
from app.utils.logger import log_info


def summarize_conversation(messages: List[Dict[str, str]]) -> str:
    """
    Summarize conversation messages
    
    Args:
        messages: List of conversation messages
        
    Returns:
        Summary text
    """
    log_info(f"Summarizing {len(messages)} messages...")
    
    # Build summarization prompt
    prompt = build_summarization_prompt(messages)
    
    # Generate summary
    summary = gemini_client.generate_response(
        prompt=prompt,
        temperature=0.3  # Lower temperature for more focused summarization
    )
    
    log_info(f"Generated summary ({len(summary)} chars)")
    return summary.strip()
