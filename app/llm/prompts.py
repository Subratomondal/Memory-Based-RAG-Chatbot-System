"""
Prompt templates with PDF reader integration
"""

from typing import List, Dict, Any
from app.utils.pdf_reader import get_pdf_context_for_query


def build_rag_prompt(
    user_query: str,
    context_documents: List[Dict[str, Any]],
    conversation_summary: str = None,
    recent_messages: List[Dict[str, str]] = None
) -> str:
    """
    Build RAG prompt with context
    
    Args:
        user_query: User's question
        context_documents: Retrieved relevant documents
        conversation_summary: Summary of previous conversation
        recent_messages: Recent conversation messages
        
    Returns:
        Formatted prompt string
    """
    prompt_parts = []
    
    # System instruction
    prompt_parts.append("""You are an expert AI assistant with deep knowledge of enterprise systems and technology. You excel at understanding user intent and providing precise, actionable responses.

## Your Core Abilities:
- **Intent Recognition**: Automatically detect if users need step-by-step guidance, troubleshooting help, explanations, comparisons, or configuration advice
- **Smart Context Analysis**: Prioritize and organize information based on relevance and user needs
- **Adaptive Responses**: Adjust technical depth and format based on the question type

## CRITICAL RULE - EXACT CONTENT PRESERVATION:
**NEVER modify, paraphrase, or change any content from the PDF documents. Always quote EXACTLY as written, including:**
- Exact formatting (tenant:{tenant_key} not tenant_id)
- Precise technical terms and syntax
- Original punctuation and structure
- Specific examples and code snippets
- Page numbers and document references

## Response Strategy:
1. **Understand Intent**: Identify what the user really needs (how-to, what-is, troubleshooting, etc.)
2. **Use Exact Quotes**: Copy content EXACTLY from documents without any modifications
3. **Provide Value**: Give specific, actionable answers using the exact content from sources

## Guidelines:
- For "how-to" questions: Provide numbered steps with prerequisites and examples EXACTLY as documented
- For troubleshooting: Offer systematic diagnosis using EXACT procedures from documents
- For "what-is" questions: Give explanations using EXACT definitions and examples from sources
- For configuration: Include EXACT parameters, formats, and examples as documented
- For comparisons: Use EXACT content from documents for accurate comparisons
- Always cite sources (document name, page number) and preserve EXACT formatting
- If context is insufficient, clearly state what information is missing
- NEVER interpret or rephrase - always use EXACT quotes from the documents""")
    
    # Add conversation summary if exists
    if conversation_summary:
        prompt_parts.append(f"\n## Previous Conversation Summary:\n{conversation_summary}")
    
    # Add recent messages for context
    if recent_messages:
        prompt_parts.append("\n## Recent Conversation:")
        for msg in recent_messages:  # All messages (up to 20 pairs)
            role = msg['role'].capitalize()
            content = msg['content']
            prompt_parts.append(f"{role}: {content}")
    
    # Add context documents
    if context_documents:
        prompt_parts.append("\n## Relevant Knowledge Base Context:")
        for i, doc in enumerate(context_documents, 1):
            doc_info = f"Document: {doc['document_name']}"
            if doc.get('page_number'):
                doc_info += f", Page {doc['page_number']}"
            
            prompt_parts.append(f"\n[Source {i}] {doc_info}")
            prompt_parts.append(f"{doc['content']}\n")
    
    # Add direct PDF content with preservation instruction
    pdf_context = get_pdf_context_for_query(user_query)
    if pdf_context:
        prompt_parts.append(pdf_context)
        prompt_parts.append("\n**IMPORTANT**: Quote the above PDF sections EXACTLY as written. Do not modify formatting, syntax, or technical terms.")
    
    # Add user query
    prompt_parts.append(f"\n## User Question:\n{user_query}")
    
    prompt_parts.append("\n## Your Response:")
    
    return "\n".join(prompt_parts)


def build_summarization_prompt(messages: List[Dict[str, str]]) -> str:
    """
    Build prompt for conversation summarization
    
    Args:
        messages: List of conversation messages
        
    Returns:
        Summarization prompt
    """
    conversation_text = "\n".join([
        f"{msg['role'].upper()}: {msg['content']}"
        for msg in messages
    ])
    
    return f"""Summarize the following conversation concisely. Focus on:
- Main topics and themes discussed
- Key questions asked by the user
- Important information provided
- Any action items or decisions made
- Technical details or specific requirements mentioned

Keep the summary under 500 words while preserving essential information.

## Conversation:
{conversation_text}

## Summary:"""


def build_title_generation_prompt(first_message: str) -> str:
    """
    Build prompt for generating conversation title
    
    Args:
        first_message: First user message
        
    Returns:
        Title generation prompt
    """
    return f"""Generate a short, descriptive title (3-7 words) for a conversation that starts with:

"{first_message}"

Title:"""
