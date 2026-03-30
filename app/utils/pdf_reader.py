"""
PDF Reader Tool for Direct Document Access
"""

import os
from typing import List, Dict, Any
import pymupdf  # PyMuPDF
from app.utils.logger import log_info, log_error

# Hardcoded PDF directory
PDF_DIRECTORY = r"D:\ONIFIED-AI\MCP Server\Basic ChatBot\Know"

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a single PDF file"""
    try:
        doc = pymupdf.open(pdf_path)
        text_content = []
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            if text.strip():
                text_content.append(f"[Page {page_num + 1}]\n{text.strip()}")
        
        doc.close()
        return "\n\n".join(text_content)
    
    except Exception as e:
        log_error(f"Failed to extract text from {pdf_path}: {str(e)}")
        return ""

def read_all_pdfs() -> Dict[str, str]:
    """Read all PDFs from the hardcoded directory"""
    pdf_contents = {}
    
    if not os.path.exists(PDF_DIRECTORY):
        log_error(f"PDF directory not found: {PDF_DIRECTORY}")
        return pdf_contents
    
    try:
        for filename in os.listdir(PDF_DIRECTORY):
            if filename.lower().endswith('.pdf'):
                pdf_path = os.path.join(PDF_DIRECTORY, filename)
                log_info(f"Reading PDF: {filename}")
                
                content = extract_text_from_pdf(pdf_path)
                if content:
                    pdf_contents[filename] = content
                    log_info(f"Successfully read {filename} ({len(content)} characters)")
                else:
                    log_error(f"No content extracted from {filename}")
        
        log_info(f"Total PDFs read: {len(pdf_contents)}")
        
    except Exception as e:
        log_error(f"Error reading PDF directory: {str(e)}")
    
    return pdf_contents

def get_pdf_context_for_query(query: str) -> str:
    """Get relevant PDF sections based on query keywords - token optimized"""
    pdf_contents = read_all_pdfs()
    
    if not pdf_contents:
        return ""
    
    # Extract keywords from query
    query_lower = query.lower()
    keywords = extract_query_keywords(query_lower)
    
    context_parts = ["\n## Relevant PDF Sections (PRESERVE EXACT CONTENT):"]
    total_chars = 0
    max_chars = 8000  # Token limit (~2000 tokens)
    
    for filename, content in pdf_contents.items():
        relevant_sections = find_relevant_sections(content, keywords, filename)
        
        for section in relevant_sections:
            if total_chars + len(section) > max_chars:
                break
            context_parts.append(section)
            total_chars += len(section)
        
        if total_chars > max_chars:
            break
    
    if len(context_parts) == 1:  # No relevant sections found
        context_parts.append("\nNo directly relevant sections found in PDFs for this query.")
    
    return "\n".join(context_parts)


def extract_query_keywords(query: str) -> list:
    """Extract important keywords from query"""
    # Remove common words
    stop_words = {'how', 'what', 'where', 'when', 'why', 'is', 'are', 'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
    
    words = query.replace('?', '').replace(',', '').split()
    keywords = [word for word in words if len(word) > 2 and word not in stop_words]
    
    return keywords


def find_relevant_sections(content: str, keywords: list, filename: str) -> list:
    """Find sections containing query keywords"""
    sections = []
    pages = content.split('[Page ')
    
    for i, page in enumerate(pages):
        if i == 0:  # Skip first empty split
            continue
            
        page_content = '[Page ' + page
        page_lower = page_content.lower()
        
        # Check if page contains any keywords
        keyword_matches = sum(1 for keyword in keywords if keyword in page_lower)
        
        if keyword_matches > 0:
            # Extract relevant paragraphs from this page
            paragraphs = page_content.split('\n\n')
            
            for para in paragraphs:
                para_lower = para.lower()
                if any(keyword in para_lower for keyword in keywords) and len(para.strip()) > 50:
                    sections.append(f"\n### {filename} - {para.strip()}")
    
    return sections[:3]  # Limit to 3 most relevant sections per document