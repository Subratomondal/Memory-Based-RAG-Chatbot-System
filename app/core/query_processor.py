"""
Query Processing Pipeline for Enhanced RAG Retrieval
"""

import re
from typing import List, Set
from app.utils.logger import log_info


class QueryProcessor:
    """Enhanced query processing for better retrieval"""
    
    def __init__(self):
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those'
        }
    
    def clean_query(self, query: str) -> str:
        """Clean and normalize query text"""
        if not query:
            return ""
        
        # Remove extra whitespace and normalize
        query = re.sub(r'\s+', ' ', query.strip())
        
        # Remove special characters but keep alphanumeric and basic punctuation
        query = re.sub(r'[^\w\s\-\.\?\!]', ' ', query)
        
        return query
    
    def extract_keywords(self, query: str) -> List[str]:
        """Extract important keywords from query"""
        cleaned = self.clean_query(query.lower())
        words = cleaned.split()
        
        # Filter out stop words and short words
        keywords = [
            word for word in words 
            if len(word) > 2 and word not in self.stop_words
        ]
        
        return keywords
    
    def generate_query_variations(self, query: str) -> List[str]:
        """Generate query variations for better recall"""
        variations = [query]
        
        # Add cleaned version
        cleaned = self.clean_query(query)
        if cleaned != query:
            variations.append(cleaned)
        
        # Add keyword-only version
        keywords = self.extract_keywords(query)
        if keywords:
            keyword_query = " ".join(keywords)
            if keyword_query not in variations:
                variations.append(keyword_query)
        
        # Add question variations
        if not query.endswith('?'):
            variations.append(f"{query}?")
        
        return list(set(variations))  # Remove duplicates
    
    def process_query(self, query: str) -> dict:
        """Process query and return enhanced query information"""
        log_info(f"🔍 Processing query: '{query}'")
        
        result = {
            'original': query,
            'cleaned': self.clean_query(query),
            'keywords': self.extract_keywords(query),
            'variations': self.generate_query_variations(query)
        }
        
        log_info(f"📝 Query processed: {len(result['keywords'])} keywords, {len(result['variations'])} variations")
        return result


# Global query processor instance
query_processor = QueryProcessor()