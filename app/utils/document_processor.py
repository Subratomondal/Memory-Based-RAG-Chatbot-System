"""
Document and Image Processing Utility
Supports: PDF, DOCX, DOC, TXT, PNG, JPG, JPEG
"""

import os
import io
import uuid
from typing import List, Dict, Any, Optional
from pathlib import Path
import re

# Document processing
import fitz  # PyMuPDF for PDF
from docx import Document  # python-docx for DOCX
from PIL import Image  # Pillow for images
import pytesseract  # OCR for images

from sentence_transformers import SentenceTransformer
from app.config import settings
from app.utils.logger import log_info, log_error


class DocumentProcessor:
    """Process documents and images for knowledge base ingestion"""
    
    SUPPORTED_DOCS = {'.pdf', '.docx', '.doc', '.txt'}
    SUPPORTED_IMAGES = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    MIN_CHUNK_LENGTH = 40
    MAX_CHUNK_LENGTH = 2000
    
    def __init__(self):
        """Initialize document processor with embedding model"""
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)
        log_info("✅ Document processor initialized")
    
    @staticmethod
    def validate_file(filename: str, content: bytes) -> tuple[bool, str]:
        """
        Validate uploaded file
        
        Returns:
            (is_valid, error_message)
        """
        # Check file extension
        ext = Path(filename).suffix.lower()
        all_supported = DocumentProcessor.SUPPORTED_DOCS | DocumentProcessor.SUPPORTED_IMAGES
        
        if ext not in all_supported:
            return False, f"Unsupported file type: {ext}. Supported: {', '.join(all_supported)}"
        
        # Check file size
        if len(content) > DocumentProcessor.MAX_FILE_SIZE:
            return False, f"File too large. Max size: {DocumentProcessor.MAX_FILE_SIZE / (1024*1024)}MB"
        
        # Check if file is empty
        if len(content) == 0:
            return False, "File is empty"
        
        return True, ""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Remove null bytes
        text = text.replace("\x00", "")
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove excessive newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    @staticmethod
    def detect_block_type(text: str) -> str:
        """Detect type of text block"""
        if "|" in text and "\n" in text:
            return "table"
        
        if re.search(r"(CREATE TABLE|SELECT |INSERT |UPDATE |DELETE |def |class |function )", text):
            return "code"
        
        if re.search(r"^\s*[-•*]\s+", text, re.MULTILINE):
            return "list"
        
        if text.startswith("{") and text.endswith("}"):
            return "schema"
        
        return "paragraph"
    
    def extract_from_pdf(self, content: bytes) -> List[Dict[str, Any]]:
        """Extract text blocks from PDF"""
        try:
            blocks = []
            doc = fitz.open(stream=content, filetype="pdf")
            
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text()
                
                if not text or len(text.strip()) < self.MIN_CHUNK_LENGTH:
                    continue
                
                # Split into paragraphs
                paragraphs = text.split('\n\n')
                
                for para in paragraphs:
                    cleaned = self.clean_text(para)
                    
                    if len(cleaned) >= self.MIN_CHUNK_LENGTH:
                        blocks.append({
                            "content": cleaned,
                            "page_number": page_num,
                            "block_type": self.detect_block_type(cleaned)
                        })
            
            doc.close()
            return blocks
        
        except Exception as e:
            log_error(f"PDF extraction failed: {str(e)}")
            raise ValueError(f"Failed to process PDF: {str(e)}")
    
    def extract_from_docx(self, content: bytes) -> List[Dict[str, Any]]:
        """Extract text blocks from DOCX"""
        try:
            blocks = []
            doc = Document(io.BytesIO(content))
            
            current_block = []
            
            for para in doc.paragraphs:
                text = para.text.strip()
                
                if not text:
                    if current_block:
                        combined = " ".join(current_block)
                        cleaned = self.clean_text(combined)
                        
                        if len(cleaned) >= self.MIN_CHUNK_LENGTH:
                            blocks.append({
                                "content": cleaned,
                                "page_number": None,
                                "block_type": self.detect_block_type(cleaned)
                            })
                        current_block = []
                    continue
                
                current_block.append(text)
                
                # Split blocks if too large
                if len(" ".join(current_block)) > self.MAX_CHUNK_LENGTH:
                    combined = " ".join(current_block)
                    cleaned = self.clean_text(combined)
                    
                    if len(cleaned) >= self.MIN_CHUNK_LENGTH:
                        blocks.append({
                            "content": cleaned,
                            "page_number": None,
                            "block_type": self.detect_block_type(cleaned)
                        })
                    current_block = []
            
            # Add remaining block
            if current_block:
                combined = " ".join(current_block)
                cleaned = self.clean_text(combined)
                
                if len(cleaned) >= self.MIN_CHUNK_LENGTH:
                    blocks.append({
                        "content": cleaned,
                        "page_number": None,
                        "block_type": self.detect_block_type(cleaned)
                    })
            
            return blocks
        
        except Exception as e:
            log_error(f"DOCX extraction failed: {str(e)}")
            raise ValueError(f"Failed to process DOCX: {str(e)}")
    
    def extract_from_txt(self, content: bytes) -> List[Dict[str, Any]]:
        """Extract text blocks from TXT"""
        try:
            text = content.decode('utf-8', errors='ignore')
            blocks = []
            
            # Split by double newlines (paragraphs)
            paragraphs = text.split('\n\n')
            
            for para in paragraphs:
                cleaned = self.clean_text(para)
                
                if len(cleaned) >= self.MIN_CHUNK_LENGTH:
                    blocks.append({
                        "content": cleaned,
                        "page_number": None,
                        "block_type": self.detect_block_type(cleaned)
                    })
            
            return blocks
        
        except Exception as e:
            log_error(f"TXT extraction failed: {str(e)}")
            raise ValueError(f"Failed to process TXT: {str(e)}")
    
    def extract_from_image(self, content: bytes, filename: str) -> List[Dict[str, Any]]:
        """Extract text from image using OCR"""
        try:
            image = Image.open(io.BytesIO(content))
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Perform OCR
            text = pytesseract.image_to_string(image)
            cleaned = self.clean_text(text)
            
            if len(cleaned) < self.MIN_CHUNK_LENGTH:
                # If OCR didn't extract much text, store metadata about image
                return [{
                    "content": f"Image: {filename} (Size: {image.size[0]}x{image.size[1]}, Mode: {image.mode})",
                    "page_number": None,
                    "block_type": "image_metadata"
                }]
            
            return [{
                "content": cleaned,
                "page_number": None,
                "block_type": "image_text"
            }]
        
        except Exception as e:
            log_error(f"Image extraction failed: {str(e)}")
            raise ValueError(f"Failed to process image: {str(e)}")
    
    def process_file(self, filename: str, content: bytes) -> List[Dict[str, Any]]:
        """
        Process uploaded file and extract blocks
        
        Args:
            filename: Original filename
            content: File content as bytes
            
        Returns:
            List of blocks with content, page_number, and block_type
        """
        ext = Path(filename).suffix.lower()
        
        log_info(f"📄 Processing file: {filename} ({len(content)} bytes)")
        
        if ext == '.pdf':
            blocks = self.extract_from_pdf(content)
        elif ext == '.docx':
            blocks = self.extract_from_docx(content)
        elif ext == '.txt':
            blocks = self.extract_from_txt(content)
        elif ext in self.SUPPORTED_IMAGES:
            blocks = self.extract_from_image(content, filename)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
        
        log_info(f"   ✅ Extracted {len(blocks)} blocks from {filename}")
        return blocks
    
    def generate_embeddings(self, blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for extracted blocks
        
        Args:
            blocks: List of blocks from process_file
            
        Returns:
            Blocks with embeddings added
        """
        for block in blocks:
            embedding = self.model.encode(
                block["content"],
                normalize_embeddings=True
            ).tolist()
            
            if len(embedding) != settings.VECTOR_DIM:
                raise ValueError(f"Embedding dimension mismatch: {len(embedding)} != {settings.VECTOR_DIM}")
            
            block["embedding"] = embedding
        
        return blocks
