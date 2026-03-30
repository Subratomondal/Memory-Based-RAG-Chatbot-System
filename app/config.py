"""
Application Configuration
"""

import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    """Application settings"""
    
    # Application
    APP_NAME: str = "Professional Memory-Based RAG Chatbot"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Database
    DATABASE_URL: str = "postgresql://postgres:postgres@127.0.0.1:5433/ragdb"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    
    # JWT Authentication
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "")
    JWT_ALGORITHM: str = "HS256"
    
    # Gemini AI
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = "gemini-2.5-flash"
    
    # Embedding Model
    EMBEDDING_MODEL: str = "BAAI/bge-large-en-v1.5"
    VECTOR_DIM: int = 1024
    
    # Tenant Configuration
    TENANT_ID: str = "TECH_001"
    
    # Memory Management
    MAX_CONVERSATION_PAIRS: int = 20  # 20 Q&A pairs = 40 messages
    CONVERSATION_EXPIRY_DAYS: int = 30
    
    # RAG Configuration
    DEFAULT_CONTEXT_LIMIT: int = 10  # Increased from 5 for hybrid search
    DEFAULT_TEMPERATURE: float = 0.7
    MAX_TOKENS: int = 2048
    
    # Vector Search Configuration
    SIMILARITY_THRESHOLD: float = 0.1  # Minimum similarity score
    MAX_QUERY_VARIATIONS: int = 3  # Maximum query variations to try
    
    # Hybrid Search Configuration
    VECTOR_WEIGHT: float = 0.7  # Weight for vector search in hybrid
    BM25_WEIGHT: float = 0.3   # Weight for BM25 search in hybrid
    RRF_K: int = 60            # Reciprocal Rank Fusion constant
    
    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = 100
    RATE_LIMIT_PER_HOUR: int = 1000
    
    # CORS
    CORS_ORIGINS: list = ["*"]
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"  # Ignore extra fields in .env


# Global settings instance
settings = Settings()
