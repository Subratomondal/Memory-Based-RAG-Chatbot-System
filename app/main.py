"""
Professional Memory-Based RAG Chatbot - Main Application
"""

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import uvicorn
import os

from app.config import settings
from app.db.connection import init_db_pool, close_db_pool
from app.utils.logger import log_info, log_error

# Import API routers
from app.api import auth, chat, conversations, knowledge


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager
    Handles startup and shutdown events
    """
    # Startup
    log_info("🚀 Starting application...")
    log_info(f"Application: {settings.APP_NAME} v{settings.APP_VERSION}")
    
    # Initialize database connection pool
    init_db_pool()
    
    # Initialize BM25 index for hybrid search
    log_info("🔍 Initializing hybrid search components...")
    from app.core.hybrid_search import initialize_bm25_index
    try:
        initialize_bm25_index()
        log_info("✅ Hybrid search initialized successfully")
    except Exception as e:
        log_error(f"⚠️ Failed to initialize hybrid search: {str(e)}")
        log_info("   Falling back to vector-only search")
    
    log_info("✅ Application started successfully")
    
    yield
    
    # Shutdown
    log_info("🔒 Shutting down application...")
    close_db_pool()
    log_info("👋 Application shutdown complete")


# Create FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Professional Memory-Based RAG Chatbot with 20-pair conversation limit",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions"""
    log_error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "Internal server error",
            "error": str(exc) if settings.DEBUG else "An unexpected error occurred"
        }
    )


# Include API routers
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(conversations.router)
app.include_router(knowledge.router)


# Serve frontend
frontend_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_path):
    @app.get("/ui")
    async def serve_ui():
        """Serve the chat UI"""
        return FileResponse(os.path.join(frontend_path, "index2.html"))

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint - API information"""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "docs": "/docs",
        "redoc": "/redoc",
        "ui": "/ui"
    }


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION
    }


# Main entry point
if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )
