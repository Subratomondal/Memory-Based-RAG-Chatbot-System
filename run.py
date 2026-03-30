"""
Run the FastAPI application
"""

import uvicorn
from app.config import settings

if __name__ == "__main__":
    print(f"""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║   🤖 Professional Memory-Based RAG Chatbot                   ║
    ║                                                               ║
    ║   Version: {settings.APP_VERSION:<48} ║
    ║   Server:  http://{settings.HOST}:{settings.PORT:<42} ║
    ║                                                               ║
    ║   📚 API Docs: http://{settings.HOST}:{settings.PORT}/docs{' ' * 31} ║
    ║   📖 ReDoc:    http://{settings.HOST}:{settings.PORT}/redoc{' ' * 30} ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
        log_level="info"
    )
