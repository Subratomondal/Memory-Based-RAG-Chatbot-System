"""
Streaming Response Handler for Real-time Text Generation
"""

import json
import asyncio
from typing import AsyncGenerator
from fastapi import Request
from fastapi.responses import StreamingResponse
from app.utils.logger import log_info


async def stream_response(text: str, delay: float = 0.03) -> AsyncGenerator[str, None]:
    """Stream text response word by word like ChatGPT"""
    words = text.split()
    
    for i, word in enumerate(words):
        chunk_data = {
            "content": word + " ",
            "done": False
        }
        
        yield f"data: {json.dumps(chunk_data)}\n\n"
        await asyncio.sleep(delay)
    
    # Send completion signal
    final_chunk = {
        "content": "",
        "done": True
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"


def create_streaming_response(text: str) -> StreamingResponse:
    """Create SSE streaming response"""
    return StreamingResponse(
        stream_response(text),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "*"
        }
    )