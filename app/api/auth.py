"""
Authentication API Routes
"""

from fastapi import APIRouter, HTTPException, status
from app.schemas.auth import TokenValidateRequest, TokenValidateResponse, UserInfo
from app.core.auth import decode_jwt_token
from datetime import datetime

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/validate", response_model=TokenValidateResponse)
async def validate_token(request: TokenValidateRequest):
    """
    Validate JWT token and extract user information
    
    Args:
        request: Token validation request
        
    Returns:
        Token validation response with user info
    """
    try:
        payload = decode_jwt_token(request.token)
        
        # Extract expiration time if available
        expires_at = None
        if 'exp' in payload:
            expires_at = datetime.fromtimestamp(payload['exp']).isoformat()
        
        return TokenValidateResponse(
            valid=True,
            employeeID=payload.get('employeeID'),
            name=payload.get('name'),
            email=payload.get('email'),
            expiresAt=expires_at
        )
    
    except HTTPException:
        return TokenValidateResponse(
            valid=False,
            employeeID=None,
            name=None,
            email=None,
            expiresAt=None
        )
