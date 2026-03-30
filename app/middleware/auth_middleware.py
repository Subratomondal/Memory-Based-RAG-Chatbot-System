"""
Authentication Middleware
"""

from typing import Dict, Any, Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from app.core.auth import decode_jwt_token, extract_employee_id

# HTTP Bearer token security
security = HTTPBearer()


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> Dict[str, Any]:
    """
    Get current authenticated user from JWT token
    
    Args:
        credentials: HTTP Bearer credentials
        
    Returns:
        User payload from JWT token
        
    Raises:
        HTTPException: If authentication fails
    """
    token = credentials.credentials
    payload = decode_jwt_token(token)
    return payload


async def get_current_employee_id(
    user: Dict[str, Any] = Depends(get_current_user)
) -> str:
    """
    Get current employee ID from authenticated user
    
    Args:
        user: User payload from JWT
        
    Returns:
        Employee ID
    """
    return extract_employee_id(user)


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(HTTPBearer(auto_error=False))
) -> Optional[Dict[str, Any]]:
    """
    Optional authentication - returns None if no token provided
    
    Args:
        credentials: Optional HTTP Bearer credentials
        
    Returns:
        User payload or None
    """
    if credentials is None:
        return None
    
    try:
        token = credentials.credentials
        return decode_jwt_token(token)
    except HTTPException:
        return None
