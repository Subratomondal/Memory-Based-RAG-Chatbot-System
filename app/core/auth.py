"""
JWT Authentication Utilities
"""

from typing import Dict, Any
import jwt
from jwt.exceptions import InvalidTokenError
import base64
from fastapi import HTTPException, status
from app.config import settings
from app.utils.logger import log_error, log_info


def get_secret_key() -> bytes:
    """Get decoded JWT secret key"""
    try:
        # Try base64 decode (matches Java implementation)
        return base64.b64decode(settings.JWT_SECRET_KEY)
    except Exception:
        # If not base64, use as-is
        return settings.JWT_SECRET_KEY.encode()


def decode_jwt_token(token: str) -> Dict[str, Any]:
    """
    Decode and validate JWT token
    
    Args:
        token: JWT token string
        
    Returns:
        Decoded token payload
        
    Raises:
        HTTPException: If token is invalid
    """
    try:
        secret_key = get_secret_key()
        payload = jwt.decode(
            token,
            secret_key,
            algorithms=[settings.JWT_ALGORITHM]
        )
        log_info(f"Token validated for employee: {payload.get('employeeID', 'unknown')}")
        return payload
    
    except jwt.ExpiredSignatureError:
        log_error("Token has expired")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    except jwt.InvalidTokenError as e:
        log_error(f"Invalid token: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    except Exception as e:
        log_error(f"Token validation failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed",
            headers={"WWW-Authenticate": "Bearer"}
        )


def extract_employee_id(token_payload: Dict[str, Any]) -> str:
    """
    Extract employeeID from token payload
    
    Args:
        token_payload: Decoded JWT payload
        
    Returns:
        Employee ID
        
    Raises:
        HTTPException: If employeeID not found
    """
    employee_id = token_payload.get("employeeID")
    
    if not employee_id:
        log_error("employeeID not found in token")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token: employeeID not found"
        )
    
    return employee_id


def validate_token_and_get_employee_id(token: str) -> str:
    """
    Validate token and extract employee ID in one step
    
    Args:
        token: JWT token string
        
    Returns:
        Employee ID
    """
    payload = decode_jwt_token(token)
    return extract_employee_id(payload)
