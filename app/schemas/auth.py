"""
Authentication Schemas
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class TokenValidateRequest(BaseModel):
    """Token validation request"""
    token: str = Field(..., description="JWT token to validate")


class TokenValidateResponse(BaseModel):
    """Token validation response"""
    valid: bool = Field(..., description="Whether token is valid")
    employeeID: Optional[str] = Field(None, description="Employee ID from token")
    name: Optional[str] = Field(None, description="Employee name")
    email: Optional[str] = Field(None, description="Employee email")
    expiresAt: Optional[str] = Field(None, description="Token expiration time")


class UserInfo(BaseModel):
    """User information from JWT"""
    employeeID: str
    name: Optional[str] = None
    email: Optional[str] = None
    role: Optional[str] = None
