# Test JWT Token Generation Script
# Use this to generate test JWT tokens for development

import jwt
import base64
from datetime import datetime, timedelta

# Match your .env JWT_SECRET_KEY
SECRET_BASE64 = "qaz581d9fb20ed04a3f5a9f4qwedfthyulfca9e838742b230e1ee159935poiuy"
SECRET_KEY = base64.b64decode(SECRET_BASE64)
ALGORITHM = "HS256"

def generate_test_token(employee_id: str, name: str = "Test User", hours_valid: int = 24):
    """Generate a test JWT token"""
    
    payload = {
        "employeeID": employee_id,
        "name": name,
        "email": f"{employee_id.lower()}@company.com",
        "role": "user",
        "iat": datetime.utcnow(),
        "exp": datetime.utcnow() + timedelta(hours=hours_valid)
    }
    
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token


if __name__ == "__main__":
    # Generate test tokens
    test_employees = [
        ("EMP001", "John Doe"),
        ("EMP002", "Jane Smith"),
        ("EMP003", "Bob Johnson")
    ]
    
    print("\n" + "="*70)
    print("TEST JWT TOKENS")
    print("="*70 + "\n")
    
    for emp_id, name in test_employees:
        token = generate_test_token(emp_id, name)
        print(f"Employee: {name} ({emp_id})")
        print(f"Token: {token}")
        print(f"Valid for: 24 hours")
        print("-" * 70 + "\n")
    
    print("Use these tokens in the Authorization header:")
    print('Authorization: Bearer <token>')
    print("="*70 + "\n")
