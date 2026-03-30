# Professional Memory-Based RAG Chatbot

A world-class enterprise RAG chatbot with intelligent memory management, supporting 20 conversation pairs with automatic summarization, 30-day conversation expiry, and JWT-based authentication.

## 🌟 Features

- **Intelligent Memory Management**: Keeps last 20 Q&A pairs (40 messages) with automatic summarization
- **30-Day Conversation Expiry**: Conversations expire 30 days after last update
- **RAG (Retrieval-Augmented Generation)**: Context-aware responses using knowledge base
- **JWT Authentication**: Secure authentication with HS256
- **Multi-Tenant Support**: Isolated conversations by tenant and employee
- **Gemini 2.0 Flash**: Powered by Google's latest AI model
- **Vector Search**: pgvector-based semantic search with 1024-dim embeddings

## 📋 Prerequisites

- Python 3.9+
- PostgreSQL with pgvector extension
- Google API Key (Gemini)
- JWT Secret Key

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Create `.env` file with:

```env
GOOGLE_API_KEY=your_google_api_key
JWT_SECRET_KEY=your_jwt_secret_key
```

### 3. Run the Application

```bash
# Development mode
python run.py

# Or with uvicorn directly
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Access the API

- **API Documentation**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

## 📚 API Endpoints

### Authentication
- `POST /api/auth/validate` - Validate JWT token

### Chat
- `POST /api/chat` - Send message and get AI response

### Conversations
- `GET /api/conversations` - List all user conversations
- `GET /api/conversations/{id}` - Get conversation details
- `DELETE /api/conversations/{id}` - Delete conversation

### Knowledge Base
- `POST /api/knowledge/search` - Search knowledge base
- `GET /api/knowledge/documents` - List all documents
- `GET /api/knowledge/stats` - Get knowledge base statistics

## 🔧 Configuration

Edit [app/config.py](app/config.py) to customize:

- `MAX_CONVERSATION_PAIRS`: Maximum conversation pairs (default: 20)
- `CONVERSATION_EXPIRY_DAYS`: Days until conversation expires (default: 30)
- `DEFAULT_CONTEXT_LIMIT`: Number of RAG context documents (default: 5)
- `DEFAULT_TEMPERATURE`: LLM temperature (default: 0.7)

## 📖 Usage Example

### 1. Validate JWT Token

```bash
curl -X POST "http://localhost:8000/api/auth/validate" \
  -H "Content-Type: application/json" \
  -d '{"token": "your_jwt_token"}'
```

### 2. Start a Chat

```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Authorization: Bearer your_jwt_token" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "How do I integrate the payment gateway?",
    "context_limit": 5,
    "temperature": 0.7
  }'
```

### 3. List Conversations

```bash
curl -X GET "http://localhost:8000/api/conversations" \
  -H "Authorization: Bearer your_jwt_token"
```

## 🏗️ Project Structure

```
app/
├── api/              # API route handlers
│   ├── auth.py
│   ├── chat.py
│   ├── conversations.py
│   └── knowledge.py
├── core/             # Core business logic
│   ├── auth.py
│   ├── memory_manager.py
│   ├── rag_engine.py
│   ├── summarizer.py
│   └── vector_search.py
├── db/               # Database layer
│   ├── connection.py
│   ├── models.py
│   └── queries.py
├── llm/              # LLM integration
│   ├── gemini_client.py
│   └── prompts.py
├── middleware/       # FastAPI middleware
│   └── auth_middleware.py
├── schemas/          # Pydantic models
│   ├── auth.py
│   ├── chat.py
│   ├── conversation.py
│   └── knowledge.py
├── utils/            # Utilities
│   └── logger.py
├── config.py         # Configuration
└── main.py           # FastAPI application
```

## 🧠 Memory Management

The chatbot implements intelligent memory management:

1. **First 40 messages**: Stored directly
2. **After 40 messages**: 
   - Summarizes messages 1-30
   - Keeps messages 31-40
   - Stores summary separately
3. **Every new message**: Updates `expires_at` to 30 days from now

## 🔒 Security

- JWT token validation on every protected endpoint
- Base64-decoded secret key (matches Java implementation)
- Employee-level data isolation
- Tenant-level data partitioning

## 🗃️ Database Schema

### chat_short_term_memory
- Stores conversation history
- JSONB messages field for flexibility
- Automatic expiry tracking

### capabilities_embeddings
- Vector embeddings for RAG
- pgvector integration
- Indexed for fast similarity search

## 📈 Performance

- Connection pooling for database
- Lazy loading of embedding model
- Efficient vector search with ivfflat index
- Response time target: < 2 seconds

## 🛠️ Development

```bash
# Install dev dependencies
pip install -r requirements.txt

# Run with auto-reload
python run.py
```

## 📝 License

Proprietary - All rights reserved

## 👥 Support

For support, contact your system administrator.
