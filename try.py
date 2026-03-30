import psycopg2

DB_URL = "postgresql://postgres:postgres@127.0.0.1:5433/ragdb"

# First, drop existing tables
drop_sql = """
DROP TABLE IF EXISTS capabilities_embeddings CASCADE;
DROP TABLE IF EXISTS chat_short_term_memory CASCADE;
"""

# Create tables with correct schema
create_sql = """
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Capabilities Embeddings Table (RAG Knowledge Base)
CREATE TABLE capabilities_embeddings (
    id              UUID PRIMARY KEY,
    tenantId        VARCHAR(64) NOT NULL,
    document_name   TEXT NOT NULL,
    section_title   TEXT,
    block_type      VARCHAR(32) NOT NULL,
    content         TEXT NOT NULL,
    embedding       VECTOR(1024) NOT NULL,
    page_number     INTEGER,
    metadata        JSONB,
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT now()
);

-- Create indexes for performance
CREATE INDEX idx_cap_embeddings_vector
ON capabilities_embeddings
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

CREATE INDEX idx_cap_embeddings_tenant
ON capabilities_embeddings (tenantId);

CREATE INDEX idx_cap_embeddings_document
ON capabilities_embeddings (document_name);

-- Chat Short Term Memory Table (Conversations)
CREATE TABLE chat_short_term_memory (
    conversation_id    UUID PRIMARY KEY,
    employeeID         VARCHAR(64) NOT NULL,
    tenantId           VARCHAR(64) NOT NULL,
    messages           JSONB NOT NULL,
    summary            TEXT,
    created_at         TIMESTAMP WITH TIME ZONE DEFAULT now(),
    last_updated       TIMESTAMP WITH TIME ZONE DEFAULT now(),
    expires_at         TIMESTAMP WITH TIME ZONE NOT NULL
);

CREATE INDEX idx_chat_memory_employee
ON chat_short_term_memory (employeeID, tenantId);

CREATE INDEX idx_chat_memory_expires
ON chat_short_term_memory (expires_at);
"""

try:
    conn = psycopg2.connect(DB_URL)
    conn.autocommit = True
    cur = conn.cursor()

    print("✅ Connected to PostgreSQL (Docker)")
    
    print("\n🔄 Dropping existing tables...")
    cur.execute(drop_sql)
    print("   ✅ Tables dropped")
    
    print("\n🔄 Creating tables with correct schema...")
    cur.execute(create_sql)
    print("   ✅ Tables created with VECTOR(1024) type")
    print("   ✅ Indexes created for performance")

    print("\n🎉 Database setup complete!\n")
    print("Next steps:")
    print("  1. Run: python ingestion/main2.py")
    print("  2. Start your chatbot server")

    cur.close()
    conn.close()

except Exception as e:
    print("❌ Error:", e)
