import os
import uuid
import re
import psycopg2

from pgvector.psycopg2 import register_vector
from psycopg2.extras import Json
from sentence_transformers import SentenceTransformer
from unstructured.partition.pdf import partition_pdf

# =====================================================
# CONFIG
# =====================================================

PDF_DIR = r"D:\ONIFIED-AI\MCP Server\Basic ChatBot\Know"
DATABASE_URL = ""

TENANT_ID = "TRIDENT_001"

EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
VECTOR_DIM = 1024

# =====================================================
# UTILITIES
# =====================================================

def clean_text(text: str) -> str:
    """Remove characters Postgres cannot store"""
    if not text:
        return text
    return text.replace("\x00", "").strip()

def detect_block_type(text: str) -> str:
    if "|" in text and "\n" in text:
        return "table"

    if re.search(r"[{}();<>]|CREATE TABLE|SELECT |INSERT |UPDATE |DELETE |public class|def ", text):
        return "code"

    if re.search(r"^\s*[-•*]\s+", text, re.MULTILINE):
        return "list"

    if text.startswith("{") and text.endswith("}"):
        return "schema"

    return "paragraph"

# =====================================================
# PDF EXTRACTION
# =====================================================

def extract_blocks(pdf_path: str):
    elements = partition_pdf(pdf_path)
    blocks = []

    for el in elements:
        text = clean_text(str(el))

        if len(text) < 40:
            continue

        blocks.append({
            "content": text,
            "block_type": detect_block_type(text),
            "page_number": getattr(el.metadata, "page_number", None)
        })

    return blocks

# =====================================================
# MAIN INGESTION
# =====================================================

def main():
    print("🔹 Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("🔹 Connecting to database...")
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    cur = conn.cursor()

    for file in os.listdir(PDF_DIR):
        if not file.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(PDF_DIR, file)
        print(f"\n📄 Processing: {file}")

        blocks = extract_blocks(pdf_path)
        print(f"   → Extracted {len(blocks)} blocks")

        for block in blocks:
            embedding = model.encode(
                block["content"],
                normalize_embeddings=True
            ).tolist()

            if len(embedding) != VECTOR_DIM:
                raise ValueError("Embedding dimension mismatch")

            cur.execute(
                """
                INSERT INTO capabilities_embeddings (
                    id,
                    tenantId,
                    document_name,
                    section_title,
                    block_type,
                    content,
                    embedding,
                    page_number,
                    metadata
                )
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    str(uuid.uuid4()),
                    TENANT_ID,
                    file,
                    None,
                    block["block_type"],
                    block["content"],
                    embedding,
                    block["page_number"],
                    Json({})
                )
            )

        conn.commit()
        print(f"   ✅ Inserted blocks from {file}")

    cur.close()
    conn.close()
    print("\n🎉 Ingestion complete.")

# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
