import os
import uuid
import re
import psycopg2

from pgvector.psycopg2 import register_vector
from psycopg2.extras import Json
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from unstructured.partition.pdf import partition_pdf

# =====================================================
# CONFIG
# =====================================================

PDF_DIR = r"D:\Basic ChatBot\Basic ChatBot\Knowledgebase"
DATABASE_URL = "postgresql://postgres:postgres@127.0.0.1:5433/ragdb"

TENANT_ID = "TECH_001"

EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
VECTOR_DIM = 1024

MAX_TOKENS = 700
OVERLAP = 100
MIN_CHARS = 40

ANAPHORA_PATTERN = re.compile(
    r"\b(the above|the following|this section|these items)\b",
    re.IGNORECASE
)

# =====================================================
# UTILITIES
# =====================================================

def clean_text(text: str) -> str:
    return text.replace("\x00", "").strip()

def detect_block_type(text: str) -> str:
    if "|" in text and "\n" in text:
        return "table"
    if re.search(r"(CREATE TABLE|SELECT |INSERT |UPDATE |DELETE |def |class )", text):
        return "code"
    if re.search(r"^\s*[-•*]\s+", text, re.MULTILINE):
        return "list"
    if text.startswith("{") and text.endswith("}"):
        return "schema"
    return "paragraph"

def is_heading(text: str) -> bool:
    if len(text) >= 120:
        return False
    if text.isupper():
        return True
    if re.match(r"^\d+(\.\d+)*\s+.+", text):
        return True
    return False

# =====================================================
# TOKEN CHUNKING
# =====================================================

def chunk_by_tokens(text: str, tokenizer):
    tokens = tokenizer.encode(text)
    chunks = []

    step = MAX_TOKENS - OVERLAP

    for i in range(0, len(tokens), step):
        token_chunk = tokens[i:i + MAX_TOKENS]
        chunks.append(tokenizer.decode(token_chunk))

    return chunks

# =====================================================
# PDF → SECTION-AWARE EXTRACTION
# =====================================================

def extract_sections(pdf_path: str):
    elements = partition_pdf(pdf_path)
    sections = []

    current_section = {
        "title": None,
        "blocks": []
    }

    for el in elements:
        text = clean_text(str(el))

        if len(text) < MIN_CHARS:
            continue

        if is_heading(text):
            if current_section["blocks"]:
                sections.append(current_section)

            current_section = {
                "title": text,
                "blocks": []
            }
            continue

        current_section["blocks"].append({
            "content": text,
            "block_type": detect_block_type(text),
            "page_number": getattr(el.metadata, "page_number", None),
            "has_anaphora": bool(ANAPHORA_PATTERN.search(text))
        })

    if current_section["blocks"]:
        sections.append(current_section)

    return sections

# =====================================================
# MAIN INGESTION
# =====================================================

def main():
    print("🔹 Loading embedding + tokenizer...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

    print("🔹 Connecting to database...")
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    cur = conn.cursor()

    for file in os.listdir(PDF_DIR):
        if not file.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(PDF_DIR, file)
        print(f"\n📄 Processing: {file}")

        sections = extract_sections(pdf_path)

        for section in sections:
            section_text = "\n\n".join(b["content"] for b in section["blocks"])

            chunks = chunk_by_tokens(section_text, tokenizer)

            for chunk in chunks:
                embedding = model.encode(
                    chunk,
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
                        section["title"],
                        "section",
                        chunk,
                        embedding,
                        None,
                        Json({
                            "source": "pdf",
                            "section_scoped": True,
                            "contains_reference": bool(ANAPHORA_PATTERN.search(chunk))
                        })
                    )
                )

        conn.commit()
        print(f"   ✅ Inserted sections from {file}")

    cur.close()
    conn.close()
    print("\n🎉 Ingestion complete.")

# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()