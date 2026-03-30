import psycopg2
from psycopg2.extras import RealDictCursor

DB_URL = "postgresql://postgres:postgres@127.0.0.1:5433/ragdb"

try:
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor(cursor_factory=RealDictCursor)
    
    print("=" * 80)
    print("📊 CHECKING capabilities_embeddings TABLE")
    print("=" * 80)
    
    # Check total count
    cur.execute("SELECT COUNT(*) as total FROM capabilities_embeddings")
    total = cur.fetchone()['total']
    print(f"\n✅ Total rows: {total}")
    
    if total == 0:
        print("\n❌ NO DATA IN TABLE!")
        print("\n💡 This is why your chatbot can't find anything.")
        print("   You need to run the ingestion script:")
        print("   → python ingestion/main2.py")
        conn.close()
        exit()
    
    # Check by tenant
    cur.execute("""
        SELECT tenantId, COUNT(*) as count 
        FROM capabilities_embeddings 
        GROUP BY tenantId
    """)
    tenants = cur.fetchall()
    print(f"\n📋 By Tenant:")
    for tenant in tenants:
        print(f"   • {tenant['tenantid']}: {tenant['count']} chunks")
    
    # Check by document
    cur.execute("""
        SELECT document_name, COUNT(*) as count 
        FROM capabilities_embeddings 
        GROUP BY document_name 
        ORDER BY count DESC
    """)
    docs = cur.fetchall()
    print(f"\n📄 By Document:")
    for doc in docs:
        print(f"   • {doc['document_name']}: {doc['count']} chunks")
    
    # Check by block type
    cur.execute("""
        SELECT block_type, COUNT(*) as count 
        FROM capabilities_embeddings 
        GROUP BY block_type
    """)
    blocks = cur.fetchall()
    print(f"\n📦 By Block Type:")
    for block in blocks:
        print(f"   • {block['block_type']}: {block['count']} chunks")
    
    # Sample some content
    cur.execute("""
        SELECT document_name, section_title, block_type, 
               LEFT(content, 100) as content_preview,
               created_at
        FROM capabilities_embeddings 
        LIMIT 5
    """)
    samples = cur.fetchall()
    print(f"\n📝 Sample Content (first 5 rows):")
    for i, sample in enumerate(samples, 1):
        print(f"\n   [{i}] Document: {sample['document_name']}")
        print(f"       Section: {sample['section_title'] or 'N/A'}")
        print(f"       Type: {sample['block_type']}")
        print(f"       Preview: {sample['content_preview']}...")
        print(f"       Created: {sample['created_at']}")
    
    # Check embedding dimension
    cur.execute("""
        SELECT vector_dims(embedding) as dims 
        FROM capabilities_embeddings 
        LIMIT 1
    """)
    result = cur.fetchone()
    if result:
        print(f"\n🔢 Embedding Dimension: {result['dims']}")
    
    print("\n" + "=" * 80)
    
    cur.close()
    conn.close()
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
