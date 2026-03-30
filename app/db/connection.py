"""
Database connection pool management
"""

import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor
from pgvector.psycopg2 import register_vector
from contextlib import contextmanager
from app.config import settings
from app.utils.logger import log_info, log_error

# Connection pool
connection_pool = None


def init_db_pool():
    """Initialize database connection pool"""
    global connection_pool
    
    try:
        connection_pool = psycopg2.pool.ThreadedConnectionPool(
            minconn=1,
            maxconn=settings.DB_POOL_SIZE,
            dsn=settings.DATABASE_URL
        )
        log_info("✅ Database connection pool initialized")
        return connection_pool
    except Exception as e:
        log_error(f"❌ Failed to create connection pool: {e}")
        raise


def close_db_pool():
    """Close database connection pool"""
    global connection_pool
    if connection_pool:
        connection_pool.closeall()
        log_info("🔒 Database connection pool closed")


@contextmanager
def get_db_connection():
    """Get database connection from pool"""
    conn = None
    try:
        conn = connection_pool.getconn()
        register_vector(conn)
        yield conn
        conn.commit()
    except Exception as e:
        if conn:
            conn.rollback()
        log_error(f"Database error: {e}")
        raise
    finally:
        if conn:
            connection_pool.putconn(conn)


@contextmanager
def get_db_cursor(dict_cursor=True):
    """Get database cursor with automatic connection management"""
    with get_db_connection() as conn:
        cursor_factory = RealDictCursor if dict_cursor else None
        cursor = conn.cursor(cursor_factory=cursor_factory)
        try:
            yield cursor
        finally:
            cursor.close()
