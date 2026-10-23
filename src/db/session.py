"""
src/db/session.py
------------------
Creates and manages psycopg2 database connections.

Design decisions:
  - Uses a simple connection pool (ThreadedConnectionPool) so multiple
    threads (e.g. Celery workers) don't all open their own sockets.
  - Pool size is small (1–5) — fine for a single-node deployment.
  - All callers use the get_conn() / release_conn() context or the
    db_connection() context manager to ensure connections are returned
    to the pool, not left open.

Usage:
    from src.db.session import db_connection

    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
"""

import logging
from contextlib import contextmanager

import psycopg2
from psycopg2 import pool as pg_pool

from src.utils.config import settings

logger = logging.getLogger(__name__)

# ── Connection pool (created once at import time) ─────────────────────────────
# minconn=1: always keep one connection ready
# maxconn=5: never open more than 5 simultaneous connections
_pool: pg_pool.ThreadedConnectionPool | None = None


def _get_pool() -> pg_pool.ThreadedConnectionPool:
    """
    Lazily create the connection pool on first use.
    This avoids connecting to Postgres at import time (useful during testing).
    """
    global _pool
    if _pool is None or _pool.closed:
        logger.info(
            f"Creating Postgres connection pool → "
            f"{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
        )
        _pool = pg_pool.ThreadedConnectionPool(
            minconn=1,
            maxconn=5,
            dsn=settings.database_url,
        )
        logger.info("Connection pool ready ✅")
    return _pool


@contextmanager
def db_connection():
    """
    Context manager that borrows a connection from the pool,
    yields it to the caller, then returns it — even if an exception occurs.

    Example:
        with db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT now()")
    """
    conn = None
    pool = _get_pool()
    try:
        conn = pool.getconn()
        yield conn
    except Exception:
        # Roll back any partial transaction on error
        if conn:
            conn.rollback()
        raise
    finally:
        if conn:
            pool.putconn(conn)


def close_pool():
    """
    Shut down the pool gracefully.
    Call this on application shutdown (SIGTERM handler, lifespan event, etc.).
    """
    global _pool
    if _pool and not _pool.closed:
        _pool.closeall()
        logger.info("Postgres connection pool closed")
    _pool = None
