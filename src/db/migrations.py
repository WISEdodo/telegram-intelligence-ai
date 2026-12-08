"""
src/db/migrations.py
----------------------
Applies database schema migrations in order.

Design: we use plain SQL strings in a list instead of a full migration
framework (Alembic). This keeps the project simple at this stage.

Each migration is idempotent — safe to run many times without errors
(uses CREATE TABLE IF NOT EXISTS, ADD COLUMN IF NOT EXISTS, etc.).

Usage:
    uv run python -m src.db.migrations
    → prints which migrations ran and which were already applied.
"""

import logging

from src.db.session import db_connection

logger = logging.getLogger(__name__)

# ── Migration list ─────────────────────────────────────────────────────────────
# Add new items to the END of this list — never change existing entries.
MIGRATIONS: list[tuple[str, str]] = [

    # ── 001: schema_version tracker ──────────────────────────────────────────
    (
        "001_schema_version",
        """
        CREATE TABLE IF NOT EXISTS schema_version (
            id          SERIAL PRIMARY KEY,
            name        TEXT    NOT NULL UNIQUE,
            applied_at  TIMESTAMPTZ DEFAULT NOW()
        );
        """,
    ),

    # ── 002: raw messages ─────────────────────────────────────────────────────
    (
        "002_messages_raw",
        """
        CREATE TABLE IF NOT EXISTS messages_raw (
            id          SERIAL PRIMARY KEY,
            message_id  BIGINT  NOT NULL,
            source      TEXT    NOT NULL,
            text        TEXT,
            date        TIMESTAMPTZ,
            views       INT     DEFAULT 0,
            forwards    INT     DEFAULT 0,
            reply_to    BIGINT,
            created_at  TIMESTAMPTZ DEFAULT NOW(),
            UNIQUE (source, message_id)
        );
        CREATE INDEX IF NOT EXISTS idx_raw_source ON messages_raw(source);
        CREATE INDEX IF NOT EXISTS idx_raw_date   ON messages_raw(date DESC);
        """,
    ),

    # ── 003: clean messages ───────────────────────────────────────────────────
    (
        "003_messages_clean",
        """
        CREATE TABLE IF NOT EXISTS messages_clean (
            id          SERIAL PRIMARY KEY,
            raw_id      BIGINT  NOT NULL REFERENCES messages_raw(id) ON DELETE CASCADE,
            source      TEXT    NOT NULL,
            text        TEXT    NOT NULL,
            date        TIMESTAMPTZ,
            views       INT     DEFAULT 0,
            forwards    INT     DEFAULT 0,
            reply_to    BIGINT,
            score       FLOAT   DEFAULT 0.0,
            created_at  TIMESTAMPTZ DEFAULT NOW(),
            UNIQUE (raw_id)
        );
        CREATE INDEX IF NOT EXISTS idx_clean_source ON messages_clean(source);
        CREATE INDEX IF NOT EXISTS idx_clean_score  ON messages_clean(score DESC);
        """,
    ),

    # ── 004: digests ──────────────────────────────────────────────────────────
    (
        "004_digests",
        """
        CREATE TABLE IF NOT EXISTS digests (
            id          SERIAL PRIMARY KEY,
            source      TEXT    NOT NULL,
            body        TEXT    NOT NULL,
            message_ids BIGINT[],           -- array of raw message IDs included
            sent_at     TIMESTAMPTZ,        -- NULL until actually delivered
            created_at  TIMESTAMPTZ DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_digests_source ON digests(source);
        """,
    ),
       # ── 005: add intelligence fields to messages_clean 
    (
        "005_clean_intelligence_fields",
        """
        ALTER TABLE messages_clean
            ADD COLUMN IF NOT EXISTS summary TEXT,
            ADD COLUMN IF NOT EXISTS guardrail_passed BOOLEAN DEFAULT TRUE,
            ADD COLUMN IF NOT EXISTS novel_entities TEXT[];
        """,
    ),
        # ── 006: dynamic application config ─────────────────────────────────────
    (
        "006_app_config",
        """
        CREATE TABLE IF NOT EXISTS app_config (
            id                  INT PRIMARY KEY DEFAULT 1,
            telegram_sources    TEXT[]  NOT NULL DEFAULT ARRAY[]::TEXT[],
            whatsapp_recipients TEXT[]  NOT NULL DEFAULT ARRAY[]::TEXT[],
            min_importance      FLOAT   NOT NULL DEFAULT 0.0,
            updated_at          TIMESTAMPTZ DEFAULT NOW()
        );
        """,
    ),
    # ── 007: dynamic WhatsApp & Telegram API credentials ──────────────────────
    (
        "007_app_config_credentials",
        """
        ALTER TABLE app_config
            ADD COLUMN IF NOT EXISTS whatsapp_access_token    TEXT DEFAULT '',
            ADD COLUMN IF NOT EXISTS whatsapp_phone_number_id TEXT DEFAULT '',
            ADD COLUMN IF NOT EXISTS whatsapp_api_version     TEXT DEFAULT 'v19.0',
            ADD COLUMN IF NOT EXISTS telegram_api_id          BIGINT DEFAULT 0,
            ADD COLUMN IF NOT EXISTS telegram_api_hash        TEXT DEFAULT '',
            ADD COLUMN IF NOT EXISTS telegram_phone           TEXT DEFAULT '',
            ADD COLUMN IF NOT EXISTS telegram_session_string  TEXT DEFAULT '';
        """,
    ),
]


# ── Runner ────────────────────────────────────────────────────────────────────

def run_migrations() -> None:
    """
    Apply all pending migrations in order.
    Already-applied migrations are skipped (idempotent).
    """
    with db_connection() as conn:
        with conn.cursor() as cur:

            # Make sure the tracker table exists first (it's migration 001)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS schema_version (
                    id         SERIAL PRIMARY KEY,
                    name       TEXT NOT NULL UNIQUE,
                    applied_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            conn.commit()

            for name, sql in MIGRATIONS:
                # Check if already applied
                cur.execute(
                    "SELECT 1 FROM schema_version WHERE name = %s", (name,)
                )
                if cur.fetchone():
                    logger.debug(f"  skip  {name} (already applied)")
                    continue

                # Apply it
                logger.info(f"  apply {name} …")
                cur.execute(sql)
                cur.execute(
                    "INSERT INTO schema_version (name) VALUES (%s)", (name,)
                )
                conn.commit()
                logger.info(f"  ✅    {name} applied")

    logger.info("All migrations up to date ✅")


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    logger.info("Running database migrations …")
    try:
        run_migrations()
    except Exception as exc:
        logger.error(f"Migration failed: {exc}")
        sys.exit(1)
