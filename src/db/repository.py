"""
src/db/repository.py
---------------------
Data access layer — all SQL queries live here, nowhere else.

Design pattern: Repository
  Each table has its own class (RawMessageRepo, CleanMessageRepo, DigestRepo).
  All methods accept a psycopg2 connection so the caller controls
  transaction boundaries (commit / rollback happen outside).

Why not use an ORM here?
  psycopg2 + plain SQL is explicit, fast, and easy to understand.
  The queries are simple enough that an ORM would add complexity, not reduce it.

Usage:
    from src.db.session import db_connection
    from src.db.repository import RawMessageRepo

    with db_connection() as conn:
        repo = RawMessageRepo(conn)
        inserted = repo.upsert(msg_dict)
"""

from __future__ import annotations

import logging
from typing import Optional

import psycopg2.extensions

from src.db.models import RawMessage, CleanMessage, Digest

logger = logging.getLogger(__name__)

# Type alias for brevity
Conn = psycopg2.extensions.connection


# ── RawMessageRepo ────────────────────────────────────────────────────────────

class RawMessageRepo:
    """All queries for the messages_raw table."""

    def __init__(self, conn: Conn) -> None:
        self.conn = conn

    def upsert(self, msg: dict) -> bool:
        """
        Insert a message dict (as produced by TelegramIntelClient._to_dict).
        Returns True if a NEW row was inserted, False if it was a duplicate.

        ON CONFLICT DO NOTHING means re-running the sync is always safe —
        duplicates are silently skipped.
        """
        sql = """
            INSERT INTO messages_raw
                (message_id, source, text, date, views, forwards, reply_to)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (source, message_id) DO NOTHING;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (
                msg["message_id"],
                msg["source"],
                msg["text"],
                msg["date"],
                msg.get("views", 0),
                msg.get("forwards", 0),
                msg.get("reply_to"),
            ))
            return cur.rowcount == 1   # 1 = inserted, 0 = duplicate

    def upsert_many(self, messages: list[dict]) -> tuple[int, int]:
        """
        Bulk-insert a list of message dicts.
        Returns (inserted_count, skipped_count).

        Uses executemany for efficiency — one round-trip to Postgres.
        """
        if not messages:
            return 0, 0

        sql = """
            INSERT INTO messages_raw
                (message_id, source, text, date, views, forwards, reply_to)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (source, message_id) DO NOTHING;
        """
        rows = [
            (
                m["message_id"], m["source"], m["text"], m["date"],
                m.get("views", 0), m.get("forwards", 0), m.get("reply_to"),
            )
            for m in messages
        ]
        with self.conn.cursor() as cur:
            cur.executemany(sql, rows)
            inserted = cur.rowcount
        skipped = len(messages) - inserted
        return inserted, skipped

    def get_by_source(
        self, source: str, limit: int = 500, offset: int = 0
    ) -> list[RawMessage]:
        """Fetch messages for a channel, newest first."""
        sql = """
            SELECT id, message_id, source, text, date,
                   views, forwards, reply_to, created_at
            FROM   messages_raw
            WHERE  source = %s
            ORDER  BY date DESC
            LIMIT  %s OFFSET %s;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (source, limit, offset))
            rows = cur.fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_unprocessed(self, source: str, limit: int = 500) -> list[RawMessage]:
        """
        Return raw messages that have NOT yet been cleaned
        (i.e. no matching row in messages_clean).
        Used by the cleaning pipeline to find new work.
        """
        sql = """
            SELECT r.id, r.message_id, r.source, r.text, r.date,
                   r.views, r.forwards, r.reply_to, r.created_at
            FROM   messages_raw r
            LEFT   JOIN messages_clean c ON c.raw_id = r.id
            WHERE  r.source = %s
              AND  c.id IS NULL
            ORDER  BY r.date DESC
            LIMIT  %s;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (source, limit))
            rows = cur.fetchall()
        return [self._row_to_model(r) for r in rows]

    def count(self, source: Optional[str] = None) -> int:
        """Total rows in messages_raw, optionally filtered by source."""
        if source:
            sql = "SELECT COUNT(*) FROM messages_raw WHERE source = %s;"
            params: tuple = (source,)
        else:
            sql = "SELECT COUNT(*) FROM messages_raw;"
            params = ()
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()[0]  # type: ignore[index]

    @staticmethod
    def _row_to_model(row: tuple) -> RawMessage:
        id_, message_id, source, text, date, views, forwards, reply_to, created_at = row
        return RawMessage(
            id=id_, message_id=message_id, source=source,
            text=text or "", date=str(date),
            views=views or 0, forwards=forwards or 0,
            reply_to=reply_to, created_at=created_at,
        )


# ── CleanMessageRepo ──────────────────────────────────────────────────────────

class CleanMessageRepo:
    """All queries for the messages_clean table."""

    def __init__(self, conn: Conn) -> None:
        self.conn = conn

    def insert(self, msg: CleanMessage) -> Optional[int]:
        sql = """
            INSERT INTO messages_clean
                (raw_id, source, text, date, views, forwards, reply_to, 
                 score, summary, guardrail_passed, novel_entities)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (raw_id) DO NOTHING
            RETURNING id;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (
                msg.raw_id, msg.source, msg.text, msg.date,
                msg.views, msg.forwards, msg.reply_to, 
                msg.score, msg.summary, msg.guardrail_passed, msg.novel_entities,
            ))
            row = cur.fetchone()
        return row[0] if row else None

    def update_score(self, clean_id: int, score: float) -> None:
        """Update the importance score after ranking."""
        sql = "UPDATE messages_clean SET score = %s WHERE id = %s;"
        with self.conn.cursor() as cur:
            cur.execute(sql, (score, clean_id))

    def get_top(self, source: str, limit: int = 10) -> list[CleanMessage]:
        """Return the highest-scoring clean messages for a channel."""
        sql = """
            SELECT id, raw_id, source, text, date,
                   views, forwards, reply_to, score,
                   summary, guardrail_passed, novel_entities, created_at
            FROM   messages_clean
            WHERE  source = %s
            ORDER  BY score DESC, date DESC
            LIMIT  %s;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (source, limit))
            rows = cur.fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_recent(self, source: str, hours: int = 24, limit: int = 100) -> list[CleanMessage]:
        """Return messages from the last N hours — for digest generation."""
        sql = """
            SELECT id, raw_id, source, text, date,
                   views, forwards, reply_to, score,
                   summary, guardrail_passed, novel_entities, created_at
            FROM   messages_clean
            WHERE  source = %s
              AND  date >= NOW() - INTERVAL '%s hours'
            ORDER  BY score DESC
            LIMIT  %s;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (source, hours, limit))
            rows = cur.fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_all(self, limit: int = 1000) -> list[CleanMessage]:
        """Fetch all cleaned messages for indexing."""
        sql = """
            SELECT id, raw_id, source, text, date,
                   views, forwards, reply_to, score,
                   summary, guardrail_passed, novel_entities, created_at
            FROM   messages_clean
            ORDER  BY id ASC
            LIMIT  %s;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (limit,))
            rows = cur.fetchall()
        return [self._row_to_model(r) for r in rows]
        
            
    @staticmethod
    def _row_to_model(row: tuple) -> CleanMessage:
        (id_, raw_id, source, text, date, views, forwards, reply_to,
         score, summary, guardrail_passed, novel_entities, created_at) = row
        return CleanMessage(
            id=id_, raw_id=raw_id, source=source,
            text=text, date=str(date),
            views=views or 0, forwards=forwards or 0,
            reply_to=reply_to, score=score or 0.0,
            summary=summary,
            guardrail_passed=guardrail_passed if guardrail_passed is not None else True,
            novel_entities=list(novel_entities) if novel_entities else [],
            created_at=created_at,
        )


# ── DigestRepo ────────────────────────────────────────────────────────────────

class DigestRepo:
    """All queries for the digests table."""

    def __init__(self, conn: Conn) -> None:
        self.conn = conn

    def insert(self, digest: Digest) -> int:
        """
        Save a new digest and return its auto-generated id.
        sent_at is None until the delivery step confirms success.
        """
        sql = """
            INSERT INTO digests (source, body, message_ids, sent_at)
            VALUES (%s, %s, %s, %s)
            RETURNING id;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (
                digest.source,
                digest.body,
                digest.message_ids or [],
                digest.sent_at,
            ))
            return cur.fetchone()[0]  # type: ignore[index]

    def mark_sent(self, digest_id: int, sent_at: str) -> None:
        """
        Record the timestamp when a digest was successfully delivered.
        Call this after the WhatsApp API returns 200.
        """
        sql = "UPDATE digests SET sent_at = %s WHERE id = %s;"
        with self.conn.cursor() as cur:
            cur.execute(sql, (sent_at, digest_id))

    def get_latest(self, source: str) -> Optional[Digest]:
        """Return the most recently created digest for a channel."""
        sql = """
            SELECT id, source, body, message_ids, sent_at, created_at
            FROM   digests
            WHERE  source = %s
            ORDER  BY created_at DESC
            LIMIT  1;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (source,))
            row = cur.fetchone()
        return self._row_to_model(row) if row else None

    def list_unsent(self) -> list[Digest]:
        """Return all digests that have been generated but not yet delivered."""
        sql = """
            SELECT id, source, body, message_ids, sent_at, created_at
            FROM   digests
            WHERE  sent_at IS NULL
            ORDER  BY created_at;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_already_sent_message_ids(self, source: str) -> set[int]:
        """
        Return a set of all raw message IDs that have already been included
        in previously compiled digests for this channel.
        """
        sql = """
            SELECT unnest(message_ids)
            FROM   digests
            WHERE  source = %s;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (source,))
            rows = cur.fetchall()
        return {r[0] for r in rows if r[0] is not None}


    @staticmethod
    def _row_to_model(row: tuple) -> Digest:
        id_, source, body, message_ids, sent_at, created_at = row
        return Digest(
            id=id_, source=source, body=body,
            message_ids=list(message_ids or []),
            sent_at=str(sent_at) if sent_at else None,
            created_at=created_at,
        )


# ── ConfigRepo ────────────────────────────────────────────────────────────────

class ConfigRepo:
    """Stores and retrieves dynamic channel, WhatsApp, and Telegram settings (row id=1)."""

    def __init__(self, conn: Conn) -> None:
        self.conn = conn

    def get(self) -> Optional[dict]:
        sql = """
            SELECT telegram_sources, whatsapp_recipients, min_importance,
                   whatsapp_access_token, whatsapp_phone_number_id, whatsapp_api_version,
                   telegram_api_id, telegram_api_hash, telegram_phone, telegram_session_string,
                   updated_at
            FROM   app_config
            WHERE  id = 1;
        """
        with self.conn.cursor() as cur:
            cur.execute(sql)
            row = cur.fetchone()
        if not row:
            return None
        return {
            "telegram_sources": list(row[0] or []),
            "whatsapp_recipients": list(row[1] or []),
            "min_importance": float(row[2]),
            "whatsapp_access_token": row[3] or "",
            "whatsapp_phone_number_id": row[4] or "",
            "whatsapp_api_version": row[5] or "v19.0",
            "telegram_api_id": int(row[6] or 0),
            "telegram_api_hash": row[7] or "",
            "telegram_phone": row[8] or "",
            "telegram_session_string": row[9] or "",
            "updated_at": str(row[10]),
        }

    def save(
        self,
        telegram_sources: list[str],
        whatsapp_recipients: list[str],
        min_importance: float = 0.0,
        whatsapp_access_token: str = "",
        whatsapp_phone_number_id: str = "",
        whatsapp_api_version: str = "v19.0",
        telegram_api_id: int = 0,
        telegram_api_hash: str = "",
        telegram_phone: str = "",
    ) -> dict:
        sql = """
            INSERT INTO app_config (
                id, telegram_sources, whatsapp_recipients, min_importance,
                whatsapp_access_token, whatsapp_phone_number_id, whatsapp_api_version,
                telegram_api_id, telegram_api_hash, telegram_phone, updated_at
            )
            VALUES (1, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET
                telegram_sources         = EXCLUDED.telegram_sources,
                whatsapp_recipients      = EXCLUDED.whatsapp_recipients,
                min_importance           = EXCLUDED.min_importance,
                whatsapp_access_token    = EXCLUDED.whatsapp_access_token,
                whatsapp_phone_number_id = EXCLUDED.whatsapp_phone_number_id,
                whatsapp_api_version     = EXCLUDED.whatsapp_api_version,
                telegram_api_id          = EXCLUDED.telegram_api_id,
                telegram_api_hash        = EXCLUDED.telegram_api_hash,
                telegram_phone           = EXCLUDED.telegram_phone,
                updated_at               = NOW();
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (
                telegram_sources, whatsapp_recipients, min_importance,
                whatsapp_access_token, whatsapp_phone_number_id, whatsapp_api_version,
                telegram_api_id, telegram_api_hash, telegram_phone,
            ))
        return self.get()  # type: ignore[return-value]

    def save_telegram_session(self, session_string: str) -> None:
        sql = """
            INSERT INTO app_config (id, telegram_session_string, updated_at)
            VALUES (1, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET
                telegram_session_string = EXCLUDED.telegram_session_string,
                updated_at              = NOW();
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, (session_string,))