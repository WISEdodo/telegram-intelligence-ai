"""
src/db/models.py
-----------------
Dataclass-based models representing every table in the database.

Why dataclasses instead of SQLAlchemy ORM?
  - Zero dependency on SQLAlchemy (we use raw psycopg2 for simplicity)
  - Easy to construct, compare, and serialize
  - Can be upgraded to SQLModel/SQLAlchemy later with minimal changes

Tables:
  messages_raw   — raw Telegram messages as fetched
  messages_clean — after text cleaning / dedup
  digests        — generated digest records sent via WhatsApp
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Optional


# ── messages_raw ──────────────────────────────────────────────────────────────

@dataclass
class RawMessage:
    """
    Mirrors the messages_raw table.
    This is the first landing zone for every Telegram message we fetch.
    """
    message_id: int                          # Telegram's own message ID
    source:     str                          # channel username e.g. "@channel"
    text:       str                          # raw message text
    date:       str                          # ISO-8601 string from Telethon

    views:      int = 0
    forwards:   int = 0
    reply_to:   Optional[int] = None         # message_id of the parent, or None

    # Set by the DB on insert — not provided by the caller
    id:         Optional[int] = None         # SERIAL PK
    created_at: Optional[datetime.datetime] = None


# ── messages_clean ────────────────────────────────────────────────────────────

@dataclass
class CleanMessage:
    """
    Mirrors the messages_clean table.
    Populated by the data-cleaning and intelligence pipeline.
    """
    raw_id:     int                          # FK → messages_raw.id
    source:     str
    text:       str                          # cleaned, stripped text
    date:       str

    views:      int = 0
    forwards:   int = 0
    reply_to:   Optional[int] = None

    # ── AI Intelligence Outputs ──────────────────────────────────────────────
    score:            float = 0.0            # 1 to 5 importance rating
    summary:          Optional[str] = None   # factual 1-2 sentence summary
    guardrail_passed: bool = True            # False if novel entities detected
    novel_entities:   list[str] = field(default_factory=list)

    id:         Optional[int] = None
    created_at: Optional[datetime.datetime] = None


# ── digests ───────────────────────────────────────────────────────────────────

@dataclass
class Digest:
    """
    Mirrors the digests table.
    One row per generated-and-sent digest.
    """
    source:    str                           # channel the digest covers
    body:      str                           # the full digest text
    sent_at:   Optional[str] = None          # ISO-8601, set when actually delivered

    # Which raw message IDs were included in this digest
    message_ids: list[int] = field(default_factory=list)

    id:         Optional[int] = None
    created_at: Optional[datetime.datetime] = None
