"""
src/ingestion/sync.py
---------------------
Orchestration script: pull Telegram messages → store in Postgres.

What changed from v1:
  - Uses src.db (session pool + RawMessageRepo) instead of inline psycopg2
  - Uses run_migrations() so the table is always created on first run
  - Uses upsert_many() for a single efficient bulk insert per channel
  - Better logging — shows exactly what happened per channel

Run with:
    uv run python -m src.ingestion.sync
"""

import asyncio
import logging

from src.db import ConfigRepo, RawMessageRepo, db_connection, run_migrations
from src.ingestion.telegram_client import TelegramIntelClient
from src.utils.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def main():
    # ── 1. Ensure schema is up to date ────────────────────────────────────────
    logger.info("Running database migrations …")
    run_migrations()

    # ── 2. Connect to Telegram ─────────────────────────────────────────────────
    client = TelegramIntelClient()
    await client.connect()

    with db_connection() as conn:
       db_cfg = ConfigRepo(conn).get()
    # ── 3. Read channel list from .env or dynamically ─────────────────────────────────────────
    sources = (db_cfg or {}).get("telegram_sources") or settings.telegram_source_list
    if not sources:
        logger.warning("TELEGRAM_SOURCES is empty in .env — nothing to sync!")
        logger.warning("Add:  TELEGRAM_SOURCES=@channel1 @channel2")
        await client.disconnect()
        return

    # ── 4. Fetch → store, per channel ─────────────────────────────────────────
    total_new = 0
    total_skipped = 0

    for source in sources:
        logger.info(f"⬇️  Fetching from {source} …")
        messages = await client.fetch_history(source, limit=200)

        if not messages:
            logger.info(f"   No text messages returned from {source}")
            continue

        # Single connection per channel (returned to pool after the `with` block)
        with db_connection() as conn:
            repo = RawMessageRepo(conn)
            inserted, skipped = repo.upsert_many(messages)
            conn.commit()

        total_new += inserted
        total_skipped += skipped
        logger.info(
            f"   ✅ {inserted} new | {skipped} duplicate(s) skipped  [{source}]"
        )

    logger.info(
        f"\n🎉 Sync complete — {total_new} new messages, {total_skipped} duplicates skipped"
    )

    # ── 5. Clean up ────────────────────────────────────────────────────────────
    await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
