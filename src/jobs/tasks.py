"""
src/jobs/tasks.py
-----------------
Background tasks executed by Celery workers.

we could just import but wont give live percentages progress
"""

import os
import logging
from src.jobs.celery_app import celery_app
from src.db.session import db_connection
from src.db.repository import RawMessageRepo, CleanMessageRepo
from src.db.models import CleanMessage
from src.models.inference import TelegramIntelModel
from src.rag.vector_store import TelegramVectorStore
import asyncio
from src.ingestion.sync import main as sync_telegram_main
from src.delivery.digest import DigestCompiler
from src.delivery.whatsapp import WhatsAppClient

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="tasks.run_intelligence_pipeline")
def run_intelligence_pipeline(self, source: str = None, batch_size: int = 50):
    """
    Background job: processes unprocessed messages, saves them to Postgres,
    and indexes them into Qdrant.
    """
    source = source or os.getenv("TELEGRAM_SOURCE", "@IPAPKORN")
    logger.info(f"Starting background pipeline for {source} (Task ID: {self.request.id})")

    # 1. Update task state (only when invoked as an async Celery task)
    if self.request.id:
        self.update_state(state="PROCESSING", meta={"progress": "Loading models..."})

    model = TelegramIntelModel()
    vector_store = TelegramVectorStore()

    processed_ids = []

    with db_connection() as conn:
        raw_repo = RawMessageRepo(conn)
        clean_repo = CleanMessageRepo(conn)

        unprocessed = raw_repo.get_unprocessed(source=source, limit=batch_size)
        total = len(unprocessed)

        if total == 0:
            return {"status": "success", "processed_count": 0, "message": "Up to date."}

        for idx, raw_msg in enumerate(unprocessed, 1):
            text = (raw_msg.text or "").strip()

            # Progress update for clients polling status
            if self.request.id:
                self.update_state(
                    state="PROCESSING",
                    meta={"current": idx, "total": total, "msg_id": raw_msg.message_id},
                )

            # Drain short/media messages cleanly
            if len(text) < 15:
                clean_msg = CleanMessage(
                    raw_id=raw_msg.id,
                    source=raw_msg.source,
                    text=text or "[No text content]",
                    date=raw_msg.date,
                    views=raw_msg.views,
                    forwards=raw_msg.forwards,
                    reply_to=raw_msg.reply_to,
                    score=1.0,
                    summary="Media or short post without textual announcement.",
                    guardrail_passed=True,
                    novel_entities=[],
                )
                clean_repo.insert(clean_msg)
                conn.commit()
                continue

            try:
                res = model.process(text)

                clean_msg = CleanMessage(
                    raw_id=raw_msg.id,
                    source=raw_msg.source,
                    text=text,
                    date=raw_msg.date,
                    views=raw_msg.views,
                    forwards=raw_msg.forwards,
                    reply_to=raw_msg.reply_to,
                    score=float(res["importance"]),
                    summary=res["summary"],
                    guardrail_passed=res["guardrail"]["passed"],
                    novel_entities=res["guardrail"]["novel_entities"],
                )
                new_id = clean_repo.insert(clean_msg)
                conn.commit()

                # Add to vector store for semantic search
                if new_id:
                    vector_store.upsert_messages([{
                        "id": new_id,
                        "raw_id": raw_msg.id,
                        "source": raw_msg.source,
                        "text": text,
                        "summary": res["summary"],
                        "score": float(res["importance"]),
                        "date": raw_msg.date,
                        "guardrail_passed": res["guardrail"]["passed"],
                    }])
                    processed_ids.append(new_id)

            except Exception as e:
                conn.rollback()
                logger.error(f"Error on msg {raw_msg.message_id}: {e}")

    return {
        "status": "success",
        "processed_count": len(processed_ids),
        "processed_ids": processed_ids,
    }

# --------------------------------------------------
# TASK 1: Intelligence Pipeline
# --------------------------------------------------


@celery_app.task(name="tasks.sync_and_process")
def sync_and_process(batch_size: int = 50):
    """
    Scheduled / on-demand job:
    1. Pulls new messages from Telegram into Postgres (for all configured channels)
    2. Runs LoRA summarization + Qdrant indexing for each channel
    """
    from src.db.repository import ConfigRepo
    from src.utils.config import settings

    logger.info("Running Telegram sync...")
    asyncio.run(sync_telegram_main())

    with db_connection() as conn:
        db_cfg = ConfigRepo(conn).get() or {}
    sources = db_cfg.get("telegram_sources") or settings.telegram_source_list or ["@IPAPKORN"]

    results = {}
    for src in sources:
        results[src] = run_intelligence_pipeline(source=src, batch_size=batch_size)
    return {"status": "success", "channels": results}

# --------------------------------------------------
# TASK 2: Compile & Send Digest via WhatsApp
# --------------------------------------------------


@celery_app.task(name="tasks.compile_and_send_digest")
def compile_and_send_digest(source: str = None):
    """
    Scheduled job:
    1. Compiles unsent messages into a new digest
    2. Delivers the digest via WhatsApp
    """
    source = source or os.getenv("TELEGRAM_SOURCE", "@IPAPKORN")
    logger.info(f"Running scheduled digest for {source}...")

    digest = DigestCompiler().compile(source=source)
    if not digest:
        logger.info("No new messages to include in digest.")
        return {"status": "skipped", "reason": "no_new_messages"}

    chunks = WhatsAppClient().deliver_digest(digest)
    return {"status": "sent", "digest_id": digest.id, "chunks": chunks}
