"""
scripts/run_pipeline.py
-----------------------
Day 15: Batch Intelligence Pipeline
Fetches un-processed Telegram messages from PostgreSQL, runs them
through the fine-tuned model + guardrails, and stores the structured intelligence.
"""

import sys
import logging
from pathlib import Path

# Setup paths so imports from src work cleanly
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.db.session import db_connection
from src.db.repository import RawMessageRepo, CleanMessageRepo
from src.db.models import CleanMessage
from src.models.inference import TelegramIntelModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_SOURCE = "@IPAPKORN"
BATCH_SIZE = 50

def run_pipeline(source: str = DEFAULT_SOURCE, batch_size: int = BATCH_SIZE):
    logger.info("Initializing Telegram Intelligence AI Model...")
    model = TelegramIntelModel()

    with db_connection() as conn:
        raw_repo = RawMessageRepo(conn)
        clean_repo = CleanMessageRepo(conn)

        # 1. Fetch unprocessed messages (Idempotency: only gets messages with no row in messages_clean)
        unprocessed = raw_repo.get_unprocessed(source=source, limit=batch_size)
        if not unprocessed:
            logger.info(f"No unprocessed messages found for {source}. Everything is up to date!")
            return

        logger.info(f"Found {len(unprocessed)} unprocessed messages. Starting batch processing...")

        processed_count = 0
        flagged_count = 0

        for idx, raw_msg in enumerate(unprocessed, start=1):
            text = (raw_msg.text or "").strip()
            
            # Skip messages that have no usable text (pure stickers, media without caption)
            # If text is too short (stickers, media without caption), record as low-priority and move on
            if len(text) < 15:
                logger.info(f"[{idx}/{len(unprocessed)}] Msg {raw_msg.message_id}: Stored as low-priority (text too short)")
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
                # 2. Run model inference + token-overlap guardrail
                result = model.process(text)
                
                guardrail = result.get("guardrail", {})
                passed = guardrail.get("passed", True)
                novel_entities = guardrail.get("novel_entities", [])

                if not passed:
                    flagged_count += 1
                    logger.warning(
                        f"[{idx}/{len(unprocessed)}] Msg {raw_msg.message_id} Flagged! "
                        f"Novel entities: {novel_entities}"
                    )

                # 3. Construct CleanMessage model
                clean_msg = CleanMessage(
                    raw_id=raw_msg.id,
                    source=raw_msg.source,
                    text=text,
                    date=raw_msg.date,
                    views=raw_msg.views,
                    forwards=raw_msg.forwards,
                    reply_to=raw_msg.reply_to,
                    score=float(result["importance"]),
                    summary=result["summary"],
                    guardrail_passed=passed,
                    novel_entities=novel_entities,
                )

                # 4. Save into Postgres
                clean_repo.insert(clean_msg)
                conn.commit()  # commit per message so progress is never lost if interrupted
                processed_count += 1

                logger.info(
                    f"[{idx}/{len(unprocessed)}] Msg {raw_msg.message_id} saved | "
                    f"Importance: {result['importance']} | Guardrail: {'Passed' if passed else 'FLAGGED'}"
                )

            except Exception as e:
                conn.rollback()
                logger.error(f"[{idx}/{len(unprocessed)}] Failed to process msg {raw_msg.message_id}: {e}")

        logger.info("=" * 60)
        logger.info(f"Pipeline Run Finished: {processed_count} processed, {flagged_count} flagged by guardrail.")
        logger.info("=" * 60)

if __name__ == "__main__":
    run_pipeline()