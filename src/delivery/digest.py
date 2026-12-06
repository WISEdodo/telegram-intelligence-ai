"""
src/delivery/digest.py
----------------------
Day 22: Executive Digest Compiler.
Groups all clean intelligence messages (ranked highest-first) into a briefing
and records sent history in PostgreSQL.
"""

import sys
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db.session import db_connection
from src.db.repository import CleanMessageRepo, DigestRepo
from src.db.models import Digest, CleanMessage

logger = logging.getLogger(__name__)


class DigestCompiler:
    """
    Ranks and groups messages into a formatted briefing for WhatsApp/mobile.
    """

    def __init__(self, conn=None):
        self._external_conn = conn

    def compile(
        self,
        source: str = "@IPAPKORN",
        min_score: float = 0.0,
        limit: Optional[int] = None,
        require_guardrail: bool = False,
        deduplicate: bool = True,
    ) -> Optional[Digest]:
        conn_context = db_connection() if self._external_conn is None else None
        conn = self._external_conn or conn_context.__enter__()

        try:
            clean_repo = CleanMessageRepo(conn)
            digest_repo = DigestRepo(conn)

            sent_ids = (
                digest_repo.get_already_sent_message_ids(source)
                if deduplicate
                else set()
            )

            # Fetch all messages sorted by score DESC, date DESC
            candidates = clean_repo.get_top(source=source, limit=1000)

            qualified: List[CleanMessage] = []
            for msg in candidates:
                if deduplicate and msg.raw_id in sent_ids:
                    continue
                if msg.score < min_score:
                    continue
                if require_guardrail and not msg.guardrail_passed:
                    continue

                qualified.append(msg)
                if limit is not None and len(qualified) >= limit:
                    break

            if not qualified:
                logger.info("No messages found for digest.")
                return None

            digest_body = self._format_briefing(source=source, messages=qualified)
            message_ids = [m.raw_id for m in qualified]

            new_digest = Digest(
                source=source,
                body=digest_body,
                message_ids=message_ids,
                sent_at=None,
            )
            digest_id = digest_repo.insert(new_digest)
            new_digest.id = digest_id
            conn.commit()

            logger.info(f"Digest #{digest_id} compiled with {len(qualified)} messages.")
            return new_digest

        finally:
            if conn_context:
                conn_context.__exit__(None, None, None)

    @staticmethod
    def _format_briefing(source: str, messages: List[CleanMessage]) -> str:
        now_str = datetime.now(timezone.utc).strftime("%b %d, %Y")

        lines = [
            "📰 *TELEGRAM INTELLIGENCE BRIEFING*",
            f"📅 Date: {now_str} | Channel: {source}",
            f"🔍 Total Updates: {len(messages)}",
            "═" * 32,
            "",
        ]

        for idx, m in enumerate(messages, 1):
            if m.score >= 4.0:
                score_badge = "🔥 CRITICAL"
            elif m.score >= 3.0:
                score_badge = "⭐ IMPORTANT"
            else:
                score_badge = "ℹ️ UPDATE"

            verified_tag = "" if m.guardrail_passed else " [UNVERIFIED]"
            summary = m.summary or m.text

            lines.append(f"{idx}. {score_badge} [Score: {m.score:.1f}/5]{verified_tag}")
            lines.append(f"{summary}")
            lines.append("")

        lines.append("═" * 32)
        lines.append("🤖 *Telegram Intelligence AI*")
        return "\n".join(lines)