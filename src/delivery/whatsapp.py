"""
src/delivery/whatsapp.py
------------------------
Day 23: WhatsApp Cloud API delivery client with message chunking and dry-run fallback.
"""

import sys
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.config import settings
from src.db.models import Digest
from src.db.repository import ConfigRepo, DigestRepo
from src.db.session import db_connection

logger = logging.getLogger(__name__)

WHATSAPP_MAX_CHARS = 3800  # Safe buffer below WhatsApp's 4096-char limit


class WhatsAppClient:
    """Sends formatted text digests via Meta WhatsApp Cloud API."""

    def __init__(self) -> None:
        self.token = settings.whatsapp_access_token
        self.phone_id = settings.whatsapp_phone_number_id
        self.version = settings.whatsapp_api_version
        self.recipients = settings.whatsapp_recipient_list

        self.is_configured = bool(
            self.token
            and self.phone_id
            and self.recipients
            and "your_" not in self.token
        )
        self.endpoint = (
            f"https://graph.facebook.com/{self.version}/{self.phone_id}/messages"
        )

    @staticmethod
    def chunk_message(text: str, max_chars: int = WHATSAPP_MAX_CHARS) -> List[str]:
        """Split a long digest into parts on line boundaries."""
        if len(text) <= max_chars:
            return [text]

        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for line in text.splitlines(keepends=True):
            if current_len + len(line) > max_chars and current:
                chunks.append("".join(current).strip())
                current = [line]
                current_len = len(line)
            else:
                current.append(line)
                current_len += len(line)

        if current:
            chunks.append("".join(current).strip())

        total = len(chunks)
        return [f"*[Part {i}/{total}]*\n{chunk}" for i, chunk in enumerate(chunks, 1)]

    def send_text(self, recipient: str, body: str) -> bool:
        """Send a single text message (or log in dry-run mode if unconfigured)."""
        if not self.is_configured:
            logger.info(f"[DRY RUN] Would send {len(body)} chars to {recipient}")
            return True

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        payload = {
            "messaging_product": "whatsapp",
            "to": recipient,
            "type": "text",
            "text": {"preview_url": False, "body": body},
        }

        with httpx.Client(timeout=15.0) as client:
            resp = client.post(self.endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            logger.info(f"[SENT] WhatsApp message delivered to {recipient} (HTTP {resp.status_code})")
            return True

    def deliver_digest(self, digest: Digest, mark_in_db: bool = True) -> int:
        """Chunk and send a Digest to all configured recipients."""
        chunks = self.chunk_message(digest.body)

        with db_connection() as conn:
            db_cfg = ConfigRepo(conn).get()

        dynamic_recipients = (db_cfg or {}).get("whatsapp_recipients") or self.recipients
        targets = dynamic_recipients if self.is_configured else ["DRY_RUN_RECIPIENT"]

        for recipient in targets:
            for chunk in chunks:
                self.send_text(recipient, chunk)

        if mark_in_db and self.is_configured and digest.id is not None:
            sent_at = datetime.now(timezone.utc).isoformat()

            with db_connection() as conn:
                DigestRepo(conn).mark_sent(digest.id, sent_at)
                conn.commit()

            logger.info(f"Digest #{digest.id} marked as sent in PostgreSQL.")

        return len(chunks)
