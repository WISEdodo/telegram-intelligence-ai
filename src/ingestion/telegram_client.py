"""
src/ingestion/telegram_client.py
----------------------------------
Connects to Telegram as a real user (not a bot) using Telethon.
Fetches message history from authorized channels and returns plain dicts.
"""

import asyncio
import logging

from telethon import TelegramClient
from telethon.errors import FloodWaitError
from telethon.tl.types import Message

from src.utils.config import settings

logger = logging.getLogger(__name__)


class TelegramIntelClient:
    """A thin wrapper around Telethon for fetching channel messages."""

    def __init__(self):
        # "telegram_session" → saves a .session file so you only log in once
        self.client = TelegramClient(
            "telegram_session",
            settings.telegram_api_id,
            settings.telegram_api_hash,
        )

    async def connect(self):
        """
        Start the Telegram session.
        Requires telegram_session.session to already exist (run auth_setup.py once).
        After that this is fully headless — no prompts, no interaction needed.
        """
        await self.client.start(phone=lambda: settings.telegram_phone)  # type: ignore[misc]
        me = await self.client.get_me()
        logger.info(f"Logged in as: {me.username} | phone: {me.phone}")


    async def fetch_history(self, channel: str, limit: int = 200) -> list[dict]:
        """
        Fetch the last `limit` text messages from `channel` (e.g. '@telegram').
        Skips media-only messages (photos, stickers, videos with no caption).
        Returns a list of plain dicts — ready to insert into Postgres.
        """
        results = []

        try:
            # iter_messages is a generator — streams one message at a time
            # so memory usage stays low even for large channels
            async for msg in self.client.iter_messages(channel, limit=limit):
                if not msg.text:          # skip media-only messages
                    continue
                results.append(self._to_dict(channel, msg))
 
            logger.info(f"Fetched {len(results)} text messages from {channel}")

        except FloodWaitError as e:
            # Telegram rate-limit: we MUST wait the number of seconds it says
            logger.warning(f"Rate limited — sleeping {e.seconds}s for {channel}")
            await asyncio.sleep(e.seconds)

        except Exception as e:
            logger.error(f"Failed to fetch from {channel}: {e}")

        return results

    def _to_dict(self, channel: str, msg: Message) -> dict:
        """
        Convert a Telethon Message object → plain Python dict.
        Only extract fields we actually need; nothing extra.
        """
        return {
            "message_id": msg.id,
            "source":     channel,
            "text":       msg.text or "",
            "date":       msg.date.isoformat(),   # e.g. "2025-01-15T10:30:00+00:00"
            "views":      msg.views or 0,
            "forwards":   msg.forwards or 0,
            "reply_to":   msg.reply_to_msg_id,    # None if not a reply
        }

    async def disconnect(self):
        """Always call this at the end to cleanly close the connection."""
        await self.client.disconnect()
        logger.info("Disconnected from Telegram")
