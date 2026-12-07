"""
src/utils/config.py
-------------------
Centralised settings loaded from environment variables / .env file.
All other modules import from here — never read os.environ directly.

Learning note:
  Pydantic BaseSettings reads env vars automatically.
  If a var is missing and has no default, the app fails at startup
  with a clear error — much better than a cryptic KeyError at runtime.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",          # ignore unknown vars in .env
    )

    # ── Telegram ──────────────────────────────────────────────────────────────
    telegram_api_id: int = Field(..., description="From https://my.telegram.org")
    telegram_api_hash: str = Field(..., description="From https://my.telegram.org")
    telegram_phone: str = Field(..., description="Your phone number with country code")
    # Space-separated channel usernames, e.g. "@channel1 @channel2"
    telegram_sources: str = Field(default="", description="Space-separated channel list")

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    postgres_db: str = Field(default="telegram_intel")
    postgres_user: str = Field(default="postgres")
    postgres_password: str = Field(default="changeme")

    @property
    def database_url(self) -> str:
        """Sync psycopg2 DSN — built from individual fields, never from .env DATABASE_URL."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379/0")

    # ── Qdrant ───────────────────────────────────────────────────────────────
    qdrant_host: str = Field(default="localhost")
    qdrant_port: int = Field(default=6333)
    qdrant_collection: str = Field(default="messages")

    # ── Model ─────────────────────────────────────────────────────────────────
    base_model_name: str = Field(default="Qwen/Qwen2.5-3B-Instruct")
    adapter_path: str = Field(default="adapters/v1")
    device: str = Field(default="cuda")

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO")

    @property
    def telegram_source_list(self) -> list[str]:
        """Parse the space-separated sources string into a Python list."""
        return [s.strip() for s in self.telegram_sources.split() if s.strip()]

    # ── WhatsApp Cloud API ────────────────────────────────────────────────────
    whatsapp_access_token: str = Field(default="")
    whatsapp_phone_number_id: str = Field(default="")
    whatsapp_api_version: str = Field(default="v19.0")
    whatsapp_recipients: str = Field(default="")

    @property
    def whatsapp_recipient_list(self) -> list[str]:
        """Parse comma-separated recipient phone numbers."""
        return [r.strip() for r in self.whatsapp_recipients.split(",") if r.strip()]

        
# Module-level singleton — import this everywhere:
#   from src.utils.config import settings
settings = Settings()


