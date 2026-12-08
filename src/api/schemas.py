"""
src/api/schemas.py
------------------
Pydantic models for API request and response validation.
"""

from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field


# ── Health ────────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    postgres: str
    qdrant: str


# ── Search ────────────────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str = Field(..., example="Casting news for upcoming movies")
    limit: int = Field(default=5, ge=1, le=50)
    min_importance: Optional[float] = Field(default=None, ge=1.0, le=5.0)


class SearchHit(BaseModel):
    similarity: float
    score: float
    summary: str
    source: str
    date: str
    guardrail_passed: bool


class SearchResponse(BaseModel):
    query: str
    count: int
    results: List[SearchHit]


# ── RAG Q&A ───────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    query: str = Field(..., example="When will 'The Rescue' be released?")
    top_k: int = Field(default=4, ge=1, le=10)
    min_similarity: float = Field(default=0.35, ge=0.0, le=1.0)


class AskResponse(BaseModel):
    query: str
    answer: str
    sources_count: int
    sources: List[Dict[str, Any]]


# ── Recent Messages ───────────────────────────────────────────────────────────
class CleanMessageSchema(BaseModel):
    id: int
    raw_id: int
    source: str
    summary: Optional[str]
    score: float
    guardrail_passed: bool
    novel_entities: List[str]
    date: str

# ── Digests ───────────────────────────────────────────────────────────────────
class DigestSchema(BaseModel):
    id: Optional[int]
    source: str
    body: str
    message_ids: List[int]
    sent_at: Optional[str]


# ── Dynamic App Config ────────────────────────────────────────────────────────
class AppConfigSchema(BaseModel):
    telegram_sources: List[str] = Field(default_factory=list, example=["@IPAPKORN"])
    whatsapp_recipients: List[str] = Field(default_factory=list, example=["+919876543210"])
    min_importance: float = Field(default=0.0, ge=0.0, le=5.0)
    whatsapp_access_token: str = Field(default="")
    whatsapp_phone_number_id: str = Field(default="")
    whatsapp_api_version: str = Field(default="v19.0")
    telegram_api_id: int = Field(default=0)
    telegram_api_hash: str = Field(default="")
    telegram_phone: str = Field(default="")
    telegram_connected: bool = Field(default=False)
    updated_at: Optional[str] = None


class TelegramSendCodeRequest(BaseModel):
    api_id: int
    api_hash: str
    phone: str


class TelegramSendCodeResponse(BaseModel):
    phone_code_hash: str
    temp_session: str
    message: str


class TelegramVerifyCodeRequest(BaseModel):
    api_id: int
    api_hash: str
    phone: str
    code: str
    phone_code_hash: str
    temp_session: str
    password: Optional[str] = None