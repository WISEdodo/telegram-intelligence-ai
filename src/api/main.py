"""
src/api/main.py
---------------
FastAPI REST backend for Telegram Intelligence AI.
Provides endpoints for health, semantic search, RAG Q&A, and recent intel.
"""

import sys
from pathlib import Path
from typing import List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from celery.result import AsyncResult
from src.jobs.tasks import run_intelligence_pipeline, compile_and_send_digest, sync_and_process

# Ensure src can be imported
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError
from telethon.sessions import StringSession

from src.db.session import db_connection
from src.db.repository import CleanMessageRepo, DigestRepo, ConfigRepo
from src.utils.config import settings
from src.rag.vector_store import TelegramVectorStore
from src.rag.qa import TelegramRAG
from src.api.schemas import (
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SearchHit,
    AskRequest,
    AskResponse,
    CleanMessageSchema,
    DigestSchema,
    AppConfigSchema,
    TelegramSendCodeRequest,
    TelegramSendCodeResponse,
    TelegramVerifyCodeRequest,
)

# ── Lifespan Event: Initialize RAG and Vector Store once at startup ──────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[INFO] Starting FastAPI server... Initializing RAG & Vector Store")
    app.state.vector_store = TelegramVectorStore()
    app.state.rag = TelegramRAG(vector_store=app.state.vector_store)
    print("[INFO] Backend services initialized successfully.")
    yield
    print("[INFO] Shutting down FastAPI server...")


app = FastAPI(
    title="Telegram Intelligence AI API",
    description="Search, summarize, rank, and ask questions over ingested Telegram intelligence.",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS Middleware ───────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Root ──────────────────────────────────────────────────────────────────────
@app.get("/", tags=["General"])
def root():
    return {
        "message": "Telegram Intelligence AI API is online.",
        "docs_url": "/docs",
    }


# ── Health Check ──────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    # 1. Check Postgres
    postgres_status = "connected"
    try:
        with db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as e:
        postgres_status = f"unhealthy: {e}"

    # 2. Check Qdrant
    qdrant_status = "connected"
    try:
        app.state.vector_store.client.get_collections()
    except Exception as e:
        qdrant_status = f"unhealthy: {e}"

    overall = "healthy" if postgres_status == "connected" and qdrant_status == "connected" else "degraded"
    return HealthResponse(
        status=overall,
        postgres=postgres_status,
        qdrant=qdrant_status,
    )


# ── Semantic Search ───────────────────────────────────────────────────────────
@app.post("/api/search", response_model=SearchResponse, tags=["Search"])
def search_messages(req: SearchRequest):
    """
    Search messages in Qdrant by semantic meaning.
    """
    try:
        hits = app.state.vector_store.search(
            query=req.query,
            limit=req.limit,
            min_importance=req.min_importance,
        )

        formatted_hits = [
            SearchHit(
                similarity=round(h["score"], 4),
                score=float(h["payload"].get("score", 0.0)),
                summary=h["payload"].get("summary") or h["payload"].get("text", ""),
                source=h["payload"].get("source", ""),
                date=str(h["payload"].get("date", "")),
                guardrail_passed=bool(h["payload"].get("guardrail_passed", True)),
            )
            for h in hits
        ]

        return SearchResponse(
            query=req.query,
            count=len(formatted_hits),
            results=formatted_hits,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")


# ── RAG Question-Answering ────────────────────────────────────────────────────
@app.post("/api/ask", response_model=AskResponse, tags=["RAG"])
def ask_question(req: AskRequest):
    """
    Ask a question over ingested Telegram intelligence with grounded citations.
    """
    try:
        res = app.state.rag.answer(
            query=req.query,
            top_k=req.top_k,
            min_similarity=req.min_similarity,
        )

        return AskResponse(
            query=res["query"],
            answer=res["answer"],
            sources_count=len(res["sources"]),
            sources=res["sources"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG Q&A failed: {e}")


# ── Recent Top Messages ───────────────────────────────────────────────────────
@app.get("/api/messages/recent", response_model=List[CleanMessageSchema], tags=["Messages"])
def get_recent_messages(
    source: str = Query(default="@IPAPKORN"),
    limit: int = Query(default=10, ge=1, le=100),
):
    """
    Fetch the highest-importance clean intelligence records from Postgres.
    """
    try:
        with db_connection() as conn:
            repo = CleanMessageRepo(conn)
            top_msgs = repo.get_top(source=source, limit=limit)

            return [
                CleanMessageSchema(
                    id=m.id,
                    raw_id=m.raw_id,
                    source=m.source,
                    summary=m.summary,
                    score=m.score,
                    guardrail_passed=m.guardrail_passed,
                    novel_entities=m.novel_entities,
                    date=m.date,
                )
                for m in top_msgs
            ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch messages: {e}")

# ── Trigger Background Pipeline ───────────────────────────────────────────────
@app.post("/api/jobs/sync", tags=["Background Jobs"])
def trigger_pipeline_job(limit: int = 20):
    """
    Triggers Telegram ingestion + LoRA summarization + Qdrant indexing via Celery.
    Returns immediately with a task_id.
    """
    task = sync_and_process.delay(batch_size=limit)
    return {
        "task_id": task.id,
        "status": "queued",
        "message": "Telegram sync & AI pipeline dispatched to Celery.",
    }
# ── Check Job Status ──────────────────────────────────────────────────────────
@app.get("/api/jobs/{task_id}", tags=["Background Jobs"])
def get_job_status(task_id: str):
    """
    Check the live status or result of a background Celery task.
    """
    result = AsyncResult(task_id)
    return {
        "task_id": task_id,
        "status": result.status,  # PENDING, PROCESSING, SUCCESS, FAILURE
        "info": result.info,
    }        

# ── Digest Endpoints ──────────────────────────────────────────────────────────
@app.post("/api/digest/send", tags=["Digest"])
def trigger_digest(source: str = "@IPAPKORN"):
    """
    Queues a Celery task to compile unsent messages and send via WhatsApp.
    """
    task = compile_and_send_digest.delay(source=source)
    return {
        "task_id": task.id,
        "status": "queued",
        "message": f"Digest compilation & delivery queued for {source}.",
    }


@app.get("/api/digest/latest", response_model=DigestSchema, tags=["Digest"])
def get_latest_digest(source: str = Query(default="@IPAPKORN")):
    """
    Fetch the most recently generated digest from PostgreSQL.
    """
    with db_connection() as conn:
        digest = DigestRepo(conn).get_latest(source=source)
    if not digest:
        raise HTTPException(status_code=404, detail=f"No digests found for {source}")

    return DigestSchema(
        id=digest.id,
        source=digest.source,
        body=digest.body,
        message_ids=digest.message_ids,
        sent_at=digest.sent_at,
    )    

# ── Dynamic Config Endpoints ──────────────────────────────────────────────────
@app.get("/api/config", response_model=AppConfigSchema, tags=["Config"])
def get_app_config():
    """Return current DB config, falling back to .env defaults if not yet saved."""
    with db_connection() as conn:
        cfg = ConfigRepo(conn).get()
    if cfg:
        return AppConfigSchema(
            telegram_sources=cfg["telegram_sources"] or settings.telegram_source_list,
            whatsapp_recipients=cfg["whatsapp_recipients"] or settings.whatsapp_recipient_list,
            min_importance=cfg["min_importance"],
            whatsapp_access_token=cfg["whatsapp_access_token"] or settings.whatsapp_access_token,
            whatsapp_phone_number_id=cfg["whatsapp_phone_number_id"] or settings.whatsapp_phone_number_id,
            whatsapp_api_version=cfg["whatsapp_api_version"] or settings.whatsapp_api_version,
            telegram_api_id=cfg["telegram_api_id"] or settings.telegram_api_id,
            telegram_api_hash=cfg["telegram_api_hash"] or settings.telegram_api_hash,
            telegram_phone=cfg["telegram_phone"] or settings.telegram_phone,
            telegram_connected=bool(cfg.get("telegram_session_string")),
            updated_at=cfg["updated_at"],
        )
    return AppConfigSchema(
        telegram_sources=settings.telegram_source_list,
        whatsapp_recipients=settings.whatsapp_recipient_list,
        min_importance=0.0,
        whatsapp_access_token=settings.whatsapp_access_token,
        whatsapp_phone_number_id=settings.whatsapp_phone_number_id,
        whatsapp_api_version=settings.whatsapp_api_version,
        telegram_api_id=settings.telegram_api_id,
        telegram_api_hash=settings.telegram_api_hash,
        telegram_phone=settings.telegram_phone,
        telegram_connected=False,
    )


@app.put("/api/config", response_model=AppConfigSchema, tags=["Config"])
def update_app_config(req: AppConfigSchema):
    """Save Telegram channels, WhatsApp API settings, and Telegram keys to Postgres."""
    sources = [s.strip() for s in req.telegram_sources if s.strip()]
    recipients = [r.strip() for r in req.whatsapp_recipients if r.strip()]
    with db_connection() as conn:
        saved = ConfigRepo(conn).save(
            telegram_sources=sources,
            whatsapp_recipients=recipients,
            min_importance=req.min_importance,
            whatsapp_access_token=req.whatsapp_access_token.strip(),
            whatsapp_phone_number_id=req.whatsapp_phone_number_id.strip(),
            whatsapp_api_version=req.whatsapp_api_version.strip() or "v19.0",
            telegram_api_id=req.telegram_api_id,
            telegram_api_hash=req.telegram_api_hash.strip(),
            telegram_phone=req.telegram_phone.strip(),
        )
        conn.commit()
    return AppConfigSchema(
        **{k: v for k, v in saved.items() if k != "telegram_session_string"},
        telegram_connected=bool(saved.get("telegram_session_string")),
    )


# ── Telegram Frontend OTP Auth ────────────────────────────────────────────────
@app.post("/api/telegram/send-code", response_model=TelegramSendCodeResponse, tags=["Config"])
async def telegram_send_code(req: TelegramSendCodeRequest):
    """Step 1: Send OTP code to the user's Telegram app/phone."""
    client = TelegramClient(StringSession(), req.api_id, req.api_hash)
    await client.connect()
    try:
        sent = await client.send_code_request(req.phone)
        temp_session = client.session.save()
        return TelegramSendCodeResponse(
            phone_code_hash=sent.phone_code_hash,
            temp_session=temp_session,
            message=f"Verification code sent to {req.phone}. Check your Telegram app.",
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to send code: {e}")
    finally:
        await client.disconnect()


@app.post("/api/telegram/verify-code", tags=["Config"])
async def telegram_verify_code(req: TelegramVerifyCodeRequest):
    """Step 2: Verify OTP (and optional 2FA password) and save StringSession to Postgres."""
    client = TelegramClient(StringSession(req.temp_session), req.api_id, req.api_hash)
    await client.connect()
    try:
        try:
            await client.sign_in(
                phone=req.phone,
                code=req.code.strip(),
                phone_code_hash=req.phone_code_hash,
            )
        except SessionPasswordNeededError:
            if not req.password:
                raise HTTPException(status_code=401, detail="2FA password required.")
            await client.sign_in(password=req.password)

        session_str = client.session.save()
        me = await client.get_me()
        with db_connection() as conn:
            ConfigRepo(conn).save_telegram_session(session_str)
            conn.commit()

        return {
            "status": "connected",
            "username": me.username,
            "phone": me.phone,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Telegram verification failed: {e}")
    finally:
        await client.disconnect()