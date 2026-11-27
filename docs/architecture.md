# Architecture — Telegram Intelligence AI

## System Overview

The system consists of five logical layers that process data from ingestion through delivery.

---

## Layer 1: Data Ingestion

**Component:** `src/ingestion/`

- **`telegram_client.py`** — Wraps Telethon or Pyrogram. Handles session authentication, channel enumeration, and raw message fetching.
- **`sync.py`** — Orchestration script that calls the client on a schedule, deduplicates by `message_id`, and persists raw JSON blobs to PostgreSQL.

**Data flow:**
```
Telegram MTProto API
        │
        ▼
  telegram_client.py  ──► PostgreSQL: messages_raw
        │
        ▼ (every N minutes via Redis job)
     sync.py
```

---

## Layer 2: Data Processing

**Component:** `src/data/`

| File | Responsibility |
|------|---------------|
| `cleaning.py` | Remove duplicates, strip HTML/emoji noise, language filter, normalize whitespace |
| `labeling.py` | Apply labeling schema; stores draft summaries and importance scores |
| `dataset_builder.py` | Produces HF-compatible JSONL train/val/test splits |

**Schema for a labeled example:**
```json
{
  "id": "ch_123_msg_456",
  "source": "@channel_name",
  "timestamp": "2025-01-15T10:30:00Z",
  "text": "Original Telegram message text...",
  "summary": "Concise 1-3 sentence summary.",
  "importance": 4,
  "topics": ["finance", "market-update"],
  "action_items": ["Review Q3 report"]
}
```

---

## Layer 3: Model Training

**Component:** `src/training/`

```
data/labeled/train.jsonl
        │
        ▼
prepare_dataset.py  ──► HuggingFace Dataset object
        │
        ▼
train_sft.py
  - Base model: Qwen2.5-3B-Instruct
  - BitsAndBytes 4-bit quantization
  - PEFT LoraConfig (rank=16, alpha=32)
  - SFTTrainer (TRL library)
  - Saves adapter → adapters/v1/
        │
        ▼
evaluate.py
  - ROUGE-1, ROUGE-L, ROUGE-2
  - BERTScore (microsoft/deberta-xlarge-mnli)
  - Embedding cosine similarity (sentence-transformers)
  - Side-by-side generation on held-out test set
```

**Prompt template:**
```
<|system|>
You are an intelligent assistant that summarizes Telegram messages concisely and accurately.
<|user|>
Summarize the following message and rate its importance from 1 (trivial) to 5 (critical):

{message_text}
<|assistant|>
Summary: {summary}
Importance: {importance}/5
```

---

## Layer 4: AI Pipeline

**Component:** `src/models/` + `src/pipeline/` + `src/rag/`

```
New messages (PostgreSQL)
        │
        ▼
inference.py  ──► Load base model + LoRA adapter (merged or PEFT)
        │
        ├──► summarizer.py  ──► generates per-message summary
        │
        └──► ranker.py      ──► assigns importance score 1–5
                │
                ▼
        pipeline/rank_and_summarize.py  ──► batch processing
                │
                ▼
        rag/embeddings.py  ──► sentence-transformers embedding
                │
                ▼
        rag/vectorstore.py  ──► upsert to Qdrant collection "messages"
```

**Qdrant collection schema:**
```json
{
  "vector_size": 768,
  "distance": "Cosine",
  "payload": {
    "message_id": "string",
    "source": "string",
    "summary": "string",
    "importance": "int",
    "timestamp": "datetime",
    "topics": ["string"]
  }
}
```

---

## Layer 5: API & Delivery

**Component:** `src/api/` + `src/delivery/`

```
FastAPI (port 8000)
│
├── POST /api/v1/ingest      ──► triggers sync job
├── POST /api/v1/summarize   ──► runs pipeline on a message batch
├── GET  /api/v1/search      ──► Qdrant semantic search → RAG answer
├── GET  /api/v1/digest      ──► builds + returns digest payload
└── GET  /api/v1/health
        │
        ▼
delivery/whatsapp.py
  - WhatsApp Cloud API v19+ / Twilio fallback
  - Template message + executive text digest
        │
        ▼
api/main.py (FastAPI REST & ReDoc / Swagger, port 8000)
  - Interactive API explorer at /redoc & /docs
  - Background asynchronous task endpoints via Celery
  - Semantic search & grounded RAG endpoints
```

---

## Infrastructure

```
docker-compose.yml
│
├── postgres:15      (port 5433)  — primary datastore
├── redis:7          (port 6379)  — job queue, caching, broker
├── qdrant/qdrant    (port 6333)  — vector store
├── api              (port 8000)  — FastAPI REST backend
└── worker           ──────────   — Celery background worker
```

---

## Data Flow Summary

```
[Telegram] ──► [Ingest] ──► [Clean] ──► [Label] ──► [Fine-tune]
                                                          │
                              [Qdrant] ◄── [Embed] ◄── [Summarize+Rank]
                                  │
                              [FastAPI]
                                  │
                    ┌─────────────┴──────────────┐
                    ▼                            ▼
             [WhatsApp Digest]          [REST API / ReDoc Clients]
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| QLoRA over full fine-tune | Fits on accessible GPUs; 4-bit quantization preserves quality |
| Qwen2.5-1.5B as base | Strong instruction-following, lightweight, permissive license |
| Qdrant over Pinecone | Self-hosted, no API cost, Docker-native |
| FastAPI over Flask | Native async, auto OpenAPI/ReDoc docs, type safety with Pydantic |
| Telethon over Pyrogram | Mature, reliable MTProto session management |
| Redis + Celery | Scalable task queue; asynchronous GPU execution without API timeouts |
| Headless Backend Architecture | Decoupled REST services with automated WhatsApp push reporting |
