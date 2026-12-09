# 🤖 Telegram Intelligence AI

> **Fine-Tuned LLM-Based Telegram Intelligence and WhatsApp Digest System**

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)](https://huggingface.co)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue?logo=docker)](https://docker.com)
[![License](https://img.shields.io/badge/License-MIT-purple)](LICENSE)

---

## 📖 Overview

**Telegram Intelligence AI** is an end-to-end AI/ML system that:

1. **Ingests** authorized Telegram messages via official APIs
2. **Fine-tunes** an open-weight LLM (QLoRA) on a curated summarization dataset
3. **Ranks & Summarizes** messages using the fine-tuned model
4. **Indexes** content in a vector database for semantic search and RAG
5. **Delivers** personalized digests via WhatsApp Cloud API
6. **Evaluates** the fine-tuned vs. base model with quantitative metrics

This is a portfolio-grade project demonstrating real model fine-tuning, RAG, and end-to-end MLOps engineering — not just API wrapper calls.

---

## 🏗️ Architecture

```
Telegram API
     │
     ▼
┌─────────────────┐      ┌──────────────────┐
│  Ingestion Layer │─────▶│  PostgreSQL (raw) │
│  (Telethon)      │      └──────────────────┘
└─────────────────┘
     │
     ▼
┌─────────────────┐
│  Data Cleaning   │
│  & Labeling      │
└─────────────────┘
     │
     ▼
┌──────────────────────────────────┐
│         QLoRA Fine-Tuning        │
│  (Qwen2.5-3B / Llama-3.2-3B)    │
│  PEFT + TRL + Hugging Face       │
└──────────────────────────────────┘
     │
     ▼
┌─────────────────┐      ┌──────────────────┐
│  AI Pipeline     │─────▶│  Qdrant (vectors)│
│  Rank + Summarize│      └──────────────────┘
└─────────────────┘
     │
     ▼
┌─────────────────┐      ┌──────────────────┐
│  FastAPI Backend │─────▶│  Redis (jobs)    │
│  /health         │      └──────────────────┘
│  /api/search     │               │
│  /api/ask (RAG)  │               ▼
│  /api/jobs/sync  │      ┌──────────────────┐
└─────────────────┘      │  Celery Worker   │
     │                   └──────────────────┘
     │                             │
     ▼                             ▼
ReDoc / REST Clients       WhatsApp Executive Digest
```

See `docs/architecture.md` for the detailed component diagram.

---

## 🗂️ Project Structure

```
telegram-intelligence-ai/
├── README.md
├── .env.example
├── .gitignore
├── pyproject.toml
├── docker-compose.yml
├── Dockerfile
├── Makefile
│
├── configs/
│   ├── model.yaml          # Base model, LoRA hyperparameters
│   ├── training.yaml       # Training schedule, batch sizes
│   └── app.yaml            # API, DB, Qdrant, WhatsApp settings
│
├── data/
│   ├── raw/                # gitignored — original Telegram dumps
│   ├── processed/          # Cleaned messages
│   ├── labeled/            # train/val/test JSONL splits
│   └── evaluation/         # Eval results, sample outputs
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_eval_report.ipynb
│
├── src/
│   ├── ingestion/          # Telegram client & sync
│   ├── data/               # Cleaning, labeling, dataset builder
│   ├── training/           # QLoRA training & evaluation
│   ├── models/             # Fine-tuned LoRA inference & guardrail
│   ├── rag/                # Embeddings, Qdrant vector store, RAG engine
│   ├── pipeline/           # Batch summarization pipeline
│   ├── api/                # FastAPI app, schemas, & routes
│   ├── delivery/           # WhatsApp executive digest delivery
│   ├── db/                 # PostgreSQL models, session, repositories
│   ├── jobs/               # Celery async worker & background tasks
│   └── utils/              # Config, logging, metrics
│
├── dashboard/
│   └── app.py              # Streamlit configuration, RAG Q&A, Search & Digest UI
│
├── scripts/
│   ├── export_dataset.py
│   ├── run_eval.py
│   └── seed_demo.py
│
├── adapters/               # Saved LoRA weights (or HF Hub link)
│   └── README.md
│
├── tests/
│   ├── unit/
│   └── integration/
│
└── docs/
    ├── architecture.md
    ├── training.md
    ├── evaluation.md
    ├── implementation_plan.md
    └── compliance.md
```

---

## ⚡ Quickstart

### Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.11+ (managed with `uv`) |
| Docker & Docker Compose | Latest |
| NVIDIA GPU (for local training/inference) | 4 GB+ VRAM (tested on RTX 2050 4GB) |
| Telegram API credentials | `api_id` + `api_hash` (configurable in UI or `.env`) |
| WhatsApp Business Cloud API | Access Token + Phone Number ID (configurable in UI or `.env`) |

### Option A: One-Command Docker Deployment (Recommended)

```bash
git clone https://github.com/YOUR_USERNAME/telegram-intelligence-ai.git
cd telegram-intelligence-ai
cp .env.example .env
# Edit .env with your Postgres / Telegram / WhatsApp defaults

docker compose build
docker compose up -d
```

- **Streamlit UI (Configure channels, WhatsApp API, RAG & Search):** `http://localhost:8501`
- **FastAPI ReDoc / OpenAPI Docs:** `http://localhost:8000/redoc`

### Option B: Local Development (`uv`)

```bash
# 1. Start infrastructure containers
docker compose up -d postgres redis qdrant

# 2. Apply database migrations
uv run python -m src.db.migrations

# 3. Run FastAPI, Celery Worker, Celery Beat, and Streamlit (in separate terminals)
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
uv run celery -A src.jobs.celery_app worker --loglevel=info --pool=solo
uv run celery -A src.jobs.celery_app beat --loglevel=info
uv run streamlit run dashboard/app.py --server.headless true
```

---

## 🧠 Model & RAG Details

| Setting | Value |
|---------|-------|
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Fine-tuning Method | QLoRA (4-bit NF4, `bfloat16`) |
| LoRA Config | `r=16`, `alpha=32`, target modules: `q_proj`, `v_proj` |
| Dataset Split | 85 train / 7 val / 8 held-out test |
| Guardrails | Negative Constraint Steering + `TokenOverlapGuardrail` |
| Embeddings & Vector DB | `all-MiniLM-L6-v2` (384-dim) + Qdrant (`Cosine`) |
| Local RAG Q&A | 100% local `Qwen/Qwen2.5-1.5B-Instruct` with `0.35` min similarity threshold |

---

## 📊 Evaluation Results (Held-Out Test Set, `n=8`)

| Metric | Base Model (Zero-Shot) | Fine-Tuned (LoRA) | Delta |
|--------|------------------------|-------------------|-------|
| ROUGE-1 F1 | 0.2363 | **0.5198** | **+0.2835** |
| ROUGE-2 F1 | 0.1060 | **0.2558** | **+0.1498** |
| ROUGE-L F1 | 0.1812 | **0.4416** | **+0.2603** |
| BERTScore F1 | 0.8590 | **0.9369** | **+0.0779** |
| Importance MAE | 0.8750 | 1.0000 | +0.1250 |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Postgres & Qdrant health check |
| `POST` | `/api/search` | Semantic vector search over Qdrant |
| `POST` | `/api/ask` | 100% local RAG Q&A with source citations |
| `GET` | `/api/messages/recent` | Top-scored intelligence records from Postgres |
| `POST` | `/api/jobs/sync` | Queue Telegram sync + LoRA + Qdrant indexing via Celery |
| `GET` | `/api/jobs/{task_id}` | Poll Celery background task status |
| `POST` | `/api/digest/send` | Queue digest compilation + WhatsApp delivery |
| `GET` | `/api/digest/latest` | Retrieve latest compiled digest |
| `GET` / `PUT` | `/api/config` | Read or update dynamic Telegram/WhatsApp config |
| `POST` | `/api/telegram/send-code` | Send Telegram OTP login code from UI |
| `POST` | `/api/telegram/verify-code` | Verify OTP & persist Telethon `StringSession` in Postgres |

Full API docs: `http://localhost:8000/redoc` (and `/docs`)

---

## 📅 30-Day Implementation Plan

See `docs/implementation_plan.md` for the full day-by-day breakdown.

**Summary:**
- **Week 1 (Days 1–7):** Foundation, ingestion, dataset labeling
- **Week 2 (Days 8–14):** QLoRA fine-tuning + evaluation
- **Week 3 (Days 15–21):** Core pipeline + FastAPI backend
- **Week 4 (Days 22–30):** Delivery, dashboard, Docker, docs

---

## ⚖️ Compliance & Ethics

- Only authorized Telegram sources (your own account or channels with consent) are processed.
- No private user data is collected without explicit permission.
- WhatsApp messages are sent only to opted-in recipients.
- See `docs/compliance.md` for the full compliance checklist.

---

## 📄 License

MIT License — see LICENSE for details.

---

## 👤 Author

Built as a portfolio project demonstrating real LLM fine-tuning, RAG, and end-to-end MLOps.

> **Resume bullet:**
> *Built an end-to-end Telegram Intelligence AI system using 4-bit QLoRA fine-tuning (`Qwen2.5-1.5B-Instruct`), Qdrant RAG, Celery/Redis background automation, FastAPI, Streamlit, and WhatsApp Cloud API delivery — achieving **+0.2835 ROUGE-1 F1** (`0.5198`) and **0.9369 BERTScore F1** over the zero-shot base model on held-out evaluation data.*
