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
| Python | 3.11+ |
| Docker & Docker Compose | Latest |
| NVIDIA GPU (for training) | 16–24 GB VRAM recommended |
| Telegram API credentials | `api_id` + `api_hash` |
| WhatsApp Business number | Cloud API token |

### 1. Clone & Configure

```bash
git clone https://github.com/YOUR_USERNAME/telegram-intelligence-ai.git
cd telegram-intelligence-ai
cp .env.example .env
# Edit .env with your credentials
```

### 2. Start Infrastructure Services

```bash
docker compose up -d postgres redis qdrant
```

### 3. Install Python Dependencies

```bash
pip install -e ".[dev]"
```

### 4. Run Telegram Ingestion

```bash
python -m src.ingestion.sync --source @your_channel --days 30
```

### 5. Fine-Tune the Model

```bash
python -m src.training.train_sft --config configs/training.yaml
```

### 6. Start the API

```bash
uvicorn src.api.main:app --reload
```

### 7. Launch Dashboard

```bash
streamlit run dashboard/app.py
```

### 8. One-command local demo

```bash
docker compose up
```

---

## 🧠 Model Details

| Setting | Value |
|---------|-------|
| Base Model | Qwen2.5-3B-Instruct (or Llama-3.2-3B) |
| Fine-tuning Method | QLoRA (4-bit) |
| LoRA Rank | 16 |
| LoRA Alpha | 32 |
| Target Modules | `q_proj, v_proj, k_proj, o_proj` |
| Training Epochs | 2–3 |
| Optimizer | AdamW + cosine LR |
| Dataset Size | 400–600 labeled examples |
| Task | Instruction-tuned summarization + importance scoring |

See `docs/training.md` for full training details.

---

## 📊 Evaluation Results

> Results will be populated after training. See `docs/evaluation.md` and `data/evaluation/`.

| Metric | Base Model | Fine-Tuned |
|--------|-----------|------------|
| ROUGE-1 | TBD | TBD |
| ROUGE-L | TBD | TBD |
| BERTScore | TBD | TBD |
| Embedding Similarity | TBD | TBD |
| Avg Latency (ms) | TBD | TBD |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/ingest` | Trigger Telegram message ingestion |
| `POST` | `/api/v1/summarize` | Summarize a batch of messages |
| `GET` | `/api/v1/search?q=...` | Semantic search over indexed messages |
| `GET` | `/api/v1/digest` | Generate and retrieve latest digest |
| `GET` | `/api/v1/health` | Service health check |

Full API docs: `http://localhost:8000/docs` (Swagger UI)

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

> **Resume bullet (update with real numbers after Day 29):**
> *Developed an AI-powered intelligence system using QLoRA fine-tuning, semantic search, RAG, and automated summarization to transform authorized Telegram messages into personalized WhatsApp digests. Measured +X ROUGE-1 improvement over the base model on held-out evaluation data.*
