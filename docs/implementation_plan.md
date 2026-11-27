# 30-Day Implementation Plan

## Goal

Build a working QLoRA fine-tuned LLM system that turns authorized Telegram messages into
searchable knowledge and personalized WhatsApp digests.

**Assumptions:**
- 4–6 focused hours/day (or equivalent on weekends)
- Access to a GPU (16–24 GB VRAM ideal; Google Colab Pro+ as fallback)
- Telegram API credentials ready (api_id + api_hash)
- WhatsApp Business number available (or use email as fallback for Week 4)

---

## Week 1: Foundation + Data (Days 1–7)

### Day 1 — Project Setup

**Focus:** Reproducible environment and infrastructure

**Tasks:**
- [ ] Create GitHub repo and push initial commit
- [ ] Write `pyproject.toml` (or `requirements.txt`) with all dependencies pinned
- [ ] Write `docker-compose.yml` with Postgres 15, Redis 7, Qdrant latest
- [ ] Create `.env.example` with all required variables documented
- [ ] Create folder structure (see README)
- [ ] Write skeleton `README.md`
- [ ] Verify `docker compose up -d` starts all three services

**Deliverable:** Runnable empty project with Docker services up

---

### Day 2 — Telegram Ingestion

**Focus:** Pull real messages from authorized sources

**Tasks:**
- [ ] Install Telethon, handle session auth + phone code flow
- [ ] Write `telegram_client.py` — fetch history + listen for new messages
- [ ] Write `sync.py` — store raw JSON to `messages_raw` Postgres table
- [ ] Test with 1–2 authorized channels; confirm 200+ messages stored
- [ ] Add basic error handling (flood wait, connection drops)

**Deliverable:** Working sync script that pulls messages into Postgres

---

### Day 3 — Data Cleaning

**Focus:** Transform noisy raw messages into clean text

**Tasks:**
- [ ] Deduplicate by `(source, message_id)`
- [ ] Strip Telegram formatting (HTML entities, markdown, hyperlinks → keep text)
- [ ] Filter: remove empty, media-only, and extremely short messages (< 10 words)
- [ ] Language filter: keep English (or your target language); log others
- [ ] Normalize whitespace, handle Unicode edge cases
- [ ] Store cleaned version to `data/processed/` as JSONL

**Deliverable:** Cleaned dataset in `data/processed/`

---

### Day 4 — Labeling Strategy

**Focus:** Define what good labels look like before generating any

**Tasks:**
- [ ] Write labeling guidelines document (`docs/labeling_guidelines.md`)
- [ ] Define summary quality criteria (factual, concise, 1–3 sentences)
- [ ] Define importance scale (1=trivial … 5=breaking/critical) with examples
- [ ] Define topic taxonomy (5–10 top-level categories)
- [ ] Create `scripts/label_template.py` that outputs a CSV ready for annotation
- [ ] Generate 10 examples manually as gold-standard reference

**Deliverable:** Labeling guidelines + annotation template ready

---

### Day 5 — Bootstrap Labels

**Focus:** Generate first batch of draft labels at scale

**Tasks:**
- [ ] Use a strong API model (GPT-4o / Claude) or do it yourself for 200–300 messages
- [ ] Apply the prompt template from `docs/training.md`
- [ ] Store draft summaries + importance scores in labeled JSONL
- [ ] Spot-check 20 examples; fix obvious errors

**Deliverable:** First batch of ~200–300 labeled examples

---

### Day 6 — Expand + Quality Control

**Focus:** Reach 400–600 high-quality examples

**Tasks:**
- [ ] Review and edit Day 5 labels (fix factual errors, improve conciseness)
- [ ] Label additional 100–200 examples (prioritize diversity of sources + topics)
- [ ] Check class balance: importance distribution should not be all 3s and 4s
- [ ] Create train/val/test splits (80/10/10); stratify by source + importance
- [ ] Save final splits to `data/labeled/train.jsonl`, `val.jsonl`, `test.jsonl`

**Deliverable:** Final labeled dataset with proper splits

---

### Day 7 — Buffer + EDA

**Focus:** Understand and freeze the dataset

**Tasks:**
- [ ] Open `notebooks/01_eda.ipynb`
- [ ] Plot message length distribution, importance histogram, topic breakdown
- [ ] Check for train/val/test leakage (same message_id in multiple splits)
- [ ] Fix any remaining data quality issues found during EDA
- [ ] Commit final dataset version; tag as `dataset-v1`

**Deliverable:** Locked dataset version + EDA notebook

### Week 1 Exit Criteria
- ✅ 400+ high-quality labeled examples with clean splits
- ✅ Reproducible environment (`docker compose up` works)
- ✅ Ingestion pipeline pulling real messages

---

## Week 2: Fine-Tuning + Evaluation (Days 8–14)

### Day 8 — Training Setup

**Focus:** Get training to run without errors

**Tasks:**
- [ ] Choose final base model (Qwen2.5-3B-Instruct recommended)
- [ ] Write `src/training/prepare_dataset.py` — converts JSONL to HF Dataset
- [ ] Write `src/training/train_sft.py` — SFTTrainer + PEFT/QLoRA
- [ ] Fill in `configs/model.yaml` and `configs/training.yaml`
- [ ] Run on dummy 10-example subset — confirm no crashes

**Deliverable:** Training script runs successfully on dummy data

---

### Day 9 — First Training Run

**Focus:** Train on real data and save the first adapter

**Tasks:**
- [ ] Launch full QLoRA training (2–3 epochs)
- [ ] Monitor loss curve; stop early if val loss diverges
- [ ] Save adapter to `adapters/v1/`
- [ ] Spot-check 5 outputs from the adapter

**Deliverable:** First LoRA adapter checkpoint

---

### Day 10 — Evaluation Harness

**Focus:** Build the tooling to measure quality objectively

**Tasks:**
- [ ] Implement ROUGE scoring (`rouge-score` library)
- [ ] Implement semantic similarity (sentence-transformers)
- [ ] Implement BERTScore
- [ ] Add importance extraction regex + MAE calculation
- [ ] Add latency benchmark (time inference over N examples)
- [ ] Write `scripts/run_eval.py` that runs all metrics

**Deliverable:** `run_eval.py` produces a complete metrics JSON

---

### Day 11 — Base vs. Fine-Tuned Comparison

**Focus:** Quantitative answer: did fine-tuning help?

**Tasks:**
- [ ] Run `run_eval.py` on base model (zero-shot) with test set
- [ ] Run `run_eval.py` on fine-tuned adapter with test set
- [ ] Generate comparison table
- [ ] Save 5 side-by-side sample outputs
- [ ] Write honest 1-page analysis of results

**Deliverable:** Quantitative comparison table + sample outputs

---

### Day 12 — Iterate

**Focus:** Make targeted improvements based on Day 11 results

**Tasks:**
- [ ] Identify top 2–3 failure modes from sample outputs
- [ ] If data quality issue: fix labels and retrain
- [ ] If overfitting: reduce epochs or increase dropout
- [ ] If underfitting: increase LoRA rank or epochs
- [ ] Run second training round if needed; re-evaluate

**Deliverable:** Improved adapter (or documented decision to keep v1)

---

### Day 13 — Inference Service

**Focus:** Clean inference API for use by the pipeline

**Tasks:**
- [ ] Write `src/models/inference.py` — load base + adapter cleanly
- [ ] Write `src/models/summarizer.py` — `summarize(text: str) -> str`
- [ ] Write `src/models/ranker.py` — `rank(text: str) -> int`
- [ ] Batch inference support for efficiency
- [ ] Basic latency test with 50 examples

**Deliverable:** Inference module with clean public API

---

### Day 14 — Buffer + Model Report

**Focus:** Document results and freeze model version

**Tasks:**
- [ ] Complete `docs/evaluation.md` with real numbers
- [ ] Update README evaluation table
- [ ] Commit adapter to `adapters/v1/` (or push to HF Hub)
- [ ] Tag repo as `model-v1`

**Deliverable:** Finalized evaluation report + frozen model

### Week 2 Exit Criteria
- ✅ Working LoRA adapter saved
- ✅ Clear metrics showing improvement (or honest analysis if no gain)
- ✅ Inference module ready for Week 3 integration

---

## Week 3: Core Pipeline + Backend (Days 15–21)

### Day 15 — Ranking + Summarization Pipeline

**Tasks:**
- [ ] Write `src/pipeline/rank_and_summarize.py` — batch processes new messages
- [ ] Integrate summarizer + ranker from Week 2
- [ ] Test on 50 real messages end-to-end
- [ ] Store results back to Postgres

**Deliverable:** Offline pipeline processes a message batch

---

### Day 16 — Embeddings + Qdrant

**Tasks:**
- [ ] Write `src/rag/embeddings.py` — embed messages with sentence-transformers
- [ ] Write `src/rag/vectorstore.py` — create Qdrant collection, upsert vectors
- [ ] Index 200+ messages and run basic similarity query
- [ ] Confirm results are semantically relevant

**Deliverable:** Working vector search in Qdrant

---

### Day 17 — RAG / Q&A

**Tasks:**
- [ ] Write `src/rag/retriever.py` — search → top-k context → generate answer
- [ ] Test `ask("What happened with X?")` returns grounded answer + source links
- [ ] Handle edge case: no relevant context found

**Deliverable:** `ask()` function with source attribution

---

### Day 18 — FastAPI Skeleton

**Tasks:**
- [ ] Write `src/api/main.py` with app factory, middleware, health check
- [ ] Set up dependency injection for DB session, model, Qdrant client
- [ ] Write `src/api/deps.py`
- [ ] Confirm `/health` returns 200

**Deliverable:** FastAPI app starts without errors

---

### Day 19 — Core API Endpoints

**Tasks:**
- [ ] `POST /api/v1/ingest` — triggers ingestion job
- [ ] `POST /api/v1/summarize` — summarizes a batch
- [ ] `GET /api/v1/search` — semantic search
- [ ] `GET /api/v1/digest` — returns latest digest payload
- [ ] Test all endpoints with `httpie` or Swagger UI

**Deliverable:** All four core endpoints functional

---

### Day 20 — Database Models

**Tasks:**
- [ ] Write SQLModel models: `Message`, `Digest`, `User`
- [ ] Write `src/db/session.py` — async SQLAlchemy session
- [ ] Write `src/db/repositories.py` — CRUD operations
- [ ] Run Alembic migrations
- [ ] Test message persistence round-trip

**Deliverable:** Postgres integration complete

---

### Day 21 — Jobs + Redis

**Tasks:**
- [ ] Write `src/jobs/sync_telegram.py` — periodic ingestion job
- [ ] Write `src/jobs/generate_digests.py` — scheduled digest creation
- [ ] Set up Celery (or ARQ) with Redis broker
- [ ] Test jobs trigger and complete without errors

**Deliverable:** Background jobs running on schedule

### Week 3 Exit Criteria
- ✅ API handles ingest → rank → summarize → search end-to-end
- ✅ Data persisted in Postgres; vectors in Qdrant
- ✅ Jobs scheduled via Redis

---

## Week 4: Delivery, Automation & Polish (Days 22–30)

### Day 22 — Digest Generator
**Tasks:**
- [ ] Write `src/delivery/digest.py`
- [ ] Format digest: top-5 important messages with factual summaries from last 24h
- [ ] Deduplicate against `digests` database table to prevent repeat alerts
- [ ] Generate sample digest text and test formatting

---

### Day 23 — WhatsApp Integration
**Tasks:**
- [ ] Set up WhatsApp Cloud API (or Twilio / webhook fallback)
- [ ] Write `src/delivery/whatsapp.py` — send structured text digests
- [ ] Send test digest to your own phone number
- [ ] Fallback: log digest / store in DB if WhatsApp credentials pending

---

### Day 24 — Scheduled Automation (Celery Beat)
**Tasks:**
- [ ] Configure Celery Beat periodic task schedule in `src/jobs/celery_app.py`
- [ ] Add periodic task: hourly Telegram sync + pipeline run
- [ ] Add periodic task: morning executive digest dispatch (e.g. 08:00 AM)
- [ ] Test beat scheduler triggering tasks into Redis

---

### Day 25 — Headless API Integration & Monitoring
**Tasks:**
- [ ] Add digest trigger and history endpoints to FastAPI (`/api/digest/send`, `/api/digest/latest`)
- [ ] Verify complete OpenAPI / ReDoc documentation at `/redoc`
- [ ] Ensure health checks accurately report Redis, Postgres, and Qdrant states

---

### Day 26 — Error Handling + Logging

**Tasks:**
- [ ] Add structured logging (structlog or loguru)
- [ ] Retry logic for Telegram API rate limits and WhatsApp delivery failures
- [ ] Config validation with Pydantic Settings
- [ ] Log all model inference calls with latency

---

### Day 27 — Docker + Deployment

**Tasks:**
- [ ] Finalize `Dockerfile` for API and worker
- [ ] Update `docker-compose.yml` to include API + worker + dashboard
- [ ] Test `docker compose up` from scratch (no local Python env)
- [ ] Optional: deploy to a VPS (DigitalOcean / Railway) for public demo

---

### Day 28 — Documentation

**Tasks:**
- [ ] Complete `docs/architecture.md` with final architecture
- [ ] Update `docs/training.md` with actual hyperparameters used
- [ ] Update `docs/evaluation.md` with real numbers
- [ ] Write `docs/compliance.md`
- [ ] Update README with final evaluation table + demo link

---

### Day 29 — Final Evaluation & Demo

**Tasks:**
- [ ] Re-run full evaluation on final adapter
- [ ] Record a 3–5 minute demo video (screen capture)
- [ ] Write resume bullet with real ROUGE numbers
- [ ] Push everything to GitHub; ensure repo is clean

---

### Day 30 — Buffer + Polish

**Tasks:**
- [ ] Fix any remaining bugs from Day 29 testing
- [ ] Clean up dead code, unused imports
- [ ] Run `pytest` — fix any failing tests
- [ ] Final GitHub push with tag `v1.0.0`

### Week 4 Exit Criteria
- ✅ End-to-end demo path works
- ✅ WhatsApp (or email) digest delivered
- ✅ Dashboard usable
- ✅ Docker Compose works from clean checkout
- ✅ Real evaluation numbers in README

---

## What to Cut If You Fall Behind

| Feature | Cut to |
|---------|--------|
| Multi-task classification | Keep only summarization + importance score |
| WhatsApp production flow | Use email or Telegram bot instead |
| Beautiful UI | Functional Streamlit is enough |
| Advanced hybrid search | Dense vector search only |
| Monitoring / metrics | Basic structured logs |

---

## Success Definition on Day 30

You can say:

> "I built a system that continuously pulls authorized Telegram messages, ranks and summarizes them with a QLoRA-fine-tuned model (showing measurable improvement over the base model), stores them with semantic search, and delivers personalized digests. Here's the adapter, the evaluation numbers, the working demo, and the code."
