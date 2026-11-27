# 📚 Phase-Wise Learning Roadmap
# Telegram Intelligence AI — Build to Learn

## How to Use This Guide

This roadmap restructures the 30-day plan into **6 progressive learning phases**.
Each phase:
- Teaches you **specific skills** before you write code
- Has a **mini-project milestone** you can show and explain
- Builds directly on the previous phase — nothing is wasted
- Includes **"What to Google"** so you learn to find answers yourself

> **Golden Rule:** Understand before copy-pasting. If you don't know what a line does, look it up first.

---

## 🗺️ Phase Overview

```
Phase 1 ──► Phase 2 ──► Phase 3 ──► Phase 4 ──► Phase 5 ──► Phase 6
 Python &    Data         LLM          RAG &        Full        Deploy
 Setup       Pipeline     Fine-Tune    Backend      System      & Eval
 (Days 1-3)  (Days 4-7)  (Days 8-14) (Days 15-21) (Days 22-26) (Days 27-30)
```

---

## Phase 1 — Environment & Data Ingestion (Days 1–3)

### 🎯 Learning Goals
- Set up a professional Python project structure
- Understand Docker and why we use containers
- Learn how APIs work by connecting to Telegram

### 📖 Study Before Coding (1–2 hours)

| Topic | What to Read/Watch |
|-------|--------------------|
| Python virtual environments | `python -m venv` and `pip install -e .` |
| What is Docker? | Read: "Docker in 10 minutes" (YouTube) |
| What is an API? | Read: REST vs messaging APIs |
| Telegram MTProto | Skim: https://core.telegram.org/mtproto |

### 🛠️ What You Build

**Day 1 — Project skeleton + Docker**
```
What you learn:
  - Why pyproject.toml > requirements.txt
  - What each Docker service (Postgres, Redis, Qdrant) actually does
  - How .env files keep secrets out of git

Task: Run `docker compose up -d` and confirm all 3 services are healthy.
```

**Day 2 — Telegram ingestion**
```
What you learn:
  - How OAuth-style auth works (phone code flow)
  - What async/await means in Python (Telethon is async)
  - How to store raw data without losing anything

Task: Write a script that pulls 100 messages from a public channel
      and prints them to the terminal.
```

**Day 3 — Store to database**
```
What you learn:
  - What PostgreSQL is and why we don't just use JSON files
  - Basic SQL: INSERT, SELECT, WHERE
  - What an ORM (SQLAlchemy) does and why it's useful

Task: Store those 100 messages in a Postgres table. Query them back.
```

### ✅ Phase 1 Exit Milestone
> "I can pull messages from Telegram and store them in a database."

Show someone: Run your sync script, then query the DB and show 10 messages.

---

## Phase 2 — Data Engineering (Days 4–7)

### 🎯 Learning Goals
- Understand what "data quality" means and why it matters for ML
- Learn to design a labeling schema
- Build your first real dataset

### 📖 Study Before Coding (2–3 hours)

| Topic | What to Read/Watch |
|-------|--------------------|
| What is a dataset for NLP? | Read about HuggingFace Datasets library |
| What is JSONL format? | Why ML datasets use line-delimited JSON |
| What is data labeling? | Read about annotation and inter-annotator agreement |
| Train/val/test splits | Why we need 3 splits, not just train + test |

### 🛠️ What You Build

**Day 4 — Labeling design**
```
What you learn:
  - How to define a clear annotation schema
  - What makes a "good" summary (concise, factual, complete)
  - Why importance scores need calibration examples

Task: Write 10 example summaries by hand. This forces you to feel
      what "good" means before automating it.
```

**Day 5 — Bootstrap labels with an LLM**
```
What you learn:
  - How to write a good prompt (prompt engineering basics)
  - What "few-shot prompting" means
  - How to call an LLM API (OpenAI / Claude) from Python

Task: Use an API to generate 200 draft summaries. Review 20 of them.
```

**Day 6 — Dataset splits**
```
What you learn:
  - Why time-based splits are better than random for message data
  - What "data leakage" is and how it ruins evaluation
  - How to use HuggingFace datasets.DatasetDict

Task: Create train.jsonl (360), val.jsonl (80), test.jsonl (80).
      LOCK the test set. Never touch it until evaluation day.
```

**Day 7 — Exploratory Data Analysis**
```
What you learn:
  - pandas basics (read_json, describe, value_counts)
  - matplotlib / plotly for quick charts
  - How to spot data problems before training

Task: Open 01_eda.ipynb. Answer: What's the average message length?
      What's the importance distribution? Any duplicates?
```

### ✅ Phase 2 Exit Milestone
> "I have a clean, labeled dataset ready for model training."

Show someone: The EDA notebook with charts. Explain why you made each split decision.

---

## Phase 3 — LLM Fine-Tuning (Days 8–14)

### 🎯 Learning Goals (Most Important Phase)
- Understand what fine-tuning actually does mathematically
- Learn LoRA/QLoRA — the most important PEFT technique right now
- Train your first model and measure whether it worked

### 📖 Study Before Coding (4–5 hours — invest here)

| Topic | Resource |
|-------|----------|
| How Transformers work | "Attention Is All You Need" summary (not the full paper) |
| What is fine-tuning? | "Fine-tuning LLMs" — Hugging Face blog |
| What is LoRA? | "LoRA: Low-Rank Adaptation" paper summary |
| What is QLoRA? | "QLoRA: Efficient Finetuning" — read the abstract |
| What is PEFT? | Hugging Face PEFT docs introduction |
| What is SFTTrainer? | TRL library docs — SFTTrainer section |
| 4-bit quantization | "BitsAndBytes" library introduction |

> **Key Concepts to Understand Before Day 8:**
> - Why we use LoRA instead of full fine-tuning (GPU memory)
> - What "rank" means in LoRA (r=16 means you're learning two 16-dim matrices)
> - What 4-bit quantization does to model weights

### 🛠️ What You Build

**Day 8 — Training script (run on dummy data)**
```
What you learn:
  - How to format training examples (prompt template matters a lot)
  - What BitsAndBytesConfig does
  - What LoraConfig parameters mean (r, alpha, target_modules)
  - SFTTrainer vs Trainer — what's different

Key question to answer yourself:
  "Why do we add LoRA adapters to q_proj and v_proj specifically?"
```

**Day 9 — First real training run**
```
What you learn:
  - How to read a loss curve (train loss vs val loss)
  - What overfitting looks like in loss curves
  - How to use `nvidia-smi` to monitor GPU usage
  - What a checkpoint is and why we save them

Watch during training:
  - Does train loss go down steadily? ✅
  - Does val loss follow? ✅
  - Does val loss go UP while train loss goes down? ❌ Overfitting!
```

**Day 10 — Evaluation harness**
```
What you learn:
  - What ROUGE measures (n-gram overlap — NOT meaning)
  - Why ROUGE alone is insufficient (semantic similarity is better)
  - What BERTScore measures (contextual token similarity)
  - Why we need multiple metrics

Common mistake: High ROUGE ≠ good summary. A summary that repeats
the source word-for-word scores high ROUGE but is useless.
```

**Day 11 — Compare base vs fine-tuned**
```
What you learn:
  - How to run the same prompt through two different models
  - How to interpret metric differences (what's a meaningful gain?)
  - How to write an honest technical analysis

KEY LEARNING: If fine-tuning doesn't help much with 500 examples,
that is a valid result. Document WHY, not just WHAT.
```

**Days 12–14 — Iterate + inference module**
```
What you learn:
  - How hyperparameter tuning works (learning rate, epochs)
  - How to load a LoRA adapter at inference time
  - Batching for efficient inference

Build: summarize(text) → str and rank(text) → int functions
```

### ✅ Phase 3 Exit Milestone
> "I trained a LoRA adapter and can prove it works (or explain why it doesn't)."

Show someone: The evaluation table. Show two outputs side-by-side (base vs fine-tuned).
Explain what ROUGE-1 means in plain English.

---

## Phase 4 — RAG & Backend (Days 15–21)

### 🎯 Learning Goals
- Understand how vector databases work
- Build a Retrieval-Augmented Generation (RAG) system from scratch
- Learn FastAPI and REST API design

### 📖 Study Before Coding (3–4 hours)

| Topic | Resource |
|-------|----------|
| What are embeddings? | "Word2Vec" → "Sentence Transformers" progression |
|c |
| What is RAG? | LangChain RAG tutorial introduction |
| FastAPI basics | FastAPI official tutorial (first 3 chapters) |
| What is async Python? | asyncio basics — `async def`, `await` |
| REST API design | HTTP methods: GET/POST/PUT/DELETE |

### 🛠️ What You Build

**Day 15 — Summarization pipeline**
```
What you learn:
  - Batch processing patterns (don't call model one-by-one)
  - How to handle failures gracefully (try/except + logging)
  - Why idempotency matters for pipelines

Build: A script that processes 50 messages end-to-end and saves results.
```

**Day 16 — Embeddings + Qdrant**
```
What you learn:
  - How sentence-transformers convert text → 768-dim vector
  - What cosine similarity means geometrically
  - How Qdrant stores and indexes vectors for fast search

Experiment: Embed "stock market crash" and "equity markets fell sharply".
            What's their cosine similarity? (Should be > 0.8)
```

**Day 17 — RAG / Q&A**
```
What you learn:
  - The RAG pattern: retrieve → augment prompt → generate
  - Why RAG reduces hallucination (model sees real context)
  - How to format source citations

Build: ask("What happened with Bitcoin today?") → answer + [source links]
```

**Days 18–21 — FastAPI + Database + Jobs**
```
What you learn:
  - Dependency injection pattern (why not global variables)
  - Pydantic models for request/response validation
  - SQLAlchemy async sessions
  - Celery task queues — what "worker" and "broker" mean

Build: 4 working API endpoints + background jobs running on schedule
```

### ✅ Phase 4 Exit Milestone
> "I have a working API that can ingest, search, and summarize messages."

Show someone: Open Swagger UI at localhost:8000/docs. Demo each endpoint live.

---

## Phase 5 — Automated Delivery & Scheduled Backend (Days 22–26)

### 🎯 Learning Goals (Headless Backend Architecture)
- Build an automated executive reporting and digest compilation service
- Integrate with an external messaging API (WhatsApp / Telegram notifications)
- Configure periodic background automation with Celery Beat and Redis
- Implement end-to-end headless integration testing and audit logging

### 📖 Study Before Coding (1–2 hours)

| Topic | Resource |
|-------|----------|
| Celery Beat & Periodic Tasks | Celery documentation on periodic tasks / crontab |
| WhatsApp Cloud API / Messaging | Meta developer docs — send message tutorial / Twilio API |
| Digest Formatting & Deduplication | Best practices for idempotent summary notifications |

### 🛠️ What You Build

**Days 22–23 — Executive Digest Compilation + WhatsApp Delivery**
```
What you learn:
  - How to aggregate and rank high-importance intelligence records
  - How to prevent duplicate notifications by querying sent history
  - Formatting markdown and structured text for mobile messaging
  - Sending automated HTTP requests with retry logic via httpx

Build: A service in src/delivery/ that compiles top 24h news and dispatches to WhatsApp.
```

**Days 24–25 — Periodic Automation with Celery Beat**
```
What you learn:
  - What Celery Beat does (the scheduler clock for Redis workers)
  - How to configure crontab expressions for periodic background jobs
  - Coordinating ingestion, AI summarization, and vector indexing on a schedule

Build: Background scheduler running hourly channel syncs + daily morning digests.
```

**Day 26 — Headless End-to-End Integration Test**
```
What you learn:
  - Integration testing across multiple decoupled backend services
  - Tracing messages from Telegram → Postgres → Celery/LoRA → Qdrant → WhatsApp
  - Structured logging and pipeline health diagnostics

Task: Run the complete headless autonomous loop end-to-end.
```

### ✅ Phase 5 Exit Milestone
> "The backend system operates autonomously: new messages are fetched, summarized with LoRA, indexed in Qdrant, and executive briefings are pushed to WhatsApp on schedule."

Show someone: Trigger the scheduled digest job and show the real-time WhatsApp alert arriving on your phone.

---

## Phase 6 — Deployment, Evaluation & Documentation (Days 27–30)

### 🎯 Learning Goals
- Understand Docker multi-container deployment
- Learn to write technical documentation like a professional
- Measure and report results honestly

### 📖 Study Before Coding (1 hour)

| Topic | Resource |
|-------|----------|
| Dockerfile best practices | "Multi-stage Docker builds" |
| docker compose services | How depends_on and healthcheck work |
| Writing good READMEs | "Make a README" — makeareadme.com |

### 🛠️ What You Build

**Day 27 — Docker everything**
```
What you learn:
  - Multi-stage Dockerfile (build stage vs runtime stage)
  - Environment variable injection at container runtime
  - How docker compose networking works (services talk by name)

Test: Delete your local Python venv. Can you still run the system?
      `docker compose up` should be the ONLY command needed.
```

**Day 28 — Final documentation**
```
What you learn:
  - How to write an architecture diagram
  - What belongs in a README vs in /docs
  - How to write a compliance statement

Fill in: docs/evaluation.md with real numbers.
         README evaluation table with final metrics.
```

**Day 29 — Final evaluation + demo recording**
```
What you learn:
  - How to present technical results to a non-technical audience
  - What metrics to highlight in a resume bullet

Record: A 3-5 minute screen recording:
  1. Show the running system (docker compose up)
  2. Demo the dashboard (search, digest, eval results)
  3. Show a WhatsApp message arriving
  4. Explain one metric improvement briefly
```

**Day 30 — Polish + tag**
```
Tasks:
  - Run pytest, fix any failures
  - Clean dead code and TODO comments
  - Push final version: git tag v1.0.0
  - Update resume bullet with REAL numbers
```

### ✅ Phase 6 Exit Milestone
> "The project is fully deployed, documented, and demo-ready."

---

## 🧠 Progressive Skill Map

```
Phase 1    Python • Docker • APIs • async • SQL
  │
  ▼
Phase 2    Data Engineering • Annotation • pandas • HuggingFace Datasets
  │
  ▼
Phase 3    Transformer Architecture • LoRA • QLoRA • PEFT • Evaluation Metrics
  │        ← This is the hardest phase. Spend extra time here. →
  ▼
Phase 4    Embeddings • Vector Search • RAG • FastAPI • Celery
  │
  ▼
Phase 5    Celery Beat • WhatsApp API • Headless Automation • Logging
  │
  ▼
Phase 6    Docker Deployment • Documentation • Presentation
```

---

## ⚠️ Common Learning Mistakes to Avoid

| Mistake | Better Approach |
|---------|----------------|
| Copy-pasting code without reading it | Read every line. If you don't know what it does, look it up. |
| Skipping the study section and jumping to code | 1 hour of understanding saves 5 hours of debugging. |
| Treating Phase 3 (fine-tuning) as a black box | This is the core skill. Understand what LoRA rank means. |
| Panicking when Phase 3 doesn't improve the model | An honest null result + analysis is better than fake gains. |
| Moving on before the exit milestone works | Each phase MUST work before starting the next. |
| Not committing after each day | `git commit` every single day. It's your learning journal. |

---

## 📌 Daily Learning Routine (Recommended)

```
⏰ Session 1 (90 min): Read / study the concepts for today
⏰ Session 2 (2 hrs):  Write the code for today's task
⏰ Session 3 (30 min): Test it. Fix bugs. Commit.
📝 End of day:         Write 3 sentences: "Today I learned... I struggled with... Tomorrow I will..."
```

---

## 🚀 Where to Start Right Now

1. Open your terminal in the project folder
2. Read `docs/architecture.md` — understand the big picture first
3. Start Phase 1, Day 1: install Docker Desktop and run:
   ```bash
   docker compose up -d
   ```
4. Confirm all 3 services are green, then commit your first change.

You're building a real ML system. Take it one phase at a time.
