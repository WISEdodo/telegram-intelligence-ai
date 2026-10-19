# Evaluation Report — Base Model vs. Fine-Tuned Model

## Overview

This document describes the evaluation methodology, metrics, and results comparing the **base model** (Qwen2.5-3B-Instruct, zero-shot) against the **fine-tuned model** (QLoRA adapter trained on our labeled dataset).

> **Note:** Fill in the "Fine-Tuned" column after running `scripts/run_eval.py` on Day 11/29.

---

## 1. Evaluation Setup

### Test Set

| Property | Value |
|----------|-------|
| Size | ~80 examples |
| Source | Held-out split (never seen during training) |
| Format | JSONL — same schema as training data |
| Time range | Stratified to cover all sources + topic categories |

### Models Compared

| ID | Description |
|----|-------------|
| `base` | `Qwen/Qwen2.5-3B-Instruct` — zero-shot with our prompt template |
| `finetuned` | Same base + LoRA adapter from `adapters/v1/` |

### Hardware

| Component | Spec |
|-----------|------|
| GPU | NVIDIA RTX 3090 / A100 (fill in actual) |
| VRAM | 24 GB |
| Inference dtype | bfloat16 / 4-bit |

---

## 2. Metrics

### 2.1 ROUGE Scores

ROUGE measures n-gram overlap between generated and reference summaries.

| Metric | Description |
|--------|-------------|
| ROUGE-1 | Unigram overlap |
| ROUGE-2 | Bigram overlap |
| ROUGE-L | Longest common subsequence |

### 2.2 Semantic Similarity

Cosine similarity between sentence-transformer embeddings of the generated summary and the reference summary.

- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Score range:** 0.0–1.0 (higher = more semantically similar)

### 2.3 BERTScore

Contextual token-level similarity using a pre-trained BERT model.

- **Model:** `microsoft/deberta-xlarge-mnli`
- **Reports:** Precision, Recall, F1

### 2.4 Importance Ranking Accuracy

Since each message has a ground-truth importance label (1–5), we measure how well each model predicts it.

- **Metric:** Mean Absolute Error (MAE) and exact-match accuracy
- Extracted from the model's output text with a regex parser

### 2.5 Latency

Wall-clock time from input token encoding to full output decoding.

- **Environment:** Single GPU, batch size 1
- **Reported as:** Median ± IQR over 80 test examples

---

## 3. Results

### Summary Metrics

| Metric | Base Model | Fine-Tuned | Δ |
|--------|-----------|------------|---|
| ROUGE-1 (F1) | TBD | TBD | TBD |
| ROUGE-2 (F1) | TBD | TBD | TBD |
| ROUGE-L (F1) | TBD | TBD | TBD |
| Semantic Similarity | TBD | TBD | TBD |
| BERTScore F1 | TBD | TBD | TBD |
| Importance MAE | TBD | TBD | TBD |
| Importance Accuracy | TBD | TBD | TBD |
| Median Latency (s) | TBD | TBD | TBD |

### Sample Outputs

> Fill in 5 representative examples after running evaluation.

**Example 1**

| | Text |
|--|------|
| **Source** | *Original message text here* |
| **Reference Summary** | *Human-written reference* |
| **Base Output** | *Model zero-shot output* |
| **Fine-Tuned Output** | *Adapter output* |

---

## 4. Running the Evaluation

```bash
# Run full evaluation suite
python scripts/run_eval.py \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --adapter adapters/v1/ \
  --test-data data/labeled/test.jsonl \
  --output data/evaluation/results.json \
  --samples 5   # also saves 5 side-by-side samples
```

**Output files:**

```
data/evaluation/
├── results.json          # full metrics dict
├── samples.jsonl         # side-by-side comparisons
└── latency.csv           # per-example timing
```

Open `notebooks/02_eval_report.ipynb` to visualize results.

---

## 5. Interpretation Guide

| Scenario | What it means |
|----------|--------------|
| ROUGE-1 ↑ ≥ 3 points | Clear summarization improvement from fine-tuning |
| Semantic sim ↑ ≥ 0.05 | Model captures meaning better |
| Importance MAE ↓ | Better importance calibration |
| Latency ↑ (adapter loaded) | Expected; acceptable if < 2x base latency |
| Fine-tuned worse than base | Dataset quality issue or overfitting — document honestly |

> **Important:** If fine-tuning does not produce a measurable improvement, document that clearly with analysis. An honest "no significant gain with N=500 examples" is a valid and credible result for a portfolio project.

---

## 6. Failure Analysis

After running evaluation, categorize errors:

| Category | Count | Example |
|----------|-------|---------|
| Hallucinated facts | TBD | Model adds information not in source |
| Too verbose | TBD | Summary longer than source |
| Too brief | TBD | Missing key facts |
| Wrong importance | TBD | Rates breaking news as 2/5 |
| Format errors | TBD | Doesn't follow "Summary: ... Importance: X/5" |

---

## 7. Evaluation Checklist

- [ ] Test set is fully held out (not seen during training or hyperparameter tuning)
- [ ] Both models use identical prompt templates
- [ ] Inference uses the same temperature (0.0 for reproducibility)
- [ ] Latency measured on the same hardware
- [ ] Results committed to `data/evaluation/` and referenced in README
- [ ] Notebook `02_eval_report.ipynb` renders cleanly
- [ ] Resume bullet updated with real numbers
