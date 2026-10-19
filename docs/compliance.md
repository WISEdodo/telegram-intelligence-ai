# Compliance & Ethics — Telegram Intelligence AI

## Overview

This document outlines the compliance framework, data handling policies, and ethical guidelines for the Telegram Intelligence AI project.

> **Important:** This is a portfolio/research project. If you adapt it for production use, consult a legal professional for jurisdiction-specific guidance.

---

## 1. Telegram Data Collection

### Authorized Sources Only

| Source Type | Allowed? | Requirements |
|-------------|----------|-------------|
| Your own Telegram account messages | ✅ Yes | No additional consent needed |
| Public channels you subscribe to | ✅ Yes | Check channel's terms of service |
| Private groups you are a member of | ⚠️ Conditional | All members must be informed and consent |
| Direct messages from other users | ❌ No | Requires explicit consent from each party |
| Any channel/group you are NOT a member of | ❌ No | Not authorized under Telegram ToS |

### Telegram API Terms of Service

- Use only the official Telegram API (via Telethon or Pyrogram) — no scraping
- Respect rate limits and flood wait signals
- Do not use bot tokens to impersonate users
- Reference: [Telegram API Terms of Service](https://core.telegram.org/api/terms)

### Data Retention

- Raw message dumps (`data/raw/`) are **gitignored** — never committed to version control
- Implement a configurable retention window (default: 90 days)
- Provide a data deletion mechanism

---

## 2. Personal Data Handling

### What Counts as Personal Data

Under GDPR and similar frameworks, the following are personal data if they can identify an individual:
- Telegram usernames, display names, or phone numbers in message metadata
- Message text that contains names, locations, or other PII

### Mitigations

| Risk | Mitigation |
|------|-----------|
| User IDs in message metadata | Hash or pseudonymize sender IDs before storing in DB |
| PII in message text | Log a warning; optionally apply NER-based PII masking before indexing |
| Qdrant vector store contains summaries | Ensure summaries don't reproduce raw PII |
| WhatsApp recipients | Only send to opted-in phone numbers |

### `.env` Security

- Never commit `.env` to version control (it is in `.gitignore`)
- Rotate API keys if they are accidentally exposed
- Store production secrets in a secrets manager (AWS Secrets Manager, HashiCorp Vault, etc.)

---

## 3. WhatsApp Delivery

### Meta / WhatsApp Cloud API Policies

- Messages may only be sent to users who have **explicitly opted in** to receive them
- Use **approved message templates** for outbound messages
- Respect opt-out requests immediately (remove from recipient list)
- Reference: [WhatsApp Business Policy](https://www.whatsapp.com/legal/business-policy/)

### Checklist Before Sending

- [ ] Recipient has provided explicit consent to receive automated digests
- [ ] An unsubscribe mechanism is documented and working
- [ ] Message template has been approved by Meta
- [ ] No unsolicited bulk messaging

---

## 4. AI / Model Compliance

### Training Data

- The model is fine-tuned only on messages from authorized sources (as above)
- No copyrighted content is reproduced verbatim in summaries
- Summaries are transformative — they convey meaning, not copy text

### Model Outputs

- The system generates **summaries**, not verbatim reproductions
- Outputs are labeled as AI-generated in the dashboard
- A feedback mechanism exists so users can flag incorrect or harmful summaries

### Bias & Fairness

- The importance ranking model may reflect biases in the labeling data
- Document any known biases in `docs/evaluation.md`
- Do not use the importance score for high-stakes automated decisions without human review

---

## 5. Open-Weight Model Licenses

| Model | License | Commercial Use |
|-------|---------|---------------|
| Qwen2.5-3B-Instruct | Apache 2.0 | ✅ Allowed |
| Llama-3.2-3B-Instruct | Llama 3.2 Community License | ⚠️ Check usage policy |
| Sentence Transformers (all-MiniLM-L6-v2) | Apache 2.0 | ✅ Allowed |

Always verify the current license before using a model for commercial purposes.

---

## 6. Compliance Checklist

### Before Running the System

- [ ] I have read and agree to Telegram's API Terms of Service
- [ ] I am only ingesting messages from sources I am authorized to access
- [ ] No private DMs are being ingested without explicit consent from all parties
- [ ] The `.env` file is gitignored and secrets are not committed to version control

### Before Deploying

- [ ] Recipient consent mechanism is implemented
- [ ] Unsubscribe / opt-out mechanism is working
- [ ] WhatsApp message templates are approved
- [ ] Logs do not contain raw PII (phone numbers, full names)
- [ ] Data retention policy is configured
- [ ] `README.md` compliance section is accurate

### Ongoing

- [ ] Regularly review Telegram ToS for changes
- [ ] Monitor WhatsApp Cloud API policy updates
- [ ] Respond to data deletion requests within 30 days
- [ ] Review model outputs periodically for quality and bias issues

---

## 7. Responsible AI Statement

This project is intended as a productivity tool for the legitimate processing of information from authorized communication channels. The system:

1. **Does not** surveil or monitor individuals without consent
2. **Does not** enable unauthorized access to private communications
3. **Does not** reproduce copyrighted content at scale
4. **Does** include mechanisms for users to review, correct, and delete AI-generated summaries
5. **Does** document model limitations and potential failure modes

If you identify a compliance concern, open a GitHub issue or contact the maintainer directly.
