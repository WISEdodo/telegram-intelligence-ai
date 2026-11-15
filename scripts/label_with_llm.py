"""
scripts/label_with_llm.py
--------------------------
Day 5: Fetch messages from DB and label them using an LLM.
Outputs: data/labeled/llm_labels.jsonl
Run: uv run python scripts/label_with_llm.py
"""

import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import sys

# Fix Python Path to allow importing src even when running from a script
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# ── Must load .env BEFORE importing src.db (it reads settings on import) ──
load_dotenv()

from src.db import db_connection, RawMessageRepo

# ── Config ────────────────────────────────────────────────────────────────
OUTPUT_PATH = Path("data/labeled/llm_labels.jsonl")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

CHANNEL = "@IPAPKORN"
LIMIT   = 200

# ── Groq API Client (OpenAI-compatible) ───────────────────────────────────
api_key = os.getenv("GROQ_API_KEY")
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
)

# ── Few-shot examples (from your hand-written labels) ─────────────────────
FEW_SHOT = """
Example 1:
Text: "Elon Musk has reportedly invested around $1 billion into Skydance."
Output: {"summary": "Elon Musk invested ~$1B into Skydance, the merged Warner Bros/Paramount company.", "importance": 3, "importance_reason": "Major investment involving a prominent figure."}

Example 2:
Text: "WE DESERVED A PROPER SOLO HULK MOVIE IN THE MCU."
Output: {"summary": "User opinion that Hulk deserves a solo MCU film.", "importance": 1, "importance_reason": "Opinion, no factual announcement."}
"""

# ── Prompt builder ────────────────────────────────────────────────────────
def build_prompt(text: str) -> str:
    return f"""You are a news analyst. Label the Telegram message below.
Return ONLY a JSON object with these keys:
- summary: 1-2 sentence factual summary
- importance: integer 1-5 (1=noise, 5=breaking news)
- importance_reason: brief explanation

{FEW_SHOT}

Now label this message:
Text: "{text}"

Return only valid JSON, nothing else."""

# ── Label one message ─────────────────────────────────────────────────────
def label_message(text: str) -> dict | None:
    try:
        response = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[
                {"role": "user", "content": build_prompt(text)}
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()
        return json.loads(raw)
    except Exception as e:
        print(f"  [Error] {e}")
        return None

# ── Main ──────────────────────────────────────────────────────────────────
def main():
    # 1. Fetch messages from DB
    print(f"Fetching up to {LIMIT} messages from {CHANNEL}...")
    with db_connection() as conn:         # ← notice the () !
        repo = RawMessageRepo(conn)
        messages = repo.get_by_source(CHANNEL, limit=LIMIT)
    print(f"Got {len(messages)} messages.")

    # 2. Label each one and write to JSONL
    labeled = 0
    with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
        for i, msg in enumerate(messages):
            print(f"[{i+1}/{len(messages)}] Labeling message {msg.message_id}...")

            result = label_message(msg.text)
            if result is None:
                continue

            # Add the original fields alongside the LLM output
            record = {
                "message_id": msg.message_id,
                "source":     msg.source,
                "text":       msg.text,
                "date":       str(msg.date),
                "summary":    result.get("summary", ""),
                "importance": result.get("importance", 0),
                "importance_reason": result.get("importance_reason", ""),
            }

            f.write(json.dumps(record) + "\n")
            labeled += 1

            time.sleep(0.5)  # be polite to the API — avoid rate limits

    print(f"\n[DONE] {labeled} messages labeled -> {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
