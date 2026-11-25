"""
scripts/index_to_qdrant.py
--------------------------
Day 16: Index all processed messages from Postgres into Qdrant
and demonstrate semantic search.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.db.session import db_connection
from src.db.repository import CleanMessageRepo
from src.rag.vector_store import TelegramVectorStore

def main():
    print("[INFO] Connecting to Postgres and Qdrant...")
    vector_store = TelegramVectorStore()

    with db_connection() as conn:
        repo = CleanMessageRepo(conn)
        messages = repo.get_all(limit=1000)
        print(f"[INFO] Fetched {len(messages)} processed messages from PostgreSQL.")

        if not messages:
            print("[WARN] No messages found in messages_clean. Run run_pipeline.py first!")
            return

        # Prepare payload dicts for Qdrant
        payloads = [
            {
                "id": m.id,
                "raw_id": m.raw_id,
                "source": m.source,
                "text": m.text,
                "summary": m.summary,
                "score": m.score,
                "date": m.date,
                "guardrail_passed": m.guardrail_passed,
            }
            for m in messages
        ]

        print("[INFO] Embedding summaries and uploading to Qdrant collection...")
        count = vector_store.upsert_messages(payloads)
        print(f"[SUCCESS] Upserted {count} vectors into Qdrant collection 'telegram_messages'!\n")

    # --- TEST SEMANTIC SEARCH ---
    test_queries = [
        "casting news and actor roles",
        "movie theatrical release dates",
    ]

    print("=" * 70)
    print("LIVE SEMANTIC SEARCH TEST")
    print("=" * 70)

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = vector_store.search(query=query, limit=2)
        for i, hit in enumerate(results, 1):
            print(f"  [{i}] Similarity: {hit['score']:.4f} | Score: {hit['payload']['score']}")
            print(f"      Summary: {hit['payload']['summary']}")
            print(f"      Guardrail: {'Passed' if hit['payload']['guardrail_passed'] else 'Flagged'}")
    print("=" * 70)

if __name__ == "__main__":
    main()