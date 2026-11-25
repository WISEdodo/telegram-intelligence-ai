"""
scripts/test_rag.py
-------------------
Day 17: Interactive test for the Telegram RAG Question-Answering engine.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.rag.qa import TelegramRAG

def main():
    rag = TelegramRAG()

    questions = [
        "What is the release date and cast of 'The Rescue'?",
        "What horror director news do we have?",
        "Did Apple announce a new electric car?",  # Negative test: Not in data!
    ]

    print("=" * 70)
    print("TELEGRAM INTELLIGENCE RAG Q&A TEST")
    print("=" * 70)

    for q in questions:
        print(f"\n❓ Question: {q}")
        result = rag.answer(q, top_k=3)
        print(f"🤖 Answer:\n{result['answer']}")
        print("\n📚 Sources used:")
        for i, s in enumerate(result['sources'], 1):
            p = s['payload']
            print(f"   [{i}] (Sim: {s['score']:.4f}) {p.get('summary')}")
        print("-" * 70)

if __name__ == "__main__":
    main()