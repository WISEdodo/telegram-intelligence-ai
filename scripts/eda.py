"""
scripts/eda.py
---------------
Day 7: Exploratory Data Analysis on processed dataset.
Prints key metrics, distributions, and verifies data health before Phase 3 training.
"""

import json
from collections import Counter
from pathlib import Path


def analyze_split(name: str, file_path: Path):
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return

    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    msg_lengths = [len(r.get("text", "")) for r in records]
    summary_lengths = [len(r.get("summary", "")) for r in records]
    importance_scores = [r.get("importance", 0) for r in records]

    print(f"\n{'='*20} {name.upper()} SET ({len(records)} items) {'='*20}")
    print(
        f"Message length  (chars): Min={min(msg_lengths)}, Max={max(msg_lengths)}, Avg={sum(msg_lengths)/len(msg_lengths):.1f}"
    )
    print(
        f"Summary length  (chars): Min={min(summary_lengths)}, Max={max(summary_lengths)}, Avg={sum(summary_lengths)/len(summary_lengths):.1f}"
    )

    ratio = (
        sum(summary_lengths) / sum(msg_lengths) if sum(msg_lengths) > 0 else 0
    )
    print(f"Compression ratio      : {ratio:.2f}x of original text")

    counts = Counter(importance_scores)
    print("\nImportance Score Distribution:")
    for score in range(1, 6):
        bar = "#" * counts[score]
        print(f"  Score {score}: {counts[score]:2d} {bar}")


def main():
    base_dir = Path("data/processed")
    analyze_split("Train", base_dir / "train.jsonl")
    analyze_split("Val", base_dir / "val.jsonl")
    analyze_split("Test", base_dir / "test.jsonl")


if __name__ == "__main__":
    main()