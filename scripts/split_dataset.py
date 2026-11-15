"""
scripts/split_dataset.py
-------------------------
Day 6: Deduplicate, sort chronologically, and create train/val/test splits.
Outputs:
  - data/processed/train.jsonl (70%)
  - data/processed/val.jsonl   (15%)
  - data/processed/test.jsonl  (15%)
"""

import sys
import json
from pathlib import Path

# Fix path to root
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

INPUT_FILE = Path("data/labeled/llm_labels.jsonl")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not INPUT_FILE.exists():
        print(f"Error: {INPUT_FILE} does not exist!")
        return

    # 1. Deduplicate by message_id
    records = {}
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                records[obj["message_id"]] = obj

    data = list(records.values())
    total = len(data)
    print(f"Total unique records: {total}")

    # 2. Sort chronologically (oldest -> newest) to prevent data leakage
    data.sort(key=lambda x: str(x.get("date", "")))

    # 3. Time-based 70 / 15 / 15 split
    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    def save_jsonl(path: Path, items: list[dict]):
        with open(path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")

    save_jsonl(PROCESSED_DIR / "train.jsonl", train_data)
    save_jsonl(PROCESSED_DIR / "val.jsonl", val_data)
    save_jsonl(PROCESSED_DIR / "test.jsonl", test_data)

    print(f"[SPLIT COMPLETE]")
    print(f"  Train: {len(train_data)} records -> data/processed/train.jsonl")
    print(f"  Val:   {len(val_data)} records -> data/processed/val.jsonl")
    print(f"  Test:  {len(test_data)} records -> data/processed/test.jsonl (LOCKED)")


if __name__ == "__main__":
    main()