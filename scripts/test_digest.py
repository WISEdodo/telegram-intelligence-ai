"""
scripts/test_digest.py
----------------------
Day 22: Test Executive Digest compilation and deduplication.
"""

import sys
from pathlib import Path

# Fix Windows PowerShell console encoding for emojis in digest output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.delivery.digest import DigestCompiler


def main():
    compiler = DigestCompiler()

    print("[1] Compiling digest (first run)...")
    digest = compiler.compile()

    if digest is None:
        print("[INFO] No new messages to compile (already in past digests).")
    else:
        print(f"[SUCCESS] Saved Digest #{digest.id} with {len(digest.message_ids)} messages.\n")
        print(digest.body)

    print("\n[2] Running compile() again to verify no duplicate messages...")
    second_digest = compiler.compile()
    if second_digest is None:
        print("[SUCCESS] Deduplication working: 0 duplicate messages compiled.")
    else:
        print(f"[WARN] Unexpectedly compiled Digest #{second_digest.id}")


if __name__ == "__main__":
    main()