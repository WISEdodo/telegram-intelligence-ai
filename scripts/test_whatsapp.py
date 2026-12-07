"""
scripts/test_whatsapp.py
------------------------
Day 23: Test chunking and WhatsApp delivery on unsent digests.
"""

import sys
import logging
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

from src.db.session import db_connection
from src.db.repository import DigestRepo
from src.delivery.whatsapp import WhatsAppClient


def main():
    client = WhatsAppClient()
    mode = "LIVE" if client.is_configured else "DRY RUN (no Meta token in .env)"
    print(f"[INFO] WhatsApp Client Mode: {mode}")

    with db_connection() as conn:
        unsent = DigestRepo(conn).list_unsent()

    if not unsent:
        print("[INFO] No unsent digests found in PostgreSQL.")
        return

    for digest in unsent:
        print(f"\n[INFO] Delivering Digest #{digest.id} ({len(digest.body)} chars)...")
        parts = client.deliver_digest(digest)
        print(f"[SUCCESS] Processed Digest #{digest.id} in {parts} WhatsApp chunk(s).")


if __name__ == "__main__":
    main()