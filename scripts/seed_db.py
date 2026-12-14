"""Reset the demo database: python scripts/seed_db.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from support_desk import db  # noqa: E402

db.init_db(reset=True)
print(f"Seeded demo data in {db.DB_PATH}")
