import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from support_desk import db  # noqa: E402


@pytest.fixture(autouse=True)
def demo_db(tmp_path, monkeypatch):
    """Every test gets its own freshly seeded business database."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "support.db")
    db.init_db()
