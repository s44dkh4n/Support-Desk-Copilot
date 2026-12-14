"""Settings read from environment variables (.env supported)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

BUSINESS_DB = DATA_DIR / "support.db"        # customers, orders, refunds, tickets
CHECKPOINT_DB = DATA_DIR / "checkpoints.db"  # persistence: conversation state per thread
MEMORY_DB = DATA_DIR / "memory.db"           # long-term memory shared across threads

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")

REFUND_AUTO_LIMIT = float(os.getenv("REFUND_AUTO_LIMIT", "50"))
RETURN_WINDOW_DAYS = int(os.getenv("RETURN_WINDOW_DAYS", "30"))
STM_MAX_MESSAGES = int(os.getenv("STM_MAX_MESSAGES", "14"))
STM_KEEP_MESSAGES = int(os.getenv("STM_KEEP_MESSAGES", "6"))
