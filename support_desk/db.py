"""SQLite business data: customers, orders, refunds and support tickets (fake demo data)."""
import sqlite3
import uuid
from datetime import date, timedelta

from . import config

DB_PATH = config.BUSINESS_DB  # tests point this at a temp file

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, item TEXT NOT NULL, amount REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('processing','shipped','delivered','cancelled')),
    placed_at TEXT NOT NULL, delivered_at TEXT
);
CREATE TABLE IF NOT EXISTS refunds (
    id TEXT PRIMARY KEY, order_id TEXT NOT NULL, amount REAL NOT NULL, reason TEXT,
    status TEXT NOT NULL, decided_by TEXT NOT NULL, note TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, summary TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _days_ago(n: int) -> str:
    return (date.today() - timedelta(days=n)).isoformat()


def init_db(reset: bool = False) -> None:
    """Create tables and (re)load demo data. With reset=True existing data is wiped."""
    with connect() as conn:
        if reset:
            conn.executescript("DROP TABLE IF EXISTS refunds; DROP TABLE IF EXISTS tickets;"
                               "DROP TABLE IF EXISTS orders; DROP TABLE IF EXISTS customers;")
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]:
            return
        conn.executemany("INSERT INTO customers VALUES (?,?,?)", [
            ("C001", "Ayesha Khan", "ayesha@example.com"),
            ("C002", "Bilal Ahmed", "bilal@example.com"),
            ("C003", "Sara Malik", "sara@example.com"),
        ])
        conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", [
            ("ORD-1001", "C001", "Wireless Earbuds", 39.99, "delivered", _days_ago(9), _days_ago(5)),
            ("ORD-1002", "C001", "Standing Desk", 329.00, "delivered", _days_ago(18), _days_ago(12)),
            ("ORD-1003", "C001", "USB-C Hub", 24.50, "shipped", _days_ago(3), None),
            ("ORD-1004", "C002", "Mechanical Keyboard", 89.00, "delivered", _days_ago(48), _days_ago(40)),
            ("ORD-1005", "C002", "HD Webcam", 59.00, "processing", _days_ago(1), None),
            ("ORD-1006", "C002", "Laptop Stand", 34.00, "delivered", _days_ago(14), _days_ago(8)),
            ("ORD-1007", "C003", "27-inch Monitor", 249.00, "delivered", _days_ago(7), _days_ago(3)),
            ("ORD-1008", "C003", "HDMI Cable", 9.99, "delivered", _days_ago(16), _days_ago(10)),
        ])


def list_customers() -> list[dict]:
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM customers ORDER BY id")]


def get_customer(customer_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM customers WHERE id=?", (customer_id,)).fetchone()
        return dict(row) if row else None


def list_orders(customer_id: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM orders WHERE customer_id=? ORDER BY placed_at DESC", (customer_id,))
        return [dict(r) for r in rows]


def get_order(order_id: str, customer_id: str) -> dict | None:
    """Return the order only if it belongs to this customer."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM orders WHERE id=? AND customer_id=?",
                           (order_id.upper(), customer_id)).fetchone()
        return dict(row) if row else None


def cancel_order(order_id: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE orders SET status='cancelled' WHERE id=?", (order_id,))


def refunds_for_order(order_id: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM refunds WHERE order_id=? ORDER BY created_at", (order_id,))
        return [dict(r) for r in rows]


def create_refund(order_id: str, amount: float, reason: str, status: str, decided_by: str, note: str = "") -> str:
    refund_id = "RF-" + uuid.uuid4().hex[:6].upper()
    with connect() as conn:
        conn.execute("INSERT INTO refunds VALUES (?,?,?,?,?,?,?,?)",
                     (refund_id, order_id, amount, reason, status, decided_by, note, date.today().isoformat()))
    return refund_id


def create_ticket(customer_id: str, summary: str) -> str:
    ticket_id = "TCK-" + uuid.uuid4().hex[:6].upper()
    with connect() as conn:
        conn.execute("INSERT INTO tickets (id, customer_id, summary, created_at) VALUES (?,?,?,?)",
                     (ticket_id, customer_id, summary, date.today().isoformat()))
    return ticket_id


if __name__ == "__main__":
    init_db(reset=True)
    print(f"Seeded demo data in {DB_PATH}")
