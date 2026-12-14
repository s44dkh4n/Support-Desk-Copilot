"""Tools the agents can call. The customer id always comes from the run config, never from the LLM,
so one customer can never read or change another customer's data."""
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from . import db

HELP_ARTICLES = [
    ("wifi-connect", "wifi wireless connect connection pairing bluetooth",
     "Hold the power button for 10 seconds to reset, remove the device from your phone's Bluetooth list, then pair again."),
    ("no-power", "power battery charge charging turn on dead",
     "Try a different cable and wall adapter, charge for 30 minutes, then hold power for 10 seconds."),
    ("firmware", "firmware update software version app",
     "Open the companion app, go to Settings > Device > Update, and keep the device within 1 metre of your phone."),
    ("monitor-no-signal", "monitor screen display hdmi no signal blank black",
     "Reseat the HDMI cable at both ends, select the right input source in the monitor menu, and try another port."),
    ("keyboard-keys", "keyboard keys typing stuck unresponsive",
     "Unplug and reconnect the keyboard, try another USB port, and test it on a second computer."),
    ("desk-wobble", "desk standing wobble wobbly frame motor error",
     "Tighten all frame bolts with the supplied Allen key. For motor error E1, unplug for 60 seconds to reset."),
]


def _cid(config: RunnableConfig) -> str:
    return config["configurable"]["customer_id"]


@tool
def list_my_orders(config: RunnableConfig) -> str:
    """List all orders of the current customer with id, item, amount, status and dates."""
    orders = db.list_orders(_cid(config))
    if not orders:
        return "The customer has no orders."
    return "\n".join(
        f"{o['id']}: {o['item']}, ${o['amount']:.2f}, {o['status']}, placed {o['placed_at']}"
        + (f", delivered {o['delivered_at']}" if o["delivered_at"] else "")
        for o in orders
    )


@tool
def get_order_status(order_id: str, config: RunnableConfig) -> str:
    """Get the status of one order of the current customer, e.g. ORD-1001."""
    order = db.get_order(order_id, _cid(config))
    if not order:
        return f"No order {order_id} found for this customer."
    delivered = f", delivered {order['delivered_at']}" if order["delivered_at"] else ""
    return f"{order['id']}: {order['item']}, ${order['amount']:.2f}, status {order['status']}{delivered}."


@tool
def cancel_order(order_id: str, config: RunnableConfig) -> str:
    """Cancel an order of the current customer. Only orders still in 'processing' can be cancelled."""
    order = db.get_order(order_id, _cid(config))
    if not order:
        return f"No order {order_id} found for this customer."
    if order["status"] != "processing":
        return f"{order['id']} is '{order['status']}' and can no longer be cancelled."
    db.cancel_order(order["id"])
    return f"{order['id']} ({order['item']}) has been cancelled."


@tool
def search_help_articles(query: str) -> str:
    """Search troubleshooting articles for a product problem."""
    words = set(query.lower().split())
    scored = sorted(((len(words & set(keys.split())), slug, text) for slug, keys, text in HELP_ARTICLES),
                    reverse=True)
    hits = [f"[{slug}] {text}" for score, slug, text in scored[:2] if score]
    return "\n".join(hits) or "No matching article found."


@tool
def escalate_to_human(summary: str, config: RunnableConfig) -> str:
    """Open a support ticket for a human agent when troubleshooting did not solve the problem."""
    return f"Ticket {db.create_ticket(_cid(config), summary)} created; a human agent will reply by email."


ORDER_TOOLS = [list_my_orders, get_order_status, cancel_order]
TECH_TOOLS = [search_help_articles, escalate_to_human]
