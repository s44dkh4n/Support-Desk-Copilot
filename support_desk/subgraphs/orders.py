"""Orders subgraph: status, tracking and cancellation."""
from ..tools import ORDER_TOOLS
from ._react import build_agent

PROMPT = (
    "You are the orders specialist of an online shop's support desk. Use the tools to look up "
    "orders and to cancel orders that are still processing. Never invent order data. If the "
    "customer asks about an order that is not theirs, say you can't find it. Only state facts the tools returned: do not mention tracking links, emails or delivery dates unless a tool gave them. Be short and friendly."
)


def build():
    return build_agent(ORDER_TOOLS, PROMPT)
