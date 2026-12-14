"""Graph state. Subgraphs extend AgentState with private keys the parent never sees."""
from typing import Any

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Keys shared by the parent graph and every subgraph."""
    customer_name: str
    summary: str          # short-term memory: rolling summary of trimmed messages
    memories: list[str]   # long-term memory: facts recalled for this customer


class SupportState(AgentState):
    intent: str           # which subgraph handled the latest turn


class RefundState(AgentState):
    """Private to the refund subgraph."""
    order_id: str
    amount: float
    reason: str
    verdict: dict[str, Any]
    decision: dict[str, Any]
