"""Small helpers shared by the Streamlit UI, the tests and scripts."""
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command


def thread_config(customer_id: str, thread_id: str) -> dict:
    return {"configurable": {"customer_id": customer_id, "thread_id": thread_id}}


def send(graph, config: dict, text: str) -> None:
    graph.invoke({"messages": [HumanMessage(text)]}, config)


def pending_approval(graph, config: dict) -> dict | None:
    """The interrupt payload if the thread is paused waiting for a human decision."""
    interrupts = graph.get_state(config).interrupts
    return interrupts[0].value if interrupts else None


def resume(graph, config: dict, action: str, amount: float | None = None, note: str = "") -> None:
    """Resume a paused refund. action: approve | edit | reject."""
    decision = {"action": action, "note": note}
    if amount is not None:
        decision["amount"] = amount
    graph.invoke(Command(resume=decision), config)


def history(graph, config: dict) -> list[tuple[str, str]]:
    """(role, text) pairs for display: customer and agent text only, no tool plumbing."""
    values = graph.get_state(config).values
    out = []
    for m in values.get("messages", []):
        if isinstance(m, HumanMessage):
            out.append(("user", m.content))
        elif isinstance(m, AIMessage) and m.content and not m.tool_calls:
            out.append(("assistant", m.content))
    return out
