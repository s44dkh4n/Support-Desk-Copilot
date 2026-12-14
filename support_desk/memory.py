"""Short-term memory (trim + summarise a long thread) and long-term memory (facts kept per customer
across threads in a LangGraph store)."""
import hashlib

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage

from .config import STM_KEEP_MESSAGES, STM_MAX_MESSAGES
from .llm import invoke

# ---------------------------------------------------------------- long-term memory (LTM)


def _ns(customer_id: str) -> tuple[str, str, str]:
    return ("customers", customer_id, "facts")


def remember(store, customer_id: str, fact: str) -> bool:
    """Save a fact about the customer unless it is already known. Returns True when saved."""
    fact = fact.strip()
    if not fact or fact.lower() in {f.lower() for f in recall(store, customer_id, limit=100)}:
        return False
    store.put(_ns(customer_id), hashlib.md5(fact.lower().encode()).hexdigest()[:16], {"fact": fact})
    return True


def recall(store, customer_id: str, limit: int = 12) -> list[str]:
    """Most recent facts first."""
    items = sorted(store.search(_ns(customer_id), limit=100), key=lambda i: i.created_at, reverse=True)
    return [i.value["fact"] for i in items[:limit]]


def forget_all(store, customer_id: str) -> None:
    for item in store.search(_ns(customer_id), limit=1000):
        store.delete(_ns(customer_id), item.key)


# ---------------------------------------------------------------- short-term memory (STM)


def _cut_index(messages) -> int | None:
    """Index where the kept tail starts. It must be a human message so a tool result is never
    separated from the AI message that requested it."""
    target = max(len(messages) - STM_KEEP_MESSAGES, 1)
    for i in range(target, len(messages)):
        if isinstance(messages[i], HumanMessage):
            return i
    return None


def summarize_node(state) -> dict:
    """Once a thread passes STM_MAX_MESSAGES, fold the oldest messages into `summary` and remove them."""
    messages = state["messages"]
    if len(messages) <= STM_MAX_MESSAGES:
        return {}
    cut = _cut_index(messages)
    if not cut:
        return {}
    old = messages[:cut]
    transcript = "\n".join(
        f"{'Customer' if isinstance(m, HumanMessage) else 'Agent'}: {m.content}"
        for m in old if isinstance(m, (HumanMessage, AIMessage)) and m.content
    )
    reply = invoke(lambda llm: llm, [
        SystemMessage("Summarise this support conversation in under 120 words. Keep order ids, "
                      "amounts, decisions and anything still unresolved."),
        HumanMessage(f"Earlier summary: {state.get('summary') or 'none'}\n\nNew messages:\n{transcript}"),
    ])
    return {"summary": reply.content, "messages": [RemoveMessage(id=m.id) for m in old]}


def context_block(state) -> str:
    """Text injected into every agent prompt so STM and LTM are actually used."""
    parts = [f"Customer: {state.get('customer_name') or 'unknown'}."]
    if state.get("summary"):
        parts.append(f"Summary of the earlier conversation: {state['summary']}")
    if state.get("memories"):
        parts.append("Known about this customer from past conversations:\n- " + "\n- ".join(state["memories"]))
    return "\n".join(parts)
