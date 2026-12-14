"""Long-term memory (store) and short-term memory (trim + summary)."""
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from support_desk import graph as parent
from support_desk import memory


def test_remember_ignores_duplicates_case_insensitively():
    store = InMemoryStore()
    assert memory.remember(store, "C001", "Prefers email contact")
    assert not memory.remember(store, "C001", "prefers EMAIL contact")
    assert memory.recall(store, "C001") == ["Prefers email contact"]


def test_memory_is_private_per_customer():
    store = InMemoryStore()
    memory.remember(store, "C001", "Prefers email contact")
    assert memory.recall(store, "C002") == []


def test_memories_are_loaded_in_a_brand_new_thread():
    """Facts saved in one conversation are available to the first turn of another."""
    store = InMemoryStore()
    memory.remember(store, "C001", "Prefers email contact")
    update = parent.prepare({"messages": []}, {"configurable": {"customer_id": "C001", "thread_id": "new"}},
                            store=store)
    assert update["memories"] == ["Prefers email contact"]
    assert update["customer_name"] == "Ayesha Khan"


def test_forget_all():
    store = InMemoryStore()
    memory.remember(store, "C001", "a fact")
    memory.forget_all(store, "C001")
    assert memory.recall(store, "C001") == []


def long_thread(turns: int):
    messages = []
    for i in range(turns):
        messages += [HumanMessage(f"q{i}", id=f"h{i}"),
                     AIMessage("", tool_calls=[{"name": "t", "args": {}, "id": f"c{i}"}], id=f"a{i}"),
                     ToolMessage("result", tool_call_id=f"c{i}", id=f"t{i}"),
                     AIMessage(f"answer{i}", id=f"f{i}")]
    return messages


def test_short_threads_are_left_alone(monkeypatch):
    monkeypatch.setattr(memory, "invoke", lambda *a: (_ for _ in ()).throw(AssertionError("no LLM call expected")))
    assert memory.summarize_node({"messages": long_thread(1)}) == {}


def test_long_thread_is_summarised_and_trimmed(monkeypatch):
    monkeypatch.setattr(memory, "invoke", lambda build, msgs: AIMessage("SUMMARY"))
    messages = long_thread(5)  # 20 messages, over the limit
    update = memory.summarize_node({"messages": messages, "summary": ""})
    assert update["summary"] == "SUMMARY"
    removed = {m.id for m in update["messages"] if isinstance(m, RemoveMessage)}
    kept = [m for m in messages if m.id not in removed]
    assert isinstance(kept[0], HumanMessage)             # never starts on an orphaned tool result
    assert len(kept) < len(messages)


def test_context_block_contains_summary_and_memories():
    text = memory.context_block({"customer_name": "Ayesha", "summary": "asked about ORD-1003",
                                 "memories": ["Prefers email contact"]})
    assert "Ayesha" in text and "ORD-1003" in text and "Prefers email contact" in text
