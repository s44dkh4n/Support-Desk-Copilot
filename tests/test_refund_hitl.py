"""Refund subgraph: policy rules and the human-in-the-loop pause/resume."""
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from support_desk import db, memory
from support_desk.subgraphs import refunds

BASE = {"customer_name": "Ayesha Khan", "summary": "", "memories": []}


def make_graph(monkeypatch, order_id: str):
    """Refund subgraph with the LLM extraction step replaced by a fixed request."""
    monkeypatch.setattr(refunds, "invoke",
                        lambda build, msgs: refunds.RefundRequest(order_id=order_id, reason="test"))
    store = InMemoryStore()
    return refunds.build().compile(checkpointer=InMemorySaver(), store=store), store


def run(graph, order_id_text="refund please", customer="C001", thread="t"):
    config = {"configurable": {"customer_id": customer, "thread_id": thread}}
    graph.invoke({"messages": [HumanMessage(order_id_text)], **BASE}, config)
    return config


# ---- policy

def test_policy_eligible_delivered_order():
    verdict = refunds.evaluate("C001", "ORD-1001", None)
    assert verdict["eligible"] and verdict["amount"] == 39.99


def test_policy_partial_amount_is_capped_at_order_total():
    assert refunds.evaluate("C001", "ORD-1001", 500)["amount"] == 39.99
    assert refunds.evaluate("C001", "ORD-1001", 10)["amount"] == 10


@pytest.mark.parametrize("customer,order,fragment", [
    ("C002", "ORD-1004", "return window"),   # delivered 40 days ago
    ("C002", "ORD-1005", "can't be refunded yet"),  # still processing
    ("C001", "ORD-1004", "can't find"),      # belongs to someone else
])
def test_policy_rejections(customer, order, fragment):
    verdict = refunds.evaluate(customer, order, None)
    assert not verdict["eligible"] and fragment in verdict["reason"]


def test_policy_blocks_double_refund():
    db.create_refund("ORD-1001", 39.99, "x", "approved", "auto-policy")
    assert "already been refunded" in refunds.evaluate("C001", "ORD-1001", None)["reason"]


def test_match_order_by_item_name():
    orders = db.list_orders("C001")
    assert refunds.match_order("refund my earbuds", orders) == "ORD-1001"
    assert refunds.match_order("refund ORD-1002 please", orders) == "ORD-1002"
    assert refunds.match_order("I want my money back", orders) == ""


# ---- human in the loop

def test_small_refund_is_auto_approved_without_pause(monkeypatch):
    graph, _ = make_graph(monkeypatch, "ORD-1001")  # $39.99 is under the $50 limit
    config = run(graph)
    assert not graph.get_state(config).interrupts
    [refund] = db.refunds_for_order("ORD-1001")
    assert refund["status"] == "approved" and refund["decided_by"] == "auto-policy"


def test_large_refund_pauses_until_human_approves(monkeypatch):
    graph, store = make_graph(monkeypatch, "ORD-1002")  # $329
    config = run(graph)
    payload = graph.get_state(config).interrupts[0].value
    assert payload["order_id"] == "ORD-1002" and payload["proposed_amount"] == 329.0
    assert db.refunds_for_order("ORD-1002") == []       # nothing issued while paused

    graph.invoke(Command(resume={"action": "approve", "note": "ok"}), config)
    [refund] = db.refunds_for_order("ORD-1002")
    assert refund["status"] == "approved" and refund["amount"] == 329.0
    assert refund["decided_by"] == "human-agent"
    assert any("ORD-1002" in fact for fact in memory.recall(store, "C001"))  # saved to LTM


def test_human_can_edit_the_amount(monkeypatch):
    graph, _ = make_graph(monkeypatch, "ORD-1002")
    config = run(graph)
    graph.invoke(Command(resume={"action": "edit", "amount": 100}), config)
    assert db.refunds_for_order("ORD-1002")[0]["amount"] == 100


def test_edited_amount_cannot_exceed_the_order_total(monkeypatch):
    graph, _ = make_graph(monkeypatch, "ORD-1002")
    config = run(graph)
    graph.invoke(Command(resume={"action": "edit", "amount": 9999}), config)
    assert db.refunds_for_order("ORD-1002")[0]["amount"] == 329.0


def test_human_can_reject(monkeypatch):
    graph, _ = make_graph(monkeypatch, "ORD-1002")
    config = run(graph)
    result = graph.invoke(Command(resume={"action": "reject", "note": "Used item"}), config)
    assert db.refunds_for_order("ORD-1002")[0]["status"] == "rejected"
    assert "couldn't approve" in result["messages"][-1].content


def test_ineligible_request_never_reaches_a_human(monkeypatch):
    graph, _ = make_graph(monkeypatch, "ORD-1004")
    config = run(graph, customer="C002")
    assert not graph.get_state(config).interrupts
    assert db.refunds_for_order("ORD-1004") == []
