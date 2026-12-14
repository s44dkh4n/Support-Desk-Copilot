"""Routing, model fallback and tool safety."""
import pytest

from support_desk import graph as parent
from support_desk import llm
from support_desk.tools import cancel_order, get_order_status

CONFIG = {"configurable": {"customer_id": "C001"}}


@pytest.mark.parametrize("intent,node", [("orders", "orders"), ("refund", "refund"), ("tech", "tech"),
                                         ("general", "general"), ("nonsense", "general"), (None, "general")])
def test_route_by_intent(intent, node):
    assert parent.route_by_intent({"intent": intent}) == node


class FakeLLM:
    def __init__(self, model, behaviours):
        self.model, self.behaviours = model, behaviours

    def invoke(self, messages):
        action = self.behaviours[self.model].pop(0)
        if isinstance(action, Exception):
            raise action
        return f"{self.model}:{action}"


@pytest.fixture
def fake_models(monkeypatch):
    behaviours = {}
    monkeypatch.setattr(llm, "GROQ_MODEL", "primary")
    monkeypatch.setattr(llm, "GROQ_FALLBACK_MODEL", "backup")
    monkeypatch.setattr(llm, "get_llm", lambda model=None: FakeLLM(model, behaviours))
    return behaviours


def test_falls_back_when_primary_is_rate_limited(fake_models):
    fake_models.update(primary=[Exception("Error code: 429 rate_limit_exceeded")], backup=["ok"])
    assert llm.invoke(lambda m: m, []) == "backup:ok"


def test_retries_a_malformed_tool_call_once(fake_models):
    fake_models.update(primary=[Exception("tool_use_failed: Failed to call a function"), "ok"], backup=[])
    assert llm.invoke(lambda m: m, []) == "primary:ok"


def test_raises_when_every_model_is_unavailable(fake_models):
    fake_models.update(primary=[Exception("429 rate limit")], backup=[Exception("429 rate limit")])
    with pytest.raises(llm.LLMUnavailable):
        llm.invoke(lambda m: m, [])


def test_unexpected_errors_are_not_swallowed(fake_models):
    fake_models.update(primary=[ValueError("bug")], backup=["ok"])
    with pytest.raises(ValueError):
        llm.invoke(lambda m: m, [])


# ---- tools only see the signed-in customer's data

def test_tool_cannot_read_another_customers_order():
    assert "No order" in get_order_status.invoke({"order_id": "ORD-1004"}, config=CONFIG)


def test_only_processing_orders_can_be_cancelled():
    assert "can no longer be cancelled" in cancel_order.invoke({"order_id": "ORD-1003"}, config=CONFIG)
    other = {"configurable": {"customer_id": "C002"}}
    assert "cancelled" in cancel_order.invoke({"order_id": "ORD-1005"}, config=other)
