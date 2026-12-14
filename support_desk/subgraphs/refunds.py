"""Refund subgraph with a human-in-the-loop approval step.

extract -> check_policy -> approval (interrupt for refunds above the auto limit) -> issue
"""
import re
from datetime import date

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from .. import db
from ..config import REFUND_AUTO_LIMIT, RETURN_WINDOW_DAYS
from ..llm import invoke
from ..memory import remember
from ..state import RefundState


class RefundRequest(BaseModel):
    order_id: str | None = Field(None, description="Order id such as ORD-1001, taken from the conversation "
                                 "or matched from the item the customer named. Null if unclear.")
    amount: float | None = Field(None, description="Amount in USD if the customer wants a partial refund, else null.")
    reason: str = Field("", description="Why the customer wants a refund, in a few words.")


def _recent_text(messages: list[AnyMessage], n: int = 6) -> list[AnyMessage]:
    """Human/AI text only, so tool-call messages never reach the structured-output call."""
    return [m for m in messages if isinstance(m, (HumanMessage, AIMessage)) and m.content and not getattr(m, "tool_calls", None)][-n:]


def evaluate(customer_id: str, order_id: str, requested: float | None) -> dict:
    """Refund policy: delivered, inside the return window, not already refunded."""
    order = db.get_order(order_id, customer_id)
    if not order:
        return {"eligible": False, "reason": f"I can't find order {order_id} on your account."}
    if order["status"] != "delivered":
        return {"eligible": False, "reason": f"{order['id']} is '{order['status']}', so it can't be refunded yet."
                + (" I can cancel it instead if you like." if order["status"] == "processing" else "")}
    if any(r["status"] == "approved" for r in db.refunds_for_order(order["id"])):
        return {"eligible": False, "reason": f"{order['id']} has already been refunded."}
    days = (date.today() - date.fromisoformat(order["delivered_at"])).days
    if days > RETURN_WINDOW_DAYS:
        return {"eligible": False, "reason": f"{order['id']} was delivered {days} days ago, outside our "
                f"{RETURN_WINDOW_DAYS}-day return window."}
    amount = min(requested, order["amount"]) if requested and requested > 0 else order["amount"]
    return {"eligible": True, "amount": round(amount, 2), "order": order}


def match_order(text: str, orders: list[dict]) -> str:
    """Deterministic fallback: an order id typed in the message, or the one order whose item is named."""
    found = re.search(r"ORD-\d+", text.upper())
    if found:
        return found.group()
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    hits = [o["id"] for o in orders
            if {w for w in re.findall(r"[a-z0-9]+", o["item"].lower()) if len(w) > 3} & words]
    return hits[0] if len(hits) == 1 else ""


def extract(state: RefundState, config) -> dict:
    customer_orders = db.list_orders(config["configurable"]["customer_id"])
    listing = "\n".join(f"{o['id']}: {o['item']} (${o['amount']:.2f}, {o['status']})" for o in customer_orders)
    system = SystemMessage("Extract the refund request from the customer's latest message, using earlier "
                           "messages only for context. Match the item they name to one of their orders:\n"
                           f"{listing}")
    recent = _recent_text(state["messages"])
    req = invoke(lambda llm: llm.with_structured_output(RefundRequest, method="json_schema"), [system, *recent])
    order_id = (req.order_id or "").strip().upper()
    if not order_id and recent:  # the model sometimes returns null: fall back to matching the latest message
        order_id = match_order(str(recent[-1].content), customer_orders)
    # The model sometimes leaves the reason blank: fall back to the customer's own words for the reviewer
    reason = req.reason.strip() or (str(recent[-1].content)[:120] if recent else "")
    return {"order_id": order_id, "amount": req.amount or 0.0, "reason": reason}


def ask_order(state: RefundState, config) -> dict:
    options = "\n".join(f"- {o['id']}: {o['item']} (${o['amount']:.2f})"
                        for o in db.list_orders(config["configurable"]["customer_id"]) if o["status"] == "delivered")
    return {"messages": [AIMessage("I can help with a refund. Which order is it for?\n" + options)]}


def check_policy(state: RefundState, config) -> dict:
    return {"verdict": evaluate(config["configurable"]["customer_id"], state["order_id"], state.get("amount"))}


def deny(state: RefundState) -> dict:
    return {"messages": [AIMessage(state["verdict"]["reason"])]}


def approval(state: RefundState) -> dict:
    """Small refunds are approved by policy; larger ones pause here until a human agent decides.
    Nothing with side effects runs before interrupt(): the node re-runs from the top on resume."""
    order, amount = state["verdict"]["order"], state["verdict"]["amount"]
    if amount <= REFUND_AUTO_LIMIT:
        return {"decision": {"action": "approve", "amount": amount, "decided_by": "auto-policy", "note": ""}}
    answer = interrupt({
        "type": "refund_approval",
        "customer": state.get("customer_name", ""),
        "order_id": order["id"], "item": order["item"], "order_amount": order["amount"],
        "proposed_amount": amount, "reason": state.get("reason", ""), "auto_limit": REFUND_AUTO_LIMIT,
    })
    action = answer.get("action", "reject")
    if action == "edit":
        final = float(answer.get("amount", amount))
    else:
        final = amount if action == "approve" else 0.0
    final = round(min(max(final, 0.0), order["amount"]), 2)
    if final == 0:
        action = "reject"
    return {"decision": {"action": action, "amount": final, "decided_by": "human-agent",
                         "note": answer.get("note", "")}}


def issue(state: RefundState, config, *, store: BaseStore) -> dict:
    order, decision = state["verdict"]["order"], state["decision"]
    customer_id = config["configurable"]["customer_id"]
    approved = decision["action"] != "reject"
    db.create_refund(order["id"], decision["amount"], state.get("reason", ""),
                     "approved" if approved else "rejected", decision["decided_by"], decision["note"])
    today = date.today().isoformat()
    note = f" Note from our agent: {decision['note'].rstrip('.')}." if decision["note"] else ""
    if approved:
        adjusted = " (adjusted by a support agent)" if decision["action"] == "edit" else ""
        text = (f"Your refund of ${decision['amount']:.2f} for {order['item']} ({order['id']}) is approved{adjusted}."
                f"{note} It will reach your original payment method in 3-5 business days.")
        remember(store, customer_id, f"Refund of ${decision['amount']:.2f} approved for {order['id']} "
                                     f"({order['item']}) on {today}")
    else:
        text = f"I'm sorry, we couldn't approve a refund for {order['item']} ({order['id']}).{note}"
        remember(store, customer_id, f"Refund request for {order['id']} ({order['item']}) was declined on {today}")
    return {"messages": [AIMessage(text)]}


def after_extract(state: RefundState) -> str:
    return "check_policy" if state.get("order_id") else "ask_order"


def after_policy(state: RefundState) -> str:
    return "approval" if state["verdict"]["eligible"] else "deny"


def build() -> StateGraph:
    graph = StateGraph(RefundState)
    for node in (extract, ask_order, check_policy, deny, approval, issue):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "extract")
    graph.add_conditional_edges("extract", after_extract, ["check_policy", "ask_order"])
    graph.add_conditional_edges("check_policy", after_policy, ["approval", "deny"])
    graph.add_edge("approval", "issue")
    for end in ("ask_order", "deny", "issue"):
        graph.add_edge(end, END)
    return graph
