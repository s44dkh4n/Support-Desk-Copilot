"""Parent graph: prepare (memory) -> triage (route) -> orders | refund | tech | general.

Persistence: a SQLite checkpointer saves state per thread, so a conversation (including a refund
waiting for approval) survives an app restart. A SQLite store holds long-term facts per customer.
"""
import sqlite3
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel, Field

from . import db
from .config import CHECKPOINT_DB, MEMORY_DB, REFUND_AUTO_LIMIT, RETURN_WINDOW_DAYS
from .llm import invoke
from .memory import context_block, recall, remember, summarize_node
from .state import SupportState
from .subgraphs import orders, refunds, tech_help


class Route(BaseModel):
    intent: Literal["orders", "refund", "tech", "general"] = Field(
        description="orders: status/tracking/cancel. refund: wants money back or a return. "
                    "tech: a product problem. general: greetings, policies, anything else.")
    facts: list[str] = Field(default_factory=list, description=(
        "Lasting facts or preferences the customer stated about themselves, each specific and self-contained, "
        "e.g. 'Prefers email contact' or 'Lives in Peshawar'. Never vague notes like 'prefers contact method'. "
        "Empty if none. Never include orders, refunds or product problems."))


def _text(messages: list[AnyMessage], n: int = 6) -> list[AnyMessage]:
    return [m for m in messages if isinstance(m, (HumanMessage, AIMessage)) and m.content
            and not getattr(m, "tool_calls", None)][-n:]


def prepare(state: SupportState, config, *, store: BaseStore) -> dict:
    """Load who the customer is, recall long-term memories, and trim/summarise a long thread."""
    customer_id = config["configurable"]["customer_id"]
    customer = db.get_customer(customer_id) or {}
    update = {"customer_name": customer.get("name", ""), "memories": recall(store, customer_id)}
    update.update(summarize_node(state))
    return update


def triage(state: SupportState, config, *, store: BaseStore) -> dict:
    """Pick the subgraph and capture any lasting facts the customer just told us."""
    previous = state.get("intent") or "none"
    system = SystemMessage(
        f"Classify the customer's latest message. The previous turn was handled as '{previous}'; if the "
        "customer is answering a question from that flow (for example naming an order), keep that intent. "
        "If the customer says troubleshooting did not work, or asks for a human agent, escalation or a "
        "ticket about a product problem, the intent is 'tech'.")
    route = invoke(lambda llm: llm.with_structured_output(Route, method="json_schema"),
                   [system, *_text(state["messages"])])
    customer_id = config["configurable"]["customer_id"]
    for fact in route.facts[:3]:
        remember(store, customer_id, fact)
    return {"intent": route.intent}


def general(state: SupportState) -> dict:
    system = SystemMessage(
        "You are the friendly front desk of an online shop's support desk. Policies: returns within "
        f"{RETURN_WINDOW_DAYS} days of delivery; refunds above ${REFUND_AUTO_LIMIT:.0f} are reviewed by a human "
        "agent. You can help with order status and cancellation, refunds, and product troubleshooting. "
        "Use what you know about the customer naturally, but do not invent order data. If they state a contact "
        "preference, just acknowledge it: we already have their email and phone on file, so never ask for contact details. "
        "You cannot create tickets, refunds or cancellations yourself: never say you did, and point the customer "
        "to what you can help with.\n\n"
        + context_block(state))
    return {"messages": [invoke(lambda llm: llm, [system, *state["messages"]])]}


def route_by_intent(state: SupportState) -> Literal["orders", "refund", "tech", "general"]:
    return state["intent"] if state.get("intent") in ("orders", "refund", "tech") else "general"


def build_graph(checkpointer, store):
    graph = StateGraph(SupportState)
    graph.add_node("prepare", prepare)
    graph.add_node("triage", triage)
    graph.add_node("orders", orders.build().compile())      # subgraph
    graph.add_node("refund", refunds.build().compile())     # subgraph with human approval
    graph.add_node("tech", tech_help.build().compile())     # subgraph
    graph.add_node("general", general)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "triage")
    graph.add_conditional_edges("triage", route_by_intent, ["orders", "refund", "tech", "general"])
    for node in ("orders", "refund", "tech", "general"):
        graph.add_edge(node, END)
    return graph.compile(checkpointer=checkpointer, store=store)


@dataclass
class App:
    graph: object
    store: SqliteStore
    _stack: ExitStack

    def close(self) -> None:
        self._stack.close()


def create_app() -> App:
    """Open the SQLite checkpoint + memory databases and build the graph."""
    db.init_db()
    stack = ExitStack()
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    stack.callback(conn.close)
    saver = SqliteSaver(conn)
    saver.setup()
    store = stack.enter_context(SqliteStore.from_conn_string(str(MEMORY_DB)))
    store.setup()
    return App(build_graph(saver, store), store, stack)
