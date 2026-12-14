"""Streamlit UI: customer chat, human-agent approval panel and a view of long-term memory."""
import uuid

import streamlit as st

from support_desk import chat, db, memory
from support_desk.graph import create_app
from support_desk.llm import LLMUnavailable

st.set_page_config(page_title="Support Desk Copilot", page_icon="🎧", layout="wide")

def md(text: str) -> str:
    """Streamlit renders $...$ as math, so escape dollar signs in prices."""
    return text.replace("$", "\\$")


INTENT_LABEL = {"orders": "Orders subgraph", "refund": "Refund subgraph", "tech": "Tech-help subgraph",
                "general": "Front desk"}


@st.cache_resource
def get_app():
    return create_app()


app = get_app()
customers = {c["id"]: c for c in db.list_customers()}

# ---- session: customer + conversation thread (kept in the URL so a refresh resumes the chat)
if "customer_id" not in st.session_state:
    st.session_state.customer_id = st.query_params.get("c", next(iter(customers)))
    st.session_state.thread_id = st.query_params.get("t", f"{st.session_state.customer_id}-{uuid.uuid4().hex[:8]}")


def new_thread(customer_id: str) -> None:
    st.session_state.customer_id = customer_id
    st.session_state.thread_id = f"{customer_id}-{uuid.uuid4().hex[:8]}"


customer_id = st.session_state.customer_id
config = chat.thread_config(customer_id, st.session_state.thread_id)
st.query_params.update(c=customer_id, t=st.session_state.thread_id)

# ---- sidebar
with st.sidebar:
    st.header("🎧 Support Desk Copilot")
    chosen = st.selectbox("Signed in as", list(customers), index=list(customers).index(customer_id),
                          format_func=lambda i: f"{customers[i]['name']} ({i})")
    if chosen != customer_id:
        new_thread(chosen)
        st.rerun()
    if st.button("➕ New conversation", use_container_width=True):
        new_thread(customer_id)
        st.rerun()

    st.subheader("🧠 Long-term memory")
    st.caption("Facts kept across conversations")
    facts = memory.recall(app.store, customer_id)
    for fact in facts:
        st.markdown(f"- {md(fact)}")
    if not facts:
        st.caption("Nothing yet. Try telling the bot a preference.")
    if facts and st.button("Clear memory", use_container_width=True):
        memory.forget_all(app.store, customer_id)
        st.rerun()

    with st.expander("📦 Orders"):
        st.dataframe([{k: o[k] for k in ("id", "item", "amount", "status")} for o in db.list_orders(customer_id)],
                     hide_index=True, use_container_width=True)
    with st.expander("💡 Try these"):
        st.markdown("- *Where is ORD-1003?*\n- *I prefer email contact*\n- *My monitor shows no signal*\n"
                    "- *I want a refund for the standing desk* (needs approval)\n- *Cancel my webcam order*")

# ---- chat
st.title("Support Desk Copilot")
st.caption(f"Chatting as **{customers[customer_id]['name']}** · thread `{st.session_state.thread_id}`")

for role, text in chat.history(app.graph, config):
    st.chat_message(role).markdown(md(text))

state = app.graph.get_state(config).values
pending = chat.pending_approval(app.graph, config)

if pending:
    st.chat_message("assistant").markdown("⏳ This refund needs a human agent's approval. One moment.")
    with st.container(border=True):
        st.subheader("🧑‍💼 Human agent review")
        st.markdown(md(f"**{pending['customer']}** requests a refund for **{pending['item']}** "
                       f"({pending['order_id']}, ${pending['order_amount']:.2f}).  \n"
                       f"Reason: _{pending['reason'] or 'not given'}_ · Auto-approval limit: ${pending['auto_limit']:.0f}"))
        amount = st.number_input("Refund amount ($)", 0.0, float(pending["order_amount"]),
                                 float(pending["proposed_amount"]), step=1.0)
        note = st.text_input("Note to the customer (optional)")
        approve_col, reject_col = st.columns(2)
        decision = None
        if approve_col.button("✅ Approve", type="primary", use_container_width=True):
            decision = ("approve" if amount == pending["proposed_amount"] else "edit", amount)
        if reject_col.button("❌ Reject", use_container_width=True):
            decision = ("reject", None)
        if decision:
            with st.spinner("Applying decision..."):
                chat.resume(app.graph, config, decision[0], decision[1], note)
            st.rerun()
elif state.get("intent") and state.get("messages"):
    st.caption(f"Handled by: {INTENT_LABEL.get(state['intent'], state['intent'])}")

if prompt := st.chat_input("Ask about an order, a refund or a product problem",
                           disabled=bool(pending)):
    st.chat_message("user").markdown(md(prompt))
    try:
        with st.spinner("Thinking..."):
            chat.send(app.graph, config, prompt)
    except LLMUnavailable:
        st.error("The AI models are rate limited right now. Please try again in a few minutes.")
    else:
        st.rerun()
