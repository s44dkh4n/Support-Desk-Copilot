# Support Desk Copilot

A customer-support chatbot built with **LangGraph** that combines **subgraphs, human-in-the-loop approval, persistence, short-term memory and long-term memory** in one small project.

A customer chats with the bot about orders, refunds and product problems. Small refunds are approved automatically; larger ones **pause for a human agent** who can approve, change the amount or reject. The bot remembers each customer across conversations.

## Features

- **Three subgraphs** behind a router: orders (status, cancel), refunds, and tech help (troubleshooting articles or a support ticket).
- **Human-in-the-loop refunds**: above a limit the graph stops with `interrupt()` and resumes when an agent decides.
- **Persistence**: conversations are checkpointed in SQLite, so they survive a restart, even mid-approval.
- **Short-term memory**: long threads are summarised and trimmed.
- **Long-term memory**: lasting facts such as "Prefers email contact" are stored per customer and recalled in new conversations.
- **Streamlit UI** with a customer chat, a human-agent review panel and a view of what the bot remembers.

See [docs/architecture.md](docs/architecture.md) for the graph diagram and design notes.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy example.env .env           # macOS/Linux: cp example.env .env, then add your GROQ_API_KEY
streamlit run app.py
```

Demo data (3 customers, 8 orders) is created automatically in `data/`. Reset it with `python scripts/seed_db.py`.

Try, as Ayesha Khan:

1. *I prefer email contact.* The fact appears under Long-term memory.
2. *Where is ORD-1003?* Handled by the orders subgraph.
3. *My earbuds stopped charging.* Handled by the tech-help subgraph.
4. *I want a refund for the earbuds.* $39.99 is under the limit, so it is approved automatically.
5. *I want a refund for the standing desk.* $329 pauses for the human review panel.
6. Click **New conversation** and say hello: the bot still knows your preference.

## Tests

```bash
pytest
```

The tests run offline (no API key needed). They cover the refund policy, the pause and resume of the approval step, memory across threads, summarisation, model fallback, and customer data isolation.

## Project structure

```
app.py                     Streamlit UI
support_desk/
  graph.py                 parent graph, persistence wiring
  state.py                 graph state schemas
  memory.py                short-term and long-term memory
  llm.py                   Groq models, retry and fallback
  db.py                    SQLite customers, orders, refunds, tickets
  tools.py                 tools the agents can call
  chat.py                  helpers for the UI and tests
  subgraphs/               orders, refunds, tech_help
scripts/seed_db.py         reset the demo data
tests/                     pytest suite
docs/architecture.md       diagram and design notes
```

## Configuration

Set in `.env` (see `example.env`): `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_FALLBACK_MODEL`, `REFUND_AUTO_LIMIT`, `STM_MAX_MESSAGES`.

## Tech

Python, LangGraph, LangChain, Groq (`openai/gpt-oss-20b` with `gpt-oss-120b` fallback), SQLite, Streamlit, pytest.
