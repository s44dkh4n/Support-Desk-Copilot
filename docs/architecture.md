# Architecture

```mermaid
flowchart TD
    U([Customer message]) --> P[prepare<br/>load customer, recall LTM,<br/>summarise long thread - STM]
    P --> T[triage<br/>pick a route, capture lasting facts]
    T -->|orders| O[[Orders subgraph<br/>agent <-> tools]]
    T -->|refund| R
    T -->|tech| H[[Tech-help subgraph<br/>agent <-> tools]]
    T -->|general| G[general reply]

    subgraph R [Refund subgraph]
        direction TB
        E[extract request] --> C{check policy}
        C -->|not eligible| D[deny]
        C -->|eligible| A{{approval}}
        A -->|"<= auto limit"| I[issue refund]
        A -->|"> auto limit: interrupt()"| HA[/Human agent<br/>approve, edit or reject/]
        HA --> I
    end

    O --> END([reply])
    R --> END
    H --> END
    G --> END
```

## How the five concepts map to the code

| Concept | Where | What it does |
|---|---|---|
| **Subgraphs** | `support_desk/subgraphs/` | Three compiled graphs used as nodes of the parent. The refund subgraph has private state (`RefundState`) that the parent never sees; all share `messages`. |
| **Human in the loop** | `subgraphs/refunds.py` (`approval`) | Refunds above `REFUND_AUTO_LIMIT` call `interrupt()`. The graph stops, the UI shows a review panel, and `Command(resume=...)` continues with approve, edit amount or reject. |
| **Persistence** | `graph.py` (`SqliteSaver`) | Every step is checkpointed per `thread_id` in `data/checkpoints.db`, so a conversation, including a refund waiting for approval, survives a restart. |
| **Short-term memory** | `memory.py` (`summarize_node`) | Past `STM_MAX_MESSAGES`, older messages are summarised into `state["summary"]` and removed. The cut always lands on a customer message so tool calls and results are never separated. |
| **Long-term memory** | `memory.py` (`remember`, `recall`) + `SqliteStore` | Facts are stored per customer, outside any thread, and loaded at the start of every conversation. |

## Design decisions

- **The customer id comes from the run config, never from the model.** Tools read it from `config["configurable"]`, so the LLM cannot look at or change another customer's orders.
- **Money decisions are code, not prompts.** Eligibility (delivered, 30-day window, not already refunded) and the approval threshold are plain Python in `evaluate()` and `approval()`. The LLM only extracts what the customer asked for.
- **`interrupt()` sits in its own node** with no side effects before it, because a resumed node re-runs from the top.
- **Model resilience.** `llm.invoke` retries a malformed tool call once and falls back to a second model on a rate limit. If every model is unavailable it raises `LLMUnavailable`, which the UI shows as a friendly message.
- **Deterministic fallback for order matching.** If the model returns no order id, the item named in the message is matched against the customer's orders.
