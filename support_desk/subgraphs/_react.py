"""A small tool-calling agent loop (agent <-> tools) reused by the orders and tech-help subgraphs."""
from langchain_core.messages import SystemMessage
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ..llm import invoke
from ..memory import context_block
from ..state import AgentState


def build_agent(tools: list, system_prompt: str) -> StateGraph:
    def agent(state: AgentState) -> dict:
        system = SystemMessage(f"{system_prompt}\n\n{context_block(state)}")
        reply = invoke(lambda llm: llm.bind_tools(tools), [system, *state["messages"]])
        return {"messages": [reply]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph
