from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from agents.planner import planner_agent


class AgentState(TypedDict):
    query: str
    planner_output: str


# -------------------------
# Planner Node
# -------------------------
def planner_node(state: AgentState):

    result = planner_agent(state["query"])

    return {
        "query": state["query"],
        "planner_output": result
    }


# -------------------------
# Build Graph
# -------------------------
builder = StateGraph(AgentState)

builder.add_node("planner", planner_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", END)

graph = builder.compile()