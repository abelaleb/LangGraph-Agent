# graph_definition.py
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from nodes import intent_node, db_node, conditional_node, hitl_node, response_node

class SupportState(TypedDict):
    user_query: str
    intent: str
    intent_confidence: float
    result: object
    confidence: float
    approved: bool
    branch: str
    attempt: int
    final_answer: str
    path: list

# Initialize builder
builder = StateGraph(SupportState)

# Add nodes
builder.add_node("IntentNode", intent_node)
builder.add_node("DBNode", db_node)
builder.add_node("ConditionalNode", conditional_node)
builder.add_node("HITLNode", hitl_node)
builder.add_node("ResponseNode", response_node)

# Edges
builder.add_edge(START, "IntentNode")
builder.add_edge("IntentNode", "DBNode")
builder.add_edge("DBNode", "ConditionalNode")
# conditional branching edges use condition lambdas on state:
builder.add_edge("ConditionalNode", "DBNode", condition=lambda s: s.get("branch") == "retry")
builder.add_edge("ConditionalNode", "HITLNode", condition=lambda s: s.get("branch") == "hitl")
builder.add_edge("ConditionalNode", "ResponseNode", condition=lambda s: s.get("branch") == "respond")
builder.add_edge("HITLNode", "ResponseNode")
builder.add_edge("ResponseNode", END)

# compile graph
support_graph = builder.compile()

# initial state template
initial_state = {
    "user_query": "",
    "intent": "",
    "intent_confidence": 0.0,
    "result": "",
    "confidence": 0.0,
    "approved": False,
    "branch": "",
    "attempt": 0,
    "final_answer": "",
    "path": []
}
