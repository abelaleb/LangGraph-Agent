# minimal_example.py
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# Define the state schema using TypedDict
class MyState(TypedDict):
    message: str

# Node 1: Greet node – adds a greeting to the name in state
def greet(state: MyState) -> MyState:
    name = state.get("message", "") or "World"
    return {"message": f"Hello, {name}"}

# Node 2: Exclaim node – adds an exclamation mark to the message
def exclaim(state: MyState) -> MyState:
    return {"message": state["message"] + "!"}

# Build the graph
workflow = StateGraph(MyState)               # Initialize a state graph with MyState schema
workflow.add_node("greet", greet)            # Add nodes (name, function)
workflow.add_node("exclaim", exclaim)
workflow.add_edge(START, "greet")            # Define edges for flow: START -> greet
workflow.add_edge("greet", "exclaim")        # then greet -> exclaim
workflow.add_edge("exclaim", END)           # and exclaim -> END (workflow completes)

# Compile and run the graph
graph = workflow.compile()                   # compile the workflow into an executable graph
initial_state = {"message": "LangGraph"}     # initial state input
result = graph.invoke(initial_state)         # run the graph with the given state
print(result)
