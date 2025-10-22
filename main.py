# main.py
import time
import json
from graph_definition import support_graph, initial_state
from utils import append_execution_log, append_conversation_log, load_products
import os

def resolve_pronouns(user_input: str, state: dict):
    # Very simple 'it' replacement using last_product
    if "last_product" in state and state.get("last_product"):
        if user_input.strip().lower() == "it":
            return state["last_product"]
        if " it " in user_input:
            return user_input.replace(" it ", f" {state['last_product']} ")
    return user_input

def run_cli():
    products = load_products("products.json")
    state = initial_state.copy()
    # If there's a persisted conversation log, we could load last state (optional)
    print("Welcome to SuperMarketBot! Ask your question below (type 'exit' to quit).")
    while True:
        user_input = input("> ").strip()
        if user_input.lower() in {"exit","quit"}:
            print("Goodbye!")
            break
        # handle basic pronoun resolution
        user_input = resolve_pronouns(user_input, state)
        # reset necessary fields for new query but preserve last_product if exists
        last_product = state.get("last_product")
        state = initial_state.copy()
        if last_product:
            state["last_product"] = last_product
        state["user_query"] = user_input
        state["attempt"] = 0
        state["approved"] = False
        state["path"] = []

        start = time.time()
        output_state = support_graph.invoke(state)
        end = time.time()

        # If a product was identified, store last_product for context carryover
        if isinstance(output_state.get("result"), dict):
            output_state["last_product"] = output_state["result"].get("product_name")

        # print final answer if produced
        answer = output_state.get("final_answer") or output_state.get("result") or ""
        if isinstance(answer, dict):
            # shouldn't happen, but handle gracefully
            answer = json.dumps(answer, ensure_ascii=False)
        print(answer)

        # Execution summary
        elapsed = end - start
        path = output_state.get("path", [])
        if path:
            print(f"[Execution Path] {' -> '.join(path)} (Total runtime: {elapsed:.2f}s)")
        else:
            print(f"(Response generated in {elapsed:.2f}s)")

        # Log summary to execution_log
        append_execution_log("GraphInvoke", elapsed, f"path={'->'.join(path)}")

if __name__ == "__main__":
    run_cli()
