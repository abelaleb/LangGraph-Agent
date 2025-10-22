# nodes.py
import time
from typing import Dict, Any
from utils import append_conversation_log, append_execution_log
from tools import query_product
import os
import random

# LLM call wrapper (mock + optional Gemini integration)
USE_GEMINI = os.environ.get("USE_GEMINI", "false").lower() in ("1","true","yes")

# --- Simple mock LLM functions (for offline testing) ---
def mock_classify_intent(query: str):
    # very simple intent classification
    q = query.lower()
    if any(w in q for w in ["price", "how much", "cost"]):
        return "price_query", 0.95
    if any(w in q for w in ["where", "aisle", "where is", "located"]):
        return "product_query", 0.9
    if any(w in q for w in ["order", "track", "delivered"]):
        return "order_query", 0.9
    if any(w in q for w in ["complaint", "problem", "broken", "bad"]):
        return "complaint", 0.9
    # default fallback
    return "product_query", 0.7

# If USE_GEMINI, attempt to use LangChain's Vertex wrapper.
# This block only runs if USE_GEMINI=true and langchain is installed/configured.
if USE_GEMINI:
    try:
        from langchain.chat_models import ChatVertexAI
        vertex_llm = ChatVertexAI(model_name="gemini-2.5-flash-lite", max_output_tokens=512)
    except Exception as e:
        vertex_llm = None
        print("[WARN] USE_GEMINI is true but ChatVertexAI could not be initialized:", e)

def llm_classify_intent(query: str):
    """
    Unified entry for intent detection: uses Gemini if available, otherwise mock.
    Returns (intent_label, confidence)
    """
    if USE_GEMINI and 'vertex_llm' in globals() and globals()['vertex_llm']:
        # call Gemini via LangChain
        try:
            prompt = (
                "Classify the intent of the following customer message into one of these labels: "
                "product_query, price_query, store_info, order_query, complaint, other. "
                "Output JSON: {\"intent\":\"<label>\", \"confidence\": <0.0-1.0>}.\n\n"
                f"Message: {query}"
            )
            resp = globals()['vertex_llm'].predict(prompt)
            # naive parse: look for label and numeric confidence; if fails, fallback:
            import re, json
            # attempt JSON parse
            try:
                parsed = json.loads(resp)
                return parsed.get("intent","other"), float(parsed.get("confidence",0.5))
            except:
                # fallback simple heuristics
                if "product" in resp.lower():
                    return "product_query", 0.85
                return "other", 0.5
        except Exception as e:
            print("[WARN] Gemini call failed:", e)
            return mock_classify_intent(query)
    else:
        return mock_classify_intent(query)

# ---------------- Node implementations ----------------

def intent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    q = state.get("user_query", "")
    intent, conf = llm_classify_intent(q)
    state_update = {"intent": intent, "intent_confidence": conf}
    end = time.time()
    append_conversation_log(state_update, "IntentNode")
    append_execution_log("IntentNode", end-start, f"intent={intent}")
    print(f"[LLM Node] Intent detected: {intent} (conf={conf})")
    # Also append node to path trace
    state.setdefault("path", []).append("IntentNode")
    return state_update

def db_node(state: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    q = state.get("user_query", "")
    product, confidence = query_product(q)
    state_update = {}
    if product:
        # summarize result
        summary = {
            "product_id": product["id"],
            "product_name": product["name"],
            "aisle": product.get("aisle"),
            "price": product.get("price"),
            "stock": product.get("stock")
        }
        state_update["result"] = summary
        # We combine DB confidence with any existing intent confidence if needed
        state_update["confidence"] = confidence
        print(f"[DB Node] Found {product['name']} (confidence {confidence})")
    else:
        state_update["result"] = ""
        state_update["confidence"] = 0.0
        print("[DB Node] No matching product found.")
    end = time.time()
    append_conversation_log(state_update, "DBNode")
    append_execution_log("DBNode", end-start, f"found={bool(product)}")
    state.setdefault("path", []).append("DBNode")
    return state_update

def conditional_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Decide branch: retry / hitl / respond
    Retry if no result and attempt < max_attempts
    HITL if confidence < threshold
    Respond otherwise
    """
    start = time.time()
    branch = "respond"
    attempt = state.get("attempt", 0)
    result = state.get("result", "")
    conf = state.get("confidence", 0.0)
    MAX_RETRIES = 1
    CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", 0.7))
    if (not result) or result == "":
        if attempt < MAX_RETRIES:
            # Simplify query (naive) and retry
            q = state.get("user_query", "")
            words = [w for w in q.split() if w.lower() not in ("fresh","organic","brand","the","a","an")]
            simplified = " ".join(words) or q
            state["user_query"] = simplified
            state["attempt"] = attempt + 1
            branch = "retry"
            print("[Conditional Node] No result: retrying with simplified query...")
        else:
            # give up and respond with not-found message
            state["result"] = f"Sorry, we don't have \"{state.get('user_query','that item')}\" in stock."
            state["confidence"] = 1.0
            branch = "respond"
            print("[Conditional Node] No result after retries — will respond not-found.")
    elif conf < CONF_THRESHOLD:
        branch = "hitl"
        print("[Conditional Node] Confidence < threshold — send to HITL.")
    else:
        branch = "respond"
        print("[Conditional Node] Confident result — responding automatically.")
    state_update = {"branch": branch}
    end = time.time()
    append_conversation_log(state_update, "ConditionalNode")
    append_execution_log("ConditionalNode", end-start, f"branch={branch}")
    state.setdefault("path", []).append("ConditionalNode")
    return state_update

def hitl_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pause for human approval/correction via CLI.
    """
    start = time.time()
    issue = state.get("result") or "No relevant data"
    print(f'\n[HITL] System uncertain: "{issue}" — Human approval required.')
    human_input = input('Enter corrected info (e.g., "Yes: aisle 5, stock 10") or type "approve":\n> ').strip()
    state_update = {}
    if human_input.lower() != "approve" and human_input != "":
        # take human correction as final result
        state_update["result"] = human_input
        state_update["approved"] = True
        state_update["confidence"] = 1.0
        print("[HITL Node] Received human correction. Continuing...")
    else:
        state_update["approved"] = True
        print("[HITL Node] Human approved the AI answer.")
    end = time.time()
    append_conversation_log(state_update, "HITLNode")
    append_execution_log("HITLNode", end-start, f"human_input_len={len(human_input)}")
    state.setdefault("path", []).append("HITLNode")
    return state_update

def response_node(state: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    # Compose final answer into "final_answer"
    if isinstance(state.get("result"), dict):
        r = state["result"]
        stock = r.get("stock", None)
        if isinstance(stock, int) and stock > 0:
            final = f"Okay! {r['product_name']} is available in aisle {r.get('aisle','?')}. Price: ${r.get('price','?')}. Stock: {stock}."
        elif isinstance(stock, int) and stock == 0:
            final = f"Sorry, {r['product_name']} is currently out of stock."
        else:
            final = f"{r['product_name']}: aisle {r.get('aisle','?')}, price ${r.get('price','?')}."
    elif isinstance(state.get("result"), str) and state.get("result").startswith("Sorry"):
        final = state.get("result")
    elif isinstance(state.get("result"), str) and state.get("approved", False):
        # human provided string
        final = state.get("result")
    else:
        final = "Sorry, I couldn't find an answer."
    state_update = {"final_answer": final}
    end = time.time()
    append_conversation_log(state_update, "ResponseNode")
    append_execution_log("ResponseNode", end-start, f"final_len={len(final)}")
    print(f"[Response Node] {final}\n")
    state.setdefault("path", []).append("ResponseNode")
    return state_update
