# utils.py
import json
import time
import os
from typing import Any, Dict

LOG_DIR = "logs"
CONV_LOG = os.path.join(LOG_DIR, "conversation_log.jsonl")
EXEC_LOG = os.path.join(LOG_DIR, "execution_log.jsonl")

os.makedirs(LOG_DIR, exist_ok=True)

def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")

def append_conversation_log(state: Dict[str, Any], node_name: str):
    entry = {
        "timestamp": now_iso(),
        "node": node_name,
        "state": state.copy()
    }
    with open(CONV_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def append_execution_log(node: str, duration: float, result_summary: str):
    entry = {
        "timestamp": now_iso(),
        "node": node,
        "duration": round(duration, 4),
        "result": result_summary
    }
    with open(EXEC_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def load_products(path="products.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# def simple_match_product(query: str, products: list):
#     """
#     Returns (product, confidence) or (None, 0.0)
#     Simple fuzzy strategy: exact token intersection with aliases/normed words
#     """
#     q = query.lower().strip()
#     # token set
#     tokens = set([w.strip() for w in q.replace(",", " ").split() if w.strip()])
#     best = None
#     best_score = 0.0
#     for p in products:
#         # check name and aliases
#         name_tokens = set()
#         for a in [p.get("name","")] + p.get("aliases", []):
#             name_tokens |= set(a.lower().split())
#         score = len(tokens & name_tokens) / max(1, len(name_tokens))
#         # small boost if exact substring
#         if p["name"].lower() in q or any(alias in q for alias in p.get("aliases", [])):
#             score += 0.3
#         if score > best_score:
#             best_score = score
#             best = p
#     # normalization cap
#     if best_score > 1.0:
#         best_score = 1.0
#     return best, round(best_score, 2)
