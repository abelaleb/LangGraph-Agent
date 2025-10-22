# tools.py
from typing import Dict, Tuple, Any
from utils import load_products, simple_match_product

PRODUCTS = load_products("products.json")

def query_product(user_query: str) -> Tuple[Dict[str, Any] | None, float]:
    """
    Query local product DB (products.json).
    Returns (product or None, confidence)
    """
    product, confidence = simple_match_product(user_query, PRODUCTS)
    return product, confidence
