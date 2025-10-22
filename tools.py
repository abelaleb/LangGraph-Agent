# tools.py
import json


def load_products(file_path: str):
    """
    Load product data from a JSON file.
    Returns a list of product dicts.
    """
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def find_product(query: str, products: list) -> dict:
    """
    Find a product using fuzzy matching with aliases.
    Supports multiple search strategies:
    1. Exact name match (case-insensitive)
    2. Alias matching
    3. Partial word matching
    4. Category matching
    
    Returns the best matching product or None.
    """
    query_lower = query.lower().strip()
    query_words = set(query_lower.split())
    
    best_match = None
    best_score = 0
    
    for product in products:
        score = 0
        
        # Strategy 1: Exact name match (highest priority)
        product_name = product.get("name", "").lower()
        if query_lower == product_name:
            return product
        
        # Strategy 2: Check aliases
        aliases = product.get("aliases", [])
        for alias in aliases:
            alias_lower = alias.lower()
            if query_lower == alias_lower:
                return product
            if query_lower in alias_lower or alias_lower in query_lower:
                score += 5
        
        # Strategy 3: Partial name match
        if query_lower in product_name:
            score += 4
        
        # Strategy 4: Word-level matching
        product_words = set(product_name.split())
        common_words = query_words & product_words
        if common_words:
            score += len(common_words) * 2
        
        # Strategy 5: Category match (bonus)
        category = product.get("category", "").lower()
        if query_lower in category or category in query_lower:
            score += 1
        
        # Track best match
        if score > best_score:
            best_score = score
            best_match = product
    
    # Only return if we have a reasonable match
    return best_match if best_score >= 2 else None
