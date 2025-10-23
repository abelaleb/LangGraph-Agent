import json
import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

try:
    client = genai.Client()
except Exception as e:
    client = None
    print(f"[WARN] Gemini client initialization failed: {e}")


def load_products(file_path: str):
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def find_product(query: str, products: list) -> dict:
    query_lower = query.lower().strip()
    
    for product in products:
        if query_lower == product.get("name", "").lower():
            return product
        
        for alias in product.get("aliases", []):
            if query_lower == alias.lower():
                return product
    
    if client:
        try:
            product_list = []
            for i, p in enumerate(products):
                product_list.append({
                    'id': i,
                    'name': p['name'],
                    'aliases': p.get('aliases', [])
                })
            
            prompt = f"""Find the best matching product for: "{query}"

Products:
{json.dumps(product_list, indent=2)}

Match even with typos/misspellings. Respond with JSON:
{{"product_id": <number or -1 if no match>}}"""
            
            response = client.models.generate_content(
                model="gemini-2.0-flash-lite",
                contents=prompt
            )
            
            response_text = response.text.strip()
            if response_text.startswith("```json"):
                response_text = response_text.replace("```json", "").replace("```", "").strip()
            elif response_text.startswith("```"):
                response_text = response_text.replace("```", "").strip()
            
            result = json.loads(response_text)
            product_id = result.get("product_id", -1)
            
            if 0 <= product_id < len(products):
                return products[product_id]
        except:
            pass
    
    query_words = set(query_lower.split())
    best_match = None
    best_score = 0
    
    for product in products:
        score = 0
        product_name = product.get("name", "").lower()
        
        if query_lower in product_name:
            score += 4
        
        for alias in product.get("aliases", []):
            if query_lower in alias.lower() or alias.lower() in query_lower:
                score += 5
        
        product_words = set(product_name.split())
        common_words = query_words & product_words
        if common_words:
            score += len(common_words) * 2
        
        if score > best_score:
            best_score = score
            best_match = product
    
    return best_match if best_score >= 2 else None
