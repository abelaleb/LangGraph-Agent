# static_workflow.py
"""
Traditional static workflow implementation for comparison.
This shows the old way of building a support bot without LangGraph.
"""

import json
import time
import datetime
from google import genai
from dotenv import load_dotenv
from tools import load_products, find_product

load_dotenv()

# Initialize Gemini client
client = genai.Client()

# Load products
PRODUCTS = load_products('products.json')

def classify_intent_static(user_input):
    """Static intent classification - no retry logic, no state management."""
    prompt = f"""Classify the intent: '{user_input}'.
    
Categories: product_query, price_query, store_info, complaint, other

Respond in JSON: {{"intent": "...", "confidence": 0.0}}"""
    
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash-lite",
            contents=prompt
        )
        result = json.loads(response.text.strip().replace("``````", ""))
        return result.get("intent", "unknown"), result.get("confidence", 0.0)
    except:
        # No fallback logic
        return "unknown", 0.0

def lookup_product_static(user_input):
    """Static product lookup - no intent-based optimization."""
    return find_product(user_input, PRODUCTS)

def generate_response_static(user_input, intent, confidence, product):
    """Static response generation - monolithic if/else structure."""
    
    # No confidence-based routing - just generate response
    if product:
        return f"Product '{product['name']}': {product['description']}. Price is ${product['price']}."
    elif intent == "store_info":
        return f"We have {len(PRODUCTS)} products."
    elif intent == "complaint":
        return "Sorry to hear that. We'll look into it."
    else:
        return "I couldn't find that product."

def run_static_workflow(user_input):
    """
    Main static workflow - linear execution, no state management.
    Problems:
    - Hard to modify or extend
    - No execution tracking
    - No human-in-the-loop
    - No retry logic
    - Monolithic structure
    """
    start_time = time.time()
    
    print(f"\n[STATIC] Processing: {user_input}")
    
    # Step 1: Classify intent (no error handling)
    intent, confidence = classify_intent_static(user_input)
    print(f"[STATIC] Intent: {intent}, Confidence: {confidence}")
    
    # Step 2: Lookup product (always runs, even for store_info)
    product = lookup_product_static(user_input)
    print(f"[STATIC] Product found: {product is not None}")
    
    # Step 3: Generate response (no HITL option)
    response = generate_response_static(user_input, intent, confidence, product)
    
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"[STATIC] Response: {response}")
    print(f"[STATIC] Duration: {duration:.2f}s\n")
    
    return {
        "response": response,
        "intent": intent,
        "confidence": confidence,
        "duration": duration
    }

def main():
    """Test static workflow with sample queries."""
    print("="*80)
    print("🔧 STATIC WORKFLOW DEMONSTRATION")
    print("="*80)
    
    test_queries = [
        "Where is milk?",
        "How many products do you have?",
        "I'm unhappy with service",
    ]
    
    for query in test_queries:
        run_static_workflow(query)
        time.sleep(1)

if __name__ == "__main__":
    main()
