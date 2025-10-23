# graph_definition.py
import json
import time
import datetime
import os
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from google import genai
from dotenv import load_dotenv

from tools import load_products, find_product
from hitl import get_human_response

load_dotenv()

# Define the shared state schema for the graph
class GraphState(TypedDict):
    user_input: str
    intent: Optional[str]
    intent_confidence: Optional[float]
    product_name: Optional[str]
    product_info: Optional[str]
    product_price: Optional[float]
    product_found: Optional[bool]
    product_stock: Optional[int] 
    product_aisle: Optional[str] 
    product_unit: Optional[str] 
    used_human: Optional[bool]
    response: Optional[str]
    execution_path: Optional[list]

# Initialize GenAI client (reads GEMINI_API_KEY from environment)
try:
    client = genai.Client()
    print("[INFO] Gemini API client initialized successfully")
except Exception as e:
    print(f"[ERROR] Failed to initialize Gemini client: {e}")
    print("Please ensure GEMINI_API_KEY is set in your .env file")
    raise

def append_json_entry(filename: str, entry: dict):
    """Append a log entry to a JSON file, creating it if it doesn't exist."""
    try:
        with open(filename, 'r') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = []
    data.append(entry)
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)

# Node 1: IntentNode 
def intent_node(state: GraphState) -> GraphState:
    """
    Classify customer query intent using Gemini with retry logic.
    Handles 503 errors with exponential backoff.
    """
    start_time = time.time()
    user_query = state.get('user_input', '')
    
    if 'execution_path' not in state or state['execution_path'] is None:
        state['execution_path'] = []
    state['execution_path'].append("IntentNode")
    
    # Enhanced prompt with better examples
    prompt = f"""Classify the intent of this customer query: '{user_query}'.

Intent Categories:
- product_query: Searching for a specific product (e.g., "Where is milk?", "Do you have bread?")
- stock_query: Asking about product quantity/availability (e.g., "How much milk is available?", "How many eggs in stock?", "Do you have milk available?")
- price_query: Asking about product prices (e.g., "How much is milk?", "What's the price of eggs?")
- store_info: General store questions (e.g., "How many products do you have?", "What are your hours?", "Where is your store?")
- complaint: Customer complaints or issues (e.g., "I'm unhappy with service", "Product was damaged")
- other: Anything else (gibberish, unclear requests, random characters)

For gibberish or meaningless input, use 'other' with LOW confidence (0.1-0.3).

Respond in JSON format with keys 'intent' and 'confidence' (0.0-1.0).
Example: {{"intent": "store_info", "confidence": 0.95}}

Response:"""

    # Retry configuration with exponential backoff
    max_retries = 3
    retry_delay = 2
    max_backoff = 16

    intent = "unknown"
    confidence = 0.0

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash-lite",
                contents=prompt
            )

            # Parse JSON response
            response_text = response.text.strip()

            # Proper handling of markdown JSON blocks
            if response_text.startswith("```json"):
                response_text = response_text.replace("```json", "").replace("```", "").strip()
            elif response_text.startswith("```"):
                response_text = response_text.replace("```", "").strip()

            result = json.loads(response_text)
            intent = result.get("intent", "unknown")
            confidence = float(result.get("confidence", 0.0))
            
            # 🔥 NEW: Post-processing validation for gibberish detection
            query_lower = user_query.lower().strip()
            
            # Check for gibberish patterns
            is_gibberish = (
                len(query_lower) < 3 or  # Too short
                not any(c.isalpha() for c in query_lower) or  # No letters
                all(c == query_lower for c in query_lower) or  # Repeated character (aaa, ???)
                not any(word in query_lower for word in [
                    'milk', 'bread', 'egg', 'banana', 'apple', 'chicken', 'beef', 'fish',
                    'cheese', 'yogurt', 'water', 'coffee', 'pasta', 'rice', 'how', 'what',
                    'where', 'when', 'why', 'price', 'cost', 'many', 'much', 'unhappy',
                    'complaint', 'problem', 'issue', 'product', 'store', 'have', 'sell',
                    'find', 'located', 'aisle'
                ])  # No recognizable keywords
            )
            
            # Override high confidence for gibberish
            if is_gibberish and confidence > 0.5:
                print(f"[INFO] Detected gibberish query '{user_query}' - lowering confidence")
                intent = "other"
                confidence = 0.3  # Force low confidence
            
            break  # success → exit retry loop

        except Exception as e:
            error_str = str(e)

            # Check if it's a 503 (overloaded) error
            if "503" in error_str and attempt < max_retries - 1:
                backoff_time = min(retry_delay * (2 ** attempt), max_backoff)
                print(f"[WARN] Model overloaded (attempt {attempt + 1}/{max_retries}). Retrying in {backoff_time:.1f}s...")
                time.sleep(backoff_time)
                continue

            # Enhanced fallback with gibberish detection
            print(f"[WARN] Intent classification failed: {error_str}. Using fallback.")
            query_lower = user_query.lower()

            # Detect gibberish/unknown queries with LOW confidence
            if len(query_lower) < 3 or not any(c.isalpha() for c in query_lower):
                intent = "other"
                confidence = 0.3  # Low confidence to trigger HITL
            
            # Detect store info queries
            elif any(word in query_lower for word in ["how many", "number of", "count", "hours", "open", "close", "location", "address", "categories", "departments"]):
                intent = "store_info"
                confidence = 0.85
            
            # Detect complaint queries
            elif any(word in query_lower for word in ["unhappy", "complaint", "disappointed", "angry", "frustrated", "issue", "problem", "terrible", "bad service"]):
                intent = "complaint"
                confidence = 0.85
            
            # Detect price queries
            elif any(word in query_lower for word in ["price", "cost", "how much"]):
                intent = "price_query"
                confidence = 0.6
            # Detect stock/quantity queries
            elif any(word in query_lower for word in ["how much", "how many", "in stock", "available", "quantity", "left"]) and not any(word in query_lower for word in ["cost", "price", "dollar", "$"]):
                intent = "stock_query"
                confidence = 0.75

            # Detect product location queries
            elif any(word in query_lower for word in ["where", "aisle", "find", "located", "do you have", "sell"]):
                intent = "product_query"
                confidence = 0.6
            
            # Unknown/ambiguous queries - LOW confidence
            else:
                intent = "other"
                confidence = 0.4  # Low confidence to potentially trigger HITL
            
            break

    state["intent"] = intent
    state["intent_confidence"] = confidence

    # Logging
    end_time = time.time()
    duration = end_time - start_time
    summary = f"Intent classified as '{intent}' (confidence={confidence:.2f})"

    append_json_entry("execution_log.json", {
        "node": "IntentNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "duration": duration,
        "summary": summary
    })
    append_json_entry("conversation_log.json", {
        "node": "IntentNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "state": dict(state)
    })

    return state


# Load product data once (assumes products.json in same directory)
try:
    PRODUCTS = load_products('products.json')
    print(f"[INFO] Loaded {len(PRODUCTS)} products from database")
except FileNotFoundError:
    print("[WARN] products.json not found. Creating empty product list.")
    PRODUCTS = []


# Node 2: DBNode - lookup product info in local JSON database
def db_node(state: GraphState) -> GraphState:
    """Query local product database for matching products."""
    start_time = time.time()
    
    if 'execution_path' not in state or state['execution_path'] is None:
        state['execution_path'] = []
    state['execution_path'].append("DBNode")
    
    query = state.get('user_input', '')
    intent = state.get('intent', '')
    
    # Handle store_info intent
    if intent == 'store_info':
        categories = set(p.get('category', 'Unknown') for p in PRODUCTS)
        state['product_found'] = True
        state['product_name'] = "Store Information"
        state['product_info'] = (f"We currently have {len(PRODUCTS)} products across "
                                 f"{len(categories)} categories: {', '.join(sorted(categories))}")
        state['product_price'] = None
        state['product_stock'] = None  # NEW
        summary = f"Returned store info: {len(PRODUCTS)} products"
    
    # Handle complaint intent
    elif intent == 'complaint':
        state['product_found'] = True
        state['product_name'] = "Complaint"
        state['product_info'] = "Customer complaint logged"
        state['product_price'] = None
        state['product_stock'] = None  
        summary = "Complaint detected"
    
    # Handle product/price/stock queries
    else:
        product = find_product(query, PRODUCTS)

        if product:
            state['product_name'] = product.get('name')
            state['product_info'] = product.get('description')
            state['product_price'] = product.get('price')
            state['product_stock'] = product.get('stock')  
            state['product_aisle'] = product.get('aisle')  
            state['product_unit'] = product.get('unit')    
            state['product_found'] = True
            summary = f"Found '{product.get('name')}' - Stock: {product.get('stock')}, Price: ${product.get('price')}"
        else:
            state['product_name'] = None
            state['product_info'] = None
            state['product_price'] = None
            state['product_stock'] = None  
            state['product_found'] = False
            summary = "Product not found"

    # Logging
    end_time = time.time()
    duration = end_time - start_time
    append_json_entry('execution_log.json', {
        "node": "DBNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "duration": duration,
        "summary": summary
    })

    return state


# Node 3: ConditionalNode - route based on confidence
def conditional_node(state: GraphState) -> GraphState:
    """Route to human or automated response based on confidence threshold."""
    start_time = time.time()
    confidence = state.get('intent_confidence') or 0.0
    threshold = 0.7
    
    if 'execution_path' not in state or state['execution_path'] is None:
        state['execution_path'] = []
    state['execution_path'].append("ConditionalNode")
    
    if confidence < threshold:
        state['used_human'] = True
        summary = f"Low confidence ({confidence:.2f}); routing to human-in-the-loop"
    else:
        state['used_human'] = False
        summary = f"High confidence ({confidence:.2f}); routing to automated response"

    # Logging
    end_time = time.time()
    duration = end_time - start_time
    append_json_entry('execution_log.json', {
        "node": "ConditionalNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "duration": duration,
        "summary": summary
    })
    append_json_entry('conversation_log.json', {
        "node": "ConditionalNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "state": dict(state)
    })

    return state


# Node 4: HITLNode - human-in-the-loop CLI interaction
def hitl_node(state: GraphState) -> GraphState:
    """Request human intervention for low-confidence queries."""
    start_time = time.time()
    
    if 'execution_path' not in state or state['execution_path'] is None:
        state['execution_path'] = []
    state['execution_path'].append("HITLNode")
    
    print("\n" + "="*60)
    print("⚠️  HUMAN INTERVENTION REQUIRED")
    print("="*60)
    print(f"Customer query: {state.get('user_input', '')}")
    print(f"Detected intent: {state.get('intent', 'unknown')}")
    print(f"Confidence: {state.get('intent_confidence', 0.0):.2f}")
    print("="*60 + "\n")

    response = get_human_response()
    state['response'] = response
    summary = "Human provided response"

    # Logging
    end_time = time.time()
    duration = end_time - start_time
    append_json_entry('execution_log.json', {
        "node": "HITLNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "duration": duration,
        "summary": summary
    })
    append_json_entry('conversation_log.json', {
        "node": "HITLNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "state": dict(state)
    })

    return state


# Node 5: ResponseNode - format and output final reply
def response_node(state: GraphState) -> GraphState:
    """Generate final response based on gathered information."""
    start_time = time.time()

    # Track execution path with correct node name
    if 'execution_path' not in state or state['execution_path'] is None:
        state['execution_path'] = []
    state['execution_path'].append("ResponseNode")
    
    # Get confidence and intent for display
    confidence = state.get('intent_confidence', 0.0)
    intent = state.get('intent', 'unknown')

    # Use human response if provided
    if state.get('used_human'):
        response = state.get('response', '')
    else:
        # Handle each intent type separately
        intent_type = state.get('intent', '')
        
        # Handle store_info intent
        if intent_type == 'store_info':
            # Calculate store statistics from PRODUCTS
            categories = set(p.get('category', 'Unknown') for p in PRODUCTS)
            response = (f"We currently have {len(PRODUCTS)} products in our database "
                       f"across {len(categories)} categories: {', '.join(sorted(categories))}.")
        
        # Handle complaint intent
        elif intent_type == 'complaint':
            response = ("I'm very sorry to hear about your experience. A customer service "
                       "representative will contact you shortly to address your concerns. "
                       "Your feedback is important to us.")
        
        # NEW: Handle stock_query intent (quantity/availability questions)
        elif intent_type == 'stock_query':
            if state.get('product_found'):
                name = state.get('product_name')
                stock = state.get('product_stock')
                unit = state.get('product_unit', 'units')
                aisle = state.get('product_aisle', 'Unknown')
                
                if stock is not None and stock > 0:
                    response = (f"We currently have {stock} units of '{name}' in stock "
                               f"({unit} each), located in aisle {aisle}.")
                elif stock == 0:
                    response = f"'{name}' is currently out of stock. Please check back later or ask a staff member."
                else:
                    response = f"Stock information for '{name}' is unavailable at the moment."
            else:
                response = "I'm sorry, I could not find that product. Could you specify the product name?"
        
        # Handle product_query (location queries)
        elif intent_type == 'product_query':
            if state.get('product_found'):
                name = state.get('product_name')
                aisle = state.get('product_aisle', 'Unknown')
                info = state.get('product_info')
                stock = state.get('product_stock')
                
                # Include availability info if stock is low or zero
                stock_notice = ""
                if stock is not None:
                    if stock == 0:
                        stock_notice = " (Currently out of stock)"
                    elif stock < 10:
                        stock_notice = f" (Only {stock} left in stock)"
                
                response = f"'{name}' is located in aisle {aisle}{stock_notice}. {info}"
            else:
                response = "I'm sorry, I could not find that product. Could you specify or try again?"
        
        # Handle price_query
        elif intent_type == 'price_query':
            if state.get('product_found'):
                name = state.get('product_name')
                price = state.get('product_price')
                unit = state.get('product_unit', '')
                response = f"'{name}' costs ${price} per {unit}." if unit else f"'{name}' costs ${price}."
            else:
                response = "I'm sorry, I could not find that product to check the price. Could you specify or try again?"
        
        # Handle other/unknown intent
        else:
            response = ("I'm not sure I understand your request. Could you please rephrase "
                       "or ask about our products, prices, stock availability, or store information?")
    
    # Add metadata at the end
    execution_path_str = ' → '.join(state.get('execution_path', ['Unknown']))
    response = f"{response}\n\n[Intent: {intent} | Confidence: {confidence:.2f} | Path: {execution_path_str}]"

    state['response'] = response
    summary = f"Generated response for intent '{intent}' with confidence {confidence:.2f}"

    # Logging
    end_time = time.time()
    duration = end_time - start_time
    append_json_entry('execution_log.json', {
        "node": "ResponseNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "duration": duration,
        "summary": summary,
        "execution_path": state.get('execution_path', [])
    })
    append_json_entry('conversation_log.json', {
        "node": "ResponseNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "state": dict(state)
    })

    return state

# Build the workflow graph
builder = StateGraph(GraphState)
builder.add_node("IntentNode", intent_node)
builder.add_node("DBNode", db_node)
builder.add_node("ConditionalNode", conditional_node)
builder.add_node("HITLNode", hitl_node)
builder.add_node("ResponseNode", response_node)


# Define edges (START is the entry point, END is terminal)
builder.add_edge(START, "IntentNode")
builder.add_edge("IntentNode", "DBNode")
builder.add_edge("DBNode", "ConditionalNode")


# Conditional edge: <0.7 confidence -> HITLNode, else -> ResponseNode
def routing_func(state: GraphState) -> str:
    return "HITLNode" if (state.get('intent_confidence') or 0.0) < 0.7 else "ResponseNode"


builder.add_conditional_edges("ConditionalNode", routing_func, {
    "HITLNode": "HITLNode",
    "ResponseNode": "ResponseNode"
})


builder.add_edge("HITLNode", "ResponseNode")
builder.add_edge("ResponseNode", END)


# Compile the graph (use SUPERMARKET_SUPPORT_GRAPH in main)
SUPERMARKET_SUPPORT_GRAPH = builder.compile()
print("[INFO] LangGraph workflow compiled successfully\n")
