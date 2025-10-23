# graph_definition.py
import json
import time
import datetime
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
    product_stock: Optional[int]
    product_aisle: Optional[str]
    product_unit: Optional[str]
    product_found: Optional[bool]
    used_human: Optional[bool]
    response: Optional[str]  # Both HITL and ResponseNode write to this
    execution_path: Optional[list]
    conversation_history: Optional[list]
    last_product: Optional[dict]


# Initialize GenAI client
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
    start_time = time.time()
    user_query = state.get('user_input', '')
    
    if 'execution_path' not in state or state['execution_path'] is None:
        state['execution_path'] = []
    state['execution_path'].append("IntentNode")
    
    conversation_history = state.get('conversation_history', [])
    last_product = state.get('last_product')
    
    context = ""
    if conversation_history:
        recent_context = conversation_history[-3:]
        context = "\n\nRecent conversation:\n"
        for entry in recent_context:
            context += f"User: {entry['user']}\nAssistant: {entry['assistant'][:100]}...\n"
    
    if last_product:
        context += f"\n\nLast discussed product: {last_product['name']}"
    
    prompt = f"""Classify the intent of this customer query: '{user_query}'.
{context}

Intent Categories:
- product_query: Searching for a specific product location
- price_query: Asking about product prices
- stock_query: Asking about product quantity/availability
- store_info: General store questions
- complaint: Customer complaints or issues
- other: Anything else

IMPORTANT: If the query is ambiguous (like "how much") and refers to the last discussed product, use that context.
Example: If last product was "milk" and user asks "how much", classify based on context (price_query or stock_query).

Respond in JSON format with keys 'intent' and 'confidence' (0.0-1.0).
Example: {{"intent": "price_query", "confidence": 0.90}}

Response:"""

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

            response_text = response.text.strip()

            if response_text.startswith("```json"):
                response_text = response_text.replace("```json", "").replace("```", "").strip()
            elif response_text.startswith("```"):
                response_text = response_text.replace("```", "").strip()

            result = json.loads(response_text)
            intent = result.get("intent", "unknown")
            confidence = float(result.get("confidence", 0.0))
            
            break

        except Exception as e:
            error_str = str(e)

            if "503" in error_str and attempt < max_retries - 1:
                backoff_time = min(retry_delay * (2 ** attempt), max_backoff)
                print(f"[WARN] Model overloaded (attempt {attempt + 1}/{max_retries}). Retrying in {backoff_time:.1f}s...")
                time.sleep(backoff_time)
                continue

            print(f"[WARN] Intent classification failed: {error_str}. Using fallback.")
            query_lower = user_query.lower()

            if len(query_lower) < 3 or not any(c.isalpha() for c in query_lower):
                intent = "other"
                confidence = 0.3
            elif any(word in query_lower for word in ["how many", "number of", "count", "hours", "open", "close", "location", "address"]):
                intent = "store_info"
                confidence = 0.85
            elif any(word in query_lower for word in ["unhappy", "complaint", "disappointed", "angry"]):
                intent = "complaint"
                confidence = 0.85
            elif any(word in query_lower for word in ["how much", "how many"]) and last_product:
                if "cost" in query_lower or "price" in query_lower:
                    intent = "price_query"
                else:
                    intent = "stock_query"
                confidence = 0.75
            elif any(word in query_lower for word in ["price", "cost", "how much"]):
                intent = "price_query"
                confidence = 0.6
            elif any(word in query_lower for word in ["where", "aisle", "find", "located"]):
                intent = "product_query"
                confidence = 0.6
            else:
                intent = "other"
                confidence = 0.4
            
            break

    state["intent"] = intent
    state["intent_confidence"] = confidence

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


# Load product data once
try:
    PRODUCTS = load_products('products.json')
    print(f"[INFO] Loaded {len(PRODUCTS)} products from database")
except FileNotFoundError:
    print("[WARN] products.json not found. Creating empty product list.")
    PRODUCTS = []


# Node 2: DBNode
def db_node(state: GraphState) -> GraphState:
    start_time = time.time()
    
    if 'execution_path' not in state or state['execution_path'] is None:
        state['execution_path'] = []
    state['execution_path'].append("DBNode")
    
    query = state.get('user_input', '')
    intent = state.get('intent', '')
    last_product = state.get('last_product')
    
    if intent == 'store_info':
        categories = set(p.get('category', 'Unknown') for p in PRODUCTS)
        state['product_found'] = True
        state['product_name'] = "Store Information"
        state['product_info'] = (f"We currently have {len(PRODUCTS)} products across "
                                 f"{len(categories)} categories: {', '.join(sorted(categories))}")
        state['product_price'] = None
        state['product_stock'] = None
        summary = f"Returned store info: {len(PRODUCTS)} products"
    
    elif intent == 'complaint':
        state['product_found'] = True
        state['product_name'] = "Complaint"
        state['product_info'] = "Customer complaint logged"
        state['product_price'] = None
        state['product_stock'] = None
        summary = "Complaint detected"
    
    elif intent in ['price_query', 'stock_query'] and last_product and len(query.split()) <= 3:
        state['product_name'] = last_product['name']
        state['product_info'] = last_product['info']
        state['product_price'] = last_product['price']
        state['product_stock'] = last_product['stock']
        state['product_aisle'] = last_product['aisle']
        state['product_unit'] = last_product['unit']
        state['product_found'] = True
        summary = f"Using last product context: {last_product['name']}"
    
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

    end_time = time.time()
    duration = end_time - start_time
    append_json_entry('execution_log.json', {
        "node": "DBNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "duration": duration,
        "summary": summary
    })

    return state


# Node 3: ConditionalNode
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


# Node 4: HITLNode - ✅ DIRECTLY SETS RESPONSE AND GOES TO END
def hitl_node(state: GraphState) -> GraphState:
    """Request human intervention and set final response directly."""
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

    # Get human response
    human_response = get_human_response()
    state['used_human'] = True
    
    # ✅ Directly set the final response with metadata
    confidence = state.get('intent_confidence', 0.0)
    intent = state.get('intent', 'unknown')
    execution_path_str = ' → '.join(state.get('execution_path', ['Unknown']))
    
    state['response'] = f"{human_response}\n\n[Intent: {intent} | Confidence: {confidence:.2f} | Path: {execution_path_str}]"

    summary = f"Human provided response: {human_response[:50]}..."

    # Logging
    end_time = time.time()
    duration = end_time - start_time
    append_json_entry('execution_log.json', {
        "node": "HITLNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "duration": duration,
        "summary": summary,
        "human_response": human_response
    })
    append_json_entry('conversation_log.json', {
        "node": "HITLNode",
        "timestamp": datetime.datetime.now().isoformat(),
        "state": dict(state)
    })

    return state


# Node 5: ResponseNode - ONLY HANDLES AUTOMATED RESPONSES
def response_node(state: GraphState) -> GraphState:
    """Generate automated response based on gathered information."""
    start_time = time.time()

    if 'execution_path' not in state or state['execution_path'] is None:
        state['execution_path'] = []
    state['execution_path'].append("ResponseNode")
    
    confidence = state.get('intent_confidence', 0.0)
    intent = state.get('intent', 'unknown')

    # Handle each intent type separately
    intent_type = state.get('intent', '')
    
    # Handle store_info intent
    if intent_type == 'store_info':
        categories = set(p.get('category', 'Unknown') for p in PRODUCTS)
        response = (f"We currently have {len(PRODUCTS)} products in our database "
                   f"across {len(categories)} categories: {', '.join(sorted(categories))}.")
    
    # Handle complaint intent
    elif intent_type == 'complaint':
        response = ("I'm very sorry to hear about your experience. A customer service "
                   "representative will contact you shortly to address your concerns. "
                   "Your feedback is important to us.")
    
    # Handle stock_query intent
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
    
    # Handle product_query intent
    elif intent_type == 'product_query':
        if state.get('product_found'):
            name = state.get('product_name')
            aisle = state.get('product_aisle', 'Unknown')
            info = state.get('product_info')
            stock = state.get('product_stock')
            
            stock_notice = ""
            if stock is not None:
                if stock == 0:
                    stock_notice = " (Currently out of stock)"
                elif stock < 10:
                    stock_notice = f" (Only {stock} left in stock)"
            
            response = f"'{name}' is located in aisle {aisle}{stock_notice}. {info}"
        else:
            response = "I'm sorry, I could not find that product. Could you specify or try again?"
    
    # Handle price_query intent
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
    
    # Add metadata
    execution_path_str = ' → '.join(state.get('execution_path', ['Unknown']))
    response = f"{response}\n\n[Intent: {intent} | Confidence: {confidence:.2f} | Path: {execution_path_str}]"

    state['response'] = response
    summary = f"Generated automated response for intent '{intent}' with confidence {confidence:.2f}"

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

# Define edges
builder.add_edge(START, "IntentNode")
builder.add_edge("IntentNode", "DBNode")
builder.add_edge("DBNode", "ConditionalNode")

# Conditional routing
def routing_func(state: GraphState) -> str:
    intent = state.get('intent', '')
    confidence = state.get('intent_confidence') or 0.0
    product_found = state.get('product_found', True)

    if confidence < 0.7 or intent in ["unknown", "other"] or not product_found:
        return "HITLNode"
    return "ResponseNode"

builder.add_conditional_edges("ConditionalNode", routing_func, {
    "HITLNode": "HITLNode",
    "ResponseNode": "ResponseNode"
})

# ✅ Both HITL and ResponseNode go directly to END
builder.add_edge("HITLNode", END)
builder.add_edge("ResponseNode", END)

# Compile the graph
SUPERMARKET_SUPPORT_GRAPH = builder.compile()
print("[INFO] LangGraph workflow compiled successfully\n")
