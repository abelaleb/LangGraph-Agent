# import json
from graph_definition import SUPERMARKET_SUPPORT_GRAPH

def main():
    print("="*60)
    print("🛒 Supermarket Customer Support Assistant")
    print("="*60)
    print("Type 'exit' or 'quit' to end the conversation\n")
    
    persistent_state = {
        'conversation_history': [],
        'last_product': None
    }
    
    while True:
        user_input = input("🧑 Customer: ").strip()
        
        if user_input.lower() in ['exit', 'quit']:
            print("\n👋 Thank you for using our support system!")
            break
        
        if not user_input:
            continue
        
        state = {
            'user_input': user_input,
            'conversation_history': persistent_state['conversation_history'],
            'last_product': persistent_state['last_product']
        }
        
        result = SUPERMARKET_SUPPORT_GRAPH.invoke(state)
        
        print(f"🤖 Assistant: {result['response']}\n")
        
        persistent_state['conversation_history'].append({
            'user': user_input,
            'assistant': result['response'],
            'intent': result.get('intent'),
            'product': result.get('product_name')
        })
        
        if result.get('product_found') and result.get('product_name'):
            persistent_state['last_product'] = {
                'name': result.get('product_name'),
                'price': result.get('product_price'),
                'stock': result.get('product_stock'),
                'aisle': result.get('product_aisle'),
                'unit': result.get('product_unit'),
                'info': result.get('product_info')
            }
        
        if len(persistent_state['conversation_history']) > 10:
            persistent_state['conversation_history'] = persistent_state['conversation_history'][-10:]

if __name__ == "__main__":
    main()
