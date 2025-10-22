# main.py
import os
from dotenv import load_dotenv
from graph_definition import SUPERMARKET_SUPPORT_GRAPH
load_dotenv()

def main():
    if not os.getenv('GEMINI_API_KEY'):
        print("ERROR: GEMINI_API_KEY not found in environment variables.")
        print("Please create a .env file with your API key:")
        print("  GEMINI_API_KEY=your-api-key-here")
        print("\nGet your API key at: https://aistudio.google.com/apikey")
        return
    
    print("="*60)
    print("🛒 Supermarket Customer Support Assistant")
    print("="*60)
    print("Type 'exit' or 'quit' to end the conversation\n")
    
    while True:
        try:
            user_input = input("\n🧑 Customer: ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ('exit', 'quit', 'bye'):
                print("\n👋 Thank you for using our support system. Goodbye!\n")
                break
            
            # Initialize state with user input
            state = {"user_input": user_input}
            
            # Invoke the LangGraph workflow
            print("🤖 Assistant: ", end="", flush=True)
            result = SUPERMARKET_SUPPORT_GRAPH.invoke(state)
            
            # Extract and display the final response
            response = result.get("response", "I apologize, but I couldn't process your request.")
            print(response)
            
        except KeyboardInterrupt:
            print("\n\n👋 Conversation interrupted. Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("Please try again or type 'exit' to quit.\n")


if __name__ == "__main__":
    main()
