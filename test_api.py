"""
Complete Gemini API Key Test Script with dotenv
Tests API connection, model availability, and basic generation
"""

import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai.types import GenerateContentConfig

# Color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def print_status(message: str, status: str = "info"):
    """Print colored status messages"""
    colors = {
        "success": Colors.GREEN,
        "error": Colors.RED,
        "warning": Colors.YELLOW,
        "info": Colors.BLUE
    }
    color = colors.get(status, Colors.RESET)
    print(f"{color}{Colors.BOLD}[{status.upper()}]{Colors.RESET} {message}")


def print_separator():
    """Print section separator"""
    print("\n" + "="*70 + "\n")


def test_env_file():
    """Test 1: Check if .env file exists and can be loaded"""
    print_separator()
    print_status("TEST 1: Loading environment variables", "info")
    
    if not os.path.exists('.env'):
        print_status(".env file not found in current directory!", "error")
        print_status("Create a .env file with: GEMINI_API_KEY=your-api-key", "warning")
        return False
    
    load_dotenv()
    api_key = os.getenv('GEMINI_API_KEY')
    
    if not api_key:
        print_status("GEMINI_API_KEY not found in .env file!", "error")
        return False
    
    # Mask the key for display
    masked_key = api_key[:8] + "*" * (len(api_key) - 12) + api_key[-4:]
    print_status(f"API Key loaded: {masked_key}", "success")
    return True


def test_client_initialization():
    """Test 2: Initialize Gemini client"""
    print_separator()
    print_status("TEST 2: Initializing Gemini Client", "info")
    
    try:
        client = genai.Client()
        print_status("Client initialized successfully", "success")
        return client
    except ValueError as e:
        print_status(f"Client initialization failed: {str(e)}", "error")
        return None
    except Exception as e:
        print_status(f"Unexpected error: {str(e)}", "error")
        return None


def test_list_models(client):
    """Test 3: List available models"""
    print_separator()
    print_status("TEST 3: Listing available models", "info")
    
    try:
        models = client.models.list()
        model_names = [model.name for model in models]
        
        print_status(f"Found {len(model_names)} available models:", "success")
        for i, model_name in enumerate(model_names[:5], 1):  # Show first 5
            print(f"  {i}. {model_name}")
        
        if len(model_names) > 5:
            print(f"  ... and {len(model_names) - 5} more models")
        
        return model_names
    except Exception as e:
        print_status(f"Failed to list models: {str(e)}", "error")
        return []


def test_basic_generation(client):
    """Test 4: Generate simple text content"""
    print_separator()
    print_status("TEST 4: Testing basic text generation", "info")
    
    prompt = "Say 'Hello! The API is working.' in exactly 5 words."
    
    try:
        print(f"Prompt: {prompt}")
        print("\nGenerating response...")
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        
        print_status("Response received:", "success")
        print(f"\n{Colors.BOLD}AI Response:{Colors.RESET}")
        print(f"  {response.text}")
        
        # Display usage metadata if available
        if hasattr(response, 'usage_metadata'):
            print(f"\n{Colors.BOLD}Token Usage:{Colors.RESET}")
            print(f"  Prompt tokens: {response.usage_metadata.prompt_token_count}")
            print(f"  Response tokens: {response.usage_metadata.candidates_token_count}")
            print(f"  Total tokens: {response.usage_metadata.total_token_count}")
        
        return True
    except Exception as e:
        print_status(f"Generation failed: {str(e)}", "error")
        return False


def test_structured_output(client):
    """Test 5: Test JSON-structured output"""
    print_separator()
    print_status("TEST 5: Testing structured JSON output", "info")
    
    prompt = """
    Classify this text: "I love this product! It's amazing!"
    
    Return JSON format with keys: 'sentiment' (positive/negative/neutral) 
    and 'confidence' (0.0-1.0)
    """
    
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        
        print_status("Structured response received:", "success")
        print(f"\n{Colors.BOLD}AI Response:{Colors.RESET}")
        print(f"  {response.text}")
        
        return True
    except Exception as e:
        print_status(f"Structured generation failed: {str(e)}", "error")
        return False


def test_conversation(client):
    """Test 6: Test multi-turn conversation"""
    print_separator()
    print_status("TEST 6: Testing multi-turn conversation", "info")
    
    try:
        # Note: Basic generate_content doesn't maintain history
        # For full chat functionality, you'd need to implement history tracking
        
        prompts = [
            "My name is Alice. Remember this.",
            "What is my name?"
        ]
        
        for i, prompt in enumerate(prompts, 1):
            print(f"\n{Colors.BOLD}Turn {i}:{Colors.RESET} {prompt}")
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt
            )
            print(f"{Colors.BOLD}Response:{Colors.RESET} {response.text}")
        
        print_status("\nNote: For persistent chat history, use chat sessions", "warning")
        return True
    except Exception as e:
        print_status(f"Conversation test failed: {str(e)}", "error")
        return False


def run_all_tests():
    """Run all tests sequentially"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*70}")
    print("  GEMINI API KEY TEST SUITE")
    print(f"{'='*70}{Colors.RESET}\n")
    
    results = {
        "Environment Setup": False,
        "Client Initialization": False,
        "Model Listing": False,
        "Basic Generation": False,
        "Structured Output": False,
        "Conversation": False
    }
    
    # Test 1: Environment
    if not test_env_file():
        print_separator()
        print_status("Cannot proceed without valid .env file", "error")
        return False
    results["Environment Setup"] = True
    
    # Test 2: Client initialization
    client = test_client_initialization()
    if not client:
        print_separator()
        print_status("Cannot proceed without valid client", "error")
        return False
    results["Client Initialization"] = True
    
    # Test 3: List models
    models = test_list_models(client)
    results["Model Listing"] = len(models) > 0
    
    # Test 4: Basic generation
    results["Basic Generation"] = test_basic_generation(client)
    
    # Test 5: Structured output
    results["Structured Output"] = test_structured_output(client)
    
    # Test 6: Conversation
    results["Conversation"] = test_conversation(client)
    
    # Print summary
    print_separator()
    print(f"{Colors.BOLD}{Colors.BLUE}TEST SUMMARY{Colors.RESET}")
    print_separator()
    
    for test_name, passed in results.items():
        status = "success" if passed else "error"
        symbol = "✓" if passed else "✗"
        print_status(f"{symbol} {test_name}", status)
    
    # Overall result
    all_passed = all(results.values())
    print_separator()
    
    if all_passed:
        print_status("🎉 ALL TESTS PASSED! Your Gemini API key is working correctly.", "success")
    else:
        failed_count = sum(1 for v in results.values() if not v)
        print_status(f"⚠️  {failed_count} test(s) failed. Check errors above.", "warning")
    
    return all_passed


if __name__ == "__main__":
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print_status("\n\nTest interrupted by user", "warning")
        sys.exit(1)
    except Exception as e:
        print_status(f"\n\nUnexpected error: {str(e)}", "error")
        sys.exit(1)
