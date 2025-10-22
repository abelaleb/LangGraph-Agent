# 🛒 Supermarket Support Bot (LangGraph)

A modular, stateful, and human-in-the-loop customer support assistant for supermarkets, built using [LangGraph](https://github.com/langchain-ai/langgraph).

***

## 🚀 Features

- **Graph-based workflow**: 5 modular nodes (LLM, DB, Conditional, HITL, Response)
- **State & memory management**: Tracks user input, intent, product info, execution path
- **Human-in-the-loop**: Low-confidence queries trigger human intervention
- **Branching & retry logic**: Robust error handling and conditional flows
- **Execution tracking**: Logs node order, timing, and outcomes
- **CLI interface**: Simple, interactive command-line UI
- **Graph visualization**: Mermaid diagram for workflow structure

***

## 📦 Project Structure

```
.
├── main.py                # CLI entry point
├── graph_definition.py    # LangGraph workflow definition
├── tools.py               # Product DB utilities
├── hitl.py                # Human-in-the-loop input
├── products.json          # Product database (35 items)
├── static_workflow.py     # Static workflow for comparison
├── visualize_graph.py     # Mermaid diagram generator
├── test_all_scenarios.py  # Automated test suite
├── requirements.txt       # Python dependencies
├── execution_log.json     # Node execution logs
├── conversation_log.json  # Conversation state logs
├── workflow_diagram.mmd   # Mermaid graph output
├── comparison_report.md   # Static vs. LangGraph comparison
└── README.md              # This file
```

***

## ⚡️ Quickstart

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd <your-repo-directory>
```

### 2. Install Dependencies

It's recommended to use a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Set Up API Keys

- Obtain a [Google Gemini API key](https://aistudio.google.com/apikey) (or set `GOOGLE_API_KEY`)
- Create a `.env` file in the project root:

```
GEMINI_API_KEY=your-gemini-api-key-here
# or
GOOGLE_API_KEY=your-google-api-key-here
```

### 4. Run the Bot (CLI)

```bash
python main.py
```

You should see:
```
🛒 Supermarket Customer Support Assistant
Type 'exit' or 'quit' to end the conversation
```

#### Example Conversation
```
🧑 Customer: Where can I find milk?
🤖 Assistant: Product 'Organic Whole Milk': Fresh organic whole milk from local farms, rich in vitamins and calcium. Price is $4.99.
[Intent: product_query | Confidence: 0.99 | Path: IntentNode → DBNode → ConditionalNode → ResponseNode]

🧑 Customer: xyzabc
🤖 Assistant: ⚠️  HUMAN INTERVENTION REQUIRED ...
```

***

## 🧑‍💻 Human-in-the-Loop (HITL)

- If the system is unsure (confidence < 0.7), it will prompt for a human response in the terminal.
- Type your answer and press Enter to send it to the customer.

***

## 🗂️ Product Database

- Products are loaded from `products.json` (35 items, 11 categories)
- You can add/edit products in this file (must be valid JSON)

***

## 📝 Logging & State

- **execution_log.json**: Node execution order, timing, and summary
- **conversation_log.json**: Full state after each node
- **Each response**: Shows intent, confidence, and execution path

***

## 📊 Visualize the Workflow

Generate a Mermaid diagram of the workflow:

```bash
python visualize_graph.py
```
- Output: `workflow_diagram.mmd`
- Paste the contents into [https://mermaid.live](https://mermaid.live) to view the graph

***

## 🧪 Automated Testing

Run the comprehensive test suite:

```bash
python test_all_scenarios.py
```
- Tests all intent types, HITL triggering, and execution paths

***

## 🆚 Static vs. LangGraph Workflow

- See `comparison_report.md` for a detailed analysis of flexibility, maintainability, and performance
- Run the static workflow for comparison:

```bash
python static_workflow.py
```

***

## 🛠️ Customization

- **Add new intents**: Update `db_node` and `response_node` in `graph_definition.py`
- **Change confidence threshold**: Edit `threshold` in `conditional_node`
- **Add new products**: Edit `products.json`

***

## 📝 Troubleshooting

- **API Key errors**: Ensure `.env` is present and contains a valid key
- **Missing products.json**: Copy the provided sample or create your own
- **Dependency issues**: Run `pip install -r requirements.txt` again

***

## 📚 Further Reading

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Google Gemini API](https://aistudio.google.com/apikey)

***

## 📄 License

MIT License. See `LICENSE` file for details.