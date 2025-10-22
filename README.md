# SuperMarketBot — LangGraph CLI (Local + Gemini option)

This project implements a LangGraph-based supermarket customer support assistant (CLI) with:
- Graph nodes: Intent(LLM) → DB → Conditional → HITL → Response
- State persistence to `logs/conversation_log.jsonl` (one JSON object per line)
- Execution logging to `logs/execution_log.jsonl`
- Retry loop and HITL (human-in-the-loop) integration
- Simple CLI interface

Design and behavior follow the provided task document and training PDF. :contentReference[oaicite:2]{index=2}

## Setup (local / mock LLM)
1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
