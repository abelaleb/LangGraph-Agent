# visualize_graph.py
"""
Generate a visual representation of the LangGraph workflow.
This helps demonstrate the graph structure as required by the training document.
"""

from graph_definition import SUPERMARKET_SUPPORT_GRAPH

def visualize_graph():
    """Display the graph structure in Mermaid format."""
    try:
        # Get the Mermaid diagram
        mermaid_diagram = SUPERMARKET_SUPPORT_GRAPH.get_graph().draw_mermaid()
        
        print("="*80)
        print("📊 SUPERMARKET SUPPORT BOT - WORKFLOW VISUALIZATION")
        print("="*80)
        print("\nMermaid Diagram (paste this into https://mermaid.live):\n")
        print(mermaid_diagram)
        print("\n" + "="*80)
        
        # Save to file
        with open("workflow_diagram.mmd", "w") as f:
            f.write(mermaid_diagram)
        print("✅ Diagram saved to 'workflow_diagram.mmd'")
        print("   Visit https://mermaid.live to visualize it")
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"❌ Error generating visualization: {e}")

if __name__ == "__main__":
    visualize_graph()
