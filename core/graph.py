from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from typing import Literal

from .state import AgentState
from .agents import supervisor_node, researcher_node, writer_node, researcher_tools

def route_from_supervisor(state: AgentState) -> str:
    """Read the 'next_agent' from state to route."""
    if state["next_agent"] == "FINISH":
        return END
    return state["next_agent"]

def route_from_researcher(state: AgentState) -> Literal["tools", "Supervisor"]:
    """
    If the researcher LLM decided to call a tool, route to tools.
    Otherwise, route back to supervisor.
    """
    messages = state["messages"]
    last_message = messages[-1]
    
    # If the last message contains tool_calls, route to ToolNode
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    
    return "Supervisor"

def build_graph():
    # Instantiate the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("Supervisor", supervisor_node)
    workflow.add_node("Researcher", researcher_node)
    workflow.add_node("Writer", writer_node)
    
    # Pre-built ToolNode executes tool calls automatically
    tool_node = ToolNode(researcher_tools)
    workflow.add_node("tools", tool_node)
    
    # Add edges
    workflow.set_entry_point("Supervisor")
    
    # Supervisor conditionally routes to Researcher, Writer, or ends
    workflow.add_conditional_edges(
        "Supervisor",
        route_from_supervisor,
        {
            "Researcher": "Researcher",
            "Writer": "Writer",
            END: END
        }
    )
    
    # Researcher routes to tools if needed, else back to supervisor
    workflow.add_conditional_edges(
        "Researcher",
        route_from_researcher,
        {
            "tools": "tools",
            "Supervisor": "Supervisor"
        }
    )
    
    # After tools execute, always route back to Researcher to see tool results
    workflow.add_edge("tools", "Researcher")
    
    # Writer produces final output and finishes the workflow
    workflow.add_edge("Writer", END)
    
    # Compile the graph
    app = workflow.compile()
    return app

graph_app = build_graph()
