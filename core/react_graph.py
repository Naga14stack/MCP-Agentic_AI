from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from .tools import get_current_weather, search_web, fetch_stock_price, get_current_time, fetch_system_metrics_mcp
from .rag_tools import internal_hybrid_search
import os

# Ensure API Key is available
llm = ChatGoogleGenerativeAI(model="models/gemini-3.1-pro-preview", temperature=0.2)

# Define tools
tools = [get_current_weather, search_web, fetch_stock_price, get_current_time, fetch_system_metrics_mcp, internal_hybrid_search]

# The ReAct framework is natively implemented by LangGraph's create_react_agent.
# It handles the cyclic "Thought -> Action -> Observation -> Thought" loop 
# underneath until a final `finish` tool/concept is reached.
react_graph_app = create_react_agent(llm, tools)
