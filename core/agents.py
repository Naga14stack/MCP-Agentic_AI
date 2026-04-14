import os
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from .state import AgentState
from .tools import get_current_weather, search_web, fetch_stock_price

# You must set GOOGLE_API_KEY in your environment variables or .env file
llm = ChatGoogleGenerativeAI(model="models/gemini-3.1-pro-preview", temperature=0.2)

# Bind tools to researcher LLM
researcher_tools = [get_current_weather, search_web, fetch_stock_price]
llm_with_tools = llm.bind_tools(researcher_tools)

def supervisor_node(state: AgentState):
    """
    Supervisor determines if we need more research or if we can pass to the writer.
    It can route to 'Researcher', 'Writer', or 'FINISH'.
    """
    messages = state["messages"]
    system_prompt = (
        "You are a supervisor managing a conversation between a user and assistant workers. "
        "Given the conversation so far, determine the next worker to act. "
        "Your workers are: Researcher (fetches real-time info using tools), Writer (synthesizes "
        "information and writes final response). "
        "If real-world data/search/weather/stock is needed, response with 'Researcher'. "
        "If all necessary data is gathered, respond with 'Writer'. "
        "If the query is already fully answered, respond with 'FINISH'. "
        "Respond ONLY with one of these three exact words: 'Researcher', 'Writer', 'FINISH'."
    )
    
    prompt_messages = [SystemMessage(content=system_prompt)] + messages
    response = llm.invoke(prompt_messages)
    
    # Extract string content handles list or string
    content = response.content
    if isinstance(content, list):
        if len(content) > 0 and isinstance(content[0], dict) and "text" in content[0]:
            content = content[0]["text"]
        else:
            content = " ".join(str(c) for c in content)
    elif not isinstance(content, str):
        content = str(content)
        
    # Simple parsing of routing
    decision = content.strip()
    valid_decisions = ["Researcher", "Writer", "FINISH"]
    
    if decision not in valid_decisions:
        # Fallback logic
        next_agent = "Researcher" if "?" in messages[-1].content else "Writer"
    else:
        next_agent = decision
        
    return {"next_agent": next_agent}

def researcher_node(state: AgentState):
    """
    Researcher node that utilizes tools to fetch data.
    """
    messages = state["messages"]
    system_prompt = "You are a specialized Researcher agent. ALWAYS use your tools to fetch needed information. If you don't need tools, just answer from your knowledge."
    
    prompt_messages = [SystemMessage(content=system_prompt)] + messages
    response = llm_with_tools.invoke(prompt_messages)
    
    # We append the response to messages
    return {"messages": [response]}

def writer_node(state: AgentState):
    """
    Writer node synthesizes previous messages and writes the final answer.
    """
    messages = state["messages"]
    system_prompt = (
        "You are the Writer agent. Your goal is to provide a comprehensive, polished summary "
        "and final answer based on the conversation and research provided so far."
    )
    
    prompt_messages = [SystemMessage(content=system_prompt)] + messages
    response = llm.invoke(prompt_messages)
    
    return {"messages": [response]}
