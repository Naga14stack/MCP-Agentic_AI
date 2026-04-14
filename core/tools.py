import datetime
import random
import asyncio
from langchain_core.tools import tool
from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp.client.session import ClientSession

@tool
def get_current_weather(location: str) -> str:
    "Get the current weather in a given location."
    # Mock real-time data
    temp = random.randint(-10, 40)
    conditions = random.choice(["sunny", "rainy", "cloudy", "snowy"])
    return f"The current weather in {location} is {temp}°C and {conditions}."

@tool
def search_web(query: str) -> str:
    "Search the web for real-time information."
    return f"Web search results for: '{query}' - In 2026, AI agent frameworks have advanced significantly, with LangGraph leading production deployments."

@tool
def fetch_stock_price(ticker: str) -> str:
    "Fetch the real-time stock price for a given ticker."
    # Mock real-time data
    price = round(random.uniform(50.0, 500.0), 2)
    return f"The current stock price of {ticker} is ${price}."

@tool
def get_current_time(timezone_offset: int = 0) -> str:
    "Get the current real-time UTC timestamp. You can pass an optional timezone_offset in hours."
    current_time = datetime.datetime.utcnow() + datetime.timedelta(hours=timezone_offset)
    return f"The current time is {current_time.strftime('%Y-%m-%d %H:%M:%S')}."

@tool
def fetch_system_metrics_mcp() -> str:
    """Tool that communicates with the isolated MCP Server to get system metrics."""
    import sys
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"]
    )
    
    async def fetch():
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool("get_system_metrics", arguments={})
                return result.content[0].text
                
    return asyncio.run(fetch())
