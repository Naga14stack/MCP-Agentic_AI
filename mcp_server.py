from mcp.server.fastmcp import FastMCP
import psutil
import platform

# Initialize FastMCP Server
mcp = FastMCP("SystemMetricsServer")

@mcp.tool()
def get_system_metrics() -> str:
    """Fetch current system metrics like CPU usage, Memory, and Platform info."""
    cpu = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()
    sys_info = platform.system() + " " + platform.release()
    
    return f"System: {sys_info}\\nCPU Usage: {cpu}%\\nMemory Usage: {memory.percent}%\\nAvailable RAM: {memory.available / (1024**3):.2f} GB"

if __name__ == "__main__":
    # Runs the server over stdio
    mcp.run()
