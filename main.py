import os
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# Load env variables (e.g., GOOGLE_API_KEY)
load_dotenv()

from core.react_graph import react_graph_app
from core.rag_tools import ingest_new_document
import PyPDF2
import io

app = FastAPI(
    title="Multi-Agent Production Example",
    description="A FastAPI backend exposing a LangGraph multi-agent system with real-time tool calling.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    thread_id: str = "default_thread"

class QueryResponse(BaseModel):
    response: str
    intermediate_steps: List[str]

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        content = await file.read()
        text = ""
        if file.filename.endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\\n\\n"
        else:
            text = content.decode("utf-8")
            
        ingest_new_document(text)
        return {"filename": file.filename, "status": "Successfully ingested into Hybrid RAG."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=QueryResponse)
def chat_endpoint(request: QueryRequest):
    if not request.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
        
    initial_state = {
        "messages": [HumanMessage(content=request.query)],
        "next_agent": ""
    }
    
    # We can pass thread_id in config if we implement persistence.
    config = {"configurable": {"thread_id": request.thread_id}}
    
    intermediate_steps = []
    final_message = ""
    
    try:
        # Stream events from the ReAct graph
        for event in react_graph_app.stream(initial_state, config=config):
            for node_name, state in event.items():
                intermediate_steps.append(f"Executed node: {node_name}")
                if "messages" in state and len(state["messages"]) > 0:
                    last_msg = state["messages"][-1]
                    # In LangGraph ReAct agent, the 'agent' node is equivalent to the Writer (final actor)
                    if node_name == "agent":
                        cont = last_msg.content
                        if isinstance(cont, list):
                            if len(cont) > 0 and isinstance(cont[0], dict) and "text" in cont[0]:
                                final_message = cont[0]["text"]
                            else:
                                final_message = " ".join(str(c) for c in cont)
                        else:
                            final_message = str(cont)
        if not final_message:
            # Fallback if somehow final_message fails
            final_message = "ReAct Workflow finished without final response."
            
        return QueryResponse(
            response=final_message,
            intermediate_steps=intermediate_steps
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # uvicorn main:app --host 0.0.0.0 --port 8080
    uvicorn.run("main:app", host="localhost", port=8080, reload=True)
