import streamlit as st
import requests
import json

# Streamlit config
st.set_page_config(page_title="ReAct Agentic UI", page_icon="🤖", layout="wide")
st.title("🤖 Enterprise ReAct Agent")

st.markdown("""
This frontend connects directly to your FastAPI backend (`localhost:8080`).
The backend is driven by a LangGraph **ReAct** agent that explicitly reasons through problems and uses tools.
""")

# Sidebar File Uploader
with st.sidebar:
    st.header("📂 RAG File Upload")
    st.markdown("Upload a PDF or TXT to instantly inject it into the Vector Databases.")
    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "txt"])
    if st.button("Upload to Agent Brain") and uploaded_file:
        with st.spinner("Processing & Indexing..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/octet-stream")}
                res = requests.post("http://localhost:8080/upload", files=files)
                if res.status_code == 200:
                    st.success(f"Successfully processed {uploaded_file.name}!")
                else:
                    st.error(f"Error: {res.text}")
            except Exception as e:
                st.error(f"Upload failed: {e}")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question (e.g. What is the stock price of AAPL?)"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("*(Thinking...)*")
        
        try:
            # Call the FastAPI backend
            payload = {"query": prompt, "thread_id": "streamlit_user"}
            response = requests.post("http://localhost:8080/chat", json=payload)
            
            if response.status_code == 200:
                data = response.json()
                final_answer = data.get("response", "No response.")
                intermediate_steps = data.get("intermediate_steps", [])
                
                # Format a nice output showing the steps taken
                steps_display = "\\n\\n**ReAct Reasoning Steps:**\\n"
                for i, step in enumerate(intermediate_steps):
                    steps_display += f"{i+1}. `{step}`\\n"
                
                full_response = f"{final_answer}{steps_display}"
                message_placeholder.markdown(full_response)
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                error_msg = f"**Error {response.status_code}:** {response.text}"
                message_placeholder.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                
        except Exception as e:
            error_msg = f"**Backend connection failed:** {str(e)} (Is `python main.py` running on port 8080?)"
            message_placeholder.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
