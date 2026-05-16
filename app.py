import streamlit as st
import os
from src.agent import ComplianceAgentRouter

# Page layout configuration
st.set_page_config(page_title="Enterprise LLM Auditor", page_icon="🛡️", layout="wide")

# Initialize the backend Agent Router once and cache it in memory
@st.cache_resource
def load_agent_system():
    agent_core = ComplianceAgentRouter()
    return agent_core.build_workflow_graph()

try:
    graph_engine = load_agent_system()
except Exception as e:
    st.error(f"Failed to initialize Agentic System: {e}")
    st.stop()

# UI Header Layout
st.title("🛡️ Enterprise Financial LLM Auditor Platform")
st.subheader("Local Agentic Compliance & Audit Analysis Engine")
st.markdown("---")

# Sidebar Configuration for File Management
with st.sidebar:
    st.header("📋 Data Management")
    doc_dir = os.path.join("data", "documents")
    
    if os.path.exists(doc_dir):
        files = [f for f in os.listdir(doc_dir) if f.endswith('.pdf')]
        if files:
            st.success(f"Active Document Loaded: **{files[0]}**")
        else:
            st.warning("⚠️ No target PDFs found in data/documents/")
    else:
        st.error("Data directory structure missing.")

    st.markdown("---")
    st.markdown("**System Profile:**")
    st.info("LLM Backend: `Mistral (Ollama)`\n\nEmbedding Engine: `BGE-Small-En`\n\nOrchestration: `LangGraph State Machine`")

# Initialize Conversational UI Session Memory State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat logs on screen refresh
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Accept Live User Query Inputs
if user_query := st.chat_input("Ask an audit or compliance question..."):
    
    # 1. Display User Message
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # 2. Run Agentic Graph Pipeline Execution
    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        status_placeholder.info("🤖 Agent analyzing query intent and executing state graph nodes...")
        
        try:
            # Prepare initial state dictionary for LangGraph pass
            initial_state = {"question": user_query, "route": "", "context": "", "response": ""}
            output_state = graph_engine.invoke(initial_state)
            
            # Extract final response from state packet
            agent_response = output_state["response"]
            
            # Wipe out temporary loading indicator and display final response text
            status_placeholder.empty()
            st.markdown(agent_response)
            
            # Save assistant response into session memory history
            st.session_state.messages.append({"role": "assistant", "content": agent_response})
            
        except Exception as e:
            status_placeholder.error(f"An execution error occurred inside the routing nodes: {str(e)}")