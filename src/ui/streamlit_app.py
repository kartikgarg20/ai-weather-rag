"""Streamlit UI for Weather AI pipeline."""

import sys
import os
from pathlib import Path

# ---------------------------------------------------------
# Correctly add the project root to PYTHONPATH
# This resolves: ModuleNotFoundError: No module named 'src'
# ---------------------------------------------------------
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
# ---------------------------------------------------------

import streamlit as st

from src.app.graph import PipelineExecutor
from src.app.state import QueryType
from src.app.tools.langsmith_client import get_langsmith_client
from src.cfg.setting import get_settings
import logging


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize LangSmith client manager
langsmith_manager = get_langsmith_client()

# Page configuration
st.set_page_config(
    page_title="Weather AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
# Custom CSS
st.markdown("""
<style>
.main {
    padding-top: 0rem;
}
.stChatMessage {
    background-color: #f0f2f6;
    border-radius: 10px;
    padding: 1rem;
    margin-bottom: 1rem;
}

/* Make all text black inside chat, including bullets/lists */
.stChatMessage, 
.stChatMessage p, 
.stChatMessage span,
.stChatMessage li {
    color: black !important;
}

/* Optional: assistant message background */
.stChatMessage[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarIcon"]) {
    background-color: #e8edf3 !important;
}

/* Optional: user message background */
.stChatMessage[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
    background-color: #dfe6ee !important;
}
            

.query-type-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: bold;
    margin-right: 0.5rem;
}
.weather {
    background-color: #4CAF50;
    color: white;
}
.knowledge {
    background-color: #2196F3;
    color: white;
}
.general {
    background-color: #FF9800;
    color: white;
}
</style>
""", unsafe_allow_html=True)





def initialize_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "executor" not in st.session_state:
        st.session_state.executor = PipelineExecutor()
    if "processing" not in st.session_state:
        st.session_state.processing = False


def get_query_type_badge(query_type: QueryType) -> str:
    """Get HTML badge for query type."""
    if query_type == QueryType.WEATHER:
        color = "weather"
        icon = "☀️"
    elif query_type == QueryType.KNOWLEDGE:
        color = "knowledge"
        icon = "📚"
    else:
        color = "general"
        icon = "💬"
    
    return f'<span class="query-type-badge {color}">{icon} {query_type.value.upper()}</span>'


def display_response(state):
    """Display the pipeline response."""
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if state.llm_response:
            st.markdown("### Response")
            st.write(state.llm_response)
    
    with col2:
        st.markdown("### Query Type")
        if state.query_type:
            st.markdown(get_query_type_badge(state.query_type), unsafe_allow_html=True)


def display_metadata(state):
    """Display processing metadata."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Processing Time", f"{state.processing_time:.2f}s", delta=None)
    
    with col2:
        doc_count = len(state.retrieved_documents)
        st.metric("Documents Retrieved", doc_count, delta=None)
    
    with col3:
        if state.weather_location:
            st.metric("Weather Location", state.weather_location, delta=None)
    
    with col4:
        if state.weather_data:
            temp = state.weather_data.get("temperature", "N/A")
            st.metric("Temperature", f"{temp}°C", delta=None)


def display_retrieved_documents(state):
    """Display retrieved documents from RAG."""
    if state.retrieved_documents:
        st.markdown("### Retrieved Documents")
        
        for i, doc in enumerate(state.retrieved_documents, 1):
            with st.expander(f"Document {i} (Relevance: {doc.get('score', 0):.2f})"):
                st.write(f"**Source:** {doc.get('source', 'Unknown')}")
                st.write(f"**Page:** {doc.get('page', 'N/A')}")
                st.markdown("**Content:**")
                st.write(doc.get('content', 'No content'))


def display_weather_data(state):
    """Display weather data."""
    if state.weather_data:
        st.markdown("### Weather Information")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Temperature",
                f"{state.weather_data.get('temperature', 'N/A')}°C",
                delta=None
            )
        
        with col2:
            st.metric(
                "Feels Like",
                f"{state.weather_data.get('feels_like', 'N/A')}°C",
                delta=None
            )
        
        with col3:
            st.metric(
                "Humidity",
                f"{state.weather_data.get('humidity', 'N/A')}%",
                delta=None
            )
        
        with col4:
            st.metric(
                "Wind Speed",
                f"{state.weather_data.get('wind_speed', 'N/A')} m/s",
                delta=None
            )
        
        st.write(f"**Condition:** {state.weather_data.get('description', 'Unknown')}")


def display_error(error: str):
    """Display error message."""
    st.error(f"An error occurred: {error}")


def main():
    """Main Streamlit app."""
    initialize_session_state()
    
    # Header
    st.markdown("# 🤖 Weather AI Assistant")
    st.markdown("An intelligent pipeline that answers weather and knowledge-based questions using LangGraph, LangChain, and RAG.")
    
    # Sidebar
    with st.sidebar:
        st.markdown("## Settings")
        
        st.markdown("### About")
        st.write("""
        This application demonstrates:
        - **LangGraph**: Agentic workflow with intelligent routing
        - **LangChain**: LLM integration with Ollama
        - **RAG**: Retrieval-Augmented Generation from PDF documents
        - **Vector Database**: Qdrant for semantic search
        - **LangSmith**: Response evaluation and monitoring
        """)
        
        st.markdown("### Configuration")
        settings = get_settings()
        
        st.write(f"**LLM Model:** {settings.LLM_MODEL}")
        st.write(f"**LLM Base URL:** {settings.LLM_BASE_URL}")
        st.write(f"**Vector DB:** {settings.QDRANT_HOST}:{settings.QDRANT_PORT}")
        
        # LangSmith Status
        st.markdown("### LangSmith Status")
        if langsmith_manager.is_enabled():
            st.success("✅ LangSmith Enabled")
            st.caption(f"Project: {settings.LANGSMITH_PROJECT}")
            st.caption("Traces will be captured and sent to LangSmith")
        else:
            st.warning("⚠️ LangSmith Disabled")
            error_msg = langsmith_manager.get_error_message()
            if error_msg:
                st.caption(f"Reason: {error_msg}")
            st.caption("Ensure LANGSMITH_API_KEY is set in .env")
        
        if st.button("🔄 Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    # Main content
    col1, col2 = st.columns([3, 1], gap="large")
    
    with col1:
        st.markdown("## Ask a Question")
        
        # Chat display
        st.markdown("### Chat History")
        
        for i, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.write(msg["content"])
            elif msg["role"] == "assistant":
                with st.chat_message("assistant"):
                    st.write(msg["response"])
                    if msg.get("query_type"):
                        st.markdown(get_query_type_badge(msg["query_type"]), unsafe_allow_html=True)
        
        # Input
        query = st.chat_input("Type your question here...")
        
        if query:
            # Add to session state
            st.session_state.messages.append({
                "role": "user",
                "content": query,
            })
            
            # Show loading spinner
            with st.spinner("Processing your query..."):
                try:
                    # Execute pipeline
                    state = st.session_state.executor.execute(query)
                    
                    # Store message
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": query,
                        "response": state.llm_response or "No response generated",
                        "query_type": state.query_type,
                        "processing_time": state.processing_time,
                        "state": state,
                    })
                    
                    st.rerun()
                
                except Exception as e:
                    logger.error(f"Error processing query: {e}")
                    st.error(f"An error occurred: {str(e)}")
    
    with col2:
        st.markdown("## Details")
        
        # Show latest message details if available
        if st.session_state.messages:
            last_message = st.session_state.messages[-1]
            
            if last_message["role"] == "assistant" and "state" in last_message:
                state = last_message["state"]
                
                st.markdown("### Processing")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Time", f"{state.processing_time:.2f}s")
                with col_b:
                    st.metric("Type", state.query_type.value if state.query_type else "Unknown")
                
                if state.retrieved_documents:
                    st.markdown(f"### Retrieved Docs: {len(state.retrieved_documents)}")
                    for doc in state.retrieved_documents[:3]:
                        st.caption(f"Score: {doc.get('score', 0):.2f}")
                
                if state.weather_data:
                    st.markdown("### Weather")
                    st.write(f"📍 {state.weather_location}")
                    st.write(f"🌡️ {state.weather_data.get('temperature')}°C")
                
                if state.error:
                    st.warning(f"⚠️ {state.error}")
    
    # Expander for full details
    with st.expander("📊 Detailed Analysis"):
        if st.session_state.messages:
            last_message = st.session_state.messages[-1]
            
            if last_message["role"] == "assistant" and "state" in last_message:
                state = last_message["state"]
                
                # Query Type
                st.subheader("Query Classification")
                st.write(f"**Type:** {state.query_type}")
                
                # Weather Data
                if state.weather_data:
                    st.subheader("Weather Data")
                    display_weather_data(state)
                
                # Retrieved Documents
                if state.retrieved_documents:
                    st.subheader("Retrieved Documents")
                    display_retrieved_documents(state)
                
                # Intermediate Steps
                if state.intermediate_steps:
                    st.subheader("Processing Steps")
                    st.json(state.intermediate_steps)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: gray; font-size: 0.9em;">
    Weather AI Assistant • Powered by LangGraph, LangChain, and Ollama
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
