"""LangGraph nodes for the pipeline."""
import re
import logging
from typing import Optional, Any
from datetime import datetime
from langchain_ollama import ChatOllama, OllamaEmbeddings
from src.app.state import PipelineState, QueryType, MessageRole
from src.app.prompts import (
    ROUTER_PROMPT,
    get_weather_response_prompt,
    get_rag_response_prompt,
    get_system_prompt,
    format_rag_context,
    format_weather_data,
)
from src.app.tools.weather import WeatherClient
from src.app.tools.qdrant_store import QdrantVectorStore
from src.cfg.setting import get_settings

logger = logging.getLogger(__name__)


# ---------------------------
# Helpers for safe LLM output
# ---------------------------
def _extract_text(response: Any) -> str | None:
    """
    Safely extract textual content from various LLM return types:
      - plain str
      - objects with .content
      - objects with .text
      - None -> returns None
    Fallbacks to str(response) if needed.
    """
    if response is None:
        return None
    if isinstance(response, str):
        return response
    if hasattr(response, "content"):
        try:
            return getattr(response, "content")
        except Exception:
            pass
    if hasattr(response, "text"):
        try:
            return getattr(response, "text")
        except Exception:
            pass
    try:
        return str(response)
    except Exception:
        return None


def safe_invoke(llm, *args, **kwargs) -> str:
    """
    Call the LLM (prefer .invoke if present, else callable),
    extract text safely and return a stripped string (empty if None).
    """
    raw = None
    try:
        if hasattr(llm, "invoke"):
            raw = llm.invoke(*args, **kwargs)
        else:
            raw = llm(*args, **kwargs)
    except Exception as exc:
        # Log debug-level invocation exceptions and continue with empty response
        logger.debug("LLM invocation raised: %s", repr(exc))
        raw = None

    txt = _extract_text(raw) or ""
    return txt.strip()


class NodeExecutor:
    """Executor for LangGraph nodes."""

    def __init__(self):
        """Initialize node executor."""
        self.settings = get_settings()

        # Initialize LLM
        self.llm = ChatOllama(
            model=self.settings.LLM_MODEL,
            base_url=self.settings.LLM_BASE_URL,
            temperature=self.settings.LLM_TEMPERATURE,
        )

        # Initialize embeddings
        self.embeddings = OllamaEmbeddings(
            model=self.settings.EMBEDDING_MODEL,
            base_url=self.settings.EMBEDDING_BASE_URL,
        )

        # Initialize tools
        self.weather_client = WeatherClient()
        self.vector_store = QdrantVectorStore()

    def router_node(self, state: PipelineState) -> PipelineState:
        """Route query to appropriate handler."""
        logger.info("Executing router node")

        try:
            # Use LLM to classify query
            router_prompt = ROUTER_PROMPT.format(query=state.query)
            classification = safe_invoke(self.llm, router_prompt)

            if not classification:
                raise RuntimeError("Router returned empty classification")

            classification = classification.upper()

            # Parse classification
            if "WEATHER" in classification:
                state.query_type = QueryType.WEATHER
            elif "KNOWLEDGE" in classification or "DOC" in classification:
                state.query_type = QueryType.KNOWLEDGE
            else:
                state.query_type = QueryType.GENERAL

            logger.info(f"Classified query as: {state.query_type}")
            state.intermediate_steps["router"] = str(state.query_type)

        except Exception as e:
            logger.error(f"Error in router node: {e}")
            state.set_error(f"Router error: {str(e)}")

        return state

    def weather_node(self, state: PipelineState) -> PipelineState:
        """Fetch weather data."""
        logger.info("Executing weather node")

        try:
            # Extract location from query
            location = self._extract_location(state.query)
            if not location:
                location = "London"  # Default location

            state.weather_location = location

            # Fetch weather
            weather_data = self.weather_client.get_current_weather(location)
            if weather_data:
                state.weather_data = weather_data
                logger.info(f"Fetched weather for {location}")
                state.intermediate_steps["weather_fetched"] = True
            else:
                logger.warning(f"Failed to fetch weather for {location}")
                state.intermediate_steps["weather_fetched"] = False

        except Exception as e:
            logger.error(f"Error in weather node: {e}")
            state.set_error(f"Weather fetch error: {str(e)}")

        return state

    def rag_node(self, state: PipelineState) -> PipelineState:
        """Retrieve documents from knowledge base."""
        logger.info("Executing RAG node")

        try:
            # Generate query embedding
            query_embedding = self.embeddings.embed_query(state.query)

            # Search vector store
            documents = self.vector_store.search(query_embedding, limit=5)

            if documents:
                state.retrieved_documents = documents
                logger.info(f"Retrieved {len(documents)} documents")
                state.intermediate_steps["documents_retrieved"] = len(documents)
            else:
                logger.warning("No documents retrieved")
                state.intermediate_steps["documents_retrieved"] = 0

        except Exception as e:
            logger.error(f"Error in RAG node: {e}")
            state.set_error(f"RAG retrieval error: {str(e)}")

        return state

    def llm_processing_node(self, state: PipelineState) -> PipelineState:
        """Process with LLM based on query type."""
        logger.info(f"Executing LLM processing node for {state.query_type}")

        try:
            system_prompt = get_system_prompt()

            if state.query_type == QueryType.WEATHER:
                if state.weather_data:
                    weather_info = format_weather_data(state.weather_data)
                    user_prompt = get_weather_response_prompt(state.query, weather_info)
                else:
                    user_prompt = f"Unable to fetch weather data. Please try again. User query: {state.query}"

            elif state.query_type == QueryType.KNOWLEDGE:
                if state.retrieved_documents:
                    context = format_rag_context(state.retrieved_documents)
                    user_prompt = get_rag_response_prompt(state.query, context)
                else:
                    user_prompt = f"No relevant documents found in knowledge base. User query: {state.query}"

            else:  # GENERAL
                user_prompt = state.query

            # Get LLM response (safe to different return types)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            llm_text = safe_invoke(self.llm, messages)
            state.llm_response = llm_text

            logger.info("LLM processing completed")
            state.add_message(MessageRole.ASSISTANT, state.llm_response)

        except Exception as e:
            logger.error(f"Error in LLM processing node: {e}")
            state.set_error(f"LLM processing error: {str(e)}")

        return state

    def _extract_location(self, query: str) -> Optional[str]:
        """Extract location from query more reliably."""
        q = query.lower()

        # Common patterns
        def clean_city_name(city: str) -> str:
            skip_words = {"of", "the", "a", "an"}
            words = [w for w in city.split() if w not in skip_words]
            return " ".join(words).title()

        # 1. "<city> weather"
        match = re.search(r"([a-zA-Z\s]+)\s+weather", q)
        if match:
            city = match.group(1).strip()
            return clean_city_name(city)

        # 2. "weather in <city>"
        match = re.search(r"weather\s+in\s+([a-zA-Z\s]+)", q)
        if match:
            city = match.group(1).strip()
            return clean_city_name(city)

        # 3. "weather <city>"
        match = re.search(r"weather\s+([a-zA-Z\s]+)", q)
        if match:
            city = match.group(1).strip()
            return clean_city_name(city)

        # 4. Handle prepositions like "in", "at", "for", "around"
        words = q.split()
        prepositions = {"in", "at", "for", "around"}
        skip_words = {"of", "the", "a", "an", "weather", "forecast", "temperature", "today", "tomorrow"}

        for i, word in enumerate(words):
            if word.strip("?,!.;:") in prepositions and i + 1 < len(words):
                location_words = [w for w in words[i+1:] if w not in skip_words]
                if location_words:
                    return " ".join(location_words).title()

        return None


def execute_router(state: PipelineState) -> PipelineState:
    """Execute router node."""
    executor = NodeExecutor()
    return executor.router_node(state)


def execute_weather(state: PipelineState) -> PipelineState:
    """Execute weather node."""
    executor = NodeExecutor()
    return executor.weather_node(state)


def execute_rag(state: PipelineState) -> PipelineState:
    """Execute RAG node."""
    executor = NodeExecutor()
    return executor.rag_node(state)


def execute_llm_processing(state: PipelineState) -> PipelineState:
    """Execute LLM processing node."""
    executor = NodeExecutor()
    return executor.llm_processing_node(state)


def route_query(state: PipelineState) -> str:
    """Conditional routing based on query type."""
    if state.query_type == QueryType.WEATHER:
        return "weather"
    elif state.query_type == QueryType.KNOWLEDGE:
        return "rag"
    else:
        return "llm_processing"
