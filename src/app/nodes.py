"""LangGraph nodes for the pipeline."""
import re
import logging
import json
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
from src.app.tools.langsmith_client import get_langsmith_client
from src.cfg.setting import get_settings

logger = logging.getLogger(__name__)
langsmith_manager = get_langsmith_client()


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
        """Route query to appropriate handler with detailed tracing."""
        logger.info("Executing router node")

        try:
            # 📊 STEP 1: Router LLM Call - Log the prompt and decision
            router_prompt = ROUTER_PROMPT.format(query=state.query)
            
            logger.debug(f"Router Prompt:\n{router_prompt}")
            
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
            
            # 📊 Store detailed router tracing info
            state.intermediate_steps["router"] = {
                "query": state.query,
                "prompt": router_prompt[:200] + "..." if len(router_prompt) > 200 else router_prompt,
                "llm_response": classification[:100] + "..." if len(classification) > 100 else classification,
                "decision": state.query_type.value,
            }
            
            # Log to LangSmith if enabled
            if langsmith_manager.is_enabled():
                logger.debug(f"Router decision traced: {state.query_type.value}")

        except Exception as e:
            logger.error(f"Error in router node: {e}")
            state.set_error(f"Router error: {str(e)}")

        return state

    def weather_node(self, state: PipelineState) -> PipelineState:
        """Fetch weather data with detailed tracing."""
        logger.info("Executing weather node")

        try:
            # 📊 STEP 2: Tool Call - Weather API Request
            location = self._extract_location(state.query)
            if not location:
                location = "London"  # Default location

            state.weather_location = location
            logger.debug(f"Extracted location: {location}")

            # 📊 API Call & Response
            weather_data = self.weather_client.get_current_weather(location)
            
            if weather_data:
                state.weather_data = weather_data
                logger.info(f"Fetched weather for {location}")
                
                # 📊 Store detailed weather tracing
                state.intermediate_steps["weather"] = {
                    "api": "OpenWeatherMap",
                    "location": location,
                    "request": f"GET /current_weather?location={location}",
                    "response": {
                        "temperature": weather_data.get("temperature"),
                        "feels_like": weather_data.get("feels_like"),
                        "humidity": weather_data.get("humidity"),
                        "wind_speed": weather_data.get("wind_speed"),
                        "description": weather_data.get("description"),
                    },
                    "status": "success",
                }
                logger.debug(f"Weather API response: {weather_data}")
            else:
                logger.warning(f"Failed to fetch weather for {location}")
                state.intermediate_steps["weather"] = {
                    "api": "OpenWeatherMap",
                    "location": location,
                    "status": "failed",
                    "error": "No data returned from API",
                }

        except Exception as e:
            logger.error(f"Error in weather node: {e}")
            state.set_error(f"Weather fetch error: {str(e)}")
            state.intermediate_steps["weather"] = {
                "status": "error",
                "error": str(e),
            }

        return state

    def rag_node(self, state: PipelineState) -> PipelineState:
        """Retrieve documents from knowledge base with detailed tracing."""
        logger.info("Executing RAG node")

        try:
            # 📊 STEP 3: RAG Retrieval - Document Search
            logger.debug(f"Searching for documents matching: {state.query}")
            
            # Generate query embedding
            query_embedding = self.embeddings.embed_query(state.query)
            logger.debug(f"Query embedding generated (dimension: {len(query_embedding)})")

            # 📊 Vector Search & Retrieval Results
            documents = self.vector_store.search(query_embedding, limit=5)

            if documents:
                logger.info(f"Retrieved {len(documents)} documents")
                
                # 📊 Store detailed RAG tracing with scores and source info
                retrieved_docs_trace = []
                for i, doc in enumerate(documents, 1):
                    doc_trace = {
                        "rank": i,
                        "source": doc.get("source", "Unknown"),
                        "page": doc.get("page", "N/A"),
                        "relevance_score": doc.get("score", 0.0),
                        "snippet": doc.get("content", "")[:150] + "..." if len(doc.get("content", "")) > 150 else doc.get("content", ""),
                    }
                    retrieved_docs_trace.append(doc_trace)
                    logger.debug(f"Doc {i}: {doc_trace['source']} (p. {doc_trace['page']}) - Score: {doc_trace['relevance_score']:.2f}")
                
                state.intermediate_steps["rag"] = {
                    "query": state.query,
                    "vector_search": {
                        "collection": "weather_knowledge",
                        "limit": 5,
                        "results_found": len(documents),
                    },
                    "documents": retrieved_docs_trace,
                    "status": "success",
                }
                state.retrieved_documents = documents
            else:
                logger.warning("No documents retrieved")
                state.intermediate_steps["rag"] = {
                    "query": state.query,
                    "vector_search": {
                        "collection": "weather_knowledge",
                        "limit": 5,
                        "results_found": 0,
                    },
                    "documents": [],
                    "status": "no_results",
                }

        except Exception as e:
            logger.error(f"Error in RAG node: {e}")
            state.set_error(f"RAG retrieval error: {str(e)}")
            state.intermediate_steps["rag"] = {
                "status": "error",
                "error": str(e),
            }

        return state

    def llm_processing_node(self, state: PipelineState) -> PipelineState:
        """Process with LLM based on query type with detailed tracing."""
        logger.info(f"Executing LLM processing node for {state.query_type}")

        try:
            # 📊 STEP 4: Final Synthesis LLM Call
            system_prompt = get_system_prompt()
            user_prompt = None
            context_used = None

            if state.query_type == QueryType.WEATHER:
                if state.weather_data:
                    weather_info = format_weather_data(state.weather_data)
                    user_prompt = get_weather_response_prompt(state.query, weather_info)
                    context_used = {
                        "type": "weather",
                        "location": state.weather_location,
                        "data": state.weather_data,
                    }
                else:
                    user_prompt = f"Unable to fetch weather data. Please try again. User query: {state.query}"
                    context_used = {"type": "weather", "status": "failed"}

            elif state.query_type == QueryType.KNOWLEDGE:
                if state.retrieved_documents:
                    context = format_rag_context(state.retrieved_documents)
                    user_prompt = get_rag_response_prompt(state.query, context)
                    context_used = {
                        "type": "rag",
                        "documents_used": len(state.retrieved_documents),
                        "doc_sources": [d.get("source", "Unknown") for d in state.retrieved_documents],
                    }
                else:
                    user_prompt = f"No relevant documents found in knowledge base. User query: {state.query}"
                    context_used = {"type": "rag", "status": "no_documents"}

            else:  # GENERAL
                user_prompt = state.query
                context_used = {"type": "general"}

            # 📊 Log LLM prompts for tracing
            logger.debug(f"System Prompt:\n{system_prompt}")
            logger.debug(f"User Prompt:\n{user_prompt}")

            # Get LLM response (safe to different return types)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            llm_text = safe_invoke(self.llm, messages)
            state.llm_response = llm_text

            logger.info("LLM processing completed")
            logger.debug(f"LLM Response:\n{llm_text}")
            
            # 📊 Store detailed LLM synthesis tracing
            state.intermediate_steps["synthesis"] = {
                "llm_model": self.settings.LLM_MODEL,
                "query_type": state.query_type.value,
                "context_used": context_used,
                "prompts": {
                    "system": system_prompt[:100] + "..." if len(system_prompt) > 100 else system_prompt,
                    "user": user_prompt[:200] + "..." if len(user_prompt) > 200 else user_prompt,
                },
                "response": llm_text[:300] + "..." if len(llm_text) > 300 else llm_text,
                "status": "success",
            }
            
            state.add_message(MessageRole.ASSISTANT, state.llm_response)

        except Exception as e:
            logger.error(f"Error in LLM processing node: {e}")
            state.set_error(f"LLM processing error: {str(e)}")
            state.intermediate_steps["synthesis"] = {
                "status": "error",
                "error": str(e),
            }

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
