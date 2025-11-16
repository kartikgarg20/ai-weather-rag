"""LangGraph workflow for the AI pipeline."""
from langgraph.graph import StateGraph, END
from src.app.state import PipelineState
from src.app.nodes import (
    execute_router,
    execute_weather,
    execute_rag,
    execute_llm_processing,
    route_query,
)
from src.app.tools.langsmith_client import get_langsmith_client
import logging
import os

logger = logging.getLogger(__name__)

# Initialize LangSmith client for automatic tracing
langsmith_manager = get_langsmith_client()


def create_graph() -> StateGraph:
    """Create the LangGraph workflow."""

    graph = StateGraph(PipelineState)

    # Nodes
    graph.add_node("router", execute_router)
    graph.add_node("weather", execute_weather)
    graph.add_node("rag", execute_rag)
    graph.add_node("llm_processing", execute_llm_processing)

    # Entry point
    graph.set_entry_point("router")

    # Conditional routing
    graph.add_conditional_edges(
        "router",
        route_query,
        {
            "weather": "weather",
            "rag": "rag",
            "llm_processing": "llm_processing",
        },
    )

    # All routes converge to LLM processing
    graph.add_edge("weather", "llm_processing")
    graph.add_edge("rag", "llm_processing")

    # End graph
    graph.add_edge("llm_processing", END)

    logger.info("Created LangGraph workflow")
    return graph


def get_compiled_graph():
    """Compile and return graph."""
    return create_graph().compile()


class PipelineExecutor:
    """Execute the complete pipeline."""

    def __init__(self):
        self.graph = get_compiled_graph()

    def _ensure_state(self, result):
        """
        Ensure result returned by LangGraph is a PipelineState.
        LangGraph often returns dict — this converts it safely.
        """

        if isinstance(result, PipelineState):
            return result

        if isinstance(result, dict):
            new_state = PipelineState()
            for k, v in result.items():
                if hasattr(new_state, k):
                    setattr(new_state, k, v)
                else:
                    # store unknown keys inside intermediate_steps
                    new_state.intermediate_steps[k] = v
            return new_state

        raise TypeError(f"Unexpected state type from LangGraph: {type(result)}")

    def execute(self, query: str) -> PipelineState:
        """Execute pipeline for one query with automatic LangSmith tracing."""
        from src.app.state import create_initial_state
        import time

        logger.info(f"Starting pipeline execution for query: {query}")

        state = create_initial_state(query)
        start = time.time()

        try:
            # Set LangSmith tracing context if enabled
            if langsmith_manager.is_enabled():
                os.environ["LANGSMITH_TRACING"] = "true"
                logger.info("LangSmith tracing enabled for this run")
            
            result = self.graph.invoke(state)

            # Convert dict → PipelineState always
            final_state = self._ensure_state(result)

            # Safe now
            final_state.processing_time = time.time() - start

            logger.info(
                f"Pipeline execution completed in {final_state.processing_time:.2f}s"
            )

            # Log to LangSmith if enabled
            if langsmith_manager.is_enabled():
                try:
                    run_data = {
                        "query": query,
                        "response": final_state.llm_response or "",
                        "query_type": final_state.query_type.value if final_state.query_type else "unknown",
                        "processing_time": final_state.processing_time,
                        "documents_retrieved": len(final_state.retrieved_documents),
                        "weather_location": final_state.weather_location,
                        "success": True,
                    }
                    langsmith_manager.log_run(run_data)
                    logger.debug("Run logged to LangSmith")
                except Exception as e:
                    logger.warning(f"Failed to log run to LangSmith: {e}")

            return final_state

        except Exception as e:
            logger.error(f"Error executing pipeline: {e}")
            state.set_error(f"Pipeline execution error: {str(e)}")
            state.processing_time = time.time() - start
            
            # Log error to LangSmith if enabled
            if langsmith_manager.is_enabled():
                try:
                    run_data = {
                        "query": query,
                        "error": str(e),
                        "success": False,
                    }
                    langsmith_manager.log_run(run_data)
                except Exception as log_error:
                    logger.warning(f"Failed to log error to LangSmith: {log_error}")
            
            return state

    def execute_stream(self, query: str):
        """Execute pipeline with streaming."""
        from src.app.state import create_initial_state

        logger.info(f"Starting streaming pipeline execution for query: {query}")

        state = create_initial_state(query)

        try:
            for event in self.graph.stream(state):
                yield self._ensure_state(event)

        except Exception as e:
            logger.error(f"Streaming error: {e}")
            state.set_error(f"Streaming error: {str(e)}")
            yield state


def run_pipeline(query: str) -> PipelineState:
    """Run pipeline directly."""
    executor = PipelineExecutor()
    return executor.execute(query)
