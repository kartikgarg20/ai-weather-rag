"""State management for LangGraph pipeline."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from enum import Enum
from datetime import datetime


# ------------------------------------------------------
# Enums
# ------------------------------------------------------

class QueryType(str, Enum):
    WEATHER = "weather"
    KNOWLEDGE = "knowledge"
    GENERAL = "general"


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


# ------------------------------------------------------
# Message Object
# ------------------------------------------------------

@dataclass
class Message:
    """Represents a message inside the conversation."""
    role: MessageRole
    content: str
    timestamp: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role.value,
            "content": self.content,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


# ------------------------------------------------------
# Pipeline State (Main)
# ------------------------------------------------------

@dataclass
class PipelineState:
    """
    LangGraph-compatible pipeline state.
    Must support merging – LangGraph will merge dict-like states.
    """

    # User query
    query: str = ""

    # Query classification
    query_type: Optional[QueryType] = None

    # Conversation history
    messages: List[Message] = field(default_factory=list)

    # Weather data
    weather_data: Optional[Dict[str, Any]] = None
    weather_location: Optional[str] = None

    # RAG data
    retrieved_documents: List[Dict[str, Any]] = field(default_factory=list)

    # LLM processing
    llm_response: Optional[str] = None
    intermediate_steps: Dict[str, Any] = field(default_factory=dict)

    # Metadata
    error: Optional[str] = None
    processing_time: float = 0.0
    tokens_used: int = 0

    # --------------------------------------------------
    # State modification helpers
    # --------------------------------------------------

    def add_message(self, role: MessageRole, content: str, metadata: Optional[Dict] = None) -> None:
        msg = Message(
            role=role,
            content=content,
            timestamp=datetime.now().isoformat(),
            metadata=metadata or {},
        )
        self.messages.append(msg)

    def get_message_history(self) -> str:
        return "\n".join([f"{m.role.value}: {m.content}" for m in self.messages])

    def set_error(self, error: str) -> None:
        self.error = error
        self.add_message(MessageRole.SYSTEM, f"Error occurred: {error}")

    def clear_rag_data(self):
        self.retrieved_documents = []

    def clear_weather_data(self):
        self.weather_data = None
        self.weather_location = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["query_type"] = self.query_type.value if self.query_type else None
        d["messages"] = [m.to_dict() for m in self.messages]
        return d

    # --------------------------------------------------
    # Merge Logic for LangGraph
    # --------------------------------------------------

    def __merge__(self, other: Any) -> "PipelineState":
        """
        IMPORTANT:
        LangGraph merges states internally using dictionaries.
        This ensures we merge dict → PipelineState and state → state safely.
        """

        if not isinstance(other, dict):
            return self

        for key, value in other.items():

            # List merging logic
            if isinstance(getattr(self, key, None), list):
                setattr(self, key, getattr(self, key) + value)

            # Dict merging logic
            elif isinstance(getattr(self, key, None), dict):
                merged = getattr(self, key).copy()
                merged.update(value)
                setattr(self, key, merged)

            else:
                # Primitive value overwrite
                setattr(self, key, value)

        return self


# ------------------------------------------------------
# Initial State Factory
# ------------------------------------------------------

def create_initial_state(query: str) -> PipelineState:
    """Create a fresh state for every new pipeline invocation."""
    state = PipelineState(query=query)
    state.add_message(MessageRole.USER, query)
    return state
