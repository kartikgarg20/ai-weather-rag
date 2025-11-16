"""Configuration settings for Weather AI application."""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    
    # LLM Configuration
    LLM_MODEL: str = os.getenv("LLM_MODEL", "llama3.2:3b")  
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))
    
    # Embeddings Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    EMBEDDING_BASE_URL: str = os.getenv("EMBEDDING_BASE_URL", "http://localhost:11434")
    
    # Vector Database Configuration
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
    QDRANT_COLLECTION_NAME: str = os.getenv("QDRANT_COLLECTION_NAME", "weather_knowledge")
    QDRANT_VECTOR_SIZE: int = 768  # nomic-embed-text embedding size
    
    # Weather API Configuration
    OPENWEATHER_API_KEY: str = os.getenv("OPENWEATHER_API_KEY", "cfa9bb66d08b9ca37383bf770e60dfa5")
    WEATHER_CACHE_TTL: int = 300  # 5 minutes
    
    # PDF Configuration
    PDF_FILE: str = os.getenv("PDF_FILE", str(DATA_DIR / "source.pdf"))
    PDF_CHUNK_SIZE: int = 500
    PDF_CHUNK_OVERLAP: int = 50
    
    # LangSmith Configuration
    LANGSMITH_API_KEY: Optional[str] = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "weather-ai")
    LANGSMITH_ENDPOINT: str = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    LANGSMITH_TRACING_ENABLED: bool = bool(os.getenv("LANGSMITH_API_KEY", ""))  # Only enable if API key is set
    
    # Application Settings
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    def validate_langsmith(self) -> tuple[bool, str]:
        """Validate LangSmith configuration.
        
        Returns:
            tuple: (is_valid, message)
        """
        if not self.LANGSMITH_API_KEY:
            return False, "LANGSMITH_API_KEY not configured"
        
        if not self.LANGSMITH_PROJECT:
            return False, "LANGSMITH_PROJECT not configured"
        
        if not self.LANGSMITH_ENDPOINT:
            return False, "LANGSMITH_ENDPOINT not configured"
        
        return True, "LangSmith configured correctly"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


def get_settings() -> Settings:
    """Get application settings."""
    return Settings()
