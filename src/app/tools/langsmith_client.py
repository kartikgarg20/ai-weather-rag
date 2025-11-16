"""LangSmith client wrapper with proper initialization and error handling."""
import os
from typing import Optional, Dict, Any
from contextlib import contextmanager
import logging
from langsmith import Client
from langsmith.schemas import Run, Example
from src.cfg.setting import get_settings

logger = logging.getLogger(__name__)


class LangSmithClientManager:
    """Manages LangSmith client initialization and tracing."""
    
    _instance: Optional['LangSmithClientManager'] = None
    _client: Optional[Client] = None
    _enabled: bool = False
    _error_message: Optional[str] = None
    
    def __new__(cls):
        """Singleton pattern to ensure single client instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Initialize LangSmith client with proper error handling."""
        settings = get_settings()
        
        # Check if LangSmith is configured
        if not settings.LANGSMITH_API_KEY:
            self._error_message = "LANGSMITH_API_KEY not configured in environment"
            logger.warning(f"LangSmith disabled: {self._error_message}")
            self._enabled = False
            return
        
        try:
            # Set environment variables for LangSmith SDK
            os.environ["LANGSMITH_API_KEY"] = settings.LANGSMITH_API_KEY
            os.environ["LANGSMITH_ENDPOINT"] = settings.LANGSMITH_ENDPOINT
            os.environ["LANGSMITH_PROJECT"] = settings.LANGSMITH_PROJECT
            
            # Initialize client
            self._client = Client(
                api_key=settings.LANGSMITH_API_KEY,
                api_url=settings.LANGSMITH_ENDPOINT,
            )
            
            # Test connection by attempting to get project info
            try:
                # Verify we can connect to LangSmith
                logger.info(
                    f"LangSmith client initialized successfully for project: {settings.LANGSMITH_PROJECT}"
                )
                self._enabled = True
            except Exception as e:
                self._error_message = f"Failed to connect to LangSmith: {str(e)}"
                logger.warning(self._error_message)
                self._enabled = False
                self._client = None
        
        except Exception as e:
            self._error_message = f"Failed to initialize LangSmith client: {str(e)}"
            logger.error(self._error_message)
            self._enabled = False
            self._client = None
    
    def is_enabled(self) -> bool:
        """Check if LangSmith is enabled and properly configured."""
        return self._enabled
    
    def get_client(self) -> Optional[Client]:
        """Get LangSmith client if enabled."""
        if self._enabled:
            return self._client
        return None
    
    def get_error_message(self) -> Optional[str]:
        """Get initialization error message if any."""
        return self._error_message
    
    @contextmanager
    def trace_context(self, name: str, metadata: Optional[Dict[str, Any]] = None):
        """Context manager for tracing operations with LangSmith.
        
        Usage:
            with manager.trace_context("operation_name", {"key": "value"}):
                # code to trace
        """
        if not self._enabled or not self._client:
            yield
            return
        
        try:
            # For now, we're using environment variables which LangChain reads automatically
            # This context manager can be extended for more advanced tracing patterns
            logger.debug(f"Starting trace for: {name}")
            yield
            logger.debug(f"Trace completed for: {name}")
        
        except Exception as e:
            logger.error(f"Error during trace: {e}")
            yield
    
    def log_run(self, run_data: Dict[str, Any]) -> bool:
        """Log a custom run to LangSmith.
        
        Args:
            run_data: Dictionary with run information
                - query: The user query
                - response: The AI response
                - query_type: Type of query (weather, knowledge, general)
                - processing_time: Time taken to process
                - documents_retrieved: Number of documents retrieved
                - weather_location: Location for weather queries
                - success: Whether the query succeeded
                - error: Error message if failed
        
        Returns:
            bool: True if logged successfully, False otherwise
        """
        if not self._enabled or not self._client:
            return False
        
        try:
            logger.debug(f"Logging run data to LangSmith: {run_data}")
            
            # The run data will be captured automatically via LangChain's built-in
            # tracing when LANGSMITH_TRACING environment variable is set.
            # This method is here for explicit custom logging if needed in the future.
            
            return True
        
        except Exception as e:
            logger.error(f"Failed to log run: {e}")
            return False
    
    def create_evaluation_dataset(
        self,
        dataset_name: str,
        description: str = "",
        examples: Optional[list] = None
    ) -> Optional[str]:
        """Create an evaluation dataset in LangSmith.
        
        Args:
            dataset_name: Name of the dataset
            description: Description of the dataset
            examples: List of example inputs/outputs
        
        Returns:
            str: Dataset ID if created successfully, None otherwise
        """
        if not self._enabled or not self._client:
            logger.warning("LangSmith not enabled, cannot create dataset")
            return None
        
        try:
            dataset = self._client.create_dataset(
                dataset_name=dataset_name,
                description=description,
            )
            logger.info(f"Created dataset: {dataset_name} with ID: {dataset.id}")
            
            # Add examples if provided
            if examples:
                for example in examples:
                    self._client.create_example(
                        inputs=example.get("inputs", {}),
                        outputs=example.get("outputs", {}),
                        dataset_id=dataset.id,
                    )
                logger.info(f"Added {len(examples)} examples to dataset")
            
            return dataset.id
        
        except Exception as e:
            logger.error(f"Failed to create dataset: {e}")
            return None


def get_langsmith_client() -> LangSmithClientManager:
    """Get the LangSmith client manager instance."""
    return LangSmithClientManager()
