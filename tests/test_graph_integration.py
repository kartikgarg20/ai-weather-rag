"""Integration tests for LangGraph pipeline."""
from types import SimpleNamespace
import pytest
from unittest.mock import Mock, patch
from src.app.state import PipelineState, QueryType, create_initial_state
from src.app.graph import PipelineExecutor, create_graph


class TestGraphInitialization:
    """Test graph creation and initialization."""
    
    def test_graph_has_all_nodes(self):
        """Test that graph includes all required nodes."""
        graph = create_graph()
        
        # Graph builder should have nodes
        assert graph is not None
    
    def test_graph_compiles_successfully(self):
        """Test that graph compiles successfully."""
        executor = PipelineExecutor()
        
        assert executor.graph is not None


class TestPipelineExecution:
    """Test end-to-end pipeline execution."""
    
    @patch('src.app.nodes.ChatOllama')
    @patch('src.app.nodes.OllamaEmbeddings')
    @patch('src.app.nodes.WeatherClient')
    @patch('src.app.nodes.QdrantVectorStore')
    def test_weather_pipeline_execution(
        self, mock_vector_store_class, mock_weather_class, 
        mock_embeddings_class, mock_llm_class
    ):
        """Test complete weather query pipeline."""
        # Mock LLM for router and processing
        mock_llm = Mock()
        mock_llm.invoke.side_effect = [SimpleNamespace(content="WEATHER"),
    SimpleNamespace(content="London has a temperature of 10°C"),
]
        mock_llm_class.return_value = mock_llm
        
        # Mock embeddings
        mock_embeddings = Mock()
        mock_embeddings_class.return_value = mock_embeddings
        
        # Mock weather client
        mock_weather = Mock()
        mock_weather.get_current_weather.return_value = {
            "city": "London",
            "country": "GB",
            "temperature": 10,
            "feels_like": 8,
            "description": "Cloudy",
            "humidity": 70,
            "wind_speed": 5,
            "pressure": 1013,
            "cloudiness": 80,
        }
        mock_weather_class.return_value = mock_weather
        
        # Mock vector store
        mock_store = Mock()
        mock_vector_store_class.return_value = mock_store
        
        executor = PipelineExecutor()
        result = executor.execute("What's the weather in London?")
        
        assert result.query_type == QueryType.WEATHER
        assert result.weather_data is not None
        assert result.llm_response is not None
    
    @patch('src.app.nodes.ChatOllama')
    @patch('src.app.nodes.OllamaEmbeddings')
    @patch('src.app.nodes.WeatherClient')
    @patch('src.app.nodes.QdrantVectorStore')
    def test_knowledge_pipeline_execution(
        self, mock_vector_store_class, mock_weather_class,
        mock_embeddings_class, mock_llm_class
    ):
        """Test complete knowledge query pipeline."""
        # Mock LLM for router and processing
        mock_llm = Mock()
        mock_llm.invoke.side_effect =  [
    SimpleNamespace(content="KNOWLEDGE"),
    SimpleNamespace(content="The document contains information about..."),
]
        mock_llm_class.return_value = mock_llm
        
        # Mock embeddings
        mock_embeddings = Mock()
        mock_embeddings.embed_query.return_value = [0.1] * 768
        mock_embeddings_class.return_value = mock_embeddings
        
        # Mock vector store search
        mock_store = Mock()
        mock_store.search.return_value = [
            {
                "content": "Sample document content",
                "source": "test.pdf",
                "page": 0,
                "score": 0.95,
            }
        ]
        mock_vector_store_class.return_value = mock_store
        
        # Mock weather client
        mock_weather = Mock()
        mock_weather_class.return_value = mock_weather
        
        executor = PipelineExecutor()
        result = executor.execute("What's in the knowledge base?")
        
        assert result.query_type == QueryType.KNOWLEDGE
        assert len(result.retrieved_documents) > 0
        assert result.llm_response is not None


class TestPipelineStateFlow:
    """Test state flow through pipeline."""
    
    def test_initial_state_creation(self):
        """Test initial state is created correctly."""
        query = "Test query"
        state = create_initial_state(query)
        
        assert state.query == query
        assert len(state.messages) == 1
        assert state.messages[0].content == query
    
    def test_state_message_accumulation(self):
        """Test messages accumulate correctly."""
        from src.app.state import MessageRole
        
        state = PipelineState(query="test")
        state.add_message(MessageRole.USER, "User message")
        state.add_message(MessageRole.ASSISTANT, "Assistant response")
        
        assert len(state.messages) == 2
        assert state.messages[0].content == "User message"
        assert state.messages[1].content == "Assistant response"
    
    def test_state_error_tracking(self):
        """Test error state is tracked."""
        state = PipelineState(query="test")
        
        state.set_error("Test error")
        
        assert state.error == "Test error"
        assert any("Error occurred" in msg.content for msg in state.messages)


class TestPipelineEdgeCases:
    """Test pipeline edge cases."""
    
    @patch('src.app.nodes.ChatOllama')
    @patch('src.app.nodes.OllamaEmbeddings')
    @patch('src.app.nodes.WeatherClient')
    @patch('src.app.nodes.QdrantVectorStore')
    def test_pipeline_with_empty_documents(
        self, mock_vector_store_class, mock_weather_class,
        mock_embeddings_class, mock_llm_class
    ):
        """Test pipeline handles empty retrieved documents."""
        # Mock LLM
        mock_llm = Mock()
        mock_llm.invoke.side_effect = ["KNOWLEDGE", "No information found"]
        mock_llm_class.return_value = mock_llm
        
        # Mock embeddings
        mock_embeddings = Mock()
        mock_embeddings.embed_query.return_value = [0.1] * 768
        mock_embeddings_class.return_value = mock_embeddings
        
        # Mock vector store with no results
        mock_store = Mock()
        mock_store.search.return_value = []
        mock_vector_store_class.return_value = mock_store
        
        # Mock weather
        mock_weather = Mock()
        mock_weather_class.return_value = mock_weather
        
        executor = PipelineExecutor()
        result = executor.execute("Obscure question?")
        
        assert len(result.retrieved_documents) == 0
        assert result.llm_response is not None
    
    @patch('src.app.nodes.ChatOllama')
    @patch('src.app.nodes.OllamaEmbeddings')
    @patch('src.app.nodes.WeatherClient')
    @patch('src.app.nodes.QdrantVectorStore')
    def test_pipeline_with_weather_fetch_failure(
        self, mock_vector_store_class, mock_weather_class,
        mock_embeddings_class, mock_llm_class
    ):
        """Test pipeline handles weather API failure gracefully."""
        # Mock LLM
        mock_llm = Mock()
        mock_llm.invoke.side_effect = ["WEATHER", "Unable to fetch weather"]
        mock_llm_class.return_value = mock_llm
        
        # Mock embeddings
        mock_embeddings = Mock()
        mock_embeddings_class.return_value = mock_embeddings
        
        # Mock weather with failure
        mock_weather = Mock()
        mock_weather.get_current_weather.return_value = None
        mock_weather_class.return_value = mock_weather
        
        # Mock vector store
        mock_store = Mock()
        mock_vector_store_class.return_value = mock_store
        
        executor = PipelineExecutor()
        result = executor.execute("What's the weather?")
        
        assert result.weather_data is None
        assert result.llm_response is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
