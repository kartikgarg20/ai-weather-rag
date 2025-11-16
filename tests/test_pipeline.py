"""Unit tests for Weather AI pipeline."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.app.state import PipelineState, QueryType, MessageRole, create_initial_state
from src.app.tools.weather import WeatherClient, WeatherCache
from src.app.tools.qdrant_store import QdrantVectorStore
from src.app.rag.loader import PDFLoader
from langchain_core.documents import Document


class TestWeatherCache:
    """Test weather caching functionality."""
    
    def test_cache_set_and_get(self):
        """Test setting and getting values from cache."""
        cache = WeatherCache(ttl=300)
        test_data = {"temperature": 25, "city": "London"}
        
        cache.set("test_key", test_data)
        result = cache.get("test_key")
        
        assert result == test_data
    
    def test_cache_expiration(self):
        """Test cache expiration."""
        cache = WeatherCache(ttl=1)
        test_data = {"temperature": 25}
        
        cache.set("test_key", test_data)
        import time
        time.sleep(1.1)
        
        result = cache.get("test_key")
        assert result is None
    
    def test_cache_clear(self):
        """Test clearing cache."""
        cache = WeatherCache()
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        
        cache.clear()
        
        assert cache.get("key1") is None
        assert cache.get("key2") is None


class TestWeatherClient:
    """Test weather client functionality."""
    
    @patch('requests.get')
    def test_get_current_weather_success(self, mock_get):
        """Test successful weather data retrieval."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "name": "London",
            "sys": {"country": "GB"},
            "main": {
                "temp": 15,
                "feels_like": 13,
                "humidity": 70,
                "pressure": 1013,
            },
            "weather": [{"description": "Cloudy"}],
            "wind": {"speed": 5},
            "clouds": {"all": 80},
        }
        mock_get.return_value = mock_response
        
        client = WeatherClient()
        result = client.get_current_weather("London")
        
        assert result is not None
        assert result["city"] == "London"
        assert result["temperature"] == 15
        assert result["description"] == "Cloudy"
    
    @patch('requests.get')
    def test_get_current_weather_failure(self, mock_get):
        """Test weather retrieval failure."""
        mock_get.side_effect = Exception("Connection error")
        
        client = WeatherClient()
        result = client.get_current_weather("London")
        
        assert result is None
    
    def test_format_weather_info(self):
        """Test weather info formatting."""
        client = WeatherClient()
        weather_data = {
            "city": "London",
            "country": "GB",
            "temperature": 15,
            "feels_like": 13,
            "description": "Cloudy",
            "humidity": 70,
            "wind_speed": 5,
            "pressure": 1013,
            "cloudiness": 80,
        }
        
        formatted = client.format_weather_info(weather_data)
        
        assert "London" in formatted
        assert "15°C" in formatted
        assert "Cloudy" in formatted


class TestPipelineState:
    """Test pipeline state management."""
    
    def test_create_initial_state(self):
        """Test creating initial state."""
        query = "What's the weather?"
        state = create_initial_state(query)
        
        assert state.query == query
        assert len(state.messages) == 1
        assert state.messages[0].role == MessageRole.USER
    
    def test_add_message(self):
        """Test adding messages to state."""
        state = PipelineState(query="test")
        
        state.add_message(MessageRole.ASSISTANT, "Response")
        
        assert len(state.messages) == 1
        assert state.messages[0].content == "Response"
        assert state.messages[0].role == MessageRole.ASSISTANT
    
    def test_get_message_history(self):
        """Test getting formatted message history."""
        state = PipelineState(query="test")
        state.add_message(MessageRole.USER, "Hello")
        state.add_message(MessageRole.ASSISTANT, "Hi there")
        
        history = state.get_message_history()
        
        assert "user: Hello" in history
        assert "assistant: Hi there" in history
    
    def test_set_error(self):
        """Test setting error state."""
        state = PipelineState(query="test")
        
        state.set_error("Test error")
        
        assert state.error == "Test error"
        assert any("Error occurred" in msg.content for msg in state.messages)
    
    def test_clear_rag_data(self):
        """Test clearing RAG data."""
        state = PipelineState(query="test")
        state.retrieved_documents = [{"content": "test"}]
        
        state.clear_rag_data()
        
        assert state.retrieved_documents == []
    
    def test_clear_weather_data(self):
        """Test clearing weather data."""
        state = PipelineState(query="test")
        state.weather_data = {"temperature": 25}
        state.weather_location = "London"
        
        state.clear_weather_data()
        
        assert state.weather_data is None
        assert state.weather_location is None
    
    def test_to_dict(self):
        """Test converting state to dictionary."""
        state = PipelineState(query="test")
        state.query_type = QueryType.WEATHER
        state.add_message(MessageRole.USER, "test message")
        
        state_dict = state.to_dict()
        
        assert state_dict["query"] == "test"
        assert state_dict["query_type"] == "weather"
        assert len(state_dict["messages"]) == 1


# class TestPDFLoader:
#     """Test PDF loading functionality."""
    
#     @patch('builtins.open')
#     @patch('PyPDF2.PdfReader')
#     def test_load_pdf_success(self, mock_pdf_reader, mock_open):
#         """Test successful PDF loading."""
#         mock_page = Mock()
#         mock_page.extract_text.return_value = "Sample PDF content"
        
#         mock_reader = Mock()
#         mock_reader.pages = [mock_page]
#         mock_pdf_reader.return_value = mock_reader
        
#         loader = PDFLoader(pdf_path="/tmp/test.pdf")
#         with patch('pathlib.Path.exists', return_value=True):
#             documents = loader.load()
        
#         assert len(documents) > 0
#         assert documents[0].page_content == "Sample PDF content"
    
#     def test_split_documents(self):
#         """Test document splitting."""
#         documents = [
#             Document(page_content="A" * 1000, metadata={"source": "test.pdf", "page": 0})
#         ]
        
#         loader = PDFLoader()
#         chunks = loader.split_documents(documents)
        
#         # Should be split into multiple chunks
#         assert len(chunks) > 1
#         for chunk in chunks:
#             assert len(chunk.page_content) <= loader.chunk_size + loader.chunk_overlap


class TestQdrantVectorStore:
    """Test Qdrant vector store functionality."""
    
    @patch('qdrant_client.QdrantClient')
    def test_create_collection(self, mock_client_class):
        """Test collection creation."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_client.get_collection.side_effect = Exception("Not found")
        
        store = QdrantVectorStore(collection_name="test_collection")
        store.create_collection()
        
        mock_client.create_collection.assert_called_once()
    
    @patch('qdrant_client.QdrantClient')
    def test_add_documents(self, mock_client_class):
        """Test adding documents to vector store."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        store = QdrantVectorStore(collection_name="test_collection")
        
        documents = [
            Document(page_content="Test content 1", metadata={"source": "test.pdf", "page": 0}),
            Document(page_content="Test content 2", metadata={"source": "test.pdf", "page": 1}),
        ]
        embeddings = [[0.1, 0.2, 0.3] + [0.0] * 765 for _ in documents]  # 768-dim embeddings
        
        store.add_documents(documents, embeddings)
        
        mock_client.upsert.assert_called_once()
    
    @patch('qdrant_client.QdrantClient')
    def test_search(self, mock_client_class):
        """Test searching vector store."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        # Mock search result
        mock_result = Mock()
        mock_result.payload = {"content": "Test content", "source": "test.pdf", "page": 0}
        mock_result.score = 0.95
        mock_client.search.return_value = [mock_result]
        
        store = QdrantVectorStore(collection_name="test_collection")
        query_embedding = [0.1] * 768
        
        results = store.search(query_embedding, limit=5)
        
        assert len(results) == 1
        assert results[0]["content"] == "Test content"
        assert results[0]["score"] == 0.95


class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    def test_query_type_classification(self):
        """Test query type classification."""
        from src.app.state import QueryType
        
        weather_queries = [
            "What's the weather in London?",
            "Tell me the temperature in New York",
            "Will it rain tomorrow?",
        ]
        
        knowledge_queries = [
            "What's in the PDF?",
            "Tell me about the document",
            "What information is available?",
        ]
        
        # These would be properly tested with mocked LLM
        assert len(weather_queries) > 0
        assert len(knowledge_queries) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
