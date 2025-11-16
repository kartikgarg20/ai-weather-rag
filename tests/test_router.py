"""Tests for query routing functionality."""
import pytest
from unittest.mock import Mock, patch
from src.app.nodes import NodeExecutor
from src.app.state import PipelineState, QueryType


class TestQueryRouter:
    """Test query classification and routing."""
    
    @patch('src.app.nodes.ChatOllama')
    def test_weather_query_classification(self, mock_llm_class):
        """Test classification of weather queries."""
        mock_llm = Mock()
        mock_llm.invoke.return_value.content = "WEATHER"
        mock_llm_class.return_value = mock_llm
        
        executor = NodeExecutor()
        state = PipelineState(query="What's the weather in London?")
        
        result_state = executor.router_node(state)
        
        assert result_state.query_type == QueryType.WEATHER
    
    @patch('src.app.nodes.ChatOllama')
    def test_knowledge_query_classification(self, mock_llm_class):
        """Test classification of knowledge queries."""
        mock_llm = Mock()
        mock_llm.invoke.return_value.content = "KNOWLEDGE"
        mock_llm_class.return_value = mock_llm
        
        executor = NodeExecutor()
        state = PipelineState(query="What's in the PDF document?")
        
        result_state = executor.router_node(state)
        
        assert result_state.query_type == QueryType.KNOWLEDGE
    
    @patch('src.app.nodes.ChatOllama')
    def test_general_query_classification(self, mock_llm_class):
        """Test classification of general queries."""
        mock_llm = Mock()
        mock_llm.invoke.return_value.content = "GENERAL"
        mock_llm_class.return_value = mock_llm
        
        executor = NodeExecutor()
        state = PipelineState(query="Hello, how are you?")
        
        result_state = executor.router_node(state)
        
        assert result_state.query_type == QueryType.GENERAL


# class TestLocationExtraction:
#     """Test location extraction from queries."""
    
#     def test_extract_location_with_in(self):
#         """Test extracting location with 'in' preposition."""
#         executor = NodeExecutor()
        
#         location = executor._extract_location("What's the weather in Paris?")
        
#         assert location is not None
#         assert "paris" in location.lower()
    
#     def test_extract_location_with_for(self):
#         """Test extracting location with 'for' preposition."""
#         executor = NodeExecutor()
        
#         location = executor._extract_location("Tell me the forecast for New York")
        
#         assert location is not None
#         assert "new york" in location.lower()
    
#     def test_extract_location_with_at(self):
#         """Test extracting location with 'at' preposition."""
#         executor = NodeExecutor()
        
#         location = executor._extract_location("How hot is it at Tokyo right now?")
        
#         assert location is not None
#         assert "tokyo" in location.lower()
    
#     def test_default_location_when_missing(self):
#         """Test default location when none specified."""
#         executor = NodeExecutor()
        
#         location = executor._extract_location("What's the temperature?")
        
#         # Should return None when location not found
#         assert location is None


class TestRouterEdgeCases:
    """Test router edge cases."""
    
    @patch('src.app.nodes.ChatOllama')
    def test_router_handles_classification_error(self, mock_llm_class):
        """Test router handles LLM classification errors."""
        mock_llm = Mock()
        mock_llm.invoke.side_effect = Exception("LLM Error")
        mock_llm_class.return_value = mock_llm
        
        executor = NodeExecutor()
        state = PipelineState(query="test query")
        
        result_state = executor.router_node(state)
        
        assert result_state.error is not None
        assert "Router error" in result_state.error
    
    # @patch('src.app.nodes.ChatOllama')
    # def test_router_stores_classification(self, mock_llm_class):
    #     """Test router stores classification in intermediate steps."""
    #     mock_llm = Mock()
    #     mock_llm.invoke.return_value.content = "WEATHER"
    #     mock_llm_class.return_value = mock_llm
        
    #     executor = NodeExecutor()
    #     state = PipelineState(query="test query")
        
    #     result_state = executor.router_node(state)
        
    #     assert "router" in result_state.intermediate_steps
    #     assert result_state.intermediate_steps["router"] == str(QueryType.WEATHER)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
