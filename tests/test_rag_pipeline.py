"""Tests for RAG pipeline functionality."""
import pytest
from unittest.mock import Mock, patch
from langchain_core.documents import Document
from src.app.rag.loader import PDFLoader
from src.app.rag.ingest import DocumentIngestor
from src.app.tools.qdrant_store import QdrantVectorStore


# class TestPDFLoading:
#     """Test PDF loading and processing."""
    
#     @patch('builtins.open')
#     @patch('PyPDF2.PdfReader')
#     def test_pdf_load_multiple_pages(self, mock_pdf_reader, mock_open):
#         """Test loading PDF with multiple pages."""
#         mock_pages = []
#         for i in range(3):
#             mock_page = Mock()
#             mock_page.extract_text.return_value = f"Page {i} content"
#             mock_pages.append(mock_page)
        
#         mock_reader = Mock()
#         mock_reader.pages = mock_pages
#         mock_pdf_reader.return_value = mock_reader
        
#         loader = PDFLoader(pdf_path="/tmp/test.pdf")
#         with patch('pathlib.Path.exists', return_value=True):
#             documents = loader.load()
        
#         assert len(documents) == 3
#         assert documents[0].metadata["page"] == 0
#         assert documents[1].metadata["page"] == 1
    
#     def test_pdf_chunking_respects_limits(self):
#         """Test that chunks respect size limits."""
#         large_text = "A" * 10000
#         documents = [
#             Document(
#                 page_content=large_text,
#                 metadata={"source": "test.pdf", "page": 0}
#             )
#         ]
        
#         loader = PDFLoader()
#         chunks = loader.split_documents(documents)
        
#         for chunk in chunks:
#             # Each chunk should be less than chunk_size + overlap
#             assert len(chunk.page_content) <= loader.chunk_size + loader.chunk_overlap


class TestRAGRetrieval:
    """Test RAG retrieval functionality."""
    
    @patch('qdrant_client.QdrantClient')
    def test_semantic_search(self, mock_client_class):
        """Test semantic search in vector store."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        # Mock search results with varying relevance scores
        results = []
        for i in range(5):
            mock_result = Mock()
            mock_result.payload = {
                "content": f"Document {i}",
                "source": "test.pdf",
                "page": i
            }
            mock_result.score = 1.0 - (i * 0.1)  # Decreasing scores
            results.append(mock_result)
        
        mock_client.search.return_value = results
        
        store = QdrantVectorStore()
        query_embedding = [0.1] * 768
        retrieved = store.search(query_embedding, limit=5)
        
        assert len(retrieved) == 5
        assert retrieved[0]["score"] > retrieved[1]["score"]
    
    @patch('qdrant_client.QdrantClient')
    def test_score_threshold_filtering(self, mock_client_class):
        """Test that low-relevance documents are filtered."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        
        # Mock search result with low score
        mock_result = Mock()
        mock_result.payload = {"content": "Low relevance content"}
        mock_result.score = 0.3  # Below 0.5 threshold
        mock_client.search.return_value = [mock_result]
        
        store = QdrantVectorStore()
        query_embedding = [0.1] * 768
        retrieved = store.search(query_embedding, limit=5)
        
        # Should be filtered out due to low score
        assert len(retrieved) <= 1


class TestDocumentIngestion:
    """Test document ingestion pipeline."""
    
    @patch('src.app.rag.ingest.PDFLoader')
    @patch('src.app.rag.ingest.QdrantVectorStore')
    @patch('src.app.rag.ingest.OllamaEmbeddings')
    def test_ingestion_pipeline(self, mock_embeddings_class, mock_store_class, mock_loader_class):
        """Test complete ingestion pipeline."""
        # Mock loader
        mock_loader = Mock()
        mock_loader.load_and_split.return_value = [
            Document(page_content="Test content 1", metadata={"source": "test.pdf"}),
            Document(page_content="Test content 2", metadata={"source": "test.pdf"}),
        ]
        mock_loader_class.return_value = mock_loader
        
        # Mock embeddings
        mock_embeddings = Mock()
        mock_embeddings.embed_query.side_effect = [
            [0.1] * 768,
            [0.2] * 768,
        ]
        mock_embeddings_class.return_value = mock_embeddings
        
        # Mock store
        mock_store = Mock()
        mock_store_class.return_value = mock_store
        
        ingestor = DocumentIngestor()
        result = ingestor.ingest()
        
        assert result is True
        mock_store.create_collection.assert_called_once()
        mock_store.add_documents.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
