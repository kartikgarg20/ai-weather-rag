"""Ingest documents into Qdrant vector database."""
from typing import List
from langchain_core.documents import Document
from langchain_community.embeddings import OllamaEmbeddings
from .loader import PDFLoader

# from src.app.rag.loader import PDFLoader
from src.app.tools.qdrant_store import QdrantVectorStore
from src.cfg.setting import get_settings
import logging

logger = logging.getLogger(__name__)


class DocumentIngestor:
    """Ingest documents into vector database."""

    def __init__(self):
        """Initialize ingestor."""
        self.settings = get_settings()
        self.pdf_loader = PDFLoader()
        self.vector_store = QdrantVectorStore()
        
        # Initialize embeddings using Ollama
        self.embeddings = OllamaEmbeddings(
            model=self.settings.EMBEDDING_MODEL,
            base_url=self.settings.EMBEDDING_BASE_URL,
        )
        logger.info(f"Initialized embeddings with model: {self.settings.EMBEDDING_MODEL}")

    def generate_embeddings(self, documents: List[Document]) -> List[List[float]]:
        """Generate embeddings for documents."""
        try:
            logger.info(f"Generating embeddings for {len(documents)} documents...")
            embeddings = []
            for doc in documents:
                embedding = self.embeddings.embed_query(doc.page_content)
                embeddings.append(embedding)
            logger.info(f"Generated {len(embeddings)} embeddings")
            return embeddings

        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return []

    def ingest(self, force_recreate: bool = False) -> bool:
        """Load PDF, generate embeddings, and store in Qdrant."""
        try:
            # Create collection
            self.vector_store.create_collection(force=force_recreate)

            # Load and split documents
            documents = self.pdf_loader.load_and_split()
            if not documents:
                logger.warning("No documents loaded from PDF")
                return False

            # Generate embeddings
            embeddings = self.generate_embeddings(documents)
            if not embeddings:
                logger.error("Failed to generate embeddings")
                return False

            # Store in Qdrant
            self.vector_store.add_documents(documents, embeddings)
            
            # Log collection info
            info = self.vector_store.get_collection_info()
            logger.info(f"Collection info: {info}")
            
            return True

        except Exception as e:
            logger.error(f"Error during ingestion: {e}")
            return False


def main():
    """Main function to run ingestion."""
    import sys
    from pathlib import Path

    # Add src to path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Run ingestion
    ingestor = DocumentIngestor()
    force_recreate = "--force" in sys.argv
    
    if ingestor.ingest(force_recreate=force_recreate):
        logger.info("Ingestion completed successfully")
    else:
        logger.error("Ingestion failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
