"""Qdrant vector store integration for RAG."""
from typing import List, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_core.documents import Document
from src.cfg.setting import get_settings
import logging

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Vector store for managing embeddings in Qdrant."""

    def __init__(self, collection_name: Optional[str] = None):
        """Initialize Qdrant vector store."""
        self.settings = get_settings()
        self.collection_name = collection_name or self.settings.QDRANT_COLLECTION_NAME
        
        # Initialize Qdrant client
        self.client = QdrantClient(
            host=self.settings.QDRANT_HOST,
            port=self.settings.QDRANT_PORT,
        )
        logger.info(f"Initialized Qdrant client at {self.settings.QDRANT_HOST}:{self.settings.QDRANT_PORT}")

    def create_collection(self, force: bool = False) -> None:
        """Create collection if it doesn't exist."""
        try:
            # Check if collection exists
            self.client.get_collection(self.collection_name)
            if force:
                logger.warning(f"Collection {self.collection_name} already exists. Recreating...")
                self.client.delete_collection(self.collection_name)
                self._create_new_collection()
            else:
                logger.info(f"Collection {self.collection_name} already exists.")
        except Exception:
            self._create_new_collection()

    def _create_new_collection(self) -> None:
        """Create a new collection."""
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.settings.QDRANT_VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )
        logger.info(f"Created collection {self.collection_name}")

    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        """Add documents with embeddings to the collection."""
        if not documents or not embeddings:
            logger.warning("No documents or embeddings provided")
            return

        points = []
        for idx, (doc, embedding) in enumerate(zip(documents, embeddings)):
            point = PointStruct(
                id=idx,
                vector=embedding,
                payload={
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", ""),
                    "page": doc.metadata.get("page", -1),
                },
            )
            points.append(point)

        # Upsert points to collection
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        logger.info(f"Added {len(points)} points to collection {self.collection_name}")

    def search(self, query_embedding: List[float], limit: int = 5) -> List[dict]:
        """Search for similar documents."""
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=limit,
            score_threshold=0.5,  # Only return results with similarity > 0.5
        )

        retrieved_docs = []
        for result in results:
            retrieved_docs.append({
                "content": result.payload.get("content", ""),
                "source": result.payload.get("source", ""),
                "page": result.payload.get("page", -1),
                "score": result.score,
            })

        return retrieved_docs

    def delete_collection(self) -> None:
        """Delete the collection."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Deleted collection {self.collection_name}")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")

    def get_collection_info(self) -> dict:
        """Get information about the collection."""
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "points_count": collection_info.points_count,
                "status": str(collection_info.status),
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {}
