"""Qdrant vector store integration for RAG."""
from typing import List, Optional
import logging

import qdrant_client
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_core.documents import Document
from src.cfg.setting import get_settings

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Vector store for managing embeddings in Qdrant."""

    def __init__(self, collection_name: Optional[str] = None):
        """Initialize Qdrant vector store."""
        self.settings = get_settings()
        self.collection_name = collection_name or getattr(self.settings, "QDRANT_COLLECTION_NAME", "default_collection")

        # embedding dimension (fall back to 768 if not set)
        self.embedding_dim = getattr(self.settings, "QDRANT_VECTOR_SIZE", 768)

        # Initialize Qdrant client via module lookup so tests that patch qdrant_client.QdrantClient work
        self.client = qdrant_client.QdrantClient(
            host=getattr(self.settings, "QDRANT_HOST", "localhost"),
            port=getattr(self.settings, "QDRANT_PORT", 6333),
        )
        logger.info(
            "Initialized Qdrant client at %s:%s",
            getattr(self.settings, "QDRANT_HOST", "localhost"),
            getattr(self.settings, "QDRANT_PORT", 6333),
        )

    def create_collection(self, force: bool = False) -> None:
        """Create collection if it doesn't exist. If force=True, recreate it."""
        try:
            # Try to get existing collection
            self.client.get_collection(self.collection_name)
            if force:
                logger.warning("Collection '%s' exists; deleting due to force=True", self.collection_name)
                try:
                    self.client.delete_collection(self.collection_name)
                except Exception as exc:
                    logger.debug("Ignoring delete_collection error: %s", exc)
                self._create_new_collection()
            else:
                logger.info("Collection '%s' already exists.", self.collection_name)
        except Exception as exc:
            # If get_collection failed (e.g., not found), create it
            logger.info("Collection '%s' not found (or error: %s). Creating.", self.collection_name, exc)
            self._create_new_collection()

    def _create_new_collection(self) -> None:
        """Create a new collection with vector params."""
        try:
            params = VectorParams(size=int(self.embedding_dim), distance=Distance.COSINE)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=params,
            )
            logger.info("Created collection '%s' with dim=%s", self.collection_name, self.embedding_dim)
        except Exception as e:
            logger.error("Failed to create collection '%s': %s", self.collection_name, e)
            raise

    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        """Add documents with embeddings to the collection."""
        if not documents or not embeddings:
            logger.warning("No documents or embeddings provided to add_documents")
            return

        points: List[PointStruct] = []
        for idx, (doc, embedding) in enumerate(zip(documents, embeddings)):
            try:
                point = PointStruct(
                    id=idx,
                    vector=embedding,
                    payload={
                        "content": getattr(doc, "page_content", "") or "",
                        "source": (doc.metadata or {}).get("source", ""),
                        "page": (doc.metadata or {}).get("page", -1),
                    },
                )
                points.append(point)
            except Exception as exc:
                logger.warning("Skipping document at index %s due to error building PointStruct: %s", idx, exc)

        if not points:
            logger.warning("No valid points to upsert")
            return

        try:
            # Upsert points to collection
            self.client.upsert(collection_name=self.collection_name, points=points)
            logger.info("Added %s points to collection '%s'", len(points), self.collection_name)
        except Exception as e:
            logger.error("Failed to upsert points into collection '%s': %s", self.collection_name, e)
            raise

    def search(self, query_embedding: List[float], limit: int = 5) -> List[dict]:
        """Search for similar documents and return list of dicts with content/source/page/score."""
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=limit,
                score_threshold=0.0,
            )
        except Exception as exc:
            logger.error("Qdrant search failed: %s", exc)
            return []

        retrieved_docs: List[dict] = []
        for res in results or []:
            try:
                payload = getattr(res, "payload", None) or (res if isinstance(res, dict) else {})
                score = getattr(res, "score", None) or payload.get("score", 0.0)

                retrieved_docs.append({
                    "content": payload.get("content", "") if isinstance(payload, dict) else "",
                    "source": payload.get("source", "") if isinstance(payload, dict) else "",
                    "page": payload.get("page", -1) if isinstance(payload, dict) else -1,
                    "score": score,
                })
            except Exception as exc:
                logger.debug("Skipping result due to error parsing result: %s", exc)

        return retrieved_docs

    def delete_collection(self) -> None:
        """Delete the collection."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info("Deleted collection '%s'", self.collection_name)
        except Exception as e:
            logger.error("Error deleting collection '%s': %s", self.collection_name, e)

    def get_collection_info(self) -> dict:
        """Get information about the collection."""
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "points_count": getattr(collection_info, "points_count", None),
                "status": str(getattr(collection_info, "status", "")),
            }
        except Exception as e:
            logger.error("Error getting collection info for '%s': %s", self.collection_name, e)
            return {}
