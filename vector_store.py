"""Vector database integration for Qdrant."""

from typing import List, Optional, Dict, Any
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = "documents"


class VectorStore:
    """Wrapper for Qdrant vector database operations."""
    
    def __init__(self) -> None:
        """Initialize Qdrant client."""
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self._ensure_collection()
    
    def _ensure_collection(self) -> None:
        """Ensure the collection exists."""
        try:
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if COLLECTION_NAME not in collection_names:
                self.client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=384,  # all-MiniLM-L6-v2 embedding size
                        distance=Distance.COSINE
                    )
                )
        except Exception as e:
            print(f"Error ensuring collection: {e}")
            # Collection might already exist, continue
    
    def add_documents(
        self,
        embeddings: List[List[float]],
        texts: List[str],
        metadata: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            embeddings: List of embedding vectors
            texts: List of text chunks
            metadata: List of metadata dictionaries
            
        Returns:
            List of point IDs
        """
        if not embeddings:
            return []
        
        points = []
        point_ids = []
        
        for i, (embedding, text, meta) in enumerate(zip(embeddings, texts, metadata)):
            point_id = str(uuid.uuid4())
            point_ids.append(point_id)
            
            point = PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "text": text,
                    **meta
                }
            )
            points.append(point)
        
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        
        return point_ids
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 3,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter_dict: Optional filter dictionary
            
        Returns:
            List of search results with text and metadata
        """
        search_results = self.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_embedding,
            limit=top_k,
            query_filter=None  # Can add filtering later if needed
        )
        
        results = []
        for result in search_results:
            results.append({
                "text": result.payload.get("text", ""),
                "score": result.score,
                "metadata": {k: v for k, v in result.payload.items() if k != "text"}
            })
        
        return results


# Global vector store instance
_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Get or create vector store instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store

