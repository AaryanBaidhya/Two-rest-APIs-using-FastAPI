"""Custom RAG implementation without RetrievalQAChain."""

from typing import List, Dict, Any
from app.embeddings import generate_embeddings
from app.vector_store import get_vector_store
from app.redis_client import get_chat_memory
from app.llm_utils import generate_rag_response


class CustomRAG:
    """Custom RAG implementation."""
    
    def __init__(self) -> None:
        """Initialize RAG components."""
        self.vector_store = get_vector_store()
        self.chat_memory = get_chat_memory()
    
    def query(
        self,
        query: str,
        session_id: str,
        top_k: int = 3
    ) -> Dict[str, Any]:
        """
        Process a query using RAG.
        
        Args:
            query: User query
            session_id: Chat session identifier
            top_k: Number of documents to retrieve
            
        Returns:
            Dictionary with answer and sources
        """
        # Generate query embedding
        query_embedding = generate_embeddings([query])[0]
        
        # Retrieve relevant documents
        search_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k
        )
        
        # Extract context chunks
        context_chunks = [result["text"] for result in search_results]
        sources = [result.get("metadata", {}).get("filename", "Unknown") for result in search_results]
        
        # Get chat history
        chat_history = self.chat_memory.get_history(session_id)
        
        # Format history for LLM (convert to OpenAI format)
        formatted_history = []
        for msg in chat_history:
            if msg["role"] in ["user", "assistant"]:
                formatted_history.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        
        # Generate response
        answer = generate_rag_response(
            query=query,
            context_chunks=context_chunks,
            chat_history=formatted_history
        )
        
        # Store in chat memory
        self.chat_memory.add_message(session_id, "user", query)
        self.chat_memory.add_message(session_id, "assistant", answer)
        
        return {
            "answer": answer,
            "sources": list(set(sources)),  # Remove duplicates
            "session_id": session_id
        }


# Global RAG instance
_rag_instance = None


def get_rag() -> CustomRAG:
    """Get or create RAG instance."""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = CustomRAG()
    return _rag_instance

