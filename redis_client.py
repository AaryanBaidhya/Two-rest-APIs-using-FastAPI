"""Redis client for chat memory management."""

from typing import List, Dict, Any, Optional
import json
import os
from dotenv import load_dotenv
import redis

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
CHAT_MEMORY_TTL = 86400  # 24 hours in seconds

_redis_client: Optional[redis.Redis] = None


def get_redis_client() -> redis.Redis:
    """Get or create Redis client."""
    global _redis_client
    if _redis_client is None:
        try:
            _redis_client = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                decode_responses=True
            )
            # Test connection
            _redis_client.ping()
        except Exception as e:
            print(f"Error connecting to Redis: {e}")
            raise
    return _redis_client


class ChatMemory:
    """Manages chat history in Redis."""
    
    def __init__(self) -> None:
        """Initialize chat memory."""
        self.client = get_redis_client()
    
    def _get_key(self, session_id: str) -> str:
        """Get Redis key for session."""
        return f"chat:session:{session_id}"
    
    def add_message(self, session_id: str, role: str, content: str) -> None:
        """
        Add a message to chat history.
        
        Args:
            session_id: Chat session identifier
            role: Message role ('user' or 'assistant')
            content: Message content
        """
        key = self._get_key(session_id)
        message = {
            "role": role,
            "content": content
        }
        
        # Append to list
        self.client.rpush(key, json.dumps(message))
        # Set TTL
        self.client.expire(key, CHAT_MEMORY_TTL)
    
    def get_history(self, session_id: str, max_messages: int = 10) -> List[Dict[str, str]]:
        """
        Get chat history for a session.
        
        Args:
            session_id: Chat session identifier
            max_messages: Maximum number of messages to retrieve
            
        Returns:
            List of message dictionaries
        """
        key = self._get_key(session_id)
        messages = self.client.lrange(key, -max_messages, -1)
        
        history = []
        for msg_str in messages:
            try:
                history.append(json.loads(msg_str))
            except json.JSONDecodeError:
                continue
        
        return history
    
    def clear_history(self, session_id: str) -> None:
        """
        Clear chat history for a session.
        
        Args:
            session_id: Chat session identifier
        """
        key = self._get_key(session_id)
        self.client.delete(key)


# Global chat memory instance
_chat_memory: Optional[ChatMemory] = None


def get_chat_memory() -> ChatMemory:
    """Get or create chat memory instance."""
    global _chat_memory
    if _chat_memory is None:
        _chat_memory = ChatMemory()
    return _chat_memory

