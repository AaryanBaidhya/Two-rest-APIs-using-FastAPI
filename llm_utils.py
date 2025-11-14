"""LLM utility functions for RAG and interview booking."""

from typing import List, Dict, Any, Optional
import os
import json
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_openai_client: Optional[OpenAI] = None


def get_openai_client() -> OpenAI:
    """Get or create OpenAI client."""
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def generate_rag_response(
    query: str,
    context_chunks: List[str],
    chat_history: List[Dict[str, str]]
) -> str:
    """
    Generate RAG response using OpenAI.
    
    Args:
        query: User query
        context_chunks: Retrieved context chunks
        chat_history: Previous chat messages
        
    Returns:
        Generated response
    """
    client = get_openai_client()
    
    # Build context from chunks
    context = "\n\n".join([f"Context {i+1}: {chunk}" for i, chunk in enumerate(context_chunks)])
    
    # Build messages with history
    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": "You are a helpful assistant that answers questions based on the provided context. "
                      "Use the context to provide accurate and relevant answers. "
                      "If the context doesn't contain enough information, say so. "
                      "Maintain conversation context from previous messages."
        }
    ]
    
    # Add chat history (excluding the last user message which is the current query)
    for msg in chat_history:
        messages.append(msg)
    
    # Add current query with context
    messages.append({
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    })
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages,
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        return f"Error generating response: {str(e)}"


def extract_booking_info(booking_text: str) -> Dict[str, str]:
    """
    Extract booking information from natural language text using LLM.
    
    Args:
        booking_text: Natural language booking request
        
    Returns:
        Dictionary with name, email, date, and time
    """
    client = get_openai_client()
    
    prompt = f"""Extract interview booking information from the following text. 
Return a JSON object with exactly these fields: name, email, date, time.

Text: "{booking_text}"

Return only valid JSON in this format:
{{
    "name": "Person Name",
    "email": "email@example.com",
    "date": "YYYY-MM-DD",
    "time": "HH:MM"
}}

If any information is missing, use reasonable defaults or extract what you can. 
For date, use format YYYY-MM-DD. For time, use format HH:MM in 24-hour format.
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that extracts structured information from text. Always return valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=200
        )
        
        content = response.choices[0].message.content or "{}"
        
        # Try to extract JSON from response
        json_match = re.search(r'\{[^}]*\}', content, re.DOTALL)
        if json_match:
            content = json_match.group(0)
        
        booking_info = json.loads(content)
        
        # Validate and set defaults
        result = {
            "name": booking_info.get("name", "Unknown"),
            "email": booking_info.get("email", "unknown@example.com"),
            "date": booking_info.get("date", ""),
            "time": booking_info.get("time", "")
        }
        
        return result
        
    except Exception as e:
        # Fallback parsing if LLM fails
        return {
            "name": "Unknown",
            "email": "unknown@example.com",
            "date": "",
            "time": ""
        }

