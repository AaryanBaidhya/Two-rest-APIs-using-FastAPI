"""Text chunking strategies."""

from typing import List
from app.schemas import ChunkingStrategy


def chunk_text_sentence_based(text: str, max_chunk_size: int = 512) -> List[str]:
    """
    Chunk text based on sentences.
    
    Args:
        text: Input text to chunk
        max_chunk_size: Maximum characters per chunk
        
    Returns:
        List of text chunks
    """
    import re
    
    # Split by sentence endings (period, exclamation, question mark followed by space)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    chunks: List[str] = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        # If adding this sentence would exceed max_chunk_size, save current chunk
        if current_chunk and len(current_chunk) + len(sentence) + 1 > max_chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            if current_chunk:
                current_chunk += " " + sentence
            else:
                current_chunk = sentence
    
    # Add remaining chunk
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return [chunk for chunk in chunks if chunk]


def chunk_text_fixed_size(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50
) -> List[str]:
    """
    Chunk text into fixed-size chunks with overlap.
    
    Args:
        text: Input text to chunk
        chunk_size: Size of each chunk
        chunk_overlap: Number of characters to overlap between chunks
        
    Returns:
        List of text chunks
    """
    if chunk_overlap >= chunk_size:
        chunk_overlap = chunk_size // 4
    
    chunks: List[str] = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        
        if chunk:
            chunks.append(chunk)
        
        start += chunk_size - chunk_overlap
    
    return chunks


def chunk_text(
    text: str,
    strategy: ChunkingStrategy,
    chunk_size: int = 512,
    chunk_overlap: int = 50
) -> List[str]:
    """
    Chunk text using the specified strategy.
    
    Args:
        text: Input text to chunk
        strategy: Chunking strategy to use
        chunk_size: Chunk size (for fixed_size strategy)
        chunk_overlap: Chunk overlap (for fixed_size strategy)
        
    Returns:
        List of text chunks
    """
    if strategy == ChunkingStrategy.SENTENCE_BASED:
        return chunk_text_sentence_based(text, max_chunk_size=chunk_size)
    elif strategy == ChunkingStrategy.FIXED_SIZE:
        return chunk_text_fixed_size(text, chunk_size, chunk_overlap)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

