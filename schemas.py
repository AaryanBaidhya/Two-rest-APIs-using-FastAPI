"""Pydantic schemas for request/response validation."""

from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, EmailStr, Field


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""
    SENTENCE_BASED = "sentence_based"
    FIXED_SIZE = "fixed_size"


class DocumentUploadRequest(BaseModel):
    """Request schema for document upload."""
    chunking_strategy: ChunkingStrategy = Field(
        default=ChunkingStrategy.SENTENCE_BASED,
        description="Chunking strategy to use"
    )
    chunk_size: Optional[int] = Field(
        default=512,
        description="Chunk size for fixed_size strategy"
    )
    chunk_overlap: Optional[int] = Field(
        default=50,
        description="Chunk overlap for fixed_size strategy"
    )


class DocumentMetadata(BaseModel):
    """Document metadata schema."""
    id: int
    filename: str
    file_type: str
    chunking_strategy: str
    num_chunks: int
    created_at: datetime
    file_size: int

    class Config:
        from_attributes = True


class DocumentUploadResponse(BaseModel):
    """Response schema for document upload."""
    message: str
    document_id: int
    filename: str
    num_chunks: int
    metadata: DocumentMetadata


class ChatQueryRequest(BaseModel):
    """Request schema for chat query."""
    query: str = Field(..., description="User query")
    session_id: str = Field(..., description="Chat session identifier")
    top_k: int = Field(default=3, description="Number of documents to retrieve")


class ChatQueryResponse(BaseModel):
    """Response schema for chat query."""
    answer: str
    sources: List[str] = Field(default_factory=list, description="Source document chunks")
    session_id: str


class InterviewBookingRequest(BaseModel):
    """Request schema for interview booking."""
    session_id: str = Field(..., description="Chat session identifier")
    booking_text: str = Field(
        ...,
        description="Natural language booking request (e.g., 'Book an interview for John Doe, john@example.com, on Dec 15 at 2 PM')"
    )


class InterviewBooking(BaseModel):
    """Interview booking schema."""
    id: int
    name: str
    email: EmailStr
    date: str
    time: str
    created_at: datetime
    session_id: str

    class Config:
        from_attributes = True


class InterviewBookingResponse(BaseModel):
    """Response schema for interview booking."""
    message: str
    booking: InterviewBooking

