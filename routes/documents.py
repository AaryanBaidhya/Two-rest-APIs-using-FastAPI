"""Document ingestion API routes."""

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import BinaryIO

from app import schemas, models
from app.database import get_db
from app.chunking import chunk_text
from app.embeddings import generate_embeddings
from app.vector_store import get_vector_store

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


def extract_text_from_pdf(file: BinaryIO) -> str:
    """Extract text from PDF file."""
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Error reading PDF: {str(e)}"
        )


def extract_text_from_txt(file: BinaryIO) -> str:
    """Extract text from TXT file."""
    try:
        content = file.read()
        # Try to decode as UTF-8, fallback to latin-1
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        return text.strip()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Error reading text file: {str(e)}"
        )


@router.post("/ingest", response_model=schemas.DocumentUploadResponse)
async def ingest_document(
    file: UploadFile = File(...),
    chunking_strategy: schemas.ChunkingStrategy = schemas.ChunkingStrategy.SENTENCE_BASED,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    db: Session = Depends(get_db)
):
    """
    Upload and ingest a document.
    
    Supports PDF and TXT files with configurable chunking strategies.
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required"
        )
    
    file_ext = file.filename.split(".")[-1].lower()
    if file_ext not in ["pdf", "txt"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF and TXT files are supported"
        )
    
    # Read file content
    try:
        content = await file.read()
        file_size = len(content)
        
        # Extract text based on file type
        if file_ext == "pdf":
            import io
            text = extract_text_from_pdf(io.BytesIO(content))
        else:  # txt
            import io
            text = extract_text_from_txt(io.BytesIO(content))
        
        if not text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File appears to be empty or text extraction failed"
            )
        
        # Chunk text
        chunks = chunk_text(
            text=text,
            strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No chunks created from document"
            )
        
        # Generate embeddings
        embeddings = generate_embeddings(chunks)
        
        # Store in vector database
        vector_store = get_vector_store()
        metadata_list = [
            {
                "filename": file.filename,
                "file_type": file_ext,
                "chunk_index": i,
                "total_chunks": len(chunks)
            }
            for i in range(len(chunks))
        ]
        
        point_ids = vector_store.add_documents(
            embeddings=embeddings,
            texts=chunks,
            metadata=metadata_list
        )
        
        # Save metadata to database
        db_document = models.Document(
            filename=file.filename,
            file_type=file_ext,
            chunking_strategy=chunking_strategy.value,
            num_chunks=len(chunks),
            file_size=file_size
        )
        db.add(db_document)
        db.commit()
        db.refresh(db_document)
        
        return schemas.DocumentUploadResponse(
            message="Document ingested successfully",
            document_id=db_document.id,
            filename=file.filename,
            num_chunks=len(chunks),
            metadata=schemas.DocumentMetadata(
                id=db_document.id,
                filename=db_document.filename,
                file_type=db_document.file_type,
                chunking_strategy=db_document.chunking_strategy,
                num_chunks=db_document.num_chunks,
                created_at=db_document.created_at,
                file_size=db_document.file_size
            )
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing document: {str(e)}"
        )

