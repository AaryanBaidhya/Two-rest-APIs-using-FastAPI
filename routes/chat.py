"""Conversational RAG and interview booking API routes."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app import schemas, models
from app.database import get_db
from app.rag import get_rag
from app.llm_utils import extract_booking_info
from app.redis_client import get_chat_memory

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


@router.post("/query", response_model=schemas.ChatQueryResponse)
async def chat_query(
    request: schemas.ChatQueryRequest,
    db: Session = Depends(get_db)
):
    """
    Send a query to the conversational RAG system.
    
    Handles multi-turn conversations using Redis for chat memory.
    """
    try:
        rag = get_rag()
        
        result = rag.query(
            query=request.query,
            session_id=request.session_id,
            top_k=request.top_k
 
        )
        
        return schemas.ChatQueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=result["session_id"]
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@router.post("/booking", response_model=schemas.InterviewBookingResponse)
async def book_interview(
    request: schemas.InterviewBookingRequest,
    db: Session = Depends(get_db)
):
    """
    Book an interview using natural language processing.
    
    Extracts booking information (name, email, date, time) from natural language text
    using LLM and stores it in the database.
    """
    try:
        # Extract booking information using LLM
        booking_info = extract_booking_info(request.booking_text)
        
        # Validate extracted information
        if not booking_info.get("name") or booking_info["name"] == "Unknown":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract name from booking text"
            )
        
        if not booking_info.get("email") or booking_info["email"] == "unknown@example.com":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract email from booking text"
            )
        
        if not booking_info.get("date"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract date from booking text"
            )
        
        if not booking_info.get("time"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract time from booking text"
            )
        
        # Save to database
        db_booking = models.InterviewBooking(
            name=booking_info["name"],
            email=booking_info["email"],
            date=booking_info["date"],
            time=booking_info["time"],
            session_id=request.session_id
        )
        db.add(db_booking)
        db.commit()
        db.refresh(db_booking)
        
        # Store booking confirmation in chat memory
        chat_memory = get_chat_memory()
        confirmation_message = (
            f"Interview booked successfully for {booking_info['name']} "
            f"({booking_info['email']}) on {booking_info['date']} at {booking_info['time']}."
        )
        chat_memory.add_message(request.session_id, "assistant", confirmation_message)
        
        return schemas.InterviewBookingResponse(
            message="Interview booked successfully",
            booking=schemas.InterviewBooking(
                id=db_booking.id,
                name=db_booking.name,
                email=db_booking.email,
                date=db_booking.date,
                time=db_booking.time,
                created_at=db_booking.created_at,
                session_id=db_booking.session_id
            )
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error booking interview: {str(e)}"
        )

