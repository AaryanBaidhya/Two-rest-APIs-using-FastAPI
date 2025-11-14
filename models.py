"""SQLAlchemy database models."""

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()


class Document(Base):
    """Document metadata model."""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False, index=True)
    file_type = Column(String(10), nullable=False)
    chunking_strategy = Column(String(50), nullable=False)
    num_chunks = Column(Integer, nullable=False)
    file_size = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def __repr__(self) -> str:
        return f"<Document(id={self.id}, filename='{self.filename}')>"


class InterviewBooking(Base):
    """Interview booking model."""
    __tablename__ = "interview_bookings"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    email = Column(String(255), nullable=False, index=True)
    date = Column(String(50), nullable=False)
    time = Column(String(50), nullable=False)
    session_id = Column(String(255), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def __repr__(self) -> str:
        return f"<InterviewBooking(id={self.id}, name='{self.name}', email='{self.email}')>"

