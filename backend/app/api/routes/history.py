"""
Document History & Retrieval Route
"""

from fastapi import APIRouter, Depends, HTTPException, status, Query
from typing import List
from sqlalchemy.orm import Session
from backend.app.database.connection import get_db
from backend.app.database.repositories import DocumentRepository
from backend.app.models.database_models import Document, Simplification
from backend.app.models.schemas import DocumentResponse, DocumentDetailResponse

router = APIRouter(prefix="/documents", tags=["History"])

@router.get("/history", response_model=List[DocumentResponse])
def get_documents_history(
    limit: int = Query(50),
    offset: int = Query(0),
    db: Session = Depends(get_db)
):
    return DocumentRepository.list_documents(db, limit=limit, offset=offset)

@router.delete("/history/clear", status_code=status.HTTP_200_OK)
def clear_all_history(db: Session = Depends(get_db)):
    """
    Clears all document history, pages, simplifications, terms, findings, and reports.
    Returns the count of documents removed.
    """
    cleared_count = DocumentRepository.clear_all_documents(db)
    return {
        "success": True,
        "message": f"Successfully cleared {cleared_count} documents and all related analyses",
        "cleared_count": cleared_count
    }

@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document_by_id(document_id: str, db: Session = Depends(get_db)):
    doc = DocumentRepository.get_document(db, document_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return doc

@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, db: Session = Depends(get_db)):
    success = DocumentRepository.delete_document(db, document_id)
    if not success:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return None

