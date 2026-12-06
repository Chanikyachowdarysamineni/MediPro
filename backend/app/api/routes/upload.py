"""
Document Upload Route
"""

import hashlib
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, status
from sqlalchemy.orm import Session
from backend.app.database.connection import get_db
from backend.app.database.repositories import DocumentRepository
from backend.app.services.document_service import DocumentService
from backend.app.models.schemas import DocumentResponse, DocumentDetailResponse
from backend.app.core.security import validate_uploaded_file

router = APIRouter(prefix="/documents", tags=["Documents"])

@router.post("/upload", response_model=DocumentDetailResponse)
async def upload_document(
    file: UploadFile = File(...),
    user_id: str = Form(None),
    db: Session = Depends(get_db)
):
    content_bytes = await file.read()
    filename = file.filename or "uploaded_document"
    file_size = len(content_bytes)

    # 1. Validation
    safe_name, ext = validate_uploaded_file(filename, file_size, content_bytes)

    # 2. SHA-256 Content Hash for Idempotency & Deduplication
    file_hash = hashlib.sha256(content_bytes).hexdigest()

    # 3. Record creation / duplicate lookup in database
    doc = DocumentRepository.create_document(
        db=db,
        filename=safe_name,
        file_type=ext,
        file_size=file_size,
        file_hash=file_hash,
        source="scan" if ext in ["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "gif"] else "upload",
        user_id=user_id
    )

    # If identical document was already successfully processed, return existing record
    if doc.status == "completed" and len(doc.pages) > 0:
        return doc

    # 4. Process document extraction
    try:
        pages = DocumentService.process_file_bytes(safe_name, content_bytes)
        for p in pages:
            DocumentRepository.add_page(
                db=db,
                doc_id=doc.id,
                page_number=p["page_number"],
                text=p["text"],
                confidence=p.get("confidence"),
                is_ocr=p.get("is_ocr", False)
            )

        updated_doc = DocumentRepository.update_status(db, doc.id, "completed", page_count=len(pages))
        return updated_doc
    except Exception as e:
        DocumentRepository.update_status(db, doc.id, "failed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Document processing failed: {str(e)}"
        )

