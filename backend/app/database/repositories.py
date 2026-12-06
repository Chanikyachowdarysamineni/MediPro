"""
Database Repositories
Clean data access layer for documents, simplifications, and evaluations.
"""

from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from datetime import datetime
from backend.app.models.database_models import (
    Document, DocumentPage, Simplification, MedicalTermModel,
    VerificationFindingModel, DatasetModel, ModelRegistryModel,
    ExperimentModel, EvaluationRunModel, ConfusionMatrixModel, ReportModel
)

class DocumentRepository:
    @staticmethod
    def create_document(
        db: Session,
        filename: str,
        file_type: str,
        file_size: int,
        source: str = "upload",
        user_id: str = None,
        file_hash: str = None
    ) -> Document:
        # Idempotency / Deduplication check: if identical file was already processed, reuse it
        if file_hash:
            existing = db.query(Document).filter(
                Document.file_hash == file_hash,
                Document.status == "completed"
            ).first()
            if existing:
                return existing

        doc = Document(
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            file_hash=file_hash,
            source=source,
            user_id=user_id,
            status="queued"
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        return doc

    @staticmethod
    def get_document_by_hash(db: Session, file_hash: str) -> Optional[Document]:
        return db.query(Document).filter(Document.file_hash == file_hash).first()

    @staticmethod
    def get_document(db: Session, doc_id: str) -> Optional[Document]:
        return db.query(Document).filter(Document.id == doc_id).first()

    @staticmethod
    def list_documents(db: Session, limit: int = 50, offset: int = 0) -> List[Document]:
        return db.query(Document).order_by(Document.created_at.desc()).offset(offset).limit(limit).all()

    @staticmethod
    def update_status(db: Session, doc_id: str, status: str, page_count: int = None) -> Optional[Document]:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if doc:
            doc.status = status
            if page_count is not None:
                doc.page_count = page_count
            doc.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(doc)
        return doc

    @staticmethod
    def add_page(db: Session, doc_id: str, page_number: int, text: str, confidence: float = None, is_ocr: bool = False) -> DocumentPage:
        page = DocumentPage(
            document_id=doc_id,
            page_number=page_number,
            extracted_text=text,
            ocr_confidence=confidence,
            ocr_status="completed" if is_ocr else "n/a"
        )
        db.add(page)
        db.commit()
        db.refresh(page)
        return page

    @staticmethod
    def delete_document(db: Session, doc_id: str) -> bool:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            return False
        db.delete(doc)
        db.commit()
        return True

    @staticmethod
    def clear_all_documents(db: Session) -> int:
        """
        Cascade deletes all documents, pages, simplifications, medical terms,
        verification findings, and reports to reset history to a clean state.
        """
        count = db.query(Document).count()
        db.query(ReportModel).delete()
        db.query(VerificationFindingModel).delete()
        db.query(MedicalTermModel).delete()
        db.query(Simplification).delete()
        db.query(DocumentPage).delete()
        db.query(Document).delete()
        db.commit()
        return count

class SimplificationRepository:
    @staticmethod
    def save_simplification(
        db: Session,
        document_id: str,
        original_text: str,
        simplified_text: str,
        user_id: str = None,
        terms: List[Dict[str, Any]] = None,
        findings: List[Dict[str, Any]] = None
    ) -> Simplification:
        # Check if simplification for this document and exact text already exists
        existing = db.query(Simplification).filter(
            Simplification.document_id == document_id,
            Simplification.original_text == original_text
        ).first()

        if existing:
            simp = existing
            simp.simplified_text = simplified_text
            # Clear old terms & findings to avoid duplicate rows
            db.query(MedicalTermModel).filter(MedicalTermModel.simplification_id == simp.id).delete()
            db.query(VerificationFindingModel).filter(VerificationFindingModel.simplification_id == simp.id).delete()
        else:
            simp = Simplification(
                document_id=document_id,
                user_id=user_id,
                original_text=original_text,
                simplified_text=simplified_text
            )
            db.add(simp)
            db.flush()

        if terms:
            seen_terms = set()
            for t in terms:
                t_key = t.get("term", "").strip().lower()
                if not t_key or t_key in seen_terms:
                    continue
                seen_terms.add(t_key)
                term_obj = MedicalTermModel(
                    simplification_id=simp.id,
                    term=t.get("term", "").strip(),
                    category=t.get("category", "general"),
                    definition=t.get("definition"),
                    context=t.get("context"),
                    source_title=t.get("source_title"),
                    source_url=t.get("source_url"),
                    start_char=t.get("start_char"),
                    end_char=t.get("end_char"),
                    confidence=t.get("confidence", 1.0),
                    review_status=t.get("review_status", "pending"),
                    source_supported=t.get("source_supported", True)
                )
                db.add(term_obj)

        if findings:
            seen_findings = set()
            for f in findings:
                f_key = (f.get("category"), f.get("severity"), f.get("explanation"))
                if f_key in seen_findings:
                    continue
                seen_findings.add(f_key)
                finding_obj = VerificationFindingModel(
                    simplification_id=simp.id,
                    category=f.get("category", "general"),
                    severity=f.get("severity", "info"),
                    original_text=f.get("original_text"),
                    generated_text=f.get("generated_text"),
                    explanation=f.get("explanation"),
                    status="open"
                )
                db.add(finding_obj)

        db.commit()
        db.refresh(simp)
        return simp

    @staticmethod
    def get_simplification(db: Session, simp_id: str) -> Optional[Simplification]:
        return db.query(Simplification).filter(Simplification.id == simp_id).first()

    @staticmethod
    def list_simplifications(db: Session, limit: int = 50) -> List[Simplification]:
        return db.query(Simplification).order_by(Simplification.created_at.desc()).limit(limit).all()

class EvaluationRepository:
    @staticmethod
    def save_evaluation_run(
        db: Session,
        model_id: str = None,
        dataset_id: str = None,
        sample_count: int = 0,
        metrics: Dict[str, Any] = None,
        user_id: str = None
    ) -> EvaluationRunModel:
        run = EvaluationRunModel(
            user_id=user_id,
            model_id=model_id,
            dataset_id=dataset_id,
            sample_count=sample_count,
            metrics=metrics or {}
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        return run

    @staticmethod
    def save_confusion_matrix(
        db: Session,
        eval_run_id: str,
        task: str,
        classes: List[str],
        matrix: List[List[int]]
    ) -> ConfusionMatrixModel:
        cm = ConfusionMatrixModel(
            evaluation_run_id=eval_run_id,
            task=task,
            classes=classes,
            matrix=matrix
        )
        db.add(cm)
        db.commit()
        db.refresh(cm)
        return cm

