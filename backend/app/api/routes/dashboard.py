"""
Dashboard Statistics Route
Provides real-time aggregated metrics and recent activity from the database.
"""

from fastapi import APIRouter, Depends
from typing import Dict, Any, List
from sqlalchemy.orm import Session
from sqlalchemy import func

from backend.app.database.connection import get_db
from backend.app.models.database_models import (
    Document, ExperimentModel, EvaluationRunModel, Simplification
)

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])

@router.get("/stats")
def get_dashboard_stats(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Returns authentic live statistics from persistent database records.
    """
    total_docs = db.query(func.count(Document.id)).scalar() or 0
    processing = db.query(func.count(Document.id)).filter(Document.status.in_(["queued", "processing", "ocr"])).scalar() or 0
    completed = db.query(func.count(Document.id)).filter(Document.status == "completed").scalar() or 0
    failed = db.query(func.count(Document.id)).filter(Document.status == "failed").scalar() or 0

    total_exps = db.query(func.count(ExperimentModel.id)).scalar() or 0
    total_evals = db.query(func.count(EvaluationRunModel.id)).scalar() or 0
    total_simps = db.query(func.count(Simplification.id)).scalar() or 0

    recent_docs = db.query(Document).order_by(Document.created_at.desc()).limit(5).all()
    recent_exps = db.query(ExperimentModel).order_by(ExperimentModel.created_at.desc()).limit(5).all()

    return {
        "total_documents": total_docs,
        "processing": processing,
        "completed": completed,
        "failed": failed,
        "total_experiments": total_exps,
        "total_evaluations": total_evals,
        "total_simplifications": total_simps,
        "recent_documents": [
            {
                "id": d.id,
                "filename": d.filename,
                "file_type": d.file_type,
                "file_size": d.file_size,
                "status": d.status,
                "page_count": d.page_count,
                "created_at": d.created_at.isoformat() if d.created_at else None
            }
            for d in recent_docs
        ],
        "recent_experiments": [
            {
                "id": e.id,
                "model_id": e.model_id,
                "dataset_id": e.dataset_id,
                "status": e.status,
                "config": e.config,
                "metrics": e.metrics,
                "created_at": e.created_at.isoformat() if e.created_at else None
            }
            for e in recent_exps
        ]
    }

