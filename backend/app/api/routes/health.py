"""
Health Check Route
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from backend.app.database.connection import get_db
from backend.app.config import settings

router = APIRouter(tags=["Health"])

@router.get("/health")
def health_check(db: Session = Depends(get_db)):
    db_ok = True
    try:
        db.execute("SELECT 1")
    except Exception:
        # SQLite or PostgreSQL check
        try:
            from sqlalchemy import text
            db.execute(text("SELECT 1"))
        except Exception:
            db_ok = False

    return {
        "status": "online",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "database_connected": db_ok,
        "environment": settings.ENV,
        "device": settings.DEVICE
    }

