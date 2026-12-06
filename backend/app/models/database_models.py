"""
SQLAlchemy Database Models
Maps application entities for PostgreSQL and SQLite.
"""

import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, Text, JSON, DateTime, ForeignKey
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

def generate_uuid() -> str:
    return str(uuid.uuid4())

class Profile(Base):
    __tablename__ = "profiles"

    id = Column(String, primary_key=True, default=generate_uuid)
    role = Column(String, default="user")
    display_name = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    documents = relationship("Document", back_populates="user", cascade="all, delete-orphan")
    simplifications = relationship("Simplification", back_populates="user", cascade="all, delete-orphan")

class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, ForeignKey("profiles.id", ondelete="SET NULL"), nullable=True)
    filename = Column(String, nullable=False)
    file_type = Column(String, nullable=False)
    file_size = Column(Integer, default=0)
    file_hash = Column(String(64), index=True, nullable=True)
    source = Column(String, default="upload")  # "upload" or "scan"
    status = Column(String, default="queued")  # "queued", "processing", "completed", "failed"
    page_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user = relationship("Profile", back_populates="documents")
    pages = relationship("DocumentPage", back_populates="document", cascade="all, delete-orphan", order_by="DocumentPage.page_number")
    simplifications = relationship("Simplification", back_populates="document", cascade="all, delete-orphan")

class DocumentPage(Base):
    __tablename__ = "document_pages"

    id = Column(String, primary_key=True, default=generate_uuid)
    document_id = Column(String, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    page_number = Column(Integer, nullable=False)
    extracted_text = Column(Text, nullable=True)
    ocr_confidence = Column(Float, nullable=True)
    ocr_status = Column(String, default="n/a")  # "pending", "processing", "completed", "failed", "n/a"
    text_corrected = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="pages")

class Simplification(Base):
    __tablename__ = "simplifications"

    id = Column(String, primary_key=True, default=generate_uuid)
    document_id = Column(String, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(String, ForeignKey("profiles.id", ondelete="SET NULL"), nullable=True)
    original_text = Column(Text, nullable=False)
    simplified_text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="simplifications")
    user = relationship("Profile", back_populates="simplifications")
    terms = relationship("MedicalTermModel", back_populates="simplification", cascade="all, delete-orphan")
    findings = relationship("VerificationFindingModel", back_populates="simplification", cascade="all, delete-orphan")

class MedicalTermModel(Base):
    __tablename__ = "medical_terms"

    id = Column(String, primary_key=True, default=generate_uuid)
    simplification_id = Column(String, ForeignKey("simplifications.id", ondelete="CASCADE"), nullable=False)
    term = Column(String, nullable=False)
    category = Column(String, default="general")  # "disease", "symptom", "medication", "procedure", "anatomy"
    definition = Column(Text, nullable=True)
    context = Column(Text, nullable=True)
    source_title = Column(String, nullable=True)
    source_url = Column(String, nullable=True)
    start_char = Column(Integer, nullable=True)
    end_char = Column(Integer, nullable=True)
    confidence = Column(Float, default=1.0)
    review_status = Column(String, default="pending")  # "pending", "correct", "incorrect", "needs_review"
    source_supported = Column(Boolean, default=True)
    retrieved_at = Column(DateTime, default=datetime.utcnow)

    simplification = relationship("Simplification", back_populates="terms")

class VerificationFindingModel(Base):
    __tablename__ = "verification_findings"

    id = Column(String, primary_key=True, default=generate_uuid)
    simplification_id = Column(String, ForeignKey("simplifications.id", ondelete="CASCADE"), nullable=False)
    category = Column(String, nullable=False)  # "dosage", "medication", "negation", "number", "contradiction"
    severity = Column(String, default="info")  # "info", "warning", "critical"
    original_text = Column(Text, nullable=True)
    generated_text = Column(Text, nullable=True)
    explanation = Column(Text, nullable=True)
    status = Column(String, default="open")  # "open", "reviewed", "resolved"

    simplification = relationship("Simplification", back_populates="findings")

class DatasetModel(Base):
    __tablename__ = "datasets"

    id = Column(String, primary_key=True, default=generate_uuid)
    name = Column(String, nullable=False)
    source = Column(String, nullable=False)
    license = Column(String, nullable=True)
    sample_count = Column(Integer, default=0)
    split_config = Column(String, nullable=True)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class ModelRegistryModel(Base):
    __tablename__ = "models"

    id = Column(String, primary_key=True, default=generate_uuid)
    name = Column(String, nullable=False)
    family = Column(String, nullable=False)
    version = Column(String, default="1.0.0")
    checkpoint = Column(String, nullable=True)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class ExperimentModel(Base):
    __tablename__ = "experiments"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, nullable=True)
    model_id = Column(String, ForeignKey("models.id", ondelete="SET NULL"), nullable=True)
    dataset_id = Column(String, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    status = Column(String, default="queued")  # "queued", "running", "completed", "failed", "cancelled"
    config = Column(JSON, default=dict)
    metrics = Column(JSON, default=dict)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    model = relationship("ModelRegistryModel")
    dataset = relationship("DatasetModel")

class EvaluationRunModel(Base):
    __tablename__ = "evaluation_runs"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, nullable=True)
    experiment_id = Column(String, ForeignKey("experiments.id", ondelete="SET NULL"), nullable=True)
    model_id = Column(String, ForeignKey("models.id", ondelete="SET NULL"), nullable=True)
    dataset_id = Column(String, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    sample_count = Column(Integer, default=0)
    metrics = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)

    model = relationship("ModelRegistryModel")
    dataset = relationship("DatasetModel")

class ConfusionMatrixModel(Base):
    __tablename__ = "confusion_matrices"

    id = Column(String, primary_key=True, default=generate_uuid)
    evaluation_run_id = Column(String, ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False)
    task = Column(String, default="terminology_detection")
    classes = Column(JSON, default=list)
    matrix = Column(JSON, default=list)
    created_at = Column(DateTime, default=datetime.utcnow)

class ReportModel(Base):
    __tablename__ = "reports"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, nullable=True)
    document_id = Column(String, ForeignKey("documents.id", ondelete="SET NULL"), nullable=True)
    type = Column(String, default="patient")  # "patient" or "scientific"
    title = Column(String, nullable=False)
    content = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)

class AuditEventModel(Base):
    __tablename__ = "audit_events"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, nullable=True)
    action = Column(String, nullable=False)
    resource = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

