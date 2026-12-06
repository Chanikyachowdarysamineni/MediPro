"""
Database Connection and Session Management
Supports PostgreSQL with graceful SQLite fallback.
"""

import os
import logging
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import OperationalError
from backend.app.config import settings
from backend.app.models.database_models import Base

logger = logging.getLogger("database")

def get_engine():
    # Direct isolated SQLite database for tests
    if os.getenv("TESTING", "").lower() in ("1", "true") or settings.ENV in ("test", "testing"):
        test_url = os.getenv("TEST_DATABASE_URL", "sqlite:///./data/medsimplify_test.db")
        db_path = test_url.replace("sqlite:///", "")
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        return create_engine(test_url, connect_args={"check_same_thread": False})

    # Direct SQLite mode if requested
    if os.getenv("USE_SQLITE", "").lower() in ("1", "true", "yes"):
        db_path = settings.SQLITE_FALLBACK_URL.replace("sqlite:///", "")
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        return create_engine(settings.SQLITE_FALLBACK_URL, connect_args={"check_same_thread": False})

    # Test PostgreSQL first if configured
    db_url = settings.DATABASE_URL
    if db_url.startswith("postgresql"):
        try:
            test_engine = create_engine(db_url, pool_pre_ping=True, connect_args={"connect_timeout": 2})
            with test_engine.connect() as conn:
                logger.info("Connected successfully to PostgreSQL database.")
                return test_engine
        except Exception as e:
            logger.warning(
                f"PostgreSQL connection to {db_url} failed ({e}). "
                f"Falling back automatically to local SQLite database at {settings.SQLITE_FALLBACK_URL}"
            )
            db_url = settings.SQLITE_FALLBACK_URL

    # SQLite connection
    if db_url.startswith("sqlite"):
        # Ensure directory exists
        db_path = db_url.replace("sqlite:///", "")
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        return create_engine(db_url, connect_args={"check_same_thread": False})

    return create_engine(db_url)

engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    """FastAPI Dependency for database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    """Create all database tables, ensure schema migrations, and seed baseline metadata."""
    Base.metadata.create_all(bind=engine)
    _migrate_missing_columns()
    logger.info("Database schema initialized.")
    seed_initial_data()

def _migrate_missing_columns():
    """Ensure newly added columns exist in existing tables (SQLite safe migration)."""
    try:
        from sqlalchemy import inspect, text
        inspector = inspect(engine)
        with engine.connect() as conn:
            for table_name, table in Base.metadata.tables.items():
                if inspector.has_table(table_name):
                    existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
                    for col in table.columns:
                        if col.name not in existing_cols:
                            col_type = col.type.compile(engine.dialect)
                            logger.info(f"Adding missing column {col.name} ({col_type}) to table {table_name}")
                            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col.name} {col_type}"))
            conn.commit()
    except Exception as e:
        logger.warning(f"Schema migration check encountered: {e}")

def seed_initial_data():
    """Seed baseline dataset & model records matching actual datasets."""
    from backend.app.models.database_models import DatasetModel, ModelRegistryModel
    db = SessionLocal()
    try:
        # Seed Datasets if empty
        if db.query(DatasetModel).count() == 0:
            datasets_to_seed = [
                DatasetModel(
                    name="Med-EASi",
                    source="https://github.com/Chandrayee/CTRL-SIMP",
                    license="CC-BY-NC-4.0",
                    sample_count=1893,
                    split_config="train: 1397 (75%) | validation: 196 (10%) | test: 300 (15%)",
                    description="Medical dataset for Elaborative and Abstractive Simplification with UMLS concept and transformation annotations."
                ),
                DatasetModel(
                    name="README Jargon & Lay Definitions",
                    source="https://arxiv.org/abs/2312.15561",
                    license="CC-BY-NC-4.0",
                    sample_count=209900,
                    split_config="readme_exp_good: 113,435 | readme_syn_good: 96,465",
                    description="Expert and synthetic medical jargon definitions aligned with EHR clinical contexts."
                ),
            ]
            db.add_all(datasets_to_seed)
            db.commit()
            logger.info("Baseline dataset provenance seeded.")

        # Seed Models if empty
        if db.query(ModelRegistryModel).count() == 0:
            models_to_seed = [
                ModelRegistryModel(
                    name="FLAN-T5 Med-Simplifier",
                    family="Seq2Seq Transformer (FLAN-T5)",
                    version="1.0.0",
                    checkpoint="models/checkpoints/flan_t5_med_simplifier",
                    description="Pretrained FLAN-T5 fine-tuned on Med-EASi expert-to-simple clinical pairs."
                ),
                ModelRegistryModel(
                    name="T5-Small Medical Baseline",
                    family="Seq2Seq Transformer (T5)",
                    version="1.0.0",
                    checkpoint="models/checkpoints/t5_small_med",
                    description="Lightweight medical text simplification model for low-latency CPU environments."
                ),
                ModelRegistryModel(
                    name="Hybrid Rule + RAG Engine",
                    family="Hybrid Knowledge-Augmented",
                    version="2.1.0",
                    checkpoint="local_rag_index",
                    description="Context-aware terminology substitution with clinical fact verification."
                )
            ]
            db.add_all(models_to_seed)
            db.commit()
            logger.info("Baseline model registry seeded.")
    except Exception as e:
        logger.error(f"Error seeding database: {e}")
        db.rollback()
    finally:
        db.close()

