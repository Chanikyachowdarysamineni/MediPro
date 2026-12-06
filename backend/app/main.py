"""
FastAPI Application Entry Point
Explainable NLP for Simplification of Medical Terminology and Healthcare Instructions
"""

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from backend.app.config import settings
from backend.app.core.logging import setup_logging, logger
from backend.app.core.exceptions import MedicalBackendException
from backend.app.database.connection import init_db
from backend.app.services.retrieval_service import RetrievalService

# Import routers
from backend.app.api.routes import (
    health,
    upload,
    extraction,
    terminology,
    simplification,
    evaluation,
    explainability,
    history,
    datasets,
    training,
    dashboard,
    reports,
    phi,
    fhir
)

# Setup logging
setup_logging()

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Explainable NLP for Simplification of Medical Terminology and Healthcare Instructions REST API",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Exception Handler
@app.exception_handler(MedicalBackendException)
async def medical_exception_handler(request: Request, exc: MedicalBackendException):
    logger.error(f"Medical backend error: {exc.message} | Details: {exc.details}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.message, "details": exc.details}
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled server error: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "An unexpected internal server error occurred."}
    )

# Startup event
@app.on_event("startup")
def startup_event():
    logger.info("Initializing Database schema and seeding...")
    init_db()
    logger.info("Pre-warming Medical Knowledge Base...")
    RetrievalService.initialize_kb()
    logger.info("FastAPI Application ready.")

# Include Routers under /api/v1
app.include_router(health.router, prefix=settings.API_V1_PREFIX)
app.include_router(upload.router, prefix=settings.API_V1_PREFIX)
app.include_router(extraction.router, prefix=settings.API_V1_PREFIX)
app.include_router(terminology.router, prefix=settings.API_V1_PREFIX)
app.include_router(simplification.router, prefix=settings.API_V1_PREFIX)
app.include_router(evaluation.router, prefix=settings.API_V1_PREFIX)
app.include_router(explainability.router, prefix=settings.API_V1_PREFIX)
app.include_router(history.router, prefix=settings.API_V1_PREFIX)
app.include_router(datasets.router, prefix=settings.API_V1_PREFIX)
app.include_router(training.router, prefix=settings.API_V1_PREFIX)
app.include_router(dashboard.router, prefix=settings.API_V1_PREFIX)
app.include_router(reports.router, prefix=settings.API_V1_PREFIX)
app.include_router(phi.router, prefix=settings.API_V1_PREFIX)
app.include_router(fhir.router, prefix=settings.API_V1_PREFIX)

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)

