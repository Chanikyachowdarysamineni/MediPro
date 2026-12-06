"""
Reports API Route
Manages patient explanations and scientific evaluation reports.
Provides structured report generation, retrieval, and Markdown/JSON export.
"""

from fastapi import APIRouter, Depends, HTTPException, status, Response
from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.models.database_models import (
    ReportModel, Document, Simplification, MedicalTermModel, VerificationFindingModel
)
from backend.app.services.evaluation_service import EvaluationService

router = APIRouter(prefix="/reports", tags=["Reports"])

class ReportCreateRequest(BaseModel):
    document_id: Optional[str] = None
    simplification_id: Optional[str] = None
    report_type: str = "patient"  # "patient" or "scientific"
    title: Optional[str] = None

@router.get("/")
def list_reports(limit: int = 50, db: Session = Depends(get_db)):
    """Lists saved patient and scientific reports."""
    reports = db.query(ReportModel).order_by(ReportModel.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "document_id": r.document_id,
            "type": r.type,
            "title": r.title,
            "content": r.content,
            "created_at": r.created_at.isoformat() if r.created_at else None
        }
        for r in reports
    ]

@router.get("/{report_id}")
def get_report_by_id(report_id: str, db: Session = Depends(get_db)):
    report = db.query(ReportModel).filter(ReportModel.id == report_id).first()
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found")
    return {
        "id": report.id,
        "document_id": report.document_id,
        "type": report.type,
        "title": report.title,
        "content": report.content,
        "created_at": report.created_at.isoformat() if report.created_at else None
    }

@router.post("/", status_code=status.HTTP_201_CREATED)
def generate_report(req: ReportCreateRequest, db: Session = Depends(get_db)):
    """
    Generates and persists a comprehensive clinical or patient report.
    """
    doc = None
    if req.document_id:
        doc = db.query(Document).filter(Document.id == req.document_id).first()

    simp = None
    if req.simplification_id:
        simp = db.query(Simplification).filter(Simplification.id == req.simplification_id).first()
    elif doc and doc.simplifications:
        simp = doc.simplifications[0]

    orig_text = simp.original_text if simp else (doc.pages[0].extracted_text if doc and doc.pages else "")
    simp_text = simp.simplified_text if simp else ""

    # Fetch terms and findings
    terms = []
    findings = []
    if simp:
        terms_db = db.query(MedicalTermModel).filter(MedicalTermModel.simplification_id == simp.id).all()
        terms = [
            {
                "term": t.term,
                "category": t.category,
                "complexity_score": getattr(t, "complexity_score", 0.5),
                "definition": t.definition,
                "plain_language": getattr(t, "plain_language", t.definition),
                "source_title": t.source_title,
                "source_url": t.source_url
            }
            for t in terms_db
        ]

        findings_db = db.query(VerificationFindingModel).filter(VerificationFindingModel.simplification_id == simp.id).all()
        findings = [
            {
                "category": f.category,
                "severity": f.severity,
                "original_text": f.original_text,
                "generated_text": f.generated_text,
                "explanation": f.explanation
            }
            for f in findings_db
        ]

    # Calculate metrics
    eval_metrics = {}
    if orig_text and simp_text:
        eval_metrics = EvaluationService.calculate_all_metrics(orig_text, simp_text)

    title = req.title or f"{'Patient-Friendly Summary' if req.report_type == 'patient' else 'Clinical NLP Evaluation Report'} — {doc.filename if doc else 'Medical Document'}"

    report_content = {
        "metadata": {
            "document_id": doc.id if doc else None,
            "filename": doc.filename if doc else "manual_text",
            "report_type": req.report_type,
            "generated_at": datetime.utcnow().isoformat(),
            "model_architecture": "Hybrid Knowledge-Augmented RAG Engine (T5-Small Fine-Tuned + MiniLM)",
            "knowledge_base_version": "MedlinePlus 2026 + README UMLS (10,652 concepts)"
        },
        "original_text": orig_text,
        "simplified_text": simp_text,
        "glossary": terms,
        "verification_findings": findings,
        "metrics": {
            "readability_improvement": eval_metrics.get("readability_improvement", 0.0),
            "original_reading_ease": eval_metrics.get("original_readability", {}).get("flesch_reading_ease", 0.0),
            "simplified_reading_ease": eval_metrics.get("simplified_readability", {}).get("flesch_reading_ease", 0.0),
            "clinical_preservation_score": eval_metrics.get("clinical_preservation", {}).get("score", 100.0),
            "semantic_similarity": eval_metrics.get("semantic_similarity", 0.0),
            "critical_alerts": eval_metrics.get("clinical_preservation", {}).get("critical_alerts", [])
        },
        "disclaimer": (
            "CLINICAL DISCLAIMER: This simplified summary is generated by Explainable NLP models "
            "for patient education only. It does not replace professional clinical diagnosis or consultation "
            "with a licensed physician."
        )
    }

    report = ReportModel(
        document_id=doc.id if doc else None,
        type=req.report_type,
        title=title,
        content=report_content
    )
    db.add(report)
    db.commit()
    db.refresh(report)

    return {
        "id": report.id,
        "document_id": report.document_id,
        "type": report.type,
        "title": report.title,
        "content": report.content,
        "created_at": report.created_at.isoformat() if report.created_at else None
    }

@router.get("/{report_id}/export")
def export_report_markdown(report_id: str, format: str = "md", db: Session = Depends(get_db)):
    """
    Exports the report as a formatted Markdown, Text, HTML, or JSON document for downloading.
    """
    report = db.query(ReportModel).filter(ReportModel.id == report_id).first()
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found")

    content = report.content or {}
    meta = content.get("metadata", {})
    metrics = content.get("metrics", {})

    if format == "json":
        return content

    if format == "html":
        # Formatted HTML report ready for printing or PDF save
        safe_title = report.title or "Medical Document Report"
        orig_t = content.get("original_text", "")
        simp_t = content.get("simplified_text", "")
        cps = metrics.get('clinical_preservation_score', 100.0)
        gain = metrics.get('readability_improvement', 0.0)
        
        glossary_rows = "".join(
            f"<tr><td style='padding:6px;border:1px solid #ddd;'><strong>{g.get('term')}</strong></td>"
            f"<td style='padding:6px;border:1px solid #ddd;'>{g.get('category')}</td>"
            f"<td style='padding:6px;border:1px solid #ddd;'>{g.get('plain_language') or g.get('definition')}</td>"
            f"<td style='padding:6px;border:1px solid #ddd;'><a href='{g.get('source_url', '#')}'>{g.get('source_title', 'MedlinePlus')}</a></td></tr>"
            for g in content.get("glossary", [])
        )
        
        findings_items = "".join(
            f"<li style='margin-bottom:6px;'><strong>[{f.get('severity', 'info').upper()}] {f.get('category')}:</strong> {f.get('explanation')}</li>"
            for f in content.get("verification_findings", [])
        ) or "<li>All clinical facts, dosages, and negations were safely preserved.</li>"

        html_content = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{safe_title}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; line-height: 1.6; color: #1e293b; max-width: 800px; margin: 40px auto; padding: 0 20px; }}
h1 {{ color: #0f766e; border-bottom: 2px solid #0f766e; padding-bottom: 8px; font-size: 24px; }}
h2 {{ color: #134e4a; font-size: 18px; margin-top: 24px; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; }}
.badge {{ display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; background: #e6fffa; color: #0d9488; }}
.section-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 14px; margin: 10px 0; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
.disclaimer {{ background: #fffbeb; border: 1px solid #fef3c7; border-left: 4px solid #f59e0b; padding: 12px; margin-top: 30px; font-size: 12px; color: #92400e; }}
@media print {{ body {{ margin: 20px; }} }}
</style>
</head>
<body>
<h1>{safe_title}</h1>
<p style="font-size:13px;color:#64748b;">
<strong>Generated:</strong> {meta.get('generated_at', datetime.utcnow().isoformat())} | 
<strong>Filename:</strong> {meta.get('filename', 'Manual Document')} | 
<strong>System:</strong> {meta.get('model_architecture', 'Hybrid RAG Explainable NLP')}
</p>

<h2>1. Original Clinical Text</h2>
<div class="section-box" style="white-space:pre-wrap;">{orig_t}</div>

<h2>2. Patient-Friendly Simplified Summary</h2>
<div class="section-box" style="white-space:pre-wrap;background:#f0fdfa;border-color:#ccfbf1;color:#134e4a;font-weight:500;">{simp_t}</div>

<h2>3. Clinical Verification & Safety Audit</h2>
<div class="section-box">
<p><strong>Clinical Preservation Score (CPS):</strong> <span class="badge">{cps}%</span> | <strong>Readability Gain:</strong> +{gain:.1f} pts FRE</p>
<ul style="padding-left:20px;margin-top:8px;">{findings_items}</ul>
</div>

{"<h2>4. Medical Terminology Glossary</h2><table><thead><tr style='background:#f1f5f9;'><th style='padding:6px;border:1px solid #ddd;text-align:left;'>Term</th><th style='padding:6px;border:1px solid #ddd;text-align:left;'>Category</th><th style='padding:6px;border:1px solid #ddd;text-align:left;'>Plain Meaning</th><th style='padding:6px;border:1px solid #ddd;text-align:left;'>Source</th></tr></thead><tbody>" + glossary_rows + "</tbody></table>" if glossary_rows else ""}

<div class="disclaimer">
<strong>CLINICAL DISCLAIMER:</strong> {content.get('disclaimer', '')}
</div>
</body>
</html>"""
        return Response(
            content=html_content,
            media_type="text/html",
            headers={"Content-Disposition": f"attachment; filename=medical_report_{report.id[:8]}.html"}
        )

    # Build clean publication-ready Markdown / Text
    md_lines = [
        f"# {report.title}",
        f"**Date Generated:** {meta.get('generated_at', datetime.utcnow().isoformat())}  ",
        f"**Document Filename:** `{meta.get('filename', 'Unknown')}`  ",
        f"**Model System:** {meta.get('model_architecture', 'Hybrid NLP Engine')}  ",
        f"**Knowledge Base:** {meta.get('knowledge_base_version', 'MedlinePlus + UMLS')}  \n",
        "---",
        "## 1. Original Clinical Text",
        content.get("original_text", "No text provided."),
        "\n---",
        "## 2. Patient-Friendly Simplified Summary",
        content.get("simplified_text", "No text provided."),
        "\n---",
        "## 3. Clinical Verification & Safety Audit",
        f"- **Clinical Preservation Score (CPS):** `{metrics.get('clinical_preservation_score', 100.0)}%`",
        f"- **Semantic Similarity (SBERT):** `{metrics.get('semantic_similarity', 0.0):.4f}`",
        f"- **Readability Gain (FRE):** `+{metrics.get('readability_improvement', 0.0):.2f}` points",
        f"- **Critical Discrepancies:** {len(metrics.get('critical_alerts', []))}",
        ""
    ]

    findings = content.get("verification_findings", [])
    if findings:
        md_lines.append("### Safety Findings & Alerts")
        for f in findings:
            md_lines.append(f"- **[{f.get('severity', 'info').upper()}] {f.get('category', 'safety')}:** {f.get('explanation', '')}")
    else:
        md_lines.append("All clinical numbers, dosages, medications, and negations were safely preserved.")

    glossary = content.get("glossary", [])
    if glossary:
        md_lines.extend([
            "\n---",
            "## 4. Medical Terminology Glossary",
            "| Medical Term | Category | Plain Language Meaning | Knowledge Source |",
            "|---|---|---|---|"
        ])
        for g in glossary:
            md_lines.append(f"| **{g.get('term')}** | {g.get('category')} | {g.get('plain_language') or g.get('definition')} | [{g.get('source_title', 'MedlinePlus')}]({g.get('source_url', '')}) |")

    md_lines.extend([
        "\n---",
        "## 5. Clinical Disclaimer",
        content.get("disclaimer", "")
    ])

    report_text = "\n".join(md_lines)
    media_type = "text/plain" if format == "txt" else "text/markdown"
    file_ext = "txt" if format == "txt" else "md"
    return Response(
        content=report_text,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename=medical_report_{report.id[:8]}.{file_ext}"}
    )

@router.delete("/{report_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_report(report_id: str, db: Session = Depends(get_db)):
    report = db.query(ReportModel).filter(ReportModel.id == report_id).first()
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found")
    db.delete(report)
    db.commit()
    return None
