"""
Layout-Aware Medical Document Processing Service
Handles digital & OCR extraction across PDF, DOCX, TXT, CSV, TSV, RTF, JSON, and images.
Implements:
- reconstruct_reading_order() & extract_layout_aware_text() (multi-column EHR PDFs)
- extract_pdf_tables()
- parse_lab_panels() & normalize_lab_panels() (HIGH / LOW / NORMAL / UNKNOWN without range confusion)
- detect_document_sections()
"""

import io
import re
import logging
from typing import List, Dict, Any
import pymupdf  # PyMuPDF 2.0
from docx import Document as DocxReader

from backend.app.core.security import validate_uploaded_file, sanitize_medical_text
from backend.app.core.exceptions import DocumentProcessingException
from backend.app.services.ocr_service import OCRService

logger = logging.getLogger("document_service")

LAB_RANGE_PATTERN = re.compile(
    r"(?:^|[\n•\-\*])\s*(?P<test>[A-Za-z][A-Za-z0-9\+\-\/\s\(\)]{1,35}?)\s*[:\t\|]\s*"
    r"(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>mg\/dL|mEq\/L|mmol\/L|g\/dL|10\*3\/uL|cells\/mcL|K\/uL|mL\/min(?:\/1\.73m2)?|mIU\/L|U\/L|IU\/L|%|bpm|mmHg)?\s*"
    r"(?P<flag>High|Low|Elevated|Abnormal|Critical|Normal|H|L)?\s*"
    r"(?:[\(\[]\s*(?:(?P<op>[><]=?)\s*(?P<bound>\d+(?:\.\d+)?)|(?P<ref_low>\d+(?:\.\d+)?)\s*[\-\–to]+\s*(?P<ref_high>\d+(?:\.\d+)?))\s*(?P<ref_unit>mg\/dL|mEq\/L|mmol\/L|g\/dL|%|mL\/min(?:\/1\.73m2)?)?\s*[\)\]])?",
    re.IGNORECASE | re.MULTILINE
)


class DocumentService:
    @staticmethod
    def parse_lab_panels(text: str) -> List[Dict[str, Any]]:
        """
        Extracts structured laboratory observations, strictly separating:
        - test_name
        - measured_value (Patient's actual value)
        - unit
        - reference_range (Normal healthy range)
        - abnormality_status (HIGH, LOW, NORMAL, UNKNOWN)
        Never confuses the reference range bounds with the patient's measured value.
        """
        if not text:
            return []

        panels: List[Dict[str, Any]] = []
        seen = set()

        for match in LAB_RANGE_PATTERN.finditer(text):
            test = match.group("test").strip(" :-•*\t")
            val_str = match.group("val").strip()
            unit = (match.group("unit") or match.group("ref_unit") or "").strip()
            explicit_flag = (match.group("flag") or "").strip().lower()
            op = match.group("op")
            bound = match.group("bound")
            ref_low = match.group("ref_low")
            ref_high = match.group("ref_high")

            # Avoid misclassifying prescription dosages like "Lisinopril: 20 mg" without lab units/range
            if not (ref_low or bound or unit in {"mg/dL", "mEq/L", "mmol/L", "g/dL", "10*3/uL", "cells/mcL", "K/uL", "mIU/L", "U/L", "IU/L", "mL/min/1.73m2", "mL/min"}):
                if not ref_low and not bound and not explicit_flag:
                    continue
            if len(test) < 2 or test.lower() in {"patient", "date", "age", "take", "give", "phone", "mrn"}:
                continue

            status = "UNKNOWN"
            ref_str = "Not Provided"
            try:
                v_float = float(val_str)
                if ref_low is not None and ref_high is not None:
                    rl_float = float(ref_low)
                    rh_float = float(ref_high)
                    ref_str = f"{ref_low} - {ref_high}{(' ' + unit) if unit else ''}"
                    if v_float > rh_float:
                        status = "HIGH"
                    elif v_float < rl_float:
                        status = "LOW"
                    else:
                        status = "NORMAL"
                elif op and bound is not None:
                    b_float = float(bound)
                    ref_str = f"{op} {bound}{(' ' + unit) if unit else ''}"
                    if op.startswith(">"):
                        status = "NORMAL" if v_float >= b_float else "LOW"
                    elif op.startswith("<"):
                        status = "NORMAL" if v_float <= b_float else "HIGH"
                elif explicit_flag in ("high", "elevated", "h", "critical", "abnormal"):
                    status = "HIGH"
                elif explicit_flag in ("low", "l"):
                    status = "LOW"
                elif explicit_flag == "normal":
                    status = "NORMAL"
            except (ValueError, TypeError):
                status = "UNKNOWN"

            key = (test.lower(), val_str, ref_str)
            if key in seen:
                continue
            seen.add(key)

            panels.append({
                "test_name": test,
                "measured_value": val_str,
                "unit": unit,
                "reference_range": ref_str,
                "abnormality_status": status,
                "raw_line": match.group(0).strip()
            })

        return panels

    @staticmethod
    def detect_missing_lab_values(text: str) -> List[Dict[str, Any]]:
        """
        Detects malformed or incomplete laboratory rows containing a reference range or unit
        but missing an actual measured patient numeric value (e.g., 'WBC: [4.5 - 11.0] High').
        """
        if not text:
            return []
        missing_rows: List[Dict[str, Any]] = []
        missing_pat = re.compile(
            r"(?:^|[\n•\-\*])\s*(?P<test>[A-Za-z][A-Za-z0-9\+\-\/\s]{1,30}?)\s*[:\t\|]\s*"
            r"(?P<unit>mg\/dL|mEq\/L|mmol\/L|g\/dL|10\*3\/uL|cells\/mcL|mIU\/L)?\s*"
            r"[\(\[]\s*\d+(?:\.\d+)?\s*[\-\–to]+\s*\d+(?:\.\d+)?[^\)\]]*[\)\]]",
            re.IGNORECASE | re.MULTILINE
        )
        for m in missing_pat.finditer(text):
            missing_rows.append({
                "test_name": m.group("test").strip(" :-•*\t"),
                "measured_value": None,
                "abnormality_status": "MISSING_VALUE",
                "raw_line": m.group(0).strip()
            })
        return missing_rows

    @staticmethod
    def normalize_lab_panels(text: str) -> str:
        """
        Normalizes lab test findings inline cleanly so NLP simplifiers never confuse
        healthy reference ranges with the patient's measured test result.
        """
        if not text:
            return text

        panels = DocumentService.parse_lab_panels(text)
        normalized = text
        for p in panels:
            raw = p["raw_line"]
            if "[LAB PANEL]" in raw:
                continue
            unit_str = f" {p['unit']}" if p["unit"] else ""
            rep = (
                f"• [LAB PANEL] {p['test_name']}: Measured Patient Value = {p['measured_value']}{unit_str} "
                f"(Reference Range: {p['reference_range']} | Status: {p['abnormality_status']})"
            )
            if raw in normalized:
                normalized = normalized.replace(raw, rep, 1)
        return normalized

    @staticmethod
    def reconstruct_reading_order(page) -> Dict[str, Any]:
        """
        Reconstructs column-aware reading order from a PyMuPDF page, preserving
        page number and bounding box coordinates for full source traceability.
        """
        page_num = getattr(page, "number", 0) + 1
        try:
            blocks = page.get_text("blocks")
            text_blocks = [b for b in blocks if b[6] == 0 and b[4].strip()]
            if not text_blocks:
                txt = page.get_text("text").strip()
                return {
                    "page_number": page_num,
                    "is_multi_column": False,
                    "text": txt,
                    "blocks": [{"text": txt, "bbox": [0, 0, page.rect.width, page.rect.height], "page_number": page_num}] if txt else []
                }

            page_width = page.rect.width
            midpoint = page_width / 2.0

            left_blocks = [b for b in text_blocks if b[2] <= (midpoint + 35)]
            right_blocks = [b for b in text_blocks if b[0] >= (midpoint - 35)]

            is_multi_column = (
                len(left_blocks) >= 2 and len(right_blocks) >= 2 and
                (len(left_blocks) + len(right_blocks)) >= (len(text_blocks) * 0.70)
            )

            if is_multi_column:
                left_sorted = sorted(left_blocks, key=lambda b: (b[1], b[0]))
                right_sorted = sorted(right_blocks, key=lambda b: (b[1], b[0]))
                spanning_blocks = [b for b in text_blocks if b not in left_blocks and b not in right_blocks]
                spanning_sorted = sorted(spanning_blocks, key=lambda b: b[1])

                min_col_y = min(
                    (left_sorted[0][1] if left_sorted else 9999),
                    (right_sorted[0][1] if right_sorted else 9999)
                )
                top_spanning = [b for b in spanning_sorted if b[1] < min_col_y]
                bottom_spanning = [b for b in spanning_sorted if b[1] >= min_col_y]
                ordered_blocks = top_spanning + left_sorted + right_sorted + bottom_spanning
            else:
                ordered_blocks = sorted(text_blocks, key=lambda b: (round(b[1] / 10) * 10, b[0]))

            structured_blocks = [
                {
                    "text": b[4].strip(),
                    "bbox": [round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2]), 1), round(float(b[3]), 1)],
                    "page_number": page_num
                }
                for b in ordered_blocks if b[4].strip()
            ]
            return {
                "page_number": page_num,
                "is_multi_column": is_multi_column,
                "text": "\n\n".join(b["text"] for b in structured_blocks),
                "blocks": structured_blocks
            }
        except Exception as e:
            logger.debug(f"Layout reading-order fallback: {e}")
            txt = page.get_text("text").strip()
            return {"page_number": page_num, "is_multi_column": False, "text": txt, "blocks": []}

    @staticmethod
    def extract_layout_aware_text(page) -> str:
        """Extracts column-ordered plain text from a PyMuPDF page."""
        return DocumentService.reconstruct_reading_order(page)["text"]

    @staticmethod
    def extract_pdf_tables(page) -> List[Dict[str, Any]]:
        """Extracts structured tables from a PDF page when tabular regions exist."""
        tables_out: List[Dict[str, Any]] = []
        page_num = getattr(page, "number", 0) + 1
        try:
            if hasattr(page, "find_tables"):
                finder = page.find_tables()
                for idx, tab in enumerate(finder.tables):
                    rows = tab.extract()
                    clean_rows = [
                        [str(cell).strip() if cell is not None else "" for cell in row]
                        for row in rows if any(c and str(c).strip() for c in row)
                    ]
                    if clean_rows:
                        tables_out.append({
                            "table_index": idx + 1,
                            "page_number": page_num,
                            "bbox": [round(float(x), 1) for x in tab.bbox],
                            "rows": clean_rows
                        })
        except Exception as e:
            logger.debug(f"PDF table extraction skipped: {e}")
        return tables_out

    @staticmethod
    def detect_document_sections(text: str) -> List[Dict[str, Any]]:
        """Detects clinical document sections (Diagnosis, Medications, Labs, Precautions, Follow-Up, History)."""
        if not text:
            return []

        section_headers = re.compile(
            r"(?im)^(diagnosis|diagnoses|assessment|impression|medications(?:\s+on\s+discharge)?|prescriptions|treatment\s+plan|laboratory(?:\s+evaluation|\s+results)?|comprehensive\s+metabolic\s+panel|precautions|red\s+flags|warnings|follow[- ]?up|dietary\s+instructions|hospital\s+course|history(?:\s+of\s+present\s+illness)?)\s*:\s*(.*)$"
        )
        sections: List[Dict[str, Any]] = []
        lines = text.splitlines()
        current_title = "General Clinical Narrative"
        current_lines: List[str] = []

        for line in lines:
            m = section_headers.match(line.strip())
            if m:
                if current_lines:
                    content = "\n".join(current_lines).strip()
                    if content:
                        sections.append({"section_title": current_title, "content": content})
                    current_lines = []
                current_title = m.group(1).strip().title()
                rest = m.group(2).strip()
                if rest:
                    current_lines.append(rest)
            else:
                current_lines.append(line)

        if current_lines:
            content = "\n".join(current_lines).strip()
            if content:
                sections.append({"section_title": current_title, "content": content})

        return sections

    @staticmethod
    def extract_from_pdf(content_bytes: bytes) -> List[Dict[str, Any]]:
        """
        Extracts digital layout-aware text and tables page-by-page.
        Falls back to computer-vision OCR when pages are scanned or contain unreadable glyphs.
        """
        pages = []
        try:
            pdf_doc = pymupdf.open(stream=content_bytes, filetype="pdf")
            if pdf_doc.is_encrypted:
                raise DocumentProcessingException("PDF is password-protected or encrypted. Please decrypt before uploading.")

            for page_idx in range(len(pdf_doc)):
                page = pdf_doc[page_idx]
                page_num = page_idx + 1
                layout_info = DocumentService.reconstruct_reading_order(page)
                tables = DocumentService.extract_pdf_tables(page)
                raw_text = layout_info["text"]
                cleaned_text = sanitize_medical_text(raw_text)
                cleaned_text = DocumentService.normalize_lab_panels(cleaned_text)

                alphanumeric_chars = sum(1 for c in cleaned_text if c.isalnum())
                has_text = len(cleaned_text.strip()) >= 5 and alphanumeric_chars >= 3
                has_replacement_boxes = any(ord(ch) in (0xFFFD, 0x25AF, 0x25A1, 0x25A0) or (0xE000 <= ord(ch) <= 0xF8FF) for ch in raw_text)

                if has_text and not has_replacement_boxes:
                    pages.append({
                        "page_number": page_num,
                        "text": cleaned_text,
                        "confidence": 100.0,
                        "is_ocr": False,
                        "is_multi_column": layout_info["is_multi_column"],
                        "blocks": layout_info["blocks"],
                        "tables": tables,
                        "lab_panels": DocumentService.parse_lab_panels(cleaned_text),
                        "sections": DocumentService.detect_document_sections(cleaned_text)
                    })
                else:
                    pix = page.get_pixmap(dpi=200)
                    img_bytes = pix.tobytes("png")
                    ocr_result = OCRService.extract_text_from_image(img_bytes)
                    ocr_text = sanitize_medical_text(ocr_result.get("text", ""))
                    ocr_text = DocumentService.normalize_lab_panels(ocr_text)

                    if ocr_text.strip():
                        final_text = ocr_text
                        conf = ocr_result.get("confidence", 85.0)
                        is_ocr = True
                    elif cleaned_text.strip():
                        final_text = cleaned_text
                        conf = 80.0
                        is_ocr = False
                    else:
                        final_text = "[Empty or unscannable page]"
                        conf = 0.0
                        is_ocr = True

                    pages.append({
                        "page_number": page_num,
                        "text": final_text,
                        "confidence": conf,
                        "is_ocr": is_ocr,
                        "ocr_meta": ocr_result.get("preprocessing_metadata"),
                        "lab_panels": DocumentService.parse_lab_panels(final_text),
                        "sections": DocumentService.detect_document_sections(final_text)
                    })
            pdf_doc.close()
        except DocumentProcessingException:
            raise
        except Exception as e:
            raise DocumentProcessingException(f"Failed to extract text from PDF: {str(e)}")

        if not pages or all(len(p.get("text", "").replace("[Empty or unscannable page]", "").strip()) == 0 for p in pages):
            raise DocumentProcessingException("Extracted document contains no readable text. Document may be blank or unreadable.")

        return pages

    @staticmethod
    def extract_from_docx(content_bytes: bytes) -> List[Dict[str, Any]]:
        """Extracts text paragraphs and tables from DOCX."""
        try:
            docx_file = io.BytesIO(content_bytes)
            doc = DocxReader(docx_file)
            paragraphs = []

            for p in doc.paragraphs:
                p_text = p.text.strip()
                if p_text:
                    paragraphs.append(p_text)

            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        paragraphs.append(row_text)

            full_text = "\n\n".join(paragraphs)
            cleaned = sanitize_medical_text(full_text)
            cleaned = DocumentService.normalize_lab_panels(cleaned)
            return [{
                "page_number": 1,
                "text": cleaned,
                "confidence": 100.0,
                "is_ocr": False,
                "lab_panels": DocumentService.parse_lab_panels(cleaned),
                "sections": DocumentService.detect_document_sections(cleaned)
            }]
        except Exception as e:
            raise DocumentProcessingException(f"Failed to extract text from DOCX: {str(e)}")

    @staticmethod
    def extract_from_txt(content_bytes: bytes, ext: str = "txt") -> List[Dict[str, Any]]:
        """Extracts text from TXT, CSV, TSV, RTF, JSON with encoding fallbacks."""
        encodings = ["utf-8", "latin-1", "ascii", "cp1252", "utf-16"]
        text = ""
        for enc in encodings:
            try:
                text = content_bytes.decode(enc)
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if not text:
            try:
                text = content_bytes.decode("utf-8", errors="replace")
            except Exception:
                pass

        if not text:
            raise DocumentProcessingException("Unable to decode text file. Ensure it contains valid readable characters.")

        if ext == "rtf":
            text = re.sub(r"\\[a-zA-Z0-9\-]+ ?|\{|\}", " ", text)
            text = re.sub(r"[ \t]+", " ", text).strip()

        cleaned = sanitize_medical_text(text)
        cleaned = DocumentService.normalize_lab_panels(cleaned)

        return [{
            "page_number": 1,
            "text": cleaned,
            "confidence": 100.0,
            "is_ocr": False,
            "lab_panels": DocumentService.parse_lab_panels(cleaned),
            "sections": DocumentService.detect_document_sections(cleaned)
        }]

    @classmethod
    def process_file_bytes(cls, filename: str, content_bytes: bytes) -> List[Dict[str, Any]]:
        """Main dispatcher for all image and document file formats."""
        safe_name, ext = validate_uploaded_file(filename, len(content_bytes), content_bytes)

        if ext == "pdf":
            return cls.extract_from_pdf(content_bytes)
        elif ext in ["docx", "doc"]:
            if content_bytes.startswith(b"PK"):
                return cls.extract_from_docx(content_bytes)
            try:
                return cls.extract_from_docx(content_bytes)
            except Exception:
                return cls.extract_from_txt(content_bytes, ext=ext)
        elif ext in ["txt", "csv", "tsv", "json", "rtf"]:
            return cls.extract_from_txt(content_bytes, ext=ext)
        elif ext in ["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "gif"]:
            ocr_result = OCRService.extract_text_from_image(content_bytes)
            raw_ocr = sanitize_medical_text(ocr_result["text"])
            norm_ocr = cls.normalize_lab_panels(raw_ocr)
            return [{
                "page_number": 1,
                "text": norm_ocr,
                "confidence": ocr_result.get("confidence", 0.0),
                "is_ocr": True,
                "ocr_meta": ocr_result.get("preprocessing_metadata"),
                "lab_panels": cls.parse_lab_panels(norm_ocr),
                "sections": cls.detect_document_sections(norm_ocr)
            }]
        else:
            raise DocumentProcessingException(f"Unsupported file format: {ext}")
