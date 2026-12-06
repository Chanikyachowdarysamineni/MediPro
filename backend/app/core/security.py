"""
Security and Input Validation Module
Implements file validation, prompt-injection defense, and medical text safety guards.
"""

import os
import re
from typing import Tuple
from backend.app.config import settings
from backend.app.core.exceptions import FileValidationException

# Dangerous prompt-injection / instruction-override patterns
SUSPICIOUS_PATTERNS = [
    r"(?i)\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b",
    r"(?i)\bsystem\s+prompt\b",
    r"(?i)\byou\s+are\s+now\s+a\b",
    r"(?i)\bdo\s+not\s+follow\b",
    r"(?i)\badmin\s+override\b",
    r"(?i)\bdrop\s+table\b",
    r"(?i)<\s*script[^>]*>",
]

def sanitize_filename(filename: str) -> str:
    """Strip dangerous characters and directory traversals."""
    base = os.path.basename(filename)
    clean = re.sub(r'[^a-zA-Z0-9_.-]', '_', base)
    return clean or "unnamed_document"

def validate_uploaded_file(filename: str, file_size: int, content_bytes: bytes = None) -> Tuple[str, str]:
    """Validate extension, size, and header magic numbers."""
    if file_size > settings.MAX_UPLOAD_SIZE:
        max_mb = settings.MAX_UPLOAD_SIZE // (1024 * 1024)
        raise FileValidationException(f"File size exceeds limit of {max_mb} MB.")

    ext = filename.lower().split('.')[-1] if '.' in filename else ''
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise FileValidationException(
            f"Unsupported file extension '.{ext}'. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}"
        )

    # Basic magic number checks if content bytes available
    if content_bytes and len(content_bytes) >= 4:
        if ext == "pdf" and b"%PDF" not in content_bytes[:1024]:
            raise FileValidationException("Invalid PDF format header.")
        elif ext == "png" and not content_bytes.startswith(b"\x89PNG"):
            raise FileValidationException("Invalid PNG format header.")
        elif ext in ["jpg", "jpeg"] and not content_bytes.startswith(b"\xff\xd8"):
            raise FileValidationException("Invalid JPEG format header.")
        elif ext == "docx" and not content_bytes.startswith(b"PK"):
            raise FileValidationException("Invalid DOCX format header.")
        elif ext == "bmp" and not content_bytes.startswith(b"BM"):
            raise FileValidationException("Invalid BMP format header.")
        elif ext == "gif" and not content_bytes.startswith(b"GIF8"):
            raise FileValidationException("Invalid GIF format header.")
        elif ext in ["tiff", "tif"] and not (content_bytes.startswith(b"II*\x00") or content_bytes.startswith(b"MM\x00*")):
            raise FileValidationException("Invalid TIFF format header.")
        elif ext == "webp" and not (content_bytes.startswith(b"RIFF") and b"WEBP" in content_bytes[:16]):
            raise FileValidationException("Invalid WEBP format header.")

    safe_name = sanitize_filename(filename)
    return safe_name, ext

def normalize_pua_characters(text: str) -> str:
    """
    Normalize characters in the Unicode Private Use Area (PUA) often produced
    by PDF font encoders (e.g. WinAnsi/Symbol mapped to 0xF020..0xF0FF or 0xF720..0xF7FF).
    Subtracting the offset restores standard readable ASCII/Latin-1 glyphs.
    Unmapped PUA codes and control glyphs that render as empty boxes/tofu are stripped.
    """
    if not text:
        return ""
    normalized = []
    for c in text:
        code = ord(c)
        if 0xF020 <= code <= 0xF0FF:
            normalized.append(chr(code - 0xF000))
        elif 0xF720 <= code <= 0xF7FF:
            normalized.append(chr(code - 0xF700))
        elif 0xE000 <= code <= 0xF8FF:
            # Drop unmapped PUA characters that cause square boxes in UI
            continue
        elif code in (0x200B, 0xFEFF, 0xFFFD):
            continue
        elif code < 32 and code not in (9, 10, 13):
            continue
        else:
            normalized.append(c)
    return "".join(normalized)

def sanitize_medical_text(text: str) -> str:
    """
    Remove prompt injection indicators, normalize PUA font codes, and strip null bytes,
    preserving medical punctuation, dosages, and numbers.
    """
    if not text:
        return ""

    cleaned = text.replace('\x00', '')
    
    # Normalize Unicode Private Use Area characters from PDF symbol encodings
    cleaned = normalize_pua_characters(cleaned)

    # Neutralize prompt injection attempts
    for pat in SUSPICIOUS_PATTERNS:
        cleaned = re.sub(pat, "[FILTERED_INSTRUCTION]", cleaned)

    return cleaned.strip()

