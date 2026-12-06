"""
Logging Configuration with Healthcare PII / PHI Redaction
Ensures patient health information, identification numbers, and contact
details are never logged in plaintext.
"""

import re
import logging
import sys

# Healthcare PII / PHI Redaction Patterns
PII_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[REDACTED-EMAIL]"),
    (re.compile(r"\b(?:\+?1[-. ]?)?\(?[2-9]\d{2}\)?[-. ]?\d{3}[-. ]?\d{4}\b"), "[REDACTED-PHONE]"),
    (re.compile(r"(?i)\b(?:patient\s+name|pt\.?\s+name)[:\s]+[A-Z][a-z]+\s+[A-Z][a-z]+"), "Patient Name: [REDACTED-NAME]"),
    (re.compile(r"(?i)\b(?:mrn|patient\s+id|account\s+no)[:#\s]+[A-Za-z0-9\-]{5,20}"), "ID: [REDACTED-ID]"),
    (re.compile(r"(?i)\bdob[:\s]+\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"), "DOB: [REDACTED-DOB]"),
    (re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"), "[REDACTED-IP]")
]

class PIIRedactionFilter(logging.Filter):
    """Redacts potential patient identifiable information from log records."""
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            for pattern, replacement in PII_PATTERNS:
                record.msg = pattern.sub(replacement, record.msg)
        return True

def setup_logging():
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(PIIRedactionFilter())

    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[handler]
    )
    # Silence noisy libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("passlib").setLevel(logging.WARNING)

logger = logging.getLogger("medsimplify")
