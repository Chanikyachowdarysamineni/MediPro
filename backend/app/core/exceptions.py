"""
Custom Exceptions for Medical NLP Backend
"""

from fastapi import HTTPException, status

class MedicalBackendException(Exception):
    def __init__(self, message: str, status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR, details: dict = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or {}

class DocumentProcessingException(MedicalBackendException):
    def __init__(self, message: str, details: dict = None):
        super().__init__(message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, details=details)

class FileValidationException(MedicalBackendException):
    def __init__(self, message: str, details: dict = None):
        super().__init__(message, status_code=status.HTTP_400_BAD_REQUEST, details=details)

class TerminologyException(MedicalBackendException):
    def __init__(self, message: str, details: dict = None):
        super().__init__(message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, details=details)

class SimplificationException(MedicalBackendException):
    def __init__(self, message: str, details: dict = None):
        super().__init__(message, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, details=details)

class VerificationException(MedicalBackendException):
    def __init__(self, message: str, details: dict = None):
        super().__init__(message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, details=details)

class ModelInferenceException(MedicalBackendException):
    def __init__(self, message: str, details: dict = None):
        super().__init__(message, status_code=status.HTTP_503_SERVICE_UNAVAILABLE, details=details)

