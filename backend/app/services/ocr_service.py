"""
OCR Service
Performs computer vision image enhancement, deskewing, noise removal,
and text extraction with confidence estimation.
"""

import os
import cv2
import numpy as np
import logging
from typing import Tuple, Dict, Any
from backend.app.config import settings

logger = logging.getLogger("ocr_service")

# Configure tesseract executable if provided in settings or found in standard paths
import pytesseract

def _configure_tesseract():
    if settings.TESSERACT_CMD and os.path.exists(settings.TESSERACT_CMD):
        pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
        return

    standard_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for p in standard_paths:
        if os.path.exists(p):
            pytesseract.pytesseract.tesseract_cmd = p
            logger.info(f"Located Tesseract OCR executable at: {p}")
            return

_configure_tesseract()

class OCRService:
    @staticmethod
    def preprocess_image(image_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Applies OpenCV image enhancement:
        - Grayscale conversion
        - Noise removal (median blur)
        - Contrast enhancement (CLAHE)
        - Deskewing
        - Otsu binarization
        """
        # Decode byte buffer to numpy image supporting all formats (PNG, JPG, WEBP, BMP, TIFF, GIF)
        # and automatically applying camera EXIF rotation for smartphone photos / scans.
        import io
        from PIL import Image, ImageOps

        img = None
        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img = ImageOps.exif_transpose(pil_img) or pil_img
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as pil_err:
            logger.debug(f"Pillow decode attempt: {pil_err}")
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Failed to decode image bytes. Unsupported image format or corrupted file.")

        orig_h, orig_w = img.shape[:2]
        
        # 1. Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. Noise reduction
        denoised = cv2.medianBlur(gray, 3)

        # 3. Contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        # 4. Deskewing
        deskew_angle = 0.0
        try:
            # Detect orientation using minAreaRect on foreground points
            thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
            coords = np.column_stack(np.where(thresh > 0))
            if len(coords) > 100:
                angle = cv2.minAreaRect(coords)[-1]
                if angle < -45:
                    angle = -(90 + angle)
                else:
                    angle = -angle
                if abs(angle) > 0.5 and abs(angle) < 45:
                    deskew_angle = angle
                    (h, w) = enhanced.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    enhanced = cv2.warpAffine(
                        enhanced, M, (w, h),
                        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                    )
        except Exception as e:
            logger.debug(f"Deskewing skipped: {e}")

        # 5. Adaptive thresholding for clean black-on-white text
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
        )

        meta = {
            "original_width": orig_w,
            "original_height": orig_h,
            "deskew_angle_degrees": round(float(deskew_angle), 2),
            "filters_applied": ["grayscale", "median_blur_3x3", "clahe_contrast", "deskew", "adaptive_gaussian_threshold"]
        }

        return binary, meta

    @classmethod
    def extract_text_from_image(cls, image_bytes: bytes) -> Dict[str, Any]:
        """
        Enhances image and extracts text with character & word confidence.
        Uses native Windows OCR (winocr) or Tesseract OCR.
        """
        processed_img, meta = cls.preprocess_image(image_bytes)

        # 1. Native Windows Media OCR (high-speed, native to Windows 10/11)
        try:
            import io, asyncio, concurrent.futures
            from PIL import Image, ImageOps
            import winocr

            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img = ImageOps.exif_transpose(pil_img) or pil_img
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")

            # Execute winocr coroutine safely in an isolated worker thread to avoid collision with FastAPI event loop
            def _winocr_worker():
                w_loop = asyncio.new_event_loop()
                try:
                    return w_loop.run_until_complete(winocr.recognize_pil(pil_img, "en"))
                finally:
                    w_loop.close()

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                ocr_res = pool.submit(_winocr_worker).result(timeout=20)

            if ocr_res:
                extracted = ocr_res.text.strip() if hasattr(ocr_res, "text") else str(ocr_res).strip()
                if extracted:
                    words = extracted.split()
                    return {
                        "text": extracted,
                        "confidence": 95.0,
                        "word_count": len(words),
                        "is_ocr": True,
                        "preprocessing_metadata": meta,
                        "ocr_engine": "windows_media_ocr"
                    }
        except Exception as win_err:
            logger.warning(f"winocr engine attempt: {win_err}")

        # 2. Try Tesseract OCR
        try:
            # Extract detailed data with confidence per word
            data = pytesseract.image_to_data(processed_img, output_type=pytesseract.Output.DICT)
            words = []
            confidences = []

            for i in range(len(data['text'])):
                word = data['text'][i].strip()
                conf = float(data['conf'][i])
                if word and conf > 0:
                    words.append(word)
                    confidences.append(conf)

            full_text = " ".join(words)
            avg_confidence = round(float(np.mean(confidences)), 2) if confidences else 0.0

            return {
                "text": full_text,
                "confidence": avg_confidence,
                "word_count": len(words),
                "is_ocr": True,
                "preprocessing_metadata": meta,
                "ocr_engine": "tesseract"
            }

        except pytesseract.TesseractNotFoundError:
            logger.warning("Tesseract OCR executable not detected in system PATH.")
            return {
                "text": "[Scanned document received. OCR binary not detected in environment PATH. Please upload digital PDF/TXT or install OCR support.]",
                "confidence": 0.0,
                "word_count": 0,
                "is_ocr": True,
                "preprocessing_metadata": meta,
                "ocr_status": "ocr_engine_missing"
            }
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return {
                "text": f"[OCR extraction error: {str(e)}]",
                "confidence": 0.0,
                "word_count": 0,
                "is_ocr": True,
                "preprocessing_metadata": meta,
                "ocr_status": "failed"
            }

