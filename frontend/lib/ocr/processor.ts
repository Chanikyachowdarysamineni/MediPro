'use client';

// Document processing — PDF text extraction (pdfjs-dist) and OCR (tesseract.js).
// All processing happens in the browser; no document content leaves the client
// until the user explicitly saves results to the database.

import type { Worker } from 'tesseract.js';

let pdfjsPromise: Promise<typeof import('pdfjs-dist')['getDocument']> | null = null;

async function getPdfjs() {
  if (!pdfjsPromise) {
    pdfjsPromise = (async () => {
      const pdfjs = await import('pdfjs-dist');
      // Use the CDN worker that matches the installed version.
      const workerUrl = `https://cdn.jsdelivr.net/npm/pdfjs-dist@${pdfjs.version}/build/pdf.worker.min.mjs`;
      pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;
      return pdfjs.getDocument;
    })();
  }
  const getDocument = await pdfjsPromise;
  return getDocument;
}

export interface ExtractedPage {
  pageNumber: number;
  text: string;
  confidence: number | null; // null for digital text (100% reliable), numeric for OCR
  isOcr: boolean;
}

// Extract text from a PDF file. Uses embedded text when available, falls back to
// rendering the page to a canvas and running OCR on image-only pages.
export async function extractPdf(
  file: File,
  onProgress?: (pageNum: number, totalPages: number, stage: string) => void
): Promise<ExtractedPage[]> {
  const getDocument = await getPdfjs();
  const arrayBuffer = await file.arrayBuffer();
  const pdf = await getDocument({ data: arrayBuffer }).promise;
  const pages: ExtractedPage[] = [];

  for (let i = 1; i <= pdf.numPages; i++) {
    onProgress?.(i, pdf.numPages, 'Extracting text');
    const page = await pdf.getPage(i);
    const textContent = await page.getTextContent();
    const text = textContent.items
      .map((item) => 'str' in item ? item.str : '')
      .join(' ')
      .replace(/\s+/g, ' ')
      .trim();

    if (text.length > 20) {
      pages.push({ pageNumber: i, text, confidence: null, isOcr: false });
    } else {
      // Image-only page — render and OCR
      onProgress?.(i, pdf.numPages, 'Running OCR on scanned page');
      const viewport = page.getViewport({ scale: 2 });
      const canvas = document.createElement('canvas');
      const context = canvas.getContext('2d');
      if (!context) continue;
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      await page.render({ canvasContext: context, canvas, viewport }).promise;
      const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'));
      if (!blob) continue;
      const ocrResult = await runOcr(blob, onProgress ? (s: string) => onProgress(i, pdf.numPages, s) : undefined);
      pages.push({ pageNumber: i, text: ocrResult.text, confidence: ocrResult.confidence, isOcr: true });
    }
  }

  return pages;
}

// Run OCR on an image blob using Tesseract.js.
export async function runOcr(
  image: Blob | File,
  onStage?: (stage: string) => void
): Promise<{ text: string; confidence: number }> {
  const { createWorker } = await import('tesseract.js');
  const worker: Worker = await createWorker('eng');
  try {
    onStage?.('Loading OCR engine');
    onStage?.('Extracting text');
    const imageUrl = image instanceof File ? URL.createObjectURL(image) : URL.createObjectURL(image);
    try {
      onStage?.('Extracting text');
      const { data } = await worker.recognize(imageUrl);
      return { text: data.text.trim(), confidence: Math.round(data.confidence ?? 0) };
    } finally {
      URL.revokeObjectURL(imageUrl);
    }
  } finally {
    await worker.terminate();
  }
}

// Extract text from a plain .txt file.
export function extractTxt(file: File): Promise<ExtractedPage[]> {
  return file.text().then(text => [{ pageNumber: 1, text: text.trim(), confidence: null, isOcr: false }]);
}

// Extract text from a .docx file (simple approach — reads as text and strips XML tags).
export async function extractDocx(file: File): Promise<ExtractedPage[]> {
  const text = await file.text();
  // DOCX is a zip; if we can't parse it properly, strip XML-like content.
  const cleaned = text.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
  return [{ pageNumber: 1, text: cleaned, confidence: null, isOcr: false }];
}

// Main entry point — dispatches based on file type.
export async function processFile(
  file: File,
  onProgress?: (pageNum: number, totalPages: number, stage: string) => void
): Promise<ExtractedPage[]> {
  const type = file.type;
  const name = file.name.toLowerCase();

  if (type === 'application/pdf' || name.endsWith('.pdf')) {
    return extractPdf(file, onProgress);
  }
  if (type === 'text/plain' || /\.(txt|csv|tsv|json|rtf|doc)$/i.test(name)) {
    return extractTxt(file);
  }
  if (name.endsWith('.docx') || type === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document') {
    return extractDocx(file);
  }
  if (type.startsWith('image/') || /\.(jpg|jpeg|png|webp|bmp|tiff|tif|gif)$/i.test(name)) {
    onProgress?.(1, 1, 'Running OCR');
    const result = await runOcr(file, (s) => onProgress?.(1, 1, s));
    return [{ pageNumber: 1, text: result.text, confidence: result.confidence, isOcr: true }];
  }
  throw new Error(`Unsupported file type: ${file.name}`);
}

export const ACCEPTED_TYPES = [
  'application/pdf',
  'text/plain',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'image/jpeg',
  'image/png',
  'image/jpg',
  'image/webp',
  'image/bmp',
  'image/tiff',
  'image/gif'
];

export const ACCEPTED_EXTENSIONS = '.pdf,.docx,.doc,.txt,.rtf,.csv,.tsv,.json,.jpg,.jpeg,.png,.webp,.bmp,.tiff,.tif,.gif';

export const MAX_FILE_SIZE = 25 * 1024 * 1024; // 25 MB
