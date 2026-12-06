'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import { useSearchParams } from 'next/navigation';
import {
  Microscope, Loader2, Copy, Download, RefreshCw, BookOpen,
  AlertTriangle, Info, ShieldCheck, FileText, ChevronLeft, ChevronRight,
  StickyNote, Play, Pause, Square, Volume2, Shield, CheckCircle, Database, Globe, Trash2, Sparkles,
  Search, ExternalLink, UploadCloud, FileUp, Plus, FileCheck2, Zap, Eye, FileEdit, X, Brain
} from 'lucide-react';
import { AppShell } from '@/components/layout/app-shell';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Textarea } from '@/components/ui/textarea';
import {
  DropdownMenu, DropdownMenuTrigger, DropdownMenuContent, DropdownMenuItem
} from '@/components/ui/dropdown-menu';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Separator } from '@/components/ui/separator';
import { supabase } from '@/lib/supabase/client';
import {
  apiClient,
  type WordTokensResponse,
  type PureSummaryResponse,
  type ExplainabilityResponse,
  type AcronymDisambiguateResponse,
  type LayoutAnalysisResponse
} from '@/lib/api-client';
import { useAuth } from '@/lib/auth-context';
import { simplifyText, simplifyTextAsync } from '@/lib/medical/simplifier';
import { verifyClinicalFidelity, verifyClinicalFidelityAsync, computeClinicalPreservationScore, type Finding } from '@/lib/medical/verification';
import { computeReadability, computeMedicalComplexityScore, computeComplexityReduction } from '@/lib/medical/readability';
import { WordInspector } from '@/components/medical/word-inspector';
import { PureSummaryCard } from '@/components/medical/pure-summary-card';
import { ExplainabilityLabsPanel } from '@/components/medical/explainability-labs-panel';
import type { DocumentRecord, DocumentPage } from '@/lib/types';
import { cn } from '@/lib/utils';
import { toast } from 'sonner';

interface SimplificationResult {
  simplified: string;
  findings: Finding[];
  readability: ReturnType<typeof computeReadability>;
  originalReadability: ReturnType<typeof computeReadability>;
  originalComplexity: number;
  simplifiedComplexity: number;
  complexityReduction: number;
  clinicalPreservation: ReturnType<typeof computeClinicalPreservationScore>;
  dimensionScores?: Record<string, number>;
  repairStatus?: string;
  requiresHumanReview?: boolean;
  verificationDisclaimer?: string;
  termCount: number;
}

const CLINICAL_PRESETS = [
  {
    title: 'Cardiology Discharge (CHF)',
    badge: 'Discharge Summary',
    desc: 'Congestive Heart Failure, Lisinopril 20mg, Lasix 40mg, fluid restriction',
    text: `DISCHARGE SUMMARY
Patient: 68-year-old male admitted for acute decompensated heart failure with volume overload.
Diagnosis: Congestive Heart Failure (NYHA Class III), essential hypertension, secondary bilateral lower extremity edema.
Hospital Course: Patient treated with intravenous furosemide with good diuresis. Symptoms of orthopnea and paroxysmal nocturnal dyspnea resolved. Patient denies chest pain, palpitations, or syncope.
Medications on Discharge:
1. Lisinopril 20mg PO once daily in the morning with water.
2. Furosemide (Lasix) 40mg PO twice daily (morning and 2 PM).
3. Metoprolol succinate 50mg PO once daily with food.
Precautions: Patient denies shortness of breath at rest. Advised to weigh daily in the morning. If weight increases by more than 3 lbs in 24 hours or 5 lbs in one week, contact clinic immediately.
Follow-Up: Cardiology clinic appointment in 10 days.`
  },
  {
    title: 'Pediatric Otitis & Lab Panel',
    badge: 'Infection + Labs',
    desc: 'Acute Otitis Media, High Fever, Amoxicillin, CBC Panel',
    text: `PEDIATRIC CLINICAL NOTE
Patient: 5-year-old female presenting with acute right otalgia, high fever (102.4°F), and irritability for 48 hours.
Diagnosis: Acute otitis media, right ear, with purulent effusion. Pharyngitis ruled out.
Laboratory Evaluation:
• WBC: 14.8 10*3/uL [4.5 - 11.0] High
• Hemoglobin: 12.4 g/dL [11.5 - 14.5] Normal
• Platelets: 280 K/uL [150 - 400] Normal
Treatment Plan:
1. Amoxicillin oral suspension 400mg/5mL: Give 5mL (400mg) PO twice daily with meals for 10 days. Complete full course.
2. Acetaminophen 160mg/5mL: Give 5mL every 4 to 6 hours as needed for fever above 101°F.
Precautions: Patient denies vomiting, neck stiffness, or lethargy. Return to ER if child develops difficulty breathing, persistent vomiting, or rash.`
  },
  {
    title: 'Renal & Metabolic Panel (Type 2 DM)',
    badge: 'Endocrinology',
    desc: 'Hyperglycemia, Chronic Kidney Disease Stage 3, Metformin, Renal Panel',
    text: `ENDOCRINOLOGY CLINICAL REPORT
Patient: 61-year-old female with long-standing Type 2 Diabetes Mellitus and stage 3 chronic kidney disease.
Assessment: Uncontrolled hyperglycemia, microalbuminuria, mild hyperkalemia. Patient denies hypoglycemic symptoms, diaphoresis, or tremors.
Comprehensive Metabolic Panel:
• Fasting Glucose: 184 mg/dL [70 - 99] High
• Potassium: 5.4 mEq/L [3.5 - 5.0] High
• Serum Creatinine: 1.8 mg/dL [0.6 - 1.2] High
• eGFR: 38 mL/min/1.73m2 [> 60] Low
Prescriptions & Management:
1. Glipizide 5mg PO once daily 30 minutes before breakfast.
2. Hold Metformin due to eGFR < 45 mL/min to prevent lactic acidosis.
3. Atorvastatin 20mg PO once daily at bedtime.
Dietary Instructions: Strictly restrict dietary potassium and maintain low-sodium diet (< 2000mg daily). Re-check renal function in 2 weeks.`
  }
];

export default function AnalyzePage() {
  return (
    <AppShell>
      <div className="mx-auto max-w-7xl px-6 py-8">
        <div className="mb-6">
          <h1 className="text-2xl font-bold tracking-tight">Document Analyzer</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Compare the original document with the simplified explanation and clinical verification results.
          </p>
        </div>
        <AnalyzeContent />
      </div>
    </AppShell>
  );
}

function AnalyzeContent() {
  const { user } = useAuth();
  const searchParams = useSearchParams();
  const docId = searchParams.get('doc');
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(docId);
  const [pages, setPages] = useState<DocumentPage[]>([]);
  const [currentPage, setCurrentPage] = useState(0);
  const [editedText, setEditedText] = useState('');
  const [result, setResult] = useState<SimplificationResult | null>(null);
  const [simplifying, setSimplifying] = useState(false);
  const [simplificationId, setSimplificationId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  // Real-world clinical features state
  const [audienceLevel, setAudienceLevel] = useState<'grade_5' | 'grade_8' | 'caregiver'>('grade_8');
  const [language, setLanguage] = useState<string>('en');
  const [phiDeidentified, setPhiDeidentified] = useState<boolean>(false);
  const [phiCount, setPhiCount] = useState<number>(0);
  const [originalRawText, setOriginalRawText] = useState<string>('');
  const [isPlayingAudio, setIsPlayingAudio] = useState<boolean>(false);
  const [speechRate, setSpeechRate] = useState<number>(1.0);
  const [clinicianSigned, setClinicianSigned] = useState<boolean>(false);
  const [clearingHistory, setClearingHistory] = useState(false);

  // Word-by-word token analyzer, Pure summary, XAI, Acronyms, Labs, Evaluation & PHI Preview state
  const [wordAnalysis, setWordAnalysis] = useState<WordTokensResponse | null>(null);
  const [loadingWords, setLoadingWords] = useState(false);
  const [pureSummary, setPureSummary] = useState<PureSummaryResponse | null>(null);
  const [loadingPureSummary, setLoadingPureSummary] = useState(false);
  const [explainability, setExplainability] = useState<ExplainabilityResponse | null>(null);
  const [acronymData, setAcronymData] = useState<AcronymDisambiguateResponse | null>(null);
  const [layoutData, setLayoutData] = useState<LayoutAnalysisResponse | null>(null);
  const [evalReport, setEvalReport] = useState<any | null>(null);
  const [loadingDeepAnalysis, setLoadingDeepAnalysis] = useState(false);
  const [phiDetails, setPhiDetails] = useState<{ entities: Array<{ category: string; value: string }>; notice?: string } | null>(null);
  const [repairingDraft, setRepairingDraft] = useState(false);
  const [activeAnalysisTab, setActiveAnalysisTab] = useState<string>('pure');
  const [highlightedWord, setHighlightedWord] = useState<string | null>(null);
  const [streamedText, setStreamedText] = useState<string>('');
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [inspectorMode, setInspectorMode] = useState<'edit' | 'inspect'>('inspect');

  function renderHighlightedText(text: string, term?: string | null) {
    if (!text) return '';
    if (!term || !term.trim()) return text;
    const escaped = term.trim().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const regex = new RegExp(`(\\b${escaped}\\b)`, 'gi');
    const parts = text.split(regex);
    return parts.map((part, i) => {
      if (regex.test(part)) {
        return (
          <mark
            key={i}
            className="bg-amber-300/90 dark:bg-amber-500/50 text-amber-950 dark:text-amber-100 font-semibold px-1 py-0.5 rounded shadow-xs border border-amber-400 dark:border-amber-600 animate-pulse transition-all"
          >
            {part}
          </mark>
        );
      }
      return part;
    });
  }

  function renderInteractiveDoctorText(text: string, tokens?: any[], activeWord?: string | null) {
    if (!text) return <span className="text-muted-foreground italic">No document text loaded.</span>;
    if (!tokens || tokens.length === 0) {
      return renderHighlightedText(text, activeWord);
    }
    return (
      <div className="flex flex-wrap gap-1 leading-relaxed items-center">
        {tokens.map((tok, idx) => {
          const isMatch = activeWord && tok.word.toLowerCase() === activeWord.toLowerCase();
          if (tok.is_medical || tok.is_critical_fact) {
            return (
              <span
                key={idx}
                onClick={() => setHighlightedWord(tok.word.toLowerCase() === (activeWord || '').toLowerCase() ? null : tok.word)}
                onMouseEnter={() => setHighlightedWord(tok.word)}
                className={cn(
                  "cursor-pointer px-1 py-0.5 rounded text-xs transition-all border font-medium select-none",
                  isMatch
                    ? "bg-amber-300 text-amber-950 border-amber-500 font-bold shadow-sm scale-105"
                    : tok.category === "medication"
                    ? "bg-blue-50 text-blue-700 border-blue-200 dark:bg-blue-950/60 dark:text-blue-300 hover:bg-blue-100"
                    : tok.category === "dosage"
                    ? "bg-purple-50 text-purple-700 border-purple-200 dark:bg-purple-950/60 dark:text-purple-300 hover:bg-purple-100"
                    : tok.category === "disease"
                    ? "bg-rose-50 text-rose-700 border-rose-200 dark:bg-rose-950/60 dark:text-rose-300 hover:bg-rose-100"
                    : "bg-emerald-50 text-emerald-700 border-emerald-200 dark:bg-emerald-950/60 dark:text-emerald-300 hover:bg-emerald-100"
                )}
                title={`${(tok.category || 'term').toUpperCase()}: ${tok.plain_language || tok.definition || 'Clinical Entity'} (Hover/Click to inspect)`}
              >
                {tok.word}
              </span>
            );
          }
          return <span key={idx} className="text-xs">{tok.word} </span>;
        })}
      </div>
    );
  }

  // Universal Ingestion state
  const [uploadingFile, setUploadingFile] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const lastUploadedDocIdRef = useRef<string | null>(null);

  async function handleFileUpload(file: File) {
    if (!file) return;
    setUploadingFile(true);
    setUploadProgress(`Uploading ${file.name}…`);
    try {
      const docRes = await apiClient.uploadDocument(file, user?.id);
      if (!docRes || !docRes.id) throw new Error('Upload failed — no document ID returned');

      lastUploadedDocIdRef.current = docRes.id;
      setUploadProgress('Extracting multi-column text & layout-aware OCR…');
      const extRes = await apiClient.extractDocument(docRes.id);

      const newDoc: DocumentRecord = {
        id: docRes.id,
        user_id: user?.id || 'local-user',
        filename: file.name,
        file_type: file.type || 'application/octet-stream',
        file_size: file.size,
        source: 'upload',
        status: 'completed',
        page_count: 1,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      };

      setDocuments(prev => [newDoc, ...prev]);
      setSelectedDocId(docRes.id);

      if (extRes && extRes.pages && extRes.pages.length > 0) {
        const pageList = extRes.pages.map((p: any) => ({
          id: p.id,
          document_id: docRes.id,
          page_number: p.page_number,
          extracted_text: p.extracted_text,
          text_corrected: p.text_corrected,
          ocr_confidence: p.ocr_confidence,
          ocr_status: p.ocr_status,
          created_at: p.created_at
        }));
        setPages(pageList);
        setCurrentPage(0);
        const text = pageList[0].text_corrected ?? pageList[0].extracted_text ?? '';
        setEditedText(text);
        setUploadProgress('Normalizing lab values & running clinical simplification…');
        runSimplification(text);
      } else {
        toast.info('Document uploaded. You can paste or type text to analyze.');
      }
      toast.success(`"${file.name}" ingested and analyzed successfully`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'File upload failed');
    } finally {
      setUploadingFile(false);
      setUploadProgress(null);
    }
  }

  function handleReplaceWordInText(originalWord: string, replacement: string) {
    const escaped = originalWord.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const pattern = new RegExp(`\\b${escaped}\\b`, 'gi');
    if (!pattern.test(editedText)) {
      toast.error(`"${originalWord}" not found in current document text.`);
      return;
    }
    const updated = editedText.replace(pattern, replacement);
    setEditedText(updated);
    toast.success(`Replaced "${originalWord}" with "${replacement}" in document text.`);
  }

  async function handleClearAllHistory() {
    if (!window.confirm('Are you sure you want to clear all document history? This will delete all uploaded documents, extracted pages, simplifications, and reports from the database.')) {
      return;
    }
    setClearingHistory(true);
    try {
      const res = await apiClient.clearDocumentHistory();
      setDocuments([]);
      setSelectedDocId(null);
      setPages([]);
      setCurrentPage(0);
      setEditedText('');
      setResult(null);
      setSimplificationId(null);
      setWordAnalysis(null);
      setPureSummary(null);
      toast.success(res.message || 'All history cleared successfully');
    } catch (err) {
      toast.error('Failed to clear history: ' + (err instanceof Error ? err.message : String(err)));
    } finally {
      setClearingHistory(false);
    }
  }

  useEffect(() => {
    async function loadDocs() {
      try {
        const backendDocs = await apiClient.getDocumentHistory(50);
        if (backendDocs && backendDocs.length > 0) {
          setDocuments(backendDocs as DocumentRecord[]);
          setLoading(false);
          return;
        }
      } catch (err) {
        console.warn('Backend documents history failed, falling back to Supabase:', err);
      }
      const { data } = await supabase
        .from('documents')
        .select('*')
        .eq('status', 'completed')
        .order('created_at', { ascending: false });
      setDocuments((data as DocumentRecord[]) ?? []);
      setLoading(false);
    }
    loadDocs();
  }, []);

  useEffect(() => {
    if (!selectedDocId || selectedDocId.startsWith('preset-')) return;
    if (lastUploadedDocIdRef.current === selectedDocId) {
      lastUploadedDocIdRef.current = null;
      return;
    }
    const docId = selectedDocId;
    async function loadPages() {
      let firstPageText = '';
      try {
        const docDetail = await apiClient.getDocumentById(docId);
        if (docDetail && docDetail.pages && docDetail.pages.length > 0) {
          const pageList = docDetail.pages.map((p: any) => ({
            id: p.id,
            document_id: selectedDocId,
            page_number: p.page_number,
            extracted_text: p.extracted_text,
            text_corrected: p.text_corrected,
            ocr_confidence: p.ocr_confidence,
            ocr_status: p.ocr_status,
            created_at: p.created_at
          }));
          setPages(pageList as DocumentPage[]);
          setCurrentPage(0);
          firstPageText = pageList[0].text_corrected ?? pageList[0].extracted_text ?? '';
          setEditedText(firstPageText);
        }
      } catch (err) {
        console.warn('Backend getDocumentById failed, checking Supabase:', err);
      }

      if (!firstPageText) {
        const { data } = await supabase
          .from('document_pages')
          .select('*')
          .eq('document_id', selectedDocId)
          .order('page_number', { ascending: true });
        const pageData = (data as DocumentPage[]) ?? [];
        setPages(pageData);
        if (pageData.length > 0) {
          setCurrentPage(0);
          firstPageText = pageData[0].text_corrected ?? pageData[0].extracted_text ?? '';
          setEditedText(firstPageText);
        }
      }

      let hasExisting = false;
      // Check if simplification already exists for this document
      try {
        const existingSimp = await apiClient.getSimplificationByDocumentId(docId);
        if (existingSimp && existingSimp.simplified_text) {
          hasExisting = true;
          setSimplificationId(existingSimp.id);
          const simplified = existingSimp.simplified_text;
          const origText = existingSimp.original_text || firstPageText;
          const detectedTerms = existingSimp.detected_terms || [];
          const findings = existingSimp.findings || [];
          const readability = computeReadability(simplified, detectedTerms.length);
          const originalReadability = computeReadability(origText, detectMedicalTermCount(origText));
          const originalComplexity = computeMedicalComplexityScore(origText, detectMedicalTermCount(origText));
          const simplifiedComplexity = computeMedicalComplexityScore(simplified, detectedTerms.length);
          const clinicalPreservation = computeClinicalPreservationScore(origText, simplified);

          setResult({
            simplified,
            findings,
            readability,
            originalReadability,
            originalComplexity,
            simplifiedComplexity,
            complexityReduction: computeComplexityReduction(originalComplexity, simplifiedComplexity),
            clinicalPreservation,
            termCount: detectedTerms.length,
          });
        }
      } catch (e) {
        hasExisting = false;
      }

      // Auto-trigger simplification if no existing record and text is present
      if (!hasExisting && firstPageText && firstPageText.trim().length > 10) {
        runSimplification(firstPageText);
      }
    }
    loadPages();
  }, [selectedDocId]);

  const runSimplification = useCallback(async (
    textToSimplify?: string,
    overrideAudience?: 'grade_5' | 'grade_8' | 'caregiver',
    overrideLang?: string
  ) => {
    const targetText = textToSimplify || editedText;
    if (!targetText || !selectedDocId) return;
    const targetAudience = overrideAudience || audienceLevel;
    const targetLang = overrideLang || language;
    setSimplifying(true);
    setIsStreaming(true);
    setStreamedText('');
    try {
      let finalSimplified = '';
      let detectedTerms: any[] = [];
      let backendSimpId: string | undefined = undefined;

      try {
        await apiClient.streamSimplification(targetText, {
          documentId: selectedDocId,
          userId: user?.id,
          audienceLevel: targetAudience,
          language: targetLang,
          onToken: (_token, accumulated) => {
            setStreamedText(accumulated);
          },
          onComplete: (data) => {
            finalSimplified = data.fullText;
            detectedTerms = data.detectedTerms;
            backendSimpId = data.id;
          },
          onError: (streamErr) => {
            console.warn('Streaming failed, falling back to batch:', streamErr);
          }
        });
      } catch (streamEx) {
        console.warn('Streaming error:', streamEx);
      }

      // If streaming did not complete or was interrupted, fall back to batch
      if (!finalSimplified) {
        const batchRes = await simplifyTextAsync(
          targetText,
          selectedDocId,
          user?.id,
          targetAudience,
          targetLang
        );
        finalSimplified = batchRes.simplified;
        detectedTerms = batchRes.detectedTerms as any[];
        backendSimpId = batchRes.simplificationId;
      }

      setIsStreaming(false);

      const verRes = await verifyClinicalFidelityAsync(targetText, finalSimplified, backendSimpId);
      const { findings, preservationScore, totalFacts, preservedFacts, dimensionScores, repairStatus, requiresHumanReview, verificationDisclaimer } = verRes;
      const readability = computeReadability(finalSimplified, detectedTerms.length);
      const originalReadability = computeReadability(targetText, detectMedicalTermCount(targetText));
      const originalComplexity = computeMedicalComplexityScore(targetText, detectMedicalTermCount(targetText));
      const simplifiedComplexity = computeMedicalComplexityScore(finalSimplified, detectedTerms.length);
      const clinicalPreservation = (typeof preservationScore === 'number'
        ? {
            score: preservationScore,
            totalFacts: totalFacts || 0,
            preservedFacts: preservedFacts || 0,
            missingFacts: Math.max(0, (totalFacts || 0) - (preservedFacts || 0))
          }
        : computeClinicalPreservationScore(targetText, finalSimplified)) as ReturnType<typeof computeClinicalPreservationScore>;

      if (backendSimpId) {
        setSimplificationId(backendSimpId);
      }

      // Mirror to Supabase if available without blocking UI
      try {
        const { data: simpData } = await supabase
          .from('simplifications')
          .insert({
            document_id: selectedDocId,
            original_text: targetText,
            simplified_text: finalSimplified,
          })
          .select()
          .single();
        if (simpData && !backendSimpId) {
          setSimplificationId(simpData.id);
        }
      } catch (err) {
        // Safe to ignore: backend has already persisted
      }

      setResult({
        simplified: finalSimplified,
        findings,
        readability,
        originalReadability,
        originalComplexity,
        simplifiedComplexity,
        complexityReduction: computeComplexityReduction(originalComplexity, simplifiedComplexity),
        clinicalPreservation,
        dimensionScores,
        repairStatus,
        requiresHumanReview,
        verificationDisclaimer,
        termCount: detectedTerms.length,
      });
      setClinicianSigned(false);

      // Launch word-by-word token analysis, pure summary, XAI, acronyms, labs, and unified eval in parallel
      setLoadingWords(true);
      setLoadingPureSummary(true);
      setLoadingDeepAnalysis(true);

      apiClient.analyzeWordTokens(targetText, finalSimplified)
        .then(wa => setWordAnalysis(wa))
        .catch(err => console.warn('Word analysis error:', err))
        .finally(() => setLoadingWords(false));

      apiClient.generatePureSummary(targetText, targetAudience, targetLang)
        .then(ps => setPureSummary(ps))
        .catch(err => console.warn('Pure summary error:', err))
        .finally(() => setLoadingPureSummary(false));

      Promise.all([
        apiClient.analyzeExplainability(targetText, finalSimplified).catch(() => null),
        apiClient.disambiguateAcronyms(targetText).catch(() => null),
        apiClient.analyzeLayout(targetText).catch(() => null),
        apiClient.generateEvaluationReport(targetText, finalSimplified).catch(() => null),
      ])
        .then(([xaiRes, acroRes, layoutRes, evalRes]) => {
          setExplainability(xaiRes);
          setAcronymData(acroRes);
          setLayoutData(layoutRes);
          setEvalReport(evalRes);
        })
        .finally(() => setLoadingDeepAnalysis(false));

      toast.success(`Simplification updated (${targetAudience === 'grade_5' ? '5th Grade' : targetAudience === 'caregiver' ? 'Caregiver' : '8th Grade'}, ${targetLang.toUpperCase()})`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Simplification failed');
    } finally {
      setSimplifying(false);
      setIsStreaming(false);
    }
  }, [editedText, selectedDocId, user, audienceLevel, language]);

  async function togglePhiDeidentification() {
    if (!phiDeidentified) {
      try {
        const phiRes = await apiClient.deidentifyPhi(editedText, 'pseudonymize');
        setOriginalRawText(editedText);
        setEditedText(phiRes.deidentified_text);
        setPhiCount(phiRes.phi_detected_count);
        setPhiDetails({
          entities: phiRes.entities || [],
          notice: phiRes.hipaa_operational_notice
        });
        setPhiDeidentified(true);
        toast.success(`Sanitized ${phiRes.phi_detected_count} PHI identifiers under 18 HIPAA Safe Harbor categories`);
      } catch (err) {
        toast.error('PHI de-identification failed');
      }
    } else {
      if (originalRawText) {
        setEditedText(originalRawText);
      }
      setPhiDetails(null);
      setPhiDeidentified(false);
      toast.info('Restored original patient identifiers');
    }
  }

  async function handleRunAutoRepair() {
    if (!result || !editedText) return;
    setRepairingDraft(true);
    try {
      const repRes = await apiClient.autoRepairSimplification(editedText, result.simplified);
      if (repRes.was_repaired) {
        const verRes = await verifyClinicalFidelityAsync(editedText, repRes.repaired_text, simplificationId || undefined);
        setResult(prev => prev ? {
          ...prev,
          simplified: repRes.repaired_text,
          findings: verRes.findings,
          clinicalPreservation: {
            score: verRes.preservationScore,
            totalFacts: verRes.totalFacts,
            preservedFacts: verRes.preservedFacts,
            missingFacts: Math.max(0, verRes.totalFacts - verRes.preservedFacts)
          },
          dimensionScores: verRes.dimensionScores,
          repairStatus: repRes.repair_status,
          requiresHumanReview: repRes.requires_human_review
        } : prev);
        toast.success(`Auto-repair applied: ${repRes.repairs_applied.join('; ')}`);
      } else {
        toast.info(repRes.unrepairable_flags?.length ? 'Unrepairable contradiction flagged for clinician review.' : 'No repairable discrepancies found.');
      }
    } catch {
      toast.error('Auto-repair failed');
    } finally {
      setRepairingDraft(false);
    }
  }

  function handleDownloadEvalReport() {
    if (!evalReport) return;
    const blob = new Blob([JSON.stringify(evalReport, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `MedicalSolve_Evaluation_Report_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success('Unified clinical evaluation report downloaded');
  }

  function handlePlayAudio() {
    if (!result?.simplified || typeof window === 'undefined') return;
    if (!('speechSynthesis' in window)) {
      toast.error('Speech synthesis not supported in this browser');
      return;
    }
    if (isPlayingAudio) {
      window.speechSynthesis.cancel();
      setIsPlayingAudio(false);
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(result.simplified);
    utterance.rate = speechRate;
    if (language === 'es') utterance.lang = 'es-ES';
    else if (language === 'hi') utterance.lang = 'hi-IN';
    else if (language === 'fr') utterance.lang = 'fr-FR';
    else if (language === 'de') utterance.lang = 'de-DE';
    else utterance.lang = 'en-US';

    utterance.onend = () => setIsPlayingAudio(false);
    utterance.onerror = () => setIsPlayingAudio(false);
    window.speechSynthesis.speak(utterance);
    setIsPlayingAudio(true);
  }

  function handleStopAudio() {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      setIsPlayingAudio(false);
    }
  }

  function handleClinicianSignOff() {
    setClinicianSigned(true);
    toast.success('Document certified by clinician for patient portal release');
  }

  async function exportSummaryFhir() {
    if (!result) return;
    const docName = documents.find(d => d.id === selectedDocId)?.filename || 'Medical_Document';
    try {
      const bundle = await apiClient.createFhirBundle({
        document_id: selectedDocId || 'doc-1',
        filename: docName,
        original_text: editedText,
        simplified_text: result.simplified,
        detected_terms: result.findings,
        preservation_score: result.clinicalPreservation.score
      });
      const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/fhir+json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `HL7_FHIR_Bundle_${docName.replace(/[^a-z0-9]/gi, '_')}.json`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success('HL7 FHIR R4 Bundle exported successfully');
    } catch (e) {
      toast.error('Failed to export FHIR bundle');
    }
  }

  function copySimplified() {
    if (!result) return;
    navigator.clipboard.writeText(result.simplified);
    toast.success('Copied to clipboard');
  }

  function exportSummaryPdf() {
    if (!result) return;
    const docName = documents.find(d => d.id === selectedDocId)?.filename || 'Medical_Document';
    import('jspdf').then(({ jsPDF }) => {
      const doc = new jsPDF();
      let y = 20;

      // Header
      doc.setFontSize(16);
      doc.setTextColor(15, 118, 110);
      doc.text('MedSimplify — Patient Healthcare Summary', 14, y);
      y += 8;

      doc.setFontSize(10);
      doc.setTextColor(100);
      doc.text(`Document: ${docName} | Page ${currentPage + 1} of ${pages.length || 1} | Date: ${new Date().toLocaleDateString()}`, 14, y);
      y += 10;

      // Section 1: Simplified Explanation
      doc.setFontSize(12);
      doc.setTextColor(19, 78, 74);
      doc.text('1. Patient-Friendly Healthcare Explanation', 14, y);
      y += 6;

      doc.setFontSize(10);
      doc.setTextColor(30);
      const simpLines = doc.splitTextToSize(result.simplified, 180);
      doc.text(simpLines, 14, y);
      y += simpLines.length * 5 + 8;

      // Section 2: Clinical Verification & Fact Preservation
      doc.setFontSize(12);
      doc.setTextColor(19, 78, 74);
      doc.text('2. Clinical Safety & Fact Preservation Audit', 14, y);
      y += 6;

      doc.setFontSize(9);
      doc.setTextColor(50);
      doc.text(`Clinical Preservation Score: ${result.clinicalPreservation.score}% | Preserved Facts: ${result.clinicalPreservation.preservedFacts}/${result.clinicalPreservation.totalFacts}`, 14, y);
      y += 5;
      doc.text(`Readability Gain: +${(result.readability.fleschReadingEase - result.originalReadability.fleschReadingEase).toFixed(1)} FRE pts | Reading Grade: ${result.readability.fleschKincaidGrade}`, 14, y);
      y += 5;
      doc.text(`Complexity Reduction: ${result.complexityReduction}%`, 14, y);
      y += 8;

      if (result.findings && result.findings.length > 0) {
        doc.setFontSize(10);
        doc.text('Clinical Findings:', 14, y);
        y += 5;
        doc.setFontSize(9);
        result.findings.forEach(f => {
          const fLine = doc.splitTextToSize(`• [${f.severity.toUpperCase()}] ${f.category}: ${f.explanation}`, 180);
          doc.text(fLine, 14, y);
          y += fLine.length * 4.5;
        });
        y += 4;
      }

      // Section 3: Original Excerpt
      if (y < 230) {
        doc.setFontSize(11);
        doc.setTextColor(100);
        doc.text('3. Original Clinical Excerpt', 14, y);
        y += 5;
        doc.setFontSize(8);
        const origSnippet = editedText.length > 500 ? editedText.substring(0, 500) + '...' : editedText;
        const origLines = doc.splitTextToSize(origSnippet, 180);
        doc.text(origLines, 14, y);
        y += origLines.length * 4 + 8;
      }

      // Disclaimer
      doc.setFontSize(8);
      doc.setTextColor(150);
      doc.text('CLINICAL DISCLAIMER: For educational and explanatory purposes only. Does not replace physician consultation.', 14, 280);

      doc.save(`Patient_Summary_${docName.replace(/[^a-z0-9]/gi, '_')}.pdf`);
      toast.success('Patient summary exported as PDF');
    });
  }

  function exportSummaryTxt() {
    if (!result) return;
    const docName = documents.find(d => d.id === selectedDocId)?.filename || 'Medical_Document';
    const lines = [
      `================================================================================`,
      `MEDSIMPLIFY — PATIENT HEALTHCARE EXPLANATION & SUMMARY`,
      `Document: ${docName}`,
      `Page: ${currentPage + 1} of ${pages.length || 1}`,
      `Date Generated: ${new Date().toLocaleString()}`,
      `================================================================================`,
      ``,
      `1. PATIENT-FRIENDLY SIMPLIFIED EXPLANATION:`,
      `--------------------------------------------------------------------------------`,
      result.simplified,
      ``,
      `2. CLINICAL SAFETY & VERIFICATION METRICS:`,
      `--------------------------------------------------------------------------------`,
      `- Clinical Preservation Score: ${result.clinicalPreservation.score}%`,
      `- Preserved Clinical Facts: ${result.clinicalPreservation.preservedFacts} / ${result.clinicalPreservation.totalFacts}`,
      `- Simplified Reading Ease (FRE): ${result.readability.fleschReadingEase} (Grade ${result.readability.fleschKincaidGrade})`,
      `- Original Reading Ease (FRE): ${result.originalReadability.fleschReadingEase}`,
      `- Readability Gain: +${(result.readability.fleschReadingEase - result.originalReadability.fleschReadingEase).toFixed(1)} points`,
      `- Complexity Reduction: ${result.complexityReduction}%`,
      `- Medical Terms Detected: ${result.termCount}`,
      ``,
      `3. CLINICAL FINDINGS:`,
      `--------------------------------------------------------------------------------`,
      ...(result.findings.length > 0
        ? result.findings.map(f => `[${f.severity.toUpperCase()}] ${f.category}: ${f.explanation}`)
        : ['All clinical numbers, dosages, medications, and negations were safely preserved.']),
      ``,
      `4. ORIGINAL CLINICAL TEXT:`,
      `--------------------------------------------------------------------------------`,
      editedText,
      ``,
      `================================================================================`,
      `CLINICAL DISCLAIMER: This patient-friendly summary is generated by Explainable NLP models`,
      `for educational purposes only. Always consult a licensed healthcare professional for medical advice.`,
      `================================================================================`
    ];

    const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Patient_Summary_${docName.replace(/[^a-z0-9]/gi, '_')}.txt`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success('Patient summary downloaded as Text report');
  }

  function exportSummaryJson() {
    if (!result) return;
    const docName = documents.find(d => d.id === selectedDocId)?.filename || 'Medical_Document';
    const payload = {
      document_id: selectedDocId,
      filename: docName,
      page: currentPage + 1,
      total_pages: pages.length || 1,
      generated_at: new Date().toISOString(),
      original_text: editedText,
      simplified_explanation: result.simplified,
      clinical_preservation: result.clinicalPreservation,
      readability: {
        simplified: result.readability,
        original: result.originalReadability,
        gain_fre: Number((result.readability.fleschReadingEase - result.originalReadability.fleschReadingEase).toFixed(1)),
        complexity_reduction_pct: result.complexityReduction
      },
      findings: result.findings,
      term_count: result.termCount
    };

    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Clinical_Summary_${docName.replace(/[^a-z0-9]/gi, '_')}.json`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success('Structured JSON summary exported');
  }

  function saveCorrection() {
    if (!pages[currentPage]) return;
    supabase
      .from('document_pages')
      .update({ text_corrected: editedText })
      .eq('id', pages[currentPage].id)
      .then(() => toast.success('Correction saved'));
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="h-6 w-6 animate-spin text-primary" />
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Universal Ingestion Header */}
      <Card className="shadow-none border-border">
        <CardContent className="py-4 px-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Universal Ingestion:</span>
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.png,.jpg,.jpeg,.webp,.bmp,.tiff,.tif,.gif,.docx,.doc,.rtf,.txt,.csv,.tsv,.json"
                className="hidden"
                onChange={e => {
                  const f = e.target.files?.[0];
                  if (f) handleFileUpload(f);
                  e.target.value = '';
                }}
              />
              <Button
                size="sm"
                variant="default"
                disabled={uploadingFile}
                onClick={() => fileInputRef.current?.click()}
                className="h-8 text-xs gap-1.5 shadow-sm"
              >
                {uploadingFile ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileUp className="h-3.5 w-3.5" />}
                Upload Document (PDF, Image, DOCX, TXT)
              </Button>
            </div>

            {/* Document Switcher & History Clear (if docs exist) */}
            {documents.length > 0 && (
              <div className="flex flex-wrap items-center gap-2">
                <label className="text-xs text-muted-foreground font-medium">Active Report:</label>
                <select
                  className="rounded-md border border-input bg-background px-2.5 py-1 text-xs font-medium max-w-xs truncate"
                  value={selectedDocId ?? ''}
                  onChange={e => { setSelectedDocId(e.target.value); setResult(null); setSimplificationId(null); }}
                >
                  {documents.map(doc => (
                    <option key={doc.id} value={doc.id}>{doc.filename}</option>
                  ))}
                </select>

                {pages.length > 1 && (
                  <div className="flex items-center gap-1.5 ml-2">
                    <Button variant="outline" size="icon" className="h-7 w-7"
                      disabled={currentPage === 0}
                      onClick={() => {
                        const newIdx = currentPage - 1;
                        setCurrentPage(newIdx);
                        const text = pages[newIdx]?.text_corrected ?? pages[newIdx]?.extracted_text ?? '';
                        setEditedText(text);
                        setResult(null);
                        if (text.trim().length > 10) runSimplification(text);
                      }}
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                    </Button>
                    <span className="text-xs tabular-nums text-muted-foreground font-mono">
                      Page {currentPage + 1}/{pages.length}
                    </span>
                    <Button variant="outline" size="icon" className="h-7 w-7"
                      disabled={currentPage >= pages.length - 1}
                      onClick={() => {
                        const newIdx = currentPage + 1;
                        setCurrentPage(newIdx);
                        const text = pages[newIdx]?.text_corrected ?? pages[newIdx]?.extracted_text ?? '';
                        setEditedText(text);
                        setResult(null);
                        if (text.trim().length > 10) runSimplification(text);
                      }}
                    >
                      <ChevronRight className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                )}

                <Button
                  variant="ghost"
                  size="sm"
                  onClick={handleClearAllHistory}
                  disabled={clearingHistory}
                  className="h-7 text-xs text-destructive hover:bg-destructive/10 ml-2"
                  title="Clear document history"
                >
                  {clearingHistory ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Trash2 className="h-3.5 w-3.5" />}
                </Button>
              </div>
            )}
          </div>

          {/* Drag & Drop Target Area (compact & interactive) */}
          <div
            onDragOver={e => { e.preventDefault(); setIsDragOver(true); }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={e => {
              e.preventDefault();
              setIsDragOver(false);
              const f = e.dataTransfer.files?.[0];
              if (f) handleFileUpload(f);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={cn(
              "border-2 border-dashed rounded-lg p-3 text-center cursor-pointer transition-all",
              isDragOver
                ? "border-primary bg-primary/10 scale-[1.005]"
                : "border-border hover:border-primary/50 hover:bg-secondary/40"
            )}
          >
            {uploadingFile ? (
              <div className="flex items-center justify-center gap-2 text-xs font-medium text-primary py-1">
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>{uploadProgress || 'Processing medical document…'}</span>
              </div>
            ) : (
              <div className="flex flex-wrap items-center justify-center gap-2 text-xs text-muted-foreground py-0.5">
                <UploadCloud className="h-4 w-4 text-primary" />
                <span><strong className="text-foreground">Click to upload</strong> or drag &amp; drop any clinical document (PDF, PNG, JPG, DOCX, TXT)</span>
                <span className="text-[11px] opacity-70">· Multi-column OCR &amp; Lab Normalizer enabled</span>
              </div>
            )}
          </div>

          {/* Quick Clinical Report Presets */}
          <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-border/50">
            <span className="text-[11px] text-muted-foreground flex items-center gap-1 font-medium">
              <Zap className="h-3 w-3 text-amber-500" /> Clinical Presets:
            </span>
            {CLINICAL_PRESETS.map((preset, idx) => (
              <Button
                key={idx}
                variant="outline"
                size="sm"
                className="h-6 text-[11px] px-2 bg-muted/20 hover:bg-muted font-normal"
                onClick={() => {
                  setSelectedDocId('preset-' + idx);
                  setEditedText(preset.text);
                  setPages([{
                    id: 'preset-p1',
                    document_id: 'preset-' + idx,
                    page_number: 1,
                    extracted_text: preset.text,
                    text_corrected: null,
                    ocr_confidence: 100.0,
                    ocr_status: 'completed',
                    created_at: new Date().toISOString()
                  }]);
                  setCurrentPage(0);
                  runSimplification(preset.text);
                  toast.success(`Loaded "${preset.title}" preset`);
                }}
              >
                <span className="font-medium mr-1">{preset.title}</span>
                <Badge variant="secondary" className="text-[9px] px-1 py-0 h-3.5 opacity-80">{preset.badge}</Badge>
              </Button>
            ))}
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* Left panel: original text */}
        <Card className="shadow-none">
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between">
              <CardTitle className="text-base flex items-center gap-2">
                <FileText className="h-4 w-4 text-primary" />
                Original Text
                {phiDeidentified && (
                  <Badge variant="outline" className="text-[11px] bg-emerald-50 text-emerald-700 border-emerald-300">
                    HIPAA Sanitized ({phiCount})
                  </Badge>
                )}
                {highlightedWord && (
                  <div className="flex items-center gap-1">
                    <Badge variant="outline" className="text-[11px] bg-blue-50 text-blue-700 border-blue-300 animate-pulse font-mono">
                      Inspecting: "{highlightedWord}"
                    </Badge>
                    <button
                      onClick={() => setHighlightedWord(null)}
                      className="text-xs text-muted-foreground hover:text-foreground"
                      title="Clear highlight"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                )}
              </CardTitle>
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-0.5 bg-secondary/60 p-0.5 rounded-md text-xs border border-border">
                  <button
                    onClick={() => setInspectorMode('inspect')}
                    className={cn(
                      "px-2 py-0.5 rounded text-[11px] transition-all flex items-center gap-1",
                      inspectorMode === 'inspect'
                        ? "bg-primary text-primary-foreground font-medium shadow-xs"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <Eye className="h-3 w-3" /> Linked View
                  </button>
                  <button
                    onClick={() => setInspectorMode('edit')}
                    className={cn(
                      "px-2 py-0.5 rounded text-[11px] transition-all flex items-center gap-1",
                      inspectorMode === 'edit'
                        ? "bg-primary text-primary-foreground font-medium shadow-xs"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    <FileEdit className="h-3 w-3" /> Editor
                  </button>
                </div>
                <Button
                  variant={phiDeidentified ? "default" : "outline"}
                  size="sm"
                  onClick={togglePhiDeidentification}
                  className="h-8 text-xs"
                >
                  <Shield className="h-3.5 w-3.5 mr-1.5" />
                  {phiDeidentified ? "De-identified" : "De-identify PHI"}
                </Button>
                <Button variant="outline" size="sm" onClick={saveCorrection} className="h-8 text-xs">
                  <StickyNote className="h-3.5 w-3.5 mr-1.5" />
                  Save
                </Button>
              </div>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            {phiDeidentified && phiDetails && (
              <div className="rounded-md border border-emerald-500/30 bg-emerald-500/5 p-2.5 text-[11px] space-y-1.5">
                <div className="flex items-center justify-between font-semibold text-emerald-700 dark:text-emerald-300">
                  <span>HIPAA Safe Harbor Preprocessing Active (18 Identifier Categories)</span>
                  <Badge variant="outline" className="text-[10px]">{phiCount} Redacted</Badge>
                </div>
                {phiDetails.entities.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {phiDetails.entities.map((ent, idx) => (
                      <Badge key={idx} variant="secondary" className="text-[9px] font-mono">
                        {ent.category}: {ent.value}
                      </Badge>
                    ))}
                  </div>
                )}
                {phiDetails.notice && (
                  <p className="text-[10px] text-muted-foreground leading-snug">{phiDetails.notice}</p>
                )}
              </div>
            )}
            {inspectorMode === 'edit' ? (
              <Textarea
                className="min-h-[400px] font-sans text-sm resize-none leading-relaxed"
                value={editedText}
                onChange={e => setEditedText(e.target.value)}
                placeholder="Extracted text will appear here. You can correct OCR errors before simplification."
              />
            ) : (
              <div className="min-h-[400px] rounded-md border border-input bg-card p-3.5 text-sm leading-relaxed overflow-y-auto max-h-[550px]">
                {renderInteractiveDoctorText(editedText, wordAnalysis?.tokens, highlightedWord)}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Right panel: simplified + verification */}
        <Card className="shadow-none">
          <CardHeader className="pb-3">
            <div className="flex flex-col gap-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle className="text-base flex items-center gap-2">
                  <Microscope className="h-4 w-4 text-primary" />
                  Simplified Explanation
                  {clinicianSigned && (
                    <Badge variant="outline" className="bg-emerald-50 text-emerald-700 border-emerald-300 text-[11px]">
                      <CheckCircle className="h-3 w-3 mr-1 text-emerald-600 inline" /> Clinician Approved
                    </Badge>
                  )}
                </CardTitle>
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={handleClinicianSignOff}
                    disabled={!result || clinicianSigned}
                    className="h-8 text-xs border-emerald-600/30 text-emerald-700 hover:bg-emerald-50"
                  >
                    <CheckCircle className="h-3.5 w-3.5 mr-1" />
                    {clinicianSigned ? "Certified" : "Clinician Sign-Off"}
                  </Button>
                  <Button variant="outline" size="sm" onClick={copySimplified} disabled={!result} className="h-8 text-xs">
                    <Copy className="h-3.5 w-3.5 mr-1" />
                    Copy
                  </Button>
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <Button variant="outline" size="sm" disabled={!result} className="h-8 text-xs">
                        <Download className="h-3.5 w-3.5 mr-1" />
                        Export
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end" className="w-56">
                      <DropdownMenuItem onClick={exportSummaryPdf} className="cursor-pointer">
                        <FileText className="h-4 w-4 mr-2 text-primary" />
                        Download PDF Report
                      </DropdownMenuItem>
                      <DropdownMenuItem onClick={exportSummaryTxt} className="cursor-pointer">
                        <Download className="h-4 w-4 mr-2 text-primary" />
                        Download Text Summary
                      </DropdownMenuItem>
                      <DropdownMenuItem onClick={exportSummaryJson} className="cursor-pointer">
                        <ShieldCheck className="h-4 w-4 mr-2 text-primary" />
                        Download Clinical JSON
                      </DropdownMenuItem>
                      <DropdownMenuItem onClick={exportSummaryFhir} className="cursor-pointer">
                        <Database className="h-4 w-4 mr-2 text-primary" />
                        Download HL7 FHIR (JSON)
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                  <Button size="sm" onClick={() => runSimplification()} disabled={simplifying || !editedText} className="h-8 text-xs">
                    {simplifying ? <Loader2 className="h-3.5 w-3.5 mr-1.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5 mr-1.5" />}
                    {result ? 'Re-run' : 'Simplify'}
                  </Button>
                </div>
              </div>

              {/* Real-world controls: Literacy level & Language selection */}
              <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-border/50">
                <div className="flex items-center gap-1 bg-secondary/50 p-0.5 rounded-lg text-xs">
                  <button
                    className={`px-2 py-1 rounded-md transition-all ${audienceLevel === 'grade_5' ? 'bg-primary text-primary-foreground font-medium shadow-xs' : 'text-muted-foreground hover:text-foreground'}`}
                    onClick={() => {
                      setAudienceLevel('grade_5');
                      runSimplification(undefined, 'grade_5', language);
                    }}
                  >
                    5th Grade (Simple)
                  </button>
                  <button
                    className={`px-2 py-1 rounded-md transition-all ${audienceLevel === 'grade_8' ? 'bg-primary text-primary-foreground font-medium shadow-xs' : 'text-muted-foreground hover:text-foreground'}`}
                    onClick={() => {
                      setAudienceLevel('grade_8');
                      runSimplification(undefined, 'grade_8', language);
                    }}
                  >
                    8th Grade (Standard)
                  </button>
                  <button
                    className={`px-2 py-1 rounded-md transition-all ${audienceLevel === 'caregiver' ? 'bg-primary text-primary-foreground font-medium shadow-xs' : 'text-muted-foreground hover:text-foreground'}`}
                    onClick={() => {
                      setAudienceLevel('caregiver');
                      runSimplification(undefined, 'caregiver', language);
                    }}
                  >
                    Caregiver Guide
                  </button>
                </div>

                <div className="flex items-center gap-1.5">
                  <Globe className="h-3.5 w-3.5 text-muted-foreground" />
                  <select
                    value={language}
                    onChange={(e) => {
                      const newLang = e.target.value;
                      setLanguage(newLang);
                      runSimplification(undefined, audienceLevel, newLang);
                    }}
                    className="h-7 rounded-md border border-input bg-background px-2 text-xs font-medium focus:ring-1 focus:ring-ring"
                  >
                    <option value="en">English (US)</option>
                    <option value="es">Español (Spanish)</option>
                    <option value="hi">हिंदी (Hindi)</option>
                    <option value="fr">Français (French)</option>
                    <option value="de">Deutsch (German)</option>
                  </select>
                </div>
              </div>
            </div>
          </CardHeader>
          <CardContent>
            {isStreaming ? (
              <div className="space-y-4 py-4">
                <div className="flex items-center justify-between pb-2 border-b border-border">
                  <div className="flex items-center gap-2 text-xs font-semibold text-primary">
                    <Sparkles className="h-4 w-4 animate-spin text-primary" />
                    <span>Real-Time Neural Streaming...</span>
                  </div>
                  <Badge variant="outline" className="text-[10px] bg-primary/10 text-primary border-primary/30 animate-pulse font-mono">
                    TTFT &lt; 100ms
                  </Badge>
                </div>
                <div className="rounded-lg border border-primary/20 bg-primary/5 p-4 text-sm leading-relaxed whitespace-pre-wrap font-sans text-foreground">
                  {streamedText}
                  <span className="inline-block w-2 h-4 ml-1 bg-primary animate-pulse align-middle" />
                </div>
                <div className="flex items-center justify-between text-xs text-muted-foreground pt-1">
                  <span className="flex items-center gap-1.5">
                    <Loader2 className="h-3 w-3 animate-spin text-primary" />
                    Progressively decoding patient-friendly explanation...
                  </span>
                  <span className="font-mono">{streamedText.split(/\s+/).filter(Boolean).length} words</span>
                </div>
              </div>
            ) : simplifying ? (
              <div className="flex flex-col items-center justify-center py-24 text-center">
                <Loader2 className="h-8 w-8 animate-spin text-primary mb-3" />
                <p className="text-sm font-medium">Analyzing medical document…</p>
                <p className="text-xs text-muted-foreground mt-1 max-w-sm">
                  Detecting clinical terminology, retrieving grounded medical definitions, and verifying factual preservation.
                </p>
              </div>
            ) : result ? (
              <Tabs value={activeAnalysisTab} onValueChange={setActiveAnalysisTab} className="w-full">
                <div className="flex items-center justify-between border-b border-border pb-2.5 mb-4">
                  <TabsList className="bg-secondary/50 p-1 flex-wrap">
                    <TabsTrigger value="pure" className="text-xs flex items-center gap-1.5 data-[state=active]:bg-background">
                      <ShieldCheck className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                      Patient Action Guide
                      <Badge variant="outline" className="ml-1 text-[10px] px-1 py-0 bg-emerald-50 text-emerald-700 border-emerald-300 dark:bg-emerald-950 dark:text-emerald-300">
                        4 Pillars
                      </Badge>
                    </TabsTrigger>
                    <TabsTrigger value="words" className="text-xs flex items-center gap-1.5 data-[state=active]:bg-background">
                      <Sparkles className="h-3.5 w-3.5 text-primary" />
                      Word Inspector
                      {wordAnalysis?.summary_stats?.total_tokens ? (
                        <Badge variant="secondary" className="ml-1 text-[10px] px-1.5 py-0 font-mono">
                          {wordAnalysis.summary_stats.total_tokens}
                        </Badge>
                      ) : null}
                    </TabsTrigger>
                    <TabsTrigger value="standard" className="text-xs flex items-center gap-1.5 data-[state=active]:bg-background">
                      <Microscope className="h-3.5 w-3.5 text-blue-600 dark:text-blue-400" />
                      Side-by-Side &amp; Audio
                    </TabsTrigger>
                    <TabsTrigger value="safety" className="text-xs flex items-center gap-1.5 data-[state=active]:bg-background">
                      <AlertTriangle className="h-3.5 w-3.5 text-amber-600 dark:text-amber-400" />
                      Safety Audit ({result.findings.length})
                    </TabsTrigger>
                    <TabsTrigger value="xai" className="text-xs flex items-center gap-1.5 data-[state=active]:bg-background">
                      <Brain className="h-3.5 w-3.5 text-purple-600 dark:text-purple-400" />
                      XAI, Labs &amp; Acronyms
                    </TabsTrigger>
                  </TabsList>
                </div>

                {/* Tab 1: Word-by-Word Clinical Inspector */}
                <TabsContent value="words" className="m-0 focus-visible:outline-none">
                  {wordAnalysis ? (
                    <WordInspector
                      tokens={wordAnalysis.tokens}
                      summaryStats={wordAnalysis.summary_stats}
                      loading={loadingWords}
                      onReplaceWord={handleReplaceWordInText}
                      onHighlightWord={setHighlightedWord}
                      activeHighlightWord={highlightedWord}
                    />
                  ) : loadingWords ? (
                    <div className="flex flex-col items-center justify-center py-20 text-center">
                      <Loader2 className="h-8 w-8 animate-spin text-primary mb-3" />
                      <p className="text-sm font-medium">Classifying and analyzing word tokens with MedlinePlus…</p>
                    </div>
                  ) : (
                    <div className="text-center py-12 text-sm text-muted-foreground">
                      Token analysis will appear here. Click Re-run if not populated.
                    </div>
                  )}
                </TabsContent>

                {/* Tab 2: Pure Structured Summary */}
                <TabsContent value="pure" className="m-0 focus-visible:outline-none">
                  {pureSummary ? (
                    <PureSummaryCard summary={pureSummary} onExportPdf={exportSummaryPdf} highlightedWord={highlightedWord} />
                  ) : loadingPureSummary ? (
                    <div className="flex flex-col items-center justify-center py-20 text-center">
                      <Loader2 className="h-8 w-8 animate-spin text-primary mb-3" />
                      <p className="text-sm font-medium">Generating zero-hallucination pure summary…</p>
                    </div>
                  ) : (
                    <div className="text-center py-12 text-sm text-muted-foreground">
                      Structured pure summary generating…
                    </div>
                  )}
                </TabsContent>

                {/* Tab 3: Standard View & Readability */}
                <TabsContent value="standard" className="m-0 focus-visible:outline-none space-y-4">
                  {/* Audio Speech Synthesis for Patient Accessibility */}
                  <div className="flex flex-wrap items-center justify-between gap-2 p-2 bg-secondary/30 rounded-md border border-border/60">
                    <div className="flex items-center gap-2">
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={handlePlayAudio}
                        className="h-7 text-xs font-medium"
                      >
                        {isPlayingAudio ? (
                          <>
                            <Pause className="h-3.5 w-3.5 mr-1.5 text-amber-600" />
                            Pause Audio
                          </>
                        ) : (
                          <>
                            <Play className="h-3.5 w-3.5 mr-1.5 text-primary" />
                            Listen to Summary
                          </>
                        )}
                      </Button>
                      {isPlayingAudio && (
                        <Button size="sm" variant="ghost" onClick={handleStopAudio} className="h-7 text-xs text-red-500">
                          <Square className="h-3 w-3 mr-1" /> Stop
                        </Button>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                      <Volume2 className="h-3.5 w-3.5 text-muted-foreground" />
                      <span>Speed:</span>
                      <button
                        onClick={() => setSpeechRate(0.8)}
                        className={`px-1.5 py-0.5 rounded text-[11px] ${speechRate === 0.8 ? 'bg-primary/20 text-primary font-semibold' : 'hover:bg-muted'}`}
                      >
                        0.8x
                      </button>
                      <button
                        onClick={() => setSpeechRate(1.0)}
                        className={`px-1.5 py-0.5 rounded text-[11px] ${speechRate === 1.0 ? 'bg-primary/20 text-primary font-semibold' : 'hover:bg-muted'}`}
                      >
                        1.0x
                      </button>
                      <button
                        onClick={() => setSpeechRate(1.2)}
                        className={`px-1.5 py-0.5 rounded text-[11px] ${speechRate === 1.2 ? 'bg-primary/20 text-primary font-semibold' : 'hover:bg-muted'}`}
                      >
                        1.2x
                      </button>
                    </div>
                  </div>

                  <div className="rounded-md border border-border bg-secondary/30 p-4 text-sm leading-relaxed whitespace-pre-wrap">
                    {renderHighlightedText(result.simplified, highlightedWord)}
                  </div>

                  {/* Research metrics */}
                  <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                    <Metric label="Original FRE" value={result.originalReadability.fleschReadingEase.toString()} />
                    <Metric label="Simplified FRE" value={result.readability.fleschReadingEase.toString()} />
                    <Metric label="Readability gain" value={`${(result.readability.fleschReadingEase - result.originalReadability.fleschReadingEase).toFixed(1)} pts`} />
                    <Metric label="Clinical preservation" value={`${result.clinicalPreservation.score}%`} />
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                    <Metric label="Original MCS" value={`${result.originalComplexity}%`} />
                    <Metric label="Simplified MCS" value={`${result.simplifiedComplexity}%`} />
                    <Metric label="Complexity reduction" value={`${result.complexityReduction}%`} />
                    <Metric label="Grade level" value={result.readability.fleschKincaidGrade.toString()} />
                  </div>
                </TabsContent>

                {/* Tab 4: Clinical Safety Findings (10-Dimension CPS + Two-Pass Auto-Repair) */}
                <TabsContent value="safety" className="m-0 focus-visible:outline-none space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-1">
                    <h4 className="text-sm font-semibold flex items-center gap-1.5">
                      <ShieldCheck className="h-4 w-4 text-primary" />
                      10-Dimension Clinical Preservation Audit
                      <Badge variant="secondary" className="ml-1">{result.findings.length}</Badge>
                    </h4>
                    <div className="flex items-center gap-2">
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={handleRunAutoRepair}
                        disabled={repairingDraft}
                        className="h-7 text-xs"
                      >
                        {repairingDraft ? <Loader2 className="h-3 w-3 mr-1 animate-spin" /> : <RefreshCw className="h-3 w-3 mr-1" />}
                        Run Critic Auto-Repair
                      </Button>
                      <Badge variant="outline" className="text-xs bg-emerald-50 text-emerald-700 border-emerald-300">
                        CPS: {result.clinicalPreservation.score}%
                      </Badge>
                    </div>
                  </div>

                  {result.dimensionScores && (
                    <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 p-2.5 rounded-lg border border-border bg-secondary/20 text-[11px]">
                      {Object.entries(result.dimensionScores).map(([dim, val]) => (
                        <div key={dim} className="space-y-1">
                          <div className="flex justify-between">
                            <span className="capitalize truncate text-muted-foreground">{dim.replace(/_preservation/g, '')}</span>
                            <span className="font-mono font-semibold">{val}%</span>
                          </div>
                          <div className="h-1.5 w-full rounded-full bg-secondary overflow-hidden">
                            <div
                              className={cn("h-full", val >= 90 ? "bg-emerald-500" : val >= 70 ? "bg-amber-500" : "bg-rose-500")}
                              style={{ width: `${Math.max(0, Math.min(100, val))}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="space-y-2 max-h-60 overflow-y-auto scrollbar-thin">
                    {result.findings.length === 0 ? (
                      <div className="p-4 text-center text-xs text-muted-foreground border rounded-lg bg-emerald-500/5 border-emerald-500/20">
                        <CheckCircle className="h-5 w-5 text-emerald-600 mx-auto mb-1.5" />
                        No critical discrepancies flagged across the 10 automated checks.
                      </div>
                    ) : (
                      result.findings.map((f, i) => (
                        <FindingRow key={i} finding={f} />
                      ))
                    )}
                  </div>

                  <Alert>
                    <Info className="h-4 w-4" />
                    <AlertDescription className="text-xs">
                      {result.verificationDisclaimer || "Automated CPS verification indicator only — not clinical certification. Critical discrepancies or warnings require human clinician review."}
                    </AlertDescription>
                  </Alert>
                </TabsContent>

                {/* Tab 5: 3-Level Explainable AI, Lab Value Normalization, Acronym Disambiguation & Unified Eval */}
                <TabsContent value="xai" className="m-0 focus-visible:outline-none">
                  <ExplainabilityLabsPanel
                    explainability={explainability}
                    acronyms={acronymData}
                    layoutData={layoutData}
                    evalReport={evalReport}
                    loading={loadingDeepAnalysis}
                    onDownloadEvalReport={handleDownloadEvalReport}
                  />
                </TabsContent>
              </Tabs>
            ) : (
              <div className="flex flex-col items-center justify-center py-20 text-center">
                <Microscope className="h-10 w-10 text-muted-foreground mb-3" />
                <p className="text-sm font-medium">Ready to simplify</p>
                <p className="text-xs text-muted-foreground mt-1 max-w-sm">
                  Click the button below to generate a plain-language explanation and verify clinical facts.
                </p>
                <Button className="mt-4" size="sm" onClick={() => runSimplification()} disabled={!editedText}>
                  <RefreshCw className="h-3.5 w-3.5 mr-1.5" />
                  Simplify Now
                </Button>
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Glossary */}
      {result && (
        <Card className="shadow-none">
          <CardHeader>
            <CardTitle className="text-base flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-primary" />
              Medical Glossary
              <Badge variant="secondary">{result.termCount} term(s)</Badge>
            </CardTitle>
          </CardHeader>
          <CardContent>
            <GlossaryTable simplificationId={simplificationId} />
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function detectMedicalTermCount(text: string): number {
  return simplifyText(text).detectedTerms.length;
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-border p-2.5">
      <div className="text-lg font-bold tabular-nums">{value}</div>
      <div className="text-muted-foreground">{label}</div>
    </div>
  );
}

function FindingRow({ finding }: { finding: Finding }) {
  const severityConfig = {
    critical: { variant: 'destructive' as const, icon: AlertTriangle, label: 'Critical' },
    warning: { variant: 'warning' as const, icon: AlertTriangle, label: 'Warning' },
    info: { variant: 'secondary' as const, icon: Info, label: 'Info' },
  };
  const config = severityConfig[finding.severity];
  const Icon = config.icon;
  const categoryLabel = finding.category.replace(/_/g, ' ');

  return (
    <div className={cn(
      'rounded-md border p-3 text-sm',
      finding.severity === 'critical' && 'border-destructive/30 bg-destructive/5',
      finding.severity === 'warning' && 'border-warning/30 bg-warning/5',
      finding.severity === 'info' && 'border-border bg-secondary/30',
    )}>
      <div className="flex items-center gap-2 mb-1">
        <Icon className={cn(
          'h-3.5 w-3.5',
          finding.severity === 'critical' && 'text-destructive',
          finding.severity === 'warning' && 'text-warning',
          finding.severity === 'info' && 'text-muted-foreground',
        )} />
        <span className="text-xs font-medium capitalize">{categoryLabel}</span>
        <Badge variant={config.variant} className="ml-auto text-[10px]">{config.label}</Badge>
      </div>
      <p className="text-xs text-muted-foreground leading-relaxed">{finding.explanation}</p>
    </div>
  );
}

function GlossaryTable({ simplificationId }: { simplificationId: string | null }) {
  const [terms, setTerms] = useState<Array<{
    id: string; term: string; definition: string | null; context: string | null;
    source_title: string | null; source_url: string | null; review_status: string;
  }>>([]);
  const [filterStatus, setFilterStatus] = useState<string>('all');
  const [searchTerm, setSearchTerm] = useState('');

  useEffect(() => {
    if (!simplificationId) return;
    supabase
      .from('medical_terms')
      .select('id, term, definition, context, source_title, source_url, review_status')
      .eq('simplification_id', simplificationId)
      .then(({ data }) => setTerms(data ?? []));
  }, [simplificationId]);

  async function updateReview(id: string, status: 'correct' | 'incorrect' | 'needs_review') {
    await supabase.from('medical_terms').update({ review_status: status }).eq('id', id);
    setTerms(prev => prev.map(t => t.id === id ? { ...t, review_status: status } : t));
    toast.success('Review status updated');
  }

  const filtered = terms.filter(t => {
    const matchStatus = filterStatus === 'all' || t.review_status === filterStatus;
    const matchSearch = !searchTerm || t.term.toLowerCase().includes(searchTerm.toLowerCase())
      || (t.definition || '').toLowerCase().includes(searchTerm.toLowerCase());
    return matchStatus && matchSearch;
  });

  if (terms.length === 0) {
    return (
      <div className="flex flex-col items-center py-8 text-center text-sm text-muted-foreground">
        <BookOpen className="h-7 w-7 mb-2 text-muted-foreground" />
        No medical terms detected in this document.
      </div>
    );
  }

  const statusCounts = {
    all: terms.length,
    pending: terms.filter(t => t.review_status === 'pending').length,
    correct: terms.filter(t => t.review_status === 'correct').length,
    incorrect: terms.filter(t => t.review_status === 'incorrect').length,
    needs_review: terms.filter(t => t.review_status === 'needs_review').length,
  };

  return (
    <div className="space-y-3">
      {/* Controls */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative flex-1 min-w-[180px]">
          <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-muted-foreground" />
          <input
            type="text"
            placeholder="Search terms…"
            value={searchTerm}
            onChange={e => setSearchTerm(e.target.value)}
            className="w-full pl-8 pr-3 py-1.5 text-xs rounded-md border border-input bg-background focus:outline-none focus:ring-1 focus:ring-ring"
          />
        </div>
        <div className="flex gap-1 flex-wrap">
          {(['all', 'pending', 'correct', 'incorrect', 'needs_review'] as const).map(s => (
            <button
              key={s}
              onClick={() => setFilterStatus(s)}
              className={`px-2 py-1 rounded-full text-[11px] font-medium border transition-all ${
                filterStatus === s
                  ? 'bg-primary text-primary-foreground border-primary'
                  : 'border-border text-muted-foreground hover:text-foreground bg-background'
              }`}
            >
              {s === 'all' ? `All (${statusCounts.all})` :
               s === 'needs_review' ? `Needs Review (${statusCounts.needs_review})` :
               `${s.charAt(0).toUpperCase() + s.slice(1)} (${statusCounts[s as keyof typeof statusCounts]})`}
            </button>
          ))}
        </div>
        <span className="text-xs text-muted-foreground ml-auto">{filtered.length} shown</span>
      </div>

      {/* Term Cards Grid */}
      {filtered.length === 0 ? (
        <p className="text-xs text-muted-foreground py-4 text-center">No terms match your filter.</p>
      ) : (
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3 max-h-[520px] overflow-y-auto pr-1 scrollbar-thin">
          {filtered.map(term => (
            <div
              key={term.id}
              className={`rounded-md border p-3 flex flex-col gap-1.5 text-sm ${
                term.review_status === 'correct'
                  ? 'border-emerald-200 bg-emerald-50/40 dark:border-emerald-800 dark:bg-emerald-950/20'
                  : term.review_status === 'incorrect'
                  ? 'border-rose-200 bg-rose-50/40 dark:border-rose-800 dark:bg-rose-950/20'
                  : term.review_status === 'needs_review'
                  ? 'border-amber-200 bg-amber-50/40 dark:border-amber-800 dark:bg-amber-950/20'
                  : 'border-border bg-background'
              }`}
            >
              <div className="flex items-start justify-between gap-1">
                <span className="font-semibold text-sm leading-tight">{term.term}</span>
                <select
                  className="text-[10px] rounded border border-input px-1.5 py-0.5 bg-background flex-shrink-0 cursor-pointer"
                  value={term.review_status}
                  onChange={e => updateReview(term.id, e.target.value as 'correct' | 'incorrect' | 'needs_review')}
                >
                  <option value="pending">Pending</option>
                  <option value="correct">✓ Correct</option>
                  <option value="incorrect">✗ Incorrect</option>
                  <option value="needs_review">? Needs Review</option>
                </select>
              </div>

              {term.definition && (
                <p className="text-xs text-muted-foreground leading-relaxed line-clamp-3">{term.definition}</p>
              )}

              {term.context && (
                <p className="text-[11px] text-muted-foreground italic line-clamp-2 border-l-2 border-border pl-2">
                  "{term.context}"
                </p>
              )}

              {term.source_url ? (
                <a
                  href={term.source_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-xs text-primary hover:underline inline-flex items-center gap-1 mt-auto"
                >
                  {term.source_title || 'View Source'}
                  <ExternalLink className="h-3 w-3" />
                </a>
              ) : (
                <span className="text-[11px] text-muted-foreground mt-auto">Internal Knowledge Base</span>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
