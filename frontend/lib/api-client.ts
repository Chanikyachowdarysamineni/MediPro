/**
 * Backend API Client
 * Connects the frontend UI components directly to the Python FastAPI backend.
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1';

// In-memory client cache with TTL for ultra-fast, instant page switching
interface CacheItem<T> {
  data: T;
  timestamp: number;
}
const _apiCache = new Map<string, CacheItem<any>>();

export function invalidateApiCache(filter?: string) {
  if (!filter) {
    _apiCache.clear();
  } else {
    for (const key of Array.from(_apiCache.keys())) {
      if (key.includes(filter)) _apiCache.delete(key);
    }
  }
}

async function cachedFetch<T = any>(url: string, ttlMs = 25000): Promise<T> {
  const cached = _apiCache.get(url);
  const now = Date.now();
  if (cached && now - cached.timestamp < ttlMs) {
    return cached.data;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = await res.json();
  _apiCache.set(url, { data, timestamp: now });
  return data;
}

export interface BackendHealth {
  status: string;
  service: string;
  version: string;
  database_connected: boolean;
  environment: string;
  device: string;
}

export interface DetectedTerm {
  term: string;
  category: string;
  start_char: number;
  end_char: number;
  context?: string;
  complexity_score: number;
  confidence: number;
  definition?: string;
  plain_language?: string;
  source_title?: string;
  source_url?: string;
}

export interface SimplificationResponse {
  id?: string;
  original_text: string;
  simplified_text: string;
  detected_terms: DetectedTerm[];
  created_at: string;
}

export interface VerificationFinding {
  category: string;
  severity: 'info' | 'warning' | 'critical';
  original_text?: string;
  generated_text?: string;
  explanation?: string;
}

export interface ClinicalPreservation {
  score: number;
  total_original_facts: number;
  preserved_facts: number;
  diagnosis_preservation: number;
  medication_preservation: number;
  dosage_preservation: number;
  numerical_preservation: number;
  negation_preservation: number;
  unit_preservation?: number;
  frequency_preservation?: number;
  uncertainty_preservation?: number;
  instruction_preservation?: number;
  meaning_preservation?: number;
  critical_alerts: string[];
}

export interface VerificationResponse {
  simplification_id?: string;
  findings: VerificationFinding[];
  preservation: ClinicalPreservation;
  dimension_scores?: Record<string, number>;
  warnings?: string[];
  original_facts?: Record<string, any>;
  simplified_facts?: Record<string, any>;
  repair_status?: string;
  verification_disclaimer?: string;
  is_clinically_valid: boolean;
  requires_human_review: boolean;
}

export interface ReadabilityMetrics {
  flesch_reading_ease: number;
  flesch_kincaid_grade: number;
  reading_level: string;
  average_words_per_sentence: number;
  average_syllables_per_word: number;
}

export interface EvaluationResponse {
  original_readability: ReadabilityMetrics;
  simplified_readability: ReadabilityMetrics;
  readability_improvement: number;
  original_complexity_score: number;
  simplified_complexity_score: number;
  complexity_reduction: number;
  semantic_similarity: number;
  clinical_preservation: ClinicalPreservation;
  rouge_1?: number;
  rouge_2?: number;
  rouge_l?: number;
  bleu?: number;
}

export interface TermExplanationDetail {
  term: string;
  category: string;
  original_context: string;
  simplified_equivalent: string;
  why_classified_complex: string;
  retrieved_explanation: string;
  source_reference: string;
  model_confidence: number;
}

export interface SentenceAlignment {
  original_sentence: string;
  simplified_sentence: string;
  transformations: string[];
  sentence_similarity: number;
}

export interface ExplainabilityResponse {
  detected_terms_analysis: any[];
  sentence_alignments: any[];
  level_a_term_explainability?: any[];
  level_b_sentence_explainability?: any[];
  level_c_model_attribution?: Array<{
    token: string;
    token_index: number;
    attribution_score: number;
    normalized_importance?: number;
    is_biomedical_concept: boolean;
    importance_level: 'high' | 'medium' | 'low' | string;
    attribution_type?: string;
    is_causal_proof?: boolean;
  }>;
  model_interpretability_summary: string;
  interpretability_methodology?: string;
  medical_disclaimer: string;
}

export interface AcronymDetail {
  original_acronym: string;
  predicted_expansion: string;
  alternative_meanings: string[];
  confidence_score: number;
  supporting_contextual_terms: string[];
  clinical_specialty_detected: string;
  disambiguation_explanation: string;
  requires_clarification: boolean;
}

export interface AcronymDisambiguateResponse {
  disambiguated_text: string;
  acronyms: AcronymDetail[];
  clarification_needed_count: number;
}

export interface LabPanelItem {
  test_name: string;
  measured_value: string;
  unit: string;
  reference_range: string;
  abnormality_status: 'HIGH' | 'LOW' | 'NORMAL' | 'UNKNOWN' | string;
  raw_line: string;
}

export interface LayoutAnalysisResponse {
  lab_panels: LabPanelItem[];
  sections: Array<{ section_title: string; content: string }>;
  normalized_text: string;
  total_labs_detected: number;
}

export interface WordToken {
  index: number;
  word: string;
  normalized_word: string;
  start_char: number;
  end_char: number;
  category: 'medication' | 'dosage' | 'frequency' | 'measurement' | 'disease' | 'symptom' | 'procedure' | 'negation' | 'hedging' | 'common' | string;
  is_medical: boolean;
  is_critical_fact: boolean;
  complexity_score: number;
  complexity_level: number;
  syllable_count: number;
  pos_tag?: string;
  plain_language?: string;
  definition?: string;
  source_url?: string;
  preservation_status: 'preserved' | 'simplified' | 'omitted' | 'critical_alert' | 'detected';
  entity_text?: string;
}

export interface WordAnalysisSummaryStats {
  total_tokens: number;
  medical_tokens: number;
  critical_facts_count: number;
  medications_count: number;
  dosages_count: number;
  frequencies_count: number;
  conditions_count: number;
  symptoms_count: number;
  negations_count: number;
  measurements_count: number;
  average_token_complexity: number;
  medical_density_pct: number;
  preservation_rate?: number;
}

export interface WordTokensResponse {
  tokens: WordToken[];
  summary_stats: WordAnalysisSummaryStats;
}

export interface PureSummarySection {
  title: string;
  content: string;
  facts_retained: string[];
}

export interface PureSummaryResponse {
  original_text: string;
  pure_summary: string;
  sections: PureSummarySection[];
  findings_diagnosis: string;
  prescriptions_dosages: string;
  precautions_warnings: string;
  next_steps_care?: string;
  medication_schedule?: Record<string, string[]>;
  source_references?: Array<{ term: string; title: string; url: string }>;
  fact_preservation_score: number;
  hallucinations_detected: number;
  is_certified_pure: boolean;
  requires_human_review?: boolean;
  verification_note?: string;
  critical_alerts: string[];
  created_at: string;
}

export const apiClient = {
  async getHealth(): Promise<BackendHealth> {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`Health check failed: ${res.statusText}`);
    return res.json();
  },

  async uploadDocument(file: File, userId?: string) {
    const formData = new FormData();
    formData.append('file', file);
    if (userId) formData.append('user_id', userId);

    const res = await fetch(`${API_BASE}/documents/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || err.error || 'Failed to upload document');
    }
    return res.json();
  },

  async extractDocument(documentId: string) {
    const res = await fetch(`${API_BASE}/documents/extract`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ document_id: documentId }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || err.error || 'Document extraction failed');
    }
    return res.json();
  },

  async detectTerminology(text: string, threshold: number = 0.5) {
    const res = await fetch(`${API_BASE}/terminology/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, threshold }),
    });
    if (!res.ok) throw new Error('Terminology detection failed');
    return res.json();
  },

  async explainTerminology(term: string, context?: string) {
    const res = await fetch(`${API_BASE}/terminology/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ term, context }),
    });
    if (!res.ok) throw new Error('Terminology explanation failed');
    return res.json();
  },

  async disambiguateAcronyms(text: string): Promise<AcronymDisambiguateResponse> {
    const res = await fetch(`${API_BASE}/terminology/disambiguate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) throw new Error('Acronym disambiguation failed');
    return res.json();
  },

  async analyzeLayout(text: string): Promise<LayoutAnalysisResponse> {
    const res = await fetch(`${API_BASE}/documents/analyze-layout`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) throw new Error('Layout & lab analysis failed');
    return res.json();
  },

  async generateEvaluationReport(originalText: string, simplifiedText: string, referenceText?: string) {
    const res = await fetch(`${API_BASE}/evaluation/report`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        original_text: originalText,
        simplified_text: simplifiedText,
        reference_text: referenceText,
      }),
    });
    if (!res.ok) throw new Error('Evaluation report generation failed');
    return res.json();
  },

  async generateSimplification(
    text: string,
    documentId?: string,
    userId?: string,
    audienceLevel: string = 'grade_8',
    language: string = 'en'
  ): Promise<SimplificationResponse> {
    const res = await fetch(`${API_BASE}/simplification/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        document_id: documentId,
        user_id: userId,
        audience_level: audienceLevel,
        language: language,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || err.error || 'Simplification generation failed');
    }
    return res.json();
  },

  async streamSimplification(
    text: string,
    options: {
      documentId?: string;
      userId?: string;
      audienceLevel?: string;
      language?: string;
      onToken: (token: string, accumulated: string) => void;
      onComplete: (data: { id?: string; fullText: string; detectedTerms: DetectedTerm[] }) => void;
      onError?: (err: Error) => void;
    }
  ): Promise<void> {
    try {
      const res = await fetch(`${API_BASE}/simplification/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          document_id: options.documentId,
          user_id: options.userId,
          audience_level: options.audienceLevel || 'grade_8',
          language: options.language || 'en',
        }),
      });
      if (!res.ok || !res.body) {
        throw new Error(`Streaming failed: HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let accumulated = '';
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.startsWith('data: ')) {
            try {
              const payload = JSON.parse(trimmed.slice(6));
              if (payload.token) {
                accumulated += payload.token;
                options.onToken(payload.token, accumulated);
              }
              if (payload.is_final) {
                options.onComplete({
                  id: payload.id,
                  fullText: payload.full_text || accumulated,
                  detectedTerms: payload.detected_terms || []
                });
                return;
              }
            } catch {
              // ignore parse errors on partial chunks
            }
          }
        }
      }
    } catch (err) {
      if (options.onError) {
        options.onError(err instanceof Error ? err : new Error(String(err)));
      } else {
        throw err;
      }
    }
  },

  async verifySimplification(
    originalText: string,
    simplifiedText: string,
    simplificationId?: string
  ): Promise<VerificationResponse> {
    const res = await fetch(`${API_BASE}/simplification/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        original_text: originalText,
        simplified_text: simplifiedText,
        simplification_id: simplificationId,
      }),
    });
    if (!res.ok) throw new Error('Verification failed');
    return res.json();
  },

  async getSimplificationByDocumentId(documentId: string) {
    const res = await fetch(`${API_BASE}/simplification/document/${documentId}`);
    if (!res.ok) return null;
    return res.json();
  },

  async getSimplificationHistory(limit: number = 30) {
    const res = await fetch(`${API_BASE}/simplification/history?limit=${limit}`);
    if (!res.ok) return [];
    return res.json();
  },

  async getSimplificationFindings(simplificationId: string) {
    const res = await fetch(`${API_BASE}/simplification/${simplificationId}/findings`);
    if (!res.ok) return [];
    return res.json();
  },

  async autoRepairSimplification(originalText: string, draftText: string) {
    const res = await fetch(`${API_BASE}/simplification/auto-repair`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        original_text: originalText,
        draft_text: draftText,
      }),
    });
    if (!res.ok) throw new Error('Auto-repair request failed');
    return res.json();
  },

  async batchSimplification(texts: string[], documentId?: string, audienceLevel = 'grade_8', language = 'en') {
    const res = await fetch(`${API_BASE}/simplification/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        texts,
        document_id: documentId,
        audience_level: audienceLevel,
        language,
      }),
    });
    if (!res.ok) throw new Error('Batch simplification request failed');
    return res.json();
  },

  async calculateEvaluation(
    originalText: string,
    simplifiedText: string,
    referenceText?: string
  ): Promise<EvaluationResponse> {
    const res = await fetch(`${API_BASE}/evaluation/calculate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        original_text: originalText,
        simplified_text: simplifiedText,
        reference_text: referenceText,
      }),
    });
    if (!res.ok) throw new Error('Evaluation calculation failed');
    return res.json();
  },

  async analyzeExplainability(
    originalText: string,
    simplifiedText: string
  ): Promise<ExplainabilityResponse> {
    const res = await fetch(`${API_BASE}/explainability/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        original_text: originalText,
        simplified_text: simplifiedText,
      }),
    });
    if (!res.ok) throw new Error('Explainability analysis failed');
    return res.json();
  },

  async getDocumentHistory(limit: number = 50) {
    return cachedFetch(`${API_BASE}/documents/history?limit=${limit}`, 15000);
  },

  async getDocumentById(documentId: string) {
    return cachedFetch(`${API_BASE}/documents/${documentId}`, 30000);
  },

  async getDictionary(query?: string, limit: number = 2000) {
    const q = query ? `?query=${encodeURIComponent(query)}&limit=${limit}` : `?limit=${limit}`;
    return cachedFetch(`${API_BASE}/terminology/dictionary${q}`, 30000);
  },

  async getDatasets() {
    return cachedFetch(`${API_BASE}/datasets`, 60000);
  },

  async getExperiments() {
    return cachedFetch(`${API_BASE}/training/experiments`, 15000);
  },

  async startExperiment(config: { model_id: string; dataset_id: string; epochs: number; batch_size: number; learning_rate: number; seed: number }) {
    invalidateApiCache('training');
    const res = await fetch(`${API_BASE}/training/experiments`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    if (!res.ok) throw new Error('Failed to start experiment');
    return res.json();
  },

  async getEvaluationRuns(limit: number = 20) {
    return cachedFetch(`${API_BASE}/evaluation/runs?limit=${limit}`, 15000);
  },

  async getConfusionMatrix(runId?: string) {
    const url = runId
      ? `${API_BASE}/evaluation/confusion-matrix/${runId}`
      : `${API_BASE}/evaluation/confusion-matrix`;
    return cachedFetch(url, 30000);
  },

  async getEntityConfusionMatrix() {
    return cachedFetch(`${API_BASE}/evaluation/entity-confusion-matrix`, 30000);
  },

  async getEvaluationComparison() {
    return cachedFetch(`${API_BASE}/evaluation/comparison`, 25000);
  },

  async getTrainingStatus() {
    return cachedFetch(`${API_BASE}/training/status`, 10000);
  },

  async getTrainingModels() {
    return cachedFetch(`${API_BASE}/training/models`, 60000);
  },

  async getDashboardStats() {
    return cachedFetch(`${API_BASE}/dashboard/stats`, 15000);
  },

  async getReports() {
    return cachedFetch(`${API_BASE}/reports/`, 15000);
  },

  async getReportById(reportId: string) {
    return cachedFetch(`${API_BASE}/reports/${reportId}`, 30000);
  },

  async generateReport(data: { document_id?: string; simplification_id?: string; report_type?: string; title?: string }) {
    invalidateApiCache('reports');
    const res = await fetch(`${API_BASE}/reports/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    if (!res.ok) throw new Error('Failed to generate report');
    return res.json();
  },

  async deleteDocument(documentId: string) {
    invalidateApiCache('documents');
    invalidateApiCache('dashboard');
    const res = await fetch(`${API_BASE}/documents/${documentId}`, {
      method: 'DELETE',
    });
    if (!res.ok && res.status !== 404) throw new Error('Failed to delete document');
    return true;
  },

  async clearDocumentHistory(): Promise<{ success: boolean; message: string; cleared_count: number }> {
    invalidateApiCache();
    const res = await fetch(`${API_BASE}/documents/history/clear`, {
      method: 'DELETE',
    });
    if (!res.ok) throw new Error('Failed to clear document history');
    return res.json();
  },

  async getDatasetRecords(params?: {
    dataset?: 'med-easi' | 'noteaid' | 'medlineplus';
    split?: string;
    page?: number;
    limit?: number;
    query?: string;
  }) {
    const queryParts: string[] = [];
    if (params?.dataset) queryParts.push(`dataset=${encodeURIComponent(params.dataset)}`);
    if (params?.split) queryParts.push(`split=${encodeURIComponent(params.split)}`);
    if (params?.page) queryParts.push(`page=${params.page}`);
    if (params?.limit) queryParts.push(`limit=${params.limit}`);
    if (params?.query) queryParts.push(`query=${encodeURIComponent(params.query)}`);
    const qs = queryParts.length > 0 ? `?${queryParts.join('&')}` : '';
    return cachedFetch(`${API_BASE}/datasets/records${qs}`, 30000);
  },

  async getTestSamples(limit: number = 10) {
    return cachedFetch(`${API_BASE}/datasets/test-samples?limit=${limit}`, 60000);
  },

  async getDatasetInspection() {
    return cachedFetch(`${API_BASE}/datasets/inspection`, 60000);
  },

  async deleteReport(reportId: string) {
    invalidateApiCache('reports');
    const res = await fetch(`${API_BASE}/reports/${reportId}`, {
      method: 'DELETE',
    });
    if (!res.ok && res.status !== 404) throw new Error('Failed to delete report');
    return true;
  },

  async exportReport(reportId: string, format: string = 'md') {
    const res = await fetch(`${API_BASE}/reports/${reportId}/export?format=${format}`);
    if (!res.ok) throw new Error('Failed to export report');
    if (format === 'json') return res.json();
    return res.text();
  },

  async deidentifyPhi(text: string, mode: string = 'pseudonymize') {
    const res = await fetch(`${API_BASE}/phi/deidentify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, mode }),
    });
    if (!res.ok) throw new Error('Failed to de-identify PHI');
    return res.json();
  },

  async createFhirBundle(data: {
    document_id: string;
    original_text: string;
    simplified_text: string;
    filename?: string;
    detected_terms?: any[];
    preservation_score?: number;
  }) {
    const res = await fetch(`${API_BASE}/fhir/bundle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    if (!res.ok) throw new Error('Failed to generate FHIR bundle');
    return res.json();
  },

  async analyzeWordTokens(text: string, summaryText?: string): Promise<WordTokensResponse> {
    const res = await fetch(`${API_BASE}/terminology/analyze-words`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, summary_text: summaryText }),
    });
    if (!res.ok) throw new Error('Failed to analyze word tokens');
    return res.json();
  },

  async generatePureSummary(text: string, audienceLevel: string = 'grade_8', language: string = 'en'): Promise<PureSummaryResponse> {
    const res = await fetch(`${API_BASE}/simplification/pure-summary`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, audience_level: audienceLevel, language }),
    });
    if (!res.ok) throw new Error('Failed to generate pure summary');
    return res.json();
  },

  async getTokenClassificationMetrics() {
    return cachedFetch(`${API_BASE}/training/token-metrics`, 60000);
  },
};

