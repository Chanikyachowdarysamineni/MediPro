export type UserRole = 'admin' | 'user';

export interface Profile {
  id: string;
  role: UserRole;
  display_name: string | null;
  created_at: string;
}

export interface DocumentRecord {
  id: string;
  user_id: string;
  filename: string;
  file_type: string;
  file_size: number;
  source: 'upload' | 'scan';
  status: 'queued' | 'processing' | 'ocr' | 'completed' | 'failed';
  page_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentPage {
  id: string;
  document_id: string;
  page_number: number;
  extracted_text: string | null;
  ocr_confidence: number | null;
  ocr_status: 'pending' | 'processing' | 'completed' | 'failed' | 'n/a';
  text_corrected: string | null;
  created_at: string;
}

export interface SimplificationRecord {
  id: string;
  document_id: string;
  user_id: string;
  original_text: string;
  simplified_text: string;
  created_at: string;
}

export interface MedicalTerm {
  id: string;
  simplification_id: string;
  term: string;
  definition: string | null;
  context: string | null;
  source_title: string | null;
  source_url: string | null;
  retrieved_at: string | null;
  review_status: 'pending' | 'correct' | 'incorrect' | 'needs_review';
  source_supported: boolean;
}

export interface VerificationFinding {
  id: string;
  simplification_id: string;
  category: string;
  severity: 'info' | 'warning' | 'critical';
  original_text: string | null;
  generated_text: string | null;
  explanation: string | null;
  status: 'open' | 'reviewed' | 'resolved';
}

export interface DatasetRecord {
  id: string;
  name: string;
  source: string;
  license: string | null;
  sample_count: number;
  split_config: string | null;
  description: string | null;
  created_at: string;
}

export interface ModelRecord {
  id: string;
  name: string;
  family: string;
  version: string;
  checkpoint: string | null;
  description: string | null;
  created_at: string;
}

export interface ExperimentRecord {
  id: string;
  user_id: string;
  model_id: string | null;
  dataset_id: string | null;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  models?: Pick<ModelRecord, 'id' | 'name' | 'version'>;
  datasets?: Pick<DatasetRecord, 'id' | 'name'>;
}

export interface EvaluationRunRecord {
  id: string;
  user_id: string;
  experiment_id: string | null;
  model_id: string | null;
  dataset_id: string | null;
  sample_count: number;
  metrics: Record<string, unknown>;
  created_at: string;
  models?: Pick<ModelRecord, 'id' | 'name' | 'version'>;
  datasets?: Pick<DatasetRecord, 'id' | 'name'>;
}

export interface ConfusionMatrixRecord {
  id: string;
  evaluation_run_id: string;
  task: string;
  classes: string[];
  matrix: number[];
  created_at: string;
}

export interface ReportRecord {
  id: string;
  user_id: string;
  document_id: string | null;
  type: 'patient' | 'scientific';
  title: string;
  content: Record<string, unknown>;
  created_at: string;
}

export interface AuditEvent {
  id: string;
  user_id: string | null;
  action: string;
  resource: string | null;
  created_at: string;
}
