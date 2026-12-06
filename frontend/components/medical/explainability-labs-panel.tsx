'use client';

import {
  Brain, FlaskConical, ExternalLink, AlertTriangle, CheckCircle2,
  ShieldAlert, Info, Download, Layers, Sparkles
} from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Alert, AlertDescription } from '@/components/ui/alert';
import type {
  ExplainabilityResponse,
  AcronymDisambiguateResponse,
  LayoutAnalysisResponse
} from '@/lib/api-client';
import { cn } from '@/lib/utils';

interface ExplainabilityLabsPanelProps {
  explainability: ExplainabilityResponse | null;
  acronyms: AcronymDisambiguateResponse | null;
  layoutData: LayoutAnalysisResponse | null;
  evalReport: any | null;
  loading?: boolean;
  onDownloadEvalReport?: () => void;
}

export function ExplainabilityLabsPanel({
  explainability,
  acronyms,
  layoutData,
  evalReport,
  loading,
  onDownloadEvalReport
}: ExplainabilityLabsPanelProps) {
  return (
    <div className="space-y-4">
      {/* 1. Laboratory Value Interpretation (Strict Patient Value vs Reference Range Separation) */}
      <Card className="shadow-none border-border">
        <CardHeader className="py-2.5 px-4 bg-secondary/30 border-b border-border">
          <CardTitle className="text-xs font-semibold flex items-center gap-2">
            <FlaskConical className="h-4 w-4 text-primary" />
            Structured Laboratory Value Interpretation
            <Badge variant="secondary" className="ml-auto text-[10px]">
              {layoutData?.lab_panels?.length || 0} Tests Parsed
            </Badge>
          </CardTitle>
        </CardHeader>
        <CardContent className="p-3">
          {layoutData && layoutData.lab_panels && layoutData.lab_panels.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="py-1.5 pr-3 font-medium">Test Name</th>
                    <th className="py-1.5 pr-3 font-medium">Measured Value</th>
                    <th className="py-1.5 pr-3 font-medium">Healthy Reference Range</th>
                    <th className="py-1.5 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/50">
                  {layoutData.lab_panels.map((lab, idx) => (
                    <tr key={idx}>
                      <td className="py-1.5 pr-3 font-medium">{lab.test_name}</td>
                      <td className="py-1.5 pr-3 font-mono font-semibold">
                        {lab.measured_value} {lab.unit}
                      </td>
                      <td className="py-1.5 pr-3 text-muted-foreground font-mono">
                        {lab.reference_range}
                      </td>
                      <td className="py-1.5">
                        <Badge
                          variant="outline"
                          className={cn(
                            'text-[10px]',
                            lab.abnormality_status === 'HIGH' && 'bg-rose-50 text-rose-700 border-rose-300 dark:bg-rose-950/40 dark:text-rose-300',
                            lab.abnormality_status === 'LOW' && 'bg-amber-50 text-amber-700 border-amber-300 dark:bg-amber-950/40 dark:text-amber-300',
                            lab.abnormality_status === 'NORMAL' && 'bg-emerald-50 text-emerald-700 border-emerald-300 dark:bg-emerald-950/40 dark:text-emerald-300',
                            lab.abnormality_status === 'UNKNOWN' && 'bg-slate-50 text-slate-600 border-slate-300'
                          )}
                        >
                          {lab.abnormality_status}
                        </Badge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-xs text-muted-foreground">
              No structured laboratory panels with numeric test values detected in this note.
            </p>
          )}
        </CardContent>
      </Card>

      {/* 2. Context-Aware Medical Acronym Disambiguation */}
      <Card className="shadow-none border-border">
        <CardHeader className="py-2.5 px-4 bg-secondary/30 border-b border-border">
          <CardTitle className="text-xs font-semibold flex items-center gap-2">
            <Layers className="h-4 w-4 text-primary" />
            Context-Aware Acronym Disambiguation
            <Badge variant="secondary" className="ml-auto text-[10px]">
              {acronyms?.acronyms?.length || 0} Polysemous Acronyms
            </Badge>
          </CardTitle>
        </CardHeader>
        <CardContent className="p-3 space-y-2">
          {acronyms && acronyms.acronyms.length > 0 ? (
            acronyms.acronyms.map((ac, idx) => (
              <div key={idx} className="rounded-md border border-border p-2.5 text-xs space-y-1.5 bg-background">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Badge variant="outline" className="font-mono font-bold">{ac.original_acronym}</Badge>
                    <span className="font-semibold text-foreground">→ {ac.predicted_expansion}</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Badge variant="secondary" className="text-[10px]">
                      {ac.clinical_specialty_detected}
                    </Badge>
                    <Badge
                      variant={ac.requires_clarification ? 'destructive' : 'outline'}
                      className="text-[10px]"
                    >
                      {ac.requires_clarification ? 'Clarification Needed' : `Conf: ${Math.round(ac.confidence_score * 100)}%`}
                    </Badge>
                  </div>
                </div>
                <p className="text-[11px] text-muted-foreground">{ac.disambiguation_explanation}</p>
                {ac.supporting_contextual_terms.length > 0 && (
                  <div className="text-[11px] text-muted-foreground">
                    <strong>Contextual evidence:</strong> {ac.supporting_contextual_terms.join(', ')}
                  </div>
                )}
                <div className="text-[11px] text-muted-foreground/80">
                  <strong>Alternative meanings:</strong> {ac.alternative_meanings.join(' | ')}
                </div>
              </div>
            ))
          ) : (
            <p className="text-xs text-muted-foreground">
              No polysemous clinical acronyms (e.g., MS, PE, CA, MI, CVA, DM, PT, RA) required disambiguation in this excerpt.
            </p>
          )}
        </CardContent>
      </Card>

      {/* 3. Three-Level Explainable AI */}
      {explainability && (
        <Card className="shadow-none border-border">
          <CardHeader className="py-2.5 px-4 bg-primary/5 border-b border-border">
            <CardTitle className="text-xs font-semibold flex items-center gap-2">
              <Brain className="h-4 w-4 text-primary" />
              3-Level Explainable AI (XAI) &amp; Attribution Analysis
            </CardTitle>
            <CardDescription className="text-[11px]">
              {explainability.interpretability_methodology || 'Term provenance, sentence transformation alignment, and leave-one-out semantic perturbation sensitivity.'}
            </CardDescription>
          </CardHeader>
          <CardContent className="p-3 space-y-4">
            {/* Level 3: Token Sensitivity Attribution */}
            {explainability.level_c_model_attribution && explainability.level_c_model_attribution.length > 0 && (
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold flex items-center gap-1.5">
                    <Sparkles className="h-3.5 w-3.5 text-amber-500" />
                    Level 3: Token Sensitivity Attribution (Leave-One-Out Semantic Perturbation)
                  </span>
                  <Badge variant="outline" className="text-[10px]">
                    Sensitivity ≠ Clinical Causality
                  </Badge>
                </div>
                <div className="flex flex-wrap gap-1 p-2.5 rounded-md border border-border bg-secondary/20">
                  {explainability.level_c_model_attribution.slice(0, 60).map((tok, i) => (
                    <span
                      key={i}
                      title={`Sensitivity score: ${tok.attribution_score} | Biomedical: ${tok.is_biomedical_concept ? 'Yes' : 'No'} (Perturbation sensitivity, not causal proof)`}
                      className={cn(
                        'px-1.5 py-0.5 rounded text-[11px] font-mono border',
                        tok.importance_level === 'high'
                          ? 'bg-amber-200/80 text-amber-950 border-amber-400 font-semibold dark:bg-amber-900/60 dark:text-amber-100'
                          : tok.importance_level === 'medium'
                          ? 'bg-blue-100/70 text-blue-900 border-blue-200 dark:bg-blue-950/50 dark:text-blue-200'
                          : 'bg-background text-muted-foreground border-border/50'
                      )}
                    >
                      {tok.token}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Level 1: Knowledge Grounding & Citations */}
            <div className="space-y-2">
              <div className="text-xs font-semibold">Level 1: Verified Term Grounding &amp; Citations</div>
              <div className="grid gap-2 sm:grid-cols-2 max-h-60 overflow-y-auto pr-1">
                {(explainability.level_a_term_explainability || explainability.detected_terms_analysis || []).slice(0, 12).map((t: any, i: number) => (
                  <div key={i} className="rounded border border-border p-2 text-xs space-y-1 bg-card">
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-semibold">{t.term}</span>
                      {t.grounded_in_kb ? (
                        <Badge variant="outline" className="text-[9px] bg-emerald-50 text-emerald-700 border-emerald-300">
                          <CheckCircle2 className="h-2.5 w-2.5 mr-1" /> Grounded
                        </Badge>
                      ) : (
                        <Badge variant="destructive" className="text-[9px]">
                          Requires Clinician Review
                        </Badge>
                      )}
                    </div>
                    <p className="text-[11px] text-muted-foreground line-clamp-2">
                      {t.simplified_explanation || t.retrieved_explanation}
                    </p>
                    {t.source_url && (
                      <a
                        href={t.source_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-[10px] text-primary hover:underline inline-flex items-center gap-1"
                      >
                        {t.retrieved_knowledge_source || t.source_reference || 'MedlinePlus'}
                        <ExternalLink className="h-2.5 w-2.5" />
                      </a>
                    )}
                  </div>
                ))}
              </div>
            </div>

            {/* Level 2: Sentence Alignments */}
            {explainability.level_b_sentence_explainability && explainability.level_b_sentence_explainability.length > 0 && (
              <div className="space-y-2">
                <div className="text-xs font-semibold">Level 2: Sentence Transformation Alignments</div>
                <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                  {explainability.level_b_sentence_explainability.slice(0, 6).map((s: any, idx: number) => (
                    <div key={idx} className="rounded border border-border p-2 text-[11px] space-y-1 bg-secondary/20">
                      <div><strong className="text-muted-foreground">Original:</strong> {s.original_sentence}</div>
                      <div><strong className="text-primary">Simplified:</strong> {s.simplified_sentence}</div>
                      <div className="flex flex-wrap gap-1.5 pt-0.5">
                        <Badge variant="outline" className="text-[9px]">
                          Cosine Sim: {((s.semantic_similarity || 0) * 100).toFixed(1)}%
                        </Badge>
                        {Array.isArray(s.transformations) && s.transformations.map((tr: any, j: number) => (
                          <Badge key={j} variant="secondary" className="text-[9px]">
                            {typeof tr === 'string' ? tr : tr.type}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* 4. Unified Evaluation Metrics & Report Download */}
      {evalReport?.metrics && (
        <Card className="shadow-none border-border">
          <CardHeader className="py-2.5 px-4 bg-secondary/30 border-b border-border flex flex-row items-center justify-between">
            <div>
              <CardTitle className="text-xs font-semibold">Unified Clinical Evaluation Report</CardTitle>
              <CardDescription className="text-[11px]">
                Automated metrics only — high readability or overlap never replaces clinical validation.
              </CardDescription>
            </div>
            {onDownloadEvalReport && (
              <Button variant="outline" size="sm" onClick={onDownloadEvalReport} className="h-7 text-xs">
                <Download className="h-3 w-3 mr-1" /> Download Report JSON
              </Button>
            )}
          </CardHeader>
          <CardContent className="p-3 grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
            <div className="rounded border border-border p-2">
              <div className="font-bold text-sm">{evalReport.metrics.semantic_similarity}</div>
              <div className="text-[11px] text-muted-foreground">Cosine Similarity</div>
            </div>
            <div className="rounded border border-border p-2">
              <div className="font-bold text-sm">{evalReport.metrics.clinical_preservation?.score}%</div>
              <div className="text-[11px] text-muted-foreground">10-Dim CPS Score</div>
            </div>
            <div className="rounded border border-border p-2">
              <div className="font-bold text-sm">{evalReport.metrics.critical_discrepancy_rate ?? 0}%</div>
              <div className="text-[11px] text-muted-foreground">Critical Discrepancy</div>
            </div>
            <div className="rounded border border-border p-2">
              <div className="font-bold text-sm">-{evalReport.metrics.complexity_reduction}%</div>
              <div className="text-[11px] text-muted-foreground">Complexity Reduction</div>
            </div>
          </CardContent>
        </Card>
      )}

      {loading && (
        <Alert>
          <Info className="h-4 w-4" />
          <AlertDescription className="text-xs">Updating explainability, acronym resolution, and evaluation report…</AlertDescription>
        </Alert>
      )}
    </div>
  );
}
