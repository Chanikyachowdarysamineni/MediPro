'use client';

import { useEffect, useState } from 'react';
import {
  FileText, Loader2, Download, FileBarChart, Plus, Trash2,
} from 'lucide-react';
import { AppShell } from '@/components/layout/app-shell';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Label } from '@/components/ui/label';
import { supabase } from '@/lib/supabase/client';
import { apiClient } from '@/lib/api-client';
import type { ReportRecord, SimplificationRecord, DocumentRecord } from '@/lib/types';
import { toast } from 'sonner';

export default function ReportsPage() {
  return (
    <AppShell>
      <div className="mx-auto max-w-5xl px-6 py-8">
        <ReportsContent />
      </div>
    </AppShell>
  );
}

function ReportsContent() {
  const [reports, setReports] = useState<ReportRecord[]>([]);
  const [simplifications, setSimplifications] = useState<Array<SimplificationRecord & { documents: { filename: string } }>>([]);
  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [clearingHistory, setClearingHistory] = useState(false);
  const [selectedSimplification, setSelectedSimplification] = useState('');

  async function handleClearAllHistory() {
    if (!window.confirm('Are you sure you want to clear all reports and document history? This will delete all generated reports, simplifications, and uploaded documents from the database.')) {
      return;
    }
    setClearingHistory(true);
    try {
      const res = await apiClient.clearDocumentHistory();
      setReports([]);
      setSimplifications([]);
      setSelectedSimplification('');
      toast.success(res.message || 'All reports and document history cleared');
    } catch (err) {
      toast.error('Failed to clear history: ' + (err instanceof Error ? err.message : String(err)));
    } finally {
      setClearingHistory(false);
    }
  }

  useEffect(() => {
    async function load() {
      try {
        const [beReports, beSimps] = await Promise.all([
          apiClient.getReports().catch(() => null),
          apiClient.getSimplificationHistory(50).catch(() => null)
        ]);
        if (beReports && beReports.length > 0) {
          setReports(beReports as ReportRecord[]);
        }
        if (beSimps && beSimps.length > 0) {
          setSimplifications(beSimps as any);
          if (beReports && beReports.length > 0) {
            setLoading(false);
            return;
          }
        }
      } catch (err) {
        console.warn('Backend reports unreachable, falling back to Supabase:', err);
      }

      const [reps, simps] = await Promise.all([
        supabase.from('reports').select('*').order('created_at', { ascending: false }),
        supabase.from('simplifications').select('*, documents ( filename )').order('created_at', { ascending: false }).limit(30),
      ]);
      setReports(prev => prev.length > 0 ? prev : (reps.data as ReportRecord[]) ?? []);
      setSimplifications(prev => prev.length > 0 ? prev : (simps.data as any) ?? []);
      setLoading(false);
    }
    load();
  }, []);

  async function generatePatientReport() {
    if (!selectedSimplification) {
      toast.error('Select a simplification first');
      return;
    }
    setGenerating(true);
    try {
      const simp = simplifications.find(s => s.id === selectedSimplification);
      if (!simp) throw new Error('Simplification not found');

      // Attempt FastAPI backend report creation
      try {
        const beReport = await apiClient.generateReport({
          simplification_id: selectedSimplification,
          document_id: simp.document_id,
          report_type: 'patient',
          title: `Patient Report — ${simp.documents?.filename ?? 'Document'}`
        });
        if (beReport) {
          setReports(prev => [beReport as ReportRecord, ...prev]);
          toast.success('Patient report generated via backend');
          setGenerating(false);
          return;
        }
      } catch (beErr) {
        console.warn('Backend generateReport failed, using Supabase fallback:', beErr);
      }

      // Fetch terms and findings
      const [termsRes, findingsRes] = await Promise.all([
        supabase.from('medical_terms').select('*').eq('simplification_id', selectedSimplification),
        supabase.from('verification_findings').select('*').eq('simplification_id', selectedSimplification),
      ]);

      const content = {
        document_filename: simp.documents?.filename,
        original_text: simp.original_text,
        simplified_text: simp.simplified_text,
        glossary: (termsRes.data ?? []).map((t: any) => ({
          term: t.term,
          definition: t.definition,
          source: t.source_title,
          source_url: t.source_url,
        })),
        verification_findings: (findingsRes.data ?? []).map((f: any) => ({
          category: f.category,
          severity: f.severity,
          explanation: f.explanation,
        })),
        generated_at: new Date().toISOString(),
        disclaimer: 'This simplified explanation is informational and not a substitute for professional medical advice.',
      };

      const { data, error } = await supabase
        .from('reports')
        .insert({
          document_id: simp.document_id,
          type: 'patient',
          title: `Patient Report — ${simp.documents?.filename ?? 'Document'}`,
          content,
        })
        .select()
        .single();

      if (error) throw error;
      setReports(prev => [data as ReportRecord, ...prev]);
      toast.success('Patient report generated');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to generate report');
    } finally {
      setGenerating(false);
    }
  }

  async function generateScientificReport() {
    setGenerating(true);
    try {
      // Fetch all experiments and evaluation runs
      const [expRes, evalRes] = await Promise.all([
        supabase.from('experiments').select('*, models(name,version), datasets(name)').eq('status', 'completed'),
        supabase.from('evaluation_runs').select('*, models(name,version), datasets(name)'),
      ]);

      const content = {
        experiments: (expRes.data ?? []).map((e: any) => ({
          model: `${e.models?.name} ${e.models?.version}`,
          dataset: e.datasets?.name,
          config: e.config,
          metrics: e.metrics,
          date: e.created_at,
        })),
        evaluation_runs: (evalRes.data ?? []).map((e: any) => ({
          model: `${e.models?.name} ${e.models?.version}`,
          dataset: e.datasets?.name,
          sample_count: e.sample_count,
          metrics: e.metrics,
          date: e.created_at,
        })),
        generated_at: new Date().toISOString(),
      };

      const { data, error } = await supabase
        .from('reports')
        .insert({
          type: 'scientific',
          title: `Scientific Evaluation Report — ${new Date().toLocaleDateString()}`,
          content,
        })
        .select()
        .single();

      if (error) throw error;
      setReports(prev => [data as ReportRecord, ...prev]);
      toast.success('Scientific report generated');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to generate report');
    } finally {
      setGenerating(false);
    }
  }

  function exportPdf(report: ReportRecord) {
    import('jspdf').then(({ jsPDF }) => {
      const doc = new jsPDF();
      let y = 20;
      doc.setFontSize(16);
      doc.text(report.title, 14, y);
      y += 10;
      doc.setFontSize(10);
      doc.text(`Generated: ${new Date(report.created_at).toLocaleString()}`, 14, y);
      y += 10;
      doc.text(`Type: ${report.type === 'patient' ? 'Patient-Friendly' : 'Scientific Evaluation'}`, 14, y);
      y += 10;
      doc.setFontSize(9);

      const content = report.content as any;
      if (report.type === 'patient') {
        doc.text('--- Original Text ---', 14, y); y += 7;
        const origLines = doc.splitTextToSize(content.original_text ?? '', 180);
        doc.text(origLines, 14, y); y += origLines.length * 5 + 5;
        doc.text('--- Simplified Explanation ---', 14, y); y += 7;
        const simpLines = doc.splitTextToSize(content.simplified_text ?? '', 180);
        doc.text(simpLines, 14, y); y += simpLines.length * 5 + 5;
        if (content.glossary?.length > 0) {
          doc.text('--- Medical Glossary ---', 14, y); y += 7;
          content.glossary.forEach((t: any) => {
            const lines = doc.splitTextToSize(`${t.term}: ${t.definition}`, 180);
            doc.text(lines, 14, y); y += lines.length * 5;
          });
        }
        if (content.verification_findings?.length > 0) {
          y += 5;
          doc.text('--- Verification Findings ---', 14, y); y += 7;
          content.verification_findings.forEach((f: any) => {
            const lines = doc.splitTextToSize(`[${f.severity.toUpperCase()}] ${f.category}: ${f.explanation}`, 180);
            doc.text(lines, 14, y); y += lines.length * 5;
          });
        }
        y += 10;
        doc.setFontSize(8);
        doc.setTextColor(100);
        const discLines = doc.splitTextToSize(content.disclaimer ?? '', 180);
        doc.text(discLines, 14, y);
      } else {
        if (content.experiments?.length > 0) {
          doc.text('--- Training Experiments ---', 14, y); y += 7;
          content.experiments.forEach((e: any) => {
            const lines = doc.splitTextToSize(`${e.model} | ${e.dataset} | BLEU: ${e.metrics?.final_bleu} | SARI: ${e.metrics?.final_sari}`, 180);
            doc.text(lines, 14, y); y += lines.length * 5;
          });
        }
        if (content.evaluation_runs?.length > 0) {
          y += 5;
          doc.text('--- Evaluation Runs ---', 14, y); y += 7;
          content.evaluation_runs.forEach((e: any) => {
            const lines = doc.splitTextToSize(`${e.model} | ${e.dataset} | Samples: ${e.sample_count} | BLEU: ${e.metrics?.bleu} | SARI: ${e.metrics?.sari}`, 180);
            doc.text(lines, 14, y); y += lines.length * 5;
          });
        }
      }

      doc.save(`${report.title.replace(/[^a-z0-9]/gi, '_')}.pdf`);
      toast.success('PDF exported');
    });
  }

  async function exportMarkdown(report: ReportRecord) {
    try {
      const res = await apiClient.exportReport(report.id, 'md');
      const blob = new Blob([typeof res === 'string' ? res : JSON.stringify(res, null, 2)], { type: 'text/markdown;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${report.title.replace(/[^a-z0-9]/gi, '_')}.md`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success('Markdown report downloaded');
    } catch (err) {
      toast.error('Failed to export markdown');
    }
  }

  async function exportHtml(report: ReportRecord) {
    try {
      const res = await apiClient.exportReport(report.id, 'html');
      const blob = new Blob([typeof res === 'string' ? res : String(res)], { type: 'text/html;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${report.title.replace(/[^a-z0-9]/gi, '_')}.html`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success('HTML report downloaded');
    } catch (err) {
      toast.error('Failed to export HTML');
    }
  }

  function exportCsv(report: ReportRecord) {
    const content = report.content as any;
    let csv = '';
    if (report.type === 'patient') {
      csv = 'Section,Content\n';
      csv += `"Original","${(content.original_text ?? '').replace(/"/g, '""')}"\n`;
      csv += `"Simplified","${(content.simplified_text ?? '').replace(/"/g, '""')}"\n`;
      if (content.glossary) {
        content.glossary.forEach((t: any) => {
          csv += `"Glossary: ${t.term}","${(t.definition ?? '').replace(/"/g, '""')}"\n`;
        });
      }
      if (content.verification_findings) {
        content.verification_findings.forEach((f: any) => {
          csv += `"[${f.severity}] ${f.category}","${(f.explanation ?? '').replace(/"/g, '""')}"\n`;
        });
      }
    } else {
      csv = 'Type,Model,Dataset,Metric,Value\n';
      content.experiments?.forEach((e: any) => {
        csv += `"Experiment","${e.model}","${e.dataset}","BLEU","${e.metrics?.final_bleu}"\n`;
        csv += `"Experiment","${e.model}","${e.dataset}","SARI","${e.metrics?.final_sari}"\n`;
      });
      content.evaluation_runs?.forEach((e: any) => {
        csv += `"Evaluation","${e.model}","${e.dataset}","BLEU","${e.metrics?.bleu}"\n`;
        csv += `"Evaluation","${e.model}","${e.dataset}","SARI","${e.metrics?.sari}"\n`;
      });
    }
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${report.title.replace(/[^a-z0-9]/gi, '_')}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success('CSV exported');
  }

  async function deleteReport(id: string) {
    try {
      await apiClient.deleteReport(id).catch(() => {});
      await supabase.from('reports').delete().eq('id', id);
      setReports(prev => prev.filter(r => r.id !== id));
      toast.success('Report deleted');
    } catch (err) {
      toast.error('Failed to delete report');
    }
  }

  if (loading) {
    return <div className="flex justify-center py-20"><Loader2 className="h-6 w-6 animate-spin text-primary" /></div>;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Clinical Reports & Export Hub</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Generate patient-friendly explanations, audit logs, and scientific evaluation summaries. Export as PDF, Markdown, HTML, CSV, or HL7 FHIR.
          </p>
        </div>
        <Button
          variant="outline"
          size="sm"
          onClick={handleClearAllHistory}
          disabled={(reports.length === 0 && simplifications.length === 0) || clearingHistory}
          className="text-xs text-destructive hover:bg-destructive/10 hover:text-destructive border-destructive/30"
          title="Clear all generated reports and document history"
        >
          {clearingHistory ? <Loader2 className="h-3.5 w-3.5 animate-spin mr-1.5" /> : <Trash2 className="h-3.5 w-3.5 mr-1.5" />}
          Clear All History
        </Button>
      </div>

      <Tabs defaultValue="generate">
        <TabsList>
          <TabsTrigger value="generate">Generate</TabsTrigger>
          <TabsTrigger value="history">History ({reports.length})</TabsTrigger>
        </TabsList>

        <TabsContent value="generate" className="space-y-4">
          {/* Patient report */}
          <Card className="shadow-none">
            <CardHeader>
              <CardTitle className="text-base flex items-center gap-2">
                <FileText className="h-4 w-4 text-primary" />
                Patient-Friendly Medical Explanation
              </CardTitle>
              <CardDescription>Generate a report from a simplification, including glossary and verification findings.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <Label>Select simplification</Label>
                <Select value={selectedSimplification} onValueChange={setSelectedSimplification}>
                  <SelectTrigger><SelectValue placeholder="Choose a simplification…" /></SelectTrigger>
                  <SelectContent>
                    {simplifications.map(s => (
                      <SelectItem key={s.id} value={s.id}>
                        {s.documents?.filename ?? 'Unknown'} — {new Date(s.created_at).toLocaleDateString()}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <Button onClick={generatePatientReport} disabled={generating || !selectedSimplification}>
                {generating ? <Loader2 className="h-4 w-4 mr-2 animate-spin" /> : <Plus className="h-4 w-4 mr-2" />}
                Generate patient report
              </Button>
            </CardContent>
          </Card>

          {/* Scientific report */}
          <Card className="shadow-none">
            <CardHeader>
              <CardTitle className="text-base flex items-center gap-2">
                <FileBarChart className="h-4 w-4 text-primary" />
                Scientific Model Evaluation Report
              </CardTitle>
              <CardDescription>Generate a report from all stored experiments and evaluation runs.</CardDescription>
            </CardHeader>
            <CardContent>
              <Button onClick={generateScientificReport} disabled={generating}>
                {generating ? <Loader2 className="h-4 w-4 mr-2 animate-spin" /> : <Plus className="h-4 w-4 mr-2" />}
                Generate scientific report
              </Button>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="history">
          {reports.length === 0 ? (
            <Card className="shadow-none">
              <CardContent className="pt-6">
                <div className="flex flex-col items-center py-12 text-center">
                  <FileText className="h-10 w-10 text-muted-foreground mb-3" />
                  <p className="text-sm font-medium">No reports generated yet</p>
                  <p className="text-xs text-muted-foreground mt-1">Generate a patient or scientific report to see it here.</p>
                </div>
              </CardContent>
            </Card>
          ) : (
            <div className="space-y-3">
              {reports.map(report => (
                <Card key={report.id} className="shadow-none">
                  <CardContent className="py-4">
                    <div className="flex items-center justify-between gap-4">
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 mb-1">
                          <p className="text-sm font-medium truncate">{report.title}</p>
                          <Badge variant={report.type === 'patient' ? 'default' : 'secondary'}>
                            {report.type === 'patient' ? 'Patient' : 'Scientific'}
                          </Badge>
                        </div>
                        <p className="text-xs text-muted-foreground">{new Date(report.created_at).toLocaleString()}</p>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0 flex-wrap justify-end">
                        <Button variant="outline" size="sm" onClick={() => exportPdf(report)}>
                          <Download className="h-3.5 w-3.5 mr-1" />
                          PDF
                        </Button>
                        <Button variant="outline" size="sm" onClick={() => exportMarkdown(report)}>
                          <FileText className="h-3.5 w-3.5 mr-1" />
                          MD
                        </Button>
                        <Button variant="outline" size="sm" onClick={() => exportHtml(report)}>
                          <Download className="h-3.5 w-3.5 mr-1" />
                          HTML
                        </Button>
                        <Button variant="outline" size="sm" onClick={() => exportCsv(report)}>
                          <Download className="h-3.5 w-3.5 mr-1" />
                          CSV
                        </Button>
                        <Button variant="ghost" size="sm" onClick={() => deleteReport(report.id)}>
                          <Trash2 className="h-3.5 w-3.5 text-destructive" />
                        </Button>
                      </div>
                    </div>
                  </CardContent>
                </Card>
              ))}
            </div>
          )}
        </TabsContent>
      </Tabs>
    </div>
  );
}
