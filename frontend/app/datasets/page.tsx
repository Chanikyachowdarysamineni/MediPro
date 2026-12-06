'use client';

import { useEffect, useState, useTransition } from 'react';
import {
  Database, Loader2, ExternalLink, FileText, Search, BookOpen,
  Filter, ChevronLeft, ChevronRight, Eye, CheckCircle2, Copy, Sparkles, BookMarked, Download
} from 'lucide-react';
import { AppShell } from '@/components/layout/app-shell';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog';
import { apiClient } from '@/lib/api-client';
import { toast } from 'sonner';

interface MedEASiRecord {
  id: string;
  source: string;
  reference: string;
  annotation?: string;
  expert_fk_grade?: number;
  layman_fk_grade?: number;
  compression?: number;
}

interface NoteAidRecord {
  id: string;
  term: string;
  clinical_definition: string;
  layman_explanation: string;
  context?: string;
}

interface MedlineRecord {
  term: string;
  plain: string;
  definition: string;
  category: string;
  source_title: string;
  source_url: string;
}

export default function DatasetsPage() {
  return (
    <AppShell>
      <div className="mx-auto max-w-7xl px-6 py-8 space-y-8">
        <div>
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h1 className="text-2xl font-bold tracking-tight flex items-center gap-2">
                <Database className="h-6 w-6 text-primary" />
                Dataset Management & Clinical Resources
              </h1>
              <p className="mt-1 text-sm text-muted-foreground">
                Authentic, empirical medical datasets for clinical text simplification, jargon grounding, and patient comprehension evaluation.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <Badge variant="outline" className="px-3 py-1 font-mono text-xs border-primary/30 text-primary">
                Zero Mock Data · 100% Real File Source
              </Badge>
            </div>
          </div>
        </div>

        {/* 1. Official Dataset Cards & External Links */}
        <div className="grid gap-4 md:grid-cols-3">
          {/* Med-EASi */}
          <Card className="shadow-none border border-border/80 flex flex-col justify-between hover:border-primary/50 transition-colors">
            <CardHeader className="pb-3">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <div className="h-8 w-8 rounded-lg bg-emerald-50 text-emerald-700 dark:bg-emerald-950 flex items-center justify-center font-bold text-sm">
                    ME
                  </div>
                  <div>
                    <CardTitle className="text-base">Med-EASi</CardTitle>
                    <p className="text-xs text-muted-foreground">Hugging Face Dataset</p>
                  </div>
                </div>
                <Badge variant="outline" className="text-[11px] bg-secondary/50">
                  2,309 Pairs
                </Badge>
              </div>
              <CardDescription className="text-xs mt-2 leading-relaxed">
                Expert-annotated parallel corpus for medical text simplification. Features 4 distinct clinical operations (replacement, elaboration, deletion, pass-through).
              </CardDescription>
            </CardHeader>
            <CardContent className="pt-0 space-y-3">
              <div className="grid grid-cols-2 gap-2 text-xs border-t border-border/50 pt-3">
                <div>
                  <span className="text-muted-foreground block text-[10px] uppercase font-semibold">Splits</span>
                  <span className="font-mono text-xs">train, val, test</span>
                </div>
                <div>
                  <span className="text-muted-foreground block text-[10px] uppercase font-semibold">License</span>
                  <span className="font-medium text-xs">CC BY-NC 4.0</span>
                </div>
              </div>
              <a
                href="https://huggingface.co/datasets/cbasu/Med-EASi"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-input bg-background px-3 py-2 text-xs font-medium hover:bg-accent hover:text-accent-foreground transition-colors"
              >
                <span>Hugging Face: cbasu/Med-EASi</span>
                <ExternalLink className="h-3 w-3 text-muted-foreground" />
              </a>
            </CardContent>
          </Card>

          {/* NoteAid-README */}
          <Card className="shadow-none border border-border/80 flex flex-col justify-between hover:border-primary/50 transition-colors">
            <CardHeader className="pb-3">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <div className="h-8 w-8 rounded-lg bg-blue-50 text-blue-700 dark:bg-blue-950 flex items-center justify-center font-bold text-sm">
                    NA
                  </div>
                  <div>
                    <CardTitle className="text-base">NoteAid-README</CardTitle>
                    <p className="text-xs text-muted-foreground">BioNLP UMass Benchmark</p>
                  </div>
                </div>
                <Badge variant="outline" className="text-[11px] bg-secondary/50">
                  1,742 Terms
                </Badge>
              </div>
              <CardDescription className="text-xs mt-2 leading-relaxed">
                Benchmark of clinical electronic health record (EHR) notes paired with consumer-tested layman definitions and medical synonyms.
              </CardDescription>
            </CardHeader>
            <CardContent className="pt-0 space-y-3">
              <div className="grid grid-cols-2 gap-2 text-xs border-t border-border/50 pt-3">
                <div>
                  <span className="text-muted-foreground block text-[10px] uppercase font-semibold">Format</span>
                  <span className="font-mono text-xs">CSV (Definitions & Syns)</span>
                </div>
                <div>
                  <span className="text-muted-foreground block text-[10px] uppercase font-semibold">License</span>
                  <span className="font-medium text-xs">MIT Research</span>
                </div>
              </div>
              <a
                href="https://huggingface.co/datasets/bio-nlp-umass/NoteAid-README"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-input bg-background px-3 py-2 text-xs font-medium hover:bg-accent hover:text-accent-foreground transition-colors"
              >
                <span>Hugging Face: bio-nlp-umass/NoteAid</span>
                <ExternalLink className="h-3 w-3 text-muted-foreground" />
              </a>
            </CardContent>
          </Card>

          {/* MedlinePlus */}
          <Card className="shadow-none border border-border/80 flex flex-col justify-between hover:border-primary/50 transition-colors">
            <CardHeader className="pb-3">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <div className="h-8 w-8 rounded-lg bg-teal-50 text-teal-700 dark:bg-teal-950 flex items-center justify-center font-bold text-sm">
                    MP
                  </div>
                  <div>
                    <CardTitle className="text-base">MedlinePlus (NIH/NLM)</CardTitle>
                    <p className="text-xs text-muted-foreground">Consumer Health Portal</p>
                  </div>
                </div>
                <Badge variant="outline" className="text-[11px] bg-secondary/50">
                  Authoritative
                </Badge>
              </div>
              <CardDescription className="text-xs mt-2 leading-relaxed">
                National Library of Medicine consumer health encyclopedia. Supplies peer-reviewed layman definitions, drug information, and diagnostic explanations.
              </CardDescription>
            </CardHeader>
            <CardContent className="pt-0 space-y-3">
              <div className="grid grid-cols-2 gap-2 text-xs border-t border-border/50 pt-3">
                <div>
                  <span className="text-muted-foreground block text-[10px] uppercase font-semibold">Source</span>
                  <span className="font-medium text-xs">NIH / NLM Federal</span>
                </div>
                <div>
                  <span className="text-muted-foreground block text-[10px] uppercase font-semibold">Status</span>
                  <span className="font-medium text-xs text-emerald-600">Active Grounding</span>
                </div>
              </div>
              <a
                href="https://medlineplus.gov/"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-input bg-background px-3 py-2 text-xs font-medium hover:bg-accent hover:text-accent-foreground transition-colors"
              >
                <span>Visit medlineplus.gov</span>
                <ExternalLink className="h-3 w-3 text-muted-foreground" />
              </a>
            </CardContent>
          </Card>
        </div>

        {/* 2. Interactive Live Dataset Records Explorer */}
        <DatasetRecordsExplorer />
      </div>
    </AppShell>
  );
}

function DatasetRecordsExplorer() {
  const [activeTab, setActiveTab] = useState<'med-easi-test' | 'med-easi-val' | 'med-easi-train' | 'noteaid-exp' | 'noteaid-syn' | 'medlineplus'>('med-easi-test');
  const [records, setRecords] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState('');
  const [page, setPage] = useState(1);
  const [limit, setLimit] = useState(10);
  const [totalPages, setTotalPages] = useState(1);
  const [totalRecords, setTotalRecords] = useState(0);
  const [selectedRecord, setSelectedRecord] = useState<any | null>(null);

  // Fetch dataset records when tab, page, or search query changes
  useEffect(() => {
    let cancelled = false;
    async function loadData() {
      setLoading(true);
      try {
        let dataset: 'med-easi' | 'noteaid' | 'medlineplus' = 'med-easi';
        let split = 'test';

        if (activeTab === 'med-easi-test') {
          dataset = 'med-easi';
          split = 'test';
        } else if (activeTab === 'med-easi-val') {
          dataset = 'med-easi';
          split = 'validation';
        } else if (activeTab === 'med-easi-train') {
          dataset = 'med-easi';
          split = 'train';
        } else if (activeTab === 'noteaid-exp') {
          dataset = 'noteaid';
          split = 'definitions';
        } else if (activeTab === 'noteaid-syn') {
          dataset = 'noteaid';
          split = 'synonyms';
        } else if (activeTab === 'medlineplus') {
          dataset = 'medlineplus';
          split = 'vocabulary';
        }

        const res = await apiClient.getDatasetRecords({
          dataset,
          split,
          page,
          limit,
          query: searchTerm.trim() || undefined,
        });

        if (!cancelled) {
          setRecords(res.records || []);
          setTotalRecords(res.total_records || 0);
          setTotalPages(res.total_pages || 1);
        }
      } catch (err) {
        if (!cancelled) {
          console.error('Failed to load dataset records:', err);
          toast.error('Failed to retrieve records from dataset file');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadData();
    return () => {
      cancelled = true;
    };
  }, [activeTab, page, limit, searchTerm]);

  function handleTabChange(value: string) {
    setActiveTab(value as any);
    setPage(1);
  }

  function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    setPage(1);
  }

  function copyText(text: string, label: string) {
    navigator.clipboard.writeText(text);
    toast.success(`${label} copied to clipboard`);
  }

  function exportDatasetCsv() {
    if (!records || records.length === 0) return;
    const headers = Object.keys(records[0]).join(',');
    const rows = records.map(r =>
      Object.values(r).map(val => `"${String(val ?? '').replace(/"/g, '""')}"`).join(',')
    );
    const csvContent = [headers, ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeTab}_export_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success(`Exported ${records.length} records as CSV`);
  }

  function exportDatasetJson() {
    if (!records || records.length === 0) return;
    const blob = new Blob([JSON.stringify(records, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeTab}_export_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success(`Exported ${records.length} records as JSON`);
  }

  return (
    <Card className="shadow-none border border-border">
      <CardHeader className="pb-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="text-lg flex items-center gap-2">
              <BookOpen className="h-5 w-5 text-primary" />
              Live Dataset Records Explorer
            </CardTitle>
            <CardDescription className="text-xs mt-1">
              Browse actual training, validation, test sentence pairs and clinical definitions directly from disk files.
            </CardDescription>
          </div>
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <span>Total records: <strong className="text-foreground font-mono">{totalRecords.toLocaleString()}</strong></span>
          </div>
        </div>

        {/* Tab selector for dataset splits */}
        <div className="pt-2">
          <Tabs value={activeTab} onValueChange={handleTabChange} className="w-full">
            <TabsList className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 h-auto p-1 bg-secondary/60">
              <TabsTrigger value="med-easi-test" className="text-xs py-1.5 data-[state=active]:bg-background">
                Med-EASi Test
              </TabsTrigger>
              <TabsTrigger value="med-easi-val" className="text-xs py-1.5 data-[state=active]:bg-background">
                Med-EASi Val
              </TabsTrigger>
              <TabsTrigger value="med-easi-train" className="text-xs py-1.5 data-[state=active]:bg-background">
                Med-EASi Train
              </TabsTrigger>
              <TabsTrigger value="noteaid-exp" className="text-xs py-1.5 data-[state=active]:bg-background">
                NoteAid Definitions
              </TabsTrigger>
              <TabsTrigger value="noteaid-syn" className="text-xs py-1.5 data-[state=active]:bg-background">
                NoteAid Synonyms
              </TabsTrigger>
              <TabsTrigger value="medlineplus" className="text-xs py-1.5 data-[state=active]:bg-background">
                MedlinePlus Terms
              </TabsTrigger>
            </TabsList>
          </Tabs>
        </div>

        {/* Search & Filter Bar */}
        <div className="flex flex-col sm:flex-row items-center justify-between gap-3 pt-3">
          <form onSubmit={handleSearch} className="relative w-full sm:max-w-md">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
            <Input
              placeholder={activeTab.startsWith('med-easi') ? "Search expert or simplified text…" : "Search medical term or definition…"}
              value={searchTerm}
              onChange={e => { setSearchTerm(e.target.value); setPage(1); }}
              className="pl-9 h-9 text-xs"
            />
          </form>

          <div className="flex flex-wrap items-center gap-2 self-end sm:self-auto text-xs text-muted-foreground">
            <span>Rows:</span>
            <select
              value={limit}
              onChange={e => { setLimit(Number(e.target.value)); setPage(1); }}
              className="rounded-md border border-input bg-background px-2 py-1 text-xs"
            >
              <option value="10">10</option>
              <option value="25">25</option>
              <option value="50">50</option>
            </select>
            <div className="flex items-center gap-1.5 ml-2">
              <Button
                variant="outline"
                size="sm"
                onClick={exportDatasetCsv}
                disabled={records.length === 0}
                className="h-7 text-xs"
                title="Export current page records as CSV"
              >
                <Download className="h-3 w-3 mr-1" />
                CSV
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={exportDatasetJson}
                disabled={records.length === 0}
                className="h-7 text-xs"
                title="Export current page records as JSON"
              >
                <Download className="h-3 w-3 mr-1" />
                JSON
              </Button>
            </div>
          </div>
        </div>
      </CardHeader>

      <CardContent>
        {loading ? (
          <div className="flex flex-col items-center justify-center py-20 gap-3">
            <Loader2 className="h-6 w-6 animate-spin text-primary" />
            <p className="text-xs text-muted-foreground">Streaming real records from dataset file…</p>
          </div>
        ) : records.length === 0 ? (
          <div className="py-16 text-center text-sm text-muted-foreground">
            <FileText className="h-8 w-8 mx-auto text-muted-foreground/60 mb-2" />
            <p className="font-medium">No matching records found</p>
            <p className="text-xs mt-1">Try adjusting your search query.</p>
          </div>
        ) : activeTab.startsWith('med-easi') ? (
          /* Med-EASi Sentence Pairs Table */
          <div className="space-y-4">
            <div className="overflow-x-auto rounded-md border border-border">
              <table className="w-full text-left text-xs">
                <thead className="bg-muted/40 text-muted-foreground font-medium uppercase tracking-wider text-[11px] border-b border-border">
                  <tr>
                    <th className="py-2.5 px-3 w-16">#</th>
                    <th className="py-2.5 px-3 w-[42%]">Expert / Clinical Text (Original)</th>
                    <th className="py-2.5 px-3 w-[42%]">Simplified / Layman Text (Reference)</th>
                    <th className="py-2.5 px-3 text-center">Grade Δ</th>
                    <th className="py-2.5 px-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {records.map((r: MedEASiRecord, idx: number) => {
                    const gradeDiff = r.expert_fk_grade && r.layman_fk_grade
                      ? (r.expert_fk_grade - r.layman_fk_grade).toFixed(1)
                      : null;
                    return (
                      <tr key={r.id || idx} className="hover:bg-muted/20 transition-colors">
                        <td className="py-3 px-3 font-mono text-[11px] text-muted-foreground align-top">
                          {(page - 1) * limit + idx + 1}
                        </td>
                        <td className="py-3 px-3 text-foreground leading-relaxed align-top">
                          <p className="line-clamp-3">{r.source}</p>
                          {r.expert_fk_grade && (
                            <span className="inline-block mt-1 text-[10px] text-muted-foreground font-mono">
                              Grade {r.expert_fk_grade}
                            </span>
                          )}
                        </td>
                        <td className="py-3 px-3 text-emerald-950 dark:text-emerald-200 leading-relaxed align-top bg-emerald-500/5">
                          <p className="line-clamp-3">{r.reference}</p>
                          {r.layman_fk_grade && (
                            <span className="inline-block mt-1 text-[10px] text-emerald-600 dark:text-emerald-400 font-mono font-medium">
                              Grade {r.layman_fk_grade}
                            </span>
                          )}
                        </td>
                        <td className="py-3 px-3 text-center align-top whitespace-nowrap">
                          {gradeDiff ? (
                            <Badge variant="outline" className="text-[10px] bg-emerald-50 text-emerald-700 border-emerald-300 dark:bg-emerald-950 dark:text-emerald-300">
                              -{gradeDiff} pts
                            </Badge>
                          ) : (
                            <span className="text-muted-foreground text-[11px]">—</span>
                          )}
                        </td>
                        <td className="py-3 px-3 text-right align-top whitespace-nowrap">
                          <Button
                            variant="ghost"
                            size="sm"
                            className="h-7 text-[11px] px-2 text-primary"
                            onClick={() => setSelectedRecord(r)}
                          >
                            <Eye className="h-3.5 w-3.5 mr-1" />
                            View
                          </Button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ) : activeTab.startsWith('noteaid') ? (
          /* NoteAid-README Table */
          <div className="space-y-4">
            <div className="overflow-x-auto rounded-md border border-border">
              <table className="w-full text-left text-xs">
                <thead className="bg-muted/40 text-muted-foreground font-medium uppercase tracking-wider text-[11px] border-b border-border">
                  <tr>
                    <th className="py-2.5 px-3 w-16">#</th>
                    <th className="py-2.5 px-3 w-40 font-semibold">Medical Term</th>
                    <th className="py-2.5 px-3 w-[40%]">Clinical Definition</th>
                    <th className="py-2.5 px-3 w-[40%]">Layman Simplified Explanation</th>
                    <th className="py-2.5 px-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {records.map((r: NoteAidRecord, idx: number) => (
                    <tr key={r.id || idx} className="hover:bg-muted/20 transition-colors">
                      <td className="py-3 px-3 font-mono text-[11px] text-muted-foreground align-top">
                        {(page - 1) * limit + idx + 1}
                      </td>
                      <td className="py-3 px-3 font-semibold text-primary align-top">
                        {r.term}
                      </td>
                      <td className="py-3 px-3 text-muted-foreground leading-relaxed align-top">
                        <p className="line-clamp-3">{r.clinical_definition || '—'}</p>
                      </td>
                      <td className="py-3 px-3 text-foreground leading-relaxed align-top bg-emerald-500/5">
                        <p className="line-clamp-3">{r.layman_explanation || '—'}</p>
                      </td>
                      <td className="py-3 px-3 text-right align-top whitespace-nowrap">
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-7 text-[11px] px-2 text-primary"
                          onClick={() => setSelectedRecord(r)}
                        >
                          <Eye className="h-3.5 w-3.5 mr-1" />
                          View
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          /* MedlinePlus Dictionary Table */
          <div className="space-y-4">
            <div className="overflow-x-auto rounded-md border border-border">
              <table className="w-full text-left text-xs">
                <thead className="bg-muted/40 text-muted-foreground font-medium uppercase tracking-wider text-[11px] border-b border-border">
                  <tr>
                    <th className="py-2.5 px-3 w-16">#</th>
                    <th className="py-2.5 px-3 w-48 font-semibold">Medical Term</th>
                    <th className="py-2.5 px-3 w-48">Plain Language</th>
                    <th className="py-2.5 px-3">Patient-Friendly Definition</th>
                    <th className="py-2.5 px-3 text-right">Source</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {records.map((r: MedlineRecord, idx: number) => (
                    <tr key={r.term || idx} className="hover:bg-muted/20 transition-colors">
                      <td className="py-3 px-3 font-mono text-[11px] text-muted-foreground align-top">
                        {(page - 1) * limit + idx + 1}
                      </td>
                      <td className="py-3 px-3 font-semibold text-primary align-top">
                        {r.term}
                      </td>
                      <td className="py-3 px-3 font-medium text-emerald-700 dark:text-emerald-400 align-top">
                        {r.plain}
                      </td>
                      <td className="py-3 px-3 text-foreground leading-relaxed align-top">
                        <p className="line-clamp-2">{r.definition}</p>
                      </td>
                      <td className="py-3 px-3 text-right align-top whitespace-nowrap">
                        <a
                          href={r.source_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-[11px] text-primary hover:underline"
                        >
                          {r.source_title?.split('-')[0] || 'MedlinePlus'}
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Pagination Bar */}
        <div className="flex items-center justify-between border-t border-border pt-4 text-xs text-muted-foreground">
          <div>
            Showing <strong className="text-foreground">{records.length > 0 ? (page - 1) * limit + 1 : 0}</strong> to{' '}
            <strong className="text-foreground">{Math.min(page * limit, totalRecords)}</strong> of{' '}
            <strong className="text-foreground">{totalRecords.toLocaleString()}</strong> records
          </div>
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              disabled={page <= 1 || loading}
              onClick={() => setPage(p => Math.max(1, p - 1))}
              className="h-8 text-xs"
            >
              <ChevronLeft className="h-3.5 w-3.5 mr-1" />
              Previous
            </Button>
            <span className="font-mono text-xs px-2">
              Page {page} of {totalPages}
            </span>
            <Button
              variant="outline"
              size="sm"
              disabled={page >= totalPages || loading}
              onClick={() => setPage(p => Math.min(totalPages, p + 1))}
              className="h-8 text-xs"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5 ml-1" />
            </Button>
          </div>
        </div>
      </CardContent>

      {/* Detail Inspection Modal */}
      {selectedRecord && (
        <Dialog open={Boolean(selectedRecord)} onOpenChange={open => { if (!open) setSelectedRecord(null); }}>
          <DialogContent className="max-w-2xl">
            <DialogHeader>
              <DialogTitle className="text-base flex items-center gap-2">
                <BookMarked className="h-4 w-4 text-primary" />
                {selectedRecord.term ? `Clinical Term: ${selectedRecord.term}` : `Sentence Pair Inspection (${selectedRecord.id})`}
              </DialogTitle>
              <DialogDescription className="text-xs">
                Inspect authentic dataset source and target content side-by-side.
              </DialogDescription>
            </DialogHeader>

            <div className="space-y-4 py-2">
              {selectedRecord.source && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase text-muted-foreground tracking-wider">
                      Original Clinical / Expert Text
                    </span>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-6 text-[10px] px-2"
                      onClick={() => copyText(selectedRecord.source, 'Expert text')}
                    >
                      <Copy className="h-3 w-3 mr-1" /> Copy
                    </Button>
                  </div>
                  <div className="rounded-md border border-border bg-muted/30 p-3 text-xs leading-relaxed">
                    {selectedRecord.source}
                  </div>
                  {selectedRecord.expert_fk_grade && (
                    <span className="text-[11px] text-muted-foreground">
                      Flesch-Kincaid Grade: <strong className="text-foreground">{selectedRecord.expert_fk_grade}</strong>
                    </span>
                  )}
                </div>
              )}

              {selectedRecord.reference && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase text-emerald-700 dark:text-emerald-400 tracking-wider">
                      Simplified / Layman Reference
                    </span>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-6 text-[10px] px-2"
                      onClick={() => copyText(selectedRecord.reference, 'Simple text')}
                    >
                      <Copy className="h-3 w-3 mr-1" /> Copy
                    </Button>
                  </div>
                  <div className="rounded-md border border-emerald-200 bg-emerald-50/50 dark:bg-emerald-950/20 dark:border-emerald-800 p-3 text-xs leading-relaxed text-emerald-950 dark:text-emerald-200">
                    {selectedRecord.reference}
                  </div>
                  {selectedRecord.layman_fk_grade && (
                    <span className="text-[11px] text-emerald-700 dark:text-emerald-400">
                      Flesch-Kincaid Grade: <strong>{selectedRecord.layman_fk_grade}</strong>
                      {selectedRecord.expert_fk_grade && (
                        <span> (Reduced by {(selectedRecord.expert_fk_grade - selectedRecord.layman_fk_grade).toFixed(1)} grades)</span>
                      )}
                    </span>
                  )}
                </div>
              )}

              {selectedRecord.clinical_definition && (
                <div className="space-y-1.5">
                  <span className="text-xs font-semibold uppercase text-muted-foreground tracking-wider">
                    Clinical Definition
                  </span>
                  <div className="rounded-md border border-border bg-muted/30 p-3 text-xs leading-relaxed">
                    {selectedRecord.clinical_definition}
                  </div>
                </div>
              )}

              {selectedRecord.layman_explanation && (
                <div className="space-y-1.5">
                  <span className="text-xs font-semibold uppercase text-emerald-700 dark:text-emerald-400 tracking-wider">
                    Layman Simplified Explanation
                  </span>
                  <div className="rounded-md border border-emerald-200 bg-emerald-50/50 dark:bg-emerald-950/20 dark:border-emerald-800 p-3 text-xs leading-relaxed">
                    {selectedRecord.layman_explanation}
                  </div>
                </div>
              )}

              {selectedRecord.context && (
                <div className="space-y-1.5">
                  <span className="text-xs font-semibold uppercase text-muted-foreground tracking-wider">
                    EHR Sentence Context
                  </span>
                  <div className="rounded-md border border-border bg-secondary/30 p-3 text-xs italic text-muted-foreground">
                    "{selectedRecord.context}"
                  </div>
                </div>
              )}
            </div>
          </DialogContent>
        </Dialog>
      )}
    </Card>
  );
}
