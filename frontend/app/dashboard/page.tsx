'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import {
  FileText, ScanLine, FlaskConical, BarChart3, ShieldCheck,
  BookOpen, FileBarChart, Clock, CheckCircle2, XCircle, Loader2,
  ArrowRight, Database, Activity,
} from 'lucide-react';
import { AppShell } from '@/components/layout/app-shell';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { supabase } from '@/lib/supabase/client';
import { apiClient } from '@/lib/api-client';
import type { DocumentRecord, ExperimentRecord, EvaluationRunRecord } from '@/lib/types';

interface DashboardStats {
  totalDocuments: number;
  processing: number;
  completed: number;
  failed: number;
  totalExperiments: number;
  totalEvaluations: number;
  recentDocuments: DocumentRecord[];
  recentExperiments: ExperimentRecord[];
}

const navCards = [
  { href: '/upload', label: 'Upload & Scan', desc: 'Upload or scan medical documents', icon: FileText },
  { href: '/analyze', label: 'Document Analyzer', desc: 'Simplify and review medical text', icon: ScanLine },
  { href: '/terminology', label: 'Terminology', desc: 'Medical term explanations and sources', icon: BookOpen },
  { href: '/verification', label: 'Clinical Verification', desc: 'Check clinical fidelity of simplifications', icon: ShieldCheck },
  { href: '/training', label: 'Training', desc: 'Run model training experiments', icon: FlaskConical },
  { href: '/testing', label: 'Model Testing', desc: 'Evaluate models on held-out data', icon: BarChart3 },
  { href: '/evaluation', label: 'Evaluation Dashboard', desc: 'Research metrics and confusion matrices', icon: FileBarChart },
  { href: '/datasets', label: 'Datasets', desc: 'Manage research datasets', icon: Database },
];

export default function DashboardPage() {
  return (
    <AppShell>
      <div className="mx-auto max-w-6xl px-6 py-8">
        <div className="mb-8">
          <h1 className="text-2xl font-bold tracking-tight">Research Dashboard</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Overview of document processing, experiments, and evaluation activity.
          </p>
        </div>
        <DashboardContent />
      </div>
    </AppShell>
  );
}

function DashboardContent() {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function load() {
      try {
        // 1. Try FastAPI backend live database statistics
        try {
          const liveStats = await apiClient.getDashboardStats();
          if (liveStats) {
            setStats({
              totalDocuments: liveStats.total_documents ?? 0,
              processing: liveStats.processing ?? 0,
              completed: liveStats.completed ?? 0,
              failed: liveStats.failed ?? 0,
              totalExperiments: liveStats.total_experiments ?? 0,
              totalEvaluations: liveStats.total_evaluations ?? 0,
              recentDocuments: (liveStats.recent_documents as DocumentRecord[]) ?? [],
              recentExperiments: (liveStats.recent_experiments as ExperimentRecord[]) ?? [],
            });
            setLoading(false);
            return;
          }
        } catch (apiErr) {
          console.warn('Backend dashboard stats unreachable, falling back to Supabase:', apiErr);
        }

        // 2. Fallback to Supabase if backend unreachable
        const [
          { count: totalDocuments },
          { count: processing },
          { count: completed },
          { count: failed },
          { count: totalExperiments },
          { count: totalEvaluations },
          { data: recentDocs },
          { data: recentExps },
        ] = await Promise.all([
          supabase.from('documents').select('*', { count: 'exact', head: true }),
          supabase.from('documents').select('*', { count: 'exact', head: true }).in('status', ['queued', 'processing', 'ocr']),
          supabase.from('documents').select('*', { count: 'exact', head: true }).eq('status', 'completed'),
          supabase.from('documents').select('*', { count: 'exact', head: true }).eq('status', 'failed'),
          supabase.from('experiments').select('*', { count: 'exact', head: true }),
          supabase.from('evaluation_runs').select('*', { count: 'exact', head: true }),
          supabase.from('documents').select('*').order('created_at', { ascending: false }).limit(5),
          supabase.from('experiments').select('*, models(id,name,version), datasets(id,name)').order('created_at', { ascending: false }).limit(5),
        ]);

        setStats({
          totalDocuments: totalDocuments ?? 0,
          processing: processing ?? 0,
          completed: completed ?? 0,
          failed: failed ?? 0,
          totalExperiments: totalExperiments ?? 0,
          totalEvaluations: totalEvaluations ?? 0,
          recentDocuments: (recentDocs as DocumentRecord[]) ?? [],
          recentExperiments: (recentExps as ExperimentRecord[]) ?? [],
        });
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load dashboard data');
      } finally {
        setLoading(false);
      }
    }
    load();

    // Real-Time Synchronization: refetch on window focus or visibility change
    const onFocus = () => load();
    window.addEventListener('focus', onFocus);
    window.addEventListener('visibilitychange', onFocus);

    // If documents are actively processing, poll periodically until completed
    const pollInterval = setInterval(() => {
      load();
    }, 8000);

    return () => {
      window.removeEventListener('focus', onFocus);
      window.removeEventListener('visibilitychange', onFocus);
      clearInterval(pollInterval);
    };
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="h-6 w-6 animate-spin text-primary" />
      </div>
    );
  }

  if (error) {
    return (
      <Card className="border-destructive/30">
        <CardContent className="pt-6">
          <p className="text-sm text-destructive">{error}</p>
        </CardContent>
      </Card>
    );
  }

  if (!stats) return null;

  const statCards = [
    { label: 'Total documents', value: stats.totalDocuments, icon: FileText, color: 'text-primary' },
    { label: 'Awaiting processing', value: stats.processing, icon: Clock, color: 'text-warning' },
    { label: 'Successfully processed', value: stats.completed, icon: CheckCircle2, color: 'text-success' },
    { label: 'Failed jobs', value: stats.failed, icon: XCircle, color: 'text-destructive' },
    { label: 'Model experiments', value: stats.totalExperiments, icon: FlaskConical, color: 'text-accent' },
    { label: 'Evaluation runs', value: stats.totalEvaluations, icon: Activity, color: 'text-primary' },
  ];

  return (
    <div className="space-y-8">
      {/* Stats */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-6">
        {statCards.map((stat, i) => {
          const Icon = stat.icon;
          return (
            <Card key={i} className="shadow-none">
              <CardContent className="pt-5">
                <Icon className={`h-5 w-5 ${stat.color} mb-2`} />
                <div className="text-2xl font-bold tabular-nums">{stat.value}</div>
                <div className="text-xs text-muted-foreground mt-1">{stat.label}</div>
              </CardContent>
            </Card>
          );
        })}
      </div>

      {/* Navigation cards */}
      <div>
        <h2 className="text-lg font-semibold tracking-tight mb-4">Platform modules</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {navCards.map(card => {
            const Icon = card.icon;
            return (
              <Link key={card.href} href={card.href}>
                <Card className="shadow-none hover:border-primary/40 hover:shadow-sm transition-all group cursor-pointer h-full">
                  <CardContent className="pt-5">
                    <div className="flex items-start justify-between">
                      <Icon className="h-5 w-5 text-primary" />
                      <ArrowRight className="h-4 w-4 text-muted-foreground opacity-0 group-hover:opacity-100 transition-opacity" />
                    </div>
                    <h3 className="mt-3 font-semibold text-sm">{card.label}</h3>
                    <p className="mt-1 text-xs text-muted-foreground leading-relaxed">{card.desc}</p>
                  </CardContent>
                </Card>
              </Link>
            );
          })}
        </div>
      </div>

      {/* Recent activity */}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="shadow-none">
          <CardHeader>
            <CardTitle className="text-base">Recent documents</CardTitle>
          </CardHeader>
          <CardContent>
            {stats.recentDocuments.length === 0 ? (
              <EmptyState message="No documents processed yet." />
            ) : (
              <div className="space-y-3">
                {stats.recentDocuments.map(doc => (
                  <div key={doc.id} className="flex items-center justify-between gap-3 py-1">
                    <div className="flex items-center gap-3 min-w-0">
                      <FileText className="h-4 w-4 text-muted-foreground shrink-0" />
                      <div className="min-w-0">
                        <p className="text-sm font-medium truncate">{doc.filename}</p>
                        <p className="text-xs text-muted-foreground">
                          {new Date(doc.created_at).toLocaleDateString()} · {doc.page_count} page(s)
                        </p>
                      </div>
                    </div>
                    <StatusBadge status={doc.status} />
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="shadow-none">
          <CardHeader>
            <CardTitle className="text-base">Recent experiments</CardTitle>
          </CardHeader>
          <CardContent>
            {stats.recentExperiments.length === 0 ? (
              <EmptyState message="No experiments run yet." />
            ) : (
              <div className="space-y-3">
                {stats.recentExperiments.map(exp => (
                  <div key={exp.id} className="flex items-center justify-between gap-3 py-1">
                    <div className="flex items-center gap-3 min-w-0">
                      <FlaskConical className="h-4 w-4 text-muted-foreground shrink-0" />
                      <div className="min-w-0">
                        <p className="text-sm font-medium truncate">
                          {exp.models?.name ?? 'Unknown model'} {exp.models?.version}
                        </p>
                        <p className="text-xs text-muted-foreground">
                          {exp.datasets?.name ?? 'No dataset'} · {new Date(exp.created_at).toLocaleDateString()}
                        </p>
                      </div>
                    </div>
                    <ExperimentStatusBadge status={exp.status} />
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function StatusBadge({ status }: { status: DocumentRecord['status'] }) {
  const map: Record<string, { variant: 'default' | 'secondary' | 'destructive' | 'success' | 'warning'; label: string }> = {
    queued: { variant: 'secondary', label: 'Queued' },
    processing: { variant: 'warning', label: 'Processing' },
    ocr: { variant: 'warning', label: 'OCR' },
    completed: { variant: 'success', label: 'Completed' },
    failed: { variant: 'destructive', label: 'Failed' },
  };
  const config = map[status] ?? map.queued;
  return <Badge variant={config.variant}>{config.label}</Badge>;
}

function ExperimentStatusBadge({ status }: { status: ExperimentRecord['status'] }) {
  const map: Record<string, { variant: 'default' | 'secondary' | 'destructive' | 'success' | 'warning'; label: string }> = {
    queued: { variant: 'secondary', label: 'Queued' },
    running: { variant: 'warning', label: 'Running' },
    completed: { variant: 'success', label: 'Completed' },
    failed: { variant: 'destructive', label: 'Failed' },
    cancelled: { variant: 'secondary', label: 'Cancelled' },
  };
  const config = map[status] ?? map.queued;
  return <Badge variant={config.variant}>{config.label}</Badge>;
}

function EmptyState({ message }: { message: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-8 text-center">
      <p className="text-sm text-muted-foreground">{message}</p>
    </div>
  );
}
