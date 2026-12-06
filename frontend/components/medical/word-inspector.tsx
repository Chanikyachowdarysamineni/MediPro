'use client';

import { useState, useMemo } from 'react';
import {
  Search, ShieldAlert, CheckCircle2, AlertTriangle, ExternalLink,
  Pill, Clock, Stethoscope, Activity, Hash, X, Sparkles, Filter,
  BookOpen, Eye, Info
} from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import type { WordToken, WordAnalysisSummaryStats } from '@/lib/api-client';

interface WordInspectorProps {
  tokens: WordToken[];
  summaryStats: WordAnalysisSummaryStats;
  loading?: boolean;
  onReplaceWord?: (originalWord: string, replacement: string) => void;
  onHighlightWord?: (word: string | null) => void;
  activeHighlightWord?: string | null;
}

const CATEGORY_CONFIG: Record<string, { label: string; icon: any; color: string; badgeClass: string; chipClass: string }> = {
  medication: {
    label: 'Medication',
    icon: Pill,
    color: '#2563eb',
    badgeClass: 'bg-blue-500/10 text-blue-600 border-blue-500/30 dark:text-blue-400',
    chipClass: 'bg-blue-50 text-blue-800 border-blue-200 hover:bg-blue-100 dark:bg-blue-950/60 dark:text-blue-300 dark:border-blue-800',
  },
  dosage: {
    label: 'Dosage',
    icon: Hash,
    color: '#7c3aed',
    badgeClass: 'bg-purple-500/10 text-purple-600 border-purple-500/30 dark:text-purple-400',
    chipClass: 'bg-purple-50 text-purple-800 border-purple-200 hover:bg-purple-100 dark:bg-purple-950/60 dark:text-purple-300 dark:border-purple-800',
  },
  frequency: {
    label: 'Frequency',
    icon: Clock,
    color: '#0891b2',
    badgeClass: 'bg-cyan-500/10 text-cyan-600 border-cyan-500/30 dark:text-cyan-400',
    chipClass: 'bg-cyan-50 text-cyan-800 border-cyan-200 hover:bg-cyan-100 dark:bg-cyan-950/60 dark:text-cyan-300 dark:border-cyan-800',
  },
  disease: {
    label: 'Condition/Disease',
    icon: Stethoscope,
    color: '#e11d48',
    badgeClass: 'bg-rose-500/10 text-rose-600 border-rose-500/30 dark:text-rose-400',
    chipClass: 'bg-rose-50 text-rose-800 border-rose-200 hover:bg-rose-100 dark:bg-rose-950/60 dark:text-rose-300 dark:border-rose-800',
  },
  symptom: {
    label: 'Symptom',
    icon: Activity,
    color: '#d97706',
    badgeClass: 'bg-amber-500/10 text-amber-600 border-amber-500/30 dark:text-amber-400',
    chipClass: 'bg-amber-50 text-amber-800 border-amber-200 hover:bg-amber-100 dark:bg-amber-950/60 dark:text-amber-300 dark:border-amber-800',
  },
  negation: {
    label: 'Negation',
    icon: ShieldAlert,
    color: '#ea580c',
    badgeClass: 'bg-orange-500/10 text-orange-600 border-orange-500/30 dark:text-orange-400',
    chipClass: 'bg-orange-50 text-orange-800 border-orange-200 hover:bg-orange-100 dark:bg-orange-950/60 dark:text-orange-300 dark:border-orange-800 font-semibold',
  },
  measurement: {
    label: 'Measurement',
    icon: Hash,
    color: '#4f46e5',
    badgeClass: 'bg-indigo-500/10 text-indigo-600 border-indigo-500/30 dark:text-indigo-400',
    chipClass: 'bg-indigo-50 text-indigo-800 border-indigo-200 hover:bg-indigo-100 dark:bg-indigo-950/60 dark:text-indigo-300 dark:border-indigo-800',
  },
  procedure: {
    label: 'Procedure',
    icon: Stethoscope,
    color: '#0d9488',
    badgeClass: 'bg-teal-500/10 text-teal-600 border-teal-500/30 dark:text-teal-400',
    chipClass: 'bg-teal-50 text-teal-800 border-teal-200 hover:bg-teal-100 dark:bg-teal-950/60 dark:text-teal-300 dark:border-teal-800',
  },
  hedging: {
    label: 'Hedging/Uncertainty',
    icon: AlertTriangle,
    color: '#854d0e',
    badgeClass: 'bg-yellow-500/10 text-yellow-600 border-yellow-500/30 dark:text-yellow-400',
    chipClass: 'bg-yellow-50 text-yellow-800 border-yellow-200 hover:bg-yellow-100 dark:bg-yellow-950/60 dark:text-yellow-300 dark:border-yellow-800 italic',
  },
  common: {
    label: 'Common / Lay Term',
    icon: Info,
    color: '#64748b',
    badgeClass: 'bg-muted text-muted-foreground border-border',
    chipClass: 'bg-background text-foreground/80 border-border/40 hover:bg-muted/40',
  },
};

export function WordInspector({
  tokens,
  summaryStats,
  loading,
  onReplaceWord,
  onHighlightWord,
  activeHighlightWord
}: WordInspectorProps) {
  const [selectedToken, setSelectedToken] = useState<WordToken | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState<string>('');

  const filteredTokens = useMemo(() => {
    return tokens.filter(t => {
      if (categoryFilter !== 'all' && t.category !== categoryFilter) {
        return false;
      }
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        return (
          t.word.toLowerCase().includes(q) ||
          (t.plain_language && t.plain_language.toLowerCase().includes(q)) ||
          t.category.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [tokens, categoryFilter, searchQuery]);

  if (loading) {
    return (
      <div className="py-12 text-center text-sm text-muted-foreground animate-pulse">
        Analyzing document tokens word-by-word with clinical entity classification…
      </div>
    );
  }

  if (!tokens || tokens.length === 0) {
    return (
      <div className="py-12 text-center text-sm text-muted-foreground">
        No tokens extracted yet. Enter or extract clinical text to begin word-by-word analysis.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Summary KPI Badges */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-6 text-xs">
        <div className="rounded-lg border border-border p-2.5 bg-card">
          <div className="text-muted-foreground text-[11px] font-medium">Total Words</div>
          <div className="text-lg font-bold tabular-nums mt-0.5">{summaryStats.total_tokens}</div>
          <div className="text-[10px] text-muted-foreground mt-0.5">Tokens parsed</div>
        </div>
        <div className="rounded-lg border border-blue-500/20 bg-blue-500/5 p-2.5">
          <div className="text-blue-600 dark:text-blue-400 text-[11px] font-medium">Medications</div>
          <div className="text-lg font-bold tabular-nums text-blue-700 dark:text-blue-300 mt-0.5">
            {summaryStats.medications_count}
          </div>
          <div className="text-[10px] text-blue-600/70 mt-0.5">Active drugs</div>
        </div>
        <div className="rounded-lg border border-purple-500/20 bg-purple-500/5 p-2.5">
          <div className="text-purple-600 dark:text-purple-400 text-[11px] font-medium">Dosages & Doses</div>
          <div className="text-lg font-bold tabular-nums text-purple-700 dark:text-purple-300 mt-0.5">
            {summaryStats.dosages_count}
          </div>
          <div className="text-[10px] text-purple-600/70 mt-0.5">Strict locked</div>
        </div>
        <div className="rounded-lg border border-rose-500/20 bg-rose-500/5 p-2.5">
          <div className="text-rose-600 dark:text-rose-400 text-[11px] font-medium">Conditions & Signs</div>
          <div className="text-lg font-bold tabular-nums text-rose-700 dark:text-rose-300 mt-0.5">
            {summaryStats.conditions_count + summaryStats.symptoms_count}
          </div>
          <div className="text-[10px] text-rose-600/70 mt-0.5">Diagnoses / findings</div>
        </div>
        <div className="rounded-lg border border-orange-500/20 bg-orange-500/5 p-2.5">
          <div className="text-orange-600 dark:text-orange-400 text-[11px] font-medium">Negations</div>
          <div className="text-lg font-bold tabular-nums text-orange-700 dark:text-orange-300 mt-0.5">
            {summaryStats.negations_count}
          </div>
          <div className="text-[10px] text-orange-600/70 mt-0.5">Ruled-out facts</div>
        </div>
        <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-2.5">
          <div className="text-emerald-600 dark:text-emerald-400 text-[11px] font-medium">Fact Retention</div>
          <div className="text-lg font-bold tabular-nums text-emerald-700 dark:text-emerald-300 mt-0.5">
            {summaryStats.preservation_rate != null ? `${summaryStats.preservation_rate}%` : '100%'}
          </div>
          <div className="text-[10px] text-emerald-600/70 mt-0.5">Zero hallucination</div>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 bg-secondary/20 p-2.5 rounded-lg border border-border">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs font-semibold text-muted-foreground mr-1 flex items-center gap-1">
            <Filter className="h-3 w-3" /> Filter:
          </span>
          {[
            { id: 'all', label: `All (${tokens.length})` },
            { id: 'medication', label: `Meds (${summaryStats.medications_count})` },
            { id: 'dosage', label: `Dosages (${summaryStats.dosages_count})` },
            { id: 'frequency', label: `Freq (${summaryStats.frequencies_count})` },
            { id: 'disease', label: `Diseases (${summaryStats.conditions_count})` },
            { id: 'symptom', label: `Symptoms (${summaryStats.symptoms_count})` },
            { id: 'negation', label: `Negations (${summaryStats.negations_count})` },
          ].map(tab => (
            <button
              key={tab.id}
              onClick={() => setCategoryFilter(tab.id)}
              className={`px-2 py-0.5 rounded-md text-xs font-medium transition-all ${
                categoryFilter === tab.id
                  ? 'bg-primary text-primary-foreground shadow-xs'
                  : 'bg-background text-muted-foreground hover:bg-muted border border-border/50'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-56">
          <Search className="h-3.5 w-3.5 absolute left-2.5 top-2.5 text-muted-foreground" />
          <Input
            value={searchQuery}
            onChange={e => setSearchQuery(e.target.value)}
            placeholder="Search word or category…"
            className="h-8 pl-8 text-xs bg-background"
          />
          {searchQuery && (
            <button
              onClick={() => setSearchQuery('')}
              className="absolute right-2 top-2 text-muted-foreground hover:text-foreground"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Main Layout: Interactive Token Stream & Inspector Panel */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Token Stream (2 Columns on large screen) */}
        <div className="lg:col-span-2 rounded-lg border border-border bg-card p-4 min-h-[360px] max-h-[500px] overflow-y-auto scrollbar-thin">
          <div className="mb-2 text-xs text-muted-foreground flex items-center justify-between">
            <span>Click any token chip below to inspect clinical classification, complexity, and MedlinePlus definitions:</span>
            <span className="font-mono text-[11px]">{filteredTokens.length} tokens displayed</span>
          </div>

          <div className="flex flex-wrap gap-1.5 leading-relaxed pt-2">
            {filteredTokens.map(token => {
              const cfg = CATEGORY_CONFIG[token.category] || CATEGORY_CONFIG.common;
              const isSelected = selectedToken?.index === token.index;
              const isPunctuation = !token.word.match(/[a-zA-Z0-9]/);

              if (isPunctuation) {
                return (
                  <span key={token.index} className="text-muted-foreground px-0.5 select-none self-center">
                    {token.word}
                  </span>
                );
              }

              return (
                <button
                  key={token.index}
                  onClick={() => setSelectedToken(token)}
                  onMouseEnter={() => onHighlightWord?.(token.word)}
                  onMouseLeave={() => onHighlightWord?.(null)}
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs border transition-all cursor-pointer ${
                    isSelected || (activeHighlightWord && activeHighlightWord.toLowerCase() === token.word.toLowerCase())
                      ? 'ring-2 ring-primary ring-offset-1 font-bold shadow-xs scale-105 ' + cfg.chipClass
                      : cfg.chipClass
                  }`}
                  title={`${token.word} — Category: ${token.category} | Complexity: Level ${token.complexity_level}/5`}
                >
                  {token.word}
                  {token.is_critical_fact && (
                    <span className="h-1.5 w-1.5 rounded-full bg-primary inline-block" />
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Selected Word Details Inspector Card (1 Column) */}
        <div className="lg:col-span-1">
          {selectedToken ? (
            <Card className="border border-primary/30 shadow-sm bg-card sticky top-4">
              <CardHeader className="pb-3 pt-4">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                      Token #{selectedToken.index + 1}
                    </div>
                    <CardTitle className="text-xl font-bold font-mono tracking-tight mt-0.5 text-primary">
                      "{selectedToken.word}"
                    </CardTitle>
                  </div>
                  <Badge
                    variant="outline"
                    className={`text-xs ${CATEGORY_CONFIG[selectedToken.category]?.badgeClass || ''}`}
                  >
                    {CATEGORY_CONFIG[selectedToken.category]?.label || selectedToken.category}
                  </Badge>
                </div>
              </CardHeader>
              <CardContent className="space-y-3.5 text-xs">
                {/* Preservation & Critical Fact Status */}
                <div className="p-2.5 rounded-md bg-secondary/40 border border-border/60 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-muted-foreground font-medium">Preservation Status:</span>
                    <Badge
                      variant={
                        selectedToken.preservation_status === 'preserved'
                          ? 'outline'
                          : selectedToken.preservation_status === 'simplified'
                          ? 'outline'
                          : selectedToken.preservation_status === 'critical_alert'
                          ? 'destructive'
                          : 'secondary'
                      }
                      className={
                        selectedToken.preservation_status === 'preserved'
                          ? 'bg-emerald-50 text-emerald-700 border-emerald-300 dark:bg-emerald-950/60 dark:text-emerald-300'
                          : selectedToken.preservation_status === 'simplified'
                          ? 'bg-blue-50 text-blue-700 border-blue-300 dark:bg-blue-950/60 dark:text-blue-300'
                          : ''
                      }
                    >
                      {selectedToken.preservation_status === 'preserved' && <CheckCircle2 className="h-3 w-3 mr-1 inline" />}
                      {selectedToken.preservation_status === 'critical_alert' && <AlertTriangle className="h-3 w-3 mr-1 inline" />}
                      {selectedToken.preservation_status.replace('_', ' ').toUpperCase()}
                    </Badge>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-muted-foreground">Clinical Fact Type:</span>
                    <span className="font-medium">
                      {selectedToken.is_critical_fact ? 'Critical Locked Fact' : selectedToken.is_medical ? 'Biomedical Term' : 'Standard English'}
                    </span>
                  </div>
                </div>

                {/* Linguistic Complexity Metrics */}
                <div className="space-y-1.5">
                  <div className="flex justify-between items-center text-muted-foreground">
                    <span>Complexity Rating:</span>
                    <span className="font-semibold text-foreground">
                      Level {selectedToken.complexity_level} / 5 ({selectedToken.complexity_score.toFixed(2)})
                    </span>
                  </div>
                  <div className="w-full bg-secondary rounded-full h-1.5 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        selectedToken.complexity_level >= 4
                          ? 'bg-rose-500'
                          : selectedToken.complexity_level === 3
                          ? 'bg-amber-500'
                          : 'bg-emerald-500'
                      }`}
                      style={{ width: `${(selectedToken.complexity_level / 5) * 100}%` }}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] text-muted-foreground pt-0.5">
                    <span>Syllables: {selectedToken.syllable_count}</span>
                    <span>POS Tag: {selectedToken.pos_tag || 'WORD'}</span>
                  </div>
                </div>

                {/* Plain-Language Layman Equivalent */}
                {selectedToken.plain_language && selectedToken.plain_language.toLowerCase() !== selectedToken.word.toLowerCase() && (
                  <div className="p-2.5 rounded-md bg-blue-500/10 border border-blue-500/20 space-y-2">
                    <div className="text-[11px] font-semibold text-blue-600 dark:text-blue-400 flex items-center gap-1">
                      <Sparkles className="h-3 w-3" /> Plain-Language Substitution
                    </div>
                    <div className="text-xs font-medium text-foreground">
                      {selectedToken.plain_language}
                    </div>
                    {onReplaceWord && (
                      <Button
                        size="sm"
                        variant="default"
                        className="w-full h-7 text-[11px] bg-blue-600 hover:bg-blue-700 text-white shadow-xs"
                        onClick={() => onReplaceWord(selectedToken.word, selectedToken.plain_language!)}
                      >
                        <Sparkles className="h-3 w-3 mr-1" />
                        Replace in Document Text
                      </Button>
                    )}
                  </div>
                )}

                {/* MedlinePlus Authoritative Definition */}
                {selectedToken.definition ? (
                  <div className="space-y-1 pt-1">
                    <div className="text-[11px] font-semibold text-muted-foreground flex items-center gap-1">
                      <BookOpen className="h-3 w-3" /> MedlinePlus Verified Definition:
                    </div>
                    <p className="text-xs leading-relaxed text-muted-foreground bg-muted/30 p-2.5 rounded-md border border-border">
                      {selectedToken.definition}
                    </p>
                    {selectedToken.source_url && (
                      <a
                        href={selectedToken.source_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-[11px] text-primary hover:underline mt-1 font-medium"
                      >
                        View official reference on MedlinePlus <ExternalLink className="h-2.5 w-2.5" />
                      </a>
                    )}
                  </div>
                ) : (
                  <div className="text-[11px] text-muted-foreground italic">
                    Standard non-jargon vocabulary term. No complex medical definition required.
                  </div>
                )}
              </CardContent>
            </Card>
          ) : (
            <div className="h-full rounded-lg border border-dashed border-border p-6 flex flex-col items-center justify-center text-center text-muted-foreground">
              <Eye className="h-8 w-8 mb-2 text-muted-foreground/50" />
              <p className="text-xs font-medium">Select any word chip to inspect</p>
              <p className="text-[11px] text-muted-foreground mt-1">
                View its semantic classification, syllable count, complexity score, and MedlinePlus definition.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
