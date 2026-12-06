'use client';

import { useState, useEffect, useMemo } from 'react';
import {
  BookOpen, Loader2, ExternalLink, Search, Filter,
  ChevronLeft, ChevronRight, Pill, Stethoscope, Activity,
  AlertTriangle, Hash, Microscope, X, Download,
} from 'lucide-react';
import { AppShell } from '@/components/layout/app-shell';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { supabase } from '@/lib/supabase/client';
import { apiClient } from '@/lib/api-client';
import { toast } from 'sonner';

const PAGE_SIZE = 24;

const CATEGORY_CONFIG: Record<string, { label: string; icon: any; chipClass: string; badgeClass: string }> = {
  medication:      { label: 'Medication',    icon: Pill,         chipClass: 'border-blue-200 bg-blue-50/60 dark:bg-blue-950/40 dark:border-blue-800',       badgeClass: 'bg-blue-100 text-blue-700 border-blue-300 dark:bg-blue-950 dark:text-blue-300' },
  disease:         { label: 'Disease',       icon: Stethoscope,  chipClass: 'border-rose-200 bg-rose-50/60 dark:bg-rose-950/40 dark:border-rose-800',         badgeClass: 'bg-rose-100 text-rose-700 border-rose-300 dark:bg-rose-950 dark:text-rose-300' },
  symptom:         { label: 'Symptom',       icon: Activity,     chipClass: 'border-orange-200 bg-orange-50/60 dark:bg-orange-950/40 dark:border-orange-800',  badgeClass: 'bg-orange-100 text-orange-700 border-orange-300 dark:bg-orange-950 dark:text-orange-300' },
  procedure:       { label: 'Procedure',     icon: Microscope,   chipClass: 'border-purple-200 bg-purple-50/60 dark:bg-purple-950/40 dark:border-purple-800',  badgeClass: 'bg-purple-100 text-purple-700 border-purple-300 dark:bg-purple-950 dark:text-purple-300' },
  dosage:          { label: 'Dosage',        icon: Hash,         chipClass: 'border-emerald-200 bg-emerald-50/60 dark:bg-emerald-950/40 dark:border-emerald-800', badgeClass: 'bg-emerald-100 text-emerald-700 border-emerald-300 dark:bg-emerald-950 dark:text-emerald-300' },
  medical_term:    { label: 'Medical Term',  icon: BookOpen,     chipClass: 'border-teal-200 bg-teal-50/60 dark:bg-teal-950/40 dark:border-teal-800',          badgeClass: 'bg-teal-100 text-teal-700 border-teal-300 dark:bg-teal-950 dark:text-teal-300' },
  clinical_concept:{ label: 'Clinical',      icon: BookOpen,     chipClass: 'border-teal-200 bg-teal-50/60 dark:bg-teal-950/40 dark:border-teal-800',          badgeClass: 'bg-teal-100 text-teal-700 border-teal-300 dark:bg-teal-950 dark:text-teal-300' },
};

function getCategoryConfig(cat?: string) {
  if (!cat) return CATEGORY_CONFIG['medical_term'];
  return CATEGORY_CONFIG[cat.toLowerCase()] ?? CATEGORY_CONFIG['medical_term'];
}

export default function TerminologyPage() {
  return (
    <AppShell>
      <div className="mx-auto max-w-6xl px-6 py-8">
        <div className="mb-6">
          <h1 className="text-2xl font-bold tracking-tight">Medical Terminology</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Browse the complete medical term dictionary with plain-language definitions from UMLS &amp; MedlinePlus knowledge base.
          </p>
        </div>
        <TerminologyContent />
      </div>
    </AppShell>
  );
}

function TerminologyContent() {
  const [query, setQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState<string>('all');
  const [currentPage, setCurrentPage] = useState(1);
  const [dictionaryEntries, setDictionaryEntries] = useState<Array<{
    term: string;
    definition: string;
    plain_language?: string;
    category?: string;
    source_title?: string;
    source_url?: string;
  }>>([]);
  const [reviewedTerms, setReviewedTerms] = useState<Array<{
    id: string; term: string; definition: string | null; source_title: string | null;
    source_url: string | null; review_status: string; context: string | null;
  }>>([]);
  const [loading, setLoading] = useState(true);
  const [dictLoading, setDictLoading] = useState(true);

  // Fetch ALL dictionary entries from backend (no cap)
  useEffect(() => {
    let active = true;
    setDictLoading(true);
    async function fetchDict() {
      try {
        const entries = await apiClient.getDictionary(query, 2000);
        if (active && Array.isArray(entries)) {
          setDictionaryEntries(entries);
          setCurrentPage(1);
        }
      } catch (err) {
        console.warn('Backend dictionary fetch failed:', err);
      } finally {
        if (active) setDictLoading(false);
      }
    }
    const timer = setTimeout(fetchDict, 300);
    return () => { active = false; clearTimeout(timer); };
  }, [query]);

  // Load detected terms from database (all, no limit)
  useEffect(() => {
    async function load() {
      const { data, error } = await supabase
        .from('medical_terms')
        .select('id, term, definition, source_title, source_url, review_status, context')
        .order('id', { ascending: false })
        .limit(500);

      if (error) toast.error('Failed to load detected terms');
      else setReviewedTerms(data ?? []);
      setLoading(false);
    }
    load();
  }, []);

  // Collect all unique categories present in the data
  const allCategories = useMemo(() => {
    const cats = new Set(dictionaryEntries.map(e => (e.category || 'medical_term').toLowerCase()));
    return Array.from(cats).sort();
  }, [dictionaryEntries]);

  // Filter by category
  const categoryFiltered = useMemo(() => {
    if (selectedCategory === 'all') return dictionaryEntries;
    return dictionaryEntries.filter(e => (e.category || 'medical_term').toLowerCase() === selectedCategory);
  }, [dictionaryEntries, selectedCategory]);

  const totalPages = Math.max(1, Math.ceil(categoryFiltered.length / PAGE_SIZE));
  const paginated = categoryFiltered.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE);

  function exportCsv() {
    if (categoryFiltered.length === 0) { toast.error('No terms to export'); return; }
    const rows = [['Term', 'Category', 'Definition', 'Plain Language', 'Source']];
    categoryFiltered.forEach(e => rows.push([
      e.term, e.category || '', e.definition || '', e.plain_language || '', e.source_url || ''
    ]));
    const csv = rows.map(r => r.map(c => `"${String(c).replace(/"/g, '""')}"`).join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `medical-terminology-${Date.now()}.csv`; a.click();
    URL.revokeObjectURL(url);
    toast.success(`Exported ${categoryFiltered.length} terms as CSV`);
  }

  return (
    <div className="space-y-6">
      {/* Dictionary browser */}
      <Card className="shadow-none">
        <CardHeader className="pb-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle className="text-base">Complete Medical Dictionary</CardTitle>
              <CardDescription>
                {dictLoading
                  ? 'Loading knowledge base…'
                  : `${categoryFiltered.length.toLocaleString()} of ${dictionaryEntries.length.toLocaleString()} terms · Page ${currentPage} of ${totalPages}`
                }
              </CardDescription>
            </div>
            <Button variant="outline" size="sm" onClick={exportCsv} className="h-8 text-xs" disabled={dictLoading}>
              <Download className="h-3.5 w-3.5 mr-1.5" />
              Export CSV
            </Button>
          </div>

          {/* Search */}
          <div className="relative mt-3">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
            <Input
              placeholder="Search any term, plain-language equivalent, or definition…"
              className="pl-9 pr-9"
              value={query}
              onChange={e => setQuery(e.target.value)}
            />
            {query && (
              <button
                onClick={() => setQuery('')}
                className="absolute right-3 top-2.5 text-muted-foreground hover:text-foreground"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>

          {/* Category filter chips */}
          <div className="flex flex-wrap gap-1.5 mt-3">
            <button
              onClick={() => { setSelectedCategory('all'); setCurrentPage(1); }}
              className={`px-2.5 py-1 rounded-full text-xs font-medium border transition-all ${
                selectedCategory === 'all'
                  ? 'bg-primary text-primary-foreground border-primary shadow-sm'
                  : 'bg-background border-border text-muted-foreground hover:text-foreground hover:border-foreground/30'
              }`}
            >
              All ({dictionaryEntries.length.toLocaleString()})
            </button>
            {allCategories.map(cat => {
              const cfg = getCategoryConfig(cat);
              const count = dictionaryEntries.filter(e => (e.category || 'medical_term').toLowerCase() === cat).length;
              return (
                <button
                  key={cat}
                  onClick={() => { setSelectedCategory(cat); setCurrentPage(1); }}
                  className={`px-2.5 py-1 rounded-full text-xs font-medium border transition-all ${
                    selectedCategory === cat
                      ? 'bg-primary text-primary-foreground border-primary shadow-sm'
                      : `${cfg.chipClass} text-foreground hover:opacity-80`
                  }`}
                >
                  {cfg.label} ({count})
                </button>
              );
            })}
          </div>
        </CardHeader>

        <CardContent>
          {dictLoading ? (
            <div className="flex justify-center py-16">
              <Loader2 className="h-6 w-6 animate-spin text-primary" />
            </div>
          ) : paginated.length === 0 ? (
            <div className="flex flex-col items-center py-12 text-center">
              <BookOpen className="h-8 w-8 text-muted-foreground mb-2" />
              <p className="text-sm font-medium">No terms match your search</p>
              <p className="text-xs text-muted-foreground mt-1">Try a different keyword or clear the filter</p>
              <Button variant="outline" size="sm" className="mt-3" onClick={() => { setQuery(''); setSelectedCategory('all'); }}>
                Clear filters
              </Button>
            </div>
          ) : (
            <>
              <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
                {paginated.map((entry, idx) => {
                  const cfg = getCategoryConfig(entry.category);
                  const Icon = cfg.icon;
                  return (
                    <div
                      key={`${entry.term}-${idx}`}
                      className={`rounded-lg border p-3.5 flex flex-col gap-2 ${cfg.chipClass}`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <Icon className="h-3.5 w-3.5 flex-shrink-0 text-muted-foreground" />
                          <span className="font-semibold text-sm truncate">{entry.term}</span>
                        </div>
                        <Badge variant="outline" className={`text-[10px] flex-shrink-0 ${cfg.badgeClass}`}>
                          {cfg.label}
                        </Badge>
                      </div>

                      {entry.definition && (
                        <p className="text-xs text-muted-foreground leading-relaxed line-clamp-3">
                          {entry.definition}
                        </p>
                      )}

                      <div className="flex items-center justify-between pt-1 border-t border-border/40">
                        <span className="text-xs text-primary font-medium truncate max-w-[65%]">
                          → {entry.plain_language || entry.term}
                        </span>
                        {entry.source_url ? (
                          <a
                            href={entry.source_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="text-[10px] text-muted-foreground hover:text-primary flex items-center gap-0.5 ml-1"
                          >
                            {entry.source_title || 'MedlinePlus'}
                            <ExternalLink className="h-2.5 w-2.5" />
                          </a>
                        ) : (
                          <span className="text-[10px] text-muted-foreground">UMLS/Internal</span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Pagination */}
              {totalPages > 1 && (
                <div className="flex items-center justify-between mt-6 pt-4 border-t border-border">
                  <span className="text-xs text-muted-foreground">
                    Showing {(currentPage - 1) * PAGE_SIZE + 1}–{Math.min(currentPage * PAGE_SIZE, categoryFiltered.length)} of {categoryFiltered.length.toLocaleString()} terms
                  </span>
                  <div className="flex items-center gap-1.5">
                    <Button
                      variant="outline" size="icon"
                      className="h-8 w-8"
                      disabled={currentPage === 1}
                      onClick={() => setCurrentPage(p => Math.max(1, p - 1))}
                    >
                      <ChevronLeft className="h-4 w-4" />
                    </Button>
                    {/* Page number pills (show up to 7) */}
                    {Array.from({ length: Math.min(totalPages, 7) }, (_, i) => {
                      let page = i + 1;
                      if (totalPages > 7) {
                        if (currentPage <= 4) page = i + 1;
                        else if (currentPage >= totalPages - 3) page = totalPages - 6 + i;
                        else page = currentPage - 3 + i;
                      }
                      return (
                        <Button
                          key={page}
                          variant={page === currentPage ? 'default' : 'outline'}
                          size="icon"
                          className="h-8 w-8 text-xs"
                          onClick={() => setCurrentPage(page)}
                        >
                          {page}
                        </Button>
                      );
                    })}
                    <Button
                      variant="outline" size="icon"
                      className="h-8 w-8"
                      disabled={currentPage === totalPages}
                      onClick={() => setCurrentPage(p => Math.min(totalPages, p + 1))}
                    >
                      <ChevronRight className="h-4 w-4" />
                    </Button>
                  </div>
                </div>
              )}
            </>
          )}
        </CardContent>
      </Card>

      {/* Detected terms from documents */}
      <Card className="shadow-none">
        <CardHeader>
          <CardTitle className="text-base flex items-center gap-2">
            <Filter className="h-4 w-4 text-primary" />
            Terms Detected in Your Documents
            {reviewedTerms.length > 0 && (
              <Badge variant="secondary" className="ml-1">{reviewedTerms.length}</Badge>
            )}
          </CardTitle>
          <CardDescription>
            Every medical term identified across your uploaded documents, with review status and source links.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {loading ? (
            <div className="flex justify-center py-8"><Loader2 className="h-5 w-5 animate-spin text-primary" /></div>
          ) : reviewedTerms.length === 0 ? (
            <div className="flex flex-col items-center py-8 text-center">
              <BookOpen className="h-8 w-8 text-muted-foreground mb-2" />
              <p className="text-sm text-muted-foreground">No terms detected yet. Simplify a document to see detected terminology here.</p>
            </div>
          ) : (
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {reviewedTerms.map(term => (
                <div key={term.id} className="rounded-md border border-border p-3 flex flex-col gap-1.5">
                  <div className="flex items-center gap-2">
                    <span className="font-medium text-sm">{term.term}</span>
                    <Badge variant={
                      term.review_status === 'correct' ? 'success' :
                      term.review_status === 'incorrect' ? 'destructive' :
                      term.review_status === 'needs_review' ? 'warning' : 'secondary'
                    } className="text-[10px] ml-auto">
                      {term.review_status.replace(/_/g, ' ')}
                    </Badge>
                  </div>
                  {term.definition && (
                    <p className="text-xs text-muted-foreground line-clamp-2">{term.definition}</p>
                  )}
                  {term.context && (
                    <p className="text-[11px] text-muted-foreground italic line-clamp-1">"{term.context}"</p>
                  )}
                  {term.source_url && (
                    <a href={term.source_url} target="_blank" rel="noopener noreferrer"
                      className="text-xs text-primary hover:underline inline-flex items-center gap-1 mt-auto">
                      {term.source_title} <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
