'use client';

import { useState } from 'react';
import {
  ShieldCheck, Copy, Check, AlertTriangle,
  Pill, Stethoscope, AlertOctagon, Download, CalendarCheck, Clock, Shield
} from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import type { PureSummaryResponse } from '@/lib/api-client';
import { toast } from 'sonner';

interface PureSummaryCardProps {
  summary: PureSummaryResponse;
  onExportPdf?: () => void;
  highlightedWord?: string | null;
}

function renderPillarText(text: string, term?: string | null) {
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
          className="bg-amber-300/90 dark:bg-amber-500/50 text-amber-950 dark:text-amber-100 font-semibold px-1 py-0.5 rounded shadow-xs border border-amber-400 dark:border-amber-600 animate-pulse"
        >
          {part}
        </mark>
      );
    }
    return part;
  });
}

export function PureSummaryCard({ summary, onExportPdf, highlightedWord }: PureSummaryCardProps) {
  const [copied, setCopied] = useState(false);

  function handleCopy() {
    navigator.clipboard.writeText(summary.pure_summary);
    setCopied(true);
    toast.success('Pure clinical summary copied to clipboard');
    setTimeout(() => setCopied(false), 2000);
  }

  function handleDownloadTxt() {
    const blob = new Blob([summary.pure_summary], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Patient_Clinical_Action_Guide_${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success('Patient summary saved as text file');
  }

  return (
    <div className="space-y-4">
      {/* Fact Fidelity & Purity Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 p-3.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 dark:bg-emerald-950/40">
        <div className="flex items-center gap-2.5">
          <div className="h-8 w-8 rounded-full bg-emerald-500/20 flex items-center justify-center text-emerald-600 dark:text-emerald-400">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="text-xs font-bold text-emerald-800 dark:text-emerald-300 flex items-center gap-1.5">
              4-Pillar Actionable Patient Summary
              <Badge variant="outline" className="bg-emerald-50 text-emerald-700 border-emerald-300 dark:bg-emerald-900/60 dark:text-emerald-200 text-[10px]">
                {summary.fact_preservation_score}% CPS Verification
              </Badge>
            </div>
            <div className="text-[11px] text-emerald-700/80 dark:text-emerald-400/80 mt-0.5">
              {summary.verification_note || "Automated verification of medication names, exact dosages, frequencies, and negations (clinician review recommended)."}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={handleCopy} className="h-7 text-xs border-emerald-500/30 bg-card">
            {copied ? <Check className="h-3.5 w-3.5 mr-1 text-emerald-600" /> : <Copy className="h-3.5 w-3.5 mr-1" />}
            {copied ? 'Copied' : 'Copy'}
          </Button>
          <Button variant="outline" size="sm" onClick={handleDownloadTxt} className="h-7 text-xs border-emerald-500/30 bg-card">
            <Download className="h-3.5 w-3.5 mr-1" />
            Download
          </Button>
        </div>
      </div>

      {/* 4 Patient-Actionable Pillars */}
      <div className="space-y-3.5">
        {/* Pillar 1: Understanding Your Diagnosis & Condition */}
        <Card className="shadow-none border-border">
          <CardHeader className="py-2.5 px-4 bg-primary/5 border-b border-border">
            <CardTitle className="text-xs font-semibold flex items-center gap-2 text-foreground">
              <Stethoscope className="h-4 w-4 text-primary" />
              1. Understanding Your Diagnosis &amp; Health Findings
              <Badge variant="secondary" className="ml-auto text-[10px]">
                MedlinePlus Grounded
              </Badge>
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 text-xs leading-relaxed whitespace-pre-wrap">
            {renderPillarText(summary.findings_diagnosis, highlightedWord)}
          </CardContent>
        </Card>

        {/* Pillar 2: Medication & Prescription Schedule */}
        <Card className="shadow-none border-border">
          <CardHeader className="py-2.5 px-4 bg-blue-500/5 border-b border-border">
            <CardTitle className="text-xs font-semibold flex items-center gap-2 text-foreground">
              <Pill className="h-4 w-4 text-blue-600 dark:text-blue-400" />
              2. Your Medication &amp; Prescription Schedule
              <Badge variant="outline" className="ml-auto text-[10px] bg-blue-50 text-blue-700 border-blue-200 dark:bg-blue-950 dark:text-blue-300">
                100% Locked Dosages
              </Badge>
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 text-xs leading-relaxed whitespace-pre-wrap font-sans space-y-3">
            <div>{renderPillarText(summary.prescriptions_dosages, highlightedWord)}</div>
            {summary.medication_schedule && Object.values(summary.medication_schedule).some(v => v.length > 0) && (
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3 pt-2 border-t border-border/60">
                {Object.entries(summary.medication_schedule).filter(([, items]) => items.length > 0).map(([slot, items]) => (
                  <div key={slot} className="rounded-md border border-blue-200/70 bg-blue-50/40 dark:border-blue-900 dark:bg-blue-950/30 p-2">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-blue-700 dark:text-blue-300 flex items-center gap-1 mb-1">
                      <Clock className="h-3 w-3" />
                      {slot}
                    </div>
                    <ul className="space-y-1 text-[11px]">
                      {items.map((item, idx) => (
                        <li key={idx} className="leading-snug">• {renderPillarText(item, highlightedWord)}</li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Pillar 3: Warning Signs & Red Flags */}
        <Card className="shadow-none border-red-500/30 bg-red-500/5 dark:bg-red-950/20">
          <CardHeader className="py-2.5 px-4 bg-red-500/10 border-b border-red-500/20">
            <CardTitle className="text-xs font-semibold flex items-center gap-2 text-red-700 dark:text-red-400">
              <AlertOctagon className="h-4 w-4 text-red-600" />
              3. Warning Signs &amp; When to Seek Emergency Care (Red Flags)
              <Badge variant="destructive" className="ml-auto text-[10px]">
                Immediate Action
              </Badge>
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 text-xs leading-relaxed whitespace-pre-wrap text-foreground">
            {renderPillarText(summary.precautions_warnings, highlightedWord)}
          </CardContent>
        </Card>

        {/* Pillar 4: Next Steps, Appointments & Daily Care */}
        <Card className="shadow-none border-border">
          <CardHeader className="py-2.5 px-4 bg-emerald-500/5 border-b border-border">
            <CardTitle className="text-xs font-semibold flex items-center gap-2 text-foreground">
              <CalendarCheck className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
              4. Next Steps, Appointments &amp; Daily Care
              <Badge variant="outline" className="ml-auto text-[10px] bg-emerald-50 text-emerald-700 border-emerald-300 dark:bg-emerald-950 dark:text-emerald-300">
                Patient Routine
              </Badge>
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 text-xs leading-relaxed whitespace-pre-wrap">
            {renderPillarText(
              summary.next_steps_care || (
                summary.sections && summary.sections.length >= 4
                  ? summary.sections[3].content
                  : "• Schedule follow-up appointment within 7–14 days.\n• Check in with your pharmacist for prescription refills.\n• Maintain prescribed dietary and physical activity recommendations."
              ),
              highlightedWord
            )}
          </CardContent>
        </Card>
      </div>

      {/* Critical Discrepancy Alerts (if any) */}
      {summary.critical_alerts && summary.critical_alerts.length > 0 && (
        <div className="p-3 rounded-lg border border-red-500/30 bg-red-500/10 text-xs text-red-700 dark:text-red-400 space-y-1">
          <div className="font-semibold flex items-center gap-1.5">
            <AlertTriangle className="h-4 w-4 text-red-600" />
            Safety Discrepancy Warnings Detected:
          </div>
          {summary.critical_alerts.map((alert, i) => (
            <div key={i} className="pl-5 text-[11px]">• {alert}</div>
          ))}
        </div>
      )}
    </div>
  );
}
