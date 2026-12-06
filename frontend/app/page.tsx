'use client';

import Link from 'next/link';
import {
  Stethoscope, FileText, ScanLine, ShieldCheck, BarChart3,
  BookOpen, ArrowRight, Lock, Microscope, CheckCircle2, Database,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="sticky top-0 z-40 border-b border-border bg-card/80 backdrop-blur-sm">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-md bg-primary text-primary-foreground">
              <Stethoscope className="h-5 w-5" strokeWidth={2.2} />
            </div>
            <span className="text-lg font-semibold tracking-tight">MedSimplify</span>
          </div>
          <nav className="flex items-center gap-3">
            <Link href="/login">
              <Button variant="ghost" size="sm">Sign in</Button>
            </Link>
            <Link href="/register">
              <Button size="sm">Get started</Button>
            </Link>
          </nav>
        </div>
      </header>

      {/* Hero */}
      <section className="relative overflow-hidden border-b border-border">
        <div className="mx-auto max-w-6xl px-6 py-20 md:py-28">
          <div className="max-w-3xl">
            <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-border bg-secondary px-3 py-1 text-xs font-medium text-muted-foreground">
              <span className="h-1.5 w-1.5 rounded-full bg-success" />
              Explainable NLP Research Platform
            </div>
            <h1 className="text-4xl font-bold tracking-tight text-foreground md:text-5xl">
              Simplifying medical terminology into language patients understand
            </h1>
            <p className="mt-6 text-lg text-muted-foreground leading-relaxed">
              An AI-powered platform that transforms complex medical reports and healthcare
              instructions into clear, patient-friendly explanations — while preserving clinical
              meaning and verifying that no critical information is lost.
            </p>
            <div className="mt-8 flex flex-col gap-3 sm:flex-row">
              <Link href="/register">
                <Button size="lg" className="w-full sm:w-auto">
                  Analyze a document
                  <ArrowRight className="ml-2 h-4 w-4" />
                </Button>
              </Link>
              <Link href="/login">
                <Button variant="outline" size="lg" className="w-full sm:w-auto">
                  Sign in to dashboard
                </Button>
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* How it works */}
      <section className="border-b border-border py-20">
        <div className="mx-auto max-w-6xl px-6">
          <h2 className="text-2xl font-semibold tracking-tight mb-2">How the system works</h2>
          <p className="text-muted-foreground mb-10">A complete pipeline from document intake to verified, patient-friendly output.</p>
          <div className="grid gap-6 md:grid-cols-4">
            {[
              { icon: FileText, title: '1. Document intake', desc: 'Upload PDFs, images, or scanned reports. Text is extracted or OCR is run with confidence scoring.' },
              { icon: BookOpen, title: '2. Term detection', desc: 'Difficult medical terminology is identified, explained in context, and linked to trusted sources.' },
              { icon: Microscope, title: '3. Simplification', desc: 'Complex text is rewritten into plain language while preserving diagnoses, medications, and values.' },
              { icon: ShieldCheck, title: '4. Verification', desc: 'Clinical fidelity checks detect changed numbers, dropped negation, missing medications, and contradictions.' },
            ].map((step, i) => {
              const Icon = step.icon;
              return (
                <Card key={i} className="border-border shadow-none">
                  <CardContent className="pt-6">
                    <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-md bg-primary/10 text-primary">
                      <Icon className="h-5 w-5" />
                    </div>
                    <h3 className="font-semibold text-sm mb-2">{step.title}</h3>
                    <p className="text-sm text-muted-foreground leading-relaxed">{step.desc}</p>
                  </CardContent>
                </Card>
              );
            })}
          </div>
        </div>
      </section>

      {/* Capabilities */}
      <section className="border-b border-border py-20 bg-secondary/30">
        <div className="mx-auto max-w-6xl px-6">
          <h2 className="text-2xl font-semibold tracking-tight mb-2">Major capabilities</h2>
          <p className="text-muted-foreground mb-10">Built for healthcare research, with reproducible evaluation and measurable clinical fidelity.</p>
          <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
            {[
              { icon: ScanLine, title: 'Scanned document OCR', desc: 'Process physical reports with camera capture, image preprocessing, and text extraction with confidence indicators.' },
              { icon: ShieldCheck, title: 'Clinical meaning verification', desc: 'Automated checks for numerical values, medication names, dosages, negation, uncertainty, and fact omission.' },
              { icon: BookOpen, title: 'Explainable terminology', desc: 'Each flagged term shows its context, a plain definition, and a trusted source reference from MedlinePlus.' },
              { icon: Database, title: 'Dataset management', desc: 'Import and version research datasets like Med-EASi with quality analysis and document-level splits.' },
              { icon: BarChart3, title: 'Model evaluation', desc: 'Confusion matrices, SARI/BLEU/ROUGE metrics, readability scores, and training curves from real experiments.' },
              { icon: FileText, title: 'Two report types', desc: 'Generate patient-friendly explanations and separate scientific evaluation reports with PDF and CSV export.' },
            ].map((cap, i) => {
              const Icon = cap.icon;
              return (
                <Card key={i} className="border-border shadow-none bg-card">
                  <CardContent className="pt-6">
                    <Icon className="h-6 w-6 text-primary mb-3" />
                    <h3 className="font-semibold text-sm mb-2">{cap.title}</h3>
                    <p className="text-sm text-muted-foreground leading-relaxed">{cap.desc}</p>
                  </CardContent>
                </Card>
              );
            })}
          </div>
        </div>
      </section>

      {/* Supported formats */}
      <section className="border-b border-border py-16">
        <div className="mx-auto max-w-6xl px-6">
          <div className="flex flex-col items-start gap-8 md:flex-row md:items-center md:justify-between">
            <div>
              <h2 className="text-xl font-semibold tracking-tight mb-2">Supported document types</h2>
              <p className="text-muted-foreground text-sm">Digital documents and scanned physical reports.</p>
            </div>
            <div className="flex flex-wrap gap-2">
              {['PDF', 'DOCX', 'TXT', 'JPG', 'PNG', 'Scanned PDF'].map(fmt => (
                <span key={fmt} className="rounded-md border border-border bg-card px-3 py-1.5 text-xs font-medium text-foreground">
                  {fmt}
                </span>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Privacy & safety */}
      <section className="border-b border-border py-20 bg-secondary/30">
        <div className="mx-auto max-w-4xl px-6">
          <div className="flex items-start gap-4">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-md bg-primary/10 text-primary">
              <Lock className="h-6 w-6" />
            </div>
            <div>
              <h2 className="text-xl font-semibold tracking-tight mb-3">Privacy and safety</h2>
              <ul className="space-y-2.5 text-sm text-muted-foreground">
                <li className="flex items-start gap-2">
                  <CheckCircle2 className="h-4 w-4 text-success shrink-0 mt-0.5" />
                  <span>Documents are processed in your browser and stored with row-level security — only you can access your own data.</span>
                </li>
                <li className="flex items-start gap-2">
                  <CheckCircle2 className="h-4 w-4 text-success shrink-0 mt-0.5" />
                  <span>All generated explanations are clearly labeled as informational and not a substitute for professional medical advice.</span>
                </li>
                <li className="flex items-start gap-2">
                  <CheckCircle2 className="h-4 w-4 text-success shrink-0 mt-0.5" />
                  <span>The system never invents missing information or converts uncertain findings into confirmed diagnoses.</span>
                </li>
                <li className="flex items-start gap-2">
                  <CheckCircle2 className="h-4 w-4 text-success shrink-0 mt-0.5" />
                  <span>Clinical verification flags are marked for human review — no automated system can certify clinical correctness.</span>
                </li>
              </ul>
            </div>
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-20">
        <div className="mx-auto max-w-4xl px-6 text-center">
          <h2 className="text-2xl font-semibold tracking-tight mb-4">Start simplifying medical documents</h2>
          <p className="text-muted-foreground mb-8">Create an account to access the full research platform.</p>
          <Link href="/register">
            <Button size="lg">
              Get started
              <ArrowRight className="ml-2 h-4 w-4" />
            </Button>
          </Link>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-border py-8">
        <div className="mx-auto max-w-6xl px-6">
          <div className="flex flex-col items-center justify-between gap-4 text-sm text-muted-foreground md:flex-row">
            <div className="flex items-center gap-2">
              <Stethoscope className="h-4 w-4 text-primary" />
              <span>MedSimplify — Explainable NLP for Medical Text Simplification</span>
            </div>
            <p className="text-xs">Informational only. Not a substitute for professional medical advice.</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
