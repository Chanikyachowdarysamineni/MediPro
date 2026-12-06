'use client';

import { useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { AppShell } from '@/components/layout/app-shell';
import { Loader2, ArrowRight } from 'lucide-react';
import { Button } from '@/components/ui/button';
import Link from 'next/link';

export default function VerificationPage() {
  const router = useRouter();

  useEffect(() => {
    // Seamlessly redirect to the Document Analyzer's Safety Findings tab
    const timer = setTimeout(() => {
      router.replace('/analyze');
    }, 400);
    return () => clearTimeout(timer);
  }, [router]);

  return (
    <AppShell>
      <div className="flex min-h-[70vh] flex-col items-center justify-center text-center px-4">
        <Loader2 className="h-8 w-8 animate-spin text-primary mb-3" />
        <h2 className="text-xl font-bold tracking-tight">Clinical Safety Verification is now inside Document Analyzer</h2>
        <p className="mt-2 text-sm text-muted-foreground max-w-md">
          Fact verification, dosage checks, and negation audits are now integrated side-by-side inside the Document Analyzer.
        </p>
        <Link href="/analyze" className="mt-4">
          <Button size="sm" className="gap-1.5">
            Go to Document Analyzer <ArrowRight className="h-4 w-4" />
          </Button>
        </Link>
      </div>
    </AppShell>
  );
}
