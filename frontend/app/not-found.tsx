import Link from 'next/link';
import { Button } from '@/components/ui/button';

export default function NotFound() {
  return (
    <div className="flex min-h-[70vh] flex-col items-center justify-center text-center px-4">
      <h1 className="text-4xl font-extrabold tracking-tight sm:text-5xl text-foreground">
        404 - Page Not Found
      </h1>
      <p className="mt-4 text-sm text-muted-foreground max-w-md">
        The clinical page or document resource you requested could not be found.
      </p>
      <div className="mt-6 flex gap-3">
        <Link href="/">
          <Button variant="default" size="sm">
            Return to Dashboard
          </Button>
        </Link>
        <Link href="/analyze">
          <Button variant="outline" size="sm">
            Open Document Analyzer
          </Button>
        </Link>
      </div>
    </div>
  );
}
