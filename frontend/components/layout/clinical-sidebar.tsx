'use client';

import { useState, useEffect } from 'react';
import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import {
  LayoutDashboard, FileText, Microscope, FlaskConical,
  BarChart3, BookOpen, FileBarChart, Home,
  ChevronLeft, ChevronRight, Stethoscope, Sparkles
} from 'lucide-react';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';

// Clean, streamlined navigation: Clinical Suite + Research Suite
const clinicalSuite = [
  { href: '/dashboard', label: 'Overview', icon: LayoutDashboard },
  { href: '/analyze', label: 'Document Analyzer', icon: Microscope, isFlagship: true },
  { href: '/reports', label: 'Patient Reports', icon: FileText },
  { href: '/terminology', label: 'Medical Dictionary', icon: BookOpen },
];

const researchSuite = [
  { href: '/testing', label: 'Model Arena', icon: BarChart3 },
  { href: '/training', label: 'Fine-Tuning', icon: FlaskConical },
  { href: '/evaluation', label: 'Evaluation Dashboard', icon: FileBarChart },
];

export function ClinicalSidebar() {
  const pathname = usePathname();
  const router = useRouter();
  const [collapsed, setCollapsed] = useState(false);

  // Pre-warm client router cache for instant 0ms page transitions
  useEffect(() => {
    [...clinicalSuite, ...researchSuite].forEach(item => {
      try {
        router.prefetch(item.href);
      } catch {
        // Safe ignore
      }
    });
  }, [router]);

  return (
    <aside
      className={cn(
        'flex flex-col border-r border-border bg-card transition-[width] duration-200 ease-out',
        collapsed ? 'w-16' : 'w-60'
      )}
    >
      <div className="flex h-14 items-center border-b border-border px-4">
        <Link href="/" prefetch={true} className="flex items-center gap-2.5 overflow-hidden">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-primary text-primary-foreground">
            <Stethoscope className="h-4.5 w-4.5" strokeWidth={2.2} />
          </div>
          {!collapsed && (
            <div className="flex flex-col leading-none">
              <span className="text-[15px] font-bold tracking-tight text-foreground">
                MedSimplify
              </span>
              <span className="text-[10px] text-muted-foreground mt-0.5">
                Clinical NLP Suite
              </span>
            </div>
          )}
        </Link>
      </div>

      <nav className="flex-1 space-y-4 overflow-y-auto scrollbar-thin py-3 px-2">
        {/* Clinical Suite */}
        <div>
          {!collapsed && (
            <div className="px-3 pb-1 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground/70">
              Clinical Care
            </div>
          )}
          <div className="space-y-0.5">
            {clinicalSuite.map(item => {
              const active = pathname === item.href || (item.href !== '/dashboard' && pathname.startsWith(item.href + '/'));
              const Icon = item.icon;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  prefetch={true}
                  onMouseEnter={() => {
                    try { router.prefetch(item.href); } catch {}
                  }}
                  className={cn(
                    'flex items-center gap-2.5 rounded-md px-3 py-2 text-xs font-medium transition-colors relative',
                    active
                      ? 'bg-primary/10 text-primary font-semibold'
                      : 'text-muted-foreground hover:bg-secondary hover:text-foreground'
                  )}
                  title={collapsed ? item.label : undefined}
                >
                  <Icon className="h-4 w-4 shrink-0" strokeWidth={active ? 2.2 : 2} />
                  {!collapsed && (
                    <span className="truncate flex-1">{item.label}</span>
                  )}
                  {!collapsed && item.isFlagship && (
                    <Badge variant="outline" className="text-[9px] px-1 py-0 h-4 bg-primary/10 text-primary border-primary/30">
                      Core
                    </Badge>
                  )}
                </Link>
              );
            })}
          </div>
        </div>

        {/* Research & ML Suite */}
        <div>
          {!collapsed && (
            <div className="px-3 pb-1 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground/70">
              Research &amp; Models
            </div>
          )}
          <div className="space-y-0.5">
            {researchSuite.map(item => {
              const active = pathname === item.href || pathname.startsWith(item.href + '/');
              const Icon = item.icon;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  prefetch={true}
                  onMouseEnter={() => {
                    try { router.prefetch(item.href); } catch {}
                  }}
                  className={cn(
                    'flex items-center gap-2.5 rounded-md px-3 py-2 text-xs font-medium transition-colors',
                    active
                      ? 'bg-primary/10 text-primary font-semibold'
                      : 'text-muted-foreground hover:bg-secondary hover:text-foreground'
                  )}
                  title={collapsed ? item.label : undefined}
                >
                  <Icon className="h-4 w-4 shrink-0" strokeWidth={active ? 2.2 : 2} />
                  {!collapsed && <span className="truncate">{item.label}</span>}
                </Link>
              );
            })}
          </div>
        </div>
      </nav>

      <div className="border-t border-border p-2">
        <Button
          variant="ghost"
          size="sm"
          onClick={() => setCollapsed(!collapsed)}
          className="w-full justify-center text-muted-foreground h-8 text-xs"
        >
          {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          {!collapsed && <span className="ml-2">Collapse</span>}
        </Button>
      </div>
    </aside>
  );
}
