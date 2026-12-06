'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { LogOut, Home } from 'lucide-react';
import { useAuth } from '@/lib/auth-context';
import { Button } from '@/components/ui/button';
import { Avatar, AvatarFallback } from '@/components/ui/avatar';
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuItem,
  DropdownMenuSeparator, DropdownMenuTrigger, DropdownMenuLabel,
} from '@/components/ui/dropdown-menu';
import { cn } from '@/lib/utils';

const pageNames: Record<string, string> = {
  '/dashboard': 'Clinical Overview',
  '/analyze': 'Universal Document Analyzer',
  '/terminology': 'Medical Terminology Dictionary',
  '/testing': 'Model Evaluation Arena',
  '/training': 'Fine-Tuning Workbench',
  '/evaluation': 'Research Evaluation Dashboard',
  '/reports': 'Patient Clinical Reports',
};

export function ClinicalTopbar() {
  const pathname = usePathname();
  const { user, profile, signOut, isAdmin } = useAuth();
  const pageName = pageNames[pathname] ?? '';
  const initials = (profile?.display_name ?? user?.email ?? 'U')
    .split(/[\s@.]/)
    .map(s => s[0])
    .slice(0, 2)
    .join('')
    .toUpperCase();

  return (
    <header className="flex h-14 shrink-0 items-center justify-between border-b border-border bg-card px-6">
      <div className="flex items-center gap-2 text-sm">
        <Link href="/" className="flex items-center gap-1.5 text-muted-foreground hover:text-foreground transition-colors">
          <Home className="h-3.5 w-3.5" />
          <span>Home</span>
        </Link>
        {pageName && (
          <>
            <span className="text-muted-foreground/50">/</span>
            <span className="font-medium text-foreground">{pageName}</span>
          </>
        )}
      </div>

      <div className="flex items-center gap-3">
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button className="flex items-center gap-2 rounded-md px-2 py-1.5 hover:bg-secondary transition-colors">
              <Avatar className="h-7 w-7 border border-border">
                <AvatarFallback className="bg-primary/10 text-primary text-xs font-semibold">
                  {initials}
                </AvatarFallback>
              </Avatar>
              <div className="hidden sm:flex flex-col items-start leading-tight">
                <span className="text-xs font-medium text-foreground">
                  {profile?.display_name ?? 'User'}
                </span>
                <span className="text-[10px] text-muted-foreground">
                  {isAdmin ? 'Administrator' : 'Researcher'}
                </span>
              </div>
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-48">
            <DropdownMenuLabel className="text-xs text-muted-foreground">
              {user?.email}
            </DropdownMenuLabel>
            <DropdownMenuSeparator />
            <DropdownMenuItem onClick={() => signOut()} className="text-destructive cursor-pointer">
              <LogOut className="h-4 w-4" />
              <span>Sign out</span>
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </header>
  );
}
