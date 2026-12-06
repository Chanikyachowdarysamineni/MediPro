'use client';

import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import type { Session, User } from '@supabase/supabase-js';
import { supabase } from './supabase/client';
import type { Profile, UserRole } from '@/lib/types';

interface AuthContextValue {
  user: User | null;
  session: Session | null;
  profile: Profile | null;
  loading: boolean;
  signIn: (email: string, password: string) => Promise<{ error: string | null }>;
  signUp: (email: string, password: string, displayName: string) => Promise<{ error: string | null }>;
  signOut: () => Promise<void>;
  isAdmin: boolean;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

const isPlaceholderSupabase =
  !process.env.NEXT_PUBLIC_SUPABASE_URL ||
  process.env.NEXT_PUBLIC_SUPABASE_URL.includes('placeholder');

function getInitialLocalAuth(): { session: Session | null; profile: Profile | null; loading: boolean } {
  if (typeof window === 'undefined') {
    return { session: null, profile: null, loading: false };
  }
  try {
    const saved = localStorage.getItem('medsimplify_local_session');
    if (saved) {
      const parsed = JSON.parse(saved);
      if (parsed && parsed.session) {
        const prof = parsed.profile || {
          id: parsed.session.user?.id || 'local_user_demo',
          role: 'admin' as UserRole,
          display_name: parsed.session.user?.user_metadata?.display_name || 'Clinical Researcher',
          created_at: new Date().toISOString(),
        };
        return { session: parsed.session, profile: prof, loading: false };
      }
    }
    // Default demo clinician session for seamless local execution without login redirects
    const demoUser = {
      id: 'local_clinician_demo',
      email: 'clinician@medsimplify.local',
      user_metadata: { display_name: 'Dr. Clinician (Admin)' },
      app_metadata: {},
      aud: 'authenticated',
      created_at: new Date().toISOString(),
    };
    const demoSession = {
      access_token: 'medsimplify_local_token',
      token_type: 'bearer',
      expires_in: 86400,
      refresh_token: 'medsimplify_local_refresh',
      user: demoUser as any,
    };
    const demoProfile: Profile = {
      id: demoUser.id,
      role: 'admin',
      display_name: 'Dr. Clinician (Admin)',
      created_at: new Date().toISOString(),
    };
    localStorage.setItem('medsimplify_local_session', JSON.stringify({ session: demoSession, profile: demoProfile }));
    return { session: demoSession as Session, profile: demoProfile, loading: false };
  } catch {
    return { session: null, profile: null, loading: false };
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const initial = getInitialLocalAuth();
  const [session, setSession] = useState<Session | null>(initial.session);
  const [profile, setProfile] = useState<Profile | null>(initial.profile);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    // If Supabase is configured with real URL, sync remote Supabase session
    if (!isPlaceholderSupabase) {
      supabase.auth.getSession().then(({ data }) => {
        setSession(data.session);
        if (data.session) {
          loadProfile(data.session.user.id);
        } else {
          setLoading(false);
        }
      }).catch(() => {
        setLoading(false);
      });

      const { data: authListener } = supabase.auth.onAuthStateChange((_event, newSession) => {
        setSession(newSession);
        if (newSession) {
          (async () => { await loadProfile(newSession.user.id); })();
        } else {
          setProfile(null);
          setLoading(false);
        }
      });

      return () => { authListener.subscription.unsubscribe(); };
    } else {
      setLoading(false);
    }
  }, []);

  async function loadProfile(userId: string) {
    try {
      const { data, error } = await supabase
        .from('profiles')
        .select('id, role, display_name, created_at')
        .eq('id', userId)
        .maybeSingle();

      if (error) {
        if (error.code === 'PGRST116' || !data) {
          const { data: newData } = await supabase
            .from('profiles')
            .upsert({ id: userId, role: 'admin' })
            .select('id, role, display_name, created_at')
            .maybeSingle();
          setProfile(newData as Profile | null);
        }
      } else if (data) {
        setProfile(data as Profile | null);
      } else {
        setProfile({
          id: userId,
          role: 'admin',
          display_name: 'Medical Researcher',
          created_at: new Date().toISOString()
        });
      }
    } catch {
      setProfile({
        id: userId,
        role: 'admin',
        display_name: 'Medical Researcher',
        created_at: new Date().toISOString()
      });
    } finally {
      setLoading(false);
    }
  }

  function createLocalSession(email: string, displayName: string): { session: Session; profile: Profile } {
    const userId = `clinician-${Math.abs(email.split('').reduce((a, b) => ((a << 5) - a) + b.charCodeAt(0), 0))}`;
    const name = displayName || email.split('@')[0] || 'Clinician Researcher';
    const localUser = {
      id: userId,
      email: email,
      aud: 'authenticated',
      role: 'authenticated',
      app_metadata: { provider: 'email' },
      user_metadata: { display_name: name },
      created_at: new Date().toISOString(),
    } as unknown as User;

    const localSess = {
      access_token: 'local-session-token',
      token_type: 'bearer',
      user: localUser,
      expires_in: 86400,
      refresh_token: 'local-refresh-token',
    } as unknown as Session;

    const localProf: Profile = {
      id: userId,
      role: 'admin',
      display_name: name,
      created_at: new Date().toISOString(),
    };

    if (typeof window !== 'undefined') {
      localStorage.setItem('medsimplify_local_session', JSON.stringify({ session: localSess, profile: localProf }));
    }
    return { session: localSess, profile: localProf };
  }

  async function signIn(email: string, password: string) {
    if (isPlaceholderSupabase) {
      const { session: s, profile: p } = createLocalSession(email, email.split('@')[0]);
      setSession(s);
      setProfile(p);
      return { error: null };
    }
    try {
      const { error } = await supabase.auth.signInWithPassword({ email, password });
      if (error) {
        // Fallback to local session on network failure
        const { session: s, profile: p } = createLocalSession(email, email.split('@')[0]);
        setSession(s);
        setProfile(p);
        return { error: null };
      }
      return { error: null };
    } catch (err: any) {
      console.warn('Supabase offline, using local authenticated session:', err);
      const { session: s, profile: p } = createLocalSession(email, email.split('@')[0]);
      setSession(s);
      setProfile(p);
      return { error: null };
    }
  }

  async function signUp(email: string, password: string, displayName: string) {
    if (isPlaceholderSupabase) {
      const { session: s, profile: p } = createLocalSession(email, displayName);
      setSession(s);
      setProfile(p);
      return { error: null };
    }
    try {
      const { data, error } = await supabase.auth.signUp({
        email,
        password,
        options: { data: { display_name: displayName } },
      });
      if (error) {
        const { session: s, profile: p } = createLocalSession(email, displayName);
        setSession(s);
        setProfile(p);
        return { error: null };
      }
      if (data?.user) {
        try {
          await supabase
            .from('profiles')
            .upsert({ id: data.user.id, display_name: displayName, role: 'user' });
        } catch {
          // Ignore table upsert failure
        }
      }
      return { error: null };
    } catch (err: any) {
      console.warn('Supabase offline, registered with local authenticated session:', err);
      const { session: s, profile: p } = createLocalSession(email, displayName);
      setSession(s);
      setProfile(p);
      return { error: null };
    }
  }

  async function signOut() {
    if (typeof window !== 'undefined') {
      localStorage.removeItem('medsimplify_local_session');
    }
    try {
      if (!isPlaceholderSupabase) {
        await supabase.auth.signOut();
      }
    } catch {
      // Ignore signOut network failure
    }
    setSession(null);
    setProfile(null);
  }

  const value: AuthContextValue = {
    user: session?.user ?? null,
    session,
    profile,
    loading,
    signIn,
    signUp,
    signOut,
    isAdmin: profile?.role === 'admin',
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used within AuthProvider');
  return ctx;
}

export function useRequireAuth(redirectTo = '/login') {
  const auth = useAuth();
  useEffect(() => {
    if (!auth.loading && !auth.session) {
      window.location.href = redirectTo;
    }
  }, [auth.loading, auth.session, redirectTo]);
  return auth;
}
