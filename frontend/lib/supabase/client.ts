'use client';

import { createClient, type SupabaseClient } from '@supabase/supabase-js';

const url = process.env.NEXT_PUBLIC_SUPABASE_URL || '';
const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || '';
const isPlaceholder = !url || url.includes('placeholder-project') || url.includes('placeholder');

// In-browser mock client for local execution without external Supabase dependency
function createLocalClient(): SupabaseClient {
  const getStoredSession = () => {
    if (typeof window === 'undefined') return null;
    try {
      const saved = localStorage.getItem('medsimplify_local_session');
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  };

  const listeners = new Set<(event: string, session: any) => void>();

  const auth = {
    getSession: async () => {
      const session = getStoredSession();
      return { data: { session }, error: null };
    },
    onAuthStateChange: (callback: (event: string, session: any) => void) => {
      listeners.add(callback);
      const session = getStoredSession();
      if (session) {
        setTimeout(() => callback('SIGNED_IN', session), 0);
      }
      return {
        data: {
          subscription: {
            unsubscribe: () => {
              listeners.delete(callback);
            },
          },
        },
      };
    },
    signInWithPassword: async ({ email }: { email: string; password?: string }) => {
      const displayName = email.split('@')[0] || 'Researcher';
      const user = {
        id: 'local_user_' + (typeof btoa !== 'undefined' ? btoa(email).replace(/=/g, '').slice(0, 10) : 'demo'),
        email,
        user_metadata: { display_name: displayName },
        app_metadata: {},
        aud: 'authenticated',
        created_at: new Date().toISOString(),
      };
      const session = {
        access_token: 'local_token_' + Date.now(),
        token_type: 'bearer',
        expires_in: 86400,
        refresh_token: 'local_refresh_' + Date.now(),
        user,
      };
      if (typeof window !== 'undefined') {
        localStorage.setItem('medsimplify_local_session', JSON.stringify(session));
      }
      listeners.forEach((cb) => cb('SIGNED_IN', session));
      return { data: { user, session }, error: null };
    },
    signUp: async ({ email, options }: { email: string; password?: string; options?: { data?: { display_name?: string } } }) => {
      const displayName = options?.data?.display_name || email.split('@')[0] || 'Researcher';
      const user = {
        id: 'local_user_' + (typeof btoa !== 'undefined' ? btoa(email).replace(/=/g, '').slice(0, 10) : 'demo'),
        email,
        user_metadata: { display_name: displayName },
        app_metadata: {},
        aud: 'authenticated',
        created_at: new Date().toISOString(),
      };
      const session = {
        access_token: 'local_token_' + Date.now(),
        token_type: 'bearer',
        expires_in: 86400,
        refresh_token: 'local_refresh_' + Date.now(),
        user,
      };
      if (typeof window !== 'undefined') {
        localStorage.setItem('medsimplify_local_session', JSON.stringify(session));
      }
      listeners.forEach((cb) => cb('SIGNED_IN', session));
      return { data: { user, session }, error: null };
    },
    signOut: async () => {
      if (typeof window !== 'undefined') {
        localStorage.removeItem('medsimplify_local_session');
      }
      listeners.forEach((cb) => cb('SIGNED_OUT', null));
      return { error: null };
    },
  };

  // Chainable query builder for tables that always resolves cleanly
  const createQueryBuilder = (tableName: string) => {
    const builder: any = {
      _table: tableName,
      select: (_cols?: string, _opts?: any) => builder,
      insert: (_records: any) => builder,
      upsert: (_records: any) => builder,
      update: (_records: any) => builder,
      delete: () => builder,
      eq: (_col: string, _val: any) => builder,
      in: (_col: string, _vals: any[]) => builder,
      order: (_col: string, _opts?: any) => builder,
      limit: (_n: number) => builder,
      maybeSingle: async () => {
        const session = getStoredSession();
        return {
          data: {
            id: session?.user?.id || 'local_user_demo',
            role: 'admin',
            display_name: session?.user?.user_metadata?.display_name || 'Medical Researcher',
            created_at: new Date().toISOString(),
          },
          error: null,
        };
      },
      single: async () => {
        const session = getStoredSession();
        return {
          data: {
            id: session?.user?.id || 'local_user_demo',
            role: 'admin',
            display_name: session?.user?.user_metadata?.display_name || 'Medical Researcher',
            created_at: new Date().toISOString(),
          },
          error: null,
        };
      },
      then: (resolve: (val: any) => any, _reject?: any) => {
        return Promise.resolve({ data: [], count: 0, error: null }).then(resolve);
      },
    };
    return builder;
  };

  return {
    auth,
    from: createQueryBuilder,
  } as unknown as SupabaseClient;
}

let client: SupabaseClient | null = null;

function getClient(): SupabaseClient {
  if (isPlaceholder) {
    if (!client) {
      client = createLocalClient();
    }
    return client;
  }

  if (!client) {
    try {
      client = createClient(url, anonKey, {
        auth: {
          persistSession: true,
          autoRefreshToken: true,
        },
      });
    } catch (err) {
      console.warn('Could not initialize remote Supabase client, using local client:', err);
      client = createLocalClient();
    }
  }
  return client;
}

export const supabase = new Proxy({} as SupabaseClient, {
  get(_target, prop) {
    const c = getClient();
    const value = (c as unknown as Record<string | symbol, unknown>)[prop];
    return typeof value === 'function' ? value.bind(c) : value;
  },
});
