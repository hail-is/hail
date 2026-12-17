import { lazy, Suspense, useState } from 'react';
import type { ReactNode } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { HailApiError } from './hailApiFetch';

const MAX_RETRIES = 3;

// The package's default entry renders nothing unless NODE_ENV is 'development', and esbuild's
// --minify sets it to 'production', so the devserver build imports the /production entry.
const Devtools = HAIL_UI_DEV
  ? lazy(() => import('@tanstack/react-query-devtools/production').then((m) => ({ default: m.ReactQueryDevtools })))
  : null;

// A 4xx won't change on retry (bad params, an invalid filter, an unknown group). Everything else
// (network errors, 5xx, including /job-list's 503 when the database is busy or a query times out)
// is retried a bounded number of times, so an expensive filter can't be re-sent indefinitely.
export function shouldRetry(failureCount: number, error: unknown): boolean {
  if (error instanceof HailApiError && error.status >= 400 && error.status < 500) return false;
  return failureCount < MAX_RETRIES;
}

export function retryDelayMs(attempt: number, error: unknown): number {
  if (error instanceof HailApiError && error.retryAfterMs != null) return error.retryAfterMs;
  return Math.min(1000 * 2 ** attempt, 30_000);
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: shouldRetry,
        retryDelay: retryDelayMs,
        // Pages poll on their own schedule; a focus refetch would add load without telling the
        // user anything the next poll won't.
        refetchOnWindowFocus: false,
      },
    },
  });
}

// One per React root: each classic-page widget mounted as its own root needs its own.
export function QueryProvider({ children }: { children: ReactNode }): JSX.Element {
  const [client] = useState(createQueryClient);
  return (
    <QueryClientProvider client={client}>
      {children}
      {Devtools && (
        <Suspense fallback={null}>
          <Devtools initialIsOpen={false} />
        </Suspense>
      )}
    </QueryClientProvider>
  );
}
