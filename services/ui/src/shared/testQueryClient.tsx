import type { ReactNode } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, renderHook } from '@testing-library/react';
import type { RenderHookOptions } from '@testing-library/react';

// Test-only: no retries, so a failing request surfaces as an error immediately.
export function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: { queries: { retry: false, refetchOnWindowFocus: false } },
  });
}

function wrapperFor(client: QueryClient) {
  return function Wrapper({ children }: { children: ReactNode }): JSX.Element {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
  };
}

export function renderHookWithClient<Result, Props>(
  hook: (_props: Props) => Result,
  options?: Omit<RenderHookOptions<Props>, 'wrapper'> & { client?: QueryClient },
) {
  const client = options?.client ?? createTestQueryClient();
  return { client, ...renderHook(hook, { ...options, wrapper: wrapperFor(client) }) };
}

export function renderWithClient(ui: JSX.Element, client: QueryClient = createTestQueryClient()) {
  return { client, ...render(ui, { wrapper: wrapperFor(client) }) };
}
