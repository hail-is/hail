// A non-OK response from a Hail service. `message` names the request, for logs; `reason` is just
// the server's explanation (aiohttp's "400: <reason>" body, minus the status prefix), for showing
// to a user. `status` lets the query client skip retrying 4xx, and `retryAfterMs` carries any
// Retry-After the server sent (the batch front end sends one with its 503s).
export class HailApiError extends Error {
  readonly status: number;
  readonly reason: string;
  readonly retryAfterMs: number | null;

  constructor(message: string, status: number, reason: string, retryAfterMs: number | null) {
    super(message);
    this.name = 'HailApiError';
    this.status = status;
    this.reason = reason;
    this.retryAfterMs = retryAfterMs;
  }
}

// The message to show a user for an error thrown by a call to a Hail service.
export function userFacingErrorMessage(e: unknown): string {
  if (e instanceof HailApiError) return e.reason;
  return e instanceof Error ? e.message : String(e);
}

function parseRetryAfterMs(header: string | null): number | null {
  if (header == null) return null;
  const secs = Number(header);
  return Number.isFinite(secs) && secs >= 0 ? secs * 1000 : null;
}

// Sends a request to a Hail service API endpoint, attaching the CSRF token (read from the
// <meta name="csrf"> tag every rendered page carries) for any request that isn't GET/HEAD —
// the server only enforces it for mutating methods, but it's harmless to have this check the
// method rather than force every caller to know that. Throws on a non-OK response.
async function hailFetch(url: string, init?: RequestInit): Promise<Response> {
  const method = (init?.method ?? 'GET').toUpperCase();
  const headers = new Headers(init?.headers);
  if (method !== 'GET' && method !== 'HEAD') {
    const token = document.head.querySelector('meta[name="csrf"]')?.getAttribute('value');
    if (token) headers.set('X-CSRF-Token', token);
  }
  // 'include' (not 'same-origin'): dashboards call sibling hail services (e.g. monitoring calling
  // batch) which are cross-origin but same-site, so the shared session cookie (domain=hail.is) is
  // only attached if we explicitly ask for it.
  const resp = await fetch(url, { credentials: 'include', ...init, headers });
  if (!resp.ok) {
    const text = await resp.text().catch(() => '');
    const reason = text.trim().replace(/^\d{3}: /, '') || `HTTP ${resp.status}`;
    throw new HailApiError(
      `${method} ${url} failed (HTTP ${resp.status})${text ? `: ${text}` : ''}`,
      resp.status,
      reason,
      parseRetryAfterMs(resp.headers.get('Retry-After')),
    );
  }
  return resp;
}

// Fetches and parses a JSON response body of shape T. Use this when the caller needs the
// response; if the endpoint may reply with an empty body, use hailApiFetchVoid instead — this
// throws a clear error rather than a cryptic "Unexpected end of JSON input" if the body is empty.
export async function hailApiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await hailFetch(url, init);
  const text = await resp.text();
  if (text.length === 0) {
    const method = (init?.method ?? 'GET').toUpperCase();
    throw new Error(`${method} ${url}: expected a JSON response body but received an empty one`);
  }
  return JSON.parse(text) as T;
}

// Sends a request whose response body (if any) the caller doesn't need. Never attempts to parse
// the body as JSON, so it's safe against endpoints that reply with an empty body.
export async function hailApiFetchVoid(url: string, init?: RequestInit): Promise<void> {
  const resp = await hailFetch(url, init);
  await resp.text().catch(() => undefined);
}
