import { hailApiFetch, hailApiFetchVoid } from './hailApiFetch';

// Wire types + client for the batch service's API. Colocated in shared/ rather than
// batch/components/ because the frontend treats the backend as one API surface — any service
// UI may need to call another service's API (e.g. monitoring's billing dashboard already calls
// batch's billing_breakdown endpoint), so a service's API contract lives in shared/, not with
// whichever page happens to call it first. See dev-docs/services/ui/README.md.

export interface CostBreakdownEntry {
  resource: string;
  cost: number;
}

export interface Batch {
  id: number;
  user: string;
  billing_project: string;
  state: 'open' | 'running' | 'success' | 'failure' | 'cancelled';
  complete: boolean;
  n_jobs: number;
  n_completed: number;
  n_succeeded: number;
  n_failed: number;
  n_cancelled: number;
  time_created?: string | null;
  time_completed?: string | null;
  duration_ms?: number | null;
  duration?: string | null;
  msec_mcpu?: number | null;
  cost: number;
  cost_breakdown?: CostBreakdownEntry[] | null;
  attributes?: Record<string, string>;
}

export interface BatchListPage {
  batches: Batch[];
  last_batch_id?: number;
}

export type JobState = 'Pending' | 'Ready' | 'Creating' | 'Running' | 'Success' | 'Failed' | 'Error' | 'Cancelled';

export const TERMINAL_JOB_STATES: readonly JobState[] = ['Success', 'Failed', 'Error', 'Cancelled'];

export type JobListInclude =
  | 'start_time'
  | 'end_time'
  | 'latest_attempt_duration'
  | 'exit_code'
  | 'attempts'
  | 'attempts.cost_per_hour'
  | 'parent_ids'
  | 'cost'
  | 'total_jobs';

export interface JobListAttempt {
  attempt_id: string;
  instance_name: string | null;
  start_time: number | null;
  end_time: number | null;
  reason: string | null;
  cost_per_hour: number | null;
}

// /job-list never omits a key: anything not requested via `include` is null. Times are ms since
// the epoch, durations ms, cost US dollars (null for a job that never ran).
export interface JobListEntry {
  job_id: number;
  job_group_id: number;
  name: string | null;
  state: JobState;
  start_time: number | null;
  end_time: number | null;
  latest_attempt_duration: number | null;
  exit_code: number | null;
  cost: number | null;
  attempts: JobListAttempt[] | null;
  parent_ids: number[] | null;
  parent_ids_truncated: boolean | null;
}

export type ScanDirection = 'forward' | 'backward';

// Send these back as-is to page; the server does the ±1.
export interface JobListPageLink {
  scan_start_job_id: number;
  scan_direction: ScanDirection;
}

export interface ScanRange {
  min: number | null;
  max: number | null;
  stable_below_job_id: number;
}

export interface JobListPagination {
  first_job_id: number | null;
  last_job_id: number | null;
  next_page: JobListPageLink | null;
  previous_page: JobListPageLink | null;
  page_end_reason: 'limit' | 'scan_size' | 'parent_edges' | 'boundary' | null;
  scan_range: ScanRange;
  total_jobs: number | null;
}

export interface JobListResponse {
  jobs: JobListEntry[];
  include: JobListInclude[];
  pagination: JobListPagination;
}

export type JobListFilterValue = string | number | (string | number)[];

export interface JobListFilterLeaf {
  field: string;
  op: string;
  value?: JobListFilterValue;
  key?: string;
}

export type JobListFilter = JobListFilterLeaf | { and: JobListFilter[] } | { or: JobListFilter[] };

// One job group's own counts, as /job-groups returns them. Counts include sub-groups' jobs.
export interface JobGroup {
  job_group_id: number;
  state: 'running' | 'success' | 'failure' | 'cancelled';
  complete: boolean;
  n_jobs: number;
  n_completed: number;
  n_succeeded: number;
  n_failed: number;
  n_cancelled: number;
  cost: number;
  attributes?: Record<string, string>;
}

export interface JobGroupListPage {
  job_groups: JobGroup[];
  last_job_group_id?: number;
}

export const ROOT_JOB_GROUP_ID = 0;

export interface JobListParams {
  // Defaults to the root group. The API's own default for `recursive` is false, so it's required here.
  jobGroupIds?: number[];
  recursive: boolean;
  filter?: JobListFilter | null;
  include?: JobListInclude[];
  scanStartJobId?: number;
  scanDirection?: ScanDirection;
  limit?: number;
  maxScanSize?: number;
}

export function jobListSearchParams(params: JobListParams): URLSearchParams {
  const search = new URLSearchParams();
  search.set('job_group_ids', (params.jobGroupIds ?? [0]).join(','));
  search.set('recursive', String(params.recursive));
  if (params.filter != null) search.set('filter', JSON.stringify(params.filter));
  if (params.include != null && params.include.length > 0) search.set('include', params.include.join(','));
  if (params.scanStartJobId != null) search.set('scan_start_job_id', String(params.scanStartJobId));
  if (params.scanDirection != null) search.set('scan_direction', params.scanDirection);
  if (params.limit != null) search.set('limit', String(params.limit));
  if (params.maxScanSize != null) search.set('max_scan_size', String(params.maxScanSize));
  return search;
}

// Query keys. /job-list entries share the ['jobList', batchId] prefix so a page can invalidate
// all of them at once; fetch-everything blocks live under their own root so that doesn't
// refetch frozen blocks.
export const batchQueryKeys = {
  batch: (batchId: number | string) => ['batch', String(batchId)] as const,
  billingProject: (billingProject: string) => ['billingProject', billingProject] as const,
  jobListPrefix: (batchId: number | string) => ['jobList', String(batchId)] as const,
  jobList: (batchId: number | string, params: JobListParams) => ['jobList', String(batchId), params] as const,
  groupTree: (batchId: number | string) => ['groupTree', String(batchId)] as const,
  groupChildrenPrefix: (batchId: number | string) => ['groupChildren', String(batchId)] as const,
  groupChildren: (batchId: number | string, jobGroupId: number) => ['groupChildren', String(batchId), jobGroupId] as const,
  jobListBlockPrefix: (batchId: number | string) => ['jobListBlock', String(batchId)] as const,
  jobListBlock: (batchId: number | string, params: JobListParams, blockStart: number | 'range') =>
    ['jobListBlock', String(batchId), params, blockStart] as const,
};

// The caller's most privileged billing role on a quote or billing project.
export type BillingRole = 'global_bm' | 'quote_owner' | 'quote_manager' | 'bp_member';

export interface BillingProject {
  billing_project: string;
  status: string;
  // Usernames of the billing project's members.
  users: string[];
  // Members plus the managers of the billing project's quote, with their roles
  // ("<billing_project>:member", "<quote>:owner", "<quote>:manager").
  user_roles: { user: string; roles: string[] }[];
  limit: number | null;
  quote_id: number;
  quote_name: string;
  can_view_quote: boolean;
  remaining: number | null;
  accrued_cost: number;
  description: string | null;
  // Only present on the single-project endpoint.
  billing_role?: BillingRole | null;
}

// The built-in quote that, alone, may have an unlimited authorized amount and unlimited billing projects.
export const INTERNAL_QUOTE_NAME = 'INTERNAL';

export interface QuoteSummary {
  id: number;
  name: string;
  state: string;
  quote_number: string | null;
  cost_object: string;
  authorized_amount: number | null;
  pi_name: string | null;
  pm_designee: string | null;
  description: string | null;
  // Epoch milliseconds.
  time_created: number;
}

export interface QuoteManager {
  user: string;
  role: string;
}

// A billing project as listed in a quote's detail: fewer fields than GET /billing_projects/{name}.
export type QuoteBillingProject = Pick<BillingProject, 'billing_project' | 'status' | 'limit' | 'accrued_cost' | 'remaining'>;

export interface Quote extends QuoteSummary {
  managers: QuoteManager[];
  billing_projects: QuoteBillingProject[];
  billing_role: BillingRole | null;
}

export interface BillingEvent {
  id: number;
  timestamp: number;
  actor: string;
  action: string;
  target_user: string | null;
  target_project?: string | null;
  detail: string | null;
  comment: string | null;
}

export interface BillingRecord {
  billing_project: string;
  user: string;
  quote_name: string;
  total_spent: number;
}

export type QuoteFields = Partial<Pick<QuoteSummary, 'quote_number' | 'cost_object' | 'pi_name' | 'pm_designee' | 'description'>>
  & { authorized_amount?: number | 'unlimited' };
export type BillingProjectFields = Partial<Pick<BillingProject, 'limit' | 'description'>>;

function sendJson(method: string, url: string, body?: object): Promise<void> {
  if (body === undefined) return hailApiFetchVoid(url, { method });
  return hailApiFetchVoid(url, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
}

// An empty audit comment is omitted rather than recorded.
function commentBody(comment: string): { comment?: string } {
  return comment ? { comment } : {};
}

// A small, hand-written mirror of just the endpoints callers actually use — not the batch
// service's full API surface. Add to this as more pages need more of it.
export function createHailApi(basePath: string) {
  const billingProjectUrl = (name: string) => `${basePath}/api/v1alpha/billing_projects/${encodeURIComponent(name)}`;
  const quoteUrl = (name: string) => `${basePath}/api/v1alpha/quotes/${encodeURIComponent(name)}`;

  return {
    // `q` is always sent, even when empty: an absent `q` makes the server substitute its own
    // `user = <me>` default, whereas an empty one means "no filters".
    getBatches: (params: { q: string; lastBatchId?: number }) => {
      const search = new URLSearchParams({ q: params.q });
      if (params.lastBatchId != null) search.set('last_batch_id', String(params.lastBatchId));
      return hailApiFetch<BatchListPage>(`${basePath}/api/v2alpha/batches?${search.toString()}`);
    },

    getBatch: (batchId: string) =>
      hailApiFetch<Batch>(`${basePath}/api/v1alpha/batches/${batchId}`),

    getJobList: (batchId: number | string, params: JobListParams, signal?: AbortSignal) =>
      hailApiFetch<JobListResponse>(
        `${basePath}/api/v2alpha/batches/${batchId}/job-list?${jobListSearchParams(params).toString()}`,
        { signal },
      ),

    // A group's direct sub-groups, 50 per page.
    getJobGroupChildren: (batchId: number | string, jobGroupId: number, lastJobGroupId?: number, signal?: AbortSignal) => {
      const search = lastJobGroupId != null ? `?last_job_group_id=${lastJobGroupId}` : '';
      return hailApiFetch<JobGroupListPage>(
        `${basePath}/api/v1alpha/batches/${batchId}/job-groups/${jobGroupId}/job-groups${search}`,
        { signal },
      );
    },

    getBilling: (params: { start: string; end?: string }) => {
      const search = new URLSearchParams({ start: params.start });
      if (params.end) search.set('end', params.end);
      return hailApiFetch<BillingRecord[]>(`${basePath}/api/v1alpha/billing?${search.toString()}`);
    },

    getBillingProjects: () => hailApiFetch<BillingProject[]>(`${basePath}/api/v1alpha/billing_projects`),
    getBillingProject: (name: string) => hailApiFetch<BillingProject>(billingProjectUrl(name)),
    getBillingProjectEvents: (name: string) => hailApiFetch<BillingEvent[]>(`${billingProjectUrl(name)}/events`),
    createBillingProject: (name: string, body: BillingProjectFields & { quote_name: string }) => sendJson('POST', `${billingProjectUrl(name)}/create`, body),
    updateBillingProject: (name: string, updates: BillingProjectFields) => sendJson('PATCH', billingProjectUrl(name), updates),
    addBillingProjectUser: (name: string, user: string) => sendJson('POST', `${billingProjectUrl(name)}/users/${encodeURIComponent(user)}/add`),
    removeBillingProjectUser: (name: string, user: string) => sendJson('POST', `${billingProjectUrl(name)}/users/${encodeURIComponent(user)}/remove`),
    closeBillingProject: (name: string, comment: string) => sendJson('POST', `${billingProjectUrl(name)}/close`, commentBody(comment)),
    reopenBillingProject: (name: string, comment: string) => sendJson('POST', `${billingProjectUrl(name)}/reopen`, commentBody(comment)),
    // The server requires acknowledging that the billing project's spend history moves with it.
    changeBillingProjectQuote: (name: string, quoteName: string, comment: string) =>
      sendJson('POST', `${billingProjectUrl(name)}/change_quote`, { quote_name: quoteName, acknowledge_history_move: true, ...commentBody(comment) }),

    getQuotes: () => hailApiFetch<QuoteSummary[]>(`${basePath}/api/v1alpha/quotes`),
    getQuote: (name: string) => hailApiFetch<Quote>(quoteUrl(name)),
    getQuoteEvents: (name: string) => hailApiFetch<BillingEvent[]>(`${quoteUrl(name)}/events`),
    createQuote: (name: string, body: QuoteFields & { cost_object: string; authorized_amount: number }) => sendJson('POST', quoteUrl(name), body),
    updateQuote: (name: string, updates: QuoteFields) => sendJson('PATCH', quoteUrl(name), updates),
    addQuoteManager: (name: string, user: string, role: string) => sendJson('POST', `${quoteUrl(name)}/managers`, { user, role }),
    removeQuoteManager: (name: string, user: string) => sendJson('DELETE', `${quoteUrl(name)}/managers/${encodeURIComponent(user)}`),
    closeQuote: (name: string, comment: string) => sendJson('POST', `${quoteUrl(name)}/close`, commentBody(comment)),
    reopenQuote: (name: string, comment: string) => sendJson('POST', `${quoteUrl(name)}/reopen`, commentBody(comment)),

    cancelBatch: (batchId: string) =>
      hailApiFetchVoid(`${basePath}/api/v1alpha/batches/${batchId}/cancel`, { method: 'PATCH' }),

    deleteBatch: (batchId: string) =>
      hailApiFetchVoid(`${basePath}/api/v1alpha/batches/${batchId}`, { method: 'DELETE' }),
  };
}

export type HailApi = ReturnType<typeof createHailApi>;
