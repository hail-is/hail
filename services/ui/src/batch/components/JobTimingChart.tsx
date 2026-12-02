import { useState } from 'react';
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { TooltipContentProps } from 'recharts';
import type { NameType, ValueType } from 'recharts/types/component/DefaultTooltipContent';
import { TERMINAL_JOB_STATES } from '../../shared/batchApi';
import type { JobListEntry, JobState } from '../../shared/batchApi';
import { CLOCK_TIME, RELATIVE_TIME, TimeAxisToggle } from '../../shared/timeAxis';
import type { TimeAxisMode } from '../../shared/timeAxis';
import { formatDuration, formatTimestamp } from '../../shared/timeUtils';
import { ToggleSwitch } from '../../shared/ToggleSwitch';

// An attempt's own outcome isn't recorded, only the job's. The last attempt takes the job's state;
// any earlier one needed retrying, whatever the reason, which the tooltip gives.
type AttemptOutcome = JobState | 'Retried';

// Hex rather than Tailwind classes, since SVG fills need colors.
export const OUTCOME_COLORS = new Map<AttemptOutcome, string>([
  ['Success', '#22c55e'],
  ['Running', '#0ea5e9'],
  ['Creating', '#7dd3fc'],
  ['Ready', '#d4d4d8'],
  ['Pending', '#e4e4e7'],
  ['Failed', '#ef4444'],
  ['Error', '#f97316'],
  ['Cancelled', '#a1a1aa'],
  ['Retried', '#71717a'],
]);

interface Segment {
  outcome: AttemptOutcome;
  reason: string | null;
  costPerHour: number | null;
  startMs: number;
  endMs: number;
  // Still running: endMs is now.
  ongoing: boolean;
}

export interface TimingRow {
  jobId: number;
  label: string;
  segments: Segment[];
}

// One row per job that has started, in order of first start (see orderRows). With `byAttempt`, a segment
// per attempt (so the gaps between retries show); otherwise one from the first start to the last
// end. An attempt with no end time runs to `nowMs` only while it's the running one: an earlier
// attempt ends when the next starts, and a finished job's last attempt (e.g. cancelled before it
// recorded an end) ends with the job, or where it started if the job has no end time either.
export function buildTimingRows(jobs: JobListEntry[], byAttempt: boolean, nowMs: number): TimingRow[] {
  const rows: TimingRow[] = [];
  for (const job of jobs) {
    const attempts = (job.attempts ?? [])
      .filter((a): a is typeof a & { start_time: number } => a.start_time != null)
      .sort((a, b) => a.start_time - b.start_time);
    if (attempts.length === 0) continue;
    const finished = TERMINAL_JOB_STATES.includes(job.state);
    const segments: Segment[] = attempts.map((a, i) => {
      const last = i === attempts.length - 1;
      const fallbackEnd = !last ? attempts[i + 1].start_time : finished ? (job.end_time ?? a.start_time) : nowMs;
      return {
        outcome: last ? job.state : 'Retried',
        reason: last ? null : a.reason,
        costPerHour: a.cost_per_hour,
        startMs: a.start_time,
        endMs: Math.max(a.end_time ?? fallbackEnd, a.start_time),
        ongoing: a.end_time == null && last && !finished,
      };
    });
    const label = job.name ?? `Job ${job.job_id}`;
    if (byAttempt) {
      rows.push({ jobId: job.job_id, label, segments });
    } else {
      const lastSegment = segments[segments.length - 1];
      rows.push({
        jobId: job.job_id,
        label,
        segments: [{
          outcome: job.state,
          reason: null,
          costPerHour: lastSegment.costPerHour,
          startMs: segments[0].startMs,
          endMs: Math.max(...segments.map((s) => s.endMs)),
          ongoing: lastSegment.ongoing,
        }],
      });
    }
  }
  return orderRows(rows);
}

// Jobs scheduled together start a few milliseconds apart, which isn't a meaningful order.
const SAME_START_WINDOW_MS = 1000;

const byName = (a: TimingRow, b: TimingRow) =>
  a.label.localeCompare(b.label, undefined, { numeric: true }) || a.jobId - b.jobId;

// By start time, but rows starting within SAME_START_WINDOW_MS of the first in their wave are
// ordered by name (numbers in names compare as numbers: "job 2" before "job 10").
function orderRows(rows: TimingRow[]): TimingRow[] {
  const byStart = [...rows].sort((a, b) => a.segments[0].startMs - b.segments[0].startMs);
  const waves: TimingRow[][] = [];
  let waveStart = -Infinity;
  for (const row of byStart) {
    const start = row.segments[0].startMs;
    if (start - waveStart > SAME_START_WINDOW_MS) {
      waves.push([]);
      waveStart = start;
    }
    waves[waves.length - 1].push(row);
  }
  return waves.flatMap((wave) => wave.sort(byName));
}

// A stacked bar per row: before each segment, a transparent spacer for the gap since the
// previous one ended. Values are seconds since `originMs`.
function toChartData(rows: TimingRow[], segmentCount: number, originMs: number): Record<string, unknown>[] {
  return rows.map((row) => {
    const rec: Record<string, unknown> = { key: String(row.jobId), row };
    let prevEnd = originMs;
    for (let i = 0; i < segmentCount; i++) {
      const seg = row.segments.at(i);
      rec[`gap${i}`] = seg ? Math.max(0, seg.startMs - prevEnd) / 1000 : 0;
      rec[`dur${i}`] = seg ? (seg.endMs - seg.startMs) / 1000 : 0;
      if (seg) prevEnd = seg.endMs;
    }
    return rec;
  });
}

function TimingTooltip({ active, payload }: TooltipContentProps<ValueType, NameType>): JSX.Element | null {
  const row = (payload?.[0]?.payload as { row?: TimingRow } | undefined)?.row;
  if (!active || !row) return null;
  return (
    <div className="bg-white border rounded shadow px-2 py-1 text-xs">
      <div className="font-semibold">{row.label} <span className="font-normal text-zinc-400">(job {row.jobId})</span></div>
      {row.segments.map((seg, i) => (
        <div key={seg.startMs} className="mt-0.5">
          <div>
            {row.segments.length > 1 ? `Attempt ${i + 1}: ` : ''}
            {formatDuration(seg.endMs - seg.startMs)}, {seg.outcome === 'Retried' ? (seg.reason ?? 'retried') : seg.outcome}
            {seg.costPerHour != null && <span className="text-zinc-400"> · ${seg.costPerHour.toFixed(4)}/hr</span>}
          </div>
          <div className="text-zinc-500">
            {formatTimestamp(seg.startMs)} → {seg.ongoing ? 'now' : formatTimestamp(seg.endMs)}
          </div>
        </div>
      ))}
    </div>
  );
}

const ROW_HEIGHT_PX = 16;
const MAX_CHART_HEIGHT_PX = 600;
// Leaves room for the x axis when there are only a row or two.
const MIN_CHART_HEIGHT_PX = 80;

function Chart({ rows, axis, onSelectJob, maxHeight }: {
  rows: TimingRow[];
  axis: TimeAxisMode;
  onSelectJob: (_jobId: number) => void;
  maxHeight: number | null;
}): JSX.Element {
  const originMs = Math.min(...rows.map((r) => r.segments[0].startMs));
  const segmentCount = Math.max(1, ...rows.map((r) => r.segments.length));
  const data = toChartData(rows, segmentCount, originMs);
  const labels = new Map(rows.map((r) => [String(r.jobId), r.label]));
  // A rough width from the longest name, capped so one long name can't take the whole chart.
  const maxLabelLen = rows.reduce((max, r) => Math.max(max, r.label.length), 0);
  const yAxisWidth = Math.min(Math.max(maxLabelLen * 6 + 16, 120), 320);
  const height = Math.max(rows.length * ROW_HEIGHT_PX + 30, MIN_CHART_HEIGHT_PX);
  // The chart's x is seconds since the first start; clock mode labels those as times of day.
  const formatTick = (x: number) => (axis === RELATIVE_TIME ? axis.formatTick(x, 1) : CLOCK_TIME.formatTick(originMs + x * 1000, 1));

  return (
    <div className="overflow-y-auto overflow-x-hidden" style={maxHeight != null ? { maxHeight } : undefined}>
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16 }}>
          <XAxis type="number" tickFormatter={formatTick} tick={{ fontSize: 10 }} />
          {/* Keyed by job id, since names repeat; interval={0} shows every label. */}
          <YAxis
            type="category"
            dataKey="key"
            width={yAxisWidth}
            tickFormatter={(k: string) => labels.get(k) ?? k}
            tick={{ fontSize: 10, fontFamily: 'monospace' }}
            interval={0}
          />
          <Tooltip content={TimingTooltip} />
          {Array.from({ length: segmentCount }, (_, i) => [
            <Bar key={`gap${i}`} dataKey={`gap${i}`} stackId="timing" fill="transparent" isAnimationActive={false} />,
            <Bar
              key={`dur${i}`}
              dataKey={`dur${i}`}
              stackId="timing"
              isAnimationActive={false}
              cursor="pointer"
              onClick={(bar: { payload?: { row?: TimingRow } }) => { if (bar.payload?.row) onSelectJob(bar.payload.row.jobId); }}
            >
              {rows.map((row) => (
                <Cell key={row.jobId} fill={OUTCOME_COLORS.get(row.segments.at(i)?.outcome ?? 'Pending')} />
              ))}
            </Bar>,
          ]).flat()}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function Legend(): JSX.Element {
  return (
    <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-zinc-500">
      {[...OUTCOME_COLORS].map(([outcome, color]) => (
        <span key={outcome} className="flex items-center gap-1">
          <span className="inline-block w-2.5 h-2.5 rounded-sm" style={{ background: color }} />
          {outcome}
        </span>
      ))}
    </div>
  );
}

// When each job ran, one bar per job. `jobs` need `attempts` (and `attempts.cost_per_hour` for
// rates in the tooltip). Clicking a bar opens the job.
export function JobTimingChart({ jobs, basePath, batchId }: {
  jobs: JobListEntry[];
  basePath: string;
  batchId: number | string;
}): JSX.Element {
  const [byAttempt, setByAttempt] = useState(true);
  const [axis, setAxis] = useState<TimeAxisMode>(CLOCK_TIME);
  const [expanded, setExpanded] = useState(false);
  const rows = buildTimingRows(jobs, byAttempt, Date.now());
  const openJob = (jobId: number) => { window.open(`${basePath}/batches/${batchId}/jobs/${jobId}`, '_blank'); };

  if (rows.length === 0) {
    return <p className="text-sm text-zinc-400 italic">No jobs have started yet.</p>;
  }

  const controls = (
    <div className="flex flex-wrap items-center gap-4">
      <ToggleSwitch checked={byAttempt} onChange={setByAttempt} label="Show each attempt" />
      <TimeAxisToggle mode={axis} onChange={setAxis} />
    </div>
  );

  return (
    <div className="flex flex-col gap-2">
      <div className="flex justify-between items-center">
        {controls}
        <button type="button" className="text-xs text-sky-600 hover:underline" onClick={() => { setExpanded(true); }}>
          Expand
        </button>
      </div>
      <Chart rows={rows} axis={axis} onSelectJob={openJob} maxHeight={MAX_CHART_HEIGHT_PX} />
      <Legend />

      {expanded && (
        <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4">
          <div className="bg-white rounded shadow-lg w-full h-full max-w-[95vw] p-4 flex flex-col gap-2">
            <div className="flex justify-between items-center">
              {controls}
              <button type="button" className="text-xs text-sky-600 hover:underline" onClick={() => { setExpanded(false); }}>
                Close
              </button>
            </div>
            <div className="flex-1 overflow-y-auto overflow-x-hidden">
              <Chart rows={rows} axis={axis} onSelectJob={openJob} maxHeight={null} />
            </div>
            <Legend />
          </div>
        </div>
      )}
    </div>
  );
}
