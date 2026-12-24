import type { JobState } from '../../shared/batchApi';

// Hex rather than Tailwind classes, for SVG fills and node backgrounds.
export const JOB_STATE_COLORS = new Map<JobState, string>([
  ['Success', '#22c55e'],
  ['Running', '#0ea5e9'],
  ['Creating', '#7dd3fc'],
  ['Ready', '#d4d4d8'],
  ['Pending', '#e4e4e7'],
  ['Failed', '#ef4444'],
  ['Error', '#f97316'],
  ['Cancelled', '#a1a1aa'],
]);

// Most to least in need of attention, for summarizing several jobs as one state.
export const JOB_STATE_PRIORITY: readonly JobState[] = [
  'Failed', 'Error', 'Running', 'Creating', 'Ready', 'Pending', 'Cancelled', 'Success',
];

export function worstState(states: Iterable<JobState>): JobState {
  const present = new Set(states);
  return JOB_STATE_PRIORITY.find((s) => present.has(s)) ?? 'Pending';
}
