import { useEffect, useMemo, useRef, useState } from 'react';
import { ROOT_JOB_GROUP_ID } from '../../shared/batchApi';
import type { JobListEntry, JobState } from '../../shared/batchApi';
import type { GroupTreeEntry } from '../hooks/useJobGroups';
import { DagGraph } from './DagGraph';
import type { DagEdge, DagNode } from './DagGraph';
import { JOB_STATE_COLORS, worstState } from './jobStateColors';

const GROUP_PREFIX = 'group-';
const JOB_PREFIX = 'job-';
// The "every job, no grouping" view; real group ids are never negative.
export const ALL_JOBS = -1;

export interface GroupIndex {
  names: Map<number, string>;
  children: Map<number, number[]>;
  // Root first, e.g. group 5 under 2 under the root: [0, 2, 5].
  paths: Map<number, number[]>;
}

export function buildGroupIndex(tree: GroupTreeEntry[], rootName: string): GroupIndex {
  const names = new Map<number, string>([[ROOT_JOB_GROUP_ID, rootName]]);
  const children = new Map<number, number[]>();
  const paths = new Map<number, number[]>([[ROOT_JOB_GROUP_ID, [ROOT_JOB_GROUP_ID]]]);
  // Breadth first, so a parent's path is always known before its children's.
  for (const { group, parentId } of tree) {
    const id = group.job_group_id;
    names.set(id, group.attributes?.name ?? `Job group ${id}`);
    children.set(parentId, [...(children.get(parentId) ?? []), id]);
    paths.set(id, [...(paths.get(parentId) ?? [ROOT_JOB_GROUP_ID]), id]);
  }
  return { names, children, paths };
}

// What a job is drawn as when viewing `selected`: itself if it's directly in that group, the
// sub-group of `selected` it's under otherwise, or nothing if it's outside `selected`.
function nodeFor(job: JobListEntry, selected: number, index: GroupIndex): string | undefined {
  if (selected === ALL_JOBS) return `${JOB_PREFIX}${job.job_id}`;
  // A group the tree walk didn't reach is drawn as part of the root.
  const path = index.paths.get(job.job_group_id) ?? [ROOT_JOB_GROUP_ID];
  const at = path.indexOf(selected);
  if (at === -1) return undefined;
  return at === path.length - 1 ? `${JOB_PREFIX}${job.job_id}` : `${GROUP_PREFIX}${path[at + 1]}`;
}

// The graph of `selected`'s direct contents: its own jobs, and each sub-group collapsed to one
// node colored by its most urgent job state. Edges follow job dependencies between them. A job
// whose parent list was truncated is marked and drawn without its edges.
export function buildJobGraph(jobs: JobListEntry[], index: GroupIndex, selected: number): { nodes: DagNode[]; edges: DagEdge[] } {
  const members = new Map<string, JobListEntry[]>();
  const nodeOf = new Map<number, string>();
  for (const job of jobs) {
    const id = nodeFor(job, selected, index);
    if (id === undefined) continue;
    nodeOf.set(job.job_id, id);
    members.set(id, [...(members.get(id) ?? []), job]);
  }

  const nodes: DagNode[] = [...members].map(([id, groupJobs]) => {
    if (id.startsWith(JOB_PREFIX)) {
      const job = groupJobs[0];
      const name = job.name ?? `Job ${job.job_id}`;
      return {
        id,
        label: job.parent_ids_truncated ? `${name} (10,000+ parents, not drawn)` : name,
        color: JOB_STATE_COLORS.get(job.state),
      };
    }
    const groupId = Number(id.slice(GROUP_PREFIX.length));
    return {
      id,
      label: `${index.names.get(groupId) ?? `Job group ${groupId}`} (${groupJobs.length} jobs)`,
      color: JOB_STATE_COLORS.get(worstState(groupJobs.map((j): JobState => j.state))),
      weight: groupJobs.length,
    };
  });

  const seen = new Set<string>();
  const edges: DagEdge[] = [];
  for (const job of jobs) {
    const target = nodeOf.get(job.job_id);
    if (target === undefined || job.parent_ids_truncated) continue;
    for (const parentId of job.parent_ids ?? []) {
      const source = nodeOf.get(parentId);
      const key = `${source}->${target}`;
      if (source === undefined || source === target || seen.has(key)) continue;
      seen.add(key);
      edges.push({ source, target });
    }
  }
  return { nodes, edges };
}

function groupOptions(index: GroupIndex): { id: number; label: string }[] {
  const options = [{ id: ROOT_JOB_GROUP_ID, label: index.names.get(ROOT_JOB_GROUP_ID) ?? 'Batch' }];
  const walk = (parent: number, depth: number) => {
    for (const id of index.children.get(parent) ?? []) {
      options.push({ id, label: `${'  '.repeat(depth)}${index.names.get(id) ?? id} (${id})` });
      walk(id, depth + 1);
    }
  };
  walk(ROOT_JOB_GROUP_ID, 1);
  options.push({ id: ALL_JOBS, label: 'All jobs, ungrouped' });
  return options;
}

// Jobs and their dependencies, one job group at a time: a group's own jobs plus a node per
// sub-group. Click a sub-group to open it, or a job to open its page. `jobs` need `parent_ids`.
export function JobGraphView({ jobs, groupTree, rootName, basePath, batchId }: {
  jobs: JobListEntry[];
  groupTree: GroupTreeEntry[];
  rootName: string;
  basePath: string;
  batchId: number | string;
}): JSX.Element {
  const [selected, setSelected] = useState(ROOT_JOB_GROUP_ID);
  const [expanded, setExpanded] = useState(false);
  // A modal <dialog> keeps focus inside it and closes on Escape.
  const dialogRef = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (expanded) dialogRef.current?.showModal();
  }, [expanded]);
  const index = useMemo(() => buildGroupIndex(groupTree, rootName), [groupTree, rootName]);
  const options = useMemo(() => groupOptions(index), [index]);
  const { nodes, edges } = useMemo(() => buildJobGraph(jobs, index, selected), [jobs, index, selected]);

  const onNodeClick = (id: string) => {
    if (id.startsWith(GROUP_PREFIX)) {
      setSelected(Number(id.slice(GROUP_PREFIX.length)));
    } else {
      window.open(`${basePath}/batches/${batchId}/jobs/${id.slice(JOB_PREFIX.length)}`, '_blank');
    }
  };

  const controls = (
    <select
      aria-label="Job group"
      className="text-xs border border-zinc-300 rounded px-1 py-0.5"
      value={selected}
      onChange={(e) => { setSelected(Number(e.target.value)); }}
    >
      {options.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
    </select>
  );
  const graph = nodes.length === 0
    ? <p className="p-4 text-sm text-zinc-400 italic">No jobs in this group.</p>
    : <DagGraph key={selected} nodes={nodes} edges={edges} onNodeClick={onNodeClick} />;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex justify-between items-center">
        {controls}
        <button type="button" className="text-xs text-sky-600 hover:underline" onClick={() => { setExpanded(true); }}>
          Expand
        </button>
      </div>
      <div className="h-[600px] border border-zinc-200 rounded">{!expanded && graph}</div>

      {expanded && (
        <dialog
          ref={dialogRef}
          aria-label="Job graph"
          onClose={() => { setExpanded(false); }}
          className="p-0 rounded shadow-lg w-[95vw] h-[95vh] max-w-[95vw] max-h-[95vh] backdrop:bg-black/40"
        >
          <div className="w-full h-full p-4 flex flex-col gap-2">
            <div className="flex justify-between items-center">
              {controls}
              <button type="button" className="text-xs text-sky-600 hover:underline" onClick={() => { dialogRef.current?.close(); }}>
                Close
              </button>
            </div>
            <div className="flex-1 border border-zinc-200 rounded">{graph}</div>
          </div>
        </dialog>
      )}
    </div>
  );
}
