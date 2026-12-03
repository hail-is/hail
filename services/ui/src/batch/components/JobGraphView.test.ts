import { describe, it, expect } from 'vitest';
import type { JobGroup, JobListEntry, JobState } from '../../shared/batchApi';
import { transitiveReduction } from './DagGraph';
import { ALL_JOBS, buildGroupIndex, buildJobGraph } from './JobGraphView';

function job(id: number, groupId: number, parents: number[], state: JobState = 'Success', truncated = false): JobListEntry {
  return {
    job_id: id, job_group_id: groupId, name: `j${id}`, state, start_time: null, end_time: null, latest_attempt_duration: null,
    exit_code: null, cost: null, attempts: null, parent_ids: parents, parent_ids_truncated: truncated,
  };
}

function group(id: number, name?: string): JobGroup {
  return {
    job_group_id: id, state: 'running', complete: false, n_jobs: 0, n_completed: 0, n_succeeded: 0, n_failed: 0,
    n_cancelled: 0, cost: 0, attributes: name ? { name } : undefined,
  };
}

// Root holds job 1; group 1 ("align") holds job 2 and sub-group 2, which holds job 3. Job 4 is back
// in the root, after everything.
const tree = [{ group: group(1, 'align'), parentId: 0 }, { group: group(2), parentId: 1 }];
const jobs = [job(1, 0, []), job(2, 1, [1], 'Failed'), job(3, 2, [2]), job(4, 0, [2, 3])];
const index = buildGroupIndex(tree, 'my batch');

describe('buildGroupIndex', () => {
  it('records names and root-first paths', () => {
    expect(index.paths.get(2)).toEqual([0, 1, 2]);
    expect(index.names.get(0)).toBe('my batch');
    expect(index.names.get(2)).toBe('Job group 2');
    expect(index.children.get(0)).toEqual([1]);
  });
});

describe('buildJobGraph', () => {
  it("collapses each sub-group of the selected group into one node with its jobs' worst state", () => {
    const { nodes, edges } = buildJobGraph(jobs, index, 0);
    expect(nodes.map((n) => n.id).sort()).toEqual(['group-1', 'job-1', 'job-4']);
    const align = nodes.find((n) => n.id === 'group-1');
    expect(align?.label).toBe('align (2 jobs)');
    expect(align?.weight).toBe(2);
    expect(align?.color).toBe('#ef4444');
    // Two edges from the group to job 4 become one.
    expect(edges).toEqual([{ source: 'job-1', target: 'group-1' }, { source: 'group-1', target: 'job-4' }]);
  });

  it("shows only the selected group's contents, dropping edges from outside it", () => {
    const { nodes, edges } = buildJobGraph(jobs, index, 1);
    expect(nodes.map((n) => n.id).sort()).toEqual(['group-2', 'job-2']);
    expect(edges).toEqual([{ source: 'job-2', target: 'group-2' }]);
  });

  it('shows every job without grouping', () => {
    expect(buildJobGraph(jobs, index, ALL_JOBS).nodes).toHaveLength(4);
  });

  it('marks a job whose parents were truncated and leaves out its edges', () => {
    const { nodes, edges } = buildJobGraph([job(1, 0, []), job(2, 0, [1], 'Running', true)], index, 0);
    expect(nodes.find((n) => n.id === 'job-2')?.label).toBe('j2 (10,000+ parents, not drawn)');
    expect(edges).toEqual([]);
  });
});

describe('transitiveReduction', () => {
  it('drops an edge implied by a longer path', () => {
    const edges = [{ source: 'a', target: 'b' }, { source: 'b', target: 'c' }, { source: 'a', target: 'c' }];
    expect(transitiveReduction(['a', 'b', 'c'], edges)).toEqual(edges.slice(0, 2));
  });

  it('keeps every edge of a graph with a cycle, instead of recursing forever', () => {
    const edges = [
      { source: 'x', target: 'y' }, { source: 'y', target: 'x' }, { source: 'x', target: 'z' }, { source: 'y', target: 'z' },
    ];
    expect(transitiveReduction(['x', 'y', 'z'], edges)).toEqual(edges);
  });
});
