import { useCallback, useMemo } from 'react';
import { Background, Controls, MiniMap, Position, ReactFlow, ReactFlowProvider } from '@xyflow/react';
import type { Edge, Node, NodeMouseHandler } from '@xyflow/react';
import { dagre } from 'd3-dag';
import '@xyflow/react/dist/style.css';

// A generic node/edge DAG viewer: xyflow for pan, zoom and clicks, d3-dag for the layout. Callers
// map their own data (jobs, groups, build steps) to these shapes.

export interface DagNode {
  id: string;
  label: string;
  // Node background, e.g. a state color.
  color?: string;
  // Relative size, e.g. a collapsed group's job count; height grows with it, up to MAX_SCALE.
  weight?: number;
}

export interface DagEdge {
  source: string;
  target: string;
}

const NODE_WIDTH = 172;
const NODE_HEIGHT = 36;
const MAX_SCALE = 6;

function nodeSize(weight: number | undefined): { width: number; height: number } {
  return { width: NODE_WIDTH, height: NODE_HEIGHT * Math.min(Math.max(weight ?? 1, 1), MAX_SCALE) };
}

// Drops each edge u→v that's implied by a longer path from u to v (A→B→C makes A→C redundant).
// Job graphs often have such shortcuts, e.g. a cleanup job depending on a setup job and on
// everything after it, and they add clutter and crossings without adding information.
//
// Collapsing job groups into single nodes can make cycles (X→Y and Y→X when jobs alternate
// between the groups). Edges in a cycle can each make the other look redundant, so a graph with
// one keeps all its edges.
export function transitiveReduction(nodeIds: string[], edges: DagEdge[]): DagEdge[] {
  const children = new Map<string, string[]>(nodeIds.map((id) => [id, []]));
  for (const e of edges) children.get(e.source)?.push(e.target);

  const reach = new Map<string, Set<string>>();
  const visiting = new Set<string>();
  let cyclic = false;
  const reachableFrom = (id: string): Set<string> => {
    const cached = reach.get(id);
    if (cached) return cached;
    const result = new Set<string>();
    if (visiting.has(id)) {
      cyclic = true;
      return result;
    }
    visiting.add(id);
    for (const child of children.get(id) ?? []) {
      result.add(child);
      for (const r of reachableFrom(child)) result.add(r);
    }
    visiting.delete(id);
    reach.set(id, result);
    return result;
  };

  for (const id of nodeIds) reachableFrom(id);
  if (cyclic) return edges;
  return edges.filter((e) => !(children.get(e.source) ?? []).some((c) => c !== e.target && reachableFrom(c).has(e.target)));
}

function layout(nodes: DagNode[], edges: DagEdge[]): { flowNodes: Node[]; flowEdges: Edge[] } {
  const grf = new dagre.graphlib.Graph();
  // The default quality is roughly quadratic in node count; "fast" stays near linear.
  grf.setGraph({ rankdir: 'LR', quality: 'fast' });
  grf.setDefaultEdgeLabel(() => ({}));
  for (const node of nodes) grf.setNode(node.id, nodeSize(node.weight));
  // Edges to nodes not in the graph are skipped; the layout throws on them.
  const ids = new Set(nodes.map((n) => n.id));
  const kept = transitiveReduction([...ids], edges.filter((e) => ids.has(e.source) && ids.has(e.target)));
  for (const edge of kept) grf.setEdge(edge.source, edge.target);
  if (nodes.length > 0) dagre.layout(grf);

  const flowNodes: Node[] = nodes.map((node) => {
    const pos = grf.node(node.id);
    const { width, height } = nodeSize(node.weight);
    return {
      id: node.id,
      position: { x: pos.x - width / 2, y: pos.y - height / 2 },
      data: { label: node.label },
      style: { width, height, ...(node.color ? { background: node.color } : {}) },
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
    };
  });
  const flowEdges: Edge[] = kept.map((e) => ({ id: `${e.source}->${e.target}`, source: e.source, target: e.target }));
  return { flowNodes, flowEdges };
}

// Fills its container, which needs a height.
export function DagGraph({ nodes, edges, onNodeClick }: {
  nodes: DagNode[];
  edges: DagEdge[];
  onNodeClick?: (_id: string) => void;
}): JSX.Element {
  const { flowNodes, flowEdges } = useMemo(() => layout(nodes, edges), [nodes, edges]);
  const handleNodeClick = useCallback<NodeMouseHandler>((_event, node) => { onNodeClick?.(node.id); }, [onNodeClick]);

  return (
    <ReactFlowProvider>
      <ReactFlow
        nodes={flowNodes}
        edges={flowEdges}
        onNodeClick={onNodeClick ? handleNodeClick : undefined}
        minZoom={0.05}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        fitView
        proOptions={{ hideAttribution: true }}
      >
        <Background />
        <Controls showInteractive={false} />
        <MiniMap pannable zoomable />
      </ReactFlow>
    </ReactFlowProvider>
  );
}
