# Find Shortest Path (T21)

**Status:** `SopOp::FindShortestPath { start_point, end_point, cost: EdgeLength | PointAttr{..} }`,
implemented in `crates/foreplay-polyamour/src/sop_topology_ops.rs` (2026-12-22, branch
`polymour/contract`).
**Houdini reference (inspiration only):**
[Find Shortest Path SOP](https://www.sidefx.com/docs/houdini/nodes/sop/findshortestpath.html).

## What the reference does (own words)
It finds the cheapest routes along surface edges between start and end points and outputs
each route as a curve. It supports several pairing modes (any start to any end, per start,
all pairs, and others). Cost is edge length plus optional point or primitive costs, turn
costs, a maximum cost, directed edges and avoided edges. Optional attributes record the
accumulated cost, the previous point and the start and end of each path. When no route
exists, it creates no curve for that pair.

## What we do differently / better for real time
- **Typed failure.** `find_shortest_path` returns `Err(PathError::Unreachable | InvalidEndpoint
  | MissingCostAttr)`. The operator output carries `path_status` (0 for ok, a code otherwise)
  and `path_cost = -1`, so a graph never fails silently.
- **Deterministic ties.** The heap is ordered by (cost, point index). When two predecessors
  have the same cost, the smaller index wins. Equal-length grid routes therefore resolve the
  same way whatever the adjacency order, and the test reverses the primitive order to prove it.
- **Obstacles are data.** A negative or non-finite cost-attribute value blocks every edge
  touching that point. Painting a mask is all it takes to steer agents, rivers or cables.
- **Source references on every output point** (`source_point`) and an accumulated `path_cost`
  per point, so later ops can sample input attributes along the path.

## Acceptance tests
- `shortest_path_grid_obstacle_cost_and_order_independence`: on a 5x5 grid, the straight path
  has the analytic length 4 and corner to corner gives 8. The same path comes back with the
  adjacency order reversed. A partial wall forces the analytic detour of 12 and the path never
  touches it. A full wall gives a typed `Unreachable`, and the op writes status 1 with no
  prims. An invalid endpoint gives a typed error. A second cost metric (expensive bottom row)
  produces a different path.
- `find_shortest_path_operator_outputs_polyline_with_source_refs`: the output is one 9-point
  polyline, the start and end match the requested points, `source_point` positions match the
  input, the total cost is 8, and a JSON round trip of the DAG cooks to the same result.

## Not done yet
There are no multi-start or multi-end modes, no prim costs, no turn costs and no
directed-edge input yet. Endpoints are point indices only; snapping from a second input is a
follow-up.
