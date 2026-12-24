# Study card: RBD constraint network (T03)

**Houdini reference (inspiration only):** [RBD Constraint Properties SOP](https://www.sidefx.com/docs/houdini/nodes/sop/rbdconstraintproperties.html), [RBD Solver](https://www.sidefx.com/docs/houdini/nodes/dop/rbdsolver.html). Public manual pages only; no SideFX text, code, assets or Apprentice output used.

## What the Houdini tool does (our summary)
Constraint geometry links simulated pieces. Each link carries a behaviour: glue bonds that hold pieces as one cluster until enough impact accumulates, spring-like soft links with stiffness/damping (and optional plastic rest-length drift), and hard joints. Glue strength can be randomised and set to never break; accumulated impact decays over time; impact can spread to neighbouring bonds a limited number of hops. Links can disable collision between their two pieces.

## What we do differently for real time
- **Authored contract, not a solver setting.** `ConstraintGraph` (`crates/foreplay-polyamour/src/constraint_graph.rs`) is a serialisable document: glue / hinge / slide / pin / spring, break impulse in N·s, propagation fraction, friction, per-piece collision layers and filtered layer pairs, named groups and ordered overrides (`ConstraintOverride`).
- **Stable ids.** `PieceId` comes from the fracture asset (hash of asset id + quantised site); `ConstraintId` = hash(kind, sorted piece pair). Recooks and reordered inputs keep every id, so gameplay scripts, save games and network replication can address a bond.
- **Built from adjacency.** `ConstraintGraph::from_adjacency` takes shared-face contacts from the fracture asset; glue strength scales with shared area.
- **Deterministic events.** `RigidWorld` is a CPU reference solver (fixed tick, sequential impulses, id-ordered iteration). Break detection runs after the solve in id order; propagation is applied afterwards so results do not depend on iteration order. Events are `ConstraintEvent { tick, constraint, Broken | Weakened }`.
- **Breakage simulated live in play**, not baked: the same graph is the input to runtime adapters (planned: rapier backend joints, `chaos_fracture::StrainDestructionGraph` bonds) without unifying solvers.

## Acceptance tests (in-tree)
- `three_body_glue_hinge_break_is_deterministic_across_reruns` — pin + glue + hinge chain, spun and dropped, 3 reruns give identical event logs and body states; break tick > 0.
- `checkpoint_replay_reproduces_events` — clone at tick 5, continue both, identical events.
- `unbreakable_network_never_breaks_and_pin_holds`, `filtered_layer_pair_does_not_collide`, `glue_break_propagates_weakening_to_neighbours`, `adjacency_builds_stable_glue_ids_and_overrides_by_group`.

## Open gates
Conservation ledger under contact; GPU vs CPU-reference tolerance; rapier/chaos_fracture adapters; editor UI for groups/overrides.
