# Operator contract / manifest + TopoDelta (enabler)

**Status:** implemented in `crates/foreplay-polyamour/src/sop_manifest.rs` and `src/topo_delta.rs` (2026-12-22, branch `polymour/contract`).
**Houdini reference (inspiration only):** there is no single public page for this. Houdini's
operators expose inputs, parameters and attribute behaviour piecemeal in each node's manual
page (for example [Connectivity](https://www.sidefx.com/docs/houdini/nodes/sop/connectivity.html)).
Nothing here is copied from SideFX docs, code or assets.

## What the reference does
Each Houdini SOP documents its inputs, what it reads and writes and how it treats attributes in
prose on its own manual page. The cook engine knows dependencies, but a tool or an agent cannot
ask one typed question, "what does this node do to my geometry?", and get a machine-readable
answer.

## What we do differently
- **A typed contract on every operator.** `SopOp::manifest()` returns ports (required, multi),
  attribute reads and writes per domain (named, or a wildcard), topology effect
  (`None/Adds/Removes/Rewires/Generates`), halo (`None/OneRing/Radius/Component/Global`),
  cache-key inputs, attribute interpolation policy, CPU/GPU parity and a cost class.
- **The cache-key list is derived, not written by hand.** The DAG hashes the serialised operator,
  so `cache_key_params` comes from the serialised field names and cannot fall out of date.
- **Wrangle reads and writes come from the compiled IR** (`LoadAttr` and stores), not a
  wildcard. The writer index can therefore say that `@height` came from *that* wrangle.
- **`writes` means values the operator authored.** Merge and copy pass values through, so they
  do not claim the attribute, and provenance points at the node that made the value.
- **Compile-time coverage.** A new `SopOp` variant fails to compile until it has a manifest
  arm, and the coverage test fails until it is added to `SOP_OP_KINDS`.
- **`TopoDelta`** (created with parent / removed / remapped, per point/vertex/prim/edge, sorted,
  serialisable). It is built from an `old -> new` table with `TopoDelta::from_index_map`.
  Topology ops (bevel, extrude, fracture, remesh) adopt it so that selections, chart ids and
  constraint endpoints survive a recook. It is also what piece-local recooks will use.

## Acceptance tests
- `sop_manifest::tests::manifest_covers_every_sop_op_and_matches_cook_contract`: one sample per
  variant must match `SOP_OP_KINDS` in order. Cache-key params must equal the serialised
  fields, and the manifest must survive a JSON round trip. **Every op that declares a required
  input must actually fail with `MissingInput` when unwired.** Wrangle read and write sets must
  come from the IR.
- `topo_delta::tests::index_map_round_trip_and_lookup`: removed, remapped and created elements
  are derived from an index map; `map_old` lookups and a JSON round trip are checked.

## Not done yet
No existing operator emits a non-identity `TopoDelta` yet (`emits_topo_delta` is false for all
of them). The bevel and extrude ops should be the first to adopt it. The per-op `writes` lists
for RockForge and the VDB ops are hand-audited from the eval code; a debug-build check that
compares declared writes with the actual output columns would close that gap.
