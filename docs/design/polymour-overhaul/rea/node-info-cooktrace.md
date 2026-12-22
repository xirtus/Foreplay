# Node Info + CookTrace + attribute-writer index (T13)

**Status:** implemented in `crates/foreplay-polyamour/src/sop_trace.rs` with small hooks in
`sop_dag.rs` (2026-12-22, branch `polymour/contract`).
**Houdini references (inspiration only, public manual pages):**
[Node info](https://www.sidefx.com/docs/houdini/network/info.html),
[Performance monitor](https://www.sidefx.com/docs/houdini/ref/panes/perfmon.html).

## What the reference does (own words)
The node info window summarises a geometry node. It shows point, primitive and vertex counts,
groups and attributes, can highlight attributes that changed relative to the input, and updates
as the node recooks. The performance monitor is a separate recorder: you start and stop a
capture, and it reports per-node cook statistics (cumulative versus self time, counts, min,
max and average, memory). Results can be shown as a tree or an event log, saved, and compared.

## What we do differently / better for real time
- **One trace, always available, near-zero cost when off.** `CookReport.trace: Option<CookTrace>`
  is checked once per node. There is no separate recording mode: `cook_node_with_trace` returns
  the events of exactly the cook you asked for.
- **Each event carries the cache key.** Every event records the node's Merkle cache key and its
  outcome (`Cooked / CacheHit / Locked / Bypassed / Fused{chain_len}`). "Why did this recook?"
  then becomes a key diff instead of guesswork.
- **Self time reconciles by construction.** Inclusive minus direct children gives self time, and
  the test asserts that the self times of all events sum to the target's inclusive time.
- **Writer provenance from contracts.** `attr_writer_index` combines operator manifests along
  the graph and needs no cook. `NodeInfo` lists each attribute with its type, a constant-page
  flag and the node that wrote it, together with a `writer_coverage` score (the gate is 95% or
  more).
- **Machine-readable first.** `NodeInfo` is serialisable for MCP agents and the editor;
  `to_text()` is the human view.

## Acceptance tests
- `sop_trace::tests::trace_reports_cooks_then_cache_hit_on_repeat`: events complete
  inputs-first. Each event's `counts_in` and `bytes_in` match the upstream `counts_out` and
  `bytes_out`. The cache key equals `node_merkle_hash`, and self times sum to the target's
  inclusive time. **A repeated cook gives a single `CacheHit` event with the same key.** Traces
  are deterministic apart from wall times.
- `sop_trace::tests::trace_marks_fused_and_bypassed_nodes`.
- `sop_trace::tests::node_info_reports_writers_diff_and_cache_state`: writers resolve to the
  right nodes (P and `@height` resolve to the wrangle, uv0 to AutoUv, class to Connectivity).
  Coverage is at least 95%. The attribute diff shows what was added and changed, and
  `was_cached` flips on the second call.

## Not done yet
There is no GPU interval yet (we have no GPU SOP path to time). Editor overlay and visualizers
(`foreplay-editor`) are separate work. Attribute visualizers should consume `NodeInfo`.
