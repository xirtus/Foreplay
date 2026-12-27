# Zero-Trust Gap Ledger — `foreplay-eris::society`

- **Auditor:** Fresh zero-shared-history `Ashizukai + Cynic` (`219c8800`).
- **Round 1:** `HOLD_P0` (`4 P0 / 9 P1 / 6 P2`). **Round 2:** `HOLD_P1` (`1 P1` phantom stock). **Round 3:** **`VERDICT: SHIP (0 open P0 / 0 open P1)`**.
- **Base:** `origin/master` @ `a6ccb5423` (0 edits to `living/*`, `Cargo.toml`, or PR `#1135`).

| # | Sev | Defect Found | Kintsugi Gold Fix | Status |
|---|---|---|---|---|
| 1 | P0 | Incidents/dispatches/`bad_hours` never cleared | `step_edges()` ticks `eta_seconds`, clears blockage/deficit on completion, decays `bad_hours` | **CLOSED** |
| 2 | P0 | `step_edges()` teleported via `(cur + 1) % n` | Routes strictly over `RoadGraph::edge_neighbors` (`hour` mixed into flow pick) | **CLOSED** |
| 3 | P0 | Global 32-meme vec let rumors evict interrupts | Per-town `BTreeMap<u16, Vec<ActiveMeme>>`, refuses rumors when saturated by 32 interrupts | **CLOSED** |
| 4 | P0 | `state_checksum()` skipped drivers/metadata/lengths | Complete length-prefixed FNV-1a over every struct field | **CLOSED** |
| 5 | P1 | `promote_nearest()` used ring-index math | Bounded 6-hop BFS over `edge_neighbors`, sorted by `(hop_dist, resident, idx)` | **CLOSED** |
| 6 | P1 | `mutate()` could self-cycle on coalesce | UTF-8 truncate before `text == parent_text`, disable coalesce, filter `p != id` | **CLOSED** |
| 7 | P1 | `repeat_broadcast()` skipped `sort_bucket` | `times == 0` returns `false`; non-zero calls `sort_bucket` | **CLOSED** |
| 8 | P1 | `#[derive(Default)]` started IDs at `0` | Manual `impl Default` starts IDs at `1` | **CLOSED** |
| 9 | P1 | `apply_reality_check(NaN)` wiped state; `.max(0.15)` broke skeptics | Rejects non-finite; checks `traits.town`; splits `fatigue`/`backlash`; drops floor | **CLOSED** |
| 10 | P1 | `i64` overflow + phantom stock when `deficit > stock` | `i128` checked cash math; OOB `depot_edge` guard + `take = deficit.min(stock)` (`10 -> 0 -> 10`) | **CLOSED** |
| 11 | P1 | Unchecked OOB road edge IDs | Rejects `edge >= edges.len()` before mutating state | **CLOSED** |
| 12 | P1 | `to_json()` printed `NaN`/`inf` | `json_nonneg_f64` emits `null`; `pass()` enforces finite non-negative | **CLOSED** |
| 13 | P1 | Weak/mislabeled tests in `living_society_oracle.rs` | True 60-day (`1,440` h) determinism, separate 10k×1k 24 h bench, full negative/edge tests | **CLOSED** |
| 14–19 | P2 | Dead `PlaceDirectory`, `belt` ignoring `diligent`, BPR `f32` inf, UTF-8 pop, alert decay, `ring(0)` | All fixed cleanly | **CLOSED** |
