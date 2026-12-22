# 2026-12-20T19-10-08Z_rainline_authoring_decimal_wire

- **Timestamp:** `2026-12-20T19:10:08Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-foreplay-live-procedural-world`
- **Verifier:** `PASS` via `target/debug/rainline --verify-live-ditch /tmp/rainline-wire-repair-native.FfwuZn` (repaired=True)

## Task
Keep Rainline bank sculpt and pins editable and persistent while preserving the existing live ditch controls.

## Context
Follow-up to the Rainline bank and Persona groom wave. The shared tree enabled serde_json arbitrary_precision in foreplay-polyamour after the first native footage and cold-reopen pass.

## Trajectory
### Turn 1
**Action:**
```
target/debug/rainline --verify-live-ditch /tmp/rainline-live-ditch-regression.JCbkWx
```
**Observation:**
```
The rebuilt binary reached Metal rendering and failed on the first typed ditch response with invalid type: map, expected f32 at line 1 column 79.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The Cargo feature made buffered decimal fields arrive as serde_json Numbers. The frame and command layouts can remain unchanged when the typed metres fields explicitly read those numbers.
**Action:**
```
Inspect foreplay-polyamour/Cargo.toml, rainline_link.rs, and the resolved serde_json 1.0.154 number deserializer. Update Rainline metre deserialization in foreplay-ir/src/rainline_bank.rs and foreplay-polyamour/src/rainline_link.rs. Add an exact 0.14 / 23.02 decimal round-trip to the loopback tests.
```
**Observation:**
```
The decoder keeps the existing JSON syntax and finite world-metre constraints while accepting buffered numbers in both dependency feature modes.
```

### Turn 3
**Action:**
```
cargo test --offline --manifest-path /tmp/rainline-number-wire.BMu8eR/Cargo.toml --features exact-numbers && cargo test --offline --manifest-path /tmp/rainline-number-wire.BMu8eR/Cargo.toml
```
**Observation:**
```
Nine tests passed with arbitrary_precision and nine passed without it. Both runs use the repository source files and include the full four-pin bank recipe and decimal ditch round-trips.
```

### Turn 4
**Action:**
```
cargo build --offline --locked -p foreplay-player --bin rainline && target/debug/rainline --verify-live-ditch /tmp/rainline-wire-repair-native.FfwuZn
```
**Observation:**
```
The build and Apple M5 Metal verifier exited 0. Six frames, stale revision rejected, runoff receiver [36,318] → [36,321] → [36,318], zero protected road support delta, and 92 changed Flora slots restored. The move and restore reported 2 and 0 Neptune ticks during geometry cooking.
```

## Verifier Notes
Independent native ditch and focused protocol checks passed. The prior full shared-tree Rainline suite had one separate K10 cab-audio energy assertion failure; both bank tests passed in that run.
