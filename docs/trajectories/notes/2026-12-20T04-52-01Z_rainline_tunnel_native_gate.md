# 2026-12-20T04-52-01Z_rainline_tunnel_native_gate

- **Timestamp:** `2026-12-20T04:52:01Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-foreplay-vehicle`
- **Verifier:** `PASS` via `rustc -Awarnings --test --edition 2024 /tmp/fp_interchange_tunnel_preflight.rs -L dependency=target/debug/deps --extern causeway=/tmp/libcauseway_interchange_tunnel_replay.rlib --extern foreplay_physics=target/debug/deps/libforeplay_physics-6d93de5fba57f440.rlib --extern foreplay_ir=target/debug/deps/libforeplay_ir-a8e232f82bb9e64f.rlib --extern bevy_math=target/debug/deps/libbevy_math-8ade66c7a09930c9.rlib -o /tmp/fp-interchange-tunnel-preflight && /tmp/fp-interchange-tunnel-preflight --nocapture` (repaired=False)

## Task
Verify a native collector drive enters the Rainline RockForge road tunnel while preserving the original overpass capture.

## Context
Foreplay player replay module and Causeway 2476d103. Tunnel walls and roof clearance are verified in a separate Rainline workstream.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The existing collector already extends through the proposed portal and leaves braking and steering unchanged.
**Action:**
```
Inspect existing collector route knots, support bounds and run_route finish distance.
```
**Observation:**
```
The +189 m final knot gives a +184 m finish. Indexed collector support continues to +200 m.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** An additional observation gate can reuse the validated collector drive.
**Action:**
```
Add replay_interchange_with_tunnel to crates/foreplay-player/src/bin/interchange_drive/replay.rs with a local station parameter and 12 m/s minimum on the existing Overpass support.
```
**Observation:**
```
The existing replay API remains unchanged and the new tunnel gate follows the overpass gate.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verify the tunnel event and compare its run with the original capture and input receipts.
**Action:**
```
rustc -Awarnings --test --edition 2024 /tmp/fp_interchange_tunnel_preflight.rs -L dependency=target/debug/deps --extern causeway=/tmp/libcauseway_interchange_tunnel_replay.rlib --extern foreplay_physics=target/debug/deps/libforeplay_physics-6d93de5fba57f440.rlib --extern foreplay_ir=target/debug/deps/libforeplay_ir-a8e232f82bb9e64f.rlib --extern bevy_math=target/debug/deps/libbevy_math-8ade66c7a09930c9.rlib -o /tmp/fp-interchange-tunnel-preflight && /tmp/fp-interchange-tunnel-preflight --nocapture
```
**Observation:**
```
2 tests passed. At nominal z=180 m, the highway and rotated freeway both reached 61.47 km/h with all four wheels loaded. Trigger stations were 179.474 and 179.472 m. Omitting the added tunnel capture and gate made the optional reports exactly equal to the original reports.
```

## Verifier Notes
Standalone verifier links the published Causeway source with cached Foreplay native physics. Vehicle support evidence covers the tunnel pavement.
