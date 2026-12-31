# Wave 8 GAP Ledger — `wave8-crowd-wetfur-export`

```text
VERDICT: SHIP
TRUTH_CHECK: 16 VERIFIED | 0 PARTIAL | 0 UNVERIFIED | 0 FALSE_CLAIM
OPEN_GAPS: 0 P0 / 0 P1 / 2 P2 (non-blocking polish)
```

## Closed Gaps & Falsification Receipts

| ID | Class | Severity | Status | Finding & Root-Cause Closure | Close Proof |
|---|---|---|---|---|---|
| G1 | `PERF_FLOOR` | `P0` (live falsification) | **CLOSED** | Initial `TARGET_CHUNK_VERTS = 4,200` (`chunk_people = 4`) caused `5x`–`25x` extra Apple Metal compute barriers, regressing `20H` cloth `12.71 -> 16.80 ms` and `100H` `60.06 -> 74.25 ms`. Tuned `TARGET_CHUNK_VERTS = 24,000` (`chunk_people = 23`): keeps `20H` in **1 barrier-free chunk** (`15.484 ms` GPU under load) while cutting `100p` scratch VRAM **`4.0x`** (`122.61 MB -> 30.82 MB`). | `crowd_100p_60fps_bench --json` + `nedo_v2_gpu` `5/5 PASS` (multi-chunk `25 = 23 + 2` tail parity). |
| G2 | `REALITY` | `P1` (`GAP_AUDITOR`) | **CLOSED** | Windows PE `validate_runner_binary` in `foreplay-export/src/bundle.rs:463-481` skipped `PE\0\0` check when `e_lfanew == 0`, `< 0x40`, or out-of-bounds. Enforced `pe_offset >= 0x40`, `checked_add(4) <= bytes.len()`, and exact `PE\0\0` signature + 4 boundary unit tests. | `cargo test --release --locked -p foreplay-export --lib -- bundle`: **`19/19 PASS`**. |
| G3 | `REALITY` | `P2` (`GAP_AUDITOR` #1) | **CLOSED** | Added `bones_buf.size() >= min_bones` (`BONE_AFFINE_BYTES = 48`) and `pctrl_buf.size() >= min_pctrl` assertions inside `GpuCapsulePoser::new` (`nedo_gpu.rs:316-328`). | `nedo_v2_gpu` `5/5 PASS`, `cloth_lod_gpu` `3/3 PASS`. |
| G4 | `REALITY` | `P2` (`GAP_AUDITOR` #2) | **CLOSED** | `CrowdClothLodBatchGpu::attach_gpu_affine_buffers` now clears stale `wrap_cap_poser = None` and `use_gpu_capsules_this_step = false` on `!self.use_pctrl -> true` transition (`cloth_lod_gpu.rs:682-686`). | `cloth_lod_gpu` `3/3 PASS`. |
| G5 | `REALITY` | `P2` (`GAP_AUDITOR` #3) | **CLOSED** | `foreplay-harness/src/rpc.rs:860-866` now trims `runner_binary` via `.map(str::trim)` before `with_runner_binary`. | `cargo check` + `export_project` RPC test PASS. |
| G6 | `REALITY` | `P2` (`GAP_AUDITOR` #4) | **CLOSED** | Wrapped all live `json.loads(...)` and `int(raw["number"])` calls in `scripts/collision_radar.py` with `try/except -> RadarError`. | `python3 -B -m unittest scripts/test_collision_radar.py -v`: **`11/11 PASS`**. |
