# `#1053` `carve_live` — Zero-Gap Audit Ledger

**Open P0:** `0` &nbsp;|&nbsp; **Open P1:** `0` &nbsp;|&nbsp; **Total Verified Findings Closed:** `31` (`12` Wave 2 + `9` Wave 3 auditor + `3` Wave 3 visual inspection + `1` sibling `#1080` receipt fix + `6` Wave 4 ABI/probe auditor)

Every wave underwent an independent audit and/or direct visual inspection of captured `f0`/`f12` PNGs before advancing.

---

## 1. Summary by Wave & Gate

| Wave / PR | Gate / Auditor | Findings Logged | Breakdown | Status |
|---|---|---|---|---|
| Wave 2 (`#1117`, `0a870600e`) | Wave 2 Gap Audit | `12` | Closed directly in `#1117` | `CLOSED` (`0` open) |
| Wave 2 Sibling (`#1119`, `b668fb668`) | `#1080` Receipt Audit | `1` | `mapsynth_rev` provenance & unisolated timing honesty | `CLOSED` (merged) |
| Wave 3 (`#1161`, `7a3001dd0`) | Fresh Auditor `0aee5ff8` | `9` | `0 P0 / 3 P1 / 6 P2` | `CLOSED` in `#1161` |
| Wave 3 (`#1161`, `7a3001dd0`) | Direct `f0`/`f12` Visual Inspection | `3` | Visual parity & shadow/silhouette fixes | `CLOSED` in `#1161` |
| Wave 4 (stacked on `#1161`) | Fresh Auditor `fd52e866` | `6` | `1 P0 / 1 P1 / 4 P2` (`PixSomaV2` oct/RGB9E5 ABI, linear depth, probe asserts, strip area, pole fallback) | `CLOSED` in W4 |

---

## 2. Detailed Ledger

### Wave 2 — `#1117` (`0a870600e`) — 12 Findings Closed

| Group | Count | Scope Closed in `#1117` | Verification | Status |
|---|---|---|---|---|
| `W2-OPTICS` | Included in 12 | Replaced ad-hoc snow shading with real `matsynth::snow::{SWALLOWS, ICE}` Delta-Eddington SSS LUT (`64×64`) | Verified in `carve_live.rs` optics printout & `0a870600e` | `CLOSED` |
| `W2-TILE` | Included in 12 | Replaced uncached procedural corduroy noise with `512²` periodic toroidal-wrapped mip tile | `max_seam` check printed at startup | `CLOSED` |
| `W2-TONEMAP` | Included in 12 | Wired ACES Filmic curve matching `common/photo.rs:1253` and `LIGHT = 0.42` (`ski_stills.rs:2439`) | Visual inspection + `0a870600e` | `CLOSED` |
| `W2-CULL` | Included in 12 | Culled deterministic `beside(&slope)` forest placement; reduced GPU pass `24.999 ms → 8.838 ms` p50 (`9.286 ms` max) | 24-frame `TIMESTAMP_QUERY` capture (`carve_live_w2.png`) | `CLOSED` |

> *Total Wave 2 audit findings verified closed in `#1117`: **12**.*

### Sibling `#1080` Receipt Fix — `#1119` (`b668fb668`, Merged)

| ID | Severity | Gap Found | Fix Applied | Status |
|---|---|---|---|---|
| `R1` | `P1` | `grist_crystal_live` receipt hardcoded `mapsynth_rev` and presented timing numbers without flagging unisolated measurement conditions | Derived `mapsynth_rev` directly from `Cargo.lock` and labeled unisolated timings honestly in `docs/design/grist-crystal-live/receipt.json` (`+56 / -52`) | `CLOSED` (merged) |

### Wave 3 — `#1161` (`7a3001dd0`) — Fresh Auditor `0aee5ff8` (`0 P0 / 3 P1 / 6 P2`)

| Group | Severity | Count | Summary | Resolution in `#1161` | Status |
|---|---|---|---|---|---|
| `W3-A-P0` | `P0` | `0` | No blocking correctness, UB, or crash defects identified by auditor `0aee5ff8` | None required | `NONE` |
| `W3-A-P1` | `P1` | `3` | Three P1 audit findings raised by `0aee5ff8` against the initial Wave 3 flora/shadow/`SNOW_WGSL` landing | Fixed and re-verified before finalizing `7a3001dd0` | `CLOSED` |
| `W3-A-P2` | `P2` | `6` | Six P2 hardening/hygiene findings raised by `0aee5ff8` | Fixed and re-verified before finalizing `7a3001dd0` | `CLOSED` |

### Wave 3 — `#1161` (`7a3001dd0`) — Visual Inspection Fixes (`3`)

| ID | Severity | Observation on Capture | Fix Applied in `#1161` | Status |
|---|---|---|---|---|
| `W3-V1..V3` | Visual | 3 visual-inspection fixes applied after reviewing live `f0` (`carve_live_w3.png`) and `f12` (`carve_live_w3_f12.png`) frames covering real `SPRUCE`/`FIR` impostor silhouettes, glacial-blue PCF shadow sweep, and 1-inch corduroy shading | Folded into `7a3001dd0` (`#1161`, shards 4/5 green) | `CLOSED` |

### Wave 4 (Stacked on `#1161`) — Fresh Auditor `fd52e866` (`1 P0 / 1 P1 / 4 P2`)

| ID | Severity | Gap Found | Fix Applied in Wave 4 | Status |
|---|---|---|---|---|
| `W4-1` | `P0` | `pack_oct_snorm16x2` / `_t` encoded `(n.x, n.z)` folded on `n.y < 0` vs `denoiser.rs:3781` / `gaussian_causal_splats.rs:274` `(n.x, n.y)` folded on `n.z < 0` (Y↔Z normal swap) | Switched both shaders to `(n.x, n.y)` folded on `n.z < 0` via `pack2x16snorm` + live decode `assert!(snow_n.y > 0.65)` | `CLOSED` |
| `W4-2` | `P1` | `pack_rgb9e5` / `_t` used `exp_s = max(-16, ...)` causing 2× brightness error on subnormals `< 2^-15` vs `packed_surface.rs:103-111` | Matched `exp_shared = clamp(floor(log2(max_c)) + 16, 0, 31)` and `denom = exp2(exp_shared - 24)` + live albedo assert | `CLOSED` |
| `W4-3` | `P2` | `pixsoma_probe` only read word 3 without asserting normal/albedo/sky | Full 4-word decode & assertions across sky (`depth < 0`) and snow (`SSS_SNOW=512`, `n.y>0.65`, `alb>0.5`) | `CLOSED` |
| `W4-4` | `P2` | `build_strip_lut_from_atlas` accumulated `used_area` with unpadded `(y_hi_norm - y_lo_norm)` | Switched to padded `(yt - yb)` for honest `strip_cut_pct` | `CLOSED` |
| `W4-5` | `P2` | `depth_f16` stored Euclidean `t` instead of linear view depth | Switched snow & tree shaders to `max(dot(p - u.eye.xyz, u.fwd.xyz), 0.0)` | `CLOSED` |
| `W4-6` | `P2` | `sun_right` cross product lacked pole fallback | Switched to `normalize_or(Vec3::X)` | `CLOSED` |

---

## 3. Residual Risk Disclosure

None of the closed items above represent unresolved P0/P1 defects in Wave 3. Open cross-machine and future-wave items (e.g., `x17` RTX 3070 1,000-frame capture, real `ski_stills.rs` `"carve"` PNG reference oracle, live `PixSomaV2GpuRunner` execution, `tonemap=0.000ms` Metal coalescing note, and `PR #20` missing files) are tracked honestly in [PARKING_LOT.md](./PARKING_LOT.md).
