# AMOK State: `iguazu-grist-150`

- **Plan Source:** `M-OUT-5` adapted `GO` (from `#1056` PR `#1142` scout probe + user `/amok`).
- **Status:** COMPLETE (`0 P0 / 0 P1` open)
- **Worktree:** `/Users/xmacbookm5/Projects/deluxeSoftware/foreplay-iguazu-amok` (`gemini/iguazu-grist-amok`, off `origin/master` @ `8f18955a9`)
- **Critical Path:** `S0 (contract + scan) -> S1 (foreplay-iguazu) -> S2 (grist_crystal_live ablation) -> S3 (GAP_AUDITOR + Kintsugi fixes) -> S4 (review.html + PR)`
- **Final Verified Delta (`docs/design/grist-crystal-live/receipt.json`, `Apple M5` Metal, `1280x720`, `4` warmup / `16` timed):**
  - `LEGACY`: `2×Grist + 2×out_grains` (`262,144` cap) = **`16.00 MiB`** grain VRAM (`16.61 MiB` total), `2` pack dispatches (`p50 0.0338 ms`), `2` draws, `total_p50 = 3.4978 ms` (`min 3.2775 ms`, `p99 4.4097 ms`).
  - `FUSED`: `1×Grist` (`131,072` cap) = **`4.00 MiB`** grain VRAM (**`-75.0%`** combined: **`-50.0%`** mirror elimination + **`-50.0%`** capacity pooling), **`4.55 MiB`** total (**`-72.6%`**), `0` pack dispatches, `1` indirect draw, `total_p50 = 3.0487 ms` (**`-12.8%`**), `min = 2.8195 ms` (**`-14.0%`**), `p99 = 3.5580 ms` (**`-19.3%`**), `lum_delta = 0.257%`, `psnr = 17.02 dB` (intentional persistent hash switch).

## Slices
| ID | Title | Wave | Depends On | Owned Paths | Status | Verifier |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | Spine contract & caller audit | 0 | - | `docs/amok/iguazu-grist-150/*` | done | `Grist Caller & ABI Scout` |
| S1 | `M8` deterministic scan + fused in-place multi-material `grind_packed_materials` | 1 | S0 | `crates/foreplay-iguazu/src/{grist.rs,lib.rs,tests.rs}`, `shaders/grist.wgsl` | done | `18/18` unit + `2/2` doc-tests (`0.25s`) |
| S2 | Live `grist_crystal_live` legacy vs fused A/B proof & PNG/PSNR | 2 | S1 | `crates/foreplay-tessera-scatter/examples/grist_crystal_live.rs` | done | `grist_crystal_live` + `foreplay-sand` check (`0.13s`) |
| S3 | Fresh Zero-Trust `GAP_AUDITOR` + Kintsugi closure of 6 P1 + 4 P2 | 3 | S2 | `docs/amok/iguazu-grist-150/GAP_LEDGER.md` | done | `0 open P0 / 0 open P1` |
| S4 | Standalone `review.html` + PR + cleanup | 4 | S3 | `docs/amok/iguazu-grist-150/{review.html,assets/*}` | done | verified offline HTML + PR |

## Gate Ledger
| Gate | Status | P0 / P1 / P2 | Auditor | Notes |
| --- | --- | --- | --- | --- |
| Full Zero-Gap Audit (initial) | closed | 0 / 6 / 6 | fresh `self` (`81ce59cf`) | Caught FTZ subnormal tag, dead-tail `-Y` parking, `Inf/NaN`, test assertions, VRAM pooling split, `oct_up` avalanche |
| Post-Fix Verification Gate | **PASS** | **0 / 0 / 2** | orchestrator re-run | `18/18` tests + `2/2` doc-tests + `grist_crystal_live` + `foreplay-sand` green |
