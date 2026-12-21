# MatSynth trim review → remediation plan

**Opened:** 2026-12-21  
**Mode:** ENGINE R&D / continuation after the research-and-proof goal closed  
**Authority:** [completion report](continuum-tessera-rea-completion-report.md) · [proof report](matsynth-trim-proof-report.html) · [evidence index](matsynth-trim-evidence-index.md)

The previous goal delivered the research, integration, proof programme, subagent fan-out and
captures. This plan handles the **review findings and remaining work**; closing it is not the same
as claiming the whole engine plan is complete.

## Accepted review findings (P0 first)

| ID | Gap from review | Acceptance for this remediation wave |
|---|---|---|
| R1 | fntc-v2 15× gate only holds at 512×512 (128 → 11.26×). | Either improve the 128×128 codec to ≥15× at SSIM ≥0.985, or produce a measured impossibility/decision note; **do not hide the 128×128 numbers**. |
| R2 | megawave still red on `foreplay-sim CausalEcsWorld` TPS (7606–9480 vs 10,000). | Reproduce in isolation, optimize if a real hotspot exists, or document a repeatable benchmark finding; leave full-suite state truthful. |
| R3 | HoloPrism vs Gaussian relief parity unresolved after height fix (SSIM 0.8188). | Sweep the controllable parameter(s), capture before/after, and either improve parity with evidence or record the limiting cause. |
| R4 | Packed atlas has 0 px gutter; per-region mip tails are only a demo. | Make the safe path explicit: gutter repack and/or formal per-region mip-tail contract with validation and a usable artifact. |
| R5 | Engine proof is a single quad without mesh UV, AO, POM, shadows/GI. | Add one real mesh-level or AO/depth proof under the same hardware/capture protocol; do not overclaim. |
| R6 | No external AAA reference comparison or dense-truth readout. | Add a carefully licensed/reference-only comparison note and a measurable delta against a dense truth; no copyrighted screenshots copied. |
| R7 | Full plan lanes still open: Continuum persistent runtime, Tessera live draw, REA ledger, CI, performance. | Do not start broad rewrites in this remediation wave; log owner/blockers and next slice only. |

## Fan-out — Wave A (disjoint write scopes)

| Agent | Task | Allowed scope | Must return |
|---|---|---|---|
| `fntc-ratio` | R1 | `crates/foreplay-export/src/causal_compiler.rs`, `crates/foreplay-render/src/ntc.rs`, `crates/foreplay-verifier/src/megawave_suites.rs`, new test file if needed | patch, 128/256/512 measurements, test result, threshold decision |
| `megawave-tps` | R2 | `crates/foreplay-sim/src/causal_ecs.rs`, `crates/foreplay-verifier/src/megawave_suites.rs`, new bench file if needed | isolated TPS measurements, patch or diagnosis, exact command |
| `relief-parity` | R3 | `crates/foreplay-player/src/bin/fernbank_island/rt_proving_ground/gaussian_relief_capture.rs`, new capture dir/docs | lobe sweep images + SSIM/PSNR, changed flag if any |
| `gutter-mip-tail` | R4 | new file under `crates/foreplay-ir/src/` or `crates/foreplay-player/src/bin/`, new proof dir/docs; no edits to R1–R3 files | validated gutter or mip-tail contract, tests, manifest |

No two Wave-A agents may edit the same file. Run builds in isolated `/tmp` target dirs. Return
test commands, raw measurements, changed files and limitations; leave the truth stronger than the
claim.

## Fan-out — Wave B (after Wave-A integration)

- **R5 proof extension:** mesh-level or AO/depth render using the existing `ImportedPbrTextures`
  path; only if Wave A leaves the render crate dependency surface unchanged.
- **R6 reference review:** public AAA references, explicit what-was/not-compared, dense-truth metric.
- **R7 continuation brief:** owners and first slices for Tessera live draw, Continuum persistent
  runtime, REA ledger, CI and performance; no code claims without receipts.

## Verification / merge rule

1. Read every agent's diff; no unrelated file may be changed.
2. Rerun the targeted test(s) yourself; record the command and count.
3. Refresh `scripts/verify_matsynth_trim_evidence.py` only for new proof hashes and add new
   manifests to the [evidence index](matsynth-trim-evidence-index.md) and master round log.
4. A result that is not measured is marked unknown, not passed.
5. After each wave, update this plan's status table and leave the goal active until Wave B or an
   explicit ownership/blocker note is delivered.

---

## Wave A outcome — 2026-12-21

| ID | Outcome | Evidence |
|---|---|---|
| R1 fntc | **Fixed.** Nonlinear Chebyshev-KAN refinement + quality-gated 1-bit residual; 128×128 wave now **SSIM 0.98660, 17.0845×, 3836 B** (bake regression recomputes SSIM from decoded RGBA8). Gate restored from 512 to 128. Blob version 2→3. Honest accounting now includes 96 B uniform row (512 result 15.0045×). | `causal_compiler.rs` test `fntc_v2_128_wave_fixture_meets_ssim_and_15x_ratio`; status below |
| R2 megawave TPS | **Fixed + noise guarded.** CausalEcsWorld uses the single-dispatch exclusive causal system (digest-equivalent to the old five-system schedule); TPS gate takes 7 fresh-world samples, median ≥ 10,000 (threshold unchanged). Full nine-suite gate now **passes**. | full-gate output below; `causal_ecs_tps_bench.rs`, `causal_ecs_alt_schedule_probe.rs` |
| R3 relief parity | **Investigated, not fixed.** No lobe budget/amplitude restores parity; 24 lobes is best (0.818789 SSIM full). Taller budgets darken output; cause candidate is the loose Gaussian slope bound feeding AO/shadow shading, needing render-shader work outside this wave. | [parity sweep](matsynth-causal-relief-parity-sweep-v1/README.md) |
| R4 mip-tail | **Safe path formalised.** 12 regions × 7 levels = 84 levels, 336 PNG artifacts (32,290,254 B), SHA/bytes/dim mismatches 0; IR contract 11 tests + generator/validator 6 tests. Packed atlas remains 0 px gutter (not repacked). | [mip-tail contract](matsynth-trim-mip-tail-contract-v1/README.md) |

**Integrated verification (lead):**

```
CARGO_TARGET_DIR=/tmp/foreplay-fntc-ratio-target \
  cargo test -p foreplay-verifier --lib --locked -- \
  megawave_all_nine_suites_pass_100_percent --nocapture
```
→ **1 passed, 0 failed** (845.54 s). It reported:
```
DgfBlockPool adaptive: exponent -7, 3.000 B/tri, 3 blocks, 128 tris
foreplay-sim CausalEcsWorld determinism/tps passed: median_tps=64375.8 min_tps=31275.4 threshold=10000
```
The 128 fntc fixture is inside that gate and passed after restoring it.
`cargo test -p foreplay-ir --lib trim_mip_tail` → 11 passed; `cargo test -p foreplay-player --bin matsynth_trim_mip_tail` → 6 passed. The parity sweep is evidence only (no code fix); no claim of full visual parity.

**Wave B (not started in this pass):** AO/POM/mesh-level proof, external reference review, dense-truth metric, R7 continuation brief for Tessera/Continuum/REA/CI/performance. Those are the next wave after the review fixes above.
