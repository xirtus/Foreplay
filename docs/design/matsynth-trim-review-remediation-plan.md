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
