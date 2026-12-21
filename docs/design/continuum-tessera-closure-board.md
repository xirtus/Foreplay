# Continuum / Tessera / MatSynth — closure board

**Opened:** 2026-12-21 (new user goal: fan out agents to finish remaining gaps)  
**Authorities:** [completion report](continuum-tessera-rea-completion-report.md) · [review remediation plan](matsynth-trim-review-remediation-plan.md) · [next-wave brief](continuum-tessera-next-wave-brief.md) · [evidence index](matsynth-trim-evidence-index.md)

A gap is closed only when a concrete artifact exists with a rerunnable test/command and measured
result. Documentation-only slices are marked as such. No claim of "Tessera is drawing", "Continuum
is live" or "AAA supersession" is allowed without the gate evidence.

## Still-open gaps at the start of this goal

| # | Gap | Closure condition | Assigned wave |
|---|---|---|---|
| G1 | R3 relief parity unfixed; suspected loose Gaussian slope bound feeding AO/shadow | after bound/local-gradient fix, lobe-24 capture improves parity or a measured cause remains | Wave C `relief-bound` |
| G2 | R4 mip-tail contract has no consumer / validated engine capture | manifest is read, validated, uploaded, used in a real capture (all regions or declared subset) | Wave C `mip-tail-consumer` |
| G3 | Tessera real GPU draw (T-01) | one real mesh through GPU visbuf → texture/composited view, adapters/commands/readback truth recorded | Wave C `tessera-gpu-slice` |
| G4 | Continuum persistent runtime + renderer consumer (C-02) | stateful `AdvancedParticlesGpuRunner`, authored effect producer in unified renderer, off/on capture; no per-call re-upload | Wave C `continuum-persistent-slice` |
| G5 | No REA evidence ledger / recorded source manifest | data ledger with evidence IDs, oracle/UE references, unknowns, verifier gate; no fake `ev_` without content | Wave C `rea-ledger-ci` |
| G6 | No enforced CI/GPU/perf gate | at least a required-check workflow and runnable gate wrapper that fails closed, documents unavailable GPUs | Wave C `rea-ledger-ci` |
| G7 | Dense-truth warning: height-regenerated normals fail 6° p95 gate; T2/T3/T4 absent | run a corrected/final-filter comparison or record as open limitation in proof/plan; no truth claim | Wave C `dense-truth` |
| G8 | Remaining plan ledger: DAG, streaming, general materials, other Tier1 solvers, authoring IR/cook, wide material grammar etc. | not claimed; only first slices above | later waves |

## Wave C agent write scopes

- `relief-bound`: render shader files under `rays_house/causal_matsynth*`, new capture/report docs. No shared IR/verifier edits.
- `mip-tail-consumer`: proof binary and/or new player binary using the validated manifest; new proof dir/docs. Do not edit `trim_mip_tail.rs` unless a blocking bug is proven (report it first).
- `tessera-gpu-slice`: `nanite_compressed_visbuf.rs` / new proof binary/test, new docs; no Continuum edits.
- `continuum-persistent-slice`: `gpu_particles_advanced.rs` + new proof binary/test; avoid `unified_pipeline.rs` unless unavoidable (one writer). No Tessera edits.
- `rea-ledger-ci`: new `docs/ports/convergence/rea/**`, new script(s) and `.github/workflows/**`; no feature crate edits.
- `dense-truth`: new script/report under dense-truth dir and/or docs; no feature crate edits.

Every agent returns: files changed, exact commands, pass/fail artifact counts, honest remaining
limits. The lead reruns targeted tests and updates this board + evidence index.
