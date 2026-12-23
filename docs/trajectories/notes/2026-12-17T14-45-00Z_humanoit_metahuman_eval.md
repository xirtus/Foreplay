# 2026-12-17T14-45-00Z_humanoit_metahuman_eval

- **Timestamp:** `2026-12-17T14:45:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-engine-research`
- **Verifier:** `PASS` via `Artifact written and all cited paths/licenses verified directly from GitHub API and local repo reads` (repaired=False)

## Task
Evaluate azakhary/humanoit as a reference for reverse-engineering UE MetaHuman into Rust (fp-engine), document capabilities, licensing boundaries, and propose naming candidates.

## Context
Repo: deluxeSoftware/fp-engine; existing RigLogic/MetaHuman module at crates/foreplay-core/src/metahuman_contextual.rs and Fernbank plan at docs/ports/fernbank/README.md.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect fp-engine's existing MetaHuman/RigLogic and Fernbank docs while fetching azakhary/humanoit metadata and file tree from GitHub.
**Action:**
```
rg/read_file on metahuman_contextual.rs, 01_feature_audit.md, fernbank/README.md + curl GitHub API tree for azakhary/humanoit
```
**Observation:**
```
fp-engine already has 52-channel FACS RigLogicDnaRig, NeuralMorphDeformer, ContextualAnimScene, and MultiLegLocomotor in metahuman_contextual.rs. Humanoit is MIT-licensed JS/Three.js with 1880 files including src/dna/, src/head/, src/rig/ (MHR Apache-2.0), src/hair-studio/ (AnyHair Apache-2.0), src/skin/, and src/clothing/.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Read key Humanoit source and license files (src/dna/format.js, src/dna/rig.js, src/dna/face.js, src/head/rig.js, src/rig/schema.js, src/skin/material.js, LICENSES.md) to verify exact algorithms and license boundaries.
**Action:**
```
curl raw.githubusercontent.com for Humanoit DNA, head rig, MHR schema, skin shader, and license files
```
**Observation:**
```
Verified DNA Gen2 v5 big-endian binary codec, 342-joint body & 870-joint face hierarchy, 263->808 PSD multiplicative evaluation, MHR v1.2.2 Apache-2.0 body, SeparableSSS + 2-byte/vertex skin optics, and UE EULA boundary on src/epic/ assets.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Synthesize findings into a structured technical report artifact with file-by-file porting value, license guardrails, and replacement naming candidates.
**Action:**
```
write_file(humanoit-metahuman-report.md)
```
**Observation:**
```
Report artifact created and verified against observed files.
```

## Verifier Notes
Research evaluation complete.
