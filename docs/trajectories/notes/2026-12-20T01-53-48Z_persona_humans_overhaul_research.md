# 2026-12-20T01-53-48Z_persona_humans_overhaul_research

- **Timestamp:** `2026-12-20T01:53:48Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-persona-research`
- **Verifier:** `PASS` via `cargo test --locked -p foreplay-persona --all-targets --quiet` (repaired=False)

## Task
persona humans is abased on humanoit and pretty good but we need to overhaul it improve it make sure we have all the features of humanoit and metahuman, have an agent research whats missing and how we can improve persona to integrate with foreplay and polymour and our agent and meshy and tripo and even metahuman so we can put metahumans directly in our persona app.

## Context
fp-engine working tree at 91bbef3 with pre-existing local Persona code; standalone Polymour at 08937272af52dea9611a644f1db19cb7d9195b8d. The deliverable is a feature audit and implementation plan with a directly verified local baseline.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inventory Studio entry points and inspect the asset and runtime contracts before rating feature coverage.
**Action:**
```
Read docs/persona/README.md, crates/foreplay-editor/src/persona_studio.rs, crates/foreplay-assets/src/persona_pack.rs, crates/foreplay-player/src/persona_runtime.rs, and crates/foreplay-harness/src/rpc.rs.
```
**Observation:**
```
The REA panel constructs estimates from fixed values. The resident cooker has Fernbank-specific provenance and native rig defaults. The harness implements direct Persona RPCs and Studio owns a separate in-memory session.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use pinned upstream documentation to distinguish importable formats from capabilities tied to their authoring applications.
**Action:**
```
Spawn read-only research agent; browse official Humanoit, Epic/OpenRigLogic, Meshy and Tripo sources; run git ls-remote --heads https://github.com/EpicGames/OpenRigLogic.git refs/heads/5.8 refs/heads/main and git ls-remote https://github.com/azakhary/humanoit.git HEAD.
```
**Observation:**
```
Humanoit HEAD 29ef3b4d429ff6211194d36fe369158e784d0e1c. OpenRigLogic 5.8 d3d329bbd6992ac38adc1c1b24203ceb998f75c0 and main 994deb4aca3bd455729b4719b3e2ec91d0b83401. Epic documents a DCC export (DNA/PNG/JSON) and MIT cross-application evaluation, with apparel and groom outside the standard package. Current providers are Meshy v2 and Tripo v3.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Separate verification of indexed DNA and solver evaluation from an end-to-end character import claim.
**Action:**
```
Run target/debug/examples/inspect_dna /tmp/persona-openriglogic.L2Gw4j/reference/SKM_Face_DNA.dna /tmp/persona-openriglogic.L2Gw4j/reference/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna. Run /tmp/persona-openriglogic.L2Gw4j/persona_riglogic_oracle on each; pass CTRL_expressions.jawOpen CTRL_expressions.eyeBlinkL CTRL_expressions.mouthCornerPullL for face.
```
**Observation:**
```
Both streams are DNA 2.8. Face reported 870 joints / 8 LODs, body 342 / 4. Jaw open, blink and mouth corner pull changed 3,120, 577 and 2,155 joint components at face LOD0, with animated map response.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Provider output capabilities and the agent discovery gap can be verified without a billable generation job.
**Action:**
```
Read the GLB JSON chunk with Python struct/json from the local Meshy Female Character Rigged.glb. Call target/debug/foreplay-harness mcp-stdio with tools/list, foreplay/persona_inspect, and tools/call wrapping the same method.
```
**Observation:**
```
GLB: mesh 1, skin 1, joints 24, animation 1, material 1, embedded images 3, morph targets 0. Existing harness build returns identical persona state via direct RPC and tools/call, and tools/list omits persona_inspect and persona_command.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Prioritize a single supported import-preview-publish path with direct evidence, then extend native authoring and agent integrations on the same character state.
**Action:**
```
Add docs/persona/overhaul.md and link it from docs/persona/README.md. Verify relative links, seven requested systems, and trailing whitespace with Python. Run cargo test --locked -p foreplay-persona --all-targets --quiet after final documentation edits.
```
**Observation:**
```
All 12 relative links resolve. Tests: 72 passed; 0 failed. Both example targets built. The plan includes acceptance criteria for original MetaHuman rig playback, Foreplay placement, Polymour round trip, agent discovery, provider jobs, capture, and deployment.
```

## Verifier Notes
72 baseline Rust tests passed. Local Markdown links, two DNA reference streams, a local Meshy GLB, and existing MCP behavior were checked. Full Studio import and external provider submissions remain milestones.
