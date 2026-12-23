# Super Persona — research and finish plan

**Date:** 2026-12-20. **Status:** planning record; no completion claim.

The goal is a pure-Rust Super Persona that can replace the commercial reference authoring workflow for our own, GPL-clean product. We are done treating screenshot-heavy diagnostics as parity. The next work is source research → small probes → implementation → measured acceptance.

## 1. Current truth in one paragraph

The program, 128 body controls, Studio command surface (8/9 commands, ReplaceLook UI pending), derived MHR preview, harness (14 tools), CharacterDocument body state and Player body-control consumption work and are tested. Reference evidence includes four MetaHuman examples, a City Sample Crowds inventory, MC Tina hair/cloth/skin studies, and local Bob/Blender anatomy tools. What remains is quality and generality: hair look/simulation, cloth fit/live dynamics, eye/face softness, body/anatomy coverage, the universal runtime path, and the formal gates/release. No formal G0–G8 gate has been signed.

## 2. How we research (all agents)

- Use primary docs first: Houdini manuals/tutorials, Blender manual/source, vendor SDK docs, GitHub source/README/licence, arXiv/journals, course notes, archive.org copies. Cite URL + package/version/date.
- Every research agent records **at least 12 distinct approaches**: the current baseline, conventional proven methods, and high-risk/unconventional alternatives. For each: what problem it solves, algorithm sketch, inputs/outputs, cost/compute, licence, Rust/WGPU feasibility, and a measurable go/no-go probe.
- License filter: no importing unlicensed code, art, texture pixels or shader text. Read for ideas; implement our own Rust. Reference assets are local-only, ignored, never GPL shipped.
- Short probes beat essays: a small metric, a 1–2 image A/B, or an executable feasibility test. Explicitly write what did not move / failed.
- Research outputs: `docs/persona/research/*.md`; implementation briefs are handed to sleeping agents one slice at a time.

## 3. Parallel research tracks (launched)

| Track | Agent | Output | Questions |
| --- | --- | --- | --- |
| Hair | hair-research | research/hair-research.md | hairline density, principled strand shading, cards, clumping, physics, LOD, arbitrary style |
| Cloth | cloth-research | research/cloth-research.md | fit, PBD/XPBD vs projective vs data-driven, contact, live cloth, garment transfer, LOD |
| Face/eye/skin | face-skin-research | research/face-skin-research.md | eyelid geometry, iris/cornea, missing lash/brow maps, SSS/thickness, microdetail, lighting response |
| Body/anatomy | anatomy-research | research/anatomy-research.md | true full-body references, MHR/Humanoit proxies, body-type validation, soft tissue, anatomical detail layer |

Each agent's final brief ranks no more than three implementable directions, with one measurable first step. We will review those briefs and relaunch sleeping implementation agents.

## 4. Human visual review

`super-persona-visual-review.html` in this directory embeds the latest pinned hair, eye/face, cloth and skin boards. It asks concrete questions (hairline natural? eye brightness? which gap dominates?) and has local-only checkboxes/notes. It is intentionally a diagnostic review, not an acceptance receipt.

## 5. Implementation queue after research

1. **Hair**: shading/colour calibration against UE; source-density review; cards/clumping/LOD; physics/collision; arbitrary groom import. Start with what the research ranks cheapest and highest-leverage.
2. **Cloth**: extend verified contact to other poses/outfits; live solver path; remove remaining generic attachment crossings, seam-weight aware; material bake and independent UV.
3. **Face/eyes**: eyelid opening geometry, lash/brow/iris source maps or owned procedural replacements, cornea/reflection, skin optics/SSS and tone.
4. **Body/anatomy**: true full-body reference instead of hand-only crowd meshes; silhouette validation for the six presets; anatomical-detail layer (optional, original, licensed); age/muscle/extreme limits.
5. **Runtime path**: one revision through Studio preview, CharacterDocument, Player, scene/ECS and MCP; no duplicate live state; live evaluation and skinning; LODs; selection of arbitrary bodies without the canonical-MHR gate.
6. **Gates/release**: G0–G8 evidence on a named build; source licence/allowlist/SBOM; commit/freeze; clean bundles; no reference data in release.

## 6. Definition of a useful step

Every step names: user-visible gap, files changed, reproducible command, objective metric, and an honest residual. A single green unit test is not a gate. A subjective visual call goes to the human review page and/or PR #4 for ChatGPT's eyes; we record its verdict and don't silently self-certify.
