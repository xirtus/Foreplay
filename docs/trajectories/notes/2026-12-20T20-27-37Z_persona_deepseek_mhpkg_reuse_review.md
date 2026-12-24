# 2026-12-20T20-27-37Z_persona_deepseek_mhpkg_reuse_review

- **Timestamp:** `2026-12-20T20:27:37Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `python3 -B scripts/ue_persona_groom_cpp_probe.py --json /tmp/persona-deepseek-review.KnoWcY/groom.json --txt /tmp/persona-deepseek-review.KnoWcY/groom.txt --manifest /tmp/persona-deepseek-review.KnoWcY/groom-manifest.json && python3 -B scripts/ue_persona_cloth_cpp_probe.py --json /tmp/persona-deepseek-review.KnoWcY/cloth.json --txt /tmp/persona-deepseek-review.KnoWcY/cloth.txt --manifest /tmp/persona-deepseek-review.KnoWcY/cloth-manifest.json` (repaired=False)

## Task
Review DeepSeek’s active MetaHuman package work and verify which existing artifacts Persona can use today.

## Context
Review of read-only local MC Tina documentation, ongoing reference render code, captured groom/cloth binaries, real skin textures, and the native authored Tina GLB importer on macOS.

## Trajectory
### Turn 1
**Action:**
```
Read docs/persona/mhpkg-mc-tina.md and neighboring groom, texture, material, cloth, and visual documentation. Trace Persona DCC intake, Editor groom authoring, Player primitive loader and SuperPersonaProject export.
```
**Observation:**
```
The actual skin override Basecolor inputs have a direct native manifest path. Reference groom and ChaosCloth payloads exist; normal Editor/Player entry points have no scene loader for these binaries, per-root attachment tables, authored fit, or evaluated cloth. SuperPersona project JSON reports/discovers these parts.
```

### Turn 2
**Action:**
```
python3 -B scripts/ue_persona_groom_cpp_probe.py --json /tmp/persona-deepseek-review.KnoWcY/groom.json --txt /tmp/persona-deepseek-review.KnoWcY/groom.txt --manifest /tmp/persona-deepseek-review.KnoWcY/groom-manifest.json
```
**Observation:**
```
Full strand and guide checks passed against captured source. 281867 total strands, 11475378 vertices, 3380 guides, 99181 guide vertices. Scratch reports only.
```

### Turn 3
**Action:**
```
python3 -B scripts/ue_persona_cloth_cpp_probe.py --json /tmp/persona-deepseek-review.KnoWcY/cloth.json --txt /tmp/persona-deepseek-review.KnoWcY/cloth.txt --manifest /tmp/persona-deepseek-review.KnoWcY/cloth-manifest.json
```
**Observation:**
```
Verified three assets and six collections, 126 binary blocks, 60196 render vertices and 106891 render triangles; two selected Tina cloth assets carry simulation vertices, four Casual LODs do not.
```

### Turn 4
**Action:**
```
Create scratch-only GLB through import_metahuman_dcc from the official authored mixed-version DNA and exact local Tex/head/Head plus Tex/Body/Body extracted PNGs with persona-materials.json. Render target/debug/foreplay-editor --persona-source /tmp/persona-deepseek-review.KnoWcY/TinaAuthoredSkin.glb /tmp/persona-deepseek-review.KnoWcY/TinaAuthoredSkinFront.png front head.
```
**Observation:**
```
Native UI source viewer rendered the two surface bindings, 2 skins, 2 clips, and 6 editable face weights. All six POSITION buffers are SHA-256 identical to the clay GLB, and embedded PNGs are byte exact. Native eye materials, full body/face skin shader, fitted cloth, and bound grooms remain separate. No active DeepSeek inputs or source files changed.
```

## Verifier Notes
Both real data validators reran, and native authored skin albedo verified through normal GLB intake.

The separately named local delivery is `~/Projects/persona/metahuman/MC Tina - Persona Skin Preview/`. The GLB and front PNG passed `cmp` against the independently verified scratch outputs. Its `Material Binding Receipt.json` pins both exact source images, both authored DNA streams, and the published GLB and PNG by SHA-256. The GLB digest is `1b50a4305b72ab79ea4d9921e3d2f9c34a703298b29256f37bff6c1c3299a401`.
