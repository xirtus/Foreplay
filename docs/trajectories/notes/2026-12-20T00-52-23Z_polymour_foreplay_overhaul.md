# 2026-12-20T00-52-23Z_polymour_foreplay_overhaul

- **Timestamp:** `2026-12-20T00:52:23Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-foreplay-procedural-authoring`
- **Verifier:** `PASS` via `cargo test --offline --locked -p foreplay-polyamour --lib` (repaired=True)

## Task
Plan and start the Polymour and Foreplay procedural overhaul. Research Houdini workflows, Sculta, Flora L-systems, Neptune, Causeway, RockForge, MatSynth, Rays House UV lighting, rigging, Continuum, Tessera and SexOS hardware integration with parallel agents and REA.

## Context
Foreplay Rust workspace at HEAD 91bbef3 with concurrent working changes. Standalone Polymour reference HEAD 08937272af52dea9611a644f1db19cb7d9195b8d. The repo requires IR and EditorCommand for editor scene edits, platform abstraction for native interfaces, and an MPL runtime boundary.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The new plan should extend the current implementation inventory, which already contains the SOP runtime and several world and renderer adapters.
**Action:**
```
Read the pasted proposal and repo rules. Fan out geometry, world systems and rendering research. Review SideFX manuals, Epic runtime PCG docs, papers, and exact public source revisions.
```
**Observation:**
```
The three reports identify existing GeoDetail, SopDag, FhdaAsset, TOPs, Rainline water/road/obstacle adapters and Rays House SH1 and SH9 paths. The standalone application and Foreplay integration occupy separate checkouts. The native Unreal runtime PCG comparator and Houdini Engine shared-memory session are documented.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** A release artifact can corroborate the Sculta feature surface independently of the newer source checkout.
**Action:**
```
gh release download v0.4.7 -R wrong-nebula/sculta --pattern sculta-macos-aarch64.tar.gz --dir /tmp/foreplay-sculta-v047.n1NUiA; verify the archive digest, extract sculta-mcp, then REA open_binary, search_strings with sculpt|remesh|subdivide|decimate|tools/list, and close_binary.
```
**Observation:**
```
The verified archive contains sculta and sculta-mcp. The extracted Mach-O arm64 binary SHA-256 was ea1f4388ce4169af6d2c507c1335a1aeabcb3ee5e8721ed508de04b85c79a18b. Hopper evidence ev_d7aaae21b1df4ce9b4d4b56d31ba28f9de2f2bcb9221e1afa4e58b6e2bffa0e8 returned six typed string hits. The release source manifest reports GPL-3.0-or-later.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Warm cooks must invalidate on effective input and context edits before revisions can be published live.
**Action:**
```
Add warm-cache regressions in crates/foreplay-polyamour/src/sop_dag.rs; cargo test --offline --locked -p foreplay-polyamour --lib cook_cache_tracks_
```
**Observation:**
```
Exit 101. The edited interior point returned cached Vec3(1.0, 0.0, 0.0) instead of Vec3(0.0, 1.0, 0.0). The parameter fixture used Houdini ch() syntax and Foreplay reported unknown function 'ch'.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Use actual Wrangle syntax in the fixture. Derive keys from serialized geometry and context, memoizing per node within a cook so downstream products share the same input keys.
**Action:**
```
Fix SOP key construction, use $offset in the regression, and verify same-cache channel, time, interior position, attribute-only and locked snapshot edits. cargo test --offline --locked -p foreplay-polyamour --lib
```
**Observation:**
```
Exit 0. 100 passed; 0 failed; 0 ignored. The new tests confirm that an unchanged request hits the cache and a changing wrangle context reuses the upstream primitive.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Carry measured baseline receipts and verifiable future gates into the live Rainline milestone.
**Action:**
```
Write docs/design/polymour-overhaul/{README,geometry-research,world-research,render-research}.md. Run a Python check of all local Markdown links, whitespace, required topics and diagram delimiters. The world research agent ran cargo test --offline --locked -p foreplay-flora -j 2 and target/debug/rainline --check.
```
**Observation:**
```
Validated 4 documents and 67 local links. The world agent reported 21 passing Flora tests and a prebuilt Rainline smoke receipt. The live revision bridge and performance comparison are open milestones. Serialized input fingerprints and whole-context wrangle invalidation still require profiling.
```

## Verifier Notes
Observed 100 passing tests after the last SOP source edit. This verifies the cache change and existing Polymour unit suite.
