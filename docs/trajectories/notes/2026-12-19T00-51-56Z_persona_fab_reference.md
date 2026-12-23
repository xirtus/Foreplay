# 2026-12-19T00-51-56Z_persona_fab_reference

- **Timestamp:** `2026-12-19T00:51:56Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-character-authoring`
- **Verifier:** `PASS` via `cargo test --locked -q -p foreplay-persona --all-targets` (repaired=True)

## Task
Investigate Halloween and several local MetaHuman packages as Persona quality references. Use Epic OpenRigLogic as the reference implementation and build Rust foundations for original 3D identities and pore-level skin.

## Context
fp-engine, foreplay-persona, local Fab package inputs and Unreal Editor 5.9. The reusable code and generated pore assets are separate from local reference content.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use independent archive inventory to establish the comparable package set.
**Action:**
```
REA open_binary + inspect_artifact + close_binary for halloween.mhpkg, mc_tina.mhpkg, mhc_nr.mhpkg and skotukeda6.mhpkg
```
**Observation:**
```
All four were recognized as ZIP archives. REA inventory contained 3, 282, 5 and 3 members respectively. The retained REA evidence IDs are recorded in docs/persona/halloween-reference.md.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Compare the authoring manifests with class records and embedded streams.
**Action:**
```
Python zipfile, scripts/ue_deep_uasset_scrape.py:parse_uasset_binary, and an embedded PNG chunk CRC probe
```
**Observation:**
```
Archive and file-list paths and total UAsset payload bytes matched for all four. MC Tina includes 98 textures, three grooms, three groom bindings and two DNA assets. The character UAssets contain at least 4, 4, 5 and 5 complete 4K RGBA PNG streams.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Use the installed Unreal Editor to verify what the editable character produces.
**Action:**
```
UnrealEditor Oracle.uproject -run=pythonscript -Script=probe.py -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput, then preview.py and meshes.py in the temporary project
```
**Observation:**
```
Initial pre-registration CanBuild returned false because Character data is not loaded. After TryAddObjectToEdit all four registered and CanBuild returned true. The transient preview actors had eight face LODs and four body LODs each. Mesh commandlet exited 0 with 38 warnings, including missing optional content and texture synthesis model data.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Validate the open interchange layout separately from the editor container and use the upstream solver.
**Action:**
```
cmake -S /tmp/persona-openriglogic.L2Gw4j -B /tmp/persona-openriglogic.L2Gw4j/build -DRL_BUILD_TESTS=OFF -DRL_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/persona-openriglogic.L2Gw4j/build --parallel 6
```
**Observation:**
```
Upstream commit 994deb4aca3bd455729b4719b3e2ec91d0b83401 built successfully. The two MC Tina outfit dependencies contained indexed big-endian DNA 2.8 at byte offsets 2136 and 2238.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Compare three named expression inputs across LODs.
**Action:**
```
Compile scripts/persona_riglogic_oracle.cpp against libriglogic413_5_2.a, inspect raw control names, then evaluate CTRL_expressions.jawOpen CTRL_expressions.eyeBlinkL CTRL_expressions.mouthCornerPullL
```
**Observation:**
```
The initial test rejected the GUI control name CTRL_C_jaw.ty. The three raw names passed across all eight LODs. At LOD0 the changes included 3120/577/2155 joint output components and 2/4/10 animated-map outputs respectively. The body had four LODs and 342 joints.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Add Persona-native authoring primitives and validate the two interchange fixtures.
**Action:**
```
Add dna_interchange.rs, identity_morph.rs and skin_microdetail.rs. Run cargo run --locked -p foreplay-persona --example inspect_dna -- on both carved DNA streams and cargo run --locked -p foreplay-persona --example bake_skin_pores -- port_mounts/persona-original-pore-maps
```
**Observation:**
```
The inspector found 11 layers in each DNA stream with byte lengths 11046526 and 4563067. The baker emitted two 4096-by-4096 TGA maps, each 67108882 bytes. The original material preview shows linked pore normal and cavity detail. Tests cover seam anchors, bad topology, invalid weights, masked material data, and truncated DNA tables.
```

### Turn 7
**Reasoning Summary (CoT-Proxy):** Verify the final Rust and C++ changes.
**Action:**
```
cargo test --locked -q -p foreplay-persona --all-targets; c++ -std=c++17 -Wall -Wextra -Werror -O2 against libriglogic413_5_2.a; git diff --check
```
**Observation:**
```
71 crate tests passed, both Rust examples compiled, the C++ oracle rebuilt and passed its real head/body probes, and the whitespace check passed. Matched character renders and authored identity meshes were outside the verification evidence.
```

## Verifier Notes
71 Rust tests passed. The reference evaluation recovered from an incorrect raw-control name, and the editor preview recovered after registering the inputs for editing.
