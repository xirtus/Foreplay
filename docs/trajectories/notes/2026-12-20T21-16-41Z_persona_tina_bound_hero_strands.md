# 2026-12-20T21-16-41Z_persona_tina_bound_hero_strands

- **Timestamp:** `2026-12-20T21:16:41Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `/usr/bin/time -l /tmp/persona-groom-render.TOKNqX/render "$HOME/Projects/persona/metahuman/MC Tina - Persona Skin Preview/MC Tina - Authored Skin GLB.glb" "$HOME/Projects/persona/metahuman/MC Tina - Persona Groom Attachment/MC Tina - MessyWavy Skin.pgbind" /tmp/persona-groom-render.TOKNqX/prepared-all /tmp/persona-groom-render.TOKNqX/captures-all` (repaired=True)

## Task
Draw the verified real Tina groom through Persona’s shared Hero Strand renderer at fixed-camera rest and in an actual neck pose.

## Context
Local authored textured MetaHuman GLB, matched Unreal LOD0 groom roots, Blender 5.2 source-GLB animation sampling and Apple M5 Metal. Hair data and existing GLBs kept local and untouched.

## Trajectory
### Turn 1
**Action:**
```
Add scripts/prepare_persona_bound_groom_render.py. Run via Blender --background --factory-startup --python-exit-code 1 for verified exact Tina skin GLB and .pgbind, once with default follower budget and with --followers 67290.
```
**Observation:**
```
First attempt to map a recombined body mesh by position did not preserve the authored layout. Verified the actual neck clip leaves the Blender body stationary, then preserved exact GLB body positions. DCC head and accessories sampled from real Blender rest, peak and return, max layout position match error 0.000753 mm. Verified binary source SHA-256s, prepared 765,496 points for 17,099 selected curves and all 3,115,191 points for 68,005 curves.
```

### Turn 2
**Action:**
```
Add crates/foreplay-render/examples/persona_bound_groom.rs and build using python3 -B /tmp/persona-groom-render.TOKNqX/build.py against matching Cargo-built renderer, Persona and image artifact hashes.
```
**Observation:**
```
The example compiled from the checked-in Rust source. The packet targets are checked against the exact .pgbind root triangles. Source offsets rotate from original to posed triangle frames without scaling.
```

### Turn 3
**Action:**
```
/usr/bin/time -l /tmp/persona-groom-render.TOKNqX/render <authored skin GLB> <matching skin pgbind> /tmp/persona-groom-render.TOKNqX/prepared-v2 /tmp/persona-groom-render.TOKNqX/captures
```
**Observation:**
```
Apple M5 Metal drew 715 guides and 16,384 source followers. Posed offscreen draw 3.755 s, process peak footprint 1,490,159,080 B. All submitted roots pinned exactly, 41,779 same-pose hair pixels differed, and 73,896 rest-to-peak pixels differed.
```

### Turn 4
**Action:**
```
/usr/bin/time -l /tmp/persona-groom-render.TOKNqX/render <authored skin GLB> <matching skin pgbind> /tmp/persona-groom-render.TOKNqX/prepared-all /tmp/persona-groom-render.TOKNqX/captures-all
```
**Observation:**
```
Final example exited 0 on all 68,005 curves. 67,964 roots moved more than 1 mm, all drew on their exact roots, and maximum segment/root-distance change was 0.000151 mm. Rest 5.868 s, pose 5.254 s, peak memory footprint 2,880,817,288 B. Hair-on RGB differences at the same pose 44,669 pixels, rest versus pose 75,852; both use the same fixed camera.
```

### Turn 5
**Action:**
```
Compare hair-off PNGs with cmp and copy verified renders and source receipts into ~/Projects/persona/metahuman/MC Tina - Persona Bound Groom Preview, preserving original GLBs and prior exports.
```
**Observation:**
```
Representative and full draw hair-off controls byte-identical. Full rest and neck PNG SHA-256s are bd34c3e4678e78a72036ab689c4c4f0a12e100a00bdde1c18a88a1dde67ad2c4 and b2921ab8c596c5be42e0fe9e66ddabefeb0e373c9102ea69c7e7622f63b88825. Visual check confirms the visible source groom follows the neck pose.
```

## Verifier Notes
All original MessyWavy strands verified on actual authored Tina. Rigid per-root frame transport only. This is an offscreen full draw proof, not a real-time Editor/Player performance, grooming material, guide simulation, or collision claim.
