# 2026-12-20T19-33-11Z_persona_humanoit_editable_handoff

- **Timestamp:** `2026-12-20T19:33:11Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `/tmp/persona-handoff-verify.twO8P4/handoff_test` (repaired=True)

## Task
Implement and verify a source-preserving Humanoit project to editable Persona handoff on the local cast.

## Context
super-persona, paired local .humanoit archive and GLB, established CharacterDocument verified publication and revision history.

## Trajectory
### Turn 1
**Action:**
```
Inspect project.json and GLB metadata for Andreas, Old Fat Lady and Fat Man; read pinned upstream Humanoit src/head/catalog.js and src/head/rig.js.
```
**Observation:**
```
All three project archives have empty active semantic facial maps. Paired exports each have four gaze morphs. Upstream lookX and lookY use signed directions and directional channels receive magnitudes.
```

### Turn 2
**Action:**
```
Implement crates/super-persona/src/humanoit_handoff.rs and persona-humanoit inspect, publish and verify commands.
```
**Observation:**
```
Preserves original archive and GLB byte-for-byte. Default preserves the posed export. Neutral mode maps compatible authored facial targets and records unsupported or conflicting values separately.
```

### Turn 3
**Action:**
```
rustc compile and run crates/super-persona/tests/humanoit_handoff.rs linked against workspace-built dependencies.
```
**Observation:**
```
One fixture initially lacked a preset or target map and the project reader correctly rejected it. Added a neutral preset to the fixture, then ran all three exact-source tests successfully.
```

### Turn 4
**Action:**
```
Use /tmp/persona-handoff-verify.twO8P4/persona-humanoit publish for real Andreas, Old Fat Lady and Fat Man; move Andreas folder and run persona-humanoit verify; recompute SHA-256 independently in Python.
```
**Observation:**
```
All three published at revision 0 with no source expression overrides. Relocated Andreas reopened. The two preserved source digests matched originals for each of the three projects.
```

## Verifier Notes
3 passed, 0 failed after recompiling exact Rust files. All three real pairs passed publication as additional evidence. Ordinary workspace Cargo remains queued.
