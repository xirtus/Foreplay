# 2026-12-20T19-34-20Z_persona_release_preview_gate

- **Timestamp:** `2026-12-20T19:34:20Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona-release`
- **Verifier:** `PASS` via `python3 -B scripts/verify-persona-preview.py "$HOME/Projects/persona/Persona Sandbox Materials Preview.app"` (repaired=False)

## Task
Audit remaining Persona release milestones and implement a reproducible local preview acceptance check.

## Context
Foreplay Editor Persona preview bundles on macOS arm64; local source assets and no release publishing.

## Trajectory
### Turn 1
**Action:**
```
Inspect docs/persona/integration-megawave.md, scripts/package-persona-preview.py, and the local DCC executable inventory.
```
**Observation:**
```
Packaging uses local GLB references and local signing. Blender and the UE 5.9 Mac UnrealEditor-Cmd are available; no Houdini executable appeared in the standard install paths checked.
```

### Turn 2
**Action:**
```
Implement scripts/verify-persona-preview.py and docs/persona/release-evidence.md.
```
**Observation:**
```
Verifier copies the bundle to a fresh folder, checks its signature, executes its packaged Persona MCP handshake, checks six tool contracts, and verifies the optional bundled Polymour CLI.
```

### Turn 3
**Action:**
```
python3 -B scripts/verify-persona-preview.py "$HOME/Projects/persona/Persona Sandbox Preview.app" and the same command with Persona Sandbox Materials Preview.app.
```
**Observation:**
```
Both returned exit 0 with strict signing, MCP tools, executable sculpt CLI, and reachable external GLB asset paths.
```

### Turn 4
**Action:**
```
Append a newline to Info.plist on a disposable copied bundle; run verify-persona-preview.py on the copy.
```
**Observation:**
```
Exit 1. codesign rejected the changed Info.plist.
```

### Turn 5
**Action:**
```
python3 -B scripts/verify-persona-preview.py "$HOME/Projects/persona/Persona Sandbox Materials Preview.app" --live-catalog
```
**Observation:**
```
Exit 1 with connection refused on TCP 17483. There was no matching editor listener at verification time.
```

### Turn 6
**Action:**
```
python3 -B -m unittest -v scripts.test_persona_houdini_live; git diff --check
```
**Observation:**
```
All three local wire and mocked Houdini workflow tests passed. No whitespace errors.
```

## Verifier Notes
Static copied-install and real packaged MCP stdio checks passed. The optional running-app gate was separately verified to fail clearly when no listener was present.
