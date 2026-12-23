# 2026-12-21T02-00-09Z_persona_houdini_supplied_take

- **Timestamp:** `2026-12-21T02:00:09Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `persona-houdini-control-exchange`
- **Verifier:** `PASS` via `python3 -B scripts/verify-persona-preview.py '/Users/xmacbookm5/Projects/persona/preview/Persona Studio Live Preview.app' --take-installed '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb' --baked-take '/tmp/persona-houdini-blink.LhN0dY/Adapter bake.json' --player target/debug/foreplay-player && git diff --check` (repaired=False)

## Task
Advance the Stage 5 Houdini-to-Persona acceptance by verifying the supplied host take path and checking local host availability.

## Context
Foreplay Persona, macOS arm64 signed Editor preview, native Player, read-only host inventory, no rebuild and no third-party account action.

## Trajectory
### Turn 1
**Action:**
```
Inspect docs/persona/houdini-control-exchange.md, scripts/persona_houdini_live.py and scripts/verify-persona-preview.py.
```
**Observation:**
```
The adapter samples HOM and sends local OSC. The existing packaged verifier generated its input internally, separate from the adapter.
```

### Turn 2
**Action:**
```
command -v houdini hython hbatch hconfig hserver sesictrl; find /Applications ~/Applications /opt /usr/local /Users/Shared '/Library/Application Support' -maxdepth 6 for Houdini bundles and launchers; python3 -c 'import importlib.util; print(importlib.util.find_spec("hou"))'.
```
**Observation:**
```
The local install check returned no matching applications or binaries, HFS is unset, and Python found no hou module. Process inventory contained no Houdini process.
```

### Turn 3
**Action:**
```
ssh -o BatchMode=yes -o ConnectTimeout=5 zima sh -s with command -v, a find under /opt and /usr/local, and a Houdini process filter.
```
**Observation:**
```
The Debian endpoint responded. The first probe failed because the remote fish shell parsed shell metacharacters. The retry sent the probe to sh via standard input and returned no Houdini launchers or running processes.
```

### Turn 4
**Action:**
```
Read SideFX HOM references for addEventLoopCallback and evalAtFrame. Add --baked-take to the packaged macOS verifier and document a fresh Houdini two-channel host probe.
```
**Observation:**
```
The verifier checks both values at both authored frames and verifies exact supplied input bytes after the relocated scene is reopened.
```

### Turn 5
**Action:**
```
python3 -B -m unittest -v scripts.test_persona_houdini_live; invoke persona_houdini_live.bake with mocked HOM parameter objects for frames 100 and 101.
```
**Observation:**
```
All three existing tests passed. The exported input has SHA-256 2a0d85a587b3718d9e49b7804ada7d5076a7c2f2f36efec1164e8ecbf69f4a57.
```

### Turn 6
**Action:**
```
python3 -B scripts/verify-persona-preview.py '/Users/xmacbookm5/Projects/persona/preview/Persona Studio Live Preview.app' --take-installed '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb' --baked-take '/tmp/persona-houdini-blink.LhN0dY/Adapter bake.json' --player target/debug/foreplay-player
```
**Observation:**
```
Fresh signed Editor opened the supplied take, checked both frames, recorded OSC left 0.625 with right 0.25, and reopened the relocated scene with the source unchanged. Player ran five ticks and rejected a modified take.
```

### Turn 7
**Action:**
```
Assert native receipt fields, input digest, input unchanged, values, relocated round trip and tamper rejection. Check CLI argument dependency and run git diff --check.
```
**Observation:**
```
All assertions passed. Durable evidence is available in port_mounts/persona-houdini-baked-take-verification with an explicit mocked HOM provenance record.
```

## Verifier Notes
The verifier passed for the supplied adapter fixture. The actual Houdini UI acceptance still requires an installed licensed host.
