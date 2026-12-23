# 2026-12-20T23-25-03Z_persona_portable_linux_roundtrip_command

- **Timestamp:** `2026-12-20T23:25:03Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `persona-native-export`
- **Verifier:** `PASS` via `python3 -B /mnt/persona-source/scripts/package-persona-portable.py verify <original archive> --roundtrip-installed --player <native Debian arm64 Player>, under unshare -Urn with only lo and Xvfb/Mesa Vulkan` (repaired=True)

## Task
Make native portable installer export, recovery, and Player acceptance runnable as one repeatable command.

## Context
Archived real Persona Studio Linux ARM64 preview; local Debian 13 aarch64, Xvfb, Vulkan llvmpipe, isolated loopback-only runtime; no native Windows claim.

## Trajectory
### Turn 1
**Action:**
```
Read the existing portable archive verifier and the earlier Linux receipt
```
**Observation:**
```
The shipped CLI verified layout and first editing. Export, relocation, missing-file recovery and Player playback were verified earlier with a run-specific script.
```

### Turn 2
**Action:**
```
Edit package-persona-portable.py and verify-persona-preview.py
```
**Observation:**
```
A reusable installed round-trip now boots from the extracted launcher, exercises MCP and OSC, exports and moves the committed scene, restores a missing exact source, and optionally runs the target-native Player. Existing structural, startup, and edit flags still use their earlier entry points.
```

### Turn 3
**Action:**
```
Run portable structural verify locally and start the previously validated Debian 13 arm64 Lima guest
```
**Observation:**
```
The Linux archive manifest, binary architecture, attribution and exact MHR digest matched on macOS. The existing VM started without rebuilding or installing new guest dependencies.
```

### Turn 4
**Action:**
```
python3 -B /mnt/persona-source/scripts/package-persona-portable.py verify <original archive> --roundtrip-installed --player <native Debian arm64 Player>, under unshare -Urn with only lo and Xvfb/Mesa Vulkan
```
**Observation:**
```
The first end-to-end native run passed. A stricter rerun saw a 60-second software-Vulkan startup timeout under concurrent compile load. No edit began during that failed attempt.
```

### Turn 5
**Action:**
```
Allow 150 seconds for the new round-trip smoke to warm the software renderer before sending the first edit; rerun with strict Player receipt parsing
```
**Observation:**
```
The final native run passed. It preserved blink 0.25, moved and reopened the scene, rejected a missing referenced GLB, recovered the exact SHA-256 source and ran three native Player ticks with one control, skin and clip. The namespace contained only lo with no default route.
```

### Turn 6
**Action:**
```
Seal the second command receipt and stop the isolated guest
```
**Observation:**
```
The command receipt was copied to the local release Evidence folder. Its SHA-256 is be343d11f6acc693dbd09b8120a053ddf8a0e8e6a13f57ed010eb3309e3daaee. Lima reported Stopped, matching the initial guest state.
```
