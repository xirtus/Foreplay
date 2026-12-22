# 2026-12-21T02-34-04Z_persona_sexos_native_portable_reopen

- **Timestamp:** `2026-12-21T02:34:04Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona-platform-release`
- **Verifier:** `PASS` via `Read-only SexFS extraction from the closed QEMU disk plus direct Python assertions on the warm and cold native receipts, three extracted documents, scene pin/controls and byte-identical GLB.` (repaired=False)

## Task
Verify a native SexOS portable character export and cold reopen on a disposable scoped storage grant.

## Context
2026-12-20 SexOS release d405f916 with QEMU offline, private persona-probe program data folder, and this workspace production SuperPersona and Foreplay IR APIs.

## Trajectory
### Turn 1
**Action:**
```
Build the portable probe with crates foreplay-ir, foreplay-persona and super-persona against the native SDK and existing target cache.
```
**Observation:**
```
Optimized x86-64 static PIE compiled and the unmodified release admitted it. It bound the executable to /data/persona-probe.
```

### Turn 2
**Action:**
```
Run scripts/verify-persona-sexos-guest.py with --portable on a disposable offline NVMe image.
```
**Observation:**
```
Real input applied +5 cm and saved revision 2. The native project exporter checked original and earlier revisions, moved the project-relative GLB, rejected its temporary absence, and recovered it.
```

### Turn 3
**Action:**
```
Boot the same NVMe image fresh and inspect the authoritative app log.
```
**Observation:**
```
Cold native open recovered revision 2 with height +5, separate 0.25 document and 0.625 instance controls, and exact source digest. An auxiliary visual zoom attempt stalled independently of persistence.
```

### Turn 4
**Action:**
```
Extract the closed guest disk read-only with the release SDK sexfs_extract.rs and assert source bytes, revision history and scene overrides in Python.
```
**Observation:**
```
Source is byte-identical to the user fixture and the guest seed; revisions 0, 1 and 2 physically exist. The historical reference and Forearm flex remain in scene data.
```

### Turn 5
**Action:**
```
Run existing current SuperPersona show-character, native Editor --persona-export-portable and --persona-source; warm-build native Player and run --scene with the extracted .foreplay.
```
**Observation:**
```
The current CLI and Editor read revision 2 and preserve the source. The old Player binary predates the typed field. The current rebuilt Player accepts the document format and refuses the two-mesh clothed source under its existing single-mesh constraint.
```

## Verifier Notes
The verification covers physical guest filesystem persistence, even if an optional UI screenshot stalls. Desktop Player compound typed-body application and native full Studio remain independent gates.
