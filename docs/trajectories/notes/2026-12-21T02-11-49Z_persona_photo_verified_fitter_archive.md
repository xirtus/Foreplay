# 2026-12-21T02-11-49Z_persona_photo_verified_fitter_archive

- **Timestamp:** `2026-12-21T02:11:49Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `persona-wizard-face-fit`
- **Verifier:** `PASS` via `port_mounts/persona-photo-authored-prior/persona-face-fit-verified <pinned GLB> <registered request> <fresh output> && cmp <fresh output> <registered proposal> && git check-ignore port_mounts/persona-photo-authored-prior/persona-face-fit-verified && git diff --check` (repaired=True)

## Task
Make the previously verified calibrated photo fit reproducible without using a stale workspace binary.

## Context
Local Foreplay macOS arm64. Parent independently observed a stale workspace example binary reject corroboration.

## Trajectory
### Turn 1
**Action:**
```
Compare SHA-256 of /tmp/persona-photo-model-gap.J4HSn3/fitter to Verification.json and copy into the ignored study as persona-face-fit-verified without replacing another build.
```
**Observation:**
```
Matched fb7fefbe16a0c6eeaf5056fc9fa0b5d639814f695313ce56995edd04496d21e8. The macOS arm64 archive is outside version control.
```

### Turn 2
**Action:**
```
Update docs to invoke the archive directly and to explicitly freshly compile for a source build. Invoke archived fitter with the original registered request and compare output with cmp.
```
**Observation:**
```
Both runs generated the archived proposal bytes with SHA-256 be19af9bb52af5613174726fb61a020ea5350349a9d43e4d10e210feefc7104e.
```

## Verifier Notes
No shared target binary or original asset was overwritten.
