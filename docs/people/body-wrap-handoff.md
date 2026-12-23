# Body/wrap handoff — 2026-12-23 01:59

- Branch `codex/genny-body-shape` is merged with `4b67bbd9` (`e37adf1c`); no work is pushed.
- Committed `f76778e1` installed the sculpted-body fit + 8/6-pass wrap presets and the `body-wrap-baseline.md` gate.
- That committed preset snapshot uses the pre-face `metrics6`/`metrics4` fits plus the branch face lines; its scoreboard was measured before the face fields were applied.
- After adding the branch faces (`--face-from`), 8 wrap passes gave: Vicky 0.99281 mean / 0.99019 min; Mandy 0.99380 / 0.99138; Nicole 0.99375 / 0.99004; Jason 0.99478 / 0.99350; James 0.99527 / 0.99432; Halloween 0.99486 / 0.99389 (mean over 7 views; including 30/60/120/150 held-out).
- Then `keep_head` (new `WrapOptions`) was added; one 8-pass Vicky run gave mean 0.98989 / min 0.98633 (head silhouette no longer wraps). The other five 8-pass keep-head runs finished but were not measured before stop. Re-run metrics from `genny-body-fitting/wrap3/*/metrics8k/`.
- `body_wrap_metrics` now takes `--passes N`, `--face-from PRESET.fpbody`, `--keep-head`; `body_wrap_check` confirms `BodyPreset::load` + `.fpwrap` gives 18,439 offsets, same rest skin twice, face=true.
- Gallery is current for the pre-face 6/4-pass preset snapshot only; it must be rerendered after installing the 8f/keep-head `.fpbody`+`.fpwrap` files.
- Blockers: the fit is not process-deterministic; pelvic anchoring and non-rest deformation/breast-detail gates were NOT measured (handoff to Claude).
