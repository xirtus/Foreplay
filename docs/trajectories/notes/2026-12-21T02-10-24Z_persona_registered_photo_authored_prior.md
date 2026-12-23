# 2026-12-21T02-10-24Z_persona_registered_photo_authored_prior

- **Timestamp:** `2026-12-21T02:10:24Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `persona-wizard-face-fit`
- **Verifier:** `PASS` via `/tmp/persona-photo-model-gap.J4HSn3/fitter <registered HSRD source> <registered HSRD request> /tmp/persona-photo-prior-verification.RB3wbh/Registered Proposal.json && cmp <new> <archived proposal> && python3 -B scripts/verify-persona-face-fit.py <exact fitter> <source> /tmp/persona-photo-prior-verification.RB3wbh/perspective --perspective && python3 -B scripts/verify-persona-face-fit.py <exact fitter> <source> /tmp/persona-photo-prior-verification.RB3wbh/orthographic && target/debug/foreplay-player --scene "port_mounts/persona-photo-authored-prior/Relocated Wizard QA/Scene.fscn" --headless --ticks 2 && git diff --check` (repaired=True)

## Task
Advance the native Persona wizard real-photograph fitting gate on the already-staged calibrated HSRD pair.

## Context
Foreplay super-persona face-fit CLI, existing local MHR rig and HSRD-100 by Digital Reality Lab (CC BY 4.0). No remote provider, photo publication or asset modifications.

## Trajectory
### Turn 1
**Action:**
```
Run /tmp/persona-photo-model-gap.J4HSn3/probe.py on the prior calibrated HSRD fixture with its frozen holdouts.
```
**Observation:**
```
The first diagnostic read stripped the first word from already-normalized labels and raised KeyError: 'tip'. The retry used the stored labels and completed.
```

### Turn 2
**Action:**
```
Run and replay probe.py and corrected.py with the existing SciPy environment. Compare both output JSONs byte-for-byte.
```
**Observation:**
```
Seventeen prior-correspondence approaches and nine corrected-correspondence approaches reproduced. Old four-mode RMS was 37.617/40.290 px, 3/4 limits. Fixed registration with all twenty authored modes still had 19/20 limits. Escaping bounds damaged profile holdouts.
```

### Turn 3
**Action:**
```
Correct the middle bridge to vertex 2771 and tip to central vertex 2767 in training only. Refine a shared capture registration and keep physical camera properties and holdouts pinned.
```
**Observation:**
```
The frozen new camera baseline was 18.598/23.119 px over the same three front and four profile holdouts. Six correspondence exclusions remained.
```

### Turn 4
**Action:**
```
Add optional authored_prior_pixels to the Rust fitting request and proposal, check training data rank before the prior, and include its penalty in perspective backtracking.
```
**Observation:**
```
Native prior of 16 px improved unpenalized holdout RMS to 16.876/21.557 px and used 0/8 limits. The unregularized native comparison from the same pinned camera baseline reached 14.553/24.339 px with 4/8 limits.
```

### Turn 5
**Action:**
```
Compile exact modified fitter with python3 /private/tmp/persona-perspective-qa.g2ITE5/build-fitter.py /tmp/persona-photo-model-gap.J4HSn3/fitter and run scripts/verify-persona-face-fit.py with perspective and orthographic fixtures.
```
**Observation:**
```
Both passed. Prior shrank toward the nonzero authored default. Changing only holdout pixels produced identical fitted weights. Negative prior and previous invalid inputs remained rejected.
```

### Turn 6
**Action:**
```
Run direct PersonaWizard API harness wizard.rs in an isolated QA copy, approve fit and assembly separately, and move the folder before native Player startup.
```
**Observation:**
```
Pending fit blocked final assembly at wizard revision 18. Separate fixture approvals published at wizard revision 20; native Player resolved eight controls, original source skin and clip and completed two ticks. Source sha256 is byte-identical.
```

### Turn 7
**Action:**
```
Rerun the fitter, check proposal byte equality with cmp, rerun both synthetic verifiers, open the archived Player scene, and run git diff --check.
```
**Observation:**
```
All commands passed in /tmp/persona-photo-prior-verification.RB3wbh. Verification.json records the source/photo digests and old/new projection errors. Individual mouth points remain visibly off.
```

## Verifier Notes
This is the exact verified fit and scratch portability workflow on one calibrated capture. It does not establish production identity fidelity or paid provider approval. Profile lower-lip residual is 24.92 px and profile corner residual is 28.10 px.
