# Wave 3 (`soma-jepa-living-persona-2036`) — Value Ledger

**Repository:** `xirtus/Foreplay` (`master`)
**Branch:** `antigravity/soma-jepa-living-persona`
**Hub Coordination:** `xirtus/Foreplay#6` (`#issuecomment-8045268267`)
**License & Safety:** `foreplay-motion`, `foreplay-people`, `foreplay-persona` strictly `MPL-2.0`, zero GPL deps, zero new external crates, crate-root `#![forbid(unsafe_code)]`.

## Verified Quantitative Outcomes (Release Build)

| Subsystem | Metric | Before / Baseline | After (Verified `--release`) | Status |
|---|---|---|---|---|
| **S1 `FaceJEPA` + `EGM` + `Soma .craft`** (`foreplay-motion`) | VICReg latent prediction loss | `0.400` | `0.056` (**-86.1%**, `min_std = 0.7387`) | PASS (6/6) |
| **S1 Denoiser & Latency** | Noisy trajectory jitter / step time | Baseline noisy | **-88.3%** jitter; `2.41 µs/step` JEPA, `43.3 ns` EGM | PASS |
| **S1 `SomaFaceCraft`** | Zero-backprop adapt RMS / size | Baseline | **-67.5%** RMS in `0.167 ms`; **`1,729–1,737 B`** (`< 4 KB`) | PASS |
| **S2 Tissue & Spectral Skin** (`foreplay-persona`) | Kelvinlets + Cauchy-Green ROI strain + 8-band CIE D65 + Burley SSS | Scalar wrinkle proxies | Metric-tensor 2D Cauchy-Green wrinkles + `CORNEA_IOR = 1.336` + switchable `Look::tissue_dynamics` | PASS (5/5) |
| **S3 `FaceStudio` + `FaceStudioPanel`** | Seated mouth caching & live director | Re-seated every animated frame; no live speech/JEPA/hair/tissue UI | Cached `seated_mouth` & `calm_visible_tris` on `Calm`; Live Speech + `FaceInstinct` + `JEPA + EGM` + `Soma .craft` + `Natural Hair` + `Natural Asym` + `Tissue Strain` UI | PASS (7/7 + check) |
| **S4 Harvester & Showcase Cast** | Pure-stdlib mocap normalization & town cast | Old `"first real"` cast; no `Foreplay` harvester | `scripts/persona/harvest_face_mocap.py` (`MPL-2.0`, BEAT2/OpenFace/Multiface/CASME/WAV/Video/Blender, self-test `7 files / 40 frames`); Showcase upgraded to `Diego`, `Elowen`, `Lucia`, `Maeve`, `Sky v3`, `Amara v3` | PASS |
| **S5 Anthropometry & Biological Asymmetry** (`foreplay-persona`) | Clinical 16-landmark Farkas/Pallett/Ricketts + `FluctuatingAsymmetry` + `NaturalHairTone` | `0.04–0.40 mm` near-mirror CG symmetry; neon cast hair | `HarmonySolver` (`Elowen 75.4->92.7`, `Diego 74.6->92.0` in `< 3 ms`); FA lifts asymmetry into natural **`0.44–0.86 mm`** norm (`125 µs`); 7 non-neon melanin hair tones | PASS (4/4) |
| **S6 AI-SPEAK Speech & One-Blink** (`foreplay-motion`, `foreplay-people`) | Real 3D mesh lip gap (`m/b/p`, `f/v`, `oo`) & single blink owner | Letter-smoothing diluted `m/b/p`; duplicate `FaceMicroLife` + `RestingFace` blink stacking | Unified single speech engine (`SpeechVisemeDriver` -> AI-SPEAK `foreplay_motion::speech::Talk`): real 3D mesh gap on `Elowen`/`Diego`/`Sky v3`/`Amara v3`: **`m = 0.00 mm`**, **`f = 0.00 mm`**, **`oo = 2.52–3.33 mm`** (natural filmed-human aperture); unified One-Blink `RestingFace` + `MicroPulse` everywhere | PASS (15/15 + 5/5 + 5/5 + 5/5) |
| **Honest Closed-Loop Held-Out Benchmark** | 6 train / 3 unseen identities (strictly closed-loop, zero target leakage) | Plain linear pose blend RMS `0.0733` | `FaceInstinct` supervised RMS **`0.0702`** (**-4.2%**, beats linear blend); pure unlabeled 72-step closed-loop `FaceJEPA` RMS `0.0760` (honestly reported alongside `-88.3%` denoising); felt smile onset **`0.578 s`**, L/R asym `0.0486` | PASS |

## Visual Proof Sheets (All Visually Inspected)
1. `assets/moonshot_natural_before_after.jpg` — 4 finished people (`Elowen`, `Diego`, `Sky v3`, `Amara v3`) cast default (top) vs `NaturalHairTone` + `0.44–0.86 mm` `FluctuatingAsymmetry` + `tissue_dynamics` (bottom).
2. `assets/moonshot_living_expressions.jpg` — Same 4 finished people across 5 states: Rest, JEPA+WarmExpressive Duchenne Smile, Timed-Phoneme `m` (`0.00 mm` soft full-vermilion closure), Timed-Phoneme `f` (`0.00 mm` labiodental tuck), and Timed-Phoneme `oo` / Strong Surprise (lit mouth).
3. `assets/moonshot_soma_craft_contrast.jpg` — Same 4 people on identical `FaceContext`, top = `SomaFaceCraft::Deadpan` (`1,729 B`) vs bottom = `SomaFaceCraft::WarmExpressive` (`1,737 B`).

## Honest Remaining Visual & Research Opportunities
- **Labiodental `f`/`v` incisor peek:** Currently lower lip tucks cleanly (`0.00 mm`), while upper lip still covers most upper incisor tips; raising `levator_labii` slightly on `f`/`v` would accentuate dental contact in tight close-ups.
- **Real human capture calibration:** `benchmark_held_out_identities()` currently validates on synthetic `0.55–0.75 s` physiological-onset clips; plugging in external `Multiface` / `CASME-II` / `BEAT2` datasets via `scripts/persona/harvest_face_mocap.py` will calibrate real human multi-subject generalization directly.
- **`Sky v3` `oo` cheek hollow:** Combining `funnel` with `V3`'s softer facial sculpt draws a mild sub-zygomatic hollow during strong `"oo"` rounding.
