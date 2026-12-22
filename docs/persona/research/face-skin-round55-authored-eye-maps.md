# Round 55 — local authored eye maps: basecolor + normal wiring (G4-4)

**Status: authored eye maps exist, validate, and are now wired as a local-only
tile; old eye-band-v2 sclera count collapses, so no gate-pass claim and no
G4-4 promotion.** This supersedes the earlier "no authored iris/eye map"
statement for **colour** and **normal**. SRMF/roughness/metal/fuzz eye maps
still do not exist.

## Provenance / rights

Inspection source: `/Users/xmacbookm5/Projects/persona/metahuman/MC Tina -
Persona Official DCC Eye Bake/README.md` and
`.../MC Tina - Persona Iris006 Eye Study/README.md`. Both READMEs say the
maps are **local, licensed-installation exports; keep Unreal-generated maps
and commercial character derivatives local**. The DCC README calls the two
2048 maps the **UE 5.9 Creator DCC Texture Graph evaluated on Tina's actual
left and right eye materials**; the Iris006 study says its raw folder was
exported from the local licensed MetaHuman installation and is a review
approximation. This round is **local validation only**: no map is committed,
no redistributable claim. Four local copies for the diagnostic live only in
git-ignored `port_mounts/persona-mc-tina-visual-board/face-refinement/
round55-eye-inputs/` and are not release assets.

`scripts/ue_persona_eye_bake_src/PersonaEyeBake.cpp` confirms the official
maps are the `Out_BaseColor` of `TGI_Eye_Sclera_sRGB` from the actual
`eyeLeft_shader_shader` / `eyeRight_shader_shader` material slots.

## Verified hashes / dimensions

All hashes below were recomputed from the files and match the two supplied
receipts (`Eye Material Receipt.json`, `Source Adaptation.json`). DCC bake:

| file | bytes | dims | sha-256 |
| --- | ---: | --- | --- |
| Engine Eye Maps / Eye Left - Authored Base Color.png | 2,498,976 | 2048² RGBA | `f1d8a0573d17e43079e0e88295dffb461b8f013366bfe277b4562a2ab572cfe1` |
| Engine Eye Maps / Eye Right - Authored Base Color.png | 2,499,881 | 2048² RGBA | `e31d36228604f8bd7767b17c512c54dddbc458a27ab7827948d9bb7df13d5e6d` |

Iris006 study raw (all match `Source Adaptation.json`):

| file | dims | sha-256 |
| --- | --- | --- |
| T_EyeSclera_N.png | 2048² | `b3c7cbcb0af72093db3c4ffc8433d79d6278fe180eeaa02370d612e41da14b12` |
| T_Iris_F_N.png | 1024² | `b0eda72c35f84339b095a2ff64135b5afcf31902037c38dd8bc140fd0dbf6503` |
| T_Iris_F_M.png | 1024² | `53f47747410353593293ada04bc1dfde60b6fb3269929bc9be7021a0a2bff14d` |
| T_EyeSclera_D.png | 2048² | `95ac6b130115755c617b6bba477c17d25f6481d229e8bd271d43a768049749ac` |
| T_iris_color_picker.png | 512×256 | `ac3cd7a89f3f4ed65d77d2ef7d971803879972ca474e30ec8080531ca9230204` |
| T_EyeEdge_Masks.png | 1024² | `c821cab99e5c3a155c1032b3a154fcbc1753772d9c7cdbb015d8fa8fbad64acb` |
| T_Eye_N.png | 512² | `03ea6aa2d1d8762bddb090a54d133274e8625afb7542c356cbac6e48cfaad16f` |
| T_lacrimal_N.png | 1024² | `1483e2ab01639496f10989aa5618bd62cfd793d8f5eea8cf65ef9fecb5b3ec87` |
| tear_normal.png | 1024² | `959738f64df7a74cd64047bc8ca18014614b766110bad2dccdb4cfe93c6fd3f3` |

Re-ran the supplied `adapt_eye_sources.py` into `/tmp/iris006_stage` only;
the resulting 1024² adapted eye normals match `Eye Material Receipt.json`:
`bacd7d5ab8159994652a1ba1d4dd0f959d6e31f3e010d6a1b428a9e80bc8e243`
for both left and right (adapted basecolors `77d2eb62…` are superseded by the
official 2048 bake and not used as the final colour).

## What was wired (Round 55)

- **Base colour** — `eye_submesh()` now accepts per-eye albedo and normal.
  The `eye-refined-v55-authored-bake(-normal)` tiles pass the real left/right
  2048² `Engine Eye Maps` as `albedo_rgba`; the existing eye pass samples
  `t_eye_albedo`, so the actual authored colour/iris/sclera replaces the
  procedural fallback mixture (80 % textured path). `T_Gray_Eyes_D` is no
  longer relevant to this tile.
- **Normal** — `PersonaEyeGpuPass` gained optional `@binding(5) t_eye_normal`
  (`Rgba8Unorm`; `normal_rgba` view already existed in the dispatch). The
  dispatch passes it only when the submesh has a normal map. WGSL samples at
  the same refracted `tex_uv`, converts RGB→unit tangent XY, and perturbs
  `n_cornea_local`/world + `n_surf`; old tiles have strength 0 (byte
  identical). Round-55 tiles use `eye_normal_strength = 0.35`; this is an
  owned normal-strength diagnostic (there is no authored strength field).
- New `PersonaEyeLookOverride.eye_normal_strength` (default 0) transports the
  strength; all old literal sites get 0.0.
- `T_Iris_F_M` (R mask A/G mask B/B mask C) and `T_iris_color_picker` are
  source inputs for the supplied approximation script; final colour comes
  from the official DCC bake, so they are **not** sampled a second time.
  `T_EyeEdge_Masks`, `T_lacrimal_N`, `tear_normal`, `T_Eye_N` belong to
  eye-edge/lacrimal/other layers and are not bound to the eye sphere this
  round. `T_EyeSclera_D` is likewise superseded by the DCC colour bake.

## Numeric before/after receipt (1280 neutral tile)

| metric | v40 authored numeric iris (no map) | v55 + authored basecolor | v55 + adapted normal |
| --- | ---: | ---: | ---: |
| eye-band-v2 lit-right | 140 | **5** | 5 |
| eye-band-v2 shadow-left | 29 | **1** | 1 |
| lid mean / frac<60 | 18.3 / 1.00 | 18.3 / 1.00 | 18.3 / 1.00 |
| catchlight peak sum @(764,523) | 606 | 606 | 606 |
| eye-band sclera-like n / mean RGB | 169 / (108.4,100.0,98.1) | **6 / (162.0,152.5,149.5)** | 6 / (160.0,150.5,147.5) |
| band mean RGB | 39.0 | 39.1 | 39.1 |
| HF cheek / forehead | 4.50 / 8.26 | 4.50 / 8.26 | 4.50 / 8.26 |
| iris-detail ROI HF lit / shadow | 7.27 / 6.82 | 8.02 / 7.35 | 8.04 / 7.35 |

- **Gate result:** lid and catchlight still meet gates, **but the old
  `sclera-like` gate collapses 169→6 (lit 140→5, shadow 29→1)** once the
  authored pink/veined sclera map replaces the calibrated low-chroma
  procedural sclera. That is a real gate delta; the old sclera-like
  classifier implicitly assumes the old cool-white procedural tint. Do not
  promote v55 on eye-band-v2; this needs a new matched-camera/UE colour
  threshold, not a fabricated desaturation of the authored map.
- Diff v40→v55-base: **2,090 px >6**, max 141, mean 16.97, bbox
  (470,526)-(801,558) (both eyes only). v38-cal→v55-base: 2,116 px, max 190.
  before→v55-base: 248,592 px (15.17 %), mean 5.639, max 165.
- **Normal channel is wired but almost invisible in this metric**: v55-base
  → v55-normal is **1 px >6** (max 35 at (766,523)); the adapted normal's
  xy std is only ~4/255 after the source script's 0.30 iris blend, so
  strength 0.35 yields a sub-threshold shading change. (A 1.0-strength retry
  was not completed: concurrent unrelated `nanite_cluster_gpu.rs` compile
  break; reverted to the measured 0.35.) Basecolour is the dominant change.

## Remaining exact gaps (still blocking G4-4)

1. **No authored eye SRMF, roughness, metallic or fuzz map** in either local
   source; the eye pass still has only analytic cornea/sclera specular and no
   roughness channel. No supplied-channel receipt for those channels exists.
2. Normal is an **approximation** derived by `adapt_eye_sources.py` from raw
   `T_EyeSclera_N` + `T_Iris_F_N` (0.30 mix) with the authored UV
   normalization; no direction/orientation ground truth was checked and its
   measured effect is 1 px. A UE-baked eye normal map (if ever produced) is
   the proper input.
3. The local maps are licensed commercial-character derivatives, **local
   validation only**; they cannot be bundled/committed and therefore do not
   themselves satisfy a distributable release receipt.
4. Old `eye-band-v2` sclera gate is not met with authored colour; needs a
   re-based matched UE colour measurement. No G4-4 pass, no candidate
   promotion.

## Outputs (git-ignored board dir) and tests

New: `face-refinement-eye-refined-v55-authored-bake.png` 809,518 B
`d992acc6e12f91ff89b31315bc7198c44ad7527444f50a80e6a65169a5e9a7c8`;
`...-v55-authored-bake-normal.png` 809,543 B
`66918f1ca453fffa003a93c1c4f82c1c332944fd70e0d8d2af11519953bcc305`;
`face-refinement-eye-v55-authored-eye-board.png` 825,897 B
`ad766a4b7ccdb297207be0c6db4808dd65fbf58c966f5ce6248cf02593f041bf` (UE |
v40 | v55-base | v55-normal);
`face-refinement-eye-v55-authored-eye-ablation-board.png` 582,484 B
`ebb4a594eb8963f7cc95a2b77f4fda61505e693fb835d5b8af3a433f026168bf`
(v40 | v55-base | v55-normal);
`face-refinement-eye-v55-authored-eye-zoom.png` 1,520,366 B
`d88882539df8990a1770ee76ba03d1fa4d62878be9799624617f445411cd107d`
(UE | v18 | v40 | v55-normal). Log `face-refinement-round55-run.log`.

Prior hashes stayed: v18 `0519d80b…`, v40 `ed9d11fa…`, v38-cal `1a9dd35e…`.
Example tests not run after the final tiny strength revert; before that the
Round-40 suite was 13 passed. Core unit tests from the earlier rounds not
re-run. Do not treat this as a gate audit.
