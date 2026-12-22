# G6-1 — per-surface / per-channel readout for the Round-49 partial matrix (round 52)

**Verdict: G6-1 still FAIL.** The 12-cell matrix is a truthful **PARTIAL**
board; the readout below is now explicit at material/channel level, but
several surfaces have no real material or missing channels. Per G6-1,
"unresolved/partial is visible and disqualifies a final board".
Machine-readable: [g6-1-surface-readout-probe.json](g6-1-surface-readout-probe.json);
board/readout: [g6-1-partial-matrix.md](g6-1-partial-matrix.md).

Audit is **declaration-level** (GLB JSON: materials → textures → embedded PNG
dimensions), not a GPU readback.

## Asset totals

8 materials · 12 textures · 12 images, all 12 embedded (no URIs) · no
`extensionsUsed` · 3 clips. Head has 7 primitives:
`head_lod0_mesh`, **`teeth_lod0_mesh` (no material)**, `eyeLeft_lod0_mesh`,
`eyeRight_lod0_mesh`, **`cartilage_lod0_mesh` (no material)**,
`eyeEdge_lod0_mesh`, `eyeshell_lod0_mesh`; plus `body_lod0_mesh`, top
(`Tina • vivi tt101`, ChaosClothAsset_0), shorts (`Tina • ARCJ Shorts Black
Denim`, ChaosClothAsset_1).

## Per-surface status

| surface | material | base colour | normal | metal/rough | AO / emissive | status |
| --- | --- | --- | --- | --- | --- | --- |
| head/skin | `head_lod0_mesh` #0 | tex 0 (4096²) | ✗ | ✗ (metal 0, rough .65 const) | ✗/✗ | **PARTIAL** |
| eyes left/right | `eyeLeft` #2 / `eyeRight` #3 | tex 2 / 3 (2048²) | ✗ | ✗ (metal 0, rough .22 const) | ✗/✗ | **PARTIAL** (personaEye) |
| eyeEdge | #4 | tex 5 (512²) | tex 6 (512²) | tex 4 (1×1), metal 1.0, rough .22 | ✗/✗ | channels + BLEND |
| eyeshell | #5 | tex 7 (512²) | ✗ | tex 4 (1×1), metal 0, rough .9 | ✗/✗ | BLEND; no normal |
| **teeth** | **NONE** (`teeth_lod0_mesh`) | — | — | — | — | **UNRESOLVED: fallback preview material** |
| cartilage | NONE (`cartilage_lod0_mesh`) | — | — | — | — | **UNRESOLVED: fallback preview material** |
| body | `body_lod0_mesh` #1 | tex 1 (4096²) | ✗ | ✗ (metal 0, rough .65 const) | ✗/✗ | **PARTIAL** |
| top | `Tina • vivi tt101` #6 | **baseColorFactor only (no texture)** | tex 8 (2048²) | ✗ (metal 0, rough 1) | ✗/✗ | **PARTIAL**, doubleSided |
| shorts | `Tina • ARCJ Shorts Black Denim` #7 | tex 9 (4096²) | tex 10 (4096²) | tex 11 (4096²), metal 0, rough 1 | ✗/✗ | channels, doubleSided |
| groom | authored groom (not PBR) | — | — | — | — | 68,005 curves, subdiv2; own hair look (melanin .93, redness .60, rough .55/.75, dual 2.25); not a texture-channel audit |

Texture-channel summary: baseColorTexture present in **6/8** materials (missing
top); normalTexture **3/8** (eyeEdge, top, shorts); metallicRoughnessTexture
**3/8** (eyeEdge, eyeshell, shorts); occlusionTexture **0/8**; emissiveTexture
**0/8**; **2 primitives have material=None**.

## Explicit unresolved list

1. `teeth_lod0_mesh` and `cartilage_lod0_mesh` primitives have **no material
   assignment** → fallback preview material; no real PBR/texture readout.
2. head/skin and body: baseColor only; **no normal, no metallic-roughness
   texture, no AO, no emissive**; roughness is the constant 0.65 factor.
3. eyeLeft/eyeRight: baseColor only + constant roughness 0.22; eyeshell has no
   normal texture.
4. top: no baseColorTexture (dark baseColorFactor only), no MR texture.
5. shorts: no occlusion/emissive texture.
6. No occlusion or emissive texture on any material; no `extensionsUsed`.
7. Groom is a separate authored pipeline (not PBR channels) — its own look
   values recorded but not a material-channel audit.
8. G4-4 still FAIL (skin/eye/teeth authored channel consumption incomplete);
   G5 cloth simulation/intersection evidence still missing.
9. Audit is declaration-level; no GPU/rendered-channel readback.
10. three-quarter is Studio 18° yaw/4° pitch only (no 45° token).

## Remaining to pass G6-1

- Real materials (textures/channels) for teeth and cartilage instead of
  fallback; close the missing channel gaps (or an accepted authority must
  permit the explicit limitations — current G6 text says unresolved is
  disqualifying).
- A complete per-channel texture audit backed by resolved final surfaces
  (and G4-4 authored channel evidence; G5 cloth evidence).
- A final, complete, truthful fixed-rig board with the complete resolution
  readout. **No G6-1 pass now; no G6 candidate.**
