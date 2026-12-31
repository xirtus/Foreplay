# Asset Provenance & License Audit — The Vibe (Project Starlight)

> **Rule (`fpdev`):** Zero binary GLBs are copied into Git until vetted, compressed, and cleared. No provider API keys or hard-coded `/Users/...` paths enter shipped runtime source code.

## Local Source Roster (Audited Offline via `scripts/audit_source_assets.py`)

Source folders live outside this crate and are passed via CLI flags:
- `tekkajem game/public/assets/` (`115` GLBs, `~954.28 MiB` uncompressed)
- `tekkajem procedural models/` (`~35 MiB` procedural GLBs)
- External intake staging (e.g. `Meshy_AI_Crimson_Sasquatch_20261231_animate.glb`, `48.43 MiB` uncompressed)

### License & Attribution Requirements
- **`weapons/twin-blades-of-the-moon.glb`** — **THunter, CC-BY-4.0**. Retain `NOTICE.txt` and credit in game credits & shipped package.
- **Meshy character/vehicle/ship exports** (`characters/*.glb`, `space/*.glb`, `space-cast/*.glb`, `launch/*.glb`, `vehicles/*.glb`, plus `Meshy_AI_Crimson_Sasquatch_20261231_animate.glb`) — Retain source SHA-256 hashes, authoring tool provenance, and verify commercial redistribution terms before public release.
- **Botanical GLBs** (`vegetation/*.glb`) — Retain original Poly Haven / source notices; supplement with native `foreplay-flora` procedural species library.
- **Wildlife GLBs** (`wildlife/*.glb` + `wildlife/real/*.glb`) — **28 stylized + 21 real species** ready to populate **Ahto Pacific**, **Waldaria**, **Coral Crown**, and **Earth**.
- **Instinct Motion Packs (`instinct-packs/rosebud-*`)** — Local `rosebud-test` / `rosebud-aux-test` `.fipack` manifests are flagged `"license": "private", "has_private_sources": true`. Use **only** for local prototyping; ship-ready `.fipack` animations must be trained from open-licensed BVH sources (Bandai Namco, LAFAN1, CMU) or original studio captures.

---

## Verified Character Rig Intake (Measured via `foreplay_assets::load_glb_or_gltf_bytes`)

Verification command (pass local GLB paths via CLI args; never hard-code paths in `.rs`):
```sh
cargo run --release --example inspect_sasquatch -- <sasquatch.glb> <mutan.glb> <jem.glb>
```

### Newly Audited Hero Intake: Bramble / Waldaria Sasquatch
- **Source File:** `Meshy_AI_Crimson_Sasquatch_20261231_animate.glb`
- **SHA-256:** `f50a16d35226b1edfd1bdf93080b29210cb50871e724ed37432946c2ec3666cd`
- **Authoring Tool / Generator:** Meshy AI export via `Khronos glTF Blender I/O v4.5.51`
- **File Size:** `50,780,952` bytes (`48.43 MiB`) — **needs BC7/ASTC/KTX2 + LOD cook before shipping** (currently embeds 3 uncompressed `image/png` textures)
- **Geometry:** `1` mesh, `1` primitive, **`35,385` vertices**, **`54,164` triangles**, **100% skinned (`35,385/35,385`)**
- **Materials / Textures:** `1` material (`BPY_PBRSource`, `metallic=1.00`, `roughness=1.00`, `Opaque`), `3` textures, `3` embedded `image/png` images
- **Bounds & Scale (Local == World; clean `1.0x` meter scale):**
  - `min = (-1.0286, 0.0000, -0.2631)` m, `max = (1.0286, 2.0200, 0.2631)` m
  - **Height (`Y`):** `2.0200 m` (**1.19×** `jem.glb`, **2.46×** `mutan.glb` local height)
  - **Width (`X`, T-pose wingspan):** `2.0572 m` | **Depth (`Z`):** `0.5263 m`
  - **Ground Offset (`min_y`):** `+0.0000 m` (feet sit flush on `y = 0`)
- **Facing Orientation:** **`+Z` (glTF/Mixamo standard forward)**, `yaw_from_+Z = -1.0°` (toe vector `(-0.018, 0.000, 1.000)` agrees with shoulder-cross-Y `(0.000, 0.000, 1.000)` within `1.0°`)
- **Skeleton & Retargeting Compatibility:**
  - `1` skin (`Armature`), **`28` joints**, `28` inverse-bind matrices
  - **Rig Dialect:** `RigDialect::Ue5Mannequin` (`pelvis`, `spine_01..03`, `neck_01`, `head`, `clavicle_l/r`, `upperarm_l/r`, `lowerarm_l/r`, `hand_l/r`, `thigh_l/r`, `calf_l/r`, `foot_l/r`, `ball_l/r`, plus 6 leaf end-tip helpers: `head_end`, `headfront`, `middle_03_l_end`, `middle_03_r_end`, `ball_l_end`, `ball_r_end`)
  - **Canonical Retarget Coverage:** **`22/22` core body joints** mapped via `foreplay_assets::resolve_canonical_bone(..., RigDialect::Ue5Mannequin)` (`22/28` total joints; only the 6 leaf tip helpers are unmapped)
  - **Instinct `BipedCore` Coverage:** **`6/6` canonical-bridged** (`Pelvis`/`Hips`, `Head`, `LeftHand`, `RightHand`, `LeftFoot`, `RightFoot`) via `OwnSkinRetargeter` *(raw string matching against `mixamorig:*` is only `2/24` because of UE5 naming — always route through `OwnSkinRetargeter` / `RigDialect::Ue5Mannequin`, never raw Mixamo string lookup!)*
- **Embedded Animation Clips (`2`):**
  - `Running`: `0.633s`, `56` tracks, `20` keys/track (`1,120` keys)
  - `Walking`: `1.033s`, `56` tracks, `32` keys/track (`1,792` keys)
- **Intake Verdict:** **APPROVED FOR INTAKE** (after KTX2/LOD cook + `OwnSkinRetargeter` UE5 dialect binding + shared Instinct animation runtime).

### Direct Reference Comparison Table

| Asset | Size (MiB) | Vertices | Triangles | Mats / Tex (Imgs) | Skin Joints | Rig Dialect | Canonical-22 / Instinct-6 | Local H / World H (m) | Ground `min_y` (m) | Facing | Clips |
|---|---:|---:|---:|---|---:|---|---|---|---:|---|---|
| `Meshy_AI_Crimson_Sasquatch_20261231_animate.glb` | 48.43 | 35,385 | 54,164 | 1 / 3 (3 PNG) | 28 | `Ue5Mannequin` | **22/22** / **6/6** | 2.020 / 2.020 | +0.0000 | `+Z` (-1.0°) | `Running` (0.633s), `Walking` (1.033s) |
| `space-cast/mutan.glb` | 16.38 | 30,721 | 30,858 | 1 / 2 (1 PNG) | 23 | `Mixamo` | **22/22** / **6/6** | 0.823 / **0.0082** ⚠️ | -0.0000 | `+Z` (-0.7°) | `Running` (0.633s), `Walking` (1.033s) |
| `characters/jem.glb` | 45.08 | 401,902 | 259,674 | 1 / 2 (2 PNG) | 70 | `Mixamo` | **22/22** / **6/6** | 1.700 / 1.700 | +0.0000 | `+Z` (-18.1° toe / 0° shldr) | `Running` (0.633s), `Walking` (1.033s) |
| `characters/stormer.glb` | 36.61 | 414,089 | 258,381 | 1 / 2 (1 PNG) | 21 | `Mixamo` | **20/22** ⚠️ / **5/6** ⚠️ | 1.691 / **0.0169** ⚠️ | -0.0000 | `+Z` (-0.6°) | `Running` (0.633s), `Walking` (1.033s) |
| `characters/synergy.glb` | 19.72 | 17,601 | 10,376 | 1 / 2 (1 PNG) | 23 | `Mixamo` | **22/22** / **6/6** | 1.725 / **0.0172** ⚠️ | -0.0000 | `+Z` (+0.4°) | `Running` (0.633s), `Walking` (1.033s) |
| `characters/dobrai.glb` | 18.21 | 82,557 | 119,998 | 1 / 3 (3 JPG) | 0 | Static | 0/22 / 0/6 | 1.904 / 1.904 | -0.9528 ⚠️ | n/a | 0 |
| `characters/dobrai-creature.glb` | 3.86 | 50,648 | 67,548 | 1 / 3 (3 JPG) | 237 | Custom (`dobrai_root`) | 1/22 ⚠️ / 1/6 ⚠️ | 1.904 / 1.904 | -0.9528 ⚠️ | undetermined | 0 |
| `props/golden-skimmer.glb` | 0.84 | 21,489 | 24,926 | 8 / 2 (2 PNG) | 0 | Static | n/a | 1.182 (3.42×4.05 m) | -0.6831 | n/a | 0 |

---

### Known Defects Requiring Decision (Do Not Silently Ship)
1. **2-clip ceiling:** All rigged character GLBs (including the new Sasquatch GLB) embed only `Running` (`0.633s`) and `Walking` (`1.033s`) — requires `foreplay-motion` / **Instinct** + `OwnSkinRetargeter` + extracted `SharedAnimRuntime` (and **Genny / Super-Persona** rebuilds for human leads).
2. **`0.01×` world-scale ancestor trap:** Verified on `mutan.glb` (`0.0082 m` world vs `0.8225 m` local), `stormer.glb` (`0.0169 m` vs `1.6910 m`), and `synergy.glb` (`0.0172 m` vs `1.7245 m`). Must normalize `Armature` cm→m scale during cook (`fernbank_cook`-style ancestor scale propagation). `Sasquatch` and `jem.glb` are already clean `1.0×` meters.
3. **`stormer.glb` (`Lyra`):** Confirmed triple defect — source filename flags `problem_innerthigh` deformation, skin is **missing `LeftHand` and `LeftToe`** (`20/22` Canonical, `5/6` Instinct Core), and mesh is bloated (`258,381` tris / `36.61 MiB`). **Fix for 0 credits** by replacing with **Genny / Super-Persona + Hair**!
4. **`synergy.glb` (`Echo-OS`):** Verified `10,376` triangles (needs close-up upgrade; evaluate zero-credit Genny/Persona + holographic shader before spending any Meshy credit).
5. **`dobrai.glb` vs `dobrai-creature.glb`:** `dobrai.glb` is unrigged (`119,998` tris, `min_y = -0.9528 m`); `dobrai-creature.glb` has `237` custom tentacle bones (`dobrai_root`), `0` clips, only `1/22` canonical bones (`Head`), and ungrounded origin (`min_y = -0.9528 m`).
6. **Uncompressed bloat:** `Sasquatch` (`48.43 MiB`), `jem` (`45.08 MiB`, `259,674` tris), `synergy-eye` (`43.85 MiB`), `shana` (`39.05 MiB`), `misfits-van` (`37.56 MiB`), `stormer` (`36.61 MiB`) — cook to LOD DAGs + BC7/ASTC/KTX2 before packaging.
7. **Remaining hero asset gaps:** See [`MESHY_PLAN.md`](./MESHY_PLAN.md) — **zero credits spent** until Andreas approves Tier 1!

---

## Newly Generated & Validated Meshy Hero Assets (Approved Spend = 65 Credits)

### 1. The Platinum Dove — Hero Corvette Exterior (`assets/ships/platinum_dove_exterior.glb`)
- **Meshy Tasks:** Preview `01a2ca6a-8087-7609-a92e-dabc61f3c870` (`meshy-7.5`, 20 cr) → 4K PBR Refine `01a2ca6b-b0f4-7618-ad56-86fad703899f` (`meshy-7`, 4K PBR, 10 cr) — **30 credits total**.
- **SHA-256:** `b4363dd97bf9544780a100175e5224d71fb25485d22cde763da87c828000e659`
- **Verified (`inspect_sasquatch`):** `31,736,668` bytes (`30.27 MiB`), `21,730` verts, **`30,000` triangles**, `1` PBR material / `3` textures (`1` JPEG + `2` PNG, queue BC7/KTX2 cook), normalized bounds `1.903 × 0.502 × 1.408 m` (mount at `15.0×` scale for `28.5 m × 7.5 m × 21.1 m` exterior hull matching the 12-room procedural Ebon-Hawk-inspired interior!).

### 2. Dobrai Boss — Rigged Overlord (`assets/characters/dobrai_boss_ue5.glb`)
- **Meshy Tasks:** T-pose Preview `01a2ca6a-8b20-7557-9780-0c7ddd34682a` (`meshy-7.5`, 20 cr) → 4K PBR Refine `01a2ca6b-ba5b-7212-afb8-4404f0ea698f` (`meshy-7`, 4K PBR, 10 cr) → Rig `01a2ca6c-de2b-72a4-b7a2-ff66ef49a42d` (`ue5_mannequin`, `height_meters = 2.35`, 5 cr) — **35 credits total**.
- **SHA-256:** `8acaaf01e3ff7d928239e45cd7b02eb034ffe2db771db86d31ddec3e0fb59bf7`
- **Verified (`inspect_sasquatch`):** `35,093,408` bytes (`33.47 MiB`), `22,619` verts, **`30,000` triangles**, **100% skinned (`22,619/22,619`)**, **`28` joints (`RigDialect::Ue5Mannequin`)**, **`22/22` canonical body joints**, **`6/6` Instinct Core canonical-bridged**, exact **`2.3500 m`** height (`Local == World`, grounded `min_y = +0.0000 m`), **`+Z` forward (`-0.9°`)** — **APPROVED FOR INTAKE!**
