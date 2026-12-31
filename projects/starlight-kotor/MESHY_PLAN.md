# Disciplined Zero-Waste Meshy Spend Plan — The Vibe (Project Starlight)

> **Spend Ledger:** **65 credits spent** (`platinum_dove_exterior.glb` **30 cr** + `dobrai_boss_ue5.glb` **35 cr**, both completed and validated via `inspect_sasquatch`; **`2,940` credits remaining**). **`STATIC-9` (`T1-2`) and all Tier-2 items remain deferred with 0 additional credits spent until Andreas explicitly approves a line item.** Every asset class that **Genny**, **Super-Persona / Foreplay-Persona + Hair**, **Instinct**, **Foreplay procedural world crates**, or the **115 audited local GLBs + verified Sasquatch GLB** can cover is explicitly excluded from Meshy spend.

---

## 1. Zero-Credit Engine & Existing Roster Coverage (Spend = 0 Credits)

Do **not** spend Meshy/Tripo credits on any of the following categories:

| Domain | Covered Cast / Content | Free Foreplay Authority | Measured / Verified Proof |
|---|---|---|---|
| **All 10 Human Leads + NPC Crowds** | `Star Light / Jem`, `Jennifer`, `Cassidy / Kimber`, `Nadia / Aja`, `Tessa / Shana`, `Vesper / Pizzazz`, `Maren / Roxy`, **`Lyra / Stormer`**, `Quest Cosmonaut / Rio`, `Vane / Andro`, plus planetary townsfolk & Harmonic/Static acolytes | **Genny (`foreplay-people` / `foreplay-anatomy` / `foreplay-drape` / `foreplay-skin`, MPL-2.0)** + **Super-Persona / `foreplay-persona`** + **`PersonaHairGpuPipeline` (`hair`)** | MHR scan space (Apache-2.0) + Blender Studio CC0 sculpted heads, FACS facial muscles + 11 expressions, 16 body presets, ~0.13 ms skinning/person. **Fixes `stormer.glb`'s verified triple defect (`problem_innerthigh` + missing `LeftHand`/`LeftToe` + 36.61 MiB / 258k tri bloat) for FREE!** *(Keep GPL-3.0 `foreplay-physiology`/`genny-tissue` out of MPL-2.0 runtime builds.)* |
| **Animations for ALL Bipeds (incl. Bramble)** | Idle, Walk, Run, Sprint, Combat, Swim, Emotes across all humans, **Bramble the Sasquatch**, `Mutan`, and future `STATIC-9` | **Instinct (`foreplay-motion`, `.fipack` `FPACK02` / `FPINST02`)** + **`foreplay_assets::OwnSkinRetargeter`** + **`SharedAnimRuntime`** *(pure-Rust engine extraction, 0 credits)* | Verified: Bramble's `Ue5Mannequin` 28-joint rig maps **`22/22` core body joints** and **`6/6` Instinct `BipedCore` root/tips** via `OwnSkinRetargeter`. Local `_publish/instinct-packs/rosebud-aux-test` proves the 826-clip (`29,280`-frame, `84`-aux-channel) pipeline works *(note: `rosebud-*` is `license: private` for local dev only — train ship `.fipack` from open BVH datasets: Bandai Namco / LAFAN1 / CMU).* |
| **Bramble / Waldaria Sasquatch Clan** | Companion **Bramble** + Waldaria village elders, warriors, scouts | **Already acquired:** `Meshy_AI_Crimson_Sasquatch_20261231_animate.glb` (`SHA-256: f50a16d3…c666cd`) + material tint/fur roughness/scale/prop swaps | Verified via `inspect_sasquatch`: `54,164` tris, `2.020 m` tall, `+Z` forward (`-1.0°`), grounded (`min_y = 0.000 m`), 100% skinned, `22/22` canonical bones! Zero extra Sasquatch Meshy generations needed. |
| **Planets, Water, Flora, Rocks, Roads, Snow/Sand** | All 17 planets (`Earth`, `Ahto Pacific`, `Helios Dust`, `Waldaria`, `Obsidian Choir`, `Coral Crown`, `Haven Wheel`, etc.) | **Neptune** (oceans/rivers/waterfalls) + **`foreplay-flora`** (trees/canopy + 8 botanical GLBs) + **`foreplay-terrain`** + **Causeway** (roads/bridges) + **RockForge** (cliffs/mesas/canyons) + **`foreplay-snow`** (snow/ice/sand) | Procedural runtime generation across every biome; zero static terrain/rock/tree credit spend. |
| **Wildlife, Vehicles, Instruments, Weapons, Enemy Mechs/Drones** | 49 wildlife species (`28` stylized + `21` real), `jemmobile`, `misfits-van`, `starlight-limo`, `hover-taxi`, `blimp`, `news-copter`, `carrier`, `shuttle`, `pegas`, `golden-armada`, `radam-drone`, `radam-drop-pod`, instruments, `twin-blades-of-the-moon` | **115 audited local GLBs** (`data/asset_audit.json`) + `foreplay-polyamour` procedural kitbash for modular interior walls/decks | Already on disk (`954.28 MiB` raw); cook heavy files (`>25 MiB`) to LOD DAGs + BC7/KTX2 instead of regenerating. |

---

## 2. Tier 1 — Must-Have Meshy Spend (Genuine Uncoverable Hero Assets)

Only **3 hero assets** genuinely cannot be produced by Genny/Persona, procedural world crates, or the existing 115 GLBs — **2 completed & validated (`65` credits spent, `2,940` credits remaining), 1 deferred until approved**:

| # | Asset | Role & Planet | Why Zero-Credit Stack Cannot Cover It | Spec & Verification Status | Actual / Est. Cost |
|---|---|---|---|---|---|
| **T1-1** | **The Platinum Dove** *(Hero Corvette Exterior)* | Player home starship (`res://assets/ships/platinum_dove_exterior.glb`) | Existing `props/golden-skimmer.glb` is verified **`3.42 × 1.18 × 4.05 m`** (`24,926` tris) — a 1-seat skimmer, far too small for a walkable 12-room touring corvette. *(The **12 interior rooms** are built procedurally via `foreplay-polyamour` for **0 credits**!)* | **COMPLETED & VALIDATED** (`inspect_sasquatch`): `30,000` tris, `21,730` verts, 4K PBR (`31.74 MiB`, queue BC7/KTX2 cook), mounted at `15.0×` (`28.5 × 7.5 × 21.1 m`), `SHA-256: b4363dd9…00e659`. | **30 credits spent** *(20 preview + 10 refine)* |
| **T1-2** | **STATIC-9** *(Snarky Black-and-Chrome Roadie/Assassin Droid)* | Core party companion (`companions.2da.tsv: static9`, HK-47 successor on **Helios Dust**) | Human Genny/Persona cannot produce a lean, menacing, matte-black & chrome skeletal assassin-roadie bot. Existing `mutan.glb` (`0.82 m` cute buddy bot) and `pegas.glb` (heavy mech) have completely wrong proportions & vibe. | **DEFERRED UNTIL APPROVED** — Rigged humanoid (`~1.85 m` tall, `+Z` forward, `min_y = 0.0`, UE5 or Mixamo biped rig for `22/22` canonical Instinct retargeting). | **0 spent** *(est. ~30–55 cr when approved)* |
| **T1-3** | **Dobrai Boss** *(Rigged Overlord Upgrade)* | Primary campaign antagonist (`res://assets/characters/dobrai_boss_ue5.glb`) | Legacy `dobrai.glb` is static (`0` skins, `119,998` tris, `min_y = -0.953 m`); `dobrai-creature.glb` has `237` non-humanoid tentacle joints, `0` clips, and `1/22` canonical bones. | **COMPLETED & VALIDATED** (`inspect_sasquatch`): `30,000` tris, 100% skinned (`22,619/22,619`), `28` `Ue5Mannequin` joints, **`22/22` canonical**, **`6/6` Instinct Core**, `2.350 m` grounded (`min_y = +0.000 m`), `+Z` forward (`-0.9°`), `SHA-256: 8acaaf01…59bf7`. | **35 credits spent** *(20 preview + 10 refine + 5 rig)* |

**Tier 1 Actual Spend:** **65 credits spent** (`T1-1` 30 cr + `T1-3` 35 cr) · **`2,940` credits remaining** · `T1-2` (`STATIC-9`) deferred until approved.

---

## 3. Tier 2 — Optional Polish (Defer Until Vertical Slice Ships!)

Do **not** generate any Tier 2 item until Tier 1 is in-engine and playable across Earth, Waldaria, Helios Dust, and Ahto Pacific:

| # | Asset | Role & Planet | Free Fallback First | Why Optional Upgrade May Be Worth It | Est. Meshy Cost* |
|---|---|---|---|---|---|
| **T2-1** | **Echo-OS / Synergy HD** | Holographic ship AI & Mainframe guide | **Try Genny/Persona + `PersonaHairGpuPipeline` + translucent cyan/magenta Fresnel holo-shader FIRST (0 credits!).** Current `synergy.glb` is verified **`10,376` tris** (`0.01×` scale trap) — too faceted for close-up dialogue. | Only spend if a stylized non-human geometric/crystalline retro-synth hologram sculpt is desired over a realistic Persona holo-avatar. | ~30–55 credits *(0 if Persona holo wins)* |
| **T2-2** | **Ahto Pacific Gill-Singers** *(1–2 variants max)* | Sentient amphibious aquatic diplomats/guards (Selkath spiritual successor on **Ahto Pacific**) | Existing 49 wildlife GLBs cover fish/whales/sharks, and Persona covers humans, but neither covers a bipedal sentient amphibious alien. | **1 rigged hero diplomat** (re-tinted/robed across the entire council) + optionally 1 armored reef-guard variant. Export UE5/Mixamo biped rig for Instinct animation sharing. | ~30–55 credits (1 hero) / ~60–110 credits (2 variants) |
| **T2-3** | **M-Series Heavy Utility Chassis** *(Optional)* | Foundry worker bot on **Mutan's Foundry World** | Existing `mutan.glb` (`30,858` tris, `22/22` canonical, `6/6` Instinct Core) already covers Chime-01 + shader-tinted M-Series clones (**0 credits**). | Only generate 1 industrial heavy-chassis sibling if Foundry World needs a second distinct droid silhouette alongside Mutan. | ~30–55 credits |

*\*Credit ranges are conservative Meshy Pro estimates (preview + refine + PBR + optional auto-rig; exact cost must be confirmed via Meshy's live quote before execution).*

---

## 4. Mandatory Intake Verification Gate (Before Any New GLB Enters `assets/`)

Every generated or acquired GLB MUST pass our headless Rust inspector before acceptance or cooking:
```sh
cargo run --release --example inspect_sasquatch -- <candidate.glb>
```
Pass criteria for rigged characters:
1. `foreplay_assets::load_glb_or_gltf_bytes` succeeds with zero errors.
2. `Canonical-22` = **`22/22`** via `OwnSkinRetargeter` (`Mixamo` or `Ue5Mannequin` dialect) and `Instinct Core canonical-bridged` = **`6/6`**.
3. `Size (World)` matches `Size (Local)` (no `0.01×` cm→m scale trap) and `ground_offset(min_y)` ≈ `0.00 m`.
4. `Facing Est.` = **`+Z`** (within ±5° shoulder/toe agreement).
5. Record SHA-256, byte size, triangle count, joint dialect, and license provenance in [`PROVENANCE.md`](./PROVENANCE.md), and queue KTX2/BC7 + LOD cook for any GLB `>10 MiB`.
