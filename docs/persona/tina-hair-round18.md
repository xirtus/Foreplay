# Round 18 — validate the H06 shadow fill beyond MessyWavy

**Round 19 follow-up:** added a chroma-retention knob (`shadow_chroma`); fill 6 / chroma 0.5 clears the guards on all three styles (but not a clean look win), and the H06 volume path is wired into Player behind an env. See [tina-hair-round19.md](tina-hair-round19.md).

**Verdict: fill 3.0 is NOT a general fix.** It passes on MessyWavy (Round 17)
but breaks the bun styles: spec ratio rises on both and a\* overshoots the UE
target. Keep H06 **opt-in and MessyWavy-tuned**; do not enable it by default on
other styles. Player has no voxel-grid path yet (§3).

Metrics: [hair-round18-metrics.json](research/hair-round18-metrics.json).
Boards: [buns](../../port_mounts/persona-mc-tina-hair-round18/pinned-hair-r18-h06-buns-board.png)
(1024², top High no-shadow | H06 fill3; bottom Low no-shadow | H06 fill3),
[High Bun 3-way](../../port_mounts/persona-mc-tina-hair-round18/pinned-hair-r18-highbun-h06-3way-board.png)
(1536×512, no-shadow | old H06 | H06 fill3).

---

## 1. Bun measurements (same 512² camera/baselines as Round 16)

High Bun / Low Bun: original coiled-bun variants, 24,576 curves each
(`AUTHORED_GROOM_ALL_CURVES`), ROUND15 look. References = Round-16 no-shadow.

| metric | High no-shadow | High H06 fill0 | High H06 fill3 | Low no-shadow | Low H06 fill0 | Low H06 fill3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spec p95/p50 | 4.759 | 16.124 | **6.965** (+46 %) | 6.013 | 8.547 | **7.161** (+19 %) |
| mean a* | 14.745 | 8.145 | **20.021** | 15.153 | 11.728 | **17.461** |
| chroma | 19.680 | 11.434 | 26.075 | 20.714 | 16.436 | 23.496 |
| L* | 20.378 | 12.686 | 18.407 | 22.208 | 18.282 | 21.114 |
| hair_mask_px | 29,098 | 29,099 | 29,099 | 17,650 | 17,650 | 17,650 |

- Old H06 (fill 0) is catastrophic on buns (spec 4.76→16.12 High, 6.01→8.55 Low).
- Fill 3.0 recovers brightness but does **not** clear the buns' (much lower)
  baseline spec ratio on either style, and pushes a\* to 20.0 / 17.5 — well
  past the UE ROI a\* (15.36). So it is MessyWavy-tuned, not safe generally.
- Even raising fill further only trades one guard for another: High fill 4 →
  spec 5.37, a\* 22.36; fill 5 → spec 4.41 (finally ≤ 4.759) but a\* 24.29,
  chroma 32.55; fill 6 → spec 3.78, a\* 25.96; fill 8 → spec 3.02, a\* 28.64.
  There is no small fill that is both spec-safe and chroma-sane for buns.
- Hairline: the wavy-specific arc is 0/97 on buns (as Round 16); the centre-
  column hairline boundary stays y=144 (unchanged by H06).

**Why:** the bun PGDRAW tints are already warm ((.2389,.1037,.0408) vs wavy
grey .4413). The fill multiplies `base_albedo`, so on the bun's saturated
albedo the same fill adds much more chroma and lifts spec counts. A generalised
H06 would need the fill normalised to the source tint/albedo (e.g. scale by a
chroma or luminance reference, or auto-limit to the UE chroma target) — not
solved this round. Do not apply fill 3.0 outside MessyWavy.

## 2. Does H06 (fill 3.0) bring MessyWavy closer to UE? (directional only)

Directional hand-box hair ROI on the Round-9 640 px tile (not segmented):
UE (19.38, 15.36, 16.97); Round 15 (21.11, 10.74, 13.10); H06 fill3 (21.91,
**13.52**, **16.77**). Mean a\* 11.70→13.81 → ROI a\* 10.74→13.52 closes ~60 % of
the a\* gap (remaining 1.84); b\* 16.77 now ≈ UE 16.97; chroma 23.69 slightly
above UE 22.89. L\* 23.42 is still brighter than UE 19.38 (and slightly softer
contrast); the ROI L moves 21.11→21.91 (further). So: chroma/a\* gap largely
closed, lightness gap remains, and the UE compare is still a rough camera-only
ROI — no parity claim. The per-style result also means this is not a
style-general claim.

## 3. What it takes to bring H06 to the Player runtime

Player's unified authored-groom pass (`unified_pipeline/authored_grooms.rs`,
`AuthoredGroomPass::stage`) does **not** upload a density grid today: it builds
a 4×4×4 zero-density placeholder `HairVolumeVoxelGrid` for `from_params` and
never calls `pass.upload_voxel_grid`, and `UnifiedAuthoredGroomDraw` has no
voxel field (only segments/bounds/radii/look). So Player effectively has
transmittance 1 and cannot self-shadow. To bring H06 across, need:

1. `PortableGroom::draw` (after the world transform) → build
   `HairVolumeVoxelGrid::from_strands(&posed_world_strands, [32,32,32], 0.016,
   2.0, 0.0)` (same params as Studio) and cache it with pose (PreparedGroom
   already caches by transform + scalp positions).
2. Carry `Option<HairVolumeVoxelGrid>` on `UnifiedAuthoredGroomDraw`; in
   `AuthoredGroomPass::stage` call `pass.upload_voxel_grid(device, queue,
   &grid, direction)` on upload/pose change (PersonaHeroStrandPass has this),
   pass the real grid to `from_params`, and set
   `uniforms.shadow_energy = [1.0, fill, 0, 0]` (default [1,0,0,0] keeps the
   current Player output byte-identical).
3. Opt-in Player switch (env e.g. `FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1`),
   fill 3.0 only for the MessyWavy path (buns are not safe at 3.0 — §1),
   plus a Player-side measure (same metrics example on Player neutral PNG).
Cost: 32³ volume build ~2.3 s at 68,005 curves in Studio (bun 24,576: 1.2 s),
per pose; grid texture 32³×4×f16 ≈ 262 KB. Not implemented this round.

## 4. Artefacts / tests

- No production code change this round (validation + report only). Existing
  ROUND15 default (`d21635aa…`) and opt-in H06 (`--hair-self-shadow`, 2a9c2554…)
  are unchanged. All prior tests still pass (checked in Round 17).
- `port_mounts/persona-mc-tina-hair-round18/`: `high-bun-h06fill3.png`,
  `low-bun-h06fill3.png`, `high-bun-h06old.png`, `low-bun-h06old.png`,
  `high-bun-h06-f{4,5,6,8}.png`, logs, metrics JSONs.
- Metrics: [hair-round18-metrics.json](research/hair-round18-metrics.json).
- No parity claim; one 512² front view per style; buns are the two original
  Hair Variants styles, not the UE-source High Ponytail / Dutch Braid.
