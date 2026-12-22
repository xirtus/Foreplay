# Round 44 — G5-2 fixed-camera hole/hairline metric on the 3 full-follower grooms

**Result: NOT hole-free.** On the 640×960 full-body clay renders the
full-follower hair mask is only 0.57–1.25 % of pixels; projected source root
pixels have hair evidence within 3×3 for only **15–25 %**. The 2× crown crop
shows bare scalp over the top/right crown for all three. So the Round-42
full-follower renders do not resolve the right-scalp see-through claim;
G5-2 no-hole validation remains FAIL. No default change; no pass claim.

Metric: [g5_hole_metric.json](../../port_mounts/persona-tina-g5-1-g5-2/g5_hole_metric.json),
script [g5_full_groom_hole_metric.py](../../scripts/g5_full_groom_hole_metric.py),
crown crop board [g5-crown-3groom-2x-board.png](../../port_mounts/persona-tina-g5-1-g5-2/g5-crown-3groom-2x-board.png).

## Method
- Hair mask = pixel differs from the same-camera no-hair full-body baseline
  (`clay/mc-tina-full-body-clothed.png`) by >8/255 in any RGB channel.
- Camera = exact `persona_camera_for_bounds` math re-implemented from the run
  log: bounds min(-0.4769,0.1301,-0.1137) max(0.4770,1.7284,0.2628), yaw 7°,
  pitch 2°, fov 35°, fit_pad 1.10/1.08, target_y_bias .03, 640×960. Confirmed
  by all roots landing in-frame in the head region (rows 82–208).
- Expected root region = unique pixel locations of the source root positions
  (converted UE→Persona, plus the MessyWavy clay seat). Hit = any mask pixel
  in a 3×3 neighbourhood of a root pixel.

| style | hair mask px (frac) | unique root px | hit 3×3 | hit frac | unhit rows (run) |
| --- | ---: | ---: | ---: | ---: | ---: |
| UpdoDutchBraid | 3,515 (0.572 %) | 6,487 | 974 | **15.0 %** | 127 rows (82–208) |
| HighPonytail | 7,492 (1.219 %) | 5,912 | 1,236 | **20.9 %** | 108 rows (84–193) |
| MessyWavy | 7,650 (1.245 %) | 5,551 | 1,385 | **25.0 %** | 102 rows (82–183) |

Crown crop (2× nearest, 520² per tile): hair covers side/back masses but the
top/right crown reads bare on all three. Whether the gap is skin or merely
sub-pixel rasterisation cannot be separated at this resolution: source strand
widths are ~0.00001–0.00025 m, i.e. sub-pixel at 640×960 (≈1.7 mm/px), so
thin-strand dropouts may inflate the mask shortfall. Either way the image is
not a no-hole proof.

## GroomRenderConfig Studio wiring — build blocked
The Round-43 editor rebuild could not complete: `cargo build -p foreplay-editor
--bin foreplay-editor` failed on **unrelated** concurrent tree edits —
`gpu_particles_advanced.rs`: cannot find `GPU_PARTICLES_BURST_WGSL`;
`nanite_compressed_visbuf.rs`: missing field `work_item_indices` in
`CompressedVisBufFrameOutput`. Hence the persisted-LOD capture was NOT verified
(foreplay-editor binary mtime still 12:53). The super-persona schema tests stay
3 passed.

Round-44 retry: the two unrelated errors were fixed in-tree by their owners and
`cargo build -p foreplay-editor` was re-run; at wrap it was still compiling
(0 errors in the log so far, binary mtime still 12:53) → persisted-LOD capture
still NOT verified. Prepared input: `Tina.g5-lod1.persona.json` (copy of
Wardrobe Fit Study Tina.persona.json + authored_groom.render_config
strand_lod_subdivisions=1; original untouched). Next: once built, run
`--persona-source Tina.g5-lod1.persona.json … front head`; expect 3,047,186
packed segments (default 6,094,372) + the 'persisted render_config' log line.

## Cards / physics — what real data could be added (not fake)
- **Cards:** the source mhpkg exposes card-atlas textures (`Hair_*_CardsAtlas_*`,
  `RootUVSeedCoverage`, `TangentCoordU`, `ColorXYDepthGroupID`) and group tables.
  Real cards need the source card mesh/quad list (4 verts + 2 UVs + atlas
  indices) which the C++ probe did NOT dump. Minimal honest next step: extend
  the C++ probe to dump `Cards` vertex/index buffers and atlas references, then
  persist a `GroomCardsAsset {quad_count, atlas textures sha}` with provenance
  `source-recovered`; until then `cards_enabled=false` placeholder only.
- **Physics:** the groom source has no simulation state (probe reports no sim
  patterns for `CA_Casual_M_Outfit`, and the groom dump has no per-strand
  dynamics). Minimal honest data: extend the probe for
  `UGroomComponent`/`GroomPhysicsAsset` settings (damping, collision radius,
  stiffness) and store them as `provenance: authored-default|source-recovered`.
  A real simulation would be a separate solver + receipt, not a placeholder.
- Neither is claimed recovered now; both are explicit authored defaults.
