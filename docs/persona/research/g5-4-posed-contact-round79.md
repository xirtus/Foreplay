# G5-4 — posed ((TurnRig pose9) + neck clip) contact probe with the round-78 fit (round 79)

**Status: posed geometry probe passes the same frozen round-77 contract after
the in-memory 0.25 mm contact correction; still a normal-sign rest/pose proxy,
not a G5-4 pass. No new LOD measurement (avoid duplicate G7-2 LOD work).**

## Posed geometry (computed in the probe, not rendered)
`crates/foreplay-editor/src/hair_contact_probe.rs`:
- posed head/body vertex positions from GLB skinning:
  palette = world[joint] × inverseBind; blend joint_0..3 weights.
- **pose9** = TurnRig head-turn frame 9: yaw 0.56 rad + roll 0.06 rad;
  world[node] = delta × world[node] for the Head subtree (same math as
  source_intake TurnRig).
- **neck** = "Persona neck check" clip at 0.6 s (neck_01 +15° X), sampled
  from the GLB animation track into node.rotation then computed node worlds.
- `AuthoredGroom::strands_at_pose(posed head_lod0_mesh, 100)` → 4,515 control
  points; body surface = posed head skin + posed body skin (108,820 tris,
  same topology as rest). Cloth vertices skinned through their nodes.
- Same metric as round 77 (nearest-triangle-normal signed side, not parity).

## Results (same thresholds, margin 0.25 mm)

| state | hair deep>0.5mm | hair worst | root max | cloth deep>0.5mm | cloth worst | after: hair deep / worst / root / cloth deep / worst |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| rest (R78) | 3 | −1.0257 mm | 0.1801 mm | 134 | −1.7240 mm | 0 / +0.2500 / 0.0001 / 0 / +0.2488 |
| pose9 | 3 (0.0664 %) | −1.0262 mm | 0.1801 mm | 134 (1.195 %) | −1.7240 mm | 0 / +0.2500 / 0.0001 / 0 / +0.2487 |
| neck clip | 3 (0.0664 %) | −1.0265 mm | 0.1760 mm | 135 (1.204 %) | −1.7240 mm | 0 / +0.2500 / 0.0001 / 0 / +0.2469 |

Fit cost in both posed states: 10 hair control points pushed (0.222 %), max
push 1.2762 mm (pose9) / 1.2765 mm (neck); 10 roots snapped (to 0.0001 mm).
`cargo test -p foreplay-editor --lib hair_contact_probe` → **3 passed, 0
failed** (273 filtered; 92.78 s).

Attachment stability: root-anchor deviations are essentially identical to
rest (0.1801 → 0.1801 pose9; 0.1760 neck) => roots follow the posed scalp
within the same ≤0.18 mm deviation; after the nearest-surface root snap they
are 0.0001 mm. Cloth worst is unchanged for these head/neck poses (cloth
skinning doesn't move those parts).

**Still missing:** no new LOD continuity measurement in this probe (the G7-2
LOD ladder captures are a separate gate, not duplicated here); no
watertight-parity/inside test; surface excludes eyes/teeth/cartilage; no
combined hair+cloth pair intersection; no authored asset change. G5-4 FAIL.
