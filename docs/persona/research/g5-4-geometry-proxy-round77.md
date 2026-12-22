# G5-4 — rest-pose hair/cloth vs body geometry proximity proxy (round 77)

**Status: bounded rest-pose geometry proxy only; tolerances FAIL; no G5-4
pass, no combined posed intersection proof.**

## Contract (predeclared before the probe)
`docs/persona/gates/G5-4-tolerance-contract-round77.json`: hair surface-side
penetration deeper than 0.5 mm ≤ 0.5 % of sampled points and worst ≤ 1.0 mm;
root-anchor surface distance ≤ 0.05 mm; cloth-body penetration deeper than
0.5 mm ≤ 0.5 % of cloth vertices and worst ≤ 1.0 mm.

## Probe details (bounded)
`crates/foreplay-editor/src/hair_contact_probe.rs` test
`mc_tina_rest_pose_hair_and_cloth_surface_proximity_proxy`:
- source GLB `port_mounts/persona-g6-1-matrix-round49/Character.glb` +
  authored `groom/Roots.pgbind` + `groom/Curves.pgdraw`;
- `AuthoredGroom::strands_at_pose(head_lod0_mesh raw positions, 100)` →
  evenly sampled 100 of 68,005 curves; 4,515 control points (roots excluded);
- surface = head_lod0_mesh + body_lod0_mesh primitives, 108,820 triangles,
  `GarmentContactSurface::closest_point`;
- signed surface-side proxy = sign(dot(point - closest.point, closest.normal))
  × distance (nearest triangle normal, NOT watertight parity);
- cloth = all top+shorts vertices (11,216) against the same head+body surface;
- rest pose only (raw GLB positions, no skinning/morph); **not posed**.
Sampling was reduced from the contract's 1000 to 100 strands before results
to fit the bounded timeout; thresholds were not changed.

## Exact result (probe printed, test passed in 36.31 s)

```
G5_4_PROXIMITY surface built: 108820 tris
G5_4_PROXIMITY points=4515 behind=5 deep0p5=3 worst_mm=-1.0257 root_max_mm=0.1801 root_normal_flip=2 cloth_vertices=11216 cloth_deep0p5=134 cloth_worst_mm=-1.7240
```

| metric | measured | predeclared tolerance | verdict |
| --- | ---: | ---: | --- |
| hair points behind surface | 5 / 4,515 = 0.111 % | — | — |
| hair deeper than 0.5 mm | 3 / 4,515 = 0.0664 % | ≤ 0.5 % | PASS |
| worst hair penetration | **−1.0257 mm** | ≤ 1.0 mm | **FAIL** |
| root anchor max surface dev | **0.1801 mm** | ≤ 0.05 mm | **FAIL** |
| root normal flip vs surface normal | 2 / 100 | — | sign proxy error indicator |
| cloth vertices deeper than 0.5 mm | **134 / 11,216 = 1.195 %** | ≤ 0.5 % | **FAIL** |
| worst cloth penetration | **−1.7240 mm** | ≤ 1.0 mm | **FAIL** |

## Limits / gaps

- Rest pose only; no posed (neck/turn/clip) geometry and no pose→rest return.
- No skinning/morph on raw accessor positions; this is not the assembled
  Player evaluation at a pose.
- Signed side uses nearest-triangle normal sign, not watertight parity
  (2/100 root normals flipped → a few percent sign risk).
- Surface excludes eyes/teeth/cartilage; hair/cloth vs other hair not tested.
- No combined hair+cloth intersection pair test; no temporal/LOD attachment
  stability measured here.
- G5-4 remains FAIL; the predeclared proxy tolerances fail at hair worst,
  root anchor and both cloth checks.
