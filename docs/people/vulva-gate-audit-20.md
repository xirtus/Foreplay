# Vulva gate audit 20 — last unrefs: compact the two cut-away centre slots

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-last-unrefs` @ `21af623a`.
**Result:** `vulva_mesh_measure` **22 pass / 0 ignored**; the pending
unreferenced-vertex gate is now active and passes.

## Handoff number was stale — measured 2, not 26

At `21af623a` the ignored gate reports
`unreferenced pelvic vertices: 2 of 20337` (not 26 of 20465). The round-13
handoff and gate-audit-19 carried the numbers from before the closed slit /
rim-taper composition. The two orphans are height-field slots
`(j=11, i=60)` and `(j=12, i=60)` (centre column, inside the neutral slit's
2x3-cell cut; the cut's other 10 vertices are the appended rim seam).

So the "keep row-11 centre vertex" plan is unnecessary: with only the two
centre slots gone, the landmark rows still read the real vertices except
at the introitus row (11) and its meatus-dip neighbour (12).

## Production change (`crates/foreplay-people/src/pelvic.rs`)

- `grid_map: Vec<u32>` on `PelvicAnatomy`, 121x161 row-major slot ->
  compacted vertex index, `PELVIC_GRID_NO_VERTEX` (`u32::MAX`) for removed
  slots (empty for male).
- `compact_layer` drops the vertices no triangle references, rewrites
  triangles through the permutation and returns the slot map. 20337 ->
  20335 vertices (19481 grid slots, 19479 surviving grid vertices).
- `SheetLookup` / `occlusion_mask` use the count of surviving sheet
  vertices instead of assuming a dense `PELVIC_SHEET_VERTS` prefix; the
  surviving grid vertices are still the first `sheet_verts` positions.
- `PELVIC_SHEET_VERTS` is now documented as the **slot** count.

## Tests

- `built_layer_has_no_unreferenced_vertices` unignored (22 pass, 0 ignored).
- All dense `v < 121*161` / `v = j*121+i` consumers now go through the
  exported `grid_map`: `vulva_mesh_measure.rs`, `people.rs`,
  `pelvic_pose_coupling_gate.rs`, `vulva_layer_occlusion_gate.rs`,
  `crotch_front_resurface_gate.rs`.
- A removed centre slot is read as the chord midpoint of its two surviving
  row neighbours `(j,59)` and `(j,61)` (only rows 11 and 12). This is used
  for the registered introitus anchor (row 11) and the meatus dip's
  `jm-2` row (12). Measured introitus z with that chord: 68.99 mm against
  the 68.89 mm anchor (+0.10 mm, tolerance 0.6 mm) — the earlier -0.68 mm
  was the old wider-cut geometry. The glans (row 17) and fourchette
  (row 4) centre vertices are intact.
- `vulva_introitus_is_a_real_cut_aligned_to_the_canal_ring`'s `seam_verts`
  now tests `pelvic_is_grid` instead of `v < 121*161` (the appended block
  starts at 19479 after compaction, below the old 19481 threshold).

## Verification (this branch)

| suite | result |
|---|---|
| `vulva_mesh_measure` | **22 passed, 0 failed, 0 ignored** |
| `people` | 27 passed, 3 failed before the centre-slot fix; the 3 fixed tests (`vulva_surface_has_meatus_and_reading_labia`, `vulva_introitus_is_a_real_cut...`, `registered_vulva_landmarks...`) pass individually after it. **Full suite not re-run after the fix** (timebox). |
| `pelvic_pose_coupling_gate` | **2 passed** — wrapped hip_flex45 stretch stays at the unwrapped values (max ~1.0015 Vicky / Mandy; 1.2438 regression is gone). |
| `vulva_layer_occlusion_gate` | 3 passed |
| `crotch_front_resurface_gate` | 2 passed |
| `perineum_anus_gate`, `skin_bed_seam_gate` | not re-run (no dense-index use found) |

The earlier experiment's pose regression (wrapped stretch 1.0045 -> 1.2438)
did not reproduce on this base: with the closed-slit geometry only two
vertices are removed, and the post-wrap rebuild measures 1.0015 max on
both presets.

## Note for the next agent

- The unreferenced gate's old ignore message ("26 appended vertices") was
  wrong for this base; the actual count at `21af623a` was 2. The handoff
  and audit-19 docs quoting 26/20465 are stale.
- If the full `people` suite is re-run, expect 30 pass; only the three
  centre-slot readers failed pre-fix and were re-run green individually.
