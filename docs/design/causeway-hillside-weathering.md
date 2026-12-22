# Causeway hillside weathering

Foreplay's terrain recipe can shape a hillside around a Causeway corridor or BMX trail. The cook uses the surveyed tile, a bounded editable footprint, and the existing terrain owner. Terrain recipes retain their source in the scene, so the same input can be previewed, committed, reopened, and reproduced. The player uses the accepted heights for terrain mesh and contact support.

## Author a reach

Add a single `weathered_hillside` feature to a terrain recipe. Add one or more `protected_corridor` features along installed roads, trail treads, abutments, or surveyed stream beds. Keep protected pads for isolated foundations and bridge pins.

```json
{
  "version": 1,
  "seed": 27,
  "max_delta_m": 1.4,
  "max_added_grade": 0.30,
  "footprint_xz_m": [[-29, -25], [29, -25], [29, 25], [-29, 25]],
  "features": [
    {
      "kind": "weathered_hillside",
      "id": "west-hillside",
      "channel_depth_m": 0.35,
      "channel_area_m2": 30,
      "terrace_rise_m": 1.8,
      "terrace_strength": 0.45,
      "rock_relief_m": 0.18,
      "drainage_probes_xz_m": [[0, -18]]
    },
    {
      "kind": "protected_corridor",
      "id": "coast-road",
      "points_xz_m": [[13, -21], [13, 16], [18, 21]],
      "radius_m": 2.0
    }
  ]
}
```

These controls suit a one-metre survey. A two-metre grid can start with 60–90 m² contributing area and a terrace rise near 3 m. Increase survey resolution to resolve smaller drainage cuts and tread-scale relief. Choose the protection radius from the actual road or trail envelope, including any stable shoulder and path transition. The solver adds clearance for interpolation and fades the edit outside the protected shape. Terrain cave entrances also respect these surface reservations. Commit a modified recipe using its existing scene node ID so that the terrain keeps one owner and the author can undo the change.

## How the landforms are placed

- **Gullies.** Strict D8 descent assigns each sample a downhill receiver. The cook accumulates area in square metres upstream of each sample and follows the drainage network to a tile edge or a closed sink. Incision uses a bounded smooth response to contributing area on edge-connected routes. The depth term is monotone downstream before the footprint and protection masks are applied.
- **Terraces.** Bench phase follows elevation in metres. Seeded world-space variation shifts the phase slowly along the contour. Smooth risers link adjacent benches. Moderate slopes show the most bench relief, and converging runoff dampens the effect around channel beds.
- **Exposed rock.** Slope and local convexity gate the shorter-wavelength roughness term. Its minimum wavelength tracks the sample pitch. Material-scale pores and grains can remain in MatSynth.
- **Acceptance.** Foreplay combines the proposal with the existing vector editor, hydraulic weathering, and bedding displacement. Tile edges and protected supports stay fixed. Where proposed cuts or deposits would obstruct a downhill link, the cook attenuates them locally in downstream and upstream passes. It then caps height change and added D8 grade. When a drainage probe is supplied, the cook tries progressively smaller edits and refuses a proposal that changes the baseline receiver. Existing named stream outlets are checked on the accepted terrain.

The preview reports which sources still reach the same tile-edge cells, using `drainage[].before`, `drainage[].after` and `drainage[].reaches_boundary`. Closed depressions remain distinguishable in the receipt. For adjoining tiles, use shared survey heights and consistent protected drainage crossings, then verify the integrated receiver graph.

## Agent and editor handoff

Use `foreplay/terrain_preview` with a surveyed `source`, `recipe`, and optional `sample_xz_m`. Inspect grade, outlets, ownership conflicts, and protected samples. Send the same request to `foreplay/terrain_commit` to accept it through an undoable scene command. The weathering feature joins the existing terrain recipe path across the editor and harness. Wet flow, storage, and seasonal wear remain the responsibility of their existing Neptune and surface-state owners.
