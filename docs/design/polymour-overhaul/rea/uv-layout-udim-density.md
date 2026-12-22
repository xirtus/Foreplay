# T15 · UV Layout: UDIM pages and texel density receipts

**Code:** `crates/foreplay-polyamour/src/uv_layout.rs` · **Register row:** T15 · **REA depth:** L2 planned; this slice uses public docs only

## What the Houdini tool does (our summary)

UV Layout packs islands into a unit square, custom rectangles, UDIM tiles (a 10-column grid
starting at 1001) or areas taken from another input. Padding between islands is measured in
pixels of a search resolution. Scaling can be "largest that fits" or a fixed factor, and can
optionally match 3D surface area. Rotation can be stepped, and axis alignment is available.
With fixed scaling, islands that do not fit are set aside outside the targets and put in a
group. Island number and assigned target can be written out as attributes.
Source: [UV Layout](https://www.sidefx.com/docs/houdini/nodes/sop/uvlayout.html) (read 2026-12-22).

## What we do differently for real time

- **Exact density or a typed error.** `UvPackSpec { resolution, margin_px,
  target_density_px_per_m, tile_grid, first_udim, allow_rotate }`. Charts arrive in metres
  from T06, so every chart is scaled by exactly the requested px/m. A chart larger than a
  page returns `ChartTooLarge`, and running out of pages returns `OutOfPages`. Density is
  never silently lowered, and charts are never parked outside the atlas.
- **Sticky relayout.** If a previous layout is passed in, every chart with the same id and
  pixel size keeps its page and origin, so its atlas UVs stay bit-identical while other
  charts are edited. Only new or resized charts are placed. Calling without `previous` does
  a full repack.
- **Receipts.** Each chart gets a `ChartDensityReceipt` (requested vs achieved px/m, measured
  from the emitted UVs, plus world and UV area). Each page gets a `PageReceipt` (UDIM, chart
  count, coverage). The layout also records `gutter_px` and `mip_safe_levels`, the number of
  mip levels for which the edge gutter stays at least one texel.
- **Our own paging layer.** A deterministic first-fit packer works over a per-page occupancy
  grid. foil remains the flattening solver; foil's own packer still requires each chart to
  fit inside one tile.

## Acceptance tests (in-tree)

| gate (register) | test |
|---|---|
| no overlaps; density honoured per chart; two-UDIM spill; UDIM-space UVs; serde | `uv_layout_honours_density_and_pages` |
| density that cannot fit / out of pages / bad grid are typed errors | `uv_layout_rejects_density_that_cannot_fit` |
| multi-page assignments stable; untouched charts bit-identical | `uv_layout_is_sticky_for_untouched_charts` |

## Open

- The packer uses chart bounding rectangles, not chart outlines, so coverage is lower than
  an outline packer would reach. It is O(cells) per probe, which is fine for authoring sizes
  but has not been benchmarked on more than 1k charts.
- Origins are not snapped to mip blocks, so `mip_safe_levels` only guarantees the
  edge-gutter bound.
- No UV2 or lightmapper consumer is wired in yet, and there is no comparison against the
  existing `uv_atlas` receipts.
- Kill gate (register): if a later foil release adds native tile paging, drop this paging
  layer.
