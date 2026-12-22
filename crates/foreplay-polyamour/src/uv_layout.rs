#![forbid(unsafe_code)]
//! Paged UV layout with exact texel density, UDIM pages and per-chart
//! density receipts.
//!
//! Input is the persistent chart set of [`crate::uv_seams`], whose chart
//! space is metres. Layout is therefore a placement problem only: every
//! chart is scaled by exactly `target_density_px_per_m` (never lowered) and
//! placed on a page of a UDIM tile grid. A chart that cannot fit one tile at
//! the requested density is a typed error, not a silent shrink.
//!
//! Real-time authoring rule: layout is **sticky**. When a previous layout is
//! given, every chart whose id and pixel footprint are unchanged keeps its
//! page and origin, so its atlas UVs stay bit-identical while other charts
//! are edited; only new or resized charts are placed into free space. A full
//! repack is just a call without `previous`.
//!
//! The packer is our own deterministic first-fit over a per-page occupancy
//! grid (cells of 1 px below 1024 px pages, 4 px at and above). It is not
//! foil's packer: foil stays the flattening solver, this module adds the
//! paging layer foil's single-tile packer lacks.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::uv_seams::UvFlattenResult;

/// Layout request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvPackSpec {
    /// Square page resolution in pixels.
    pub resolution: u32,
    /// Padding on every side of every chart, in pixels. Neighbouring charts
    /// are at least `2 * margin_px` apart; charts are at least `margin_px`
    /// from a page edge.
    pub margin_px: u32,
    /// Exact texel density for every chart.
    pub target_density_px_per_m: f64,
    /// UDIM tiles available as `[columns, rows]`; pages fill row-major.
    pub tile_grid: [u16; 2],
    /// UDIM number of the first tile (1001 for the usual origin tile).
    pub first_udim: u16,
    /// Try a 90 degree rotation when the upright footprint does not fit.
    pub allow_rotate: bool,
}

impl Default for UvPackSpec {
    fn default() -> Self {
        Self {
            resolution: 1024,
            margin_px: 4,
            target_density_px_per_m: 256.0,
            tile_grid: [1, 1],
            first_udim: 1001,
            allow_rotate: true,
        }
    }
}

/// Where one chart went. `origin_px` / `size_px` include the margin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChartPlacement {
    pub chart: u32,
    pub udim: u16,
    pub origin_px: [u32; 2],
    pub size_px: [u32; 2],
    pub rotated: bool,
}

/// Measured density of one placed chart.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChartDensityReceipt {
    pub chart: u32,
    pub udim: u16,
    pub requested_px_per_m: f64,
    /// `sqrt(uv_area_px2 / world_area_m2)` from the emitted UVs.
    pub achieved_px_per_m: f64,
    pub world_area_m2: f64,
    pub uv_area_px2: f64,
}

/// Per-page summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageReceipt {
    pub udim: u16,
    pub charts: u32,
    /// UV triangle area / page area.
    pub coverage: f64,
}

/// Layout result; pass it back as `previous` for sticky relayout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvLayout {
    pub spec: UvPackSpec,
    /// Ascending by chart id.
    pub placements: Vec<ChartPlacement>,
    /// UDIM-space UV per input triangle corner: tile `(c, r)` spans
    /// `[c, c + 1] x [r, r + 1]`.
    pub corner_uvs: Vec<[f32; 2]>,
    pub densities: Vec<ChartDensityReceipt>,
    /// Pages that hold at least one chart, ascending UDIM.
    pub pages: Vec<PageReceipt>,
    /// Minimum gap between two charts in pixels.
    pub gutter_px: u32,
    /// Mip levels (counting level 0) at which the page-edge gutter is still
    /// at least one texel: `floor(log2(margin_px)) + 1`.
    pub mip_safe_levels: u32,
    /// Charts that kept their previous placement.
    pub kept: Vec<u32>,
    /// Charts placed fresh in this call.
    pub placed: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Error)]
pub enum UvLayoutError {
    #[error("invalid pack spec: {0}")]
    InvalidSpec(String),
    #[error(
        "chart {chart} needs {needed_px:?} px at the requested density but a page is {page_px} px"
    )]
    ChartTooLarge {
        chart: u32,
        needed_px: [u32; 2],
        page_px: u32,
    },
    #[error("chart {chart} does not fit any of the {pages} page(s) in the tile grid")]
    OutOfPages { chart: u32, pages: u32 },
}

struct Page {
    cells: u32,
    occ: Vec<bool>,
}

impl Page {
    fn new(cells: u32) -> Self {
        Self {
            cells,
            occ: vec![false; (cells as usize) * (cells as usize)],
        }
    }
    fn free(&self, x: u32, y: u32, w: u32, h: u32) -> bool {
        if x + w > self.cells || y + h > self.cells {
            return false;
        }
        (y..y + h).all(|yy| {
            let row = (yy * self.cells) as usize;
            self.occ[row + x as usize..row + (x + w) as usize]
                .iter()
                .all(|o| !o)
        })
    }
    fn fill(&mut self, x: u32, y: u32, w: u32, h: u32) {
        for yy in y..y + h {
            let row = (yy * self.cells) as usize;
            self.occ[row + x as usize..row + (x + w) as usize].fill(true);
        }
    }
    /// First fit, bottom-to-top then left-to-right.
    fn find(&self, w: u32, h: u32) -> Option<(u32, u32)> {
        if w > self.cells || h > self.cells {
            return None;
        }
        for y in 0..=self.cells - h {
            let mut x = 0;
            while x + w <= self.cells {
                if self.free(x, y, w, h) {
                    return Some((x, y));
                }
                x += 1;
            }
        }
        None
    }
}

fn validate_spec(spec: &UvPackSpec) -> Result<(), UvLayoutError> {
    let bad = |m: &str| Err(UvLayoutError::InvalidSpec(m.into()));
    if spec.resolution == 0 || spec.resolution > 65_536 {
        return bad("resolution must be in 1..=65536");
    }
    if spec.margin_px.saturating_mul(2) >= spec.resolution {
        return bad("margin leaves no room on the page");
    }
    if !spec.target_density_px_per_m.is_finite() || spec.target_density_px_per_m <= 0.0 {
        return bad("target density must be finite and positive");
    }
    let [cols, rows] = spec.tile_grid;
    if cols == 0 || rows == 0 {
        return bad("tile grid needs at least one column and one row");
    }
    if spec.first_udim < 1001 {
        return bad("first_udim must be >= 1001");
    }
    let first_col = (spec.first_udim - 1001) % 10;
    if first_col + cols > 10 {
        return bad("UDIM rows hold 10 tiles; first column + columns exceeds 10");
    }
    let last = u32::from(spec.first_udim) + u32::from(cols - 1) + 10 * u32::from(rows - 1);
    if last > 1999 {
        return bad("tile grid runs past UDIM 1999");
    }
    Ok(())
}

fn page_udim(spec: &UvPackSpec, page: usize) -> u16 {
    let cols = usize::from(spec.tile_grid[0]);
    spec.first_udim + (page % cols) as u16 + 10 * (page / cols) as u16
}

/// UDIM tile `(column, row)` relative to tile 1001.
fn udim_tile(udim: u16) -> (u32, u32) {
    let k = u32::from(udim - 1001);
    (k % 10, k / 10)
}

/// Lays out every chart of `flat` at exactly `spec.target_density_px_per_m`.
pub fn layout_charts(
    flat: &UvFlattenResult,
    spec: &UvPackSpec,
    previous: Option<&UvLayout>,
) -> Result<UvLayout, UvLayoutError> {
    validate_spec(spec)?;
    let d = spec.target_density_px_per_m;
    let m = spec.margin_px;
    let cell = if spec.resolution >= 1024 { 4 } else { 1 };
    let cells = spec.resolution / cell;
    let page_count = usize::from(spec.tile_grid[0]) * usize::from(spec.tile_grid[1]);
    let mut pages: Vec<Page> = (0..page_count).map(|_| Page::new(cells)).collect();

    // Footprints.
    struct Item {
        chart: u32,
        lo: [f32; 2],
        content: [u32; 2],
        size: [u32; 2],
    }
    let mut items = Vec::with_capacity(flat.charts.charts.len());
    for c in &flat.charts.charts {
        let (lo, hi) = c.bounds_m();
        let content = [
            (f64::from(hi[0] - lo[0]) * d).ceil().max(1.0) as u32,
            (f64::from(hi[1] - lo[1]) * d).ceil().max(1.0) as u32,
        ];
        let size = [content[0] + 2 * m, content[1] + 2 * m];
        let min_side = size[0].min(size[1]);
        let max_side = size[0].max(size[1]);
        let fits_upright = size[0] <= spec.resolution && size[1] <= spec.resolution;
        let fits_rotated =
            spec.allow_rotate && max_side <= spec.resolution && min_side <= spec.resolution;
        if !fits_upright && !fits_rotated {
            return Err(UvLayoutError::ChartTooLarge {
                chart: c.id,
                needed_px: size,
                page_px: spec.resolution,
            });
        }
        items.push(Item {
            chart: c.id,
            lo,
            content,
            size,
        });
    }

    let to_cells = |px: u32| px.div_ceil(cell);
    let mut placements: BTreeMap<u32, ChartPlacement> = BTreeMap::new();
    let mut kept = Vec::new();
    let mut placed = Vec::new();

    // Sticky pass.
    if let Some(prev) = previous
        && prev.spec == *spec
    {
        let prev_by_chart: BTreeMap<u32, &ChartPlacement> =
            prev.placements.iter().map(|p| (p.chart, p)).collect();
        for it in &items {
            let Some(p) = prev_by_chart.get(&it.chart) else {
                continue;
            };
            let expect = if p.rotated {
                [it.size[1], it.size[0]]
            } else {
                it.size
            };
            if p.size_px != expect {
                continue;
            }
            let Some(page) = (0..page_count).find(|&i| page_udim(spec, i) == p.udim) else {
                continue;
            };
            let (x, y) = (p.origin_px[0] / cell, p.origin_px[1] / cell);
            let (w, h) = (to_cells(p.size_px[0]), to_cells(p.size_px[1]));
            if pages[page].free(x, y, w, h) {
                pages[page].fill(x, y, w, h);
                placements.insert(it.chart, (*p).clone());
                kept.push(it.chart);
            }
        }
    }

    // Fresh placements: tallest first, then widest, then id.
    let mut order: Vec<&Item> = items
        .iter()
        .filter(|it| !placements.contains_key(&it.chart))
        .collect();
    order.sort_by(|a, b| {
        b.size[1]
            .cmp(&a.size[1])
            .then(b.size[0].cmp(&a.size[0]))
            .then(a.chart.cmp(&b.chart))
    });
    for it in order {
        let mut done = None;
        'pages: for (pi, page) in pages.iter().enumerate() {
            let mut tries = vec![(it.size, false)];
            if spec.allow_rotate && it.size[0] != it.size[1] {
                tries.push(([it.size[1], it.size[0]], true));
            }
            for (size, rotated) in tries {
                if size[0] > spec.resolution || size[1] > spec.resolution {
                    continue;
                }
                if let Some((x, y)) = page.find(to_cells(size[0]), to_cells(size[1])) {
                    done = Some((pi, x, y, size, rotated));
                    break 'pages;
                }
            }
        }
        let Some((pi, x, y, size, rotated)) = done else {
            return Err(UvLayoutError::OutOfPages {
                chart: it.chart,
                pages: page_count as u32,
            });
        };
        pages[pi].fill(x, y, to_cells(size[0]), to_cells(size[1]));
        placements.insert(
            it.chart,
            ChartPlacement {
                chart: it.chart,
                udim: page_udim(spec, pi),
                origin_px: [x * cell, y * cell],
                size_px: size,
                rotated,
            },
        );
        placed.push(it.chart);
    }

    // Emit UDIM-space UVs.
    let res = f64::from(spec.resolution);
    let item_by_chart: BTreeMap<u32, &Item> = items.iter().map(|it| (it.chart, it)).collect();
    let mut corner_uvs = vec![[0.0f32; 2]; flat.corner_uvs_m.len()];
    let mut uv_area: BTreeMap<u32, f64> = BTreeMap::new();
    for (f, &chart) in flat.face_chart.iter().enumerate() {
        let p = &placements[&chart];
        let it = item_by_chart[&chart];
        let (tc, tr) = udim_tile(p.udim);
        let mut px = [[0.0f64; 2]; 3];
        for k in 0..3 {
            let uv = flat.corner_uvs_m[3 * f + k];
            let lx = f64::from(uv[0] - it.lo[0]) * d;
            let ly = f64::from(uv[1] - it.lo[1]) * d;
            let (lx, ly) = if p.rotated {
                (f64::from(it.content[1]) - ly, lx)
            } else {
                (lx, ly)
            };
            px[k] = [
                f64::from(p.origin_px[0] + m) + lx,
                f64::from(p.origin_px[1] + m) + ly,
            ];
            corner_uvs[3 * f + k] = [
                (f64::from(tc) + px[k][0] / res) as f32,
                (f64::from(tr) + px[k][1] / res) as f32,
            ];
        }
        let a = 0.5
            * ((px[1][0] - px[0][0]) * (px[2][1] - px[0][1])
                - (px[2][0] - px[0][0]) * (px[1][1] - px[0][1]));
        *uv_area.entry(chart).or_default() += a.abs();
    }

    let mut densities = Vec::new();
    let mut page_stats: BTreeMap<u16, (u32, f64)> = BTreeMap::new();
    for c in &flat.charts.charts {
        let p = &placements[&c.id];
        let world = f64::from(c.distortion.world_area_m2);
        let area = uv_area.get(&c.id).copied().unwrap_or(0.0);
        densities.push(ChartDensityReceipt {
            chart: c.id,
            udim: p.udim,
            requested_px_per_m: d,
            achieved_px_per_m: if world > 0.0 {
                (area / world).sqrt()
            } else {
                0.0
            },
            world_area_m2: world,
            uv_area_px2: area,
        });
        let e = page_stats.entry(p.udim).or_default();
        e.0 += 1;
        e.1 += area;
    }
    let pages_out = page_stats
        .into_iter()
        .map(|(udim, (charts, area))| PageReceipt {
            udim,
            charts,
            coverage: area / (res * res),
        })
        .collect();

    kept.sort_unstable();
    placed.sort_unstable();
    Ok(UvLayout {
        spec: spec.clone(),
        placements: placements.into_values().collect(),
        corner_uvs,
        densities,
        pages: pages_out,
        gutter_px: 2 * m,
        mip_safe_levels: if m == 0 { 0 } else { m.ilog2() + 1 },
        kept,
        placed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uv_seams::tests::{grid, vertical_seam};
    use crate::uv_seams::{UvFlattenOptions, UvSeamGraph, flatten_seam_graph};

    fn three_charts() -> (crate::uv_seams::UvSeamMesh, UvSeamGraph) {
        let mesh = grid(4, 2.0);
        let mut g = UvSeamGraph::default();
        vertical_seam(&mut g, 4, 1);
        vertical_seam(&mut g, 4, 3);
        (mesh, g)
    }

    fn overlaps(a: &ChartPlacement, b: &ChartPlacement) -> bool {
        a.udim == b.udim
            && a.origin_px[0] < b.origin_px[0] + b.size_px[0]
            && b.origin_px[0] < a.origin_px[0] + a.size_px[0]
            && a.origin_px[1] < b.origin_px[1] + b.size_px[1]
            && b.origin_px[1] < a.origin_px[1] + a.size_px[1]
    }

    #[test]
    fn uv_layout_honours_density_and_pages() {
        let (mesh, g) = three_charts();
        let flat = flatten_seam_graph(&mesh, &g, None, &UvFlattenOptions::default()).unwrap();
        // 0.5 + 1.0 + 0.5 m wide, 2 m tall at 120 px/m with 4 px margins:
        // 68 + 128 + 68 = 264 px > 256, so two UDIM pages.
        let spec = UvPackSpec {
            resolution: 256,
            margin_px: 4,
            target_density_px_per_m: 120.0,
            tile_grid: [2, 1],
            first_udim: 1001,
            allow_rotate: false,
        };
        let lay = layout_charts(&flat, &spec, None).unwrap();
        assert_eq!(
            lay.pages.iter().map(|p| p.udim).collect::<Vec<_>>(),
            vec![1001, 1002]
        );
        for (i, a) in lay.placements.iter().enumerate() {
            for b in &lay.placements[i + 1..] {
                assert!(!overlaps(a, b), "{a:?} {b:?}");
            }
            assert!(a.origin_px[0] + a.size_px[0] <= 256 && a.origin_px[1] + a.size_px[1] <= 256);
        }
        for r in &lay.densities {
            assert!(
                (r.achieved_px_per_m / r.requested_px_per_m - 1.0).abs() < 1e-3,
                "{r:?}"
            );
        }
        // UVs of the chart on page 1002 live in u in [1, 2].
        let on_second = lay
            .placements
            .iter()
            .find(|p| p.udim == 1002)
            .unwrap()
            .chart;
        for (f, &c) in flat.face_chart.iter().enumerate() {
            let u = lay.corner_uvs[3 * f][0];
            if c == on_second {
                assert!((1.0..=2.0).contains(&u))
            } else {
                assert!((0.0..=1.0).contains(&u))
            }
        }
        assert_eq!(lay.gutter_px, 8);
        assert_eq!(lay.mip_safe_levels, 3);
        let json = serde_json::to_string(&lay).unwrap();
        assert_eq!(serde_json::from_str::<UvLayout>(&json).unwrap(), lay);
    }

    #[test]
    fn uv_layout_rejects_density_that_cannot_fit() {
        let (mesh, g) = three_charts();
        let flat = flatten_seam_graph(&mesh, &g, None, &UvFlattenOptions::default()).unwrap();
        let spec = UvPackSpec {
            resolution: 256,
            margin_px: 4,
            target_density_px_per_m: 200.0,
            tile_grid: [4, 1],
            ..UvPackSpec::default()
        };
        assert!(matches!(
            layout_charts(&flat, &spec, None),
            Err(UvLayoutError::ChartTooLarge { .. })
        ));
        let one_page = UvPackSpec {
            resolution: 256,
            target_density_px_per_m: 120.0,
            allow_rotate: false,
            ..UvPackSpec::default()
        };
        assert!(matches!(
            layout_charts(&flat, &one_page, None),
            Err(UvLayoutError::OutOfPages { .. })
        ));
        let bad = UvPackSpec {
            tile_grid: [11, 1],
            ..UvPackSpec::default()
        };
        assert!(matches!(
            layout_charts(&flat, &bad, None),
            Err(UvLayoutError::InvalidSpec(_))
        ));
    }

    #[test]
    fn uv_layout_is_sticky_for_untouched_charts() {
        let (mesh, g) = three_charts();
        let opts = UvFlattenOptions::default();
        let flat = flatten_seam_graph(&mesh, &g, None, &opts).unwrap();
        let spec = UvPackSpec {
            resolution: 512,
            margin_px: 4,
            target_density_px_per_m: 100.0,
            ..UvPackSpec::default()
        };
        let lay = layout_charts(&flat, &spec, None).unwrap();
        // Lift a point of the right-most chart (x = 4, y = 2): it grows.
        let mut edited = mesh.clone();
        edited.positions[2 * 5 + 4][2] = 0.5;
        let flat2 = flatten_seam_graph(&edited, &g, Some(&flat.charts), &opts).unwrap();
        let touched = flat.face_chart[6];
        assert_eq!(flat2.solved, vec![touched]);
        let lay2 = layout_charts(&flat2, &spec, Some(&lay)).unwrap();
        assert_eq!(lay2.kept.len(), 2);
        assert!(!lay2.kept.contains(&touched));
        for (f, &c) in flat.face_chart.iter().enumerate() {
            if c != touched {
                assert_eq!(
                    lay2.corner_uvs[3 * f..3 * f + 3],
                    lay.corner_uvs[3 * f..3 * f + 3],
                    "face {f}"
                );
            }
        }
    }
}
