// SPDX-License-Identifier: MPL-2.0
//! What has happened to the ground, in one map that every system shares, and the [`Wind`] over it.
//!
//! The simulations (soil, rain, feet) write it. The renderers (Matsynth's materials, Tessera's
//! ground cover, Iguazu's particles) read it. A cell says how the ground differs from its
//! untouched self, so an untouched map changes nothing. The water fields are the exception: they
//! are amounts, and zero is dry.
//!
//! Every write stamps the tiles it changed. A reader remembers one number and asks for what is
//! newer, so any number of readers can follow the same map at their own pace.
//!
//! ```
//! use foreplay_ground::{Cell, GroundMap};
//! let mut map = GroundMap::new([100, 100], 0.01, [0.0, 0.0]);
//! let mut seen = map.version();
//! map.update(|k, cell| if k == 5_050 { cell.height = -0.02 });
//! let news = map.changed_since(&mut seen);
//! assert_eq!(news.len(), 1); // one tile of 32 x 32 cells
//! for (first, cells) in map.rows(news[0]) {
//!     // queue.write_buffer(&buffer, (first * size_of::<Cell>()) as u64, cast_slice(cells));
//!     assert!(first + cells.len() <= 10_000);
//! }
//! assert!(map.changed_since(&mut seen).is_empty());
//! ```

use bytemuck::{Pod, Zeroable};

mod blow;
mod contact;
mod wind;
pub use blow::{Air, Block, Body, Puff, Tornado, AIR, BLOW_WGSL};
pub use contact::{ContactKind, GroundContact};
pub use wind::{gust, Wind, WIND_WGSL};

/// Cells along the side of a tile, the unit of change. Matsynth's re-bake uses the same.
pub const TILE: usize = 32;

/// Reads the map in a shader: `ground_at(xz, frame, n)`.
pub const GROUND_WGSL: &str = include_str!("../shaders/ground.wgsl");

/// The state of one cell, 24 bytes, the shader's `GroundCell`. All zero is untouched and dry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Cell {
    /// Change from the untouched surface (m).
    pub height: f32,
    /// Loose soil lying on top (kg/m^2).
    pub loose: f32,
    /// Water in the pores, 0..1.
    pub sat: f32,
    /// Water on the surface (m).
    pub film: f32,
    /// 0 untouched .. 1 dug or trodden bare.
    pub wear: f32,
    /// Change of the living cover: 0 as it grew, -1 all gone, +1 covered where nothing grew.
    pub growth: f32,
}

impl Cell {
    /// Smallest change worth sending on: a tenth of a millimetre, 10 g/m^2, half a percent.
    const STEP: [f32; 6] = [1e-4, 0.01, 0.005, 1e-5, 0.005, 0.005];

    fn differs(&self, o: &Cell) -> bool {
        let (a, b): ([f32; 6], [f32; 6]) = (bytemuck::cast(*self), bytemuck::cast(*o));
        (0..6).any(|i| (a[i] - b[i]).abs() >= Self::STEP[i])
    }
}

/// A block of cells: first cell and size along x and z. Tiles at the far border may be smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub at: [usize; 2],
    pub size: [usize; 2],
}

/// The map: row by row along z, x fastest.
#[derive(Clone, Debug)]
pub struct GroundMap {
    n: [usize; 2],
    cell: f32,
    corner: [f32; 2],
    cells: Vec<Cell>,
    version: u64,
    stamps: Vec<u64>,
}

impl GroundMap {
    /// `n` cells along x and z, each `cell` metres wide, from the world `corner` (x, z).
    #[must_use]
    pub fn new(n: [usize; 2], cell: f32, corner: [f32; 2]) -> Self {
        let tiles = n[0].div_ceil(TILE) * n[1].div_ceil(TILE);
        Self { n, cell, corner, cells: vec![Cell::default(); n[0] * n[1]], version: 0, stamps: vec![0; tiles] }
    }

    #[must_use]
    pub fn size(&self) -> [usize; 2] {
        self.n
    }
    #[must_use]
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }
    /// What the shader's `ground_at` calls `frame`.
    #[must_use]
    pub fn frame(&self) -> [f32; 3] {
        [self.corner[0], self.corner[1], self.cell]
    }
    /// The map at world (x, z), exactly as the shader's `ground_at` reads it: smooth between cell
    /// centres, and the border goes on outside.
    #[must_use]
    pub fn at(&self, x: f32, z: f32) -> Cell {
        let near = |v: f32, corner: f32, n: usize| {
            let q = ((v - corner) / self.cell - 0.5).clamp(0.0, (n - 1) as f32);
            (q as usize, (q as usize + 1).min(n - 1), q.fract())
        };
        let (i0, i1, tx) = near(x, self.corner[0], self.n[0]);
        let (j0, j1, tz) = near(z, self.corner[1], self.n[1]);
        let cell = |i: usize, j: usize| -> [f32; 6] { bytemuck::cast(self.cells[j * self.n[0] + i]) };
        let mix = |a: [f32; 6], b: [f32; 6], t: f32| -> [f32; 6] { std::array::from_fn(|k| a[k] * (1.0 - t) + b[k] * t) };
        bytemuck::cast(mix(mix(cell(i0, j0), cell(i1, j0), tx), mix(cell(i0, j1), cell(i1, j1), tx), tz))
    }

    /// Counts the updates that changed something.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Offers every cell to `write` with its index. Changes too small to see are not kept, so
    /// they add up from the last kept value instead of being lost one by one.
    pub fn update(&mut self, write: impl FnMut(usize, &mut Cell)) {
        self.update_in(Tile { at: [0, 0], size: self.n }, write);
    }

    /// The same for the cells of one area only, so a footprint costs no more on a large map than
    /// on a small one. What lies outside the map is left out.
    pub fn update_in(&mut self, area: Tile, mut write: impl FnMut(usize, &mut Cell)) {
        let (wide, next) = (self.n[0].div_ceil(TILE), self.version + 1);
        let [x, z] = [0, 1].map(|a| area.at[a].min(self.n[a])..area.at[a].saturating_add(area.size[a]).min(self.n[a]));
        for z in z {
            let first = z * self.n[0];
            for (x, old) in x.clone().zip(&mut self.cells[first + x.start..first + x.end]) {
                let mut new = *old;
                write(first + x, &mut new);
                if new.differs(old) {
                    *old = new;
                    self.stamps[z / TILE * wide + x / TILE] = next;
                    self.version = next;
                }
            }
        }
    }

    /// The cells of the square that reaches `reach` metres to each side of world (x, z), for
    /// [`GroundMap::update_in`]. Empty when that square misses the map or any input is non-finite.
    #[must_use]
    pub fn around(&self, x: f32, z: f32, reach: f32) -> Tile {
        if !(x.is_finite() && z.is_finite() && reach.is_finite() && reach >= 0.0 && self.cell.is_finite() && self.cell > 0.0) {
            return Tile { at: [0, 0], size: [0, 0] };
        }
        let span = |a: usize, p: f32| {
            let cells = |p: f32| (p - self.corner[a]) / self.cell;
            // negative floats turn into 0
            let from = (cells(p - reach).floor() as usize).min(self.n[a]);
            (from, (cells(p + reach).ceil() as usize).clamp(from, self.n[a]) - from)
        };
        let ((x, wide), (z, deep)) = (span(0, x), span(1, z));
        Tile { at: [x, z], size: [wide, deep] }
    }

    /// The tiles that changed after version `seen`, and moves `seen` up to now. Start at 0 to
    /// get what differs from an untouched map.
    pub fn changed_since(&self, seen: &mut u64) -> Vec<Tile> {
        let since = std::mem::replace(seen, self.version);
        let wide = self.n[0].div_ceil(TILE);
        let new = self.stamps.iter().enumerate().filter(|(_, s)| **s > since);
        new.map(|(t, _)| {
            let at = [t % wide * TILE, t / wide * TILE];
            Tile { at, size: [0, 1].map(|a| TILE.min(self.n[a] - at[a])) }
        })
        .collect()
    }

    /// A tile marks what changed and no more. A reader that keeps tiles apart needs one more cell
    /// all round to blend across their edges, and light or anything else that reaches further must
    /// widen the area itself.
    ///
    /// The rows of a tile, each with the index of its first cell: ready for `write_buffer`.
    pub fn rows(&self, t: Tile) -> impl Iterator<Item = (usize, &[Cell])> {
        (t.at[1]..t.at[1] + t.size[1]).map(move |z| {
            let first = z * self.n[0] + t.at[0];
            (first, &self.cells[first..first + t.size[0]])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reader_that_follows_the_tiles_has_the_whole_map() {
        // 70 x 45 cells: the last tiles are cut short
        let mut map = GroundMap::new([70, 45], 0.1, [0.0, 0.0]);
        let (mut seen, mut copy) = (0, vec![Cell::default(); 70 * 45]);
        for step in 1..=9usize {
            map.update(|k, c| {
                if k % 997 == step * 31 % 997 {
                    c.height += 0.01 * step as f32;
                    c.wear = 1.0;
                }
            });
            if step % 3 != 0 {
                continue; // a slow reader
            }
            let tiles = map.changed_since(&mut seen);
            assert!(tiles.len() < 6, "only what changed: {}", tiles.len());
            for t in tiles {
                for (first, cells) in map.rows(t) {
                    copy[first..first + cells.len()].copy_from_slice(cells);
                }
            }
            assert_eq!(copy, map.cells());
        }
    }

    #[test]
    fn small_changes_add_up_and_nothing_new_sends_nothing() {
        let mut map = GroundMap::new([64, 64], 0.1, [0.0, 0.0]);
        let mut seen = 0;
        let mut depth = 0.0;
        for _ in 0..100 {
            depth -= 1e-5; // a hundredth of a millimetre at a time
            map.update(|k, c| if k == 0 { c.height = depth });
        }
        assert!((map.cells()[0].height + 1e-3).abs() < 1.01e-4);
        assert_eq!(map.changed_since(&mut seen).len(), 1);
        map.update(|_, _| {});
        assert!(map.changed_since(&mut seen).is_empty());
    }

    #[test]
    fn writing_an_area_is_the_same_as_writing_those_cells() {
        let new = || GroundMap::new([70, 45], 0.1, [-1.0, 2.0]);
        // in the middle, over each border, and off the map on every side
        for (x, z) in [(2.0, 4.0), (-1.0, 2.0), (5.95, 6.45), (-3.0, 4.0), (9.0, 4.0), (2.0, 0.0), (2.0, 9.0)] {
            let (mut part, mut whole) = (new(), new());
            let area = part.around(x, z, 0.35);
            let mut offered = 0;
            part.update_in(area, |k, c| {
                offered += 1;
                c.height = -0.01 * (k % 7) as f32;
            });
            assert_eq!(offered, area.size[0] * area.size[1]);
            whole.update(|k, c| {
                // every cell the square touches
                let [i, j] = [k % 70, k / 70].map(|i| i as f32 * 0.1);
                let cut = |lo: f32, p: f32| lo < p + 0.35 && lo + 0.1 > p - 0.35;
                if cut(i - 1.0, x) && cut(j + 2.0, z) {
                    c.height = -0.01 * (k % 7) as f32;
                }
            });
            assert_eq!(part.cells(), whole.cells(), "at {x}, {z}");
            assert_eq!(part.changed_since(&mut 0), whole.changed_since(&mut 0));
        }
        let mut map = new();
        map.update_in(Tile { at: [60, 40], size: [usize::MAX; 2] }, |_, c| c.wear = 1.0);
        assert_eq!(map.cells().iter().filter(|c| c.wear > 0.0).count(), 10 * 5);
    }

    #[test]
    fn the_shader_is_valid_and_its_cell_matches() {
        let src = format!(
            "{GROUND_WGSL}\n@group(0) @binding(0) var<storage, read> ground_cells: array<GroundCell>;
             @group(0) @binding(1) var<storage, read_write> out: array<GroundCell>;
             @compute @workgroup_size(1) fn main() {{ out[0] = ground_at(vec2f(1.0), vec3f(0.0, 0.0, 0.1), vec2u(8u)); }}"
        );
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&m).expect("valid");
        let span = m.types.iter().find_map(|(_, t)| match (&t.name, &t.inner) {
            (Some(n), naga::TypeInner::Struct { span, .. }) if n == "GroundCell" => Some(*span as usize),
            _ => None,
        });
        assert_eq!(span, Some(size_of::<Cell>()));
    }

    #[test]
    fn around_returns_empty_on_non_finite_or_negative_reach() {
        let map = GroundMap::new([32, 32], 0.1, [0.0, 0.0]);
        for (x, z, r) in [
            (f32::NAN, 1.0, 0.5),
            (1.0, f32::INFINITY, 0.5),
            (1.0, 1.0, f32::NAN),
            (1.0, 1.0, f32::INFINITY),
            (1.0, 1.0, f32::NEG_INFINITY),
            (1.0, 1.0, -0.2),
        ] {
            assert_eq!(map.around(x, z, r), Tile { at: [0, 0], size: [0, 0] }, "({x}, {z}, {r})");
        }
    }
}
