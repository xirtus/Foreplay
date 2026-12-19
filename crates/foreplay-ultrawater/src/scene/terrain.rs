//! Port of `src/scene/terrain.js` (`TerrainSystem`): the island's static
//! world. The caldera, basalt rocks, groves, reef, pier, shingle and craft
//! share one big pipeline (`TERRAIN_WGSL`, `shaders/terrain.wgsl`, the exact
//! upstream text; material chosen by the `SURFACE` override or the per-draw
//! `DrawConfig.mode`) plus a depth-only shadow pipeline. All geometry is
//! generated once on load; the inland valley is built on first use.
//!
//! Submodules port the land builders: [`geometry`] (`terrainGeometry.js`),
//! [`rocks`], [`coast`], [`derivatives`] (Gelatin `computeSurfaceDerivatives`),
//! [`valley`], [`headwaters`], [`crags`], [`pier`], [`ridge_runoff`],
//! [`valley_visibility`], [`rock_clearance`]. The props come from
//! [`crate::scene::groves`], [`crate::scene::pebbles`], [`crate::scene::wrack`],
//! [`crate::scene::intertidal`], [`crate::scene::reef`] (+ `reef_visibility`),
//! the craft from [`crate::scene::floater_meshes`] and
//! [`crate::scene::jet_ski_finish`].
//!
//! Frame host contract (what `main.js` does):
//! - `TerrainSystem::new(device, queue, inputs)` after the shore map, sky,
//!   caustics, shadow maps and `bakeWaterTextures` exist; it sets
//!   `shore.rock_field` (`uw-rock-boundaries`), reads `shore.extent`.
//! - Per frame: `sync_floaters(bodies)`, `set_track_bounds(..)`, `set_inland(..)`
//!   then, inside the passes: `draw_static_shadow` (sun shadow pass, group 0 =
//!   `shadows.sun_cam_buf`), `draw_floaters_shadow`, `draw_reflection(pass,
//!   refl_cam_buf, ..)` (planar reflection pass, 1x), `draw_main(pass, msaa, ..)`
//!   (opaque HDR pass: Rgba16Float + Depth32Float reversed-Z, greater-equal).
//! - The shared `WaterShared` uniform (`u_w`: camera, sun, shadow matrices,
//!   shore wave, rock params...) is written by the host (`water_shared`).
// Faithful translation of the JS loops and NaN-sensitive comparisons.
#![allow(clippy::manual_clamp, clippy::needless_range_loop, clippy::collapsible_if, clippy::neg_cmp_op_on_partial_ord, clippy::approx_constant, clippy::too_many_arguments)]

pub mod canopy; // uw5-canopy
pub mod coast;
pub mod crags;
pub mod derivatives;
pub mod geometry;
pub mod headwaters;
pub mod js;
pub mod pier;
pub mod ridge_runoff;
pub mod rock_clearance;
pub mod rocks;
pub mod valley;
pub mod valley_visibility;

use std::collections::HashMap;

use crate::engine::bind;
use crate::engine::samplers::Samplers;
use crate::scene::island_height::{hero_rock, island_height};
use crate::engine::frustum::aabb_in_frustum_f64 as aabb_in_frustum;
use crate::water::coastal_memory::cove_rocks;
use crate::water::rock_field::{self, bake_rock_field, bake_wave_paths, RockFieldInput, RockMesh};
use crate::water::shore_map::{f32_to_f16_array, ShoreMap};
use coast::{coast_indices, terrain_vertices, CoastTile};
use crate::scene::floater_meshes::{get_floater_template, FloaterKind, FLOATER_KINDS};
use crate::scene::groves::{build_river_groves, grove_contact, settle_groves, Groves, Plant};
use crate::scene::intertidal::{build_intertidal, RockMeshRef};
use crate::scene::jet_ski_finish::mark_jet_ski_fabric;
use crate::scene::pebbles::{build_pebbles, Tile, TiledMesh};
use crate::scene::reef_visibility::apply_reef_visibility;
use crate::scene::wrack::build_wrack;
use rocks::{build_rock_maps, compose_trs, near_depth, rock_eye_range, rock_level, IndexRange, RockLevel, RockPatch, RockRange, ShoreRock};

/// `TERRAIN_WGSL` (exact upstream text, `tools/extract-shaders.mjs`).
pub const TERRAIN_WGSL: &str = include_str!("../../shaders/terrain.wgsl");
/// uw5-canopy: the live build's `TERRAIN_WGSL` (`tools/live/extract-live.mjs`):
/// photo bark and leaf plates, crown and spray coverage, grove cross-fades.
pub const TERRAIN_WGSL_LIVE: &str = include_str!("../../shaders/live/terrain.wgsl");
/// uw5-rocks: the live build's TERRAIN_WGSL (`shaders/live/terrain.wgsl`, `tools/live/extract-live.mjs`).
pub const LIVE_TERRAIN_WGSL: &str = include_str!("../../shaders/live/terrain.wgsl");
/// `SHADOW_DEPTH_WGSL`.
pub const SHADOW_DEPTH_WGSL: &str = include_str!("../../shaders/terrain_shadow_depth.wgsl");
/// `MAX_FLOATER_INSTANCES`.
pub const MAX_FLOATER_INSTANCES: usize = 32;

/// Anything `interleavePNCA` + `pack` can read: `{ positions, normals, colors, indices }`.
pub trait MeshParts {
    fn parts(&self) -> (&[f32], &[f32], &[f32], &[u32]);
}
macro_rules! mesh_parts {
    ($($t:ty),*) => {$(
        impl MeshParts for $t {
            fn parts(&self) -> (&[f32], &[f32], &[f32], &[u32]) {
                (&self.positions, &self.normals, &self.colors, &self.indices)
            }
        }
    )*};
}
mesh_parts!(Mesh, crate::scene::groves::PlantMesh, TiledMesh, crate::scene::reef::ReefMesh);

/// Plain mesh arrays (`{ positions, normals, colors, indices }`).
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub colors: Vec<f32>,
    pub indices: Vec<u32>,
}

/// `heroRock`: the big surf rock on the swell-exposed coast (-15 deg).
pub fn hero() -> (f64, f64) {
    hero_rock()
}

/// `visible(planes, b)`.
fn visible(planes: Option<&[f32; 24]>, b: &[f64; 6]) -> bool {
    planes.is_none_or(|p| aabb_in_frustum(p, [b[0], b[1], b[2]], [b[3], b[4], b[5]]))
}

/// A packed range in a scenery buffer (`{ count, firstIndex, baseVertex }`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SceneRange {
    pub count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
}

/// A tiled packed range (`pebbles`, `crags`).
#[derive(Clone, Debug, Default)]
pub struct TiledRange {
    pub range: SceneRange,
    pub tiles: Vec<Tile>,
}

/// A clump of plants: a contiguous run of instance slots (`groups[]`).
#[derive(Clone, Debug)]
pub struct PlantGroup {
    pub template: SceneRange,
    pub proxy: Option<SceneRange>,
    pub first: usize,
    pub count: usize,
    pub bounds: [f64; 6],
    pub limit: f64,
    pub track_depth: Option<f64>,
    /// uw5-canopy (live): `template.closeLeaves`, `template.leafRange` and
    /// `rootBounds` (centre, radius) for `groveBands`; `single` is the leaf
    /// litter (`template === proxy`).
    pub close: Option<SceneRange>,
    pub leaf_range: bool,
    pub center: [f64; 3],
    pub radius: f64,
    pub single: bool,
}

/// `uploadScenery(...)` result.
pub struct Scenery {
    pub groups: Vec<PlantGroup>,
    pub grove_boxes: Option<Vec<f32>>,
    pub reef: Option<SceneRange>,
    /// uw4-live: `reef.garden` (live build), drawn after the reef.
    pub reef_garden: Option<SceneRange>,
    pub pier: Option<SceneRange>,
    pub pier_proxy: Option<SceneRange>,
    pub pebbles: TiledRange,
    pub crags: Option<TiledRange>,
    pub reef_bounds: [f64; 6],
    pub pier_bounds: [f64; 6],
    pub vb: wgpu::Buffer,
    pub ib: wgpu::Buffer,
}

/// `groveEnvelope(vertices, indices, template, proxy)`.
fn grove_envelope(vertices: &[f32], indices: &[u32], template: SceneRange, proxy: Option<SceneRange>) -> [f64; 6] {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for mesh in std::iter::once(template).chain(proxy) {
        for i in mesh.first_index..mesh.first_index + mesh.count {
            let k = (mesh.base_vertex as usize + indices[i as usize] as usize) * 9;
            for d in 0..3 {
                b[d] = js::min(b[d], vertices[k + d] as f64);
                b[d + 3] = js::max(b[d + 3], vertices[k + d] as f64);
            }
        }
    }
    b
}

/// `storeGroveBox(boxes, models, slot, b)`.
fn store_grove_box(boxes: &mut [f32], models: &[f32], slot: usize, b: &[f64; 6]) {
    for d in 0..3 {
        let m = slot * 16 + d;
        let margin = if d == 0 { 0.30 } else { 0.025 };
        let mut lo = models[m + 12] as f64 - margin;
        let mut hi = models[m + 12] as f64 + margin;
        for k in 0..3 {
            let a = models[m + 4 * k] as f64;
            lo += a * b[k + if a < 0.0 { 3 } else { 0 }];
            hi += a * b[k + if a < 0.0 { 0 } else { 3 }];
        }
        boxes[slot * 6 + d] = lo as f32;
        boxes[slot * 6 + d + 3] = hi as f32;
    }
}

fn plant_visible(planes: &[f32; 24], b: &[f32], slot: usize) -> bool {
    let k = slot * 6;
    let f = |i: usize| b[k + i] as f64;
    aabb_in_frustum(planes, [f(0), f(1), f(2)], [f(3), f(4), f(5)])
}

/// `drawGroveRun(pass, planes, b, range, first, count)`.
fn draw_grove_run(pass: &mut wgpu::RenderPass<'_>, planes: Option<&[f32; 24]>, boxes: Option<&[f32]>, range: SceneRange, mut first: usize, count: usize) {
    let mut end = first + count;
    if let (Some(planes), Some(b)) = (planes, boxes) {
        while first < end && !plant_visible(planes, b, first) {
            first += 1;
        }
        while first < end && !plant_visible(planes, b, end - 1) {
            end -= 1;
        }
    }
    if end > first && range.count > 0 {
        pass.draw_indexed(range.first_index..range.first_index + range.count, range.base_vertex, first as u32..end as u32);
    }
}

/// uw5-canopy: the live `drawGroveRun(pass, planes, b, range, first, count, flags)`:
/// trims invisible ends, splits long runs at culled gaps worth 6000
/// indices, and carries the band flags in the first instance (`<< 20`).
fn draw_grove_run_live(pass: &mut wgpu::RenderPass<'_>, planes: Option<&[f32; 24]>, boxes: Option<&[f32]>, range: Option<SceneRange>, mut first: usize, count: usize, flags: u32) {
    let Some(range) = range else { return };
    let mut end = first + count;
    let draw = |pass: &mut wgpu::RenderPass<'_>, n: usize, at: usize| {
        if n > 0 && range.count > 0 {
            let base = at as u32 + (flags << 20);
            pass.draw_indexed(range.first_index..range.first_index + range.count, range.base_vertex, base..base + n as u32);
        }
    };
    if let (Some(planes), Some(b)) = (planes, boxes) {
        while first < end && !plant_visible(planes, b, first) {
            first += 1;
        }
        while first < end && !plant_visible(planes, b, end - 1) {
            end -= 1;
        }
        if (end - first) * range.count as usize > 6000 {
            let mut gap = 0usize;
            for i in first + 1..end {
                if !plant_visible(planes, b, i) {
                    gap += 1;
                    continue;
                }
                if gap * range.count as usize >= 6000 {
                    draw(pass, i - gap - first, first);
                    first = i;
                }
                gap = 0;
            }
        }
    }
    if end > first {
        draw(pass, end - first, first);
    }
}

/// `drawPebbleTiles(pass, planes, range, surfaceOnly)`.
pub fn draw_pebble_tiles(pass: &mut wgpu::RenderPass<'_>, planes: Option<&[f32; 24]>, range: &TiledRange, surface_only: bool) {
    let (mut first, mut count) = (0u32, 0u32);
    let r = range.range;
    let flush = |pass: &mut wgpu::RenderPass<'_>, first: u32, count: u32| {
        if count > 0 {
            pass.draw_indexed(r.first_index + first..r.first_index + first + count, r.base_vertex, 0..1);
        }
    };
    for tile in &range.tiles {
        if (surface_only && tile.bounds[4] < 0.0) || !visible(planes, &tile.bounds) {
            continue;
        }
        if first + count != tile.first_index {
            flush(pass, first, count);
            first = tile.first_index;
            count = 0;
        }
        count += tile.index_count;
    }
    flush(pass, first, count);
}

/// `drawCoastRanges(pass, tiles, visibleTiles, planes)`.
fn draw_coast_ranges(pass: &mut wgpu::RenderPass<'_>, tiles: &[CoastTile], visible_tiles: &[bool], planes: Option<&[f32; 24]>) {
    let (mut first, mut end) = (0u32, 0u32);
    for (i, t) in tiles.iter().enumerate() {
        if !visible_tiles[i] {
            continue;
        }
        for r in &t.ranges {
            if !visible(planes, &r.bounds) {
                continue;
            }
            if r.first != end {
                if end > first {
                    pass.draw_indexed(first..end, 0, 0..1);
                }
                first = r.first;
            }
            end = r.end;
        }
    }
    if end > first {
        pass.draw_indexed(first..end, 0, 0..1);
    }
}

fn buffer_init(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    let size = (data.len() as u64).max(4).next_multiple_of(4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    if !data.is_empty() {
        let mut padded = data.to_vec();
        padded.resize(padded.len().next_multiple_of(4), 0);
        queue.write_buffer(&buf, 0, &padded);
    }
    buf
}

/// The inputs `uploadScenery` packs.
pub struct SceneryInput<'a> {
    pub groves: &'a Groves,
    pub reef: Option<crate::scene::reef::ReefMesh>,
    /// uw4-live: the live build's `reef.garden` (drawn with the reef).
    pub reef_garden: Option<crate::scene::reef::ReefMesh>,
    pub pier: Option<Mesh>,
    pub pier_proxy: Option<Mesh>,
    pub pebbles: TiledMesh,
    pub wrack: Option<TiledMesh>,
    pub colonies: Option<TiledMesh>,
    pub crags: Option<(&'a Mesh, Vec<Tile>)>,
    /// uw5-canopy (live): `fallLeaves(groves, heightAt)`.
    pub litter: Option<crate::scene::groves_live::Litter>,
}

/// `uploadScenery(device, heightAt, groves, models, slot, inland, rockField, crags, colonies)`
/// (the meshes are built by the caller).
pub fn pack_scenery(input: SceneryInput, models: &mut [f32], mut slot: usize, inland: bool) -> PackedScenery {
    if input.groves.canopy.is_some() {
        return pack_scenery_live(input, models, slot, inland); // uw5-canopy
    }
    let g = input.groves;
    let mut vertices: Vec<f32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut base_vertex = 0usize;
    let mut pack = |mesh: &dyn MeshParts, vertices: &mut Vec<f32>, indices: &mut Vec<u32>| -> SceneRange {
        let (positions, normals, colors, mesh_indices) = mesh.parts();
        vertices.extend(coast::interleave_pnca(positions, normals, (!colors.is_empty()).then_some(colors)));
        let range = SceneRange { count: mesh_indices.len() as u32, first_index: indices.len() as u32, base_vertex: base_vertex as i32 };
        indices.extend_from_slice(mesh_indices);
        base_vertex += positions.len() / 3;
        range
    };
    let mut groups = Vec::new();
    let mut grove_boxes = if inland { None } else { Some(vec![0.0f32; models.len() / 16 * 6]) };
    let mut place = |instances: &[Plant], template: SceneRange, proxy: Option<SceneRange>, cell: f64, radius: f64, height: f64, limit: f64, vertices: &[f32], indices: &[u32], models: &mut [f32], slot: &mut usize, boxes: &mut Option<Vec<f32>>| {
        let envelope = boxes.as_ref().map(|_| grove_envelope(vertices, indices, template, proxy));
        // JS Map keeps insertion order.
        let mut keys: Vec<i64> = Vec::new();
        let mut patches: HashMap<i64, Vec<Plant>> = HashMap::new();
        for p in instances {
            let key = (p.x / cell).floor() as i64 + 128 * (p.z / cell).floor() as i64;
            patches.entry(key).or_insert_with(|| {
                keys.push(key);
                Vec::new()
            });
            patches.get_mut(&key).unwrap().push(*p);
        }
        for key in keys {
            let patch = &patches[&key];
            let mut b = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            let first = *slot;
            for p in patch {
                let r = p.size * radius + 0.35;
                compose_trs([p.x, p.y, p.z], [0.0, p.yaw, 0.0], [p.size, p.height, p.size], models, *slot * 16);
                *slot += 1;
                if let (Some(bx), Some(env)) = (boxes.as_mut(), envelope.as_ref()) {
                    store_grove_box(bx, models, *slot - 1, env);
                }
                b[0] = js::min(b[0], p.x - r);
                b[3] = js::max(b[3], p.x + r);
                b[1] = js::min(b[1], p.y - p.height);
                b[4] = js::max(b[4], p.y + p.height * height);
                b[2] = js::min(b[2], p.z - r);
                b[5] = js::max(b[5], p.z + r);
            }
            groups.push(PlantGroup { template, proxy, first, count: patch.len(), bounds: b, limit, track_depth: None, close: None, leaf_range: false, center: [0.0; 3], radius: 0.0, single: false });
        }
    };
    let close = pack(&g.close, &mut vertices, &mut indices);
    let distant = pack(&g.distant, &mut vertices, &mut indices);
    place(&g.palms, close, Some(distant), 32.0, 8.0, 16.0, f64::INFINITY, &vertices, &indices, models, &mut slot, &mut grove_boxes);
    // `groves.bracken` is always built (coast and river groves).
    let ferns: Vec<Plant> = g.scrub.iter().filter(|p| p.bracken != Some(true)).copied().collect();
    let thicket = pack(&g.thicket, &mut vertices, &mut indices);
    let low_thicket = pack(&g.low_thicket, &mut vertices, &mut indices);
    place(&ferns, thicket, Some(low_thicket), 64.0, 3.0, 4.0, f64::INFINITY, &vertices, &indices, models, &mut slot, &mut grove_boxes);
    {
        let bracken: Vec<Plant> = g.scrub.iter().filter(|p| p.bracken == Some(true)).copied().collect();
        let a = pack(&g.bracken, &mut vertices, &mut indices);
        let b = pack(&g.low_bracken, &mut vertices, &mut indices);
        place(&bracken, a, Some(b), 64.0, 3.0, 4.0, f64::INFINITY, &vertices, &indices, models, &mut slot, &mut grove_boxes);
    }
    let marram = pack(&g.marram, &mut vertices, &mut indices);
    place(&g.grass, marram, None, 16.0, 0.65, 1.0, 80.0, &vertices, &indices, models, &mut slot, &mut grove_boxes);

    let reef = input.reef.as_ref().map(|m| pack(m, &mut vertices, &mut indices));
    let reef_garden = input.reef_garden.as_ref().map(|m| pack(m, &mut vertices, &mut indices)); // uw4-live
    let pier = input.pier.as_ref().map(|m| pack(m, &mut vertices, &mut indices));
    let pier_proxy = input.pier_proxy.as_ref().map(|m| pack(m, &mut vertices, &mut indices));
    // packShore(): wrack and colonies join the pebbles' tiled draw.
    let mut pebbles = TiledRange { range: pack(&input.pebbles, &mut vertices, &mut indices), tiles: input.pebbles.tiles.clone() };
    for mesh in [input.wrack.as_ref(), input.colonies.as_ref()].into_iter().flatten() {
        let block = pack(mesh, &mut vertices, &mut indices);
        for i in block.first_index..block.first_index + block.count {
            indices[i as usize] = (indices[i as usize] as i64 + block.base_vertex as i64 - pebbles.range.base_vertex as i64) as u32;
        }
        for tile in &mesh.tiles {
            pebbles.tiles.push(Tile { first_index: pebbles.range.count + tile.first_index, ..tile.clone() });
        }
        pebbles.range.count += block.count;
    }
    let crags = input.crags.map(|(m, tiles)| TiledRange { range: pack(m, &mut vertices, &mut indices), tiles });
    PackedScenery {
        groups,
        grove_boxes,
        reef,
        reef_garden,
        pier,
        pier_proxy,
        pebbles,
        crags,
        reef_bounds: [-25.0, -10.0, 214.0, 25.0, 0.0, 265.0],
        pier_bounds: [8.0, -5.0, 121.0, 25.0, 6.0, 168.0],
        vertices,
        indices,
    }
}

/// `uploadScenery` before the upload: packed vertices (PNCA) and indices.
pub struct PackedScenery {
    pub groups: Vec<PlantGroup>,
    pub grove_boxes: Option<Vec<f32>>,
    pub reef: Option<SceneRange>,
    /// uw4-live: `reef.garden` (live build), drawn after the reef.
    pub reef_garden: Option<SceneRange>,
    pub pier: Option<SceneRange>,
    pub pier_proxy: Option<SceneRange>,
    pub pebbles: TiledRange,
    pub crags: Option<TiledRange>,
    pub reef_bounds: [f64; 6],
    pub pier_bounds: [f64; 6],
    pub vertices: Vec<f32>,
    pub indices: Vec<u32>,
}

impl PackedScenery {
    /// The upload half of `uploadScenery` (`uw-coast-*` / `uw-valley-*` buffers).
    pub fn upload(self, device: &wgpu::Device, queue: &wgpu::Queue, inland: bool) -> Scenery {
        let label = if inland { "uw-valley" } else { "uw-coast" };
        Scenery {
            vb: buffer_init(device, queue, &format!("{label}-scenery"), bytemuck::cast_slice(&self.vertices), wgpu::BufferUsages::VERTEX),
            ib: buffer_init(device, queue, &format!("{label}-indices"), bytemuck::cast_slice(&self.indices), wgpu::BufferUsages::INDEX),
            groups: self.groups,
            grove_boxes: self.grove_boxes,
            reef: self.reef,
            reef_garden: self.reef_garden,
            pier: self.pier,
            pier_proxy: self.pier_proxy,
            pebbles: self.pebbles,
            crags: self.crags,
            reef_bounds: self.reef_bounds,
            pier_bounds: self.pier_bounds,
        }
    }
}

/// uw5-canopy: the live `uploadScenery` packing. Each template packs its
/// `closeLeaves` right after itself; leaf and bark vertices are packed for
/// the photo plates (`packLeaves`, `barkUV`); the cloud forest, upland
/// brush, coastal trees and leaf litter get their own clumps.
fn pack_scenery_live(input: SceneryInput, models: &mut [f32], mut slot: usize, inland: bool) -> PackedScenery {
    use crate::scene::groves::PlantMesh;
    let g = input.groves;
    let canopy_tpl = g.canopy.as_ref().expect("live templates");
    let mut vertices: Vec<f32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    fn pack_raw(mesh: &dyn MeshParts, vertices: &mut Vec<f32>, indices: &mut Vec<u32>) -> SceneRange {
        let (positions, normals, colors, mesh_indices) = mesh.parts();
        let base_vertex = vertices.len() / 9;
        vertices.extend(coast::interleave_pnca(positions, normals, (!colors.is_empty()).then_some(colors)));
        let range = SceneRange { count: mesh_indices.len() as u32, first_index: indices.len() as u32, base_vertex: base_vertex as i32 };
        indices.extend_from_slice(mesh_indices);
        range
    }
    /// `pack(mesh)` for a plant template: (range, closeLeaves range).
    fn pack_plant(mesh: &PlantMesh, vertices: &mut Vec<f32>, indices: &mut Vec<u32>) -> (SceneRange, Option<SceneRange>) {
        let base = vertices.len() / 9;
        let range = pack_raw(mesh, vertices, indices);
        canopy::pack_leaves(mesh, vertices, base);
        canopy::pack_bark(mesh, vertices, base);
        let close = mesh.close_leaves.as_deref().map(|c| pack_plant(c, vertices, indices).0);
        (range, close)
    }
    let mut groups: Vec<PlantGroup> = Vec::new();
    let mut grove_boxes = if inland { None } else { Some(vec![0.0f32; models.len() / 16 * 6]) };
    #[allow(clippy::too_many_arguments)]
    fn place(
        groups: &mut Vec<PlantGroup>, instances: &[Plant], template: (SceneRange, Option<SceneRange>), leaf_range: bool, proxy: Option<SceneRange>, mut cell: f64, radius: f64, height: f64,
        limit: f64, vertices: &[f32], indices: &[u32], models: &mut [f32], slot: &mut usize, boxes: &mut Option<Vec<f32>>,
    ) {
        let (tpl, close) = template;
        if close.is_some() {
            cell = cell.min(12.0);
        }
        let envelope = boxes.as_ref().map(|_| {
            let mut b = grove_envelope(vertices, indices, tpl, proxy);
            if let Some(c) = close {
                let e = grove_envelope(vertices, indices, c, None);
                for d in 0..3 {
                    b[d] = js::min(b[d], e[d]);
                    b[d + 3] = js::max(b[d + 3], e[d + 3]);
                }
            }
            b
        });
        let mut keys: Vec<i64> = Vec::new();
        let mut patches: HashMap<i64, Vec<Plant>> = HashMap::new();
        for p in instances {
            let key = (p.x / cell).floor() as i64 + 128 * (p.z / cell).floor() as i64;
            patches.entry(key).or_insert_with(|| {
                keys.push(key);
                Vec::new()
            });
            patches.get_mut(&key).unwrap().push(*p);
        }
        for key in keys {
            let patch = &patches[&key];
            let mut b = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            let first = *slot;
            for p in patch {
                let r = p.size * radius + 0.35;
                compose_trs([p.x, p.y, p.z], [0.0, p.yaw, 0.0], [p.size, p.height, p.size], models, *slot * 16);
                *slot += 1;
                if let (Some(bx), Some(env)) = (boxes.as_mut(), envelope.as_ref()) {
                    store_grove_box(bx, models, *slot - 1, env);
                    if p.forest {
                        let j = (*slot - 1) * 6;
                        for d in 0..3 {
                            b[d] = js::min(b[d], bx[j + d] as f64);
                            b[d + 3] = js::max(b[d + 3], bx[j + d + 3] as f64);
                        }
                        continue;
                    }
                }
                b[0] = js::min(b[0], p.x - r);
                b[3] = js::max(b[3], p.x + r);
                b[1] = js::min(b[1], p.y - p.height);
                b[4] = js::max(b[4], p.y + p.height * height);
                b[2] = js::min(b[2], p.z - r);
                b[5] = js::max(b[5], p.z + r);
            }
            let (center, radius) = canopy::root_bounds(patch);
            groups.push(PlantGroup { template: tpl, proxy, first, count: patch.len(), bounds: b, limit, track_depth: None, close, leaf_range, center, radius, single: false });
        }
    }
    macro_rules! place {
        ($inst:expr, $tpl:expr, $leaf:expr, $proxy:expr, $cell:expr, $radius:expr, $height:expr, $limit:expr) => {{
            let tpl = $tpl;
            let proxy = $proxy;
            place(&mut groups, $inst, tpl, $leaf, proxy, $cell, $radius, $height, $limit, &vertices, &indices, models, &mut slot, &mut grove_boxes);
        }};
    }
    let inf = f64::INFINITY;
    place!(&g.palms, pack_plant(&g.close, &mut vertices, &mut indices), false, Some(pack_plant(&g.distant, &mut vertices, &mut indices).0), 32.0, 8.0, 16.0, inf);
    let ferns: Vec<Plant> = g.scrub.iter().filter(|p| p.bracken != Some(true) && !p.upland && !p.canopy && !p.forest).copied().collect();
    place!(&ferns, pack_plant(&g.thicket, &mut vertices, &mut indices), false, Some(pack_plant(&g.low_thicket, &mut vertices, &mut indices).0), 64.0, 3.0, 4.0, inf);
    let bracken: Vec<Plant> = g.scrub.iter().filter(|p| p.bracken == Some(true) && !p.upland).copied().collect();
    place!(&bracken, pack_plant(&g.bracken, &mut vertices, &mut indices), false, Some(pack_plant(&g.low_bracken, &mut vertices, &mut indices).0), 64.0, 3.0, 4.0, inf);
    // settleGroves bins scrub southward: the beach-side trees draw first.
    let trees: Vec<Plant> = g.scrub.iter().rev().filter(|p| p.forest).copied().collect();
    place!(&trees, pack_plant(&canopy_tpl.forest, &mut vertices, &mut indices), true, Some(pack_plant(&canopy_tpl.low_forest, &mut vertices, &mut indices).0), 12.0, 3.0, 4.0, inf);
    let upland: Vec<Plant> = g.scrub.iter().filter(|p| p.upland).copied().collect();
    place!(&upland, pack_plant(&canopy_tpl.brush, &mut vertices, &mut indices), false, Some(pack_plant(&canopy_tpl.low_brush, &mut vertices, &mut indices).0), 48.0, 3.0, 4.0, inf);
    let coastal: Vec<Plant> = g.scrub.iter().filter(|p| p.canopy).copied().collect();
    place!(&coastal, pack_plant(&canopy_tpl.canopy, &mut vertices, &mut indices), false, Some(pack_plant(&canopy_tpl.low_canopy, &mut vertices, &mut indices).0), 32.0, 3.0, 4.0, inf);
    place!(&g.grass, pack_plant(&g.marram, &mut vertices, &mut indices), false, None, 16.0, 0.65, 1.0, 80.0);
    if let Some(litter) = &input.litter {
        let (template, _) = pack_plant(&litter.mesh, &mut vertices, &mut indices);
        if let Some(bx) = grove_boxes.as_mut() {
            for d in 0..6 {
                bx[d] = litter.bounds[d] as f32;
            }
        }
        groups.push(PlantGroup {
            template,
            proxy: Some(template),
            first: 0,
            count: 1,
            bounds: litter.bounds,
            limit: inf,
            track_depth: None,
            close: None,
            leaf_range: false,
            center: [0.0; 3],
            radius: 0.0,
            single: true,
        });
    }

    let reef = input.reef.as_ref().map(|m| pack_raw(m, &mut vertices, &mut indices));
    let reef_garden = input.reef_garden.as_ref().map(|m| pack_raw(m, &mut vertices, &mut indices));
    let pier = input.pier.as_ref().map(|m| pack_raw(m, &mut vertices, &mut indices));
    let pier_proxy = input.pier_proxy.as_ref().map(|m| pack_raw(m, &mut vertices, &mut indices));
    let mut pebbles = TiledRange { range: pack_raw(&input.pebbles, &mut vertices, &mut indices), tiles: input.pebbles.tiles.clone() };
    for mesh in [input.wrack.as_ref(), input.colonies.as_ref()].into_iter().flatten() {
        let block = pack_raw(mesh, &mut vertices, &mut indices);
        for i in block.first_index..block.first_index + block.count {
            indices[i as usize] = (indices[i as usize] as i64 + block.base_vertex as i64 - pebbles.range.base_vertex as i64) as u32;
        }
        for tile in &mesh.tiles {
            pebbles.tiles.push(Tile { first_index: pebbles.range.count + tile.first_index, ..tile.clone() });
        }
        pebbles.range.count += block.count;
    }
    let crags = input.crags.map(|(m, tiles)| TiledRange { range: pack_raw(m, &mut vertices, &mut indices), tiles });
    PackedScenery {
        groups,
        grove_boxes,
        reef,
        reef_garden,
        pier,
        pier_proxy,
        pebbles,
        crags,
        reef_bounds: [-25.0, -10.0, 214.0, 25.0, 0.0, 265.0],
        pier_bounds: [8.0, -5.0, 121.0, 25.0, 6.0, 168.0],
        vertices,
        indices,
    }
}

/// `uploadGroveContact(device, texture, groves, inland)`: layer 5, rows 0..128 (coast) or 128..256 (inland).
fn upload_grove_contact(queue: &wgpu::Queue, texture: &wgpu::Texture, groves: &Groves, inland: bool) {
    upload_contact_mask(queue, texture, &grove_contact(groves, inland), inland);
}

/// uw5-canopy: the live `uploadGroveContact` mask (`groveContact` then, on
/// the coast, `packRootShade`).
pub fn live_grove_contact(groves: &Groves, height_at: crate::scene::groves::HeightAt) -> Vec<f32> {
    let mut mask = crate::scene::groves::grove_contact_for(groves, false, crate::build::Build::Live);
    canopy::pack_root_shade(&mut mask, groves, height_at);
    mask
}

fn upload_contact_mask(queue: &wgpu::Queue, texture: &wgpu::Texture, mask: &[f32], inland: bool) {
    let data = f32_to_f16_array(mask);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: if inland { 128 } else { 0 }, z: 5 }, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256 * 8), rows_per_image: None },
        wgpu::Extent3d { width: 256, height: 128, depth_or_array_layers: 1 },
    );
}

/// A per-draw `DrawConfig` uniform and its group-1 bind groups (`mkDraw`).
pub struct DrawBinding {
    pub buf: wgpu::Buffer,
    pub bg: wgpu::BindGroup,
    /// Group 1 of the shadow pipeline with the same uniform (valley and ski only).
    pub shadow: Option<wgpu::BindGroup>,
}

/// An uploaded floater template (`floaterMeshes` entry).
pub struct FloaterMesh {
    pub kind: FloaterKind,
    pub vb: wgpu::Buffer,
    pub vertex_count: u32,
    pub ib: Option<(wgpu::Buffer, u32)>,
    pub draw: DrawBinding,
    pub start: usize,
    pub count: usize,
}

/// A floating body as `syncFloaters` reads it (`{ kind, matrix, waterBounds }`).
#[derive(Clone, Debug)]
pub struct FloaterBodyRef {
    pub kind: FloaterKind,
    pub matrix: [f32; 16],
    /// World bounds filled by WaterVisibility before the mirror pass, if any.
    pub water_bounds: Option<[f64; 6]>,
}

/// A rock spot (`spots[]`: scattered, hero or cove-local).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockSpot {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub s: f64,
    pub r: f64,
    pub hero: bool,
    pub local: bool,
}

/// One inland stone patch (`valley.patches[]`).
#[derive(Clone, Debug)]
pub struct ValleyPatch {
    pub bounds: [f64; 6],
    pub first: usize,
    pub scale: f64,
    pub main: i32,
    pub mirror: i32,
}

/// The inland scene built by `setInland(true)` (`this.valley`).
pub struct ValleyScene {
    pub height: valley::ValleyHeight,
    pub headwaters: headwaters::Headwaters,
    pub scenery: Scenery,
    /// Waterline footprints of the river stones (`rocks`).
    pub rocks: Vec<ShoreRock>,
    pub patches: Vec<ValleyPatch>,
    pub models: wgpu::Buffer,
    pub tiles: Vec<valley::ValleyTile>,
    pub vb: wgpu::Buffer,
    pub ib: wgpu::Buffer,
    pub groves: DrawBinding,
    pub stones: DrawBinding,
}

/// What `new TerrainSystem(device, sharedBuf, shore, sky, caustics, shadows,
/// samplers, msaa, sand, strata, shingle)` receives.
pub struct TerrainInputs<'a> {
    /// `sharedBuf`: the `WaterShared` uniform (2128 B).
    pub shared_buf: &'a wgpu::Buffer,
    /// Shore map; the terrain sets `shore.rock_field`.
    pub shore: &'a mut ShoreMap,
    pub sky_cube: &'a wgpu::TextureView,
    pub sky_irr_cube: &'a wgpu::TextureView,
    pub sky_pref_cube: &'a wgpu::TextureView,
    /// `caustics.nearView` / `caustics.deepView`.
    pub caustics_near: &'a wgpu::TextureView,
    pub caustics_deep: &'a wgpu::TextureView,
    /// `shadows.sunDepthView` / `floatDepthView` / `sunCamBuf` / `floatCamBuf`.
    pub sun_depth: &'a wgpu::TextureView,
    pub float_depth: &'a wgpu::TextureView,
    pub sun_cam_buf: &'a wgpu::Buffer,
    pub float_cam_buf: &'a wgpu::Buffer,
    pub samplers: &'a Samplers,
    pub msaa: u32,
    /// `tex.sand`, `tex.strata`, `tex.shingle` (`water::bake_textures`).
    pub sand: &'a wgpu::TextureView,
    pub strata: &'a wgpu::TextureView,
    pub shingle: &'a wgpu::TextureView,
    /// uw4-live: which upstream build's scenery to make.
    pub build: crate::build::Build,
    /// uw5-canopy: the live 24-layer sand/photo array (`tex.sand` of the live
    /// build). The live terrain (canopy, `TERRAIN_WGSL`) needs it; without it
    /// the terrain falls back to the src build.
    pub sand_array: Option<&'a wgpu::TextureView>,
}

/// Everything `mkBg0` needs again later (reflection and strand bind groups).
struct Bg0Sources {
    shared: wgpu::Buffer,
    lin_rep: wgpu::Sampler,
    lin_clamp: wgpu::Sampler,
    cmp: wgpu::Sampler,
    shore: [wgpu::TextureView; 3],
    caustics: [wgpu::TextureView; 2],
    sky: [wgpu::TextureView; 3],
    shadows: [wgpu::TextureView; 2],
    history: wgpu::TextureView,
    sand: wgpu::TextureView,
    rock_field: wgpu::TextureView,
    strata: wgpu::TextureView,
    shingle: wgpu::TextureView,
}

/// `class TerrainSystem`.
pub struct TerrainSystem {
    /// uw5-rocks: the upstream build this terrain reproduces (valley crags).
    pub build: crate::build::Build,
    pub caustic_strength: f64,
    /// `ter.heightAt` (shared with the floaters).
    pub height: std::sync::Arc<geometry::TerrainHeight>,
    pub ter_vb: wgpu::Buffer,
    pub ter_ib: wgpu::Buffer,
    pub ter_index_count: u32,
    pub ter_tiles: Vec<CoastTile>,
    pub mirror_tiles: Vec<CoastTile>,
    visible_tiles: Vec<bool>,
    pub world_aabb: [f64; 6],
    pub above_aabb: [f64; 6],
    pub rock_positions: Vec<f32>,
    pub rock_backend: &'static str,
    pub rock_levels: Vec<RockLevel>,
    pub rock_vb: wgpu::Buffer,
    pub rock_ib: wgpu::Buffer,
    pub rock_index_count: u32,
    pub rock_count: usize,
    pub floater_base_slot: usize,
    model_data: Vec<f32>,
    pub rocks_aabb: [f64; 6],
    pub rock_patches: Vec<RockPatch>,
    pub spots: Vec<RockSpot>,
    pub scenery: Scenery,
    pub boundary_tex: wgpu::Texture,
    pub shore_rocks: Vec<ShoreRock>,
    pub model_buf: wgpu::Buffer,
    pub rock_idx_tex: wgpu::Texture,
    rock_idx_view: wgpu::TextureView,
    pub rock_data_buf: wgpu::Buffer,
    pub floater_meshes: Vec<FloaterMesh>,
    bgl0: wgpu::BindGroupLayout,
    bgl1: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    pub main_cam_buf: wgpu::Buffer,
    sources: Bg0Sources,
    main_bg0: wgpu::BindGroup,
    refl_bg0: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    strand: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    pub ter_draw: DrawBinding,
    pub rock_draw: DrawBinding,
    pub grove_draw: DrawBinding,
    pub reef_draw: DrawBinding,
    pub pier_draw: DrawBinding,
    pub pebble_draw: DrawBinding,
    pub cliff_draw: DrawBinding,
    pipes: HashMap<u32, wgpu::RenderPipeline>,
    sh_bgl1: wgpu::BindGroupLayout,
    pub shadow_pipe: wgpu::RenderPipeline,
    sh_sun_bg0: wgpu::BindGroup,
    sh_float_bg0: wgpu::BindGroup,
    sh_ter_bg1: wgpu::BindGroup,
    sh_rock_bg1: wgpu::BindGroup,
    floater_groups: Vec<usize>,
    floater_bodies: Vec<FloaterBodyRef>,
    pub track_bounds: Option<[f64; 4]>,
    pub inland: bool,
    pub valley: Option<ValleyScene>,
    /// uw5-canopy: live terrain (canopy draws, grove bands) and `ridgeEye`.
    live: bool,
    ridge_eye: Option<[f64; 3]>,
}

/// Everything `new TerrainSystem` computes on the CPU before uploading
/// (island mesh, rock placement and index pool, scenery packing, rock field,
/// shelter maps). Split out so the parity tests can run without a GPU.
pub struct CoastCpu {
    pub ter: geometry::TerrainMesh,
    /// The island vertex buffer (`terInterleaved`).
    pub ter_vertices: Vec<f32>,
    pub coast: coast::CoastIndices,
    pub rock_mesh: Mesh,
    pub high: Mesh,
    pub levels: Vec<RockLevel>,
    pub rock_backend: &'static str,
    pub rock_vertices: Vec<f32>,
    pub rock_pool: Vec<u16>,
    pub spots: Vec<RockSpot>,
    pub scattered: usize,
    pub model_data: Vec<f32>,
    pub plant_slot: usize,
    pub floater_base_slot: usize,
    pub rock_patches: Vec<RockPatch>,
    pub rocks_aabb: [f64; 6],
    pub world_aabb: [f64; 6],
    pub above_aabb: [f64; 6],
    pub rock_field: Vec<f32>,
    pub groves: Groves,
    pub scenery: PackedScenery,
    pub shore_rocks: Vec<ShoreRock>,
    pub rock_maps: rocks::RockMaps,
    /// uw5-canopy (live): the packed coast contact strip (`groveContact` + `packRootShade`).
    pub grove_contact: Option<Vec<f32>>,
    /// uw5-rocks: live `scenery.nearContacts` (contact.mjs `bakeContactStrip([pebbles, wrack], heightAt)`).
    pub near_contacts: Option<Vec<f32>>,
}

impl CoastCpu {
    /// The CPU half of `new TerrainSystem(...)`; `shore_extent` is `shore.extent`.
    pub fn build(shore_extent: f64) -> Self {
        Self::build_for(shore_extent, crate::build::Build::Src)
    }

    /// uw4-live: the coast CPU build of either upstream build (`Live` adds `reef.garden`).
    pub fn build_for(shore_extent: f64, build: crate::build::Build) -> Self {
        // Inshore cell spacing is 1.875 m. Outer shelf cells widen with depth.
        let ter = geometry::build_terrain(320);
        let mut ter_interleaved = terrain_vertices(&ter);
        let ci = coast_indices(&ter.positions, &ter.indices, &ter.tiles);
                        let mut world_aabb = ter.aabb;
        let mut above_aabb = ter.above_aabb;
        let height_at = |x: f64, z: f64| ter.height.height_at(x, z);

        let mut rand = js::Lcg(7);
        let placed = rocks::place_rocks(90, &mut rand);
        let scattered = placed.len();
        let mut spots: Vec<RockSpot> = placed.iter().map(|p| RockSpot { x: p.x, y: p.y, z: p.z, s: p.s, r: 0.0, hero: false, local: false }).collect();
        let (hx, hz) = hero_rock();
        spots.push(RockSpot { x: hx, z: hz, y: island_height(hx, hz) - 1.6, s: 0.0, r: 0.0, hero: true, local: false });
        for rock in cove_rocks() {
            spots.push(RockSpot { x: rock.x, z: rock.z, r: rock.r, y: height_at(rock.x, rock.z), s: 0.0, hero: false, local: true });
        }
        let piles = pier::cove_piles();
        // covePiles.concat(coveRocks)
        let footprints: Vec<[f64; 3]> = piles.iter().map(|&(x, z, r)| [x, z, r]).chain(cove_rocks().iter().map(|r| [r.x, r.z, r.r])).collect();
        let mut groves = crate::scene::groves::build_groves_for(&height_at, &footprints, build); // uw5-canopy
        if build.is_live() {
            let roof = crate::scene::groves_live::headland_roof();
            crate::scene::groves_live::headland_groves(&mut groves, &height_at, -104.0, 186.0, &roof);
        }

        let rock_mesh = rocks::build_rock_geometry_for(19, false, false, build); // uw5-rocks
        let rock_positions = rock_mesh.positions.clone();
        let base_levels = rocks::build_rock_levels(&rock_mesh);
        let levels = base_levels.levels.clone();
        // Surf rock and the main Beach walk boulder share the refined cut.
        let high = rocks::build_foreground_rock_for(build); // uw5-rocks
        let is_high: Vec<bool> = spots.iter().enumerate().map(|(i, s)| s.hero || i == scattered + 1).collect();
        let high_lods = rocks::build_rock_levels(&high);
        let base_n = rock_mesh.positions.len() / 3;
        let mut positions = rock_mesh.positions.clone();
        positions.extend_from_slice(&high.positions);
        let base_range = RockRange { first_index: levels[0].first_index, count: levels[0].count, vertex_start: 0, vertex_end: base_n };
        let high_range = RockRange { first_index: base_levels.pool.len() as u32, count: high_lods.levels[0].count, vertex_start: base_n, vertex_end: positions.len() / 3 };
        let mut pool = base_levels.pool.clone();
        pool.extend(high_lods.pool[..high_range.count as usize].iter().map(|&i| base_n as u32 + i));
        let mut rock_interleaved = coast::interleave_pnca(&rock_mesh.positions, &rock_mesh.normals, Some(&rock_mesh.colors));
        rock_interleaved.extend(coast::interleave_pnca(&high.positions, &high.normals, Some(&high.colors)));
        let rock_count = spots.len();

        // Model matrices: [identity, rocks, grove instances, dynamic floaters].
        let plant_slot = 1 + rock_count;
        let floater_base_slot = plant_slot + groves.palms.len() + groves.scrub.len() + groves.grass.len();
        let total_slots = floater_base_slot + MAX_FLOATER_INSTANCES;
        let mut model_data = vec![0.0f32; total_slots * 16];
        model_data[0] = 1.0;
        model_data[5] = 1.0;
        model_data[10] = 1.0;
        model_data[15] = 1.0;
        let mut rocks_aabb = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let mut rock_patches: Vec<RockPatch> = Vec::new();
        for i in 0..spots.len() {
            let euler = [rand.next() * 0.6, rand.next() * std::f64::consts::PI * 2.0, rand.next() * 0.6];
            let s = spots[i];
            let sc = if s.hero {
                [9.0, 6.0, 7.5]
            } else if s.local {
                [s.r * 1.12, s.r * (0.83 + rand.next() * 0.29), s.r * 0.98]
            } else {
                let a = s.s * (0.8 + rand.next() * 0.6);
                let b = s.s * (0.5 + rand.next() * 0.5);
                let c = s.s * (0.8 + rand.next() * 0.6);
                [a, b, c]
            };
            compose_trs([s.x, s.y, s.z], euler, sc, &mut model_data, (1 + i) * 16);
            if !s.local {
                spots[i].r = (0.95 * (sc[0] + sc[2])) / 2.0;
            }
            let rad = js::max_of(&sc) * 1.6;
            let ra = &mut rocks_aabb;
            if s.x - rad < ra[0] {
                ra[0] = s.x - rad;
            }
            if s.y - rad < ra[1] {
                ra[1] = s.y - rad;
            }
            if s.z - rad < ra[2] {
                ra[2] = s.z - rad;
            }
            if s.x + rad > ra[3] {
                ra[3] = s.x + rad;
            }
            if s.y + rad > ra[4] {
                ra[4] = s.y + rad;
            }
            if s.z + rad > ra[5] {
                ra[5] = s.z + rad;
            }
            let detailed = is_high[i];
            let boundary = s.local && ((i - scattered - 1).is_multiple_of(3) || is_high[i] != is_high[i - 1]);
            if (i < scattered && i % 4 == 0) || s.hero || boundary {
                rock_patches.push(RockPatch {
                    first: i,
                    count: 0,
                    scale: 0.0,
                    main: -1,
                    mirror: -1,
                    fixed_surface: s.local || s.hero,
                    range: if detailed { high_range } else { base_range },
                    views: if detailed { Some(rocks::rock_eye_cells(s.hero)) } else { None },
                    bounds: [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
                    mirror_range: IndexRange::default(),
                    track_depth: None,
                });
            }
            let patch = rock_patches.last_mut().expect("first spot opens a patch");
            patch.scale = js::max_of(&[patch.scale, sc[0], sc[1], sc[2]]);
            patch.count += 1;
            let b = &mut patch.bounds;
            b[0] = js::min(b[0], s.x - rad);
            b[3] = js::max(b[3], s.x + rad);
            b[1] = js::min(b[1], s.y - rad);
            b[4] = js::max(b[4], s.y + rad);
            b[2] = js::min(b[2], s.z - rad);
            b[5] = js::max(b[5], s.z + rad);
        }
        let rock_pool = rocks::rock_indices(&positions, &pool, &model_data, &mut rock_patches);
        // Both near-field boundaries from the transformed rock triangles.
        let base_mesh = RockMesh { positions: &rock_mesh.positions, indices: &rock_mesh.indices };
        let high_mesh = RockMesh { positions: &high.positions, indices: &high.indices };
        let per_spot: Vec<RockMesh> = is_high.iter().map(|&h| if h { high_mesh } else { base_mesh }).collect();
        let raw = bake_rock_field(&RockFieldInput { base: base_mesh, meshes: Some(&per_spot), models: &model_data, spot_count: spots.len(), hero_rock: (hx, hz), size: 256 });
        let mut rock_field_data = bake_wave_paths(&raw, 256, 5);
        let spot_meshes: Vec<&[f32]> = is_high.iter().map(|&h| if h { &high.positions[..] } else { &rock_mesh.positions[..] }).collect();
        crate::scene::groves::settle_groves_for(&mut groves, &height_at, &rock_positions, &model_data[16..plant_slot * 16], false, Some(&spot_meshes), build); // uw5-canopy
        if build.is_live() {
            canopy::forest_contact(&ter.positions, &mut ter_interleaved, &groves.scrub); // uw5-canopy
        }
        let colonies = build_intertidal(RockMeshRef { positions: &high.positions, indices: &high.indices }, &model_data, &[scattered + 1, scattered + 2]);
        // uploadScenery: reef (+ visibility), pier, proxy, then pebbles and wrack
        // shade the rock field in place before it is uploaded.
        let (mut reef, reef_garden) = crate::scene::reef::build_reef_for(&height_at, true, build); // uw4-live
        apply_reef_visibility(&mut reef.colors);
        let pier_mesh = pier::build_pier(&height_at, false);
        let pier_proxy = pier::build_pier(&height_at, true);
        let pebbles = build_pebbles(&height_at, false, Some(&mut rock_field_data));
        let wrack = build_wrack(&height_at, Some(&mut rock_field_data));
        // uw5-canopy: `fallLeaves` after the wrack, `groves.fallen` for the root shade.
        let litter = if build.is_live() { crate::scene::groves_live::fall_leaves(&groves, &height_at) } else { None };
        groves.fallen = litter.as_ref().map(|l| l.shade.clone());
        // uw5-rocks: live `nearContacts: inland ? null : bakeContactStrip([pebbles, wrack], heightAt)`.
        let near_contacts = build.is_live().then(|| crate::scene::contact::bake_contact_strip(&[(&pebbles.positions, &pebbles.indices), (&wrack.positions, &wrack.indices)], &height_at));
        let input = SceneryInput {
            groves: &groves,
            reef: Some(reef),
            reef_garden, // uw4-live
            pier: Some(pier_mesh),
            pier_proxy: Some(pier_proxy),
            pebbles,
            wrack: Some(wrack),
            colonies: Some(colonies),
            crags: None,
            litter,
        };
        let scenery = pack_scenery(input, &mut model_data, plant_slot, false);
        let grove_contact = build.is_live().then(|| live_grove_contact(&groves, &height_at));
        let mut bounds: Vec<[f64; 6]> = vec![rocks_aabb, scenery.pier_bounds];
        bounds.extend(scenery.groups.iter().map(|g| g.bounds));
        bounds.extend(scenery.pebbles.tiles.iter().map(|t| t.bounds));
        for b in &bounds {
            for k in 0..3 {
                world_aabb[k] = js::min(world_aabb[k], b[k]);
                world_aabb[k + 3] = js::max(world_aabb[k + 3], b[k + 3]);
                above_aabb[k] = js::min(above_aabb[k], b[k]);
                above_aabb[k + 3] = js::max(above_aabb[k + 3], b[k + 3]);
            }
        }
        above_aabb[1] = -0.5;
        let mut shore_rocks: Vec<ShoreRock> = spots
            .iter()
            .filter(|s| !s.hero && island_height(s.x, s.z) > -3.0 && island_height(s.x, s.z) < 2.5)
            .map(|s| ShoreRock { x: s.x, z: s.z, r: s.r })
            .collect();
        shore_rocks.extend(piles.iter().map(|&(x, z, r)| ShoreRock { x, z, r }));

        // Rock swash shelter maps.
        let rock_maps = build_rock_maps(&shore_rocks, shore_extent, 512);
        CoastCpu {
            ter_vertices: ter_interleaved,
            coast: ci,
            levels,
            rock_backend: base_levels.backend,
            rock_vertices: rock_interleaved,
            rock_pool,
            spots,
            scattered,
            model_data,
            plant_slot,
            floater_base_slot,
            rock_patches,
            rocks_aabb,
            world_aabb,
            above_aabb,
            rock_field: rock_field_data,
            groves,
            scenery,
            shore_rocks,
            rock_maps,
            grove_contact,
            rock_mesh,
            high,
            ter,
            near_contacts, // uw5-rocks
        }
    }
}

impl TerrainSystem {
    /// `new TerrainSystem(device, sharedBuf, shore, sky, caustics, shadows, samplers, msaa, sand, strata, shingle)`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, inp: TerrainInputs<'_>) -> Self {
        // uw5-canopy: the live terrain needs the photo sand array.
        let build = if inp.sand_array.is_some() { inp.build } else { crate::build::Build::Src };
        let live = build.is_live();
        let cpu = CoastCpu::build_for(inp.shore.extent(), build);
        let CoastCpu { grove_contact, ter, ter_vertices, coast: ci, levels, rock_backend, rock_vertices, rock_pool, spots, model_data, floater_base_slot, rock_patches, rocks_aabb, world_aabb, above_aabb, rock_field: rock_field_data, groves, scenery, shore_rocks, rock_maps: rm, rock_mesh, near_contacts, .. } = cpu;
        let ter_vb = buffer_init(device, queue, "uw-terrain-vb", bytemuck::cast_slice(&ter_vertices), wgpu::BufferUsages::VERTEX);
        let ter_ib = buffer_init(device, queue, "uw-terrain-ib", bytemuck::cast_slice(&ci.packed), wgpu::BufferUsages::INDEX);
        let ter_index_count = ter.indices.len() as u32;
        let visible_tiles = vec![false; ter.tiles.len()];
        let rock_vb = buffer_init(device, queue, "uw-rock-vb", bytemuck::cast_slice(&rock_vertices), wgpu::BufferUsages::VERTEX);
        let rock_ib = buffer_init(device, queue, "uw-rock-ib", bytemuck::cast_slice(&rock_pool), wgpu::BufferUsages::INDEX);
        let rock_index_count = levels[0].count;
        let rock_count = spots.len();
        let rock_positions = rock_mesh.positions;
        let scenery = scenery.upload(device, queue, false);
        let (boundary_tex, rock_field_view) = rock_field::upload_rock_boundaries_layers(device, queue, &rock_field_data, 256, if live { 16 } else { 6 }); // uw5-canopy
        match &grove_contact {
            Some(mask) => upload_contact_mask(queue, &boundary_tex, mask, false), // uw5-canopy
            None => upload_grove_contact(queue, &boundary_tex, &groves, false),
        }
        if let Some(near) = &near_contacts {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &boundary_tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: 6 }, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&crate::water::shore_map::f32_to_f16_array(near)),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256 * 8), rows_per_image: Some(256) },
                wgpu::Extent3d { width: 256, height: 256, depth_or_array_layers: crate::scene::contact::CONTACT_LAYERS },
            );
        }
        inp.shore.rock_field = Some(rock_field_view.clone());
        let model_buf = buffer_init(device, queue, "uw-terrain-models", bytemuck::cast_slice(&model_data), wgpu::BufferUsages::STORAGE);
        // Rock swash shelter maps.
        let rock_idx_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uw-rock-idx"),
            size: wgpu::Extent3d { width: rm.size as u32, height: rm.size as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Sint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &rock_idx_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&rm.idx),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(rm.size as u32 * 4), rows_per_image: Some(rm.size as u32) },
            wgpu::Extent3d { width: rm.size as u32, height: rm.size as u32, depth_or_array_layers: 1 },
        );
        let rock_idx_view = rock_idx_tex.create_view(&Default::default());
        let rock_data_buf = buffer_init(device, queue, "uw-rock-data", bytemuck::cast_slice(&rm.data), wgpu::BufferUsages::STORAGE);

        // uw5-rocks: the live build draws the coast and valley with the live
        // TERRAIN_WGSL (realism rocks/materials/contact, photo plates); it
        // needs the 24-layer photo sand array (`tools/live/materials.mjs`).
        let live_shader = inp.build.is_live() && inp.sand_array.is_some();
        // Pipelines & bind groups.
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let vf = S::VERTEX | S::FRAGMENT;
        let f = S::FRAGMENT;
        let int_tex = wgpu::BindGroupLayoutEntry {
            binding: 13,
            visibility: f,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Sint, view_dimension: D::D2, multisampled: false },
            count: None,
        };
        let bgl0 = bind::layout(
            device,
            "uw-terrain-bgl0",
            &[
                bind::uniform(0, vf),
                bind::uniform(1, vf),
                bind::sampler(2, f, wgpu::SamplerBindingType::Filtering),
                bind::sampler(3, f, wgpu::SamplerBindingType::Filtering),
                bind::sampler(4, f, wgpu::SamplerBindingType::Comparison),
                bind::tex(5, f, D::D2),
                bind::tex(6, f, D::D2),
                bind::tex(7, f, D::D2),
                bind::tex(8, f, D::D2),
                bind::tex(9, f, D::D2),
                bind::tex(10, f, D::Cube),
                bind::depth(11, f),
                bind::depth(12, f),
                int_tex,
                bind::storage(14, f, true),
                bind::tex(15, f, D::Cube),
                bind::tex(16, f, D::Cube),
                bind::tex(17, f, D::D2Array),
                bind::tex(18, f, if live { D::D2Array } else { D::D2 }), // uw5-canopy
                bind::tex(19, f, D::D2Array),
                bind::tex(20, f, D::D2),
                bind::tex(21, f, D::D2),
            ],
        );
        let bgl1 = bind::layout(device, "uw-terrain-bgl1", &[bind::uniform(0, vf), bind::storage(1, S::VERTEX, true)]);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-terrain"), bind_group_layouts: &[Some(&bgl0), Some(&bgl1)], immediate_size: 0 });
        let module = bind::module(device, "uw-terrain", if live { TERRAIN_WGSL_LIVE } else { TERRAIN_WGSL }); // uw5-canopy
        let main_cam_buf = buffer_init(device, queue, "uw-terrain-main-cam", &[0u8; 144], wgpu::BufferUsages::UNIFORM);
        let sources = Bg0Sources {
            shared: inp.shared_buf.clone(),
            lin_rep: inp.samplers.lin_rep.clone(),
            lin_clamp: inp.samplers.lin_clamp.clone(),
            cmp: inp.samplers.cmp.clone(),
            shore: [inp.shore.texture.clone(), inp.shore.travel.clone(), inp.shore.surf.clone()],
            caustics: [inp.caustics_near.clone(), inp.caustics_deep.clone()],
            sky: [inp.sky_cube.clone(), inp.sky_irr_cube.clone(), inp.sky_pref_cube.clone()],
            shadows: [inp.sun_depth.clone(), inp.float_depth.clone()],
            history: inp.shore.history.clone(),
            sand: inp.sand_array.filter(|_| live).unwrap_or(inp.sand).clone(), // uw5-canopy
            rock_field: rock_field_view,
            strata: inp.strata.clone(),
            shingle: inp.shingle.clone(),
        };
        let mk_bg0 = |cam: &wgpu::Buffer, bed: &wgpu::TextureView| make_bg0(device, &bgl0, &sources, cam, bed, &rock_idx_view, &rock_data_buf);
        let main_bg0 = mk_bg0(&main_cam_buf, &sources.shingle);

        let mk_draw = |mode: u32, base: u32, rough: f32, metal: f32, models: &wgpu::Buffer| make_draw(device, queue, &bgl1, mode, base, rough, metal, models);
        let ter_draw = mk_draw(0, 0, 0.92, 0.0, &model_buf);
        let rock_draw = mk_draw(1, 1, 0.85, 0.0, &model_buf);
        let grove_draw = mk_draw(3, 0, 0.74, 0.0, &model_buf);
        let reef_draw = mk_draw(4, 0, 0.76, 0.0, &model_buf);
        let pier_draw = mk_draw(5, 0, 0.66, 0.0, &model_buf);
        let pebble_draw = mk_draw(7, 0, 0.6, 0.0, &model_buf);
        let cliff_draw = mk_draw(8, 0, 0.83, 0.0, &model_buf);

        // Shadow depth-only pipeline.
        let sh_bgl0 = bind::layout(device, "uw-terrain-sh-bgl0", &[bind::uniform(0, S::VERTEX)]);
        let sh_bgl1 = bind::layout(device, "uw-terrain-sh-bgl1", &[bind::uniform(0, S::VERTEX), bind::storage(1, S::VERTEX, true)]);
        let sh_module = bind::module(device, "uw-terrain-shadow", SHADOW_DEPTH_WGSL);
        let sh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-terrain-shadow"), bind_group_layouts: &[Some(&sh_bgl0), Some(&sh_bgl1)], immediate_size: 0 });
        let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("uw-terrain-shadow"),
            layout: Some(&sh_layout),
            vertex: wgpu::VertexState {
                module: &sh_module,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 36,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 }],
                })],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 },
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sh_sun_bg0 = bind::group(device, "uw-terrain-sh-sun", &sh_bgl0, &[inp.sun_cam_buf.as_entire_binding()]);
        let sh_float_bg0 = bind::group(device, "uw-terrain-sh-float", &sh_bgl0, &[inp.float_cam_buf.as_entire_binding()]);
        let sh_ter_bg1 = bind::group(device, "uw-terrain-sh-ter", &sh_bgl1, &[ter_draw.buf.as_entire_binding(), model_buf.as_entire_binding()]);
        let sh_rock_bg1 = bind::group(device, "uw-terrain-sh-rock", &sh_bgl1, &[rock_draw.buf.as_entire_binding(), model_buf.as_entire_binding()]);

        // Floater template meshes (4 kinds).
        let floater_meshes: Vec<FloaterMesh> = FLOATER_KINDS
            .iter()
            .map(|&kind| {
                let tpl = get_floater_template(kind);
                let mut vdata = coast::interleave_pnca(&tpl.mesh.positions, &tpl.mesh.normals, (!tpl.mesh.colors.is_empty()).then_some(&tpl.mesh.colors[..]));
                let jet = kind == FloaterKind::JetSki;
                if jet {
                    mark_jet_ski_fabric(tpl.mesh.rider_vertex, tpl.mesh.helmet_vertex, &mut vdata);
                }
                let vb = buffer_init(device, queue, "uw-floater-vb", bytemuck::cast_slice(&vdata), wgpu::BufferUsages::VERTEX);
                // The untransformed src builds no render indices for any floater.
                let ib = None;
                let mut draw = make_draw(device, queue, &bgl1, if jet { 6 } else { 2 }, floater_base_slot as u32, tpl.rough as f32, tpl.metal as f32, &model_buf);
                if jet {
                    draw.shadow = Some(bind::group(device, "uw-ski-shadow", &sh_bgl1, &[draw.buf.as_entire_binding(), model_buf.as_entire_binding()]));
                }
                FloaterMesh { kind, vb, vertex_count: (tpl.mesh.positions.len() / 3) as u32, ib, draw, start: 0, count: 0 }
            })
            .collect();

        let mut sys = TerrainSystem {
            build: inp.build, // uw5-rocks
            caustic_strength: 1.0,
            height: std::sync::Arc::new(ter.height),
            ter_vb,
            ter_ib,
            ter_index_count,
            ter_tiles: ci.main,
            mirror_tiles: ci.mirror,
            visible_tiles,
            world_aabb,
            above_aabb,
            rock_positions,
            rock_backend,
            rock_levels: levels,
            rock_vb,
            rock_ib,
            rock_index_count,
            rock_count,
            floater_base_slot,
            model_data,
            rocks_aabb,
            rock_patches,
            spots,
            scenery,
            boundary_tex,
            shore_rocks,
            model_buf,
            rock_idx_tex,
            rock_idx_view,
            rock_data_buf,
            floater_meshes,
            bgl0,
            bgl1,
            layout,
            module,
            main_cam_buf,
            sources,
            main_bg0,
            refl_bg0: Vec::new(),
            strand: None,
            ter_draw,
            rock_draw,
            grove_draw,
            reef_draw,
            pier_draw,
            pebble_draw,
            cliff_draw,
            pipes: HashMap::new(),
            sh_bgl1,
            shadow_pipe,
            sh_sun_bg0,
            sh_float_bg0,
            sh_ter_bg1,
            sh_rock_bg1,
            floater_groups: Vec::new(),
            floater_bodies: Vec::new(),
            track_bounds: None,
            inland: false,
            valley: None,
            live,
            ridge_eye: None,
        };
        let msaa = inp.msaa;
        sys.get_pipeline(device, msaa, false, 255, false);
        sys.get_pipeline(device, msaa, true, 3, false);
        sys.get_pipeline(device, 1, false, 255, false);
        sys.get_pipeline(device, 1, true, 3, false);
        for mode in [0, 1, 3] {
            sys.get_pipeline(device, msaa, mode == 3, mode, true);
            sys.get_pipeline(device, 1, mode == 3, mode, true);
        }
        for mode in [0, 1, 4, 5, 7] {
            sys.get_pipeline(device, msaa, false, mode, false);
            sys.get_pipeline(device, 1, false, mode, false);
        }
        if live {
            // uw5-canopy: crowns (10), sprays (9) and grove transitions (11).
            for mode in [9, 10, 11] {
                for coast in [true, false] {
                    sys.get_pipeline(device, msaa, true, mode, coast);
                    sys.get_pipeline(device, 1, true, mode, coast);
                }
            }
        }
        sys
    }

    /// `heightAt(x, z)`: the rendered island surface.
    pub fn height_at(&self, x: f64, z: f64) -> f64 {
        self.height.height_at(x, z)
    }

    /// `getPipeline(msaa, twoSided = false, mode = twoSided ? 3 : 255, coastMain = false)`.
    /// Pipelines are created up front in `new`; a miss compiles one (needs the device).
    pub fn get_pipeline(&mut self, device: &wgpu::Device, msaa: u32, two_sided: bool, mode: u32, coast_main: bool) -> wgpu::RenderPipeline {
        let key = pipe_key(msaa, two_sided, mode, coast_main);
        self.pipes
            .entry(key)
            .or_insert_with(|| {
                // uw5-canopy: modes 9/10/11 are grove draws (SURFACE 3) with their own fragment entry.
                let surface = if (9..=11).contains(&mode) { 3 } else { mode };
                let constants = [("SURFACE", surface as f64), ("COAST_MAIN", if coast_main { 1.0 } else { 0.0 })];
                let entry = match mode {
                    11 => "fs_grove_transition",
                    10 if msaa > 1 => "fs_crown",
                    10 => "fs_crown_single",
                    9 if msaa > 1 => "fs_sprays",
                    9 => "fs_sprays_single",
                    _ => "fs_terrain",
                };
                let buffers = [Some(wgpu::VertexBufferLayout {
                    array_stride: 36,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 24, shader_location: 2 },
                    ],
                })];
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("uw-terrain"),
                    layout: Some(&self.layout),
                    vertex: wgpu::VertexState {
                        module: &self.module,
                        entry_point: Some("vs_terrain"),
                        compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &self.module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                        targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: if two_sided { None } else { Some(wgpu::Face::Back) },
                        front_face: wgpu::FrontFace::Ccw,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: msaa, alpha_to_coverage_enabled: msaa > 1 && (mode == 9 || mode == 10), ..Default::default() },
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone()
    }

    /// Cached pipeline lookup during a pass (all variants the draws use are built in `new`).
    fn pipe(&self, msaa: u32, two_sided: bool, mode: u32, coast_main: bool) -> &wgpu::RenderPipeline {
        self.pipes.get(&pipe_key(msaa, two_sided, mode, coast_main)).unwrap_or_else(|| panic!("terrain pipeline msaa {msaa} mode {mode} not prepared; call get_pipeline first"))
    }

    /// `syncFloaters(bodies)`: active floater transforms grouped by kind, one upload.
    pub fn sync_floaters(&mut self, queue: &wgpu::Queue, bodies: &[FloaterBodyRef]) {
        self.floater_groups.clear();
        if bodies.is_empty() {
            self.floater_bodies.clear();
            return;
        }
        self.floater_bodies.clear();
        let mut slot = 0;
        for (fi, &kind) in FLOATER_KINDS.iter().enumerate() {
            let start = slot;
            for b in bodies {
                if b.kind != kind || slot >= MAX_FLOATER_INSTANCES {
                    continue;
                }
                let o = (self.floater_base_slot + slot) * 16;
                self.model_data[o..o + 16].copy_from_slice(&b.matrix);
                self.floater_bodies.push(b.clone());
                slot += 1;
            }
            if slot > start {
                let fm = &mut self.floater_meshes[fi];
                fm.start = start;
                fm.count = slot - start;
                self.floater_groups.push(fi);
            }
        }
        if slot > 0 {
            let o = self.floater_base_slot * 16;
            queue.write_buffer(&self.model_buf, (o * 4) as u64, bytemuck::cast_slice(&self.model_data[o..o + slot * 16]));
        }
    }

    /// `setTrackBounds(bounds)`: pick detail from the nearest approach along a camera track.
    pub fn set_track_bounds(&mut self, bounds: Option<[f64; 4]>) {
        if bounds.is_none() && self.track_bounds.is_none() {
            return;
        }
        self.track_bounds = bounds;
        let distance = |b: &[f64; 6]| bounds.map(|t| 0.9 * js::hypot2(js::max_of(&[0.0, b[0] - t[2], t[0] - b[3]]), js::max_of(&[0.0, b[2] - t[3], t[1] - b[5]])));
        for g in &mut self.scenery.groups {
            g.track_depth = distance(&g.bounds);
        }
        for p in &mut self.rock_patches {
            p.track_depth = distance(&p.bounds);
            p.main = -1;
            p.mirror = -1;
        }
    }

    /// `_drawCulledStatic(renderPass, msaa, bg0, bundleKey, viewProj, aboveOnly, height, seaClip, eye)`.
    #[allow(clippy::too_many_arguments)]
    fn draw_culled_static(&mut self, pass: &mut wgpu::RenderPass<'_>, msaa: u32, bg0: &wgpu::BindGroup, view_proj: Option<&[f32; 16]>, above_only: bool, height: f64, sea_clip: bool, eye: Option<[f64; 3]>) {
        let planes = view_proj.map(crate::engine::frustum::extract_frustum_planes_rz);
        let pl = planes.as_ref();
        self.draw_props(pass, msaa, bg0, pl);
        self.draw_scenery(pass, view_proj, pl, msaa, Some(bg0), above_only, false);
        if view_proj.is_none() {
            // Upstream records a render bundle for this case (terrain + all rock
            // sources at full detail); the same draws are issued directly.
            pass.set_pipeline(self.pipe(msaa, false, 255, false));
            pass.set_bind_group(0, bg0, &[]);
            pass.set_bind_group(1, &self.ter_draw.bg, &[]);
            pass.set_vertex_buffer(0, self.ter_vb.slice(..));
            pass.set_index_buffer(self.ter_ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.ter_index_count, 0, 0..1);
            pass.set_bind_group(1, &self.rock_draw.bg, &[]);
            pass.set_vertex_buffer(0, self.rock_vb.slice(..));
            pass.set_index_buffer(self.rock_ib.slice(..), wgpu::IndexFormat::Uint16);
            self.draw_rock_sources(pass);
            return;
        }
        if !visible(pl, if above_only { &self.above_aabb } else { &self.world_aabb }) {
            return;
        }
        let rocks_vis = visible(pl, &self.rocks_aabb);
        let tiles = if sea_clip { &self.mirror_tiles } else { &self.ter_tiles };
        let mut vis_count = 0;
        self.visible_tiles.resize(tiles.len().max(self.visible_tiles.len()), false);
        for (i, t) in tiles.iter().enumerate() {
            let a = &t.aabb;
            self.visible_tiles[i] = (!above_only || a[4] > -0.5) && visible(pl, a);
            vis_count += self.visible_tiles[i] as usize;
        }
        if vis_count == 0 && !rocks_vis {
            return;
        }
        pass.set_bind_group(0, bg0, &[]);
        if rocks_vis {
            pass.set_pipeline(self.pipe(msaa, false, 1, !above_only));
            pass.set_bind_group(1, &self.rock_draw.bg, &[]);
            pass.set_vertex_buffer(0, self.rock_vb.slice(..));
            pass.set_index_buffer(self.rock_ib.slice(..), wgpu::IndexFormat::Uint16);
            let pixels = match view_proj {
                Some(vp) => height * 0.5 * js::hypot3(vp[1] as f64, vp[5] as f64, vp[9] as f64),
                None => f64::INFINITY,
            };
            let (mut first, mut count) = (0usize, 0usize);
            let mut active: Option<IndexRange> = None;
            let levels = &self.rock_levels;
            for patch in &mut self.rock_patches {
                if !visible(pl, &patch.bounds) {
                    continue;
                }
                let lod = if patch.fixed_surface {
                    0
                } else {
                    let prev = if above_only { patch.mirror } else { patch.main };
                    let depth = js::max(1.0, patch.track_depth.unwrap_or_else(|| near_depth(view_proj, &patch.bounds)));
                    rock_level(levels, pixels * patch.scale / depth, prev)
                };
                if above_only {
                    patch.mirror = lod;
                } else {
                    patch.main = lod;
                }
                let mut level = if patch.fixed_surface {
                    if sea_clip { patch.mirror_range } else { IndexRange { first_index: patch.range.first_index, count: patch.range.count } }
                } else {
                    let l = levels[lod as usize];
                    IndexRange { first_index: l.first_index, count: l.count }
                };
                if let (Some(views), Some(eye)) = (patch.views.as_ref(), eye) {
                    if patch.count == 1 && above_only == sea_clip {
                        level = rock_eye_range(views, eye, sea_clip, Some(level)).unwrap_or(level);
                    }
                }
                if level.count == 0 {
                    continue;
                }
                if active != Some(level) || patch.first != first + count {
                    if let (Some(a), true) = (active, count > 0) {
                        pass.draw_indexed(a.first_index..a.first_index + a.count, 0, first as u32..(first + count) as u32);
                    }
                    active = Some(level);
                    first = patch.first;
                    count = 0;
                }
                count += patch.count;
            }
            if let (Some(a), true) = (active, count > 0) {
                pass.draw_indexed(a.first_index..a.first_index + a.count, 0, first as u32..(first + count) as u32);
            }
        }
        if vis_count > 0 {
            pass.set_pipeline(self.pipe(msaa, false, 0, !above_only));
            pass.set_bind_group(1, &self.ter_draw.bg, &[]);
            pass.set_vertex_buffer(0, self.ter_vb.slice(..));
            pass.set_index_buffer(self.ter_ib.slice(..), wgpu::IndexFormat::Uint32);
            // The oblique mirror changes the depth planes: only the four sides are valid.
            let range_planes = match (sea_clip, planes) {
                (true, Some(p)) => {
                    let mut sides = [0.0f32; 24];
                    sides[..16].copy_from_slice(&p[..16]);
                    Some(sides)
                }
                _ => planes,
            };
            let tiles = if sea_clip { &self.mirror_tiles } else { &self.ter_tiles };
            draw_coast_ranges(pass, tiles, &self.visible_tiles, range_planes.as_ref());
        }
    }

    /// `setInland(active)`: switch to the valley, building it on first use.
    pub fn set_inland(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, active: bool) -> Option<&ValleyScene> {
        self.inland = active;
        if active {
            if let Some(v) = self.valley.as_mut() {
                for p in &mut v.patches {
                    p.main = -1;
                    p.mirror = -1;
                }
            }
        } else {
            for p in &mut self.rock_patches {
                p.main = -1;
                p.mirror = -1;
            }
        }
        if !active || self.valley.is_some() {
            return self.valley.as_ref();
        }
        self.valley = Some(self.build_valley_scene(device, queue));
        self.valley.as_ref()
    }

    fn build_valley_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> ValleyScene {
        let ValleyCpu { valley: t, groves, scenery, rocks, patches, models, .. } = ValleyCpu::build_for(&self.rock_positions, self.build); // uw5-rocks
        upload_grove_contact(queue, &self.boundary_tex, &groves, true);
        let scenery = scenery.upload(device, queue, true);
        let gpu_models = buffer_init(device, queue, "uw-valley-models", bytemuck::cast_slice(&models), wgpu::BufferUsages::STORAGE);
        let valley_binding = |mode: u32, slot: u32, rough: f32| {
            let mut d = make_draw(device, queue, &self.bgl1, mode, slot, rough, 0.0, &gpu_models);
            d.shadow = Some(bind::group(device, "uw-valley-shadow", &self.sh_bgl1, &[d.buf.as_entire_binding(), gpu_models.as_entire_binding()]));
            d
        };
        let groves_draw = valley_binding(3, 0, 0.74);
        let stones_draw = valley_binding(1, 1, 0.85);
        let vb = buffer_init(device, queue, "uw-valley-vb", bytemuck::cast_slice(&coast::interleave_pnca(&t.positions, &t.normals, Some(&t.colors))), wgpu::BufferUsages::VERTEX);
        let ib = buffer_init(device, queue, "uw-valley-ib", bytemuck::cast_slice(&t.indices), wgpu::BufferUsages::INDEX);
        ValleyScene { height: t.height, headwaters: t.headwaters, scenery, rocks, patches, models: gpu_models, tiles: t.tiles, vb, ib, groves: groves_draw, stones: stones_draw }
    }

    /// `_drawValley(pass, msaa, bg0, vp, height, mirror, shadow)`.
    #[allow(clippy::too_many_arguments)]
    fn draw_valley(&mut self, pass: &mut wgpu::RenderPass<'_>, msaa: u32, bg0: &wgpu::BindGroup, vp: Option<&[f32; 16]>, height: f64, mirror: bool, shadow: bool) {
        let planes = vp.map(crate::engine::frustum::extract_frustum_planes_rz);
        let pl = planes.as_ref();
        if !shadow {
            self.draw_scenery(pass, vp, pl, msaa, Some(bg0), mirror, false);
        }
        let shadow_pipe = self.shadow_pipe.clone();
        let stone_pipe = self.pipe(msaa, false, 1, false).clone();
        let ter_pipe = self.pipe(msaa, false, 0, false).clone();
        let levels = self.rock_levels.clone();
        let v = self.valley.as_mut().expect("valley built by set_inland");
        pass.set_pipeline(if shadow { &shadow_pipe } else { &stone_pipe });
        pass.set_bind_group(0, bg0, &[]);
        pass.set_bind_group(1, if shadow { v.stones.shadow.as_ref().unwrap() } else { &v.stones.bg }, &[]);
        pass.set_vertex_buffer(0, self.rock_vb.slice(..));
        pass.set_index_buffer(self.rock_ib.slice(..), wgpu::IndexFormat::Uint16);
        let pixels = vp.map_or(0.0, |vp| height * 0.5 * js::hypot3(vp[1] as f64, vp[5] as f64, vp[9] as f64));
        let (mut first, mut count) = (0usize, 0usize);
        let mut active: Option<RockLevel> = None;
        for p in &mut v.patches {
            if !visible(pl, &p.bounds) {
                continue;
            }
            if !shadow {
                let prev = if mirror { p.mirror } else { p.main };
                let lod = rock_level(&levels, pixels * p.scale / js::max(1.0, near_depth(vp, &p.bounds)), prev);
                if mirror {
                    p.mirror = lod;
                } else {
                    p.main = lod;
                }
            }
            let idx = if shadow { 3.min(levels.len() - 1) } else if mirror { p.mirror as usize } else { p.main as usize };
            let level = levels[idx];
            if active != Some(level) || p.first != first + count {
                if let (Some(a), true) = (active, count > 0) {
                    pass.draw_indexed(a.first_index..a.first_index + a.count, 0, first as u32..(first + count) as u32);
                }
                active = Some(level);
                first = p.first;
                count = 0;
            }
            count += 1;
        }
        if let (Some(a), true) = (active, count > 0) {
            pass.draw_indexed(a.first_index..a.first_index + a.count, 0, first as u32..(first + count) as u32);
        }
        if !shadow {
            pass.set_pipeline(&ter_pipe);
        }
        pass.set_bind_group(1, if shadow { &self.sh_ter_bg1 } else { &self.ter_draw.bg }, &[]);
        pass.set_vertex_buffer(0, v.vb.slice(..));
        pass.set_index_buffer(v.ib.slice(..), wgpu::IndexFormat::Uint32);
        let (mut start, mut indices) = (0u32, 0u32);
        let mut row = f64::NAN;
        let upstream = vp.is_some_and(|vp| vp[11] < 0.0);
        let n = v.tiles.len();
        for j in 0..n {
            let tile = v.tiles[if upstream { n - 1 - j } else { j }];
            if !visible(pl, &tile.bounds) {
                continue;
            }
            let contiguous = if upstream { tile.first_index + tile.index_count == start } else { tile.first_index == start + indices };
            if indices > 0 && (!contiguous || (!shadow && tile.bounds[2] != row)) {
                pass.draw_indexed(start..start + indices, 0, 0..1);
                indices = 0;
            }
            if upstream || indices == 0 {
                start = tile.first_index;
            }
            indices += tile.index_count;
            row = tile.bounds[2];
        }
        if indices > 0 {
            pass.draw_indexed(start..start + indices, 0, 0..1);
        }
        if shadow {
            self.draw_scenery(pass, vp, pl, msaa, None, mirror, true);
        }
    }

    /// `_drawScenery(pass, vp, msaa, bg0, reflection, shadow)`.
    #[allow(clippy::too_many_arguments)]
    fn draw_scenery(&self, pass: &mut wgpu::RenderPass<'_>, vp: Option<&[f32; 16]>, planes: Option<&[f32; 24]>, msaa: u32, bg0: Option<&wgpu::BindGroup>, reflection: bool, shadow: bool) {
        let planes = if vp.is_some() { planes } else { None };
        let valley = if self.inland { self.valley.as_ref() } else { None };
        let scene = valley.map_or(&self.scenery, |v| &v.scenery);
        let show_reef = valley.is_none() && !reflection && visible(planes, &scene.reef_bounds);
        if valley.is_none() && !show_reef && !visible(planes, if reflection { &self.above_aabb } else { &self.world_aabb }) {
            return;
        }
        if shadow {
            pass.set_bind_group(1, valley.map_or(&self.sh_ter_bg1, |v| v.groves.shadow.as_ref().unwrap()), &[]);
        } else {
            pass.set_pipeline(self.pipe(msaa, true, 3, !reflection && valley.is_none()));
            pass.set_bind_group(0, bg0.expect("bg0"), &[]);
            pass.set_bind_group(1, valley.map_or(&self.grove_draw.bg, |v| &v.groves.bg), &[]);
        }
        pass.set_vertex_buffer(0, scene.vb.slice(..));
        pass.set_index_buffer(scene.ib.slice(..), wgpu::IndexFormat::Uint32);
        let mut plant_planes = if !shadow && scene.grove_boxes.is_some() { planes.copied() } else { None };
        if reflection {
            if let Some(p) = plant_planes.as_mut() {
                p[16..].fill(0.0);
            }
        }
        let boxes = scene.grove_boxes.as_deref();
        if self.live && valley.is_none() {
            self.draw_groves_live(pass, scene, planes, plant_planes.as_ref(), boxes, msaa, reflection, shadow); // uw5-canopy
        } else {
        let mut last: Option<SceneRange> = None;
        let (mut start, mut count) = (0usize, 0usize);
        for patch in &scene.groups {
            if !visible(planes, &patch.bounds) {
                continue;
            }
            let depth = patch.track_depth.unwrap_or_else(|| near_depth(vp, &patch.bounds));
            if depth > patch.limit {
                continue;
            }
            let range = if reflection || shadow || depth > 110.0 { patch.proxy } else { Some(patch.template) };
            let Some(range) = range else { continue };
            if Some(range) != last || start + count != patch.first {
                if let Some(l) = last {
                    draw_grove_run(pass, plant_planes.as_ref(), boxes, l, start, count);
                }
                start = patch.first;
                count = 0;
                last = Some(range);
            }
            count += patch.count;
        }
        if let Some(l) = last {
            draw_grove_run(pass, plant_planes.as_ref(), boxes, l, start, count);
        }
        }
        if shadow {
            pass.set_bind_group(1, &self.sh_ter_bg1, &[]);
        } else {
            pass.set_pipeline(self.pipe(msaa, false, 7, false));
            pass.set_bind_group(1, &self.pebble_draw.bg, &[]);
        }
        draw_pebble_tiles(pass, planes, &scene.pebbles, reflection || shadow);
        if valley.is_some() {
            if !shadow {
                pass.set_pipeline(self.pipe(msaa, false, 255, false));
                pass.set_bind_group(1, &self.cliff_draw.bg, &[]);
            }
            if let Some(c) = &scene.crags {
                draw_pebble_tiles(pass, planes, c, false);
            }
            return;
        }
        if visible(planes, &scene.pier_bounds) {
            if !shadow {
                pass.set_pipeline(self.pipe(msaa, false, 5, false));
                pass.set_bind_group(1, &self.pier_draw.bg, &[]);
            }
            if let Some(p) = if reflection { scene.pier_proxy } else { scene.pier } {
                pass.draw_indexed(p.first_index..p.first_index + p.count, p.base_vertex, 0..1);
            }
        }
        if show_reef {
            if !shadow {
                pass.set_pipeline(self.pipe(msaa, false, 4, false));
                pass.set_bind_group(1, &self.reef_draw.bg, &[]);
            }
            if let Some(r) = scene.reef.filter(|r| r.count > 0) {
                pass.draw_indexed(r.first_index..r.first_index + r.count, r.base_vertex, 0..1);
            }
            if let Some(r) = scene.reef_garden.filter(|r| r.count > 0) {
                pass.draw_indexed(r.first_index..r.first_index + r.count, r.base_vertex, 0..1);
            }
        }
    }

    /// uw5-canopy: the grove loop of the live `_drawScenery`. `groveBands`
    /// picks the close-leaf, template and proxy cuts per clump; overlapping
    /// bands cross-fade by screen-space dither (`groveMask`, flags in the
    /// instance index above bit 20) with the crown, spray and transition
    /// pipelines (modes 10, 9, 11). Shadow and mirror draw the proxies only.
    #[allow(clippy::too_many_arguments)]
    fn draw_groves_live(&self, pass: &mut wgpu::RenderPass<'_>, scene: &Scenery, planes: Option<&[f32; 24]>, plant_planes: Option<&[f32; 24]>, boxes: Option<&[f32]>, msaa: u32, reflection: bool, shadow: bool) {
        let eye = if reflection || shadow { None } else { self.ridge_eye };
        let coast_main = !reflection;
        let mut current = 3u32;
        let mut flags = 0u32;
        let mut last: Option<SceneRange> = None;
        let (mut start, mut count) = (0usize, 0usize);
        for patch in &scene.groups {
            if !visible(planes, &patch.bounds) {
                continue;
            }
            let band = canopy::BandPatch {
                center: patch.center,
                radius: patch.radius,
                leaf_range: patch.leaf_range,
                close_leaves: patch.close.is_some(),
                proxy: patch.proxy.is_some(),
                single: patch.single,
            };
            let mask = if reflection || shadow { if patch.proxy.is_some() { 4 } else { 0 } } else { canopy::grove_bands(eye, &band) };
            let mut bit = 1u32;
            while bit <= 4 {
                if mask & bit != 0 {
                    let range = match bit {
                        1 => patch.close,
                        2 => Some(patch.template),
                        _ => patch.proxy,
                    };
                    let tag = if mask == bit {
                        0
                    } else {
                        (if bit == 4 { 3 } else { bit }) | (if patch.close.is_some() { 4 } else { 0 }) | (if patch.leaf_range { 8 } else { 0 }) | (if patch.proxy.is_some() { 16 } else { 32 })
                    };
                    if range != last || tag != flags || start + count != patch.first {
                        draw_grove_run_live(pass, plant_planes, boxes, last, start, count, flags);
                        let next = if patch.leaf_range { if bit == 1 { 9 } else { 10 } } else if tag != 0 { 11 } else { 3 };
                        if !shadow && next != current {
                            pass.set_pipeline(self.pipe(msaa, true, next, coast_main));
                            current = next;
                        }
                        start = patch.first;
                        count = 0;
                        last = range;
                        flags = tag;
                    }
                    count += patch.count;
                }
                bit *= 2;
            }
        }
        draw_grove_run_live(pass, plant_planes, boxes, last, start, count, flags);
    }

    /// `_drawProps(renderPass, msaa, bg0, planes)`: one draw per floater kind.
    fn draw_props(&self, pass: &mut wgpu::RenderPass<'_>, msaa: u32, bg0: &wgpu::BindGroup, planes: Option<&[f32; 24]>) {
        let mut bound = false;
        for &fi in &self.floater_groups {
            let fm = &self.floater_meshes[fi];
            let (mut first, mut end) = (fm.start, fm.start + fm.count);
            if planes.is_some() {
                while first < end {
                    match &self.floater_bodies[first].water_bounds {
                        Some(b) if !visible(planes, b) => first += 1,
                        _ => break,
                    }
                }
                if first == end {
                    continue;
                }
                while first + 1 < end {
                    match &self.floater_bodies[end - 1].water_bounds {
                        Some(b) if !visible(planes, b) => end -= 1,
                        _ => break,
                    }
                }
            }
            if !bound {
                pass.set_pipeline(self.pipe(msaa, false, 255, false));
                pass.set_bind_group(0, bg0, &[]);
                bound = true;
            }
            pass.set_bind_group(1, &fm.draw.bg, &[]);
            pass.set_vertex_buffer(0, fm.vb.slice(..));
            match &fm.ib {
                Some((ib, n)) => {
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..*n, 0, first as u32..end as u32);
                }
                None => pass.draw(0..fm.vertex_count, first as u32..end as u32),
            }
        }
    }

    /// `drawMain(renderPass, msaa = 4, viewProj = null, height = 1080, eye = null, mirror = null)`.
    /// `mirror` (the planar reflection colour view) replaces the shingle at
    /// binding 21 for the wet-strand mirror; the bind group is rebuilt only
    /// when the view changes.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_main(&mut self, device: &wgpu::Device, pass: &mut wgpu::RenderPass<'_>, msaa: u32, view_proj: Option<&[f32; 16]>, height: f64, eye: Option<[f64; 3]>, mirror: Option<&wgpu::TextureView>) {
        if self.inland {
            let bg0 = self.main_bg0.clone();
            return self.draw_valley(pass, msaa, &bg0, view_proj, height, false, false);
        }
        if let Some(m) = mirror {
            if self.strand.as_ref().is_none_or(|(v, _)| v != m) {
                let bg = make_bg0(device, &self.bgl0, &self.sources, &self.main_cam_buf, m, &self.rock_idx_view, &self.rock_data_buf);
                self.strand = Some((m.clone(), bg));
            }
        }
        let bg0 = match (mirror, &self.strand) {
            (Some(_), Some((_, bg))) => bg.clone(),
            _ => self.main_bg0.clone(),
        };
        self.ridge_eye = eye; // uw5-canopy
        self.draw_culled_static(pass, msaa, &bg0, view_proj, false, height, false, eye);
        self.ridge_eye = None;
    }

    /// `drawReflection(renderPass, reflCamBuf, reflViewProj = null, height = 540, seaClip = false, eye = null)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_reflection(&mut self, device: &wgpu::Device, pass: &mut wgpu::RenderPass<'_>, refl_cam_buf: &wgpu::Buffer, refl_view_proj: Option<&[f32; 16]>, height: f64, sea_clip: bool, eye: Option<[f64; 3]>) {
        let bg0 = match self.refl_bg0.iter().find(|(b, _)| b == refl_cam_buf) {
            Some((_, bg)) => bg.clone(),
            None => {
                let bg = make_bg0(device, &self.bgl0, &self.sources, refl_cam_buf, &self.sources.shingle, &self.rock_idx_view, &self.rock_data_buf);
                self.refl_bg0.push((refl_cam_buf.clone(), bg.clone()));
                bg
            }
        };
        if self.inland {
            return self.draw_valley(pass, 1, &bg0, refl_view_proj, height, true, false);
        }
        self.draw_culled_static(pass, 1, &bg0, refl_view_proj, true, height, sea_clip, eye);
    }

    /// `_drawRockSources(pass)`: full-detail instance ranges (bundle and shadow).
    fn draw_rock_sources(&self, pass: &mut wgpu::RenderPass<'_>) {
        let mut range: Option<RockRange> = None;
        let (mut start, mut count) = (0usize, 0usize);
        for patch in &self.rock_patches {
            if range != Some(patch.range) {
                if let (Some(r), true) = (range, count > 0) {
                    pass.draw_indexed(r.first_index..r.first_index + r.count, 0, start as u32..(start + count) as u32);
                }
                range = Some(patch.range);
                start = patch.first;
                count = 0;
            }
            count += patch.count;
        }
        if let (Some(r), true) = (range, count > 0) {
            pass.draw_indexed(r.first_index..r.first_index + r.count, 0, start as u32..(start + count) as u32);
        }
    }

    /// `drawStaticShadow(renderPass)`: sun shadow (group 0 = `shadows.sunCamBuf`).
    pub fn draw_static_shadow(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if self.inland {
            let bg0 = self.sh_sun_bg0.clone();
            return self.draw_valley(pass, 1, &bg0, None, 4096.0, false, true);
        }
        pass.set_pipeline(&self.shadow_pipe);
        pass.set_bind_group(0, &self.sh_sun_bg0, &[]);
        pass.set_bind_group(1, &self.sh_ter_bg1, &[]);
        pass.set_vertex_buffer(0, self.ter_vb.slice(..));
        pass.set_index_buffer(self.ter_ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.ter_index_count, 0, 0..1);
        pass.set_bind_group(1, &self.sh_rock_bg1, &[]);
        pass.set_vertex_buffer(0, self.rock_vb.slice(..));
        pass.set_index_buffer(self.rock_ib.slice(..), wgpu::IndexFormat::Uint16);
        self.draw_rock_sources(pass);
        self.draw_scenery(pass, None, None, 1, None, false, true);
    }

    /// `drawFloatersShadow(renderPass)`: floater shadow (group 0 = `shadows.floatCamBuf`).
    pub fn draw_floaters_shadow(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.floater_groups.is_empty() {
            return;
        }
        pass.set_pipeline(&self.shadow_pipe);
        pass.set_bind_group(0, &self.sh_float_bg0, &[]);
        for &fi in &self.floater_groups {
            let fm = &self.floater_meshes[fi];
            let group = fm.draw.shadow.as_ref().unwrap_or(&self.sh_ter_bg1);
            pass.set_bind_group(1, group, &[]);
            pass.set_vertex_buffer(0, fm.vb.slice(..));
            let first = if fm.draw.shadow.is_some() { fm.start } else { self.floater_base_slot + fm.start };
            let inst = first as u32..(first + fm.count) as u32;
            match &fm.ib {
                Some((ib, n)) => {
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..*n, 0, inst);
                }
                None => pass.draw(0..fm.vertex_count, inst),
            }
        }
    }

    /// The model matrices (`_modelData`): identity, rocks, plants, floaters.
    pub fn model_data(&self) -> &[f32] {
        &self.model_data
    }
}

fn pipe_key(msaa: u32, two_sided: bool, mode: u32, coast_main: bool) -> u32 {
    (if coast_main { 4096 } else { 0 }) + 16 * mode + msaa + if two_sided { 8 } else { 0 }
}

/// `mkBg0(camBuf, bedDetail = shingle)`.
fn make_bg0(device: &wgpu::Device, bgl0: &wgpu::BindGroupLayout, s: &Bg0Sources, cam: &wgpu::Buffer, bed: &wgpu::TextureView, rock_idx: &wgpu::TextureView, rock_data: &wgpu::Buffer) -> wgpu::BindGroup {
    use bind::{samp, view};
    bind::group(
        device,
        "uw-terrain-bg0",
        bgl0,
        &[
            s.shared.as_entire_binding(),
            cam.as_entire_binding(),
            samp(&s.lin_rep),
            samp(&s.lin_clamp),
            samp(&s.cmp),
            view(&s.shore[0]),
            view(&s.shore[1]),
            view(&s.shore[2]),
            view(&s.caustics[0]),
            view(&s.caustics[1]),
            view(&s.sky[0]),
            view(&s.shadows[0]),
            view(&s.shadows[1]),
            view(rock_idx),
            rock_data.as_entire_binding(),
            view(&s.sky[1]),
            view(&s.sky[2]),
            view(&s.history),
            view(&s.sand),
            view(&s.rock_field),
            view(&s.strata),
            view(bed),
        ],
    )
}

/// `mkDraw(mode, baseInst, rough, metal, models)`.
#[allow(clippy::too_many_arguments)]
fn make_draw(device: &wgpu::Device, queue: &wgpu::Queue, bgl1: &wgpu::BindGroupLayout, mode: u32, base: u32, rough: f32, metal: f32, models: &wgpu::Buffer) -> DrawBinding {
    let mut bytes = [0u8; 16];
    bytes[0..4].copy_from_slice(&mode.to_le_bytes());
    bytes[4..8].copy_from_slice(&base.to_le_bytes());
    bytes[8..12].copy_from_slice(&rough.to_le_bytes());
    bytes[12..16].copy_from_slice(&metal.to_le_bytes());
    let buf = buffer_init(device, queue, "uw-terrain-draw", &bytes, wgpu::BufferUsages::UNIFORM);
    let bg = bind::group(device, "uw-terrain-draw", bgl1, &[buf.as_entire_binding(), models.as_entire_binding()]);
    DrawBinding { buf, bg, shadow: None }
}

/// The CPU half of `setInland(true)`: the valley mesh (with visibility and
/// split headwaters), seated river stones, plants and packed scenery.
pub struct ValleyCpu {
    pub valley: valley::Valley,
    pub crags: crags::Crags,
    pub groves: Groves,
    pub scenery: PackedScenery,
    pub rocks: Vec<ShoreRock>,
    pub patches: Vec<ValleyPatch>,
    pub models: Vec<f32>,
}

impl ValleyCpu {
    /// `rock_positions`: the shared rock mesh (`this.rockPositions`).
    pub fn build(rock_positions: &[f32]) -> Self {
        Self::build_for(rock_positions, crate::build::Build::Src)
    }

    /// uw5-rocks: either upstream build (`Live`: the realism/outcrop crags and their visibility bake).
    pub fn build_for(rock_positions: &[f32], build: crate::build::Build) -> Self {
        let mut t = valley::build_valley();
        let height_at = |x: f64, z: f64| t.height.height_at(x, z);
        let mut groves = build_river_groves(&height_at, &valley::river_center, &valley::river_half_width);
        let mut crags = crags::build_crags_for(&height_at, build); // uw5-rocks
        valley_visibility::apply_valley_visibility_for(&mut t.colors, &mut crags.colors, build);
        groves.scrub.extend(crags.anchors.iter().map(|a| Plant { x: a.x, y: a.y, z: a.z, yaw: a.yaw, size: a.size, height: a.height, bracken: None, forest: false, upland: false, canopy: false }));
        let height_at = |x: f64, z: f64| t.height.height_at(x, z);
        let mut rand = js::Lcg(983);
        struct Spot {
            x: f64,
            y: f64,
            z: f64,
            r: f64,
            sy: f64,
            bank: bool,
            rotation: [f64; 3],
            rejected: bool,
        }
        let mut spots: Vec<Spot> = Vec::new();
        let mut rocks_out: Vec<ShoreRock> = Vec::new();
        let mut place = |x: f64, z: f64, r: f64, crest: Option<f64>, rand: &mut js::Lcg| {
            let bed = height_at(x, z);
            let top = crest.unwrap_or_else(|| bed + (0.67 + rand.next() * 0.64) * r);
            let sy = js::max(0.8 * r, (top - bed) * 0.87);
            let y = top - sy;
            spots.push(Spot { x, y, z, r, sy, bank: z < 0.0 && crest.is_none(), rotation: [0.0; 3], rejected: false });
            if z >= 0.0 && y.abs() < sy {
                rocks_out.push(ShoreRock { x, z, r: 0.94 * r * (1.0 - (y / sy).powi(2)).sqrt() });
            }
        };
        use headwaters::{channel, stream_section};
        use valley::{river_center, river_half_width};
        for side in [-1.0f64, 1.0] {
            let mut z = 2.0;
            while z < 118.0 {
                let r = 0.32 + rand.next().powi(2) * if z < 24.0 { 2.8 } else { 1.65 };
                let x = river_center(z) + side * (river_half_width(z) - 1.45 + rand.next() * 2.25);
                place(x, z, r, None, &mut rand);
                if r > 0.86 {
                    place(x - side * r * 0.84, z + r * 0.67, r * 0.54, None, &mut rand);
                    place(x - side * r * 0.58, z - r * 0.95, r * 0.39, None, &mut rand);
                }
                z += rand.next() * 4.0 + 1.0;
            }
            place(side * 6.0, 1.8, 2.2, Some(2.7), &mut rand);
            place(side * 8.9, 2.2, 3.1, Some(if side > 0.0 { 4.3 } else { 5.7 }), &mut rand);
            place(side * 10.5, 5.7, 2.4, Some(1.35), &mut rand);
            place(side * 5.7, 4.5, 1.25, Some(0.64), &mut rand);
        }
        for [dx, z, r, crest] in [
            [-3.8, 70.7, 1.55, 1.12], [-2.55, 71.5, 0.56, 0.29], [-4.4, 72.4, 0.65, 0.18],
            [3.85, 66.0, 1.44, 0.87], [2.6, 66.5, 0.67, 0.38], [1.6, 67.3, 0.38, 0.14],
            [0.8, 55.4, 0.82, 0.39], [-0.36, 54.9, 0.41, 0.13], [-2.3, 44.0, 1.3, 0.69],
        ] {
            place(river_center(z) + dx, z, r, Some(crest), &mut rand);
        }
        place(-1.44, -0.21, 0.44, Some(16.46), &mut rand);
        place(2.17, -0.23, 0.34, Some(16.39), &mut rand);
        for side in [-1.0f64, 1.0] {
            place(4.64 * side, -0.5, 1.06, Some(16.92), &mut rand);
            let mut s = 1.6;
            while s < 54.0 {
                let c = channel(s);
                let r = 0.27 + rand.next().powi(2) * 1.36;
                let rim = stream_section(s, c.center + side * c.width, &c);
                let chute = (4.55..=8.8).contains(&s) || (12.0..=16.3).contains(&s);
                let steep = chute || rim.grade > 0.26 || c.grade > 0.26;
                let inset = if steep { 1.21 * r + 0.27 + rand.next() * 0.37 } else { rand.next() * 1.58 - 0.91 };
                let x = c.center + side * (c.width + inset);
                place(x, -s, r, None, &mut rand);
                if r > 0.77 {
                    place(x - side * (if inset > 0.0 { 0.27 } else { 0.69 }) * r, -s + r * 0.72, r * 0.53, None, &mut rand);
                }
                s += 0.78 + rand.next() * 1.51;
            }
        }
        for [dx, s, r] in [[1.42, 3.8, 0.78], [-0.52, 9.46, 0.61], [-1.06, 9.88, 0.39], [2.57, 10.82, 1.28], [-1.9, 19.1, 0.78], [0.3, 21.6, 0.94]] {
            let c = channel(s);
            let x = c.center + dx;
            place(x, -s, r, Some(stream_section(s, x, &c).level + r * 0.44), &mut rand);
        }
        // Rotations in sorted order for every stone, even rejected ones.
        let mut order: Vec<usize> = (0..spots.len()).collect();
        order.sort_by(|&a, &b| spots[a].z.partial_cmp(&spots[b].z).unwrap_or(std::cmp::Ordering::Equal));
        let mut model = [0.0f32; 16];
        let mut seated = Vec::new();
        for &k in &order {
            let p = &mut spots[k];
            p.rotation = [rand.next() * 0.34, rand.next() * std::f64::consts::PI * 2.0, rand.next() * 0.27];
            if !p.bank {
                seated.push(k);
                continue;
            }
            compose_trs([p.x, p.y, p.z], p.rotation, [1.14 * p.r, p.sy, p.r], &mut model, 0);
            match rocks::bank_rock_sink(&height_at, rock_positions, &model, p.r, p.sy) {
                None => p.rejected = true,
                Some(sink) => {
                    p.y -= sink;
                    seated.push(k);
                }
            }
        }
        let stones: Vec<headwaters::Stone> = spots.iter().filter(|p| !p.rejected).map(|p| headwaters::Stone { x: p.x, y: p.y, z: p.z, r: p.r, sy: p.sy }).collect();
        headwaters::split_headwaters(&mut t.headwaters, &stones);
        let offset = 1 + seated.len();
        let mut models = vec![0.0f32; 16 * (offset + groves.palms.len() + groves.scrub.len() + groves.grass.len())];
        models[0] = 1.0;
        models[5] = 1.0;
        models[10] = 1.0;
        models[15] = 1.0;
        let patches: Vec<ValleyPatch> = seated
            .iter()
            .enumerate()
            .map(|(first, &k)| {
                let p = &spots[k];
                compose_trs([p.x, p.y, p.z], p.rotation, [1.14 * p.r, p.sy, p.r], &mut models, (first + 1) * 16);
                let scale = js::max(p.r * 1.14, p.sy);
                let d = scale * 1.6;
                ValleyPatch { bounds: [p.x - d, p.y - d, p.z - d, p.x + d, p.y + d, p.z + d], first, scale, main: -1, mirror: -1 }
            })
            .collect();
        settle_groves(&mut groves, &height_at, rock_positions, &models[16..offset * 16], true, None);
        let crag_tiles: Vec<Tile> = crags.tiles.iter().map(|t| Tile { first_index: t.first_index, index_count: t.index_count, bounds: t.bounds.map(|v| v as f64) }).collect();
        let crag_mesh = Mesh { positions: crags.positions.clone(), normals: crags.normals.clone(), colors: crags.colors.clone(), indices: crags.indices.clone() };
        let input = SceneryInput {
            groves: &groves,
            reef: None,
            reef_garden: None, // uw4-live
            pier: None,
            pier_proxy: None,
            pebbles: build_pebbles(&height_at, true, None),
            wrack: None,
            colonies: None,
            crags: Some((&crag_mesh, crag_tiles)),
            litter: None,
        };
        let scenery = pack_scenery(input, &mut models, offset, true);
        ValleyCpu { valley: t, crags, groves, scenery, rocks: rocks_out, patches, models }
    }
}
