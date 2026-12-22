// SPDX-License-Identifier: MPL-2.0
//! Procedural 3D architecture, multi-LOD Aegean terrain, landmarks, fountain plazas,
//! streets, aqueduct, harbor piers, boats, and Mediterranean flora for the
//! 6 km × 6 km Athenaion Greek Open World.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use super::city_plan::CityLayout;
use super::types::*;
use super::world_gen::AegeanTerrain;

/// Complete static + animated procedural geometry for the Athenaion open world.
#[derive(Debug, Clone)]
pub struct WorldGeometry {
    /// Spatially partitioned static chunks (terrain + architecture + roads + flora + boats)
    /// for fast frustum & distance culling.
    pub chunks: Vec<MeshChunk>,
    /// Multi-resolution Aegean Sea & turquoise lagoon surface at `y = 0.0`.
    pub sea_chunk: MeshChunk,
    /// Animated fountain water basins & parabolic water jet arcs (`MAT_WATER_FOUNTAIN`).
    pub fountain_water_chunk: MeshChunk,
    /// Total triangle count across all chunks (including sea & fountain water).
    pub total_triangles: usize,
}

/// Synthesize all 3D geometry for the 6 km × 6 km Athenaion world.
pub fn build_world_geometry(terrain: &AegeanTerrain, layout: &CityLayout) -> WorldGeometry {
    let mut grid = ChunkGrid::new();

    // 1. Multi-LOD Chunked Aegean Terrain Mesh
    build_terrain_lods(&mut grid, terrain);

    // 2. Acropolis Massif, Retaining Walls, Ceremonial Stairs, Propylaea, Parthenon & Athena Colossus
    build_acropolis_citadel(&mut grid, terrain);

    // 3. Offshore Island Tholos Sanctuary
    build_island_tholos(&mut grid, terrain);

    // 4. Monumental Stone Aqueduct spanning the north-east valley
    build_aqueduct(&mut grid, terrain);

    // 5. Dense Athenaion Old Town, Harbor & Countryside Buildings
    for lot in &layout.lots {
        build_building_lot(&mut grid, terrain, lot);
    }

    // 6. Streets, Coastal Highway, Cobble Alleys & Country Lanes
    for street in &layout.streets {
        build_street_ribbon(&mut grid, terrain, street);
    }

    // 7. Fountain Plazas (stonework into spatial chunks + animated water into dedicated chunk)
    let mut fountain_water = MeshBuilder::with_capacity(4096, 8192);
    for plaza in &layout.fountains {
        build_fountain_plaza(&mut grid, &mut fountain_water, terrain, plaza);
    }

    // 8. Mediterranean Flora (Cypress, Olive, Umbrella Stone Pine)
    for tree in &layout.trees {
        build_tree(&mut grid, tree);
    }

    // 9. Harbor Stone Quays & Piers (real yacht.glb / boats.glb replace primitive box boats)
    build_harbor_quays_and_piers(&mut grid, terrain, &layout.boats);

    // 10. Wide Multi-LOD Aegean Sea & Lagoon Surface
    let sea_chunk = build_sea_surface(terrain);

    // Finalize spatial chunks with tight bounding spheres
    let chunks = grid.finalize();
    let fountain_water_chunk = fountain_water.into_chunk((998, 998), 0);

    let mut total_triangles = 0usize;
    for c in &chunks {
        total_triangles += c.indices.len() / 3;
    }
    total_triangles += sea_chunk.indices.len() / 3;
    total_triangles += fountain_water_chunk.indices.len() / 3;

    WorldGeometry {
        chunks,
        sea_chunk,
        fountain_water_chunk,
        total_triangles,
    }
}

// ============================================================================
// Deterministic Hash & Vector Math Helpers
// ============================================================================

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_f32(seed: u32) -> f32 {
    (hash_u32(seed) & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn hash_2d(ix: i32, iz: i32) -> f32 {
    let h = (ix as u32).wrapping_mul(374_761_393) ^ (iz as u32).wrapping_mul(668_265_263);
    hash_f32(h)
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn tint_rgb(c: [f32; 3], factor: f32) -> [f32; 3] {
    [
        (c[0] * factor).clamp(0.0, 1.0),
        (c[1] * factor).clamp(0.0, 1.0),
        (c[2] * factor).clamp(0.0, 1.0),
    ]
}

#[inline]
fn rot_xz(cx: f32, cz: f32, lx: f32, lz: f32, cos_r: f32, sin_r: f32) -> (f32, f32) {
    (cx + lx * cos_r - lz * sin_r, cz + lx * sin_r + lz * cos_r)
}

#[inline]
fn pt_oriented(cx: f32, y: f32, cz: f32, lx: f32, lz: f32, cos_r: f32, sin_r: f32) -> [f32; 3] {
    let (wx, wz) = rot_xz(cx, cz, lx, lz, cos_r, sin_r);
    [wx, y, wz]
}

// ============================================================================
// Spatial Chunk Grid & Low-Overhead Mesh Builder
// ============================================================================

struct MeshBuilder {
    vertices: Vec<WorldVertex>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn with_capacity(v_cap: usize, i_cap: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(v_cap),
            indices: Vec::with_capacity(i_cap),
        }
    }

    #[inline]
    fn push_vertex(&mut self, v: WorldVertex) -> u32 {
        let idx = self.vertices.len() as u32;
        self.vertices.push(v);
        idx
    }

    #[inline]
    fn push_tri_idx(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    #[inline]
    fn push_quad_idx(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
        self.indices.push(a);
        self.indices.push(c);
        self.indices.push(d);
    }

    fn push_tri_flat(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        rgb: [f32; 3],
        mat: u32,
        ao: [f32; 3],
        seed: f32,
    ) {
        let n = normalize3(cross3(sub3(p1, p0), sub3(p2, p0)));
        let i0 = self.push_vertex(WorldVertex::new(p0, n, rgb, mat, ao[0], seed));
        let i1 = self.push_vertex(WorldVertex::new(p1, n, rgb, mat, ao[1], seed));
        let i2 = self.push_vertex(WorldVertex::new(p2, n, rgb, mat, ao[2], seed));
        self.push_tri_idx(i0, i1, i2);
    }

    /// Push a counter-clockwise quad (normal = `(p1 - p0) × (p2 - p0)`).
    fn push_quad_flat(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        p3: [f32; 3],
        rgb: [f32; 3],
        mat: u32,
        ao: [f32; 4],
        seed: f32,
    ) {
        let n = normalize3(cross3(sub3(p1, p0), sub3(p2, p0)));
        let i0 = self.push_vertex(WorldVertex::new(p0, n, rgb, mat, ao[0], seed));
        let i1 = self.push_vertex(WorldVertex::new(p1, n, rgb, mat, ao[1], seed));
        let i2 = self.push_vertex(WorldVertex::new(p2, n, rgb, mat, ao[2], seed));
        let i3 = self.push_vertex(WorldVertex::new(p3, n, rgb, mat, ao[3], seed));
        self.push_quad_idx(i0, i1, i2, i3);
    }

    /// Push an oriented box centered in XZ at `(cx, cz)`, spanning `[y0, y1]`,
    /// width `w` along local X and depth `d` along local Z.
    #[allow(clippy::too_many_arguments)]
    fn push_box_oriented(
        &mut self,
        cx: f32,
        y0: f32,
        y1: f32,
        cz: f32,
        w: f32,
        d: f32,
        cos_r: f32,
        sin_r: f32,
        rgb: [f32; 3],
        mat: u32,
        ao_bot: f32,
        ao_top: f32,
        seed: f32,
        cap_bottom: bool,
    ) {
        let hw = w * 0.5;
        let hd = d * 0.5;
        let b0 = pt_oriented(cx, y0, cz, -hw, -hd, cos_r, sin_r);
        let b1 = pt_oriented(cx, y0, cz, hw, -hd, cos_r, sin_r);
        let b2 = pt_oriented(cx, y0, cz, hw, hd, cos_r, sin_r);
        let b3 = pt_oriented(cx, y0, cz, -hw, hd, cos_r, sin_r);
        let t0 = [b0[0], y1, b0[2]];
        let t1 = [b1[0], y1, b1[2]];
        let t2 = [b2[0], y1, b2[2]];
        let t3 = [b3[0], y1, b3[2]];

        // Outward-facing sides (CCW from outside)
        self.push_quad_flat(
            b0,
            t0,
            t1,
            b1,
            rgb,
            mat,
            [ao_bot, ao_top, ao_top, ao_bot],
            seed,
        ); // -Z
        self.push_quad_flat(
            b1,
            t1,
            t2,
            b2,
            rgb,
            mat,
            [ao_bot, ao_top, ao_top, ao_bot],
            seed,
        ); // +X
        self.push_quad_flat(
            b2,
            t2,
            t3,
            b3,
            rgb,
            mat,
            [ao_bot, ao_top, ao_top, ao_bot],
            seed,
        ); // +Z
        self.push_quad_flat(
            b3,
            t3,
            t0,
            b0,
            rgb,
            mat,
            [ao_bot, ao_top, ao_top, ao_bot],
            seed,
        ); // -X
        // Top (+Y)
        self.push_quad_flat(t0, t3, t2, t1, rgb, mat, [ao_top; 4], seed);
        if cap_bottom {
            self.push_quad_flat(b0, b1, b2, b3, rgb, mat, [ao_bot; 4], seed);
        }
    }

    /// Push a vertical tapered cylinder / column (smoothly shaded sides).
    #[allow(clippy::too_many_arguments)]
    fn push_cylinder(
        &mut self,
        cx: f32,
        y0: f32,
        y1: f32,
        cz: f32,
        r0: f32,
        r1: f32,
        segs: u32,
        rgb: [f32; 3],
        mat: u32,
        ao_bot: f32,
        ao_top: f32,
        seed: f32,
        cap_top: bool,
        cap_bottom: bool,
    ) {
        let segs = segs.max(3);
        let dy = (y1 - y0).max(1e-4);
        let dr = r0 - r1;
        let slope_len = (dy * dy + dr * dr).sqrt();
        let ny = dr / slope_len;
        let nr = dy / slope_len;

        let base_idx = self.vertices.len() as u32;
        for i in 0..segs {
            let a = (i as f32 / segs as f32) * TAU;
            let (ca, sa) = (a.cos(), a.sin());
            let n = [ca * nr, ny, sa * nr];
            let p0 = [cx + ca * r0, y0, cz + sa * r0];
            let p1 = [cx + ca * r1, y1, cz + sa * r1];
            self.push_vertex(WorldVertex::new(p0, n, rgb, mat, ao_bot, seed));
            self.push_vertex(WorldVertex::new(p1, n, rgb, mat, ao_top, seed));
        }
        for i in 0..segs {
            let next = (i + 1) % segs;
            let b0 = base_idx + i * 2;
            let t0 = b0 + 1;
            let b1 = base_idx + next * 2;
            let t1 = b1 + 1;
            // CCW outward when angle increases from +X toward +Z
            self.push_quad_idx(b0, t0, t1, b1);
        }

        if cap_top && r1 > 1e-4 {
            let center = self.push_vertex(WorldVertex::new(
                [cx, y1, cz],
                [0.0, 1.0, 0.0],
                rgb,
                mat,
                ao_top,
                seed,
            ));
            let ring_start = self.vertices.len() as u32;
            for i in 0..segs {
                let a = (i as f32 / segs as f32) * TAU;
                self.push_vertex(WorldVertex::new(
                    [cx + a.cos() * r1, y1, cz + a.sin() * r1],
                    [0.0, 1.0, 0.0],
                    rgb,
                    mat,
                    ao_top,
                    seed,
                ));
            }
            for i in 0..segs {
                let next = (i + 1) % segs;
                self.push_tri_idx(center, ring_start + next, ring_start + i);
            }
        }

        if cap_bottom && r0 > 1e-4 {
            let center = self.push_vertex(WorldVertex::new(
                [cx, y0, cz],
                [0.0, -1.0, 0.0],
                rgb,
                mat,
                ao_bot,
                seed,
            ));
            let ring_start = self.vertices.len() as u32;
            for i in 0..segs {
                let a = (i as f32 / segs as f32) * TAU;
                self.push_vertex(WorldVertex::new(
                    [cx + a.cos() * r0, y0, cz + a.sin() * r0],
                    [0.0, -1.0, 0.0],
                    rgb,
                    mat,
                    ao_bot,
                    seed,
                ));
            }
            for i in 0..segs {
                let next = (i + 1) % segs;
                self.push_tri_idx(center, ring_start + i, ring_start + next);
            }
        }
    }

    /// Push a pointed cone (used for cypress spires, finials, island tholos roof).
    #[allow(clippy::too_many_arguments)]
    fn push_cone(
        &mut self,
        cx: f32,
        y0: f32,
        height: f32,
        cz: f32,
        radius: f32,
        segs: u32,
        rgb: [f32; 3],
        mat: u32,
        ao_bot: f32,
        ao_top: f32,
        seed: f32,
    ) {
        let segs = segs.max(3);
        let apex = [cx, y0 + height, cz];
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * TAU;
            let p0 = [cx + a0.cos() * radius, y0, cz + a0.sin() * radius];
            let p1 = [cx + a1.cos() * radius, y0, cz + a1.sin() * radius];
            self.push_tri_flat(p0, apex, p1, rgb, mat, [ao_bot, ao_top, ao_bot], seed);
        }
    }

    /// Push an ellipsoidal canopy puff / dome / sculpted sphere.
    #[allow(clippy::too_many_arguments)]
    fn push_ellipsoid(
        &mut self,
        cx: f32,
        cy: f32,
        cz: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        rings: u32,
        segs: u32,
        rgb: [f32; 3],
        mat: u32,
        seed: f32,
    ) {
        let rings = rings.max(2);
        let segs = segs.max(4);
        let base_idx = self.vertices.len() as u32;
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let phi = -PI * 0.5 + v * PI;
            let cp = phi.cos();
            let sp = phi.sin();
            let ao = (0.58 + 0.42 * (sp * 0.5 + 0.5)).clamp(0.5, 1.0);
            for s in 0..segs {
                let theta = (s as f32 / segs as f32) * TAU;
                let ct = theta.cos();
                let st = theta.sin();
                let nx = cp * ct;
                let ny = sp;
                let nz = cp * st;
                let p = [cx + nx * rx, cy + ny * ry, cz + nz * rz];
                let n = normalize3([nx / rx.max(1e-3), ny / ry.max(1e-3), nz / rz.max(1e-3)]);
                self.push_vertex(WorldVertex::new(p, n, rgb, mat, ao, seed));
            }
        }
        for r in 0..rings {
            for s in 0..segs {
                let ns = (s + 1) % segs;
                let a = base_idx + r * segs + s;
                let b = base_idx + (r + 1) * segs + s;
                let c = base_idx + (r + 1) * segs + ns;
                let d = base_idx + r * segs + ns;
                self.push_quad_idx(a, b, c, d);
            }
        }
    }

    /// Push a hollow octagonal/polygonal ring wall (for fountain basins & tholos podiums).
    #[allow(clippy::too_many_arguments)]
    fn push_ring_wall(
        &mut self,
        cx: f32,
        y0: f32,
        y1: f32,
        cz: f32,
        r_inner: f32,
        r_outer: f32,
        segs: u32,
        rgb: [f32; 3],
        mat: u32,
        ao_bot: f32,
        ao_top: f32,
        seed: f32,
    ) {
        let segs = segs.max(4);
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * TAU;
            let (c0, s0) = (a0.cos(), a0.sin());
            let (c1, s1) = (a1.cos(), a1.sin());

            let ob0 = [cx + c0 * r_outer, y0, cz + s0 * r_outer];
            let ob1 = [cx + c1 * r_outer, y0, cz + s1 * r_outer];
            let ot0 = [cx + c0 * r_outer, y1, cz + s0 * r_outer];
            let ot1 = [cx + c1 * r_outer, y1, cz + s1 * r_outer];

            let ib0 = [cx + c0 * r_inner, y0, cz + s0 * r_inner];
            let ib1 = [cx + c1 * r_inner, y0, cz + s1 * r_inner];
            let it0 = [cx + c0 * r_inner, y1, cz + s0 * r_inner];
            let it1 = [cx + c1 * r_inner, y1, cz + s1 * r_inner];

            // Outer wall
            self.push_quad_flat(
                ob0,
                ot0,
                ot1,
                ob1,
                rgb,
                mat,
                [ao_bot, ao_top, ao_top, ao_bot],
                seed,
            );
            // Inner wall
            self.push_quad_flat(
                ib1,
                it1,
                it0,
                ib0,
                rgb,
                mat,
                [ao_bot, ao_top, ao_top, ao_bot],
                seed,
            );
            // Top coping rim
            self.push_quad_flat(ot0, it0, it1, ot1, rgb, mat, [ao_top; 4], seed);
        }
    }

    fn into_chunk(self, key: (i32, i32), lod: u8) -> MeshChunk {
        if self.vertices.is_empty() {
            return MeshChunk {
                key,
                lod,
                ..Default::default()
            };
        }
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for k in 0..3 {
                min_p[k] = min_p[k].min(v.pos[k]);
                max_p[k] = max_p[k].max(v.pos[k]);
            }
        }
        let center = [
            0.5 * (min_p[0] + max_p[0]),
            0.5 * (min_p[1] + max_p[1]),
            0.5 * (min_p[2] + max_p[2]),
        ];
        let mut max_r2 = 0.0f32;
        for v in &self.vertices {
            let dx = v.pos[0] - center[0];
            let dy = v.pos[1] - center[1];
            let dz = v.pos[2] - center[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > max_r2 {
                max_r2 = r2;
            }
        }
        MeshChunk {
            key,
            center,
            radius: max_r2.sqrt().max(1.0),
            lod,
            vertices: self.vertices,
            indices: self.indices,
        }
    }
}

/// Spatial chunk container keeping total chunk count around ~55–75 chunks across
/// the 6 km × 6 km map (250 m chunks in the dense central 2 km × 2 km core,
/// 1000 m super-chunks in the countryside ring, and 4 quadrant chunks for outer peaks).
struct ChunkGrid {
    map: HashMap<(i32, i32), (u8, MeshBuilder)>,
}

impl ChunkGrid {
    fn new() -> Self {
        Self {
            map: HashMap::with_capacity(80),
        }
    }

    #[inline]
    fn key_and_lod(x: f32, z: f32) -> ((i32, i32), u8) {
        let ax = x.abs();
        let az = z.abs();
        if ax < 1000.0 && az < 1000.0 {
            let cx = (x / CHUNK_SIZE_M).floor() as i32;
            let cz = (z / CHUNK_SIZE_M).floor() as i32;
            ((cx, cz), 0)
        } else if ax < 2200.0 && az < 2200.0 {
            let sx = (x / 1100.0).floor() as i32;
            let sz = (z / 1100.0).floor() as i32;
            ((100 + sx, 100 + sz), 1)
        } else {
            let qx = if x >= 0.0 { 1 } else { 0 };
            let qz = if z >= 0.0 { 1 } else { 0 };
            ((200 + qx, 200 + qz), 2)
        }
    }

    #[inline]
    fn builder_at(&mut self, x: f32, z: f32) -> &mut MeshBuilder {
        let (key, lod) = Self::key_and_lod(x, z);
        &mut self
            .map
            .entry(key)
            .or_insert_with(|| (lod, MeshBuilder::with_capacity(2048, 6144)))
            .1
    }

    #[inline]
    fn builder_key(&mut self, key: (i32, i32), lod: u8) -> &mut MeshBuilder {
        &mut self
            .map
            .entry(key)
            .or_insert_with(|| (lod, MeshBuilder::with_capacity(2048, 6144)))
            .1
    }

    fn finalize(self) -> Vec<MeshChunk> {
        let mut entries: Vec<_> = self.map.into_iter().collect();
        entries.sort_by_key(|(k, _)| *k);
        let mut out = Vec::with_capacity(entries.len());
        for (key, (lod, mb)) in entries {
            if !mb.indices.is_empty() {
                out.push(mb.into_chunk(key, lod));
            }
        }
        out
    }
}

// ============================================================================
// 1. Multi-LOD Chunked Terrain Mesh
// ============================================================================

fn terrain_vertex(terrain: &AegeanTerrain, x: f32, z: f32, step: f32) -> WorldVertex {
    let h = terrain.height(x, z);
    let n = terrain.normal(x, z);
    let biome = terrain.biome(x, z);
    let slope = (1.0 - n[1]).clamp(0.0, 1.0);

    // Local concavity AO from 4-tap neighborhood
    let h_avg = 0.25
        * (terrain.height(x + step, z)
            + terrain.height(x - step, z)
            + terrain.height(x, z + step)
            + terrain.height(x, z - step));
    let concavity = (h - h_avg) / step.max(1.0);
    let ao = (0.86 + concavity * 0.65).clamp(0.56, 1.0);

    let noise = hash_2d((x * 0.08).floor() as i32, (z * 0.08).floor() as i32);
    let micro = 0.93 + 0.14 * noise;

    let (rgb, mat) = if (biome == Biome::AcropolisMassif && slope > 0.20) || slope > 0.36 {
        // Steep limestone cliffs & Acropolis crags
        let base = if h > 135.0 {
            [0.57, 0.56, 0.54]
        } else {
            [0.75, 0.71, 0.62]
        };
        (tint_rgb(base, micro), MAT_LIMESTONE)
    } else if biome == Biome::SnowyMountains || h > 142.0 {
        // High Parnassus snowy ridges
        let snow_t = ((h - 125.0) / 45.0).clamp(0.0, 1.0) * (1.0 - slope * 1.4).clamp(0.0, 1.0);
        let rock = [0.56, 0.54, 0.50];
        let snow = [0.91, 0.94, 0.97];
        (
            tint_rgb(lerp_rgb(rock, snow, snow_t), 0.96 + 0.08 * noise),
            MAT_TERRAIN,
        )
    } else if h < 2.6 && slope < 0.30 {
        // Golden Aegean sandy beach & shallow lagoon seabed
        let wet_t = ((h + 0.5) / 1.4).clamp(0.0, 1.0);
        let wet_sand = [0.56, 0.51, 0.38];
        let dry_sand = [0.85, 0.77, 0.58];
        (
            tint_rgb(lerp_rgb(wet_sand, dry_sand, wet_t), micro),
            MAT_TERRAIN,
        )
    } else {
        match biome {
            Biome::AcropolisMassif => (tint_rgb([0.78, 0.74, 0.65], micro), MAT_LIMESTONE),
            Biome::OldTownAlleys | Biome::HarborPromenade => {
                (tint_rgb([0.67, 0.62, 0.53], micro), MAT_TERRAIN)
            }
            Biome::CoastalHighway => (tint_rgb([0.62, 0.59, 0.49], micro), MAT_TERRAIN),
            Biome::OliveCountryside => {
                let grass = [0.43, 0.49, 0.29];
                let ochre = [0.60, 0.50, 0.35];
                let blend = (0.35 + 0.45 * ((x * 0.007).sin() * (z * 0.007).cos()) + 0.2 * noise)
                    .clamp(0.0, 1.0);
                (tint_rgb(lerp_rgb(grass, ochre, blend), micro), MAT_TERRAIN)
            }
            Biome::LagoonAndBeach | Biome::AegeanSea => {
                (tint_rgb([0.68, 0.63, 0.48], micro), MAT_TERRAIN)
            }
            Biome::SnowyMountains => (tint_rgb([0.86, 0.89, 0.93], micro), MAT_TERRAIN),
        }
    };

    WorldVertex::new([x, h, z], n, rgb, mat, ao, noise)
}

fn emit_terrain_patch(
    mb: &mut MeshBuilder,
    terrain: &AegeanTerrain,
    x0: f32,
    z0: f32,
    nx: usize,
    nz: usize,
    step: f32,
    skip_deep_sea: bool,
    skirt_depth: f32,
) {
    let cols = nx + 1;
    let rows = nz + 1;
    let mut grid_verts = Vec::with_capacity(cols * rows);
    for iz in 0..rows {
        let z = z0 + iz as f32 * step;
        for ix in 0..cols {
            let x = x0 + ix as f32 * step;
            grid_verts.push(terrain_vertex(terrain, x, z, step));
        }
    }

    // Track which vertices are actually referenced so deep-sea skipped quads don't bloat buffers
    let mut v_map = vec![u32::MAX; cols * rows];
    let mut get_idx = |mb: &mut MeshBuilder, idx: usize| -> u32 {
        let m = v_map[idx];
        if m != u32::MAX {
            m
        } else {
            let new_i = mb.push_vertex(grid_verts[idx]);
            v_map[idx] = new_i;
            new_i
        }
    };

    for iz in 0..nz {
        for ix in 0..nx {
            let i00 = iz * cols + ix;
            let i10 = i00 + 1;
            let i01 = i00 + cols;
            let i11 = i01 + 1;

            if skip_deep_sea
                && grid_verts[i00].pos[1] < -10.0
                && grid_verts[i10].pos[1] < -10.0
                && grid_verts[i01].pos[1] < -10.0
                && grid_verts[i11].pos[1] < -10.0
            {
                continue;
            }

            let v00 = get_idx(mb, i00);
            let v10 = get_idx(mb, i10);
            let v01 = get_idx(mb, i01);
            let v11 = get_idx(mb, i11);
            // CCW upward (+Y normal: (v01 - v00) × (v10 - v00) = +Z × +X = +Y)
            mb.push_quad_idx(v00, v01, v11, v10);
        }
    }

    // Optional downward skirt around patch perimeter to seal LOD transitions
    if skirt_depth > 0.0 {
        let mut emit_edge = |a: usize, b: usize| {
            let va = grid_verts[a];
            let vb = grid_verts[b];
            if skip_deep_sea && va.pos[1] < -10.0 && vb.pos[1] < -10.0 {
                return;
            }
            let p0 = va.pos;
            let p1 = vb.pos;
            let p2 = [vb.pos[0], vb.pos[1] - skirt_depth, vb.pos[2]];
            let p3 = [va.pos[0], va.pos[1] - skirt_depth, va.pos[2]];
            let rgb = [va.color_mat[0], va.color_mat[1], va.color_mat[2]];
            let mat = va.color_mat[3] as u32;
            mb.push_quad_flat(
                p0,
                p1,
                p2,
                p3,
                rgb,
                mat,
                [va.ao, vb.ao, 0.55, 0.55],
                va.seed,
            );
        };
        for ix in 0..nx {
            emit_edge(ix, ix + 1); // -Z edge
            emit_edge(nz * cols + ix + 1, nz * cols + ix); // +Z edge
        }
        for iz in 0..nz {
            emit_edge((iz + 1) * cols, iz * cols); // -X edge
            emit_edge(iz * cols + nx, (iz + 1) * cols + nx); // +X edge
        }
    }
}

fn build_terrain_lods(grid: &mut ChunkGrid, terrain: &AegeanTerrain) {
    // LOD 0: Central 2 km × 2 km ([-1000, 1000]) at ~7.8125 m resolution (32×32 per 250 m chunk)
    let inner_step = CHUNK_SIZE_M / 32.0; // 7.8125 m (~8 m)
    for cz in -4..4 {
        for cx in -4..4 {
            let x0 = cx as f32 * CHUNK_SIZE_M;
            let z0 = cz as f32 * CHUNK_SIZE_M;
            let on_border = cx == -4 || cx == 3 || cz == -4 || cz == 3;
            let mb = grid.builder_key((cx, cz), 0);
            emit_terrain_patch(
                mb,
                terrain,
                x0,
                z0,
                32,
                32,
                inner_step,
                true,
                if on_border { 4.5 } else { 0.0 },
            );
        }
    }

    // LOD 1: Countryside ring ([-2200, 2200] minus [-1000, 1000]) at 24 m resolution
    let mid_step = 24.0f32;
    let mid_bands: [(f32, f32, f32, f32); 4] = [
        (-2200.0, -2200.0, 2200.0, -1000.0), // North strip
        (-2200.0, 1000.0, 2200.0, 2200.0),   // South strip
        (-2200.0, -1000.0, -1000.0, 1000.0), // West strip
        (1000.0, -1000.0, 2200.0, 1000.0),   // East strip
    ];
    for (bx0, bz0, bx1, bz1) in mid_bands {
        // Subdivide each strip into ~1100 m tiles matching LOD 1 super-chunks
        let tile = 1100.0f32;
        let mut z = bz0;
        while z < bz1 - 1.0 {
            let z_end = (z + tile).min(bz1);
            let mut x = bx0;
            while x < bx1 - 1.0 {
                let x_end = (x + tile).min(bx1);
                let nx = ((x_end - x) / mid_step).round().max(2.0) as usize;
                let nz = ((z_end - z) / mid_step).round().max(2.0) as usize;
                let step_x = (x_end - x) / nx as f32;
                let step_z = (z_end - z) / nz as f32;
                let cx_mid = 0.5 * (x + x_end);
                let cz_mid = 0.5 * (z + z_end);
                let mb = grid.builder_at(cx_mid, cz_mid);
                emit_terrain_patch_rect(mb, terrain, x, z, nx, nz, step_x, step_z, true, 6.0);
                x = x_end;
            }
            z = z_end;
        }
    }

    // LOD 2: Outer Snowy Mountains & Horizon Ring ([-3000, 3000] minus [-2200, 2200]) at ~64 m
    let outer_step = 64.0f32;
    let outer_bands: [(f32, f32, f32, f32); 4] = [
        (-WORLD_HALF_M, -WORLD_HALF_M, WORLD_HALF_M, -2200.0),
        (-WORLD_HALF_M, 2200.0, WORLD_HALF_M, WORLD_HALF_M),
        (-WORLD_HALF_M, -2200.0, -2200.0, 2200.0),
        (2200.0, -2200.0, WORLD_HALF_M, 2200.0),
    ];
    for (bx0, bz0, bx1, bz1) in outer_bands {
        // Split at 0 so each piece lands cleanly in its quadrant super-chunk
        let xs: Vec<(f32, f32)> = if bx0 < 0.0 && bx1 > 0.0 {
            vec![(bx0, 0.0), (0.0, bx1)]
        } else {
            vec![(bx0, bx1)]
        };
        let zs: Vec<(f32, f32)> = if bz0 < 0.0 && bz1 > 0.0 {
            vec![(bz0, 0.0), (0.0, bz1)]
        } else {
            vec![(bz0, bz1)]
        };
        for &(x0, x1) in &xs {
            for &(z0, z1) in &zs {
                let nx = ((x1 - x0) / outer_step).round().max(2.0) as usize;
                let nz = ((z1 - z0) / outer_step).round().max(2.0) as usize;
                let sx = (x1 - x0) / nx as f32;
                let sz = (z1 - z0) / nz as f32;
                let mb = grid.builder_at(0.5 * (x0 + x1), 0.5 * (z0 + z1));
                emit_terrain_patch_rect(mb, terrain, x0, z0, nx, nz, sx, sz, true, 0.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_terrain_patch_rect(
    mb: &mut MeshBuilder,
    terrain: &AegeanTerrain,
    x0: f32,
    z0: f32,
    nx: usize,
    nz: usize,
    step_x: f32,
    step_z: f32,
    skip_deep_sea: bool,
    skirt_depth: f32,
) {
    let cols = nx + 1;
    let rows = nz + 1;
    let avg_step = 0.5 * (step_x + step_z);
    let mut grid_verts = Vec::with_capacity(cols * rows);
    for iz in 0..rows {
        let z = z0 + iz as f32 * step_z;
        for ix in 0..cols {
            let x = x0 + ix as f32 * step_x;
            grid_verts.push(terrain_vertex(terrain, x, z, avg_step));
        }
    }
    let mut v_map = vec![u32::MAX; cols * rows];
    let mut get_idx = |mb: &mut MeshBuilder, idx: usize| -> u32 {
        let m = v_map[idx];
        if m != u32::MAX {
            m
        } else {
            let new_i = mb.push_vertex(grid_verts[idx]);
            v_map[idx] = new_i;
            new_i
        }
    };

    for iz in 0..nz {
        for ix in 0..nx {
            let i00 = iz * cols + ix;
            let i10 = i00 + 1;
            let i01 = i00 + cols;
            let i11 = i01 + 1;
            if skip_deep_sea
                && grid_verts[i00].pos[1] < -12.0
                && grid_verts[i10].pos[1] < -12.0
                && grid_verts[i01].pos[1] < -12.0
                && grid_verts[i11].pos[1] < -12.0
            {
                continue;
            }
            let v00 = get_idx(mb, i00);
            let v10 = get_idx(mb, i10);
            let v01 = get_idx(mb, i01);
            let v11 = get_idx(mb, i11);
            mb.push_quad_idx(v00, v01, v11, v10);
        }
    }

    if skirt_depth > 0.0 {
        let mut emit_edge = |a: usize, b: usize| {
            let va = grid_verts[a];
            let vb = grid_verts[b];
            if skip_deep_sea && va.pos[1] < -12.0 && vb.pos[1] < -12.0 {
                return;
            }
            let p0 = va.pos;
            let p1 = vb.pos;
            let p2 = [vb.pos[0], vb.pos[1] - skirt_depth, vb.pos[2]];
            let p3 = [va.pos[0], va.pos[1] - skirt_depth, va.pos[2]];
            let rgb = [va.color_mat[0], va.color_mat[1], va.color_mat[2]];
            let mat = va.color_mat[3] as u32;
            mb.push_quad_flat(
                p0,
                p1,
                p2,
                p3,
                rgb,
                mat,
                [va.ao, vb.ao, 0.55, 0.55],
                va.seed,
            );
        };
        for ix in 0..nx {
            emit_edge(ix, ix + 1);
            emit_edge(nz * cols + ix + 1, nz * cols + ix);
        }
        for iz in 0..nz {
            emit_edge((iz + 1) * cols, iz * cols);
            emit_edge(iz * cols + nx, (iz + 1) * cols + nx);
        }
    }
}

// ============================================================================
// 2. Acropolis Citadel, Parthenon Doric Temple & Colossal Athena Statue
// ============================================================================

fn build_acropolis_citadel(grid: &mut ChunkGrid, terrain: &AegeanTerrain) {
    let acrop_x = 330.0f32;
    let acrop_z = -140.0f32;
    let y_plateau = terrain.height(acrop_x, acrop_z).max(60.0);
    let mb = grid.builder_at(acrop_x, acrop_z);

    let limestone = [0.77, 0.73, 0.64];
    let limestone_dark = [0.66, 0.62, 0.54];
    let marble = [0.92, 0.90, 0.85];
    let marble_warm = [0.88, 0.84, 0.76];
    let gold = [0.95, 0.77, 0.28];
    let terracotta = [0.74, 0.35, 0.22];

    // --- 2a. Cyclopean Limestone Retaining Walls & Bastion Terraces ---
    let rot_c = (-0.12f32).cos();
    let rot_s = (-0.12f32).sin();
    let wall_base = y_plateau - 24.0;
    let wall_top = y_plateau + 0.6;

    // Main citadel terrace plinth
    mb.push_box_oriented(
        acrop_x,
        wall_base,
        wall_top - 0.6,
        acrop_z,
        108.0,
        70.0,
        rot_c,
        rot_s,
        limestone,
        MAT_LIMESTONE,
        0.58,
        0.92,
        1.1,
        false,
    );

    // Perimeter parapet walls (North, South, East) + buttresses
    mb.push_box_oriented(
        acrop_x + rot_s * 34.0,
        wall_top - 0.8,
        wall_top + 1.4,
        acrop_z - rot_c * 34.0,
        108.0,
        2.4,
        rot_c,
        rot_s,
        limestone_dark,
        MAT_LIMESTONE,
        0.75,
        0.95,
        1.2,
        false,
    );
    mb.push_box_oriented(
        acrop_x - rot_s * 34.0,
        wall_top - 0.8,
        wall_top + 1.4,
        acrop_z + rot_c * 34.0,
        108.0,
        2.4,
        rot_c,
        rot_s,
        limestone_dark,
        MAT_LIMESTONE,
        0.75,
        0.95,
        1.3,
        false,
    );
    let (ex, ez) = rot_xz(acrop_x, acrop_z, 53.0, 0.0, rot_c, rot_s);
    mb.push_box_oriented(
        ex,
        wall_top - 0.8,
        wall_top + 1.6,
        ez,
        2.6,
        70.0,
        rot_c,
        rot_s,
        limestone_dark,
        MAT_LIMESTONE,
        0.75,
        0.95,
        1.4,
        false,
    );

    // 4 Corner watch-bastions & flanking buttress piers along north/south cliffs
    for &sx in &[-52.0f32, -26.0, 0.0, 26.0, 52.0] {
        for &sz in &[-35.5f32, 35.5] {
            let (bx, bz) = rot_xz(acrop_x, acrop_z, sx, sz, rot_c, rot_s);
            let is_corner = sx.abs() > 45.0;
            let bw = if is_corner { 8.0 } else { 4.2 };
            let bd = if is_corner { 8.0 } else { 3.8 };
            mb.push_box_oriented(
                bx,
                wall_base - 4.0,
                wall_top + if is_corner { 2.2 } else { 0.8 },
                bz,
                bw,
                bd,
                rot_c,
                rot_s,
                limestone_dark,
                MAT_LIMESTONE,
                0.55,
                0.92,
                1.5 + sx * 0.01,
                false,
            );
        }
    }

    // --- 2b. Grand Ceremonial Staircase & Propylaea Gateway (West Flank) ---
    let stair_start_x = acrop_x - 98.0;
    let stair_end_x = acrop_x - 54.0;
    let stair_z = acrop_z + 4.0;
    let stair_y0 = terrain.height(stair_start_x, stair_z).min(y_plateau - 12.0);
    let stair_steps = 36usize;
    let stair_w = 14.0f32;
    for i in 0..stair_steps {
        let t0 = i as f32 / stair_steps as f32;
        let t1 = (i + 1) as f32 / stair_steps as f32;
        let sx = stair_start_x + (stair_end_x - stair_start_x) * (0.5 * (t0 + t1));
        let step_len = (stair_end_x - stair_start_x) / stair_steps as f32 + 0.25;
        let sy_top = stair_y0 + (y_plateau - stair_y0) * t1;
        let sy_bot = (sy_top - 4.5).min(terrain.height(sx, stair_z) - 2.0);
        mb.push_box_oriented(
            sx,
            sy_bot,
            sy_top,
            stair_z,
            step_len,
            stair_w,
            1.0,
            0.0,
            if i % 2 == 0 { marble_warm } else { limestone },
            MAT_MARBLE,
            0.68,
            0.94,
            2.1 + i as f32 * 0.03,
            false,
        );
    }
    // Flanking parapet balustrades along the staircase
    for &side in &[-1.0f32, 1.0] {
        let pz = stair_z + side * (stair_w * 0.5 + 0.9);
        for seg in 0..6 {
            let t0 = seg as f32 / 6.0;
            let t1 = (seg + 1) as f32 / 6.0;
            let sx = stair_start_x + (stair_end_x - stair_start_x) * (0.5 * (t0 + t1));
            let sy = stair_y0 + (y_plateau - stair_y0) * t1;
            mb.push_box_oriented(
                sx,
                sy - 5.5,
                sy + 1.35,
                pz,
                (stair_end_x - stair_start_x) / 6.0 + 0.2,
                1.6,
                1.0,
                0.0,
                limestone,
                MAT_LIMESTONE,
                0.65,
                0.95,
                2.5,
                false,
            );
        }
    }

    // Propylaea 6-column Doric gateway at top of ceremonial stairs
    let prop_x = acrop_x - 51.0;
    let prop_z = stair_z;
    let prop_col_h = 8.0f32;
    for i in 0..6 {
        let cz = prop_z - 8.5 + i as f32 * 3.4;
        mb.push_cylinder(
            prop_x,
            y_plateau,
            y_plateau + prop_col_h,
            cz,
            0.65,
            0.52,
            8,
            marble,
            MAT_MARBLE,
            0.74,
            0.96,
            2.7 + i as f32 * 0.1,
            false,
            false,
        );
        mb.push_box_oriented(
            prop_x,
            y_plateau + prop_col_h,
            y_plateau + prop_col_h + 0.45,
            cz,
            1.45,
            1.45,
            1.0,
            0.0,
            marble,
            MAT_MARBLE,
            0.85,
            0.98,
            2.8,
            false,
        );
    }
    mb.push_box_oriented(
        prop_x,
        y_plateau + prop_col_h + 0.45,
        y_plateau + prop_col_h + 2.2,
        prop_z,
        4.2,
        20.0,
        1.0,
        0.0,
        marble_warm,
        MAT_MARBLE,
        0.82,
        0.97,
        2.9,
        true,
    );

    // --- 2c. Parthenon Doric Temple (8 × 17 Peristyle) ---
    let p_cx = acrop_x + 12.0;
    let p_cz = acrop_z - 2.0;
    let p_rot = -0.12f32;
    let (pc, ps) = (p_rot.cos(), p_rot.sin());
    let temple_len = 62.0f32; // along local X (17 columns)
    let temple_wid = 30.0f32; // along local Z (8 columns)

    // 3-step Crepidoma podium
    let mut cur_y = y_plateau;
    for step in 0..3 {
        let shrink = step as f32 * 1.4;
        let step_h = 0.72;
        mb.push_box_oriented(
            p_cx,
            cur_y,
            cur_y + step_h,
            p_cz,
            temple_len + 4.2 - shrink,
            temple_wid + 4.2 - shrink,
            pc,
            ps,
            marble_warm,
            MAT_MARBLE,
            0.76,
            0.96,
            3.0 + step as f32 * 0.1,
            false,
        );
        cur_y += step_h;
    }

    // 8 × 17 fluted-style octagonal Doric columns
    let col_h = 10.4f32;
    let nx_cols = 17usize;
    let nz_cols = 8usize;
    let span_x = temple_len - 2.6;
    let span_z = temple_wid - 2.6;
    for ix in 0..nx_cols {
        for iz in 0..nz_cols {
            let is_edge = ix == 0 || ix == nx_cols - 1 || iz == 0 || iz == nz_cols - 1;
            if !is_edge {
                continue;
            }
            let lx = -span_x * 0.5 + span_x * (ix as f32 / (nx_cols - 1) as f32);
            let lz = -span_z * 0.5 + span_z * (iz as f32 / (nz_cols - 1) as f32);
            let (wx, wz) = rot_xz(p_cx, p_cz, lx, lz, pc, ps);
            let seed = 4.0 + (ix * 17 + iz) as f32 * 0.01;
            // Shaft (8-sided fluted Doric look)
            mb.push_cylinder(
                wx,
                cur_y,
                cur_y + col_h - 0.55,
                wz,
                0.88,
                0.68,
                8,
                marble,
                MAT_MARBLE,
                0.70,
                0.96,
                seed,
                false,
                false,
            );
            // Echinus flare
            mb.push_cylinder(
                wx,
                cur_y + col_h - 0.55,
                cur_y + col_h - 0.22,
                wz,
                0.68,
                0.92,
                8,
                marble,
                MAT_MARBLE,
                0.82,
                0.96,
                seed,
                false,
                false,
            );
            // Square Abacus capital
            mb.push_box_oriented(
                wx,
                cur_y + col_h - 0.22,
                cur_y + col_h,
                wz,
                1.92,
                1.92,
                pc,
                ps,
                marble,
                MAT_MARBLE,
                0.86,
                0.98,
                seed,
                true,
            );
        }
    }

    // Inner Cella (Naos) sanctuary block + gilded sanctuary portal
    mb.push_box_oriented(
        p_cx,
        cur_y,
        cur_y + col_h - 0.4,
        p_cz,
        temple_len - 13.0,
        temple_wid - 10.5,
        pc,
        ps,
        marble_warm,
        MAT_MARBLE,
        0.58,
        0.84,
        4.5,
        false,
    );
    let (door_x, door_z) = rot_xz(p_cx, p_cz, -(temple_len - 12.6) * 0.5, 0.0, pc, ps);
    mb.push_box_oriented(
        door_x,
        cur_y,
        cur_y + 6.4,
        door_z,
        0.6,
        4.2,
        pc,
        ps,
        gold,
        MAT_GOLD,
        0.62,
        0.92,
        4.6,
        false,
    );

    // Entablature: Architrave + Triglyph Frieze + Projecting Cornice
    let ent_y = cur_y + col_h;
    mb.push_box_oriented(
        p_cx,
        ent_y,
        ent_y + 1.35,
        p_cz,
        temple_len + 0.6,
        temple_wid + 0.6,
        pc,
        ps,
        marble,
        MAT_MARBLE,
        0.78,
        0.94,
        4.7,
        true,
    );
    // Frieze band
    mb.push_box_oriented(
        p_cx,
        ent_y + 1.35,
        ent_y + 2.55,
        p_cz,
        temple_len + 0.3,
        temple_wid + 0.3,
        pc,
        ps,
        marble_warm,
        MAT_MARBLE,
        0.75,
        0.92,
        4.8,
        false,
    );
    // Rhythmic triglyph blocks along both long facades
    for ix in 0..nx_cols {
        let lx = -span_x * 0.5 + span_x * (ix as f32 / (nx_cols - 1) as f32);
        for &sz in &[-(temple_wid * 0.5 + 0.25), temple_wid * 0.5 + 0.25] {
            let (tx, tz) = rot_xz(p_cx, p_cz, lx, sz, pc, ps);
            mb.push_box_oriented(
                tx,
                ent_y + 1.42,
                ent_y + 2.48,
                tz,
                0.72,
                0.35,
                pc,
                ps,
                marble,
                MAT_MARBLE,
                0.80,
                0.96,
                4.9,
                false,
            );
        }
    }
    // Projecting cornice
    let eave_y = ent_y + 3.15;
    mb.push_box_oriented(
        p_cx,
        ent_y + 2.55,
        eave_y,
        p_cz,
        temple_len + 2.2,
        temple_wid + 2.2,
        pc,
        ps,
        marble,
        MAT_MARBLE,
        0.82,
        0.99,
        5.0,
        true,
    );

    // Triangular Pediments (East & West) + Pitched Terracotta Roof
    let ridge_h = 4.6f32;
    let half_l = temple_len * 0.5 + 1.2;
    let half_w = temple_wid * 0.5 + 1.3;
    let w_n = pt_oriented(p_cx, eave_y, p_cz, -half_l, -half_w, pc, ps);
    let w_s = pt_oriented(p_cx, eave_y, p_cz, -half_l, half_w, pc, ps);
    let w_top = pt_oriented(p_cx, eave_y + ridge_h, p_cz, -half_l, 0.0, pc, ps);
    let e_n = pt_oriented(p_cx, eave_y, p_cz, half_l, -half_w, pc, ps);
    let e_s = pt_oriented(p_cx, eave_y, p_cz, half_l, half_w, pc, ps);
    let e_top = pt_oriented(p_cx, eave_y + ridge_h, p_cz, half_l, 0.0, pc, ps);

    // West & East pediment tympanum triangles
    mb.push_tri_flat(
        w_s,
        w_top,
        w_n,
        marble_warm,
        MAT_MARBLE,
        [0.76, 0.96, 0.76],
        5.1,
    );
    mb.push_tri_flat(
        e_n,
        e_top,
        e_s,
        marble_warm,
        MAT_MARBLE,
        [0.76, 0.96, 0.76],
        5.2,
    );
    // Pitched terracotta roof planes
    mb.push_quad_flat(
        w_n,
        w_top,
        e_top,
        e_n,
        terracotta,
        MAT_TERRACOTTA,
        [0.82, 0.98, 0.98, 0.82],
        5.3,
    );
    mb.push_quad_flat(
        e_s,
        e_top,
        w_top,
        w_s,
        terracotta,
        MAT_TERRACOTTA,
        [0.82, 0.98, 0.98, 0.82],
        5.4,
    );
    // Marble ridge beam
    mb.push_box_oriented(
        p_cx,
        eave_y + ridge_h - 0.15,
        eave_y + ridge_h + 0.45,
        p_cz,
        temple_len + 2.6,
        0.9,
        pc,
        ps,
        marble,
        MAT_MARBLE,
        0.88,
        1.0,
        5.5,
        false,
    );

    // Gilded Roof Acroteria (apex + 4 corners)
    for &(lx, lz, y_a, rad, h) in &[
        (-half_l, 0.0, eave_y + ridge_h + 0.3, 0.95, 2.6),
        (half_l, 0.0, eave_y + ridge_h + 0.3, 0.95, 2.6),
        (-half_l, -half_w, eave_y + 0.1, 0.55, 1.5),
        (-half_l, half_w, eave_y + 0.1, 0.55, 1.5),
        (half_l, -half_w, eave_y + 0.1, 0.55, 1.5),
        (half_l, half_w, eave_y + 0.1, 0.55, 1.5),
    ] {
        let (ax, az) = rot_xz(p_cx, p_cz, lx, lz, pc, ps);
        mb.push_cone(ax, y_a, h, az, rad, 6, gold, MAT_GOLD, 0.85, 1.0, 5.6);
    }

    // --- 2d. Colossal Stylized Athena Promachos Statue ---
    let (st_x, st_z) = rot_xz(acrop_x, acrop_z, -34.0, 12.0, rot_c, rot_s);
    // Stepped marble pedestal
    mb.push_box_oriented(
        st_x,
        y_plateau,
        y_plateau + 1.2,
        st_z,
        6.2,
        6.2,
        1.0,
        0.0,
        marble_warm,
        MAT_MARBLE,
        0.72,
        0.92,
        6.0,
        false,
    );
    mb.push_box_oriented(
        st_x,
        y_plateau + 1.2,
        y_plateau + 4.4,
        st_z,
        4.4,
        4.4,
        1.0,
        0.0,
        marble,
        MAT_MARBLE,
        0.78,
        0.96,
        6.1,
        false,
    );
    mb.push_box_oriented(
        st_x,
        y_plateau + 4.4,
        y_plateau + 4.9,
        st_z,
        4.9,
        4.9,
        1.0,
        0.0,
        gold,
        MAT_GOLD,
        0.85,
        0.98,
        6.2,
        false,
    );

    let foot_y = y_plateau + 4.9;
    // Draped chiton skirt (fluted tapered cylinder)
    mb.push_cylinder(
        st_x,
        foot_y,
        foot_y + 6.4,
        st_z,
        1.75,
        1.12,
        10,
        marble,
        MAT_MARBLE,
        0.72,
        0.94,
        6.3,
        true,
        false,
    );
    // Gilded waist belt & aegis breastplate
    mb.push_cylinder(
        st_x,
        foot_y + 6.3,
        foot_y + 6.8,
        st_z,
        1.18,
        1.15,
        10,
        gold,
        MAT_GOLD,
        0.85,
        0.98,
        6.4,
        false,
        false,
    );
    // Upper torso & shoulders
    mb.push_cylinder(
        st_x,
        foot_y + 6.8,
        foot_y + 10.2,
        st_z,
        1.12,
        1.48,
        10,
        marble,
        MAT_MARBLE,
        0.80,
        0.97,
        6.5,
        true,
        false,
    );
    mb.push_box_oriented(
        st_x,
        foot_y + 9.2,
        foot_y + 10.4,
        st_z,
        1.7,
        3.6,
        1.0,
        0.0,
        marble,
        MAT_MARBLE,
        0.82,
        0.98,
        6.6,
        true,
    );
    // Head + Corinthian helmet + sweeping gilded crest
    mb.push_ellipsoid(
        st_x,
        foot_y + 11.4,
        st_z,
        0.85,
        1.05,
        0.85,
        5,
        8,
        marble,
        MAT_MARBLE,
        6.7,
    );
    mb.push_ellipsoid(
        st_x,
        foot_y + 11.8,
        st_z,
        0.94,
        0.95,
        1.02,
        5,
        8,
        gold,
        MAT_GOLD,
        6.8,
    );
    mb.push_box_oriented(
        st_x + 0.35,
        foot_y + 12.2,
        foot_y + 14.2,
        st_z,
        2.3,
        0.38,
        1.0,
        0.0,
        gold,
        MAT_GOLD,
        0.88,
        1.0,
        6.9,
        true,
    );

    // Towering gilded spear held in right hand (south-west side)
    let spear_x = st_x - 1.0;
    let spear_z = st_z - 2.2;
    mb.push_cylinder(
        spear_x,
        foot_y,
        foot_y + 16.5,
        spear_z,
        0.16,
        0.13,
        6,
        gold,
        MAT_GOLD,
        0.82,
        1.0,
        7.0,
        false,
        false,
    );
    mb.push_cone(
        spear_x,
        foot_y + 16.5,
        2.4,
        spear_z,
        0.42,
        6,
        gold,
        MAT_GOLD,
        0.90,
        1.0,
        7.1,
    );

    // Grand bronze-gold round shield resting at left side (facing harbor)
    let sh_x = st_x - 1.3;
    let sh_z = st_z + 2.3;
    mb.push_ellipsoid(
        sh_x,
        foot_y + 3.4,
        sh_z,
        0.42,
        2.35,
        2.35,
        5,
        10,
        gold,
        MAT_GOLD,
        7.2,
    );
    mb.push_ellipsoid(
        sh_x - 0.28,
        foot_y + 3.4,
        sh_z,
        0.25,
        0.72,
        0.72,
        4,
        8,
        marble,
        MAT_MARBLE,
        7.3,
    );
}

// ============================================================================
// 3. Offshore Island Tholos Sanctuary
// ============================================================================

fn build_island_tholos(grid: &mut ChunkGrid, terrain: &AegeanTerrain) {
    let tx = -320.0f32;
    let tz = 920.0f32;
    let ty = terrain.height(tx, tz).max(6.0);
    let mb = grid.builder_at(tx, tz);

    let limestone = [0.76, 0.72, 0.63];
    let marble = [0.92, 0.90, 0.85];
    let marble_warm = [0.87, 0.83, 0.75];
    let terracotta = [0.75, 0.36, 0.22];
    let gold = [0.95, 0.77, 0.28];

    // Deep foundation drum anchored into the island peak
    mb.push_cylinder(
        tx,
        ty - 8.0,
        ty,
        tz,
        13.8,
        13.2,
        16,
        limestone,
        MAT_LIMESTONE,
        0.58,
        0.90,
        8.0,
        true,
        false,
    );
    // 3-step circular marble podium
    let mut y = ty;
    for s in 0..3 {
        let r = 12.6 - s as f32 * 0.75;
        mb.push_cylinder(
            tx,
            y,
            y + 0.55,
            tz,
            r,
            r,
            16,
            marble_warm,
            MAT_MARBLE,
            0.76,
            0.96,
            8.1 + s as f32 * 0.1,
            true,
            false,
        );
        y += 0.55;
    }

    // Ring of 16 Doric marble columns
    let col_r = 9.8f32;
    let col_h = 7.2f32;
    for i in 0..16 {
        let a = (i as f32 / 16.0) * TAU;
        let cx = tx + a.cos() * col_r;
        let cz = tz + a.sin() * col_r;
        mb.push_cylinder(
            cx,
            y,
            y + col_h,
            cz,
            0.52,
            0.42,
            8,
            marble,
            MAT_MARBLE,
            0.74,
            0.96,
            8.3 + i as f32 * 0.05,
            true,
            false,
        );
    }

    // Circular inner cella drum
    mb.push_cylinder(
        tx,
        y,
        y + col_h - 0.2,
        tz,
        6.2,
        6.2,
        16,
        marble_warm,
        MAT_MARBLE,
        0.62,
        0.88,
        8.6,
        true,
        false,
    );

    // Circular entablature ring
    let ent_y = y + col_h;
    mb.push_cylinder(
        tx,
        ent_y,
        ent_y + 1.55,
        tz,
        10.6,
        11.0,
        16,
        marble,
        MAT_MARBLE,
        0.82,
        0.98,
        8.7,
        true,
        true,
    );

    // Conical terracotta roof + gilded finial
    mb.push_cone(
        tx,
        ent_y + 1.55,
        4.4,
        tz,
        11.8,
        16,
        terracotta,
        MAT_TERRACOTTA,
        0.82,
        0.98,
        8.8,
    );
    mb.push_cone(
        tx,
        ent_y + 5.85,
        2.0,
        tz,
        0.65,
        6,
        gold,
        MAT_GOLD,
        0.88,
        1.0,
        8.9,
    );
}

// ============================================================================
// 4. Monumental Stone Aqueduct (North-East Valley of Old Town)
// ============================================================================

fn build_aqueduct(grid: &mut ChunkGrid, terrain: &AegeanTerrain) {
    let start = [140.0f32, -520.0f32];
    let end = [520.0f32, -330.0f32];
    let dx = end[0] - start[0];
    let dz = end[1] - start[1];
    let total_len = (dx * dx + dz * dz).sqrt();
    let dir_x = dx / total_len;
    let dir_z = dz / total_len;
    let yaw = dir_z.atan2(dir_x);
    let (cos_r, sin_r) = (yaw.cos(), yaw.sin());

    let bays = 18usize;
    let bay_len = total_len / bays as f32;
    let y_crest = terrain
        .height(start[0], start[1])
        .max(terrain.height(end[0], end[1]))
        + 13.5;

    let stone = [0.76, 0.71, 0.61];
    let stone_dark = [0.64, 0.59, 0.50];
    let water_hint = [0.16, 0.52, 0.64];

    for i in 0..=bays {
        let t = i as f32 / bays as f32;
        let px = start[0] + dx * t;
        let pz = start[1] + dz * t;
        let ground_y = terrain.height(px, pz) - 4.0;
        let mb = grid.builder_at(px, pz);

        // Tapered stone pier
        let pier_top = y_crest - 2.2;
        if pier_top > ground_y {
            mb.push_box_oriented(
                px,
                ground_y,
                pier_top,
                pz,
                3.4,
                4.2,
                cos_r,
                sin_r,
                stone_dark,
                MAT_LIMESTONE,
                0.58,
                0.90,
                9.0 + i as f32 * 0.07,
                false,
            );
            // Pier capital collar
            mb.push_box_oriented(
                px,
                pier_top - 4.6,
                pier_top - 4.0,
                pz,
                4.0,
                4.8,
                cos_r,
                sin_r,
                stone,
                MAT_LIMESTONE,
                0.76,
                0.95,
                9.1,
                true,
            );
        }

        // Arch span & water channel between pier i and pier i+1
        if i < bays {
            let mid_t = (i as f32 + 0.5) / bays as f32;
            let mx = start[0] + dx * mid_t;
            let mz = start[1] + dz * mid_t;
            let mb_span = grid.builder_at(mx, mz);

            // Top spandrel deck & cornice
            mb_span.push_box_oriented(
                mx,
                y_crest - 2.2,
                y_crest,
                mz,
                bay_len + 0.3,
                4.4,
                cos_r,
                sin_r,
                stone,
                MAT_LIMESTONE,
                0.74,
                0.96,
                9.2 + i as f32 * 0.05,
                true,
            );
            // Parapet walls framing the open water trough
            for &side in &[-1.7f32, 1.7] {
                let (wx, wz) = rot_xz(mx, mz, 0.0, side, cos_r, sin_r);
                mb_span.push_box_oriented(
                    wx,
                    y_crest,
                    y_crest + 1.15,
                    wz,
                    bay_len + 0.2,
                    0.75,
                    cos_r,
                    sin_r,
                    stone,
                    MAT_LIMESTONE,
                    0.82,
                    0.98,
                    9.3,
                    false,
                );
            }
            // Water channel ribbon inside trough
            mb_span.push_box_oriented(
                mx,
                y_crest,
                y_crest + 0.55,
                mz,
                bay_len + 0.2,
                2.5,
                cos_r,
                sin_r,
                water_hint,
                MAT_WATER_FOUNTAIN,
                0.90,
                1.0,
                9.4,
                false,
            );

            // Semicircular 6-segment stone arch ring under the spandrel
            let arch_r = (bay_len - 3.4) * 0.5;
            let arch_cy = y_crest - 2.2 - arch_r * 0.72;
            let segs = 6usize;
            for s in 0..segs {
                let a0 = PI * (s as f32 / segs as f32);
                let a1 = PI * ((s + 1) as f32 / segs as f32);
                let am = 0.5 * (a0 + a1);
                let lx = -am.cos() * arch_r;
                let vy = arch_cy + am.sin() * (arch_r * 0.72);
                let seg_w = (bay_len - 3.0) / segs as f32 + 0.45;
                let seg_h = (y_crest - 2.1 - vy).max(0.85);
                let (vx, vz) = rot_xz(mx, mz, lx, 0.0, cos_r, sin_r);
                mb_span.push_box_oriented(
                    vx,
                    vy,
                    vy + seg_h,
                    vz,
                    seg_w,
                    3.7,
                    cos_r,
                    sin_r,
                    stone_dark,
                    MAT_LIMESTONE,
                    0.66,
                    0.88,
                    9.5 + s as f32 * 0.04,
                    true,
                );
            }
        }
    }
}

// ============================================================================
// 5. Dense Athenaion Old Town, Harbor & Countryside Buildings
// ============================================================================

fn pick_plaster_palette(district: u8, seed: u32) -> [f32; 3] {
    let h = hash_u32(seed);
    match district {
        0 => {
            // Old Town: Cycladic whitewash, warm ochre, sun-washed terracotta, cream
            const PAL: [[f32; 3]; 6] = [
                [0.93, 0.91, 0.86],
                [0.90, 0.85, 0.74],
                [0.88, 0.77, 0.56],
                [0.85, 0.66, 0.52],
                [0.92, 0.88, 0.79],
                [0.86, 0.73, 0.58],
            ];
            PAL[(h as usize) % PAL.len()]
        }
        1 => {
            // Harbor: Mediterranean cream, apricot, coastal white, amber
            const PAL: [[f32; 3]; 5] = [
                [0.94, 0.92, 0.88],
                [0.91, 0.82, 0.65],
                [0.89, 0.73, 0.57],
                [0.92, 0.87, 0.76],
                [0.86, 0.78, 0.62],
            ];
            PAL[(h as usize) % PAL.len()]
        }
        2 => {
            // Hillside Villa: crisp whitewash & warm travertine
            const PAL: [[f32; 3]; 3] = [[0.95, 0.93, 0.90], [0.92, 0.89, 0.82], [0.89, 0.83, 0.72]];
            PAL[(h as usize) % PAL.len()]
        }
        _ => {
            // Countryside farm: rustic warm stone-plaster
            const PAL: [[f32; 3]; 3] = [[0.86, 0.81, 0.70], [0.83, 0.74, 0.59], [0.88, 0.84, 0.75]];
            PAL[(h as usize) % PAL.len()]
        }
    }
}

fn pick_shutter_color(seed: u32) -> [f32; 3] {
    const PAL: [[f32; 3]; 4] = [
        [0.16, 0.40, 0.65], // Aegean blue
        [0.21, 0.34, 0.21], // Olive shutter green
        [0.39, 0.25, 0.16], // Warm weathered cedar
        [0.18, 0.32, 0.46], // Deep coastal slate-blue
    ];
    PAL[(hash_u32(seed.wrapping_add(17)) as usize) % PAL.len()]
}

fn pick_roof_color(seed: u32) -> [f32; 3] {
    const PAL: [[f32; 3]; 4] = [
        [0.73, 0.34, 0.21],
        [0.68, 0.31, 0.19],
        [0.76, 0.40, 0.25],
        [0.64, 0.33, 0.22],
    ];
    PAL[(hash_u32(seed.wrapping_add(53)) as usize) % PAL.len()]
}

fn build_building_lot(grid: &mut ChunkGrid, terrain: &AegeanTerrain, lot: &BuildingLot) {
    let mb = grid.builder_at(lot.x, lot.z);
    let (cos_r, sin_r) = (lot.rot_y.cos(), lot.rot_y.sin());
    let w = lot.width.max(4.0);
    let d = lot.depth.max(4.0);
    let h = lot.height.max(3.6);
    let seed_f = hash_f32(lot.style_seed);

    // Sample all 4 corners so stone plinth extends cleanly down into any hillside slope
    let hw = w * 0.5;
    let hd = d * 0.5;
    let mut min_h = lot.y_base;
    let mut max_h = lot.y_base;
    for &(lx, lz) in &[(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)] {
        let (wx, wz) = rot_xz(lot.x, lot.z, lx, lz, cos_r, sin_r);
        let th = terrain.height(wx, wz);
        min_h = min_h.min(th);
        max_h = max_h.max(th);
    }

    let y_plinth_bot = min_h - 2.6;
    let y_ground = lot.y_base.max(max_h - 0.35);
    let y_eave = y_ground + h;

    let wall_rgb = pick_plaster_palette(lot.district, lot.style_seed);
    let stone_rgb = tint_rgb([0.74, 0.70, 0.61], 0.94 + 0.12 * seed_f);
    let shutter_rgb = pick_shutter_color(lot.style_seed);
    let roof_rgb = pick_roof_color(lot.style_seed);
    let wood_rgb = [0.38, 0.26, 0.16];
    let glass_dark = [0.09, 0.12, 0.16];

    // 1. Stone Plinth Foundation (guarantees zero floating buildings on slopes)
    mb.push_box_oriented(
        lot.x,
        y_plinth_bot,
        y_ground + 0.55,
        lot.z,
        w + 0.28,
        d + 0.28,
        cos_r,
        sin_r,
        stone_rgb,
        MAT_LIMESTONE,
        0.58,
        0.84,
        seed_f,
        false,
    );

    // 2. Main Plaster Massing (or L-shaped courtyard palazzo)
    let floors = lot.floors.max(1);
    if lot.has_courtyard && w >= 9.0 && d >= 9.0 {
        // Main front wing + side wing + enclosed sunlit courtyard wall
        let wing_d = d * 0.52;
        let (mx, mz) = rot_xz(lot.x, lot.z, 0.0, -d * 0.24, cos_r, sin_r);
        mb.push_box_oriented(
            mx,
            y_ground + 0.55,
            y_eave,
            mz,
            w,
            wing_d,
            cos_r,
            sin_r,
            wall_rgb,
            MAT_PLASTER,
            0.78,
            0.96,
            seed_f,
            false,
        );
        let side_w = w * 0.44;
        let (sx, sz) = rot_xz(lot.x, lot.z, -w * 0.28, d * 0.24, cos_r, sin_r);
        mb.push_box_oriented(
            sx,
            y_ground + 0.55,
            y_eave - 0.6,
            sz,
            side_w,
            d * 0.48,
            cos_r,
            sin_r,
            wall_rgb,
            MAT_PLASTER,
            0.76,
            0.94,
            seed_f + 0.1,
            false,
        );
        // Low courtyard garden wall
        let (gx, gz) = rot_xz(lot.x, lot.z, w * 0.22, d * 0.46, cos_r, sin_r);
        mb.push_box_oriented(
            gx,
            y_ground,
            y_ground + 2.1,
            gz,
            w * 0.52,
            0.45,
            cos_r,
            sin_r,
            stone_rgb,
            MAT_LIMESTONE,
            0.74,
            0.94,
            seed_f + 0.2,
            false,
        );
        // Roof over main wing
        emit_building_roof(
            mb,
            mx,
            y_eave,
            mz,
            w,
            wing_d,
            cos_r,
            sin_r,
            roof_rgb,
            wall_rgb,
            lot.style_seed,
            lot.district,
        );
        // Roof over side wing
        emit_building_roof(
            mb,
            sx,
            y_eave - 0.6,
            sz,
            side_w,
            d * 0.48,
            cos_r,
            sin_r,
            roof_rgb,
            wall_rgb,
            lot.style_seed.wrapping_add(3),
            lot.district,
        );
    } else {
        // Standard Athenaion townhouse / palazzo block
        mb.push_box_oriented(
            lot.x,
            y_ground + 0.55,
            y_eave,
            lot.z,
            w,
            d,
            cos_r,
            sin_r,
            wall_rgb,
            MAT_PLASTER,
            0.76,
            0.96,
            seed_f,
            false,
        );

        // Stone stringcourse belt on multi-story buildings & palazzos
        if floors >= 2 || lot.is_palazzo {
            let belt_y = y_ground + (h / floors as f32);
            mb.push_box_oriented(
                lot.x,
                belt_y - 0.14,
                belt_y + 0.14,
                lot.z,
                w + 0.18,
                d + 0.18,
                cos_r,
                sin_r,
                stone_rgb,
                MAT_LIMESTONE,
                0.82,
                0.96,
                seed_f + 0.05,
                false,
            );
        }

        // Stone corner quoins on palazzos
        if lot.is_palazzo {
            for &(qx, qz) in &[(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)] {
                let (wx, wz) = rot_xz(lot.x, lot.z, qx, qz, cos_r, sin_r);
                mb.push_box_oriented(
                    wx,
                    y_ground + 0.55,
                    y_eave,
                    wz,
                    0.55,
                    0.55,
                    cos_r,
                    sin_r,
                    stone_rgb,
                    MAT_LIMESTONE,
                    0.76,
                    0.95,
                    seed_f + 0.07,
                    false,
                );
            }
        }

        // Pitched terracotta roof (or occasional flat Cycladic terrace on hillside villas)
        emit_building_roof(
            mb,
            lot.x,
            y_eave,
            lot.z,
            w,
            d,
            cos_r,
            sin_r,
            roof_rgb,
            wall_rgb,
            lot.style_seed,
            lot.district,
        );
    }

    // 3. Recessed Shuttered Windows, Ground Doorway & Wood Balconies (front + back facades)
    let floor_h = h / floors as f32;
    let win_cols = ((w / 3.0).floor() as usize).clamp(1, 4);
    for side in [-1.0f32, 1.0] {
        let face_z = side * (hd + 0.04);
        let out_z = side * (hd + 0.10);
        for f in 0..floors {
            let fy = y_ground + 0.55 + f as f32 * floor_h;
            for c in 0..win_cols {
                let frac = (c as f32 + 0.5) / win_cols as f32;
                let lx = -hw + 0.8 + (w - 1.6) * frac;

                // Ground floor center bay on +Z facade gets a recessed wooden doorway + lintel
                if f == 0 && side > 0.0 && c == win_cols / 2 {
                    let (dx, dz) = rot_xz(lot.x, lot.z, lx, face_z, cos_r, sin_r);
                    mb.push_box_oriented(
                        dx,
                        y_ground + 0.55,
                        y_ground + (floor_h * 0.78).min(2.75),
                        dz,
                        1.25,
                        0.16,
                        cos_r,
                        sin_r,
                        wood_rgb,
                        MAT_WOOD,
                        0.60,
                        0.82,
                        seed_f + 0.3,
                        false,
                    );
                    // Stone lintel over door
                    let (lx_w, lz_w) = rot_xz(lot.x, lot.z, lx, out_z, cos_r, sin_r);
                    mb.push_box_oriented(
                        lx_w,
                        y_ground + (floor_h * 0.78).min(2.75),
                        y_ground + (floor_h * 0.78).min(2.75) + 0.24,
                        lz_w,
                        1.55,
                        0.22,
                        cos_r,
                        sin_r,
                        stone_rgb,
                        MAT_LIMESTONE,
                        0.80,
                        0.96,
                        seed_f + 0.31,
                        false,
                    );
                    continue;
                }

                // Shuttered window assembly (recessed parallax interior quad + flanking painted shutters + sill)
                let wy0 = fy + floor_h * 0.26;
                let wy1 = (fy + floor_h * 0.78).min(y_eave - 0.25);
                if wy1 <= wy0 + 0.35 {
                    continue;
                }
                let (wx, wz) = rot_xz(lot.x, lot.z, lx, face_z, cos_r, sin_r);
                // Recessed dark wooden window frame backing
                mb.push_box_oriented(
                    wx,
                    wy0 - 0.03,
                    wy1 + 0.03,
                    wz,
                    0.96,
                    0.08,
                    cos_r,
                    sin_r,
                    wood_rgb,
                    MAT_WOOD,
                    0.52,
                    0.72,
                    seed_f + 0.39,
                    false,
                );
                // Parallax 3D room interior window quad (`MAT_WINDOW_INTERIOR`)
                let win_z = side * (hd + 0.085);
                let win_hw = 0.44f32;
                let win_seed = hash_f32(lot.style_seed.wrapping_add(
                    (f as u32) * 31 + (c as u32) * 7 + if side > 0.0 { 1 } else { 2 },
                )) * 97.0
                    + (f as f32) * 3.1
                    + 0.25;
                let win_tint = [0.92, 0.90, 0.86];
                if side > 0.0 {
                    let p0 = pt_oriented(lot.x, wy0, lot.z, lx - win_hw, win_z, cos_r, sin_r);
                    let p1 = pt_oriented(lot.x, wy0, lot.z, lx + win_hw, win_z, cos_r, sin_r);
                    let p2 = pt_oriented(lot.x, wy1, lot.z, lx + win_hw, win_z, cos_r, sin_r);
                    let p3 = pt_oriented(lot.x, wy1, lot.z, lx - win_hw, win_z, cos_r, sin_r);
                    mb.push_quad_flat(
                        p0,
                        p1,
                        p2,
                        p3,
                        win_tint,
                        MAT_WINDOW_INTERIOR,
                        [0.85; 4],
                        win_seed,
                    );
                } else {
                    let p0 = pt_oriented(lot.x, wy0, lot.z, lx + win_hw, win_z, cos_r, sin_r);
                    let p1 = pt_oriented(lot.x, wy0, lot.z, lx - win_hw, win_z, cos_r, sin_r);
                    let p2 = pt_oriented(lot.x, wy1, lot.z, lx - win_hw, win_z, cos_r, sin_r);
                    let p3 = pt_oriented(lot.x, wy1, lot.z, lx + win_hw, win_z, cos_r, sin_r);
                    mb.push_quad_flat(
                        p0,
                        p1,
                        p2,
                        p3,
                        win_tint,
                        MAT_WINDOW_INTERIOR,
                        [0.85; 4],
                        win_seed,
                    );
                }
                let _ = glass_dark;
                // Flanking painted shutters
                for &sh_side in &[-0.64f32, 0.64] {
                    let (sx, sz) = rot_xz(lot.x, lot.z, lx + sh_side, out_z, cos_r, sin_r);
                    mb.push_box_oriented(
                        sx,
                        wy0,
                        wy1,
                        sz,
                        0.36,
                        0.08,
                        cos_r,
                        sin_r,
                        shutter_rgb,
                        MAT_WOOD,
                        0.74,
                        0.92,
                        seed_f + 0.42,
                        false,
                    );
                }
                // Pale limestone sill
                let (sill_x, sill_z) = rot_xz(lot.x, lot.z, lx, out_z, cos_r, sin_r);
                mb.push_box_oriented(
                    sill_x,
                    wy0 - 0.14,
                    wy0,
                    sill_z,
                    1.28,
                    0.22,
                    cos_r,
                    sin_r,
                    stone_rgb,
                    MAT_LIMESTONE,
                    0.78,
                    0.96,
                    seed_f + 0.45,
                    false,
                );
            }
        }
    }

    // 4. Cantilevered Wooden Balcony / Pergola on upper floor (~60% of Old Town/Harbor & all palazzos)
    let has_balcony = floors >= 2 && (lot.is_palazzo || (hash_u32(lot.style_seed + 91) % 10) < 6);
    if has_balcony {
        let bal_y = y_ground + 0.55 + floor_h;
        let bal_w = (w * 0.58).clamp(2.4, 6.2);
        let bal_d = 1.15f32;
        let (bx, bz) = rot_xz(lot.x, lot.z, 0.0, hd + bal_d * 0.5, cos_r, sin_r);
        // Timber floor deck
        mb.push_box_oriented(
            bx,
            bal_y - 0.16,
            bal_y,
            bz,
            bal_w,
            bal_d,
            cos_r,
            sin_r,
            wood_rgb,
            MAT_WOOD,
            0.70,
            0.92,
            seed_f + 0.6,
            true,
        );
        // Front handrail
        let (rx, rz) = rot_xz(lot.x, lot.z, 0.0, hd + bal_d - 0.08, cos_r, sin_r);
        mb.push_box_oriented(
            rx,
            bal_y + 0.88,
            bal_y + 1.0,
            rz,
            bal_w,
            0.12,
            cos_r,
            sin_r,
            wood_rgb,
            MAT_WOOD,
            0.84,
            0.98,
            seed_f + 0.62,
            true,
        );
        // Vertical balustrade posts
        for &px in &[-bal_w * 0.46, 0.0, bal_w * 0.46] {
            let (px_w, pz_w) = rot_xz(lot.x, lot.z, px, hd + bal_d - 0.08, cos_r, sin_r);
            mb.push_box_oriented(
                px_w,
                bal_y,
                bal_y + 0.90,
                pz_w,
                0.12,
                0.12,
                cos_r,
                sin_r,
                wood_rgb,
                MAT_WOOD,
                0.76,
                0.94,
                seed_f + 0.64,
                false,
            );
        }
        // Cascading bougainvillea vine clusters on Old Town / Harbor balconies
        if lot.district <= 1 && (hash_u32(lot.style_seed + 137) % 10) < 5 {
            let vine_side = if (lot.style_seed & 1) == 0 { -1.0 } else { 1.0 };
            let (vx, vz) = rot_xz(
                lot.x,
                lot.z,
                vine_side * bal_w * 0.34,
                hd + bal_d + 0.06,
                cos_r,
                sin_r,
            );
            let blossom_rgb = [0.82, 0.16, 0.42];
            let leaf_rgb = [0.22, 0.40, 0.19];
            mb.push_ellipsoid(
                vx,
                bal_y + 0.55,
                vz,
                0.48,
                0.42,
                0.36,
                2,
                5,
                leaf_rgb,
                MAT_FOLIAGE_OLIVE,
                seed_f + 0.71,
            );
            mb.push_ellipsoid(
                vx,
                bal_y + 0.25,
                vz,
                0.40,
                0.52,
                0.32,
                2,
                5,
                blossom_rgb,
                MAT_TERRACOTTA,
                seed_f + 0.73,
            );
            mb.push_ellipsoid(
                vx + 0.22 * vine_side,
                bal_y + 0.72,
                vz,
                0.32,
                0.28,
                0.28,
                2,
                5,
                blossom_rgb,
                MAT_TERRACOTTA,
                seed_f + 0.75,
            );
        }
    }

    // 5. Old Town / Harbor Street-Level Clutter (striped awnings, taverna tables, amphorae)
    //    Never protrude into terrain.road_sdf(x, z) < 3.5.
    if lot.district <= 1 {
        let clutter_h = hash_u32(lot.style_seed.wrapping_add(211));
        if clutter_h % 3 == 0 {
            // Striped cloth awning above ground floor
            let awn_y = y_ground + 2.85;
            let awn_w = (w * 0.56).clamp(2.4, 5.2);
            let awn_d = 1.45f32;
            let (awn_fx, awn_fz) = rot_xz(lot.x, lot.z, 0.0, hd + awn_d, cos_r, sin_r);
            if terrain.road_sdf(awn_fx, awn_fz) >= 3.5 {
                let stripes = 5usize;
                let stripe_w = awn_w / stripes as f32;
                let cloth_a = if clutter_h % 2 == 0 {
                    [0.78, 0.28, 0.18]
                } else {
                    [0.18, 0.38, 0.62]
                };
                let cloth_b = [0.92, 0.89, 0.82];
                for st in 0..stripes {
                    let sx = -awn_w * 0.5 + (st as f32 + 0.5) * stripe_w;
                    let (ax, az) = rot_xz(lot.x, lot.z, sx, hd + awn_d * 0.5, cos_r, sin_r);
                    if terrain.road_sdf(ax, az) < 3.5 {
                        continue;
                    }
                    let col = if st % 2 == 0 { cloth_a } else { cloth_b };
                    mb.push_box_oriented(
                        ax,
                        awn_y - 0.10,
                        awn_y + 0.04,
                        az,
                        stripe_w * 0.98,
                        awn_d,
                        cos_r,
                        sin_r,
                        col,
                        MAT_TERRACOTTA,
                        0.80,
                        0.96,
                        seed_f + st as f32 * 0.05,
                        true,
                    );
                }
            }
        }
        if clutter_h % 4 == 1 {
            // Terracotta amphora / flower planter beside ground doorway
            let side_x = if (clutter_h & 8) == 0 { -1.15 } else { 1.15 };
            let (px, pz) = rot_xz(lot.x, lot.z, side_x, hd + 0.42, cos_r, sin_r);
            if terrain.road_sdf(px, pz) >= 3.5 {
                let pot_rgb = [0.72, 0.36, 0.22];
                mb.push_cylinder(
                    px,
                    y_ground + 0.04,
                    y_ground + 0.68,
                    pz,
                    0.20,
                    0.26,
                    6,
                    pot_rgb,
                    MAT_TERRACOTTA,
                    0.72,
                    0.92,
                    seed_f,
                    true,
                    false,
                );
                mb.push_ellipsoid(
                    px,
                    y_ground + 0.82,
                    pz,
                    0.30,
                    0.24,
                    0.30,
                    2,
                    5,
                    [0.24, 0.42, 0.20],
                    MAT_FOLIAGE_OLIVE,
                    seed_f + 0.8,
                );
            }
        } else if clutter_h % 5 == 2 && w >= 7.0 {
            // Small wooden taverna table + 2 chairs on sidewalk apron
            let (tx, tz) = rot_xz(lot.x, lot.z, 1.35, hd + 0.95, cos_r, sin_r);
            if terrain.road_sdf(tx, tz) >= 3.5 {
                mb.push_cylinder(
                    tx,
                    y_ground + 0.04,
                    y_ground + 0.72,
                    tz,
                    0.07,
                    0.07,
                    5,
                    wood_rgb,
                    MAT_WOOD,
                    0.72,
                    0.88,
                    seed_f,
                    false,
                    false,
                );
                mb.push_cylinder(
                    tx,
                    y_ground + 0.72,
                    y_ground + 0.78,
                    tz,
                    0.42,
                    0.42,
                    6,
                    wood_rgb,
                    MAT_WOOD,
                    0.80,
                    0.94,
                    seed_f,
                    true,
                    false,
                );
                for &cx_off in &[-0.62f32, 0.62] {
                    let (chx, chz) = rot_xz(lot.x, lot.z, 1.35 + cx_off, hd + 0.95, cos_r, sin_r);
                    if terrain.road_sdf(chx, chz) >= 3.5 {
                        mb.push_box_oriented(
                            chx,
                            y_ground + 0.04,
                            y_ground + 0.46,
                            chz,
                            0.34,
                            0.34,
                            cos_r,
                            sin_r,
                            wood_rgb,
                            MAT_WOOD,
                            0.70,
                            0.88,
                            seed_f,
                            true,
                        );
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_building_roof(
    mb: &mut MeshBuilder,
    cx: f32,
    y_eave: f32,
    cz: f32,
    w: f32,
    d: f32,
    cos_r: f32,
    sin_r: f32,
    roof_rgb: [f32; 3],
    wall_rgb: [f32; 3],
    seed: u32,
    district: u8,
) {
    let seed_f = hash_f32(seed.wrapping_add(7));
    let h_choice = hash_u32(seed.wrapping_add(29)) % 10;

    // ~15% of hillside villas use a flat Cycladic parapet terrace roof
    if district == 2 && h_choice < 2 {
        mb.push_box_oriented(
            cx,
            y_eave,
            y_eave + 0.55,
            cz,
            w + 0.25,
            d + 0.25,
            cos_r,
            sin_r,
            wall_rgb,
            MAT_PLASTER,
            0.84,
            0.99,
            seed_f,
            false,
        );
        return;
    }

    let overhang = 0.48f32;
    let hw = w * 0.5 + overhang;
    let hd = d * 0.5 + overhang;
    let ridge_h = (w.min(d) * 0.28).clamp(1.2, 3.2);

    let c0 = pt_oriented(cx, y_eave, cz, -hw, -hd, cos_r, sin_r);
    let c1 = pt_oriented(cx, y_eave, cz, hw, -hd, cos_r, sin_r);
    let c2 = pt_oriented(cx, y_eave, cz, hw, hd, cos_r, sin_r);
    let c3 = pt_oriented(cx, y_eave, cz, -hw, hd, cos_r, sin_r);

    // Subtle eave fascia band
    mb.push_box_oriented(
        cx,
        y_eave - 0.16,
        y_eave + 0.04,
        cz,
        w + overhang * 1.9,
        d + overhang * 1.9,
        cos_r,
        sin_r,
        tint_rgb(roof_rgb, 0.78),
        MAT_TERRACOTTA,
        0.72,
        0.88,
        seed_f,
        true,
    );

    if h_choice < 5 {
        // Hipped Mediterranean terracotta roof
        let ridge_half = ((w - d).abs() * 0.42).max(0.15);
        if w >= d {
            let r0 = pt_oriented(cx, y_eave + ridge_h, cz, -ridge_half, 0.0, cos_r, sin_r);
            let r1 = pt_oriented(cx, y_eave + ridge_h, cz, ridge_half, 0.0, cos_r, sin_r);
            mb.push_quad_flat(
                c0,
                r0,
                r1,
                c1,
                roof_rgb,
                MAT_TERRACOTTA,
                [0.80, 0.98, 0.98, 0.80],
                seed_f,
            );
            mb.push_quad_flat(
                c2,
                r1,
                r0,
                c3,
                roof_rgb,
                MAT_TERRACOTTA,
                [0.80, 0.98, 0.98, 0.80],
                seed_f,
            );
            mb.push_tri_flat(
                c1,
                r1,
                c2,
                roof_rgb,
                MAT_TERRACOTTA,
                [0.80, 0.98, 0.80],
                seed_f,
            );
            mb.push_tri_flat(
                c3,
                r0,
                c0,
                roof_rgb,
                MAT_TERRACOTTA,
                [0.80, 0.98, 0.80],
                seed_f,
            );
        } else {
            let r0 = pt_oriented(cx, y_eave + ridge_h, cz, 0.0, -ridge_half, cos_r, sin_r);
            let r1 = pt_oriented(cx, y_eave + ridge_h, cz, 0.0, ridge_half, cos_r, sin_r);
            mb.push_quad_flat(
                c1,
                r0,
                r1,
                c2,
                roof_rgb,
                MAT_TERRACOTTA,
                [0.80, 0.98, 0.98, 0.80],
                seed_f,
            );
            mb.push_quad_flat(
                c3,
                r1,
                r0,
                c0,
                roof_rgb,
                MAT_TERRACOTTA,
                [0.80, 0.98, 0.98, 0.80],
                seed_f,
            );
            mb.push_tri_flat(
                c0,
                r0,
                c1,
                roof_rgb,
                MAT_TERRACOTTA,
                [0.80, 0.98, 0.80],
                seed_f,
            );
            mb.push_tri_flat(
                c2,
                r1,
                c3,
                roof_rgb,
                MAT_TERRACOTTA,
                [0.80, 0.98, 0.80],
                seed_f,
            );
        }
    } else {
        // Gabled terracotta roof with plastered gable ends & ridge cap
        let r0 = pt_oriented(cx, y_eave + ridge_h, cz, -hw, 0.0, cos_r, sin_r);
        let r1 = pt_oriented(cx, y_eave + ridge_h, cz, hw, 0.0, cos_r, sin_r);
        mb.push_quad_flat(
            c0,
            r0,
            r1,
            c1,
            roof_rgb,
            MAT_TERRACOTTA,
            [0.80, 0.98, 0.98, 0.80],
            seed_f,
        );
        mb.push_quad_flat(
            c2,
            r1,
            r0,
            c3,
            roof_rgb,
            MAT_TERRACOTTA,
            [0.80, 0.98, 0.98, 0.80],
            seed_f,
        );
        mb.push_tri_flat(
            c3,
            r0,
            c0,
            wall_rgb,
            MAT_PLASTER,
            [0.82, 0.96, 0.82],
            seed_f,
        );
        mb.push_tri_flat(
            c1,
            r1,
            c2,
            wall_rgb,
            MAT_PLASTER,
            [0.82, 0.96, 0.82],
            seed_f,
        );
        // Ridge tile cap
        mb.push_box_oriented(
            cx,
            y_eave + ridge_h - 0.08,
            y_eave + ridge_h + 0.16,
            cz,
            hw * 2.0,
            0.30,
            cos_r,
            sin_r,
            tint_rgb(roof_rgb, 1.08),
            MAT_TERRACOTTA,
            0.90,
            1.0,
            seed_f,
            false,
        );
    }

    // Occasional plastered chimney stack (~35% of buildings)
    if (hash_u32(seed.wrapping_add(113)) % 100) < 35 {
        let (chx, chz) = rot_xz(cx, cz, w * 0.22, -d * 0.18, cos_r, sin_r);
        mb.push_box_oriented(
            chx,
            y_eave + ridge_h * 0.4,
            y_eave + ridge_h + 0.95,
            chz,
            0.62,
            0.62,
            cos_r,
            sin_r,
            wall_rgb,
            MAT_PLASTER,
            0.80,
            0.98,
            seed_f + 0.12,
            false,
        );
    }
}

// ============================================================================
// 6. Streets, Coastal Highway, Stepped Cobble Alleys & Country Lanes
// ============================================================================

fn build_street_ribbon(grid: &mut ChunkGrid, terrain: &AegeanTerrain, street: &StreetPolyline) {
    if street.points.len() < 2 {
        return;
    }

    let (mat, rgb, lift, has_curbs, hw, resample_m) = match street.kind {
        StreetKind::CoastalHighway => (
            MAT_ASPHALT,
            [0.08, 0.085, 0.095],
            0.52f32,
            true,
            7.0f32,
            4.0f32,
        ),
        StreetKind::ContourStreet => (
            MAT_COBBLE,
            [0.58, 0.53, 0.45],
            0.28,
            true,
            street.half_width.max(1.2),
            10.0,
        ),
        StreetKind::SteppedAlley => (
            MAT_COBBLE,
            [0.62, 0.57, 0.49],
            0.28,
            false,
            street.half_width.max(1.2),
            10.0,
        ),
        StreetKind::CountryRoad => (
            MAT_ASPHALT,
            [0.09, 0.095, 0.105],
            0.52,
            false,
            4.5f32,
            4.0f32,
        ),
    };
    let curb_rgb = [0.79, 0.75, 0.67];
    let yellow_paint = [0.95, 0.76, 0.14];
    let white_paint = [0.93, 0.93, 0.91];

    // Resample polyline so paved roads hug terrain slopes cleanly
    let mut pts: Vec<[f32; 3]> = Vec::with_capacity(street.points.len() * 3);
    for w in street.points.windows(2) {
        let a = w[0];
        let b = w[1];
        let dx = b[0] - a[0];
        let dz = b[2] - a[2];
        let dist = (dx * dx + dz * dz).sqrt();
        if dist < 0.2 {
            continue;
        }
        let steps = (dist / resample_m).ceil().max(1.0) as usize;
        for s in 0..steps {
            let t = s as f32 / steps as f32;
            let x = a[0] + dx * t;
            let z = a[2] + dz * t;
            let y = terrain.height(x, z).max(0.35) + lift;
            pts.push([x, y, z]);
        }
    }
    if let Some(&last) = street.points.last() {
        let y = terrain.height(last[0], last[2]).max(0.35) + lift;
        pts.push([last[0], y, last[2]]);
    }
    if pts.len() < 2 {
        return;
    }

    let mut cum_s = 0.0f32;
    let mut next_lamp_s = 16.0f32;
    let mut lamp_idx = 0usize;

    for i in 0..(pts.len() - 1) {
        let p0 = pts[i];
        let p1 = pts[i + 1];
        let dx = p1[0] - p0[0];
        let dz = p1[2] - p0[2];
        let seg_len = (dx * dx + dz * dz).sqrt();
        if seg_len < 0.2 {
            continue;
        }
        cum_s += seg_len;
        // Right-hand perpendicular in XZ
        let rx = -dz / seg_len;
        let rz = dx / seg_len;

        let mid_x = 0.5 * (p0[0] + p1[0]);
        let mid_z = 0.5 * (p0[2] + p1[2]);
        let mb = grid.builder_at(mid_x, mid_z);

        let l0_x = p0[0] - rx * hw;
        let l0_z = p0[2] - rz * hw;
        let r0_x = p0[0] + rx * hw;
        let r0_z = p0[2] + rz * hw;
        let l1_x = p1[0] - rx * hw;
        let l1_z = p1[2] - rz * hw;
        let r1_x = p1[0] + rx * hw;
        let r1_z = p1[2] + rz * hw;

        // Sample terrain at left/right edges so road surface never clips into hillsides
        let y_l0 = terrain.height(l0_x, l0_z).max(p0[1] - 0.45) + lift;
        let y_r0 = terrain.height(r0_x, r0_z).max(p0[1] - 0.45) + lift;
        let y_l1 = terrain.height(l1_x, l1_z).max(p1[1] - 0.45) + lift;
        let y_r1 = terrain.height(r1_x, r1_z).max(p1[1] - 0.45) + lift;

        let v_l0 = [l0_x, y_l0, l0_z];
        let v_r0 = [r0_x, y_r0, r0_z];
        let v_r1 = [r1_x, y_r1, r1_z];
        let v_l1 = [l1_x, y_l1, l1_z];

        // Road surface quad (CCW upward: left_0 -> right_0 -> right_1 -> left_1)
        mb.push_quad_flat(
            v_l0,
            v_r0,
            v_r1,
            v_l1,
            rgb,
            mat,
            [0.88, 0.88, 0.88, 0.88],
            (i as f32) * 0.13,
        );

        // Helper to emit a crisp road-paint stripe between lateral offsets [off_a, off_b]
        let emit_stripe =
            |mb: &mut MeshBuilder, off_a: f32, off_b: f32, col: [f32; 3], paint_mat: u32| {
                let ua = ((off_a + hw) / (2.0 * hw)).clamp(0.0, 1.0);
                let ub = ((off_b + hw) / (2.0 * hw)).clamp(0.0, 1.0);
                let ya0 = y_l0 + (y_r0 - y_l0) * ua + 0.015;
                let yb0 = y_l0 + (y_r0 - y_l0) * ub + 0.015;
                let ya1 = y_l1 + (y_r1 - y_l1) * ua + 0.015;
                let yb1 = y_l1 + (y_r1 - y_l1) * ub + 0.015;
                let sa0 = [p0[0] + rx * off_a, ya0, p0[2] + rz * off_a];
                let sb0 = [p0[0] + rx * off_b, yb0, p0[2] + rz * off_b];
                let sb1 = [p1[0] + rx * off_b, yb1, p1[2] + rz * off_b];
                let sa1 = [p1[0] + rx * off_a, ya1, p1[2] + rz * off_a];
                mb.push_quad_flat(sa0, sb0, sb1, sa1, col, paint_mat, [0.98; 4], 0.5);
            };

        if street.kind == StreetKind::CoastalHighway {
            // Crisp double-yellow centerline: two 0.14 m stripes separated by 0.18 m
            emit_stripe(mb, -0.23, -0.09, yellow_paint, MAT_GOLD);
            emit_stripe(mb, 0.09, 0.23, yellow_paint, MAT_GOLD);
            // Crisp solid white edge lines (0.16 m wide at ±(hw - 0.35))
            let edge_c = hw - 0.35;
            emit_stripe(mb, -edge_c - 0.08, -edge_c + 0.08, white_paint, MAT_MARBLE);
            emit_stripe(mb, edge_c - 0.08, edge_c + 0.08, white_paint, MAT_MARBLE);
            // Dashed white lane dividers at ±(hw * 0.5) = ±3.5 m
            if i % 3 == 0 {
                let lane_c = hw * 0.5;
                emit_stripe(mb, -lane_c - 0.07, -lane_c + 0.07, white_paint, MAT_MARBLE);
                emit_stripe(mb, lane_c - 0.07, lane_c + 0.07, white_paint, MAT_MARBLE);
            }
        } else if street.kind == StreetKind::CountryRoad {
            // Dashed yellow centerline
            if i % 3 == 0 {
                emit_stripe(mb, -0.07, 0.07, yellow_paint, MAT_GOLD);
            }
            // Solid white edge lines
            let edge_c = hw - 0.30;
            emit_stripe(mb, -edge_c - 0.07, -edge_c + 0.07, white_paint, MAT_MARBLE);
            emit_stripe(mb, edge_c - 0.07, edge_c + 0.07, white_paint, MAT_MARBLE);
            // Clean sloped gravel shoulders (MAT_LIMESTONE skirt)
            let sh_w = 1.40f32;
            let sh_drop = 0.38f32;
            let gravel_rgb = [0.64, 0.60, 0.52];
            let sl0 = [l0_x - rx * sh_w, y_l0 - sh_drop, l0_z - rz * sh_w];
            let sl1 = [l1_x - rx * sh_w, y_l1 - sh_drop, l1_z - rz * sh_w];
            mb.push_quad_flat(
                sl0,
                v_l0,
                v_l1,
                sl1,
                gravel_rgb,
                MAT_LIMESTONE,
                [0.72, 0.88, 0.88, 0.72],
                0.42,
            );
            let sr0 = [r0_x + rx * sh_w, y_r0 - sh_drop, r0_z + rz * sh_w];
            let sr1 = [r1_x + rx * sh_w, y_r1 - sh_drop, r1_z + rz * sh_w];
            mb.push_quad_flat(
                v_r0,
                sr0,
                sr1,
                v_r1,
                gravel_rgb,
                MAT_LIMESTONE,
                [0.88, 0.72, 0.72, 0.88],
                0.42,
            );
        }

        // Raised limestone curbs, sidewalk aprons, and roadbed skirts on CoastalHighway and ContourStreet
        if has_curbs {
            let cw = if street.kind == StreetKind::CoastalHighway {
                0.35
            } else {
                0.24
            };
            let ch = if street.kind == StreetKind::CoastalHighway {
                0.18
            } else {
                0.14
            };
            let sw_apron = if street.kind == StreetKind::CoastalHighway {
                2.60
            } else {
                0.85
            };
            let skirt_drop = 0.48f32;
            let apron_rgb = [0.68, 0.64, 0.57];
            let skirt_rgb = [0.52, 0.48, 0.42];
            // Left curb + sidewalk apron + roadbed skirt
            let cl0 = [l0_x - rx * cw, y_l0 + ch, l0_z - rz * cw];
            let cl1 = [l1_x - rx * cw, y_l1 + ch, l1_z - rz * cw];
            let cl0_in = [l0_x, y_l0 + ch, l0_z];
            let cl1_in = [l1_x, y_l1 + ch, l1_z];
            mb.push_quad_flat(
                cl0,
                cl0_in,
                cl1_in,
                cl1,
                curb_rgb,
                MAT_LIMESTONE,
                [0.92; 4],
                0.4,
            );
            mb.push_quad_flat(
                v_l0,
                cl0_in,
                cl1_in,
                v_l1,
                curb_rgb,
                MAT_LIMESTONE,
                [0.76, 0.90, 0.90, 0.76],
                0.4,
            );
            let al0 = [
                l0_x - rx * (cw + sw_apron),
                y_l0 + ch - 0.02,
                l0_z - rz * (cw + sw_apron),
            ];
            let al1 = [
                l1_x - rx * (cw + sw_apron),
                y_l1 + ch - 0.02,
                l1_z - rz * (cw + sw_apron),
            ];
            mb.push_quad_flat(al0, cl0, cl1, al1, apron_rgb, MAT_COBBLE, [0.86; 4], 0.45);
            let sl0_bot = [al0[0], al0[1] - skirt_drop, al0[2]];
            let sl1_bot = [al1[0], al1[1] - skirt_drop, al1[2]];
            mb.push_quad_flat(
                sl0_bot,
                al0,
                al1,
                sl1_bot,
                skirt_rgb,
                MAT_LIMESTONE,
                [0.64, 0.82, 0.82, 0.64],
                0.48,
            );

            // Right curb + sidewalk apron + roadbed skirt
            let cr0 = [r0_x + rx * cw, y_r0 + ch, r0_z + rz * cw];
            let cr1 = [r1_x + rx * cw, y_r1 + ch, r1_z + rz * cw];
            let cr0_in = [r0_x, y_r0 + ch, r0_z];
            let cr1_in = [r1_x, y_r1 + ch, r1_z];
            mb.push_quad_flat(
                cr0_in,
                cr0,
                cr1,
                cr1_in,
                curb_rgb,
                MAT_LIMESTONE,
                [0.92; 4],
                0.4,
            );
            mb.push_quad_flat(
                v_r1,
                cr1_in,
                cr0_in,
                v_r0,
                curb_rgb,
                MAT_LIMESTONE,
                [0.76, 0.90, 0.90, 0.76],
                0.4,
            );
            let ar0 = [
                r0_x + rx * (cw + sw_apron),
                y_r0 + ch - 0.02,
                r0_z + rz * (cw + sw_apron),
            ];
            let ar1 = [
                r1_x + rx * (cw + sw_apron),
                y_r1 + ch - 0.02,
                r1_z + rz * (cw + sw_apron),
            ];
            mb.push_quad_flat(cr0, ar0, ar1, cr1, apron_rgb, MAT_COBBLE, [0.86; 4], 0.45);
            let sr0_bot = [ar0[0], ar0[1] - skirt_drop, ar0[2]];
            let sr1_bot = [ar1[0], ar1[1] - skirt_drop, ar1[2]];
            mb.push_quad_flat(
                ar0,
                sr0_bot,
                sr1_bot,
                ar1,
                skirt_rgb,
                MAT_LIMESTONE,
                [0.82, 0.64, 0.64, 0.82],
                0.48,
            );

            // Tall Mediterranean streetlights every 32 m along CoastalHighway
            if street.kind == StreetKind::CoastalHighway && cum_s >= next_lamp_s {
                next_lamp_s += 32.0;
                let side = if lamp_idx % 2 == 0 { 1.0f32 } else { -1.0f32 };
                lamp_idx += 1;
                let pole_off = hw + cw + 0.75;
                let px = mid_x + rx * side * pole_off;
                let pz = mid_z + rz * side * pole_off;
                let y_sw = if side > 0.0 {
                    0.5 * (y_r0 + y_r1) + ch - 0.02
                } else {
                    0.5 * (y_l0 + y_l1) + ch - 0.02
                };
                let iron_rgb = [0.18, 0.20, 0.22];
                let lantern_rgb = [0.98, 0.86, 0.48];
                // Limestone base plinth + tall tapered iron post
                mb.push_cylinder(
                    px,
                    y_sw,
                    y_sw + 0.45,
                    pz,
                    0.24,
                    0.18,
                    6,
                    curb_rgb,
                    MAT_LIMESTONE,
                    0.78,
                    0.94,
                    0.6,
                    true,
                    false,
                );
                mb.push_cylinder(
                    px,
                    y_sw + 0.45,
                    y_sw + 5.80,
                    pz,
                    0.10,
                    0.065,
                    6,
                    iron_rgb,
                    MAT_CAR_METAL,
                    0.76,
                    0.96,
                    0.6,
                    true,
                    false,
                );
                // Cantilever arm reaching over the curb toward the road
                let arm_len = 1.25f32;
                let arm_cx = px - rx * side * (arm_len * 0.5);
                let arm_cz = pz - rz * side * (arm_len * 0.5);
                let yaw = dz.atan2(dx);
                mb.push_box_oriented(
                    arm_cx,
                    y_sw + 5.65,
                    y_sw + 5.75,
                    arm_cz,
                    0.07,
                    arm_len,
                    yaw.cos(),
                    yaw.sin(),
                    iron_rgb,
                    MAT_CAR_METAL,
                    0.78,
                    0.96,
                    0.65,
                    false,
                );
                // Warm Mediterranean luminaire head
                let head_x = px - rx * side * arm_len;
                let head_z = pz - rz * side * arm_len;
                mb.push_ellipsoid(
                    head_x,
                    y_sw + 5.56,
                    head_z,
                    0.22,
                    0.15,
                    0.22,
                    2,
                    6,
                    lantern_rgb,
                    MAT_GOLD,
                    0.9,
                );
            }
        }

        // Overhead laundry & festoon lines across narrow Old Town alleys
        if matches!(
            street.kind,
            StreetKind::ContourStreet | StreetKind::SteppedAlley
        ) && hw <= 2.4
            && i % 5 == 2
        {
            let span = hw * 2.0 + 1.4;
            let mid_y = 0.5 * (y_l0 + y_r0) + 5.1 + hash_2d(mid_x as i32, mid_z as i32) * 0.9;
            let yaw = dz.atan2(dx);
            let (yc, ys) = (yaw.cos(), yaw.sin());
            mb.push_box_oriented(
                mid_x,
                mid_y - 0.02,
                mid_y + 0.02,
                mid_z,
                0.04,
                span,
                yc,
                ys,
                [0.28, 0.22, 0.16],
                MAT_WOOD,
                0.78,
                0.90,
                0.3,
                false,
            );
            let cloth_colors = [
                [0.92, 0.90, 0.84],
                [0.78, 0.30, 0.22],
                [0.22, 0.44, 0.68],
                [0.88, 0.72, 0.28],
            ];
            for k in 0..4 {
                let frac = (k as f32 - 1.5) * (span * 0.20);
                let cx = mid_x + rx * frac;
                let cz = mid_z + rz * frac;
                let sag = 0.18 * (1.0 - (frac / (span * 0.5)).powi(2));
                let cy = mid_y - sag;
                let col = cloth_colors[(i + k) % cloth_colors.len()];
                mb.push_box_oriented(
                    cx,
                    cy - 0.58,
                    cy,
                    cz,
                    0.04,
                    0.46,
                    yc,
                    ys,
                    col,
                    MAT_TERRACOTTA,
                    0.82,
                    0.96,
                    0.35 + k as f32 * 0.1,
                    false,
                );
            }
        }

        // Roadside grass tufts & coastal limestone boulders along highway and country roads
        if matches!(
            street.kind,
            StreetKind::CoastalHighway | StreetKind::CountryRoad
        ) && i % 3 == 1
        {
            let h_seg = hash_2d(mid_x as i32, mid_z as i32);
            let side = if h_seg > 0.5 { 1.0 } else { -1.0 };
            let verge_off = hw + 3.4 + h_seg * 1.8;
            let gx = mid_x + rx * side * verge_off;
            let gz = mid_z + rz * side * verge_off;
            let gy = terrain.height(gx, gz);
            if gy > 1.2 {
                if h_seg > 0.72 {
                    // Coastal limestone boulder
                    mb.push_ellipsoid(
                        gx,
                        gy + 0.18,
                        gz,
                        0.65 + h_seg * 0.45,
                        0.42 + h_seg * 0.25,
                        0.58 + h_seg * 0.35,
                        2,
                        5,
                        [0.74, 0.71, 0.64],
                        MAT_LIMESTONE,
                        h_seg,
                    );
                } else {
                    // Roadside Mediterranean grass tuft
                    let grass_rgb = [0.36, 0.46, 0.24];
                    mb.push_cone(
                        gx,
                        gy - 0.05,
                        0.52,
                        gz,
                        0.28,
                        5,
                        grass_rgb,
                        MAT_FOLIAGE_OLIVE,
                        0.72,
                        0.94,
                        h_seg,
                    );
                    mb.push_cone(
                        gx + 0.22,
                        gy - 0.05,
                        0.42,
                        gz - 0.14,
                        0.22,
                        5,
                        tint_rgb(grass_rgb, 1.1),
                        MAT_FOLIAGE_OLIVE,
                        0.74,
                        0.95,
                        h_seg + 0.1,
                    );
                }
            }
        }

        // Crisp stone step risers on steep alleys
        if street.kind == StreetKind::SteppedAlley && (p1[1] - p0[1]).abs() > 0.65 {
            let step_count = (((p1[1] - p0[1]).abs() / 0.24).round() as usize).clamp(2, 6);
            let yaw = dz.atan2(dx);
            let (sc, ss) = (yaw.cos(), yaw.sin());
            for st in 0..step_count {
                let ft = (st as f32 + 0.5) / step_count as f32;
                let sx = p0[0] + dx * ft;
                let sz = p0[2] + dz * ft;
                let sy = p0[1] + (p1[1] - p0[1]) * ft;
                mb.push_box_oriented(
                    sx,
                    sy - 0.22,
                    sy + 0.06,
                    sz,
                    seg_len / step_count as f32,
                    hw * 1.9,
                    sc,
                    ss,
                    curb_rgb,
                    MAT_COBBLE,
                    0.76,
                    0.94,
                    0.7,
                    false,
                );
            }
        }
    }
}

// ============================================================================
// 7. Fountain Plazas (Stonework + Animated Water Basins & Parabolic Jets)
// ============================================================================

fn build_fountain_plaza(
    grid: &mut ChunkGrid,
    water: &mut MeshBuilder,
    terrain: &AegeanTerrain,
    plaza: &FountainPlaza,
) {
    let mb = grid.builder_at(plaza.x, plaza.z);
    let r_piazza = plaza.radius.max(7.5);
    let y0 = plaza.y.max(terrain.height(plaza.x, plaza.z));
    let seed_f = hash_f32(plaza.seed);

    let cobble = [0.68, 0.63, 0.55];
    let marble = [0.92, 0.90, 0.85];
    let marble_warm = [0.86, 0.82, 0.74];
    let gold = [0.95, 0.77, 0.28];
    let water_rgb = [0.22, 0.70, 0.82];

    // 1. Circular paved cobblestone piazza + deep retaining skirt + marble border kerb
    mb.push_cylinder(
        plaza.x,
        y0 - 2.4,
        y0 + 0.14,
        plaza.z,
        r_piazza + 0.5,
        r_piazza,
        16,
        cobble,
        MAT_COBBLE,
        0.72,
        0.95,
        seed_f,
        true,
        false,
    );
    mb.push_ring_wall(
        plaza.x,
        y0 + 0.10,
        y0 + 0.24,
        plaza.z,
        r_piazza - 0.65,
        r_piazza + 0.05,
        16,
        marble_warm,
        MAT_MARBLE,
        0.82,
        0.97,
        seed_f + 0.1,
    );

    // 2. Stepped octagonal marble fountain basin
    let r_basin = (r_piazza * 0.30).clamp(2.3, 4.4);
    mb.push_cylinder(
        plaza.x,
        y0 + 0.14,
        y0 + 0.38,
        plaza.z,
        r_basin + 0.85,
        r_basin + 0.85,
        8,
        marble_warm,
        MAT_MARBLE,
        0.78,
        0.95,
        seed_f + 0.2,
        true,
        false,
    );
    mb.push_ring_wall(
        plaza.x,
        y0 + 0.38,
        y0 + 1.18,
        plaza.z,
        r_basin - 0.36,
        r_basin,
        8,
        marble,
        MAT_MARBLE,
        0.78,
        0.98,
        seed_f + 0.3,
    );

    // 3. Central sculpted pedestal + 2–3 tiered marble water bowls + gilded finial
    let tiers = plaza.tiers.clamp(2, 3);
    let mut tier_y = y0 + 0.45;
    let mut bowl_r = r_basin * 0.48;
    let mut bowl_rims: Vec<(f32, f32)> = Vec::new();
    for t in 0..tiers {
        let shaft_h = if t == 0 { 1.45 } else { 1.05 };
        mb.push_cylinder(
            plaza.x,
            tier_y,
            tier_y + shaft_h,
            plaza.z,
            bowl_r * 0.36,
            bowl_r * 0.26,
            8,
            marble,
            MAT_MARBLE,
            0.76,
            0.95,
            seed_f + 0.4 + t as f32 * 0.1,
            true,
            false,
        );
        tier_y += shaft_h;
        // Flared bowl
        mb.push_cylinder(
            plaza.x,
            tier_y,
            tier_y + 0.36,
            plaza.z,
            bowl_r * 0.35,
            bowl_r,
            10,
            marble,
            MAT_MARBLE,
            0.78,
            0.98,
            seed_f + 0.5 + t as f32 * 0.1,
            true,
            false,
        );
        bowl_rims.push((tier_y + 0.34, bowl_r * 0.88));
        tier_y += 0.34;
        bowl_r *= 0.58;
    }
    // Gilded bronze spout finial at top
    let spout_y = tier_y + 0.65;
    mb.push_cone(
        plaza.x,
        tier_y,
        0.72,
        plaza.z,
        0.24,
        6,
        gold,
        MAT_GOLD,
        0.88,
        1.0,
        seed_f + 0.9,
    );

    // 4. Surrounding stone benches (4) + corner lantern columns (4)
    let bench_r = r_piazza * 0.72;
    for i in 0..4 {
        let a = (i as f32) * (PI * 0.5) + PI * 0.25;
        let bx = plaza.x + a.cos() * bench_r;
        let bz = plaza.z + a.sin() * bench_r;
        let tangent = a + PI * 0.5;
        let (tc, ts) = (tangent.cos(), tangent.sin());
        // Bench seat + two carved stone legs
        mb.push_box_oriented(
            bx,
            y0 + 0.52,
            y0 + 0.66,
            bz,
            2.3,
            0.62,
            tc,
            ts,
            marble,
            MAT_MARBLE,
            0.80,
            0.96,
            seed_f,
            true,
        );
        for &lx in &[-0.85f32, 0.85] {
            let (px, pz) = rot_xz(bx, bz, lx, 0.0, tc, ts);
            mb.push_box_oriented(
                px,
                y0 + 0.14,
                y0 + 0.52,
                pz,
                0.28,
                0.52,
                tc,
                ts,
                marble_warm,
                MAT_MARBLE,
                0.72,
                0.88,
                seed_f,
                false,
            );
        }
    }
    let lamp_r = r_piazza * 0.84;
    for i in 0..4 {
        let a = (i as f32) * (PI * 0.5);
        let lx = plaza.x + a.cos() * lamp_r;
        let lz = plaza.z + a.sin() * lamp_r;
        mb.push_cylinder(
            lx,
            y0 + 0.14,
            y0 + 3.2,
            lz,
            0.20,
            0.14,
            6,
            marble_warm,
            MAT_MARBLE,
            0.78,
            0.96,
            seed_f,
            true,
            false,
        );
        mb.push_ellipsoid(
            lx,
            y0 + 3.45,
            lz,
            0.26,
            0.34,
            0.26,
            4,
            6,
            gold,
            MAT_GOLD,
            seed_f + 0.8,
        );
    }

    // 4b. Street-level plaza clutter: stone bollards, terracotta amphora planters, taverna tables & umbrellas
    let bollard_r = r_piazza * 0.93;
    for i in 0..12 {
        let a = (i as f32 / 12.0) * TAU + 0.12;
        let bx = plaza.x + a.cos() * bollard_r;
        let bz = plaza.z + a.sin() * bollard_r;
        mb.push_cylinder(
            bx,
            y0 + 0.14,
            y0 + 0.82,
            bz,
            0.15,
            0.12,
            6,
            marble_warm,
            MAT_LIMESTONE,
            0.76,
            0.94,
            seed_f + 0.1,
            true,
            false,
        );
    }
    let pot_rgb = [0.73, 0.37, 0.22];
    let wood_rgb = [0.38, 0.26, 0.16];
    for i in 0..4 {
        let a = (i as f32) * (PI * 0.5) + 0.18;
        let px = plaza.x + a.cos() * (r_piazza * 0.62);
        let pz = plaza.z + a.sin() * (r_piazza * 0.62);
        mb.push_cylinder(
            px,
            y0 + 0.14,
            y0 + 0.76,
            pz,
            0.22,
            0.28,
            6,
            pot_rgb,
            MAT_TERRACOTTA,
            0.74,
            0.94,
            seed_f + i as f32 * 0.1,
            true,
            false,
        );
        mb.push_ellipsoid(
            px,
            y0 + 0.92,
            pz,
            0.34,
            0.26,
            0.34,
            2,
            5,
            [0.24, 0.42, 0.20],
            MAT_FOLIAGE_OLIVE,
            seed_f + 0.4,
        );
    }
    for i in 0..2 {
        let a = (i as f32) * PI + 0.65;
        let tx = plaza.x + a.cos() * (r_piazza * 0.76);
        let tz = plaza.z + a.sin() * (r_piazza * 0.76);
        mb.push_cylinder(
            tx,
            y0 + 0.14,
            y0 + 0.84,
            tz,
            0.08,
            0.08,
            5,
            wood_rgb,
            MAT_WOOD,
            0.74,
            0.90,
            seed_f,
            false,
            false,
        );
        mb.push_cylinder(
            tx,
            y0 + 0.84,
            y0 + 0.90,
            tz,
            0.54,
            0.54,
            8,
            wood_rgb,
            MAT_WOOD,
            0.80,
            0.95,
            seed_f,
            true,
            false,
        );
        // Sun umbrella pole + terracotta/cream canopy
        mb.push_cylinder(
            tx,
            y0 + 0.90,
            y0 + 2.55,
            tz,
            0.04,
            0.04,
            5,
            wood_rgb,
            MAT_WOOD,
            0.76,
            0.90,
            seed_f,
            false,
            false,
        );
        mb.push_cone(
            tx,
            y0 + 2.28,
            0.52,
            tz,
            1.32,
            8,
            if i % 2 == 0 {
                [0.80, 0.32, 0.20]
            } else {
                [0.92, 0.88, 0.78]
            },
            MAT_TERRACOTTA,
            0.82,
            0.98,
            seed_f + 0.6,
        );
    }

    // 5. Animated Water Disks + 8 Parabolic Water Jet Arcs -> `fountain_water_chunk`
    let basin_water_y = y0 + 1.02;
    // Main basin water surface disk
    emit_water_disk(
        water,
        plaza.x,
        basin_water_y,
        plaza.z,
        r_basin - 0.34,
        12,
        water_rgb,
        seed_f,
    );
    // Upper bowl water disks
    for &(by, br) in &bowl_rims {
        emit_water_disk(water, plaza.x, by, plaza.z, br, 10, water_rgb, seed_f + 0.2);
    }

    // 8 Parabolic water jet arcs spraying from the top spout & upper bowl down into the basin
    let jet_r_land = (r_basin - 0.65).max(1.2);
    for j in 0..8 {
        let ang = (j as f32 / 8.0) * TAU + seed_f;
        let (ca, sa) = (ang.cos(), ang.sin());
        let p_start = [plaza.x + ca * 0.14, spout_y, plaza.z + sa * 0.14];
        let p_end = [
            plaza.x + ca * jet_r_land,
            basin_water_y,
            plaza.z + sa * jet_r_land,
        ];
        let apex_boost = 0.85 + 0.20 * ((j % 2) as f32);
        emit_parabolic_water_jet(water, p_start, p_end, apex_boost, 0.085, 8, water_rgb);
    }
}

fn emit_water_disk(
    water: &mut MeshBuilder,
    cx: f32,
    y: f32,
    cz: f32,
    radius: f32,
    segs: u32,
    rgb: [f32; 3],
    seed: f32,
) {
    let center = water.push_vertex(WorldVertex::new(
        [cx, y, cz],
        [0.0, 1.0, 0.0],
        rgb,
        MAT_WATER_FOUNTAIN,
        1.0,
        seed,
    ));
    let start = water.vertices.len() as u32;
    for i in 0..segs {
        let a = (i as f32 / segs as f32) * TAU;
        water.push_vertex(WorldVertex::new(
            [cx + a.cos() * radius, y, cz + a.sin() * radius],
            [0.0, 1.0, 0.0],
            rgb,
            MAT_WATER_FOUNTAIN,
            0.94,
            seed,
        ));
    }
    for i in 0..segs {
        let next = (i + 1) % segs;
        water.push_tri_idx(center, start + next, start + i);
    }
}

fn emit_parabolic_water_jet(
    water: &mut MeshBuilder,
    start: [f32; 3],
    end: [f32; 3],
    apex_boost: f32,
    base_radius: f32,
    steps: usize,
    rgb: [f32; 3],
) {
    let sides = 4usize;
    let dx = end[0] - start[0];
    let dz = end[2] - start[2];
    let horiz = (dx * dx + dz * dz).sqrt().max(1e-4);
    let rx = -dz / horiz;
    let rz = dx / horiz;

    let mut ring_starts = Vec::with_capacity(steps + 1);
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let x = start[0] + dx * t;
        let z = start[2] + dz * t;
        let y = start[1] + (end[1] - start[1]) * t + 4.0 * apex_boost * t * (1.0 - t);
        let rad = base_radius * (0.65 + 0.55 * t);

        // Tangent along parabola
        let dy_dt = (end[1] - start[1]) + 4.0 * apex_boost * (1.0 - 2.0 * t);
        let tang = normalize3([dx, dy_dt, dz]);
        let right = [rx, 0.0, rz];
        let up = normalize3(cross3(right, tang));

        let ring_idx = water.vertices.len() as u32;
        ring_starts.push(ring_idx);
        for k in 0..sides {
            let a = (k as f32 / sides as f32) * TAU;
            let (ca, sa) = (a.cos(), a.sin());
            let off = add3(scale3(right, ca * rad), scale3(up, sa * rad));
            let n = normalize3(off);
            let pos = add3([x, y, z], off);
            // Encode arc phase `t` in `seed` so shader animates flowing droplets
            water.push_vertex(WorldVertex::new(pos, n, rgb, MAT_WATER_FOUNTAIN, 0.96, t));
        }
    }

    for s in 0..steps {
        let r0 = ring_starts[s];
        let r1 = ring_starts[s + 1];
        for k in 0..sides {
            let nk = (k + 1) % sides;
            water.push_quad_idx(r0 + k as u32, r1 + k as u32, r1 + nk as u32, r0 + nk as u32);
        }
    }
}

// ============================================================================
// 8. Greek Countryside & Urban Flora (Cypress, Olive, Umbrella Stone Pine)
// ============================================================================

fn build_tree(grid: &mut ChunkGrid, tree: &TreeInstance) {
    let mb = grid.builder_at(tree.x, tree.z);
    let s = tree.scale.clamp(0.55, 2.2);
    let seed = tree.seed;
    let bark = tint_rgb([0.36, 0.27, 0.19], 0.90 + 0.20 * seed);

    match tree.kind {
        TreeKind::Cypress => {
            // Tall slender multi-tuft Mediterranean cypress spire
            let h_total = 10.8 * s;
            let foliage = tint_rgb([0.11, 0.25, 0.13], 0.88 + 0.24 * seed);
            // Tapered trunk
            mb.push_cylinder(
                tree.x,
                tree.y - 0.5,
                tree.y + h_total * 0.34,
                tree.z,
                0.28 * s,
                0.15 * s,
                5,
                bark,
                MAT_WOOD,
                0.62,
                0.84,
                seed,
                false,
                false,
            );
            // 6 organic overlapping foliage tufts + spire tip
            let tufts = 6usize;
            for t in 0..tufts {
                let frac = t as f32 / (tufts - 1) as f32;
                let a = (t as f32) * 2.1 + tree.rot_y;
                let r_off = (1.0 - frac * 0.75) * 0.36 * s;
                let ty = tree.y + h_total * (0.24 + frac * 0.58);
                let rad_xz = (1.28 - frac * 0.76) * s;
                let rad_y = (1.55 - frac * 0.45) * s;
                mb.push_ellipsoid(
                    tree.x + a.cos() * r_off,
                    ty,
                    tree.z + a.sin() * r_off,
                    rad_xz,
                    rad_y,
                    rad_xz,
                    3,
                    6,
                    tint_rgb(foliage, 0.95 + frac * 0.20),
                    MAT_FOLIAGE_CYPRESS,
                    seed + t as f32 * 0.11,
                );
            }
            mb.push_cone(
                tree.x,
                tree.y + h_total * 0.76,
                h_total * 0.28,
                tree.z,
                0.52 * s,
                6,
                tint_rgb(foliage, 1.14),
                MAT_FOLIAGE_CYPRESS,
                0.80,
                1.0,
                seed + 0.7,
            );
        }
        TreeKind::Olive => {
            // Gnarled branching trunk + 8 organic overlapping silvery-green canopy clusters
            let h_trunk = 2.4 * s;
            let olive_rgb = tint_rgb([0.38, 0.47, 0.31], 0.88 + 0.24 * seed);
            let olive_hi = tint_rgb([0.46, 0.54, 0.38], 0.90 + 0.20 * seed);
            mb.push_cylinder(
                tree.x,
                tree.y - 0.5,
                tree.y + h_trunk,
                tree.z,
                0.50 * s,
                0.30 * s,
                6,
                bark,
                MAT_WOOD,
                0.60,
                0.84,
                seed,
                false,
                false,
            );
            let (rc, rs) = (tree.rot_y.cos(), tree.rot_y.sin());
            // 3 gnarled primary boughs
            for b in 0..3 {
                let a = (b as f32 / 3.0) * TAU + tree.rot_y;
                let bx = tree.x + (a.cos() * rc - a.sin() * rs) * 0.85 * s;
                let bz = tree.z + (a.cos() * rs + a.sin() * rc) * 0.85 * s;
                mb.push_cylinder(
                    bx,
                    tree.y + h_trunk * 0.65,
                    tree.y + h_trunk + 1.05 * s,
                    bz,
                    0.20 * s,
                    0.12 * s,
                    5,
                    bark,
                    MAT_WOOD,
                    0.64,
                    0.86,
                    seed + b as f32 * 0.1,
                    false,
                    false,
                );
            }
            // Central crown puff + 7 surrounding organic bough clusters
            mb.push_ellipsoid(
                tree.x,
                tree.y + h_trunk + 1.75 * s,
                tree.z,
                1.95 * s,
                1.35 * s,
                1.95 * s,
                3,
                6,
                olive_hi,
                MAT_FOLIAGE_OLIVE,
                seed,
            );
            let puffs = 7usize;
            for p in 0..puffs {
                let a = (p as f32 / puffs as f32) * TAU + tree.rot_y + (p % 2) as f32 * 0.25;
                let off_r = (1.30 + 0.38 * ((p % 3) as f32)) * s;
                let px = tree.x + (a.cos() * rc - a.sin() * rs) * off_r;
                let pz = tree.z + (a.cos() * rs + a.sin() * rc) * off_r;
                let py = tree.y + h_trunk + (0.75 + 0.42 * ((p % 3) as f32)) * s;
                let rxz = (1.25 + 0.22 * ((p % 2) as f32)) * s;
                let ry = (0.95 + 0.18 * ((p % 2) as f32)) * s;
                mb.push_ellipsoid(
                    px,
                    py,
                    pz,
                    rxz,
                    ry,
                    rxz,
                    3,
                    6,
                    if p % 2 == 0 { olive_rgb } else { olive_hi },
                    MAT_FOLIAGE_OLIVE,
                    seed + p as f32 * 0.14,
                );
            }
        }
        TreeKind::Pine => {
            // Tall Mediterranean umbrella stone-pine (Pinus pinea) with upper boughs & layered crown
            let h_trunk = 6.2 * s;
            let pine_rgb = tint_rgb([0.16, 0.31, 0.16], 0.88 + 0.24 * seed);
            let red_bark = tint_rgb([0.44, 0.28, 0.18], 0.90 + 0.20 * seed);
            mb.push_cylinder(
                tree.x,
                tree.y - 0.5,
                tree.y + h_trunk,
                tree.z,
                0.44 * s,
                0.24 * s,
                6,
                red_bark,
                MAT_WOOD,
                0.62,
                0.88,
                seed,
                false,
                false,
            );
            for b in 0..4 {
                let a = (b as f32 / 4.0) * TAU + tree.rot_y;
                let bx = tree.x + a.cos() * 1.15 * s;
                let bz = tree.z + a.sin() * 1.15 * s;
                mb.push_cylinder(
                    bx,
                    tree.y + h_trunk * 0.78,
                    tree.y + h_trunk + 0.4 * s,
                    bz,
                    0.16 * s,
                    0.10 * s,
                    5,
                    red_bark,
                    MAT_WOOD,
                    0.66,
                    0.88,
                    seed + b as f32 * 0.1,
                    false,
                    false,
                );
            }
            // Layered stone-pine umbrella puffs (central dome + 4 flanking umbrella lobes)
            mb.push_ellipsoid(
                tree.x,
                tree.y + h_trunk + 1.25 * s,
                tree.z,
                3.1 * s,
                1.05 * s,
                3.1 * s,
                3,
                7,
                tint_rgb(pine_rgb, 1.12),
                MAT_FOLIAGE_CYPRESS,
                seed + 0.15,
            );
            for l in 0..4 {
                let a = (l as f32 / 4.0) * TAU + tree.rot_y + 0.4;
                let lx = tree.x + a.cos() * 1.85 * s;
                let lz = tree.z + a.sin() * 1.85 * s;
                mb.push_ellipsoid(
                    lx,
                    tree.y + h_trunk + (0.55 + (l % 2) as f32 * 0.25) * s,
                    lz,
                    2.45 * s,
                    0.92 * s,
                    2.45 * s,
                    3,
                    7,
                    if l % 2 == 0 {
                        pine_rgb
                    } else {
                        tint_rgb(pine_rgb, 1.06)
                    },
                    MAT_FOLIAGE_CYPRESS,
                    seed + l as f32 * 0.18,
                );
            }
        }
    }
}

// ============================================================================
// 9. Harbor Stone Quays, Piers & Mediterranean Boats / Triremes
// ============================================================================

fn build_harbor_quays_and_piers(
    grid: &mut ChunkGrid,
    terrain: &AegeanTerrain,
    boats: &[BoatPlacement],
) {
    let stone = [0.75, 0.71, 0.63];
    let stone_dark = [0.62, 0.58, 0.50];
    let timber = [0.40, 0.29, 0.19];

    // Adaptively locate shoreline anchor points along the harbor promenade
    let mut pier_anchors: Vec<(f32, f32, f32, f32)> = Vec::new();
    for xi in -10..=10 {
        let x = xi as f32 * 45.0;
        // Walk from inland (-Z) toward sea (+Z) to find where elevation crosses 0.6 m
        let mut prev_h = terrain.height(x, -120.0);
        for zi in -12..60 {
            let z = zi as f32 * 10.0;
            let h = terrain.height(x, z);
            if prev_h >= 0.8 && h < 0.8 && terrain.biome(x, z - 10.0) == Biome::HarborPromenade {
                // Verify open water 25 m further south
                if terrain.height(x, z + 26.0) < -1.0 {
                    pier_anchors.push((x, z, 0.0, 1.0));
                    break;
                }
            }
            prev_h = h;
        }
    }

    // Fallback: if harbor shoreline wasn't aligned strictly along +Z, anchor 3 piers near boat cluster
    if pier_anchors.is_empty() && !boats.is_empty() {
        for (i, b) in boats.iter().take(3).enumerate() {
            let x = b.x - 16.0;
            let z = b.z - 22.0;
            pier_anchors.push((x + i as f32 * 6.0, z, 0.0, 1.0));
        }
    }

    // Emit stone seawall apron along discovered harbor frontage + 4 projecting piers
    let step_idx = (pier_anchors.len() / 4).max(1);
    for (idx, &(ax, az, dx, dz)) in pier_anchors.iter().enumerate() {
        let mb = grid.builder_at(ax, az);
        // Quay seawall segment along waterfront
        mb.push_box_oriented(
            ax,
            -3.5,
            1.45,
            az - 3.0,
            46.0,
            8.5,
            1.0,
            0.0,
            stone,
            MAT_LIMESTONE,
            0.66,
            0.94,
            10.0 + idx as f32 * 0.1,
            false,
        );

        // Projecting stone + timber mooring pier every ~135 m (up to 4 piers)
        if idx % step_idx == 0 && idx / step_idx < 4 {
            let pier_len = 32.0f32;
            let pier_w = 5.2f32;
            let yaw = dz.atan2(dx);
            let (pc, ps) = (yaw.cos(), yaw.sin());
            let mid_x = ax + dx * (pier_len * 0.5);
            let mid_z = az + dz * (pier_len * 0.5);
            // Stone base pier
            mb.push_box_oriented(
                mid_x,
                -4.5,
                1.30,
                mid_z,
                pier_len,
                pier_w,
                pc,
                ps,
                stone_dark,
                MAT_LIMESTONE,
                0.62,
                0.92,
                10.5 + idx as f32 * 0.1,
                false,
            );
            // Timber planked walkway deck
            mb.push_box_oriented(
                mid_x,
                1.30,
                1.44,
                mid_z,
                pier_len - 0.6,
                pier_w - 0.6,
                pc,
                ps,
                timber,
                MAT_WOOD,
                0.84,
                0.96,
                10.6,
                false,
            );
            // Stone mooring bollards along both edges
            for b in 0..4 {
                let along = 6.0 + b as f32 * 7.5;
                for &side in &[-2.1f32, 2.1] {
                    let (bx, bz) = rot_xz(ax, az, along, side, pc, ps);
                    mb.push_cylinder(
                        bx,
                        1.35,
                        2.05,
                        bz,
                        0.24,
                        0.20,
                        6,
                        stone,
                        MAT_LIMESTONE,
                        0.80,
                        0.98,
                        10.7,
                        true,
                        false,
                    );
                }
            }
        }
    }
}

#[allow(dead_code)]
fn build_boat(grid: &mut ChunkGrid, boat: &BoatPlacement) {
    let mb = grid.builder_at(boat.x, boat.z);
    let s = boat.scale.clamp(0.65, 2.2);
    let (cos_r, sin_r) = (boat.rot_y.cos(), boat.rot_y.sin());
    let is_trireme = s >= 1.35;

    let hull_wood = if is_trireme {
        [0.42, 0.26, 0.15]
    } else {
        [0.91, 0.90, 0.87] // Classic whitewashed Greek kaiki fishing boat
    };
    let trim_rgb = if is_trireme {
        [0.92, 0.74, 0.26] // Gilded bronze trim
    } else if (boat.seed * 10.0) as u32 % 2 == 0 {
        [0.14, 0.42, 0.72] // Aegean blue stripe
    } else {
        [0.74, 0.24, 0.18] // Terracotta red stripe
    };
    let deck_wood = [0.46, 0.33, 0.21];
    let sail_cream = [0.94, 0.91, 0.83];

    let len = (if is_trireme { 14.0 } else { 7.8 }) * s;
    let beam = (if is_trireme { 3.4 } else { 2.4 }) * s;
    let draft = -0.55 * s;
    let gunwale = (if is_trireme { 1.25 } else { 0.85 }) * s;

    // 4-station double-ended curved wooden hull (stern -> mid-aft -> mid-fwd -> bow)
    let stations: [(f32, f32, f32); 5] = [
        (-len * 0.50, 0.08, gunwale + 0.35 * s),
        (-len * 0.26, beam * 0.46, gunwale),
        (0.0, beam * 0.50, gunwale * 0.94),
        (len * 0.28, beam * 0.44, gunwale),
        (len * 0.52, 0.06, gunwale + 0.48 * s),
    ];

    for w in stations.windows(2) {
        let (x0, hw0, y0) = w[0];
        let (x1, hw1, y1) = w[1];
        let k0 = pt_oriented(boat.x, draft, boat.z, x0, 0.0, cos_r, sin_r);
        let k1 = pt_oriented(boat.x, draft, boat.z, x1, 0.0, cos_r, sin_r);
        let p0 = pt_oriented(boat.x, y0, boat.z, x0, -hw0, cos_r, sin_r);
        let p1 = pt_oriented(boat.x, y1, boat.z, x1, -hw1, cos_r, sin_r);
        let s0 = pt_oriented(boat.x, y0, boat.z, x0, hw0, cos_r, sin_r);
        let s1 = pt_oriented(boat.x, y1, boat.z, x1, hw1, cos_r, sin_r);

        let hull_mat = if is_trireme { MAT_WOOD } else { MAT_PLASTER };
        // Port & Starboard hull planks
        mb.push_quad_flat(
            k0,
            p0,
            p1,
            k1,
            hull_wood,
            hull_mat,
            [0.62, 0.92, 0.92, 0.62],
            boat.seed,
        );
        mb.push_quad_flat(
            k1,
            s1,
            s0,
            k0,
            hull_wood,
            hull_mat,
            [0.62, 0.92, 0.92, 0.62],
            boat.seed,
        );
        // Deck top
        let d_y0 = y0 - 0.16 * s;
        let d_y1 = y1 - 0.16 * s;
        let dp0 = [p0[0], d_y0, p0[2]];
        let dp1 = [p1[0], d_y1, p1[2]];
        let ds0 = [s0[0], d_y0, s0[2]];
        let ds1 = [s1[0], d_y1, s1[2]];
        mb.push_quad_flat(
            dp0, dp1, ds1, ds0, deck_wood, MAT_WOOD, [0.84; 4], boat.seed,
        );
    }

    // Gunwale trim stripe / cabin
    mb.push_box_oriented(
        boat.x,
        gunwale - 0.18 * s,
        gunwale + 0.06 * s,
        boat.z,
        len * 0.56,
        beam * 0.96,
        cos_r,
        sin_r,
        trim_rgb,
        if is_trireme { MAT_GOLD } else { MAT_PLASTER },
        0.80,
        0.96,
        boat.seed + 0.1,
        false,
    );

    if !is_trireme {
        // Small wheelhouse cabin on Greek fishing kaiki
        let (cx, cz) = rot_xz(boat.x, boat.z, -len * 0.10, 0.0, cos_r, sin_r);
        mb.push_box_oriented(
            cx,
            gunwale - 0.10 * s,
            gunwale + 1.15 * s,
            cz,
            len * 0.24,
            beam * 0.58,
            cos_r,
            sin_r,
            [0.93, 0.92, 0.89],
            MAT_PLASTER,
            0.80,
            0.97,
            boat.seed + 0.2,
            false,
        );
    }

    // Mast & billowing Mediterranean sail
    let mast_h = (if is_trireme { 8.5 } else { 5.4 }) * s;
    let (mx, mz) = rot_xz(boat.x, boat.z, len * 0.06, 0.0, cos_r, sin_r);
    mb.push_cylinder(
        mx,
        gunwale - 0.2 * s,
        gunwale + mast_h,
        mz,
        0.12 * s,
        0.07 * s,
        5,
        deck_wood,
        MAT_WOOD,
        0.78,
        0.96,
        boat.seed + 0.3,
        false,
        false,
    );

    // Sail quad (billowed slightly forward along local +X)
    let sail_w = (if is_trireme { 4.8 } else { 2.8 }) * s;
    let sy_bot = gunwale + 1.2 * s;
    let sy_top = gunwale + mast_h * 0.90;
    let sy_mid = 0.5 * (sy_bot + sy_top);
    let sl_bot = pt_oriented(mx, sy_bot, mz, 0.15 * s, -sail_w * 0.5, cos_r, sin_r);
    let sr_bot = pt_oriented(mx, sy_bot, mz, 0.15 * s, sail_w * 0.5, cos_r, sin_r);
    let sl_mid = pt_oriented(mx, sy_mid, mz, 0.65 * s, -sail_w * 0.52, cos_r, sin_r);
    let sr_mid = pt_oriented(mx, sy_mid, mz, 0.65 * s, sail_w * 0.52, cos_r, sin_r);
    let sl_top = pt_oriented(mx, sy_top, mz, 0.10 * s, -sail_w * 0.44, cos_r, sin_r);
    let sr_top = pt_oriented(mx, sy_top, mz, 0.10 * s, sail_w * 0.44, cos_r, sin_r);
    // Double-sided billowing sail
    mb.push_quad_flat(
        sl_bot,
        sl_mid,
        sr_mid,
        sr_bot,
        sail_cream,
        MAT_PLASTER,
        [0.84, 0.96, 0.96, 0.84],
        boat.seed + 0.4,
    );
    mb.push_quad_flat(
        sl_mid,
        sl_top,
        sr_top,
        sr_mid,
        sail_cream,
        MAT_PLASTER,
        [0.92, 0.98, 0.98, 0.92],
        boat.seed + 0.4,
    );
    mb.push_quad_flat(
        sr_bot,
        sr_mid,
        sl_mid,
        sl_bot,
        sail_cream,
        MAT_PLASTER,
        [0.80, 0.92, 0.92, 0.80],
        boat.seed + 0.4,
    );
    mb.push_quad_flat(
        sr_mid,
        sr_top,
        sl_top,
        sl_mid,
        sail_cream,
        MAT_PLASTER,
        [0.88, 0.94, 0.94, 0.88],
        boat.seed + 0.4,
    );
}

// ============================================================================
// 10. Wide Multi-LOD Aegean Sea & Turquoise Lagoon Surface
// ============================================================================

fn sea_vertex(terrain: &AegeanTerrain, x: f32, z: f32) -> WorldVertex {
    let bed_h = terrain.height(x, z);
    let depth = (-bed_h).max(0.0);
    // Shallow turquoise Aegean lagoon transitioning to deep sapphire sea
    let shallow_rgb = [0.09, 0.58, 0.64];
    let mid_rgb = [0.04, 0.34, 0.52];
    let deep_rgb = [0.02, 0.14, 0.34];
    let rgb = if depth < 6.0 {
        lerp_rgb(shallow_rgb, mid_rgb, depth / 6.0)
    } else {
        lerp_rgb(mid_rgb, deep_rgb, ((depth - 6.0) / 22.0).clamp(0.0, 1.0))
    };
    let seed = hash_2d((x * 0.05).floor() as i32, (z * 0.05).floor() as i32);
    WorldVertex::new([x, 0.0, z], [0.0, 1.0, 0.0], rgb, MAT_WATER_SEA, 1.0, seed)
}

fn emit_sea_patch(
    mb: &mut MeshBuilder,
    terrain: &AegeanTerrain,
    x0: f32,
    z0: f32,
    x1: f32,
    z1: f32,
    step: f32,
) {
    let nx = ((x1 - x0) / step).round().max(1.0) as usize;
    let nz = ((z1 - z0) / step).round().max(1.0) as usize;
    let sx = (x1 - x0) / nx as f32;
    let sz = (z1 - z0) / nz as f32;
    let cols = nx + 1;
    let rows = nz + 1;

    let mut heights = Vec::with_capacity(cols * rows);
    let mut verts = Vec::with_capacity(cols * rows);
    for iz in 0..rows {
        let z = z0 + iz as f32 * sz;
        for ix in 0..cols {
            let x = x0 + ix as f32 * sx;
            heights.push(terrain.height(x, z));
            verts.push(sea_vertex(terrain, x, z));
        }
    }

    let mut v_map = vec![u32::MAX; cols * rows];
    let mut get_idx = |mb: &mut MeshBuilder, idx: usize| -> u32 {
        let m = v_map[idx];
        if m != u32::MAX {
            m
        } else {
            let ni = mb.push_vertex(verts[idx]);
            v_map[idx] = ni;
            ni
        }
    };

    for iz in 0..nz {
        for ix in 0..nx {
            let i00 = iz * cols + ix;
            let i10 = i00 + 1;
            let i01 = i00 + cols;
            let i11 = i01 + 1;
            // Skip quads fully buried under high dry land
            if heights[i00] > 3.5 && heights[i10] > 3.5 && heights[i01] > 3.5 && heights[i11] > 3.5
            {
                continue;
            }
            let v00 = get_idx(mb, i00);
            let v10 = get_idx(mb, i10);
            let v01 = get_idx(mb, i01);
            let v11 = get_idx(mb, i11);
            mb.push_quad_idx(v00, v01, v11, v10);
        }
    }
}

fn build_sea_surface(terrain: &AegeanTerrain) -> MeshChunk {
    let mut mb = MeshBuilder::with_capacity(16384, 65536);

    // High-detail coastal bay, harbor & offshore island lagoon (18 m grid)
    let cx0 = -1200.0f32;
    let cx1 = 1200.0f32;
    let cz0 = -600.0f32;
    let cz1 = 1400.0f32;
    emit_sea_patch(&mut mb, terrain, cx0, cz0, cx1, cz1, 18.0);

    // Coarser wide Aegean horizon ring out to ±3000 m (120 m grid)
    let far_bands: [(f32, f32, f32, f32); 4] = [
        (-WORLD_HALF_M, -WORLD_HALF_M, WORLD_HALF_M, cz0),
        (-WORLD_HALF_M, cz1, WORLD_HALF_M, WORLD_HALF_M),
        (-WORLD_HALF_M, cz0, cx0, cz1),
        (cx1, cz0, WORLD_HALF_M, cz1),
    ];
    for (bx0, bz0, bx1, bz1) in far_bands {
        emit_sea_patch(&mut mb, terrain, bx0, bz0, bx1, bz1, 120.0);
    }

    mb.into_chunk((999, 999), 0)
}
