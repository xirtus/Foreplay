// SPDX-License-Identifier: MPL-2.0
//! Athenaion Reference-Art Look-Dev, Procedural Landmarks & Mediterranean Flora.
//!
//! Generates `MeshChunk` batches (`WorldVertex` + `u32` indices) ready to append to
//! `WorldGeometry`:
//! - **Fallen Colossal Marble Head** (monumental classical sculpture fragment on rubble plinth)
//! - **Ruined Doric Portico** (stepped crepidoma, fluted columns, broken entablature & fallen drums)
//! - **Stone Aqueducts & Bridges** (multi-bay ashlar piers, semicircular arches, parapet & water specus)
//! - **1950s Greek Old Town Shutters, Balconies & Signage (`LAS_PERSIANAS`)**
//! - **Dense Mediterranean Flora** (cypress, gnarled olive, umbrella stone pine, wildflowers, creeping ivy)

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::f32::consts::{PI, TAU};

use super::types::*;

/// Deterministic 32-bit hash for procedural variation without external RNG crates.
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
fn vec3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_normalize(v: [f32; 3]) -> [f32; 3] {
    let len2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len2 > 1e-10 {
        let inv = 1.0 / len2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn rotate_y(v: [f32; 3], yaw: f32) -> [f32; 3] {
    let (s, c) = yaw.sin_cos();
    [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c]
}

#[inline]
fn rotate_x(v: [f32; 3], pitch: f32) -> [f32; 3] {
    let (s, c) = pitch.sin_cos();
    [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c]
}

#[inline]
fn rotate_z(v: [f32; 3], roll: f32) -> [f32; 3] {
    let (s, c) = roll.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]
}

/// Local rigid transform used by procedural landmark builders.
#[derive(Debug, Clone, Copy)]
pub struct LocalTransform {
    origin: [f32; 3],
    yaw: f32,
    pitch: f32,
    roll: f32,
    scale: f32,
}

impl LocalTransform {
    pub fn new(origin: [f32; 3], scale: f32, yaw: f32) -> Self {
        Self {
            origin,
            yaw,
            pitch: 0.0,
            roll: 0.0,
            scale,
        }
    }

    pub fn with_tilt(origin: [f32; 3], scale: f32, yaw: f32, pitch: f32, roll: f32) -> Self {
        Self {
            origin,
            yaw,
            pitch,
            roll,
            scale,
        }
    }

    #[inline]
    fn xform_pos(&self, p: [f32; 3]) -> [f32; 3] {
        let scaled = vec3_scale(p, self.scale);
        let r = rotate_y(rotate_x(rotate_z(scaled, self.roll), self.pitch), self.yaw);
        vec3_add(self.origin, r)
    }

    #[inline]
    fn xform_normal(&self, n: [f32; 3]) -> [f32; 3] {
        let r = rotate_y(rotate_x(rotate_z(n, self.roll), self.pitch), self.yaw);
        vec3_normalize(r)
    }
}

/// Incremental `WorldVertex` + `u32` index builder with bounding sphere calculation.
#[derive(Debug, Default, Clone)]
pub struct LookdevMeshBuilder {
    pub vertices: Vec<WorldVertex>,
    pub indices: Vec<u32>,
}

impl LookdevMeshBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_vertex(&mut self, v: WorldVertex) -> u32 {
        let idx = self.vertices.len() as u32;
        self.vertices.push(v);
        idx
    }

    pub fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    pub fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_tri(a, b, c);
        self.push_tri(a, c, d);
    }

    /// Appends an axis-aligned box in local space transformed by `xf`.
    pub fn push_box(
        &mut self,
        xf: &LocalTransform,
        center: [f32; 3],
        half_extents: [f32; 3],
        rgb: [f32; 3],
        mat_id: u32,
        ao: f32,
        seed: f32,
    ) {
        let [cx, cy, cz] = center;
        let [hx, hy, hz] = half_extents;
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [0.0, 0.0, 1.0],
                [
                    [cx - hx, cy - hy, cz + hz],
                    [cx + hx, cy - hy, cz + hz],
                    [cx + hx, cy + hy, cz + hz],
                    [cx - hx, cy + hy, cz + hz],
                ],
            ),
            (
                [0.0, 0.0, -1.0],
                [
                    [cx + hx, cy - hy, cz - hz],
                    [cx - hx, cy - hy, cz - hz],
                    [cx - hx, cy + hy, cz - hz],
                    [cx + hx, cy + hy, cz - hz],
                ],
            ),
            (
                [1.0, 0.0, 0.0],
                [
                    [cx + hx, cy - hy, cz + hz],
                    [cx + hx, cy - hy, cz - hz],
                    [cx + hx, cy + hy, cz - hz],
                    [cx + hx, cy + hy, cz + hz],
                ],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [cx - hx, cy - hy, cz - hz],
                    [cx - hx, cy - hy, cz + hz],
                    [cx - hx, cy + hy, cz + hz],
                    [cx - hx, cy + hy, cz - hz],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [
                    [cx - hx, cy + hy, cz + hz],
                    [cx + hx, cy + hy, cz + hz],
                    [cx + hx, cy + hy, cz - hz],
                    [cx - hx, cy + hy, cz - hz],
                ],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [cx - hx, cy - hy, cz - hz],
                    [cx + hx, cy - hy, cz - hz],
                    [cx + hx, cy - hy, cz + hz],
                    [cx - hx, cy - hy, cz + hz],
                ],
            ),
        ];

        for (n_local, corners) in faces {
            let n = xf.xform_normal(n_local);
            let face_ao = if n_local[1] < -0.5 { ao * 0.72 } else { ao };
            let i0 = self.push_vertex(WorldVertex::new(
                xf.xform_pos(corners[0]),
                n,
                rgb,
                mat_id,
                face_ao,
                seed,
            ));
            let i1 = self.push_vertex(WorldVertex::new(
                xf.xform_pos(corners[1]),
                n,
                rgb,
                mat_id,
                face_ao,
                seed,
            ));
            let i2 = self.push_vertex(WorldVertex::new(
                xf.xform_pos(corners[2]),
                n,
                rgb,
                mat_id,
                face_ao,
                seed,
            ));
            let i3 = self.push_vertex(WorldVertex::new(
                xf.xform_pos(corners[3]),
                n,
                rgb,
                mat_id,
                face_ao,
                seed,
            ));
            self.push_quad(i0, i1, i2, i3);
        }
    }

    /// Appends a tapered (optionally fluted) cylinder along local +Y.
    #[allow(clippy::too_many_arguments)]
    pub fn push_cylinder(
        &mut self,
        xf: &LocalTransform,
        base: [f32; 3],
        height: f32,
        r_bottom: f32,
        r_top: f32,
        segments: usize,
        flute_depth: f32,
        rgb: [f32; 3],
        mat_id: u32,
        ao: f32,
        seed: f32,
    ) {
        let segs = segments.max(6);
        let slope_y = (r_bottom - r_top) / height.max(1e-3);
        let mut bot_ring = Vec::with_capacity(segs);
        let mut top_ring = Vec::with_capacity(segs);

        for i in 0..segs {
            let a = (i as f32 / segs as f32) * TAU;
            let flute = if flute_depth > 0.0 && i % 2 == 1 {
                1.0 - flute_depth
            } else {
                1.0
            };
            let (sa, ca) = a.sin_cos();
            let rb = r_bottom * flute;
            let rt = r_top * flute;
            let pb = [base[0] + ca * rb, base[1], base[2] + sa * rb];
            let pt = [base[0] + ca * rt, base[1] + height, base[2] + sa * rt];
            let n_local = vec3_normalize([ca, slope_y, sa]);
            let n = xf.xform_normal(n_local);
            bot_ring.push(self.push_vertex(WorldVertex::new(
                xf.xform_pos(pb),
                n,
                rgb,
                mat_id,
                ao * 0.85,
                seed,
            )));
            top_ring.push(self.push_vertex(WorldVertex::new(
                xf.xform_pos(pt),
                n,
                rgb,
                mat_id,
                ao,
                seed,
            )));
        }

        for i in 0..segs {
            let next = (i + 1) % segs;
            self.push_quad(bot_ring[i], bot_ring[next], top_ring[next], top_ring[i]);
        }

        // Top & bottom caps
        let n_top = xf.xform_normal([0.0, 1.0, 0.0]);
        let n_bot = xf.xform_normal([0.0, -1.0, 0.0]);
        let top_c = self.push_vertex(WorldVertex::new(
            xf.xform_pos([base[0], base[1] + height, base[2]]),
            n_top,
            rgb,
            mat_id,
            ao,
            seed,
        ));
        let bot_c = self.push_vertex(WorldVertex::new(
            xf.xform_pos(base),
            n_bot,
            rgb,
            mat_id,
            ao * 0.75,
            seed,
        ));

        for i in 0..segs {
            let next = (i + 1) % segs;
            let a0 = (i as f32 / segs as f32) * TAU;
            let a1 = (next as f32 / segs as f32) * TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();

            let t0 = self.push_vertex(WorldVertex::new(
                xf.xform_pos([base[0] + c0 * r_top, base[1] + height, base[2] + s0 * r_top]),
                n_top,
                rgb,
                mat_id,
                ao,
                seed,
            ));
            let t1 = self.push_vertex(WorldVertex::new(
                xf.xform_pos([base[0] + c1 * r_top, base[1] + height, base[2] + s1 * r_top]),
                n_top,
                rgb,
                mat_id,
                ao,
                seed,
            ));
            self.push_tri(top_c, t0, t1);

            let b0 = self.push_vertex(WorldVertex::new(
                xf.xform_pos([base[0] + c0 * r_bottom, base[1], base[2] + s0 * r_bottom]),
                n_bot,
                rgb,
                mat_id,
                ao * 0.75,
                seed,
            ));
            let b1 = self.push_vertex(WorldVertex::new(
                xf.xform_pos([base[0] + c1 * r_bottom, base[1], base[2] + s1 * r_bottom]),
                n_bot,
                rgb,
                mat_id,
                ao * 0.75,
                seed,
            ));
            self.push_tri(bot_c, b1, b0);
        }
    }

    /// Appends an ellipsoid (or organic foliage/stone cluster) in local space.
    #[allow(clippy::too_many_arguments)]
    pub fn push_ellipsoid(
        &mut self,
        xf: &LocalTransform,
        center: [f32; 3],
        radii: [f32; 3],
        rings: usize,
        sectors: usize,
        lumpiness: f32,
        rgb: [f32; 3],
        mat_id: u32,
        ao: f32,
        seed: f32,
    ) {
        let r_cnt = rings.max(4);
        let s_cnt = sectors.max(6);
        let mut grid = Vec::with_capacity((r_cnt + 1) * (s_cnt + 1));

        for r in 0..=r_cnt {
            let v = r as f32 / r_cnt as f32;
            let phi = v * PI;
            let (sp, cp) = phi.sin_cos();
            let ring_ao = ao * (0.72 + 0.28 * (1.0 - v * 0.6));
            for s in 0..=s_cnt {
                let u = s as f32 / s_cnt as f32;
                let theta = u * TAU;
                let (st, ct) = theta.sin_cos();
                let dir = [sp * ct, cp, sp * st];
                let lump = if lumpiness > 0.0 {
                    1.0 + lumpiness
                        * ((dir[0] * 3.7 + seed * 5.1).sin()
                            * (dir[1] * 4.3 - seed * 2.9).cos()
                            * (dir[2] * 3.1 + 1.4).sin())
                } else {
                    1.0
                };
                let p = [
                    center[0] + dir[0] * radii[0] * lump,
                    center[1] + dir[1] * radii[1] * lump,
                    center[2] + dir[2] * radii[2] * lump,
                ];
                let n = xf.xform_normal([
                    dir[0] / radii[0].max(1e-3),
                    dir[1] / radii[1].max(1e-3),
                    dir[2] / radii[2].max(1e-3),
                ]);
                let idx = self.push_vertex(WorldVertex::new(
                    xf.xform_pos(p),
                    n,
                    rgb,
                    mat_id,
                    ring_ao,
                    seed,
                ));
                grid.push(idx);
            }
        }

        let stride = s_cnt + 1;
        for r in 0..r_cnt {
            for s in 0..s_cnt {
                let i0 = grid[r * stride + s];
                let i1 = grid[r * stride + s + 1];
                let i2 = grid[(r + 1) * stride + s + 1];
                let i3 = grid[(r + 1) * stride + s];
                self.push_quad(i0, i3, i2, i1);
            }
        }
    }

    /// Packages the accumulated geometry into a `MeshChunk` with accurate bounds.
    pub fn into_mesh_chunk(self, key: (i32, i32), lod: u8) -> MeshChunk {
        if self.vertices.is_empty() {
            return MeshChunk {
                key,
                lod,
                ..Default::default()
            };
        }
        let mut min_p = [f32::MAX; 3];
        let mut max_p = [f32::MIN; 3];
        for v in &self.vertices {
            for axis in 0..3 {
                min_p[axis] = min_p[axis].min(v.pos[axis]);
                max_p[axis] = max_p[axis].max(v.pos[axis]);
            }
        }
        let center = [
            (min_p[0] + max_p[0]) * 0.5,
            (min_p[1] + max_p[1]) * 0.5,
            (min_p[2] + max_p[2]) * 0.5,
        ];
        let mut max_r2 = 0.0f32;
        for v in &self.vertices {
            let d = vec3_sub(v.pos, center);
            max_r2 = max_r2.max(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        }
        MeshChunk {
            key,
            center,
            radius: max_r2.sqrt().max(0.5),
            lod,
            vertices: self.vertices,
            indices: self.indices,
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Fallen Colossal Marble Head
// ---------------------------------------------------------------------------

/// Generates a monumental **Fallen Colossal Marble Head** partially resting on a
/// weathered limestone rubble plinth, inspired by classical Aegean sanctuary ruins.
pub fn build_fallen_colossal_marble_head(origin: [f32; 3], scale: f32, yaw_rad: f32) -> MeshChunk {
    let mut b = LookdevMeshBuilder::new();
    let base_xf = LocalTransform::new(origin, scale, yaw_rad);
    let marble = [0.94, 0.91, 0.85];
    let marble_warm = [0.89, 0.84, 0.76];
    let limestone = [0.68, 0.64, 0.56];
    let gold_bronze = [0.86, 0.68, 0.28];

    // Weathered rubble plinth & fallen stone blocks around the base
    b.push_box(
        &base_xf,
        [0.0, 0.35, 0.0],
        [3.6, 0.35, 3.2],
        limestone,
        MAT_LIMESTONE,
        0.72,
        1.1,
    );
    for i in 0..7 {
        let ang = (i as f32 / 7.0) * TAU + 0.4;
        let dist = 2.4 + hash_f32(101 + i) * 1.1;
        let rx = ang.cos() * dist;
        let rz = ang.sin() * dist;
        let rw = 0.45 + hash_f32(201 + i) * 0.45;
        let rh = 0.28 + hash_f32(301 + i) * 0.32;
        let block_xf = LocalTransform::with_tilt(
            base_xf.xform_pos([rx, rh * 0.85, rz]),
            scale,
            yaw_rad + ang * 0.7,
            0.08 * (hash_f32(401 + i) - 0.5),
            0.12 * (hash_f32(501 + i) - 0.5),
        );
        b.push_box(
            &block_xf,
            [0.0, 0.0, 0.0],
            [rw, rh, rw * 0.8],
            limestone,
            MAT_LIMESTONE,
            0.78,
            i as f32,
        );
    }

    // Tilted colossal head (resting ~32 deg on its cheek/temple)
    let head_xf = LocalTransform::with_tilt(
        base_xf.xform_pos([0.0, 1.75, 0.1]),
        scale,
        yaw_rad,
        -0.38,
        0.52,
    );

    // Fractured neck stump
    b.push_cylinder(
        &head_xf,
        [0.0, -2.05, -0.15],
        1.15,
        1.05,
        0.92,
        16,
        0.0,
        marble_warm,
        MAT_MARBLE,
        0.75,
        2.0,
    );
    // Cranium & jaw mass
    b.push_ellipsoid(
        &head_xf,
        [0.0, 0.15, 0.0],
        [1.28, 1.58, 1.38],
        14,
        20,
        0.025,
        marble,
        MAT_MARBLE,
        0.92,
        2.1,
    );
    b.push_ellipsoid(
        &head_xf,
        [0.0, -0.68, 0.28],
        [0.96, 0.74, 1.02],
        10,
        16,
        0.02,
        marble,
        MAT_MARBLE,
        0.86,
        2.2,
    );

    // Classical brow ridge, nose bridge, cheekbones & parted lips
    b.push_box(
        &head_xf,
        [0.0, 0.38, 1.24],
        [0.84, 0.16, 0.24],
        marble,
        MAT_MARBLE,
        0.94,
        2.3,
    );
    b.push_box(
        &head_xf,
        [0.0, 0.02, 1.38],
        [0.16, 0.44, 0.26],
        marble,
        MAT_MARBLE,
        0.96,
        2.4,
    );
    b.push_ellipsoid(
        &head_xf,
        [-0.52, -0.05, 1.12],
        [0.34, 0.28, 0.26],
        8,
        10,
        0.0,
        marble,
        MAT_MARBLE,
        0.90,
        2.5,
    );
    b.push_ellipsoid(
        &head_xf,
        [0.52, -0.05, 1.12],
        [0.34, 0.28, 0.26],
        8,
        10,
        0.0,
        marble,
        MAT_MARBLE,
        0.90,
        2.6,
    );
    b.push_box(
        &head_xf,
        [0.0, -0.56, 1.24],
        [0.34, 0.10, 0.18],
        marble_warm,
        MAT_MARBLE,
        0.84,
        2.7,
    );
    b.push_ellipsoid(
        &head_xf,
        [0.0, -0.96, 1.08],
        [0.36, 0.28, 0.30],
        8,
        10,
        0.0,
        marble,
        MAT_MARBLE,
        0.88,
        2.8,
    );

    // Recessed eye globes
    b.push_ellipsoid(
        &head_xf,
        [-0.42, 0.18, 1.14],
        [0.22, 0.14, 0.16],
        6,
        10,
        0.0,
        marble_warm,
        MAT_MARBLE,
        0.68,
        2.9,
    );
    b.push_ellipsoid(
        &head_xf,
        [0.42, 0.18, 1.14],
        [0.22, 0.14, 0.16],
        6,
        10,
        0.0,
        marble_warm,
        MAT_MARBLE,
        0.68,
        3.0,
    );

    // Archaic/Classical sculpted hair curls & gilded laurel diadem band
    for i in 0..14 {
        let a = -0.75 * PI + (i as f32 / 13.0) * 1.5 * PI;
        let cx = a.sin() * 1.22;
        let cz = a.cos() * 1.18 - 0.18;
        let curl_r = 0.28 + 0.05 * ((i as f32 * 1.7).sin());
        b.push_ellipsoid(
            &head_xf,
            [cx, 0.85 + 0.12 * (i as f32).cos(), cz],
            [curl_r, curl_r * 1.15, curl_r],
            7,
            10,
            0.08,
            marble_warm,
            MAT_MARBLE,
            0.84,
            10.0 + i as f32,
        );
    }
    b.push_cylinder(
        &head_xf,
        [0.0, 0.62, -0.04],
        0.14,
        1.32,
        1.32,
        20,
        0.0,
        gold_bronze,
        MAT_GOLD,
        0.95,
        3.5,
    );

    b.into_mesh_chunk((0, 0), 0)
}

// ---------------------------------------------------------------------------
// 2. Ruined Doric Portico
// ---------------------------------------------------------------------------

/// Generates a **Ruined Doric Portico** with a 3-step crepidoma, 5 fluted Doric columns
/// (4 standing + 1 snapped with fallen drums), broken architrave/frieze, and climbing ivy.
pub fn build_ruined_doric_portico(origin: [f32; 3], scale: f32, yaw_rad: f32) -> MeshChunk {
    let mut b = LookdevMeshBuilder::new();
    let xf = LocalTransform::new(origin, scale, yaw_rad);
    let marble = [0.92, 0.89, 0.83];
    let limestone = [0.76, 0.71, 0.62];
    let ivy_col = [0.22, 0.36, 0.18];

    // 3-step crepidoma / stylobate
    b.push_box(
        &xf,
        [0.0, 0.20, 0.0],
        [8.8, 0.20, 3.4],
        limestone,
        MAT_LIMESTONE,
        0.78,
        4.0,
    );
    b.push_box(
        &xf,
        [0.0, 0.55, 0.0],
        [8.3, 0.18, 3.0],
        limestone,
        MAT_LIMESTONE,
        0.84,
        4.1,
    );
    b.push_box(
        &xf,
        [0.0, 0.88, 0.0],
        [7.8, 0.16, 2.6],
        marble,
        MAT_MARBLE,
        0.90,
        4.2,
    );

    let col_y = 1.04;
    let col_h = 5.4;
    let col_xs = [-6.4, -3.2, 0.0, 3.2, 6.4];

    for (idx, &cx) in col_xs.iter().enumerate() {
        let is_broken = idx == 3;
        let h = if is_broken { 2.35 } else { col_h };
        // Fluted Doric shaft
        b.push_cylinder(
            &xf,
            [cx, col_y, 0.0],
            h,
            0.52,
            if is_broken { 0.48 } else { 0.41 },
            20,
            0.06,
            marble,
            MAT_MARBLE,
            0.90,
            10.0 + idx as f32,
        );
        if !is_broken {
            // Echinus + Abacus capital
            b.push_cylinder(
                &xf,
                [cx, col_y + h, 0.0],
                0.24,
                0.41,
                0.58,
                16,
                0.0,
                marble,
                MAT_MARBLE,
                0.94,
                20.0,
            );
            b.push_box(
                &xf,
                [cx, col_y + h + 0.34, 0.0],
                [0.64, 0.12, 0.64],
                marble,
                MAT_MARBLE,
                0.96,
                21.0,
            );
        }
    }

    // Broken entablature spanning columns 0..=2 (left/center intact, right collapsed)
    let ent_y = col_y + col_h + 0.46;
    b.push_box(
        &xf,
        [-3.2, ent_y + 0.32, 0.0],
        [3.9, 0.32, 0.62],
        marble,
        MAT_MARBLE,
        0.92,
        22.0,
    );
    // Triglyph blocks along the intact frieze
    for t_i in 0..7 {
        let tx = -6.4 + t_i as f32 * 1.06;
        b.push_box(
            &xf,
            [tx, ent_y + 0.84, 0.0],
            [0.22, 0.22, 0.66],
            limestone,
            MAT_LIMESTONE,
            0.88,
            23.0 + t_i as f32,
        );
    }
    // Partial sloping cornice / pediment fragment on left
    b.push_box(
        &xf,
        [-4.8, ent_y + 1.24, 0.0],
        [2.4, 0.16, 0.76],
        marble,
        MAT_MARBLE,
        0.95,
        24.0,
    );

    // Fallen column drums near column 3
    for d_i in 0..2 {
        let drum_xf = LocalTransform::with_tilt(
            xf.xform_pos([3.6 + d_i as f32 * 1.35, 1.48, 1.45 + d_i as f32 * 0.6]),
            scale,
            yaw_rad + 0.45 * d_i as f32,
            PI * 0.5,
            0.15,
        );
        b.push_cylinder(
            &drum_xf,
            [0.0, -0.45, 0.0],
            0.95,
            0.45,
            0.43,
            18,
            0.05,
            marble,
            MAT_MARBLE,
            0.82,
            30.0 + d_i as f32,
        );
    }

    // Creeping ivy climbing column 0
    append_creeping_ivy(
        &mut b,
        &xf,
        [-6.4, col_y + 0.2, 0.48],
        3.4,
        0.42,
        ivy_col,
        77,
    );

    b.into_mesh_chunk((1, 0), 0)
}

// ---------------------------------------------------------------------------
// 3. Stone Aqueducts & Bridges
// ---------------------------------------------------------------------------

/// Generates a multi-bay **Stone Aqueduct** (or stone arch bridge when `has_water_channel == false`)
/// spanning from `start` to `end` with ashlar piers, semicircular arch rings, and parapet/specus.
pub fn build_stone_aqueduct(
    start: [f32; 3],
    end: [f32; 3],
    height: f32,
    arches: usize,
    has_water_channel: bool,
) -> MeshChunk {
    let mut b = LookdevMeshBuilder::new();
    let delta = vec3_sub(end, start);
    let span_len = (delta[0] * delta[0] + delta[2] * delta[2]).sqrt().max(4.0);
    let yaw = delta[0].atan2(delta[2]);
    let mid = [
        (start[0] + end[0]) * 0.5,
        (start[1] + end[1]) * 0.5,
        (start[2] + end[2]) * 0.5,
    ];
    let xf = LocalTransform::new(mid, 1.0, yaw);

    let bay_count = arches.max(1);
    let bay_len = span_len / bay_count as f32;
    let pier_w = (bay_len * 0.26).clamp(1.2, 2.6);
    let half_w = 2.1;
    let arch_r = (bay_len - pier_w) * 0.5;
    let spring_y = (height - arch_r - 1.6).max(1.5);

    let limestone = [0.74, 0.69, 0.60];
    let marble_trim = [0.88, 0.84, 0.77];
    let cobble = [0.50, 0.47, 0.42];
    let water_col = [0.22, 0.68, 0.78];

    // Piers between bays
    for i in 0..=bay_count {
        let z = -span_len * 0.5 + i as f32 * bay_len;
        b.push_box(
            &xf,
            [0.0, spring_y * 0.5, z],
            [half_w, spring_y * 0.5, pier_w * 0.5],
            limestone,
            MAT_LIMESTONE,
            0.82,
            i as f32,
        );
        // Impost cornice cap
        b.push_box(
            &xf,
            [0.0, spring_y + 0.14, z],
            [half_w + 0.18, 0.14, pier_w * 0.5 + 0.18],
            marble_trim,
            MAT_MARBLE,
            0.90,
            50.0 + i as f32,
        );
    }

    // Semicircular arch voussoirs + spandrel walls per bay
    let arch_segs = 10usize;
    for i in 0..bay_count {
        let bay_z = -span_len * 0.5 + (i as f32 + 0.5) * bay_len;
        let top_y = spring_y + arch_r + 1.1;
        for s in 0..arch_segs {
            let a0 = (s as f32 / arch_segs as f32) * PI;
            let a1 = ((s + 1) as f32 / arch_segs as f32) * PI;
            let am = 0.5 * (a0 + a1);
            let vz = bay_z - am.cos() * (arch_r + 0.35);
            let vy = spring_y + am.sin() * (arch_r + 0.35);
            let seg_len = (arch_r + 0.35) * (PI / arch_segs as f32) * 0.58;
            let v_xf = LocalTransform::with_tilt(
                xf.xform_pos([0.0, vy, vz]),
                1.0,
                yaw,
                am - PI * 0.5,
                0.0,
            );
            let is_keystone = s == arch_segs / 2 || s + 1 == arch_segs / 2;
            let col = if is_keystone { marble_trim } else { limestone };
            let mat = if is_keystone {
                MAT_MARBLE
            } else {
                MAT_LIMESTONE
            };
            b.push_box(
                &v_xf,
                [0.0, 0.0, 0.0],
                [half_w * 0.96, 0.36, seg_len],
                col,
                mat,
                0.88,
                70.0 + s as f32,
            );
        }
        // Spandrel wall above arch
        b.push_box(
            &xf,
            [0.0, top_y - 0.35, bay_z],
            [half_w * 0.94, 0.42, bay_len * 0.5],
            limestone,
            MAT_LIMESTONE,
            0.86,
            90.0 + i as f32,
        );
    }

    // Continuous top deck, parapets, and optional water channel
    let deck_y = spring_y + arch_r + 1.25;
    b.push_box(
        &xf,
        [0.0, deck_y, 0.0],
        [half_w + 0.16, 0.22, span_len * 0.5],
        cobble,
        MAT_COBBLE,
        0.92,
        95.0,
    );
    b.push_box(
        &xf,
        [-half_w + 0.18, deck_y + 0.55, 0.0],
        [0.24, 0.45, span_len * 0.5],
        limestone,
        MAT_LIMESTONE,
        0.90,
        96.0,
    );
    b.push_box(
        &xf,
        [half_w - 0.18, deck_y + 0.55, 0.0],
        [0.24, 0.45, span_len * 0.5],
        limestone,
        MAT_LIMESTONE,
        0.90,
        97.0,
    );

    if has_water_channel {
        b.push_box(
            &xf,
            [0.0, deck_y + 0.42, 0.0],
            [half_w - 0.46, 0.14, span_len * 0.5 - 0.1],
            water_col,
            MAT_WATER_FOUNTAIN,
            1.0,
            98.0,
        );
    }

    b.into_mesh_chunk((2, 0), 0)
}

// ---------------------------------------------------------------------------
// 4. 1950s Greek Old Town Shutters, Balconies & Signage (LAS_PERSIANAS)
// ---------------------------------------------------------------------------

/// Generates a **1950s Greek Old Town Facade Dressing** (`LAS_PERSIANAS` louvered
/// wooden shutters, wrought-iron Juliet balcony with terracotta planter, and vintage
/// taverna/shop signage) ready to mount on an Old Town building lot.
pub fn build_old_town_facade_kit(
    origin: [f32; 3],
    width: f32,
    height: f32,
    yaw_rad: f32,
    seed: u32,
) -> MeshChunk {
    let mut b = LookdevMeshBuilder::new();
    let xf = LocalTransform::new(origin, 1.0, yaw_rad);

    // Classic 1950s Aegean shutter palette: Cycladic azure, sage olive, or warm ochre
    let shutter_palette = [
        [0.18, 0.42, 0.66], // Aegean blue
        [0.28, 0.44, 0.32], // 1950s Greek sage green
        [0.64, 0.44, 0.24], // Warm ochre-walnut
    ];
    let shutter_col = shutter_palette[(hash_u32(seed) as usize) % shutter_palette.len()];
    let plaster_col = [0.94, 0.89, 0.80];
    let limestone = [0.80, 0.76, 0.68];
    let iron = [0.14, 0.15, 0.17];
    let terracotta = [0.76, 0.38, 0.24];
    let sign_gold = [0.86, 0.68, 0.28];

    let win_w = (width * 0.28).clamp(0.9, 1.4);
    let win_h = (height * 0.38).clamp(1.4, 2.2);
    let win_y = height * 0.54;

    // Stucco wall bay & limestone window surround
    b.push_box(
        &xf,
        [0.0, height * 0.5, -0.15],
        [width * 0.5, height * 0.5, 0.15],
        plaster_col,
        MAT_PLASTER,
        0.88,
        seed as f32,
    );
    b.push_box(
        &xf,
        [0.0, win_y, 0.02],
        [win_w * 0.5, win_h * 0.5, 0.03],
        [0.2, 0.2, 0.2],
        MAT_WINDOW_INTERIOR,
        1.0,
        seed as f32,
    );
    b.push_box(
        &xf,
        [0.0, win_y + win_h * 0.5 + 0.09, 0.06],
        [win_w * 0.5 + 0.18, 0.09, 0.08],
        limestone,
        MAT_LIMESTONE,
        0.92,
        1.0,
    );

    // LAS_PERSIANAS: Twin louvered wooden shutters swung slightly open
    for side in [-1.0f32, 1.0f32] {
        let hinge_x = side * (win_w * 0.5 + 0.05);
        let swing = side * 0.36; // ~20 deg open
        let sh_xf = LocalTransform::new(xf.xform_pos([hinge_x, win_y, 0.08]), 1.0, yaw_rad + swing);
        let panel_w = win_w * 0.48;
        // Shutter stiles
        b.push_box(
            &sh_xf,
            [side * panel_w * 0.5, 0.0, 0.0],
            [panel_w * 0.5, win_h * 0.5, 0.025],
            shutter_col,
            MAT_WOOD,
            0.86,
            2.0,
        );
        // Horizontal louver slats
        let slats = 7;
        for s in 0..slats {
            let sy = -win_h * 0.40 + (s as f32 / (slats - 1) as f32) * (win_h * 0.80);
            b.push_box(
                &sh_xf,
                [side * panel_w * 0.5, sy, 0.03],
                [panel_w * 0.42, 0.03, 0.02],
                shutter_col,
                MAT_WOOD,
                0.92,
                3.0 + s as f32,
            );
        }
    }

    // Wrought-iron Juliet balcony + marble sill + terracotta planter
    let sill_y = win_y - win_h * 0.5 - 0.08;
    b.push_box(
        &xf,
        [0.0, sill_y, 0.36],
        [win_w * 0.65, 0.08, 0.36],
        limestone,
        MAT_MARBLE,
        0.90,
        4.0,
    );
    b.push_box(
        &xf,
        [0.0, sill_y + 0.82, 0.68],
        [win_w * 0.64, 0.03, 0.03],
        iron,
        MAT_CAR_METAL,
        0.85,
        5.0,
    );
    for bal in 0..6 {
        let bx = -win_w * 0.56 + (bal as f32 / 5.0) * (win_w * 1.12);
        b.push_box(
            &xf,
            [bx, sill_y + 0.42, 0.68],
            [0.02, 0.40, 0.02],
            iron,
            MAT_CAR_METAL,
            0.85,
            6.0 + bal as f32,
        );
    }
    b.push_box(
        &xf,
        [0.0, sill_y + 0.18, 0.52],
        [0.38, 0.12, 0.14],
        terracotta,
        MAT_TERRACOTTA,
        0.86,
        7.0,
    );
    b.push_ellipsoid(
        &xf,
        [0.0, sill_y + 0.34, 0.52],
        [0.40, 0.16, 0.16],
        5,
        8,
        0.18,
        [0.24, 0.42, 0.20],
        MAT_FOLIAGE_OLIVE,
        0.90,
        8.0,
    );

    // Vintage 1950s Greek shop/taverna hanging signboard below balcony
    let sign_y = (sill_y - 0.55).max(2.3);
    b.push_box(
        &xf,
        [0.0, sign_y, 0.16],
        [width * 0.34, 0.24, 0.04],
        shutter_col,
        MAT_WOOD,
        0.90,
        9.0,
    );
    b.push_box(
        &xf,
        [0.0, sign_y, 0.20],
        [width * 0.30, 0.16, 0.015],
        sign_gold,
        MAT_GOLD,
        0.95,
        10.0,
    );

    b.into_mesh_chunk((3, 0), 0)
}

// ---------------------------------------------------------------------------
// 5. Dense Mediterranean Flora (Cypress, Olive, Stone Pine, Wildflowers, Ivy)
// ---------------------------------------------------------------------------

/// Appends a slender **Mediterranean Cypress** (`MAT_WOOD` + `MAT_FOLIAGE_CYPRESS`).
pub fn append_cypress(b: &mut LookdevMeshBuilder, pos: [f32; 3], scale: f32, seed: u32) {
    let xf = LocalTransform::new(pos, scale, hash_f32(seed) * TAU);
    let bark = [0.30, 0.23, 0.17];
    let foliage = [0.12, 0.24, 0.11];
    b.push_cylinder(
        &xf,
        [0.0, 0.0, 0.0],
        2.2,
        0.24,
        0.12,
        8,
        0.0,
        bark,
        MAT_WOOD,
        0.78,
        seed as f32,
    );
    for tier in 0..4 {
        let ty = 1.6 + tier as f32 * 1.65;
        let r = (0.95 - tier as f32 * 0.18).max(0.28);
        let h = 2.6 - tier as f32 * 0.22;
        b.push_cylinder(
            &xf,
            [0.0, ty, 0.0],
            h,
            r,
            r * 0.22,
            10,
            0.0,
            foliage,
            MAT_FOLIAGE_CYPRESS,
            0.88,
            (seed + tier) as f32,
        );
    }
}

/// Appends a gnarled **Attica Olive Tree** (`MAT_WOOD` + `MAT_FOLIAGE_OLIVE`).
pub fn append_olive_tree(b: &mut LookdevMeshBuilder, pos: [f32; 3], scale: f32, seed: u32) {
    let xf = LocalTransform::new(pos, scale, hash_f32(seed) * TAU);
    let bark = [0.36, 0.30, 0.23];
    let leaf = [0.30, 0.38, 0.22];
    b.push_cylinder(
        &xf,
        [0.0, 0.0, 0.0],
        2.1,
        0.36,
        0.22,
        8,
        0.0,
        bark,
        MAT_WOOD,
        0.76,
        seed as f32,
    );
    let lobes = [
        ([0.0, 2.8, 0.0], [1.65, 1.05, 1.55]),
        ([-1.1, 2.4, 0.6], [1.15, 0.82, 1.10]),
        ([1.0, 2.5, -0.5], [1.20, 0.86, 1.15]),
    ];
    for (idx, (c, r)) in lobes.iter().enumerate() {
        b.push_ellipsoid(
            &xf,
            *c,
            *r,
            7,
            10,
            0.16,
            leaf,
            MAT_FOLIAGE_OLIVE,
            0.90,
            (seed + idx as u32) as f32,
        );
    }
}

/// Appends an **Umbrella Stone Pine** (`Pinus pinea`) with tall trunk & flat canopy.
pub fn append_stone_pine(b: &mut LookdevMeshBuilder, pos: [f32; 3], scale: f32, seed: u32) {
    let xf = LocalTransform::new(pos, scale, hash_f32(seed) * TAU);
    let bark = [0.42, 0.28, 0.19];
    let needle = [0.16, 0.30, 0.14];
    b.push_cylinder(
        &xf,
        [0.0, 0.0, 0.0],
        5.6,
        0.30,
        0.18,
        9,
        0.0,
        bark,
        MAT_WOOD,
        0.80,
        seed as f32,
    );
    b.push_ellipsoid(
        &xf,
        [0.0, 5.9, 0.0],
        [2.6, 0.85, 2.4],
        7,
        12,
        0.12,
        needle,
        MAT_FOLIAGE_CYPRESS,
        0.92,
        (seed + 5) as f32,
    );
    b.push_ellipsoid(
        &xf,
        [0.9, 5.6, 0.7],
        [1.6, 0.65, 1.5],
        6,
        10,
        0.14,
        needle,
        MAT_FOLIAGE_CYPRESS,
        0.88,
        (seed + 6) as f32,
    );
}

/// Appends **Mediterranean Wildflowers** (poppy red, chamomile cream, wild gold).
pub fn append_wildflowers(b: &mut LookdevMeshBuilder, pos: [f32; 3], scale: f32, seed: u32) {
    let xf = LocalTransform::new(pos, scale, hash_f32(seed) * TAU);
    let stem = [0.22, 0.38, 0.16];
    let blossom_colors = [
        [0.86, 0.20, 0.16], // Aegean poppy
        [0.95, 0.84, 0.32], // Wild marigold
        [0.96, 0.94, 0.86], // Chamomile
    ];
    let blossom = blossom_colors[(hash_u32(seed) as usize) % blossom_colors.len()];
    b.push_ellipsoid(
        &xf,
        [0.0, 0.18, 0.0],
        [0.36, 0.18, 0.36],
        5,
        7,
        0.22,
        stem,
        MAT_FOLIAGE_OLIVE,
        0.84,
        seed as f32,
    );
    for i in 0..4 {
        let a = (i as f32 / 4.0) * TAU + hash_f32(seed + i) * 0.5;
        let r = 0.16 + hash_f32(seed + 10 + i) * 0.14;
        b.push_ellipsoid(
            &xf,
            [
                a.cos() * r,
                0.34 + hash_f32(seed + 20 + i) * 0.08,
                a.sin() * r,
            ],
            [0.09, 0.06, 0.09],
            4,
            6,
            0.05,
            blossom,
            MAT_SKIN_CLOTH,
            0.96,
            (seed + i) as f32,
        );
    }
}

/// Appends **Creeping Ivy** clusters climbing vertically from `base` up `height`.
pub fn append_creeping_ivy(
    b: &mut LookdevMeshBuilder,
    xf: &LocalTransform,
    base: [f32; 3],
    height: f32,
    spread: f32,
    rgb: [f32; 3],
    seed: u32,
) {
    let clusters = 6;
    for i in 0..clusters {
        let t = i as f32 / (clusters - 1) as f32;
        let dx = (t * 4.5 + seed as f32).sin() * spread * 0.45;
        let r = spread * (0.55 - t * 0.22);
        b.push_ellipsoid(
            xf,
            [base[0] + dx, base[1] + t * height, base[2]],
            [r, r * 1.15, r * 0.6],
            5,
            7,
            0.20,
            rgb,
            MAT_FOLIAGE_OLIVE,
            0.86,
            (seed + i) as f32,
        );
    }
}

/// Generates a dense **Mediterranean Flora Patch** combining cypress, olive, stone pine,
/// and wildflower tufts within `radius` around `origin`.
pub fn build_mediterranean_flora_patch(
    origin: [f32; 3],
    radius: f32,
    count: usize,
    seed: u32,
) -> MeshChunk {
    let mut b = LookdevMeshBuilder::new();
    let n = count.max(1);
    for i in 0..n {
        let s = seed.wrapping_add(i as u32 * 37);
        let ang = hash_f32(s + 1) * TAU;
        let r = hash_f32(s + 2).sqrt() * radius;
        let p = [
            origin[0] + ang.cos() * r,
            origin[1],
            origin[2] + ang.sin() * r,
        ];
        let sc = 0.78 + hash_f32(s + 3) * 0.48;
        match i % 6 {
            0 | 1 => append_cypress(&mut b, p, sc, s),
            2 | 3 => append_olive_tree(&mut b, p, sc, s),
            4 => append_stone_pine(&mut b, p, sc, s),
            _ => append_wildflowers(&mut b, p, sc * 1.2, s),
        }
    }
    b.into_mesh_chunk((4, 0), 0)
}

/// Convenience aggregator returning all look-dev landmark & flora chunks ready to append
/// to `WorldGeometry`.
pub fn build_athenaion_lookdev_landmarks() -> Vec<MeshChunk> {
    vec![
        build_fallen_colossal_marble_head([110.0, 26.0, 140.0], 1.15, 0.42),
        build_ruined_doric_portico([145.0, 28.0, 125.0], 1.0, -0.35),
        build_stone_aqueduct([-120.0, 14.0, 90.0], [-45.0, 14.0, 125.0], 16.0, 5, true),
        build_old_town_facade_kit([42.0, 8.0, 64.0], 5.6, 7.2, 0.15, 1954),
        build_mediterranean_flora_patch([95.0, 22.0, 155.0], 24.0, 18, 4242),
    ]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_chunk(chunk: &MeshChunk, name: &str) {
        assert!(
            !chunk.vertices.is_empty(),
            "{name}: vertices must be non-empty"
        );
        assert!(
            !chunk.indices.is_empty(),
            "{name}: indices must be non-empty"
        );
        assert_eq!(
            chunk.indices.len() % 3,
            0,
            "{name}: indices must form triangles"
        );
        assert!(
            chunk.radius > 0.0,
            "{name}: bounding radius must be positive"
        );
        let vcount = chunk.vertices.len() as u32;
        for &idx in &chunk.indices {
            assert!(idx < vcount, "{name}: index {idx} out of bounds ({vcount})");
        }
        for (i, v) in chunk.vertices.iter().enumerate() {
            let n2 =
                v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2];
            assert!(
                (n2 - 1.0).abs() < 0.02,
                "{name}: vertex {i} normal not unit length (len^2 = {n2})"
            );
            assert!(
                v.pos.iter().all(|c| c.is_finite()),
                "{name}: non-finite pos"
            );
        }
    }

    #[test]
    fn landmarks_and_flora_produce_valid_meshes() {
        let head = build_fallen_colossal_marble_head([0.0, 0.0, 0.0], 1.0, 0.3);
        assert_valid_chunk(&head, "fallen_colossal_marble_head");

        let portico = build_ruined_doric_portico([10.0, 0.0, 10.0], 1.0, 0.0);
        assert_valid_chunk(&portico, "ruined_doric_portico");

        let aqueduct = build_stone_aqueduct([-30.0, 0.0, 0.0], [30.0, 0.0, 10.0], 14.0, 4, true);
        assert_valid_chunk(&aqueduct, "stone_aqueduct");

        let facade = build_old_town_facade_kit([0.0, 0.0, 0.0], 5.5, 7.0, 0.2, 1958);
        assert_valid_chunk(&facade, "old_town_facade_kit");

        let flora = build_mediterranean_flora_patch([0.0, 0.0, 0.0], 20.0, 12, 77);
        assert_valid_chunk(&flora, "mediterranean_flora_patch");

        let all = build_athenaion_lookdev_landmarks();
        assert_eq!(all.len(), 5);
        for (i, c) in all.iter().enumerate() {
            assert_valid_chunk(c, &format!("lookdev_landmark_{i}"));
        }
    }
}
