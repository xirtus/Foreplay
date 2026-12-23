// SPDX-License-Identifier: MPL-2.0
//! Fast CPU Masked Hierarchical Software Occlusion Culling (`MPL-2.0`).
//!
//! `Mirrors Occluder3D / BoxOccluder3D / SphereOccluder3D / QuadOccluder3D /`
//! `PolygonOccluder3D / ArrayOccluder3D / OccluderInstance3D / RendererSceneOcclusionCull`
//! (`scene/resources/3d/occluder_3d.h`, `scene/resources/3d/primitive_occluder_3d.cpp`,
//! `servers/rendering/renderer_scene_occlusion_cull.cpp`).
//!
//! Implements a dual-layer `8x8`-tile (`u64` coverage bitmask) + `32x32` super-tile
//! **Masked Software Occlusion Culler** (Hasselgren et al. style):
//! - Stores `(z0_max, z1_max, mask: u64)` per `8x8` tile, maintaining the exact conservative
//!   invariant `true_depth[b] <= select(z0_max, z1_max, (mask >> b) & 1)` with `z1_max <= z0_max`.
//! - Performs Sutherland-Hodgman near-plane (`clip.z >= 0`, `clip.w >= near`) triangle clipping
//!   so large occluders partially behind the camera rasterize without projection artifacts.
//! - Queries axis-aligned bounding boxes against `32x32` super-tiles and `8x8` bitmask sub-rects
//!   in O(1) bitwise ops and integrates directly with [`crate::pipeline::Frustum`].

use std::f32::consts::PI;

use bevy_math::{Mat4, Vec2, Vec3, Vec4};

use crate::pipeline::Frustum;

const TILE_DIM: u32 = 8;
const SUPER_TILE_DIM: u32 = 4; // 4x4 tiles = 32x32 pixels

/// Triangle mesh output generated from any [`Occluder3D`] primitive.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OccluderMesh {
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub double_sided: bool,
}

/// Box occluder centered at local origin with full extents `size`.
///
/// `Mirrors BoxOccluder3D (scene/resources/3d/primitive_occluder_3d.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxOccluder3D {
    pub size: Vec3,
}

impl Default for BoxOccluder3D {
    fn default() -> Self {
        Self { size: Vec3::ONE }
    }
}

const BOX_OCCLUDER_INDICES: [u32; 36] = [
    4, 5, 6, 4, 6, 7, 1, 0, 3, 1, 3, 2, 5, 1, 2, 5, 2, 6, 0, 4, 7, 0, 7, 3, 7, 6, 2, 7, 2, 3, 0, 1,
    5, 0, 5, 4,
];
const QUAD_OCCLUDER_INDICES: [u32; 6] = [0, 1, 2, 0, 2, 3];

impl BoxOccluder3D {
    /// Create a box occluder with full extents `size`.
    #[must_use]
    pub const fn new(size: Vec3) -> Self {
        Self { size }
    }

    #[inline]
    fn corners(&self) -> [Vec3; 8] {
        let hx = (self.size.x * 0.5).max(1e-4);
        let hy = (self.size.y * 0.5).max(1e-4);
        let hz = (self.size.z * 0.5).max(1e-4);
        [
            Vec3::new(-hx, -hy, -hz),
            Vec3::new(hx, -hy, -hz),
            Vec3::new(hx, hy, -hz),
            Vec3::new(-hx, hy, -hz),
            Vec3::new(-hx, -hy, hz),
            Vec3::new(hx, -hy, hz),
            Vec3::new(hx, hy, hz),
            Vec3::new(-hx, hy, hz),
        ]
    }

    /// Generate closed outward-wound triangle geometry for rasterization.
    #[must_use]
    pub fn to_mesh(&self) -> OccluderMesh {
        OccluderMesh {
            vertices: self.corners().to_vec(),
            indices: BOX_OCCLUDER_INDICES.to_vec(),
            double_sided: false,
        }
    }
}

/// Sphere occluder centered at local origin.
///
/// `Mirrors SphereOccluder3D (scene/resources/3d/primitive_occluder_3d.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereOccluder3D {
    pub radius: f32,
    pub rings: u32,
    pub sectors: u32,
    /// When true, shrinks mesh radius slightly by `cos(PI / sectors)` so the polyhedral
    /// approximation stays strictly inscribed inside the mathematical sphere (conservative).
    pub conservative_inscribed: bool,
}

impl Default for SphereOccluder3D {
    fn default() -> Self {
        Self {
            radius: 1.0,
            rings: 10,
            sectors: 16,
            conservative_inscribed: true,
        }
    }
}

impl SphereOccluder3D {
    /// Create a conservative inscribed sphere occluder of `radius`.
    #[must_use]
    pub fn new(radius: f32) -> Self {
        Self {
            radius: radius.max(1e-4),
            ..Default::default()
        }
    }

    /// Generate outward-wound UV sphere triangle geometry.
    #[must_use]
    pub fn to_mesh(&self) -> OccluderMesh {
        let rings = self.rings.clamp(4, 32);
        let sectors = self.sectors.clamp(6, 64);
        let r = if self.conservative_inscribed {
            self.radius.max(1e-4) * (PI / sectors as f32).cos() * (PI / (2.0 * rings as f32)).cos()
        } else {
            self.radius.max(1e-4)
        };

        let mut vertices = Vec::with_capacity(((rings + 1) * (sectors + 1)) as usize);
        let mut indices = Vec::with_capacity((rings * sectors * 6) as usize);

        for i in 0..=rings {
            let v = i as f32 / rings as f32;
            let phi = v * PI; // 0 (north +Y) .. PI (south -Y)
            let y = r * phi.cos();
            let sin_phi = phi.sin();
            for j in 0..=sectors {
                let u = j as f32 / sectors as f32;
                let theta = u * 2.0 * PI;
                let x = r * sin_phi * theta.cos();
                let z = r * sin_phi * theta.sin();
                vertices.push(Vec3::new(x, y, z));
            }
        }

        let stride = sectors + 1;
        for i in 0..rings {
            for j in 0..sectors {
                let a = i * stride + j;
                let b = a + stride;
                let c = b + 1;
                let d = a + 1;
                if i != 0 {
                    indices.extend_from_slice(&[a, d, b]);
                }
                if i + 1 != rings {
                    indices.extend_from_slice(&[d, c, b]);
                }
            }
        }

        OccluderMesh {
            vertices,
            indices,
            double_sided: false,
        }
    }
}

/// Planar quad occluder on the local XY plane (`z = 0`).
///
/// `Mirrors QuadOccluder3D (scene/resources/3d/primitive_occluder_3d.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadOccluder3D {
    pub size: Vec2,
    pub double_sided: bool,
}

impl Default for QuadOccluder3D {
    fn default() -> Self {
        Self {
            size: Vec2::ONE,
            double_sided: true,
        }
    }
}

impl QuadOccluder3D {
    /// Create a quad occluder on the local XY plane with full extents `size`.
    #[must_use]
    pub const fn new(size: Vec2) -> Self {
        Self {
            size,
            double_sided: true,
        }
    }

    #[inline]
    fn corners(&self) -> [Vec3; 4] {
        let hx = (self.size.x * 0.5).max(1e-4);
        let hy = (self.size.y * 0.5).max(1e-4);
        [
            Vec3::new(-hx, -hy, 0.0),
            Vec3::new(hx, -hy, 0.0),
            Vec3::new(hx, hy, 0.0),
            Vec3::new(-hx, hy, 0.0),
        ]
    }

    /// Generate 2-triangle quad geometry.
    #[must_use]
    pub fn to_mesh(&self) -> OccluderMesh {
        OccluderMesh {
            vertices: self.corners().to_vec(),
            indices: QUAD_OCCLUDER_INDICES.to_vec(),
            double_sided: self.double_sided,
        }
    }
}

/// Arbitrary simple 2D polygon occluder on the local XY plane (`z = 0`), triangulated via ear clipping.
///
/// `Mirrors PolygonOccluder3D (scene/resources/3d/polygon_occluder_3d.h)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolygonOccluder3D {
    pub polygon: Vec<Vec2>,
    pub double_sided: bool,
}

impl PolygonOccluder3D {
    /// Create a polygon occluder from ordered 2D boundary vertices.
    #[must_use]
    pub fn new(polygon: Vec<Vec2>) -> Self {
        Self {
            polygon,
            double_sided: true,
        }
    }

    /// Triangulate the polygon via ear clipping into an [`OccluderMesh`].
    #[must_use]
    pub fn to_mesh(&self) -> OccluderMesh {
        let n = self.polygon.len();
        if n < 3 {
            return OccluderMesh::default();
        }
        let vertices: Vec<Vec3> = self
            .polygon
            .iter()
            .map(|p| Vec3::new(p.x, p.y, 0.0))
            .collect();
        let indices = ear_clip_triangulate(&self.polygon);
        OccluderMesh {
            vertices,
            indices,
            double_sided: self.double_sided,
        }
    }
}

/// Custom indexed triangle-mesh occluder.
///
/// `Mirrors ArrayOccluder3D (scene/resources/3d/array_occluder_3d.h)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArrayOccluder3D {
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub double_sided: bool,
}

impl ArrayOccluder3D {
    /// Create an array occluder from vertices and triangle indices.
    #[must_use]
    pub fn new(vertices: Vec<Vec3>, indices: Vec<u32>, double_sided: bool) -> Self {
        Self {
            vertices,
            indices,
            double_sided,
        }
    }

    /// Return triangle mesh geometry.
    #[must_use]
    pub fn to_mesh(&self) -> OccluderMesh {
        OccluderMesh {
            vertices: self.vertices.clone(),
            indices: self.indices.clone(),
            double_sided: self.double_sided,
        }
    }
}

/// Polymorphic `Occluder3D` resource matching Godot's 5 occluder classes.
///
/// `Mirrors Occluder3D (scene/resources/3d/occluder_3d.h)`.
#[derive(Clone, Debug, PartialEq)]
pub enum Occluder3D {
    Box(BoxOccluder3D),
    Sphere(SphereOccluder3D),
    Quad(QuadOccluder3D),
    Polygon(PolygonOccluder3D),
    Array(ArrayOccluder3D),
}

impl Occluder3D {
    /// Materialize triangles for software depth rasterization.
    #[must_use]
    pub fn to_mesh(&self) -> OccluderMesh {
        match self {
            Self::Box(b) => b.to_mesh(),
            Self::Sphere(s) => s.to_mesh(),
            Self::Quad(q) => q.to_mesh(),
            Self::Polygon(p) => p.to_mesh(),
            Self::Array(a) => a.to_mesh(),
        }
    }
}

/// Scene placement wrapper for an [`Occluder3D`] resource.
///
/// `Mirrors OccluderInstance3D (scene/3d/occluder_instance_3d.h)`.
#[derive(Clone, Debug, PartialEq)]
pub struct OccluderInstance3D {
    pub occluder: Occluder3D,
    pub transform: Mat4,
    pub bake_mask: u32,
    pub enabled: bool,
}

impl OccluderInstance3D {
    /// Construct an enabled occluder instance at `transform`.
    #[must_use]
    pub fn new(occluder: Occluder3D, transform: Mat4) -> Self {
        Self {
            occluder,
            transform,
            bake_mask: 0xFFFF_FFFF,
            enabled: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MaskedTile {
    z0_max: f32,
    z1_max: f32,
    mask: u64,
}

impl Default for MaskedTile {
    fn default() -> Self {
        Self {
            z0_max: 1.0,
            z1_max: 1.0,
            mask: 0,
        }
    }
}

impl MaskedTile {
    #[inline]
    fn update(&mut self, tri_mask: u64, tri_z_max: f32) {
        if tri_mask == 0 || tri_z_max >= self.z0_max {
            return;
        }
        if tri_mask == u64::MAX {
            if self.mask == 0 || tri_z_max <= self.z1_max {
                self.z0_max = tri_z_max;
                self.z1_max = tri_z_max;
                self.mask = 0;
            } else {
                // Foreground mask pixels stay tighter at z1_max, rest become tri_z_max
                self.z0_max = tri_z_max;
            }
            return;
        }

        if self.mask == 0 {
            self.mask = tri_mask;
            self.z1_max = tri_z_max;
        } else if tri_z_max <= self.z1_max {
            self.mask |= tri_mask;
        } else {
            let uncovered = tri_mask & !self.mask;
            if uncovered == 0 {
                return;
            }
            self.z1_max = tri_z_max;
            self.mask |= uncovered;
        }

        if self.mask == u64::MAX {
            self.z0_max = self.z1_max;
            self.mask = 0;
        }
    }

    #[inline]
    fn is_rect_occluded(&self, rect_mask: u64, aabb_min_z: f32) -> bool {
        if aabb_min_z <= self.z1_max {
            return false;
        }
        if aabb_min_z <= self.z0_max {
            return (rect_mask & self.mask) == rect_mask;
        }
        true
    }
}

/// Statistics from a single occlusion culling frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OcclusionCullStats {
    pub total_tested: usize,
    pub frustum_culled: usize,
    pub occlusion_culled: usize,
    pub visible_count: usize,
    pub rasterized_triangles: usize,
}

/// Fast CPU dual-layer masked hierarchical occlusion rasterizer (`8x8` bitmask tiles +
/// `32x32` coarse super-tiles).
///
/// `Mirrors RendererSceneOcclusionCull (servers/rendering/renderer_scene_occlusion_cull.cpp)`.
#[derive(Clone, Debug)]
pub struct MaskedOcclusionRasterizer {
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
    super_x: u32,
    super_y: u32,
    tiles: Vec<MaskedTile>,
    super_z_max: Vec<f32>,
    super_dirty: bool,
    rasterized_triangles: usize,
}

impl MaskedOcclusionRasterizer {
    /// Allocate a pre-sized masked occlusion buffer of `width x height` pixels.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(TILE_DIM);
        let h = height.max(TILE_DIM);
        let tiles_x = w.div_ceil(TILE_DIM);
        let tiles_y = h.div_ceil(TILE_DIM);
        let super_x = tiles_x.div_ceil(SUPER_TILE_DIM);
        let super_y = tiles_y.div_ceil(SUPER_TILE_DIM);
        Self {
            width: w,
            height: h,
            tiles_x,
            tiles_y,
            super_x,
            super_y,
            tiles: vec![MaskedTile::default(); (tiles_x * tiles_y) as usize],
            super_z_max: vec![1.0; (super_x * super_y) as usize],
            super_dirty: false,
            rasterized_triangles: 0,
        }
    }

    /// Buffer dimensions `(width, height)` in pixels.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Reset all tiles to unoccluded far depth (`1.0`) without heap reallocation.
    pub fn clear(&mut self) {
        self.tiles.fill(MaskedTile::default());
        self.super_z_max.fill(1.0);
        self.super_dirty = false;
        self.rasterized_triangles = 0;
    }

    /// Resize only when dimensions change; otherwise clear in-place with zero heap allocations.
    pub fn resize_and_clear(&mut self, width: u32, height: u32) {
        let w = width.max(TILE_DIM);
        let h = height.max(TILE_DIM);
        if self.width == w && self.height == h {
            self.clear();
        } else {
            *self = Self::new(w, h);
        }
    }

    /// Rasterize a slice of [`OccluderInstance3D`] into the masked depth buffer (zero-alloc for Box/Quad/Array).
    pub fn rasterize_occluders(&mut self, occluders: &[OccluderInstance3D], view_proj: Mat4) {
        for inst in occluders {
            if !inst.enabled {
                continue;
            }
            let mvp = view_proj * inst.transform;
            match &inst.occluder {
                Occluder3D::Box(b) => {
                    let verts = b.corners();
                    self.rasterize_mesh_mvp(&verts, &BOX_OCCLUDER_INDICES, mvp, false);
                }
                Occluder3D::Quad(q) => {
                    let verts = q.corners();
                    self.rasterize_mesh_mvp(&verts, &QUAD_OCCLUDER_INDICES, mvp, q.double_sided);
                }
                Occluder3D::Array(a) => {
                    if a.indices.len() >= 3 && !a.vertices.is_empty() {
                        self.rasterize_mesh_mvp(&a.vertices, &a.indices, mvp, a.double_sided);
                    }
                }
                other => {
                    let mesh = other.to_mesh();
                    if mesh.indices.len() >= 3 && !mesh.vertices.is_empty() {
                        self.rasterize_mesh_mvp(
                            &mesh.vertices,
                            &mesh.indices,
                            mvp,
                            mesh.double_sided,
                        );
                    }
                }
            }
        }
        self.rebuild_super_tiles();
    }

    /// Rasterize an arbitrary indexed triangle mesh transformed by `mvp`.
    pub fn rasterize_mesh_mvp(
        &mut self,
        vertices: &[Vec3],
        indices: &[u32],
        mvp: Mat4,
        double_sided: bool,
    ) {
        for tri in indices.chunks_exact(3) {
            let Some(&p0) = vertices.get(tri[0] as usize) else {
                continue;
            };
            let Some(&p1) = vertices.get(tri[1] as usize) else {
                continue;
            };
            let Some(&p2) = vertices.get(tri[2] as usize) else {
                continue;
            };
            let c0 = mvp * Vec4::new(p0.x, p0.y, p0.z, 1.0);
            let c1 = mvp * Vec4::new(p1.x, p1.y, p1.z, 1.0);
            let c2 = mvp * Vec4::new(p2.x, p2.y, p2.z, 1.0);
            self.rasterize_clip_triangle(c0, c1, c2, double_sided);
        }
        self.super_dirty = true;
    }

    fn rebuild_super_tiles(&mut self) {
        if !self.super_dirty {
            return;
        }
        for sy in 0..self.super_y {
            for sx in 0..self.super_x {
                let mut max_z = 0.0_f32;
                let tx0 = sx * SUPER_TILE_DIM;
                let ty0 = sy * SUPER_TILE_DIM;
                let tx1 = (tx0 + SUPER_TILE_DIM).min(self.tiles_x);
                let ty1 = (ty0 + SUPER_TILE_DIM).min(self.tiles_y);
                for ty in ty0..ty1 {
                    let row = (ty * self.tiles_x) as usize;
                    for tx in tx0..tx1 {
                        max_z = max_z.max(self.tiles[row + tx as usize].z0_max);
                    }
                }
                self.super_z_max[(sy * self.super_x + sx) as usize] = max_z;
            }
        }
        self.super_dirty = false;
    }

    fn rasterize_clip_triangle(&mut self, c0: Vec4, c1: Vec4, c2: Vec4, double_sided: bool) {
        // Quick clip-space trivial reject outside frustum bounds
        if (c0.x < -c0.w && c1.x < -c1.w && c2.x < -c2.w)
            || (c0.x > c0.w && c1.x > c1.w && c2.x > c2.w)
            || (c0.y < -c0.w && c1.y < -c1.w && c2.y < -c2.w)
            || (c0.y > c0.w && c1.y > c1.w && c2.y > c2.w)
            || (c0.z > c0.w && c1.z > c1.w && c2.z > c2.w)
        {
            return;
        }

        // Clip against near plane (clip.z >= 0) and w >= 1e-5
        let mut poly = [Vec4::ZERO; 8];
        poly[0] = c0;
        poly[1] = c1;
        poly[2] = c2;
        let count = clip_polygon_near(&mut poly, 3);
        if count < 3 {
            return;
        }

        let w_f = self.width as f32;
        let h_f = self.height as f32;

        let to_screen = |c: Vec4| -> Vec3 {
            let inv_w = 1.0 / c.w.max(1e-5);
            let ndc_x = c.x * inv_w;
            let ndc_y = c.y * inv_w;
            let ndc_z = (c.z * inv_w).clamp(0.0, 1.0);
            Vec3::new((ndc_x * 0.5 + 0.5) * w_f, (0.5 - ndc_y * 0.5) * h_f, ndc_z)
        };

        let s0 = to_screen(poly[0]);
        for i in 1..(count - 1) {
            let s1 = to_screen(poly[i]);
            let s2 = to_screen(poly[i + 1]);
            self.rasterize_screen_triangle(s0, s1, s2, double_sided);
        }
    }

    fn rasterize_screen_triangle(
        &mut self,
        v0: Vec3,
        mut v1: Vec3,
        mut v2: Vec3,
        double_sided: bool,
    ) {
        // Screen Y points down: world CCW front-facing triangles have negative 2D cross product.
        let mut area2 = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
        if area2.abs() < 1e-4 {
            return;
        }
        if area2 > 0.0 {
            if !double_sided {
                return;
            }
            std::mem::swap(&mut v1, &mut v2);
            area2 = -area2;
        }

        // Canonicalize edge orientation so inside >= 0 (negate because area2 < 0)
        // Edge i from a -> b: e(x, y) = (a.y - b.y) * x + (b.x - a.x) * y + (a.x * b.y - a.y * b.x)
        // Wait: for clockwise screen triangle (area2 < 0), test sign at opposite vertex:
        // Let's compute positive-inside coefficients explicitly!
        let make_edge = |a: Vec3, b: Vec3, opp: Vec3| -> (f32, f32, f32) {
            let mut dx = a.y - b.y;
            let mut dy = b.x - a.x;
            let mut c = a.x * b.y - a.y * b.x;
            if dx * opp.x + dy * opp.y + c < 0.0 {
                dx = -dx;
                dy = -dy;
                c = -c;
            }
            (dx, dy, c)
        };
        let (dx0, dy0, c0) = make_edge(v0, v1, v2);
        let (dx1, dy1, c1) = make_edge(v1, v2, v0);
        let (dx2, dy2, c2) = make_edge(v2, v0, v1);

        // Depth plane z(x, y) = dzdx * x + dzdy * y + z_base
        let inv_area = 1.0 / area2;
        let dzdx = ((v1.z - v0.z) * (v2.y - v0.y) - (v2.z - v0.z) * (v1.y - v0.y)) * inv_area;
        let dzdy = ((v2.z - v0.z) * (v1.x - v0.x) - (v1.z - v0.z) * (v2.x - v0.x)) * inv_area;
        let z_min_tri = v0.z.min(v1.z).min(v2.z).clamp(0.0, 1.0);
        let z_max_tri = v0.z.max(v1.z).max(v2.z).clamp(0.0, 1.0);

        let min_x = v0.x.min(v1.x).min(v2.x).floor().max(0.0) as i32;
        let max_x = v0.x.max(v1.x).max(v2.x).ceil().min((self.width - 1) as f32) as i32;
        let min_y = v0.y.min(v1.y).min(v2.y).floor().max(0.0) as i32;
        let max_y =
            v0.y.max(v1.y)
                .max(v2.y)
                .ceil()
                .min((self.height - 1) as f32) as i32;
        if max_x < min_x || max_y < min_y {
            return;
        }

        let tx0 = (min_x as u32) / TILE_DIM;
        let tx1 = ((max_x as u32) / TILE_DIM).min(self.tiles_x - 1);
        let ty0 = (min_y as u32) / TILE_DIM;
        let ty1 = ((max_y as u32) / TILE_DIM).min(self.tiles_y - 1);

        self.rasterized_triangles += 1;
        let span = (TILE_DIM - 1) as f32;

        for ty in ty0..=ty1 {
            let py0 = (ty * TILE_DIM) as f32 + 0.5;
            for tx in tx0..=tx1 {
                let tile_idx = (ty * self.tiles_x + tx) as usize;
                if z_min_tri >= self.tiles[tile_idx].z0_max {
                    continue;
                }

                let px0 = (tx * TILE_DIM) as f32 + 0.5;

                // Evaluate edge functions at tile origin and maximum corner steps
                let e0_00 = dx0 * px0 + dy0 * py0 + c0;
                let e1_00 = dx1 * px0 + dy1 * py0 + c1;
                let e2_00 = dx2 * px0 + dy2 * py0 + c2;

                let e0_max = e0_00 + dx0.max(0.0) * span + dy0.max(0.0) * span;
                let e1_max = e1_00 + dx1.max(0.0) * span + dy1.max(0.0) * span;
                let e2_max = e2_00 + dx2.max(0.0) * span + dy2.max(0.0) * span;
                if e0_max < 0.0 || e1_max < 0.0 || e2_max < 0.0 {
                    continue;
                }

                let e0_min = e0_00 + dx0.min(0.0) * span + dy0.min(0.0) * span;
                let e1_min = e1_00 + dx1.min(0.0) * span + dy1.min(0.0) * span;
                let e2_min = e2_00 + dx2.min(0.0) * span + dy2.min(0.0) * span;

                let z_00 = v0.z + dzdx * (px0 - v0.x) + dzdy * (py0 - v0.y);

                // Trivial accept: entire 8x8 tile inside triangle!
                if e0_min >= 0.0 && e1_min >= 0.0 && e2_min >= 0.0 {
                    let tile_z_max = (z_00 + dzdx.max(0.0) * span + dzdy.max(0.0) * span)
                        .clamp(z_min_tri, z_max_tri);
                    self.tiles[tile_idx].update(u64::MAX, tile_z_max);
                    continue;
                }

                // Partial tile: build exact 64-bit coverage mask and max depth across covered texels
                let mut tri_mask = 0_u64;
                let mut tile_z_max = 0.0_f32;
                let mut e0_row = e0_00;
                let mut e1_row = e1_00;
                let mut e2_row = e2_00;
                let mut z_row = z_00;

                for ly in 0..TILE_DIM {
                    let mut e0 = e0_row;
                    let mut e1 = e1_row;
                    let mut e2 = e2_row;
                    let mut z = z_row;
                    let row_shift = ly * TILE_DIM;
                    for lx in 0..TILE_DIM {
                        if e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0 {
                            tri_mask |= 1_u64 << (row_shift + lx);
                            tile_z_max = tile_z_max.max(z.clamp(z_min_tri, z_max_tri));
                        }
                        e0 += dx0;
                        e1 += dx1;
                        e2 += dx2;
                        z += dzdx;
                    }
                    e0_row += dy0;
                    e1_row += dy1;
                    e2_row += dy2;
                    z_row += dzdy;
                }

                if tri_mask != 0 {
                    self.tiles[tile_idx].update(tri_mask, tile_z_max);
                }
            }
        }
    }

    /// Conservatively test whether an AABB (`[bounds_min, bounds_max]`) is completely occluded
    /// by the rasterized depth buffer under `view_proj`.
    #[must_use]
    pub fn is_aabb_occluded(
        &mut self,
        bounds_min: Vec3,
        bounds_max: Vec3,
        view_proj: Mat4,
    ) -> bool {
        if self.super_dirty {
            self.rebuild_super_tiles();
        }
        let corners = [
            Vec3::new(bounds_min.x, bounds_min.y, bounds_min.z),
            Vec3::new(bounds_max.x, bounds_min.y, bounds_min.z),
            Vec3::new(bounds_min.x, bounds_max.y, bounds_min.z),
            Vec3::new(bounds_max.x, bounds_max.y, bounds_min.z),
            Vec3::new(bounds_min.x, bounds_min.y, bounds_max.z),
            Vec3::new(bounds_max.x, bounds_min.y, bounds_max.z),
            Vec3::new(bounds_min.x, bounds_max.y, bounds_max.z),
            Vec3::new(bounds_max.x, bounds_max.y, bounds_max.z),
        ];

        let mut ndc_min_x = f32::INFINITY;
        let mut ndc_max_x = f32::NEG_INFINITY;
        let mut ndc_min_y = f32::INFINITY;
        let mut ndc_max_y = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;

        for c in corners {
            let clip = view_proj * Vec4::new(c.x, c.y, c.z, 1.0);
            if clip.w <= 1e-6 {
                return false;
            }
            let ndc = clip.truncate() / clip.w;
            if ndc.z <= 0.0 {
                return false;
            }
            ndc_min_x = ndc_min_x.min(ndc.x);
            ndc_max_x = ndc_max_x.max(ndc.x);
            ndc_min_y = ndc_min_y.min(ndc.y);
            ndc_max_y = ndc_max_y.max(ndc.y);
            min_z = min_z.min(ndc.z);
        }

        if ndc_max_x < -1.0 || ndc_min_x > 1.0 || ndc_max_y < -1.0 || ndc_min_y > 1.0 || min_z > 1.0
        {
            return true;
        }

        let w_f = self.width as f32;
        let h_f = self.height as f32;

        let min_px =
            (((ndc_min_x.clamp(-1.0, 1.0) * 0.5 + 0.5) * w_f).floor() as u32).min(self.width - 1);
        let max_px =
            (((ndc_max_x.clamp(-1.0, 1.0) * 0.5 + 0.5) * w_f).ceil() as u32).min(self.width - 1);
        let min_py =
            (((0.5 - ndc_max_y.clamp(-1.0, 1.0) * 0.5) * h_f).floor() as u32).min(self.height - 1);
        let max_py =
            (((0.5 - ndc_min_y.clamp(-1.0, 1.0) * 0.5) * h_f).ceil() as u32).min(self.height - 1);

        let tx0 = min_px / TILE_DIM;
        let tx1 = max_px / TILE_DIM;
        let ty0 = min_py / TILE_DIM;
        let ty1 = max_py / TILE_DIM;

        let sx0 = tx0 / SUPER_TILE_DIM;
        let sx1 = tx1 / SUPER_TILE_DIM;
        let sy0 = ty0 / SUPER_TILE_DIM;
        let sy1 = ty1 / SUPER_TILE_DIM;

        for sy in sy0..=sy1 {
            let super_row = (sy * self.super_x) as usize;
            let st_ty0 = (sy * SUPER_TILE_DIM).max(ty0);
            let st_ty1 = ((sy + 1) * SUPER_TILE_DIM - 1).min(ty1);
            for sx in sx0..=sx1 {
                if min_z > self.super_z_max[super_row + sx as usize] + 1e-5 {
                    continue;
                }
                let st_tx0 = (sx * SUPER_TILE_DIM).max(tx0);
                let st_tx1 = ((sx + 1) * SUPER_TILE_DIM - 1).min(tx1);
                for ty in st_ty0..=st_ty1 {
                    let ly0 = if ty == ty0 { min_py % TILE_DIM } else { 0 };
                    let ly1 = if ty == ty1 {
                        max_py % TILE_DIM
                    } else {
                        TILE_DIM - 1
                    };
                    let tile_row = (ty * self.tiles_x) as usize;
                    for tx in st_tx0..=st_tx1 {
                        let lx0 = if tx == tx0 { min_px % TILE_DIM } else { 0 };
                        let lx1 = if tx == tx1 {
                            max_px % TILE_DIM
                        } else {
                            TILE_DIM - 1
                        };
                        let rect_mask = tile_rect_mask(lx0, ly0, lx1, ly1);
                        if !self.tiles[tile_row + tx as usize]
                            .is_rect_occluded(rect_mask, min_z - 1e-5)
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Combined Frustum + Masked Hierarchical Occlusion culling over SoA AABB slices.
    ///
    /// Compatible with [`crate::pipeline::Frustum`], clearing and populating `visible_indices`
    /// with zero intermediate allocations.
    pub fn cull_aabbs_frustum_and_occlusion(
        &mut self,
        frustum: &Frustum,
        aabbs_min: &[Vec3],
        aabbs_max: &[Vec3],
        view_proj: Mat4,
        visible_indices: &mut Vec<usize>,
    ) -> OcclusionCullStats {
        if self.super_dirty {
            self.rebuild_super_tiles();
        }
        let count = aabbs_min.len().min(aabbs_max.len());
        visible_indices.clear();
        let mut frustum_culled = 0usize;
        let mut occlusion_culled = 0usize;

        for i in 0..count {
            let bmin = aabbs_min[i];
            let bmax = aabbs_max[i];
            if !frustum.intersects_aabb(bmin, bmax) {
                frustum_culled += 1;
                continue;
            }
            if self.is_aabb_occluded(bmin, bmax, view_proj) {
                occlusion_culled += 1;
                continue;
            }
            visible_indices.push(i);
        }

        OcclusionCullStats {
            total_tested: count,
            frustum_culled,
            occlusion_culled,
            visible_count: visible_indices.len(),
            rasterized_triangles: self.rasterized_triangles,
        }
    }

    /// Reconstruct a flat `width * height` conservative depth buffer `[0.0, 1.0]` for inspection.
    #[must_use]
    pub fn to_depth_buffer(&self) -> Vec<f32> {
        let mut out = vec![1.0_f32; (self.width as usize) * (self.height as usize)];
        for ty in 0..self.tiles_y {
            for tx in 0..self.tiles_x {
                let tile = self.tiles[(ty * self.tiles_x + tx) as usize];
                for ly in 0..TILE_DIM {
                    let py = ty * TILE_DIM + ly;
                    if py >= self.height {
                        break;
                    }
                    for lx in 0..TILE_DIM {
                        let px = tx * TILE_DIM + lx;
                        if px >= self.width {
                            break;
                        }
                        let bit = ly * TILE_DIM + lx;
                        let z = if ((tile.mask >> bit) & 1) == 1 {
                            tile.z1_max
                        } else {
                            tile.z0_max
                        };
                        out[(py * self.width + px) as usize] = z;
                    }
                }
            }
        }
        out
    }
}

#[inline]
fn tile_rect_mask(lx0: u32, ly0: u32, lx1: u32, ly1: u32) -> u64 {
    let w = (lx1 - lx0 + 1).min(8);
    let row_bits: u64 = ((1_u64 << w) - 1) << lx0;
    let mut mask = 0_u64;
    for ly in ly0..=ly1 {
        mask |= row_bits << (ly * TILE_DIM);
    }
    mask
}

fn clip_polygon_near(poly: &mut [Vec4; 8], count: usize) -> usize {
    let mut tmp = [Vec4::ZERO; 8];
    let mut out_len = 0usize;
    if count == 0 {
        return 0;
    }

    let mut prev = poly[count - 1];
    let mut prev_dist = prev.z; // clip.z >= 0.0
    for &cur in &poly[..count] {
        let cur_dist = cur.z;
        let cur_in = cur_dist >= 0.0 && cur.w >= 1e-5;
        let prev_in = prev_dist >= 0.0 && prev.w >= 1e-5;

        if cur_in != prev_in {
            let denom = prev_dist - cur_dist;
            let t = if denom.abs() > 1e-7 {
                (prev_dist / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            if out_len < 8 {
                tmp[out_len] = prev.lerp(cur, t);
                tmp[out_len].w = tmp[out_len].w.max(1e-5);
                out_len += 1;
            }
        }
        if cur_in && out_len < 8 {
            tmp[out_len] = cur;
            out_len += 1;
        }
        prev = cur;
        prev_dist = cur_dist;
    }

    poly[..out_len].copy_from_slice(&tmp[..out_len]);
    out_len
}

fn ear_clip_triangulate(pts: &[Vec2]) -> Vec<u32> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    // Compute signed area to orient CCW
    let mut area = 0.0_f32;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area += a.x * b.y - b.x * a.y;
    }
    let mut remaining: Vec<u32> = if area >= 0.0 {
        (0..n as u32).collect()
    } else {
        (0..n as u32).rev().collect()
    };

    let cross2 = |a: Vec2, b: Vec2, c: Vec2| -> f32 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    };
    let point_in_tri = |p: Vec2, a: Vec2, b: Vec2, c: Vec2| -> bool {
        let c1 = cross2(a, b, p);
        let c2 = cross2(b, c, p);
        let c3 = cross2(c, a, p);
        c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6
    };

    let mut indices = Vec::with_capacity((n - 2) * 3);
    let mut guard = n * n;
    while remaining.len() > 3 && guard > 0 {
        guard -= 1;
        let len = remaining.len();
        let mut clipped = false;
        for i in 0..len {
            let i_prev = remaining[(i + len - 1) % len];
            let i_cur = remaining[i];
            let i_next = remaining[(i + 1) % len];
            let a = pts[i_prev as usize];
            let b = pts[i_cur as usize];
            let c = pts[i_next as usize];
            if cross2(a, b, c) <= 1e-6 {
                continue;
            }
            let mut empty = true;
            for (k, &idx_k) in remaining.iter().enumerate() {
                if k == (i + len - 1) % len || k == i || k == (i + 1) % len {
                    continue;
                }
                if point_in_tri(pts[idx_k as usize], a, b, c) {
                    empty = false;
                    break;
                }
            }
            if empty {
                indices.extend_from_slice(&[i_prev, i_cur, i_next]);
                remaining.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if remaining.len() == 3 {
        indices.extend_from_slice(&[remaining[0], remaining[1], remaining[2]]);
    }
    indices
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PerspectiveCamera3D;

    #[test]
    fn all_five_occluder3d_variants_build_valid_meshes() {
        let b = Occluder3D::Box(BoxOccluder3D::new(Vec3::new(4.0, 3.0, 1.0))).to_mesh();
        assert_eq!(b.vertices.len(), 8);
        assert_eq!(b.indices.len(), 36);

        let s = Occluder3D::Sphere(SphereOccluder3D::new(2.0)).to_mesh();
        assert!(!s.indices.is_empty());
        assert!(s.vertices.iter().all(|v| v.length() <= 2.0 + 1e-4));

        let q = Occluder3D::Quad(QuadOccluder3D::new(Vec2::new(6.0, 4.0))).to_mesh();
        assert_eq!(q.vertices.len(), 4);
        assert_eq!(q.indices.len(), 6);

        // Concave L-shaped polygon
        let poly = PolygonOccluder3D::new(vec![
            Vec2::new(-2.0, -2.0),
            Vec2::new(2.0, -2.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 2.0),
            Vec2::new(-2.0, 2.0),
        ]);
        let pm = Occluder3D::Polygon(poly).to_mesh();
        assert_eq!(pm.indices.len(), 12); // 6-gon = 4 tris

        let arr = ArrayOccluder3D::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![0, 1, 2], true);
        let am = Occluder3D::Array(arr).to_mesh();
        assert_eq!(am.indices.len(), 3);
    }

    #[test]
    fn masked_occlusion_rasterizer_culls_hidden_and_keeps_visible_with_frustum() {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 10.0), 60.0, 1.0);
        cam.near = 0.2;
        cam.far = 200.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let vp = cam.view_projection_matrix();
        let frustum = Frustum::from_view_projection(&vp);

        let mut rast = MaskedOcclusionRasterizer::new(128, 128);
        let occluders = vec![
            // Solid wall at z = 2.0 covering x in [-4.0, +1.0], y in [-4.0, +4.0]
            OccluderInstance3D::new(
                Occluder3D::Box(BoxOccluder3D::new(Vec3::new(5.0, 8.0, 0.5))),
                Mat4::from_translation(Vec3::new(-1.5, 0.0, 2.0)),
            ),
            // Inscribed sphere occluder at (3.2, 0.0, 2.0) radius 1.2 (spans x in [2.0, 4.4], y in [-1.2, 1.2])
            OccluderInstance3D::new(
                Occluder3D::Sphere(SphereOccluder3D::new(1.2)),
                Mat4::from_translation(Vec3::new(3.2, 0.0, 2.0)),
            ),
        ];
        rast.rasterize_occluders(&occluders, vp);

        let aabbs_min = vec![
            // 0: In front of wall -> VISIBLE
            Vec3::new(-1.5, -0.5, 4.0),
            // 1: Strictly behind wall (projects to x in [-0.75, -0.25] at z=2) -> OCCLUDED
            Vec3::new(-1.5, -0.5, -8.0),
            // 2: Unobstructed gap (projects to x in [1.6, 1.9], y in [1.0, 1.3] at z=2) -> VISIBLE
            Vec3::new(3.2, 2.0, -6.0),
            // 3: Behind camera -> FRUSTUM CULLED
            Vec3::new(-1.0, -1.0, 15.0),
            // 4: Dead-center behind sphere along ray (3.2, 0, -8) at z=-2 (projects to x=3.2, y=0 at z=2) -> OCCLUDED
            Vec3::new(4.6, -0.2, -2.2),
        ];
        let aabbs_max = vec![
            Vec3::new(-0.5, 0.5, 5.0),
            Vec3::new(-0.5, 0.5, -7.0),
            Vec3::new(3.8, 2.6, -5.0),
            Vec3::new(1.0, 1.0, 18.0),
            Vec3::new(5.0, 0.2, -1.8),
        ];

        let mut visible = Vec::new();
        let stats = rast.cull_aabbs_frustum_and_occlusion(
            &frustum,
            &aabbs_min,
            &aabbs_max,
            vp,
            &mut visible,
        );
        assert_eq!(visible, vec![0, 2], "stats={stats:?}");
        assert_eq!(stats.frustum_culled, 1);
        assert_eq!(stats.occlusion_culled, 2);
        assert_eq!(stats.visible_count, 2);

        let depth = rast.to_depth_buffer();
        assert!(depth.iter().any(|&z| z < 0.99));

        // Cross-check conservative occlusion parity with `meshlet::HiZPyramid`
        let hiz = crate::meshlet::HiZPyramid::build_from_depth(&depth, 128, 128);
        assert!(!hiz.is_aabb_occluded(aabbs_min[0], aabbs_max[0], vp));
        assert!(hiz.is_aabb_occluded(aabbs_min[1], aabbs_max[1], vp));
        assert!(!hiz.is_aabb_occluded(aabbs_min[2], aabbs_max[2], vp));
        assert!(hiz.is_aabb_occluded(aabbs_min[4], aabbs_max[4], vp));
    }

    #[test]
    fn near_plane_clipping_keeps_spanning_quad_occluder_conservative() {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 2.0), 60.0, 1.0);
        cam.near = 0.5;
        cam.far = 100.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let vp = cam.view_projection_matrix();

        let mut rast = MaskedOcclusionRasterizer::new(64, 64);
        // Huge quad spanning across the camera's near plane along X-Z (at y = 0, wait: along X=0 wall!)
        // Place a quad rotated in YZ at x = 0 spanning z from +5 (behind cam) to -10 (in front)
        let wall_rot = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let occ = OccluderInstance3D::new(
            Occluder3D::Quad(QuadOccluder3D::new(Vec2::new(16.0, 8.0))),
            Mat4::from_translation(Vec3::new(-0.5, 0.0, 0.0)) * wall_rot,
        );
        rast.rasterize_occluders(&[occ], vp);
        let depth = rast.to_depth_buffer();
        assert!(
            depth.iter().any(|&z| z < 0.95),
            "near-plane clipped quad occluder must still rasterize foreground pixels"
        );
    }

    #[test]
    fn polygon_and_array_occluders_rasterize_conservatively() {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 8.0), 60.0, 1.0);
        cam.near = 0.2;
        cam.far = 100.0;
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let vp = cam.view_projection_matrix();

        let mut rast = MaskedOcclusionRasterizer::new(64, 64);
        // L-shaped concave polygon blocking left & bottom, open top-right quadrant
        let poly = Occluder3D::Polygon(PolygonOccluder3D::new(vec![
            Vec2::new(-3.0, -3.0),
            Vec2::new(3.0, -3.0),
            Vec2::new(3.0, 0.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 3.0),
            Vec2::new(-3.0, 3.0),
        ]));
        // Small custom array triangle at (+2.5, +2.5, 2.0)
        let arr = Occluder3D::Array(ArrayOccluder3D::new(
            vec![
                Vec3::new(0.5, 0.5, 0.0),
                Vec3::new(3.0, 0.5, 0.0),
                Vec3::new(0.5, 3.0, 0.0),
            ],
            vec![0, 1, 2],
            true,
        ));
        rast.rasterize_occluders(
            &[
                OccluderInstance3D::new(poly, Mat4::from_translation(Vec3::new(0.0, 0.0, 2.0))),
                OccluderInstance3D::new(arr, Mat4::from_translation(Vec3::new(0.0, 0.0, 2.0))),
            ],
            vp,
        );

        // Behind filled bottom-left of L-polygon -> occluded
        assert!(rast.is_aabb_occluded(
            Vec3::new(-1.5, -1.5, -4.0),
            Vec3::new(-0.5, -0.5, -3.0),
            vp
        ));
        // Behind array triangle in top-right -> occluded
        assert!(rast.is_aabb_occluded(Vec3::new(1.5, 1.5, -2.0), Vec3::new(2.0, 2.0, -1.5), vp));
        // Outside both occluders at top-right far corner -> visible
        assert!(!rast.is_aabb_occluded(Vec3::new(3.5, 3.5, -2.0), Vec3::new(4.2, 4.2, -1.5), vp));
    }
}
