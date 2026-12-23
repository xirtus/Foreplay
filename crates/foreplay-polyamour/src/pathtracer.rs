// SPDX-License-Identifier: MPL-2.0
//! Reference-Grade Deterministic Path Tracer (`foreplay-polyamour::pathtracer`).
//!
//! Features:
//! - Binned Surface Area Heuristic (SAH) flat BVH with `O(N)` bottom-up refit & geometry-fingerprint caching
//!   so interactive camera orbits reuse the BVH with zero rebuilds.
//! - Microfacet GGX (Heitz VNDF importance sampling) + Diffuse + Dielectric Glass Transmittance (Fresnel + TIR + rough microfacet refraction).
//! - Hero-Wavelength Spectral Sampling (400–700 nm CIE 1931 XYZ -> linear Rec.709 RGB) with Cauchy glass dispersion.
//! - Next Event Estimation (NEE) for analytical sun cone + area-weighted emissive mesh triangles with Veach Power-Heuristic MIS ($\beta = 2$).
//! - Multi-pass edge-preserving à-trous wavelet denoiser operating in linear HDR radiance.
//! - Linear HDR float output (`bake_pathtraced_hdr_f32`) and AgX / Standard sRGB tonemapped RGBA8 output (`bake_pathtraced_rgba8`).

use crate::mesh::TriangulatedMesh;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Color view transform applied to linear radiance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ViewTransform {
    /// Blender 4+ AgX filmic tone curve with highlight desaturation and gamut compression.
    #[default]
    AgX,
    /// Standard linear to gamma 2.2 / sRGB curve with Reinhard tonemapping.
    StandardSrgb,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PathTracerEnvironment {
    #[default]
    Sky,
    /// Neutral studio sweep and broad key, fill, and rim reflection lobes.
    Studio,
}

/// Camera description for path tracing.
#[derive(Clone, Debug, PartialEq)]
pub struct PathTracerCamera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_degrees: f32,
}

impl Default for PathTracerCamera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0.0, 2.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_degrees: 60.0,
        }
    }
}

/// Legacy simple material properties used by [`PathTracerConfig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathTracerMaterial {
    pub base_color: Vec3,
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for PathTracerMaterial {
    fn default() -> Self {
        Self {
            base_color: Vec3::splat(0.8),
            metallic: 0.0,
            roughness: 0.5,
        }
    }
}

/// Extended physically-based material supporting emissives, dielectric glass transmittance,
/// and Cauchy spectral dispersion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathTracerPbrMaterial {
    pub base_color: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: Vec3,
    pub emissive_strength: f32,
    /// Dielectric transmission weight in `[0.0, 1.0]`.
    pub transmission: f32,
    /// Index of refraction at 550 nm (e.g. `1.5` for crown glass, `1.333` for water).
    pub ior: f32,
    /// Cauchy dispersion coefficient $B$ in $\mu\text{m}^2$ (e.g. `0.004` crown, `0.015` flint, `0.0` off).
    pub spectral_dispersion: f32,
    /// Treat glass as a thin sheet without internal total internal reflection trapping.
    pub thin_walled: bool,
}

impl Default for PathTracerPbrMaterial {
    fn default() -> Self {
        Self {
            base_color: Vec3::splat(0.8),
            metallic: 0.0,
            roughness: 0.4,
            emissive: Vec3::ZERO,
            emissive_strength: 0.0,
            transmission: 0.0,
            ior: 1.5,
            spectral_dispersion: 0.0,
            thin_walled: false,
        }
    }
}

impl From<PathTracerMaterial> for PathTracerPbrMaterial {
    fn from(m: PathTracerMaterial) -> Self {
        Self {
            base_color: m.base_color,
            metallic: m.metallic,
            roughness: m.roughness,
            ..Default::default()
        }
    }
}

impl PathTracerPbrMaterial {
    /// Constructs an emissive area light material.
    #[must_use]
    pub const fn emissive(color: Vec3, strength: f32) -> Self {
        Self {
            base_color: Vec3::ZERO,
            metallic: 0.0,
            roughness: 1.0,
            emissive: color,
            emissive_strength: strength,
            transmission: 0.0,
            ior: 1.5,
            spectral_dispersion: 0.0,
            thin_walled: false,
        }
    }

    /// Constructs a refractive dielectric glass material with optional Cauchy dispersion.
    #[must_use]
    pub const fn glass(base_color: Vec3, ior: f32, roughness: f32, dispersion: f32) -> Self {
        Self {
            base_color,
            metallic: 0.0,
            roughness,
            emissive: Vec3::ZERO,
            emissive_strength: 0.0,
            transmission: 1.0,
            ior,
            spectral_dispersion: dispersion,
            thin_walled: false,
        }
    }
}

/// Analytical directional sun/key light with finite angular radius for soft shadows + MIS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathTracerDirectionalLight {
    /// Unit vector pointing *toward* the light source.
    pub direction: Vec3,
    /// Linear HDR radiance of the solar disk.
    pub radiance: Vec3,
    /// Angular half-cone radius in radians (e.g. `0.025` rad for soft studio sun).
    pub angular_radius_rad: f32,
    pub enabled: bool,
}

impl Default for PathTracerDirectionalLight {
    fn default() -> Self {
        Self {
            direction: Vec3::new(0.45, 0.80, 0.40).normalize(),
            radiance: Vec3::new(18.0, 16.5, 14.0),
            angular_radius_rad: 0.035,
            enabled: true,
        }
    }
}

/// Full scene & integrator settings for reference-grade path tracing.
#[derive(Clone, Debug, PartialEq)]
pub struct PathTracerSceneSettings {
    /// Material palette indexed by triangle `material_slot`.
    pub materials: Vec<PathTracerPbrMaterial>,
    /// Fallback material when `material_slot` exceeds `materials.len()`.
    pub fallback_material: PathTracerPbrMaterial,
    /// Optional homogeneous dielectric volumes indexed by the same material slots.
    /// Intended for closed objects with nonintersecting interiors.
    pub volumes: Vec<Option<PathTracerVolume>>,
    pub environment: PathTracerEnvironment,
    /// Analytical soft sun light sampled via NEE + MIS.
    pub sun_light: PathTracerDirectionalLight,
    /// Procedural sky dome multiplier.
    pub sky_intensity: f32,
    /// Windows and other openings to aim at when lighting an interior. They only guide the
    /// sampling: the picture converges to the same result without them, just slower.
    pub portals: Vec<PathTracerPortal>,
    /// Bright spots inside, such as sun on the floor, that bounces aim at along with the portals.
    pub glows: Vec<PathTracerPortal>,
    /// Most light one bounced ray may bring to a pixel. Lower values trade a little lost light
    /// for far fewer bright specks; infinite by default.
    pub indirect_clamp: f32,
    /// Lower-hemisphere ground bounce albedo.
    pub ground_color: Vec3,
    /// Exposure compensation in EV stops applied during tonemapping (`0.0` = neutral).
    pub exposure_ev: f32,
    /// Enable hero-wavelength spectral sampling (400–700 nm).
    pub enable_spectral_hero_wavelength: bool,
    /// Enable Next Event Estimation + Veach power-heuristic Multiple Importance Sampling.
    pub enable_nee_mis: bool,
    /// Number of à-trous wavelet denoising passes when `enable_denoiser` is true.
    pub denoiser_iterations: u32,
}

impl Default for PathTracerSceneSettings {
    fn default() -> Self {
        Self {
            materials: Vec::new(),
            fallback_material: PathTracerPbrMaterial::default(),
            volumes: Vec::new(),
            environment: PathTracerEnvironment::Sky,
            sun_light: PathTracerDirectionalLight::default(),
            sky_intensity: 1.15,
            portals: Vec::new(),
            glows: Vec::new(),
            indirect_clamp: f32::INFINITY,
            ground_color: Vec3::new(0.14, 0.13, 0.12),
            exposure_ev: 0.0,
            enable_spectral_hero_wavelength: false,
            enable_nee_mis: true,
            denoiser_iterations: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathTracerVolume {
    pub attenuation_color: Vec3,
    pub attenuation_distance_m: f32,
}

impl PathTracerVolume {
    #[must_use]
    pub fn transmittance(self, distance_m: f32) -> Vec3 {
        self.attenuation_color
            .clamp(Vec3::ZERO, Vec3::ONE)
            .powf(distance_m.max(0.0) / self.attenuation_distance_m.max(1e-6))
    }
}

#[cfg(test)]
#[test]
fn rockforge_volumetric_attenuation_uses_the_distance_travelled_inside_the_gem() {
    let volume = PathTracerVolume {
        attenuation_color: Vec3::new(0.9, 0.4, 0.2),
        attenuation_distance_m: 0.03125,
    };
    let through = volume.transmittance(0.0625);
    assert!((through - volume.attenuation_color * volume.attenuation_color).length() < 1e-6);
    assert_eq!(volume.transmittance(0.0), Vec3::ONE);
}

impl PathTracerSceneSettings {
    /// Build scene settings from a legacy [`PathTracerConfig`].
    #[must_use]
    pub fn from_config(config: &PathTracerConfig) -> Self {
        Self {
            fallback_material: PathTracerPbrMaterial::from(config.default_material),
            ..Default::default()
        }
    }

    #[inline]
    fn material_for_slot(&self, slot: u16) -> &PathTracerPbrMaterial {
        self.materials
            .get(slot as usize)
            .unwrap_or(&self.fallback_material)
    }
}

/// Configuration options for baking path-traced images.
#[derive(Clone, Debug, PartialEq)]
pub struct PathTracerConfig {
    pub width: u32,
    pub height: u32,
    pub samples_per_pixel: u32,
    pub max_bounces: u32,
    pub seed: u64,
    pub enable_denoiser: bool,
    pub view_transform: ViewTransform,
    pub camera: PathTracerCamera,
    pub default_material: PathTracerMaterial,
}

impl Default for PathTracerConfig {
    fn default() -> Self {
        Self {
            width: 128,
            height: 128,
            samples_per_pixel: 16,
            max_bounces: 4,
            seed: 0x1337_c0de,
            enable_denoiser: true,
            view_transform: ViewTransform::AgX,
            camera: PathTracerCamera::default(),
            default_material: PathTracerMaterial::default(),
        }
    }
}

/// Outcome returned by [`SahBvh::build_or_refit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BvhUpdateOutcome {
    /// Geometry fingerprint was unchanged; existing BVH reused in `O(1)`.
    Reused,
    /// Mesh topology matched; vertices & AABBs refitted bottom-up without SAH rebuild.
    Refitted,
    /// Topology or triangle count changed; full binned SAH BVH rebuilt.
    Rebuilt,
}

/// Ray in 3D space.
#[derive(Clone, Copy, Debug)]
struct Ray {
    origin: Vec3,
    dir: Vec3,
}

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    #[inline]
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    #[inline]
    fn enclose_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    fn surface_area(&self) -> f32 {
        let e = (self.max - self.min).max(Vec3::ZERO);
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    #[inline]
    fn intersect_t(&self, ray: &Ray, inv_dir: Vec3, t_min: f32, t_max: f32) -> Option<f32> {
        let t0 = (self.min - ray.origin) * inv_dir;
        let t1 = (self.max - ray.origin) * inv_dir;
        let t_smaller = t0.min(t1);
        let t_larger = t0.max(t1);
        let enter = t_min.max(t_smaller.x.max(t_smaller.y.max(t_smaller.z)));
        let exit = t_max.min(t_larger.x.min(t_larger.y.min(t_larger.z)));
        if enter <= exit { Some(enter) } else { None }
    }
}

/// Triangle representation with precomputed normals, geometric normal, area, and source indices.
#[derive(Clone, Debug)]
struct TriPrimitive {
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    geom_normal: Vec3,
    area: f32,
    centroid: Vec3,
    bbox: Aabb,
    material_slot: u16,
    /// Original vertex indices `(i0, i1, i2)` in source `TriangulatedMesh` for fast refit.
    src_indices: [u32; 3],
    /// Original triangle index in source `TriangulatedMesh`.
    src_tri_idx: u32,
}

impl TriPrimitive {
    #[allow(clippy::too_many_arguments)]
    fn from_vertices(
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        n0: Vec3,
        n1: Vec3,
        n2: Vec3,
        material_slot: u16,
        src_indices: [u32; 3],
        src_tri_idx: u32,
    ) -> Self {
        let mut bbox = Aabb::empty();
        bbox.enclose_point(p0);
        bbox.enclose_point(p1);
        bbox.enclose_point(p2);
        let cross = (p1 - p0).cross(p2 - p0);
        let cross_len = cross.length();
        let area = 0.5 * cross_len;
        let geom_normal = if cross_len > 1e-8 {
            cross / cross_len
        } else {
            Vec3::Y
        };
        let centroid = (p0 + p1 + p2) * (1.0 / 3.0);
        Self {
            p0,
            p1,
            p2,
            n0,
            n1,
            n2,
            geom_normal,
            area,
            centroid,
            bbox,
            material_slot,
            src_indices,
            src_tri_idx,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn refresh_geometry(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        n0: Vec3,
        n1: Vec3,
        n2: Vec3,
        slot: u16,
    ) {
        self.p0 = p0;
        self.p1 = p1;
        self.p2 = p2;
        self.n0 = n0;
        self.n1 = n1;
        self.n2 = n2;
        self.material_slot = slot;
        let mut bbox = Aabb::empty();
        bbox.enclose_point(p0);
        bbox.enclose_point(p1);
        bbox.enclose_point(p2);
        self.bbox = bbox;
        let cross = (p1 - p0).cross(p2 - p0);
        let cross_len = cross.length();
        self.area = 0.5 * cross_len;
        self.geom_normal = if cross_len > 1e-8 {
            cross / cross_len
        } else {
            Vec3::Y
        };
        self.centroid = (p0 + p1 + p2) * (1.0 / 3.0);
    }

    #[inline]
    fn intersect(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<HitRecord> {
        let edge1 = self.p1 - self.p0;
        let edge2 = self.p2 - self.p0;
        let h = ray.dir.cross(edge2);
        let a = edge1.dot(h);

        if a.abs() < 1e-8 {
            return None;
        }

        let f = 1.0 / a;
        let s = ray.origin - self.p0;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            return None;
        }

        let q = s.cross(edge1);
        let v = f * ray.dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            return None;
        }

        let t = f * edge2.dot(q);
        if t >= t_min && t <= t_max {
            let w = 1.0 - u - v;
            let mut interp_n = self.n0 * w + self.n1 * u + self.n2 * v;
            if interp_n.length_squared() < 1e-8 {
                interp_n = self.geom_normal;
            } else {
                interp_n = interp_n.normalize();
            }
            let front_face = self.geom_normal.dot(ray.dir) < 0.0;
            let geom_n = if front_face {
                self.geom_normal
            } else {
                -self.geom_normal
            };
            let shading_n = if interp_n.dot(geom_n) < 0.0 {
                -interp_n
            } else {
                interp_n
            };
            Some(HitRecord {
                t,
                shading_normal: shading_n,
                geom_normal: geom_n,
                front_face,
                material_slot: self.material_slot,
                tri_idx: 0,
                barycentric: [w, u, v],
            })
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
struct HitRecord {
    t: f32,
    shading_normal: Vec3,
    geom_normal: Vec3,
    front_face: bool,
    material_slot: u16,
    tri_idx: usize,
    barycentric: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct PathTracerSurfaceHit {
    pub triangle: usize,
    pub barycentric: [f32; 3],
    pub position: Vec3,
    pub normal: Vec3,
    /// 0 where the camera looks, higher after each reflection: fine detail is wasted there.
    pub bounce: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct PathTracerSurfaceSample {
    pub base_color: Vec3,
    pub roughness: f32,
    pub normal: Vec3,
}

pub type PathTracerSurfaceSampler<'a> =
    &'a (dyn Fn(PathTracerSurfaceHit) -> Option<PathTracerSurfaceSample> + Sync);

/// Flat pre-order BVH node allowing ordered traversal and `O(N)` bottom-up refit.
#[derive(Clone, Debug)]
struct FlatBvhNode {
    bbox: Aabb,
    /// If `tri_count > 0`, leaf range `[tri_offset .. tri_offset + tri_count]`.
    /// Otherwise, `left_child = tri_offset`, `right_child = right_child`.
    left_or_offset: u32,
    right_child: u32,
    tri_count: u32,
}

/// Read-only view of one BVH node, for structures that attach data to the node layout.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BvhNodeView {
    Leaf { first: u32, count: u32 },
    Inner { left: u32, right: u32 },
}

/// Surface Area Heuristic (SAH) Flat BVH Acceleration Structure with Refit & Caching.
#[derive(Clone, Debug, Default)]
pub struct SahBvh {
    nodes: Vec<FlatBvhNode>,
    tris: Vec<TriPrimitive>,
    topology_hash: u64,
    geometry_hash: u64,
}

const SAH_BINS: usize = 12;

fn fnv1a_step(mut h: u64, word: u64) -> u64 {
    h ^= word;
    h.wrapping_mul(0x0000_0100_0000_01b3)
}

impl SahBvh {
    /// Computes a deterministic 64-bit FNV-1a fingerprint of mesh topology (vertex count + index buffer).
    #[must_use]
    pub fn topology_fingerprint(mesh: &TriangulatedMesh) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h = fnv1a_step(h, mesh.positions.len() as u64);
        h = fnv1a_step(h, mesh.indices.len() as u64);
        for &idx in &mesh.indices {
            h = fnv1a_step(h, u64::from(idx));
        }
        h
    }

    /// Computes a deterministic 64-bit FNV-1a fingerprint of mesh positions, normals, indices, and material slots.
    #[must_use]
    pub fn geometry_fingerprint(mesh: &TriangulatedMesh) -> u64 {
        let mut h = Self::topology_fingerprint(mesh);
        for p in &mesh.positions {
            h = fnv1a_step(h, u64::from(p.x.to_bits()));
            h = fnv1a_step(h, u64::from(p.y.to_bits()));
            h = fnv1a_step(h, u64::from(p.z.to_bits()));
        }
        for n in &mesh.normals {
            h = fnv1a_step(h, u64::from(n.x.to_bits()));
            h = fnv1a_step(h, u64::from(n.y.to_bits()));
            h = fnv1a_step(h, u64::from(n.z.to_bits()));
        }
        for &s in &mesh.material_slots {
            h = fnv1a_step(h, u64::from(s));
        }
        h
    }

    /// Builds a binned-SAH BVH over `mesh`.
    #[must_use]
    pub fn build(mesh: &TriangulatedMesh) -> Self {
        let num_tris = mesh.indices.len() / 3;
        let mut raw_tris = Vec::with_capacity(num_tris);

        for t in 0..num_tris {
            let i0 = mesh.indices[t * 3] as usize;
            let i1 = mesh.indices[t * 3 + 1] as usize;
            let i2 = mesh.indices[t * 3 + 2] as usize;
            if i0 >= mesh.positions.len()
                || i1 >= mesh.positions.len()
                || i2 >= mesh.positions.len()
            {
                continue;
            }
            let p0 = mesh.positions[i0];
            let p1 = mesh.positions[i1];
            let p2 = mesh.positions[i2];
            let n0 = mesh.normals.get(i0).copied().unwrap_or(Vec3::Y);
            let n1 = mesh.normals.get(i1).copied().unwrap_or(Vec3::Y);
            let n2 = mesh.normals.get(i2).copied().unwrap_or(Vec3::Y);
            let slot = Self::resolve_tri_slot(mesh, t, i0);
            raw_tris.push(TriPrimitive::from_vertices(
                p0,
                p1,
                p2,
                n0,
                n1,
                n2,
                slot,
                [i0 as u32, i1 as u32, i2 as u32],
                t as u32,
            ));
        }

        let topology_hash = Self::topology_fingerprint(mesh);
        let geometry_hash = Self::geometry_fingerprint(mesh);

        if raw_tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris: Vec::new(),
                topology_hash,
                geometry_hash,
            };
        }

        let mut indices: Vec<usize> = (0..raw_tris.len()).collect();
        let mut nodes = Vec::with_capacity(raw_tris.len() * 2);
        let mut ordered_tris = Vec::with_capacity(raw_tris.len());
        Self::build_sah_recursive(&raw_tris, &mut indices, &mut nodes, &mut ordered_tris, 0);

        Self {
            nodes,
            tris: ordered_tris,
            topology_hash,
            geometry_hash,
        }
    }

    #[inline]
    fn resolve_tri_slot(mesh: &TriangulatedMesh, tri_idx: usize, v0_idx: usize) -> u16 {
        let num_tris = mesh.indices.len() / 3;
        if mesh.material_slots.len() == num_tris {
            mesh.material_slots[tri_idx]
        } else if tri_idx * 3 < mesh.material_slots.len() {
            mesh.material_slots[tri_idx * 3]
        } else {
            mesh.material_slots.get(v0_idx).copied().unwrap_or(0)
        }
    }

    fn build_sah_recursive(
        raw_tris: &[TriPrimitive],
        indices: &mut [usize],
        nodes: &mut Vec<FlatBvhNode>,
        ordered_tris: &mut Vec<TriPrimitive>,
        depth: usize,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        nodes.push(FlatBvhNode {
            bbox: Aabb::empty(),
            left_or_offset: 0,
            right_child: 0,
            tri_count: 0,
        });

        let mut bbox = Aabb::empty();
        let mut centroid_box = Aabb::empty();
        for &i in indices.iter() {
            bbox = bbox.union(&raw_tris[i].bbox);
            centroid_box.enclose_point(raw_tris[i].centroid);
        }

        if indices.len() <= 4 || depth >= 28 {
            let offset = ordered_tris.len() as u32;
            for &i in indices.iter() {
                ordered_tris.push(raw_tris[i].clone());
            }
            nodes[node_idx as usize] = FlatBvhNode {
                bbox,
                left_or_offset: offset,
                right_child: 0,
                tri_count: indices.len() as u32,
            };
            return node_idx;
        }

        let parent_sa = bbox.surface_area().max(1e-8);
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;
        let mut found_sah_split = false;

        let extent = centroid_box.max - centroid_box.min;
        for axis in 0..3 {
            if extent[axis] < 1e-6 {
                continue;
            }
            let mut bin_bounds = [Aabb::empty(); SAH_BINS];
            let mut bin_counts = [0usize; SAH_BINS];
            let scale = (SAH_BINS as f32) / extent[axis];

            for &i in indices.iter() {
                let b = (((raw_tris[i].centroid[axis] - centroid_box.min[axis]) * scale) as usize)
                    .min(SAH_BINS - 1);
                bin_counts[b] += 1;
                bin_bounds[b] = bin_bounds[b].union(&raw_tris[i].bbox);
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_count = [0usize; SAH_BINS - 1];
            let mut acc_box = Aabb::empty();
            let mut acc_cnt = 0usize;
            for s in 0..(SAH_BINS - 1) {
                acc_box = acc_box.union(&bin_bounds[s]);
                acc_cnt += bin_counts[s];
                left_area[s] = acc_box.surface_area();
                left_count[s] = acc_cnt;
            }

            let mut right_acc_box = Aabb::empty();
            let mut right_acc_cnt = 0usize;
            for s in (0..(SAH_BINS - 1)).rev() {
                right_acc_box = right_acc_box.union(&bin_bounds[s + 1]);
                right_acc_cnt += bin_counts[s + 1];
                if left_count[s] == 0 || right_acc_cnt == 0 {
                    continue;
                }
                let cost = 0.125
                    + (left_area[s] * (left_count[s] as f32)
                        + right_acc_box.surface_area() * (right_acc_cnt as f32))
                        / parent_sa;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos =
                        centroid_box.min[axis] + ((s + 1) as f32 / SAH_BINS as f32) * extent[axis];
                    found_sah_split = true;
                }
            }
        }

        let mid = if found_sah_split {
            let mut i = 0usize;
            let mut j = indices.len();
            while i < j {
                if raw_tris[indices[i]].centroid[best_axis] < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    indices.swap(i, j);
                }
            }
            if i == 0 || i == indices.len() {
                indices.len() / 2
            } else {
                i
            }
        } else {
            let axis = if extent.x > extent.y && extent.x > extent.z {
                0
            } else if extent.y > extent.z {
                1
            } else {
                2
            };
            indices.sort_by(|&a, &b| {
                raw_tris[a].centroid[axis]
                    .partial_cmp(&raw_tris[b].centroid[axis])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            indices.len() / 2
        };

        let (left_indices, right_indices) = indices.split_at_mut(mid);
        let left_child =
            Self::build_sah_recursive(raw_tris, left_indices, nodes, ordered_tris, depth + 1);
        let right_child =
            Self::build_sah_recursive(raw_tris, right_indices, nodes, ordered_tris, depth + 1);

        nodes[node_idx as usize] = FlatBvhNode {
            bbox,
            left_or_offset: left_child,
            right_child,
            tri_count: 0,
        };
        node_idx
    }

    /// Refits existing BVH AABBs bottom-up without rebuilding topology when vertex positions deform.
    ///
    /// Returns `false` if mesh topology changed and a full [`Self::build`] is required.
    pub fn refit(&mut self, mesh: &TriangulatedMesh) -> bool {
        let topo = Self::topology_fingerprint(mesh);
        if topo != self.topology_hash {
            return false;
        }
        let geom = Self::geometry_fingerprint(mesh);
        if geom == self.geometry_hash {
            return true;
        }

        for tri in &mut self.tris {
            let [i0, i1, i2] = tri.src_indices;
            let i0u = i0 as usize;
            let i1u = i1 as usize;
            let i2u = i2 as usize;
            if i0u >= mesh.positions.len()
                || i1u >= mesh.positions.len()
                || i2u >= mesh.positions.len()
            {
                return false;
            }
            let p0 = mesh.positions[i0u];
            let p1 = mesh.positions[i1u];
            let p2 = mesh.positions[i2u];
            let n0 = mesh.normals.get(i0u).copied().unwrap_or(Vec3::Y);
            let n1 = mesh.normals.get(i1u).copied().unwrap_or(Vec3::Y);
            let n2 = mesh.normals.get(i2u).copied().unwrap_or(Vec3::Y);
            let slot = Self::resolve_tri_slot(mesh, tri.src_tri_idx as usize, i0u);
            tri.refresh_geometry(p0, p1, p2, n0, n1, n2, slot);
        }

        // Pre-order node allocation guarantees children have strictly larger indices than parents.
        for idx in (0..self.nodes.len()).rev() {
            let node = &self.nodes[idx];
            if node.tri_count > 0 {
                let start = node.left_or_offset as usize;
                let end = start + node.tri_count as usize;
                let mut bbox = Aabb::empty();
                for tri in &self.tris[start..end] {
                    bbox = bbox.union(&tri.bbox);
                }
                self.nodes[idx].bbox = bbox;
            } else {
                let l_box = self.nodes[node.left_or_offset as usize].bbox;
                let r_box = self.nodes[node.right_child as usize].bbox;
                self.nodes[idx].bbox = l_box.union(&r_box);
            }
        }

        self.geometry_hash = geom;
        true
    }

    /// Reuses the cached BVH if unchanged, refits in-place on deformation, or rebuilds on topology change.
    pub fn build_or_refit(&mut self, mesh: &TriangulatedMesh) -> BvhUpdateOutcome {
        let geom = Self::geometry_fingerprint(mesh);
        if !self.nodes.is_empty() && geom == self.geometry_hash {
            return BvhUpdateOutcome::Reused;
        }
        if !self.nodes.is_empty() && self.refit(mesh) {
            return BvhUpdateOutcome::Refitted;
        }
        *self = Self::build(mesh);
        BvhUpdateOutcome::Rebuilt
    }

    /// Returns stored geometry fingerprint.
    #[must_use]
    pub const fn geometry_hash(&self) -> u64 {
        self.geometry_hash
    }

    /// Returns number of indexed triangles in the BVH.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Returns number of BVH nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns world-space `(min, max)` bounds of the root node.
    #[must_use]
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        if let Some(root) = self.nodes.first() {
            (root.bbox.min.to_array(), root.bbox.max.to_array())
        } else {
            ([0.0; 3], [0.0; 3])
        }
    }

    #[inline]
    fn intersect(&self, ray: &Ray, t_min: f32, mut t_max: f32) -> Option<HitRecord> {
        if self.nodes.is_empty() {
            return None;
        }

        let inv_dir = Vec3::new(
            if ray.dir.x.abs() > 1e-12 {
                1.0 / ray.dir.x
            } else {
                1e12_f32.copysign(ray.dir.x)
            },
            if ray.dir.y.abs() > 1e-12 {
                1.0 / ray.dir.y
            } else {
                1e12_f32.copysign(ray.dir.y)
            },
            if ray.dir.z.abs() > 1e-12 {
                1.0 / ray.dir.z
            } else {
                1e12_f32.copysign(ray.dir.z)
            },
        );

        let mut stack = [0u32; 64];
        self.nodes[0].bbox.intersect_t(ray, inv_dir, t_min, t_max)?;
        stack[0] = 0;
        let mut sp = 1usize;

        let mut best: Option<HitRecord> = None;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp] as usize;
            let node = &self.nodes[node_idx];

            if node.tri_count > 0 {
                let start = node.left_or_offset as usize;
                let end = start + node.tri_count as usize;
                for (local_i, tri) in self.tris[start..end].iter().enumerate() {
                    if let Some(mut hit) = tri.intersect(ray, t_min, t_max) {
                        t_max = hit.t;
                        hit.tri_idx = start + local_i;
                        best = Some(hit);
                    }
                }
            } else {
                let l_idx = node.left_or_offset;
                let r_idx = node.right_child;
                let hit_l = self.nodes[l_idx as usize]
                    .bbox
                    .intersect_t(ray, inv_dir, t_min, t_max);
                let hit_r = self.nodes[r_idx as usize]
                    .bbox
                    .intersect_t(ray, inv_dir, t_min, t_max);
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        if sp + 2 <= stack.len() {
                            // Push farther child first so nearer child is popped first.
                            if tl <= tr {
                                stack[sp] = r_idx;
                                stack[sp + 1] = l_idx;
                            } else {
                                stack[sp] = l_idx;
                                stack[sp + 1] = r_idx;
                            }
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < stack.len() {
                            stack[sp] = l_idx;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < stack.len() {
                            stack[sp] = r_idx;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        best
    }
}

impl SahBvh {
    /// True as soon as any triangle that passes `stops` lies on the ray, in no order: what a
    /// shadow ray needs, without looking for the nearest one.
    fn blocked(&self, ray: &Ray, t_min: f32, t_max: f32, stops: impl Fn(u16) -> bool) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_dir = Vec3::ONE / ray.dir;
        let mut stack = [0u32; 128];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.bbox.intersect_t(ray, inv_dir, t_min, t_max).is_none() {
                continue;
            }
            if node.tri_count > 0 {
                let start = node.left_or_offset as usize;
                let hit = self.tris[start..start + node.tri_count as usize]
                    .iter()
                    .any(|t| stops(t.material_slot) && t.intersect(ray, t_min, t_max).is_some());
                if hit {
                    return true;
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_or_offset;
                stack[sp + 1] = node.right_child;
                sp += 2;
            }
        }
        false
    }
}

/// Public ray hit returned by [`SahBvh::ray_closest`] (used by bakers and wrangle queries).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BvhRayHit {
    /// Ray parameter of the hit.
    pub t: f32,
    /// Triangle index in the source [`TriangulatedMesh`].
    pub triangle: u32,
    /// Barycentric weights `(w0, w1, w2)` of the triangle's source corners.
    pub barycentric: [f32; 3],
    pub position: Vec3,
    /// Winding normal of the triangle (not flipped towards the ray).
    pub geom_normal: Vec3,
    /// Interpolated corner normal (not flipped towards the ray); falls back to `geom_normal`.
    pub shading_normal: Vec3,
    /// True when the ray hit the side the winding normal faces.
    pub front_face: bool,
}

/// Public closest-point result returned by [`SahBvh::closest_point`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BvhPointHit {
    pub distance: f32,
    /// Triangle index in the source [`TriangulatedMesh`].
    pub triangle: u32,
    pub barycentric: [f32; 3],
    pub position: Vec3,
}

/// Closest point on triangle `(a, b, c)` to `p`, returning `(point, barycentric)`.
/// Voronoi-region walk (vertex, edge, face) so the result is exact on edges and corners.
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = va + vb + vc;
    if denom.abs() < 1e-30 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let v = vb / denom;
    let w = vc / denom;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

impl Aabb {
    #[inline]
    fn distance_sq_to(&self, p: Vec3) -> f32 {
        let d = (self.min - p).max(p - self.max).max(Vec3::ZERO);
        d.length_squared()
    }
}

impl SahBvh {
    /// Nodes are stored in pre-order; the leaves below a node cover a contiguous range.
    pub(crate) fn node_view(&self, i: usize) -> BvhNodeView {
        let n = &self.nodes[i];
        if n.tri_count > 0 {
            BvhNodeView::Leaf {
                first: n.left_or_offset,
                count: n.tri_count,
            }
        } else {
            BvhNodeView::Inner {
                left: n.left_or_offset,
                right: n.right_child,
            }
        }
    }

    /// Corners of the `k`-th triangle in leaf order.
    pub(crate) fn leaf_triangle(&self, k: usize) -> [Vec3; 3] {
        let t = &self.tris[k];
        [t.p0, t.p1, t.p2]
    }

    /// Closest hit of the ray `origin + t * dir` with `t` in `[t_min, t_max]`.
    ///
    /// Ties at equal `t` resolve to the lower source triangle index, so the answer does not
    /// depend on traversal order.
    #[must_use]
    pub fn ray_closest(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
    ) -> Option<BvhRayHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let ray = Ray { origin, dir };
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 {
                1.0 / dir.x
            } else {
                1e12_f32.copysign(dir.x)
            },
            if dir.y.abs() > 1e-12 {
                1.0 / dir.y
            } else {
                1e12_f32.copysign(dir.y)
            },
            if dir.z.abs() > 1e-12 {
                1.0 / dir.z
            } else {
                1e12_f32.copysign(dir.z)
            },
        );
        let mut best_t = t_max;
        let mut best: Option<(usize, f32, [f32; 3])> = None;
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            // Slack so a box whose slab test rounds just past `best_t` is still visited: an
            // equal-`t` triangle with a lower index inside it must win the tie.
            let cull_t = best_t + best_t.abs() * 1e-5 + 1e-7;
            if node
                .bbox
                .intersect_t(&ray, inv_dir, t_min, cull_t)
                .is_none()
            {
                continue;
            }
            if node.tri_count > 0 {
                let start = node.left_or_offset as usize;
                for k in start..start + node.tri_count as usize {
                    if let Some(h) = self.tris[k].intersect(&ray, t_min, best_t) {
                        let better = match best {
                            None => true,
                            Some((bk, bt, _)) => {
                                h.t < bt
                                    || (h.t == bt
                                        && self.tris[k].src_tri_idx < self.tris[bk].src_tri_idx)
                            }
                        };
                        if better {
                            best_t = h.t;
                            best = Some((k, h.t, h.barycentric));
                        }
                    }
                }
            } else {
                stack.push(node.right_child);
                stack.push(node.left_or_offset);
            }
        }
        let (k, t, bary) = best?;
        let tri = &self.tris[k];
        let mut sn = tri.n0 * bary[0] + tri.n1 * bary[1] + tri.n2 * bary[2];
        sn = if sn.length_squared() > 1e-12 {
            sn.normalize()
        } else {
            tri.geom_normal
        };
        Some(BvhRayHit {
            t,
            triangle: tri.src_tri_idx,
            barycentric: bary,
            position: tri.p0 * bary[0] + tri.p1 * bary[1] + tri.p2 * bary[2],
            geom_normal: tri.geom_normal,
            shading_normal: sn,
            front_face: tri.geom_normal.dot(dir) < 0.0,
        })
    }

    /// Closest surface point to `p` within `max_dist` (branch and bound over node boxes).
    ///
    /// Ties at equal distance resolve to the lower source triangle index (deterministic).
    #[must_use]
    pub fn closest_point(&self, p: Vec3, max_dist: f32) -> Option<BvhPointHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_d2 = if max_dist.is_finite() {
            max_dist * max_dist
        } else {
            f32::INFINITY
        };
        let mut best: Option<(u32, f32, Vec3, [f32; 3])> = None;
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if node.bbox.distance_sq_to(p) > best_d2 {
                continue;
            }
            if node.tri_count > 0 {
                let start = node.left_or_offset as usize;
                for tri in &self.tris[start..start + node.tri_count as usize] {
                    let (q, bary) = closest_point_on_triangle(p, tri.p0, tri.p1, tri.p2);
                    let d2 = q.distance_squared(p);
                    let better = d2 < best_d2
                        || (d2 == best_d2 && best.is_some_and(|b| tri.src_tri_idx < b.0));
                    if better && d2 <= best_d2 {
                        best_d2 = d2;
                        best = Some((tri.src_tri_idx, d2, q, bary));
                    }
                }
            } else {
                let l = node.left_or_offset;
                let r = node.right_child;
                let dl = self.nodes[l as usize].bbox.distance_sq_to(p);
                let dr = self.nodes[r as usize].bbox.distance_sq_to(p);
                // Visit the nearer child first (pushed last).
                if dl <= dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        let (triangle, d2, position, barycentric) = best?;
        Some(BvhPointHit {
            distance: d2.sqrt(),
            triangle,
            barycentric,
            position,
        })
    }
}

/// Deterministic 64-bit XorShift RNG for bit-exact repeatable rendering.
#[derive(Clone, Debug)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0xfeed_face_dead_beef
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

#[inline]
fn build_onb(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let t = up.cross(n).normalize();
    let b = n.cross(t);
    (t, b)
}

#[inline]
fn sample_cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = TAU * u2;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - u1).max(0.0).sqrt();
    let (t, b) = build_onb(n);
    (t * x + b * y + n * z).normalize()
}

#[inline]
fn sample_cone(axis: Vec3, cos_theta_max: f32, u1: f32, u2: f32) -> Vec3 {
    let cos_theta = (1.0 - u1) + u1 * cos_theta_max;
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = TAU * u2;
    let (t, b) = build_onb(axis);
    (t * (sin_theta * phi.cos()) + b * (sin_theta * phi.sin()) + axis * cos_theta).normalize()
}

/// Heitz 2018 Visible Normal Distribution Function (VNDF) GGX half-vector sampler.
#[inline]
fn sample_ggx_vndf(v_world: Vec3, n_world: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let (t, b) = build_onb(n_world);
    let v_local = Vec3::new(
        v_world.dot(t),
        v_world.dot(b),
        v_world.dot(n_world).max(1e-4),
    );

    let vh = Vec3::new(alpha * v_local.x, alpha * v_local.y, v_local.z).normalize();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 1e-8 {
        Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt()
    } else {
        Vec3::X
    };
    let t2 = vh.cross(t1);

    let r = u1.clamp(0.0, 0.999_999).sqrt();
    let phi = TAU * u2;
    let t1_s = r * phi.cos();
    let mut t2_s = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    t2_s = (1.0 - s) * (1.0 - t1_s * t1_s).max(0.0).sqrt() + s * t2_s;

    let nh = t1 * t1_s + t2 * t2_s + vh * (1.0 - t1_s * t1_s - t2_s * t2_s).max(0.0).sqrt();
    let h_local = Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalize();
    (t * h_local.x + b * h_local.y + n_world * h_local.z).normalize()
}

/// Exact unpolarized dielectric Fresnel reflectance $F_r \in [0, 1]$ (handles TIR).
#[inline]
fn fresnel_dielectric(cos_theta_i: f32, eta_i_over_t: f32) -> f32 {
    let cos_i = cos_theta_i.clamp(-1.0, 1.0).abs();
    let sin2_t = eta_i_over_t * eta_i_over_t * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return 1.0; // Total Internal Reflection
    }
    let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
    let r_parl = (cos_i - eta_i_over_t * cos_t) / (cos_i + eta_i_over_t * cos_t).max(1e-6);
    let r_perp = (eta_i_over_t * cos_i - cos_t) / (eta_i_over_t * cos_i + cos_t).max(1e-6);
    0.5 * (r_parl * r_parl + r_perp * r_perp)
}

#[inline]
fn ggx_d(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    a2 / (PI * denom * denom).max(1e-8)
}

#[inline]
fn ggx_g1_smith(n_dot_w: f32, alpha: f32) -> f32 {
    let n_dot_w = n_dot_w.max(1e-4);
    let a2 = alpha * alpha;
    let tan2 = (1.0 - n_dot_w * n_dot_w) / (n_dot_w * n_dot_w);
    2.0 / (1.0 + (1.0 + a2 * tan2).sqrt())
}

/// Evaluates Cook-Torrance GGX specular + Lambertian diffuse BSDF * |N.L| and its sampling PDF.
/// Share of the bounces spent on the shine of a surface: about as much as it adds to the light.
/// A matt white wall needs few; an even split would double the noise at every bounce.
#[inline]
fn specular_share(v: Vec3, n: Vec3, mat: &PathTracerPbrMaterial) -> f32 {
    let f0 = ((mat.ior - 1.0) / (mat.ior + 1.0)).powi(2);
    let f0 = f0 + (mat.base_color.max_element() - f0) * mat.metallic;
    let fresnel = f0 + (1.0 - f0) * (1.0 - n.dot(v).clamp(0.0, 1.0)).powi(5);
    let diffuse = (1.0 - fresnel) * (1.0 - mat.metallic) * mat.base_color.max_element();
    (fresnel / (fresnel + diffuse).max(1e-4)).clamp(0.08, 0.95)
}

#[inline]
fn evaluate_pbr_bsdf_and_pdf(
    v: Vec3,
    l: Vec3,
    n: Vec3,
    mat: &PathTracerPbrMaterial,
) -> (Vec3, f32) {
    let n_dot_v = n.dot(v);
    let n_dot_l = n.dot(l);
    if n_dot_v <= 1e-4 || n_dot_l <= 1e-4 {
        return (Vec3::ZERO, 0.0);
    }

    let alpha = (mat.roughness * mat.roughness).clamp(0.002, 1.0);
    let h = (v + l).normalize_or_zero();
    let n_dot_h = n.dot(h).clamp(0.0, 1.0);
    let v_dot_h = v.dot(h).clamp(0.0, 1.0);

    let d = ggx_d(n_dot_h, alpha);
    let g1_v = ggx_g1_smith(n_dot_v, alpha);
    let g1_l = ggx_g1_smith(n_dot_l, alpha);
    let g = g1_v * g1_l;

    let f0_dielectric = ((mat.ior - 1.0) / (mat.ior + 1.0)).powi(2);
    let f0 = Vec3::splat(f0_dielectric).lerp(mat.base_color, mat.metallic);
    let fresnel = f0 + (Vec3::ONE - f0) * (1.0 - v_dot_h).powi(5);

    let spec = (d * g * fresnel) / (4.0 * n_dot_v * n_dot_l).max(1e-5);
    let non_transmissive = (1.0 - mat.transmission.clamp(0.0, 1.0)).max(0.0);
    let kd = (Vec3::ONE - fresnel) * (1.0 - mat.metallic) * non_transmissive;
    let diff = kd * mat.base_color / PI;

    let f_cos = (diff + spec) * n_dot_l;

    let spec_prob = specular_share(v, n, mat);
    let pdf_spec = (d * g1_v) / (4.0 * n_dot_v).max(1e-5);
    let pdf_diff = n_dot_l / PI;
    let pdf = spec_prob * pdf_spec + (1.0 - spec_prob) * pdf_diff;

    (f_cos, pdf)
}

#[inline]
fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let denom = a2 + b2;
    if denom > 1e-12 { a2 / denom } else { 0.0 }
}

/// Wyman–Sloan–Shirley 2013 analytic CIE 1931 XYZ color matching -> linear Rec.709 RGB weight.
///
/// Normalized so a unit flat spectrum integrated uniformly over `[400, 700] nm` yields `(1, 1, 1)`.
fn spectral_wavelength_to_rgb_weight(lambda_nm: f32) -> Vec3 {
    let xyz = cie_xyz_1931(lambda_nm);
    let rgb = xyz_to_linear_srgb(xyz);
    let norm = spectral_white_integral();
    Vec3::new(
        (rgb.x / norm.x).max(0.0),
        (rgb.y / norm.y).max(0.0),
        (rgb.z / norm.z).max(0.0),
    )
}

#[inline]
fn cie_xyz_1931(lambda_nm: f32) -> Vec3 {
    let t1 = (lambda_nm - 442.0) * if lambda_nm < 442.0 { 0.0624 } else { 0.0374 };
    let t2 = (lambda_nm - 599.8) * if lambda_nm < 599.8 { 0.0264 } else { 0.0323 };
    let t3 = (lambda_nm - 501.1) * if lambda_nm < 501.1 { 0.0490 } else { 0.0382 };
    let x = 0.362 * (-0.5 * t1 * t1).exp() + 1.056 * (-0.5 * t2 * t2).exp()
        - 0.065 * (-0.5 * t3 * t3).exp();

    let u1 = (lambda_nm - 568.8) * if lambda_nm < 568.8 { 0.0213 } else { 0.0247 };
    let u2 = (lambda_nm - 530.9) * if lambda_nm < 530.9 { 0.0613 } else { 0.0322 };
    let y = 0.821 * (-0.5 * u1 * u1).exp() + 0.286 * (-0.5 * u2 * u2).exp();

    let v1 = (lambda_nm - 437.0) * if lambda_nm < 437.0 { 0.0845 } else { 0.0278 };
    let v2 = (lambda_nm - 459.0) * if lambda_nm < 459.0 { 0.0385 } else { 0.0725 };
    let z = 1.217 * (-0.5 * v1 * v1).exp() + 0.681 * (-0.5 * v2 * v2).exp();

    Vec3::new(x, y, z)
}

#[inline]
fn xyz_to_linear_srgb(xyz: Vec3) -> Vec3 {
    Vec3::new(
        3.240_454_2 * xyz.x - 1.537_138_5 * xyz.y - 0.498_531_4 * xyz.z,
        -0.969_266 * xyz.x + 1.876_010_8 * xyz.y + 0.041_556_0 * xyz.z,
        0.055_643_4 * xyz.x - 0.204_025_9 * xyz.y + 1.057_225_2 * xyz.z,
    )
}

fn spectral_white_integral() -> Vec3 {
    // Average over 64 stratified wavelength bins in [400, 700] nm.
    const BINS: usize = 64;
    let mut sum = Vec3::ZERO;
    for i in 0..BINS {
        let lam = 400.0 + ((i as f32 + 0.5) / (BINS as f32)) * 300.0;
        sum += xyz_to_linear_srgb(cie_xyz_1931(lam));
    }
    (sum / (BINS as f32)).max(Vec3::splat(1e-4))
}

#[inline]
fn cauchy_ior_at_wavelength(base_ior_550nm: f32, dispersion_b: f32, lambda_nm: f32) -> f32 {
    if dispersion_b <= 0.0 {
        return base_ior_550nm;
    }
    let lam_um = (lambda_nm * 0.001).max(0.35);
    let ref_um = 0.55;
    (base_ior_550nm + dispersion_b * (1.0 / (lam_um * lam_um) - 1.0 / (ref_um * ref_um))).max(1.01)
}

/// Emissive triangle CDF table for Next Event Estimation.
struct EmissiveLightTable {
    tri_indices: Vec<usize>,
    cdf: Vec<f32>,
}

impl EmissiveLightTable {
    fn build(bvh: &SahBvh, scene: &PathTracerSceneSettings) -> Self {
        let mut tri_indices = Vec::new();
        let mut weights = Vec::new();
        let mut total_power = 0.0f32;

        for (idx, tri) in bvh.tris.iter().enumerate() {
            let mat = scene.material_for_slot(tri.material_slot);
            if mat.emissive_strength > 0.0 && tri.area > 1e-8 {
                let lum =
                    (mat.emissive.x * 0.2126 + mat.emissive.y * 0.7152 + mat.emissive.z * 0.0722)
                        .max(0.0)
                        * mat.emissive_strength;
                let power = lum * tri.area * PI;
                if power > 1e-8 {
                    tri_indices.push(idx);
                    total_power += power;
                    weights.push(total_power);
                }
            }
        }

        if total_power > 0.0 {
            for w in &mut weights {
                *w /= total_power;
            }
        }

        Self {
            tri_indices,
            cdf: weights,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.tri_indices.is_empty()
    }

    fn sample(&self, u: f32) -> Option<(usize, f32)> {
        if self.cdf.is_empty() {
            return None;
        }
        let target = u.clamp(0.0, 0.999_999);
        let pos = self
            .cdf
            .partition_point(|&c| c < target)
            .min(self.cdf.len() - 1);
        let prev = if pos == 0 { 0.0 } else { self.cdf[pos - 1] };
        let prob = (self.cdf[pos] - prev).max(1e-8);
        Some((self.tri_indices[pos], prob))
    }

    fn tri_selection_prob(&self, bvh_tri_idx: usize) -> f32 {
        for (i, &idx) in self.tri_indices.iter().enumerate() {
            if idx == bvh_tri_idx {
                let prev = if i == 0 { 0.0 } else { self.cdf[i - 1] };
                return (self.cdf[i] - prev).max(1e-8);
            }
        }
        0.0
    }
}

/// Flat opening that daylight comes through, such as a window. Rays from inside a room rarely
/// find the sky by chance, so points aim at the portals as well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathTracerPortal {
    pub center: Vec3,
    /// Half of the opening along its two sides.
    pub half_u: Vec3,
    pub half_v: Vec3,
}

impl PathTracerPortal {
    fn area(&self) -> f32 {
        4.0 * self.half_u.cross(self.half_v).length()
    }

    /// How much a point prefers this portal over the others.
    fn weight(&self, from: Vec3) -> f32 {
        let area = self.area();
        let away = self.center - from;
        // seen from the side an opening is only a sliver
        let open = self.half_u.cross(self.half_v).normalize_or_zero();
        let facing = open.dot(away.normalize_or_zero()).abs().max(0.02);
        facing * area / (away.length_squared() + area)
    }

    /// Chance per solid angle of picking `dir` when aiming at this portal, 0 if it misses.
    fn pdf(&self, from: Vec3, dir: Vec3) -> f32 {
        let cross = self.half_u.cross(self.half_v);
        let normal = cross.normalize_or_zero();
        let facing = normal.dot(dir);
        if facing.abs() < 1e-5 {
            return 0.0;
        }
        let t = normal.dot(self.center - from) / facing;
        if t <= 1e-4 {
            return 0.0;
        }
        let q = from + dir * t - self.center;
        let inv = 1.0 / cross.length_squared();
        let u = q.cross(self.half_v).dot(cross) * inv;
        let v = self.half_u.cross(q).dot(cross) * inv;
        if u.abs() > 1.0 || v.abs() > 1.0 {
            return 0.0;
        }
        t * t / (facing.abs() * self.area())
    }
}

/// Combined chance per solid angle of aiming at `dir` through any of the portals.
fn portal_pdf<'a>(
    portals: impl IntoIterator<Item = &'a PathTracerPortal>,
    from: Vec3,
    dir: Vec3,
) -> f32 {
    let (mut sum, mut all) = (0.0, 0.0);
    for p in portals {
        let w = p.weight(from);
        all += w;
        sum += w * p.pdf(from, dir);
    }
    if all > 0.0 { sum / all } else { 0.0 }
}

/// Picks a portal by weight with `u` in 0..1.
fn pick_portal<'a>(
    portals: impl Iterator<Item = &'a PathTracerPortal> + Clone,
    from: Vec3,
    u: f32,
) -> Option<&'a PathTracerPortal> {
    let all: f32 = portals.clone().map(|p| p.weight(from)).sum();
    let mut pick = u * all;
    let mut last = None;
    for p in portals {
        last = Some(p);
        pick -= p.weight(from);
        if pick <= 0.0 {
            break;
        }
    }
    last
}

/// Procedural sky dome radiance (sun disk evaluated separately or together for MIS).
#[inline]
fn sky_background_radiance(dir: Vec3, scene: &PathTracerSceneSettings) -> Vec3 {
    if scene.environment == PathTracerEnvironment::Studio {
        let mut radiance = Vec3::new(0.13, 0.15, 0.18) * (0.76 + 0.24 * dir.y);
        for (axis, width, color) in [
            (
                Vec3::new(-0.60, 0.78, 0.18),
                0.075,
                Vec3::new(3.2, 2.9, 2.6),
            ),
            (Vec3::new(0.75, 0.48, 0.45), 0.055, Vec3::new(1.4, 1.6, 2.0)),
            (
                Vec3::new(0.22, 0.35, -0.91),
                0.030,
                Vec3::new(2.8, 3.1, 3.3),
            ),
        ] {
            radiance += color * ((dir.dot(axis.normalize()) - 1.0) / width).exp();
        }
        return radiance * scene.sky_intensity;
    }
    let horizon = Vec3::new(0.85, 0.88, 0.96);
    let zenith = Vec3::new(0.24, 0.45, 0.88);
    if dir.y >= 0.0 {
        let t = dir.y.powf(0.6).clamp(0.0, 1.0);
        horizon.lerp(zenith, t) * scene.sky_intensity
    } else {
        let t = (-dir.y).powf(0.5).clamp(0.0, 1.0);
        (horizon * 0.55).lerp(scene.ground_color, t) * scene.sky_intensity
    }
}

/// Evaluates shadow ray transmission through scene (opaque -> 0, dielectric glass -> tinted transmission).
fn trace_shadow_transmittance(
    bvh: &SahBvh,
    scene: &PathTracerSceneSettings,
    mut origin: Vec3,
    dir: Vec3,
    mut max_dist: f32,
) -> Vec3 {
    let opaque = |slot: u16| {
        let m = scene.material_for_slot(slot);
        m.transmission <= 0.05 || m.metallic > 0.5
    };
    if bvh.blocked(&Ray { origin, dir }, 0.0008, max_dist, opaque) {
        return Vec3::ZERO;
    }
    let glassy = |m: &PathTracerPbrMaterial| m.transmission > 0.05 && m.metallic <= 0.5;
    if !glassy(&scene.fallback_material) && !scene.materials.iter().any(glassy) {
        return Vec3::ONE;
    }
    let mut transmittance = Vec3::ONE;
    for _ in 0..4 {
        let ray = Ray { origin, dir };
        let Some(hit) = bvh.intersect(&ray, 0.0008, max_dist) else {
            return transmittance;
        };
        let mat = scene.material_for_slot(hit.material_slot);
        if mat.transmission <= 0.05 || mat.metallic > 0.5 {
            return Vec3::ZERO;
        }
        // Approximate Beer/Fresnel shadow tint through glass
        let cos_i = dir.dot(hit.shading_normal).abs();
        let fresnel = fresnel_dielectric(cos_i, 1.0 / mat.ior.max(1.01));
        transmittance *= mat.base_color * mat.transmission * (1.0 - fresnel).max(0.15);
        if transmittance.max_element() < 1e-3 {
            return Vec3::ZERO;
        }
        origin += dir * (hit.t + 0.001);
        max_dist -= hit.t + 0.001;
        if max_dist <= 0.001 {
            return transmittance;
        }
    }
    Vec3::ZERO
}

/// Traces a full physical path with GGX VNDF, dielectric glass refraction, spectral dispersion, and NEE+MIS.
fn trace_path_reference(
    bvh: &SahBvh,
    scene: &PathTracerSceneSettings,
    emissives: &EmissiveLightTable,
    mut ray: Ray,
    max_bounces: u32,
    hero_wavelength_nm: f32,
    rng: &mut DeterministicRng,
    surface: Option<PathTracerSurfaceSampler<'_>>,
) -> (Vec3, Vec3, Vec3) {
    let mut throughput = Vec3::ONE;
    let mut radiance = Vec3::ZERO;
    let mut primary_normal = Vec3::ZERO;
    let mut primary_albedo = scene.fallback_material.base_color;
    let mut interior: Option<PathTracerVolume> = None;

    let mut prev_was_delta = true;
    let mut prev_bsdf_pdf = 1.0f32;

    let sun = &scene.sun_light;
    let cos_sun_max = sun.angular_radius_rad.clamp(1e-4, 0.5).cos();
    let sun_solid_angle_pdf = 1.0 / (TAU * (1.0 - cos_sun_max)).max(1e-7);

    let bounces = max_bounces.max(1);
    // light of the paths that left the first surface, before the clamp
    let mut direct = Vec3::ZERO;
    for bounce in 0..bounces {
        if bounce == 1 {
            direct = std::mem::replace(&mut radiance, Vec3::ZERO);
        }
        let Some(hit) = bvh.intersect(&ray, 0.0008, 10_000.0) else {
            let sky = sky_background_radiance(ray.dir, scene);
            let mut env_rad = sky;
            if scene.enable_nee_mis && !prev_was_delta && !scene.portals.is_empty() {
                let aimed = portal_pdf(&scene.portals, ray.origin, ray.dir);
                env_rad *= power_heuristic(prev_bsdf_pdf, aimed);
            }

            if sun.enabled && ray.dir.dot(sun.direction) >= cos_sun_max {
                let mis_w = if !scene.enable_nee_mis || prev_was_delta {
                    1.0
                } else {
                    power_heuristic(prev_bsdf_pdf, sun_solid_angle_pdf)
                };
                env_rad += sun.radiance * mis_w;
            }

            radiance += throughput * env_rad;
            if bounce == 0 {
                primary_albedo = sky;
            }
            break;
        };

        if let Some(volume) = interior {
            throughput *= volume.transmittance(hit.t);
        }
        let hit_p = ray.origin + ray.dir * hit.t;
        let mut material = *scene.material_for_slot(hit.material_slot);
        let mut n = hit.shading_normal;
        let gn = hit.geom_normal;
        if let Some(sample) = surface.and_then(|surface| {
            surface(PathTracerSurfaceHit {
                triangle: bvh.tris[hit.tri_idx].src_tri_idx as usize,
                barycentric: hit.barycentric,
                position: hit_p,
                normal: n,
                bounce,
            })
        }) {
            material.base_color = sample.base_color;
            material.roughness = sample.roughness;
            if sample.normal.dot(gn) > 0.02 && sample.normal.dot(-ray.dir) > 0.001 {
                n = sample.normal.normalize_or(n);
            }
        }
        let mat = &material;

        if bounce == 0 {
            primary_normal = n;
            primary_albedo = if mat.emissive_strength > 0.0 {
                mat.emissive * mat.emissive_strength
            } else {
                mat.base_color
            };
        }

        // Emissive contribution with MIS if reached by BSDF bounce
        if mat.emissive_strength > 0.0 {
            let le = mat.emissive * mat.emissive_strength;
            let mis_w = if !scene.enable_nee_mis || prev_was_delta || emissives.is_empty() {
                1.0
            } else {
                let p_tri = emissives.tri_selection_prob(hit.tri_idx);
                let tri = &bvh.tris[hit.tri_idx];
                let dist_sq = hit.t * hit.t;
                let cos_light = gn.dot(-ray.dir).max(1e-5);
                let pdf_light_sa = (p_tri / tri.area.max(1e-8)) * (dist_sq / cos_light);
                power_heuristic(prev_bsdf_pdf, pdf_light_sa)
            };
            radiance += throughput * le * mis_w;
        }

        // Next Event Estimation (NEE) + MIS for non-delta glossy/diffuse surfaces
        let transmission = mat.transmission.clamp(0.0, 1.0) * (1.0 - mat.metallic.clamp(0.0, 1.0));
        let is_delta_surface = (mat.roughness < 0.03 && (mat.metallic > 0.9 || transmission > 0.5))
            || transmission > 0.85;

        let v = -ray.dir;
        // Part of the bounces are aimed at the portals too, since sunlit ground outside lights a
        // room as much as the sky does. Every weight below uses the chance of the mixture.
        let aims = scene.portals.iter().chain(&scene.glows);
        let aim = if scene.enable_nee_mis
            && aims.clone().next().is_some()
            && !is_delta_surface
            && transmission <= 0.0
            && mat.roughness > 0.1
        {
            0.45
        } else {
            0.0
        };
        let mixed = |from: Vec3, dir: Vec3, pdf: f32| {
            if aim > 0.0 {
                (1.0 - aim) * pdf + aim * portal_pdf(aims.clone(), from, dir)
            } else {
                pdf
            }
        };
        if scene.enable_nee_mis && !is_delta_surface {
            let shadow_origin = hit_p + gn * 0.001;

            // 1. Sample Sun Disk
            if sun.enabled {
                let u1 = rng.next_f32();
                let u2 = rng.next_f32();
                let sun_dir = sample_cone(sun.direction, cos_sun_max, u1, u2);
                if n.dot(sun_dir) > 1e-4 && gn.dot(sun_dir) > 0.0 {
                    let shadow_t =
                        trace_shadow_transmittance(bvh, scene, shadow_origin, sun_dir, 9_000.0);
                    if shadow_t.max_element() > 0.0 {
                        let (f_cos, bsdf_pdf) = evaluate_pbr_bsdf_and_pdf(v, sun_dir, n, mat);
                        if bsdf_pdf > 1e-6 {
                            let w_mis = power_heuristic(
                                sun_solid_angle_pdf,
                                mixed(shadow_origin, sun_dir, bsdf_pdf),
                            );
                            radiance += throughput
                                * shadow_t
                                * sun.radiance
                                * f_cos
                                * (w_mis / sun_solid_angle_pdf);
                        }
                    }
                }
            }

            // Sky through a portal
            if !scene.portals.is_empty() {
                let u = rng.next_f32();
                let (r1, r2) = (rng.next_f32() * 2.0 - 1.0, rng.next_f32() * 2.0 - 1.0);
                let chosen =
                    pick_portal(scene.portals.iter(), shadow_origin, u).expect("there are portals");
                let at = chosen.center + chosen.half_u * r1 + chosen.half_v * r2;
                let dir = (at - shadow_origin).normalize_or_zero();
                if n.dot(dir) > 1e-4 && gn.dot(dir) > 0.0 {
                    let aimed = portal_pdf(&scene.portals, shadow_origin, dir);
                    let (f_cos, bsdf_pdf) = evaluate_pbr_bsdf_and_pdf(v, dir, n, mat);
                    if aimed > 1e-6 && bsdf_pdf > 1e-6 {
                        let shadow_t =
                            trace_shadow_transmittance(bvh, scene, shadow_origin, dir, 9_000.0);
                        if shadow_t.max_element() > 0.0 {
                            radiance += throughput
                                * shadow_t
                                * sky_background_radiance(dir, scene)
                                * f_cos
                                * (power_heuristic(aimed, mixed(shadow_origin, dir, bsdf_pdf))
                                    / aimed);
                        }
                    }
                }
            }

            // 2. Sample Emissive Mesh Triangles
            if !emissives.is_empty() {
                let u_pick = rng.next_f32();
                if let Some((tri_idx, p_tri)) = emissives.sample(u_pick) {
                    let light_tri = &bvh.tris[tri_idx];
                    let r1 = rng.next_f32().sqrt();
                    let r2 = rng.next_f32();
                    let b0 = 1.0 - r1;
                    let b1 = r1 * (1.0 - r2);
                    let b2 = r1 * r2;
                    let light_pos = light_tri.p0 * b0 + light_tri.p1 * b1 + light_tri.p2 * b2;
                    let to_light = light_pos - shadow_origin;
                    let dist_sq = to_light.length_squared();
                    if dist_sq > 1e-6 {
                        let dist = dist_sq.sqrt();
                        let l_dir = to_light / dist;
                        let cos_surface = n.dot(l_dir);
                        let cos_light = light_tri
                            .geom_normal
                            .dot(-l_dir)
                            .max(light_tri.geom_normal.dot(l_dir));
                        if cos_surface > 1e-4 && cos_light > 1e-4 && gn.dot(l_dir) > 0.0 {
                            let shadow_t = trace_shadow_transmittance(
                                bvh,
                                scene,
                                shadow_origin,
                                l_dir,
                                (dist - 0.002).max(0.001),
                            );
                            if shadow_t.max_element() > 0.0 {
                                let (f_cos, bsdf_pdf) = evaluate_pbr_bsdf_and_pdf(v, l_dir, n, mat);
                                let pdf_light_sa =
                                    (p_tri / light_tri.area.max(1e-8)) * (dist_sq / cos_light);
                                if bsdf_pdf > 1e-6 && pdf_light_sa > 1e-6 {
                                    let w_mis = power_heuristic(
                                        pdf_light_sa,
                                        mixed(shadow_origin, l_dir, bsdf_pdf),
                                    );
                                    let light_mat =
                                        scene.material_for_slot(light_tri.material_slot);
                                    let le = light_mat.emissive * light_mat.emissive_strength;
                                    radiance +=
                                        throughput * shadow_t * le * f_cos * (w_mis / pdf_light_sa);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Sample next bounce direction (Dielectric Glass Transmittance vs GGX VNDF Specular vs Diffuse)
        let alpha = (mat.roughness * mat.roughness).clamp(0.002, 1.0);
        let u_lobe = rng.next_f32();
        let u1 = rng.next_f32();
        let u2 = rng.next_f32();

        let next_dir: Vec3;
        let next_origin: Vec3;

        if u_lobe < transmission {
            // Dielectric Glass (Fresnel reflection vs Snell microfacet refraction with Cauchy dispersion)
            let ior_lam = cauchy_ior_at_wavelength(
                mat.ior.max(1.01),
                mat.spectral_dispersion,
                hero_wavelength_nm,
            );
            let eta = if hit.front_face || mat.thin_walled {
                1.0 / ior_lam
            } else {
                ior_lam
            };
            let h = if alpha <= 0.015 {
                n
            } else {
                sample_ggx_vndf(v, n, alpha, u1, u2)
            };
            let v_dot_h = v.dot(h).clamp(0.0, 1.0);
            let fresnel = fresnel_dielectric(v_dot_h, eta);

            if rng.next_f32() < fresnel {
                next_dir = (2.0 * v_dot_h * h - v).normalize();
                next_origin = hit_p + gn * 0.001;
                prev_was_delta = true;
                prev_bsdf_pdf = 1.0;
            } else if mat.thin_walled {
                next_dir = ray.dir;
                next_origin = hit_p - gn * 0.001;
                throughput *= mat.base_color;
                prev_was_delta = true;
                prev_bsdf_pdf = 1.0;
            } else {
                let sin2_t = eta * eta * (1.0 - v_dot_h * v_dot_h);
                if sin2_t >= 1.0 {
                    next_dir = (2.0 * v_dot_h * h - v).normalize();
                    next_origin = hit_p + gn * 0.001;
                } else {
                    let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
                    next_dir = (-eta * v + (eta * v_dot_h - cos_t) * h).normalize();
                    next_origin = hit_p - gn * 0.001;
                    let volume = scene
                        .volumes
                        .get(hit.material_slot as usize)
                        .copied()
                        .flatten();
                    interior = if hit.front_face { volume } else { None };
                    if volume.is_none() {
                        throughput *= mat.base_color;
                    }
                }
                prev_was_delta = true;
                prev_bsdf_pdf = 1.0;
            }
        } else {
            // Opaque Metallic / Dielectric PBR
            let spec_prob = specular_share(v, n, mat);
            let u_spec = rng.next_f32();
            if aim > 0.0 && rng.next_f32() < aim {
                let from = hit_p + gn * 0.001;
                let chosen = pick_portal(aims.clone(), from, u_spec).expect("there are portals");
                let at = chosen.center
                    + chosen.half_u * (u1 * 2.0 - 1.0)
                    + chosen.half_v * (u2 * 2.0 - 1.0);
                next_dir = (at - from).normalize_or(n);
                prev_was_delta = false;
            } else if u_spec < spec_prob {
                let h = sample_ggx_vndf(v, n, alpha, u1, u2);
                next_dir = (2.0 * v.dot(h) * h - v).normalize();
                prev_was_delta = alpha < 0.015;
            } else {
                next_dir = sample_cosine_hemisphere(n, u1, u2);
                prev_was_delta = false;
            }

            if next_dir.dot(gn) <= 0.0 || next_dir.dot(n) <= 1e-4 {
                break;
            }

            let (f_cos, pdf) = evaluate_pbr_bsdf_and_pdf(v, next_dir, n, mat);
            let pdf = mixed(hit_p + gn * 0.001, next_dir, pdf);
            if pdf <= 1e-6 {
                break;
            }
            throughput *= f_cos / pdf;
            prev_bsdf_pdf = pdf;
            next_origin = hit_p + gn * 0.001;
        }

        // Russian Roulette termination after bounce 2
        if bounce >= 2 {
            let p_survive = throughput.max_element().clamp(0.05, 0.95);
            if rng.next_f32() > p_survive {
                break;
            }
            throughput /= p_survive;
        }

        ray = Ray {
            origin: next_origin,
            dir: next_dir,
        };
    }

    let most = radiance.max_element();
    if most > scene.indirect_clamp && direct != Vec3::ZERO {
        radiance *= scene.indirect_clamp / most;
    }
    (direct + radiance, primary_normal, primary_albedo)
}

/// Multi-pass edge-preserving à-trous wavelet denoiser operating in linear HDR radiance.
fn atrous_denoise_hdr(
    colors: &[Vec3],
    normals: &[Vec3],
    albedos: &[Vec3],
    width: usize,
    height: usize,
    iterations: u32,
) -> Vec<Vec3> {
    let mut ping = colors.to_vec();
    let mut pong = vec![Vec3::ZERO; width * height];
    let kernel: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
    let iters = iterations.clamp(1, 4);

    for pass in 0..iters {
        let step = 1isize << pass;
        let color_phi = 0.65 / (1.0 + pass as f32 * 0.5);

        for y in 0..height {
            for x in 0..width {
                let c_idx = y * width + x;
                let c_col = ping[c_idx];
                let c_norm = normals[c_idx];
                let c_alb = albedos[c_idx];

                let mut sum_col = Vec3::ZERO;
                let mut sum_w = 0.0f32;

                for dy in -2..=2 {
                    let ny = (y as isize + dy * step).clamp(0, height as isize - 1) as usize;
                    let wy = kernel[(dy + 2) as usize];

                    for dx in -2..=2 {
                        let nx = (x as isize + dx * step).clamp(0, width as isize - 1) as usize;
                        let wx = kernel[(dx + 2) as usize];

                        let s_idx = ny * width + nx;
                        let s_col = ping[s_idx];
                        let s_norm = normals[s_idx];
                        let s_alb = albedos[s_idx];

                        let c_lum =
                            (c_col.x * 0.2126 + c_col.y * 0.7152 + c_col.z * 0.0722).max(0.0);
                        let s_lum =
                            (s_col.x * 0.2126 + s_col.y * 0.7152 + s_col.z * 0.0722).max(0.0);
                        let lum_diff = (c_lum - s_lum) / (1.0 + c_lum.max(s_lum));
                        let w_color = (-(lum_diff * lum_diff) / color_phi).exp();

                        let n_dot = c_norm.dot(s_norm).max(0.0);
                        let w_normal =
                            if c_norm.length_squared() < 0.1 && s_norm.length_squared() < 0.1 {
                                1.0
                            } else {
                                n_dot.powi(16)
                            };

                        let alb_diff = (c_alb - s_alb).length_squared();
                        let w_alb = (-alb_diff * 8.0).exp();

                        let w = wx * wy * w_color * w_normal * w_alb;
                        sum_col += s_col * w;
                        sum_w += w;
                    }
                }

                pong[c_idx] = if sum_weight_valid(sum_w) {
                    sum_col / sum_w
                } else {
                    c_col
                };
            }
        }
        std::mem::swap(&mut ping, &mut pong);
    }

    ping
}

#[inline]
fn sum_weight_valid(w: f32) -> bool {
    w.is_finite() && w > 1e-6
}

/// AgX View Transform tonemapping algorithm (Blender 4/5 filmic curve).
#[inline]
#[must_use]
pub fn apply_agx(c: Vec3) -> Vec3 {
    let r = 0.842_479_05 * c.x + 0.078_433_6 * c.y + 0.079_223_73 * c.z;
    let g = 0.042_328_242 * c.x + 0.878_468_04 * c.y + 0.079_166_17 * c.z;
    let b = 0.042_375_654 * c.x + 0.078_050_72 * c.y + 0.879_737_3 * c.z;

    let inset = Vec3::new(r.max(1e-6), g.max(1e-6), b.max(1e-6));

    let min_ev = -10.0f32;
    let max_ev = 6.5f32;
    let log_norm = |val: f32| -> f32 {
        let ev = val.log2();
        ((ev - min_ev) / (max_ev - min_ev)).clamp(0.0, 1.0)
    };

    let sigmoid = |x: f32| -> f32 { x * x * (3.0 - 2.0 * x) };

    let sig_x = sigmoid(log_norm(inset.x));
    let sig_y = sigmoid(log_norm(inset.y));
    let sig_z = sigmoid(log_norm(inset.z));

    let out_r = 1.196_879 * sig_x - 0.098_020_88 * sig_y - 0.099_029_74 * sig_z;
    let out_g = -0.052_896_854 * sig_x + 1.151_903_2 * sig_y - 0.098_999_65 * sig_z;
    let out_b = -0.052_971_635 * sig_x - 0.098_443_605 * sig_y + 1.151_415_2 * sig_z;

    Vec3::new(
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    )
}

#[inline]
fn apply_standard_srgb(c: Vec3) -> Vec3 {
    let reinhard = c / (c + Vec3::ONE);
    let gamma = 1.0 / 2.2;
    Vec3::new(
        reinhard.x.max(0.0).powf(gamma).clamp(0.0, 1.0),
        reinhard.y.max(0.0).powf(gamma).clamp(0.0, 1.0),
        reinhard.z.max(0.0).powf(gamma).clamp(0.0, 1.0),
    )
}

/// Converts linear HDR `[r, g, b, a]` pixels into tonemapped RGBA8 bytes.
#[must_use]
pub fn tonemap_hdr_to_rgba8(
    hdr: &[[f32; 4]],
    view_transform: ViewTransform,
    exposure_ev: f32,
) -> Vec<u8> {
    let exposure_scale = 2.0_f32.powf(exposure_ev);
    let mut rgba_bytes = Vec::with_capacity(hdr.len() * 4);
    for px in hdr {
        let linear = Vec3::new(px[0], px[1], px[2]).max(Vec3::ZERO) * exposure_scale;
        let graded = match view_transform {
            ViewTransform::AgX => apply_agx(linear),
            ViewTransform::StandardSrgb => apply_standard_srgb(linear),
        };
        let r = (graded.x.clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (graded.y.clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (graded.z.clamp(0.0, 1.0) * 255.0).round() as u8;
        let a = (px[3].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba_bytes.extend_from_slice(&[r, g, b, a]);
    }
    rgba_bytes
}

/// Bakes pre-tonemap linear HDR `[r, g, b, a]` (`a = 1.0`) pixels using a cached [`SahBvh`] and [`PathTracerSceneSettings`].
#[must_use]
pub fn bake_pathtraced_scene_hdr_f32(
    bvh: &SahBvh,
    scene: &PathTracerSceneSettings,
    config: &PathTracerConfig,
) -> Vec<[f32; 4]> {
    bake_pathtraced_scene_hdr_with_surface(bvh, scene, config, None)
}

/// Evaluate spatial material properties at the true source-triangle hit.
#[must_use]
pub fn bake_pathtraced_scene_hdr_with_surface(
    bvh: &SahBvh,
    scene: &PathTracerSceneSettings,
    config: &PathTracerConfig,
    surface: Option<PathTracerSurfaceSampler<'_>>,
) -> Vec<[f32; 4]> {
    let w = config.width.max(1) as usize;
    let h = config.height.max(1) as usize;
    let spp = config.samples_per_pixel.max(1);

    let cam_forward = (config.camera.target - config.camera.eye).normalize_or_zero();
    let cam_right = cam_forward.cross(config.camera.up).normalize_or_zero();
    let cam_up = cam_right.cross(cam_forward).normalize_or_zero();

    let half_fov_tan = (config.camera.fov_degrees.to_radians() * 0.5).tan();
    let aspect_ratio = w as f32 / h as f32;

    let emissives = EmissiveLightTable::build(bvh, scene);
    let any_dispersive = scene.enable_spectral_hero_wavelength
        || scene.fallback_material.spectral_dispersion > 0.0
        || scene.materials.iter().any(|m| m.spectral_dispersion > 0.0);

    let mut linear_radiance = vec![Vec3::ZERO; w * h];
    let mut normal_buffer = vec![Vec3::ZERO; w * h];
    let mut albedo_buffer = vec![Vec3::ZERO; w * h];

    let shade_rows = |first_y: usize,
                      radiance: &mut [Vec3],
                      normals: &mut [Vec3],
                      albedos: &mut [Vec3]| {
        for pixel_idx in 0..radiance.len() {
            let x = pixel_idx % w;
            let y = first_y + pixel_idx / w;
            let pixel_seed = config
                .seed
                .wrapping_add((x as u64) << 32)
                .wrapping_add(y as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut rng = DeterministicRng::new(pixel_seed);

            let mut accum_color = Vec3::ZERO;
            let mut accum_normal = Vec3::ZERO;
            let mut accum_albedo = Vec3::ZERO;

            for s in 0..spp {
                let jx = rng.next_f32() - 0.5;
                let jy = rng.next_f32() - 0.5;

                let ndc_x =
                    (((x as f32 + 0.5 + jx) / w as f32) * 2.0 - 1.0) * aspect_ratio * half_fov_tan;
                let ndc_y = (1.0 - ((y as f32 + 0.5 + jy) / h as f32) * 2.0) * half_fov_tan;

                let ray_dir = (cam_forward + (cam_right * ndc_x) + (cam_up * ndc_y)).normalize();
                let ray = Ray {
                    origin: config.camera.eye,
                    dir: ray_dir,
                };

                // Stratified hero wavelength in [400, 700] nm when spectral mode is active
                let hero_lambda = if any_dispersive {
                    let strat = (s as f32 + rng.next_f32()) / (spp as f32);
                    400.0 + strat * 300.0
                } else {
                    550.0
                };

                let (mut sample_color, sample_normal, sample_albedo) = trace_path_reference(
                    bvh,
                    scene,
                    &emissives,
                    ray,
                    config.max_bounces,
                    hero_lambda,
                    &mut rng,
                    surface,
                );

                if any_dispersive {
                    sample_color *= spectral_wavelength_to_rgb_weight(hero_lambda);
                }

                // Clamp extreme fireflies conservatively while preserving bright HDR dynamic range
                let max_c = sample_color.max_element();
                if !max_c.is_finite() {
                    sample_color = Vec3::ZERO;
                } else if max_c > 64.0 {
                    sample_color *= 64.0 / max_c;
                }

                accum_color += sample_color;
                accum_normal += sample_normal;
                accum_albedo += sample_albedo;
            }

            let inv_spp = 1.0 / (spp as f32);
            radiance[pixel_idx] = accum_color * inv_spp;
            normals[pixel_idx] = (accum_normal * inv_spp).normalize_or_zero();
            albedos[pixel_idx] = accum_albedo * inv_spp;
        }
    };
    let workers = if cfg!(target_family = "wasm") || surface.is_none() || w * h < 16_384 {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(h).min(6))
    };
    if workers == 1 {
        shade_rows(
            0,
            &mut linear_radiance,
            &mut normal_buffer,
            &mut albedo_buffer,
        );
    } else {
        let rows_per_worker = h.div_ceil(workers);
        let batch = rows_per_worker * w;
        std::thread::scope(|scope| {
            for (worker, ((radiance, normals), albedos)) in linear_radiance
                .chunks_mut(batch)
                .zip(normal_buffer.chunks_mut(batch))
                .zip(albedo_buffer.chunks_mut(batch))
                .enumerate()
            {
                scope.spawn(move || {
                    shade_rows(worker * rows_per_worker, radiance, normals, albedos)
                });
            }
        });
    }

    let processed = if config.enable_denoiser {
        atrous_denoise_hdr(
            &linear_radiance,
            &normal_buffer,
            &albedo_buffer,
            w,
            h,
            scene.denoiser_iterations,
        )
    } else {
        linear_radiance
    };

    processed
        .into_iter()
        .map(|c| {
            [
                if c.x.is_finite() { c.x.max(0.0) } else { 0.0 },
                if c.y.is_finite() { c.y.max(0.0) } else { 0.0 },
                if c.z.is_finite() { c.z.max(0.0) } else { 0.0 },
                1.0,
            ]
        })
        .collect()
}

/// Bakes pre-tonemap linear HDR `[r, g, b, a]` (`a = 1.0`) pixels from `mesh` and `config`.
///
/// Uses the full GGX VNDF + NEE + MIS + Spectral/Dielectric path-tracing integrator.
#[must_use]
pub fn bake_pathtraced_hdr_f32(
    mesh: &TriangulatedMesh,
    config: &PathTracerConfig,
) -> Vec<[f32; 4]> {
    let bvh = SahBvh::build(mesh);
    let scene = PathTracerSceneSettings::from_config(config);
    bake_pathtraced_scene_hdr_f32(&bvh, &scene, config)
}

/// Bakes a tonemapped RGBA8 image buffer using a cached [`SahBvh`] and [`PathTracerSceneSettings`].
#[must_use]
pub fn bake_pathtraced_scene_rgba8(
    bvh: &SahBvh,
    scene: &PathTracerSceneSettings,
    config: &PathTracerConfig,
) -> Vec<u8> {
    let hdr = bake_pathtraced_scene_hdr_f32(bvh, scene, config);
    tonemap_hdr_to_rgba8(&hdr, config.view_transform, scene.exposure_ev)
}

/// Bakes a deterministic path-traced RGBA8 image buffer from `mesh` and `config`.
#[must_use]
pub fn bake_pathtraced_rgba8(mesh: &TriangulatedMesh, config: &PathTracerConfig) -> Vec<u8> {
    let hdr = bake_pathtraced_hdr_f32(mesh, config);
    tonemap_hdr_to_rgba8(&hdr, config.view_transform, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{primitive_cube, primitive_ico_sphere, primitive_plane};

    #[test]
    fn bvh_build_or_refit_reuses_unchanged_and_refits_deformed_mesh() {
        let mut cube = primitive_cube(2.0);
        let tri0 = cube.triangulate();
        let mut bvh = SahBvh::default();

        assert_eq!(bvh.build_or_refit(&tri0), BvhUpdateOutcome::Rebuilt);
        assert_eq!(bvh.triangle_count(), 12);
        // Camera orbit with unchanged mesh must reuse BVH with 0 work
        assert_eq!(bvh.build_or_refit(&tri0), BvhUpdateOutcome::Reused);

        // Deform vertices (preserve topology): must Refit, not Rebuild
        for p in &mut cube.positions {
            p.x += 0.75;
            p.y *= 1.5;
        }
        let tri1 = cube.triangulate();
        assert_eq!(bvh.build_or_refit(&tri1), BvhUpdateOutcome::Refitted);
        let (bmin, bmax) = bvh.bounds();
        assert!((bmin[0] - (-0.25)).abs() < 1e-4);
        assert!((bmax[0] - 1.75).abs() < 1e-4);
        assert!((bmax[1] - 1.5).abs() < 1e-4);
    }

    #[test]
    fn hdr_output_preserves_unclamped_dynamic_range_and_deterministic_repeatability() {
        let sphere = primitive_ico_sphere(1.0, 1).triangulate();
        let config = PathTracerConfig {
            width: 24,
            height: 24,
            samples_per_pixel: 4,
            max_bounces: 3,
            seed: 0xfeed_1234,
            enable_denoiser: true,
            view_transform: ViewTransform::AgX,
            camera: PathTracerCamera {
                eye: Vec3::new(0.0, 1.5, 4.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_degrees: 60.0,
            },
            default_material: PathTracerMaterial {
                base_color: Vec3::new(0.95, 0.85, 0.7),
                metallic: 0.1,
                roughness: 0.2,
            },
        };

        let hdr1 = bake_pathtraced_hdr_f32(&sphere, &config);
        let hdr2 = bake_pathtraced_hdr_f32(&sphere, &config);
        assert_eq!(hdr1, hdr2);
        assert_eq!(hdr1.len(), 24 * 24);
        let peak = hdr1
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .fold(0.0_f32, f32::max);
        assert!(
            peak > 1.0,
            "HDR linear radiance should exceed 1.0 under sun/sky lighting, got {peak}"
        );
    }

    #[test]
    fn emissive_nee_and_dielectric_glass_spectral_transport() {
        // Glass sphere above a floor plane illuminated by an emissive quad
        let mut sphere = primitive_ico_sphere(0.8, 1).triangulate();
        sphere.material_slots = vec![0; sphere.indices.len() / 3];

        let mut floor = primitive_plane(8.0).triangulate();
        for p in &mut floor.positions {
            p.y -= 1.0;
        }
        floor.material_slots = vec![1; floor.indices.len() / 3];

        let mut light = primitive_plane(1.5).triangulate();
        for p in &mut light.positions {
            p.y += 3.0;
        }
        // Flip light winding so normal points -Y toward the scene
        for chunk in light.indices.chunks_exact_mut(3) {
            chunk.swap(1, 2);
        }
        for n in &mut light.normals {
            *n = -*n;
        }
        light.material_slots = vec![2; light.indices.len() / 3];

        let mut merged = TriangulatedMesh::default();
        for sub in [&sphere, &floor, &light] {
            let base = merged.positions.len() as u32;
            merged.positions.extend_from_slice(&sub.positions);
            merged.normals.extend_from_slice(&sub.normals);
            merged.uvs.extend_from_slice(&sub.uvs);
            merged.indices.extend(sub.indices.iter().map(|&i| i + base));
            merged.material_slots.extend_from_slice(&sub.material_slots);
        }

        let bvh = SahBvh::build(&merged);
        let scene = PathTracerSceneSettings {
            materials: vec![
                PathTracerPbrMaterial::glass(Vec3::new(0.95, 0.98, 1.0), 1.52, 0.02, 0.025),
                PathTracerPbrMaterial {
                    base_color: Vec3::new(0.7, 0.7, 0.75),
                    roughness: 0.6,
                    ..Default::default()
                },
                PathTracerPbrMaterial::emissive(Vec3::new(1.0, 0.9, 0.8), 12.0),
            ],
            enable_spectral_hero_wavelength: true,
            enable_nee_mis: true,
            ..Default::default()
        };
        let config = PathTracerConfig {
            width: 32,
            height: 24,
            samples_per_pixel: 8,
            max_bounces: 6,
            seed: 0xbeef_9001,
            enable_denoiser: false,
            view_transform: ViewTransform::AgX,
            camera: PathTracerCamera {
                eye: Vec3::new(0.0, 0.8, 3.8),
                target: Vec3::new(0.0, -0.2, 0.0),
                up: Vec3::Y,
                fov_degrees: 55.0,
            },
            default_material: PathTracerMaterial::default(),
        };

        let hdr = bake_pathtraced_scene_hdr_f32(&bvh, &scene, &config);
        assert_eq!(hdr.len(), 32 * 24);
        assert!(
            hdr.iter()
                .all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0))
        );
        let rgba8 = tonemap_hdr_to_rgba8(&hdr, config.view_transform, scene.exposure_ev);
        assert_eq!(rgba8.len(), 32 * 24 * 4);
    }

    /// Room lit only by the sky through a hole in its wall.
    #[test]
    fn portals_clean_up_a_room_without_changing_its_light() {
        let mut mesh = TriangulatedMesh::default();
        let mut quad = |p: [Vec3; 4]| {
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
            let first = mesh.positions.len() as u32;
            for q in p {
                mesh.positions.push(q);
                mesh.normals.push(n);
                mesh.uvs.push([0.0; 2]);
            }
            mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
            mesh.material_slots.extend([0, 0]);
        };
        let v = Vec3::new;
        quad([
            v(-2.0, 0.0, 2.0),
            v(2.0, 0.0, 2.0),
            v(2.0, 0.0, -2.0),
            v(-2.0, 0.0, -2.0),
        ]);
        quad([
            v(-2.0, 2.5, -2.0),
            v(2.0, 2.5, -2.0),
            v(2.0, 2.5, 2.0),
            v(-2.0, 2.5, 2.0),
        ]);
        quad([
            v(-2.0, 0.0, -2.0),
            v(2.0, 0.0, -2.0),
            v(2.0, 2.5, -2.0),
            v(-2.0, 2.5, -2.0),
        ]);
        quad([
            v(-2.0, 0.0, 2.0),
            v(-2.0, 0.0, -2.0),
            v(-2.0, 2.5, -2.0),
            v(-2.0, 2.5, 2.0),
        ]);
        quad([
            v(-2.0, 0.0, 2.0),
            v(-2.0, 2.5, 2.0),
            v(2.0, 2.5, 2.0),
            v(2.0, 0.0, 2.0),
        ]);
        // the wall at x = 2 with a window of 1 m
        quad([
            v(2.0, 0.0, -2.0),
            v(2.0, 0.0, 2.0),
            v(2.0, 1.0, 2.0),
            v(2.0, 1.0, -2.0),
        ]);
        quad([
            v(2.0, 2.0, -2.0),
            v(2.0, 2.0, 2.0),
            v(2.0, 2.5, 2.0),
            v(2.0, 2.5, -2.0),
        ]);
        quad([
            v(2.0, 1.0, -2.0),
            v(2.0, 1.0, -0.5),
            v(2.0, 2.0, -0.5),
            v(2.0, 2.0, -2.0),
        ]);
        quad([
            v(2.0, 1.0, 0.5),
            v(2.0, 1.0, 2.0),
            v(2.0, 2.0, 2.0),
            v(2.0, 2.0, 0.5),
        ]);
        let bvh = SahBvh::build(&mesh);
        let shot = |portals: Vec<PathTracerPortal>| {
            let scene = PathTracerSceneSettings {
                sun_light: PathTracerDirectionalLight {
                    enabled: false,
                    ..Default::default()
                },
                portals,
                ..Default::default()
            };
            let config = |seed| PathTracerConfig {
                seed,
                width: 24,
                height: 24,
                samples_per_pixel: 256,
                // long paths: aiming sees one bounce further than chance does
                max_bounces: 14,
                enable_denoiser: false,
                camera: PathTracerCamera {
                    eye: v(-1.8, 1.4, 0.0),
                    target: v(0.0, 0.6, 0.0),
                    up: Vec3::Y,
                    fov_degrees: 40.0,
                },
                ..Default::default()
            };
            // two pictures with other dice differ only in their noise
            let p = bake_pathtraced_scene_hdr_f32(&bvh, &scene, &config(1));
            let q = bake_pathtraced_scene_hdr_f32(&bvh, &scene, &config(2));
            let mean = p.iter().chain(&q).map(|c| c[1]).sum::<f32>() / (2 * p.len()) as f32;
            let rough = p
                .iter()
                .zip(&q)
                .map(|(a, b)| (a[1] - b[1]).abs())
                .sum::<f32>()
                / p.len() as f32;
            (mean, rough / mean)
        };
        let (plain, noisy) = shot(Vec::new());
        let (aimed, clean) = shot(vec![PathTracerPortal {
            center: v(2.0, 1.5, 0.0),
            half_u: v(0.0, 0.5, 0.0),
            half_v: v(0.0, 0.0, 0.5),
        }]);
        assert!(
            (plain / aimed - 1.0).abs() < 0.04,
            "same light: {plain} and {aimed}"
        );
        assert!(clean < noisy * 0.9, "less noise: {noisy} to {clean}");
    }
}
