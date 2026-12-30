// SPDX-License-Identifier: MPL-2.0
//! Tessera scatter: draw hundreds of thousands of instances of many small prototype meshes
//! (moss tufts, leaves, twigs, roots, stones, clods) with GPU frustum culling and a per-instance
//! LOD pick by projected size: one compute pass writes compacted visible
//! lists and indirect draw arguments, then one indexed indirect draw per (prototype, LOD).
//!
//! * Each prototype brings its own LOD list (LOD 0 = full). LOD `l` is used while the instance's
//!   projected bounding-sphere diameter is at least [`ScatterLod::min_px`]; below the last LOD's
//!   `min_px` the instance is dropped (the ground's own shading takes over). Leaves and moss must
//!   bring their own LODs: edge-collapse simplification of thin, disconnected cards erodes their
//!   area and makes litter look bald at distance.
//! * Two-sided prototypes draw without back-face culling, with the normal flipped on back faces
//!   and a wrap term so thin blades and leaves let sunlight through.
//! * Shading of the surface is the caller's: a WGSL function
//!   `fn scatter_material(s: ScatterSurface) -> vec4f` (rgb albedo in linear space, alpha =
//!   ambient occlusion) appended to the shader. [`DEFAULT_MATERIAL_WGSL`] is a plain fallback.
//! * [`select_cpu`] is the exact CPU reference of the GPU selection, for tests and tools.
//!
//! * [`ScatterRenderer::with_sun_shadows`] adds soft sun shadows: the same instances, culled a
//!   second time for the sun's view and drawn at the detail the camera sees. Other renderers can
//!   draw into the same map.
//! * [`ScatterRenderer::with_options`] adds depth-only views (your own shadow maps, each with
//!   its own frustum and LOD bias), output into the caller's own G-buffer, and a caller bind group.
//! * [`ScatterRenderer::set_ground`] ties the scatter to a [`GroundMap`]: dig, step or pile up
//!   soil there and the floor, plants and litter answer on the GPU, with only the changed tiles
//!   sent.
//! * [`ScatterRenderer::set_sway`] and [`ScatterRenderer::set_wind`] let plants bend in a gusty
//!   wind, with their shadows. Trodden plants lie still.
//!
//! Layouts are `repr(C)` and renderer-neutral: [`ScatterInstance`] is 64 bytes, [`ScatterVertex`] 36 bytes, indices are `u32`.
//! On the card a vertex takes 40 bytes in three buffers, with its normal in 16 bits a number.

use std::fmt;

use bytemuck::{Pod, Zeroable};

mod gpu;
mod ground;
mod wind;
pub mod camera;
pub mod undergrowth;
#[cfg(any(test, feature = "demo"))]
pub mod demo_scene;
pub use foreplay_ground::{Cell as GroundCell, GroundMap, Wind};
pub use ground::{respond, GroundResponse};
pub use wind::Sway;
pub use gpu::{gbuffer_shader, ScatterOptions, ScatterOutput, ScatterRenderer, ScatterStats, SHADOW_FORMAT};

/// One placed copy of a prototype. 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ScatterInstance {
    /// Rows of the 3x4 object-to-world matrix; translation in column 3.
    pub m: [[f32; 4]; 3],
    /// Index into the prototype list.
    pub proto: u32,
    /// Free per-instance random seed (colour variation etc.), passed to the material.
    pub seed: u32,
    /// Free material parameter (soil layer, leaf decay, moss kind...).
    pub a: f32,
    /// Pore wetness 0..1, passed to the material.
    pub sat: f32,
}

/// Prototype vertex. 36 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ScatterVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Free per-vertex value for the material (e.g. height along a blade).
    pub aux: f32,
}

/// One level of detail of a prototype.
#[derive(Clone, Debug, Default)]
pub struct ScatterLod {
    pub vertices: Vec<ScatterVertex>,
    pub indices: Vec<u32>,
    /// Smallest projected bounding-sphere diameter, in pixels, at which this LOD is used.
    pub min_px: f32,
}

/// Added to [`ScatterPrototype::material`]: one looks through it, as through a window pane. It is
/// drawn after everything else over what is behind it, by the alpha of the first colour target
/// (whose colour is already multiplied by it). It leaves depth and the other targets alone, is not
/// in the depth-only views and so casts no shadow. The material does not see this bit. The first
/// target must be a format that blends.
pub const SEE_THROUGH: u32 = 1 << 31;

/// A mesh with its LOD list.
#[derive(Clone, Debug, Default)]
pub struct ScatterPrototype {
    /// LOD 0 first; `min_px` must fall strictly from one LOD to the next.
    pub lods: Vec<ScatterLod>,
    /// Material kind handed to `scatter_material`, below 2^31; see [`SEE_THROUGH`].
    pub material: u32,
    /// Draw both faces (leaves, moss blades, grass).
    pub two_sided: bool,
}

/// Camera for one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterCamera {
    /// Column-major view-projection with wgpu clip depth 0..1 (e.g. glam `to_cols_array_2d`).
    pub view_proj: [[f32; 4]; 4],
    pub position: [f32; 3],
    /// Viewport height in pixels / (2 tan(fovy / 2)): pixels per metre at 1 m distance.
    pub proj_scale: f32,
}

/// Simple outdoor light for the built-in lighting around the caller's material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterLight {
    /// Direction towards the sun (need not be normalised).
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    /// How much sun passes through two-sided leaves and blades from behind (0..1).
    pub translucency: f32,
    pub sky_color: [f32; 3],
    pub ground_color: [f32; 3],
}

/// The part of the world that gets sun shadows: a ball around `center`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunShadow {
    pub center: [f32; 3],
    /// Half the width of the square the map covers, in metres.
    pub radius: f32,
    /// How far towards the sun casters are looked for (tree tops), in metres.
    pub reach: f32,
    /// Penumbra half-width in metres.
    pub softness: f32,
}

impl Default for ScatterLight {
    fn default() -> Self {
        Self {
            sun_dir: [0.4, 0.8, 0.3],
            sun_color: [1.5, 1.4, 1.25],
            translucency: 0.35,
            sky_color: [0.30, 0.36, 0.45],
            ground_color: [0.18, 0.15, 0.11],
        }
    }
}

/// Neutral fallback material: albedo from the material kind, darkened at the prototype's base.
pub const DEFAULT_MATERIAL_WGSL: &str = r"
fn scatter_hash(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
fn scatter_material(s: ScatterSurface) -> vec4f {
    var base = vec3f(0.30, 0.24, 0.16);
    if (s.material == 1u) { base = vec3f(0.10, 0.22, 0.05); }
    if (s.material == 2u) { base = vec3f(0.36, 0.22, 0.10); }
    if (s.material == 3u) { base = vec3f(0.33, 0.32, 0.30); }
    let v = 0.75 + 0.5 * scatter_hash(s.seed);
    let wet = 1.0 - 0.45 * s.sat;
    let ao = clamp(0.35 + 0.65 * s.aux, 0.0, 1.0);
    return vec4f(base * v * wet, ao);
}
";

/// Why a scatter set could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScatterError(pub String);

impl fmt::Display for ScatterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ScatterError {}

/// Object-space bounding sphere of a prototype over all its LODs.
#[must_use]
pub fn prototype_bounds(p: &ScatterPrototype) -> ([f32; 3], f32) {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for v in p.lods.iter().flat_map(|l| l.vertices.iter()) {
        for k in 0..3 {
            lo[k] = lo[k].min(v.pos[k]);
            hi[k] = hi[k].max(v.pos[k]);
        }
    }
    if lo[0] > hi[0] {
        return ([0.0; 3], 0.0);
    }
    let c = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let mut r2 = 0.0f32;
    for v in p.lods.iter().flat_map(|l| l.vertices.iter()) {
        let d = [v.pos[0] - c[0], v.pos[1] - c[1], v.pos[2] - c[2]];
        r2 = r2.max(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    }
    (c, r2.sqrt())
}

/// Checks a prototype list; returns the first problem found.
pub fn validate_prototypes(protos: &[ScatterPrototype]) -> Result<(), ScatterError> {
    if protos.is_empty() {
        return Err(ScatterError("no prototypes".into()));
    }
    for (pi, p) in protos.iter().enumerate() {
        if p.lods.is_empty() {
            return Err(ScatterError(format!("prototype {pi} has no LODs")));
        }
        let mut prev = f32::INFINITY;
        for (li, l) in p.lods.iter().enumerate() {
            if l.indices.is_empty() || l.indices.len() % 3 != 0 {
                return Err(ScatterError(format!(
                    "prototype {pi} LOD {li}: {} indices (need a positive multiple of 3)",
                    l.indices.len()
                )));
            }
            if let Some(&bad) = l.indices.iter().find(|&&i| i as usize >= l.vertices.len()) {
                return Err(ScatterError(format!(
                    "prototype {pi} LOD {li}: index {bad} out of range ({} vertices)",
                    l.vertices.len()
                )));
            }
            if l.min_px.is_nan() || l.min_px >= prev || l.min_px < 0.0 {
                return Err(ScatterError(format!(
                    "prototype {pi} LOD {li}: min_px {} must be >= 0 and below the previous LOD's",
                    l.min_px
                )));
            }
            prev = l.min_px;
        }
    }
    Ok(())
}

/// Frustum planes (a, b, c, d; inside where a x + b y + c z + d >= 0) from a column-major
/// view-projection with clip depth 0..1, normalised.
#[must_use]
pub fn frustum_planes(view_proj: &[[f32; 4]; 4]) -> [[f32; 4]; 6] {
    let row = |i: usize| [view_proj[0][i], view_proj[1][i], view_proj[2][i], view_proj[3][i]];
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let mut p = [add(r3, r0), sub(r3, r0), add(r3, r1), sub(r3, r1), r2, sub(r3, r2)];
    for pl in &mut p {
        let n = (pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]).sqrt().max(1e-20);
        for x in pl.iter_mut() {
            *x /= n;
        }
    }
    p
}

/// The LOD each instance gets this frame (`None` = culled), exactly as the GPU pass decides it
/// (same f32 formula; borderline instances may differ by float rounding on some GPUs).
#[must_use]
pub fn select_cpu(
    protos: &[ScatterPrototype],
    instances: &[ScatterInstance],
    camera: &ScatterCamera,
) -> Vec<Option<u8>> {
    pick(protos, instances, camera, |_, _| 0.0)
}

/// What the scatter answers to, for [`select_cpu_in`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Surroundings<'a> {
    /// The ground map and one response per prototype.
    pub ground: Option<(&'a GroundMap, &'a [GroundResponse])>,
    /// One sway per prototype, if there is any wind.
    pub sway: Option<&'a [Sway]>,
}

/// [`select_cpu`] for a scatter with a ground map or wind.
#[must_use]
pub fn select_cpu_in(
    protos: &[ScatterPrototype],
    instances: &[ScatterInstance],
    camera: &ScatterCamera,
    around: &Surroundings<'_>,
) -> Vec<Option<u8>> {
    let how = |proto: usize| around.ground.map_or(GroundResponse::Ignore, |(_, r)| r[proto]);
    let moved = around.ground.map_or(0.0, |(map, _)| ground::moved(map.cells()));
    let stand = |i: &ScatterInstance| match around.ground {
        Some((map, r)) => respond(i, *r.get(i.proto as usize)?, map),
        None => Some(*i),
    };
    let stand: Vec<_> = instances.iter().map(stand).collect();
    let placed: Vec<ScatterInstance> = stand.iter().zip(instances).map(|(s, i)| s.unwrap_or(*i)).collect();
    let slack = |proto: usize, r: f32| ground::slack(how(proto), moved, r) + around.sway.map_or(0.0, |s| s[proto].slack(r));
    pick(protos, &placed, camera, slack).into_iter().zip(stand).map(|(l, s)| s.and(l)).collect()
}

fn pick(protos: &[ScatterPrototype], instances: &[ScatterInstance], camera: &ScatterCamera, slack: impl Fn(usize, f32) -> f32) -> Vec<Option<u8>> {
    let bounds: Vec<([f32; 3], f32)> = protos.iter().map(prototype_bounds).collect();
    let planes = frustum_planes(&camera.view_proj);
    instances
        .iter()
        .map(|inst| {
            let p = protos.get(inst.proto as usize)?;
            let m = &inst.m;
            if !m.iter().flatten().all(|x| x.is_finite()) {
                return None;
            }
            let (c0, r0) = bounds[inst.proto as usize];
            let c = [
                m[0][0] * c0[0] + m[0][1] * c0[1] + m[0][2] * c0[2] + m[0][3],
                m[1][0] * c0[0] + m[1][1] * c0[1] + m[1][2] * c0[2] + m[1][3],
                m[2][0] * c0[0] + m[2][1] * c0[1] + m[2][2] * c0[2] + m[2][3],
            ];
            let col = |j: usize| m[0][j] * m[0][j] + m[1][j] * m[1][j] + m[2][j] * m[2][j];
            let scale = col(0).max(col(1)).max(col(2)).sqrt();
            if !(scale > 0.0 && scale.is_finite()) {
                return None;
            }
            let r = r0 * scale;
            if !c.iter().all(|x| x.is_finite()) || !r.is_finite() {
                return None;
            }
            let reach = r + slack(inst.proto as usize, r);
            for pl in &planes {
                if pl[0] * c[0] + pl[1] * c[1] + pl[2] * c[2] + pl[3] < -reach {
                    return None;
                }
            }
            let d = [c[0] - camera.position[0], c[1] - camera.position[1], c[2] - camera.position[2]];
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-4);
            let px = 2.0 * r * camera.proj_scale / dist;
            if !px.is_finite() {
                return None;
            }
            p.lods.iter().position(|l| px >= l.min_px).map(|l| l as u8)
        })
        .collect()
}

#[cfg(test)]
mod tests;
