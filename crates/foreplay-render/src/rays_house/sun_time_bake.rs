// SPDX-License-Identifier: MPL-2.0
//! Rays House static-sun tier: Matsynth sun-time maps for static geometry.
//!
//! A point on static geometry under a sun that moves along its real path is lit from the
//! moment the sun rises above whatever is behind it until it sets behind something else, with
//! at most one gap while some object passes in front. Matsynth's object bake
//! (`matsynth::object::SunPath`) stores those four hour angles per season row (5 rows), so the
//! sun's shadow on any static receiver, at any time of day or year, is a table lookup with a
//! soft penumbra: **zero shadow rays per frame**, no shadow map, no aliasing, no cascades.
//! The same bake gives cosine-weighted sky visibility and a bent normal for sky light.
//!
//! Where it beats rays: static-on-static sun shadows and sky occlusion (most of a level).
//! Where rays still win: anything that moves (characters, vehicles, splats in wind), and
//! lights that are not the sun. Use [`StaticSunBake::sun_visibility`] for static receivers whose
//! sun occluders are all static, and keep Rays House shadow rays for the rest.

use foreplay_matsynth::bvh::Ray as MsRay;
use foreplay_matsynth::mesh::{v3, Mesh as MsMesh, V3};
use foreplay_matsynth::object::{cosine_dir, hammersley, Scene as MsScene, SunPath, SunTimes};
use bevy_math::Vec3;

use crate::gpu_pathtracer::GpuPathTriangle;

/// Baked sun and sky terms for a set of sample points on static geometry.
#[derive(Clone, Debug)]
pub struct StaticSunBake {
    /// Site latitude (degrees).
    pub lat_deg: f32,
    /// Sample positions (world space).
    pub points: Vec<Vec3>,
    /// Sample normals (unit).
    pub normals: Vec<Vec3>,
    /// Cosine-weighted sky visibility, `0..=1`.
    pub sky_vis: Vec<f32>,
    /// Bent normal (mean unoccluded direction, unit).
    pub bent: Vec<Vec3>,
    /// Sun-time rows per point: `[on, off, gap_on, gap_off]` hour angles for each of
    /// [`SunPath::SEASONS`] declinations.
    pub sun_times: Vec<SunTimes>,
    /// Shadow/sky rays spent once, at bake time.
    pub bake_rays: u64,
}

/// Bake settings.
#[derive(Clone, Copy, Debug)]
pub struct StaticSunBakeParams {
    /// Site latitude (degrees, north positive).
    pub lat_deg: f32,
    /// Cosine-weighted sky rays per point.
    pub sky_rays: u32,
    /// Offset along the normal before tracing (metres).
    pub bias_m: f32,
}

impl Default for StaticSunBakeParams {
    fn default() -> Self {
        Self { lat_deg: 45.0, sky_rays: 64, bias_m: 1e-3 }
    }
}

#[inline]
fn to_ms(v: Vec3) -> V3 {
    v3(v.x, v.y, v.z)
}

#[inline]
fn from_ms(v: V3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// Build Matsynth's BVH scene from Rays House triangles (world space, unwelded).
#[must_use]
pub fn matsynth_scene_from_triangles(triangles: &[GpuPathTriangle]) -> MsScene {
    let mut mesh = MsMesh::default();
    for t in triangles {
        let base = mesh.pos.len() as u32;
        for (p, n) in [(t.p0, t.n0), (t.p1, t.n1), (t.p2, t.n2)] {
            mesh.pos.push(v3(p[0], p[1], p[2]));
            mesh.nrm.push(v3(n[0], n[1], n[2]).norm());
            mesh.uv.push([0.0, 0.0]);
        }
        mesh.tris.push([base, base + 1, base + 2]);
    }
    MsScene::new(vec![mesh])
}

/// Bake sky visibility, bent normal and sun-time rows at `samples` (`(position, normal)`)
/// against every triangle in `occluders`.
#[must_use]
pub fn bake_static_sun(
    occluders: &[GpuPathTriangle],
    samples: &[(Vec3, Vec3)],
    params: StaticSunBakeParams,
) -> StaticSunBake {
    let scene = matsynth_scene_from_triangles(occluders);
    let path = SunPath::new(params.lat_deg);
    let mut rays = 0u64;
    let mut out = StaticSunBake {
        lat_deg: params.lat_deg,
        points: Vec::with_capacity(samples.len()),
        normals: Vec::with_capacity(samples.len()),
        sky_vis: Vec::with_capacity(samples.len()),
        bent: Vec::with_capacity(samples.len()),
        sun_times: Vec::with_capacity(samples.len()),
        bake_rays: 0,
    };
    for (i, &(p, n)) in samples.iter().enumerate() {
        let n = n.normalize_or_zero();
        let o = to_ms(p + n * params.bias_m);
        let nm = to_ms(n);
        let mut open = 0u32;
        let mut bent = V3::default();
        let rot = ((i as f32 * 0.618_034).fract(), (i as f32 * 0.414_214).fract());
        for k in 0..params.sky_rays {
            let (u1, u2) = hammersley(k, params.sky_rays, rot.0, rot.1);
            let d = cosine_dir(nm, u1, u2);
            rays += 1;
            if scene.trace(&MsRay { o, d }, 1e4).is_none() {
                open += 1;
                bent += d;
            }
        }
        let vis = open as f32 / params.sky_rays.max(1) as f32;
        let bent = if open > 0 { from_ms(bent).normalize_or(n) } else { n };

        let mut times: SunTimes = [0.0; 4 * SunPath::SEASONS];
        for (row, &dec) in SunPath::DECS.iter().enumerate() {
            let mut lit = |s: V3| {
                rays += 1;
                scene.trace(&MsRay { o, d: s }, 1e4).is_none()
            };
            let (t, _) = path.times(dec, &mut lit);
            times[4 * row..4 * row + 4].copy_from_slice(&t);
        }

        out.points.push(p);
        out.normals.push(n);
        out.sky_vis.push(vis);
        out.bent.push(bent);
        out.sun_times.push(times);
    }
    out.bake_rays = rays;
    out
}

impl StaticSunBake {
    /// Direction to the sun at declination `dec` and hour angle `hour` (radians) for this site.
    #[must_use]
    pub fn sun_dir(&self, dec: f32, hour: f32) -> Vec3 {
        from_ms(SunPath::new(self.lat_deg).dir(dec, hour))
    }

    /// Sun visibility (`0..=1`, soft-edged) of sample `i`: no rays.
    #[must_use]
    pub fn sun_visibility(&self, i: usize, dec: f32, hour: f32) -> f32 {
        SunPath::lookup(&self.sun_times[i], dec, hour)
    }

    /// Bytes per sample at full `f32` precision (sun rows + sky vis + bent normal).
    #[must_use]
    pub const fn bytes_per_sample() -> usize {
        (4 * SunPath::SEASONS + 1 + 3) * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays_house::backend::{Cwbvh8ComputeBackend, RayBackend, RayQueryDesc};
    use crate::rays_house::scene_contract::{ContractMeshAsset, GpuMaterialDesc, GpuSceneContract};
    use crate::WgpuRenderDevice;
    use bevy_math::Mat4;

    fn tri(a: Vec3, b: Vec3, c: Vec3) -> GpuPathTriangle {
        let n = (b - a).cross(c - a).normalize();
        let nn = [n.x, n.y, n.z, 0.0];
        GpuPathTriangle {
            p0: [a.x, a.y, a.z, 1.0],
            p1: [b.x, b.y, b.z, 1.0],
            p2: [c.x, c.y, c.z, 1.0],
            n0: nn,
            n1: nn,
            n2: nn,
            albedo: [0.6, 0.6, 0.6, 1.0],
            ..Default::default()
        }
    }

    /// Axis-aligned box as 12 outward-facing triangles.
    fn boxed(lo: Vec3, hi: Vec3) -> Vec<GpuPathTriangle> {
        let c = |x: usize, y: usize, z: usize| {
            Vec3::new([lo.x, hi.x][x], [lo.y, hi.y][y], [lo.z, hi.z][z])
        };
        let quads = [
            [c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)], // +z
            [c(1, 0, 0), c(0, 0, 0), c(0, 1, 0), c(1, 1, 0)], // -z
            [c(1, 0, 1), c(1, 0, 0), c(1, 1, 0), c(1, 1, 1)], // +x
            [c(0, 0, 0), c(0, 0, 1), c(0, 1, 1), c(0, 1, 0)], // -x
            [c(0, 1, 1), c(1, 1, 1), c(1, 1, 0), c(0, 1, 0)], // +y
            [c(0, 0, 0), c(1, 0, 0), c(1, 0, 1), c(0, 0, 1)], // -y
        ];
        quads
            .iter()
            .flat_map(|q| [tri(q[0], q[1], q[2]), tri(q[0], q[2], q[3])])
            .collect()
    }

    fn courtyard() -> Vec<GpuPathTriangle> {
        let mut t = vec![
            tri(Vec3::new(-4.0, 0.0, -4.0), Vec3::new(-4.0, 0.0, 4.0), Vec3::new(4.0, 0.0, 4.0)),
            tri(Vec3::new(-4.0, 0.0, -4.0), Vec3::new(4.0, 0.0, 4.0), Vec3::new(4.0, 0.0, -4.0)),
        ];
        t.extend(boxed(Vec3::new(-0.3, 0.0, -0.3), Vec3::new(0.3, 2.0, 0.3))); // pillar
        t.extend(boxed(Vec3::new(-2.5, 0.0, -2.4), Vec3::new(2.5, 1.5, -2.1))); // wall
        t.extend(boxed(Vec3::new(1.4, 1.2, 0.8), Vec3::new(2.6, 1.3, 2.0))); // canopy slab
        t.extend(boxed(Vec3::new(1.45, 0.0, 0.85), Vec3::new(1.55, 1.2, 0.95))); // its post
        t
    }

    /// Sun-time bake agrees with Rays House GPU shadow rays for static geometry over a whole
    /// year of sun positions, while costing zero rays per frame.
    #[test]
    fn sun_time_bake_matches_gpu_shadow_rays_over_a_year_with_zero_frame_rays() {
        let tris = courtyard();
        let mut samples = Vec::new();
        let g = 28;
        for iz in 0..g {
            for ix in 0..g {
                let x = -3.6 + 7.2 * (ix as f32 + 0.5) / g as f32;
                let z = -3.6 + 7.2 * (iz as f32 + 0.5) / g as f32;
                samples.push((Vec3::new(x, 0.0, z), Vec3::Y));
            }
        }
        // Points on the wall's sunny (+z) face too.
        for iy in 0..6 {
            for ix in 0..12 {
                let x = -2.3 + 4.6 * (ix as f32 + 0.5) / 12.0;
                let y = 0.1 + 1.3 * (iy as f32 + 0.5) / 6.0;
                samples.push((Vec3::new(x, y, -2.1), Vec3::Z));
            }
        }

        let t0 = std::time::Instant::now();
        let bake = bake_static_sun(&tris, &samples, StaticSunBakeParams::default());
        let bake_ms = t0.elapsed().as_secs_f64() * 1e3;

        let rd = WgpuRenderDevice::new_or_fallback();
        let mut scene = GpuSceneContract::new();
        let mid = scene.alloc_mesh_id();
        let mat = scene.alloc_material_id();
        let iid = scene.alloc_instance_id();
        scene.upsert_material(mat, GpuMaterialDesc::pbr([0.6, 0.6, 0.6], 0.8, 0.0));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(mid, tris.clone(), None));
        scene.upsert_instance(iid, mid, mat, Mat4::IDENTITY, 0);
        let mut backend = Cwbvh8ComputeBackend::new(&rd);
        backend.sync_scene(&mut scene).expect("sync");

        let (mut agree, mut total, mut frames) = (0usize, 0usize, 0usize);
        let (mut gpu_ms, mut lookup_ms) = (0.0f64, 0.0f64);
        let mut frame_rays = 0usize;
        for &dec in &SunPath::DECS {
            for k in 0..15 {
                let hour = -2.0 + 4.0 * k as f32 / 14.0;
                let s = bake.sun_dir(dec, hour);
                if s.y < 0.08 {
                    continue;
                }
                frames += 1;
                let rays: Vec<RayQueryDesc> = bake
                    .points
                    .iter()
                    .zip(&bake.normals)
                    .map(|(p, n)| {
                        let o = *p + *n * 1e-3;
                        RayQueryDesc {
                            origin_tmin: [o.x, o.y, o.z, 1e-4],
                            dir_tmax: [s.x, s.y, s.z, 1e4],
                            flags_mask_tag: [1, 0xFF, 0, 0],
                        }
                    })
                    .collect();
                frame_rays += rays.len();
                let tg = std::time::Instant::now();
                let hits = backend.trace_rays(&rays).expect("gpu shadow rays");
                gpu_ms += tg.elapsed().as_secs_f64() * 1e3;
                let tl = std::time::Instant::now();
                let baked: Vec<f32> =
                    (0..bake.points.len()).map(|i| bake.sun_visibility(i, dec, hour)).collect();
                lookup_ms += tl.elapsed().as_secs_f64() * 1e3;
                for (i, h) in hits.iter().enumerate() {
                    if bake.normals[i].dot(s) <= 0.0 {
                        continue; // back-facing: both answers are "no sun".
                    }
                    let gpu_lit = !h.is_hit();
                    let v = baked[i];
                    // Inside the soft penumbra both answers are fine.
                    if (0.2..=0.8).contains(&v) {
                        continue;
                    }
                    total += 1;
                    if (v > 0.5) == gpu_lit {
                        agree += 1;
                    }
                }
            }
        }
        let agreement = agree as f64 / total.max(1) as f64;
        let occluded_sky = bake.sky_vis.iter().filter(|&&v| v < 0.9).count();
        println!(
            "[SunTimeBake] points={} bake={:.1} ms ({} rays once) | {} sun positions: agreement {:.2}% of {} \
             decided samples | per frame: baked 0 rays ({:.3} ms CPU lookup) vs GPU {} shadow rays ({:.3} ms) \
             | {} B/point | sky-occluded points {}",
            bake.points.len(),
            bake_ms,
            bake.bake_rays,
            frames,
            agreement * 100.0,
            total,
            lookup_ms / frames as f64,
            frame_rays / frames.max(1),
            gpu_ms / frames as f64,
            StaticSunBake::bytes_per_sample(),
            occluded_sky,
        );
        assert!(frames >= 40, "too few sun positions above the horizon: {frames}");
        assert!(total > 20_000, "too few decided samples: {total}");
        assert!(agreement >= 0.985, "sun-time bake disagrees with GPU shadow rays: {agreement}");
        assert!(occluded_sky > 50, "sky visibility should see the pillar, wall and canopy");
    }
}
