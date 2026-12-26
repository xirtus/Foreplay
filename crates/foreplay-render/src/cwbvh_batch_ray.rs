// SPDX-License-Identifier: MPL-2.0
//! Zero-allocation `Cwbvh8` batch raycaster and real-time acoustic environment prober.
//!
//! Batches ballistic projectiles, AI sightlines, crowd ground probes, and Fibonacci-sphere
//! acoustic environment rays against [`TlasBlasCache`] using a pre-allocated reusable hit buffer.

use std::collections::HashMap;
use std::time::Instant;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu_pathtracer::GpuPathTriangle;
use crate::rays_house::backend::{
    TlasBvh2Node, build_tlas_bvh2_from_bounds_into, traverse_tlas_bvh2,
};
use crate::sexos_gpu::{Cwbvh8Node, TlasBlasCache};
use crate::{RenderHardwareError, WgpuRenderDevice};

/// Speed of sound in air at ~20 °C (meters per second).
const SPEED_OF_SOUND_MPS: f32 = 343.0;
/// Standard seawater index of refraction (`n_water ≈ 1.333`).
pub const NEPTUNE_SEAWATER_IOR: f32 = 1.333;

/// Semantic category for a batched world-space ray query.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum BatchRayKind {
    #[default]
    BallisticProjectile,
    AiSightline,
    CrowdGroundProbe,
    AcousticProbe,
    /// Neptune underwater/caustic refraction & Beer-Lambert transmittance ray.
    CausticRefraction,
}

impl BatchRayKind {
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::BallisticProjectile => 0,
            Self::AiSightline => 1,
            Self::CrowdGroundProbe => 2,
            Self::AcousticProbe => 3,
            Self::CausticRefraction => 4,
        }
    }
}

/// Neptune water interface and Jerlov optical attenuation parameters for [`BatchRayKind::CausticRefraction`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeptuneCausticParams {
    /// World-space Y height of the water surface plane (meters).
    pub water_level_y: f32,
    /// Water index of refraction (default `1.333`).
    pub water_ior: f32,
    /// Jerlov spectral absorption+scattering coefficients `[sigma_r, sigma_g, sigma_b]` (1/m).
    pub jerlov_sigma_rgb: [f32; 3],
    /// Caustic focusing gain applied to refracted seabed illumination.
    pub caustic_focus_gain: f32,
}

impl Default for NeptuneCausticParams {
    fn default() -> Self {
        Self {
            water_level_y: 0.0,
            water_ior: NEPTUNE_SEAWATER_IOR,
            jerlov_sigma_rgb: [0.35, 0.085, 0.045],
            caustic_focus_gain: 1.35,
        }
    }
}

/// Per-ray Neptune underwater caustic & Beer-Lambert transmittance sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CausticTransmittanceSample {
    pub transmittance_rgb: [f32; 3],
    pub refracted_dir: Vec3,
    pub submerged_path_m: f32,
    pub caustic_intensity: f32,
    pub seabed_hit: bool,
    pub seabed_t: f32,
}

/// World-space ray query descriptor submitted to [`CwbvhBatchRaycaster`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchRayDesc {
    pub origin: Vec3,
    pub direction: Vec3,
    pub t_max: f32,
    pub kind: BatchRayKind,
    pub user_tag: u32,
}

impl Default for BatchRayDesc {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            direction: Vec3::NEG_Z,
            t_max: 100.0,
            kind: BatchRayKind::BallisticProjectile,
            user_tag: 0,
        }
    }
}

impl BatchRayDesc {
    /// Construct a new batch ray descriptor.
    #[inline]
    #[must_use]
    pub const fn new(
        origin: Vec3,
        direction: Vec3,
        t_max: f32,
        kind: BatchRayKind,
        user_tag: u32,
    ) -> Self {
        Self {
            origin,
            direction,
            t_max,
            kind,
            user_tag,
        }
    }
}

/// Closest-hit result written into [`CwbvhBatchRaycaster::hits`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatchRayHit {
    pub hit: bool,
    pub t: f32,
    pub entity_id: u64,
    pub tri_index: u32,
    pub user_tag: u32,
}

/// Telemetry receipt returned by [`CwbvhBatchRaycaster::cast_batch_tlas`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatchRayReceipt {
    pub rays_cast: usize,
    pub hits_found: usize,
    pub elapsed_us: u64,
    pub rays_per_sec: f64,
}

/// Ray-traced acoustic environment measurements between a sound source and listener.
///
/// Mirrors `foreplay_audio::AcousticEnvironmentSample` on its core 6 scalar fields while
/// extending with multi-bounce early-reflection tap delays and a 16-bin impulse histogram
/// for `foreplay-audio`.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AcousticProbeSnapshot {
    pub direct_occluded: bool,
    pub occlusion_factor: f32,
    pub mean_free_path_m: f32,
    pub open_sky_ratio: f32,
    pub estimated_rt60_secs: f32,
    pub early_reflection_delay_ms: f32,
    /// Up to 8 earliest multi-bounce reflection arrival delays (milliseconds, ascending; `0.0` if unused).
    pub early_reflection_taps_ms: [f32; 8],
    /// Relative energy weights `[0.0, 1.0]` corresponding to `early_reflection_taps_ms`.
    pub early_reflection_tap_gains: [f32; 8],
    /// 16-bin multi-bounce impulse energy histogram (`10 ms` per bin covering `0..160 ms`).
    pub impulse_histogram_bins: [f32; 16],
}

/// Pre-allocated batch raycaster operating over [`TlasBlasCache`] (`Cwbvh8` BLASes + `SoftwareOmm64`).
///
/// Reuses its internal `hits`, `caustic_samples`, `tlas_bvh2_nodes`, and scratch buffers across calls
/// so per-frame batches incur zero heap allocations once warmed up.
#[derive(Clone, Debug)]
pub struct CwbvhBatchRaycaster {
    /// Reusable output buffer populated by [`Self::cast_batch_tlas`] and [`Self::cast_batch_tlas_bvh2`].
    pub hits: Vec<BatchRayHit>,
    /// Reusable output buffer populated for [`BatchRayKind::CausticRefraction`] rays.
    pub caustic_samples: Vec<CausticTransmittanceSample>,
    /// Reusable scratch buffer for [`Self::probe_acoustic_environment`].
    probe_rays: Vec<BatchRayDesc>,
    /// Reusable scratch buffer for multi-bounce acoustic reflection taps.
    bounce_taps: Vec<(f32, f32)>,
    /// Cached hierarchical `TlasBvh2` built from `TlasBlasCache` instance world AABBs.
    tlas_bvh2_nodes: Vec<TlasBvh2Node>,
    /// Reusable scratch buffer holding flattened instance world bounds `[min, max]`.
    tlas_bvh2_bounds: Vec<[[f32; 3]; 2]>,
    tlas_bvh2_structure_version: u64,
    tlas_bvh2_transform_version: u64,
}

impl Default for CwbvhBatchRaycaster {
    fn default() -> Self {
        Self {
            hits: Vec::new(),
            caustic_samples: Vec::new(),
            probe_rays: Vec::new(),
            bounce_taps: Vec::new(),
            tlas_bvh2_nodes: Vec::new(),
            tlas_bvh2_bounds: Vec::new(),
            tlas_bvh2_structure_version: u64::MAX,
            tlas_bvh2_transform_version: u64::MAX,
        }
    }
}

impl CwbvhBatchRaycaster {
    /// Create a batch raycaster with an empty hit buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a batch raycaster with pre-allocated hit capacity for zero-reallocation batches.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            hits: Vec::with_capacity(capacity),
            caustic_samples: Vec::with_capacity(capacity.min(1024)),
            probe_rays: Vec::with_capacity(capacity.min(256)),
            bounce_taps: Vec::with_capacity(256),
            tlas_bvh2_nodes: Vec::new(),
            tlas_bvh2_bounds: Vec::new(),
            tlas_bvh2_structure_version: u64::MAX,
            tlas_bvh2_transform_version: u64::MAX,
        }
    }

    /// Read-only view of the hits produced by the most recent batch cast.
    #[inline]
    #[must_use]
    pub fn hits(&self) -> &[BatchRayHit] {
        &self.hits
    }

    /// Read-only view of the Neptune caustic transmittance samples produced by the last caustic batch.
    #[inline]
    #[must_use]
    pub fn caustic_samples(&self) -> &[CausticTransmittanceSample] {
        &self.caustic_samples
    }

    /// Current pre-allocated capacity of the reusable hit buffer.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.hits.capacity()
    }

    /// Cast a slice of world-space rays against `cache` (with `SoftwareOmm64` alpha cutouts)
    /// and write results into `self.hits`.
    ///
    /// Performs zero reallocations on `self.hits` whenever `self.hits.capacity() >= rays.len()`.
    pub fn cast_batch_tlas(
        &mut self,
        cache: &TlasBlasCache,
        rays: &[BatchRayDesc],
    ) -> BatchRayReceipt {
        cast_slice_into_hits(cache, rays, &mut self.hits)
    }

    /// Cast a slice of world-space rays against `cache` accelerated by a cached hierarchical
    /// [`TlasBvh2Node`] tree, replacing linear `O(N_inst)` instance scans while preserving exact
    /// hit parity and zero reallocations on `self.hits` whenever `self.hits.capacity() >= rays.len()`.
    pub fn cast_batch_tlas_bvh2(
        &mut self,
        cache: &TlasBlasCache,
        rays: &[BatchRayDesc],
    ) -> BatchRayReceipt {
        let start = Instant::now();
        self.sync_tlas_bvh2(cache);
        self.hits.clear();
        if self.hits.capacity() < rays.len() {
            self.hits.reserve(rays.len() - self.hits.len());
        }

        let mut hits_found = 0usize;
        for ray in rays {
            let len_sq = ray.direction.length_squared();
            let result = if len_sq > 1e-12 && ray.t_max > 0.0 && !self.tlas_bvh2_nodes.is_empty() {
                let dir = ray.direction / len_sq.sqrt();
                let mut best_t = ray.t_max;
                let mut best_hit: Option<(f32, u32, usize)> = None;
                let _ = traverse_tlas_bvh2(
                    &self.tlas_bvh2_nodes,
                    ray.origin.to_array(),
                    dir.to_array(),
                    ray.t_max,
                    |inst_idx, cur_t| {
                        let Some(inst) = cache.instances.get(inst_idx as usize) else {
                            return best_t;
                        };
                        let Some(blas) = cache.get_blas(inst.mesh_id) else {
                            return best_t;
                        };
                        let local_origin = inst.world_to_local.transform_point3(ray.origin);
                        let local_dir = inst.world_to_local.transform_vector3(dir);
                        if let Some(hit) =
                            blas.cwbvh
                                .intersect_ray_heterogeneous(local_origin, local_dir, cur_t)
                            && hit.t < best_t
                        {
                            best_t = hit.t;
                            best_hit = Some((hit.t, inst.instance_id, hit.prim_index));
                        }
                        best_t
                    },
                );
                best_hit
            } else {
                None
            };

            match result {
                Some((t, instance_id, tri_idx)) => {
                    hits_found += 1;
                    self.hits.push(BatchRayHit {
                        hit: true,
                        t,
                        entity_id: u64::from(instance_id),
                        tri_index: tri_idx as u32,
                        user_tag: ray.user_tag,
                    });
                }
                None => {
                    self.hits.push(BatchRayHit {
                        hit: false,
                        t: ray.t_max,
                        entity_id: 0,
                        tri_index: 0,
                        user_tag: ray.user_tag,
                    });
                }
            }
        }

        let elapsed = start.elapsed();
        let elapsed_us = elapsed.as_micros() as u64;
        let elapsed_secs = elapsed.as_secs_f64();
        let rays_per_sec = if elapsed_secs > 0.0 {
            rays.len() as f64 / elapsed_secs
        } else {
            0.0
        };

        BatchRayReceipt {
            rays_cast: rays.len(),
            hits_found,
            elapsed_us,
            rays_per_sec,
        }
    }

    /// Rebuild the cached CPU `TlasBvh2` only when `TlasBlasCache` structure or transforms change.
    fn sync_tlas_bvh2(&mut self, cache: &TlasBlasCache) {
        let needs_rebuild = (self.tlas_bvh2_nodes.is_empty() && !cache.instances.is_empty())
            || self.tlas_bvh2_structure_version != cache.structure_version()
            || self.tlas_bvh2_transform_version != cache.transform_version();
        if !needs_rebuild {
            return;
        }
        self.tlas_bvh2_bounds.clear();
        if self.tlas_bvh2_bounds.capacity() < cache.instances.len() {
            self.tlas_bvh2_bounds
                .reserve(cache.instances.len() - self.tlas_bvh2_bounds.capacity());
        }
        for inst in &cache.instances {
            self.tlas_bvh2_bounds.push([
                inst.world_bounds.min.to_array(),
                inst.world_bounds.max.to_array(),
            ]);
        }
        build_tlas_bvh2_from_bounds_into(&self.tlas_bvh2_bounds, &mut self.tlas_bvh2_nodes);
        self.tlas_bvh2_structure_version = cache.structure_version();
        self.tlas_bvh2_transform_version = cache.transform_version();
    }

    /// Cast Neptune underwater/caustic refraction rays (`BatchRayKind::CausticRefraction`)
    /// through the water interface, computing Snell refracted directions, `Cwbvh8` + `SoftwareOmm64`
    /// seabed/kelp hits, and Jerlov RGB Beer-Lambert transmittance into `self.hits` and `self.caustic_samples`.
    pub fn cast_caustic_refraction_batch(
        &mut self,
        cache: &TlasBlasCache,
        rays: &[BatchRayDesc],
        params: &NeptuneCausticParams,
    ) -> BatchRayReceipt {
        let start = Instant::now();
        self.hits.clear();
        if self.hits.capacity() < rays.len() {
            self.hits.reserve(rays.len() - self.hits.len());
        }
        self.caustic_samples.clear();
        if self.caustic_samples.capacity() < rays.len() {
            self.caustic_samples
                .reserve(rays.len() - self.caustic_samples.len());
        }

        let mut hits_found = 0usize;
        let eta = 1.0 / params.water_ior.max(1.0);
        let sigma = params.jerlov_sigma_rgb;

        for ray in rays {
            let dir = ray.direction.normalize_or_zero();
            if dir.length_squared() <= 1e-12 || ray.t_max <= 0.0 {
                self.hits.push(BatchRayHit {
                    hit: false,
                    t: ray.t_max,
                    entity_id: 0,
                    tri_index: 0,
                    user_tag: ray.user_tag,
                });
                self.caustic_samples
                    .push(CausticTransmittanceSample::default());
                continue;
            }

            // Refract across water interface if starting above water_level_y and descending
            let (trace_origin, trace_dir, remaining_t, water_entry_dist) =
                if ray.origin.y > params.water_level_y && dir.y < -1e-4 {
                    let t_surface = (params.water_level_y - ray.origin.y) / dir.y;
                    if t_surface < ray.t_max {
                        let surf_pos = ray.origin + dir * t_surface;
                        let refr = refract_snell(dir, Vec3::Y, eta);
                        (
                            surf_pos + refr * 1e-3,
                            refr,
                            (ray.t_max - t_surface).max(1e-4),
                            t_surface,
                        )
                    } else {
                        (ray.origin, dir, ray.t_max, 0.0)
                    }
                } else {
                    (ray.origin, dir, ray.t_max, 0.0)
                };

            let res = cache.intersect_world(trace_origin, trace_dir, remaining_t);
            match res {
                Some((t_sub, instance_id, tri_idx)) => {
                    hits_found += 1;
                    let total_t = water_entry_dist + t_sub;
                    let submerged_m =
                        if ray.origin.y <= params.water_level_y || water_entry_dist > 0.0 {
                            t_sub.max(0.0)
                        } else {
                            0.0
                        };
                    let trans = [
                        (-sigma[0].max(0.0) * submerged_m).exp(),
                        (-sigma[1].max(0.0) * submerged_m).exp(),
                        (-sigma[2].max(0.0) * submerged_m).exp(),
                    ];
                    let focus = params.caustic_focus_gain
                        * (-0.12 * submerged_m).exp()
                        * (0.4 + 0.6 * trace_dir.y.abs());

                    self.hits.push(BatchRayHit {
                        hit: true,
                        t: total_t,
                        entity_id: u64::from(instance_id),
                        tri_index: tri_idx as u32,
                        user_tag: ray.user_tag,
                    });
                    self.caustic_samples.push(CausticTransmittanceSample {
                        transmittance_rgb: trans,
                        refracted_dir: trace_dir,
                        submerged_path_m: submerged_m,
                        caustic_intensity: focus,
                        seabed_hit: true,
                        seabed_t: t_sub,
                    });
                }
                None => {
                    let submerged_m =
                        if ray.origin.y <= params.water_level_y || water_entry_dist > 0.0 {
                            remaining_t
                        } else {
                            0.0
                        };
                    let trans = [
                        (-sigma[0].max(0.0) * submerged_m).exp(),
                        (-sigma[1].max(0.0) * submerged_m).exp(),
                        (-sigma[2].max(0.0) * submerged_m).exp(),
                    ];
                    self.hits.push(BatchRayHit {
                        hit: false,
                        t: ray.t_max,
                        entity_id: 0,
                        tri_index: 0,
                        user_tag: ray.user_tag,
                    });
                    self.caustic_samples.push(CausticTransmittanceSample {
                        transmittance_rgb: trans,
                        refracted_dir: trace_dir,
                        submerged_path_m: submerged_m,
                        caustic_intensity: 0.0,
                        seabed_hit: false,
                        seabed_t: remaining_t,
                    });
                }
            }
        }

        let elapsed = start.elapsed();
        let elapsed_us = elapsed.as_micros() as u64;
        let elapsed_secs = elapsed.as_secs_f64();
        let rays_per_sec = if elapsed_secs > 0.0 {
            rays.len() as f64 / elapsed_secs
        } else {
            0.0
        };
        BatchRayReceipt {
            rays_cast: rays.len(),
            hits_found,
            elapsed_us,
            rays_per_sec,
        }
    }

    /// Probe direct occlusion, multi-bounce early-reflection tap delays, and a 16-bin impulse
    /// histogram around `source` relative to `listener` (zero steady-state heap allocations).
    pub fn probe_acoustic_environment(
        &mut self,
        cache: &TlasBlasCache,
        listener: Vec3,
        source: Vec3,
        probe_ray_count: usize,
        max_distance: f32,
    ) -> AcousticProbeSnapshot {
        let clamped_max_dist = max_distance.max(0.1);
        let n = probe_ray_count.max(1);
        let total_rays = 1 + n;

        self.probe_rays.clear();
        if self.probe_rays.capacity() < total_rays {
            self.probe_rays.reserve(total_rays - self.probe_rays.len());
        }

        // Ray 0: direct line-of-sight occlusion ray from source to listener.
        let to_listener = listener - source;
        let direct_dist = to_listener.length();
        let (direct_dir, direct_t_max) = if direct_dist > 1e-4 {
            (to_listener / direct_dist, (direct_dist - 1e-3).max(1e-4))
        } else {
            (Vec3::ZERO, 0.0)
        };
        self.probe_rays.push(BatchRayDesc::new(
            source,
            direct_dir,
            direct_t_max,
            BatchRayKind::AcousticProbe,
            0,
        ));

        // Rays 1..=n: uniform Fibonacci-sphere probes around the sound source.
        let golden_angle = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..n {
            let y = 1.0 - (2.0 * (i as f32 + 0.5)) / (n as f32);
            let radial = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * (i as f32);
            let dir = Vec3::new(theta.cos() * radial, y, theta.sin() * radial).normalize_or_zero();
            self.probe_rays.push(BatchRayDesc::new(
                source,
                dir,
                clamped_max_dist,
                BatchRayKind::AcousticProbe,
                (i + 1) as u32,
            ));
        }

        let _receipt = cast_slice_into_hits(cache, &self.probe_rays, &mut self.hits);

        let direct_occluded = self
            .hits
            .first()
            .is_some_and(|h| h.hit && direct_dist > 1e-4 && h.t < direct_dist - 1e-3);

        let mut hit_count = 0usize;
        let mut path_sum = 0.0_f32;
        let mut min_hit_t = f32::INFINITY;

        self.bounce_taps.clear();
        let mut impulse_histogram_bins = [0.0_f32; 16];
        const MAX_BOUNCES: usize = 3;
        const WALL_REFLECTANCE: f32 = 0.78;
        const BIN_WIDTH_MS: f32 = 10.0;

        for i in 0..n {
            let hit = self.hits[1 + i];
            if hit.hit {
                hit_count += 1;
                path_sum += hit.t;
                if hit.t < min_hit_t {
                    min_hit_t = hit.t;
                }

                // Multi-bounce specular early-reflection tracing (up to 3 bounces)
                let mut cur_origin = self.probe_rays[1 + i].origin;
                let mut cur_dir = self.probe_rays[1 + i].direction;
                let mut cur_t = hit.t;
                let mut cur_inst = hit.entity_id as u32;
                let mut cur_tri = hit.tri_index as usize;
                let mut cumulative_dist = 0.0_f32;
                let mut energy = 1.0_f32 / (n as f32);

                for _bounce in 0..MAX_BOUNCES {
                    cumulative_dist += cur_t;
                    let delay_ms = (cumulative_dist / SPEED_OF_SOUND_MPS) * 1000.0;
                    energy *= WALL_REFLECTANCE;
                    let tap_gain =
                        (energy * (n as f32) / (1.0 + 0.05 * cumulative_dist)).clamp(0.0, 1.0);
                    self.bounce_taps.push((delay_ms, tap_gain));
                    let bin = ((delay_ms / BIN_WIDTH_MS).floor() as usize).min(15);
                    impulse_histogram_bins[bin] += tap_gain;

                    let hit_pos = cur_origin + cur_dir * cur_t;
                    let hit_n = estimate_world_tri_normal(cache, cur_inst, cur_tri, -cur_dir);
                    let next_dir = (cur_dir - 2.0 * cur_dir.dot(hit_n) * hit_n).normalize_or_zero();
                    if next_dir.length_squared() <= 1e-6 {
                        break;
                    }
                    let next_origin = hit_pos + hit_n * 2e-3;
                    let rem_dist = (clamped_max_dist * 2.0 - cumulative_dist).max(0.0);
                    if rem_dist <= 1e-2 {
                        break;
                    }
                    let Some((next_t, next_inst, next_tri)) =
                        cache.intersect_world(next_origin, next_dir, rem_dist)
                    else {
                        break;
                    };
                    cur_origin = next_origin;
                    cur_dir = next_dir;
                    cur_t = next_t;
                    cur_inst = next_inst;
                    cur_tri = next_tri;
                }
            } else {
                path_sum += clamped_max_dist;
            }
        }

        // Sort taps by ascending arrival delay and extract up to 8 early reflection taps
        self.bounce_taps
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut early_reflection_taps_ms = [0.0_f32; 8];
        let mut early_reflection_tap_gains = [0.0_f32; 8];
        let tap_step = (self.bounce_taps.len() / 8).max(1);
        let mut tap_out = 0usize;
        let mut idx = 0usize;
        while tap_out < 8 && idx < self.bounce_taps.len() {
            early_reflection_taps_ms[tap_out] = self.bounce_taps[idx].0;
            early_reflection_tap_gains[tap_out] = self.bounce_taps[idx].1;
            tap_out += 1;
            idx += tap_step;
        }

        // Normalize histogram energy relative to total probe rays so values stay bounded
        let hist_norm = (1.0 / (n as f32).sqrt()).clamp(0.01, 1.0);
        for bin in &mut impulse_histogram_bins {
            *bin = (*bin * hist_norm).min(8.0);
        }

        let open_sky_ratio = ((n - hit_count) as f32 / n as f32).clamp(0.0, 1.0);
        let enclosure = 1.0 - open_sky_ratio;
        let mean_free_path_m = (path_sum / n as f32).max(0.05);

        let occlusion_factor = if direct_occluded {
            (0.65 + 0.35 * enclosure).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Eyring-inspired RT60 estimate from mean free path (assuming ~20% mean absorption)
        // scaled by room enclosure so open sky approaches anechoic decay.
        let base_rt60 = (0.161 * mean_free_path_m) / (4.0 * 0.223);
        let estimated_rt60_secs = (base_rt60 * enclosure).clamp(0.05, 6.0);

        let first_reflection_dist = if hit_count > 0 && min_hit_t.is_finite() {
            min_hit_t
        } else {
            clamped_max_dist
        };
        let early_reflection_delay_ms = (first_reflection_dist / SPEED_OF_SOUND_MPS) * 1000.0;

        AcousticProbeSnapshot {
            direct_occluded,
            occlusion_factor,
            mean_free_path_m,
            open_sky_ratio,
            estimated_rt60_secs,
            early_reflection_delay_ms,
            early_reflection_taps_ms,
            early_reflection_tap_gains,
            impulse_histogram_bins,
        }
    }
}

#[inline]
fn refract_snell(incident: Vec3, normal: Vec3, eta: f32) -> Vec3 {
    let i = incident.normalize_or_zero();
    let n = normal.normalize_or_zero();
    let cos_i = (-i).dot(n).clamp(-1.0, 1.0);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if k < 0.0 {
        // Total internal reflection fallback
        (i - 2.0 * i.dot(n) * n).normalize_or_zero()
    } else {
        (i * eta + n * (eta * cos_i - k.sqrt())).normalize_or_zero()
    }
}

#[inline]
fn estimate_world_tri_normal(
    cache: &TlasBlasCache,
    instance_id: u32,
    tri_idx: usize,
    fallback_normal: Vec3,
) -> Vec3 {
    let Some(inst) = cache
        .instances
        .iter()
        .find(|i| i.instance_id == instance_id)
    else {
        return fallback_normal;
    };
    let Some(blas) = cache.get_blas(inst.mesh_id) else {
        return fallback_normal;
    };
    let Some(tri) = blas.cwbvh.tris.get(tri_idx) else {
        return fallback_normal;
    };
    let p0 = inst
        .local_to_world
        .transform_point3(Vec3::new(tri.p0[0], tri.p0[1], tri.p0[2]));
    let p1 = inst
        .local_to_world
        .transform_point3(Vec3::new(tri.p1[0], tri.p1[1], tri.p1[2]));
    let p2 = inst
        .local_to_world
        .transform_point3(Vec3::new(tri.p2[0], tri.p2[1], tri.p2[2]));
    let mut n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
    if n.length_squared() <= 1e-8 {
        return fallback_normal;
    }
    if n.dot(fallback_normal) < 0.0 {
        n = -n;
    }
    n
}

fn cast_slice_into_hits(
    cache: &TlasBlasCache,
    rays: &[BatchRayDesc],
    hits: &mut Vec<BatchRayHit>,
) -> BatchRayReceipt {
    let start = Instant::now();
    hits.clear();
    if hits.capacity() < rays.len() {
        hits.reserve(rays.len() - hits.len());
    }

    let mut hits_found = 0usize;
    for ray in rays {
        let len_sq = ray.direction.length_squared();
        let result = if len_sq > 1e-12 && ray.t_max > 0.0 {
            let dir = ray.direction / len_sq.sqrt();
            cache.intersect_world(ray.origin, dir, ray.t_max)
        } else {
            None
        };

        match result {
            Some((t, instance_id, tri_idx)) => {
                hits_found += 1;
                hits.push(BatchRayHit {
                    hit: true,
                    t,
                    entity_id: u64::from(instance_id),
                    tri_index: tri_idx as u32,
                    user_tag: ray.user_tag,
                });
            }
            None => {
                hits.push(BatchRayHit {
                    hit: false,
                    t: ray.t_max,
                    entity_id: 0,
                    tri_index: 0,
                    user_tag: ray.user_tag,
                });
            }
        }
    }

    let elapsed = start.elapsed();
    let elapsed_us = elapsed.as_micros() as u64;
    let elapsed_secs = elapsed.as_secs_f64();
    let rays_per_sec = if elapsed_secs > 0.0 {
        rays.len() as f64 / elapsed_secs
    } else {
        0.0
    };

    BatchRayReceipt {
        rays_cast: rays.len(),
        hits_found,
        elapsed_us,
        rays_per_sec,
    }
}

// ============================================================================
// GPU WGSL Compute Batch Raycaster (`WGSL_CWBVH_BATCH_RAY_COMPUTE`)
// ============================================================================

/// GPU-aligned uniform parameters for [`WGSL_CWBVH_BATCH_RAY_COMPUTE`] (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBatchRayUniforms {
    /// `[ray_count, instance_count, dispatch_wg_x, 0]`.
    pub counts_and_dispatch: [u32; 4],
    /// `[water_level_y, water_ior, caustic_focus_gain, 0.0]`.
    pub water_params: [f32; 4],
    /// `[sigma_r, sigma_g, sigma_b, 0.0]`.
    pub jerlov_sigma_rgb: [f32; 4],
    pub _pad: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuBatchRayUniforms>() == 64);

/// GPU-aligned ray descriptor (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBatchRayDesc {
    /// `xyz` = origin, `w` = `t_max`.
    pub origin_tmax: [f32; 4],
    /// `xyz` = direction, `w` = `bitcast<f32>(kind_u32)`.
    pub dir_kind: [f32; 4],
    /// `[user_tag, 0, 0, 0]`.
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuBatchRayDesc>() == 48);

/// GPU-aligned batch ray hit output (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBatchRayHit {
    /// `xyz` = world hit position (or refracted ray origin), `w` = hit `t` (`< 0.0` on miss).
    pub pos_t: [f32; 4],
    /// `[hit_u32, entity_id_u32, tri_index_u32, user_tag_u32]`.
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuBatchRayHit>() == 32);

/// GPU-aligned TLAS instance descriptor pointing into flattened BLAS node/tri/OMM arrays (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBatchTlasInstance {
    pub world_to_local: [[f32; 4]; 4],
    pub aabb_min: [f32; 4],
    pub aabb_max: [f32; 4],
    /// `[blas_node_offset, blas_tri_offset, blas_omm_offset, blas_node_count]`.
    pub blas_offsets_counts: [u32; 4],
    /// `[instance_id, blas_tri_count, blas_omm_count, flags]`.
    pub instance_meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuBatchTlasInstance>() == 128);

/// Resident GPU compute batch raycaster shader supporting two-level TLAS->`Cwbvh8Node` traversal,
/// `SoftwareOmm64` alpha-cutout rejection, and `BatchRayKind::CausticRefraction` Snell+Beer-Lambert
/// underwater transmittance in one dispatch (`@workgroup_size(64, 1, 1)`).
pub const WGSL_CWBVH_BATCH_RAY_COMPUTE: &str = r#"
struct GpuBatchRayUniforms {
    counts_and_dispatch: vec4<u32>,
    water_params: vec4<f32>,
    jerlov_sigma_rgb: vec4<f32>,
    _pad: vec4<u32>,
};

struct GpuBatchRayDesc {
    origin_tmax: vec4<f32>,
    dir_kind: vec4<f32>,
    ray_meta: vec4<u32>,
};

struct GpuBatchRayHit {
    pos_t: vec4<f32>,
    hit_meta: vec4<u32>,
};

struct GpuBatchTlasInstance {
    world_to_local: mat4x4<f32>,
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
    blas_offsets_counts: vec4<u32>,
    instance_meta: vec4<u32>,
};

struct Cwbvh8NodeGpu {
    p_x: f32,
    p_y: f32,
    p_z: f32,
    e_imask: u32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta_0: u32,
    meta_1: u32,
    qlo_x0: u32,
    qlo_x1: u32,
    qlo_y0: u32,
    qlo_y1: u32,
    qlo_z0: u32,
    qlo_z1: u32,
    qhi_x0: u32,
    qhi_x1: u32,
    qhi_y0: u32,
    qhi_y1: u32,
    qhi_z0: u32,
    qhi_z1: u32,
};

struct GpuPathTriangle {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    albedo: vec4<f32>,
    emissive: vec4<f32>,
    material_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: GpuBatchRayUniforms;
@group(0) @binding(1) var<storage, read> rays: array<GpuBatchRayDesc>;
@group(0) @binding(2) var<storage, read> tlas_instances: array<GpuBatchTlasInstance>;
@group(0) @binding(3) var<storage, read> blas_nodes: array<Cwbvh8NodeGpu>;
@group(0) @binding(4) var<storage, read> blas_tris: array<GpuPathTriangle>;
@group(0) @binding(5) var<storage, read> blas_omms: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> out_hits: array<GpuBatchRayHit>;
@group(0) @binding(7) var<storage, read_write> out_caustics: array<vec4<f32>>;

fn extract_byte8(w0: u32, w1: u32, slot: u32) -> u32 {
    let word = select(w0, w1, slot >= 4u);
    let shift = (slot & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn intersect_aabb_ray(
    ro: vec3<f32>,
    inv_rd: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min_in: f32,
    t_max_in: f32,
) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, t_min_in));
    let t_exit = min(min(tmax.x, tmax.y), min(tmax.z, t_max_in));
    return vec2<f32>(t_enter, t_exit);
}

fn bary_to_microtri_index(bary: vec3<f32>) -> u32 {
    let bu = clamp(bary.y, 0.0, 1.0);
    let bv = clamp(bary.z, 0.0, 1.0);
    let su = bu * 8.0;
    let sv = bv * 8.0;
    let iv = min(u32(floor(sv)), 7u);
    let max_iu = 7u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 7u));
    let row_start = iv * (16u - iv);
    return min(row_start + 2u * iu + upper, 63u);
}

fn eval_software_omm(mask_lo_hi: vec2<u32>, bary: vec3<f32>) -> u32 {
    let idx = bary_to_microtri_index(bary);
    let word = select(mask_lo_hi.x, mask_lo_hi.y, idx >= 32u);
    return (word >> (idx & 31u)) & 1u;
}

fn refract_snell(incident: vec3<f32>, normal: vec3<f32>, eta: f32) -> vec3<f32> {
    let i = normalize(incident);
    let n = normalize(normal);
    let cos_i = clamp(-dot(i, n), -1.0, 1.0);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if (k < 0.0) {
        return normalize(i - 2.0 * dot(i, n) * n);
    }
    return normalize(i * eta + n * (eta * cos_i - sqrt(k)));
}

const CWBVH8_STACK_SIZE: u32 = 32u;

@compute @workgroup_size(64, 1, 1)
fn cs_cwbvh_batch_ray(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stride = u.counts_and_dispatch.z * 64u;
    let idx = gid.y * stride + gid.x;
    let ray_count = u.counts_and_dispatch.x;
    if (idx >= ray_count) {
        return;
    }

    let r = rays[idx];
    let raw_origin = r.origin_tmax.xyz;
    let raw_t_max = r.origin_tmax.w;
    let raw_dir_len_sq = dot(r.dir_kind.xyz, r.dir_kind.xyz);
    let kind = bitcast<u32>(r.dir_kind.w);
    let user_tag = r.ray_meta.x;

    if (raw_dir_len_sq <= 1e-12 || raw_t_max <= 0.0) {
        out_hits[idx] = GpuBatchRayHit(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec4<u32>(0u, 0u, 0u, user_tag));
        out_caustics[idx] = vec4<f32>(1.0, 1.0, 1.0, 0.0);
        return;
    }

    let raw_dir = r.dir_kind.xyz / sqrt(raw_dir_len_sq);
    var trace_o = raw_origin;
    var trace_d = raw_dir;
    var trace_t_max = raw_t_max;
    var water_entry_dist = 0.0;

    let water_y = u.water_params.x;
    if (kind == 4u && raw_origin.y > water_y && raw_dir.y < -1e-4) {
        let t_surf = (water_y - raw_origin.y) / raw_dir.y;
        if (t_surf < raw_t_max) {
            let surf_pos = raw_origin + raw_dir * t_surf;
            let eta = 1.0 / max(u.water_params.y, 1.0);
            trace_d = refract_snell(raw_dir, vec3<f32>(0.0, 1.0, 0.0), eta);
            trace_o = surf_pos + trace_d * 1e-3;
            trace_t_max = max(raw_t_max - t_surf, 1e-4);
            water_entry_dist = t_surf;
        }
    }

    let inv_world_d = 1.0 / select(trace_d, vec3<f32>(1e-6), abs(trace_d) < vec3<f32>(1e-6));
    let inst_count = u.counts_and_dispatch.y;

    var best_t = trace_t_max;
    var hit_flag: u32 = 0u;
    var best_entity: u32 = 0u;
    var best_tri_local: u32 = 0u;

    for (var ii: u32 = 0u; ii < inst_count; ii = ii + 1u) {
        let inst = tlas_instances[ii];
        let wbox = intersect_aabb_ray(trace_o, inv_world_d, inst.aabb_min.xyz, inst.aabb_max.xyz, 0.0, best_t);
        if (wbox.y < wbox.x) {
            continue;
        }

        let node_base = inst.blas_offsets_counts.x;
        let tri_base = inst.blas_offsets_counts.y;
        let omm_base = inst.blas_offsets_counts.z;
        let node_count = inst.blas_offsets_counts.w;
        let tri_count = inst.instance_meta.y;
        let omm_count = inst.instance_meta.z;
        if (node_count == 0u || tri_count == 0u) {
            continue;
        }

        let local_o = (inst.world_to_local * vec4<f32>(trace_o, 1.0)).xyz;
        let local_d = (inst.world_to_local * vec4<f32>(trace_d, 0.0)).xyz;
        let inv_local_d = 1.0 / select(local_d, vec3<f32>(1e-6), abs(local_d) < vec3<f32>(1e-6));
        let octant: u32 = select(0u, 1u, inv_local_d.x < 0.0)
            | select(0u, 2u, inv_local_d.y < 0.0)
            | select(0u, 4u, inv_local_d.z < 0.0);

        var stack: array<u32, 32>;
        var sp: u32 = 0u;
        var has_node: bool = true;
        var local_node_idx: u32 = 0u;

        while (has_node) {
            if (local_node_idx >= node_count) {
                if (sp > 0u) {
                    sp = sp - 1u;
                    local_node_idx = stack[sp];
                } else {
                    has_node = false;
                }
                continue;
            }
            let node = blas_nodes[node_base + local_node_idx];
            let p = vec3<f32>(node.p_x, node.p_y, node.p_z);
            let step = vec3<f32>(
                bitcast<f32>((node.e_imask & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 8u) & 0xFFu) << 23u),
                bitcast<f32>(((node.e_imask >> 16u) & 0xFFu) << 23u),
            );
            let imask = (node.e_imask >> 24u) & 0xFFu;
            var near_t: f32 = 1e30;
            var near_child: u32 = 0u;
            var has_near: bool = false;

            for (var raw_s: u32 = 0u; raw_s < 8u; raw_s = raw_s + 1u) {
                let s = raw_s ^ octant;
                let meta_b = extract_byte8(node.meta_0, node.meta_1, s);
                if (meta_b == 0u) {
                    continue;
                }
                let qlo = vec3<f32>(
                    f32(extract_byte8(node.qlo_x0, node.qlo_x1, s)),
                    f32(extract_byte8(node.qlo_y0, node.qlo_y1, s)),
                    f32(extract_byte8(node.qlo_z0, node.qlo_z1, s)),
                );
                let qhi = vec3<f32>(
                    f32(extract_byte8(node.qhi_x0, node.qhi_x1, s)),
                    f32(extract_byte8(node.qhi_y0, node.qhi_y1, s)),
                    f32(extract_byte8(node.qhi_z0, node.qhi_z1, s)),
                );
                let cmin = p + qlo * step;
                let cmax = p + qhi * step;
                let bhit = intersect_aabb_ray(local_o, inv_local_d, cmin, cmax, 0.0, best_t);
                if (bhit.y < bhit.x) {
                    continue;
                }

                if ((imask & (1u << s)) != 0u) {
                    let child_idx = node.child_base_idx + (meta_b & 0x1Fu);
                    if (!has_near) {
                        near_child = child_idx;
                        near_t = bhit.x;
                        has_near = true;
                    } else if (bhit.x < near_t) {
                        if (sp < CWBVH8_STACK_SIZE) {
                            stack[sp] = near_child;
                            sp = sp + 1u;
                        }
                        near_child = child_idx;
                        near_t = bhit.x;
                    } else if (sp < CWBVH8_STACK_SIZE) {
                        stack[sp] = child_idx;
                        sp = sp + 1u;
                    }
                } else if ((meta_b & 0x80u) == 0u) {
                    let leaf_tris = (meta_b >> 5u) & 0x07u;
                    let leaf_off = meta_b & 0x1Fu;
                    let start_tri = node.tri_base_idx + leaf_off;
                    for (var k: u32 = 0u; k < leaf_tris; k = k + 1u) {
                        let local_ti = start_tri + k;
                        if (local_ti >= tri_count) {
                            continue;
                        }
                        let tri = blas_tris[tri_base + local_ti];
                        let e1 = tri.p1.xyz - tri.p0.xyz;
                        let e2 = tri.p2.xyz - tri.p0.xyz;
                        let h = cross(local_d, e2);
                        let a = dot(e1, h);
                        if (abs(a) < 1e-8) {
                            continue;
                        }
                        let f = 1.0 / a;
                        let sv = local_o - tri.p0.xyz;
                        let bu = f * dot(sv, h);
                        if (bu < 0.0 || bu > 1.0) {
                            continue;
                        }
                        let q = cross(sv, e1);
                        let bv = f * dot(local_d, q);
                        if (bv < 0.0 || bu + bv > 1.0) {
                            continue;
                        }
                        let t = f * dot(e2, q);
                        if (t > 1e-5 && t < best_t) {
                            if (local_ti < omm_count) {
                                let bw = max(1.0 - bu - bv, 0.0);
                                if (eval_software_omm(blas_omms[omm_base + local_ti], vec3<f32>(bw, bu, bv)) == 0u) {
                                    continue;
                                }
                            }
                            best_t = t;
                            hit_flag = 1u;
                            best_entity = inst.instance_meta.x;
                            best_tri_local = local_ti;
                        }
                    }
                }
            }

            if (has_near && near_t <= best_t) {
                local_node_idx = near_child;
            } else if (sp > 0u) {
                sp = sp - 1u;
                local_node_idx = stack[sp];
            } else {
                has_node = false;
            }
        }
    }

    if (hit_flag != 0u) {
        let total_t = water_entry_dist + best_t;
        let hit_pos = trace_o + trace_d * best_t;
        out_hits[idx] = GpuBatchRayHit(
            vec4<f32>(hit_pos, total_t),
            vec4<u32>(1u, best_entity, best_tri_local, user_tag),
        );
    } else {
        out_hits[idx] = GpuBatchRayHit(
            vec4<f32>(0.0, 0.0, 0.0, raw_t_max),
            vec4<u32>(0u, 0u, 0u, user_tag),
        );
    }

    if (kind == 4u) {
        let submerged_m = select(0.0, best_t, raw_origin.y <= water_y || water_entry_dist > 0.0);
        let sigma = max(u.jerlov_sigma_rgb.xyz, vec3<f32>(0.0));
        let trans = exp(-sigma * submerged_m);
        let focus = select(
            0.0,
            u.water_params.z * exp(-0.12 * submerged_m) * (0.4 + 0.6 * abs(trace_d.y)),
            hit_flag != 0u,
        );
        out_caustics[idx] = vec4<f32>(trans, focus);
    } else {
        out_caustics[idx] = vec4<f32>(1.0, 1.0, 1.0, 0.0);
    }
}
"#;

/// Telemetry for resident [`GpuBatchRaycaster`] execution.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuBatchRayTelemetry {
    pub rays_cast: usize,
    pub hits_found: usize,
    pub buffer_allocations_total: u64,
    pub blas_uploads_total: u64,
    pub tlas_uploads_total: u64,
    pub dispatch_ms: f64,
}

/// Hardware-resident GPU compute batch raycaster on `WgpuRenderDevice` with pre-allocated
/// reusable storage buffers (**0 per-frame allocations**, **0 per-frame bind-group rebuilds** on steady-state frames).
#[derive(Debug)]
pub struct GpuBatchRaycaster {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    ray_buf: wgpu::Buffer,
    tlas_inst_buf: wgpu::Buffer,
    blas_node_buf: wgpu::Buffer,
    blas_tri_buf: wgpu::Buffer,
    blas_omm_buf: wgpu::Buffer,
    hit_buf: wgpu::Buffer,
    caustic_buf: wgpu::Buffer,
    readback_hit_buf: wgpu::Buffer,
    readback_caustic_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,

    ray_capacity: usize,
    inst_capacity: usize,
    node_capacity: usize,
    tri_capacity: usize,
    omm_capacity: usize,

    uploaded_structure_version: u64,
    uploaded_transform_version: u64,
    mesh_offsets: HashMap<u64, (u32, u32, u32, u32, u32, u32)>,

    // Reusable CPU staging Vecs (never reallocated on steady-state batches)
    gpu_rays: Vec<GpuBatchRayDesc>,
    gpu_instances: Vec<GpuBatchTlasInstance>,
    flat_nodes: Vec<Cwbvh8Node>,
    flat_tris: Vec<GpuPathTriangle>,
    flat_omms: Vec<[u32; 2]>,

    pub hits: Vec<BatchRayHit>,
    pub caustic_samples: Vec<CausticTransmittanceSample>,
    pub buffer_allocations_total: u64,
    pub blas_uploads_total: u64,
    pub tlas_uploads_total: u64,
}

impl GpuBatchRaycaster {
    /// Initialize a persistent GPU batch raycaster with pre-allocated resident storage buffers.
    pub fn new(
        device: &wgpu::Device,
        initial_ray_capacity: usize,
        initial_inst_capacity: usize,
    ) -> Self {
        let ray_cap = initial_ray_capacity.max(64);
        let inst_cap = initial_inst_capacity.max(16);
        let node_cap = 256usize;
        let tri_cap = 512usize;
        let omm_cap = 512usize;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cwbvh_batch_ray_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_CWBVH_BATCH_RAY_COMPUTE.into()),
        });

        let bgl_entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cwbvh_batch_ray_bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cwbvh_batch_ray_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cwbvh_batch_ray"),
            layout: Some(&pipe_layout),
            module: &shader,
            entry_point: Some("cs_cwbvh_batch_ray"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cwbvh_batch_ray_uniforms"),
            contents: bytemuck::bytes_of(&GpuBatchRayUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let make_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };

        let ray_buf = make_buf(
            "cwbvh_batch_rays",
            (ray_cap * std::mem::size_of::<GpuBatchRayDesc>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let tlas_inst_buf = make_buf(
            "cwbvh_batch_tlas_instances",
            (inst_cap * std::mem::size_of::<GpuBatchTlasInstance>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let blas_node_buf = make_buf(
            "cwbvh_batch_blas_nodes",
            (node_cap * std::mem::size_of::<Cwbvh8Node>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let blas_tri_buf = make_buf(
            "cwbvh_batch_blas_tris",
            (tri_cap * std::mem::size_of::<GpuPathTriangle>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let blas_omm_buf = make_buf(
            "cwbvh_batch_blas_omms",
            (omm_cap * std::mem::size_of::<[u32; 2]>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let hit_buf = make_buf(
            "cwbvh_batch_hits",
            (ray_cap * std::mem::size_of::<GpuBatchRayHit>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let caustic_buf = make_buf(
            "cwbvh_batch_caustics",
            (ray_cap * std::mem::size_of::<[f32; 4]>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let readback_hit_buf = make_buf(
            "cwbvh_batch_rb_hits",
            (ray_cap * std::mem::size_of::<GpuBatchRayHit>()) as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let readback_caustic_buf = make_buf(
            "cwbvh_batch_rb_caustics",
            (ray_cap * std::mem::size_of::<[f32; 4]>()) as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        let bind_group = Self::create_bg(
            device,
            &bgl,
            &uniform_buf,
            &ray_buf,
            &tlas_inst_buf,
            &blas_node_buf,
            &blas_tri_buf,
            &blas_omm_buf,
            &hit_buf,
            &caustic_buf,
        );

        Self {
            pipeline,
            bgl,
            uniform_buf,
            ray_buf,
            tlas_inst_buf,
            blas_node_buf,
            blas_tri_buf,
            blas_omm_buf,
            hit_buf,
            caustic_buf,
            readback_hit_buf,
            readback_caustic_buf,
            bind_group,
            ray_capacity: ray_cap,
            inst_capacity: inst_cap,
            node_capacity: node_cap,
            tri_capacity: tri_cap,
            omm_capacity: omm_cap,
            uploaded_structure_version: u64::MAX,
            uploaded_transform_version: u64::MAX,
            mesh_offsets: HashMap::new(),
            gpu_rays: Vec::with_capacity(ray_cap),
            gpu_instances: Vec::with_capacity(inst_cap),
            flat_nodes: Vec::with_capacity(node_cap),
            flat_tris: Vec::with_capacity(tri_cap),
            flat_omms: Vec::with_capacity(omm_cap),
            hits: Vec::with_capacity(ray_cap),
            caustic_samples: Vec::with_capacity(ray_cap),
            buffer_allocations_total: 10,
            blas_uploads_total: 0,
            tlas_uploads_total: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        ray_buf: &wgpu::Buffer,
        tlas_inst_buf: &wgpu::Buffer,
        blas_node_buf: &wgpu::Buffer,
        blas_tri_buf: &wgpu::Buffer,
        blas_omm_buf: &wgpu::Buffer,
        hit_buf: &wgpu::Buffer,
        caustic_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cwbvh_batch_ray_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ray_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tlas_inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: blas_node_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: blas_tri_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: blas_omm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: hit_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: caustic_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Output storage buffer containing `array<GpuBatchRayHit>` for zero-readback GPU consumers.
    #[inline]
    #[must_use]
    pub const fn hit_buffer(&self) -> &wgpu::Buffer {
        &self.hit_buf
    }

    /// Output storage buffer containing `array<vec4<f32>>` (`[trans_r, trans_g, trans_b, caustic_focus]`).
    #[inline]
    #[must_use]
    pub const fn caustic_buffer(&self) -> &wgpu::Buffer {
        &self.caustic_buf
    }

    /// Sync `TlasBlasCache` and rays into resident GPU buffers and encode the compute pass
    /// into `encoder` (zero allocations and zero BLAS uploads on steady-state frames).
    pub fn encode_batch_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cache: &TlasBlasCache,
        rays: &[BatchRayDesc],
        caustic_params: &NeptuneCausticParams,
    ) -> [u32; 3] {
        let mut bg_dirty = false;

        if rays.len() > self.ray_capacity {
            self.ray_capacity = rays.len().next_power_of_two();
            self.ray_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cwbvh_batch_rays"),
                size: (self.ray_capacity * std::mem::size_of::<GpuBatchRayDesc>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cwbvh_batch_hits"),
                size: (self.ray_capacity * std::mem::size_of::<GpuBatchRayHit>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.caustic_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cwbvh_batch_caustics"),
                size: (self.ray_capacity * std::mem::size_of::<[f32; 4]>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.readback_hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cwbvh_batch_rb_hits"),
                size: (self.ray_capacity * std::mem::size_of::<GpuBatchRayHit>()) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.readback_caustic_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cwbvh_batch_rb_caustics"),
                size: (self.ray_capacity * std::mem::size_of::<[f32; 4]>()) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.buffer_allocations_total += 5;
            bg_dirty = true;
        }

        // Upload flattened BLAS arrays ONLY when StructureVersion changes
        if self.uploaded_structure_version != cache.structure_version() {
            self.flat_nodes.clear();
            self.flat_tris.clear();
            self.flat_omms.clear();
            self.mesh_offsets.clear();

            for (&mesh_id, blas) in cache.iter_blas() {
                let n_off = self.flat_nodes.len() as u32;
                let t_off = self.flat_tris.len() as u32;
                let o_off = self.flat_omms.len() as u32;
                let n_cnt = blas.cwbvh.nodes.len() as u32;
                let t_cnt = blas.cwbvh.tris.len() as u32;
                let o_cnt = blas.cwbvh.omm_masks.len() as u32;
                self.flat_nodes.extend_from_slice(&blas.cwbvh.nodes);
                self.flat_tris.extend_from_slice(&blas.cwbvh.tris);
                for omm in &blas.cwbvh.omm_masks {
                    self.flat_omms.push(omm.words);
                }
                self.mesh_offsets
                    .insert(mesh_id, (n_off, t_off, o_off, n_cnt, t_cnt, o_cnt));
            }
            if self.flat_nodes.is_empty() {
                self.flat_nodes.push(Cwbvh8Node::default());
            }
            if self.flat_tris.is_empty() {
                self.flat_tris.push(GpuPathTriangle::default());
            }
            if self.flat_omms.is_empty() {
                self.flat_omms.push([u32::MAX, u32::MAX]);
            }

            if self.flat_nodes.len() > self.node_capacity {
                self.node_capacity = self.flat_nodes.len().next_power_of_two();
                self.blas_node_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cwbvh_batch_blas_nodes"),
                    size: (self.node_capacity * std::mem::size_of::<Cwbvh8Node>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.buffer_allocations_total += 1;
                bg_dirty = true;
            }
            if self.flat_tris.len() > self.tri_capacity {
                self.tri_capacity = self.flat_tris.len().next_power_of_two();
                self.blas_tri_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cwbvh_batch_blas_tris"),
                    size: (self.tri_capacity * std::mem::size_of::<GpuPathTriangle>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.buffer_allocations_total += 1;
                bg_dirty = true;
            }
            if self.flat_omms.len() > self.omm_capacity {
                self.omm_capacity = self.flat_omms.len().next_power_of_two();
                self.blas_omm_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cwbvh_batch_blas_omms"),
                    size: (self.omm_capacity * std::mem::size_of::<[u32; 2]>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.buffer_allocations_total += 1;
                bg_dirty = true;
            }

            queue.write_buffer(
                &self.blas_node_buf,
                0,
                bytemuck::cast_slice(&self.flat_nodes),
            );
            queue.write_buffer(&self.blas_tri_buf, 0, bytemuck::cast_slice(&self.flat_tris));
            queue.write_buffer(&self.blas_omm_buf, 0, bytemuck::cast_slice(&self.flat_omms));
            self.uploaded_structure_version = cache.structure_version();
            self.blas_uploads_total += 1;
        }

        // Upload TLAS instances when StructureVersion or TransformVersion changes
        if self.uploaded_transform_version != cache.transform_version()
            || self.uploaded_structure_version == cache.structure_version()
                && self.tlas_uploads_total == 0
        {
            self.gpu_instances.clear();
            for inst in &cache.instances {
                let (n_off, t_off, o_off, n_cnt, t_cnt, o_cnt) = self
                    .mesh_offsets
                    .get(&inst.mesh_id)
                    .copied()
                    .unwrap_or((0, 0, 0, 0, 0, 0));
                self.gpu_instances.push(GpuBatchTlasInstance {
                    world_to_local: inst.world_to_local.to_cols_array_2d(),
                    aabb_min: [
                        inst.world_bounds.min.x,
                        inst.world_bounds.min.y,
                        inst.world_bounds.min.z,
                        0.0,
                    ],
                    aabb_max: [
                        inst.world_bounds.max.x,
                        inst.world_bounds.max.y,
                        inst.world_bounds.max.z,
                        0.0,
                    ],
                    blas_offsets_counts: [n_off, t_off, o_off, n_cnt],
                    instance_meta: [inst.instance_id, t_cnt, o_cnt, inst.flags],
                });
            }
            if self.gpu_instances.len() > self.inst_capacity {
                self.inst_capacity = self.gpu_instances.len().next_power_of_two();
                self.tlas_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cwbvh_batch_tlas_instances"),
                    size: (self.inst_capacity * std::mem::size_of::<GpuBatchTlasInstance>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.buffer_allocations_total += 1;
                bg_dirty = true;
            }
            if !self.gpu_instances.is_empty() {
                queue.write_buffer(
                    &self.tlas_inst_buf,
                    0,
                    bytemuck::cast_slice(&self.gpu_instances),
                );
            }
            self.uploaded_transform_version = cache.transform_version();
            self.tlas_uploads_total += 1;
        }

        if bg_dirty {
            self.bind_group = Self::create_bg(
                device,
                &self.bgl,
                &self.uniform_buf,
                &self.ray_buf,
                &self.tlas_inst_buf,
                &self.blas_node_buf,
                &self.blas_tri_buf,
                &self.blas_omm_buf,
                &self.hit_buf,
                &self.caustic_buf,
            );
        }

        self.gpu_rays.clear();
        for r in rays {
            self.gpu_rays.push(GpuBatchRayDesc {
                origin_tmax: [r.origin.x, r.origin.y, r.origin.z, r.t_max],
                dir_kind: [
                    r.direction.x,
                    r.direction.y,
                    r.direction.z,
                    f32::from_bits(r.kind.as_u32()),
                ],
                meta: [r.user_tag, 0, 0, 0],
            });
        }
        if !self.gpu_rays.is_empty() {
            queue.write_buffer(&self.ray_buf, 0, bytemuck::cast_slice(&self.gpu_rays));
        }

        let total_groups = (rays.len() as u32).div_ceil(64).max(1);
        let wg_x = total_groups.min(65_535);
        let wg_y = total_groups.div_ceil(65_535).max(1);

        let uniforms = GpuBatchRayUniforms {
            counts_and_dispatch: [rays.len() as u32, cache.instances.len() as u32, wg_x, 0],
            water_params: [
                caustic_params.water_level_y,
                caustic_params.water_ior,
                caustic_params.caustic_focus_gain,
                0.0,
            ],
            jerlov_sigma_rgb: [
                caustic_params.jerlov_sigma_rgb[0],
                caustic_params.jerlov_sigma_rgb[1],
                caustic_params.jerlov_sigma_rgb[2],
                0.0,
            ],
            _pad: [0; 4],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if !rays.is_empty() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_cwbvh_batch_ray_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        [wg_x, wg_y, 1]
    }

    /// Execute the resident GPU compute batch raycaster on `WgpuRenderDevice` and populate
    /// `self.hits` and `self.caustic_samples` with zero per-frame GPU buffer allocations.
    pub fn cast_batch_gpu(
        &mut self,
        gpu: &WgpuRenderDevice,
        cache: &TlasBlasCache,
        rays: &[BatchRayDesc],
        caustic_params: &NeptuneCausticParams,
    ) -> Result<GpuBatchRayTelemetry, RenderHardwareError> {
        let Some((device, queue)) = gpu.device().zip(gpu.queue()) else {
            return Err(RenderHardwareError::Execution(
                "wgpu device/queue unavailable".into(),
            ));
        };

        let t0 = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cwbvh_batch_ray_encoder"),
        });
        let _wg = self.encode_batch_pass(device, queue, &mut encoder, cache, rays, caustic_params);

        let hit_bytes = (rays.len() * std::mem::size_of::<GpuBatchRayHit>()) as u64;
        let caustic_bytes = (rays.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        if !rays.is_empty() {
            encoder.copy_buffer_to_buffer(&self.hit_buf, 0, &self.readback_hit_buf, 0, hit_bytes);
            encoder.copy_buffer_to_buffer(
                &self.caustic_buf,
                0,
                &self.readback_caustic_buf,
                0,
                caustic_bytes,
            );
        }
        queue.submit(Some(encoder.finish()));

        self.hits.clear();
        self.caustic_samples.clear();
        let mut hits_found = 0usize;

        if !rays.is_empty() {
            let raw_hits =
                read_mapped_gpu_bytes(device, &self.readback_hit_buf, hit_bytes as usize)?;
            let raw_caustics =
                read_mapped_gpu_bytes(device, &self.readback_caustic_buf, caustic_bytes as usize)?;

            let gpu_hits: &[GpuBatchRayHit] = bytemuck::cast_slice(&raw_hits);
            let gpu_caustics: &[[f32; 4]] = bytemuck::cast_slice(&raw_caustics);

            for (i, (gh, gc)) in gpu_hits.iter().zip(gpu_caustics.iter()).enumerate() {
                let hit = gh.meta[0] != 0;
                if hit {
                    hits_found += 1;
                }
                self.hits.push(BatchRayHit {
                    hit,
                    t: gh.pos_t[3],
                    entity_id: u64::from(gh.meta[1]),
                    tri_index: gh.meta[2],
                    user_tag: gh.meta[3],
                });
                let ray = rays[i];
                let seabed_t = if hit { gh.pos_t[3] } else { ray.t_max };
                self.caustic_samples.push(CausticTransmittanceSample {
                    transmittance_rgb: [gc[0], gc[1], gc[2]],
                    refracted_dir: ray.direction,
                    submerged_path_m: seabed_t,
                    caustic_intensity: gc[3],
                    seabed_hit: hit,
                    seabed_t,
                });
            }
        }

        Ok(GpuBatchRayTelemetry {
            rays_cast: rays.len(),
            hits_found,
            buffer_allocations_total: self.buffer_allocations_total,
            blas_uploads_total: self.blas_uploads_total,
            tlas_uploads_total: self.tlas_uploads_total,
            dispatch_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn read_mapped_gpu_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..byte_len as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Mat4;

    use crate::gpu_pathtracer::GpuPathTriangle;

    fn make_wall_quad(half_w: f32, half_h: f32, z: f32) -> Vec<GpuPathTriangle> {
        let t1 = GpuPathTriangle {
            p0: [-half_w, -half_h, z, 1.0],
            p1: [half_w, -half_h, z, 1.0],
            p2: [half_w, half_h, z, 1.0],
            ..GpuPathTriangle::default()
        };
        let t2 = GpuPathTriangle {
            p0: [-half_w, -half_h, z, 1.0],
            p1: [half_w, half_h, z, 1.0],
            p2: [-half_w, half_h, z, 1.0],
            ..GpuPathTriangle::default()
        };
        vec![t1, t2]
    }

    fn make_floor_quad(half_extent: f32, y: f32) -> Vec<GpuPathTriangle> {
        let t1 = GpuPathTriangle {
            p0: [-half_extent, y, -half_extent, 1.0],
            p1: [half_extent, y, -half_extent, 1.0],
            p2: [half_extent, y, half_extent, 1.0],
            ..GpuPathTriangle::default()
        };
        let t2 = GpuPathTriangle {
            p0: [-half_extent, y, -half_extent, 1.0],
            p1: [half_extent, y, half_extent, 1.0],
            p2: [-half_extent, y, half_extent, 1.0],
            ..GpuPathTriangle::default()
        };
        vec![t1, t2]
    }

    #[test]
    fn batch_raycaster_casts_10000_rays_against_cwbvh8_tlas_zero_realloc() {
        let mut cache = TlasBlasCache::new();
        let wall = make_wall_quad(5.0, 5.0, 0.0);
        let floor = make_floor_quad(10.0, 0.0);
        assert!(cache.upsert_mesh(1, &wall));
        assert!(cache.upsert_mesh(2, &floor));

        cache.sync_instances(&[
            (101, 1, Mat4::from_translation(Vec3::new(0.0, 0.0, -6.0))),
            (202, 2, Mat4::from_translation(Vec3::new(0.0, -2.0, 0.0))),
        ]);

        const RAY_COUNT: usize = 10_000;
        let kinds = [
            BatchRayKind::BallisticProjectile,
            BatchRayKind::AiSightline,
            BatchRayKind::CrowdGroundProbe,
            BatchRayKind::AcousticProbe,
        ];
        let mut rays = Vec::with_capacity(RAY_COUNT);
        for i in 0..RAY_COUNT {
            let kind = kinds[i % kinds.len()];
            let (origin, direction) = match kind {
                BatchRayKind::CrowdGroundProbe => {
                    let x = ((i % 100) as f32 - 50.0) * 0.1;
                    (Vec3::new(x, 3.0, 0.0), Vec3::NEG_Y)
                }
                _ => {
                    let x = ((i % 40) as f32 - 20.0) * 0.2;
                    let y = (((i / 40) % 40) as f32 - 20.0) * 0.2;
                    (Vec3::new(x, y, 2.0), Vec3::NEG_Z)
                }
            };
            rays.push(BatchRayDesc::new(origin, direction, 50.0, kind, i as u32));
        }

        let mut raycaster = CwbvhBatchRaycaster::with_capacity(RAY_COUNT);
        let initial_cap = raycaster.capacity();
        let initial_ptr = raycaster.hits.as_ptr();
        assert!(initial_cap >= RAY_COUNT);

        // First batch cast
        let receipt_a = raycaster.cast_batch_tlas(&cache, &rays);
        assert_eq!(receipt_a.rays_cast, RAY_COUNT);
        assert_eq!(raycaster.hits().len(), RAY_COUNT);
        assert!(receipt_a.hits_found > 9_000);
        assert_eq!(raycaster.capacity(), initial_cap);
        assert_eq!(raycaster.hits.as_ptr(), initial_ptr);

        // Second batch cast must reuse the exact same allocation
        let receipt_b = raycaster.cast_batch_tlas(&cache, &rays);
        assert_eq!(receipt_b.rays_cast, RAY_COUNT);
        assert_eq!(receipt_b.hits_found, receipt_a.hits_found);
        assert_eq!(raycaster.capacity(), initial_cap);
        assert_eq!(raycaster.hits.as_ptr(), initial_ptr);

        // Snapshot linear hits, then verify hierarchical TlasBvh2 path has exact hit parity & zero realloc
        let linear_hits = raycaster.hits().to_vec();
        let receipt_bvh2 = raycaster.cast_batch_tlas_bvh2(&cache, &rays);
        assert_eq!(receipt_bvh2.rays_cast, RAY_COUNT);
        assert_eq!(receipt_bvh2.hits_found, receipt_a.hits_found);
        assert_eq!(raycaster.capacity(), initial_cap);
        assert_eq!(raycaster.hits.as_ptr(), initial_ptr);
        assert_eq!(raycaster.hits(), linear_hits.as_slice());

        // Second TlasBvh2 cast reuses both cached BVH2 and hit allocation with zero reallocations
        let bvh2_nodes_ptr = raycaster.tlas_bvh2_nodes.as_ptr();
        let receipt_bvh2_second = raycaster.cast_batch_tlas_bvh2(&cache, &rays);
        assert_eq!(receipt_bvh2_second.hits_found, receipt_a.hits_found);
        assert_eq!(raycaster.hits.as_ptr(), initial_ptr);
        assert_eq!(raycaster.tlas_bvh2_nodes.as_ptr(), bvh2_nodes_ptr);

        // Verify tagged hit metadata
        assert!(raycaster.hits()[0].hit);
        assert_eq!(raycaster.hits()[0].entity_id, 101);
        assert_eq!(raycaster.hits()[0].user_tag, 0);
        assert!(raycaster.hits()[2].hit);
        assert_eq!(raycaster.hits()[2].entity_id, 202);
        assert_eq!(raycaster.hits()[2].user_tag, 2);
    }

    #[test]
    fn acoustic_probe_detects_wall_occlusion_and_opens_when_wall_breached() {
        let mut cache = TlasBlasCache::new();
        // Divider wall between source (z = -3) and listener (z = +3)
        let divider_wall = make_wall_quad(6.0, 6.0, 0.0);
        // Back wall behind the source so the space still has reflections after breach
        let back_wall = make_wall_quad(6.0, 6.0, 0.0);
        assert!(cache.upsert_mesh(10, &divider_wall));
        assert!(cache.upsert_mesh(11, &back_wall));

        cache.sync_instances(&[
            (1, 10, Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0))),
            (2, 11, Mat4::from_translation(Vec3::new(0.0, 0.0, -6.0))),
        ]);

        let mut raycaster = CwbvhBatchRaycaster::with_capacity(128);
        let source = Vec3::new(0.0, 0.0, -3.0);
        let listener = Vec3::new(0.0, 0.0, 3.0);

        let occluded = raycaster.probe_acoustic_environment(&cache, listener, source, 64, 30.0);
        assert!(
            occluded.direct_occluded,
            "solid wall at z=0 must occlude direct path from z=-3 to z=+3"
        );
        assert!(
            occluded.occlusion_factor >= 0.65,
            "expected high occlusion factor, got {}",
            occluded.occlusion_factor
        );
        assert!(occluded.estimated_rt60_secs > 0.05);
        assert!(occluded.early_reflection_delay_ms > 0.0);

        // Breach the divider wall in-place by collapsing its triangles to degenerate geometry
        let degenerate = GpuPathTriangle {
            p0: [0.0, 0.0, 0.0, 1.0],
            p1: [0.0, 0.0, 0.0, 1.0],
            p2: [0.0, 0.0, 0.0, 1.0],
            ..GpuPathTriangle::default()
        };
        let refit = cache
            .refit_mesh_triangles(10, &[(0, degenerate), (1, degenerate)])
            .expect("divider wall BLAS must refit in-place");
        assert_eq!(refit.triangles_updated, 2);

        let breached = raycaster.probe_acoustic_environment(&cache, listener, source, 64, 30.0);
        assert!(
            !breached.direct_occluded,
            "breaching the wall must clear the direct line-of-sight ray"
        );
        assert!(
            breached.occlusion_factor < 1e-4,
            "expected occlusion_factor ~0 after breach, got {}",
            breached.occlusion_factor
        );
        assert!(
            breached.open_sky_ratio > occluded.open_sky_ratio,
            "breaching the wall must increase open_sky_ratio ({} vs {})",
            breached.open_sky_ratio,
            occluded.open_sky_ratio
        );
        // Verify multi-bounce early reflection taps & 16-bin impulse histogram are populated
        assert!(occluded.early_reflection_taps_ms[0] > 0.0);
        assert!(occluded.early_reflection_tap_gains[0] > 0.0);
        let hist_energy: f32 = occluded.impulse_histogram_bins.iter().sum();
        assert!(hist_energy > 0.0 && hist_energy.is_finite());
    }

    #[test]
    fn software_omm64_alpha_cutout_and_neptune_caustic_refraction_cpu_gpu_parity() {
        use crate::arbor_nanite_gpu::SoftwareOmm64;

        let mut cache = TlasBlasCache::new();
        let seabed = make_floor_quad(12.0, 0.0);
        // Opaque seabed + alpha-cutout kelp canopy quad at y = -1.5 with low-half transparent
        let canopy = make_floor_quad(4.0, 0.0);
        let canopy_omm = vec![
            SoftwareOmm64::from_u64(0xFFFF_FFFF_0000_0000),
            SoftwareOmm64::from_u64(0xFFFF_FFFF_0000_0000),
        ];

        assert!(cache.upsert_mesh(1, &seabed));
        assert!(cache.upsert_mesh_with_omm(2, &canopy, &canopy_omm));
        cache.sync_instances(&[
            (10, 1, Mat4::from_translation(Vec3::new(0.0, -4.0, 0.0))),
            (20, 2, Mat4::from_translation(Vec3::new(0.0, -1.5, 0.0))),
        ]);

        let params = NeptuneCausticParams::default();
        let rays = vec![
            // Ray through transparent OMM region of t1 (z=-3.5 -> v=0.0625 -> iv=0 -> bit < 32 == 0)
            // -> must pass through canopy (entity 20) and hit seabed (entity 10)!
            BatchRayDesc::new(
                Vec3::new(2.5, 2.0, -3.5),
                Vec3::new(0.0, -1.0, 0.0),
                30.0,
                BatchRayKind::CausticRefraction,
                1,
            ),
            // Oblique caustic refraction ray from air (y=2) into water (y=0) -> seabed (y=-4)
            BatchRayDesc::new(
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(0.45, -1.0, 0.0).normalize(),
                30.0,
                BatchRayKind::CausticRefraction,
                2,
            ),
            // Ray through opaque OMM region of canopy (z=3.0 -> v=0.875 -> iv=7 -> bit >= 32 == 1)
            // -> must stop on canopy (entity 20)!
            BatchRayDesc::new(
                Vec3::new(3.5, 2.0, 3.0),
                Vec3::new(0.0, -1.0, 0.0),
                30.0,
                BatchRayKind::CausticRefraction,
                3,
            ),
        ];

        let mut cpu_caster = CwbvhBatchRaycaster::with_capacity(16);
        let cpu_receipt = cpu_caster.cast_caustic_refraction_batch(&cache, &rays, &params);
        assert_eq!(cpu_receipt.hits_found, 3);
        assert_eq!(
            cpu_caster.hits()[0].entity_id,
            10,
            "transparent OMM bit must pass through to seabed"
        );
        assert_eq!(
            cpu_caster.hits()[2].entity_id,
            20,
            "opaque OMM bit must hit canopy"
        );
        let s0 = cpu_caster.caustic_samples()[0];
        let s1 = cpu_caster.caustic_samples()[1];
        // Red attenuates faster than blue in Jerlov seawater
        assert!(s0.transmittance_rgb[2] > s0.transmittance_rgb[0]);
        assert!(s1.caustic_intensity > 0.0);
        // Snell refraction bends ray closer to -Y normal than incident air ray
        assert!(s1.refracted_dir.y.abs() > rays[1].direction.y.abs());

        // Verify live Apple Silicon Metal / wgpu GPU compute parity & zero per-frame buffer allocations
        let gpu = WgpuRenderDevice::new_or_fallback();
        let mut gpu_caster = GpuBatchRaycaster::new(gpu.device().expect("wgpu device"), 64, 16);
        let t1 = gpu_caster
            .cast_batch_gpu(&gpu, &cache, &rays, &params)
            .expect("GPU batch raycast must succeed");
        let allocs_after_first = t1.buffer_allocations_total;
        let blas_uploads_after_first = t1.blas_uploads_total;

        // Second dispatch with unchanged cache must perform 0 new buffer allocations & 0 BLAS uploads
        let t2 = gpu_caster
            .cast_batch_gpu(&gpu, &cache, &rays, &params)
            .expect("second GPU batch raycast must succeed");
        assert_eq!(t2.buffer_allocations_total, allocs_after_first);
        assert_eq!(t2.blas_uploads_total, blas_uploads_after_first);
        assert_eq!(t2.hits_found, cpu_receipt.hits_found);

        for i in 0..rays.len() {
            assert_eq!(gpu_caster.hits[i].hit, cpu_caster.hits()[i].hit);
            assert_eq!(gpu_caster.hits[i].entity_id, cpu_caster.hits()[i].entity_id);
            assert!((gpu_caster.hits[i].t - cpu_caster.hits()[i].t).abs() < 1e-2);
            for ch in 0..3 {
                assert!(
                    (gpu_caster.caustic_samples[i].transmittance_rgb[ch]
                        - cpu_caster.caustic_samples()[i].transmittance_rgb[ch])
                        .abs()
                        < 1e-2
                );
            }
        }
    }
}
