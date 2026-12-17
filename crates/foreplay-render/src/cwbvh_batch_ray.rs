// SPDX-License-Identifier: MPL-2.0
//! Zero-allocation `Cwbvh8` batch raycaster and real-time acoustic environment prober.
//!
//! Batches ballistic projectiles, AI sightlines, crowd ground probes, and Fibonacci-sphere
//! acoustic environment rays against [`TlasBlasCache`] using a pre-allocated reusable hit buffer.

use std::time::Instant;

use bevy_math::Vec3;

use crate::sexos_gpu::TlasBlasCache;

/// Speed of sound in air at ~20 °C (meters per second).
const SPEED_OF_SOUND_MPS: f32 = 343.0;

/// Semantic category for a batched world-space ray query.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum BatchRayKind {
    #[default]
    BallisticProjectile,
    AiSightline,
    CrowdGroundProbe,
    AcousticProbe,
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
/// Mirrors `foreplay_audio::AcousticEnvironmentSample` field-for-field without coupling
/// `foreplay-audio` to `foreplay-render`.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AcousticProbeSnapshot {
    pub direct_occluded: bool,
    pub occlusion_factor: f32,
    pub mean_free_path_m: f32,
    pub open_sky_ratio: f32,
    pub estimated_rt60_secs: f32,
    pub early_reflection_delay_ms: f32,
}

/// Pre-allocated batch raycaster operating over [`TlasBlasCache`] (`Cwbvh8` BLASes).
///
/// Reuses its internal `hits` buffer across calls so per-frame batches incur zero
/// hit-buffer heap allocations once warmed up.
#[derive(Clone, Debug, Default)]
pub struct CwbvhBatchRaycaster {
    /// Reusable output buffer populated by [`Self::cast_batch_tlas`].
    pub hits: Vec<BatchRayHit>,
    /// Reusable scratch buffer for [`Self::probe_acoustic_environment`].
    probe_rays: Vec<BatchRayDesc>,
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
            probe_rays: Vec::with_capacity(capacity.min(256)),
        }
    }

    /// Read-only view of the hits produced by the most recent batch cast.
    #[inline]
    #[must_use]
    pub fn hits(&self) -> &[BatchRayHit] {
        &self.hits
    }

    /// Current pre-allocated capacity of the reusable hit buffer.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.hits.capacity()
    }

    /// Cast a slice of world-space rays against `cache` and write results into `self.hits`.
    ///
    /// Performs zero reallocations on `self.hits` whenever `self.hits.capacity() >= rays.len()`.
    pub fn cast_batch_tlas(
        &mut self,
        cache: &TlasBlasCache,
        rays: &[BatchRayDesc],
    ) -> BatchRayReceipt {
        cast_slice_into_hits(cache, rays, &mut self.hits)
    }

    /// Probe direct occlusion and room acoustics around `source` relative to `listener`.
    ///
    /// Casts one direct line-of-sight occlusion ray from `source` toward `listener`, plus
    /// `probe_ray_count` Fibonacci-sphere rays around `source` up to `max_distance` meters.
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

        for hit in self.hits.iter().skip(1) {
            if hit.hit {
                hit_count += 1;
                path_sum += hit.t;
                if hit.t < min_hit_t {
                    min_hit_t = hit.t;
                }
            } else {
                path_sum += clamped_max_dist;
            }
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
        }
    }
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
    }
}
