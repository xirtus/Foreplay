// SPDX-License-Identifier: MPL-2.0

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};

use super::{MATSYNTH_TILE_DIM, MATSYNTH_TILE_TEXELS, MatsynthCausalTile};

/// Maximum lobes in a reference relief tile. Fitting runs offline over the existing tile texels.
pub const MAX_GAUSSIAN_RELIEF_LOBES: usize = 64;

/// Bind the packed tile, query slice and `vec4<f32>` result slice as storage at bindings 0, 1 and
/// 2. Dispatch one group per 64 queries, rounded up. Results are `[height_m, slope_u, slope_v, 0]`.
pub const WGSL_MATSYNTH_GAUSSIAN_RELIEF: &str = concat!(
    include_str!("gaussian_relief_common.wgsl"),
    include_str!("gaussian_relief.wgsl"),
);

pub(super) const WGSL_GAUSSIAN_RELIEF_COMMON: &str = include_str!("gaussian_relief_common.wgsl");

/// Packed storage for the standalone compute evaluator.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MatsynthGaussianReliefGpu {
    size_height_pad: [f32; 4],
    lobe_count_pad: [u32; 4],
    lobes: [ReliefLobeGpu; MAX_GAUSSIAN_RELIEF_LOBES],
}

impl MatsynthGaussianReliefGpu {
    pub(super) fn with_scene_tile_index(mut self, tile_index: u32) -> Self {
        self.lobe_count_pad[1] = tile_index;
        self
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ReliefLobeGpu {
    center_amplitude_pad: [f32; 4],
    covariance_pad: [f32; 4],
}

/// A metric query packed for the compute evaluator in normalized tile coordinates.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MatsynthReliefQueryGpu {
    uv_pad: [f32; 4],
    footprint_pad: [f32; 4],
}

/// Metric sample in the tile's tangent frame. The slope is height change per tangent-space meter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatsynthReliefSample {
    pub height_m: f32,
    pub slope: Vec2,
}

impl MatsynthReliefSample {
    /// Local normal with reference plane normal along `+Z`.
    #[must_use]
    pub fn local_normal(self) -> Vec3 {
        (-self.slope.as_dvec2()).extend(1.0).normalize().as_vec3()
    }
}

/// Intersection with the unfiltered metric relief, in the tile's tangent frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatsynthReliefHit {
    pub distance_m: f32,
    pub local_position_m: Vec3,
    pub local_normal: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct ReliefLobe {
    center_uv: [f64; 2],
    covariance_uv: [f64; 3],
    amplitude_m: f64,
}

impl ReliefLobe {
    fn value_and_slope(self, uv: [f64; 2], footprint_uv: [f64; 3]) -> (f64, [f64; 2]) {
        let [xx, xy, yy] = self.covariance_uv;
        let [fx, fxy, fy] = footprint_uv;
        let determinant = xx * yy - xy * xy;
        let combined_x = xx + fx;
        let combined_xy = xy + fxy;
        let combined_y = yy + fy;
        // Expand det(C + F) to retain the well-conditioned relief contribution even
        // for a much larger, rank-one footprint aligned diagonally across the tile.
        let combined_det =
            determinant + (fx * fy - fxy * fxy) + (xx * fy + yy * fx - 2.0 * xy * fxy);
        let dx = uv[0] - self.center_uv[0];
        let dy = uv[1] - self.center_uv[1];
        let qx = (combined_y * dx - combined_xy * dy) / combined_det;
        let qy = (combined_x * dy - combined_xy * dx) / combined_det;
        let mahalanobis_squared = (dx * qx + dy * qy).max(0.0);
        let height = self.amplitude_m
            * (determinant / combined_det).sqrt()
            * (-0.5 * mahalanobis_squared).exp();
        (height, [-qx * height, -qy * height])
    }
}

/// Opt-in CPU reference for a signed anisotropic Gaussian heightfield. The tile's existing GPU
/// layout and rendering path stay independent of this comparison representation.
#[derive(Clone, Debug)]
pub struct MatsynthGaussianRelief {
    size_m: f64,
    base_height_m: f64,
    lobes: Vec<ReliefLobe>,
    bounds_m: [f64; 2],
    maximum_slope: f64,
}

fn uv_of_texel(index: usize) -> [f64; 2] {
    let denominator = (MATSYNTH_TILE_DIM - 1) as f64;
    [
        (index % MATSYNTH_TILE_DIM) as f64 / denominator,
        (index / MATSYNTH_TILE_DIM) as f64 / denominator,
    ]
}

impl MatsynthCausalTile {
    /// Fit a bounded number of height lobes against the existing MatSynth coupon. A zero budget
    /// yields a constant mean-height plane. Invalid source heights, sizes or budgets return `None`.
    #[must_use]
    pub fn fit_gaussian_relief(&self, max_lobes: usize) -> Option<MatsynthGaussianRelief> {
        let size_m = f64::from(self.size_m());
        if !size_m.is_finite() || size_m <= 0.0 || max_lobes > MAX_GAUSSIAN_RELIEF_LOBES {
            return None;
        }

        let samples = self.texels.map(|texel| f64::from(texel.albedo_height[3]));
        if samples.iter().any(|height| !height.is_finite()) {
            return None;
        }
        let mean_height = samples.iter().sum::<f64>() / MATSYNTH_TILE_TEXELS as f64;
        let mut residuals = samples.map(|height| height - mean_height);
        let positions: [[f64; 2]; MATSYNTH_TILE_TEXELS] = std::array::from_fn(uv_of_texel);
        let spacing = 1.0 / (MATSYNTH_TILE_DIM - 1) as f64;
        let mut result = MatsynthGaussianRelief {
            size_m,
            base_height_m: mean_height,
            lobes: Vec::with_capacity(max_lobes),
            bounds_m: [mean_height; 2],
            maximum_slope: 0.0,
        };

        for _ in 0..max_lobes {
            let (peak, height) = residuals
                .iter()
                .copied()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))?;
            if height.abs() <= 1e-8 {
                break;
            }
            let grain = self.texels[peak].rough_ao_grain;
            let grain_x = f64::from(grain[2]);
            let grain_y = f64::from(grain[3]);
            let grain_length = grain_x.hypot(grain_y);
            let (tx, ty) = if grain_length.is_finite() && grain_length > 0.0 {
                (grain_x / grain_length, grain_y / grain_length)
            } else {
                (1.0, 0.0)
            };

            // Matching pursuit places each candidate at the largest residual. Select the scale
            // and grain alignment that reduce squared error most over the complete coupon.
            let mut best = None;
            let mut best_gain = 0.0;
            for (sigma_u, sigma_v) in [(0.7, 0.7), (1.4, 1.4), (2.8, 2.8), (2.6, 0.8), (0.8, 2.6)] {
                let u_var = (sigma_u * spacing).powi(2);
                let v_var = (sigma_v * spacing).powi(2);
                let mut lobe = ReliefLobe {
                    center_uv: positions[peak],
                    covariance_uv: [
                        u_var * tx * tx + v_var * ty * ty,
                        (u_var - v_var) * tx * ty,
                        u_var * ty * ty + v_var * tx * tx,
                    ],
                    amplitude_m: 1.0,
                };
                let basis = positions.map(|uv| lobe.value_and_slope(uv, [0.0; 3]).0);
                let (dot, norm_squared) = basis.iter().zip(residuals).fold(
                    (0.0, 0.0),
                    |(dot, norm_squared), (value, residual)| {
                        (dot + value * residual, norm_squared + value * value)
                    },
                );
                let gain = dot * dot / norm_squared;
                if gain > best_gain {
                    lobe.amplitude_m = dot / norm_squared;
                    best_gain = gain;
                    best = Some((lobe, basis, u_var.min(v_var).sqrt()));
                }
            }
            let Some((lobe, basis, sigma_min_uv)) = best else {
                break;
            };
            for (residual, value) in residuals.iter_mut().zip(basis) {
                *residual -= lobe.amplitude_m * value;
            }
            result.bounds_m[0] += lobe.amplitude_m.min(0.0);
            result.bounds_m[1] += lobe.amplitude_m.max(0.0);
            result.maximum_slope +=
                lobe.amplitude_m.abs() * (-0.5_f64).exp() / (sigma_min_uv * size_m);
            result.lobes.push(lobe);
        }
        (result.bounds_m[0] >= f64::from(-f32::MAX)
            && result.bounds_m[1] <= f64::from(f32::MAX)
            && result.maximum_slope <= f64::from(f32::MAX))
        .then_some(result)
    }
}

impl MatsynthGaussianRelief {
    #[must_use]
    pub fn lobe_count(&self) -> usize {
        self.lobes.len()
    }

    /// Conservative signed height interval in meters, including filtered samples.
    #[must_use]
    pub fn height_bounds_m(&self) -> [f64; 2] {
        self.bounds_m
    }

    /// Conservative magnitude bound on the height gradient for unfiltered and filtered samples.
    #[must_use]
    pub fn maximum_slope(&self) -> f64 {
        self.maximum_slope
    }

    /// Pack a single fitted tile for the opt-in WGSL evaluator.
    #[must_use]
    pub fn pack_gpu(&self) -> Option<MatsynthGaussianReliefGpu> {
        let size_m = self.size_m as f32;
        if size_m < f32::MIN_POSITIVE
            || self.maximum_slope * self.size_m > f64::from(f32::MAX) * 0.25
        {
            return None;
        }
        let mut data = MatsynthGaussianReliefGpu::zeroed();
        data.size_height_pad = [
            size_m,
            self.base_height_m as f32,
            (self.bounds_m[0] as f32).next_down(),
            (self.bounds_m[1] as f32).next_up(),
        ];
        data.lobe_count_pad = [
            self.lobes.len() as u32,
            0,
            ((self.maximum_slope * self.size_m) as f32)
                .next_up()
                .to_bits(),
            0,
        ];
        for (out, lobe) in data.lobes.iter_mut().zip(&self.lobes) {
            let [u, v] = lobe.center_uv.map(|v| v as f32);
            let [xx, xy, yy] = lobe.covariance_uv.map(|v| v as f32);
            *out = ReliefLobeGpu {
                center_amplitude_pad: [u, v, lobe.amplitude_m as f32, 0.0],
                covariance_pad: [xx, xy, yy, 0.0],
            };
        }
        Some(data)
    }

    /// Validate and pack a query. Extremely large normalized footprints use the CPU reference,
    /// keeping the compute path's covariance determinant within `f32` range.
    #[must_use]
    pub fn pack_gpu_query(
        &self,
        position_m: Vec2,
        footprint_m2: [f32; 3],
    ) -> Option<MatsynthReliefQueryGpu> {
        let (position, footprint_uv) = self.query_inputs(position_m, footprint_m2)?;
        if footprint_uv
            .iter()
            .any(|v| v.abs() > f64::from(f32::MAX).sqrt() * 0.25)
        {
            return None;
        }
        let [u, v] = position.map(|v| (v / self.size_m) as f32);
        let [xx, xy, yy] = footprint_uv.map(|v| v as f32);
        Some(MatsynthReliefQueryGpu {
            uv_pad: [u, v, 0.0, 0.0],
            footprint_pad: [xx, xy, yy, 0.0],
        })
    }

    fn evaluate(&self, position_m: [f64; 2], footprint_uv: [f64; 3]) -> (f64, [f64; 2]) {
        let uv = position_m.map(|v| v / self.size_m);
        let mut height = self.base_height_m;
        let mut slope_uv = [0.0; 2];
        for lobe in &self.lobes {
            let (value, slope) = lobe.value_and_slope(uv, footprint_uv);
            height += value;
            slope_uv[0] += slope[0];
            slope_uv[1] += slope[1];
        }
        (height, slope_uv.map(|slope| slope / self.size_m))
    }

    /// Sample within the tile's tangent-space extent. The packed symmetric footprint covariance
    /// is `[xx, xy, yy]` in m². Zero gives a point query. Filtering integrates the continuous
    /// Gaussian patch with a normalized Gaussian footprint, including tails outside the tile.
    #[must_use]
    pub fn sample(&self, position_m: Vec2, footprint_m2: [f32; 3]) -> Option<MatsynthReliefSample> {
        let (position, footprint_uv) = self.query_inputs(position_m, footprint_m2)?;
        let (height, slope) = self.evaluate(position, footprint_uv);
        Some(MatsynthReliefSample {
            height_m: height as f32,
            slope: Vec2::new(slope[0] as f32, slope[1] as f32),
        })
    }

    fn query_inputs(
        &self,
        position_m: Vec2,
        footprint_m2: [f32; 3],
    ) -> Option<([f64; 2], [f64; 3])> {
        let position = position_m.to_array().map(f64::from);
        let [xx, xy, yy] = footprint_m2.map(f64::from);
        if !position.iter().all(|x| (0.0..=self.size_m).contains(x))
            || !footprint_m2.iter().all(|x| x.is_finite())
            || xx < 0.0
            || yy < 0.0
            || xx * yy < xy * xy
        {
            return None;
        }
        Some((position, [xx, xy, yy].map(|x| x / self.size_m.powi(2))))
    }

    /// Find a metric hit on the unfiltered relief for rays whose normal component dominates the
    /// certified slope. Steeper relief or more grazing rays can use the caller's coarse hit.
    #[must_use]
    pub fn intersect_local(
        &self,
        origin_m: Vec3,
        direction: Vec3,
        max_distance_m: f32,
    ) -> Option<MatsynthReliefHit> {
        if !origin_m.is_finite() || !max_distance_m.is_finite() || max_distance_m < 0.0 {
            return None;
        }
        let direction = direction.as_dvec3().try_normalize()?;
        if direction.z.abs() <= self.maximum_slope * direction.truncate().length() {
            return None;
        }
        let origin = origin_m.as_dvec3();
        let mut enter = 0.0_f64;
        let mut exit = f64::from(max_distance_m);
        let slabs = [[0.0, self.size_m], [0.0, self.size_m], self.bounds_m];
        for (axis, [lower, upper]) in slabs.into_iter().enumerate() {
            if direction[axis] == 0.0 {
                if !(lower..=upper).contains(&origin[axis]) {
                    return None;
                }
                continue;
            }
            let a = (lower - origin[axis]) / direction[axis];
            let b = (upper - origin[axis]) / direction[axis];
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
        }
        if enter > exit {
            return None;
        }

        let gap = |distance: f64| {
            let p = origin + direction * distance;
            p.z - self.evaluate([p.x, p.y], [0.0; 3]).0
        };
        let go_up = direction.z > 0.0;
        let enter_gap = gap(enter);
        let exit_gap = gap(exit);
        // Roundoff at a clipped height boundary can put the interval endpoint infinitesimally
        // outside a true root. This matters in particular when both height bounds are equal.
        let slack = 8.0 * f64::EPSILON * (origin.z.abs() + (direction.z * exit).abs()).max(1.0);
        if (go_up && (enter_gap > slack || exit_gap < -slack))
            || (!go_up && (enter_gap < -slack || exit_gap > slack))
        {
            return None;
        }
        // Bisection on the proven monotone interval, with a fixed query budget.
        for _ in 0..48 {
            let midpoint = enter + (exit - enter) * 0.5;
            if (gap(midpoint) < 0.0) == go_up {
                enter = midpoint;
            } else {
                exit = midpoint;
            }
        }
        let distance = enter + (exit - enter) * 0.5;
        let position = origin + direction * distance;
        let (height, slope) = self.evaluate([position.x, position.y], [0.0; 3]);
        Some(MatsynthReliefHit {
            distance_m: distance as f32,
            local_position_m: Vec3::new(position.x as f32, position.y as f32, height as f32),
            local_normal: Vec3::new(-slope[0] as f32, -slope[1] as f32, 1.0)
                .as_dvec3()
                .normalize()
                .as_vec3(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coupon_height_m([u, v]: [f64; 2]) -> f32 {
        // A long rut and a small bump with known signs and metric heights.
        let rut = -0.038 * (-0.5 * (((u - 0.45) / 0.2).powi(2) + ((v - 0.4) / 0.06).powi(2))).exp();
        let bump = 0.019 * (-0.5 * (((u - 0.65) / 0.1).powi(2) + ((v - 0.72) / 0.1).powi(2))).exp();
        (0.01 + rut + bump) as f32
    }

    fn height_coupon() -> MatsynthCausalTile {
        let mut tile = MatsynthCausalTile::new(Vec3::ZERO, 2.0, 0, 0, 0);
        for (index, texel) in tile.texels.iter_mut().enumerate() {
            texel.albedo_height[3] = coupon_height_m(uv_of_texel(index));
        }
        tile.recompile_holoprism_and_brdf(None);
        tile
    }

    #[test]
    #[ignore = "emit independent comparison rows with --ignored --nocapture"]
    fn gaussian_relief_coupon_csv() {
        let tile = height_coupon();
        let fit = tile.fit_gaussian_relief(24).unwrap();
        println!("u,v,reference_m,bilinear_m,holoprism_m,gaussian_m");
        const STEPS: usize = 32;
        for y in 0..STEPS {
            for x in 0..STEPS {
                let u = (x as f32 + 0.5) / STEPS as f32;
                let v = (y as f32 + 0.5) / STEPS as f32;
                let uv = Vec2::new(u, v);
                let gaussian = fit.sample(uv * tile.size_m(), [0.0; 3]).unwrap().height_m;
                let reference = coupon_height_m([f64::from(u), f64::from(v)]);
                let bilinear = tile.height_m_at_uv(u, v);
                let holoprism = tile.holoprism.eval_jet2_nyquist(uv, 0.0).height_m;
                println!("{u},{v},{reference},{bilinear},{holoprism},{gaussian}");
            }
        }
    }

    #[test]
    fn gaussian_fit_reduces_metric_height_error_and_is_deterministic() {
        let tile = height_coupon();
        let flat = tile.fit_gaussian_relief(0).unwrap();
        let fit = tile.fit_gaussian_relief(24).unwrap();
        let repeat = tile.fit_gaussian_relief(24).unwrap();
        let bounds = fit.height_bounds_m();
        let mut flat_error = 0.0;
        let mut fit_error = 0.0;
        for index in 0..MATSYNTH_TILE_TEXELS {
            let position = Vec2::from_array(uv_of_texel(index).map(|uv| (uv * 2.0) as f32));
            let expected = tile.texels[index].albedo_height[3];
            let model = fit.sample(position, [0.0; 3]).unwrap();
            assert_eq!(model, repeat.sample(position, [0.0; 3]).unwrap());
            assert!((bounds[0]..=bounds[1]).contains(&f64::from(model.height_m)));
            assert!(f64::from(model.slope.length()) <= fit.maximum_slope());
            flat_error += (flat.sample(position, [0.0; 3]).unwrap().height_m - expected).powi(2);
            fit_error += (model.height_m - expected).powi(2);
        }
        assert!(fit.lobe_count() <= 24);
        assert!(
            fit_error.sqrt() < flat_error.sqrt() * 0.2,
            "{fit_error} vs {flat_error}"
        );
    }

    #[test]
    fn gaussian_filter_preserves_the_integral_and_gradient_matches_height() {
        let lobe = ReliefLobe {
            center_uv: [0.5, 0.5],
            covariance_uv: [0.01, 0.0, 0.04],
            amplitude_m: 0.02,
        };
        let footprint_uv = [0.03, 0.0, 0.0];
        let (height, _) = lobe.value_and_slope(lobe.center_uv, footprint_uv);
        assert!((height - 0.01).abs() < 1e-12);

        let fit = height_coupon().fit_gaussian_relief(16).unwrap();
        let covariance = [0.013, 0.003, 0.009];
        let p = Vec2::new(0.97, 0.83);
        let epsilon = 1e-3;
        let (dx, dy) = (Vec2::X * epsilon, Vec2::Y * epsilon);
        let height = |position| fit.sample(position, covariance).unwrap().height_m;
        let expected_slope = Vec2::new(
            height(p + dx) - height(p - dx),
            height(p + dy) - height(p - dy),
        ) / (2.0 * epsilon);
        let sample = fit.sample(p, covariance).unwrap();
        assert!(sample.slope.abs_diff_eq(expected_slope, 1e-5));
        assert!(sample.local_normal().is_normalized());
        assert!(fit.sample(p, [1.0, 1.0, 1.0]).unwrap().height_m.is_finite());
        assert!(fit.sample(p, [0.0, 1.0, 0.0]).is_none());
        assert!(fit.sample(Vec2::splat(-0.1), [0.0; 3]).is_none());
    }

    #[test]
    fn gaussian_relief_compute_matches_cpu_on_wgpu() {
        use crate::gpu_scratch::{
            create_readback_buffer, create_storage_buffer, create_storage_init_buffer,
        };
        use crate::wgpu_backend::WgpuRenderDevice;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let shader = wgpu::naga::front::wgsl::parse_str(WGSL_MATSYNTH_GAUSSIAN_RELIEF).unwrap();
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&shader)
            .unwrap();
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!(
                "Gaussian relief readback skipped: {}",
                gpu.adapter_summary()
            );
            return;
        };

        let fit = height_coupon().fit_gaussian_relief(24).unwrap();
        let (queries, samples): (Vec<_>, Vec<_>) = (0..65)
            .map(|i| {
                let position = Vec2::new((i % 9) as f32 * 0.25, (i / 9) as f32 * 0.25);
                let footprint = match i % 4 {
                    0 => [0.0; 3],
                    1 => [0.013, 0.003, 0.009],
                    2 => [1.0, 1.0, 1.0],
                    _ => [0.09, -0.035, 0.07],
                };
                (
                    fit.pack_gpu_query(position, footprint).unwrap(),
                    fit.sample(position, footprint).unwrap(),
                )
            })
            .unzip();
        let bytes = (samples.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        let tile = create_storage_init_buffer(
            device,
            "Gaussian relief tile",
            &[fit.pack_gpu().unwrap()],
            wgpu::BufferUsages::empty(),
        );
        let inputs = create_storage_init_buffer(
            device,
            "Gaussian relief queries",
            &queries,
            wgpu::BufferUsages::empty(),
        );
        let outputs = create_storage_buffer(device, "Gaussian relief results", bytes, true);
        let readback = create_readback_buffer(device, "Gaussian relief readback", bytes);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MatSynth Gaussian relief shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_MATSYNTH_GAUSSIAN_RELIEF.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("MatSynth Gaussian relief parity"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let entries = [&tile, &inputs, &outputs].map(|buffer| buffer.as_entire_binding());
        let bindings = std::array::from_fn::<_, 3, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: entries[i].clone(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MatSynth Gaussian relief parity bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &bindings,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((samples.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&outputs, 0, &readback, 0, bytes);
        queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (send, recv) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        recv.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let results: &[[f32; 4]] = bytemuck::cast_slice(&data);
        let mut max_height_error = 0.0_f32;
        let mut max_slope_error = 0.0_f32;
        for (actual, expected) in results.iter().zip(samples) {
            let height_error = (actual[0] - expected.height_m).abs();
            let slope_error = (Vec2::new(actual[1], actual[2]) - expected.slope).length();
            assert!(
                height_error < 1e-6 && slope_error < 2e-5,
                "{actual:?} vs {expected:?}"
            );
            max_height_error = max_height_error.max(height_error);
            max_slope_error = max_slope_error.max(slope_error);
        }
        println!(
            "{}: {} Gaussian relief queries, max height error {max_height_error:.3e} m, max slope error {max_slope_error:.3e}",
            gpu.adapter_summary(),
            queries.len()
        );
    }

    #[test]
    fn gaussian_relief_shifts_metric_ray_hit_and_rejects_a_miss() {
        let fit = height_coupon().fit_gaussian_relief(24).unwrap();
        let p = Vec2::new(0.9, 0.8);
        let sample = fit.sample(p, [0.0; 3]).unwrap();
        assert!(sample.height_m < -0.015);
        let hit = fit
            .intersect_local(p.extend(0.1), -Vec3::Z * 2.0, 0.3)
            .unwrap();
        assert!((hit.distance_m - (0.1 - sample.height_m)).abs() < 1e-6);
        assert!((hit.local_position_m.z - sample.height_m).abs() < 1e-6);
        assert!(hit.local_normal.abs_diff_eq(sample.local_normal(), 1e-6));
        assert!(fit.intersect_local(p.extend(0.1), -Vec3::Z, 0.07).is_none());
        assert!(fit.intersect_local(p.extend(0.1), Vec3::X, 5.0).is_none());
        let flat = height_coupon().fit_gaussian_relief(0).unwrap();
        let above = Vec3::new(0.2, 0.2, 0.4);
        let flat_hit = flat
            .intersect_local(above, Vec3::new(0.3, 0.1, -0.5), 1.0)
            .unwrap();
        assert!((f64::from(flat_hit.local_position_m.z) - flat.height_bounds_m()[0]).abs() < 1e-8);
        let mut tile = height_coupon();
        assert!(
            tile.fit_gaussian_relief(MAX_GAUSSIAN_RELIEF_LOBES + 1)
                .is_none()
        );
        tile.texels[0].albedo_height[3] = f32::NAN;
        assert!(tile.fit_gaussian_relief(2).is_none());
    }
}
