//! Island sea driven by the engine's 3-cascade JONSWAP IFFT ocean
//! (`foreplay_render::ifft_ocean::IfftOceanGpu`).
//!
//! The solver is configured like Hyper's coastal sea (`hyper_land.rs`
//! `coastal_ifft_config`) and sampled like FluxFluid v2 (`sample_ifft_disp`:
//! cascades tiled at 250 / 67 / 17 m). Captures are deterministic: before each
//! frame the foam history is flushed with one huge-`dt` step and the spectrum is
//! then stepped on a fixed `dt` grid up to `View.time`.

use crate::layout::Layout;
use foreplay_render::ifft_ocean::{IfftCascadeParams, IfftGridSize, IfftOceanConfig, IfftOceanGpu};

/// Cascade tile sizes in metres (must match `OCEAN_TILE` in water.wgsl).
pub const OCEAN_TILES: [f32; 3] = [250.0, 67.0, 17.0];
/// Fixed solver step for captures (s) and the warm-up window that builds foam history.
const STEP_DT: f32 = 0.125;
const WARMUP_STEPS: u32 = 16;

/// Per-frame sea parameters (group 1, binding 3 of the water pipeline).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct OceanUniform {
    /// Surf beach centre x, z; seaward direction x, z.
    surf: [f32; 4],
    /// Harbour bay centre x, z; calm radius; unused.
    harbor: [f32; 4],
    /// x wave amplitude scale, y wind 0..1, z lagoon calm factor, w unused.
    cfg: [f32; 4],
}

pub struct SeaOcean {
    solver: IfftOceanGpu,
    pub bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    params: wgpu::Buffer,
    /// Solver clock of the live (incremental) path; `None` until the first
    /// live step or after a deterministic `step_to`.
    live_t: Option<f32>,
}

impl SeaOcean {
    /// Tropical trade-wind sea: Hyper's coastal spectrum (8 m/s, low chop) with a
    /// little more swell so the open ocean reads beyond the reef.
    pub fn config() -> IfftOceanConfig {
        let mut cascades = IfftCascadeParams::default_three_cascades();
        for (c, tile) in cascades.iter_mut().zip(OCEAN_TILES) {
            c.patch_length_m = tile;
        }
        IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 8.5,
            wind_dir_rad: 2.35,
            fetch_km: 160.0,
            swell_factor: 0.45,
            choppiness: 0.78,
            foam_threshold: 0.56,
            foam_decay_rate: 0.85,
            depth_m: 45.0,
            cascades,
            ..IfftOceanConfig::default()
        }
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, lay: &Layout) -> Self {
        let solver = IfftOceanGpu::new(device, queue, Self::config());
        use wgpu::{BindGroupLayoutEntry as E, BindingType as B, ShaderStages as S};
        let arr = |binding: u32| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean bgl"),
            entries: &[
                arr(0),
                arr(1),
                E { binding: 2, visibility: S::VERTEX_FRAGMENT, ty: B::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                E { binding: 3, visibility: S::VERTEX_FRAGMENT, ty: B::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ocean sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let b = lay.harbor.bay_center;
        let u = OceanUniform {
            surf: [lay.surf_beach.x, lay.surf_beach.z, lay.surf_dir.x, lay.surf_dir.y],
            harbor: [b.x, b.z, 110.0, 0.0],
            cfg: [1.0, 0.55, 0.1, 0.0],
        };
        use wgpu::util::DeviceExt;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean params"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self { solver, bgl, sampler, params, live_t: None }
    }

    /// Step the spectrum deterministically to `time` (foam history flushed first).
    /// Used by captures: the result depends only on `time`. Resets the live clock.
    pub fn step_to(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, time: f32) {
        self.live_t = None;
        let t0 = time - STEP_DT * WARMUP_STEPS as f32;
        // dt this large decays any previous foam history to exactly zero
        self.solver.step_gpu(device, queue, t0, 1.0e4);
        for k in 1..=WARMUP_STEPS {
            self.solver.step_gpu(device, queue, t0 + STEP_DT * k as f32, STEP_DT);
        }
    }

    /// Live play: advance the solver by `dt` seconds from its own clock (one
    /// IFFT step, foam history carried over). The first call (or a call after
    /// `step_to`) has no history yet, so it runs the deterministic warm-up at 0.
    pub fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        match self.live_t {
            None => {
                self.step_to(device, queue, 0.0);
                self.live_t = Some(0.0);
            }
            Some(t) => {
                let dt = dt.clamp(0.0, 0.25);
                let t = t + dt;
                self.solver.step_gpu(device, queue, t, dt);
                self.live_t = Some(t);
            }
        }
    }

    /// Live play: bring the solver to `time` incrementally. Jumps backwards or
    /// by more than a second (pause, teleport in time) fall back to the
    /// deterministic warm-up so foam never smears across a cut.
    pub fn advance_to(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, time: f32) {
        match self.live_t {
            Some(t) if time >= t && time - t <= 1.0 => {
                if time > t {
                    self.solver.step_gpu(device, queue, time, time - t);
                    self.live_t = Some(time);
                }
            }
            _ => {
                self.step_to(device, queue, time);
                self.live_t = Some(time);
            }
        }
    }

    pub fn bind_group(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        use wgpu::BindingResource as R;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: R::TextureView(self.solver.displacement_view()) },
                wgpu::BindGroupEntry { binding: 1, resource: R::TextureView(self.solver.normal_foam_view()) },
                wgpu::BindGroupEntry { binding: 2, resource: R::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.params.as_entire_binding() },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_is_three_cascade_128_or_256() {
        let c = SeaOcean::config();
        assert!(matches!(c.grid_size, IfftGridSize::Size128 | IfftGridSize::Size256));
        assert_eq!(c.cascades.len(), 3);
        for (cas, tile) in c.cascades.iter().zip(OCEAN_TILES) {
            assert!((cas.patch_length_m - tile).abs() < 1e-3);
        }
    }
}
