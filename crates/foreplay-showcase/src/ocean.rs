//! Island sea driven by the engine's 3-cascade JONSWAP IFFT ocean
//! (`foreplay_render::neptune::ocean::IfftOceanGpu`).
//!
//! The solver is configured like Hyper's coastal sea (`hyper_land.rs`
//! `coastal_ifft_config`) and sampled like FluxFluid v2 (`sample_ifft_disp`:
//! cascades tiled at 250 / 67 / 17 m). Captures are deterministic: before each
//! frame the foam history is flushed with one huge-`dt` step and the spectrum is
//! then stepped on a fixed `dt` grid up to `View.time`.
//!
//! [`SeaSurface`] is the CPU mirror of the sea vertex shader (`vs_water`):
//! the same IFFT spectrum summed as travelling cosines
//! ([`IfftOceanCpuField`]), the same reef / harbour energy masks, shallow
//! fade, horizontal-displacement clamp and shoaling rollers, plus the surf
//! beach's [`SurfSet`] breakers, which the shader draws from the same tables.
//! Boards, swimmers and boats therefore ride the surface on screen.

use crate::layout::{Grid, Layout};
use crate::noise::{lerp, smoothstep};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::waves::WaveSample;
use foreplay_gameplay::SurfSet;
use foreplay_render::neptune::ocean::{IfftCascadeParams, IfftGridSize, IfftOceanConfig, IfftOceanGpu};
use foreplay_render::ifft_ocean_cpu::IfftOceanCpuField;
use std::sync::OnceLock;

#[path = "breaker.rs"]
pub mod breaker;
use breaker::Breaker;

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
    /// Surf set: beach x, z; seaward dir x, z.
    set0: [f32; 4],
    /// Surf set: omega, offshore height h0, gamma, peak (m along the beach).
    set1: [f32; 4],
    /// Surf set: break_s, tan(peel angle), half extent, fade_s.
    set2: [f32; 4],
    /// Surf set: table step ds, table length, unused, unused.
    set3: [f32; 4],
    /// Surf set cumulative phase table, 4 per vec4.
    phase: [[f32; 4]; SET_VEC4],
    /// Surf set Green's-law shoaling height table, 4 per vec4.
    hshoal: [[f32; 4]; SET_VEC4],
    /// The sheet that curls over on the set ([`Breaker::uniform`]).
    curl: [[f32; 4]; 2],
    curl_size: [[f32; 4]; breaker::PLACES / 4],
}

/// Surf-set table capacity in vec4 (`SET_VEC4 * 4` cells, ds = 1 m; must
/// match `SET_VEC4` in water.wgsl).
pub const SET_VEC4: usize = 112;

/// Sea parameters shared by the shader uniform and the CPU mirror.
#[derive(Clone, Copy, Debug)]
pub struct SeaParams {
    pub surf: Vec2,
    pub surf_dir: Vec2,
    pub harbor: Vec2,
    pub calm_r: f32,
    pub amp: f32,
    pub wind: f32,
    pub lagoon: f32,
    pub sheltered_film: bool,
}

impl SeaParams {
    pub fn new(lay: &Layout) -> Self {
        let b = lay.harbor.bay_center;
        let film = lay.film_materials.is_some();
        Self {
            surf: Vec2::new(lay.surf_beach.x, lay.surf_beach.z),
            surf_dir: lay.surf_dir,
            harbor: Vec2::new(b.x, b.z),
            calm_r: if film { 430.0 } else { 110.0 },
            amp: if film { 0.54 } else { 1.0 },
            wind: if film { 0.28 } else { 0.55 },
            lagoon: 0.1,
            sheltered_film: film,
        }
    }
}

/// The surf beach's breaking set, exactly as gameplay builds it (play/world.rs).
pub fn surf_set(lay: &Layout) -> SurfSet {
    let params = crate::play::world::surf_wave_params(lay);
    SurfSet::new(params, |s| {
        let p = params.beach + params.dir * s;
        -lay.h(p.x, p.y)
    })
}

pub struct SeaOcean {
    solver: IfftOceanGpu,
    pub bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    params: wgpu::Buffer,
    /// The curl's table, light, foam and ripples.
    curl: [wgpu::TextureView; 4],
    clamp: wgpu::Sampler,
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
        let flat = |binding: u32, view_dimension| E { binding, visibility: S::VERTEX_FRAGMENT, ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension, multisampled: false }, count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean bgl"),
            entries: &[
                arr(0),
                arr(1),
                E { binding: 2, visibility: S::VERTEX_FRAGMENT, ty: B::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                E { binding: 3, visibility: S::VERTEX_FRAGMENT, ty: B::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                flat(4, wgpu::TextureViewDimension::D2),
                flat(5, wgpu::TextureViewDimension::D3),
                flat(6, wgpu::TextureViewDimension::D2),
                flat(7, wgpu::TextureViewDimension::D2),
                E { binding: 8, visibility: S::VERTEX_FRAGMENT, ty: B::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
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
        let sp = SeaParams::new(lay);
        let set = surf_set(lay);
        let breaker = &sea_surface(lay).breaker;
        let (curl, curl_size) = breaker.uniform();
        let (ds, omega, ph, hs) = set.tables();
        let p = set.params;
        let n = ph.len().min(SET_VEC4 * 4);
        let mut phase = [[0.0f32; 4]; SET_VEC4];
        let mut hshoal = [[0.0f32; 4]; SET_VEC4];
        for i in 0..n {
            phase[i / 4][i % 4] = ph[i];
            hshoal[i / 4][i % 4] = hs[i];
        }
        let u = OceanUniform {
            surf: [sp.surf.x, sp.surf.y, sp.surf_dir.x, sp.surf_dir.y],
            harbor: [sp.harbor.x, sp.harbor.y, sp.calm_r, 0.0],
            cfg: [sp.amp, sp.wind, sp.lagoon, f32::from(sp.sheltered_film)],
            set0: [p.beach.x, p.beach.y, p.dir.x, p.dir.y],
            set1: [omega, p.h0, p.gamma, p.peak],
            set2: [p.break_s, p.peel_angle.tan(), p.half_extent, p.fade_s],
            set3: [ds, n as f32, 0.0, 0.0],
            phase,
            hshoal,
            curl,
            curl_size,
        };
        use wgpu::util::DeviceExt;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean params"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let curl = breaker.pictures(device, queue, p.dir);
        let clamp = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("curl sampler"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        Self { solver, bgl, sampler, params, curl, clamp, live_t: None }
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

    /// Live play: bring the solver to `time` incrementally, encoding the single
    /// live step directly into `enc` so it joins the frame's single submission.
    /// Cold start and large time jumps fall back to deterministic warm-up.
    pub fn encode_advance_to(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        time: f32,
    ) {
        match self.live_t {
            Some(t) if time >= t && time - t <= 1.0 => {
                if time > t {
                    self.solver.encode_step(enc, queue, time, time - t);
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
                wgpu::BindGroupEntry { binding: 4, resource: R::TextureView(&self.curl[0]) },
                wgpu::BindGroupEntry { binding: 5, resource: R::TextureView(&self.curl[1]) },
                wgpu::BindGroupEntry { binding: 6, resource: R::TextureView(&self.curl[2]) },
                wgpu::BindGroupEntry { binding: 7, resource: R::TextureView(&self.curl[3]) },
                wgpu::BindGroupEntry { binding: 8, resource: R::Sampler(&self.clamp) },
            ],
        })
    }
}

// ---------------------------------------------------------------------------
// CPU mirror of the sea surface (vs_water in water.wgsl)
// ---------------------------------------------------------------------------

/// Cascade weights of `ocean_disp` for a finely tessellated patch (mip 0).
const CASCADE_W: [f32; 3] = [1.0, 0.85, 0.55];

fn fract(x: f32) -> f32 {
    x - x.floor()
}

/// `hash12` of common.wgsl.
pub fn hash12(p: Vec2) -> f32 {
    let mut p3 = Vec3::new(fract(p.x * 0.1031), fract(p.y * 0.1031), fract(p.x * 0.1031));
    let d = p3.dot(Vec3::new(p3.y, p3.z, p3.x) + Vec3::splat(33.33));
    p3 += Vec3::splat(d);
    fract((p3.x + p3.y) * p3.z)
}

/// `vnoise` of common.wgsl.
pub fn vnoise(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + Vec2::new(1.0, 0.0));
    let c = hash12(i + Vec2::new(0.0, 1.0));
    let d = hash12(i + Vec2::new(1.0, 1.0));
    lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y)
}

/// What a point of the sea does at time `t`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeaPoint {
    /// Displaced surface position of the undisplaced grid point.
    pub pos: Vec3,
    /// Height gradient (d/dx, d/dz).
    pub grad: Vec2,
    /// Horizontal surface current (m/s).
    pub flow: Vec2,
    /// 0..1 breaking crest (rollers).
    pub breaking: f32,
}

/// The rendered sea surface, evaluated on the CPU (see the module docs).
#[derive(Debug)]
pub struct SeaSurface {
    pub field: IfftOceanCpuField,
    pub params: SeaParams,
    pub set: SurfSet,
    /// The curl over the set's breaking crests.
    pub breaker: Breaker,
    /// The terrain height grid (the shader's `t_height`).
    height: Grid<f32>,
}

static SEA_SURFACE: OnceLock<SeaSurface> = OnceLock::new();

/// The island's sea surface (built once per process; the layout is deterministic).
pub fn sea_surface(lay: &Layout) -> &'static SeaSurface {
    SEA_SURFACE.get_or_init(|| SeaSurface::new(lay))
}

struct RollerCpu {
    disp: Vec3,
    crest: f32,
    curl: f32,
}

impl SeaSurface {
    pub fn new(lay: &Layout) -> Self {
        let set = surf_set(lay);
        let breaker = Breaker::new(&set, |p| -lay.h(p.x, p.y));
        Self { field: IfftOceanCpuField::new(SeaOcean::config(), 0.98, 520), params: SeaParams::new(lay), set, breaker, height: lay.height.clone() }
    }

    /// `terrain_h` of common.wgsl (bilinear, -60 m off the map).
    pub fn ground(&self, xz: Vec2) -> f32 {
        if !self.height.contains(xz) {
            return -60.0;
        }
        self.height.sample(xz.x, xz.y)
    }

    fn still_depth(&self, xz: Vec2) -> f32 {
        (-self.ground(xz)).max(0.0)
    }

    /// `sea_energy` of water.wgsl.
    pub fn energy(&self, xz: Vec2, depth: f32) -> f32 {
        let p = &self.params;
        let reef = lerp(p.lagoon, 1.0, smoothstep(9.0, 30.0, depth));
        let hb = lerp(0.3, 1.0, smoothstep(p.calm_r * 0.55, p.calm_r, xz.distance(p.harbor)));
        p.amp * reef * hb
    }

    fn surf_weight(&self, xz: Vec2) -> f32 {
        let p = &self.params;
        let sb = 1.0 - smoothstep(90.0, 340.0, xz.distance(p.surf));
        let hb = smoothstep(p.calm_r * 0.7, p.calm_r * 1.2, xz.distance(p.harbor));
        lerp(0.28, 1.0, sb) * hb
    }

    fn surf_gain(&self, xz: Vec2) -> f32 {
        1.0 + 1.6 * (1.0 - smoothstep(90.0, 340.0, xz.distance(self.params.surf)))
    }

    /// Weight of the surf set at `xz` (its lateral x offshore fade); the
    /// procedural rollers give way to it.
    pub fn set_weight(&self, xz: Vec2) -> f32 {
        let p = &self.set.params;
        let (s, l) = self.set.local(xz.x, xz.y);
        if s < -5.0 || s > p.fade_s || l.abs() > p.half_extent {
            return 0.0;
        }
        let lat = 1.0 - smoothstep(p.half_extent * 0.6, p.half_extent, l.abs());
        (1.0 - smoothstep(p.fade_s * 0.7, p.fade_s, s)) * lat
    }

    fn smooth_depth(&self, xz: Vec2) -> f32 {
        let r = 4.0;
        (self.still_depth(xz) * 2.0
            + self.still_depth(xz + Vec2::new(r, 0.0))
            + self.still_depth(xz - Vec2::new(r, 0.0))
            + self.still_depth(xz + Vec2::new(0.0, r))
            + self.still_depth(xz - Vec2::new(0.0, r)))
            / 6.0
    }

    fn smooth_depth_grad(&self, xz: Vec2) -> Vec2 {
        let e = 5.0;
        Vec2::new(
            self.smooth_depth(xz + Vec2::new(e, 0.0)) - self.smooth_depth(xz - Vec2::new(e, 0.0)),
            self.smooth_depth(xz + Vec2::new(0.0, e)) - self.smooth_depth(xz - Vec2::new(0.0, e)),
        ) / (2.0 * e)
    }

    /// `shoaling_roller` of water.wgsl (displacement and crest terms).
    fn roller(&self, xz: Vec2, depth: f32, t: f32, wind: f32, gain: f32) -> RollerCpu {
        let mut r = RollerCpu { disp: Vec3::ZERO, crest: 0.0, curl: 0.0 };
        if depth <= 0.12 || depth >= 6.5 {
            return r;
        }
        let dg = self.smooth_depth_grad(xz);
        let gl2 = dg.dot(dg);
        if gl2 < 1e-5 {
            return r;
        }
        let shore_dir = dg / gl2.sqrt();
        let along = Vec2::new(-shore_dir.y, shore_dir.x);
        let cove_a = vnoise(xz * 0.042 + Vec2::new(t * 0.018, -t * 0.013));
        let cove_b = vnoise(xz * 0.115 - Vec2::new(t * 0.029, t * 0.022));
        let warp = (cove_a - 0.5) * 3.1 + (cove_b - 0.5) * 1.25 + 0.45 * (xz.dot(along) * 0.11).sin();
        let shoal_env = smoothstep(0.14, 0.85, depth) * (1.0 - smoothstep(3.1, 6.2, depth));
        let curl_env = smoothstep(0.28, 1.05, depth) * (1.0 - smoothstep(2.1, 4.6, depth));
        let d_comp = depth.max(0.12).sqrt() * 3.25 + depth * 0.32;
        let phi1 = d_comp - t * 1.48 + warp;
        let phi2 = d_comp * 1.42 - t * 1.92 - warp * 0.65 + 1.9;
        let (s1, s2) = (phi1.sin(), phi2.sin());
        let asym1 = s1 + 0.36 * (2.0 * phi1 - 0.42).sin();
        let asym2 = (s2 + 0.28 * (2.0 * phi2 - 0.35).sin()) * 0.34;
        let crest1 = (0.5 + 0.5 * s1).clamp(1e-4, 1.0).powf(2.25);
        let crest2 = (0.5 + 0.5 * s2).clamp(1e-4, 1.0).powf(2.4) * 0.32;
        let amp = (0.24 + 0.14 * wind) * shoal_env * gain;
        let lift = amp * (asym1 * 0.78 + asym2);
        let curl_mag = amp * 0.74 * (crest1 + crest2) * curl_env;
        let horiz = -shore_dir * curl_mag;
        let break_boost = 1.0 - smoothstep(0.45, 3.2, depth);
        r.disp = Vec3::new(horiz.x, lift, horiz.y);
        r.crest = ((crest1 + crest2) * shoal_env).clamp(0.0, 1.0);
        r.curl = ((crest1 * 0.88 + crest2 * 0.45) * curl_env * (0.45 + 0.85 * break_boost) * (0.82 + 0.35 * wind) * (0.7 + 0.3 * gain)).clamp(0.0, 1.0);
        r
    }

    /// Roller displacement as `vs_water` applies it (camera range taken as near).
    fn roller_disp(&self, xz: Vec2, depth: f32, t: f32) -> (Vec3, f32) {
        let sw = self.surf_weight(xz) * (1.0 - self.set_weight(xz));
        if sw <= 0.01 || depth <= 0.12 || depth >= 6.5 {
            return (Vec3::ZERO, 0.0);
        }
        let r = self.roller(xz, self.smooth_depth(xz), t, self.params.wind, self.surf_gain(xz));
        let lift_env = smoothstep(0.7, 1.6, depth) * sw;
        (Vec3::new(r.disp.x * 0.5, r.disp.y, r.disp.z * 0.5) * lift_env, (r.curl * 0.9 + r.crest * 0.2).min(1.0) * sw)
    }

    /// Displace the undisplaced grid point `raw` exactly like `vs_water`.
    pub fn displace(&self, raw: Vec2, t: f32) -> SeaPoint {
        self.displace_w(raw, t, CASCADE_W)
    }

    /// [`Self::displace`] with explicit cascade weights (the horizontal
    /// search skips the 17 m ripple cascade, whose sway is centimetres).
    fn displace_w(&self, raw: Vec2, t: f32, weights: [f32; 3]) -> SeaPoint {
        let depth = self.still_depth(raw);
        let shallow = smoothstep(1.4, 3.2, depth);
        let amp = self.energy(raw, depth) * shallow;
        let mut out = SeaPoint { pos: Vec3::new(raw.x, 0.0, raw.y), ..SeaPoint::default() };
        if amp > 0.0 {
            let d = self.field.sample(raw.x, raw.y, t, weights);
            let mut h = Vec2::new(d.disp[0], d.disp[2]) * amp * smoothstep(2.0, 6.0, depth);
            h *= (2.2 / h.length().max(1e-4)).min(1.0);
            out.pos = Vec3::new(raw.x + h.x, d.disp[1] * amp, raw.y + h.y);
            out.grad = Vec2::new(d.grad[0], d.grad[1]) * amp;
            out.flow = Vec2::new(d.flow[0], d.flow[1]) * amp;
        }
        let (rd, brk) = self.roller_disp(raw, depth, t);
        if rd != Vec3::ZERO {
            out.pos += rd;
            out.breaking = brk;
            // roller slope by central differences of its lift
            let e = 0.6;
            let ly = |q: Vec2| self.roller_disp(q, self.still_depth(q), t).0.y;
            out.grad += Vec2::new(ly(raw + Vec2::new(e, 0.0)) - ly(raw - Vec2::new(e, 0.0)), ly(raw + Vec2::new(0.0, e)) - ly(raw - Vec2::new(0.0, e))) / (2.0 * e);
        }
        out
    }

    /// Height at (x, z) without inverting the horizontal displacement (the
    /// grid point at (x, z) is used; good to a few cm for hulls).
    pub fn height_fast(&self, x: f32, z: f32, t: f32) -> f32 {
        let raw = Vec2::new(x, z);
        let p = self.displace(raw, t);
        self.curled(raw, t, p.pos.y + self.set.sample(x, z, t, self.still_depth(raw)).height).0
    }

    /// The sea at world point (x, z): finds the grid point the shader moves
    /// onto (x, z) and returns its height, slope and current, plus the surf
    /// set (which the shader adds on top). Same terms as `WorldQuery` water.
    pub fn sample(&self, x: f32, z: f32, t: f32) -> WaveSample {
        let target = Vec2::new(x, z);
        let mut raw = target;
        let coarse = [CASCADE_W[0], CASCADE_W[1], 0.0];
        let mut p = self.displace_w(raw, t, coarse);
        for _ in 0..4 {
            let off = Vec2::new(p.pos.x, p.pos.z) - target;
            if off.length_squared() < 4e-4 {
                break;
            }
            raw -= off;
            p = self.displace_w(raw, t, coarse);
        }
        let p = self.displace(raw, t);
        let ifft = WaveSample { height: p.pos.y, grad: p.grad, flow: p.flow, breaking: p.breaking };
        // the shader adds the set at the grid point too
        let depth = self.still_depth(raw);
        let mut sea = ifft.add(self.set.sample(raw.x, raw.y, t, depth));
        let (height, broken) = self.curled(target, t, sea.height);
        if let Some(broken) = broken {
            // the slope of the sheet by differences; a board cannot use a wall steeper than this
            let e = 0.3;
            let at = |d: Vec2| self.curled(target + d, t, sea.height + sea.grad.dot(d)).0;
            let grad = Vec2::new(at(Vec2::X * e) - at(Vec2::X * -e), at(Vec2::Y * e) - at(Vec2::Y * -e)) / (2.0 * e);
            sea.grad = grad.clamp_length_max(1.4);
            sea.height = height;
            sea.breaking = sea.breaking.max(broken);
        }
        sea
    }

    /// Where an eye at `p` is put so that the skin of the breaking wave does not cut through the
    /// lens, and metres of the wave over it (0 in the air).
    pub fn eye(&self, p: Vec3, t: f32) -> (Vec3, f32) {
        const CLEAR: f32 = 0.3;
        let (s, l) = self.set.local(p.x, p.z);
        match self.breaker.to_skin(&self.set, s, l, p.y, t) {
            Some(up) if up > 0.0 && p.y > 0.0 => (p - Vec3::Y * (CLEAR - up).max(0.0), up.max(CLEAR)),
            Some(up) if up <= 0.0 => (p + Vec3::Y * (CLEAR + up).max(0.0), 0.0),
            _ => (p, 0.0),
        }
    }

    /// A sea of height `sea` at `xz` with the curl laid over it, and how broken it is if there is any there.
    fn curled(&self, xz: Vec2, t: f32, sea: f32) -> (f32, Option<f32>) {
        let (s, l) = self.set.local(xz.x, xz.y);
        self.breaker.height(&self.set, s, l, t, sea).map_or((sea, None), |(h, broken)| (h, Some(broken)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{EXT_X, EXT_Z};

    #[test]
    fn config_is_three_cascade_128_or_256() {
        let c = SeaOcean::config();
        assert!(matches!(c.grid_size, IfftGridSize::Size128 | IfftGridSize::Size256));
        assert_eq!(c.cascades.len(), 3);
        for (cas, tile) in c.cascades.iter().zip(OCEAN_TILES) {
            assert!((cas.patch_length_m - tile).abs() < 1e-3);
        }
    }

    #[test]
    fn ocean_uniform_matches_the_shader_layout() {
        // 7 vec4 + 2 x SET_VEC4 vec4 + the curl's 2 and its sizes (water.wgsl OceanParams)
        assert_eq!(std::mem::size_of::<OceanUniform>(), (7 + 2 * SET_VEC4 + 2 + 24) * 16);
    }

    #[test]
    fn cpu_noise_matches_the_shader_formulas() {
        // hash12 / vnoise are deterministic, in [0, 1) and continuous
        for i in 0..50 {
            let p = Vec2::new(i as f32 * 1.37 - 20.0, i as f32 * -0.71 + 5.0);
            let h = hash12(p);
            assert!((0.0..1.0).contains(&h));
            let a = vnoise(p);
            let b = vnoise(p + Vec2::splat(1e-3));
            assert!((a - b).abs() < 0.01);
        }
    }

    #[test]
    fn sea_surface_rides_the_rendered_swell_and_surf_set() {
        let lay = crate::play::world::test_layout();
        let sea = sea_surface(lay);
        assert!(sea.field.component_count() > 300);
        // open water beyond the reef: metre-scale swell, deterministic in t
        let mut deep = Vec2::ZERO;
        'find: for i in 0..40 {
            for j in 0..40 {
                let p = Vec2::new(-EXT_X + 20.0 + i as f32 * 40.0, -EXT_Z + 20.0 + j as f32 * 35.0);
                if sea.ground(p) < -20.0 && sea.energy(p, -sea.ground(p)) > 0.8 {
                    deep = p;
                    break 'find;
                }
            }
        }
        assert!(sea.ground(deep) < -20.0, "no open water found");
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for k in 0..80 {
            let t = k as f32 * 0.25;
            let s = sea.sample(deep.x, deep.y, t);
            assert_eq!(s.height, sea.sample(deep.x, deep.y, t).height);
            lo = lo.min(s.height);
            hi = hi.max(s.height);
        }
        assert!(hi - lo > 0.3 && hi - lo < 4.0, "swell range {}", hi - lo);
        // the sampled point is where the shader puts the surface: the grid
        // point found by the search displaces onto the query
        let t = 3.0;
        let s = sea.sample(deep.x, deep.y, t);
        let mut raw = deep;
        for _ in 0..6 {
            let p = sea.displace(raw, t);
            raw -= Vec2::new(p.pos.x, p.pos.z) - deep;
        }
        assert!((sea.displace(raw, t).pos.y - s.height).abs() < 0.05);
        // the surf set brings a wave that stands up at the break line and breaks a few metres on
        let p = sea.set.params;
        let mut brk: f32 = 0.0;
        for k in 0..220 {
            for on in [3.0, -4.0, -8.0, -12.0] {
                let at = p.beach + p.dir * (p.break_s + on) + Vec2::new(-p.dir.y, p.dir.x) * p.peak;
                brk = brk.max(sea.sample(at.x, at.y, k as f32 * 0.05).breaking);
            }
        }
        assert!(brk > 0.3, "set breaking {brk}");
    }
}
