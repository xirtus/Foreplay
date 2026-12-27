//! FluidFlux waterfall systems for the triple falls: the engine's own
//! `foreplay-render` glassy nappe ribbons + motion-blurred droplet streaks
//! (`FluidWaterfallStreaksGpu`), GPU spray/mist particles (`FluidParticlesGpu`)
//! and the lit spray volume (`FluidSprayVolume`).
//!
//! The showcase renders with a reverse-Z infinite projection (clear 0,
//! `GreaterEqual`, `linear = near / d`). The FluidFlux passes assume standard
//! depth (clear 1, `Less`, finite near/far). Each frame a small fullscreen pass
//! converts the showcase depth into a standard-depth `Depth32Float` copy built
//! for the finite projection below, and the library passes are given that copy
//! and a matching `proj * view`. Rasterised x/y are identical between the two
//! projections, so everything lines up with the scene.

#![allow(deprecated)]

use crate::layout::{Layout, POOL_LEVEL};
use bevy_math::{Mat4, Vec3};
use foreplay_render::fluid_lip_extractor::GpuLipSegment;
use foreplay_render::neptune::particles::{FluidParticleEmitter, FluidParticleKind, FluidRockLedgeCollider, FluidParticlesConfig, FluidParticlesGpu, FluidParticlesNiagaraParams};
use foreplay_render::fluid_spray_volume::{FluidSprayVolume, FluidSprayVolumeFrame, FluidSprayVolumeParams};
use foreplay_render::fluid_waterfall_streaks::{FluidWaterfallStreaksCamera, FluidWaterfallStreaksConfig, FluidWaterfallStreaksGpu};

/// Near / far of the standard-depth projection used by the FluidFlux passes.
pub const STD_NEAR: f32 = 0.5;
pub const STD_FAR: f32 = 3000.0;
const GRAVITY: f32 = 9.81;
/// Gemini runs 10 240 particles for 12 emitters over a 24 m foot; our foot
/// and ledges are about twice as wide, so the pool is scaled with them.
const PARTICLE_COUNT: u32 = 16_384;
/// Gemini's streak-camera exposure (`WaterfallMultiphaseRig::make_camera`).
const EXPOSURE: f32 = 0.58;
/// How dense the spray cloud is against the library's own. At full density its white puffs hide the
/// clear water, which is what this waterfall is about.
const SPRAY_CLOUD: f32 = 0.2;

/// The share of the sheets' whitewater the clear falls keep.
const CLEAR_WHITE: f32 = 0.2;
/// The share of the spray cloud they keep.
const CLEAR_CLOUD: f32 = 0.45;
/// The sky the sheets mirror, overhead and at the horizon: Gemini's deep blue, and the clear
/// falls' own, nearer to the blue of Fernbank's sky.
const GEMINI_SKY: [[f32; 3]; 2] = [[0.04, 0.28, 0.72], [0.24, 0.62, 0.92]];
const CLEAR_SKY: [[f32; 3]; 2] = [[0.12, 0.27, 0.48], [0.38, 0.57, 0.74]];

const CONVERT_WGSL: &str = r#"
struct P { near_rev: f32, near_s: f32, far_s: f32, pad: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var rev_depth: texture_depth_2d;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

struct FOut { @builtin(frag_depth) d: f32 };

@fragment
fn fs(@builtin(position) pos: vec4f) -> FOut {
    let d = textureLoad(rev_depth, vec2i(pos.xy), 0);
    var o: FOut;
    if (d <= 0.0) {
        o.d = 1.0;
        return o;
    }
    // reverse-Z infinite: d = near / z  ->  standard finite perspective_rh depth
    let z = p.near_rev / d;
    o.d = clamp(p.far_s * (z - p.near_s) / ((p.far_s - p.near_s) * z), 0.0, 1.0);
    return o;
}
"#;

#[allow(missing_debug_implementations)]
pub struct FallsFx {
    streaks: FluidWaterfallStreaksGpu,
    pub lips: Vec<GpuLipSegment>,
    emitters: Vec<FluidParticleEmitter>,
    ledges: Vec<FluidRockLedgeCollider>,
    convert_pipeline: wgpu::RenderPipeline,
    convert_bgl: wgpu::BindGroupLayout,
    convert_ubo: wgpu::Buffer,
    /// Droplets at the normal spray setting, and how much thicker or thinner the spray hangs.
    droplets: u32,
    spray_thickness: f32,
    /// Without the whitewater and the white streaks; somebody else draws the drops.
    clear: bool,
    /// Somebody else draws the sheets too.
    haze_only: bool,
}

/// Per-view resources (sized to the internal resolution, warmed for `View.time`).
#[allow(missing_debug_implementations)]
pub struct FallsFrame {
    _std_depth: wgpu::Texture,
    std_depth_view: wgpu::TextureView,
    /// FluidFlux's spray.
    spray: (FluidParticlesGpu, FluidSprayVolume, FluidSprayVolumeFrame),
    cam: FluidWaterfallStreaksCamera,
    convert_bg: wgpu::BindGroup,
    /// Particle clock of the last step (s), for stepping live frames incrementally.
    sim_time: f32,
}

fn hash(a: f32, b: f32) -> f32 {
    ((a * 12.9898 + b * 78.233).sin() * 43758.547).fract().abs()
}

/// Where a lip's free-fall parabola ends (its impact point).
pub fn lip_impact(s: &GpuLipSegment) -> Vec3 {
    let t = s.vel_tau[3];
    Vec3::new(s.pos_q[0] + s.vel_tau[0] * t, s.pos_q[1] + s.vel_tau[1] * t - 0.5 * GRAVITY * t * t, s.pos_q[2] + s.vel_tau[2] * t)
}

/// March the free-fall parabola from `p0` with `v0` until it meets the pool
/// surface or the terrain. Returns (tau, impact point).
fn impact(lay: &Layout, p0: Vec3, v0: Vec3, graze: f32) -> (f32, Vec3) {
    let mut t = 0.0;
    let dt = 0.01;
    let mut p = p0;
    while t < 3.0 {
        t += dt;
        p = p0 + v0 * t + Vec3::new(0.0, -0.5 * GRAVITY * t * t, 0.0);
        if p.y <= POOL_LEVEL {
            break;
        }
        if t > 0.25 && p.y < lay.h(p.x, p.z) - graze {
            break;
        }
    }
    (t, p)
}

/// Lips: the cascade's fused crest / ledge chutes (Gemini's extractor +
/// `filter_waterfall_crest_lips`, see `cascade.rs`) plus the thin side ribbons
/// seeping over the escarpment. Returns (lips, side ribbons as (lip, width, impact)).
fn author_lips(lay: &Layout) -> (Vec<GpuLipSegment>, Vec<(Vec3, f32, Vec3)>) {
    let mut lips = lay.cascade.lips.clone();
    let mut sides = Vec::new();
    for (k, f) in crate::scene::side_falls(lay).iter().enumerate() {
        let n = (f.width / 1.6).ceil().max(1.0) as usize;
        let seg_w = f.width / n as f32;
        let mut imp_sum = Vec3::ZERO;
        for s in 0..n {
            let u = (s as f32 + 0.5) / n as f32 - 0.5;
            let h = hash(f.lip.x + s as f32 * 3.1, k as f32);
            let h2 = hash(f.lip.z + s as f32 * 1.7, 9.0 + k as f32);
            let (speed, q, depth, w_scale) = (1.5 + 0.6 * h, 0.18 + 0.2 * h2, 0.08 + 0.06 * h2, 1.0 + 0.2 * h);
            let lip = Vec3::new(f.lip.x + u * f.width, f.lip.y, f.lip.z - 0.2);
            let v0 = Vec3::new(0.0, -0.35, speed);
            let (tau, hit) = impact(lay, lip, v0, 1.2);
            imp_sum += hit;
            lips.push(GpuLipSegment { pos_q: [lip.x, lip.y, lip.z, q], vel_tau: [v0.x, v0.y, v0.z, tau], outward_meta: [0.0, 1.0, seg_w * w_scale, depth] });
        }
        sides.push((f.lip, f.width, imp_sum / n as f32));
    }
    (lips, sides)
}

/// The highest-flux lip in each of `bins` equal X bins of `lips`.
fn best_per_bin(lips: &[&GpuLipSegment], bins: usize, x0: f32, x1: f32) -> Vec<GpuLipSegment> {
    let mut best: Vec<Option<GpuLipSegment>> = vec![None; bins];
    for s in lips {
        let b = (((s.pos_q[0] - x0) / (x1 - x0).max(1e-3)) * bins as f32).floor().clamp(0.0, bins as f32 - 1.0) as usize;
        if best[b].map(|o| s.pos_q[3] > o.pos_q[3]).unwrap_or(true) {
            best[b] = Some(**s);
        }
    }
    best.into_iter().flatten().collect()
}

/// Gemini's `build_preset_emitters` for `Preset::Waterfall` (fluid_flux_v2.rs,
/// full-width plunge mixing from ab5aea5), spread over our wider, tiered fall:
/// 1) aerated sheet spray tucked below the crest on the strongest chutes,
/// 2) wispy mist veils where chutes strike each ledge,
/// 3) billowing vapour + mixing boil every 4.8 m along the whole pool impact line.
fn author_emitters(lay: &Layout, sides: &[(Vec3, f32, Vec3)]) -> Vec<FluidParticleEmitter> {
    let mut out = Vec::new();
    let wy = POOL_LEVEL;
    let lips = &lay.cascade.lips;
    let (x0, x1) = (lay.cascade.x_lo - 2.0, lay.cascade.x_hi + 2.0);
    // 1) upper-lip aerated spray droplets (BP_FluxSplashes)
    let crest: Vec<&GpuLipSegment> = lips.iter().filter(|s| s.pos_q[1] > crate::cascade::CREST_SURFACE - 2.5).collect();
    for s in best_per_bin(&crest, 6, x0, x1) {
        let mut st = FluidParticleEmitter::waterfall_sheet_stream([s.pos_q[0], s.pos_q[1] - 0.85, s.pos_q[2] + 1.0], [0.9 * (s.outward_meta[2] / 2.4).max(0.6), 0.3, 0.4], [0.0, -0.35, 0.94], 4.5, 6.0, 0.10);
        st.size_life_bias = [0.22, 0.72, 1.20, 0.14];
        st.flags[1] = FluidParticleKind::PlungeSpray as u32;
        st.flags[2] = FluidParticleKind::PlungeSpray as u32;
        out.push(st);
    }
    // 2) mid-cliff ledge mist veils (BP_FluxSplashes2) at ledge impacts
    let ledge_hits: Vec<&GpuLipSegment> = lips.iter().filter(|s| lip_impact(s).y > wy + 2.0).collect();
    for s in best_per_bin(&ledge_hits, 9, x0, x1) {
        let p = lip_impact(&s);
        let mut mid = FluidParticleEmitter::plunge_pool_boil([p.x, p.y, p.z], 2.2, 2.0, 0.22);
        mid.size_life_bias = [0.42, 0.95, 1.55, 0.24];
        mid.flags[1] = FluidParticleKind::WaterfallMist as u32;
        mid.flags[2] = FluidParticleKind::PlungeSpray as u32;
        out.push(mid);
    }
    // 3) plunge pool billowing vapour & mixing boil across the full foot
    let pool_hits: Vec<Vec3> = lips.iter().map(lip_impact).filter(|p| p.y <= wy + 2.0).collect();
    if !pool_hits.is_empty() {
        let lo = pool_hits.iter().map(|p| p.x).fold(f32::MAX, f32::min);
        let hi = pool_hits.iter().map(|p| p.x).fold(f32::MIN, f32::max);
        let n = (((hi - lo) / 4.8).round() as usize).max(1) + 1;
        for j in 0..n {
            let bx = lo + (hi - lo) * j as f32 / (n - 1).max(1) as f32;
            // impact z of the nearest chute
            let iz = pool_hits.iter().min_by(|a, b| (a.x - bx).abs().total_cmp(&(b.x - bx).abs())).map(|p| p.z).unwrap_or(0.0);
            let mut boil = FluidParticleEmitter::plunge_pool_boil([bx, wy + 0.36, iz + 0.65], 4.0, 2.8, 0.58);
            boil.extent_spread = [2.4, 0.45, 1.5, 2.2];
            boil.size_life_bias = [0.76, 1.52, 2.80, 0.46];
            boil.flags[1] = FluidParticleKind::WaterfallMist as u32;
            boil.flags[2] = FluidParticleKind::PlungeSpray as u32;
            out.push(boil);
        }
    }
    // side ribbons: thin sheet spray and a small boil where they land
    for (lip, width, imp) in sides {
        let hw = width * 0.5;
        let mut st = FluidParticleEmitter::waterfall_sheet_stream([lip.x, lip.y - 0.6, lip.z + 0.5], [hw * 0.8, 0.3, 0.2], [0.0, -0.6, 0.8], 1.2, 3.0, 0.08);
        st.size_life_bias = [0.14, 1.6, 2.6, 0.7];
        out.push(st);
        let mut boil = FluidParticleEmitter::plunge_pool_boil([imp.x, imp.y + 0.3, imp.z + 0.3], (hw * 0.8).max(0.8), 1.6, 0.6);
        boil.size_life_bias = [0.4, 1.2, 2.4, 0.5];
        out.push(boil);
    }
    out
}

/// Gemini's `waterfall_rock_ledges`: one capsule shelf per ledge brink so
/// spray and droplets bounce off the tiers.
fn rock_ledges(lay: &Layout) -> Vec<FluidRockLedgeCollider> {
    let c = &lay.cascade;
    let half = (c.x_hi - c.x_lo) * 0.5 + 2.0;
    (1..crate::cascade::TIERS).map(|k| FluidRockLedgeCollider::new([c.chan_x, c.tier_y(k, c.chan_x), c.brink_z(k, c.chan_x)], 1.5, [0.0, 0.35, 0.94], half)).collect()
}

/// Orthographic sun camera enclosing every emitter and lip, padded for drift
/// (as `spray_sun_view_proj` in fluid_flux_v2). Returns (proj * view, depth range m).
fn spray_sun_view_proj(emitters: &[FluidParticleEmitter], lips: &[GpuLipSegment], water_y: f32, sun: Vec3) -> (Mat4, f32) {
    const DRIFT_PAD_M: f32 = 9.0;
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for e in emitters {
        let o = Vec3::new(e.origin_radius[0], e.origin_radius[1], e.origin_radius[2]);
        let ext = Vec3::new(e.extent_spread[0], e.extent_spread[1], e.extent_spread[2]).abs() + Vec3::splat(e.origin_radius[3].abs());
        lo = lo.min(o - ext);
        hi = hi.max(o + ext);
    }
    for s in lips {
        let p = Vec3::new(s.pos_q[0], s.pos_q[1], s.pos_q[2]);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    lo.y = lo.y.min(water_y - 1.0);
    let center = (lo + hi) * 0.5;
    let radius = (hi - lo).length() * 0.5 + DRIFT_PAD_M;
    let dir = sun.normalize();
    let up = if dir.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
    let view = Mat4::look_at_rh(center + dir * (radius * 2.0), center, up);
    let proj = Mat4::orthographic_rh(-radius, radius, -radius, radius, radius, radius * 3.0);
    (proj * view, radius * 2.0)
}

impl FallsFx {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, lay: &Layout, hdr: wgpu::TextureFormat) -> Result<Self, String> {
        let (lips, sides) = author_lips(lay);
        let emitters = author_emitters(lay, &sides);
        let ledges = rock_ledges(lay);
        let droplets = std::env::var("FALLS_DROPLETS").ok().and_then(|s| s.parse().ok()).unwrap_or(262_144);
        // Gemini's WaterfallMultiphaseRig streak config, verbatim
        let cfg = FluidWaterfallStreaksConfig {
            color_format: hdr,
            depth_format: wgpu::TextureFormat::Depth32Float,
            droplet_count: droplets,
            max_lip_segments: 1024,
            max_fall_tau_s: 2.85,
            shutter_dt_s: 1.0 / 120.0,
            min_streak_len_px: 2.0,
            max_streak_len_px: 26.0,
            min_streak_width_px: 1.0,
            max_streak_width_px: 2.3,
            sun_color: [2.25, 2.08, 1.80],
            sky_zenith_color: GEMINI_SKY[0],
            sky_horizon_color: GEMINI_SKY[1],
            absorption_rgb: [0.62, 0.22, 0.13],
            refraction_strength: 0.046,
            fresnel_f0: 0.0204,
            sparkle_intensity: 0.92,
        };
        let mut streaks = FluidWaterfallStreaksGpu::new(device, cfg).map_err(|e| format!("streaks: {e:?}"))?;
        streaks.upload_lip_segments(queue, &lips);
        eprintln!("[falls_fx] {} lip segments, {} emitters, {} droplets", lips.len(), emitters.len(), droplets);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("falls depth convert"), source: wgpu::ShaderSource::Wgsl(CONVERT_WGSL.into()) });
        let convert_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("falls depth convert bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&convert_bgl)], immediate_size: 0 });
        let convert_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("falls depth convert"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), targets: &[], compilation_options: Default::default() }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let convert_ubo = device.create_buffer(&wgpu::BufferDescriptor { label: Some("falls depth convert ubo"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Ok(Self { streaks, lips, emitters, ledges, convert_pipeline, convert_bgl, convert_ubo, droplets, spray_thickness: 1.0, clear: false, haze_only: false })
    }

    /// Build the per-view resources and warm the particles up deterministically
    /// for `time`: a fixed 4 s run-in plus the fraction of a second `time` adds.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: Mat4,
        fov_deg: f32,
        eye: Vec3,
        time: f32,
        iw: u32,
        ih: u32,
        near_rev: f32,
        rev_depth_view: &wgpu::TextureView,
        shadow: (&wgpu::TextureView, &wgpu::Sampler, Mat4),
    ) -> FallsFrame {
        let (std_depth, std_depth_view, convert_bg) = self.depth_copy(device, iw, ih, rev_depth_view);
        queue.write_buffer(&self.convert_ubo, 0, bytemuck::cast_slice(&[near_rev, STD_NEAR, STD_FAR, 0.0f32]));

        // ---- particles, warmed for this view's time
        let p_cfg = FluidParticlesConfig {
            particle_count: PARTICLE_COUNT,
            water_level_y: POOL_LEVEL,
            ..FluidParticlesConfig::default()
        };
        let mut particles = FluidParticlesGpu::new(device, p_cfg, &self.emitters);
        particles.set_niagara_params(FluidParticlesNiagaraParams { mist_max_radius_m: 1.45 });
        // the three cascade ledges (Gemini's waterfall_rock_ledges)
        particles.set_rock_ledges(&self.ledges);
        particles.update_lip_segments(queue, &self.lips);
        let steps = 120 + ((time.max(0.0) * 30.0) as u32 % 30);
        particles.step_substeps(device, queue, 1.0 / 30.0, steps);

        // ---- spray volume over the particle buffers
        let mut spray = FluidSprayVolume::new(device, particles.particle_buffer(), particles.alive_indices_buffer(), crate::render::HDR, iw, ih, &std_depth_view);
        // Gemini's SprayVolumeRig runs the library defaults
        spray.params = FluidSprayVolumeParams::default();
        spray.params.k_ext *= SPRAY_CLOUD * self.spray_thickness * if self.clear { CLEAR_CLOUD } else { 1.0 };
        spray.set_shadow_map(device, &std_depth_view, shadow.0, shadow.1, shadow.2.to_cols_array_2d());
        let (spray_frame, cam) = self.view_frame(&mut spray, view, fov_deg, eye, time, iw, ih, shadow.2);
        FallsFrame { _std_depth: std_depth, std_depth_view, spray: (particles, spray, spray_frame), cam, convert_bg, sim_time: time }
    }

    /// The falls' own copy of the scene's depth for one picture size.
    fn depth_copy(&self, device: &wgpu::Device, iw: u32, ih: u32, rev_depth_view: &wgpu::TextureView) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
        let std_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("falls std depth"),
            size: wgpu::Extent3d { width: iw, height: ih, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let std_depth_view = std_depth.create_view(&Default::default());
        let convert_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.convert_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.convert_ubo.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(rev_depth_view) },
            ],
        });
        (std_depth, std_depth_view, convert_bg)
    }

    /// Live play: `f` goes on at another picture size. Its drops keep flying and nothing is compiled
    /// again; [`Self::prepare`] took 5 s of an RTX 3070's driver at every step of the resolution.
    pub fn resize(&self, f: &mut FallsFrame, device: &wgpu::Device, iw: u32, ih: u32, rev_depth_view: &wgpu::TextureView) {
        (f._std_depth, f.std_depth_view, f.convert_bg) = self.depth_copy(device, iw, ih, rev_depth_view);
        f.spray.1.resize(device, iw, ih, &f.std_depth_view);
    }

    /// Live play: reuse `f` (built by [`Self::prepare`] for the same render size)
    /// for a new view, stepping the particles only by the time since the last
    /// frame instead of rebuilding them and re-running the 4 s warm-up.
    #[allow(clippy::too_many_arguments)]
    pub fn update_live(&self, f: &mut FallsFrame, device: &wgpu::Device, queue: &wgpu::Queue, view: Mat4, fov_deg: f32, eye: Vec3, time: f32, iw: u32, ih: u32, near_rev: f32, shadow_mat: Mat4) {
        queue.write_buffer(&self.convert_ubo, 0, bytemuck::cast_slice(&[near_rev, STD_NEAR, STD_FAR, 0.0f32]));
        let dt = time - f.sim_time;
        if dt > 0.0 {
            // the same 1/30 s step as the warm-up, at most 4 steps a frame
            let n = ((dt * 30.0).ceil() as u32).clamp(1, 4);
            f.spray.0.step_substeps(device, queue, (dt / n as f32).min(1.0 / 30.0), n);
        }
        f.sim_time = time;
        let (spray_frame, cam) = self.view_frame(&mut f.spray.1, view, fov_deg, eye, time, iw, ih, shadow_mat);
        f.spray.2 = spray_frame;
        f.cam = cam;
    }

    /// Live play: reuse `f` and encode single-substep (`>= 30 FPS`) particle
    /// stepping directly into `enc` so it joins the frame's single submission.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_update_live(
        &self,
        f: &mut FallsFrame,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        view: Mat4,
        fov_deg: f32,
        eye: Vec3,
        time: f32,
        iw: u32,
        ih: u32,
        near_rev: f32,
        shadow_mat: Mat4,
    ) {
        queue.write_buffer(&self.convert_ubo, 0, bytemuck::cast_slice(&[near_rev, STD_NEAR, STD_FAR, 0.0f32]));
        let dt = time - f.sim_time;
        if dt > 0.0 {
            // the same 1/30 s step as the warm-up, at most 4 steps a frame
            let n = ((dt * 30.0).ceil() as u32).clamp(1, 4);
            let sub_dt = (dt / n as f32).min(1.0 / 30.0);
            if n == 1 && sub_dt.is_finite() {
                f.spray.0.upload_uniforms(queue, sub_dt);
                f.spray.0.encode_step(enc);
            } else {
                f.spray.0.step_substeps(device, queue, sub_dt, n);
            }
        }
        f.sim_time = time;
        let (spray_frame, cam) = self.view_frame(&mut f.spray.1, view, fov_deg, eye, time, iw, ih, shadow_mat);
        f.spray.2 = spray_frame;
        f.cam = cam;
    }

    #[allow(clippy::too_many_arguments)]
    fn view_frame(&self, spray: &mut FluidSprayVolume, view: Mat4, fov_deg: f32, eye: Vec3, time: f32, iw: u32, ih: u32, shadow_mat: Mat4) -> (FluidSprayVolumeFrame, FluidWaterfallStreaksCamera) {
        let sun = crate::render::sun_dir();
        spray.update_shadow_matrix(shadow_mat.to_cols_array_2d());
        spray.set_time_s(time);
        let aspect = iw as f32 / ih as f32;
        let proj = Mat4::perspective_rh(fov_deg.to_radians(), aspect, STD_NEAR, STD_FAR);
        let vp = proj * view;
        let (sun_vp, sun_range) = spray_sun_view_proj(&self.emitters, &self.lips, POOL_LEVEL, sun);
        let inv_view = view.inverse();
        let right = inv_view.x_axis.truncate().normalize();
        let up = inv_view.y_axis.truncate().normalize();
        let fwd = -inv_view.z_axis.truncate().normalize();
        let spray_frame = FluidSprayVolumeFrame {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            sun_view_proj: sun_vp.to_cols_array_2d(),
            sun_depth_range_m: sun_range,
            cam_pos: eye.to_array(),
            cam_right: right.to_array(),
            cam_up: up.to_array(),
            cam_forward: fwd.to_array(),
            sun_dir: sun.to_array(),
            near: STD_NEAR,
            far: STD_FAR,
        };
        let mut cam = FluidWaterfallStreaksCamera::from_view_proj(view, proj, eye.to_array(), sun.to_array(), iw, ih, time, POOL_LEVEL);
        cam.exposure = EXPOSURE;
        cam.near_plane = STD_NEAR;
        cam.far_plane = STD_FAR;
        (spray_frame, cam)
    }

    /// The spray and mist sources, for any particle system that draws the falls' spray.
    #[must_use]
    pub fn emitters(&self) -> &[FluidParticleEmitter] {
        &self.emitters
    }

    /// How many droplets fly and how thick the spray hangs.
    pub fn set_spray(&mut self, spray: crate::settings::Spray) {
        use crate::settings::Spray;
        let (drops, thick) = match spray {
            Spray::Light => (0.4, 0.4),
            Spray::Normal => (1.0, 1.0),
            Spray::Heavy => (2.0, 1.8),
        };
        self.streaks.config_mut().droplet_count = ((self.droplets as f32 * drops) as u32).min(foreplay_render::fluid_waterfall_streaks::MAX_DROPLET_COUNT);
        self.spray_thickness = thick;
    }

    /// Clear water: hardly any white where the sheets meet rock and pool, and no streaks.
    pub fn set_clear(&mut self, clear: bool, haze_only: bool) {
        self.clear = clear;
        self.haze_only = haze_only;
        self.streaks.set_whiteness(if clear { CLEAR_WHITE } else { 1.0 });
        let sky = if clear { CLEAR_SKY } else { GEMINI_SKY };
        let config = self.streaks.config_mut();
        (config.sky_zenith_color, config.sky_horizon_color) = (sky[0], sky[1]);
    }

    /// Encode the depth convert and the glassy nappe into `hdr`.
    /// `scene_color` must be a copy of `hdr` (refraction source).
    pub fn encode_nappe(&self, f: &FallsFrame, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, scene_color: &wgpu::TextureView, hdr: &wgpu::TextureView) {
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("falls depth convert"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &f.std_depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.convert_pipeline);
            rp.set_bind_group(0, &f.convert_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        if !self.haze_only {
            self.streaks.render_nappe(device, queue, enc, &f.cam, scene_color, &f.std_depth_view, hdr, None);
        }
    }

    /// Encode the droplet streaks and the lit spray volume (after `encode_nappe`
    /// and any aerated body layer drawn over it).
    pub fn encode_spray(&self, f: &FallsFrame, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView) {
        if !self.clear {
            self.streaks.render_streaks(device, queue, enc, &f.cam, &f.std_depth_view, hdr, None);
        }
        if !falls_no_spray() {
            let (particles, spray, frame) = &f.spray;
            spray.encode(queue, enc, particles.indirect_args_buffer(), frame, hdr);
        }
    }
}

#[inline]
fn falls_no_spray() -> bool {
    #[cfg(test)]
    {
        std::env::var_os("FALLS_NO_SPRAY").is_some()
    }
    #[cfg(not(test))]
    {
        static NO_SPRAY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *NO_SPRAY.get_or_init(|| std::env::var_os("FALLS_NO_SPRAY").is_some())
    }
}
