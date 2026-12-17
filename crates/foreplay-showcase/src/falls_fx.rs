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
use foreplay_render::fluid_particles_gpu::{FluidParticleEmitter, FluidParticleKind, FluidParticlesConfig, FluidParticlesGpu, FluidParticlesNiagaraParams};
use foreplay_render::fluid_spray_volume::{FluidSprayVolume, FluidSprayVolumeFrame, FluidSprayVolumeParams};
use foreplay_render::fluid_waterfall_streaks::{FluidWaterfallStreaksCamera, FluidWaterfallStreaksConfig, FluidWaterfallStreaksGpu};

/// Near / far of the standard-depth projection used by the FluidFlux passes.
pub const STD_NEAR: f32 = 0.5;
pub const STD_FAR: f32 = 3000.0;
const GRAVITY: f32 = 9.81;
const PARTICLE_COUNT: u32 = 16_384;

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

/// One main or side fall, as authored lip segments plus where it lands.
struct FallInfo {
    main: bool,
    lip: Vec3,
    width: f32,
    /// Mean landing point (pool surface or first rock hit).
    impact: Vec3,
}

#[allow(missing_debug_implementations)]
pub struct FallsFx {
    streaks: FluidWaterfallStreaksGpu,
    pub lips: Vec<GpuLipSegment>,
    emitters: Vec<FluidParticleEmitter>,
    convert_pipeline: wgpu::RenderPipeline,
    convert_bgl: wgpu::BindGroupLayout,
    convert_ubo: wgpu::Buffer,
}

/// Per-view resources (sized to the internal resolution, warmed for `View.time`).
#[allow(missing_debug_implementations)]
pub struct FallsFrame {
    _std_depth: wgpu::Texture,
    std_depth_view: wgpu::TextureView,
    particles: FluidParticlesGpu,
    spray: FluidSprayVolume,
    spray_frame: FluidSprayVolumeFrame,
    cam: FluidWaterfallStreaksCamera,
    convert_bg: wgpu::BindGroup,
}

fn hash(a: f32, b: f32) -> f32 {
    ((a * 12.9898 + b * 78.233).sin() * 43758.547).fract().abs()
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

/// Author the lip segments of the three main falls and the side ribbons.
fn author_lips(lay: &Layout) -> (Vec<GpuLipSegment>, Vec<FallInfo>) {
    let side = crate::scene::side_falls(lay);
    let mut lips = Vec::new();
    let mut infos = Vec::new();
    for (k, f) in lay.falls.iter().chain(side.iter()).enumerate() {
        let main = k < lay.falls.len();
        // main falls: broad-crested weir, critical depth ~0.7 m -> v ~ sqrt(g h) ~ 2.6 m/s
        // side ribbons: thin seeps pushing just clear of the rock
        let n = if main { (f.width / 1.9).ceil() as usize } else { (f.width / 1.6).ceil().max(1.0) as usize };
        let seg_w = f.width / n as f32;
        let mut imp_sum = Vec3::ZERO;
        for s in 0..n {
            let u = (s as f32 + 0.5) / n as f32 - 0.5;
            let h = hash(f.lip.x + s as f32 * 3.1, k as f32);
            let h2 = hash(f.lip.z + s as f32 * 1.7, 9.0 + k as f32);
            // slightly bowed crest: centre pushes out further than the edges
            let bow = 1.0 - (u * 2.0).powi(2) * 0.35;
            let (speed, q, depth, w_scale) = if main {
                ((2.4 + 0.9 * h) * bow, (1.1 + 1.3 * h2) * bow, 0.45 + 0.3 * h2, 1.05 + 0.35 * h)
            } else {
                (1.5 + 0.6 * h, 0.18 + 0.2 * h2, 0.08 + 0.06 * h2, 1.0 + 0.2 * h)
            };
            let x = f.lip.x + u * f.width;
            let lip = Vec3::new(x, f.lip.y, f.lip.z - if main { 0.0 } else { 0.2 });
            let v0 = Vec3::new(0.0, -0.35, speed);
            let (tau, hit) = impact(lay, lip, v0, if main { 0.05 } else { 1.2 });
            imp_sum += hit;
            lips.push(GpuLipSegment {
                pos_q: [lip.x, lip.y, lip.z, q],
                vel_tau: [v0.x, v0.y, v0.z, tau],
                outward_meta: [0.0, 1.0, seg_w * w_scale, depth],
            });
        }
        let impact = imp_sum / n as f32;
        eprintln!("[falls_fx] fall {k} ({}) lip {:.1?} width {:.1} -> {n} segments, impact {:.1?} tau {:.2}", if main { "main" } else { "side" }, f.lip, f.width, impact, lips.last().map(|l| l.vel_tau[3]).unwrap_or(0.0));
        infos.push(FallInfo { main, lip: f.lip, width: f.width, impact });
    }
    (lips, infos)
}

fn author_emitters(infos: &[FallInfo]) -> Vec<FluidParticleEmitter> {
    let mut out = Vec::new();
    let wy = POOL_LEVEL;
    for f in infos {
        let hw = f.width * 0.5;
        if f.main {
            // aerated sheet filaments peeling off just below the crest
            let mut st = FluidParticleEmitter::waterfall_sheet_stream([f.lip.x, f.lip.y - 1.0, f.lip.z + 1.0], [hw * 0.9, 0.4, 0.4], [0.0, -0.4, 0.92], 3.0, 7.0, 0.12);
            st.size_life_bias = [0.24, 2.6, 3.6, 0.55];
            st.flags[2] = FluidParticleKind::PlungeSpray as u32;
            out.push(st);
            // heavy billowing boil and vapour across the whole foot
            for j in 0..3 {
                let bx = (j as f32 - 1.0) * hw * 0.62;
                let mut boil = FluidParticleEmitter::plunge_pool_boil([f.impact.x + bx, wy + 0.4, f.impact.z + 0.6], (hw * 0.45).max(2.0), 3.2, 0.62);
                boil.extent_spread = [hw * 0.35, 0.45, 1.6, 2.4];
                boil.size_life_bias = [0.85, 1.8, 3.6, 0.55];
                boil.flags[1] = FluidParticleKind::WaterfallMist as u32;
                boil.flags[2] = FluidParticleKind::PlungeSpray as u32;
                out.push(boil);
            }
            // vapour veil climbing the lower third of the face
            let mut veil = FluidParticleEmitter::plunge_pool_boil([f.impact.x, wy + 7.0, f.impact.z - 0.5], hw * 0.7, 2.2, 0.9);
            veil.size_life_bias = [0.7, 1.6, 3.2, 0.85];
            veil.flags[1] = FluidParticleKind::WaterfallMist as u32;
            veil.flags[2] = FluidParticleKind::WaterfallMist as u32;
            out.push(veil);
        } else {
            let mut st = FluidParticleEmitter::waterfall_sheet_stream([f.lip.x, f.lip.y - 0.6, f.lip.z + 0.5], [hw * 0.8, 0.3, 0.2], [0.0, -0.6, 0.8], 1.2, 3.0, 0.08);
            st.size_life_bias = [0.14, 1.6, 2.6, 0.7];
            out.push(st);
            let mut boil = FluidParticleEmitter::plunge_pool_boil([f.impact.x, f.impact.y + 0.3, f.impact.z + 0.3], (hw * 0.8).max(0.8), 1.6, 0.6);
            boil.size_life_bias = [0.4, 1.2, 2.4, 0.5];
            out.push(boil);
        }
    }
    out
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
        let (lips, infos) = author_lips(lay);
        let emitters = author_emitters(&infos);
        let droplets = std::env::var("FALLS_DROPLETS").ok().and_then(|s| s.parse().ok()).unwrap_or(196_608);
        let cfg = FluidWaterfallStreaksConfig {
            color_format: hdr,
            depth_format: wgpu::TextureFormat::Depth32Float,
            droplet_count: droplets,
            max_lip_segments: 256,
            max_fall_tau_s: 3.0,
            shutter_dt_s: 1.0 / 120.0,
            min_streak_len_px: 2.0,
            max_streak_len_px: 26.0,
            min_streak_width_px: 1.0,
            max_streak_width_px: 2.3,
            // scene units: sun radiance 5.2, whites sit near 1.2-1.6 before exposure
            sun_color: [1.55, 1.44, 1.26],
            sky_zenith_color: [0.10, 0.26, 0.62],
            sky_horizon_color: [0.45, 0.62, 0.80],
            absorption_rgb: [3.0, 0.9, 1.2],
            refraction_strength: 0.046,
            fresnel_f0: 0.0204,
            sparkle_intensity: 0.8,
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
        Ok(Self { streaks, lips, emitters, convert_pipeline, convert_bgl, convert_ubo })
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
        let sun = crate::render::sun_dir();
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
        queue.write_buffer(&self.convert_ubo, 0, bytemuck::cast_slice(&[near_rev, STD_NEAR, STD_FAR, 0.0f32]));
        let convert_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.convert_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.convert_ubo.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(rev_depth_view) },
            ],
        });

        // ---- particles, warmed for this view's time
        let p_cfg = FluidParticlesConfig {
            particle_count: PARTICLE_COUNT,
            water_level_y: POOL_LEVEL,
            wind_velocity: [0.9, 0.25, 0.6],
            ..FluidParticlesConfig::default()
        };
        let mut particles = FluidParticlesGpu::new(device, p_cfg, &self.emitters);
        particles.set_niagara_params(FluidParticlesNiagaraParams { mist_max_radius_m: 2.6 });
        // the falls are free-standing curtains: no mid-fall rock shelves
        particles.set_rock_ledges(&[]);
        particles.update_lip_segments(queue, &self.lips);
        let steps = 120 + ((time.max(0.0) * 30.0) as u32 % 30);
        particles.step_substeps(device, queue, 1.0 / 30.0, steps);

        // ---- spray volume over the particle buffers
        let aspect = iw as f32 / ih as f32;
        let proj = Mat4::perspective_rh(fov_deg.to_radians(), aspect, STD_NEAR, STD_FAR);
        let vp = proj * view;
        let mut spray = FluidSprayVolume::new(device, particles.particle_buffer(), particles.alive_indices_buffer(), crate::render::HDR, iw, ih, &std_depth_view);
        spray.params = FluidSprayVolumeParams { sun_radiance: [1.25, 1.17, 1.02], sky_ambient: [0.42, 0.50, 0.62], k_ext: 1.0, ..FluidSprayVolumeParams::default() };
        spray.set_shadow_map(device, &std_depth_view, shadow.0, shadow.1, shadow.2.to_cols_array_2d());
        spray.set_time_s(time);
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
        cam.exposure = 1.0;
        cam.near_plane = STD_NEAR;
        cam.far_plane = STD_FAR;
        FallsFrame { _std_depth: std_depth, std_depth_view, particles, spray, spray_frame, cam, convert_bg }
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
        self.streaks.render_nappe(device, queue, enc, &f.cam, scene_color, &f.std_depth_view, hdr, None);
    }

    /// Encode the droplet streaks and the lit spray volume (after `encode_nappe`
    /// and any aerated body layer drawn over it).
    pub fn encode_spray(&self, f: &FallsFrame, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView) {
        self.streaks.render_streaks(device, queue, enc, &f.cam, &f.std_depth_view, hdr, None);
        if std::env::var("FALLS_NO_SPRAY").is_err() {
            f.spray.encode(queue, enc, f.particles.indirect_args_buffer(), &f.spray_frame, hdr);
        }
    }
}
