//! Tryst step 1 in Fernbank: the falls drawn inside Fernbank's own frame (its HDR target, its
//! reversed depth, its sun). The falling sheets are Tryst's (`foreplay_tryst::falls`), the
//! spray and mist Iguazu's, from the same lips and emitters the FluidFlux falls use. The
//! waterfall setting (`crate::settings`) swaps the whole FluidFlux falls out for it, so the two
//! can be compared picture for picture and millisecond for millisecond.
//!
//! What it saves: the FluidFlux spray needs a standard-depth copy of the scene every frame and
//! (as written for captures) a fresh particle pool warmed with 120+ substeps; Iguazu keeps its
//! particles on the GPU across frames, steps them once and tests Fernbank's depth directly.

use bevy_math::{Mat4, Vec3};
use foreplay_render::fluid_lip_extractor::GpuLipSegment;
use foreplay_render::neptune::particles::{FluidParticleEmitter, FluidParticleKind};
use foreplay_tryst::falls::{FallsLook, FallsRenderer, Lip, SunMap};
use foreplay_tryst::{Frame, Sky, Sun, View, Weather, Wind};
use iguazu::{DrawSettings, HeightField, IguazuConfig, IguazuRenderer, IguazuSystem, Look, Particle};

use crate::layout::{Layout, POOL_LEVEL};
use crate::settings::{Falls, Spray};

/// Whether `FP_TRYST` (a comma-separated list, or `all`) asks for `part`.
#[must_use]
pub fn wanted(part: &str) -> bool {
    std::env::var("FP_TRYST").is_ok_and(|v| v.split(',').any(|p| p == part || p == "all"))
}

/// Seconds simulated before a still capture, so the spray has filled in.
const WARM_SECONDS: f32 = 4.0;
const STEP: f32 = 1.0 / 30.0;
const DROPS: u32 = 24_576;
const MIST: u32 = 12_288;
const DROPS_OPACITY: f32 = 0.55;
const MIST_OPACITY: f32 = 0.03;

/// One kind of particle in the falls.
struct Stream {
    sys: IguazuSystem,
    look: IguazuRenderer,
    settings: DrawSettings,
    config: IguazuConfig,
    /// (emitter, particles per second).
    sources: Vec<(FluidParticleEmitter, f32)>,
    owed: Vec<f32>,
    /// Seconds of spray thrown so far.
    clock: f32,
}

/// How hard the water strikes at a place along the foot, 0 to 1. A fall comes down in pulses, so
/// the mist leaves in puffs with clear air between them, never as one even bank.
fn pulse(at: Vec3, time: f32) -> f32 {
    let n = |x: f32, y: f32, z: f32| {
        let (i, f) = (Vec3::new(x, y, z).floor(), Vec3::new(x, y, z).fract_gl());
        let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
        let c = |a: i32, b: i32, d: i32| {
            let k = (i.x as i32 + a).wrapping_mul(73_856_093) ^ (i.y as i32 + b).wrapping_mul(19_349_663) ^ (i.z as i32 + d).wrapping_mul(83_492_791);
            hash(k as u32)
        };
        let row = |b: i32, d: i32| c(0, b, d) + (c(1, b, d) - c(0, b, d)) * f.x;
        let flat = |d: i32| row(0, d) + (row(1, d) - row(0, d)) * f.y;
        flat(0) + (flat(1) - flat(0)) * f.z
    };
    let v = 0.65 * n(at.x * 0.22, at.z * 0.22, time * 0.35) + 0.35 * n(at.x * 0.7 + 40.0, at.z * 0.7, time * 0.9);
    let t = ((v - 0.38) / 0.34).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[allow(missing_debug_implementations)]
pub struct TrystSpray {
    drops: Stream,
    mist: Stream,
    /// The falling sheets themselves.
    sheets: FallsRenderer,
    /// Simulated time so far (None until the first frame).
    clock: Option<f32>,
    /// The depth buffer the soft looks fade against (rebound when the targets change).
    depth: Option<wgpu::TextureView>,
    seed: u32,
    previous: Option<View>,
}

fn hash(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x >> 8) as f32 / (1u32 << 24) as f32
}

/// The ground around the falls, for Iguazu's collisions.
pub fn height_field(lay: &Layout, emitters: &[FluidParticleEmitter]) -> HeightField {
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for e in emitters {
        let o = e.origin_radius;
        lo = [lo[0].min(o[0]), lo[1].min(o[2])];
        hi = [hi[0].max(o[0]), hi[1].max(o[2])];
    }
    let pad = 30.0;
    let cell = 0.5;
    let origin = [lo[0] - pad, lo[1] - pad];
    let width = (((hi[0] - lo[0]) + 2.0 * pad) / cell).ceil() as u32 + 1;
    let depth = (((hi[1] - lo[1]) + 2.0 * pad) / cell).ceil() as u32 + 1;
    let heights = (0..depth)
        .flat_map(|j| (0..width).map(move |i| (i, j)))
        .map(|(i, j)| lay.h(origin[0] + i as f32 * cell, origin[1] + j as f32 * cell))
        .collect();
    HeightField { width, depth, origin_xz: origin, cell, heights }
}

impl Stream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hf: &HeightField,
        look: Look,
        capacity: u32,
        settings: DrawSettings,
        config: IguazuConfig,
        sources: Vec<FluidParticleEmitter>,
    ) -> Result<Self, String> {
        let mut sys = IguazuSystem::new(device, capacity, 1).map_err(|e| e.0)?;
        sys.set_height_field(device, queue, hf).map_err(|e| e.0)?;
        let look = IguazuRenderer::with_depth(device, &sys, look, crate::render::HDR, crate::render::DEPTH, iguazu::DepthOrder::Reversed).map_err(|e| e.0)?;
        // share the pool between the sources by their width, so it stays about full
        let weight: Vec<f32> = sources.iter().map(|e| 1.0 + e.extent_spread[0].abs() + e.origin_radius[3]).collect();
        let total: f32 = weight.iter().sum::<f32>().max(1e-3);
        let sources: Vec<(FluidParticleEmitter, f32)> = sources
            .into_iter()
            .zip(weight)
            .map(|(e, w)| {
                let life = 0.5 * (e.size_life_bias[1] + e.size_life_bias[2]).max(0.2);
                let rate = capacity as f32 * 0.85 * (w / total) / life;
                (e, rate)
            })
            .collect();
        let owed = vec![0.0; sources.len()];
        Ok(Self { sys, look, settings, config, sources, owed, clock: 0.0 })
    }

    /// New particles for `dt` seconds from every source.
    fn emit(&mut self, queue: &wgpu::Queue, dt: f32, seed: &mut u32, mist: bool) {
        self.clock += dt;
        let clock = self.clock;
        let mut out = Vec::new();
        for ((e, rate), owed) in self.sources.iter().zip(self.owed.iter_mut()) {
            *owed += rate * dt;
            let n = owed.floor();
            *owed -= n;
            for _ in 0..n as u32 {
                let mut r = || {
                    *seed = seed.wrapping_add(0x9e37_79b9);
                    hash(*seed)
                };
                let o = Vec3::from_slice(&e.origin_radius[..3]);
                let along = Vec3::from_slice(&e.extent_spread[..3]);
                let a = (r() - 0.5) * 2.0;
                // mist leaves from all over the splash, or it hangs there as one white ball
                let disc = e.origin_radius[3] * r().sqrt() * if mist { 2.6 } else { 1.0 };
                let ang = r() * std::f32::consts::TAU;
                let p = o + along * a + Vec3::new(ang.cos() * disc, 0.0, ang.sin() * disc) * 0.5;
                let dir = Vec3::from_slice(&e.dir_speed[..3]).normalize_or(Vec3::Y);
                let speed = e.dir_speed[3] + (r() - 0.5) * 2.0 * e.extent_spread[3];
                let jitter = Vec3::new(r() - 0.5, r() * 0.6, r() - 0.5) * (0.35 * speed.abs().max(1.0));
                let mut v = dir * speed + jitter;
                if mist {
                    let hard = pulse(p, clock);
                    if r() > 0.08 + 0.92 * hard {
                        continue;
                    }
                    // a hard strike throws its puff higher
                    v.y *= 0.45 + 1.5 * hard;
                }
                let life = e.size_life_bias[1] + (e.size_life_bias[2] - e.size_life_bias[1]) * r();
                let base = e.size_life_bias[0];
                let (radius, color) = if mist {
                    (base * (0.6 + 1.7 * r()), [0.75, 0.78, 0.8])
                } else {
                    // flying drops and small torn-off clumps
                    (base * (0.05 + 0.16 * r() * r()), [0.95, 1.0, 1.02])
                };
                out.push(Particle::new(p.to_array(), v.to_array(), life, color, radius));
            }
        }
        if !out.is_empty() {
            self.sys.emit(queue, &out);
        }
    }
}

/// The falls' lips as Tryst takes them.
fn falling_lips(lips: &[GpuLipSegment]) -> Vec<Lip> {
    // lips below the crest are fed by the tier above, so their water is already white
    let crest = lips.iter().map(|l| l.pos_q[1]).fold(f32::MIN, f32::max);
    lips.iter()
        .map(|l| Lip {
            pos: Vec3::from_slice(&l.pos_q[..3]),
            vel: Vec3::from_slice(&l.vel_tau[..3]),
            outward: Vec3::new(l.outward_meta[0], 0.0, l.outward_meta[1]),
            width: l.outward_meta[2],
            flux: l.pos_q[3],
            fall: l.vel_tau[3],
            white: if l.pos_q[1] < crest - 4.0 { 0.7 } else { 0.0 },
            into_water: crate::falls_fx::lip_impact(l).y < POOL_LEVEL + 0.6,
        })
        .collect()
}

/// Loose drops of the clear falls at the normal spray setting.
const CLEAR_DROPS: u32 = 160_000;

/// The clear falls' loose drops alone: Neptune draws the sheets they come off.
#[must_use]
pub fn clear_drops(device: &wgpu::Device, queue: &wgpu::Queue, lips: &[GpuLipSegment]) -> FallsRenderer {
    FallsRenderer::new(device, queue, crate::render::HDR, crate::render::DEPTH, true, &falling_lips(lips), FallsLook { layers: 0, ..FallsLook::default() })
}

/// The falls whose sheets were simulated tearing apart, and the drops off them.
#[must_use]
pub fn threads(device: &wgpu::Device, queue: &wgpu::Queue, lips: &[GpuLipSegment]) -> FallsRenderer {
    FallsRenderer::new(device, queue, crate::render::HDR, crate::render::DEPTH, true, &falling_lips(lips), FallsLook { layers: 2, film: true, ..FallsLook::default() })
}

/// How many of them fly.
#[must_use]
pub fn clear_drop_count(spray: Spray) -> u32 {
    match spray {
        Spray::Light => CLEAR_DROPS * 2 / 5,
        Spray::Normal => CLEAR_DROPS,
        Spray::Heavy => CLEAR_DROPS * 2,
    }
}

/// Mist sources: the plunge-pool boil and the ledge veils. Drops: the rest.
fn is_mist(e: &FluidParticleEmitter) -> bool {
    e.flags[1] == FluidParticleKind::WaterfallMist as u32
}

impl TrystSpray {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, hf: &HeightField, emitters: &[FluidParticleEmitter], lips: &[GpuLipSegment]) -> Result<Self, String> {
        let pool = IguazuConfig {
            drag: 0.6,
            curl_amplitude: 1.2,
            curl_frequency: 0.45,
            water_y: POOL_LEVEL,
            splash_boost: 0.9,
            restitution: 0.25,
            ..Default::default()
        };
        let drops = Stream::new(
            device,
            queue,
            hf,
            Look::Spray,
            DROPS,
            DrawSettings { stretch: 0.025, opacity: DROPS_OPACITY, rainbow: 0.6, size_scale: 1.0, ..Default::default() },
            pool,
            emitters.iter().filter(|e| !is_mist(e)).copied().collect(),
        )?;
        let mist = Stream::new(
            device,
            queue,
            hf,
            Look::Spray,
            MIST,
            DrawSettings { opacity: MIST_OPACITY, size_scale: 1.0, ..Default::default() },
            // mist floats: little gravity, much drag, a slow swirl
            IguazuConfig { gravity: [0.0, -0.6, 0.0], drag: 1.4, curl_amplitude: 0.9, curl_frequency: 0.25, ..pool },
            emitters.iter().filter(|e| is_mist(e)).copied().collect(),
        )?;
        let lips = falling_lips(lips);
        let sheets = FallsRenderer::new(device, queue, crate::render::HDR, crate::render::DEPTH, true, &lips, FallsLook::default());
        Ok(Self { drops, mist, sheets, clock: None, depth: None, seed: 0x1234_5678, previous: None })
    }

    /// How the sheets fall and how thick the spray hangs.
    pub fn choose(&mut self, falls: Falls, spray: Spray) {
        self.sheets.look.strands = if falls == Falls::Strands { 1.0 } else { 0.0 };
        self.sheets.look.pour = falls == Falls::Pour;
        // water that holds together throws little spray
        let calm = if falls == Falls::Pour { 0.3 } else { 1.0 };
        let (thick, size) = match spray {
            Spray::Light => (0.4, 0.85),
            Spray::Normal => (1.0, 1.0),
            Spray::Heavy => (1.8, 1.35),
        };
        self.drops.settings.opacity = (DROPS_OPACITY * thick * calm).min(1.0);
        self.mist.settings.opacity = MIST_OPACITY * thick * calm;
        self.mist.settings.size_scale = size;
    }

    /// Readies the sheets for this frame, and lets the spray fade where it meets Fernbank's
    /// scene (its depth buffer `depth`).
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &Frame, depth: &wgpu::TextureView, sun: SunMap<'_>, behind: &wgpu::TextureView) {
        self.sheets.prepare(device, queue, frame, depth, Some(sun), Some(behind));
        if self.depth.as_ref() == Some(depth) {
            return;
        }
        for s in [&mut self.drops, &mut self.mist] {
            s.look.set_scene_depth(device, &s.sys, Some(frame.iguazu_scene_depth(depth, 1.2)));
        }
        self.depth = Some(depth.clone());
    }

    /// Moves the spray to `frame.time` (warming it first for a still capture) and records it.
    pub fn simulate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, frame: &Frame, live: bool) {
        let start = match self.clock {
            Some(t) if live && frame.time >= t && frame.time - t < 1.0 => t,
            // a cut or a still capture: warm up from scratch
            _ => frame.time - WARM_SECONDS,
        };
        let mut t = start;
        let steps = (((frame.time - start) / STEP).round() as u32).max(u32::from(live));
        let dt = if steps > 0 { (frame.time - start) / steps as f32 } else { 0.0 };
        for k in 0..steps {
            t += dt;
            // A queue write lands before everything recorded in the submit it goes with, so
            // each warm-up step gets a submit of its own (the last goes with the frame).
            let mut own = (k + 1 < steps).then(|| device.create_command_encoder(&Default::default()));
            for (s, mist) in [(&mut self.drops, false), (&mut self.mist, true)] {
                s.emit(queue, dt, &mut self.seed, mist);
            }
            for s in [&mut self.drops, &mut self.mist] {
                s.sys.step(queue, own.as_mut().unwrap_or(enc), &s.config, dt, t);
            }
            if let Some(e) = own {
                queue.submit(Some(e.finish()));
            }
        }
        self.clock = Some(frame.time);
        for s in [&self.drops, &self.mist] {
            s.look.prepare(queue, &frame.iguazu_camera(), &frame.iguazu_draw(s.settings));
        }
    }

    /// Live (drops, mist) particles on the GPU (waits for the GPU; for tools and logs).
    pub fn live_counts(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> (u32, u32) {
        (self.drops.sys.read_live_count(device, queue), self.mist.sys.read_live_count(device, queue))
    }

    /// Draws the spray into Fernbank's HDR target, tested against its depth.
    pub fn draw(&self, enc: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView, depth: &wgpu::TextureView) {
        let mut rp = falls_pass(enc, hdr, depth);
        self.sheets.draw(&mut rp);
        self.mist.look.draw_live(&self.mist.sys, &mut rp);
        self.drops.look.draw_live(&self.drops.sys, &mut rp);
    }

    /// [`frame`], remembering the last view for motion.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(&mut self, viewm: Mat4, proj: Mat4, eye: Vec3, fov_deg: f32, iw: u32, ih: u32, near: f32, env: &crate::render::Env, time: f32) -> Frame {
        let mut f = frame(viewm, proj, eye, fov_deg, iw, ih, near, env, time);
        if let Some(p) = &self.previous {
            f.view = f.view.after(p);
        }
        self.previous = Some(f.view);
        f
    }
}

/// A pass over Fernbank's picture that tests its depth and leaves it alone.
pub fn falls_pass<'a>(enc: &'a mut wgpu::CommandEncoder, hdr: &wgpu::TextureView, depth: &wgpu::TextureView) -> wgpu::RenderPass<'a> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("tryst falls"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: hdr,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            // read only: the soft looks read this depth while they are tested against it
            depth_ops: None,
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

/// The Tryst frame for Fernbank's view and light.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn frame(viewm: Mat4, proj: Mat4, eye: Vec3, fov_deg: f32, iw: u32, ih: u32, near: f32, env: &crate::render::Env, time: f32) -> Frame {
    let view = View::from_matrices(viewm, proj, eye, fov_deg.to_radians(), iw, ih, near, None, true);
    let sun = env.sun_dir.normalize_or(crate::render::sun_dir());
    let air = crate::play::weather::wind_at(env.wind, eye, time, 0.0);
    Frame {
        view,
        time,
        dt: STEP,
        // Fernbank's light as its scene shader sees it (common.wgsl: Lambert sun / PI, sky
        // dome and ground bounce times the weather's ambient)
        sun: Sun { dir: sun, color: env.sun_color * env.sun_intensity / std::f32::consts::PI },
        sky: Sky {
            color: Vec3::new(0.34, 0.45, 0.62) * 1.05 * env.sky_tint * env.ambient,
            ground: Vec3::new(0.22, 0.20, 0.15) * 0.55 * env.ambient,
        },
        wind: Wind { velocity: air.to_array(), gusts: 0.5, time, drift: (env.wind * time).to_array() },
        weather: Weather { rain_mm_h: env.rain * 20.0, wetness: env.wet, snow_cover: 0.0 },
    }
}
