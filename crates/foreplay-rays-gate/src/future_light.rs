// SPDX-License-Identifier: GPL-3.0-only
//! Light from the future, measured: Rays House with and without rays spent early on a moment
//! that is known in advance, at the same number of rays per frame.
//!
//! Each scene is a random closed room with coloured boxes and several lights. After a calm
//! stretch one thing happens at once: the camera cuts, the lights switch, or both while a box
//! is moving. The frames after it are scored against an average of many frames of the same
//! renderer without its denoiser.

use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use foreplay_render::rays_house::future_light::FutureLight;
use foreplay_render::rays_house::{
    INSTANCE_FLAG_MOVING_CASTER, RayBackendKind, SURFACE_FLAG_SAMPLE_SKIPPED,
};
use foreplay_render::unified_pipeline::{
    UnifiedDrawExtras, UnifiedPipelineConfig, UnifiedRayConfig, UnifiedReadbackMode,
    UnifiedRenderFrameInput, UnifiedSceneRenderer,
};
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, PerspectiveCamera3D, PmremCubemap,
    WgpuRenderDevice,
};

/// Frames after the moment that are scored (0 is the first frame that shows it).
pub const SCORED_FRAMES: [usize; 6] = [0, 1, 2, 4, 8, 16];

/// What happens at the moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moment {
    /// The camera cuts to another place in the room.
    Cut,
    /// Some lights go off and others on, seen by the same camera.
    LightSwitch,
    /// Both at once, while a box is moving.
    CutAndSwitch,
    /// Nothing: the camera walks through the room at a steady 1.8 m/s, turning, past the moving
    /// box. Checks the history rules by themselves.
    Walk,
}

/// How the renderer deals with the moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// Rays House as on master.
    Today,
    /// Master, and the caller drops all history at the moment.
    TodayReset,
    /// Each pixel keeps as much history as its surface and its light still support.
    PerPixel,
    /// `PerPixel` plus rays spent early.
    Future {
        /// Frames before the moment in which the coming view is traced.
        lead: usize,
        /// Share of each of those frames' rays.
        share: f32,
        /// How wrong the prediction is.
        miss: Miss,
    },
}

/// Error of the prediction used by [`Method::Future`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// The prediction is right.
    None,
    /// The coming camera is 25 cm and 4 degrees off, the box 20 cm.
    Pose,
    /// The coming lights are 40% too dim and one of them is missing, so the light is refused.
    Lights,
}

/// Settings of one comparison.
#[derive(Clone, Copy, Debug)]
pub struct FutureLightTest {
    pub width: u32,
    pub height: u32,
    /// Calm frames before any early rays.
    pub warmup: usize,
    /// Raw frames averaged for a reference picture.
    pub reference_frames: usize,
    /// Trace at half resolution and upscale, as games do.
    pub upscale: bool,
    /// Jitter the camera and blend frames against jagged edges.
    pub antialias: bool,
    /// The learned light cache and guided bounce directions.
    pub light_cache: bool,
}

/// One run's result.
#[derive(Clone, Debug, Default)]
pub struct Score {
    /// Mean squared relative error of the last calm frames before the moment.
    pub calm: f64,
    /// The same after the moment, one per entry of [`SCORED_FRAMES`]; only the first when the
    /// scene keeps moving (the rest are NaN).
    pub after: Vec<f64>,
    /// Pixels traced per frame while early rays are spent, live and early, as a share of all.
    pub traced: [f64; 2],
    /// The early light was used (it is refused when the lights were guessed wrong).
    pub adopted: bool,
    /// Error of every frame, the calm ones against the calm reference.
    pub trace: Vec<f64>,
    /// The first frame of the moment, linear.
    pub first: Vec<[f32; 3]>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        // SplitMix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

/// A random room.
#[derive(Clone, Debug)]
pub struct Room {
    items: Vec<HardwareDrawItem3D>,
    mover: usize,
    mover_at: Vec3,
    mover_speed: Vec3,
    lights: [Vec<ClusteredLight3D>; 2],
    cameras: [PerspectiveCamera3D; 2],
}

impl Room {
    #[must_use]
    pub fn random(seed: u64) -> Self {
        let mut r = Rng(seed.wrapping_mul(0x1234_5678_9ABC_DEF1));
        let half = Vec3::new(r.range(3.5, 5.0), r.range(1.4, 1.8), r.range(3.5, 5.0));
        let hue = |r: &mut Rng, lo: f32| {
            let mut c = [r.range(lo, 0.9), r.range(lo, 0.9), r.range(lo, 0.9), 1.0];
            c[(r.next() * 2.99) as usize] = 0.9;
            c
        };
        let slab = |center: Vec3, size: Vec3, c: [f32; 4]| {
            HardwareDrawItem3D::new_cube(
                1.0,
                Mat4::from_translation(center) * Mat4::from_scale(size),
                c,
                0.9,
                0.0,
            )
        };
        let t = 0.3;
        let (hx, hy, hz) = (half.x, half.y, half.z);
        let mut items = Vec::new();
        for (axis, sign) in [
            (0, -1.0),
            (0, 1.0),
            (1, -1.0),
            (1, 1.0),
            (2, -1.0),
            (2, 1.0),
        ] {
            let mut center = Vec3::new(0.0, hy, 0.0);
            let mut size = Vec3::new(2.0 * hx + 2.0 * t, 2.0 * hy + 2.0 * t, 2.0 * hz + 2.0 * t);
            center[axis] += sign * (half[axis] + 0.5 * t);
            size[axis] = t;
            items.push(slab(center, size, hue(&mut r, 0.35)));
        }
        let boxes = 8 + (r.next() * 6.0) as usize;
        for _ in 0..boxes {
            let s = Vec3::new(r.range(0.3, 1.0), r.range(0.3, 1.9), r.range(0.3, 1.0));
            let p = Vec3::new(
                r.range(-hx + 0.8, hx - 0.8),
                0.5 * s.y,
                r.range(-hz + 0.8, hz - 0.8),
            );
            let m = Mat4::from_scale_rotation_translation(
                s,
                Quat::from_rotation_y(r.range(0.0, 3.1)),
                p,
            );
            let c = hue(&mut r, 0.1);
            let (rough, metal) = if r.next() < 0.3 {
                (r.range(0.25, 0.5), 1.0)
            } else {
                (r.range(0.5, 0.95), 0.0)
            };
            items.push(HardwareDrawItem3D::new_cube(1.0, m, c, rough, metal));
        }
        let mover = items.len();
        let mover_at = Vec3::new(r.range(-1.0, 1.0), 0.45, r.range(-1.0, 1.0));
        let a = r.range(0.0, std::f32::consts::TAU);
        let mover_speed = Vec3::new(a.cos(), 0.0, a.sin()) * 1.2 / 60.0;
        items.push(HardwareDrawItem3D::new_cube(
            0.7,
            Mat4::from_translation(mover_at),
            hue(&mut r, 0.1),
            0.6,
            0.0,
        ));

        let light = |r: &mut Rng, energy: f32| {
            ClusteredLight3D::point(
                [
                    r.range(-hx + 0.5, hx - 0.5),
                    r.range(1.2, 2.0 * hy - 0.3),
                    r.range(-hz + 0.5, hz - 0.5),
                ],
                [1.0, r.range(0.55, 1.0), r.range(0.3, 1.0)],
                energy * r.range(0.6, 1.4),
                14.0,
                true,
            )
        };
        // Two stay on through the switch; the rest is swapped.
        let keep = [light(&mut r, 3.0), light(&mut r, 3.0)];
        let mut lights = [keep.to_vec(), keep.to_vec()];
        for set in &mut lights {
            for _ in 0..3 {
                set.push(light(&mut r, 9.0));
            }
        }

        let aspect = 16.0 / 9.0;
        let mut camera = |corner: f32| {
            let eye = Vec3::new(
                corner * (hx - 0.5) * r.range(0.8, 1.0),
                r.range(1.3, 1.9),
                (hz - 0.5) * r.range(0.8, 1.0) * if r.next() < 0.5 { -1.0 } else { 1.0 },
            );
            let mut c = PerspectiveCamera3D::new(eye, 65.0, aspect);
            c.look_at(
                Vec3::new(r.range(-1.0, 1.0), r.range(0.5, 1.2), r.range(-1.0, 1.0)),
                Vec3::Y,
            );
            c
        };
        let cameras = [camera(-1.0), camera(1.0)];
        Self {
            items,
            mover,
            mover_at,
            mover_speed,
            lights,
            cameras,
        }
    }

    /// The room at frame `t` (the moment is frame 0).
    fn input(&self, test: &FutureLightTest, moment: Moment, t: i32) -> UnifiedRenderFrameInput {
        let after = t >= 0;
        let cam = usize::from(after && matches!(moment, Moment::Cut | Moment::CutAndSwitch));
        let lit =
            usize::from(after && matches!(moment, Moment::LightSwitch | Moment::CutAndSwitch));
        let mut input = UnifiedRenderFrameInput::new(test.width, test.height, self.cameras[cam]);
        input.draw_items = self.items.clone();
        input.lights = self.lights[lit].clone();
        input.draw_item_extras = vec![UnifiedDrawExtras::default(); input.draw_items.len()];
        if moment == Moment::Walk {
            let c = &mut input.camera;
            let ahead = c.rotation * Vec3::NEG_Z;
            c.position += Vec3::new(ahead.x, 0.0, ahead.z).normalize() * 0.03 * t as f32;
            c.rotation = Quat::from_rotation_y(0.005 * t as f32) * c.rotation;
        }
        if matches!(moment, Moment::CutAndSwitch | Moment::Walk) {
            let pose = |t: i32| Mat4::from_translation(self.mover_at + self.mover_speed * t as f32);
            input.draw_items[self.mover].model_matrix = pose(t);
            let extra = &mut input.draw_item_extras[self.mover];
            extra.prev_model_matrix = Some(pose(t - 1));
            extra.instance_flags = INSTANCE_FLAG_MOVING_CASTER;
        }
        input.config = config(test);
        input
    }
}

fn config(test: &FutureLightTest) -> UnifiedPipelineConfig {
    let mut c = UnifiedPipelineConfig::default();
    c.scene.gi = GiEnvironment::minimal_ambient([0.0; 3], 0.0);
    c.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
    c.scene.clear_color = [0.0, 0.0, 0.0, 1.0];
    c.enable_ssgi = false;
    c.enable_ssr = false;
    c.enable_sss = false;
    c.enable_volumetric_fog = false;
    c.enable_decals = false;
    c.enable_taa = test.antialias;
    c.readback_mode = UnifiedReadbackMode::BlockingCapture;
    c.rays = UnifiedRayConfig {
        enable_rt_shadows: true,
        enable_restir_di: true,
        enable_rt_gi_bounce: true,
        enable_foreplay_denoiser: true,
        enable_foreplay_sr: test.upscale,
        backend: RayBackendKind::WgpuRayQuery,
        trace_resolution_scale: if test.upscale { 0.5 } else { 1.0 },
        enable_haar_nrc: test.light_cache,
        enable_restir_pg: test.light_cache,
        enable_dgf_clusters: true,
    };
    c
}

fn draw(
    renderer: &mut UnifiedSceneRenderer,
    rd: &WgpuRenderDevice,
    input: &UnifiedRenderFrameInput,
) -> Vec<[f32; 3]> {
    renderer
        .render_frame(Some(rd), input)
        .expect("Rays House frame")
        .hdr_rgba32f
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2]])
        .collect()
}

/// Mean squared error relative to the reference, each finite pixel capped at 4.
///
/// Non-finite channels (`NaN`/`±Inf`) are never masked by the cap: any `NaN` returns
/// `f64::NAN`, any `±Inf` (without `NaN`) returns `f64::INFINITY`, and empty or
/// mismatched slices return `f64::NAN`.
#[must_use]
pub fn relative_error(picture: &[[f32; 3]], reference: &[[f32; 3]]) -> f64 {
    if picture.is_empty() || picture.len() != reference.len() {
        return f64::NAN;
    }
    let mut sum = 0.0f64;
    let mut has_inf = false;
    for (p, r) in picture.iter().zip(reference) {
        for &v in p.iter().chain(r.iter()) {
            if v.is_nan() {
                return f64::NAN;
            }
            if !v.is_finite() {
                has_inf = true;
            }
        }
        if has_inf {
            continue;
        }
        let d: f64 = (0..3)
            .map(|i| (f64::from(p[i]) - f64::from(r[i])).powi(2))
            .sum();
        let n: f64 = (0..3).map(|i| f64::from(r[i]).powi(2)).sum();
        let rel = d / (n + 0.01);
        if rel.is_nan() {
            return f64::NAN;
        }
        if !rel.is_finite() {
            has_inf = true;
            continue;
        }
        sum += rel.min(4.0);
    }
    if has_inf {
        return f64::INFINITY;
    }
    sum / picture.len() as f64
}

/// References of one room and moment: the calm view, and each scored frame.
#[derive(Clone, Debug)]
pub struct References {
    calm: Vec<[f32; 3]>,
    after: Vec<Vec<[f32; 3]>>,
}

impl References {
    /// The first frame of the moment.
    #[must_use]
    pub fn first(&self) -> &[[f32; 3]] {
        &self.after[0]
    }
}

/// A test bench that keeps compiled shaders between runs.
pub struct Bench<'a> {
    rd: &'a WgpuRenderDevice,
    test: FutureLightTest,
    shaders: UnifiedSceneRenderer,
}

impl<'a> Bench<'a> {
    #[must_use]
    pub fn new(rd: &'a WgpuRenderDevice, test: FutureLightTest) -> Self {
        Self {
            rd,
            test,
            shaders: UnifiedSceneRenderer::new(Some(rd)),
        }
    }

    fn renderer(&mut self) -> UnifiedSceneRenderer {
        let mut r = UnifiedSceneRenderer::new(Some(self.rd));
        r.ray_pipeline_mut()
            .share_shaders_from(self.shaders.ray_pipeline_mut());
        r
    }

    fn keep_shaders(&mut self, r: &mut UnifiedSceneRenderer) {
        self.shaders
            .ray_pipeline_mut()
            .share_shaders_from(r.ray_pipeline_mut());
    }

    fn reference(&mut self, mut input: UnifiedRenderFrameInput) -> Vec<[f32; 3]> {
        input.config.rays.enable_foreplay_denoiser = false;
        input.config.rays.enable_foreplay_sr = false;
        for e in &mut input.draw_item_extras {
            e.prev_model_matrix = None;
            e.instance_flags = 0;
        }
        let mut r = self.renderer();
        let n = self.test.reference_frames;
        let mut sum = vec![[0.0f64; 3]; (input.width * input.height) as usize];
        // The first frames warm the light cache.
        for i in 0..n + 16 {
            let px = draw(&mut r, self.rd, &input);
            if i >= 16 {
                for (s, p) in sum.iter_mut().zip(px) {
                    for c in 0..3 {
                        s[c] += f64::from(p[c]);
                    }
                }
            }
        }
        self.keep_shaders(&mut r);
        sum.iter()
            .map(|s| s.map(|v| (v / n as f64) as f32))
            .collect()
    }

    pub fn references(&mut self, room: &Room, moment: Moment) -> References {
        let test = self.test;
        let calm = self.reference(room.input(&test, moment, -1));
        // Only the moving box makes the scored frames differ from each other.
        let first = self.reference(room.input(&test, moment, 0));
        // With a moving box every frame needs its own reference, so only the first is scored.
        let same = if matches!(moment, Moment::CutAndSwitch | Moment::Walk) {
            1
        } else {
            SCORED_FRAMES.len()
        };
        let after = vec![first; same];
        References { calm, after }
    }

    pub fn run(&mut self, room: &Room, moment: Moment, method: Method, refs: &References) -> Score {
        let test = self.test;
        let rd = self.rd;
        let mut live = self.renderer();
        live.ray_pipeline_mut()
            .set_per_pixel_history(!matches!(method, Method::Today | Method::TodayReset));
        let mut future = None;
        let mut score = Score::default();
        // Every method gets the same number of calm frames.
        let calm_frames = test.warmup as i32;
        let last_scored = *SCORED_FRAMES.last().expect("frames") as i32;
        const CALM_SCORED: i32 = 4;

        for t in -calm_frames..=last_scored {
            let mut input = room.input(&test, moment, t);
            if let Method::Future { lead, share, miss } = method {
                if t < 0 && t >= -(lead as i32) {
                    let f = future.get_or_insert_with(|| FutureLight::new(Some(rd), share));
                    let guess = guess(room.input(&test, moment, 0), miss);
                    f.trace(&mut live, Some(rd), &guess).expect("early rays");
                    if t == -1 {
                        score.traced[1] = traced_share(f.scout_mut(), rd);
                    }
                }
                if t == 0 {
                    let f = future.as_mut().expect("traced before");
                    score.adopted = f.adopt(&mut live, &mut input);
                    assert!(score.adopted || miss == Miss::Lights);
                }
            }
            if t == 0 && method == Method::TodayReset {
                live.reset_temporal_history();
            }
            let px = draw(&mut live, rd, &input);
            let now = if t < 0 { &refs.calm } else { &refs.after[0] };
            score.trace.push(relative_error(&px, now));
            if t < 0 && t >= -CALM_SCORED && matches!(moment, Moment::Cut | Moment::LightSwitch) {
                score.calm += relative_error(&px, &refs.calm) / f64::from(CALM_SCORED);
            } else if t == -1 {
                score.calm = relative_error(&px, &refs.calm);
            }
            if t == -1 {
                score.traced[0] = traced_share(&mut live, rd);
            }
            if let Some(i) = SCORED_FRAMES.iter().position(|&f| f as i32 == t) {
                score.after.push(
                    refs.after
                        .get(i)
                        .map_or(f64::NAN, |r| relative_error(&px, r)),
                );
                if i == 0 {
                    score.first = px;
                }
            }
        }
        self.keep_shaders(&mut live);
        score
    }
}

/// Milliseconds per frame, waiting for the GPU after each one (median of `frames`).
#[derive(Clone, Copy, Debug)]
pub struct FrameTimes {
    pub today: f64,
    pub per_pixel: f64,
    /// Live view plus early view, sharing one frame's rays.
    pub with_future: f64,
}

/// Time a frame of `room` with each method.
///
/// Returns `f64::NAN` fields without panicking when `frames == 0`.
pub fn frame_times(
    rd: &WgpuRenderDevice,
    room: &Room,
    test: FutureLightTest,
    frames: usize,
) -> FrameTimes {
    if frames == 0 {
        return FrameTimes {
            today: f64::NAN,
            per_pixel: f64::NAN,
            with_future: f64::NAN,
        };
    }
    let time = |method: Method| {
        let mut live = UnifiedSceneRenderer::new(Some(rd));
        live.ray_pipeline_mut()
            .set_per_pixel_history(method != Method::Today);
        let mut future = FutureLight::new(Some(rd), 0.35);
        let mut ms = Vec::with_capacity(frames);
        for i in 0..frames + 20 {
            let mut input = room.input(&test, Moment::Cut, -1);
            input.config.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;
            let start = std::time::Instant::now();
            if let Method::Future { .. } = method {
                let coming = room.input(&test, Moment::Cut, 0);
                future
                    .trace(&mut live, Some(rd), &coming)
                    .expect("early rays");
            }
            live.render_frame(Some(rd), &input).expect("frame");
            if let Some(d) = rd.device() {
                let _ = d.poll(wgpu::PollType::wait_indefinitely());
            }
            if i >= 20 {
                ms.push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        ms.sort_by(f64::total_cmp);
        ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN)
    };
    FrameTimes {
        today: time(Method::Today),
        per_pixel: time(Method::PerPixel),
        with_future: time(Method::Future {
            lead: 0,
            share: 0.35,
            miss: Miss::None,
        }),
    }
}

fn traced_share(r: &mut UnifiedSceneRenderer, rd: &WgpuRenderDevice) -> f64 {
    let (Some(d), Some(q)) = (rd.device(), rd.queue()) else {
        return 0.0;
    };
    let s = r
        .ray_pipeline_mut()
        .readback_trace_surfaces(d, q)
        .expect("surface readback");
    let on = s
        .iter()
        .filter(|s| (s.motion_flags_id[2].to_bits() & SURFACE_FLAG_SAMPLE_SKIPPED) == 0)
        .count();
    on as f64 / s.len().max(1) as f64
}

fn guess(mut input: UnifiedRenderFrameInput, miss: Miss) -> UnifiedRenderFrameInput {
    match miss {
        Miss::None => {}
        Miss::Pose => {
            input.camera.position += Vec3::new(0.15, 0.05, -0.19);
            input.camera.rotation =
                Quat::from_euler(EulerRot::YXZ, 0.06, 0.03, 0.0) * input.camera.rotation;
            if let Some(i) = input
                .draw_item_extras
                .iter()
                .position(|e| e.instance_flags != 0)
            {
                input.draw_items[i].model_matrix =
                    Mat4::from_translation(Vec3::new(0.14, 0.0, 0.14))
                        * input.draw_items[i].model_matrix;
            }
        }
        Miss::Lights => {
            input.lights.pop();
            for l in &mut input.lights {
                l.energy *= 0.6;
            }
        }
    }
    input
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_error_does_not_mask_nan_or_inf_pixels() {
        let ref_px = [[0.5_f32, 0.4, 0.3], [0.2, 0.6, 0.8]];
        let nan_pic = [[f32::NAN, 0.4, 0.3], [0.2, 0.6, 0.8]];
        let err_nan = relative_error(&nan_pic, &ref_px);
        assert!(err_nan.is_nan(), "NaN pixel must not be capped: {err_nan}");

        let nan_ref = [[0.5_f32, 0.4, 0.3], [0.2, f32::NAN, 0.8]];
        assert!(relative_error(&ref_px, &nan_ref).is_nan());

        let inf_pic = [[f32::INFINITY, 0.4, 0.3], [0.2, 0.6, 0.8]];
        let err_inf = relative_error(&inf_pic, &ref_px);
        assert!(
            err_inf.is_infinite(),
            "Inf pixel must not be capped: {err_inf}"
        );

        let mixed = [[f32::INFINITY, 0.0, 0.0], [f32::NAN, 0.0, 0.0]];
        assert!(relative_error(&mixed, &ref_px).is_nan());

        assert!(relative_error(&[], &[]).is_nan());
        assert!(relative_error(&ref_px, &ref_px[..1]).is_nan());

        // Finite large error is still capped at 4.0 per pixel.
        let huge = [[100.0_f32, 100.0, 100.0]];
        let small = [[0.1_f32, 0.1, 0.1]];
        assert!((relative_error(&huge, &small) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn frame_times_zero_frames_returns_nan_without_panicking() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let test = FutureLightTest {
            width: 64,
            height: 36,
            warmup: 1,
            reference_frames: 1,
            upscale: false,
            antialias: false,
            light_cache: false,
        };
        let t = frame_times(&rd, &Room::random(1), test, 0);
        assert!(t.today.is_nan());
        assert!(t.per_pixel.is_nan());
        assert!(t.with_future.is_nan());
    }

    #[test]
    fn early_rays_pay_off_at_a_cut_with_the_same_ray_count() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let test = FutureLightTest {
            width: 128,
            height: 72,
            warmup: 40,
            reference_frames: 48,
            upscale: false,
            antialias: false,
            light_cache: true,
        };
        let mut bench = Bench::new(&rd, test);
        let room = Room::random(2);
        let refs = bench.references(&room, Moment::CutAndSwitch);
        let mut run = |m| bench.run(&room, Moment::CutAndSwitch, m, &refs);
        let today = run(Method::Today);
        let reset = run(Method::TodayReset);
        let per_pixel = run(Method::PerPixel);
        let future = run(Method::Future {
            lead: 30,
            share: 0.35,
            miss: Miss::None,
        });
        println!(
            "calm: today {:.4}, per pixel {:.4}, future {:.4}; first frame: today {:.4}, reset {:.4}, per pixel {:.4}, future {:.4}",
            today.calm,
            per_pixel.calm,
            future.calm,
            today.after[0],
            reset.after[0],
            per_pixel.after[0],
            future.after[0]
        );
        let rays = future.traced[0] + future.traced[1];
        assert!(
            (rays - 1.0).abs() < 0.03,
            "traced {rays} frames' worth of rays"
        );
        assert!(per_pixel.calm < today.calm);
        assert!(per_pixel.after[0] < 0.5 * today.after[0]);
        assert!(future.after[0] * 1.5 < per_pixel.after[0].min(reset.after[0]));
    }
}
