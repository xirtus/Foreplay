//! Working muscles and soft flesh (`foreplay_people::Flesh`) on the people of
//! the island: thighs that take the landing, a belly that comes after.
//!
//! It runs on a thread of its own, about 5 ms a frame: a frame takes what the
//! last one's pose did and turns it with the body.

use super::people::Laid;
use bevy_math::{Affine3A, Mat4, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode};
use foreplay_people::{Flesh, FleshDrive, Flex, Load, MUSCLE_GROUPS, Person, Region};
use foreplay_skin::Vitals;
use std::sync::{Mutex, mpsc};
#[cfg(feature = "gpu-flesh")]
use foreplay_anatomy::pose::{Affine, affine_mul};
#[cfg(feature = "gpu-flesh")]
use foreplay_people::flesh_lod::FleshLodPlan;
#[cfg(feature = "gpu-flesh")]
use foreplay_people::{
    JiggleControls, ModalJiggle, MuscleState, ResidentFleshBatchGpu, ResidentFrame,
};
#[cfg(feature = "gpu-flesh")]
use foreplay_skin::BodyMotion;

/// Kilograms of a thing in the hand. GUESS: between a pistol and a rifle.
const IN_HAND: f32 = 2.5;
/// Blows are evened out over this many seconds: the game leaves the ground, and
/// stops at the end of a fall, from one frame to the next.
const EVEN: f32 = 0.02;

struct Job {
    laid: Laid,
    place: Affine3A,
    drive: FleshDrive,
    dt: f32,
}

/// The flesh of one person.
pub struct GameFlesh {
    /// What the body does now ([`Self::does`]).
    pub drive: FleshDrive,
    /// Something is in the left and right hand.
    pub carries: [bool; 2],
    /// How much of it shows: 0 none, 1 true to life.
    pub amount: f32,
    /// Waits for every frame's own flesh (films, stills and tests).
    pub in_step: bool,
    mass_kg: f32,
    jobs: mpsc::Sender<Job>,
    /// Locked only so that a person can be drawn from several threads.
    done: Mutex<mpsc::Receiver<Vec<Vec3>>>,
    /// What to add to the skin, in the frame of the body.
    now: Vec<Vec3>,
    busy: bool,
    /// When the thread got the pose it works on, and how much of the flesh
    /// shows by now: it comes in over a second.
    sent: f32,
    shown: f32,
    /// Game time the thread has not been given yet.
    owed: f32,
    last_t: Option<f32>,
    /// Where in a breath they are, 0..1.
    breath: f32,
}

impl GameFlesh {
    /// Muscles and fat for `person`. Returns at once; they join some seconds
    /// later, and until then the body follows its bones.
    pub fn new(person: &Person) -> Self {
        let (jobs, todo) = mpsc::channel::<Job>();
        let (tx, done) = mpsc::channel();
        let who = person.clone();
        std::thread::Builder::new()
            .name("flesh".into())
            .spawn(move || {
                let Ok(mut flesh) = Flesh::new(&who) else { return };
                // Everybody here is dressed, and a top holds what is under it.
                let top: Vec<f32> = who.regions().iter().map(|r| f32::from(u8::from(*r == Region::Top))).collect();
                flesh.jiggle.wear(&top, 1.0);
                flesh.jiggle.controls.even = EVEN;
                while let Ok(j) = todo.recv() {
                    let moved = flesh.step(&j.laid.mats, &j.laid.skin, &j.place, &j.drive, j.dt).to_vec();
                    if tx.send(moved).is_err() {
                        return;
                    }
                }
            })
            .ok();
        Self {
            drive: FleshDrive::default(),
            carries: [false; 2],
            amount: 1.0,
            in_step: false,
            mass_kg: person.mass_kg,
            jobs,
            done: Mutex::new(done),
            now: Vec::new(),
            busy: false,
            sent: 0.0,
            shown: 0.0,
            owed: 0.0,
            last_t: None,
            breath: 0.0,
        }
    }

    /// Tells the muscles what the avatar does.
    pub fn does(&mut self, a: &AnimState) {
        (self.drive.load, self.drive.flex) = works(a, self.mass_kg);
    }

    /// Hands the body to the thread if it is free, and lays the newest flesh on it.
    pub fn lay(&mut self, laid: &mut Laid, model: Mat4, vitals: Option<&Vitals>, t: f32) {
        let dt = self.last_t.map_or(0.0, |l| (t - l).clamp(0.0, 1.0));
        self.last_t = Some(t);
        self.owed += dt;
        if let Some(v) = vitals {
            // The body lives faster than the clock, its breath does not. It goes
            // on while the thread is busy.
            self.breath = (self.breath + dt * v.breaths_per_min() / 60.0).fract();
        }
        self.take(false, t);
        if !self.busy {
            let mut drive = self.drive;
            if let Some(v) = vitals {
                drive.motion = v.motion_at(self.breath);
            }
            if let Some(l) = &mut drive.load {
                for (kg, has) in l.hands.iter_mut().zip(self.carries) {
                    if has && *kg == 0.0 {
                        *kg = IN_HAND;
                    }
                }
            }
            let job = Job { laid: laid.clone(), place: Affine3A::from_mat4(model), drive, dt: std::mem::take(&mut self.owed) };
            self.busy = self.jobs.send(job).is_ok();
            self.sent = t;
        }
        if self.in_step {
            self.take(true, t);
        }
        if !self.now.is_empty() {
            self.shown = if self.in_step { 1.0 } else { (self.shown + dt).min(1.0) };
        }
        let amount = self.amount * self.shown * self.shown * (3.0 - 2.0 * self.shown);
        for (p, d) in laid.skin.iter_mut().zip(&self.now) {
            *p = (Vec3::from(*p) + *d * amount).into();
        }
    }

    fn take(&mut self, wait: bool, t: f32) {
        if !self.busy {
            return;
        }
        let Ok(done) = self.done.get_mut() else { return };
        let got = if wait { done.recv().ok() } else { done.try_recv().ok() };
        if let Some(moved) = got {
            self.busy = false;
            // The first one waited for the muscles: its pose is long gone.
            if (t - self.sent).abs() < 0.25 {
                self.now = moved;
            }
        }
    }
}

/// What carries the body in each way of moving, and what it does on purpose.
/// The efforts are GUESSES; those on the ground come from the movement itself.
fn works(a: &AnimState, mass_kg: f32) -> (Option<Load>, Flex) {
    let mut flex = Flex::default();
    let mut tense = |names: &[&str], effort: f32| {
        for (g, f) in MUSCLE_GROUPS.iter().zip(&mut flex) {
            if names.contains(g) {
                *f = [effort.clamp(0.0, 1.0); 2];
            }
        }
    };
    let load = match a.mode {
        AvatarMode::Swim | AvatarMode::Dive | AvatarMode::Paddle => {
            let hard = 0.1 + 0.2 * a.speed;
            tense(&["lats", "pecs", "delts", "triceps", "forearm_muscles"], hard);
            if a.mode != AvatarMode::Paddle {
                tense(&["glutes", "quads", "hip_flexors", "calf_muscles"], 0.7 * hard);
            }
            None
        }
        AvatarMode::Wingsuit | AvatarMode::Parachute | AvatarMode::Jetpack => {
            tense(&["delts", "rear_shoulder", "lower_back", "glutes"], 0.3);
            None
        }
        AvatarMode::Driving | AvatarMode::Wipeout => {
            tense(&["forearm_muscles", "abs", "lower_back"], 0.1);
            None
        }
        // The wall carries most of the body by the hands.
        AvatarMode::Climb => Some(Load { hands: [-0.3 * mass_kg; 2], ..Load::default() }),
        _ => {
            // Legs get ready before they touch down.
            if !a.grounded && a.velocity.y < -1.0 {
                tense(&["quads", "calf_muscles", "hamstrings", "glutes"], 0.25);
            }
            Some(Load::default())
        }
    };
    (load, flex)
}

/// Batched GPU-resident flesh solver wrapping [`ResidentFleshBatchGpu`].
///
/// Converts each laid pose's bone affines via `model * bone_mat` into world
/// space and dispatches GPU skinning + modal jiggle + optional muscle bulge
/// with zero CPU `person.skin()` and zero readback.
#[cfg(feature = "gpu-flesh")]
pub struct GameFleshBatch {
    inner: ResidentFleshBatchGpu,
    /// Reused scratch storage for flattened world-space bone affines.
    world_mats: Vec<Affine>,
}

#[cfg(feature = "gpu-flesh")]
impl std::fmt::Debug for GameFleshBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GameFleshBatch")
            .field("adapter", &self.inner.adapter_name())
            .field("n_templates", &self.inner.n_templates())
            .field("upload_bytes_per_frame", &self.inner.upload_bytes_per_frame())
            .field("vrest_bytes", &self.inner.vrest_bytes())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "gpu-flesh")]
impl GameFleshBatch {
    /// Initializes a GPU-resident flesh batch on an existing `wgpu` device.
    ///
    /// # Errors
    /// Returns an error if templates/modals/fleshes are empty, mismatched, or
    /// fail [`ResidentFleshBatchGpu::new`] validation.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        templates: &[&Person],
        template_ids: &[u32],
        modals: &[&ModalJiggle],
        fleshes: Option<&[&Flesh]>,
    ) -> Result<Self, String> {
        let inner = ResidentFleshBatchGpu::new(
            device,
            queue,
            templates,
            template_ids,
            modals,
            fleshes,
        )?;
        Ok(Self { inner, world_mats: Vec::new() })
    }

    /// Creates a headless `wgpu` device and initializes a [`GameFleshBatch`].
    ///
    /// # Errors
    /// Returns an error if no compatible GPU adapter exists or validation fails.
    pub fn new_headless(
        templates: &[&Person],
        template_ids: &[u32],
        modals: &[&ModalJiggle],
        fleshes: Option<&[&Flesh]>,
    ) -> Result<(wgpu::Device, wgpu::Queue, Self), String> {
        let (device, queue, inner) =
            ResidentFleshBatchGpu::new_headless(templates, template_ids, modals, fleshes)?;
        Ok((device, queue, Self { inner, world_mats: Vec::new() }))
    }

    fn prepare_world_mats(
        &mut self,
        frames: &[(&Laid, Mat4, BodyMotion, JiggleControls, Option<&[MuscleState]>)],
    ) {
        let total_bones: usize = frames.iter().map(|f| f.0.mats.len()).sum();
        self.world_mats.clear();
        self.world_mats.reserve(total_bones);
        for (laid, model, _, _, _) in frames {
            let rows = model.transpose();
            let row = [
                rows.x_axis.to_array(),
                rows.y_axis.to_array(),
                rows.z_axis.to_array(),
            ];
            for m in &laid.mats {
                self.world_mats.push(affine_mul(&row, m));
            }
        }
    }

    /// Transforms each laid pose's bone affines via rigid `model * bone_mat`
    /// into world space and dispatches [`ResidentFleshBatchGpu::step_mats`]
    /// with zero CPU `person.skin()` and zero readback.
    pub fn step_laid(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frames: &[(&Laid, Mat4, BodyMotion, JiggleControls, Option<&[MuscleState]>)],
        dt: f32,
    ) {
        self.prepare_world_mats(frames);
        let mut offset = 0usize;
        let mut res_frames = Vec::with_capacity(frames.len());
        for (laid, _, motion, controls, states) in frames {
            let len = laid.mats.len();
            res_frames.push(ResidentFrame {
                mats: &self.world_mats[offset..offset + len],
                states: *states,
                motion: *motion,
                controls: *controls,
            });
            offset += len;
        }
        self.inner.step_mats(device, queue, &res_frames, dt);
    }

    /// Transforms each laid pose's bone affines via rigid `model * bone_mat`
    /// into world space and dispatches [`ResidentFleshBatchGpu::step_mats_lod`]
    /// with per-person M4 crowd LOD plans (`Hero240Hz` / `Mid60HzNoHang` / `SleepSkip`).
    pub fn step_laid_lod(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frames: &[(&Laid, Mat4, BodyMotion, JiggleControls, Option<&[MuscleState]>)],
        lod_plans: &[FleshLodPlan],
        dt: f32,
    ) {
        self.prepare_world_mats(frames);
        let mut offset = 0usize;
        let mut res_frames = Vec::with_capacity(frames.len());
        for (laid, _, motion, controls, states) in frames {
            let len = laid.mats.len();
            res_frames.push(ResidentFrame {
                mats: &self.world_mats[offset..offset + len],
                states: *states,
                motion: *motion,
                controls: *controls,
            });
            offset += len;
        }
        self.inner.step_mats_lod(device, queue, &res_frames, lod_plans, dt);
    }

    /// GPU-resident skinned and deformed output positions (`vec4<f32>` per vertex).
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        self.inner.output_buffer()
    }

    /// Bytes uploaded to the GPU per frame (bone duals, controls, optional muscles).
    #[must_use]
    pub fn upload_bytes_per_frame(&self) -> u64 {
        self.inner.upload_bytes_per_frame()
    }

    /// Static template-shared `VertRest` VRAM footprint in bytes.
    #[must_use]
    pub fn vrest_bytes(&self) -> u64 {
        self.inner.vrest_bytes()
    }

    /// Reads the last GPU timestamp query duration in milliseconds, if supported.
    #[must_use]
    pub fn read_last_gpu_ms(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        self.inner.read_last_gpu_ms(device, queue)
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "gpu-flesh"))]
mod gpu_tests {
    use super::*;
    use bevy_math::Quat;
    use foreplay_people::flesh_lod::LodTier;
    use foreplay_people::{Jiggle, Motion, PersonRecipe};

    #[test]
    fn game_flesh_batch_steps_laid_poses_on_gpu() {
        let people = [
            Person::new(&PersonRecipe::woman(1, 1.65, 98.0)).unwrap(),
            Person::new(&PersonRecipe::man(2, 1.80, 72.0)).unwrap(),
        ];
        let jiggles = [
            Jiggle::new(&people[0]).unwrap(),
            Jiggle::new(&people[1]).unwrap(),
        ];
        let modals = [
            ModalJiggle::from_jiggle(&people[0], &jiggles[0]),
            ModalJiggle::from_jiggle(&people[1], &jiggles[1]),
        ];
        let tpl_refs = [&people[0], &people[1]];
        let modal_refs = [&modals[0], &modals[1]];
        let (device, queue, mut batch) =
            GameFleshBatch::new_headless(&tpl_refs, &[0, 1], &modal_refs, None)
                .expect("GameFleshBatch::new_headless");

        let nv = people[0].body.rest_positions.len();
        assert_eq!(batch.output_buffer().size(), (2 * nv * 16) as u64);
        assert!(batch.vrest_bytes() > 0);
        let upload = batch.upload_bytes_per_frame();
        assert!(
            upload < 20_000,
            "expected DualBone16 upload < 20 KB/frame for 2 people, got {upload} B"
        );

        let pose_mats = [0usize, 1].map(|k| {
            let mut pose = Motion::Run.pose(&people[k].anatomy, 0.35 + k as f32 * 0.4);
            pose.root_translation[2] += 1.5;
            people[k].bone_matrices(&pose).unwrap()
        });
        // Leave `skin` empty to prove `step_laid` never uses CPU `person.skin()`.
        let laid = [0usize, 1].map(|k| Laid {
            mats: pose_mats[k].clone(),
            skin: Vec::new(),
            skull: Vec3::ZERO,
            turn: Quat::IDENTITY,
        });
        let models = [
            Mat4::from_rotation_translation(Quat::from_rotation_y(0.6), Vec3::new(1.5, 0.0, -2.0)),
            Mat4::from_rotation_translation(Quat::from_rotation_y(-1.1), Vec3::new(-3.0, 0.5, 4.0)),
        ];
        let mut ctrl = modals[0].controls;
        ctrl.amount = 0.0;
        let frames = [
            (&laid[0], models[0], BodyMotion::default(), ctrl, None),
            (&laid[1], models[1], BodyMotion::default(), ctrl, None),
        ];

        batch.step_laid(&device, &queue, &frames, 1.0 / 60.0);
        if let Some(ms) = batch.read_last_gpu_ms(&device, &queue) {
            assert!(ms.is_finite() && ms >= 0.0, "invalid gpu ms: {ms}");
        }

        let mut gpu_pos = vec![[0.0f32; 3]; 2 * nv];
        batch
            .inner
            .read_positions(&device, &queue, &mut gpu_pos)
            .expect("read_positions");

        for k in 0..2 {
            let cpu_local = people[k].skin(&pose_mats[k]);
            let mut max_err_mm = 0.0f32;
            let mut max_norm = 0.0f32;
            for v in 0..nv {
                let got = Vec3::from(gpu_pos[k * nv + v]);
                assert!(got.is_finite(), "person {k} vert {v} non-finite: {got:?}");
                max_norm = max_norm.max(got.length());
                let want = models[k].transform_point3(Vec3::from(cpu_local[v]));
                let err_mm = got.distance(want) * 1000.0;
                max_err_mm = max_err_mm.max(err_mm);
            }
            assert!(max_norm > 0.5, "person {k} GPU output unexpectedly near origin: {max_norm}");
            assert!(
                max_err_mm < 2.0,
                "person {k} max pose mismatch {max_err_mm:.4} mm >= 2.0 mm"
            );
        }

        // Exercise `step_laid_lod` with Mid60HzNoHang (person 0) + SleepSkip moving sleeper (person 1).
        let mean_x = |slice: &[[f32; 3]]| -> f32 {
            (slice.iter().map(|p| f64::from(p[0])).sum::<f64>() / slice.len().max(1) as f64) as f32
        };
        let x_start = mean_x(&gpu_pos[nv..2 * nv]);
        let lod_ctrl = modals[0].controls;
        let lod_plans = [
            FleshLodPlan {
                tier: LodTier::Mid60HzNoHang,
                tick_hz: 60.0,
                run_hang: false,
                step_this_frame: true,
            },
            FleshLodPlan {
                tier: LodTier::SleepSkip,
                tick_hz: 0.0,
                run_hang: false,
                step_this_frame: false,
            },
        ];
        for step in 1..=10usize {
            let dx = 0.05 * step as f32;
            let m0 = Mat4::from_rotation_translation(
                Quat::from_rotation_y(0.6),
                Vec3::new(1.5 + dx, 0.0, -2.0),
            );
            let m1 = Mat4::from_rotation_translation(
                Quat::from_rotation_y(-1.1),
                Vec3::new(-3.0 + dx, 0.5, 4.0),
            );
            let lod_frames = [
                (&laid[0], m0, BodyMotion::default(), lod_ctrl, None),
                (&laid[1], m1, BodyMotion::default(), lod_ctrl, None),
            ];
            batch.step_laid_lod(&device, &queue, &lod_frames, &lod_plans, 1.0 / 60.0);
        }
        batch
            .inner
            .read_positions(&device, &queue, &mut gpu_pos)
            .expect("read_positions after step_laid_lod");
        assert!(
            gpu_pos.iter().all(|p| p.iter().all(|c| c.is_finite())),
            "non-finite positions after step_laid_lod"
        );
        let x_end = mean_x(&gpu_pos[nv..2 * nv]);
        assert!(
            ((x_end - x_start) - 0.50).abs() < 0.05,
            "moving sleeper did not follow shifted model in step_laid_lod: dx={:.4} m",
            x_end - x_start
        );
    }
}
