// SPDX-License-Identifier: MPL-2.0
//! Locomotion edges from mounted AnimationSequence root channels. Mirrors
//! UAnimSequence::ExtractRootMotionFromRange (AnimSequence.cpp) in role:
//! velocity locates the usable phase, but the controller alone moves the actor.
//! No predicted root travel, frame-time allocation or simulation state changes.
use super::*;

// Pairs ordered as in ue_hyper_action_layers.py::gait_pairs.
const AXES: [Vec3; 4] = [Vec3::X, Vec3::NEG_X, Vec3::NEG_Z, Vec3::Z];
struct Edge {
    clip: MountedMotion,
    from: f64,
    to: f64,
}

impl Edge {
    fn new(mut clip: MountedMotion, axis: Vec3, stop: bool) -> Result<Self, String> {
        // Some source stops contain over half a second of steady running
        // before braking. Ignore this lead-in and the long held final pose.
        let dt = clip.duration / 32.;
        let mut previous = clip
            .sample_local(0., false)
            .map_err(|e| e.to_string())?
            .joints[0]
            .translation;
        let start = previous;
        let mut speed = [0f32; 32];
        for (i, s) in speed.iter_mut().enumerate() {
            let t = (i + 1) as f64 * dt;
            let p = clip
                .sample_local(t, false)
                .map_err(|e| e.to_string())?
                .joints[0]
                .translation;
            *s = (p - previous).dot(axis) / dt as f32;
            previous = p;
        }
        let peak = speed.iter().copied().fold(0., f32::max);
        if (previous - start).dot(axis) < 0.25 || !(0.5..20.).contains(&peak) {
            return Err("incorrect gait direction or speed".into());
        }
        let window = |fraction: f32| {
            let mut steps = speed
                .iter()
                .enumerate()
                .filter(|(_, v)| **v >= peak * fraction);
            if stop {
                (steps.next_back().unwrap().0 + 1) as f64 * dt
            } else {
                steps.next().unwrap().0 as f64 * dt
            }
        };
        let (a, b) = if stop {
            (window(0.80), window(0.08))
        } else {
            (window(0.08), window(0.80))
        };
        let from = (a - 0.08).max(0.);
        let to = (b + 0.16).min(clip.duration);
        if to <= from {
            return Err("empty gait window".into());
        }
        Ok(Self { clip, from, to })
    }
}

#[derive(Clone, Copy)]
struct Step {
    index: usize,
    elapsed: f64,
    span: f64,
}
#[derive(Default)]
struct Clock {
    previous: Option<(bool, f32, usize)>,
    active: Option<Step>,
}

impl Clock {
    fn advance(&mut self, role: &str, speed: f32, dir: usize, dt: f64, snap: bool) -> Option<Step> {
        let low = match role {
            "ground" | "walk_back" | "walk_left" | "walk_right" | "jog_back" | "jog_left"
            | "jog_right" => false,
            "crouch" | "crawl" | "crawl_back" | "crawl_left" | "crawl_right" => true,
            _ => {
                *self = Self::default();
                return None;
            }
        };
        let prev = self.previous.replace((low, speed, dir));
        let Some((_, last, old_dir)) = prev.filter(|(c, _, _)| !snap && *c == low) else {
            self.active = None;
            return None;
        };
        if dt <= 0. {
            return self.active;
        }
        let moving = speed > 0.12;
        let was_moving = last > 0.12;
        let braking = was_moving && (last - speed) > 1.5 * dt as f32;
        let takeoff = moving && !was_moving;
        let slowing = self.active.is_some_and(|a| a.index % 2 == 1);
        if takeoff || (braking && !slowing) {
            let gait = if low {
                2
            } else {
                usize::from(last.max(speed) > 3.4)
            };
            let axis = if braking { old_dir } else { dir };
            // Host response windows match a 15 m/s² default ramp and a
            // short settling step. The source phase varies by direction.
            self.active = Some(Step {
                index: gait * 8 + axis * 2 + usize::from(braking),
                elapsed: 0.,
                span: if braking {
                    0.18 + f64::from(last.min(7.)) / 22.
                } else {
                    [0.305, 0.4, 0.24][gait]
                },
            });
        }
        if let Some(a) = &mut self.active {
            a.elapsed += dt;
            let changed = moving && dir != a.index / 2 % 4;
            let resumed = a.index % 2 == 1 && speed - last > 1.5 * dt as f32;
            if changed || resumed || a.elapsed >= a.span {
                self.active = None;
            }
        }
        self.active
    }
}

pub(super) struct Gaits {
    edges: Vec<Edge>,
    clock: Clock,
}
impl Gaits {
    pub(super) fn load(
        mount: &Path,
        source: &Path,
        model: &MountedMotion,
        index: &serde_json::Value,
        secondary: bool,
    ) -> Result<Option<Self>, String> {
        let Some(profiles) = index.get("gaits") else {
            return Ok(None);
        };
        let rows = profiles[if secondary { "MF" } else { "MM" }]
            .as_array()
            .filter(|a| a.len() == 24)
            .ok_or("gait pairs")?;
        let mut edges = Vec::with_capacity(24);
        for (i, row) in rows.iter().enumerate() {
            let clip = mounted_pose(mount, source, row, false)?;
            if clip.parents != model.parents
                || clip.joint_names != model.joint_names
                || !(0.1..=8.).contains(&clip.duration)
            {
                return Err("incompatible locomotion hierarchy".into());
            }
            edges.push(Edge::new(clip, AXES[i / 2 % 4], i % 2 != 0)?);
        }
        Ok(Some(Self {
            edges,
            clock: Clock::default(),
        }))
    }

    pub(super) fn apply(
        &mut self,
        pose: &mut [JointTrs],
        role: &str,
        speed: f32,
        local: Vec3,
        dt: f64,
        snap: bool,
    ) -> Result<(), String> {
        let dir = if local.z.abs() > local.x.abs() {
            if local.z < 0. { 2 } else { 3 }
        } else {
            usize::from(local.x < 0.)
        };
        let Some(step) = self.clock.advance(role, speed, dir, dt, snap) else {
            return Ok(());
        };
        // A 120 Hz acceleration ramp crosses the first movement threshold
        // long before its final gait is known. Fade in the matching jog
        // onset at the same phase as speed builds, without retriggering it.
        let jog = if step.index < 8 && step.index.is_multiple_of(2) {
            ((speed - 1.5) / 1.9).clamp(0., 1.)
        } else {
            0.
        };
        let (head, tail) = self.edges.split_at_mut(step.index + 1);
        let edge = &mut head[step.index];
        let phase = step.elapsed / step.span;
        let time = edge.from + (edge.to - edge.from) * phase;
        let q = (phase * 4.).min((1. - phase) * 2.4).clamp(0., 1.) as f32;
        let weight = 0.84 * q * q * (3. - 2. * q);
        let motion = edge
            .clip
            .sample_local(time, true)
            .map_err(|e| e.to_string())?;
        let fast = if jog > 0. {
            let run = &mut tail[7];
            let t = run.from + (run.to - run.from) * phase;
            Some(run.clip.sample_local(t, true).map_err(|e| e.to_string())?)
        } else {
            None
        };
        // Keep the root untouched. Existing contact solve runs after all layers.
        for (i, (dst, &src)) in pose.iter_mut().zip(&motion.joints).enumerate().skip(1) {
            let src = fast.map_or(src, |m| blend(src, m.joints[i], jog));
            *dst = blend(*dst, src, weight);
        }
        Ok(())
    }
}

#[test]
fn gait_edges_are_single_shot_and_cancel_on_traversal() {
    for (role, speed, kind) in [("ground", 2., 0), ("ground", 5., 1), ("crawl", 1.65, 2)] {
        for dir in 0..4 {
            let mut clock = Clock::default();
            let mut tick = |name: &str, v: f32, reset| {
                clock
                    .advance(name, v, dir, 1. / 120., reset)
                    .map(|s| s.index)
            };
            let n = kind * 8 + dir * 2;
            assert_eq!(tick(role, 0., true), None);
            assert_eq!(tick(role, speed, false), Some(n));
            for _ in 0..60 {
                tick(role, speed, false);
            }
            assert_eq!(tick(role, speed, false), None);
            assert_eq!(tick(role, speed * 0.8, false), Some(n + 1));
            assert_eq!(tick(role, 0., false), Some(n + 1));
            for _ in 0..70 {
                tick(role, 0., false);
            }
            assert_eq!(tick(role, 0., false), None);
            assert_eq!(tick(role, speed, false), Some(n));
            assert_eq!(tick("swim", speed, false), None);
            assert_eq!(tick(role, speed, false), None);
            assert_eq!(tick(role, 0., true), None);
        }
    }
}

#[test]
#[ignore = "requires mounted Hyper source and activated bank"]
fn mounted_gait_pairs_agree_and_keep_root_locked() -> Result<(), String> {
    let mount = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite/motion")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let source =
        std::path::PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ROOT").ok_or("set source")?);
    let native = mount.join("native");
    let index: serde_json::Value =
        serde_json::from_slice(&read(&mount, "action-layers.json")?).map_err(|e| e.to_string())?;
    for secondary in [false, true] {
        let model = mounted_pose(&mount, &native, &index["clips"]["work"], false)?;
        assert!(Gaits::load(&mount, &native, &model, &serde_json::json!({}), secondary)?.is_none());
        let mut src =
            Gaits::load(&mount, &source, &model, &index, secondary)?.ok_or("gait mount")?;
        let mut bank = Gaits::load(&mount, &native, &model, &index, secondary)?.unwrap();
        for (a, b) in src.edges.iter_mut().zip(&mut bank.edges) {
            assert_eq!((a.from, a.to), (b.from, b.to));
            let time = (a.from + a.to) / 2.;
            assert_eq!(
                a.clip.sample_local(time, true).unwrap().joints,
                b.clip.sample_local(time, true).unwrap().joints
            );
        }
        for axis in AXES {
            for (role, peak) in [("ground", 5.), ("crawl", 2.)] {
                let base = &model.rest.joints;
                let mut changed = 0;
                for tick in 0..170 {
                    let speed = (((90 - tick).min(tick)).max(0) as f32 * 0.125).min(peak);
                    let mut a = base.clone();
                    let mut b = base.clone();
                    src.apply(&mut a, role, speed, axis, 1. / 120., tick == 0)?;
                    bank.apply(&mut b, role, speed, axis, 1. / 120., tick == 0)?;
                    assert_eq!(a, b);
                    assert_eq!(a[0], base[0]);
                    if a != *base {
                        changed += 1;
                    }
                    if tick >= 160 {
                        assert_eq!(a, *base);
                    }
                }
                assert!(changed > 30);
            }
        }
    }
    Ok(())
}
