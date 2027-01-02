// SPDX-License-Identifier: MPL-2.0
//! Local FK playback with up to twelve packed weights, original LOD0 materials and
//! inverse binds. Mirrors FBoneWeight (BoneWeights.h) and the reference pose
//! convention of FReferenceSkeleton (ReferenceSkeleton.h).
use crate::hyper_geometry::HyperSurface;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_core::{
    locomotion_crafter::JointTrs,
    mounted_motion::{MotionValue, MountedMotion, MountedTransition},
};
use foreplay_player::asset_profile::AssetResolver;
use std::{ops::Range, path::Path};
use wgpu::{util::DeviceExt, *};
#[path = "hyper_actions.rs"]
pub(crate) mod actions;
#[path = "hyper_body_view.rs"]
mod body_view;
#[path = "hyper_deer.rs"]
mod deer;
#[path = "hyper_field_tools.rs"]
mod field_tools;
#[path = "hyper_gaits.rs"]
mod gaits;
#[path = "hyper_layers.rs"]
mod layers;
#[path = "hyper_residents.rs"]
mod residents;
#[path = "hyper_support.rs"]
mod support;
#[path = "hyper_trail_ride.rs"]
mod trail_ride;
#[path = "hyper_treasure.rs"]
mod treasure;
#[path = "hyper_wardrobe.rs"]
mod wardrobe;
pub(crate) use residents::{DemoDeerBehavior, DemoDeerPose, Residents};
use wardrobe::Wardrobe;

const MAX: usize = 256;
struct Bytes<'a>(&'a [u8]);
impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (v, tail) = self.0.split_at_checked(n).ok_or("truncated skinned mesh")?;
        self.0 = tail;
        Ok(v)
    }
    fn u(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u()?))
    }
}
fn read(root: &Path, name: &str) -> Result<Vec<u8>, String> {
    let p = root.join(name).canonicalize().map_err(|e| e.to_string())?;
    if !p.starts_with(root) || p.metadata().map_err(|e| e.to_string())?.len() > 128 << 20 {
        return Err("invalid actor file".into());
    }
    std::fs::read(p).map_err(|e| e.to_string())
}
fn trs(j: JointTrs) -> Mat4 {
    Mat4::from_scale_rotation_translation(j.scale, j.rotation, j.translation)
}
fn blend(a: JointTrs, b: JointTrs, t: f32) -> JointTrs {
    // Exact end points keep the same pose independent of the outgoing
    // quaternion and avoid repeated slerp renormalization on cached bodies.
    if t <= 0. {
        return a;
    }
    if t >= 1. {
        return b;
    }
    JointTrs {
        translation: a.translation.lerp(b.translation, t),
        rotation: a.rotation.slerp(b.rotation, t),
        scale: a.scale.lerp(b.scale, t),
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActorMode {
    #[default]
    Ground,
    Crouch,
    Jump,
    Fall,
    Land,
    Swim,
    Jetpack,
    Interact,
    Dodge,
}
impl ActorMode {
    /// Interaction can be a single simulation pulse. Let the pickup play
    /// through if the next command is idle. Interrupt on traversal.
    fn resolve(self, previous: &'static str, elapsed: f64, speed: f32) -> &'static str {
        if self == Self::Ground
            && previous == "interact"
            && (0.0..0.9).contains(&elapsed)
            && speed < 2.4
        {
            previous
        } else {
            self.role(speed)
        }
    }

    fn role(self, speed: f32) -> &'static str {
        match self {
            Self::Ground => "ground",
            Self::Crouch if speed > 0.22 => "crawl",
            Self::Crouch => "crouch",
            Self::Jump => "jump",
            Self::Fall => "fall",
            Self::Land => "land",
            Self::Swim if speed > 3.3 => "fast_swim",
            Self::Swim if speed > 0.22 => "swim",
            Self::Swim => "tread",
            Self::Jetpack if speed > 5.7 => "fast_fly",
            Self::Jetpack if speed > 0.22 => "fly",
            Self::Jetpack => "hover",
            Self::Interact => "interact",
            Self::Dodge => "dodge",
        }
    }
}
#[derive(serde::Deserialize)]
struct Socket {
    socket: String,
    first_part: usize,
    position: [f32; 3],
    rotation: [f32; 3],
    scale: [f32; 3],
}
pub(crate) struct Rig {
    performance: actions::Performance,
    layers: Option<layers::Layers>,
    position: Vec3,
    velocity: Vec3,
    air: Vec<MountedTransition>,
    blend_seconds: f32,
    linear: bool,
    equipment_from: Option<usize>,
    equipped: bool,
    speeds: [f32; 2],
    clips: Vec<MountedMotion>,
    mode: ActorMode,
    extra: std::collections::BTreeMap<String, MountedMotion>,
    role: &'static str,
    since: f64,
    fading: bool,
    last_pose: Vec<JointTrs>,
    fade_from: Vec<JointTrs>,
    transitions: [MountedTransition; 2],
    bindings: Vec<(usize, Mat4)>,
    world: Vec<Mat4>,
    parents: Vec<i32>,
    last: Option<f64>,
    phase: f64,
    fernbank_phase: Option<f64>,
    fernbank_curves: Option<Box<support::FootCurves>>,
    moving: bool,
    amount: f32,
    fernbank_combat_pose: Option<crate::fernbank_enemies::CombatPoseImpulse>,
    pub instinct: Option<foreplay_player::instinct_rig::InstinctSlot>,
}

fn joint<'a>(bytes: &mut Bytes<'a>, i: usize) -> Result<(i32, Mat4, &'a str), String> {
    let parent = bytes.u()? as i32;
    let mut t = [0.; 10];
    for x in &mut t {
        *x = bytes.f()?
    }
    let n = u16::from_le_bytes(bytes.take(2)?.try_into().unwrap()) as usize;
    let name = std::str::from_utf8(bytes.take(n)?).map_err(|e| e.to_string())?;
    let rot = Quat::from_xyzw(-t[1], -t[2], t[0], t[3]);
    if !rot.is_normalized() || parent >= i as i32 || parent < if i == 0 { -1 } else { 0 } {
        return Err("invalid actor bind".into());
    }
    let local = Mat4::from_scale_rotation_translation(
        Vec3::new(t[8], t[9], t[7]),
        rot,
        Vec3::new(t[5], t[6], -t[4]) * 0.01,
    );
    if !local.is_finite() || local.determinant().abs() < 1e-7 {
        return Err("invalid local bind".into());
    }
    Ok((parent, local, name))
}

/// Both paths use the identical sparse sampler. A selected native bank is
/// authoritative. A missing or damaged clip must not read from Fab instead.
pub(crate) fn mounted_pose(
    mount: &Path,
    source: &Path,
    row: &serde_json::Value,
    looping: bool,
) -> Result<MountedMotion, String> {
    let name = row["index"].as_str().ok_or("index path")?;
    let index = read(mount, name)?;
    if source == mount.join("native") {
        let packet = read(source, &format!("{name}.fp")).map_err(|e| {
            format!("Native clip {name} unavailable ({e}). Rebuild the local motion bank.")
        })?;
        MountedMotion::from_cooked(&index, &packet, looping)
    } else {
        let package = read(source, row["path"].as_str().ok_or("source path")?)?;
        MountedMotion::load(&index, &package, looping)
    }
    .map_err(|e| format!("Motion {name} ({e})"))
}

fn gait_rate(speed: f32, [slow, fast]: [f32; 2], running: f32, wd: f64, rd: f64) -> f64 {
    f64::from((speed / (slow + running * (fast - slow))).clamp(0.45, 1.6))
        / (wd + (rd - wd) * f64::from(running))
}

impl Rig {
    #[cfg(test)]
    fn load(
        mount: &Path,
        source: &Path,
        bytes: &mut Bytes,
        joints: usize,
        base_name: &str,
    ) -> Result<Self, String> {
        Self::load_with_paths(
            mount,
            source,
            bytes,
            joints,
            base_name,
            &format!("{base_name}.json"),
            None,
        )
    }

    fn load_with_paths(
        mount: &Path,
        source: &Path,
        bytes: &mut Bytes,
        joints: usize,
        base_name: &str,
        json_name: &str,
        transitions_fallback_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let info: serde_json::Value =
            serde_json::from_slice(&read(mount, json_name)?).map_err(|e| e.to_string())?;
        let load =
            |row: &serde_json::Value, looping: bool| mounted_pose(mount, source, row, looping);
        let base = &info["clips"];
        let mut clips = vec![load(&base[0], true)?];
        if matches!(base_name, "actor" | "outfit0" | "outfit1") {
            clips.extend([load(&base[1], true)?, load(&base[2], true)?]);
        }
        // Read root travel just before the loop seam. Root motion is
        // discarded later since the simulation owns the feet position.
        let mut speeds = [2.4, 5.32];
        let mut measured = [0.; 2];
        for (dst, motion) in measured.iter_mut().zip(&mut clips[1..]) {
            let root = |m: &mut MountedMotion, t| {
                m.sample_local(t, false)
                    .map(|p| p.joints[0].translation)
                    .map_err(|e| e.to_string())
            };
            let end = motion.duration * (1. - 1e-7);
            let delta = root(motion, end)? - root(motion, 0.)?;
            *dst = delta.with_y(0.).length() / end as f32;
        }
        if measured[0] > 0.1 && measured[1] > measured[0] + 0.1 {
            speeds = measured;
        }
        let mut extra = std::collections::BTreeMap::new();
        if let Some(poses) = info["poses"].as_object() {
            for (name, row) in poses {
                let looping = !matches!(
                    name.as_str(),
                    "jump"
                        | "land"
                        | "dodge"
                        | "interact"
                        | "bow"
                        | "spin"
                        | "scan"
                        | "stretch"
                        | "turn_l"
                        | "turn_r"
                        | "low_l"
                        | "low_r"
                        | "kneel"
                        | "rise"
                        | "fidget"
                );
                extra.insert(name.clone(), load(row, looping)?);
            }
        }
        let names = &clips[0].joint_names;
        if clips
            .iter()
            .chain(extra.values())
            .any(|c| c.joint_names != *names || c.parents != clips[0].parents)
        {
            return Err("actor skeleton mismatch".into());
        }
        let transitions_bytes = match read(mount, "transitions.json") {
            Ok(bytes) => bytes,
            Err(err) => {
                if let Some(fallback_dir) = transitions_fallback_dir {
                    let fallback = fallback_dir.canonicalize().map_err(|e| e.to_string())?;
                    read(&fallback, "transitions.json")?
                } else {
                    return Err(err);
                }
            }
        };
        let transitions: Vec<MountedTransition> =
            serde_json::from_slice(&transitions_bytes).map_err(|e| e.to_string())?;
        let moving = |rule: &MountedTransition, x| {
            rule.evaluate(|n| (n == "ShouldMove").then_some(MotionValue::Bool(x)))
        };
        let (enter, exit) = transitions
            .iter()
            .enumerate()
            .find_map(|(a, e)| {
                if moving(e, true) != Some(true) || moving(e, false) != Some(false) {
                    return None;
                }
                transitions
                    .iter()
                    .enumerate()
                    .find(|(_, t)| {
                        t.file_id == e.file_id
                            && t.machine == e.machine
                            && t.target_id == e.source_id
                            && t.source_id == e.target_id
                            && moving(t, false) == Some(true)
                            && moving(t, true) == Some(false)
                    })
                    .map(|(b, _)| (a, b))
            })
            .ok_or("missing reciprocal locomotion predicates")?;
        let mut rules = transitions.into_iter().map(Some).collect::<Vec<_>>();
        let file = rules[enter].as_ref().unwrap().file_id;
        let transitions = [rules[enter].take().unwrap(), rules[exit].take().unwrap()];
        let mut air = rules
            .into_iter()
            .flatten()
            .filter(|r| {
                r.file_id == file
                    && matches!(
                        r.target.as_deref(),
                        Some("Jump" | "Fall Loop" | "Land" | "Locomotion")
                    )
            })
            .collect::<Vec<_>>();
        air.sort_by_key(|r| r.priority.unwrap_or(1));
        let mut bindings = Vec::with_capacity(joints);
        let mut bind = Vec::<Mat4>::with_capacity(joints);
        for i in 0..joints {
            let (parent, local, name) = joint(bytes, i)?;
            let id = names
                .iter()
                .position(|s| s.eq_ignore_ascii_case(name))
                .ok_or_else(|| format!("unmapped bone {i}"))?;
            let component = if i == 0 {
                local
            } else {
                bind[parent as usize] * local
            };
            if !component.is_finite() || component.determinant().abs() < 1e-7 {
                return Err("singular bind".into());
            }
            bindings.push((id, component.inverse()));
            bind.push(component);
        }
        let mut equipment_from = None;
        if let Some(data) = info.get("accessory") {
            let slot: Socket = serde_json::from_value(data.clone()).map_err(|e| e.to_string())?;
            let bone = names
                .iter()
                .position(|name| name.eq_ignore_ascii_case(&slot.socket))
                .ok_or("missing equipment socket")?;
            let [pitch, yaw, roll] = slot.rotation.map(f32::to_radians);
            let q = Quat::from_rotation_z(yaw)
                * Quat::from_rotation_y(-pitch)
                * Quat::from_rotation_x(-roll);
            let [x, y, z] = slot.position;
            let [sx, sy, sz] = slot.scale;
            let local = Mat4::from_scale_rotation_translation(
                Vec3::new(sy, sz, sx),
                Quat::from_xyzw(-q.y, -q.z, q.x, q.w),
                Vec3::new(y, z, -x) * 0.01,
            );
            if !local.is_finite() || bindings.len() >= MAX {
                return Err("invalid accessory transform".into());
            }
            bindings.push((bone, local));
            equipment_from = Some(slot.first_part);
        }
        let mut performance = actions::Performance::default();
        performance.calibrate(&mut extra)?;
        if let Some(v) = info.get("vault") {
            performance.vault = Some(actions::Vault::new(load(v, false)?, &clips[0])?);
        }
        Ok(Self {
            performance,
            layers: None,
            equipment_from,
            equipped: false,
            speeds,
            mode: ActorMode::Ground,
            extra,
            role: "ground",
            since: 0.,
            fading: false,
            last_pose: clips[0].rest.joints.clone(),
            fade_from: clips[0].rest.joints.clone(),
            parents: clips[0].parents.clone(),
            world: vec![Mat4::IDENTITY; names.len()],
            clips,
            transitions,
            air,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            blend_seconds: 0.12,
            linear: false,
            bindings,
            last: None,
            phase: 0.,
            fernbank_phase: None,
            fernbank_curves: None,
            moving: false,
            amount: 0.,
            fernbank_combat_pose: None,
            instinct: None,
        })
    }

    /// Opt-in `FpinstRuntime` neural pose driver (`None` preserves Track H parity).
    pub fn set_instinct(&mut self, slot: Option<foreplay_player::instinct_rig::InstinctSlot>) {
        self.instinct = slot;
    }

    /// Joint names for the loaded rig skeleton.
    pub fn joint_names(&self) -> &[String] {
        &self.clips[0].joint_names
    }

    #[cfg(test)]
    fn animate(
        &mut self,
        speed: f32,
        seconds: f64,
        actor: Mat4,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.animate_on(speed, seconds, actor, out, None)
    }
    fn animate_on(
        &mut self,
        speed: f32,
        seconds: f64,
        actor: Mat4,
        out: &mut [f32],
        ground: Option<&foreplay_player::hyper::ground::Ground>,
    ) -> Result<(), String> {
        let dt = self.last.map_or(0., |t| seconds - t);
        let snap = self.last.is_none()
            || !(0.0..=0.3).contains(&dt)
            || self.position.distance_squared(actor.w_axis.truncate()) > 16.;
        let feet = actor.w_axis.truncate();
        if snap {
            self.velocity = Vec3::ZERO
        } else if dt > 0. {
            self.velocity = (feet - self.position) / dt as f32;
        }
        self.position = feet;
        self.last = Some(seconds);
        let wants = speed > if self.moving { 0.08 } else { 0.18 };
        if self.transitions[usize::from(self.moving)]
            .evaluate(|k| (k == "ShouldMove").then_some(MotionValue::Bool(wants)))
            == Some(true)
        {
            self.moving = !self.moving;
        }
        let goal = if self.moving { 1. } else { 0. };
        self.amount = if snap {
            goal
        } else {
            self.amount + (goal - self.amount) * (1. - (-dt as f32 * 16.).exp())
        };
        // Share a normalized gait phase using the mounted root travel rates.
        let [slow, fast] = self.speeds;
        let running = ((speed - slow) / (fast - slow)).clamp(0., 1.);
        let [idle, walk, run] = self.clips.as_mut_slice() else {
            return Err("missing locomotion set".into());
        };
        let wd = walk.duration;
        let rd = run.duration;
        self.phase = self.fernbank_phase.unwrap_or_else(|| {
            let rate = gait_rate(speed, [slow, fast], running, wd, rd);
            (if snap { seconds * rate } else { self.phase + dt * rate }).rem_euclid(1.)
        });
        let mut role = self.mode.resolve(self.role, seconds - self.since, speed);
        let elapsed = seconds - self.since;
        let air_now = matches!(self.mode, ActorMode::Jump | ActorMode::Fall);
        let air_before = matches!(self.role, "jump" | "fall");
        let mut transition = None;
        if !snap
            && ((air_now && !air_before)
                || (self.role == "jump" && air_now)
                || (self.mode == ActorMode::Land && air_before)
                || (self.mode == ActorMode::Ground && (air_before || self.role == "land")))
        {
            // Evaluate source alias entries, then the authored Jump→Fall and
            // Land→Locomotion timing. Inputs are host state, in UE units.
            let remain = (self.extra.get(self.role).map_or(0., |m| m.duration) - elapsed).max(0.);
            for rule in &self.air {
                let source = rule.source.as_deref().unwrap_or("");
                let target = rule.target.as_deref().unwrap_or("");
                let eligible = match target {
                    "Jump" => air_now && !air_before,
                    "Fall Loop" => {
                        air_now
                            && ((source == "Jump" && self.role == "jump")
                                || (source != "Jump" && !air_before))
                    }
                    "Land" => !air_now && air_before,
                    "Locomotion" => source == "Land" && self.role == "land" && !air_now,
                    _ => false,
                };
                if eligible
                    && rule.evaluate(|key| match key {
                        "IsFalling" => Some(MotionValue::Bool(air_now)),
                        "Velocity_Z" => {
                            Some(MotionValue::Number(f64::from(self.velocity.y) * 100.))
                        }
                        "ShouldMove" => Some(MotionValue::Bool(self.moving)),
                        "$blend.duration" => {
                            rule.crossfade.map(|t| MotionValue::Number(f64::from(t)))
                        }
                        "$relevant.seconds_left" => Some(MotionValue::Number(remain)),
                        _ => None,
                    }) == Some(true)
                {
                    role = match target {
                        "Jump" => "jump",
                        "Fall Loop" => "fall",
                        "Land" => "land",
                        _ => "ground",
                    };
                    transition = Some(rule);
                    break;
                }
            }
            if transition.is_none() && self.role == "land" && remain > 0. {
                role = "land";
            }
        }
        if !snap && speed > 0.3 {
            let side = actor.z_axis.truncate().dot(self.velocity);
            let ahead = actor.x_axis.truncate().dot(self.velocity);
            let dir = if side.abs() > ahead.abs() {
                if side > 0. { 1 } else { -1 }
            } else if ahead < 0. {
                2
            } else {
                0
            };
            let directional = match (role, dir) {
                ("ground", 1) if speed > 3.4 => "jog_right",
                ("ground", -1) if speed > 3.4 => "jog_left",
                ("ground", 2) if speed > 3.4 => "jog_back",
                ("ground", 1) => "walk_right",
                ("ground", -1) => "walk_left",
                ("ground", 2) => "walk_back",
                ("crawl", 1) => "crawl_right",
                ("crawl", -1) => "crawl_left",
                ("crawl", 2) => "crawl_back",
                ("swim" | "fast_swim", 1) => "swim_right",
                ("swim" | "fast_swim", -1) => "swim_left",
                ("swim" | "fast_swim", 2) => "swim_back",
                ("fly" | "fast_fly", 1) => "fly_right",
                ("fly" | "fast_fly", -1) => "fly_left",
                ("fly" | "fast_fly", 2) => "fly_back",
                _ => role,
            };
            if self.extra.contains_key(directional) {
                role = directional
            }
        }
        role = self.performance.choose(
            role,
            self.role,
            &self.extra,
            speed,
            seconds,
            elapsed,
            dt,
            snap,
        );
        if role != self.role || snap {
            self.blend_seconds = transition
                .and_then(|r| r.crossfade)
                .unwrap_or(crate::fernbank_micro_realism::footsteps::ROLE_FADE_S)
                .clamp(0., 1.);
            self.linear = transition
                .and_then(|r| r.blend.as_deref())
                .is_some_and(|b| b.ends_with("::Linear"));
            self.performance.begin_blend();
            self.role = role;
            self.since = seconds;
            self.fading = !snap;
            self.fade_from.copy_from_slice(&self.last_pose);
        }
        let elapsed = seconds - self.since;
        let weight = if !self.fading || self.blend_seconds == 0. {
            1.
        } else {
            let x = (elapsed as f32 / self.blend_seconds).clamp(0., 1.);
            if self.linear {
                x
            } else {
                x * x * (3. - 2. * x)
            }
        };
        let [walk_phase, run_phase, direction_phase] = self.fernbank_curves.as_ref()
            .zip(self.fernbank_phase)
            .map_or([self.phase; 3], |(curves, stride)| curves.phases(stride, role));
        if role == "roll" {
            self.performance
                .roll
                .as_mut()
                .ok_or("missing roll rig")?
                .sample(
                    self.performance.roll_phase.ok_or("missing roll phase")?,
                    idle,
                    &mut self.last_pose,
                    &self.fade_from,
                    weight,
                )?;
        } else if matches!(role, "slide" | "recover_slide") {
            let (key, t) = self.performance.slide.ok_or("missing slide window")?;
            let clip = self
                .performance
                .slides
                .get_mut(key)
                .ok_or("missing slide rig")?;
            let phase = if key == "loop" { (t / 12.).fract() } else { t };
            clip.sample(phase, idle, &mut self.last_pose, &self.fade_from, weight)?;
        } else if matches!(role, "vault" | "mantle" | "climb" | "cable") {
            let clip = match role {
                "mantle" => &mut self.performance.mantle,
                "climb" | "cable" => &mut self.performance.climb,
                _ => &mut self.performance.vault,
            };
            // Reach overhead at t=0.55 s of the original climbing sequence.
            let phase = if role == "cable" {
                0.15 + 0.009 * (elapsed as f32 * 4.).sin()
            } else {
                self.performance.progress.unwrap_or_default()
            };
            clip.as_mut().ok_or("traversal rig")?.sample(
                phase,
                idle,
                &mut self.last_pose,
                &self.fade_from,
                weight,
            )?;
        } else if let Some(motion) = self.extra.get_mut(role) {
            let time = match role {
                // Preserve foot phase across forward, backward and lateral gait changes.
                "walk_left" | "walk_right" | "walk_back" | "jog_left" | "jog_right"
                | "jog_back" => direction_phase * motion.duration,
                "crawl" | "crawl_left" | "crawl_right" | "crawl_back" => {
                    elapsed * f64::from((speed / 1.65).clamp(0.5, 1.6))
                }
                "dodge" => elapsed * 2.,
                "fast_fly" | "fast_swim" => elapsed * 1.3,
                _ => elapsed,
            };
            self.performance.rotate(role, motion, time)?;
            let pose = motion.sample_local(time, true).map_err(|e| e.to_string())?;
            for (i, j) in pose.joints.iter().enumerate() {
                self.last_pose[i] = blend(self.fade_from[i], *j, weight);
            }
        } else {
            let a = idle
                .sample_local(seconds, true)
                .map_err(|e| e.to_string())?;
            let b = walk
                .sample_local(walk_phase * wd, true)
                .map_err(|e| e.to_string())?;
            let c = run
                .sample_local(run_phase * rd, true)
                .map_err(|e| e.to_string())?;
            for (i, w) in a.joints.iter().enumerate() {
                let j = blend(*w, blend(b.joints[i], c.joints[i], running), self.amount);
                self.last_pose[i] = blend(self.fade_from[i], j, weight);
            }
            foreplay_player::instinct_rig::apply_optional_instinct(
                self.instinct.as_mut(),
                &self.parents,
                if snap { 0.0 } else { dt as f32 },
                snap,
                &mut self.last_pose,
            );
        }
        if let Some(gait) = self.layers.as_mut().and_then(|l| l.gaits.as_mut()) {
            let local = Vec3::new(
                actor.x_axis.truncate().dot(self.velocity),
                0.,
                actor.z_axis.truncate().dot(self.velocity),
            );
            gait.apply(&mut self.last_pose, role, speed, local, dt, snap)?;
        }
        // Reach toward the float even if the player has orbited the camera
        // or approached the water backwards. Simulation heading is untouched.
        let mut actor = if let Some(axis) = self.performance.angling {
            Mat4::from_rotation_translation(
                Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - axis.x.atan2(-axis.z)),
                feet,
            )
        } else {
            actor * self.performance.facing()
        };
        actor.w_axis.y += self.performance.float(role, feet.y, weight);
        if let Some(pose) = self.fernbank_combat_pose {
            let root_rot = Quat::from_rotation_y(pose.yaw_twist_rad * 0.35)
                * Quat::from_rotation_z(-pose.pitch_lean_rad * 0.45);
            actor *= Mat4::from_rotation_translation(root_rot, Vec3::new(pose.lunge_m, 0.0, 0.0));
        }
        let cue = self.performance.replica.sample(seconds);
        let local = if let Some(layer) = &mut self.layers
            && matches!(
                role,
                "ground"
                    | "crouch"
                    | "crawl"
                    | "crawl_back"
                    | "crawl_left"
                    | "crawl_right"
                    | "walk_left"
                    | "walk_right"
                    | "walk_back"
                    | "jog_left"
                    | "jog_back"
                    | "jog_right"
                    | "fidget"
            ) {
            if let Some((name, age)) = cue
                && let Some(clip) = self.extra.get_mut(name)
                && age < clip.duration
            {
                layer.cue(&self.last_pose, clip, age)?
            } else {
                layer.sample(
                    &self.last_pose,
                    actor,
                    speed,
                    self.mode == ActorMode::Crouch,
                )?
            }
        } else {
            &self.last_pose
        };
        for (i, &raw_j) in local.iter().enumerate() {
            let mut j = raw_j;
            if let Some(pose) = self.fernbank_combat_pose
                && let Some(name) = idle.joint_names.get(i)
            {
                let delta = if name.eq_ignore_ascii_case("spine_01")
                    || name.eq_ignore_ascii_case("spine_02")
                    || name.eq_ignore_ascii_case("spine_03")
                {
                    Quat::from_rotation_y(pose.yaw_twist_rad * 0.25)
                        * Quat::from_rotation_z(-pose.pitch_lean_rad * 0.22)
                } else if name.eq_ignore_ascii_case("upperarm_r")
                    || name.eq_ignore_ascii_case("clavicle_r")
                {
                    Quat::from_rotation_z(pose.right_arm_swing_rad * 0.55)
                        * Quat::from_rotation_y(pose.right_arm_sweep_rad * 0.50)
                } else if name.eq_ignore_ascii_case("lowerarm_r") {
                    Quat::from_rotation_z(pose.right_arm_swing_rad * 0.35)
                        * Quat::from_rotation_y(pose.right_arm_sweep_rad * 0.40)
                } else if name.eq_ignore_ascii_case("upperarm_l")
                    || name.eq_ignore_ascii_case("clavicle_l")
                {
                    Quat::from_rotation_z(pose.left_arm_guard_rad * 0.55)
                        * Quat::from_rotation_y(-pose.left_arm_guard_rad * 0.35)
                } else if name.eq_ignore_ascii_case("lowerarm_l") {
                    Quat::from_rotation_z(pose.left_arm_guard_rad * 0.45)
                } else {
                    Quat::IDENTITY
                };
                j.rotation = (j.rotation * delta).normalize();
            }
            let parent = if i == 0 {
                actor
            } else {
                self.world[self.parents[i] as usize]
            };
            self.world[i] = parent * trs(j);
        }
        // Fit the retargeted reach to the bar between the mounted poles.
        // Preserve hand spacing and joint lengths with one rigid correction.
        if role == "cable"
            && let Some([a, b]) = self.performance.rail
        {
            let hand = |name: &str| {
                idle.joint_names
                    .iter()
                    .position(|n| n.eq_ignore_ascii_case(name))
                    .map(|i| self.world[i].w_axis.truncate())
                    .ok_or("missing grip joint")
            };
            let (left, right) = (hand("hand_l")?, hand("hand_r")?);
            let midpoint = (left + right) * 0.5;
            let along = (b - a).with_y(0.);
            let fraction = ((feet - a).dot(along) / along.length_squared()).clamp(0.055, 0.98);
            let grip = a.lerp(b, fraction) + Vec3::Y * 1.87;
            let amount = self.performance.grip.unwrap_or_default() * weight;
            let axis = (right - left).normalize_or_zero();
            let mut bar = along.cross(Vec3::Y).normalize_or_zero();
            if axis.dot(bar) < 0. {
                bar = -bar;
            }
            if axis.is_normalized() && bar.is_normalized() {
                let rot = Quat::IDENTITY.slerp(Quat::from_rotation_arc(axis, bar), amount);
                let wrist = grip - Vec3::Y * 0.05 - Vec3::Y.cross(bar) * 0.048;
                let shift = (wrist - midpoint).clamp_length_max(0.95) * amount;
                let correction =
                    Mat4::from_rotation_translation(rot, midpoint + shift - rot * midpoint);
                for m in &mut self.world {
                    *m = correction * *m;
                }
                if let Some(contacts) = &self.performance.support {
                    contacts.close_hands(&mut self.world, bar, amount)
                }
            }
        }
        if let Some(h) = ground
            && let Some(p) = &self.performance.support
            && matches!(
                self.mode,
                ActorMode::Ground | ActorMode::Interact | ActorMode::Crouch
            )
            && !matches!(
                role,
                "roll"
                    | "slide"
                    | "recover_slide"
                    | "spin"
                    | "vault"
                    | "mantle"
                    | "climb"
                    | "cable"
            )
        {
            p.apply(&mut self.world, feet, |v| h.floor(v.x, v.z, feet.y + 0.235));
        }
        if let (Some(p), Some(direction)) = (&self.performance.support, self.performance.angling) {
            p.angle_rod(&mut self.world, direction);
        }
        if let Some(s) = self.performance.rider {
            trail_ride::rider(s, &idle.joint_names, &self.parents, &mut self.world)?;
        }
        for (dst, (id, inv)) in out.chunks_exact_mut(16).zip(&self.bindings) {
            dst.copy_from_slice(&(self.world[*id] * *inv).to_cols_array());
        }
        Ok(())
    }
}

const SHADER: &str = concat!(
    include_str!("hyper_geometry/surface.wgsl"),
    r#"
@group(0) @binding(1) var<uniform> joints:array<mat4x4f,256>;
fn influence(i:u32)->mat4x4f { return joints[i>>16u] * (f32(i&65535u)/65535.0); }
@vertex fn skin(@builtin(instance_index) instance:u32, @location(0) p:vec3f,@location(1) n:vec3f,@location(2) uv:vec2f,
                @location(3) a:vec4u,@location(4) b:vec4u,@location(5) c:vec4u)->Vertex{
    var m=influence(a.x);
    for(var j=1u;j<4u;j++){if a[j]!=0u {m+=influence(a[j]);}}
    for(var j=0u;j<4u;j++){if b[j]!=0u {m+=influence(b[j]);}}
    for(var j=0u;j<4u;j++){if c[j]!=0u {m+=influence(c[j]);}}
    let pos=m*vec4f(vec3f(p.y,p.z,-p.x)*0.01,1.);
    let normal=m*vec4f(n.y,n.z,-n.x,0.);
    // Only the Wayfarer harness uses instance 1 and linear RGB packed in U.
    if instance==1u {
        let tint=unpack4x8unorm(u32(uv.x)).rgb+vec3f(1.,0.,0.);
        return Vertex(camera.clip*pos,pos.xyz,normal.xyz,vec2f(0.),tint);
    }
    return Vertex(camera.clip*pos,pos.xyz,normal.xyz,uv,vec3f(0.));
}
"#
);
pub(crate) const DEFAULT_SUN: Vec3 = Vec3::new(-0.48, 0.76, 0.43);
fn view_uniform(clip: Mat4, eye: Vec3, sun: Vec3) -> [f32; 24] {
    let mut view = [0.; 24];
    view[..16].copy_from_slice(&clip.to_cols_array());
    view[16..20].copy_from_slice(&eye.extend(1.).to_array());
    view[20..].copy_from_slice(
        &sun.try_normalize()
            .unwrap_or_else(|| DEFAULT_SUN.normalize())
            .extend(1.)
            .to_array(),
    );
    view
}
pub(crate) struct HyperActor<R = Rig> {
    sun: Vec3,
    wardrobe: Option<Wardrobe>,
    secondary: bool,
    rig: R,
    pipeline: RenderPipeline,
    caster: RenderPipeline,
    shadow_camera: Buffer,
    shadow_frame: BindGroup,
    globals: BindGroupLayout,
    vertices: Buffer,
    indices: Buffer,
    camera: Buffer,
    palette: Buffer,
    frame: BindGroup,
    surface: HyperSurface,
    parts: Vec<(u32, Range<u32>)>,
    ready: bool,
}
impl HyperActor {
    pub(crate) fn sun(&mut self, direction: Vec3) {
        self.sun = direction
    }

    pub(crate) fn equip_jetpack(&mut self, active: bool) {
        self.rig.equipped = active
    }
    /// Set the role before preparing the frame. Repeated updates keep phase.
    pub(crate) fn mode(&mut self, state: ActorMode) {
        self.rig.mode = state
    }
    /// Set the optional Fernbank-only procedural combat pose impulse (`None` in `--hyper`).
    pub(crate) fn set_fernbank_combat_pose(
        &mut self,
        pose: Option<crate::fernbank_enemies::CombatPoseImpulse>,
    ) {
        self.rig.fernbank_combat_pose = pose;
    }
    /// Set the optional `FpinstRuntime` neural pose driver (`None` preserves Track H parity).
    pub(crate) fn set_instinct(
        &mut self,
        slot: Option<foreplay_player::instinct_rig::InstinctSlot>,
    ) {
        self.rig.set_instinct(slot);
    }
    /// Joint names for the loaded actor rig skeleton.
    pub(crate) fn joint_names(&self) -> &[String] {
        self.rig.joint_names()
    }
    pub(crate) fn new(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        archive: &Path,
        source_root: &Path,
    ) -> Result<Self, String> {
        Self::body(
            device,
            queue,
            format,
            samples,
            archive,
            source_root,
            if archive
                .join("motion/wardrobe.json")
                .try_exists()
                .map_err(|e| e.to_string())?
            {
                "outfit0"
            } else {
                "actor"
            },
        )
    }
    fn body(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        archive: &Path,
        source_root: &Path,
        base_name: &str,
    ) -> Result<Self, String> {
        Self::body_with_overrides(
            device,
            queue,
            format,
            samples,
            archive,
            source_root,
            base_name,
            &AssetResolver::hyper(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn body_with_overrides(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        archive: &Path,
        source_root: &Path,
        base_name: &str,
        overrides: &AssetResolver,
    ) -> Result<Self, String> {
        let resolved = overrides.resolve_resident_body(base_name, archive, source_root)?;
        let transitions_fallback = archive.join("motion");
        Self::load_skin_resolved(
            device,
            queue,
            format,
            samples,
            &resolved.motion_dir,
            &resolved.source_dir,
            &resolved.fpa_name,
            &resolved.materials_dir,
            base_name,
            |mount, source, bytes, joints| {
                let mut rig = Rig::load_with_paths(
                    mount,
                    source,
                    bytes,
                    joints,
                    base_name,
                    &resolved.json_name,
                    resolved
                        .is_override
                        .then_some(transitions_fallback.as_path()),
                )?;
                if matches!(base_name, "actor" | "outfit0" | "outfit1") {
                    rig.layers =
                        layers::Layers::load(mount, source, &rig.clips[0], base_name == "outfit1")?;
                    rig.performance.ledges(mount, source, &rig.clips[0])?;
                    rig.performance.slides(mount, source, &rig.clips[0])?;
                    rig.performance.bind_roll(mount, source, &rig.clips[0])?;
                    rig.performance.support = Some(support::Support::bind(&rig)?);
                }
                let n = rig.bindings.len();
                let equipment = rig.equipment_from;
                Ok((rig, n, equipment))
            },
        )
    }
}
impl<R> HyperActor<R> {
    #[allow(clippy::too_many_arguments)]
    fn load_skin(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        archive: &Path,
        source_root: &Path,
        base_name: &str,
        loader: impl FnOnce(
            &Path,
            &Path,
            &mut Bytes,
            usize,
        ) -> Result<(R, usize, Option<usize>), String>,
    ) -> Result<Self, String> {
        let motion_dir = archive.join("motion");
        let materials_dir = if base_name == "treasure" {
            motion_dir.join("treasure")
        } else {
            archive.join("scene/meshes")
        };
        Self::load_skin_resolved(
            device,
            queue,
            format,
            samples,
            &motion_dir,
            source_root,
            &format!("{base_name}.fpa"),
            &materials_dir,
            base_name,
            loader,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_skin_resolved(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        motion_dir: &Path,
        source_root: &Path,
        fpa_name: &str,
        materials_dir: &Path,
        base_name: &str,
        loader: impl FnOnce(
            &Path,
            &Path,
            &mut Bytes,
            usize,
        ) -> Result<(R, usize, Option<usize>), String>,
    ) -> Result<Self, String> {
        let mount = motion_dir.canonicalize().map_err(|e| e.to_string())?;
        let source = source_root.canonicalize().map_err(|e| e.to_string())?;
        let data = read(&mount, fpa_name)?;
        let mut bytes = Bytes(&data);
        let stride = match bytes.take(8)? {
            b"FPSKIN01" => 64,
            b"FPSKIN02" => 80,
            _ => return Err("invalid skin header".into()),
        };
        let joints = bytes.u()? as usize;
        let nv = bytes.u()?;
        let ni = bytes.u()?;
        let np = bytes.u()?;
        if !(1..=MAX).contains(&joints)
            || !(1..=1_000_000).contains(&nv)
            || !(3..=6_000_000).contains(&ni)
            || !(1..=256).contains(&np)
        {
            return Err("actor bounds".into());
        }
        let (rig, binding_count, equipment) = loader(&mount, &source, &mut bytes, joints)?;
        if equipment.is_some_and(|i| i == 0 || i >= np as usize) {
            return Err("invalid equipment section".into());
        }
        let mut parts = vec![];
        let mut start = 0;
        for _ in 0..np {
            let id = bytes.u()?;
            let count = bytes.u()?;
            if count > ni - start || count % 3 != 0 {
                return Err("actor submesh".into());
            }
            parts.push((id, start..start + count));
            start += count;
        }
        let v = bytes.take(nv as usize * stride)?;
        let ix = bytes.take(ni as usize * 4)?;
        let u = |x: &[u8]| u32::from_le_bytes(x.try_into().unwrap());
        if start != ni || !bytes.0.is_empty() || ix.chunks_exact(4).any(|x| u(x) >= nv) {
            return Err("skin indices".into());
        }
        for row in v.chunks_exact(stride) {
            if row[..32]
                .chunks_exact(4)
                .any(|x| !f32::from_bits(u(x)).is_finite())
                || row[32..]
                    .chunks_exact(4)
                    .any(|x| (u(x) >> 16) >= binding_count as u32)
                || row[32..].chunks_exact(4).map(|x| u(x) & 65535).sum::<u32>() != 65535
            {
                return Err("invalid skinned vertex".into());
            }
        }
        let init = |contents: &[u8], usage| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let mut expanded = Vec::new();
        let vertices = if stride == 64 {
            expanded.reserve(nv as usize * 80);
            for row in v.chunks_exact(64) {
                expanded.extend(row);
                expanded.extend([0; 16]);
            }
            init(&expanded, BufferUsages::VERTEX)
        } else {
            init(v, BufferUsages::VERTEX)
        };
        let indices = init(ix, BufferUsages::INDEX);
        let camera = init(&[0; 96], BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let palette = init(
            &[0; 64 * MAX],
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let wardrobe = Wardrobe::load(
            &mount,
            &source,
            base_name,
            format,
            samples,
            &parts,
            equipment.unwrap_or(parts.len()),
        )?;
        let paint = HyperSurface::layout(device);
        let surface = HyperSurface::new(
            device,
            queue,
            &paint,
            materials_dir,
            parts
                .iter()
                .map(|p| p.0)
                .chain(wardrobe.iter().flat_map(Wardrobe::materials)),
        )?;
        let guard = device.push_error_scope(ErrorFilter::Validation);
        let uniform = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let globals = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[uniform(0), uniform(1)],
        });
        let bind = |camera: &Buffer, palette: &Buffer| {
            device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &globals,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: camera.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: palette.as_entire_binding(),
                    },
                ],
            })
        };
        let frame = bind(&camera, &palette);
        let shadow_camera = init(&[0; 96], BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let shadow_frame = bind(&shadow_camera, &palette);
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&globals), Some(&paint)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&globals)],
            immediate_size: 0,
        });
        let build = |shadow: bool| {
            device.create_render_pipeline(&RenderPipelineDescriptor{
            label:Some("Mounted skinned actor"),layout:Some(if shadow { &shadow_layout } else { &layout }),
            vertex:VertexState{module:&shader,entry_point:Some("skin"),compilation_options:Default::default(),buffers:&[Some(VertexBufferLayout{
                array_stride:80,step_mode:VertexStepMode::Vertex,attributes:&vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Uint32x4,4=>Uint32x4,5=>Uint32x4]})]},
            fragment:(!shadow).then_some(FragmentState{module:&shader,entry_point:Some("fs"),targets:&[Some(format.into())],compilation_options:PipelineCompilationOptions{constants:&[("srgb",if format.is_srgb(){1.}else{0.})],..Default::default()}}),
            primitive:PrimitiveState::default(),
            depth_stencil:Some(DepthStencilState{format:TextureFormat::Depth32Float,depth_write_enabled:Some(true),depth_compare:Some(CompareFunction::LessEqual),stencil:Default::default(),bias:if shadow{DepthBiasState{constant:1,slope_scale:1.35,clamp:0.}}else{Default::default()}}),
            multisample:MultisampleState{count:if shadow{1}else{samples},..Default::default()},multiview_mask:None,cache:None})
        };
        let pipeline = build(false);
        let caster = build(true);
        if let Some(e) = pollster::block_on(guard.pop()) {
            return Err(e.to_string());
        }
        Ok(Self {
            sun: DEFAULT_SUN,
            rig,
            pipeline,
            caster,
            globals,
            shadow_frame,
            shadow_camera,
            vertices,
            indices,
            camera,
            palette,
            frame,
            surface,
            parts,
            wardrobe,
            secondary: base_name == "outfit1",
            ready: false,
        })
    }
    pub(crate) fn prepare_shadow(&self, queue: &Queue, clip: Mat4) {
        queue.write_buffer(
            &self.shadow_camera,
            0,
            bytemuck::cast_slice(&clip.to_cols_array()),
        );
    }
    fn draw_parts(&self, pass: &mut RenderPass<'_>, frame: &BindGroup, shadow: bool, count: usize) {
        pass.set_pipeline(if shadow { &self.caster } else { &self.pipeline });
        pass.set_bind_group(0, frame, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), IndexFormat::Uint32);
        if shadow {
            for (_, range) in &self.parts[..count] {
                pass.draw_indexed(range.clone(), 0, 0..1);
            }
        } else {
            for (id, range) in &self.parts[..count] {
                pass.set_bind_group(1, self.surface.get(*id), &[]);
                pass.draw_indexed(range.clone(), 0, 0..1);
            }
        }
    }
}
impl HyperActor {
    pub(crate) fn prepare(
        &mut self,
        queue: &Queue,
        clip: Mat4,
        eye: Vec3,
        feet: Vec3,
        yaw: f32,
        speed_mps: f32,
        seconds: f64,
    ) {
        self.prepare_on(queue, clip, eye, feet, yaw, speed_mps, seconds, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare_on(
        &mut self,
        queue: &Queue,
        clip: Mat4,
        eye: Vec3,
        feet: Vec3,
        yaw: f32,
        speed_mps: f32,
        seconds: f64,
        support: Option<&foreplay_player::hyper::ground::Ground>,
    ) {
        self.ready = false;
        if !feet.is_finite() || !yaw.is_finite() || !speed_mps.is_finite() || !seconds.is_finite() {
            return;
        }
        let actor = Mat4::from_rotation_translation(
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - yaw),
            feet,
        );
        let mut matrices = [0.; 16 * MAX];
        if self
            .rig
            .animate_on(speed_mps.abs(), seconds, actor, &mut matrices, support)
            .is_err()
        {
            return;
        }
        let view = view_uniform(clip, eye, self.sun);
        queue.write_buffer(&self.camera, 0, bytemuck::cast_slice(&view));
        queue.write_buffer(
            &self.palette,
            0,
            bytemuck::cast_slice(&matrices[..16 * self.rig.bindings.len()]),
        );
        self.ready = true;
    }
    pub(crate) fn draw_shadow(&self, pass: &mut RenderPass<'_>) {
        if self.ready {
            self.draw_with(pass, &self.shadow_frame, true);
        }
    }
    pub(crate) fn draw(&self, pass: &mut RenderPass<'_>) {
        if self.ready {
            self.draw_with(pass, &self.frame, false);
        }
    }
    fn draw_with(&self, pass: &mut RenderPass<'_>, frame: &BindGroup, shadow: bool) {
        let count = if self.rig.equipped || self.rig.mode == ActorMode::Jetpack {
            self.parts.len()
        } else {
            self.rig.equipment_from.unwrap_or(self.parts.len())
        };
        self.draw_parts(pass, frame, shadow, count)
    }

    /// Allocate a lightweight per-instance bone palette & bind groups sharing
    /// this [`HyperActor`]'s GPU mesh, textures, and pipelines.
    pub(crate) fn create_instance(&self, device: &Device) -> ActorInstance {
        let palette = device.create_buffer(&BufferDescriptor {
            label: Some("fernbank enemy palette"),
            size: (MAX * 64) as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let bind = |camera: &Buffer| {
            device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &self.globals,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: camera.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: palette.as_entire_binding(),
                    },
                ],
            })
        };
        ActorInstance {
            color: bind(&self.camera),
            depth: bind(&self.shadow_camera),
            palette,
            visible: false,
            casts: false,
        }
    }

    /// Update the shared camera/sun uniform once per frame before preparing instances.
    pub(crate) fn prepare_camera(&self, queue: &Queue, clip: Mat4, eye: Vec3) {
        let view = view_uniform(clip, eye, self.sun);
        queue.write_buffer(&self.camera, 0, bytemuck::cast_slice(&view));
    }

    /// Pose and upload one [`ActorInstance`] from `rig.clips[0]` (idle) blended
    /// with an optional `rig.extra` clip (`"walk"`, `"run"`, `"break_0"`, `"single_*"`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_extra_instance(
        &mut self,
        queue: &Queue,
        instance: &mut ActorInstance,
        actor: Mat4,
        clip_name: Option<&str>,
        seconds: f64,
        blend_weight: f32,
        visible: bool,
        casts: bool,
    ) {
        instance.visible = false;
        instance.casts = false;
        if (!visible && !casts) || !seconds.is_finite() || self.rig.clips.is_empty() {
            return;
        }
        let Ok(local) = self.rig.clips[0].sample_local(seconds, true) else {
            return;
        };
        let extra = clip_name
            .and_then(|name| self.rig.extra.get_mut(name))
            .and_then(|m| m.sample_local(seconds, true).ok());
        let w = blend_weight.clamp(0.0, 1.0);
        for (i, j) in local.joints.iter().enumerate() {
            let frame = if i == 0 {
                actor
            } else {
                self.rig.world[self.rig.parents[i] as usize]
            };
            let pose = extra.as_ref().map_or(*j, |a| blend(*j, a.joints[i], w));
            self.rig.world[i] = frame * trs(pose);
        }
        let mut palette = [0.0f32; 16 * MAX];
        for (dst, (id, inverse)) in palette.chunks_exact_mut(16).zip(&self.rig.bindings) {
            dst.copy_from_slice(&(self.rig.world[*id] * *inverse).to_cols_array());
        }
        queue.write_buffer(
            &instance.palette,
            0,
            bytemuck::cast_slice(&palette[..16 * self.rig.bindings.len()]),
        );
        instance.visible = visible;
        instance.casts = casts;
    }

    pub(crate) fn draw_instance(&self, pass: &mut RenderPass<'_>, instance: &ActorInstance) {
        if instance.visible {
            self.draw_with(pass, &instance.color, false);
        }
    }

    pub(crate) fn draw_instance_shadow(&self, pass: &mut RenderPass<'_>, instance: &ActorInstance) {
        if instance.casts {
            self.draw_with(pass, &instance.depth, true);
        }
    }
}

/// Lightweight per-instance GPU palette & bind groups for rendering multiple
/// skinned characters from a single shared [`HyperActor`].
pub(crate) struct ActorInstance {
    palette: Buffer,
    color: BindGroup,
    depth: BindGroup,
    pub(crate) visible: bool,
    pub(crate) casts: bool,
}

#[test]
fn source_roles_latch_interaction_until_motion_interrupts() {
    use ActorMode::*;
    assert_eq!(Ground.resolve("interact", 0.4, 0.), "interact");
    assert_eq!(Ground.resolve("interact", 1., 0.), "ground");
    assert_eq!(Ground.resolve("interact", 0.1, 5.), "ground");
    assert_eq!(Jump.resolve("interact", 0.1, 0.), "jump");
    assert_eq!(Crouch.role(2.), "crawl");
    assert_eq!(Swim.role(0.), "tread");
    assert_eq!(Swim.role(4.), "fast_swim");
    assert_eq!(Jetpack.role(0.), "hover");
    assert_eq!(Jetpack.role(6.), "fast_fly");
}

#[test]
#[ignore = "requires FOREPLAY_HYPER_ROOT and the local 31-role actor mount"]
fn mounted_directional_and_airborne_sequence() -> Result<(), String> {
    let source = std::path::PathBuf::from(
        std::env::var_os("FOREPLAY_HYPER_ROOT").ok_or("set FOREPLAY_HYPER_ROOT")?,
    )
    .canonicalize()
    .map_err(|e| e.to_string())?;
    let mount = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite/motion")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let data = read(&mount, "actor.fpa")?;
    let mut bytes = Bytes(&data);
    assert!(matches!(bytes.take(8)?, b"FPSKIN01" | b"FPSKIN02"));
    let joints = bytes.u()? as usize;
    bytes.take(12)?;
    let mut rig = Rig::load(&mount, &source, &mut bytes, joints, "actor")?;
    let mut out = [0.; MAX * 16];
    let mut feet = Vec3::ZERO;
    use ActorMode::*;
    for (tick, (mode, v, expected)) in [
        (Ground, Vec3::ZERO, "ground"),
        (Ground, -Vec3::X * 2., "walk_left"),
        (Ground, Vec3::Z * 2., "walk_back"),
        (Ground, Vec3::X * 5., "jog_right"),
        (Crouch, -Vec3::X, "crawl_left"),
        (Swim, Vec3::Z * 2., "swim_back"),
        (Ground, -Vec3::Z * 2., "ground"),
        (Jump, Vec3::Y * 4., "jump"),
        (Fall, -Vec3::Y * 4., "fall"),
        (Ground, Vec3::ZERO, "land"),
    ]
    .into_iter()
    .enumerate()
    {
        rig.mode = mode;
        feet += v / 120.;
        let actor = Mat4::from_rotation_translation(
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            feet,
        );
        rig.animate(v.with_y(0.).length(), tick as f64 / 120., actor, &mut out)?;
        assert_eq!(rig.role, expected, "tick {tick}");
        assert!(out.iter().all(|f| f.is_finite()));
    }
    Ok(())
}

#[test]
fn caster_shadow_layout_validates_without_group1() {
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let Some(device) = gpu.device() else {
        return;
    };
    let Some(queue) = gpu.queue() else {
        return;
    };
    let guard = device.push_error_scope(ErrorFilter::Validation);
    let uniform = |binding| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::VERTEX_FRAGMENT,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let globals = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[uniform(0), uniform(1)],
    });
    let shadow_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&globals)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(SHADER.into()),
    });
    let caster = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Actor shadow layout test"),
        layout: Some(&shadow_layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("skin"),
            compilation_options: Default::default(),
            buffers: &[Some(VertexBufferLayout {
                array_stride: 80,
                step_mode: VertexStepMode::Vertex,
                attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Uint32x4,4=>Uint32x4,5=>Uint32x4],
            })],
        },
        fragment: None,
        primitive: PrimitiveState::default(),
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: DepthBiasState {
                constant: 1,
                slope_scale: 1.35,
                clamp: 0.,
            },
        }),
        multisample: MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let camera = device.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: &[0; 96],
        usage: BufferUsages::UNIFORM,
    });
    let palette = device.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: &[0; 64 * MAX],
        usage: BufferUsages::UNIFORM,
    });
    let frame = device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &globals,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: palette.as_entire_binding(),
            },
        ],
    });
    let vertices = device.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: &[0; 80 * 3],
        usage: BufferUsages::VERTEX,
    });
    let indices = device.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[0u32, 1, 2]),
        usage: BufferUsages::INDEX,
    });
    let depth = device
        .create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&caster);
        pass.set_bind_group(0, &frame, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_index_buffer(indices.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(0..3, 0, 0..1);
    }
    queue.submit([enc.finish()]);
    let _ = device.poll(PollType::Wait {
        submission_index: None,
        timeout: Some(std::time::Duration::from_secs(5)),
    });
    assert!(
        pollster::block_on(guard.pop()).is_none(),
        "actor shadow caster without group 1 must pass wgpu validation cleanly"
    );
}
