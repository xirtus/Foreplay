// SPDX-License-Identifier: MPL-2.0
//! Presentation only. Selection never sends a file name or a game command.
use super::*;
#[path = "hyper_roll_pose.rs"]
mod roll_pose;
#[path = "hyper_slide_pose.rs"]
mod slide_pose;
use foreplay_player::hyper::session::Campaign;
use std::f32::consts::FRAC_PI_2;
use winit::keyboard::KeyCode;
const GESTURES: [(&str, &str); 4] = [
    ("bow", "Bow"),
    ("spin", "Backspin"),
    ("scan", "Look around"),
    ("stretch", "Stretch"),
];
#[derive(Default)]
pub(crate) struct Wheel {
    held: bool,
    selected: Option<u8>,
}
impl Wheel {
    pub fn open(&mut self) {
        if !self.held {
            self.held = true;
            self.selected = None
        }
    }
    pub fn active(&self) -> bool {
        self.held
    }
    pub fn cancel(&mut self) {
        *self = Self::default()
    }
    pub fn release(&mut self) -> Option<u8> {
        let choice = self.selected;
        self.cancel();
        choice
    }
    pub fn key(&mut self, key: KeyCode) -> bool {
        if !self.held {
            return false;
        }
        use KeyCode::*;
        self.selected = match key {
            KeyW | ArrowUp | Digit1 => Some(1),
            KeyD | ArrowRight | Digit2 => Some(2),
            KeyS | ArrowDown | Digit3 => Some(3),
            KeyA | ArrowLeft | Digit4 => Some(4),
            Escape => {
                self.cancel();
                None
            }
            _ => return false,
        };
        true
    }
    pub fn cursor(&mut self, [x, y]: [f32; 2], [w, h]: [u32; 2]) {
        if !self.held || w == 0 || h == 0 {
            return;
        }
        let x = x - w as f32 * 0.5;
        let y = y - h as f32 * 0.5;
        self.selected = if !x.is_finite() || !y.is_finite() || x.hypot(y) < w.min(h) as f32 * 0.06 {
            None
        } else if x.abs() > y.abs() {
            Some(if x > 0. { 2 } else { 4 })
        } else {
            Some(if y > 0. { 3 } else { 1 })
        };
    }
    pub fn paint(&self, ui: &mut egui::Ui) {
        use egui::{Align2, Color32, FontId, Stroke, vec2};
        if !self.held {
            return;
        }
        let r = ui.ctx().content_rect();
        let p = ui.painter();
        let c = r.center();
        let k = (r.width().min(r.height()) / 640.).clamp(0.45, 1.15);
        let ink = Color32::from_rgba_unmultiplied(10, 23, 30, 235);
        let gold = Color32::from_rgb(251, 192, 105);
        let ivory = Color32::from_rgb(255, 247, 221);
        p.circle_stroke(c, 109. * k, Stroke::new(1.5, gold.gamma_multiply(0.68)));
        for (i, (_, label)) in GESTURES.iter().enumerate() {
            let (x, y) = (i as f32 * FRAC_PI_2).sin_cos();
            let center = c + vec2(x, -y) * (121. * k);
            let active = self.selected == Some(i as u8 + 1);
            let plate = egui::Rect::from_center_size(center, vec2(129., 35.) * k);
            p.rect_filled(plate, 12, if active { gold } else { ink });
            p.text(
                center,
                Align2::CENTER_CENTER,
                format!("{}   {label}", i + 1),
                FontId::proportional(15. * k),
                if active { ink } else { ivory },
            );
        }
        p.circle_filled(c, 53. * k, ink);
        p.text(
            c - vec2(0., 10. * k),
            Align2::CENTER_CENTER,
            "GESTURE",
            FontId::monospace(15. * k),
            gold,
        );
        p.text(
            c + vec2(0., 10. * k),
            Align2::CENTER_CENTER,
            if self.selected.is_some() {
                "Release T"
            } else {
                "W A S D"
            },
            FontId::proportional(13. * k),
            ivory,
        );
    }
}

#[derive(Default)]
pub(super) struct Performance {
    pub(super) support: Option<support::Support>,
    pub(super) vault: Option<Vault>,
    pub(super) slides: std::collections::BTreeMap<&'static str, Vault>,
    pub(super) roll: Option<Vault>,
    pub(super) roll_phase: Option<f32>,
    pub(super) rider: Option<foreplay_player::hyper::session::Steed>,
    pub(super) slide: Option<(&'static str, f32)>,
    pub(super) mantle: Option<Vault>,
    pub(super) climb: Option<Vault>,
    pub(super) rise: Option<f32>,
    pub(super) grip: Option<f32>,
    pub(super) angling: Option<Vec3>,
    pub(super) rail: Option<[Vec3; 2]>,
    swim_height: std::collections::BTreeMap<&'static str, f32>,
    water: Option<f32>,
    lift: f32,
    from_lift: f32,
    pub(super) progress: Option<f32>,
    camera: Option<f32>,
    exhausted: bool,
    queued: u8,
    pub(super) replica: CueState,
    peer: Option<u8>,
    speaking: bool,
    idle_since: f64,
    facing: f32,
    turn_origin: f32,
}
// Mirrors BP_Trigger_Animation and BP_Trigger_Latent_Montage overlap edges.
// Local upper-body gestures substitute for the two filtered presentation cues.
// Treat first observations as baselines on load and on joining a room.
#[derive(Default)]
pub(super) struct CueState {
    counts: Option<[u32; 2]>,
    active: Option<(&'static str, Option<f64>)>,
}
impl CueState {
    fn observe(&mut self, counts: [u32; 2]) {
        let Some(prev) = self.counts.replace(counts) else {
            return;
        };
        if counts[0] < prev[0] || counts[1] < prev[1] {
            self.active = None;
        } else if counts[1] > prev[1] {
            self.active = Some(("bow", None));
        } else if counts[0] > prev[0] {
            self.active = Some(("scan", None));
        }
    }
    pub(super) fn sample(&mut self, now: f64) -> Option<(&'static str, f64)> {
        let (name, at) = self.active.as_mut()?;
        let age = now - *at.get_or_insert(now);
        if !(0.0..=8.0).contains(&age) {
            self.active = None;
            return None;
        }
        Some((*name, age))
    }
}
#[cfg(test)]
#[test]
fn replica_cues_consume_edges_once_and_rebase_on_load() {
    let mut s = CueState::default();
    s.observe([1, 4]);
    assert_eq!(s.sample(20.), None);
    s.observe([1, 5]);
    assert_eq!(s.sample(21.), Some(("bow", 0.)));
    s.observe([1, 5]);
    assert_eq!(s.sample(21.25), Some(("bow", 0.25)));
    s.observe([2, 5]);
    assert_eq!(s.sample(21.5), Some(("scan", 0.)));
    s.observe([0, 0]);
    assert_eq!(s.sample(22.), None);
    s.observe([1, 0]);
    assert!(s.sample(25.).is_some());
    assert!(s.sample(24.).is_none());
}
impl HyperActor {
    pub(crate) fn replica(&mut self, current: foreplay_player::hyper::session::Replica) {
        self.rig
            .performance
            .replica
            .observe([current.animation, current.montage]);
    }
    pub(crate) fn clear_replica(&mut self) {
        self.rig.performance.replica = CueState::default();
    }
    // Mirrors BP_Trigger_Spawn::Target Socket Name, Relative Location and Scale.
    // The engine cube and local socket translation both use centimetres.
    pub(crate) fn head_socket(&self) -> Option<Mat4> {
        if !self.ready {
            return None;
        }
        let joint = self.rig.clips[0]
            .joint_names
            .iter()
            .position(|n| n.eq_ignore_ascii_case("head"))?;
        let m = self.rig.world[joint]
            * foreplay_player::hyper::basis()
            * Mat4::from_translation(Vec3::new(3., 0., -5.))
            * Mat4::from_scale(Vec3::splat(0.30));
        (m.is_finite() && m.determinant().abs() > 1e-12).then_some(m)
    }
    pub(crate) fn trigger(&mut self, code: u8) {
        if (1..=4).contains(&code) {
            self.rig.performance.queued = code
        }
    }
    pub(crate) fn action(&self) -> u8 {
        GESTURES
            .iter()
            .position(|(key, _)| *key == self.rig.role)
            .map_or(0, |i| i as u8 + 1)
    }
    pub(crate) fn peer_action(&mut self, code: u8) {
        if self.rig.performance.peer != Some(code) {
            self.rig.performance.peer = Some(code);
            self.trigger(code);
        }
    }
    pub(crate) fn context(&mut self, game: &Campaign) {
        let rig = &mut self.rig;
        let p = &mut rig.performance;
        p.water = game.water_surface_at(game.player.position);
        p.progress = game.player.vault_progress();
        p.slide = game.slide_pose();
        p.roll_phase = game.roll_pose();
        p.rider = game.trail_steed().filter(|_| game.player.mounted);
        p.grip = game.ride_grip();
        p.angling = field_tools::angling(game);
        p.rail = game.zipline();
        p.rise = game.player.ascent().map(|a| a.0);
        p.exhausted = game.player.oxygen < 5.;
        let speaking = game.play.narrative_actor().is_some();
        if let Some(layer) = &mut rig.layers {
            layer.action = if speaking || game.player.mounted || game.riding() {
                Default::default()
            } else {
                game.play.action_view()
            };
            // A command alone is not a successful interaction.
            if rig.mode == ActorMode::Interact {
                rig.mode = ActorMode::Ground;
            }
        }
        p.speaking = speaking;
        p.camera = (!speaking).then_some(game.player.yaw - game.yaw);
        if speaking {
            p.queued = 0;
            if rig.mode == ActorMode::Interact {
                rig.mode = ActorMode::Ground
            }
        }
    }
}
fn turn(key: &str) -> bool {
    matches!(key, "turn_l" | "turn_r" | "low_l" | "low_r")
}
fn wrap(q: f32) -> f32 {
    q.sin().atan2(q.cos())
}
impl Performance {
    pub(super) fn ledges(
        &mut self,
        mount: &Path,
        source: &Path,
        model: &MountedMotion,
    ) -> Result<(), String> {
        if !mount
            .join("traversal.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Ok(());
        }
        let data: serde_json::Value =
            serde_json::from_slice(&read(mount, "traversal.json")?).map_err(|e| e.to_string())?;
        let load = |key: &str, start: f64, duration: f64| -> Result<Vault, String> {
            let mut v = Vault::new(
                mounted_pose(mount, source, &data["clips"][key], false)?,
                model,
            )?;
            if v.clip.duration < start + duration {
                return Err("short ascent clip".into());
            }
            v.window = (start, duration);
            Ok(v)
        };
        // Working intervals from the source root travel. Trim the idle lead
        // and tail; the controller owns translation, including the full rise.
        self.mantle = Some(load("mantle", 0.18, 1.2)?);
        self.climb = Some(load("climb", 0.25, 2.)?);
        Ok(())
    }
    // Measure the head joint over each stroke once. The controller holds an
    // upright capsule, but these authored poses place the torso horizontally.
    pub(super) fn calibrate(
        &mut self,
        clips: &mut std::collections::BTreeMap<String, MountedMotion>,
    ) -> Result<(), String> {
        for key in [
            "swim",
            "fast_swim",
            "swim_left",
            "swim_right",
            "swim_back",
            "tread",
        ] {
            let Some(m) = clips.get_mut(key) else {
                continue;
            };
            let Some(head) = m
                .joint_names
                .iter()
                .position(|s| s.eq_ignore_ascii_case("head"))
            else {
                continue;
            };
            let mut pose = vec![Mat4::IDENTITY; m.parents.len()];
            let mut height = 0.;
            for i in 0..16 {
                m.sample_world(i as f64 * m.duration / 16., true, &mut pose)
                    .map_err(|e| e.to_string())?;
                height += pose[head].w_axis.y / 16.;
            }
            if !(0.4..2.).contains(&height) {
                return Err("Invalid swim reference".into());
            }
            self.swim_height.insert(key, height);
        }
        Ok(())
    }
    pub(super) fn begin_blend(&mut self) {
        self.from_lift = self.lift
    }
    pub(super) fn float(&mut self, role: &str, feet: f32, weight: f32) -> f32 {
        use foreplay_physics::parkour_climb::SwimFeelSpec;
        let mut target = 0.;
        if let Some(height) = self.swim_height.get(role) {
            let spec = SwimFeelSpec::default();
            let trim = spec.half_height + spec.surface_trim_depth;
            let depth = self.water.map_or(trim, |y| y - feet);
            // Preserve bob and actual dive travel. Do not pin the swimmer
            // to the surface when the simulation moves below its trim depth.
            target = (depth.min(trim) + 0.09 - height).clamp(0., 0.65);
        }
        self.lift = self.from_lift + (target - self.from_lift) * weight;
        self.lift
    }

    pub(super) fn facing(&self) -> Mat4 {
        Mat4::from_rotation_y(-self.facing)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn choose(
        &mut self,
        role: &'static str,
        prev: &'static str,
        clips: &std::collections::BTreeMap<String, MountedMotion>,
        speed: f32,
        now: f64,
        elapsed: f64,
        dt: f64,
        snap: bool,
    ) -> &'static str {
        let queued = std::mem::take(&mut self.queued);
        if snap {
            self.facing = 0.;
            self.idle_since = now;
        }
        if self.angling.is_some() {
            self.idle_since = now;
            self.facing = 0.;
            return "ground";
        }
        if self.peer.is_some() {
            // Remote movement packets describe a vault without controller
            // internals. Start its 72-tick visual clock on first observation.
            self.progress = (role == "dodge").then_some(if prev == "vault" && !snap {
                (elapsed / 0.6).clamp(0., 1.) as f32
            } else {
                0.
            });
        }
        if self.roll_phase.is_some() && self.roll.is_some() {
            self.facing = 0.;
            self.idle_since = now;
            return "roll";
        }
        if let Some((key, _)) = self.slide
            && self.slides.contains_key(key)
        {
            self.facing = 0.;
            self.idle_since = now;
            return if matches!(key, "enter" | "fast" | "loop") {
                "slide"
            } else {
                "recover_slide"
            };
        }
        if self.grip.is_some() && self.climb.is_some() {
            self.facing = 0.;
            return "cable";
        }
        if role == "dodge" && self.progress.is_some() {
            self.facing = 0.;
            if let Some(rise) = self.rise {
                if rise > 1.45 && self.climb.is_some() {
                    return "climb";
                }
                if self.mantle.is_some() {
                    return "mantle";
                }
            }
            if self.vault.is_some() {
                return "vault";
            }
        }
        if !matches!(role, "ground" | "crouch") || speed > 0.1 {
            self.idle_since = now;
            self.facing *= (-dt.max(0.) as f32 * 18.).exp();
            return if self.exhausted && role == "tread" && clips.contains_key("breath") {
                "breath"
            } else {
                role
            };
        }
        let active = !snap && clips.get(prev).is_some_and(|c| elapsed < c.duration);
        if role == "ground" {
            if let Some(&(key, _)) = queued.checked_sub(1).and_then(|i| GESTURES.get(i as usize)) {
                if clips.contains_key(key) {
                    self.idle_since = now;
                    return key;
                }
            }
            if active
                && !self.speaking
                && self.peer != Some(0)
                && GESTURES.iter().any(|(key, _)| *key == prev)
            {
                self.idle_since = now;
                return prev;
            }
        }
        let low = role == "crouch";
        if !snap && clips.contains_key("kneel") && clips.contains_key("rise") {
            if active && ((low && prev == "kneel") || (!low && prev == "rise")) {
                return prev;
            }
            if low && matches!(prev, "ground" | "rise") {
                return "kneel";
            }
            if !low && matches!(prev, "crouch" | "crawl" | "kneel") {
                return "rise";
            }
        }
        if turn(prev) && active && prev.starts_with("low") == low {
            return prev;
        }
        if let Some(camera) = self.camera {
            let d = wrap(camera - self.facing);
            if d.abs() > 1.18 {
                let choice = match (low, d > 0.) {
                    (false, false) => "turn_l",
                    (false, true) => "turn_r",
                    (true, false) => "low_l",
                    (true, true) => "low_r",
                };
                if clips.contains_key(choice) {
                    self.turn_origin = self.facing;
                    self.idle_since = now;
                    if choice != prev {
                        return choice;
                    }
                    return role;
                }
            }
            if !low {
                if prev == "fidget" && active {
                    return prev;
                }
                if now - self.idle_since > 13. && clips.contains_key("fidget") {
                    self.idle_since = now;
                    return "fidget";
                }
            }
        }
        role
    }
    pub(super) fn rotate(
        &mut self,
        key: &str,
        m: &mut MountedMotion,
        t: f64,
    ) -> Result<(), String> {
        if turn(key) {
            let q = m.sample_local(t, false).map_err(|e| e.to_string())?.joints[0].rotation;
            self.facing = wrap(self.turn_origin - 2. * q.y.atan2(q.w));
        }
        Ok(())
    }
}

// Traverse the neutral rig in component space. Preserve the target's bone
// lengths, helper bones and rest-axis differences. Only pelvis translation
// relative to rest is allowed through. The clip also includes an unrelated
// long free fall and an inverse attach track, both deliberately excluded.
pub(super) struct Vault {
    window: (f64, f64),
    max_offset: f32,
    clip: MountedMotion,
    links: Vec<Option<(usize, Quat)>>,
    parents: Vec<i32>,
    src: Vec<Quat>,
    dst: Vec<Quat>,
    pelvis: usize,
}
fn world_rotations(local: &[JointTrs], parents: &[i32], world: &mut [Quat]) {
    for (i, j) in local.iter().enumerate() {
        world[i] = if i == 0 {
            j.rotation
        } else {
            world[parents[i] as usize] * j.rotation
        };
    }
}
impl Vault {
    pub(super) fn new(clip: MountedMotion, model: &MountedMotion) -> Result<Self, String> {
        Self::remap(clip, model, 1.)
    }
    fn remap(clip: MountedMotion, model: &MountedMotion, minimum: f64) -> Result<Self, String> {
        let mut src = vec![Quat::IDENTITY; clip.parents.len()];
        let mut dst = vec![Quat::IDENTITY; model.parents.len()];
        world_rotations(&clip.rest.joints, &clip.parents, &mut src);
        world_rotations(&model.rest.joints, &model.parents, &mut dst);
        let links: Vec<_> = model
            .joint_names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                clip.joint_names
                    .iter()
                    .position(|s| s.eq_ignore_ascii_case(n))
                    .filter(|&j| i > 0 && j > 0)
                    .map(|j| (j, src[j].inverse() * dst[i]))
            })
            .collect();
        let pelvis = model
            .joint_names
            .iter()
            .position(|n| n.eq_ignore_ascii_case("pelvis"))
            .ok_or("target pelvis")?;
        if links[pelvis].is_none() || links.iter().flatten().count() < 60 || clip.duration < minimum
        {
            return Err("incompatible traversal rig".into());
        }
        Ok(Self {
            window: (0.21, 0.69),
            max_offset: 0.45,
            parents: clip.parents.clone(),
            clip,
            links,
            src,
            dst,
            pelvis,
        })
    }
    pub(super) fn sample(
        &mut self,
        progress: f32,
        model: &MountedMotion,
        out: &mut [JointTrs],
        from: &[JointTrs],
        weight: f32,
    ) -> Result<(), String> {
        let (src, _) = self.links[self.pelvis].unwrap();
        let rest = self.clip.rest.joints[src].translation;
        let t = self.window.0 + self.window.1 * f64::from(progress.clamp(0., 1.));
        let pose = self.clip.sample_local(t, true).map_err(|e| e.to_string())?;
        world_rotations(&pose.joints, &self.parents, &mut self.src);
        for (i, &link) in self.links.iter().enumerate() {
            let mut j = model.rest.joints[i];
            let parent = if i == 0 {
                Quat::IDENTITY
            } else {
                self.dst[model.parents[i] as usize]
            };
            if let Some((source, offset)) = link {
                j.rotation = (parent.inverse() * self.src[source] * offset).normalize();
                if i == self.pelvis {
                    j.translation +=
                        (pose.joints[source].translation - rest).clamp_length_max(self.max_offset)
                }
            }
            self.dst[i] = parent * j.rotation;
            out[i] = blend(from[i], j, weight);
        }
        Ok(())
    }
}

#[test]
fn wheel_releases_once_and_cancels_in_dead_zone() {
    use KeyCode::*;
    let mut wheel = Wheel::default();
    for (index, key) in [KeyW, KeyD, KeyS, KeyA].into_iter().enumerate() {
        wheel.open();
        assert!(wheel.key(key));
        wheel.open();
        assert_eq!(wheel.release(), Some(1 + index as u8));
        assert_eq!(wheel.release(), None);
    }
    wheel.open();
    wheel.cursor([60., 5.], [120, 80]);
    assert_eq!(wheel.release(), Some(1));
    wheel.open();
    wheel.key(Digit2);
    wheel.cursor([60., 40.], [120, 80]);
    assert_eq!(wheel.release(), None);
    wheel.open();
    wheel.key(Digit4);
    wheel.key(Escape);
    assert_eq!(wheel.release(), None);
}
