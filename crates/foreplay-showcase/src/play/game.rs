//! `IslandGame`: the starting playable island (skeleton the integrator grows).
//!
//! An on-foot avatar driven by `foreplay_physics::expedition::Expedition`
//! (walk / sprint / jump / vault / swim) over [`IslandWorld`], a third-person
//! spring-arm camera, a first-person view and a free-fly camera (`V` cycles
//! them), a placeholder capsule body drawn as a [`DynDraw`], and a HUD with
//! mode, speed, stamina and frame rate. Everything steps at a fixed 120 Hz
//! and is deterministic for the scripted runner.

use super::world::IslandWorld;
use super::{DynDraw, Game, HudRect, HudText, OverlayPass, PlayFrame, PlayInput};
use crate::layout::Layout;
use crate::mesh::{mat, Mesh, Paint};
use crate::render::View;
use crate::scene::Scene;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::{AvatarMode, WorldQuery};
use foreplay_physics::expedition::{Expedition, Input as ExpInput, Mode as ExpMode, MovementTuning, RADIUS};
use std::sync::Arc;

pub const DT: f32 = 1.0 / 120.0;

/// Named spawn points: `plaza` (town plaza), `surf_beach`, `harbor`,
/// `lookout`, `falls` (plunge-pool shore), `lake`.
pub const SPAWNS: [&str; 6] = ["plaza", "surf_beach", "harbor", "lookout", "falls", "lake"];

/// Feet position and facing yaw (0 = -Z, positive turns toward +X) for a named spawn.
pub fn spawn_point(lay: &Layout, name: &str) -> Option<(Vec3, f32)> {
    let flat = |v: Vec3| Vec3::new(v.x, 0.0, v.z);
    let (p, look_at) = match name {
        "plaza" => {
            // a third of the way up a radial street (clear of plaza furniture), facing the plaza
            let c = lay.town.plaza;
            match lay.town.radials.get(4).filter(|r| r.len() > 3) {
                Some(r) => (r[r.len() / 3], c),
                None => (c + Vec3::new(0.0, 0.0, lay.town.plaza_radius + 6.0), c),
            }
        }
        "surf_beach" => {
            let sea = Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y);
            // walk inland from the beach centre until the sand is dry
            let mut p = lay.surf_beach;
            for _ in 0..60 {
                if lay.h(p.x, p.z) > 1.0 {
                    break;
                }
                p -= sea;
            }
            (p, p + sea * 10.0)
        }
        "harbor" => (lay.harbor.plaza, lay.harbor.bay_center),
        "lookout" => (lay.lookout, lay.lake_center),
        "falls" => {
            let c = lay.pool_center;
            let mut p = c + Vec3::new(0.0, 0.0, lay.pool_radius + 4.0);
            for _ in 0..40 {
                if lay.h(p.x, p.z) > crate::layout::POOL_LEVEL + 0.3 {
                    break;
                }
                p.z += 1.0;
            }
            (p, c)
        }
        "lake" => {
            let c = lay.lake_center;
            let mut p = c + Vec3::new(70.0, 0.0, 0.0);
            for _ in 0..60 {
                if lay.h(p.x, p.z) > crate::layout::LAKE_LEVEL + 0.3 {
                    break;
                }
                p.x += 1.0;
            }
            (p, c)
        }
        _ => return None,
    };
    let d = flat(look_at - p);
    let yaw = if d.length_squared() > 1e-4 { d.x.atan2(-d.z) } else { 0.0 };
    Some((Vec3::new(p.x, lay.h(p.x, p.z), p.z), yaw))
}

/// Horizontal forward / right for a yaw (0 = -Z, positive toward +X).
pub fn yaw_axes(yaw: f32) -> (Vec3, Vec3) {
    let (s, c) = yaw.sin_cos();
    (Vec3::new(s, 0.0, -c), Vec3::new(c, 0.0, s))
}

fn wrap_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Anti-clipping camera boom: pulls in at once when the terrain blocks it and
/// eases back out. Mirrors `SpringArm::resolve` (foreplay-core/src/camera_rig.rs).
#[derive(Clone, Copy, Debug)]
pub struct SpringArm {
    pub desired_length: f32,
    pub min_length: f32,
    pub probe_radius: f32,
    pub recovery_speed: f32,
    pub current_length: f32,
}

impl Default for SpringArm {
    fn default() -> Self {
        Self { desired_length: 4.2, min_length: 0.6, probe_radius: 0.3, recovery_speed: 6.0, current_length: 4.2 }
    }
}

impl SpringArm {
    pub fn resolve(&mut self, pivot: Vec3, dir: Vec3, dt: f32, raycast: impl Fn(Vec3, Vec3, f32) -> Option<f32>) -> Vec3 {
        let dir = dir.try_normalize().unwrap_or(Vec3::Z);
        let desired = self.desired_length.max(self.min_length);
        let target = match raycast(pivot, dir, desired + self.probe_radius) {
            Some(hit) => (hit - self.probe_radius).clamp(self.min_length, desired),
            None => desired,
        };
        if target <= self.current_length {
            self.current_length = target;
        } else {
            let a = 1.0 - (-self.recovery_speed * dt.max(0.0)).exp();
            self.current_length += (target - self.current_length) * a;
        }
        pivot + dir * self.current_length
    }
}

/// Distance along `dir` from `o` to the terrain (0.25 m march, bisection refine).
pub fn terrain_ray(w: &impl WorldQuery, o: Vec3, dir: Vec3, max: f32) -> Option<f32> {
    let clear = |p: Vec3| p.y - w.height(p.x, p.z) - 0.15;
    if clear(o) <= 0.0 {
        return Some(0.0);
    }
    let step = 0.25;
    let mut t = 0.0;
    while t < max {
        let t1 = (t + step).min(max);
        if clear(o + dir * t1) <= 0.0 {
            let (mut a, mut b) = (t, t1);
            for _ in 0..8 {
                let m = 0.5 * (a + b);
                if clear(o + dir * m) <= 0.0 {
                    b = m;
                } else {
                    a = m;
                }
            }
            return Some(a);
        }
        t = t1;
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Third,
    First,
    Free,
}

/// Placeholder body: a jacketed capsule, a head and a dark visor that shows
/// the facing (-Z in model space). Feet at the origin.
pub fn capsule_body() -> Mesh {
    let mut m = Mesh::new();
    let jacket = Paint::new(mat::FABRIC, [0.10, 0.30, 0.42]);
    let skin = Paint::new(mat::PLASTER, [0.86, 0.66, 0.54]);
    let visor = Paint::new(mat::GLOSS_PAINT, [0.03, 0.03, 0.04]);
    // capsule from y = 0.05 to 1.50, radius 0.27: rings on the hemispheres and a straight belly
    let (r, y0, y1) = (0.27f32, 0.05 + 0.27, 1.50 - 0.27);
    let segs = 20usize;
    let mut rings: Vec<(f32, f32)> = Vec::new(); // (y, ring radius)
    for k in 0..=6 {
        let a = -std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_2 * k as f32 / 6.0;
        rings.push((y0 + a.sin() * r, a.cos() * r));
    }
    for k in 0..=6 {
        let a = std::f32::consts::FRAC_PI_2 * k as f32 / 6.0;
        rings.push((y1 + a.sin() * r, a.cos() * r));
    }
    let base = m.vertices.len() as u32;
    for (i, &(y, rr)) in rings.iter().enumerate() {
        let cy = if i <= 6 { y0 } else { y1 };
        for s in 0..=segs {
            let a = std::f32::consts::TAU * s as f32 / segs as f32;
            let p = Vec3::new(a.cos() * rr, y, a.sin() * rr);
            let n = (p - Vec3::new(0.0, cy, 0.0)).normalize_or(Vec3::Y);
            m.vertex(p, n, Vec2::new(s as f32 / segs as f32 * 1.7, y), &jacket);
        }
    }
    let row = segs as u32 + 1;
    for i in 0..rings.len() as u32 - 1 {
        for s in 0..segs as u32 {
            let a = base + i * row + s;
            m.quad_idx(a, a + 1, a + row + 1, a + row);
        }
    }
    // head
    let hc = Vec3::new(0.0, 1.66, 0.0);
    let hb = m.vertices.len() as u32;
    let (hs, hr) = (14u32, 0.13f32);
    for j in 0..=hs {
        let v = std::f32::consts::PI * j as f32 / hs as f32;
        for s in 0..=hs {
            let u = std::f32::consts::TAU * s as f32 / hs as f32;
            let n = Vec3::new(v.sin() * u.cos(), -v.cos(), v.sin() * u.sin());
            m.vertex(hc + n * Vec3::new(hr, hr * 1.18, hr), n, Vec2::new(u, v), &skin);
        }
    }
    for j in 0..hs {
        for s in 0..hs {
            let a = hb + j * (hs + 1) + s;
            m.quad_idx(a, a + 1, a + hs + 2, a + hs + 1);
        }
    }
    // visor and a chest stripe, both facing -Z
    m.cuboid(Mat4::from_translation(Vec3::new(0.0, 1.68, -0.105)), Vec3::new(0.09, 0.035, 0.04), &visor);
    m.cuboid(Mat4::from_translation(Vec3::new(0.0, 1.18, -0.255)), Vec3::new(0.16, 0.035, 0.03), &Paint::new(mat::GLOSS_PAINT, [0.95, 0.55, 0.08]));
    m
}

/// The island skeleton game.
pub struct IslandGame {
    scene: Arc<Scene>,
    pub avatar: Expedition,
    prev_pos: Vec3,
    prev_facing: f32,
    /// Body facing (rad, 0 = -Z, toward +X positive).
    pub facing: f32,
    /// Camera yaw / pitch (rad); the avatar moves relative to the camera yaw.
    pub cam_yaw: f32,
    pub cam_pitch: f32,
    pub view_mode: ViewMode,
    free_pos: Vec3,
    prev_free_pos: Vec3,
    arm: SpringArm,
    pivot: Option<Vec3>,
    fov: f32,
    last_frame_t: Option<f32>,
    prev_input: PlayInput,
    body: Arc<Mesh>,
    stats: Option<(f32, f32, f32)>,
    pub ticks: u64,
    sprinting: bool,
}

impl IslandGame {
    /// Start at a named spawn (see [`SPAWNS`]); unknown names fall back to the plaza.
    pub fn new(scene: Arc<Scene>, spawn: &str) -> Self {
        let (pos, yaw) = spawn_point(&scene.layout, spawn).or_else(|| spawn_point(&scene.layout, "plaza")).unwrap_or((Vec3::new(0.0, 30.0, 0.0), 0.0));
        let mut avatar = Expedition::new(pos);
        avatar.yaw = yaw;
        Self {
            scene,
            avatar,
            prev_pos: pos,
            prev_facing: yaw,
            facing: yaw,
            cam_yaw: yaw,
            cam_pitch: -0.18,
            view_mode: ViewMode::Third,
            free_pos: pos + Vec3::new(0.0, 3.0, 0.0),
            prev_free_pos: pos + Vec3::new(0.0, 3.0, 0.0),
            arm: SpringArm::default(),
            pivot: None,
            fov: 68.0,
            last_frame_t: None,
            prev_input: PlayInput::default(),
            body: Arc::new(capsule_body()),
            stats: None,
            ticks: 0,
            sprinting: false,
        }
    }

    pub fn layout(&self) -> &Layout {
        &self.scene.layout
    }

    /// What the body is doing, for the HUD and animation.
    pub fn avatar_mode(&self) -> AvatarMode {
        match self.avatar.mode {
            ExpMode::Swimming => AvatarMode::Swim,
            ExpMode::Airborne | ExpMode::Vaulting => AvatarMode::Air,
            _ if self.sprinting => AvatarMode::Sprint,
            _ => AvatarMode::Walk,
        }
    }

    fn step_free(&mut self, input: &PlayInput) {
        self.prev_free_pos = self.free_pos;
        let (f, r) = yaw_axes(self.cam_yaw);
        let (sp, cp) = self.cam_pitch.sin_cos();
        let fwd = f * cp + Vec3::Y * sp;
        let mut v = fwd * input.mv.y + r * input.mv.x;
        if input.jump {
            v.y += 1.0;
        }
        if input.crouch {
            v.y -= 1.0;
        }
        let speed = if input.sprint { 60.0 } else { 14.0 };
        self.free_pos += v.clamp_length_max(1.0) * speed * DT;
        let ground = self.scene.layout.h(self.free_pos.x, self.free_pos.z).max(0.0);
        self.free_pos.y = self.free_pos.y.max(ground + 0.5);
    }

    fn step_avatar(&mut self, input: &PlayInput, t: f32) {
        let world = IslandWorld::new(&self.scene.layout);
        let p = self.avatar.position;
        let (f, r) = yaw_axes(self.cam_yaw);
        let wish = (r * input.mv.x + f * input.mv.y).clamp_length_max(1.0);
        let jump_edge = input.jump && !self.prev_input.jump;
        // vault only toward a real obstacle; otherwise jump
        let vault = jump_edge && {
            let dir = wish.try_normalize().unwrap_or(yaw_axes(self.facing).0);
            let ahead = p + dir * 0.85;
            let rise = world.height(ahead.x, ahead.z) - p.y;
            (0.45..2.4).contains(&rise) || world.blocked(ahead + Vec3::Y * 0.5, RADIUS)
        };
        self.avatar.yaw = self.facing;
        let water = world.water(p.x, p.z, t).map(|w| w.height);
        let exp_in = ExpInput {
            movement: Vec3::new(wish.x, if input.jump { 1.0 } else if input.crouch { -1.0 } else { 0.0 }, wish.z),
            look: Vec2::ZERO,
            sprint: input.sprint,
            jump: jump_edge && !vault,
            hop: false,
            vault,
            toggle_mount: false,
            toggle_view: false,
            water,
        };
        let tuning = MovementTuning { walk: 4.2, sprint: 7.6, acceleration: 34.0 };
        let rep = self.avatar.step_tuned(exp_in, tuning, |x, z| world.height(x, z), |q, rad| world.blocked(q, rad));
        self.sprinting = rep.sprinting;
        // turn the body toward travel (fast when moving, toward the camera in first person)
        let v = Vec2::new(self.avatar.velocity.x, self.avatar.velocity.z);
        let target = if self.view_mode == ViewMode::First {
            Some(self.cam_yaw)
        } else if v.length() > 0.4 {
            Some(v.x.atan2(-v.y))
        } else {
            None
        };
        if let Some(tg) = target {
            let d = wrap_pi(tg - self.facing);
            let rate = if self.avatar.mode == ExpMode::Grounded { 11.0 } else { 4.0 };
            self.facing = wrap_pi(self.facing + d.clamp(-rate * DT, rate * DT));
        }
    }

    fn hud(&self, frame_time: f32) -> (Vec<HudText>, Vec<HudRect>) {
        let white = [1.0, 1.0, 1.0, 0.95];
        let dim = [0.85, 0.9, 0.95, 0.75];
        let v = self.avatar.velocity;
        let speed = if self.view_mode == ViewMode::Free { (self.free_pos - self.prev_free_pos).length() / DT } else { Vec2::new(v.x, v.z).length() };
        let mode = match self.view_mode {
            ViewMode::Free => "FREE CAMERA",
            _ => match self.avatar_mode() {
                AvatarMode::Swim => "SWIMMING",
                AvatarMode::Air => "AIRBORNE",
                AvatarMode::Sprint => "SPRINT",
                _ => "ON FOOT",
            },
        };
        let fps = match self.stats {
            Some((fps, ms, scale)) => format!("{fps:.0} fps  {ms:.1} ms  res {:.0}%", scale * 100.0),
            None => format!("scripted  t {frame_time:.2}s"),
        };
        let p = if self.view_mode == ViewMode::Free { self.free_pos } else { self.avatar.position };
        let mut texts = vec![
            HudText { pos: Vec2::new(0.025, 0.035), size_px: 26.0, rgba: white, text: mode.to_string() },
            HudText { pos: Vec2::new(0.025, 0.085), size_px: 20.0, rgba: white, text: format!("{:.0} km/h", speed * 3.6) },
            HudText { pos: Vec2::new(0.025, 0.125), size_px: 14.0, rgba: dim, text: format!("x {:.0}  y {:.1}  z {:.0}", p.x, p.y, p.z) },
            HudText { pos: Vec2::new(0.025, 0.93), size_px: 14.0, rgba: dim, text: "WASD move  Shift sprint  Space jump  V view  Esc cursor".into() },
        ];
        texts.push(HudText { pos: Vec2::new(0.025, 0.19), size_px: 14.0, rgba: dim, text: fps });
        let mut rects = Vec::new();
        if self.view_mode != ViewMode::Free {
            // stamina bar
            let s = (self.avatar.stamina / 100.0).clamp(0.0, 1.0);
            rects.push(HudRect { pos: Vec2::new(0.025, 0.165), size: Vec2::new(0.16, 0.012), rgba: [0.0, 0.0, 0.0, 0.45] });
            rects.push(HudRect { pos: Vec2::new(0.027, 0.1675), size: Vec2::new(0.156 * s, 0.007), rgba: if s < 0.25 { [0.95, 0.35, 0.2, 0.9] } else { [0.35, 0.85, 0.95, 0.9] } });
        }
        if self.view_mode == ViewMode::First {
            // crosshair: dark outline under a white cross (sizes in screen fractions at 16:9)
            for (c, g) in [([0.0, 0.0, 0.0, 0.55], 0.0012), ([1.0, 1.0, 1.0, 0.9], 0.0)] {
                rects.push(HudRect { pos: Vec2::new(0.5 - 0.0075 - g, 0.5 - 0.0018 - g * 1.78), size: Vec2::new(0.015 + 2.0 * g, 0.0036 + g * 3.56), rgba: c });
                rects.push(HudRect { pos: Vec2::new(0.5 - 0.001 - g, 0.5 - 0.0134 - g * 1.78), size: Vec2::new(0.002 + 2.0 * g, 0.0268 + g * 3.56), rgba: c });
            }
        }
        (texts, rects)
    }
}

impl Game for IslandGame {
    fn step_120hz(&mut self, input: &PlayInput, t: f32) {
        self.ticks += 1;
        self.cam_yaw = wrap_pi(self.cam_yaw + input.look.x);
        self.cam_pitch = (self.cam_pitch + input.look.y).clamp(-1.25, 1.2);
        if input.toggle_view && !self.prev_input.toggle_view {
            self.view_mode = match self.view_mode {
                ViewMode::Third => ViewMode::First,
                ViewMode::First => {
                    self.free_pos = self.avatar.position + Vec3::Y * 1.7;
                    self.prev_free_pos = self.free_pos;
                    ViewMode::Free
                }
                ViewMode::Free => ViewMode::Third,
            };
        }
        self.prev_pos = self.avatar.position;
        self.prev_facing = self.facing;
        if self.view_mode == ViewMode::Free {
            self.step_free(input);
        } else {
            self.step_avatar(input, t);
        }
        self.prev_input = *input;
    }

    fn frame(&mut self, alpha: f32, t: f32) -> PlayFrame {
        let dt = self.last_frame_t.map(|l| (t - l).clamp(0.0, 0.25)).unwrap_or(0.0);
        self.last_frame_t = Some(t);
        let a = alpha.clamp(0.0, 1.0);
        let feet = self.prev_pos.lerp(self.avatar.position, a);
        let facing = self.prev_facing + wrap_pi(self.facing - self.prev_facing) * a;
        let (fwd_flat, _) = yaw_axes(self.cam_yaw);
        let (sp, cp) = self.cam_pitch.sin_cos();
        let look = fwd_flat * cp + Vec3::Y * sp;
        let lay = &self.scene.layout;
        let world = IslandWorld::new(lay);
        let speed = Vec2::new(self.avatar.velocity.x, self.avatar.velocity.z).length();
        let (eye, target, fov_goal) = match self.view_mode {
            ViewMode::Free => {
                let e = self.prev_free_pos.lerp(self.free_pos, a);
                (e, e + look, 70.0)
            }
            ViewMode::First => {
                let e = feet + Vec3::Y * 1.64;
                (e + look * 0.12, e + look, 74.0)
            }
            ViewMode::Third => {
                // pivot over the right shoulder, vertically smoothed so steps and landings do not jolt
                let (_, right) = yaw_axes(self.cam_yaw);
                let goal = feet + Vec3::Y * 1.55 + right * 0.38;
                let pv = match self.pivot {
                    Some(p) => {
                        let k = 1.0 - (-14.0 * dt).exp();
                        let ky = 1.0 - (-7.0 * dt).exp();
                        Vec3::new(p.x + (goal.x - p.x) * k.max(0.5), p.y + (goal.y - p.y) * ky, p.z + (goal.z - p.z) * k.max(0.5))
                    }
                    None => goal,
                };
                self.pivot = Some(pv);
                let e = self.arm.resolve(pv, -look, dt, |o, d, m| terrain_ray(&world, o, d, m));
                (e, pv + look * 2.0, if self.sprinting { 76.0 } else { 68.0 } + speed.min(10.0) * 0.3)
            }
        };
        self.fov += (fov_goal - self.fov) * (1.0 - (-5.0 * dt).exp());
        if dt == 0.0 {
            self.fov = fov_goal;
        }
        let ground = lay.h(eye.x, eye.z).max(0.0);
        let shadow_radius = (140.0 + (eye.y - ground).max(0.0) * 1.5).min(760.0);
        let focus = if self.view_mode == ViewMode::Free { eye + look * 30.0 } else { feet };
        let view = View { name: "play".into(), eye, target, fov_deg: self.fov, time: t, shadow_center: Vec3::new(focus.x, focus.y.max(0.0), focus.z), shadow_radius, exposure: 0.78 };
        let mut draws = Vec::new();
        if self.view_mode == ViewMode::Third || self.view_mode == ViewMode::Free {
            // lean into acceleration a little so the capsule reads as moving
            let lean = (speed / 8.0).min(1.0) * 0.12;
            let model = Mat4::from_translation(feet) * Mat4::from_quat(Quat::from_rotation_y(-facing) * Quat::from_rotation_x(-lean));
            draws.push(DynDraw { mesh: self.body.clone(), model });
        }
        let (hud, rects) = self.hud(t);
        PlayFrame { view, draws, hud, rects }
    }

    fn overlays(&mut self) -> Vec<&mut dyn OverlayPass> {
        Vec::new()
    }

    fn frame_stats(&mut self, fps: f32, frame_ms: f32, render_scale: f32) {
        self.stats = Some((fps, frame_ms, render_scale));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    fn scene() -> Arc<Scene> {
        static S: OnceLock<Arc<Scene>> = OnceLock::new();
        S.get_or_init(|| Arc::new(Scene::build())).clone()
    }

    fn run(g: &mut IslandGame, secs: f32, input: PlayInput, t: &mut f32) {
        for _ in 0..(secs * 120.0).round() as u32 {
            *t += DT;
            g.step_120hz(&input, *t);
        }
    }

    #[test]
    fn yaw_axes_are_right_handed() {
        let (f, r) = yaw_axes(0.0);
        assert!((f - Vec3::NEG_Z).length() < 1e-6 && (r - Vec3::X).length() < 1e-6);
        let (f, _) = yaw_axes(std::f32::consts::FRAC_PI_2);
        assert!((f - Vec3::X).length() < 1e-6);
    }

    #[test]
    fn spring_arm_pulls_in_then_recovers() {
        let mut a = SpringArm::default();
        let p = a.resolve(Vec3::ZERO, Vec3::Z, DT, |_, _, _| Some(1.5));
        assert!((p.z - 1.2).abs() < 1e-4);
        for _ in 0..240 {
            a.resolve(Vec3::ZERO, Vec3::Z, DT, |_, _, _| None);
        }
        assert!((a.current_length - a.desired_length).abs() < 0.05);
    }

    #[test]
    fn capsule_body_is_closed_and_upright() {
        let m = capsule_body();
        let (lo, hi) = m.bounds();
        assert!(lo.y >= 0.0 && hi.y > 1.7 && hi.y < 1.9);
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
    }

    #[test]
    fn spawns_are_on_dry_land() {
        let s = scene();
        for name in SPAWNS {
            let (p, yaw) = spawn_point(&s.layout, name).expect(name);
            assert!(p.y > 0.0, "{name} spawn under the sea ({p})");
            assert!(yaw.is_finite());
            assert!((p.y - s.layout.h(p.x, p.z)).abs() < 1e-3);
        }
    }

    #[test]
    fn walks_sprints_jumps_deterministically() {
        let s = scene();
        let play = || {
            let mut g = IslandGame::new(s.clone(), "plaza");
            let start = g.avatar.position;
            let mut t = 0.0;
            run(&mut g, 1.5, PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &mut t);
            let walked = (g.avatar.position - start) * Vec3::new(1.0, 0.0, 1.0);
            run(&mut g, 1.0, PlayInput { mv: Vec2::new(0.0, 1.0), sprint: true, ..Default::default() }, &mut t);
            let sprint_v = Vec2::new(g.avatar.velocity.x, g.avatar.velocity.z).length();
            run(&mut g, 1.0 / 120.0, PlayInput { mv: Vec2::new(0.0, 1.0), jump: true, ..Default::default() }, &mut t);
            let mut peak: f32 = 0.0;
            let ground = g.avatar.position.y;
            let mut airborne = false;
            for _ in 0..120 {
                t += DT;
                g.step_120hz(&PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, t);
                peak = peak.max(g.avatar.position.y - ground);
                airborne |= g.avatar.mode == ExpMode::Airborne;
            }
            (walked.length(), sprint_v, peak, airborne, g.avatar.position, g.facing)
        };
        let a = play();
        assert!(a.0 > 3.0, "walked only {} m in 1.5 s", a.0);
        assert!(a.1 > 6.0, "sprint speed {}", a.1);
        assert!(a.3 && a.2 > 0.5, "jump peak {}", a.2);
        let b = play();
        assert_eq!(a.4, b.4, "simulation is not deterministic");
        assert_eq!(a.5, b.5);
    }

    #[test]
    fn view_cycles_and_free_fly_moves() {
        let s = scene();
        let mut g = IslandGame::new(s, "plaza");
        let mut t = 0.0;
        let v = PlayInput { toggle_view: true, ..Default::default() };
        run(&mut g, DT, v, &mut t);
        assert_eq!(g.view_mode, ViewMode::First);
        run(&mut g, DT, PlayInput::default(), &mut t);
        run(&mut g, DT, v, &mut t);
        assert_eq!(g.view_mode, ViewMode::Free);
        let p0 = g.free_pos;
        run(&mut g, 1.0, PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &mut t);
        assert!((g.free_pos - p0).length() > 10.0);
        let f = g.frame(0.5, t);
        assert!(f.draws.len() == 1 && f.view.eye.is_finite());
    }

    #[test]
    fn third_person_camera_stays_above_terrain() {
        let s = scene();
        let mut g = IslandGame::new(s.clone(), "lookout");
        let mut t = 0.0;
        // look steeply down and around: the boom must never sink into the hill
        for k in 0..240 {
            t += DT;
            g.step_120hz(&PlayInput { look: Vec2::new(0.03, if k < 60 { 0.02 } else { -0.02 }), ..Default::default() }, t);
            let f = g.frame(1.0, t);
            let e = f.view.eye;
            assert!(e.y > s.layout.h(e.x, e.z) + 0.05, "camera inside terrain at {e}");
        }
    }
}
