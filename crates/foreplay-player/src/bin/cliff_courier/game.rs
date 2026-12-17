// SPDX-License-Identifier: MPL-2.0
//! Kinematic courier through an IR course. Every displacement uses the live
//! Rapier query world, including support checks at both ladder landings.
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_core::ladder::{Climber, End, Ladder, Phase, Profile};
use foreplay_ir::{IrScene, IrValue};
use foreplay_physics::{
    rapier_backend::{BodyType, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D},
    traversal::{Crossing, TraversalAgent, TraversalPlan},
};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};
use winit::keyboard::KeyCode::{self, *};
#[path = "profile.rs"]
mod profile;
use profile::Gait;
pub fn private_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/voyager-fps/gameplay")
}
const DT: f32 = 1. / 60.;
pub const NAMES: [&str; 8] = [
    "Mooring", "Sort", "Terrace", "Sluice", "Base", "Beacon", "Base", "Porter",
];
#[derive(Clone)]
pub struct Block {
    pub id: foreplay_ir::NodeId,
    pub p: Vec3,
    pub size: Vec3,
    pub name: String,
}
#[derive(Clone)]
pub struct Kit {
    pub mounted: bool,
    pub trace: bool,
    pub golden: bool,
    pub profile: Profile,
    pub gait: Gait,
    pub course: Vec<Block>,
    pub goals: [Vec3; 8],
    pub start: Vec3,
    pub ladder: Ladder,
    pub actor: TraversalAgent,
    drain: f32,
    recovery: f32,
}
impl Kit {
    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        let (gait, profile) = Gait::load(path)?;
        let scene = IrScene::from_fscn_str(include_str!(
            "../../../../../templates/cliff-courier/cliff-courier.fscn"
        ))
        .map_err(|e| e.to_string())?;
        let prop = |name: &str, key: &str| {
            scene
                .nodes
                .values()
                .find(|n| n.name == name)
                .and_then(|n| n.properties.get(key))
        };
        let vector = |name: &str, key: &str| match prop(name, key) {
            Some(IrValue::Vec3(v)) if v.iter().all(|x| x.is_finite()) => Ok(Vec3::from(*v)),
            _ => Err(format!("Missing {name}.{key}")),
        };
        let scalar = |name: &str, key: &str| match prop(name, key) {
            Some(IrValue::F64(v)) if (0.1..=60.).contains(v) => Ok(*v as f32),
            _ => Err(format!("Missing {name}.{key}")),
        };
        let mut course = Vec::new();
        for n in scene
            .nodes
            .values()
            .filter(|n| n.class_name == "StaticBody3D")
        {
            let size = vector(&n.name, "size")?;
            if size.min_element() < 0.05 {
                return Err("Invalid platform".into());
            }
            course.push(Block {
                id: n.id,
                name: n.name.clone(),
                size,
                p: vector(&n.name, "position")?,
            });
        }
        let mut goals = [Vec3::ZERO; 8];
        for (dest, name) in goals.iter_mut().zip(NAMES) {
            *dest = vector(name, "position")?
        }
        for i in 0..3 {
            let box_ = course
                .iter()
                .find(|b| b.name == NAMES[i])
                .ok_or("Missing obstacle")?;
            goals[i] += box_.size * vec3(0., 0.5, 0.5);
        }
        let ladder = Ladder {
            id: 1,
            base: goals[4],
            outward: Vec3::Z,
            height: goals[5].y - goals[4].y,
        };
        let actor = TraversalAgent {
            radius: scalar("Courier", "capsule_radius")?,
            height: scalar("Courier", "capsule_height")?,
            ..Default::default()
        };
        Ok(Self {
            mounted: path.is_some(),
            trace: false,
            golden: false,
            gait,
            profile,
            course,
            actor,
            ladder,
            goals,
            start: vector("Courier", "position")?,
            drain: 1. / scalar("Post", "endurance_s")?,
            recovery: 1. / scalar("Post", "recovery_s")?,
        })
    }
    pub fn world(&self) -> Result<RapierSpace3D, String> {
        let mut w = RapierSpace3D::new();
        for item in &self.course {
            w.add_rigid_body(
                item.id,
                &RigidBodyConfig3D {
                    position: item.p,
                    body_type: BodyType::Fixed,
                    ..Default::default()
                },
            );
            w.add_collider(
                item.id,
                ShapeConfig3D::Cuboid {
                    half_extents: item.size * 0.5,
                },
                0.,
                0.5,
                1,
                1,
            )
            .ok_or("Invalid collider")?;
        }
        w.step(DT);
        Ok(w)
    }
}
#[derive(Default)]
pub struct Keys {
    held: BTreeSet<KeyCode>,
    tap: BTreeSet<KeyCode>,
}
impl Keys {
    pub fn edge(&mut self, k: KeyCode, down: bool) {
        if down {
            if self.held.insert(k) {
                self.tap.insert(k);
            }
        } else {
            self.held.remove(&k);
        }
    }
    fn active(&self, k: KeyCode) -> bool {
        self.tap.contains(&k) || self.held.contains(&k)
    }
    fn axis(&self, a: KeyCode, b: KeyCode) -> f32 {
        f32::from(self.active(a)) - f32::from(self.active(b))
    }
}
#[derive(Clone, Copy)]
pub struct Step {
    pub plan: TraversalPlan,
    pub age: u16,
    pub length: u16,
    start: Vec3,
}
pub struct Game {
    pub k: Kit,
    pub pos: Vec2,
    pub feet: Vec3,
    pub ticks: u32,
    pub keys: Keys,
    pub next: usize,
    pub endurance: f32,
    pub tired: bool,
    pub low: bool,
    pub grounded: bool,
    pub velocity: Vec3,
    pub yaw: f32,
    pub climb: Option<Climber>,
    pub step: Option<Step>,
    pub slide: bool,
    pub view: [f32; 2],
    pub strides: f32,
    pub stamps: u16,
    pub highest: f32,
    pub hint: &'static str,
    pub until: u32,
    world: RapierSpace3D,
    rest: u16,
    entry: Vec3,
    checkpoint: Vec3,
}
fn sweep(w: &RapierSpace3D, a: Vec3, b: Vec3, h: f32, r: f32) -> f32 {
    let shape = ShapeConfig3D::CapsuleY {
        radius: r,
        half_height: h * 0.5 - r - 0.012,
    }
    .to_shared_shape();
    w.direct_state()
        .cast_motion(&shape, a + Vec3::Y * (h * 0.5), b - a, 1, &[])
        .0
}
fn supported(w: &RapierSpace3D, p: Vec3, r: f32) -> bool {
    [Vec3::ZERO, Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z]
        .iter()
        .all(|offset| {
            let base = p + offset * r * 0.79;
            w.direct_state()
                .intersect_ray(base + Vec3::Y * 0.09, base - Vec3::Y * 0.11, 1, &[])
                .is_some_and(|hit| hit.normal.y > 0.8)
        })
}
impl Game {
    pub fn new(k: &Kit) -> Result<Self, String> {
        let world = k.world()?;
        if !supported(&world, k.start, k.actor.radius) {
            return Err("Missing start".into());
        }
        Ok(Self {
            k: k.clone(),
            world,
            pos: vec2(k.start.x, k.start.z),
            feet: k.start,
            ticks: 0,
            keys: Keys::default(),
            next: 0,
            endurance: 1.,
            tired: false,
            low: false,
            grounded: true,
            velocity: Vec3::ZERO,
            yaw: 0.,
            climb: None,
            step: None,
            slide: false,
            view: [0., 12.],
            strides: 0.,
            stamps: 0,
            highest: k.start.y,
            hint: "",
            until: 0,
            rest: 0,
            entry: k.start,
            checkpoint: k.start,
        })
    }
    pub fn restart(&mut self) -> Result<(), String> {
        *self = Self::new(&self.k)?;
        Ok(())
    }
    pub fn interrupt(&mut self) {
        self.keys = Keys::default()
    }
    pub fn done(&self) -> bool {
        self.next == 8
    }
    pub fn height(&self) -> f32 {
        if self.low {
            self.k.gait.crouch
        } else {
            self.k.actor.height
        }
    }
    pub fn target(&self) -> Vec3 {
        let mut dest = self.k.goals[self.next.min(7)];
        if self.next == 6 {
            dest.y += self.k.ladder.height;
            dest.z -= self.k.profile.landing_depth;
        }
        dest
    }
    pub fn ready(&self) -> bool {
        if self.done() {
            return false;
        }
        let d = self.target() - self.feet;
        if self.next < 3 {
            (-1.18..=-0.28).contains(&d.z)
        } else if self.next == 4 || self.next == 6 {
            d.x.abs() < 1.1 && d.z.abs() < 1.5 && d.y.abs() < 0.1
        } else {
            d.length() < 1.5
        }
    }
    fn advance(&mut self) {
        self.checkpoint = self.feet;
        self.next += 1;
        if self.k.trace {
            println!(
                "step {} at {} feet {:?} endurance {:.3}",
                self.next, self.ticks, self.feet, self.endurance
            );
        }
    }
    fn message(&mut self, s: &'static str) {
        self.until = self.ticks + 88;
        self.hint = s;
    }
    fn spend(&mut self, n: f32) {
        self.endurance = (self.endurance - n).max(0.);
        if self.endurance <= 0.001 {
            self.tired = true
        }
        self.rest = 32;
    }
    fn walking(&mut self) -> Result<(), String> {
        let use_key = self.keys.tap.contains(&KeyE);
        let jump = self.keys.tap.contains(&Space);
        let shift = self.keys.active(ShiftLeft) || self.keys.active(ShiftRight);
        let control = self.keys.active(ControlLeft) || self.keys.active(KeyC);
        let up = Vec3::Y * (self.k.actor.height - self.k.gait.crouch);
        self.low = control
            || self.low
                && sweep(
                    &self.world,
                    self.feet,
                    self.feet + up,
                    self.k.gait.crouch,
                    self.k.actor.radius,
                ) < 1.;
        if self.grounded && !self.low && (jump || use_key) && self.next < 3 {
            if let Some(plan) = self.k.actor.plan(&self.world, self.feet, Vec3::NEG_Z) {
                let name = &self
                    .k
                    .course
                    .iter()
                    .find(|b| b.id == plan.obstacle)
                    .ok_or("Unknown ledge")?
                    .name;
                if name == NAMES[self.next] {
                    let length = match plan.action {
                        Crossing::Hurdle => 30,
                        Crossing::Vault => 44,
                        Crossing::Mantle => 63,
                    };
                    self.step = Some(Step {
                        plan,
                        age: 0,
                        length,
                        start: self.feet,
                    });
                    self.velocity = Vec3::ZERO;
                    self.yaw = 0.;
                    self.spend(0.08);
                    return Ok(());
                }
            }
            if use_key {
                self.message("Move closer to the marked edge")
            }
        }
        if use_key && self.grounded && self.ready() {
            if self.next == 4 || self.next == 6 {
                if self.low {
                    self.message("Stand before climbing");
                    return Ok(());
                }
                let end = if self.next == 4 {
                    End::Bottom
                } else {
                    End::Top
                };
                let c = Climber::new(self.k.profile, self.k.ladder, end, self.feet)?;
                self.entry = self.feet;
                self.climb = Some(c);
                self.velocity = Vec3::ZERO;
                self.yaw = 0.;
                return Ok(());
            }
            if matches!(self.next, 5 | 7) {
                self.advance();
                self.velocity = Vec3::ZERO;
                return Ok(());
            }
        }
        let wish =
            vec3(self.keys.axis(KeyD, KeyA), 0., self.keys.axis(KeyS, KeyW)).normalize_or_zero();
        let angle = wish.x.abs().atan2(-wish.z).to_degrees();
        let sprint = shift && !self.tired && !self.low && angle < self.k.gait.cone;
        let gait = if self.low {
            3
        } else if sprint {
            2
        } else if self.keys.active(KeyX) {
            0
        } else {
            1
        };
        let speed = self.k.gait.speed(angle, gait);
        let mut horizontal = self.velocity * vec3(1., 0., 1.);
        let acceleration = if wish == Vec3::ZERO {
            self.k.gait.brake
        } else {
            self.k.gait.accel
        };
        horizontal += (wish * speed - horizontal)
            .clamp_length_max(acceleration * DT * if self.grounded { 1. } else { self.k.gait.air });
        if self.grounded && jump && !self.low {
            self.velocity.y = self.k.gait.jump;
            self.grounded = false;
            self.spend(0.09);
        }
        let h = self.height();
        let start = self.feet;
        for mut move_by in [Vec3::X * horizontal.x * DT, Vec3::Z * horizontal.z * DT] {
            let hit = sweep(
                &self.world,
                self.feet,
                self.feet + move_by,
                h,
                self.k.actor.radius,
            );
            if hit < 1. {
                // Preserve enough approach space for the ledge planner on a
                // held forward input, including after running into the wall.
                move_by = move_by.normalize_or_zero() * (move_by.length() * hit - 0.021).max(0.);
            }
            let next = self.feet + move_by;
            // Edge balancing is a template rule. Movement stays on the
            // measured deck until the player starts the next transition.
            if next.x.abs() <= 2.06
                && next.z <= 13.62
                && next.z >= -15.65
                && (!self.grounded || supported(&self.world, next, self.k.actor.radius))
            {
                self.feet = next;
            }
        }
        let planar = self.feet - start;
        self.velocity.x = planar.x / DT;
        self.velocity.z = planar.z / DT;
        if planar.length() > 0.0001 {
            self.yaw = (-planar.x).atan2(-planar.z);
            self.strides += planar.length();
            if sprint {
                self.spend(DT * self.k.drain)
            }
        }
        self.velocity.y -= 9.8 * DT;
        let v = Vec3::Y * self.velocity.y * DT;
        let frac = sweep(
            &self.world,
            self.feet,
            self.feet + v,
            h,
            self.k.actor.radius,
        );
        self.feet += v * frac;
        self.grounded = false;
        if self.velocity.y <= 0.
            && let Some(hit) = self.world.direct_state().intersect_ray(
                self.feet + Vec3::Y * 0.08,
                self.feet - Vec3::Y * 0.095,
                1,
                &[],
            )
            && hit.normal.y > 0.8
        {
            self.feet.y = hit.point.y;
            self.grounded = true;
            self.velocity.y = 0.;
        } else if frac < 1. {
            self.velocity.y = 0.;
        }
        if self.next == 3 && self.feet.z < -4.61 && self.grounded {
            self.advance()
        }
        Ok(())
    }
    pub fn tick(&mut self) -> Result<(), String> {
        if self.keys.tap.contains(&KeyM) {
            self.k.golden = !self.k.golden
        }
        if self.done() {
            self.keys.tap.clear();
            return Ok(());
        }
        self.ticks += 1;
        self.rest = self.rest.saturating_sub(1);
        if self.rest == 0 {
            self.endurance = (self.endurance + DT * self.k.recovery).min(1.);
            if self.endurance > 0.32 {
                self.tired = false;
            }
        }
        self.view[0] += self.keys.axis(ArrowRight, ArrowLeft) * 1.64;
        self.view[1] += self.keys.axis(ArrowDown, ArrowUp) * 1.22;
        if self.keys.tap.contains(&Home) {
            self.view = [0., 12.]
        }
        if let Some(mut c) = self.climb {
            self.view = c
                .view(self.view[0], self.view[1])
                .map_err(|e| format!("view {e:?}"))?;
            let axis = self.keys.axis(KeyW, KeyS);
            let pose = c.tick(Some(self.k.ladder), axis, |a, b, end| {
                sweep(&self.world, a, b, self.k.actor.height, self.k.actor.radius) >= 1.
                    && (end.is_none() || supported(&self.world, b, self.k.actor.radius))
            });
            if let Ok(p) = pose {
                self.feet = p.feet;
                self.slide |= p.phase == Phase::Slide;
                if p.phase == Phase::Up {
                    self.spend(0.00084);
                }
                if let Phase::Done(end) = p.phase {
                    self.climb = None;
                    if matches!((end, self.next), (End::Top, 4) | (End::Bottom, 6)) {
                        self.advance()
                    }
                } else {
                    self.climb = Some(c)
                }
            } else {
                self.climb = None;
                self.feet = self.entry;
                self.message("Blocked ladder. Approach again.");
            }
        } else if let Some(mut s) = self.step {
            let time = s.age as f32 / s.length as f32;
            s.age += 1;
            if let Some(p) = s
                .plan
                .advance(&self.world, time, s.age as f32 / s.length as f32)
            {
                self.feet = p;
                if s.age == s.length {
                    self.step = None;
                    self.stamps |= 1 << self.next;
                    self.advance()
                } else {
                    self.step = Some(s)
                }
            } else {
                self.step = None;
                self.feet = s.start;
                self.message("Path changed. Try again.")
            }
        } else {
            self.view[0] = self.view[0].clamp(-90., 90.);
            self.view[1] = self.view[1].clamp(-16., 48.);
            self.walking()?;
        }
        if self.keys.tap.contains(&Backspace)
            || self.feet.y < -0.3
            || self.climb.is_none()
                && self.step.is_none()
                && (self.next < 3 && self.feet.z < self.target().z
                    || matches!(self.next, 5 | 6) && self.feet.y < self.k.goals[5].y - 0.35
                    || matches!(self.next, 3 | 4 | 7) && self.feet.y < self.k.goals[4].y - 0.35)
        {
            self.step = None;
            self.climb = None;
            self.feet = self.checkpoint;
            self.low = false;
            self.grounded = true;
            self.velocity = Vec3::ZERO;
            self.message("Returned to the last stamped landing");
        }
        self.highest = self.highest.max(self.feet.y);
        self.pos = vec2(self.feet.x, self.feet.z);
        self.keys.tap.clear();
        Ok(())
    }
}

pub fn verify(
    k: &Kit,
    mut capture: impl FnMut(&str, &Game) -> Result<(), String>,
) -> Result<(), String> {
    let mut g = Game::new(k)?;
    capture("start", &g)?;
    let mut seen = BTreeSet::new();
    let mut actions = Vec::new();
    for _ in 0..3000 {
        let goal = g.target();
        let at = g.ready();
        let climb = g.climb.is_some();
        let interacting = g.step.is_none() && !climb && at && g.next != 3;
        let down = match g.next {
            6 => !at || climb,
            7 => g.feet.z < goal.z - 0.2,
            _ => false,
        };
        let up = g.next <= 5 && (climb || !at || g.next == 3);
        for (key, on) in [
            (KeyW, up),
            (KeyS, down),
            (KeyD, g.next == 7 && g.feet.x < goal.x - 0.22),
            (ControlLeft, g.next == 3 && g.feet.z < -1.2),
            (ShiftLeft, g.next < 3),
            (KeyE, interacting && g.next >= 3),
            (Space, interacting && g.next < 3),
        ] {
            g.keys.edge(key, on);
        }
        g.tick()?;
        let stage = if let Some(s) = g.step {
            if s.age == 1 {
                actions.push(s.plan.action)
            }
            if s.age == s.length / 2 {
                Some(["hurdle", "vault", "mantle"][g.next])
            } else {
                None
            }
        } else if let Some(c) = g.climb {
            match c.pose().phase {
                Phase::Up if g.feet.y > 3.4 => Some("climb"),
                Phase::Crest if g.feet.y > 5.7 => Some("crest"),
                Phase::Slide if g.feet.y < 3.54 => Some("slide"),
                _ => None,
            }
        } else if g.low && g.feet.z < -3.4 {
            Some("gate")
        } else if g.next == 6 {
            Some("parcel")
        } else {
            None
        };
        if let Some(key) = stage
            && seen.insert(key)
        {
            capture(key, &g)?;
        }
        if g.done() {
            break;
        }
    }
    if !g.done()
        || g.stamps != 7
        || !g.slide
        || actions != [Crossing::Hurdle, Crossing::Vault, Crossing::Mantle]
    {
        return Err(format!(
            "Route incomplete {} {:?} obstruction {} actions {:?} frames {:?}",
            g.next, g.feet, g.hint, actions, seen
        ));
    }
    capture("finish", &g)?;
    println!(
        "{} ticks, {} stamps, slide {}, elevation {:.2} m",
        g.ticks, g.next, g.slide, g.highest
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original() {
        let mut k = Kit::load(None).unwrap();
        k.trace = true;
        verify(&k, |_, _| Ok(())).unwrap();
    }
    #[test]
    #[ignore = "requires local Voyager numeric profiles"]
    fn mounted() {
        let mut k = Kit::load(Some(&private_dir().join("ladder.bin"))).unwrap();
        k.trace = true;
        verify(&k, |_, _| Ok(())).unwrap();
    }
    fn game() -> Game {
        Game::new(&Kit::load(None).unwrap()).unwrap()
    }
    fn run(g: &mut Game, n: usize) {
        for _ in 0..n {
            g.tick().unwrap()
        }
    }
    fn tap(g: &mut Game, key: KeyCode) {
        g.keys.edge(key, true);
        g.keys.edge(key, false);
        run(g, 1)
    }
    #[test]
    fn held_forward_cannot_bypass_barriers_or_the_ceiling() {
        let mut g = game();
        g.keys.edge(KeyW, true);
        for n in 0..3 {
            run(&mut g, 180);
            assert_eq!(g.next, n);
            assert!(g.ready(), "{n} {:?}", g.feet);
            tap(&mut g, Space);
            assert!(g.step.is_some(), "{n} {:?}", g.feet);
        }
        run(&mut g, 200);
        assert_eq!(g.next, 3);
        assert!(g.feet.z > -3.);
        g.keys.edge(KeyC, true);
        while g.feet.z > -3.5 {
            run(&mut g, 1);
            assert!(g.ticks < 1000);
        }
        g.keys.edge(KeyC, false);
        run(&mut g, 1);
        assert!(g.low);
        run(&mut g, 128);
        assert!(!g.low);
        assert_eq!(g.next, 4);
    }
    #[test]
    fn missing_support_cancels_the_in_flight_stamp() {
        let mut g = game();
        g.keys.edge(KeyW, true);
        run(&mut g, 170);
        let old = g.feet;
        tap(&mut g, KeyE);
        assert!(g.step.is_some());
        run(&mut g, 6);
        assert_ne!(g.feet, old);
        let mut empty = g.k.clone();
        empty.course.clear();
        g.world = empty.world().unwrap();
        run(&mut g, 1);
        assert!(g.step.is_none());
        assert_eq!(g.feet, old);
        assert_eq!(g.stamps, 0);
    }
    #[test]
    fn jump_recovery_sprint_fatigue_and_rest() {
        let mut g = game();
        g.k.drain = 10.;
        g.keys.edge(KeyW, true);
        g.keys.edge(ShiftLeft, true);
        run(&mut g, 18);
        assert!(g.tired);
        g.interrupt();
        run(&mut g, 180);
        assert!(!g.tired);
        assert!(g.endurance > 0.4);
        tap(&mut g, Space);
        run(&mut g, 8);
        assert!(g.feet.y > 0.33);
        tap(&mut g, Backspace);
        assert_eq!(g.feet, g.k.start);
        assert!(g.grounded);
        tap(&mut g, KeyM);
        g.restart().unwrap();
        assert!(g.k.golden);
        assert_eq!(g.ticks, 0);
    }
    #[test]
    #[ignore = "requires local Voyager numeric profiles"]
    fn directional_curve_and_camera_bounds() {
        let k = Kit::load(Some(&private_dir().join("ladder.bin"))).unwrap();
        let m = &k.gait;
        assert_eq!(m.cone, 50.);
        assert_eq!(
            [0., 45., 62.5, 90., 180.].map(|v| m.speed(v, 1)),
            [5., 5., 4.25, 3.5, 3.]
        );
        assert_eq!(m.speed(0., 2), 7.);
        assert_eq!(m.jump, 5.);
        verify(&k, |name, g| {
            if name == "climb" {
                let c = g.climb.unwrap();
                let p = c.pose();
                assert!(p.hands.into_iter().chain(p.boots).all(|v| v.is_finite()));
                assert_eq!(
                    c.view(228., 156.).unwrap(),
                    [k.profile.yaw_limit, k.profile.max_pitch]
                );
            }
            Ok(())
        })
        .unwrap();
    }
}
