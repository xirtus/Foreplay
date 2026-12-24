// SPDX-License-Identifier: MPL-2.0
//! Non-combat presentation of mounted AI movement and perception. Mirrors
//! the authored Roaming, Looking At Target and Move To Origin inputs from
//! CH_AI_Light_Base and AISenseConfig_Sight + AISenseConfig_Hearing.
//! Local steering uses the campaign floor. No navigation mesh is required.
#[path = "hyper/escort.rs"]
mod escort;
use super::{Campaign, Ground, PlayState};
use bevy_math::{Mat4, Vec3};
use bevy_math::{Quat, Vec4};
use escort::Duty;
pub use escort::LeaderHint;
use foreplay_ir::{IrScene, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Response {
    #[default]
    Follow,
    Wander,
    Retreat,
}
fn arrival() -> f32 {
    0.09
}
fn home_arrival() -> f32 {
    0.12
}

#[derive(serde::Deserialize, Clone, Copy, Debug, Default)]
pub(super) struct Policy {
    #[serde(default)]
    response: Response,
    #[serde(default = "arrival")]
    arrive: f32,
    #[serde(default = "home_arrival")]
    home: f32,
    #[serde(default)]
    flee: f32,
    #[serde(default)]
    pause: f32,
    #[serde(default)]
    escape: f32,
    radius: f32,
    wait: f32,
    follow: f32,
    hold: f32,
    turn: f32,
    step: f32,
    walk: f32,
    run: f32,
    enable: f32,
    #[serde(default = "legacy_agent")]
    agent: f32,
    #[serde(default = "legacy_brake")]
    brake: f32,
    #[serde(default)]
    lose: f32,
    sight: f32,
    hearing: f32,
    fov: f32,
}
// The initial index did not expose these two authored CDO defaults.
fn legacy_agent() -> f32 {
    0.42
}
fn legacy_brake() -> f32 {
    20.
}
impl Policy {
    pub fn valid(self) -> bool {
        [
            self.flee,
            self.pause,
            self.escape,
            self.radius,
            self.wait,
            self.follow,
            self.hold,
            self.turn,
            self.step,
            self.walk,
            self.run,
            self.enable,
            self.sight,
            self.lose,
            self.hearing,
            self.fov,
        ]
        .into_iter()
        .all(|v| (0.0..=250.).contains(&v))
            && (0.01..=2.).contains(&self.home)
            && (0.01..=2.).contains(&self.arrive)
            && (self.response != Response::Retreat
                || ((0.01..=2.).contains(&self.escape) && (1.0..=40.).contains(&self.flee)))
            && (0.1..=1.).contains(&self.agent)
            && (0.1..=100.).contains(&self.brake)
            && self.step <= 1.
            && self.run <= 12.
            && self.walk <= self.run
            && self.fov <= std::f32::consts::PI
    }
}

#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Steering {
    #[serde(skip)]
    cfg: Policy,
    pub position: Vec3,
    pub speed: f32,
    pub travel: f64,
    heading: f32,
    target: Vec3,
    delay: u32,
    sequence: u32,
    attention: u32,
    seen: bool,
    last_sensed: Vec3,
    sample_in: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    duty: Option<Duty>,
    homebound: bool,
    retreat: u32,
    watch: u32,
}
pub(super) trait Terrain {
    fn surface(&self, point: Vec3, step: f32, radius: f32) -> Option<f32>;
    fn clear(&self, from: Vec3, to: Vec3) -> bool;
}
impl Terrain for (&Ground, &PlayState) {
    fn surface(&self, mut p: Vec3, step: f32, radius: f32) -> Option<f32> {
        let y = self.0.floor(p.x, p.z, p.y + step);
        if !y.is_finite() || (y - p.y).abs() > step || y < -45. {
            return None;
        }
        p.y = y;
        (!self.0.blocked(p, radius) && !self.1.building_blocked(p, radius)).then_some(y)
    }
    fn clear(&self, from: Vec3, to: Vec3) -> bool {
        let n = (to.distance(from) / 0.35).ceil().clamp(1., 96.) as i32;
        (1..n).all(|i| {
            !self
                .0
                .obstructed(from.lerp(to, i as f32 / n as f32) + 1.35 * Vec3::Y)
        })
    }
}
fn flat(v: Vec3) -> Vec3 {
    v.with_y(0.)
}
impl Steering {
    fn new(cfg: Policy, m: Mat4) -> Self {
        let position = m.w_axis.truncate();
        Self {
            cfg,
            position,
            speed: 0.,
            travel: 0.,
            heading: 0.,
            target: position,
            delay: 0,
            sequence: 0,
            attention: 0,
            seen: false,
            last_sensed: position,
            sample_in: 0,
            duty: None,
            homebound: false,
            retreat: 0,
            watch: 0,
        }
    }
    pub fn matrix(&self, home: Mat4) -> Mat4 {
        let mut m = Mat4::from_rotation_y(self.heading) * home;
        m.w_axis = self.position.extend(1.);
        m
    }
    pub fn active(&self, player: Vec3) -> bool {
        self.cfg.enable == 0.
            || player.distance_squared(self.position) < self.cfg.enable * self.cfg.enable
    }
    pub fn sleep(&mut self) {
        self.speed = 0.;
        self.attention = 0;
        self.seen = false;
        self.sample_in = 0;
    }
    /// Sample active retreat directly. A remembered stimulus alone is insufficient.
    pub fn retreating(&self) -> bool {
        self.retreat > 0
    }
    pub fn approaching(&self) -> bool {
        self.cfg.response == Response::Follow
            && self.target_player()
            && self.homebound
            && self.target == self.last_sensed
    }
    pub fn target_player(&self) -> bool {
        self.attention > 0
    }
    /// Low discrepancy bearings give each resident a repeatable sample
    /// sequence. Check the destination, then sweep every step while moving.
    fn reachable(
        &mut self,
        terrain: &impl Terrain,
        phase: f64,
        center: Vec3,
        radius: f32,
        stop: f32,
    ) -> Option<Vec3> {
        for _ in 0..8 {
            self.sequence = self.sequence.wrapping_add(1);
            let a =
                (phase * std::f64::consts::TAU + self.sequence as f64 * 2.399963229728653) as f32;
            let (s, c) = a.sin_cos();
            let goal = center + Vec3::new(c, 0., s) * radius * (0.68 + 0.28 * (2. * a).sin());
            if flat(goal - self.position).length() > stop + 0.01
                && terrain
                    .surface(goal, self.cfg.step, self.cfg.agent)
                    .is_some()
            {
                return Some(goal);
            }
        }
        None
    }
    /// One 120 Hz local step. Repeated steering attempts stop at the first
    /// unsupported floor sample, reject ledges and never warp through walls.
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        terrain: &impl Terrain,
        home: Mat4,
        phase: f64,
        player: Vec3,
        loud: bool,
        others: &[Vec3],
        own: usize,
    ) {
        let cfg = self.cfg;
        let origin = home.w_axis.truncate();
        let pos = self.position;
        let facing = flat(self.matrix(home).x_axis.truncate()).normalize_or_zero();
        let to = flat(player - pos);
        self.attention = self.attention.saturating_sub(1);
        let mut detected = false;
        if cfg.response != Response::Wander && self.sample_in == 0 {
            let prior = self.attention != 0;
            let distance = player.distance(pos);
            let view_radius = if self.seen {
                cfg.lose.max(cfg.sight)
            } else {
                cfg.sight
            };
            self.seen = distance < view_radius
                && facing.dot(to.normalize_or_zero()) >= cfg.fov.cos()
                && terrain.clear(pos, player);
            if self.seen || (loud && distance < cfg.hearing) {
                // Do not silently turn the last heard point into continuous
                // line of sight when the player leaves the stimulus volume.
                detected = !prior;
                self.last_sensed = player;
                self.attention = (120. * cfg.wait.max(0.25)) as u32;
            }
            self.sample_in = 14;
        } else {
            self.sample_in = self.sample_in.saturating_sub(1)
        }
        let tracking = cfg.response == Response::Follow
            && self.target_player()
            && flat(self.last_sensed - origin).length() <= cfg.follow;
        let mut goal_speed = cfg.walk;
        let mut stop = cfg.arrive;
        // CH_AI_Flee::OnTargetPerceptionUpdated starts once per acquisition.
        // CH_AI_Light_Base::Fleeing samples a half-distance disc centered
        // one Flee Distance away, then briefly faces the stimulus and roams.
        if cfg.response == Response::Retreat && self.retreat == 0 && detected && self.watch == 0 {
            let away = if to.length_squared() > 0.0001 {
                -to.normalize()
            } else {
                -facing
            };
            let center = pos + away * cfg.flee;
            if let Some(goal) = self.reachable(terrain, phase, center, cfg.flee * 0.5, cfg.escape) {
                self.target = goal;
                self.delay = 0;
                self.retreat = (cfg.flee * 240. / cfg.run.max(0.1)) as u32;
                self.homebound = false;
            }
        }
        if self.retreat != 0 {
            self.retreat -= 1;
            stop = cfg.escape;
            goal_speed = cfg.run;
            if self.retreat == 0 || flat(pos - self.target).length() <= stop + 0.002 {
                self.retreat = 0;
                self.watch = (120. * cfg.pause) as u32;
                self.target = pos;
                self.speed = 0.;
                return;
            }
        } else if self.watch > 0 {
            self.watch -= 1;
            let dir = flat(self.last_sensed - pos).normalize_or_zero();
            self.heading += facing
                .cross(dir)
                .y
                .atan2(facing.dot(dir))
                .clamp(-cfg.turn / 120., cfg.turn / 120.);
            self.speed = 0.;
            return;
        } else if let Some(task) = self.duty {
            match task {
                Duty::Walk => {
                    self.target = player;
                    goal_speed = cfg.run;
                    stop = 1.8;
                }
                Duty::Wait => {
                    self.target = pos;
                    self.speed = 0.;
                    return;
                }
                Duty::Return => {
                    self.target = origin;
                    stop = cfg.home;
                    if flat(pos - origin).length() <= stop + 0.002 {
                        self.duty = None;
                        self.delay = (cfg.wait * 120.) as u32;
                        self.speed = 0.;
                        return;
                    }
                }
            }
        } else if tracking {
            self.homebound = true;
            self.target = self.last_sensed;
            goal_speed = cfg.run;
            stop = cfg.hold.max(1.2);
        } else if self.homebound {
            self.target = origin;
            stop = cfg.home;
            if flat(pos - origin).length() <= stop + 0.002 {
                self.homebound = false;
                self.delay = (cfg.wait * 120.) as u32;
            }
        } else if cfg.radius == 0. || self.delay > 0 {
            self.speed = 0.;
            self.delay = self.delay.saturating_sub(1);
            return;
        } else if flat(self.target - pos).length() <= stop + 0.002 {
            let initial = self.sequence == 0;
            let next = self.reachable(terrain, phase, origin, cfg.radius, stop);
            self.target = next.unwrap_or(pos);
            if !initial || next.is_none() {
                self.delay = (cfg.wait * 120.) as u32;
                self.speed = 0.;
                return;
            }
        }
        let delta = flat(self.target - pos);
        let desired = delta.normalize_or_zero();
        let angle = facing.cross(desired).y.atan2(facing.dot(desired));
        self.heading += angle.clamp(-cfg.turn / 120., cfg.turn / 120.);
        let move_now = delta.length() > stop && angle.abs() < 0.7;
        self.speed = if move_now {
            let remaining = (delta.length() - stop).max(0.);
            let cap = (2. * cfg.brake * remaining).sqrt().min(goal_speed);
            (self.speed + 15. / 120.).min(cap)
        } else {
            0.
        };
        if self.speed <= 0. {
            return;
        }
        let distance = (self.speed / 120.).min(delta.length() - stop + 0.002);
        for offset in [0., 0.65, -0.65, 1.15, -1.15, 1.5, -1.5] {
            let d = Mat4::from_rotation_y(offset).transform_vector3(desired);
            let mut dest = pos + d * distance;
            if (dest.distance_squared(player) < (cfg.agent + 0.33).powi(2)
                && dest.distance_squared(player) < pos.distance_squared(player))
                || others.iter().enumerate().any(|(i, &p)| {
                    i != own
                        && p.distance_squared(dest) < (cfg.agent * 2.).powi(2)
                        && p.distance_squared(pos) > p.distance_squared(dest)
                })
            {
                continue;
            }
            if let Some(y) = terrain.surface(dest, cfg.step, cfg.agent) {
                if self.duty.is_some() && dest.with_y(y).distance(origin) > cfg.follow + 0.25 {
                    continue;
                }
                dest.y = y;
                self.position = dest;
                self.travel += distance as f64;
                return;
            }
        }
        self.speed = 0.;
        if !tracking && !self.homebound {
            self.target = pos;
        }
    }
}

#[derive(serde::Deserialize)]
struct Entry {
    single: Option<u32>,
    #[serde(default)]
    aligned: bool,
    ai: Option<Policy>,
    package: u32,
    export: u32,
    body: u32,
    display: bool,
    position: [f32; 3],
    rotation: [f32; 3],
    scale: [f32; 3],
}
impl Entry {
    fn transform(&self, m: Mat4) -> Mat4 {
        let [pitch, yaw, roll] = self.rotation.map(f32::to_radians);
        let q = Quat::from_rotation_z(yaw)
            * Quat::from_rotation_y(-pitch)
            * Quat::from_rotation_x(-roll);
        let offset =
            Mat4::from_scale_rotation_translation(self.scale.into(), q, self.position.into());
        let b = Mat4::from_cols(-Vec4::Z * 0.01, Vec4::X * 0.01, Vec4::Y * 0.01, Vec4::W);
        b * m * offset * b.inverse()
    }
}

#[derive(Debug)]
pub struct Binding {
    pub id: NodeId,
    pub actor: Mat4,
    pub phase: f64,
    pub body: u32,
    pub single: Option<u32>,
    pub display: bool,
    pub steering: Option<Steering>,
}
pub fn placements(archive: &Path, scene: &IrScene) -> Result<Vec<Binding>, String> {
    let file = archive.join("motion/residents.json");
    if !file.try_exists().map_err(|e| e.to_string())? {
        return Ok(vec![]);
    }
    let file = file.canonicalize().map_err(|e| e.to_string())?;
    if !file.starts_with(archive.canonicalize().map_err(|e| e.to_string())?) {
        return Err("resident mount escaped archive".into());
    }
    let records: Vec<Entry> =
        serde_json::from_slice(&super::super::bounded(&file, 4 * 1024 * 1024)?)
            .map_err(|e| e.to_string())?;
    let mut ids = BTreeMap::new();
    for entry in records {
        if ids.insert((entry.package, entry.export), entry).is_some() {
            return Err("Duplicate resident index".into());
        }
    }

    let mut people = vec![];
    for (&id, node) in &scene.nodes {
        let get = |key: &str| match node.properties.get(key) {
            Some(IrValue::I64(i)) => u32::try_from(*i).ok(),
            _ => None,
        };
        if matches!(node.properties.get("hidden"), Some(IrValue::Bool(true))) {
            continue;
        }
        let (Some(package), Some(export)) = (get("package_id"), get("export_id")) else {
            continue;
        };
        let Some(entry) = ids.get(&(package, export)) else {
            continue;
        };
        let Some(IrValue::Array(items)) = node.properties.get("world_cm") else {
            continue;
        };
        if items.len() != 16 || people.len() >= 2048 {
            return Err("resident transform or capacity".into());
        }
        let mut matrix = [0.; 16];
        for (dst, item) in matrix.iter_mut().zip(items) {
            let IrValue::F64(v) = item else {
                return Err("invalid resident matrix".into());
            };
            *dst = *v as f32;
        }
        let actor = entry.transform(Mat4::from_cols_array(&matrix));
        if !actor.is_finite() || actor.determinant().abs() < 1e-8 {
            return Err("invalid resident transform".into());
        }

        let phase = export.wrapping_mul(0x9e3779b9) ^ package;
        if entry.ai.is_some_and(|cfg| !cfg.valid()) {
            return Err("invalid resident policy".into());
        }
        people.push(Binding {
            id,
            actor,
            phase: if entry.aligned {
                0.
            } else {
                f64::from(phase) / f64::from(u32::MAX)
            },
            body: entry.body,
            single: entry.single,
            display: entry.display,
            steering: entry.ai.map(|p| Steering::new(p, actor)),
        });
    }
    Ok(people)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn component_transform() {
        let cfg = Entry {
            single: None,
            aligned: false,
            ai: None,
            package: 1,
            export: 2,
            body: 3,
            display: false,
            position: [0., 0., -90.],
            rotation: [0., -90., 0.],
            scale: [1.; 3],
        };
        let world = Mat4::from_translation(Vec3::new(500., 25., 90.));
        let actor = cfg.transform(world);
        assert!(actor.w_axis.truncate().distance(Vec3::new(0.25, 0., -5.)) < 1e-5);
        assert!(actor.x_axis.truncate().distance(Vec3::NEG_Z) < 1e-5);
    }
    struct Floor;
    impl Terrain for Floor {
        fn surface(&self, p: Vec3, _: f32, _: f32) -> Option<f32> {
            (p.x <= 0.8 && p.z >= -1.2).then_some(0.)
        }
        fn clear(&self, _: Vec3, to: Vec3) -> bool {
            to.x <= 0.8
        }
    }
    fn cfg() -> Policy {
        Policy {
            arrive: 0.5,
            home: 0.25,
            flee: 20.,
            escape: 0.5,
            pause: 1.,
            response: Response::Follow,
            radius: 1.2,
            wait: 2.,
            follow: 15.,
            hold: 1.2,
            turn: 12.,
            step: 0.5,
            walk: 2.,
            run: 5.,
            enable: 25.,
            agent: 0.42,
            brake: 20.,
            lose: 17.5,
            sight: 17.5,
            hearing: 20.,
            fov: 70f32.to_radians(),
        }
    }

    #[test]
    fn sight_or_sound_starts_a_single_retreat_then_resumes_roam() {
        struct Open;
        impl Terrain for Open {
            fn surface(&self, _: Vec3, _: f32, _: f32) -> Option<f32> {
                Some(0.)
            }
            fn clear(&self, _: Vec3, _: Vec3) -> bool {
                true
            }
        }
        for (player, loud) in [(Vec3::X * 3., false), (-Vec3::X * 3., true)] {
            let mut s = Steering::new(
                Policy {
                    response: Response::Retreat,
                    ..cfg()
                },
                Mat4::IDENTITY,
            );
            s.delay = 120;
            s.advance(&Open, Mat4::IDENTITY, 0., player, loud, &[], 0);
            assert!(s.retreat > 0 && s.target.distance(-player.normalize() * 20.) <= 10.);
            let goal = s.target;
            for _ in 0..960 {
                s.advance(&Open, Mat4::IDENTITY, 0., player, false, &[], 0);
                if s.watch != 0 {
                    break;
                }
            }
            assert_eq!(s.watch, 120);
            assert!(s.position.distance(goal) < 0.51 && s.position.distance(player) > 10.);
            let stopped = s.position;
            for _ in 0..120 {
                s.advance(&Open, Mat4::IDENTITY, 0., player, false, &[], 0);
            }
            assert_eq!(stopped, s.position);
            s.advance(&Open, Mat4::IDENTITY, 0., player, false, &[], 0);
            assert!(s.target.length() <= 1.2);
        }
    }
    #[test]
    #[ignore = "requires private Hyper mount"]
    fn mounted_roam_commitment() -> Result<(), String> {
        let path = std::path::PathBuf::from(
            std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?,
        );
        let project = crate::hyper::Project::mount(&path)?;
        let mut c = Campaign::open(&path, &project, project.showcase, None)?;
        let mut roles = [0; 3];
        let mut start = None;
        for (&key, (_, home, _, a)) in &c.residents.actors {
            let n = &c.world.scene.nodes[&key].properties;
            let IrValue::I64(export) = n["export_id"] else {
                unreachable!()
            };
            match a.cfg.response {
                Response::Wander => {
                    roles[0] += 1;
                    assert_eq!(a.cfg.radius, 1.2);
                }
                Response::Follow => roles[1] += 1,
                Response::Retreat => {
                    roles[2] += 1;
                    assert_eq!((a.cfg.flee, a.cfg.pause, a.cfg.escape), (20., 1., 0.5));
                    let mut s = *a;
                    let p = s.position + home.x_axis.truncate().normalize() * 2.;
                    s.advance(&(&c.floor, &c.play), *home, 0., p, true, &[], 0);
                    eprintln!(
                        "resident {export} home {:?} sensed {} retreat {} dest {:?}",
                        a.position, s.attention, s.retreat, s.target
                    );
                    assert_eq!(s.attention > 0, export == 82);
                    if export == 82 {
                        start = Some(a.position);
                        assert!(s.retreat > 0);
                    } else {
                        assert_eq!((export, s.retreat), (83, 0));
                    }
                }
            }
        }
        assert_eq!(roles, [12, 10, 2]);
        c.join_near(start.unwrap(), 0.)?;
        for _ in 0..420 {
            c.step(Default::default())?
        }
        let snapshot = c.residents.snapshot();
        let travel = snapshot.iter().map(|(_, a)| a.travel).sum::<f64>();
        eprintln!("mounted total motion {travel}");
        assert!(travel > 0.1);
        let replay = c.verify_replay(&c.export_replay()?)?;
        let sample = |c: &Campaign| serde_json::to_vec(&c.residents.snapshot()).unwrap();
        assert_eq!(sample(&c), sample(&replay));
        let mut invalid = snapshot.clone();
        invalid[0].1.position = Vec3::splat(999999.);
        assert!(c.residents.hydrate(invalid, c.tick).is_err());
        let mut invalid = snapshot.clone();
        invalid[1].0 = invalid[0].0;
        assert!(c.residents.hydrate(invalid, c.tick).is_err());
        let slot = foreplay_platform::save_slot::SaveSlot::in_directory(
            std::env::temp_dir().join(format!("fp-npc-{}", std::process::id())),
            "actor",
        )
        .unwrap();
        c.save_to(&slot, None)?;
        let (mut fresh, used_backup) = c.load(&slot)?;
        assert!(!used_backup && sample(&c) == sample(&fresh));
        for _ in 0..540 {
            c.step(Default::default())?;
            fresh.step(Default::default())?;
        }
        assert_eq!(sample(&c), sample(&fresh));
        Ok(())
    }
    #[test]
    fn occlusion_and_hearing_reset_and_rollback() {
        let mut a = Steering::new(cfg(), Mat4::IDENTITY);
        let mut snapshots = vec![];
        for _ in 0..2 {
            assert!(!a.active(30. * Vec3::X));
            let mut b = vec![];
            for tick in 0..3600 {
                a.advance(
                    &Floor,
                    Mat4::IDENTITY,
                    0.5,
                    Vec3::X * 3.,
                    (16..110).contains(&tick),
                    &[],
                    0,
                );
                if tick == 0 {
                    assert!(!a.target_player())
                }
                if tick == 60 {
                    assert!(a.target_player())
                }
                assert!(a.position.x <= 0.8 && a.position.z >= -1.2);
                b.push((a.position, a.heading, a.travel));
            }
            assert!(a.travel > 3.);
            snapshots.push(b);
            a = Steering::new(cfg(), Mat4::IDENTITY)
        }
        assert_eq!(snapshots[0], snapshots[1]);
    }

    #[test]
    fn occlusion_retains_last_sound_and_suspension_forgets() {
        let mut a = Steering::new(cfg(), Mat4::IDENTITY);
        for t in 0..90 {
            let player = if t == 0 {
                Vec3::X * 3.
            } else {
                Vec3::new(6., 0., -4.)
            };
            a.advance(&Floor, Mat4::IDENTITY, 0., player, t == 0, &[], 0);
            assert_eq!(a.target, Vec3::X * 3.);
            assert!(a.target_player());
        }
        a.sleep();
        assert!(!a.target_player());
        a.advance(
            &Floor,
            Mat4::IDENTITY,
            0.,
            Vec3::new(4., 0., -3.),
            false,
            &[],
            0,
        );
        assert_eq!(a.target, Vec3::ZERO);
    }
    #[test]
    fn brakes_to_hold_then_returns_to_home_without_cutting_through_neighbour() {
        struct Ground;
        impl Terrain for Ground {
            fn surface(&self, _: Vec3, _: f32, r: f32) -> Option<f32> {
                assert_eq!(r, 0.42);
                Some(0.)
            }
            fn clear(&self, _: Vec3, _: Vec3) -> bool {
                true
            }
        }
        let c = Policy {
            radius: 0.,
            ..cfg()
        };
        let mut a = Steering::new(c, Mat4::IDENTITY);
        let obstacle = Vec3::new(1.8, 0., 0.61);
        let mut peak = 0f32;
        for i in 0..900 {
            a.advance(
                &Ground,
                Mat4::IDENTITY,
                0.,
                if i < 300 { Vec3::X * 5. } else { Vec3::Z * 24. },
                false,
                &[obstacle],
                1,
            );
            peak = peak.max(a.speed);
            assert!(a.position.distance(obstacle) >= c.agent * 2.);
            if i == 299 {
                assert!((a.position.distance(Vec3::X * 5.) - c.hold).abs() < 0.1)
            }
        }
        assert!(peak > 3. && a.position.length() < 0.26);
    }
}

// One authoritative local simulation per campaign, even in headless replay.
// The room protocol only shares hero and world events. These bystanders cannot
// grant rewards, own combat state, obstruct the player or arbitrate pickups.
#[derive(Debug)]
pub(super) struct Population {
    actors: BTreeMap<NodeId, (usize, Mat4, f64, Steering)>,
    centers: Vec<Vec3>,
    leaders: Vec<NodeId>,
}
pub(super) type Snapshot = Vec<(NodeId, Steering)>;
impl Population {
    pub fn load(dir: &Path, scene: &IrScene) -> Result<Self, String> {
        let entries = placements(dir, scene)?;
        let centers = entries.iter().map(|b| b.actor.w_axis.truncate()).collect();
        let actors = entries
            .into_iter()
            .enumerate()
            .filter_map(|(i, b)| Some((b.id, (i, b.actor, b.phase, b.steering?))))
            .collect();
        Ok(Self {
            actors,
            centers,
            leaders: Self::leaders(scene),
        })
    }
    pub fn tick(&mut self, floor: &Ground, play: &PlayState, player: Vec3, loud: bool) {
        for (i, home, phase, ai) in self.actors.values_mut() {
            if ai.duty.is_some() || ai.active(player) {
                ai.advance(
                    &(floor, play),
                    *home,
                    *phase,
                    player,
                    loud,
                    &self.centers,
                    *i,
                );
                self.centers[*i] = ai.position;
            } else {
                ai.sleep()
            }
        }
    }
    pub fn snapshot(&self) -> Snapshot {
        self.actors.iter().map(|(&k, v)| (k, v.3)).collect()
    }
    /// Only used to hydrate a fresh, disposable candidate. Rebind all policy
    /// fields and model transforms from the current IR, never from a save.
    pub fn hydrate(&mut self, state: Snapshot, tick: u32) -> Result<(), String> {
        if state.len() != self.actors.len() {
            return Err("resident count mismatch".into());
        }
        for ((&id, (i, home, _, ai)), (key, mut s)) in self.actors.iter_mut().zip(state) {
            let origin = home.w_axis.truncate();
            let c = ai.cfg;
            if key != id
                || ![s.position, s.target, s.last_sensed]
                    .into_iter()
                    .all(|p| p.is_finite() && p.distance(origin) <= 512.)
                || !(0.0..=c.run).contains(&s.speed)
                || !s.heading.is_finite()
                || s.heading.abs() > tick as f32 * 2.1 + 0.01
                || !(0.0..=f64::from(tick) * 0.11).contains(&s.travel)
                || s.sample_in > 14
                || s.attention > (120. * c.wait.max(0.25)) as u32
                || s.delay > (120. * c.wait) as u32
                || s.watch > (120. * c.pause) as u32
                || (s.watch > 0 && (c.response != Response::Retreat || s.retreat > 0))
                || (s.retreat > 0
                    && (c.response != Response::Retreat
                        || s.retreat > (c.flee * 240. / c.run.max(0.1)) as u32))
            {
                return Err("invalid resident state".into());
            }
            s.cfg = c;
            *ai = s;
            self.centers[*i] = s.position;
        }
        Ok(())
    }
}
impl Campaign {
    /// Snapshot for the visual pass. Calling more often cannot affect motion.
    pub fn resident(&self, id: NodeId) -> Option<Steering> {
        self.residents.actors.get(&id).map(|v| v.3)
    }
}
