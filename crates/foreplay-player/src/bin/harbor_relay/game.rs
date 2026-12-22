// SPDX-License-Identifier: MPL-2.0
//! Non-contact sport using the measured control-point scoring, camera probe
//! layout, ability dispatch and movement tuning. See lyra-starter-game/objectives.md.
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_core::{
    city_lanes::{Agent, Lane, Network, Role},
    control_points::{Dash, EXPERIENCE, Mobility, Outcome, Probe, Profile, Round, Rules},
    experience::{CameraModeView, InputTriggerPhase as Phase},
    experience_switch::ExperienceSwitch,
};
use foreplay_ir::{IrScene, IrValue};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};
use winit::keyboard::KeyCode::{self, *};
pub fn private_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/lyra-starter-game/gameplay")
}
pub const RANGE: f32 = 2.35;
pub const LIMIT: Vec2 = Vec2::new(16.8, 14.3);
pub const NAMES: [&str; 3] = ["Arcade", "Beacon", "Canal"];
#[derive(Clone, Copy)]
pub struct Wall {
    pub p: Vec3,
    pub half: Vec3,
}
impl Wall {
    // Slab intersection against the radius-expanded volume. Test only
    // nonparallel axes, never relying on infinity times zero.
    fn sweep(self, p: Vec3, v: Vec3, margin: Vec3) -> Option<f32> {
        let d = p - self.p;
        let size = self.half + margin;
        let (mut enter, mut leave) = (0f32, 1f32);
        for i in 0..3 {
            if v[i].abs() < 1e-6 {
                if d[i].abs() >= size[i] {
                    return None;
                }
            } else {
                let a = (-size[i] - d[i]) / v[i];
                let b = (size[i] - d[i]) / v[i];
                enter = enter.max(a.min(b));
                leave = leave.min(a.max(b));
                if enter >= leave {
                    return None;
                }
            }
        }
        Some(enter)
    }
}
#[derive(Clone)]
pub struct Kit {
    pub profile: Profile,
    pub walls: Vec<Wall>,
    pub points: [Vec2; 3],
    pub start: Vec2,
    pub players: usize,
    pub trace: bool,
    pub golden: bool,
    pub mounted: bool,
    pub traffic: Network,
}
pub fn xyz(v: Vec2, y: f32) -> Vec3 {
    vec3(v.x, y, v.y)
}
impl Kit {
    pub fn load(path: Option<&Path>, crowded: bool) -> Result<Self, String> {
        let profile = if let Some(p) = path {
            if std::fs::metadata(p)
                .map_err(|e| format!("{}: {e}", p.display()))?
                .len()
                > 1024
            {
                return Err("Oversized objectives".into());
            }
            Profile::from_bytes(&std::fs::read(p).map_err(|e| e.to_string())?)?
        } else {
            Profile::new(Rules {
                capture_ticks: 180,
                score_ticks: 60,
                award: 1,
                small_limit: 5,
                targets: [45, 60],
                root_ticks: 12,
                ability_ticks: 24,
                cooldown_ticks: 66,
                dash_speed: 16.,
                levels: [1, 1],
                probes: [0., 23., -23.]
                    .map(|yaw_deg| Probe {
                        pitch_deg: 0.,
                        yaw_deg,
                        radius_m: 0.16,
                        world_weight: 0.62,
                        pawn_weight: 0.38,
                        skip_frames: if yaw_deg == 0. { 0 } else { 2 },
                    })
                    .into(),
            })?
        };
        let scene = IrScene::from_fscn_str(include_str!(
            "../../../../../templates/harbor-relay/harbor-relay.fscn"
        ))
        .map_err(|e| e.to_string())?;
        let prop = |node: &str, property: &str| match scene
            .nodes
            .values()
            .find(|n| n.name == node)
            .and_then(|n| n.properties.get(property))
        {
            Some(IrValue::Vec3(v)) if v.iter().all(|x| x.is_finite()) => Ok(Vec3::from(*v)),
            _ => Err(format!("Missing {node}.{property}")),
        };
        let at = |name: &str| -> Result<Vec2, String> {
            let p = prop(name, "position")?;
            Ok(vec2(p.x, p.z))
        };
        let mut walls = Vec::new();
        for n in scene
            .nodes
            .values()
            .filter(|n| n.groups.iter().any(|g| g == "barrier"))
        {
            let p = prop(&n.name, "position")?;
            let half = prop(&n.name, "size")? * 0.5;
            if half.min_element() <= 0. {
                return Err("Nonpositive barrier extent".into());
            }
            walls.push(Wall { p, half });
        }
        if walls.len() < 3 {
            return Err("Missing plaza barriers".into());
        }
        let points = [at(NAMES[0])?, at(NAMES[1])?, at(NAMES[2])?];
        let loop_lane = |id, role, x: f32, z: f32, speed| {
            Lane::new(
                id,
                role,
                vec![
                    vec3(-x, 0., z),
                    vec3(x, 0., z),
                    vec3(x, 0., -z),
                    vec3(-x, 0., -z),
                    vec3(-x, 0., z),
                ],
                speed,
                vec![id],
            )
        };
        let traffic = Network::new(vec![
            loop_lane(1, Role::Vehicle, 21.1, 18.6, 6.7),
            loop_lane(2, Role::Pedestrian, 18.55, 15.94, 1.35),
        ])?;
        Ok(Self {
            profile,
            walls,
            points,
            start: at("Start")?,
            players: if crowded { 8 } else { 4 },
            trace: false,
            golden: false,
            mounted: path.is_some(),
            traffic,
        })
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
        self.held.contains(&k) || self.tap.contains(&k)
    }
    fn axis(&self, k: KeyCode, other: KeyCode) -> f32 {
        f32::from(self.active(k)) - f32::from(self.active(other))
    }
}
#[derive(Default)]
struct Wish {
    dir: Vec2,
    run: bool,
    dash: bool,
    jump: bool,
    crouch: bool,
    look: bool,
}
pub struct Runner {
    pub p: Vec2,
    pub y: f32,
    pub yaw: f32,
    pub pace: f32,
    pub team: usize,
    pub crouched: bool,
    pub ability: Mobility,
    down: [bool; 6],
    vy: f32,
    started: bool,
}
impl Runner {
    fn move_step(
        &mut self,
        k: &Kit,
        switch: &mut ExperienceSwitch,
        w: Wish,
    ) -> Result<CameraModeView, String> {
        let down = [w.dir != Vec2::ZERO, w.run, w.dash, w.jump, w.crouch, w.look];
        let actions = ["move", "run", "dash", "jump", "crouch", "stick"];
        let fresh = std::array::from_fn::<_, 6, _>(|i| {
            (
                actions[i],
                if !down[i] {
                    Phase::Released
                } else if self.down[i] {
                    Phase::Held
                } else {
                    Phase::Pressed
                },
            )
        });
        self.down = down;
        let motion = self.ability.tick(switch, &fresh, false, xyz(w.dir, 0.))?;
        let frame = motion.frame;
        let active = |key: &str| {
            frame
                .routed
                .iter()
                .any(|r| r.source_action == key && r.phase != Phase::Released)
        };
        self.crouched = active("crouch");
        if frame.activate.iter().any(|a| a == "jump") && self.vy == 0. && !self.crouched {
            self.vy = 6.6
        }
        self.started = motion.dash == Dash::Started;
        let speed = if self.crouched {
            2.3
        } else if active("run") {
            6.4
        } else {
            4.4
        };
        let delta = if motion.displacement != Vec3::ZERO {
            vec2(motion.displacement.x, motion.displacement.z)
        } else if active("move") {
            w.dir * (speed / 60.)
        } else {
            Vec2::ZERO
        };
        let before = self.p;
        let h = if self.crouched { 1.22 } else { 1.8 };
        for v in [vec2(delta.x, 0.), vec2(0., delta.y)] {
            if v == Vec2::ZERO {
                continue;
            }
            let t = k
                .walls
                .iter()
                .filter_map(|wall| {
                    wall.sweep(
                        xyz(self.p, self.y + h * 0.5),
                        xyz(v, 0.),
                        vec3(0.29, h * 0.5 - 0.001, 0.29),
                    )
                })
                .fold(1f32, f32::min);
            self.p =
                (self.p + v * if t < 1. { (t - 0.001).max(0.) } else { 1. }).clamp(-LIMIT, LIMIT);
        }
        let mut floor = 0f32;
        for wall in &k.walls {
            let d = (xyz(self.p, 0.) - wall.p).abs();
            if d.x < wall.half.x + 0.29 && d.z < wall.half.z + 0.29 {
                floor = floor.max(wall.p.y + wall.half.y)
            }
        }
        self.vy -= 17. / 60.;
        self.y += self.vy / 60.;
        if self.y <= floor {
            self.y = floor;
            self.vy = 0.
        }
        self.pace = (self.p - before).length() * 60.;
        if self.pace > 0.001 {
            self.yaw = (-delta.x).atan2(-delta.y);
        }
        Ok(frame.camera)
    }
}
pub struct Game {
    pub k: Kit,
    pub pos: Vec2,
    pub ticks: u32,
    pub keys: Keys,
    pub bots: Vec<Runner>,
    pub round: Round,
    pub cars: Vec<Agent>,
    pub arm: f32,
    pub camera: CameraModeView,
    pub eye: Vec3,
    pub aim: Vec3,
    pub yaw: f32,
    pitch: f32,
    switch: ExperienceSwitch,
    pub orders: usize,
    pub commands: u32,
    pub jumps: u32,
    pub dashes: u32,
    pub probes: u32,
    pub contested: u32,
}
impl Game {
    pub fn new(k: &Kit) -> Result<Self, String> {
        let mut switch = k.profile.experience();
        let mut teams = Vec::new();
        for i in 0..k.players {
            teams.push(switch.join(i as u64 + 1).map_err(|e| e.to_string())? as usize)
        }
        let jobs = switch.begin(EXPERIENCE).map_err(|e| e.to_string())?;
        for job in &jobs {
            switch.complete(job, true);
        }
        if !switch
            .commit(jobs.first().ok_or("No loads")?.generation)
            .map_err(|e| e.to_string())?
        {
            return Err("Incomplete experience".into());
        }
        let mut bots = Vec::new();
        for (i, team) in teams.into_iter().enumerate() {
            let p = match i {
                0 => k.start,
                1 => vec2(10., 11.),
                2 => vec2(-10., 11.),
                3 => vec2(8., -12.),
                4 => vec2(-15., -10.),
                5 => vec2(15., -10.),
                6 => vec2(-9., -11.),
                _ => vec2(9., -11.),
            };
            let ability = k
                .profile
                .mobility(switch.binding(i as u64 + 1).ok_or("Missing runner")?);
            bots.push(Runner {
                p,
                y: 0.,
                vy: 0.,
                yaw: 0.,
                pace: 0.,
                team,
                ability,
                crouched: false,
                down: [false; 6],
                started: false,
            });
        }
        let round = k.profile.round(3, k.players)?;
        let mut cars = Vec::new();
        for i in 0..8 {
            cars.push(Agent::new(i, 1, 18.5 * i as f32));
        }
        for i in 0..19 {
            cars.push(Agent::new(8 + i, 2, 7. * i as f32));
        }
        let mut g = Self {
            k: k.clone(),
            pos: k.start,
            ticks: 0,
            keys: Keys::default(),
            bots,
            round,
            cars,
            arm: 1.,
            camera: Default::default(),
            eye: Vec3::ZERO,
            aim: Vec3::ZERO,
            yaw: 0.,
            pitch: 0.24,
            switch,
            orders: 0,
            commands: 0,
            jumps: 0,
            dashes: 0,
            probes: 0,
            contested: 0,
        };
        g.trace_camera();
        Ok(g)
    }
    pub fn interrupt(&mut self) {
        self.keys = Keys::default();
    }
    pub fn restart(&mut self) -> Result<(), String> {
        *self = Self::new(&self.k)?;
        Ok(())
    }
    fn trace_camera(&mut self) {
        let forward = Vec2::from_angle(self.yaw).perp() * -1.;
        let p = self.camera.pivot_offset;
        // Keep the lateral shoulder offset on the same side of a wall as
        // the player before evaluating the mounted arm probes.
        let center = xyz(
            self.pos,
            self.bots[0].y + p.y - if self.bots[0].crouched { 0.43 } else { 0. },
        );
        let shoulder = xyz(forward.perp() * p.x + forward * p.z, 0.);
        let fraction = self
            .k
            .walls
            .iter()
            .filter_map(|wall| wall.sweep(center, shoulder, Vec3::splat(0.23)))
            .fold(1f32, f32::min);
        self.aim = center + shoulder * fraction;
        let arm = |pitch: f32, yaw: f32| {
            let a = self.pitch + pitch;
            let v = Vec2::from_angle(self.yaw + yaw).perp();
            xyz(v * a.cos(), a.sin()) * self.camera.arm_length
        };
        let (player, others) = self.bots.split_first_mut().unwrap();
        let limit = player.ability.camera_fraction(|probe| {
            self.probes += 1;
            let v = arm(probe.pitch_deg.to_radians(), probe.yaw_deg.to_radians());
            let r = Vec3::splat(probe.radius_m + 0.065);
            let obstacle = self
                .k
                .walls
                .iter()
                .filter_map(|wall| wall.sweep(self.aim, v, r))
                .map(|t| (t, false));
            let agents = others
                .iter()
                .filter(|a| a.p.distance_squared(player.p) > 0.85)
                .filter_map(|a| {
                    Wall {
                        p: xyz(a.p, a.y + 0.9),
                        half: vec3(0.26, 0.9, 0.26),
                    }
                    .sweep(self.aim, v, r)
                })
                .map(|t| (t, true));
            obstacle.chain(agents).min_by(|a, b| a.0.total_cmp(&b.0))
        });
        self.arm = limit.min(self.arm + 0.05);
        self.eye = self.aim + arm(0., 0.) * self.arm.max(0.02);
    }
    fn assignment(&self, i: usize) -> Vec2 {
        let [left, mid, right] = self.k.points;
        let phase = self.ticks % 1200;
        // Runners patrol their stations, then cross the northern lane. There
        // are no time-based grants. Only physical occupancy affects income.
        let sweep = self.ticks % 2400;
        let dest = match i {
            1 if sweep > 1130 && sweep < 2020 && self.round.points()[2].owner == Some(1) => {
                left + vec2(0.3, 0.73)
            }
            1 => right + vec2(0.52, 0.45),
            2 => self.k.points[self.orders] + vec2(-0.67, 0.39),
            3 if phase < 720 => mid + vec2(1.04, 0.43),
            3 => right + vec2(-1.03, -0.75),
            4 => left + vec2(-1.1, -1.15),
            5 => right + vec2(1.19, -1.1),
            6 if phase > 430 && phase < 1040 => mid + vec2(-1.35, -0.53),
            6 => left + vec2(0.71, -1.12),
            _ if phase > 350 && phase < 850 => mid + vec2(0.78, -1.30),
            _ => right + vec2(-0.19, -1.58),
        };
        if self.bots[i].p.y > -2.6 && (self.bots[i].p.x - dest.x).abs() > 4. {
            return vec2(self.bots[i].p.x, -3.);
        }
        let turn = 0.019 * self.ticks as f32 + i as f32 * 2.1;
        dest + Vec2::from_angle(turn) * if i <= 3 { 0.49 } else { 0.23 }
    }
    pub fn tick(&mut self) -> Result<(), String> {
        if self.keys.tap.contains(&KeyM) {
            self.k.golden = !self.k.golden
        }
        if self.round.outcome() != Outcome::Running {
            self.keys.tap.clear();
            return Ok(());
        }
        for (i, key) in [Digit1, Digit2, Digit3].into_iter().enumerate() {
            if self.keys.tap.contains(&key) && self.orders != i {
                self.orders = i;
                self.commands += 1;
            }
        }
        let orbit = vec2(
            self.keys.axis(ArrowRight, ArrowLeft),
            self.keys.axis(ArrowDown, ArrowUp),
        );
        self.yaw += orbit.x * 0.036;
        self.pitch = (self.pitch + orbit.y * 0.026).clamp(0.09, 1.02);
        if self.keys.tap.contains(&Home) {
            self.yaw = 0.;
            self.pitch = 0.24;
        }
        let dir = Vec2::from_angle(self.yaw).rotate(
            vec2(self.keys.axis(KeyD, KeyA), self.keys.axis(KeyS, KeyW)).normalize_or_zero(),
        );
        let mut presence = [[false; 2]; 3];
        for i in 0..self.bots.len() {
            let w = if i == 0 {
                Wish {
                    dir,
                    run: self.keys.active(ShiftLeft) || self.keys.active(ShiftRight),
                    dash: self.keys.active(KeyE),
                    jump: self.keys.active(Space),
                    crouch: self.keys.active(KeyC),
                    look: orbit != Vec2::ZERO,
                }
            } else {
                let delta = self.assignment(i) - self.bots[i].p;
                Wish {
                    dir: if delta.length() > 0.12 {
                        delta.normalize()
                    } else {
                        Vec2::ZERO
                    },
                    run: delta.length() > 3.,
                    dash: delta.length() > 8. && self.ticks % 180 == i as u32 * 3,
                    ..Default::default()
                }
            };
            let a = &mut self.bots[i];
            let old = a.y;
            let view = a.move_step(&self.k, &mut self.switch, w)?;
            if i == 0 {
                self.pos = a.p;
                self.camera = view;
                self.jumps += u32::from(old == 0. && a.y > 0.);
                self.dashes += u32::from(a.started);
            }
            for (j, point) in self.k.points.iter().enumerate() {
                if a.p.distance_squared(*point) <= RANGE * RANGE && a.y < 1.25 {
                    presence[j][a.team] = true
                }
            }
        }
        self.keys.tap.clear();
        self.trace_camera();
        self.k.traffic.step(&mut self.cars, 1. / 60.)?;
        self.ticks += 1;
        let before = self.round.scores();
        let outcome = self.round.tick(&presence)?;
        self.contested += u32::from(self.round.points().iter().any(|p| p.contested));
        if self.k.trace && (before != self.round.scores() || outcome != Outcome::Running) {
            println!(
                "tick {} score {:?} owners {:?} contested {} arm {:.2} probes {} ally {} calls {} outcome {:?}",
                self.ticks,
                self.round.scores(),
                self.round
                    .points()
                    .iter()
                    .map(|p| p.owner)
                    .collect::<Vec<_>>(),
                self.contested,
                self.arm,
                self.probes,
                NAMES[self.orders],
                self.commands,
                outcome
            );
        }
        Ok(())
    }
}
pub fn verify(
    k: &Kit,
    mut capture: impl FnMut(&str, &Game) -> Result<(), String>,
) -> Result<(), String> {
    let mut g = Game::new(k)?;
    capture("start", &g)?;
    g.keys.edge(KeyW, true);
    g.keys.edge(ShiftLeft, true);
    let mut counted = false;
    let mut contested = false;
    let mut change: Option<usize> = None;
    for tick in 0..12000 {
        g.keys.edge(Space, tick == 35);
        g.keys.edge(KeyE, tick == 70);
        if g.pos.y <= k.points[1].y + 0.65 {
            g.keys.edge(KeyW, false);
        }
        if let Some(start) = change {
            let since = tick - start;
            let leg = (since / 940) % 3;
            let dest = k.points[[2, 0, 1][leg]];
            for (i, key) in [Digit1, Digit2, Digit3].into_iter().enumerate() {
                g.keys.edge(key, i == [1, 2, 0][leg] && since % 940 == 1);
            }
            let d = dest - g.pos;
            g.keys.edge(KeyD, d.x > 0.35);
            g.keys.edge(KeyA, d.x < -0.35);
            g.keys.edge(KeyW, d.y < -0.28);
            g.keys.edge(KeyS, d.y > 0.28);
            if since == 1000 {
                capture("arcade", &g)?;
            }
            if since == 40 {
                capture("crossing", &g)?;
            }
        }
        // Survey east and west from the defended circle. Recenter before
        // leaving, using exactly the same camera inputs as a human player.
        g.keys.edge(ArrowRight, (258..293).contains(&tick));
        g.keys.edge(ArrowLeft, (330..400).contains(&tick));
        g.keys.edge(Home, tick == 446);
        g.tick()?;
        if tick == 300 {
            capture("east", &g)?;
        }
        if tick == 405 {
            capture("west", &g)?;
        }
        if tick == 51 {
            capture("vault", &g)?;
        }
        if tick == 76 {
            capture("dash", &g)?;
        }
        if !contested && g.contested > 0 {
            capture("contest", &g)?;
            contested = true
        }
        if !counted && g.round.points()[1].owner == Some(0) {
            capture("beacon", &g)?;
            counted = true;
            change = Some(tick)
        }
        if g.round.outcome() != Outcome::Running {
            break;
        }
    }
    if g.commands < 2
        || !counted
        || !contested
        || g.jumps != 1
        || g.dashes != 1
        || g.round.outcome() != Outcome::Winner(0)
    {
        return Err(format!(
            "Route failed {:?} at {:?}, score {:?}, {} contests, {} jumps, {} dashes",
            g.round.outcome(),
            g.pos,
            g.round.scores(),
            g.contested,
            g.jumps,
            g.dashes
        ));
    }
    capture("finish", &g)?;
    println!(
        "{} runners, {} ticks, score {:?}, {} contested ticks, {} camera probes",
        g.bots.len(),
        g.ticks,
        g.round.scores(),
        g.contested,
        g.probes
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn play(p: Option<&Path>) {
        for crowded in [false, true] {
            let k = Kit::load(p, crowded).unwrap();
            if p.is_some() {
                assert_eq!(k.profile.rules().probes.len(), 7);
                assert_eq!(
                    k.profile.round(3, k.players).unwrap().target(),
                    if crowded { 150 } else { 125 }
                );
            }
            let mut expected = Vec::new();
            verify(&k, |name, g| {
                expected.push((
                    name.to_owned(),
                    g.ticks,
                    g.round.scores(),
                    g.pos,
                    g.yaw,
                    g.probes,
                ));
                Ok(())
            })
            .unwrap();
            let mut alt = k.clone();
            alt.golden = true;
            let mut actual = Vec::new();
            verify(&alt, |name, g| {
                actual.push((
                    name.to_owned(),
                    g.ticks,
                    g.round.scores(),
                    g.pos,
                    g.yaw,
                    g.probes,
                ));
                Ok(())
            })
            .unwrap();
            assert_eq!(actual, expected);
            let mut g = Game::new(&k).unwrap();
            for _ in 0..12000 {
                g.tick().unwrap();
                if g.round.outcome() != Outcome::Running {
                    break;
                }
            }
            assert_eq!(
                g.round.outcome(),
                Outcome::Winner(1),
                "idle {:?}",
                g.round.scores()
            );
        }
    }
    #[test]
    fn public_routes() {
        play(None)
    }
    #[test]
    #[ignore = "requires local Lyra numeric objectives"]
    fn mounted_routes() {
        play(Some(&private_dir().join("objectives.bin")))
    }
    #[test]
    fn arm_sweep_and_cadence() {
        let mut g = Game::new(&Kit::load(None, false).unwrap()).unwrap();
        let baseline = g.probes;
        g.tick().unwrap();
        assert_eq!(
            g.probes,
            baseline + 1,
            "secondary probes honor skip interval"
        );
        g.bots[0].p = vec2(-5., -1.36);
        g.pos = g.bots[0].p;
        g.trace_camera();
        assert!(g.eye.z < -0.5 && g.arm < 0.3);
        g.bots[0].p = vec2(-6.44, 1.);
        g.pos = g.bots[0].p;
        g.trace_camera();
        assert!(g.aim.x < -6.1 && g.eye.x < -6.1);
        g.pos = vec2(0., 8.);
        g.bots[0].p = g.pos;
        for _ in 0..24 {
            g.trace_camera()
        }
        assert_eq!(g.arm, 1.);
        g.bots[1].p = vec2(0.45, 9.2);
        g.trace_camera();
        assert!(g.arm < 0.4);
    }
    #[test]
    fn orders_change_occupancy_and_restart_is_clean() {
        let mut g = Game::new(&Kit::load(None, false).unwrap()).unwrap();
        g.keys.edge(Digit3, true);
        g.keys.edge(Digit3, false);
        for _ in 0..520 {
            g.tick().unwrap();
        }
        assert_eq!(g.commands, 1);
        assert!(g.round.points()[2].contested);
        assert_eq!(g.round.points()[0].owner, None);
        g.keys.edge(KeyM, true);
        g.tick().unwrap();
        g.restart().unwrap();
        assert!(g.k.golden && g.keys.held.is_empty());
        assert_eq!((g.commands, g.ticks, g.round.scores()), (0, 0, [0; 2]));
    }
    #[test]
    fn cannot_dash_through_bench() {
        let mut g = Game::new(&Kit::load(None, false).unwrap()).unwrap();
        g.keys.edge(KeyW, true);
        for t in 0..160 {
            g.keys.edge(KeyE, t == 65);
            g.tick().unwrap();
        }
        assert!((5.63..5.65).contains(&g.pos.y));
        assert_eq!(g.dashes, 1);
    }
}
