// SPDX-License-Identifier: MPL-2.0
//! Windward time trials. Course objects and held inputs come from Foreplay IR.
//! Gate order is along -Z. Replays never supply poses or advance checkpoints.
mod road;
use super::api::*;
use super::{Game, terrain};
use bevy_math::{Vec3, vec3};
use foreplay_ir::{IrNode, IrScene, IrValue};
use foreplay_physics::{
    AerialFlightController, FlightEnvironment, FlightFeelSpec, FlightInput, FlightMode,
    PhysicsWorldState, RaycastVehicle, VehicleInput,
};

const DT: f32 = 1.0 / 120.0;
const STOP_SPEED: f32 = 0.05;
pub(super) const ROAD: &str =
    include_str!("../../../../templates/windward-circuit/windward_circuit.fscn");
pub(super) const SKY: &str = include_str!("../../../../templates/windward-circuit/sky_gates.fscn");

#[derive(Clone, Copy)]
struct Zone {
    p: Vec3,
    size: Vec3,
}

fn vector(node: &IrNode, key: &str) -> Result<Vec3, String> {
    match node.properties.get(key) {
        Some(IrValue::Vec3(v)) if v.iter().all(|n| n.is_finite()) => Ok(Vec3::from(*v)),
        _ => Err(format!("{} needs a finite {key}", node.name)),
    }
}

impl Zone {
    fn read(n: &IrNode) -> Result<Self, String> {
        let size = vector(n, "size")?;
        if size.min_element() <= 0.0 {
            return Err(format!("Invalid size for {}", n.name));
        }
        Ok(Self {
            p: vector(n, "position")?,
            size,
        })
    }
    fn covers(self, p: Vec3) -> bool {
        let d = (p - self.p).abs() * 2.0;
        d.x <= self.size.x && d.z <= self.size.z
    }
    fn block(self, color: u32) -> Item {
        Item::new(Shape::Box, self.p, self.size, color)
    }
}

// [start tick, end tick, signed strength]. Missing channels are released.
fn replay(n: &IrNode, ticks: u64) -> Result<Vec<LabInput>, String> {
    let mut tape = vec![LabInput::default(); ticks as usize];
    for key in ["forward", "right", "lift", "brake"] {
        let Some(value) = n.properties.get(key) else {
            continue;
        };
        let invalid = || format!("Invalid {key} input span in {}", n.name);
        let IrValue::Array(spans) = value else {
            return Err(invalid());
        };
        let mut end = 0.0;
        for span in spans {
            let IrValue::Vec3([a, b, k]) = *span else {
                return Err(invalid());
            };
            if !(a >= end
                && a < b
                && b <= ticks as f32
                && a.fract() == 0.0
                && b.fract() == 0.0
                && k.abs() <= 1.0)
            {
                return Err(invalid());
            }
            for i in &mut tape[a as usize..b as usize] {
                match key {
                    "forward" => i.forward = k,
                    "right" => i.right = k,
                    "lift" => i.lift = k,
                    _ => i.primary = k > 0.0,
                }
            }
            end = b;
        }
    }
    Ok(tape)
}

struct Course {
    ground: Zone,
    spawn: Vec3,
    runway: Option<Zone>,
    finish: Zone,
    gates: Vec<Zone>,
    barriers: Vec<Zone>,
    water: Vec<Zone>,
    tape: Vec<LabInput>,
    passed: usize,
    failed: Option<&'static str>,
    complete: bool,
}

impl Course {
    fn load(source: &str, ticks: u64, flight: bool) -> Result<Self, String> {
        let scene = IrScene::from_fscn_str(source).map_err(|e| e.to_string())?;
        let group = |name: &str| {
            scene
                .nodes
                .values()
                .filter(|n| n.groups.iter().any(|g| g == name))
                .collect::<Vec<_>>()
        };
        let one = |name: &str| match group(name).as_slice() {
            [node] => Ok(*node),
            _ => Err(format!("Expected exactly one {name}")),
        };
        let start = one("start")?;
        let zones = |name: &str| {
            group(name)
                .into_iter()
                .map(Zone::read)
                .collect::<Result<Vec<_>, _>>()
        };
        let mut gates = zones("gate")?;
        gates.sort_by(|a, b| b.p.z.total_cmp(&a.p.z));
        let spawn = vector(start, "position")?;
        let finish = Zone::read(one("finish")?)?;
        if gates.is_empty()
            || gates[0].p.z >= spawn.z
            || gates.last().unwrap().p.z <= finish.p.z
            || gates.windows(2).any(|p| p[0].p.z == p[1].p.z)
        {
            return Err("Gates must be distinct and between start and finish".into());
        }
        Ok(Self {
            ground: Zone::read(one("course")?)?,
            spawn,
            finish,
            runway: if flight {
                Some(Zone::read(one("runway")?)?)
            } else {
                None
            },
            gates,
            barriers: zones("obstacle")?,
            water: zones("wet")?,
            tape: replay(start, ticks)?,
            passed: 0,
            failed: None,
            complete: false,
        })
    }
    fn input(&self, tick: u64) -> LabInput {
        self.tape.get(tick as usize).copied().unwrap_or_default()
    }
    fn done(&self) -> bool {
        self.failed.is_some() || self.complete
    }

    // Road barriers are resolved in Handling::step. Gates test the centre
    // at the swept plane intersection. Only forward crossings count.
    fn advance(&mut self, from: Vec3, to: Vec3) {
        if !self.ground.covers(to) {
            self.failed = Some("Off course");
            return;
        }
        if let Some(g) = self.gates.get(self.passed)
            && from.z >= g.p.z
            && to.z < g.p.z
        {
            let at = from.lerp(to, (from.z - g.p.z) / (from.z - to.z));
            let d = ((at - g.p) * 2.0 / g.size).truncate();
            if (self.runway.is_some() && d.length_squared() <= 1.0)
                || (self.runway.is_none() && d.x.abs() <= 1.0)
            {
                self.passed += 1;
            } else {
                self.failed = Some("Missed gate");
            }
        }
    }
    fn hash(&self, h: u64) -> u64 {
        let mut h = mix(h, self.passed as u32);
        h = mix(h, self.complete as u32);
        self.failed
            .unwrap_or("")
            .bytes()
            .fold(h, |h, c| mix(h, c.into()))
    }

    fn view(
        &self,
        actor: Item,
        objective: &str,
        status: String,
        bars: [(&'static str, f32); 2],
    ) -> LabView {
        let air = self.runway.is_some();
        let mut items = vec![
            actor,
            self.ground.block(if air { 0x558e70 } else { 0x37415a }),
        ];
        if !air {
            items.push(Item::new(
                Shape::Box,
                self.ground.p - Vec3::Y * 0.2,
                self.ground.size + vec3(50., 0., 30.),
                0x4c8969,
            ));
        }
        for wet in &self.water {
            items.push(wet.block(0x306584));
        }
        for b in &self.barriers {
            items.push(b.block(0xf84b2a));
            items.push(Item::new(
                Shape::Box,
                b.p,
                b.size * vec3(1.01, 0.23, 1.01),
                0xffe8ba,
            ));
        }
        for (i, g) in self.gates.iter().enumerate() {
            let color = if i < self.passed {
                0x48d881
            } else if i == self.passed {
                0xffbe23
            } else {
                0x69e4fc
            };
            if air {
                items.push(Item::new(Shape::Ring, g.p, g.size, color));
            } else {
                for sign in [-1., 1.] {
                    items.push(Item::new(
                        Shape::Box,
                        g.p + Vec3::X * sign * g.size.x * 0.5,
                        vec3(0.3, g.size.y, 0.4),
                        color,
                    ));
                }
                items.push(Item::new(
                    Shape::Box,
                    g.p + Vec3::Y * g.size.y * 0.5,
                    vec3(g.size.x, 0.35, 0.4),
                    color,
                ));
            }
        }
        items.push(self.finish.block(if air { 0x36455c } else { 0x199674 }));
        if let Some(r) = self.runway {
            items.push(r.block(0x36455c));
        }
        let lanes = if let Some(r) = self.runway {
            vec![r, self.finish]
        } else {
            vec![self.ground]
        };
        for strip in lanes {
            for sign in [-1., 1.] {
                let edge = strip.p.x + sign * (strip.size.x * 0.5 - 0.45);
                items.push(Item::new(
                    Shape::Box,
                    vec3(edge, 0.055, strip.p.z),
                    vec3(0.24, 0.02, strip.size.z),
                    0xfff2da,
                ));
            }
            for j in 0..(strip.size.z / 8.) as usize {
                let z = strip.p.z + strip.size.z * 0.5 - 4. - 8. * j as f32;
                if air || !self.finish.covers(vec3(self.finish.p.x, 0., z)) {
                    items.push(Item::new(
                        Shape::Box,
                        vec3(strip.p.x, 0.055, z),
                        vec3(0.27, 0.02, 3.5),
                        0xfff2da,
                    ));
                }
            }
        }
        for sign in [-1., 1.] {
            for i in 0..18 {
                let p = self.ground.p
                    + vec3(
                        sign * (self.ground.size.x * 0.5 + 3.),
                        2.6,
                        self.ground.size.z * (0.47 - i as f32 / 18.),
                    );
                items.push(Item::new(Shape::Tree, p, vec3(3., 5., 3.), 0x236f59));
            }
        }
        let direction = actor.rotation * Vec3::NEG_Z;
        let prompt = if self.complete {
            "Course complete"
        } else {
            self.failed.unwrap_or(objective)
        };
        LabView {
            focus: actor.position,
            forward: vec3(direction.x, 0., direction.z).normalize_or(Vec3::NEG_Z),
            distance: if air { 15. } else { 9. },
            items,
            objective: prompt.into(),
            status: format!("Gate {}/{}   {status}", self.passed, self.gates.len()),
            bars,
            completed: self.complete,
            failed: self.failed.is_some(),
        }
    }

    fn verify(&self) -> Result<(), String> {
        if let Some(why) = self.failed {
            return Err(why.into());
        }
        if self.passed != self.gates.len() || !self.complete {
            return Err("Course unfinished".into());
        }
        Ok(())
    }
}

fn mix(h: u64, n: u32) -> u64 {
    (h ^ u64::from(n)).wrapping_mul(0x100000001b3)
}

pub struct Driving {
    track: Course,
    car: RaycastVehicle,
    handling: road::Handling,
    world: PhysicsWorldState,
    peak: f32,
}
impl Driving {
    pub const TICKS: u64 = 1200;
    pub const CONTROLS: &'static str =
        "W/S gas/reverse   A/D steer   Space brake   Shift handbrake";
    pub fn new() -> Result<Self, String> {
        let track = Course::load(ROAD, Self::TICKS, false)?;
        let mut car = RaycastVehicle::new(track.spawn, Default::default());
        car.feel.max_speed = 20.;
        let world = PhysicsWorldState::new();
        road::settle(&mut car, &world);
        Ok(Self {
            track,
            car,
            handling: road::Handling::default(),
            world,
            peak: 0.,
        })
    }
}

impl Trial for Driving {
    fn finished(&self) -> bool {
        self.track.done()
    }

    fn script(&self, tick: u64) -> LabInput {
        self.track.input(tick)
    }
    fn step(&mut self, i: LabInput) {
        if self.track.done() {
            return;
        }
        let old = self.car.position;
        if self.handling.step(
            &mut self.car,
            &self.world,
            i,
            &self.track.water,
            &self.track.barriers,
        ) {
            self.track.failed = Some("Barrier collision");
            return;
        }
        let speed = self.car.linear_velocity.length();
        self.peak = self.peak.max(speed);
        let t = &mut self.track;
        t.advance(old, self.car.position);
        if !t.done()
            && t.passed == t.gates.len()
            && t.finish.covers(self.car.position)
            && self.car.grounded_wheel_count() == 4
            && speed < STOP_SPEED
        {
            t.complete = true;
        }
    }
    fn view(&self) -> LabView {
        let speed = self.car.linear_velocity.length();
        let t = &self.track;
        let target = t.gates.get(t.passed);
        let d = target.unwrap_or(&t.finish).p - self.car.position;
        let nav = if self.handling.impact > 0. {
            format!("Impact {:.1} km/h", self.handling.impact * 3.6)
        } else if t.finish.covers(self.car.position) {
            "Inside stop box".to_string()
        } else {
            format!("Target {:.0} m ahead   X {:+.1} m", -d.z, d.x)
        };
        t.view(
            Item::new(
                Shape::Car,
                self.car.position + self.car.rotation * road::OFFSET,
                road::SIZE,
                0xff6642,
            )
            .rotated(self.car.rotation)
            .with_wheels(
                0.5 * (self.car.wheel_states[0].steer_angle_rad
                    + self.car.wheel_states[1].steer_angle_rad),
                self.car.wheel_states[0].spin_angle_rad * self.car.wheel_configs[0].wheel_radius
                    / (0.39 * 0.9),
            ),
            if target.is_some() {
                "Avoid the barrier and clear each gold gate"
            } else {
                "Brake to a stop in the green box"
            },
            format!("{:.0} km/h   {nav}", speed * 3.6),
            [
                ("Speed", (speed / 21.).min(1.)),
                (
                    if self.handling.wet {
                        "Wet grip"
                    } else {
                        "Grip"
                    },
                    (1. - self.handling.slip) * self.car.grounded_wheel_count() as f32 / 4.,
                ),
            ],
        )
    }
    fn state_hash(&self) -> u64 {
        self.track.hash(mix(
            self.handling.hash(self.car.state_hash()),
            self.peak.to_bits(),
        ))
    }
    fn verify(&self) -> Result<String, String> {
        self.track.verify()?;
        if !self.track.finish.covers(self.car.position)
            || self.car.grounded_wheel_count() != 4
            || self.car.linear_velocity.length() >= STOP_SPEED
        {
            return Err("Incomplete stop".into());
        }
        Ok(format!(
            "{} gates, peak {:.1} km/h, parked at {:.1} m",
            self.track.passed,
            self.peak * 3.6,
            -self.car.position.z
        ))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Roll,
    Air,
    Landing,
}

pub struct Flying {
    track: Course,
    plane: AerialFlightController,
    phase: Phase,
    peak: f32,
    sink: f32,
}

impl Flying {
    pub const TICKS: u64 = 2400;
    pub const CONTROLS: &'static str = "W thrust   E/Q climb/dive   A/D bank   Space wheel brake";
    pub fn new() -> Result<Self, String> {
        let track = Course::load(SKY, Self::TICKS, true)?;
        let plane = AerialFlightController::new(
            track.spawn,
            FlightMode::FixedWing,
            FlightFeelSpec {
                mass_kg: 420.,
                wing_area_m2: 15.,
                max_thrust_n: 2500.,
                supersonic_max_speed_mps: 36.,
                pitch_rate_deg_s: 28.,
                roll_rate_deg_s: 65.,
                ..FlightFeelSpec::modern_rpg_jet()
            },
        );
        Ok(Self {
            track,
            plane,
            phase: Phase::Roll,
            peak: 0.,
            sink: 0.,
        })
    }
    // IR spawn Y is the gear-to-pivot distance, not a constant world floor.
    fn agl(&self) -> f32 {
        let p = self.plane.position;
        p.y - (self.track.spawn.y + terrain::offset(Game::Flying, p.x, p.z))
    }

    // Trim for weight = dynamic pressure * area * lift coefficient. Pilot
    // input commands an attitude offset. The controller still computes all
    // aerodynamic forces and turns, including loss of lift while banking.
    fn fly(&mut self, i: LabInput) {
        let f = &mut self.plane;
        let env = FlightEnvironment::default();
        let speed = f.linear_velocity.length();
        let pressure = 0.5 * env.air_density * f.feel.wing_area_m2 * speed.max(18.).powi(2);
        let trim = (f.feel.mass_kg * 9.81 / pressure - f.feel.cl_0) / f.feel.cl_alpha;
        let target = if speed > 18. && (i.lift > 0. || self.phase == Phase::Air) {
            trim + i.lift * 0.135
        } else {
            0.
        };
        let pitch = (f.rotation * Vec3::NEG_Z).y.clamp(-1., 1.).asin();
        let roll = (f.rotation * Vec3::X).y;
        let grounded = self.phase != Phase::Air;
        let command = FlightInput {
            throttle: if self.phase == Phase::Landing || (i.primary && grounded) {
                0.
            } else {
                i.forward.max(0.)
            },
            pitch: (target - pitch) * 5.,
            roll: ((if grounded { 0. } else { i.right * 0.38 }) + roll) * 4.,
            ..Default::default()
        };
        f.step(DT, &command, &env);
    }
}

impl Trial for Flying {
    fn finished(&self) -> bool {
        self.track.done()
    }

    fn script(&self, tick: u64) -> LabInput {
        self.track.input(tick)
    }
    fn step(&mut self, i: LabInput) {
        if self.track.done() {
            return;
        }
        let old = self.plane.position;
        self.fly(i);
        let t = &mut self.track;
        let f = &mut self.plane;
        t.advance(old, f.position);
        if t.done() {
            return;
        }
        let floor = t.spawn.y + terrain::offset(Game::Flying, f.position.x, f.position.z);
        let altitude = f.position.y - floor;
        self.peak = self.peak.max(altitude);
        if self.phase == Phase::Roll {
            if altitude > 0.6 {
                self.phase = Phase::Air;
            } else if !t.runway.unwrap().covers(f.position) {
                t.failed = Some("Runway overrun");
                return;
            }
        }
        // Gear contact is external to the free-flight integrator. Check the
        // incoming descent and bank *before* removing vertical velocity.
        if altitude <= 0. || self.phase == Phase::Landing {
            let up = terrain::normal(Game::Flying, f.position.x, f.position.z);
            if self.phase == Phase::Air {
                self.sink = (-f.linear_velocity.dot(up)).max(0.);
                if !t.finish.covers(f.position) || t.passed != t.gates.len() {
                    t.failed = Some("Landed off runway");
                    return;
                }
                if self.sink > 3.5 || (f.rotation * Vec3::X).dot(up).abs() > 0.22 {
                    t.failed = Some("Hard landing");
                    return;
                }
                self.phase = Phase::Landing;
            }
            f.position.y = floor;
            // Follow the contact plane without adding horizontal drift at rest.
            let v = &mut f.linear_velocity;
            v.y = -(v.x * up.x + v.z * up.z) / up.y;
            if i.primary {
                let speed = f.linear_velocity.length();
                f.linear_velocity =
                    f.linear_velocity.normalize_or_zero() * (speed - 9. * DT).max(0.);
            }
            if self.phase == Phase::Landing {
                if !t.finish.covers(f.position) {
                    t.failed = Some("Runway overrun");
                } else if f.linear_velocity.length() < STOP_SPEED {
                    t.complete = true;
                }
            }
        }
    }
    fn view(&self) -> LabView {
        let f = &self.plane;
        let speed = f.linear_velocity.length();
        let altitude = self.agl().max(0.);
        let attitude = if altitude <= 0.001 && self.phase != Phase::Air {
            let up = terrain::normal(Game::Flying, f.position.x, f.position.z);
            bevy_math::Quat::from_rotation_arc(Vec3::Y, up) * f.rotation
        } else {
            f.rotation
        };
        let delta = self
            .track
            .gates
            .get(self.track.passed)
            .unwrap_or(&self.track.finish)
            .p
            - f.position;
        let nav = if self.phase == Phase::Landing {
            format!(
                "Strip {:.0}m left",
                self.track.finish.size.z * 0.5 - delta.z
            )
        } else {
            format!("Z {:.0}m X {:+.0}m Y {:+.0}m", -delta.z, delta.x, delta.y)
        };
        let objective = match self.phase {
            Phase::Roll => "Hold W + E to take off before the runway ends",
            Phase::Air if self.track.passed == self.track.gates.len() && altitude < 3. => {
                "Release Q now. Land level below 3.5 m/s sink"
            }
            Phase::Air if self.track.passed == self.track.gates.len() => {
                "Descend with Q. Release at 3 m above the strip"
            }
            Phase::Air if self.track.passed + 1 == self.track.gates.len() && delta.y < -1. => {
                "Q to descend toward the last ring. Aim for 10 m"
            }
            Phase::Air => "Bank toward gold rings, release E/Q to level out",
            Phase::Landing => "Brake to a stop before the runway ends",
        };
        self.track.view(
            Item::new(
                Shape::Glider,
                f.position - attitude * Vec3::Y * 0.15,
                vec3(7., 1.5, 5.),
                0xffdb70,
            )
            .rotated(attitude),
            objective,
            format!(
                "{speed:.0}m/s  AGL {altitude:.1}m  VY {:+.1}m/s  {nav}",
                f.linear_velocity.y
            ),
            [
                ("Speed", (speed / 36.).min(1.)),
                ("Height", (altitude / 20.).clamp(0., 1.)),
            ],
        )
    }
    fn state_hash(&self) -> u64 {
        let f = &self.plane;
        let mut h = mix(0xcbf29ce484222325, self.phase as u32);
        for value in f
            .position
            .to_array()
            .into_iter()
            .chain(f.rotation.to_array())
            .chain(f.linear_velocity.to_array())
            .chain([self.peak, self.sink])
        {
            h = mix(h, value.to_bits());
        }
        self.track.hash(h)
    }
    fn verify(&self) -> Result<String, String> {
        self.track.verify()?;
        if self.phase != Phase::Landing
            || !self.track.finish.covers(self.plane.position)
            || self.sink > 3.5
            || self.plane.linear_velocity.length() >= STOP_SPEED
        {
            return Err("Incomplete landing".into());
        }
        Ok(format!(
            "{} rings, peak {:.1} m AGL, touchdown {:.2} m/s sink, stopped at {:.1} m",
            self.track.passed, self.peak, self.sink, -self.plane.position.z
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn repeat<T: Trial>(mut a: T, mut b: T, ticks: u64) {
        for t in 0..ticks {
            a.step(a.script(t));
            b.step(b.script(t));
            assert_eq!(a.state_hash(), b.state_hash(), "tick {t}");
        }
        let view = a.view();
        println!("{:?} {}", a.verify(), view.status);
        assert!(view.completed && !view.failed);
        assert_eq!(a.verify().unwrap(), b.verify().unwrap());
        a.step(LabInput {
            forward: 1.,
            ..Default::default()
        });
        assert_eq!(a.state_hash(), b.state_hash());
    }
    #[test]
    fn road_replay() {
        repeat(
            Driving::new().unwrap(),
            Driving::new().unwrap(),
            Driving::TICKS,
        )
    }
    #[test]
    fn sky_replay() {
        repeat(
            Flying::new().unwrap(),
            Flying::new().unwrap(),
            Flying::TICKS,
        )
    }

    fn fail<T: Trial>(
        mut trial: T,
        ticks: u64,
        change: impl Fn(u64, &mut LabInput),
        expected: &str,
    ) {
        for t in 0..ticks {
            let mut i = trial.script(t);
            change(t, &mut i);
            trial.step(i);
        }
        let view = trial.view();
        assert_eq!(trial.verify().unwrap_err(), expected, "{}", view.status);
        assert!(view.failed && !view.completed);
        let h = trial.state_hash();
        trial.step(LabInput::default());
        assert_eq!(trial.state_hash(), h);
    }
    #[test]
    fn driving_collision() {
        fail(
            Driving::new().unwrap(),
            Driving::TICKS,
            |_, i| i.right = 0.,
            "Barrier collision",
        );
    }
    #[test]
    fn driving_off_course() {
        fail(
            Driving::new().unwrap(),
            Driving::TICKS,
            |_, i| i.right = 1.,
            "Off course",
        );
    }
    #[test]
    fn driving_no_brake() {
        fail(
            Driving::new().unwrap(),
            Driving::TICKS,
            |_, i| {
                i.forward = 1.;
                i.primary = false;
            },
            "Off course",
        );
    }
    #[test]
    fn driving_missed_gate() {
        fail(
            Driving::new().unwrap(),
            Driving::TICKS,
            |tick, i| {
                if tick > 370 {
                    i.right = 0.
                }
            },
            "Missed gate",
        );
    }
    #[test]
    fn manual_takeoff_and_landing_follow_local_gear_clearance() {
        let mut run = Flying::new().unwrap();
        let mut runway_relief = 0_f32;
        let mut rolled = false;
        for frame in 0..1200 {
            let i = LabInput {
                forward: if frame < 900 { 1. } else { 0. },
                right: match frame {
                    310..375 => 1.,
                    415..504 => -1.,
                    _ => 0.,
                },
                lift: match frame {
                    0..420 => 1.,
                    630..840 => -1.,
                    _ => 0.,
                },
                primary: frame >= 900,
                ..Default::default()
            };
            for _ in 0..2 {
                run.step(i);
                let p = run.plane.position;
                assert!(run.agl() >= -1e-5, "{frame} {p:?}");
                if run.phase == Phase::Landing || (run.phase == Phase::Roll && run.agl() == 0.) {
                    let up = terrain::normal(Game::Flying, p.x, p.z);
                    assert!(up.dot(run.plane.linear_velocity).abs() < 1e-5);
                    runway_relief = runway_relief.max((p.y - run.track.spawn.y).abs());
                    rolled |= run.phase == Phase::Landing;
                }
            }
        }
        assert!(rolled && runway_relief > 0.10);
        assert!(run.verify().is_ok(), "{}", run.view().status);
        assert!(run.view().status.contains("AGL 0.0m"));
    }

    #[test]
    fn flying_no_rotation() {
        fail(
            Flying::new().unwrap(),
            Flying::TICKS,
            |_, i| i.lift = 0.,
            "Runway overrun",
        );
    }
    #[test]
    fn flying_missed_ring() {
        fail(
            Flying::new().unwrap(),
            Flying::TICKS,
            |_, i| i.right = 0.,
            "Missed gate",
        );
    }
    #[test]
    fn flying_hard_landing() {
        fail(
            Flying::new().unwrap(),
            Flying::TICKS,
            |tick, i| {
                if tick >= 1680 {
                    i.lift = -1.
                }
            },
            "Hard landing",
        );
    }
    #[test]
    fn flying_early_descent() {
        fail(
            Flying::new().unwrap(),
            Flying::TICKS,
            |tick, i| {
                if tick >= 720 {
                    i.lift = -1.
                }
            },
            "Landed off runway",
        );
    }
    #[test]
    fn flying_no_brake() {
        fail(
            Flying::new().unwrap(),
            Flying::TICKS,
            |_, i| i.primary = false,
            "Runway overrun",
        );
    }
    #[test]
    fn road_controls_are_live() {
        let mut car = Driving::new().unwrap();
        for _ in 0..150 {
            car.step(LabInput {
                forward: -1.,
                ..Default::default()
            });
        }
        assert!(car.car.position.z > 1. && car.car.forward_speed() < -1.);
        let mut coast = Driving::new().unwrap();
        let mut brake = Driving::new().unwrap();
        for tick in 0..265 {
            let i = LabInput {
                forward: if tick < 180 { 1. } else { 0. },
                ..Default::default()
            };
            coast.step(i);
            brake.step(LabInput {
                modifier: tick >= 180,
                ..i
            });
        }
        assert!(coast.car.forward_speed() > brake.car.forward_speed() + 1.);
    }
    #[test]
    fn stay_idle() {
        let mut plane = Flying::new().unwrap();
        for _ in 0..Flying::TICKS {
            plane.step(LabInput::default());
        }
        assert!(plane.plane.position.distance(plane.track.spawn) < 0.01);
        assert!(plane.phase == Phase::Roll && !plane.track.done());
    }
    #[test]
    fn invalid_replay_rejected() {
        for span in ["850.5", "1201.0", "-1.0"] {
            assert!(Course::load(&ROAD.replacen("850.0", span, 1), Driving::TICKS, false).is_err());
        }
    }
}
