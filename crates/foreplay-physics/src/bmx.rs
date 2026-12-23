// SPDX-License-Identifier: MPL-2.0
//! Fixed-step, human-powered two-wheel dynamics. Positions are in metres, time
//! in seconds, angles in radians. Y is up, yaw zero faces −Z. Positive input,
//! yaw and lean turn right. All pairs are ordered [fork, rear linkage] as in
//! [`crate::vehicle::TwoWheelDirtbikeRig`]. No route or camera state is used.
//!
//! The reduced model keeps heave and pitch as sprung degrees of freedom. Each
//! vertical wheel constraint puts a compliant tyre in series with its damper.
//! Horizontal momentum and yaw are coupled through the two tyre patches.
//! Copying the whole rig snapshots the integrators, including rider preload.
//!
//! Reused from the Threadline fixed-step ride model (Foreplay commit 40ae620).

use crate::{DEFAULT_GRAVITY_M_S2 as G, forward_from_yaw, yaw_from_xz};
use bevy_math::Vec3;

pub const BMX_DT: f32 = 1. / 120.;
pub const BMX_WHEELBASE: f32 = 1.357;
pub const BMX_RADII: [f32; 2] = [0.371, 0.3525];
pub const BMX_TRAVEL: [f32; 2] = [0.2, 0.2];
const SAG: [f32; 2] = [0.056, 0.060];
const MASS: f32 = 92.; // rider + downhill bike
#[cfg(test)]
const STATIC_LOAD: f32 = MASS * G / 2.;
const TYRE_RATE: f32 = 78_000.; // N/m
const MAX_SQUASH: f32 = 0.038;

/// What one two-wheeler and its rider are like. The default is the downhill
/// bike of the forest trail; anything from a town bicycle to a big motorcycle
/// rides on the same solver with its own numbers. Pairs are [front, rear].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoWheelFrame {
    pub wheelbase: f32,
    pub radii: [f32; 2],
    /// Suspension stroke, and how much of it the static load takes, metres.
    /// A frame without springs still has the rider's arms and legs.
    pub travel: [f32; 2],
    pub sag: [f32; 2],
    /// Bike and rider, kg.
    pub mass: f32,
    /// Vertical stiffness of a tyre, N/m, and how far it can squash.
    pub tyre_rate: f32,
    pub max_squash: f32,
    /// Damping against that of the downhill bike.
    pub damping: f32,
    /// Pull at the rear tyre, N. From `knee` m/s on it falls as at constant
    /// power, and it is gone at `top_speed`.
    pub drive: f32,
    pub knee: f32,
    pub top_speed: f32,
    /// Air drag, N per (m/s) squared.
    pub drag: f32,
    /// Braking of one wheel, m/s2 of the whole mass.
    pub brake: f32,
    /// Height of the mass above the axles' line of action, and its resistance
    /// to pitching, kg m2.
    pub center: f32,
    pub pitch_inertia: f32,
    /// Rolling mass of a wheel, kg, and the fastest its tread can go, m/s.
    pub rim: f32,
    pub fastest: f32,
    /// Where it meets walls, from the axles' midpoint: the nose, then the bar
    /// ends ahead, up and out, then the helmet's height.
    pub nose: f32,
    pub bar: [f32; 3],
    pub helmet: f32,
}

impl Default for TwoWheelFrame {
    fn default() -> Self {
        Self {
            wheelbase: BMX_WHEELBASE,
            radii: BMX_RADII,
            travel: BMX_TRAVEL,
            sag: SAG,
            mass: MASS,
            tyre_rate: TYRE_RATE,
            max_squash: MAX_SQUASH,
            damping: 1.,
            drive: 315.,
            knee: f32::INFINITY,
            top_speed: 7.,
            drag: 0.42,
            brake: 5.5,
            center: 0.61,
            pitch_inertia: 40.,
            rim: 1.65,
            fastest: 40.,
            nose: 0.95,
            bar: [0.43, 0.63, 0.36],
            helmet: 1.1,
        }
    }
}

impl TwoWheelFrame {
    /// Load on each tyre at rest, N.
    #[must_use]
    pub fn static_load(&self) -> f32 {
        self.mass * G / 2.
    }

    fn mid_radius(&self) -> f32 {
        (self.radii[0] + self.radii[1]) / 2.
    }

    fn axle(&self, i: usize) -> f32 {
        [self.wheelbase / 2., -(self.wheelbase / 2.)][i]
    }

    /// Pull for a demand of 0..1 at this speed, N.
    #[must_use]
    pub fn pull(&self, demand: f32, along: f32) -> f32 {
        let gear = if along > self.knee { self.knee / along } else { 1. };
        demand * self.drive * gear * (1. - (along / self.top_speed).powi(2)).clamp(0., 1.)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BmxInput {
    /// Rear wheel drive demand, 0..1.
    pub pedal: f32,
    /// Normalized handlebar demand, -1..1, positive right.
    pub steer: f32,
    pub front_brake: f32,
    pub rear_brake: f32,
    /// Hold to preload. Release during rebound to pump.
    pub pump: f32,
    /// Rising edge jumps if supported. A preloaded jump gets more lift.
    pub hop: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BmxSurface {
    pub height: f32,
    /// Upward unit surface normal.
    pub normal: Vec3,
    /// Peak coefficient at static load, including moisture.
    pub friction: f32,
    pub material: u32,
}

/// Immutable terrain and solid-obstacle queries, in world space.
pub trait BmxWorld {
    fn surface(&self, x: f32, z: f32) -> BmxSurface;
    /// Fast height-only query used for the tread envelope. An override
    /// must return the same height as `surface` for the given coordinates.
    fn height(&self, x: f32, z: f32) -> f32 {
        self.surface(x, z).height
    }
    /// Signed distance to the nearest obstacle, excluding rideable terrain.
    fn clearance(&self, _p: Vec3) -> f32 {
        f32::INFINITY
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BmxWheel {
    pub center: Vec3,
    /// Patch under the rounded tread. In flight this is the terrain below it.
    pub point: Vec3,
    pub surface: BmxSurface,
    pub contact: bool,
    /// Suspension compression and speed, positive into the stroke.
    pub travel: f32,
    pub travel_rate: f32,
    /// Radial tyre compression in metres.
    pub deflection: f32,
    /// Normal load in newtons.
    pub load: f32,
    /// Combined lateral and longitudinal sliding, normalized to 0..1.
    pub slip: f32,
    pub spin: f32,
    pub omega: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BmxRig {
    pub frame: TwoWheelFrame,
    /// Sprung frame reference at the nominal, sagged axle midpoint.
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub lean: f32,
    pub steer: f32,
    pub wheels: [BmxWheel; 2],
    /// Closing speed against a solid in the last step, m/s.
    pub impact: f32,
    /// Cumulative positive rider work from pumps and hops, in joules.
    pub rider_work: f32,
    pitch_rate: f32,
    yaw_rate: f32,
    preload: f32,
    hop_held: bool,
}

impl BmxRig {
    /// Seat the suspension on the local surface at the supplied XZ position.
    /// Speed is horizontal, the initial vertical rate follows the grade.
    #[must_use]
    pub fn new(position: Vec3, forward: Vec3, speed: f32, world: &impl BmxWorld) -> Self {
        Self::with_frame(TwoWheelFrame::default(), position, forward, speed, world)
    }

    /// The same for any two-wheeler.
    #[must_use]
    pub fn with_frame(
        frame: TwoWheelFrame,
        position: Vec3,
        forward: Vec3,
        speed: f32,
        world: &impl BmxWorld,
    ) -> Self {
        let yaw = -yaw_from_xz(forward);
        let dir = forward_from_yaw(-yaw);
        let wheels = [0, 1].map(|i| {
            let (mut center, point, surface) =
                support(position + dir * frame.axle(i), dir, frame.radii[i], world);
            let deflection = frame.static_load() / frame.tyre_rate;
            center.y -= deflection;
            BmxWheel {
                center,
                point,
                surface,
                contact: true,
                travel: frame.sag[i],
                travel_rate: 0.,
                deflection,
                load: frame.static_load(),
                slip: 0.,
                spin: 0.,
                omega: speed / frame.radii[i],
            }
        });
        let rise = wheels[0].center.y - wheels[1].center.y - (frame.radii[0] - frame.radii[1]);
        let pitch = rise.atan2(frame.wheelbase);
        Self {
            frame,
            position: (wheels[0].center + wheels[1].center) * 0.5,
            velocity: (dir + Vec3::Y * pitch.tan()) * speed,
            yaw,
            pitch,
            lean: 0.,
            steer: 0.,
            wheels,
            impact: 0.,
            rider_work: 0.,
            pitch_rate: 0.,
            yaw_rate: 0.,
            preload: 0.,
            hop_held: false,
        }
    }

    #[must_use]
    pub fn forward(&self) -> Vec3 {
        forward_from_yaw(-self.yaw)
    }

    #[must_use]
    pub fn speed(&self) -> f32 {
        self.velocity.with_y(0.).length()
    }

    /// Advance exactly one 120 Hz tick. Call once per input sample, independently
    /// of presentation rate. Wheel telemetry and the pose describe the same tick.
    pub fn step(&mut self, input: BmxInput, world: &impl BmxWorld) {
        let frame = self.frame;
        let half = frame.wheelbase / 2.;
        let speed = self.speed();
        let target = input.steer.clamp(-1., 1.) * 0.68 / (1. + 0.018 * speed * speed);
        self.steer += (target - self.steer) * (BMX_DT / 0.075);
        let was_supported = self.wheels.iter().any(|w| w.contact);
        if input.hop && !self.hop_held && was_supported {
            let lift = 1.65 + 1.35 * self.preload;
            self.rider_work += 0.5 * frame.mass * lift * lift;
            self.velocity.y += lift;
            self.pitch_rate += 0.45;
            self.preload = 0.;
        }
        self.hop_held = input.hop;
        let old = *self;
        self.position += self.velocity * BMX_DT;
        self.pitch = (self.pitch + self.pitch_rate * BMX_DT).clamp(-1.2, 1.2);
        self.yaw += self.yaw_rate * BMX_DT;
        let lean = (speed * self.yaw_rate).atan2(G).clamp(-0.88, 0.88);
        self.lean += (lean - self.lean) * BMX_DT * 8.;
        self.sweep(&old, world);

        let forward = self.forward();
        let right = forward.cross(Vec3::Y);
        let mut force = -Vec3::Y * (frame.mass * G) - self.velocity * (speed * frame.drag);
        let mut pitch_moment = 0.;
        let mut yaw_moment = 0.;
        let mut bottom = 0_f32;
        let pump = input.pump.clamp(0., 1.);
        let release = (self.preload - pump).max(0.);
        self.preload += (pump - self.preload) * 0.075;

        for i in 0..2 {
            let fork = if i == 0 { self.steer } else { 0. };
            let wheel_dir = forward * fork.cos() + right * fork.sin();
            let arm = frame.axle(i) * self.pitch.cos();
            let axle = self.position
                + forward * arm
                + Vec3::Y * (frame.axle(i) * self.pitch.sin() + frame.radii[i] - frame.mid_radius());
            let w = &mut self.wheels[i];
            bottom = bottom.max(w.suspension(&frame, i, axle, wheel_dir, world));

            // Resolve the normal reaction as vertical support plus grade/bank.
            let normal = w.surface.normal;
            let support = normal * w.load;
            let vertical = support.y;
            let patch_v = self.velocity.with_y(0.) + right * (self.yaw_rate * arm);
            let brake = [input.front_brake, input.rear_brake][i].clamp(0., 1.);
            let pedal = if i == 1 {
                input.pedal.clamp(0., 1.)
            } else {
                0.
            };
            let traction = w.traction(&frame, i, wheel_dir, patch_v, pedal, brake, self.lean);
            let reaction = support + traction;
            force += reaction;
            yaw_moment += arm * reaction.dot(right);
            // Rider shifts back and down under braking. The remaining lever
            // transfers load into the fork without forcing the rear to stay down.
            pitch_moment += arm * vertical + (frame.center - 0.14 * pump) * reaction.dot(forward);

            if w.contact {
                // Compressing the legs loads each spring. Returning weight
                // as it extends converts a fraction of the rider's work to drive.
                let effort = frame.static_load() * 0.42 * self.preload;
                force.y -= effort;
                let work = effort * w.travel_rate.max(0.) * BMX_DT;
                let extension = release * (-w.travel_rate).clamp(0., 1.8);
                let drive = extension * 185. / speed.max(1.);
                force += forward * drive;
                self.rider_work += work + drive * speed * BMX_DT;
            }
        }

        self.velocity += force * (BMX_DT / frame.mass);
        self.pitch_rate += (pitch_moment / frame.pitch_inertia - self.pitch_rate * 1.8) * BMX_DT;
        self.yaw_rate += yaw_moment * (BMX_DT / (frame.mass * half * half));
        if bottom > 0. {
            // A mechanical stop can remove closing momentum but never return
            // an unbounded penalty impulse on a tall step or a hard landing.
            self.position.y += bottom;
            self.velocity.y = self.velocity.y.max(0.);
            self.pitch_rate *= 0.5;
        }
    }
}

/// Support a circular tread on the highest of seven chords. For example,
/// a root under the leading quadrant starts compressing the fork before the
/// axle passes its crest. The selected probe owns the material and normal.
fn support(axle: Vec3, dir: Vec3, radius: f32, world: &impl BmxWorld) -> (Vec3, Vec3, BmxSurface) {
    let mut point = axle.with_y(world.height(axle.x, axle.z));
    let mut height = point.y + radius;
    // small wheels have shorter chords
    let k = (radius / 0.3).min(1.);
    for offset in [-0.24, -0.16, -0.08, 0.08, 0.16, 0.24].map(|o| o * k) {
        let q = axle + dir * offset;
        let h = world.height(q.x, q.z);
        let y = h + (radius * radius - offset * offset).sqrt();
        if y > height {
            point = q.with_y(h);
            height = y;
        }
    }
    (axle.with_y(height), point, world.surface(point.x, point.z))
}

impl BmxWheel {
    fn suspension(
        &mut self,
        f: &TwoWheelFrame,
        i: usize,
        axle: Vec3,
        dir: Vec3,
        world: &impl BmxWorld,
    ) -> f32 {
        let (hub, point, surface) = support(axle, dir, f.radii[i], world);
        self.point = point;
        self.surface = surface;
        let squeeze = f.sag[i] + hub.y - axle.y;
        // Implicit series spring. Solve for stroke x so the tyre and shock
        // carry equal force. Even in flight the shock must rebound at a
        // finite rate before full extension or renewed contact.
        let old = self.travel;
        let mut low = 0.;
        let mut high = f.travel[i];
        for _ in 0..16 {
            let x = (low + high) * 0.5;
            let tyre = (squeeze - x).max(0.) * f.tyre_rate;
            if shock(f, i, x, (x - old) / BMX_DT) < tyre {
                low = x;
            } else {
                high = x;
            }
        }
        self.travel = (low + high) * 0.5;
        self.travel_rate = (self.travel - old) / BMX_DT;
        self.deflection = (squeeze - self.travel).clamp(0., f.max_squash);
        self.contact = self.deflection > 0.;
        self.center = hub.with_y((hub.y - self.deflection).max(axle.y - f.sag[i] + self.travel));
        self.load = self.deflection * f.tyre_rate / surface.normal.y.max(0.55);
        (squeeze - self.travel - f.max_squash).max(0.)
    }

    #[allow(clippy::too_many_arguments)]
    fn traction(
        &mut self,
        f: &TwoWheelFrame,
        i: usize,
        dir: Vec3,
        velocity: Vec3,
        pedal: f32,
        brake: f32,
        lean: f32,
    ) -> Vec3 {
        let side = dir.cross(Vec3::Y);
        let along = velocity.dot(dir);
        let across = velocity.dot(side);
        let normal = self.surface.normal;
        let grade = normal * self.load;
        let radius = f.radii[i];

        // Express brake/drive torques at tread radius. A brake may hold a
        // stationary wheel on a grade but cannot drive it backwards.
        let drive = f.pull(pedal, along);
        let stop = along * (f.mass * 0.5 / BMX_DT) + grade.dot(dir) + drive;
        let brake_limit = brake * f.mass * f.brake;
        let rolling = self.load * 0.031;
        let demand = drive - stop.clamp(-brake_limit - rolling, brake_limit + rolling);
        let lateral = -across * (f.mass * 0.5 / 0.032) - grade.dot(side);
        let requested = dir * demand + side * lateral;

        // Combined slip circle. Effective friction falls with heavy loading
        // and camber relative to the substrate. Relax back to rolling speed
        // when the brake is released or the airborne wheel lands.
        let camber = lean - normal.dot(side).atan2(normal.y);
        let sensitivity = (1. - 0.08 * (self.load / f.static_load() - 1.)).clamp(0.75, 1.08);
        let grip = self.load
            * self.surface.friction.max(0.)
            * sensitivity
            * (1. - 0.16 * camber.sin().powi(2));
        let applied = requested.clamp_length_max(grip);
        let excess = (requested - applied).dot(dir);
        let mut rim = self.omega * radius;
        if self.contact {
            rim += (along - rim) * 0.32;
        }
        // Equivalent rotating mass, freehub disengages above cadence.
        rim += excess * (BMX_DT / f.rim);
        if brake > 0. && rim * along <= 0. {
            rim = 0.;
        }
        self.omega = rim.clamp(-f.fastest, f.fastest) / radius;
        self.spin += self.omega * BMX_DT;
        self.slip = if self.contact {
            let scrub = (rim - along).hypot(across) / along.abs().max(1.);
            let overload = (requested - applied).length() / requested.length().max(1.);
            scrub.max(overload).min(1.)
        } else {
            0.
        };
        applied
    }
}

/// Distinct fork and linkage wheel rates, calibrated to the same static load.
/// Compression has a low-speed platform and digressive high-speed damping.
/// Last 20% of travel adds a quadratic elastomer stop.
fn shock(f: &TwoWheelFrame, i: usize, stroke: f32, rate: f32) -> f32 {
    let ratio = stroke / f.travel[i];
    let ramp = [0.32, 0.58][i];
    let relative = f.sag[i] / f.travel[i];
    let spring = f.static_load() * (stroke / f.sag[i]) * (1. + ramp * ratio * ratio)
        / (1. + ramp * relative * relative);
    let damper = if rate > 0. {
        rate.min(0.42) * [620., 710.][i] + (rate - 0.42).max(0.) * [205., 230.][i]
    } else {
        rate * [850., 920.][i]
    };
    spring + damper * f.damping + 1350. * f.damping * ((ratio - 0.80).max(0.) * 5.).powi(2)
}

impl BmxRig {
    // Horizontal obstacle sweeps at wheel, pedal, bar and helmet heights.
    // Keep narrow wheels narrow. A wheel-radius sphere would close valid gaps.
    fn probes(&self) -> [(Vec3, f32); 7] {
        let dir = self.forward();
        let side = dir.cross(Vec3::Y);
        let along = dir * self.pitch.cos() + Vec3::Y * self.pitch.sin();
        let up = Vec3::Y * self.lean.cos() + side * self.lean.sin();
        let f = &self.frame;
        let bar = self.position + along * f.bar[0] + up * f.bar[1];
        let reach = (side * self.steer.cos() - dir * self.steer.sin()) * f.bar[2];
        [
            (self.position + along * f.nose, 0.085),
            (self.position - along * f.nose, 0.085),
            (self.position + side * 0.15, 0.07),
            (self.position - side * 0.15, 0.07),
            (bar + reach, 0.03),
            (bar - reach, 0.03),
            (self.position + along * 0.18 + up * f.helmet, 0.13),
        ]
    }

    fn sweep(&mut self, previous: &Self, world: &impl BmxWorld) {
        self.impact = 0.;
        let mut correction = Vec3::ZERO;
        for ((from, radius), (to, _)) in previous.probes().into_iter().zip(self.probes()) {
            let length = from.distance(to);
            // Skip intermediate samples when the whole segment is clear.
            let steps = if length > radius && world.clearance(from) < radius + length {
                (length / radius).ceil() as u32
            } else {
                1
            };
            for k in 1..=steps {
                let p = from.lerp(to, k as f32 / steps as f32) + correction;
                let d = world.clearance(p);
                if d < radius {
                    let derivative = |axis: Vec3| {
                        world.clearance(p + axis * 0.005) - world.clearance(p - axis * 0.005)
                    };
                    let n = Vec3::new(derivative(Vec3::X), 0., derivative(Vec3::Z))
                        .normalize_or(-self.forward());
                    let closing = (-n.dot(self.velocity)).max(0.);
                    self.impact = self.impact.max(closing);
                    self.velocity += n * closing;
                    correction += n * (radius - d + 0.001);
                }
            }
        }
        self.position += correction;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Plane {
        grade: f32,
        bank: f32,
        friction: f32,
    }
    const FLAT: Plane = Plane {
        grade: 0.,
        bank: 0.,
        friction: 0.97,
    };
    impl BmxWorld for Plane {
        fn surface(&self, x: f32, z: f32) -> BmxSurface {
            BmxSurface {
                height: self.grade * z + self.bank * x,
                normal: Vec3::new(-self.bank, 1., -self.grade).normalize(),
                material: 0,
                friction: self.friction,
            }
        }
    }

    fn ride(world: &impl BmxWorld, speed: f32) -> BmxRig {
        BmxRig::new(Vec3::ZERO, Vec3::NEG_Z, speed, world)
    }

    #[test]
    fn loaded_sag_landing_and_energy_limit() {
        let mut bike = ride(&FLAT, 0.);
        bike.position.y += 0.65;
        let mut peak = [0f32; 2];
        let mut first = None;
        let mut settled = 0;
        for tick in 0..300 {
            bike.step(BmxInput::default(), &FLAT);
            for (i, w) in bike.wheels.iter().enumerate() {
                peak[i] = peak[i].max(w.travel);
                if w.contact {
                    first.get_or_insert(tick);
                }
                assert!(w.load <= TYRE_RATE * MAX_SQUASH);
                if (w.travel - SAG[i]).abs() > SAG[i] * 0.05 {
                    settled = tick;
                }
            }
        }
        let delay = (settled - first.unwrap()) as f32 * BMX_DT;
        println!(
            "landing settling {delay}s, peak {peak:?}, sag {:?}",
            bike.wheels.map(|w| w.travel)
        );
        assert!(delay < 1.2);
        assert!(peak.into_iter().all(|x| x > 0.16 && x <= 0.2));
        for (i, w) in bike.wheels.iter().enumerate() {
            assert!((w.travel - SAG[i]).abs() / BMX_TRAVEL[i] < 0.03);
            assert!((w.load - STATIC_LOAD).abs() < 1.);
        }
        assert_eq!(bike.rider_work, 0.);
    }

    #[test]
    fn trackstand_bank_crawl_and_corner() {
        let slope = Plane {
            bank: 0.12,
            grade: 0.22,
            ..FLAT
        };
        let mut bike = ride(&slope, 0.);
        for _ in 0..400 {
            bike.step(
                BmxInput {
                    front_brake: 1.,
                    rear_brake: 1.,
                    ..Default::default()
                },
                &slope,
            );
            assert!(bike.wheels.iter().all(|w| w.contact));
        }
        assert!(bike.position.with_y(0.).length() < 0.01, "{bike:?}");
        for speed in [0.18, 3.2] {
            let mut bike = ride(&FLAT, speed);
            for _ in 0..80 {
                bike.step(
                    BmxInput {
                        steer: 0.8,
                        ..Default::default()
                    },
                    &FLAT,
                );
            }
            assert!(bike.yaw > 0.01 && bike.position.x > 0., "{bike:?}");
            if speed > 1. {
                assert!(bike.lean > 0.1);
            }
        }
    }

    #[test]
    fn separate_brakes_load_transfer_and_wet_grip() {
        let braking = |friction, front_brake, rear_brake| {
            let ground = Plane { friction, ..FLAT };
            let mut bike = ride(&ground, 7.);
            for _ in 0..32 {
                bike.step(
                    BmxInput {
                        front_brake,
                        rear_brake,
                        ..Default::default()
                    },
                    &ground,
                );
            }
            bike
        };
        let dry = braking(0.95, 1., 1.);
        let wet = braking(0.43, 1., 1.);
        let front = braking(0.95, 1., 0.);
        let rear = braking(0.95, 0., 1.);
        println!(
            "brake m/s dry={} wet={} front={} rear={} load {:?}",
            dry.speed(),
            wet.speed(),
            front.speed(),
            rear.speed(),
            dry.wheels.map(|w| w.load)
        );
        assert!(dry.speed() + 0.5 < wet.speed());
        assert!(front.speed() < rear.speed());
        assert!(dry.wheels[0].load > 2. * dry.wheels[1].load);
        assert!(wet.wheels[0].slip > dry.wheels[0].slip);
        assert!(rear.wheels[1].omega < rear.wheels[0].omega);
    }

    #[test]
    fn preload_produces_more_lift_and_held_hop_cannot_repeat() {
        let launch = |pump| {
            let mut bike = ride(&FLAT, 3.);
            for _ in 0..60 {
                bike.step(
                    BmxInput {
                        pump,
                        ..Default::default()
                    },
                    &FLAT,
                );
            }
            let mut top = 0f32;
            for _ in 0..280 {
                bike.step(
                    BmxInput {
                        hop: true,
                        ..Default::default()
                    },
                    &FLAT,
                );
                top = top.max(bike.position.y);
            }
            assert!(bike.wheels.iter().all(|w| w.contact));
            assert!(bike.rider_work > 0.);
            top
        };
        assert!(launch(1.) > launch(0.) + 0.1);
    }

    struct Roots;
    impl BmxWorld for Roots {
        fn surface(&self, x: f32, z: f32) -> BmxSurface {
            let mut s = Plane {
                grade: 0.12,
                ..FLAT
            }
            .surface(x, z);
            let t = -z - 3. + 0.37 * x;
            let phase = (t + 1.).rem_euclid(2.) - 1.;
            if t > -0.25 && t < 8.25 && phase.abs() < 0.25 {
                let angle = phase * std::f32::consts::TAU * 2.;
                let slope = -0.09 * std::f32::consts::TAU * angle.sin();
                s.height += 0.045 * (1. + angle.cos());
                s.normal = Vec3::new(-slope * 0.37, 1., slope - 0.12).normalize();
                s.material = 1;
                s.friction = 0.55;
            } else if (0.25..2.).contains(&t) {
                s.material = 2;
                s.friction = 0.4;
            }
            s
        }
    }

    #[test]
    fn diagonal_roots_and_slab_replay() {
        let mut a = ride(&Roots, 4.);
        let mut b = a;
        let mut hits = [None; 2];
        let mut peak = [0f32; 2];
        let mut mixed = false;
        for tick in 0..480 {
            let input = BmxInput {
                pedal: 0.1,
                ..Default::default()
            };
            a.step(input, &Roots);
            b.step(input, &Roots);
            assert_eq!(a, b);
            let [front, rear] = a.wheels;
            mixed |= front.surface.material == 2 && rear.surface.material == 1;
            for (i, w) in a.wheels.iter().enumerate() {
                if w.surface.material == 1 && w.contact {
                    hits[i].get_or_insert(tick);
                    peak[i] = peak[i].max(w.travel);
                }
                assert!(w.travel <= BMX_TRAVEL[i]);
            }
        }
        println!(
            "root ticks {hits:?}, travel {peak:?}, exit {:?}",
            a.position
        );
        assert!(hits[0].unwrap() + 20 < hits[1].unwrap());
        assert!(mixed && peak.iter().all(|x| *x > 0.09));
        assert!(a.position.z < -12.);
        assert!(a.wheels.iter().all(|w| (w.travel - 0.058).abs() < 0.018));
    }

    #[test]
    fn swept_bar_cannot_skip_thin_obstacle_at_fifteen_mps() {
        struct Post;
        impl BmxWorld for Post {
            fn surface(&self, x: f32, z: f32) -> BmxSurface {
                FLAT.surface(x, z)
            }
            fn clearance(&self, p: Vec3) -> f32 {
                (p.x - 0.36).hypot(p.z + 2.11) - 0.01
            }
        }
        let mut bike = ride(&Post, 15.);
        let mut peak = 0f32;
        for _ in 0..40 {
            bike.step(BmxInput::default(), &Post);
            peak = peak.max(bike.impact);
            assert!(bike.position.z > -1.68);
        }
        assert!(peak > 14.);
    }
}
