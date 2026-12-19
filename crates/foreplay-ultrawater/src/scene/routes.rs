//! Port of `src/scene/routes.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! the rideable jet ski ([`JetPilot`]: scripted circuit or manual WASD with
//! rock avoidance, planing heave and attitude from the hull probes), the
//! generated camera tracks ([`track_pose`], [`track_bounds`], [`follow_orbit`]),
//! the waterline hysteresis ([`waterline_state`]), cove props and the surf
//! rock eye. Trajectories match node within 1e-4 (`tests/jetski.rs`).

use crate::scene::floater_meshes::FloaterKind;
use crate::scene::floaters::{FloaterBody, Floaters, HeightField};
use crate::scene::js_math::{self, clamp, hypot2, hypot3, ramp};
use crate::water::coastal_memory::{cove_piles, cove_rocks, Footprint};
use std::f64::consts::PI;
use std::sync::OnceLock;

const TAU: f64 = PI * 2.0;
const RUN_LENGTH: f64 = 17.0;

/// `tracks`: the views with a generated camera.
pub const TRACKS: [&str; 5] = ["Jet ski chase", "Beach walk", "Pier dive", "Surf run", "Falls sweep"];
/// `BEACH_WALK_SECONDS`: one lap of the Beach walk.
pub const BEACH_WALK_SECONDS: f64 = 76.0;

/// `isTrack(name)`.
pub fn is_track(name: &str) -> bool {
    TRACKS.contains(&name)
}

/// `obstacles = [...covePiles, ...coveRocks]`.
fn obstacles() -> &'static [Footprint] {
    static O: OnceLock<Vec<Footprint>> = OnceLock::new();
    O.get_or_init(|| {
        let mut v = cove_piles();
        v.extend(cove_rocks());
        v
    })
}

/// The part of Gelatin's orbit controller that `followOrbit` reads and writes.
#[derive(Clone, Debug)]
pub struct OrbitControls {
    pub target: [f64; 3],
    pub desired_target: [f64; 3],
    pub distance: f64,
    pub desired_distance: f64,
    pub pitch: f64,
    pub desired_pitch: f64,
    pub yaw: f64,
    pub desired_yaw: f64,
    pub min_distance: f64,
    pub max_distance: f64,
    pub up: [f64; 3],
    pub roll: f64,
    pub desired_roll: f64,
    pub principal_offset: [f64; 2],
    pub desired_principal_offset: [f64; 2],
    /// `controls.reducedMotion` (read by the navigation step).
    pub reduced_motion: bool,
}

impl Default for OrbitControls {
    fn default() -> Self {
        Self {
            target: [0.0; 3],
            desired_target: [0.0; 3],
            distance: 10.0,
            desired_distance: 10.0,
            pitch: 0.0,
            desired_pitch: 0.0,
            yaw: 0.0,
            desired_yaw: 0.0,
            min_distance: 0.0,
            max_distance: f64::INFINITY,
            up: [0.0, 1.0, 0.0],
            roll: 0.0,
            desired_roll: 0.0,
            principal_offset: [0.0; 2],
            desired_principal_offset: [0.0; 2],
            reduced_motion: false,
        }
    }
}

/// What [`follow_orbit`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowOrbit {
    /// Both ends of the orbit were set directly.
    Applied,
    /// Outside the controller's limits / nonstandard orientation: the caller
    /// must run Gelatin's `controls.lookAt(eye, target)`.
    LookAt,
}

/// `followOrbit(controls, eye, target)`: snap the orbit (current and desired
/// state) onto a generated pose so releasing the camera never damps back.
pub fn follow_orbit(controls: &mut OrbitControls, eye: [f64; 3], target: [f64; 3]) -> FollowOrbit {
    let (dx, dy, dz) = (eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]);
    let distance = hypot3(dx, dy, dz);
    let pitch = libm::atan2(dy, hypot2(dx, dz));
    if !(distance >= controls.min_distance && distance <= controls.max_distance && pitch.abs() < 1.56)
        || controls.up != [0.0, 1.0, 0.0]
        || controls.roll != controls.desired_roll
        || controls.principal_offset != controls.desired_principal_offset
    {
        return FollowOrbit::LookAt;
    }
    controls.target = target;
    controls.desired_target = target;
    controls.distance = distance;
    controls.desired_distance = distance;
    controls.pitch = pitch;
    controls.desired_pitch = pitch;
    controls.yaw = libm::atan2(dx, dz);
    controls.desired_yaw = controls.yaw;
    FollowOrbit::Applied
}

/// `surfRockEye(rock)`: the Surf rock camera beside the hero rock `(x, z)`.
pub fn surf_rock_eye(rock: (f64, f64)) -> [f64; 3] {
    let mut length = hypot2(rock.0, rock.1);
    if length == 0.0 {
        length = 1.0;
    }
    let (x, z) = (rock.0 / length, rock.1 / length);
    [rock.0 + x * 13.0 - z * 23.0, 7.3, rock.1 + z * 13.0 + x * 23.0]
}

/// `coveProps(floaters)`: crates, barrels and buoys moored in the cove.
pub fn cove_props(floaters: &mut Floaters) {
    let spots = [[2.0, 148.0], [5.0, 154.0], [10.0, 150.0], [-3.0, 155.0], [8.0, 159.0], [-6.0, 152.0], [4.0, 151.0], [12.0, 157.0], [1.0, 158.0], [-8.0, 160.0]];
    for (i, [x, z]) in spots.into_iter().enumerate() {
        let kind = if i < 5 { FloaterKind::Crate } else if i < 8 { FloaterKind::Barrel } else { FloaterKind::Buoy };
        floaters.add(kind, [x, 0.2, z], None);
    }
}

/// Jet ski controls (`KeyW`, `KeyA`, `KeyS`, `KeyD`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PilotKey {
    /// `KeyW`: throttle up.
    W = 1,
    /// `KeyA`: steer left.
    A = 2,
    /// `KeyS`: throttle down.
    S = 4,
    /// `KeyD`: steer right.
    D = 8,
}

/// `JetPilot`: the rider. Scripted, the hull runs a closed circle (cutting
/// the throttle at 8.2-12.4 s of each 17 s run); once a key is pressed it is
/// manual for the rest of the shot. Lives in its body's `pilot` slot.
#[derive(Clone, Debug)]
pub struct JetPilot {
    pub surf: bool,
    pub radius: f64,
    pub cruise: f64,
    pub speed: f64,
    pub throttle: f64,
    pub contact: f64,
    pub time: f64,
    pub vy: f64,
    pub pitch: f64,
    pub roll: f64,
    pub heave: f64,
    pub water_speed: f64,
    pub manual: bool,
    /// `manualSince` (undefined upstream until the first key).
    pub manual_since: f64,
    /// Held keys, a bit set of [`PilotKey`].
    pub keys: u8,
    pub angle: f64,
    pub yaw: f64,
}

impl JetPilot {
    /// `new JetPilot(floaters, surf)`: adds the jet ski body and installs the
    /// pilot in it. Returns the body index.
    pub fn spawn(floaters: &mut Floaters, surf: bool) -> usize {
        let radius = if surf { 27.0 } else { 49.0 };
        let cruise = if surf { 8.5 } else { 14.8 };
        let angle = if surf { -1.1 } else { -0.13 };
        let p = JetPilot {
            surf,
            radius,
            cruise,
            speed: cruise,
            throttle: 1.0,
            contact: 1.0,
            time: 0.0,
            vy: 0.0,
            pitch: 0.0,
            roll: 0.0,
            heave: 0.0,
            water_speed: 0.0,
            manual: false,
            manual_since: f64::NAN,
            keys: 0,
            angle,
            yaw: PI / 2.0 - angle,
        };
        let pos = [radius * js_math::sin(angle), 0.0, p.center_z() - radius * js_math::cos(angle)];
        let i = floaters.add(FloaterKind::JetSki, pos, Some(p.yaw));
        floaters.bodies[i].pilot = Some(Box::new(p));
        i
    }

    /// `get centerZ()`.
    pub fn center_z(&self) -> f64 {
        if self.surf { 197.0 } else { 440.0 }
    }

    fn has(&self, k: PilotKey) -> bool {
        self.keys & k as u8 != 0
    }

    /// `steer(key, down)`: any key press hands the ski to the player.
    pub fn steer(&mut self, key: PilotKey, down: bool) {
        if down {
            if !self.manual {
                self.manual_since = self.time;
            }
            self.manual = true;
            self.keys |= key as u8;
        } else {
            self.keys &= !(key as u8);
        }
    }

    /// `blocked(x, z)`: shallows (bed above -0.85 m) or within 2 m of a pile / cove rock.
    pub fn blocked(&self, x: f64, z: f64, height: &dyn HeightField) -> bool {
        if height.height_at(x, z) > -0.85 {
            return true;
        }
        for o in obstacles() {
            let (a, b, r) = (o.x - x, o.z - z, o.r + 2.0);
            if a * a + b * b < r * r {
                return true;
            }
        }
        false
    }

    /// `blockedAhead(x, z)`: probe 2..10 m along the heading.
    pub fn blocked_ahead(&self, x: f64, z: f64, height: &dyn HeightField) -> bool {
        let (dx, dz) = (js_math::sin(self.yaw), js_math::cos(self.yaw));
        let mut d = 2.0;
        while d <= 10.0 {
            if self.blocked(x + dx * d, z + dz * d, height) {
                return true;
            }
            d += 2.0;
        }
        false
    }

    /// `advance(body, dt)`: steer, then fit a least-squares water plane to the
    /// eight hull probes for heave (spring, gravity off crests), pitch and roll.
    pub fn advance(&mut self, body: &mut FloaterBody, dt: f64, height: &dyn HeightField) {
        self.time += dt;
        let t = self.time % RUN_LENGTH;
        let cut = (8.2..12.4).contains(&t);
        let mut steering = 0.0;
        let mut avoiding = false;
        if self.manual {
            let power = self.has(PilotKey::W) as i32 as f64 - self.has(PilotKey::S) as i32 as f64;
            self.throttle = clamp(self.throttle + dt * power * 0.85, 0.0, 1.0);
            steering = self.has(PilotKey::A) as i32 as f64 - self.has(PilotKey::D) as i32 as f64;
            avoiding = self.throttle > 0.0 && self.blocked_ahead(body.pos[0], body.pos[2], height);
        } else {
            self.throttle = if cut { 0.0 } else { 1.0 };
        }
        let target = (self.cruise * self.throttle).min(if avoiding { 2.5 } else { self.cruise });
        let prev_speed = self.speed;
        self.speed += clamp(target - self.speed, -(if avoiding { 10.0 } else { 5.2 }) * dt, 5.8 * dt);
        let average_speed = 0.5 * (self.speed + prev_speed);
        let distance = dt * average_speed;
        let yaw_rate = if avoiding {
            (if steering != 0.0 { steering } else { 1.0 }) * 1.2
        } else {
            (if self.manual { steering / 32.0 } else { -1.0 / self.radius }) * average_speed
        };
        let (last_x, last_z) = (body.pos[0], body.pos[2]);
        if self.manual {
            self.yaw += yaw_rate * dt;
            let x = last_x + js_math::sin(self.yaw) * distance;
            let z = last_z + js_math::cos(self.yaw) * distance;
            if self.blocked(x, z, height) {
                self.speed = 0.0;
            } else {
                body.pos[0] = x;
                body.pos[2] = z;
            }
        } else {
            self.angle += distance / self.radius;
            self.yaw = PI / 2.0 - self.angle;
            body.pos[0] = self.radius * js_math::sin(self.angle);
            body.pos[2] = self.center_z() - self.radius * js_math::cos(self.angle);
        }

        let (mut h, mut along, mut across, mut current, mut zz, mut xx) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (dx, dz) = (js_math::sin(self.yaw), js_math::cos(self.yaw));
        let n = body.world.len();
        for i in 0..n {
            let [x, _, z] = body.desc.samples[i];
            let wh = body.water[i * 4] as f64;
            h += wh;
            along += z * wh;
            across += x * wh;
            zz += z * z;
            xx += x * x;
            current += dx * body.water[i * 4 + 1] as f64 + dz * body.water[i * 4 + 3] as f64;
        }
        h /= n as f64;
        self.water_speed = 0f64.max(self.speed - current / n as f64);
        let plane = ramp(self.water_speed, 0.0, 11.0);
        let lift = h + 0.045 * plane;
        let steps = (dt * 180.0).ceil().max(1.0);
        let step = dt / steps;
        for _ in 0..steps as usize {
            let gap = lift - body.pos[1];
            let acceleration = clamp(390.0 * gap - 26.0 * self.vy, -9.81, 48.0);
            self.vy += step * acceleration;
            body.pos[1] = (lift - 0.13).max(body.pos[1] + step * self.vy);
        }
        self.contact = 1.0 - ramp(body.pos[1] - lift, 0.06, 0.29);
        self.heave += (h - self.heave) * (1.0 - libm::exp(-dt * 3.8));
        let trim = plane * (0.075 + 0.055 * self.throttle);
        let bank = libm::atan(yaw_rate * self.speed / 9.81);
        self.pitch += (clamp(-libm::atan(along / zz) - trim, -0.46, 0.28) - self.pitch) * (1.0 - libm::exp(-dt * 13.0));
        self.roll += (clamp(libm::atan(across / xx) * 0.53 - bank, -0.62, 0.62) - self.roll) * (1.0 - libm::exp(-dt * 9.0));
        let (sy, cy) = (js_math::sin(self.yaw / 2.0), js_math::cos(self.yaw / 2.0));
        let (sp, cp) = (js_math::sin(self.pitch / 2.0), js_math::cos(self.pitch / 2.0));
        let (sr, cr) = (js_math::sin(self.roll / 2.0), js_math::cos(self.roll / 2.0));
        body.quat = [
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * cp * cr + sy * sp * sr,
        ];
        body.vel = [dx * self.speed, self.vy, dz * self.speed];
    }
}

/// `trackBounds(name, pilot, aspect)`: horizontal camera envelope
/// `[minX, minZ, maxX, maxZ]` of a whole scripted shot (None when unbounded).
pub fn track_bounds(name: &str, pilot: Option<&JetPilot>, aspect: f64) -> Option<[f64; 4]> {
    if name == "Beach walk" {
        return Some([-38.0, 129.55, 6.0, 129.75]);
    }
    if name == "Pier dive" {
        return Some([9.5, 167.0, 18.5, 171.0]);
    }
    let pilot = pilot.filter(|p| !p.manual)?;
    let rig = (if pilot.surf { 9.2 } else { 7.85 }) * 1f64.max(1.08 / aspect);
    let r = pilot.radius + rig;
    Some([-r, pilot.center_z() - r, r, pilot.center_z() + r])
}

/// A camera pose (`{ eye, target }`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub eye: [f64; 3],
    pub target: [f64; 3],
}

/// `trackPose(name, time, pilot, aspect)`. The chase / surf tracks follow the
/// pilot and its body; `None` when such a track has no pilot.
pub fn track_pose(name: &str, time: f64, pilot: Option<(&JetPilot, &FloaterBody)>, aspect: f64) -> Option<Pose> {
    let pose = |x, y, z, tx, ty, tz| Some(Pose { eye: [x, y, z], target: [tx, ty, tz] });
    let sin = js_math::sin;
    let cos = js_math::cos;
    if name == "Falls sweep" {
        let z = 1.85 * sin((time - 1.0) * TAU / 5.0) - 0.001;
        return pose(4.4, 27.4, z, 0.0, 15.0, 0.6);
    }
    if name == "Beach walk" {
        let rate = TAU / BEACH_WALK_SECONDS;
        let phase = (time + 2.0) * rate;
        let x = -16.0 - 22.0 * libm::asin(0.98 * cos(phase)) / libm::asin(0.98);
        let z = 129.65 - 0.1 * sin(phase);
        let glance = sin((time - 2.0) * rate);
        let yaw = (25.0 + 35.0 * glance * glance + 7.0 * glance) * PI / 180.0;
        return pose(x, 1.99, z, x + 15.0 * cos(yaw), 0.67, z + 15.0 * sin(yaw));
    }
    if name == "Pier dive" {
        let t = time % 18.0;
        let dive = ramp(t, 1.0, 5.0) - ramp(t, 6.5, 8.4) + ramp(t, 10.0, 11.4) - ramp(t, 13.1, 17.6);
        let a = t * TAU / 18.0;
        let landing = ramp(1.0 - dive, 0.42, 1.0);
        return pose(14.0 - 4.5 * cos(a), 2.28 - dive * 3.8, 169.0 + 2.0 * sin(a), 19.7 + 1.8 * sin(a), 0.45 - dive * 0.9 + 1.12 * landing, 161.0);
    }
    let (pilot, body) = pilot?;
    let (heave, yaw, surf) = (pilot.heave, pilot.yaw, pilot.surf);
    let (x, z) = (body.pos[0], body.pos[2]);
    let t = (if pilot.manual { pilot.manual_since } else { pilot.time }) % RUN_LENGTH;
    let settle = ramp(t, 9.6, 16.7);
    let reveal = ramp(t, 0.45, 4.8) - settle;
    let guided = if pilot.manual { 1.0 - ramp(pilot.time - pilot.manual_since, 0.0, 3.0) } else { 1.0 };
    let orbit = reveal * guided;
    let flank = if surf { 0.0 } else { (1.0 - reveal) * guided };
    let angle = yaw + if surf { 0.35 + 3.56 * orbit } else { 0.69 + 3.03 * orbit + flank * (0.92 + ramp(t, 0.0, 1.45) - settle) };
    let distance = (if surf { 9.2 } else { 5.4 + 2.45 * orbit }) * 1f64.max(1.08 / aspect);
    let height = if surf { 3.68 + 0.3 * orbit } else { 1.49 + 2.15 * orbit };
    let lead = 0.55 - 2.68 * orbit - 1.25 * flank;
    pose(x - distance * sin(angle), heave + height, z - distance * cos(angle), x + lead * sin(yaw), heave + 0.5, z + lead * cos(yaw))
}

/// Camera waterline state (`{ submerged, droplets }`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterlineState {
    pub submerged: bool,
    /// Lens droplets after surfacing, fading over 5 s.
    pub droplets: f64,
}

/// `waterlineState(previous, delta, dt)`: hysteresis on eye height above the
/// water (`delta`), dives at -0.28 m, surfaces at +0.18 m.
pub fn waterline_state(previous: WaterlineState, delta: f64, dt: f64) -> WaterlineState {
    let submerged = if previous.submerged { delta < 0.18 } else { delta < -0.28 };
    let droplets = if submerged { 0.0 } else if previous.submerged { 1.0 } else { 0f64.max(previous.droplets - dt / 5.0) };
    WaterlineState { submerged, droplets }
}
