//! Port of `src/scene/floaters.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! rigid-body buoyancy on the GPU ocean. 240 Hz substeps, Archimedes
//! sub-cell buoyancy per probe, drag against the water's orbital velocity,
//! seabed spring contact and splash impact tracking. The jet ski body is
//! driven by its [`JetPilot`](crate::scene::routes::JetPilot) instead.
//!
//! Water comes from [`crate::water::water_query::WaterQuery`] one or more
//! frames late: [`Floaters::collect_points`] stages the probe positions,
//! [`Floaters::ingest`] reads the matching readback (height + horizontal
//! displacement; velocities are finite differences between readbacks).
//!
//! Numbers follow JS storage exactly (Float32Array where upstream uses one), so
//! trajectories match node (`tests/jetski.rs`).

use crate::scene::floater_meshes::{get_floater_template, FloaterKind, FloaterTemplate};
use crate::scene::js_math::{self, hypot3};
use crate::scene::routes::JetPilot;
use crate::water::water_shared::Impact;

const RHO: f64 = 1025.0;
const G: f64 = 9.81;
const SUBSTEP: f64 = 1.0 / 240.0;
/// `MAX_BODIES`.
pub const MAX_BODIES: usize = 28;
const BED_MARGIN: f64 = 1.0;

/// `floaters.heightAt` (terrain.heightAt upstream): bed height, with the
/// optional `heightAt.upperBound(x, z, radius)` used to skip open-water bed tests.
pub trait HeightField {
    fn height_at(&self, x: f64, z: f64) -> f64;
    /// `heightAt.upperBound`; `None` when the height field has none.
    fn upper_bound(&self, _x: f64, _z: f64, _radius: f64) -> Option<f64> {
        None
    }
    fn has_upper_bound(&self) -> bool {
        false
    }
}

impl<F: Fn(f64, f64) -> f64> HeightField for F {
    fn height_at(&self, x: f64, z: f64) -> f64 {
        self(x, z)
    }
}

/// The readback a [`WaterQuery`](crate::water::water_query::WaterQuery) exposes
/// (`result`, `resultCount`, `resultTag`, `resultTime`): rows of
/// `(height, dispX, dispZ, 1)` for the points staged with `prepare`.
#[derive(Clone, Copy, Debug)]
pub struct QueryResult<'a> {
    pub result: &'a [f32],
    pub count: usize,
    pub tag: i64,
    pub time: f64,
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

/// `quatToRotMat3(q, out)` into a Float32Array (column-major).
fn quat_to_rot_mat3(q: &[f64; 4], out: &mut [f32; 9]) {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    let v = [1.0 - (yy + zz), xy + wz, xz - wy, xy - wz, 1.0 - (xx + zz), yz + wx, xz + wy, yz - wx, 1.0 - (xx + yy)];
    for i in 0..9 {
        out[i] = v[i] as f32;
    }
}

/// `quatRotateVec(q, v, out)`.
fn quat_rotate_vec(q: &[f64; 4], v: &[f64; 3]) -> [f64; 3] {
    let (qx, qy, qz, qw) = (q[0], q[1], q[2], q[3]);
    let (vx, vy, vz) = (v[0], v[1], v[2]);
    let tx = 2.0 * (qy * vz - qz * vy);
    let ty = 2.0 * (qz * vx - qx * vz);
    let tz = 2.0 * (qx * vy - qy * vx);
    [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)]
}

/// `writeTransformMat4(pos, quat, out)` (column-major Float32Array).
pub fn write_transform_mat4(pos: &[f64; 3], quat: &[f64; 4], out: &mut [f32; 16]) {
    let (x, y, z, w) = (quat[0], quat[1], quat[2], quat[3]);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    let v = [
        1.0 - (yy + zz), xy + wz, xz - wy, 0.0,
        xy - wz, 1.0 - (xx + zz), yz + wx, 0.0,
        xz + wy, yz - wx, 1.0 - (xx + yy), 0.0,
        pos[0], pos[1], pos[2], 1.0,
    ];
    for i in 0..16 {
        out[i] = v[i] as f32;
    }
}

/// `FloaterBody`.
#[derive(Clone, Debug)]
pub struct FloaterBody {
    pub kind: FloaterKind,
    pub desc: &'static FloaterTemplate,
    pub mass: f64,
    pub inv_inertia: [f64; 3],
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub quat: [f64; 4],
    pub ang_vel: [f64; 3],
    pub radius: f64,
    pub probe_radius: f64,
    pub bed_x: f64,
    pub bed_z: f64,
    pub bed_top: f64,
    pub wet: bool,
    pub cell_volume: f64,
    pub cell_mass: f64,
    /// World positions of the buoyancy probes.
    pub world: Vec<[f64; 3]>,
    /// Per probe `(height, velX, velY, velZ)` of the water (Float32Array).
    pub water: Vec<f32>,
    /// Per probe last `(dispX, height, dispZ)` readback (Float32Array, NaN = none).
    pub last_disp: Vec<f32>,
    /// Model matrix (column-major Float32Array).
    pub matrix: [f32; 16],
    /// `body.pilot`: the jet ski's rider/controller (moved out while it advances).
    pub pilot: Option<Box<JetPilot>>,
}

impl FloaterBody {
    /// `new FloaterBody(desc)`.
    pub fn new(desc: &'static FloaterTemplate) -> Self {
        let mass = desc.density * desc.volume;
        let [sx, sy, sz] = desc.size;
        let m = mass;
        let n = desc.samples.len();
        let probe_radius = 1e-6 + desc.samples.iter().map(|p| hypot3(p[0], p[1], p[2])).fold(f64::NEG_INFINITY, f64::max);
        Self {
            kind: desc.kind,
            desc,
            mass,
            inv_inertia: [12.0 / (m * (sy * sy + sz * sz)), 12.0 / (m * (sx * sx + sz * sz)), 12.0 / (m * (sx * sx + sy * sy))],
            pos: [0.0; 3],
            vel: [0.0; 3],
            quat: [0.0, 0.0, 0.0, 1.0],
            ang_vel: [0.0; 3],
            radius: hypot3(sx, sy, sz) * 0.5,
            probe_radius,
            bed_x: f64::INFINITY,
            bed_z: f64::INFINITY,
            bed_top: f64::INFINITY,
            wet: false,
            cell_volume: desc.volume / n as f64,
            cell_mass: m / n as f64,
            world: vec![[0.0; 3]; n],
            water: vec![0.0; n * 4],
            last_disp: vec![f32::NAN; n * 3],
            matrix: [0.0; 16],
            pilot: None,
        }
    }

    /// `place(pos, yaw)`.
    pub fn place(&mut self, pos: [f64; 3], yaw: f64) {
        self.pos = pos;
        self.vel = [0.0; 3];
        self.ang_vel = [0.0; 3];
        let hy = yaw * 0.5;
        self.quat = [0.0, js_math::sin(hy), 0.0, js_math::cos(hy)];
        self.water.fill(0.0);
        self.last_disp.fill(f32::NAN);
        self.update_world();
        write_transform_mat4(&self.pos, &self.quat, &mut self.matrix);
    }

    /// `updateWorld()`.
    pub fn update_world(&mut self) {
        for i in 0..self.world.len() {
            let w = quat_rotate_vec(&self.quat, &self.desc.samples[i]);
            self.world[i] = [w[0] + self.pos[0], w[1] + self.pos[1], w[2] + self.pos[2]];
        }
    }
}

/// `floaters.params`.
#[derive(Clone, Copy, Debug)]
pub struct FloaterParams {
    pub drag: f64,
    pub angular_drag: f64,
    pub buoyancy: f64,
}

/// One `floaters.impacts` entry (floater clock `t`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloaterImpact {
    pub x: f64,
    pub z: f64,
    pub t: f64,
    pub amp: f64,
    pub size: f64,
}

/// `Floaters`.
pub struct Floaters {
    pub height: Box<dyn HeightField>,
    pub bodies: Vec<FloaterBody>,
    /// Bumped whenever the body list changes; tags query readbacks.
    pub layout: i64,
    /// Staged query points `(x, z)` pairs (Float32Array(1024)).
    pub points: Vec<f32>,
    pub count: usize,
    pub params: FloaterParams,
    pub time: f64,
    pub impacts: Vec<FloaterImpact>,
    pub seed: u32,
    pub last_result_time: Option<f64>,
    rot: [f32; 9],
}

impl Floaters {
    /// `new Floaters({ heightAt })`.
    pub fn new(height: Box<dyn HeightField>) -> Self {
        Self {
            height,
            bodies: vec![],
            layout: 0,
            points: vec![0.0; 1024],
            count: 0,
            params: FloaterParams { drag: 1.6, angular_drag: 0.8, buoyancy: 1.0 },
            time: 0.0,
            impacts: vec![],
            seed: 1,
            last_result_time: None,
            rot: [0.0; 9],
        }
    }

    /// `random()`.
    pub fn random(&mut self) -> f64 {
        self.seed = js_math::lcg(self.seed, 1664525, 1013904223);
        self.seed as f64 / 4294967296.0
    }

    /// `add(kind, pos, yaw = random() * 2π)`: returns the new body's index.
    pub fn add(&mut self, kind: FloaterKind, pos: [f64; 3], yaw: Option<f64>) -> usize {
        let yaw = yaw.unwrap_or_else(|| self.random() * std::f64::consts::PI * 2.0);
        if self.bodies.len() >= MAX_BODIES {
            let i = if self.bodies[0].pilot.is_some() { 1 } else { 0 };
            self.bodies.remove(i);
        }
        let mut b = FloaterBody::new(get_floater_template(kind));
        b.place(pos, yaw);
        self.bodies.push(b);
        self.layout += 1;
        self.bodies.len() - 1
    }

    /// `clear(seed = 1592606784)`.
    pub fn clear(&mut self, seed: Option<u32>) {
        self.bodies.clear();
        self.time = 0.0;
        self.impacts.clear();
        self.last_result_time = None;
        self.seed = seed.unwrap_or(1592606784);
        self.layout += 1;
    }

    /// `spawn(center, forward)`: the Flotsam scene (jet ski, buoy, crates, barrels).
    pub fn spawn(&mut self, center: [f64; 3], forward: [f64; 3]) {
        self.clear(None);
        let mut fl = js_math::hypot2(forward[0], forward[2]);
        if fl == 0.0 {
            fl = 1.0;
        }
        let (fx, fz) = (forward[0] / fl, forward[2] / fl);
        let (sx, sz) = (-fz, fx);
        let at = |ahead: f64, across: f64| [center[0] + fx * ahead + sx * across, 0.2, center[2] + fz * ahead + sz * across];
        self.add(FloaterKind::JetSki, at(22.0, -4.0), Some(libm::atan2(fx, fz) + 1.2));
        self.add(FloaterKind::Buoy, at(38.0, 9.0), None);
        for [a, c] in [[12.0, 3.0], [16.0, -9.0], [27.0, 6.0], [31.0, -1.0], [19.0, 12.0]] {
            self.add(FloaterKind::Crate, at(a, c), None);
        }
        for [a, c] in [[14.0, -2.0], [24.0, 14.0], [34.0, -8.0]] {
            self.add(FloaterKind::Barrel, at(a, c), None);
        }
    }

    /// `collectPoints(extra)`: stage `extra` points (e.g. the camera) then every probe.
    pub fn collect_points(&mut self, extra: &[[f64; 3]]) -> &[f32] {
        let mut k = 0;
        for e in extra {
            self.points[k] = e[0] as f32;
            self.points[k + 1] = e[2] as f32;
            k += 2;
        }
        for b in &self.bodies {
            for p in &b.world {
                self.points[k] = p[0] as f32;
                self.points[k + 1] = p[2] as f32;
                k += 2;
            }
        }
        self.count = k / 2;
        &self.points[..k]
    }

    /// `ingest(query, offset)`: copy a new readback (tagged with this layout)
    /// into the bodies' water samples; velocities from successive readbacks.
    pub fn ingest(&mut self, query: QueryResult<'_>, offset: usize) {
        if query.tag != self.layout || Some(query.time) == self.last_result_time {
            return;
        }
        let dt_r = match self.last_result_time {
            None => 0.0,
            Some(t) => query.time - t,
        };
        self.last_result_time = Some(query.time);
        let r = query.result;
        let mut k = offset;
        for b in &mut self.bodies {
            for i in 0..b.world.len() {
                if k >= query.count {
                    return;
                }
                let (h, dx, dz) = (r[k * 4] as f64, r[k * 4 + 1] as f64, r[k * 4 + 2] as f64);
                let (w, ld) = (&mut b.water, &mut b.last_disp);
                w[i * 4] = h as f32;
                if dt_r > 1e-4 && !ld[i * 3].is_nan() {
                    w[i * 4 + 1] = clamp((dx - ld[i * 3] as f64) / dt_r, -3.0, 3.0) as f32;
                    w[i * 4 + 2] = clamp((h - ld[i * 3 + 1] as f64) / dt_r, -1.2, 1.2) as f32;
                    w[i * 4 + 3] = clamp((dz - ld[i * 3 + 2] as f64) / dt_r, -3.0, 3.0) as f32;
                }
                ld[i * 3] = dx as f32;
                ld[i * 3 + 1] = h as f32;
                ld[i * 3 + 2] = dz as f32;
                k += 1;
            }
        }
    }

    /// `step(dt)`: the whole frame interval, substepped at 240 Hz.
    pub fn step(&mut self, dt: f64) {
        self.time += dt;
        let steps = (dt / SUBSTEP).ceil().max(1.0);
        let h = dt / steps;
        for bi in 0..self.bodies.len() {
            if let Some(mut pilot) = self.bodies[bi].pilot.take() {
                pilot.advance(&mut self.bodies[bi], dt, &*self.height);
                self.bodies[bi].pilot = Some(pilot);
            } else {
                for _ in 0..steps as usize {
                    self.integrate(bi, h);
                }
            }
            let b = &mut self.bodies[bi];
            write_transform_mat4(&b.pos, &b.quat, &mut b.matrix);
            b.update_world();
        }
    }

    /// `_integrate(b, h)`.
    fn integrate(&mut self, bi: usize, h: f64) {
        let p_ = self.params;
        let height = &*self.height;
        let b = &mut self.bodies[bi];
        let (mut fx, mut fy, mut fz) = (0.0, -b.mass * G, 0.0);
        let (mut tx, mut ty, mut tz) = (0.0, 0.0, 0.0);
        let cell = b.desc.cell_height;
        let water_mass = RHO * b.cell_volume;
        let lift = water_mass * G * p_.buoyancy;
        let heave_drag = 5.0 * p_.drag * water_mass;
        let drift_drag = p_.drag * b.cell_mass;
        let mut wet = false;
        b.update_world();

        if height.has_upper_bound() && ((b.pos[0] - b.bed_x).abs() > BED_MARGIN || (b.pos[2] - b.bed_z).abs() > BED_MARGIN) {
            b.bed_x = b.pos[0];
            b.bed_z = b.pos[2];
            b.bed_top = height.upper_bound(b.bed_x, b.bed_z, b.probe_radius + BED_MARGIN).unwrap_or(f64::INFINITY);
        }
        let near_bed = b.pos[1] - b.probe_radius <= b.bed_top;
        for i in 0..b.world.len() {
            let p = b.world[i];
            let w = &b.water;
            let (rx, ry, rz) = (p[0] - b.pos[0], p[1] - b.pos[1], p[2] - b.pos[2]);
            let vpx = b.ang_vel[1] * rz - b.ang_vel[2] * ry + b.vel[0];
            let vpy = b.ang_vel[2] * rx - b.ang_vel[0] * rz + b.vel[1];
            let vpz = b.ang_vel[0] * ry - b.ang_vel[1] * rx + b.vel[2];
            let sub = clamp((w[i * 4] as f64 - p[1]) / cell + 0.5, 0.0, 1.0);
            if sub > 0.0 {
                wet = true;
                let k = drift_drag * sub;
                let vx = -(vpx - w[i * 4 + 1] as f64) * k;
                let vy = (lift - (vpy - w[i * 4 + 2] as f64) * heave_drag) * sub;
                let vz = -(vpz - w[i * 4 + 3] as f64) * k;
                fx += vx;
                fy += vy;
                fz += vz;
                tx += ry * vz - rz * vy;
                ty += rz * vx - rx * vz;
                tz += rx * vy - ry * vx;
            }
            if !near_bed {
                continue;
            }
            let pen = height.height_at(p[0], p[2]) - p[1];
            if pen > 0.0 {
                let k_n = b.cell_mass * 900.0;
                let vx = -vpx * b.cell_mass * 6.0;
                let vy = pen * k_n - vpy * b.cell_mass * 40.0;
                let vz = -vpz * b.cell_mass * 6.0;
                fx += vx;
                fy += vy;
                fz += vz;
                tx += ry * vz - rz * vy;
                ty += rz * vx - rx * vz;
                tz += rx * vy - ry * vx;
            }
        }

        if wet && !b.wet && b.vel[1] < -1.5 {
            let s = b.desc.size;
            self.impacts.push(FloaterImpact {
                x: b.pos[0],
                z: b.pos[2],
                t: self.time,
                amp: 0.35f64.min(0.03 * -b.vel[1] * s[0].min(s[2])),
                size: s[0].max(s[2]) * 0.5,
            });
            if self.impacts.len() > 8 {
                self.impacts.remove(0);
            }
        }
        let b = &mut self.bodies[bi];
        b.wet = wet;
        let inv_m = h / b.mass;
        b.vel[0] += fx * inv_m;
        b.vel[1] += fy * inv_m;
        b.vel[2] += fz * inv_m;
        b.pos[0] += b.vel[0] * h;
        b.pos[1] += b.vel[1] * h;
        b.pos[2] += b.vel[2] * h;

        let r = &mut self.rot;
        quat_to_rot_mat3(&b.quat, r);
        let r: [f64; 9] = r.map(f64::from);
        let ltx = (r[0] * tx + r[1] * ty + r[2] * tz) * b.inv_inertia[0];
        let lty = (r[3] * tx + r[4] * ty + r[5] * tz) * b.inv_inertia[1];
        let ltz = (r[6] * tx + r[7] * ty + r[8] * tz) * b.inv_inertia[2];
        let dwx = r[0] * ltx + r[3] * lty + r[6] * ltz;
        let dwy = r[1] * ltx + r[4] * lty + r[7] * ltz;
        let dwz = r[2] * ltx + r[5] * lty + r[8] * ltz;

        let damp = libm::exp(-p_.angular_drag * h);
        b.ang_vel[0] = (b.ang_vel[0] + dwx * h) * damp;
        b.ang_vel[1] = (b.ang_vel[1] + dwy * h) * damp;
        b.ang_vel[2] = (b.ang_vel[2] + dwz * h) * damp;

        let a = hypot3(b.ang_vel[0], b.ang_vel[1], b.ang_vel[2]);
        if a > 1e-6 {
            let ha = a * h * 0.5;
            let sa = js_math::sin(ha) / a;
            let ca = js_math::cos(ha);
            let (qx, qy, qz, qw) = (b.ang_vel[0] * sa, b.ang_vel[1] * sa, b.ang_vel[2] * sa, ca);
            let [bx, by, bz, bw] = b.quat;
            let nx = qw * bx + qx * bw + qy * bz - qz * by;
            let ny = qw * by - qx * bz + qy * bw + qz * bx;
            let nz = qw * bz + qx * by - qy * bx + qz * bw;
            let nw = qw * bw - qx * bx - qy * by - qz * bz;
            let mut l = js_math::hypot(&[nx, ny, nz, nw]);
            if l == 0.0 {
                l = 1.0;
            }
            let inv_l = 1.0 / l;
            b.quat = [nx * inv_l, ny * inv_l, nz * inv_l, nw * inv_l];
        }
    }

    /// The pilot-driven body (the jet ski), if any.
    pub fn pilot_body(&self) -> Option<&FloaterBody> {
        self.bodies.iter().find(|b| b.pilot.is_some())
    }

    /// Mutable access to the jet ski's pilot (for steering).
    pub fn pilot_mut(&mut self) -> Option<&mut JetPilot> {
        self.bodies.iter_mut().find_map(|b| b.pilot.as_deref_mut())
    }

    /// The impact ring list as `packSharedUniforms` reads it (`floaters.impacts[0..8]`).
    pub fn shared_impacts(&self) -> [Option<Impact>; 8] {
        let mut out = [None; 8];
        for (i, e) in self.impacts.iter().take(8).enumerate() {
            out[i] = Some(Impact { x: e.x as f32, z: e.z as f32, t: e.t, amp: e.amp as f32, size: e.size as f32 });
        }
        out
    }
}
