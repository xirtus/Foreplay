// SPDX-License-Identifier: MPL-2.0
//! Camel racing across dunes that do not stay where they are.
//!
//! One round about the highest dune, from gate to gate. The rims carry and are fast, slip faces and
//! loose hollows swallow the feet, a climb costs breath, and the way that was good a minute ago may
//! be gone. Every foot is planted by the walker and leaves its print and its puff of dust.

use super::super::render::{Desert, Eye, Looks, Mood, NAMIB, Things};
use super::super::{Dunes, Tread, turn_to};
use super::ground::{Land, Marks, foot};
use super::dust::{Dust, drift, puffs};
use super::mount::{Seated, Stable, chest, late, reins};
use super::{FIELD, Mill, SKY, flag, wind};
use bevy_math::{Vec2, Vec3};
use foreplay_fauna::{Head, Intent, Plan, Walker, bone};
use foreplay_persona::robe::puppet::Puppet;

/// The fine square: cells, side of one.
const FINE: (usize, f32) = (512, 0.08);
/// Half the way between the two flags of a gate.
const GATE: f32 = 6.0;
/// Seconds before the start.
const READY: f32 = 3.0;
const CAMELS: usize = 6;

/// Cloak and head cloth of each rider; the first is the player's.
const COLORS: [[[f32; 3]; 2]; CAMELS] = [
    [[0.035, 0.07, 0.42], [0.80, 0.30, 0.03]],
    [[0.48, 0.030, 0.025], [0.78, 0.72, 0.60]],
    [[0.70, 0.62, 0.46], [0.36, 0.02, 0.03]],
    [[0.03, 0.22, 0.12], [0.85, 0.62, 0.10]],
    [[0.56, 0.24, 0.02], [0.05, 0.05, 0.07]],
    [[0.18, 0.04, 0.24], [0.70, 0.66, 0.60]],
];

/// What the player wants.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rein {
    /// To the right, -1 to 1.
    pub turn: f32,
    /// -1 holds back, 1 urges on.
    pub pace: f32,
    /// Hands off.
    pub alone: bool,
}

/// One camel with its rider.
#[derive(Clone, Debug)]
pub struct Racer {
    pub walker: Walker,
    plan: Plan,
    mount: usize,
    /// Gates passed.
    pub gates: usize,
    /// Breath left, 0 to 1.
    pub breath: f32,
    /// How deep the feet go in, metres.
    pub down: f32,
    pub done: Option<f32>,
    speed: f32,
    turn: f32,
    /// The way it means to go (from +X towards +Z), and where in a gate it likes to be.
    way: f32,
    lane: f32,
    skill: f32,
    look: usize,
}

/// A direction from +X towards +Z as the walker counts it, and back: the same sum.
fn yaw(way: f32) -> f32 {
    std::f32::consts::FRAC_PI_2 - way
}

impl Racer {
    pub fn at(&self) -> [f32; 2] {
        [self.walker.at.x, self.walker.at.z]
    }
    /// Radians from +X towards +Z.
    pub fn facing(&self) -> f32 {
        yaw(self.walker.yaw)
    }
}

/// The whole race. The player's camel is the first.
#[derive(Debug)]
pub struct Race {
    pub desert: Desert,
    pub racers: Vec<Racer>,
    /// Middle of each gate and the direction through it; the first is start and finish.
    pub gates: Vec<([f32; 2], f32)>,
    /// Seconds since the start, below 0 before it.
    pub seconds: f32,
    /// Nobody starts yet: the camels stand and wait.
    pub hold: bool,
    stable: Stable,
    land: Land,
    marks: Marks,
    /// The player's rider, and one for all the others with the last moments of its ride.
    riders: [Puppet; 2],
    ridden: Vec<Seated>,
    newest: usize,
    dust: Vec<Dust>,
    pub turn: f32,
    pub tilt: f32,
    pub far: f32,
    look: Vec3,
    time: f32,
    frame: u32,
}

/// Half a circle at most, either way.
fn nearer(a: f32) -> f32 {
    (a + 0.5).rem_euclid(1.0) - 0.5
}

/// Gates round the highest dune, each on ground that carries.
fn course(d: &Dunes) -> Vec<([f32; 2], f32)> {
    let n = d.side();
    let top = (0..n * n).max_by(|&a, &b| d.ground(a).total_cmp(&d.ground(b))).unwrap_or(0);
    let mid = [((top % n) as f32 + 0.5) * d.cell(), ((top / n) as f32 + 0.5) * d.cell()];
    let count = 10;
    let at: Vec<[f32; 2]> = (0..count)
        .map(|k| {
            let a = k as f32 / count as f32 * std::f32::consts::TAU + 0.6;
            let far = 205.0 + 45.0 * (a * 3.0 + 1.0).sin();
            let near = [mid[0] + a.cos() * far, mid[1] + a.sin() * far];
            let mut best = (f32::MIN, near);
            for j in 0..31 * 31 {
                let p = [near[0] + (j % 31) as f32 * 2.0 - 30.0, near[1] + (j / 31) as f32 * 2.0 - 30.0];
                let steep = (d.height(p[0] + 3.0, p[1]) - d.height(p[0] - 3.0, p[1])).hypot(d.height(p[0], p[1] + 3.0) - d.height(p[0], p[1] - 3.0)) / 6.0;
                let score = -24.0 * d.bed(p[0], p[1]).loose - 14.0 * steep - 0.12 * (p[0] - near[0]).hypot(p[1] - near[1]) + 0.25 * d.height(p[0], p[1]);
                if score > best.0 {
                    best = (score, p);
                }
            }
            best.1
        })
        .collect();
    (0..count)
        .map(|k| {
            let (a, b) = (at[(k + count - 1) % count], at[(k + 1) % count]);
            (at[k], (b[1] - a[1]).atan2(b[0] - a[0]))
        })
        .collect()
}

impl Race {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat, samples: u32, ripples: &super::Ripples, stable: Stable, mill: &Mill) -> Self {
        let mut desert = Desert::new(device, queue, target, samples, FIELD.0, FINE.0, ripples, &Things::default(), Vec3::ZERO, 11.0);
        desert.set_sky(queue, &SKY);
        let land = Land::new(mill.dunes.clone(), mill.still());
        desert.set_dunes(queue, &land.now, [0.0; 2], wind());
        let gates = course(&land.now);
        let (start, way) = gates[0];
        let racers: Vec<Racer> = (0..CAMELS)
            .map(|k| {
                // side by side in two rows behind the line; the player stands in the second
                let (row, col) = [(1, 1), (0, 0), (0, 1), (0, 2), (1, 0), (1, 2)][k];
                let (back, side) = (3.0 + 4.6 * row as f32, (col as f32 - 1.0) * 3.4 + 0.5 * row as f32);
                let (s, c) = way.sin_cos();
                let at = [start[0] - c * back - s * side, start[1] - s * back + c * side];
                let mount = k % stable.mounts.len();
                let plan = stable.mounts[mount].plan();
                let walker = Walker::new(&plan, Vec3::new(at[0], land.height(at), at[1]), yaw(way) + 0.02 * k as f32);
                Racer { walker, plan, mount, gates: 0, breath: 1.0, down: 0.0, done: None, speed: 0.0, turn: 0.0, way, lane: side * 1.2, skill: 0.985 + 0.012 * ((k * 5) % 6) as f32 - 0.03, look: 0 }
            })
            .collect();
        let mut g = Self {
            riders: [stable.rider.clone(), stable.rider.clone()],
            ridden: Vec::new(),
            newest: 0,
            desert,
            gates,
            seconds: -READY,
            hold: false,
            land,
            marks: Marks::new(FINE.0, FINE.1),
            dust: Vec::new(),
            turn: way,
            tilt: 0.20,
            far: 8.6,
            look: Vec3::ZERO,
            time: 0.0,
            frame: 0,
            stable,
            racers,
        };
        g.marks.follow(g.racers[0].at(), 0.0);
        g.look = foot(&g.land, &g.marks, g.racers[0].at());
        g
    }

    /// See [`super::Sandways::arrive`].
    pub fn arrive(&mut self, queue: &wgpu::Queue, sand: &[f32], still: Vec<f32>, slid: &[f32], looks: &Looks, seconds: f32) {
        if self.land.arrive(sand, still, slid, seconds) {
            self.land.show(&self.desert, queue, looks);
        }
    }

    /// Far along, in gates and the part of the way to the next.
    fn far_along(&self, r: &Racer) -> f32 {
        let g = &self.gates;
        let (a, b) = (g[r.gates % g.len()].0, g[(r.gates + 1) % g.len()].0);
        let long = (b[0] - a[0]).hypot(b[1] - a[1]);
        let left = (b[0] - r.at()[0]).hypot(b[1] - r.at()[1]);
        r.gates as f32 + (1.0 - left / long).clamp(-0.5, 0.999)
    }

    /// 1 for whoever leads.
    pub fn place(&self, k: usize) -> usize {
        let rank = |r: &Racer| r.done.map_or(self.far_along(r), |t| 1e6 - t);
        1 + self.racers.iter().filter(|r| rank(r) > rank(&self.racers[k])).count()
    }

    /// Distance of the player to the next gate, and its direction against the camera, radians.
    pub fn gate(&self) -> (f32, f32) {
        let r = &self.racers[0];
        let g = self.gates[(r.gates + 1) % self.gates.len()].0;
        let d = [g[0] - r.at()[0], g[1] - r.at()[1]];
        (d[0].hypot(d[1]), turn_to(self.turn, d[1].atan2(d[0])))
    }

    /// How fast the ground near the player should go.
    pub fn pace(&self) -> f32 {
        0.35
    }

    /// Where a rider without a player goes: towards the gate, round what is steep, loose or taken.
    fn scout(&self, k: usize) -> f32 {
        let r = &self.racers[k];
        let at = r.at();
        let (g, through) = self.gates[(r.gates + 1) % self.gates.len()];
        let (s, c) = through.sin_cos();
        let lane = r.lane.clamp(-GATE + 2.0, GATE - 2.0);
        let to = [g[0] - s * lane - at[0], g[1] + c * lane - at[1]];
        let far = to[0].hypot(to[1]);
        let to = to[1].atan2(to[0]);
        if far < 14.0 {
            return to;
        }
        let here = self.land.now.height(at[0], at[1]);
        let cost = |turn: f32| {
            let (s, c) = (to + turn).sin_cos();
            let mut sum = turn * turn * 1.1 * (1.0 + 30.0 / far) + 0.12 * turn_to(r.way, to + turn).abs();
            let mut was = here;
            for (l, w) in [(5.0, 0.8), (12.0, 1.0), (22.0, 0.8), (36.0, 0.5)] {
                let p = [at[0] + c * l, at[1] + s * l];
                let h = self.land.now.height(p[0], p[1]);
                let up = (h - was) / (l * 0.55);
                was = h;
                sum += w * (self.land.now.bed(p[0], p[1]).loose * 0.7 + up.max(0.0) * 1.3 + (-up - 0.45).max(0.0) * 1.6);
            }
            // room to pass
            for (j, o) in self.racers.iter().enumerate() {
                let d = [o.at()[0] - at[0], o.at()[1] - at[1]];
                let (ahead, side) = (d[0] * c + d[1] * s, d[1] * c - d[0] * s);
                if j != k && (0.0..9.0).contains(&ahead) {
                    sum += 0.5 * (1.0 - side.abs() / 1.8).max(0.0) * (1.0 - ahead / 9.0);
                }
            }
            sum
        };
        to + (-7..=7).map(|k| k as f32 * 0.13).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(0.0)
    }

    /// Goes on for `dt` seconds.
    pub fn step(&mut self, queue: &wgpu::Queue, rein: &Rein, dt: f32) {
        let dt = dt.clamp(1e-4, 0.04);
        self.frame += 1;
        self.time += dt;
        self.seconds += if self.hold { 0.0 } else { dt };
        self.land.step(&self.desert, queue, dt);
        self.marks.follow(self.racers[0].at(), 5.0);
        let ahead = self.far_along(&self.racers[0]);
        for k in 0..self.racers.len() {
            self.ride(k, rein, ahead, dt);
        }
        self.jostle();
        // the wind closes the tracks
        if self.frame % 12 == 0 {
            self.marks.fade(wind(), dt * 12.0, 60.0);
        }
        self.marks.send(&mut self.desert, queue);
        drift(&mut self.dust, Vec3::new(4.2, 0.35, 0.0), self.time, dt);
        self.dress(dt);
        self.film(dt);
    }

    fn ride(&mut self, k: usize, rein: &Rein, player: f32, dt: f32) {
        let alone = k > 0 || rein.alone || self.racers[0].done.is_some();
        if alone && (self.frame as usize + k * 3) % 14 == 0 {
            self.racers[k].way = self.scout(k);
        }
        let along = self.far_along(&self.racers[k]);
        let count = self.gates.len();
        let (next, through) = self.gates[(self.racers[k].gates + 1) % count];
        let (land, marks) = (&self.land, &self.marks);
        let r = &mut self.racers[k];
        let at = r.at();
        let face = r.facing();
        let (s, c) = face.sin_cos();
        let bed = land.now.bed(at[0], at[1]);
        let grade = land.grade(at);
        let up = grade[0] * c + grade[1] * s;
        let hot = r.walker.speed / 14.0;
        // how hard it is ridden, 0 to 1
        let off = turn_to(face, r.way);
        let urge = if alone {
            // the field stays together: whoever is behind the player rides a little harder
            let close = if k > 0 { ((player - along) * 0.35).clamp(-0.10, 0.10) } else { 0.0 };
            if r.breath > 0.35 { 0.62 + close } else { 0.35 + close }
        } else {
            0.5 + 0.5 * rein.pace
        };
        let urge = if r.breath < 0.03 { urge.min(0.40) } else { urge };
        r.breath = (r.breath + dt * if urge > 0.5 { -(urge - 0.5) * (0.10 + 0.25 * up.max(0.0)) } else { (0.5 - urge) * 0.10 + 0.012 }).clamp(0.0, 1.0);
        // uphill and in the loose it gets hard
        let slope = (1.0 - 1.25 * up.max(0.0) + 0.25 * (-up).clamp(0.0, 0.4) - 1.1 * (-up - 0.45).max(0.0)).clamp(0.35, 1.1);
        let free = if urge < 0.5 { urge / 0.5 * 9.6 } else { 9.6 + (urge - 0.5) * 8.4 };
        let mut want = free * slope * (1.0 - 0.42 * bed.loose) * if k > 0 { r.skill } else { 1.0 };
        if alone {
            want *= 1.0 - 0.35 * (off.abs() - 0.3).clamp(0.0, 1.0);
        }
        if self.seconds < 0.0 {
            want = 0.0;
        } else if r.done.is_some() {
            want = want.min(2.2);
        }
        r.speed += (want - r.speed).clamp(-7.0 * dt, 3.4 * dt);
        // a fast camel turns wide
        let most = 1.25 / (1.0 + hot * hot * 1.6);
        let steer = if alone { (off * 2.2).clamp(-most, most) } else { rein.turn * most };
        r.turn += (steer - r.turn) * (dt * 5.0).min(1.0);
        let go = if r.speed > 0.3 { r.turn } else { 0.0 };
        r.down += (0.03 + 0.17 * bed.loose - r.down) * (dt * 4.0).min(1.0);
        let down = r.down;
        let head = if self.seconds < 0.0 && k > 0 {
            // before the start they look about
            r.look = (self.time * 0.4 + k as f32 * 1.7) as usize % 3;
            if r.look == 1 { Head::Look(Vec3::new(at[0] + c * 6.0 - s * 7.0, r.walker.at.y + 1.8, at[1] + s * 6.0 + c * 7.0)) } else { Head::Easy }
        } else {
            Head::Easy
        };
        let stood = r.walker.standing();
        r.walker.step(dt, &Intent { speed: r.speed, turn: -go, head, alarm: 0.0, low: 0.0 }, |p: Vec2| land.height([p.x, p.y]) - down + if marks.holds([p.x, p.y]) { 0.3 * marks.height([p.x, p.y]).min(0.0) } else { 0.0 });
        // on a loose face the sand goes, and the camel with it
        let slip = bed.loose * (grade[0].hypot(grade[1]) - 0.30).max(0.0) * 2.4;
        r.walker.at.x -= grade[0] * slip * dt;
        r.walker.at.z -= grade[1] * slip * dt;
        // prints and dust where a foot comes down
        let landed: Vec<Vec3> = (0..4).filter(|&i| r.walker.standing()[i] && !stood[i]).map(|i| r.walker.hooves()[i]).collect();
        let (speed, loose) = (r.walker.speed, bed.loose);
        if r.done.is_none() {
            let d = [r.at()[0] - next[0], r.at()[1] - next[1]];
            let (s, c) = through.sin_cos();
            if d[0].hypot(d[1]) < GATE + 3.0 && (d[0] * c + d[1] * s) > -0.5 {
                r.gates += 1;
                if r.gates == count {
                    r.done = Some(self.seconds);
                }
            }
        }
        for h in landed {
            let p = [h.x, h.z];
            if self.marks.holds(p) {
                self.marks.stamp(Tread { at: p, toward: [c, s], deep: 0.06 + 0.10 * loose + 0.004 * speed }, self.land.grade(p));
            }
            if speed > 2.0 && self.dust.len() < 240 {
                let seed = (h.x * 7.13 + h.z * 3.71 + self.time).fract();
                let kick = (speed / 11.0).min(1.3) * (0.7 + 0.6 * loose);
                self.dust.push(Dust { at: h.with_y(self.land.height(p) + 0.10), by: Vec3::new(c * speed * 0.22 + seed - 0.5, 0.9 * kick, s * speed * 0.22 + (seed * 17.0).fract() - 0.5), age: 0.0, last: 1.3 + 1.1 * kick, wide: kick, seed });
            }
        }
    }

    /// Camels take room: whoever is too close is shouldered aside.
    fn jostle(&mut self) {
        for a in 0..self.racers.len() {
            for b in 0..a {
                let ends = |r: &Racer| {
                    let (s, c) = r.facing().sin_cos();
                    [0.75, -0.55].map(|l| [r.at()[0] + c * l, r.at()[1] + s * l])
                };
                let (p, q) = (ends(&self.racers[a]), ends(&self.racers[b]));
                for (p, q) in [(p[0], q[0]), (p[0], q[1]), (p[1], q[0]), (p[1], q[1])] {
                    let d = [p[0] - q[0], p[1] - q[1]];
                    let l = d[0].hypot(d[1]).max(1e-3);
                    let by = (1.45 - l).max(0.0) * 0.08;
                    for (k, m) in [(a, by / l), (b, -by / l)] {
                        self.racers[k].walker.at.x += d[0] * m;
                        self.racers[k].walker.at.z += d[1] * m;
                    }
                }
            }
        }
    }

    /// The wind comes in gusts.
    fn gust(&self) -> f32 {
        1.0 + 0.35 * (self.time * 1.7).sin() + 0.2 * (self.time * 4.1).sin()
    }

    fn dress(&mut self, dt: f32) {
        let air = Vec3::X * 7.0 * self.gust();
        let odd = self.frame % 2 == 1 && !self.ridden.is_empty();
        for (k, rider) in self.riders.iter_mut().enumerate() {
            // the clothes of the others go on in every second picture, twice as far
            if k > 0 && odd {
                continue;
            }
            let dt = if k > 0 { dt * 2.0 } else { dt };
            let r = &self.racers[k];
            let (s, c) = r.facing().sin_cos();
            // less than the full wind of the ride: the neck and head of the camel go before
            let feel = air - Vec3::new(c, 0.0, s) * r.walker.speed * 0.8;
            let (turn, _) = chest(&r.plan, &r.walker.pose().joints);
            rider.go_on(late(&r.walker), (r.walker.speed / 5.0).min(1.0), turn.inverse() * feel, -5.0, dt);
        }
        if odd {
            return;
        }
        let now = Seated::of(&self.riders[1], late(&self.racers[1].walker));
        if self.ridden.len() < 48 {
            self.ridden.push(now);
            self.newest = self.ridden.len() - 1;
        } else {
            self.newest = (self.newest + 1) % self.ridden.len();
            self.ridden[self.newest] = now;
        }
    }

    /// The camera rides along behind.
    fn film(&mut self, dt: f32) {
        let r = &self.racers[0];
        self.turn += turn_to(self.turn, r.facing()) * (1.0 - (-dt * 2.6).exp());
        let to = Vec3::new(r.walker.at.x, self.land.height(r.at()), r.walker.at.z);
        let soft = 1.0 - (-dt * 9.0).exp();
        self.look = Vec3::new(to.x, self.look.y + (to.y - self.look.y) * soft, to.z);
    }

    /// Draws a picture into `out`. `side` turns the camera round the rider, radians.
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, out: &wgpu::TextureView, size: (u32, u32), side: f32) {
        let mut t = Things::default();
        let mid = self.look;
        for (k, r) in self.racers.iter().enumerate() {
            if r.walker.at.distance(mid) > 260.0 {
                continue;
            }
            let m = &self.stable.mounts[r.mount];
            let pose = r.walker.pose().joints;
            m.show(&mut t, &r.plan, &pose, k as f32 * 0.17 + 0.1);
            let (turn, off) = chest(&r.plan, &pose);
            let at = off + turn * (self.stable.seat * m.size);
            let [cloak, scarf] = COLORS[k];
            if k == 0 {
                Seated::of(&self.riders[0], 0.0).show(&mut t, &self.riders[0], cloak, scarf, turn, at);
            } else {
                // the moment of the shared ride that fits this camel's stride, the freshest of two alike
                let beat = late(&r.walker);
                let n = self.ridden.len();
                let fits = |i: usize| nearer(self.ridden[i].beat - beat).abs() + 0.004 * ((self.newest + n - i) % n) as f32;
                let i = if k == 1 { self.newest } else { (0..n).min_by(|a, b| fits(*a).total_cmp(&fits(*b))).unwrap_or(0) };
                self.ridden[i].show(&mut t, &self.riders[1], cloak, scarf, turn, at);
            }
            let chin = m.on(&r.plan, &pose, bone::HEAD, m.chin);
            reins(&mut t, self.stable.grips.map(|g| at + turn * g), chin, 1.55 * m.size);
        }
        let player = &self.racers[0];
        for (k, (g, through)) in self.gates.iter().enumerate() {
            let (s, c) = through.sin_cos();
            let next = k == (player.gates + 1) % self.gates.len();
            let color = if k == 0 { [0.62, 0.50, 0.20] } else if next { [0.62, 0.035, 0.020] } else { [0.20, 0.14, 0.10] };
            for (j, l) in [-GATE, GATE].into_iter().enumerate() {
                let p = [g[0] - s * l, g[1] + c * l];
                flag(&mut t, Vec3::new(p[0], self.land.height(p), p[1]), color, k as f32 * 0.21 + j as f32 * 0.37);
            }
        }
        self.desert.set_things(device, &t);
        self.desert.follow(mid + Vec3::Y);
        // the dust nearest to the eye
        let (s, c) = (self.turn + side).sin_cos();
        let to = mid + Vec3::Y * 1.9;
        let mut at = to - Vec3::new(c * self.tilt.cos(), -self.tilt.sin(), s * self.tilt.cos()) * self.far;
        at.y = at.y.max(self.land.now.smooth_height(at.x, at.z) + 0.7);
        self.desert.set_clouds(queue, &puffs(&self.dust, at), None, self.time);
        let eye = Eye { at, to: to + Vec3::new(c, 0.0, s) * 3.0, fov: 58.0 };
        let time = self.time;
        let mood = Mood { exposure: 0.85, blowing: 0.45 * self.gust(), flap: 0.8, dusty: 0.05, sand: NAMIB, haze: 0.00010, time, sand_gone: time * 8.0, ripples_gone: time * 0.02, ..Default::default() };
        let mut enc = device.create_command_encoder(&Default::default());
        self.desert.draw(device, queue, &mut enc, out, size, &eye, &mood);
        queue.submit([enc.finish()]);
    }
}
