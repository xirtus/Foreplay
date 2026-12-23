// SPDX-License-Identifier: MPL-2.0
//! How load runs through a building: every structural part is a node with three displacements and
//! three turns, every joint a spring between two nodes, and an implicit time step finds where all
//! of them settle. The same equations serve a standing building (gravity, wind of a blow, the
//! ground shaking) and a chunk in the air that hits something, where only inertia holds back.
//!
//! `(M/dt2 + K) u = f + M/dt2 (u0 + dt v0)`, solved by conjugate gradients with 3x3 block Jacobi,
//! starting from the last answer. The matrix is never built; springs are applied one by one.
//! Positions are those of the undamaged building, so nothing changes when a chunk turns.

use crate::parts::GROUND;
use bevy_math::{Mat3, Vec3};

/// A part as the solver sees it.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub at: Vec3,
    pub mass: f32,
    /// About any axis: one number is enough here.
    pub inertia: f32,
}

/// A joint as the solver sees it.
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub a: u32,
    /// Node or [`GROUND`].
    pub b: u32,
    pub at: Vec3,
    /// From `a` to `b`.
    pub normal: Vec3,
    /// Newtons that break it.
    pub tension: f32,
    pub compression: f32,
    pub shear: f32,
    /// Newton metres that break it.
    pub moment: f32,
    /// Half the width of the contact, for what weight on it adds to bending strength.
    pub lever: f32,
    /// What is left of the strength, 1 to 0.
    pub left: f32,
    /// How far it gives at full strength before it lets go, metres; 0 snaps.
    pub ductile: f32,
    /// How far it has given for good, as displacement and turn.
    pub bent: Pair6,
    pub broken: bool,
}

/// Displacement and turn, or force and torque.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pair6 {
    pub t: Vec3,
    pub r: Vec3,
}

impl Pair6 {
    fn dot(self, o: Self) -> f64 {
        f64::from(self.t.dot(o.t)) + f64::from(self.r.dot(o.r))
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Stiff {
    arm_a: Vec3,
    arm_b: Vec3,
    n: Vec3,
    kn: f32,
    ks: f32,
    kr: f32,
    a: u32,
    b: u32,
}

/// The elastic state of all structural parts.
#[derive(Clone, Debug)]
pub struct Solver {
    pub nodes: Vec<Node>,
    pub springs: Vec<Spring>,
    stiff: Vec<Stiff>,
    /// Displacement and velocity, now and at the start of the step.
    pub u: Vec<Pair6>,
    pub v: Vec<Pair6>,
    u0: Vec<Pair6>,
    v0: Vec<Pair6>,
    pub dt: f32,
    // working space
    res: Vec<Pair6>,
    dir: Vec<Pair6>,
    adir: Vec<Pair6>,
    pre: Vec<(Mat3, Mat3)>,
    rhs: Vec<Pair6>,
}

/// Stretch of a joint at its breaking force, metres, and turn at its breaking moment, radians.
const GIVE: f32 = 0.0012;
const TURN: f32 = 0.012;
/// Stiffest spring against inertia: `k dt2 / m`.
const STIFFEST: f32 = 220.0;

impl Solver {
    #[must_use]
    pub fn new(nodes: Vec<Node>, springs: Vec<Spring>, dt: f32) -> Self {
        let n = nodes.len();
        let stiff = springs
            .iter()
            .map(|s| {
                let a = nodes[s.a as usize];
                let (m, i, arm_b) = match nodes.get(s.b as usize) {
                    Some(b) => (a.mass.min(b.mass), a.inertia.min(b.inertia), s.at - b.at),
                    None => (a.mass, a.inertia, Vec3::ZERO),
                };
                let force = s.tension.max(s.shear).max(s.compression.min(1.0e9) * 0.15);
                let kn = (force / GIVE).min(STIFFEST * m / (dt * dt));
                Stiff {
                    arm_a: s.at - a.at,
                    arm_b,
                    n: s.normal,
                    kn,
                    ks: kn * 0.6,
                    kr: (s.moment / TURN).min(STIFFEST * i / (dt * dt)),
                    a: s.a,
                    b: s.b,
                }
            })
            .collect();
        let zero = vec![Pair6::default(); n];
        Self {
            nodes,
            springs,
            stiff,
            u: zero.clone(),
            v: zero.clone(),
            u0: zero.clone(),
            v0: zero.clone(),
            dt,
            res: zero.clone(),
            dir: zero.clone(),
            adir: zero.clone(),
            pre: vec![(Mat3::ZERO, Mat3::ZERO); n],
            rhs: zero,
        }
    }

    /// Starts a time step: [`Self::solve`] may then run several times for the same moment.
    pub fn begin(&mut self) {
        self.u0.clone_from(&self.u);
        self.v0.clone_from(&self.v);
    }

    /// Force and moment a spring carries at displacement `x`: on `b`, pulling it back to `a`.
    fn carried(k: &Stiff, x: &[Pair6], bent: Pair6) -> (Vec3, Vec3) {
        let a = x[k.a as usize];
        let (bt, br) = if k.b == GROUND { (Vec3::ZERO, Vec3::ZERO) } else { (x[k.b as usize].t, x[k.b as usize].r) };
        let d = bt + br.cross(k.arm_b) - a.t - a.r.cross(k.arm_a) - bent.t;
        (d * k.ks + k.n * (k.n.dot(d) * (k.kn - k.ks)), (br - a.r - bent.r) * k.kr)
    }

    /// `out = (weight M/dt2 + K) x` over the named nodes and springs.
    fn apply(&self, nodes: &[u32], springs: &[u32], weight: f32, x: &[Pair6], out: &mut [Pair6]) {
        let w = weight / (self.dt * self.dt);
        for &i in nodes {
            let n = &self.nodes[i as usize];
            let p = x[i as usize];
            out[i as usize] = Pair6 { t: p.t * (n.mass * w), r: p.r * (n.inertia * w) };
        }
        for &s in springs {
            let k = &self.stiff[s as usize];
            let left = self.springs[s as usize].left;
            let (f, m) = Self::carried(k, x, Pair6::default());
            let (f, m) = (f * left, m * left);
            let a = &mut out[k.a as usize];
            a.t -= f;
            a.r -= k.arm_a.cross(f) + m;
            if k.b != GROUND {
                let b = &mut out[k.b as usize];
                b.t += f;
                b.r += k.arm_b.cross(f) + m;
            }
        }
    }

    /// Solves for the displacements of `nodes` under `load` and leaves them in `u`; returns the
    /// share of the load that is still unbalanced. `weight` scales inertia: 1 for a time step,
    /// near 0 for a building at rest. `history` keeps the motion of the step before.
    pub fn solve(&mut self, nodes: &[u32], springs: &[u32], load: &[Pair6], weight: f32, history: bool, rounds: usize, enough: f32) -> f32 {
        let w = weight / (self.dt * self.dt);
        for &i in nodes {
            let i = i as usize;
            let n = &self.nodes[i];
            let mut b = load[i];
            if history {
                b.t += (self.u0[i].t + self.v0[i].t * self.dt) * (n.mass * w);
                b.r += (self.u0[i].r + self.v0[i].r * self.dt) * (n.inertia * w);
            } else {
                self.v[i] = Pair6::default();
            }
            self.rhs[i] = b;
            self.pre[i] = (Mat3::from_diagonal(Vec3::splat(n.mass * w)), Mat3::from_diagonal(Vec3::splat(n.inertia * w)));
        }
        let outer = |a: Vec3, k: f32| Mat3::from_cols(a * (a.x * k), a * (a.y * k), a * (a.z * k));
        for &s in springs {
            let k = &self.stiff[s as usize];
            let left = self.springs[s as usize].left;
            let bent = self.springs[s as usize].bent;
            if bent != Pair6::default() {
                let f = (bent.t * k.ks + k.n * (k.n.dot(bent.t) * (k.kn - k.ks))) * left;
                let m = bent.r * (k.kr * left);
                let a = &mut self.rhs[k.a as usize];
                a.t -= f;
                a.r -= k.arm_a.cross(f) + m;
                if k.b != GROUND {
                    let b = &mut self.rhs[k.b as usize];
                    b.t += f;
                    b.r += k.arm_b.cross(f) + m;
                }
            }
            let t = Mat3::from_diagonal(Vec3::splat(k.ks * left)) + outer(k.n, (k.kn - k.ks) * left);
            for (i, arm) in [(k.a, k.arm_a), (k.b, k.arm_b)] {
                if i == GROUND {
                    continue;
                }
                let c = arm.cross(k.n);
                let turn = Mat3::from_diagonal(Vec3::splat((k.kr + k.ks * arm.length_squared()) * left)) - outer(arm, k.ks * left)
                    + outer(c, (k.kn - k.ks) * left);
                let p = &mut self.pre[i as usize];
                p.0 += t;
                p.1 += turn;
            }
        }
        let (mut res, mut dir, mut adir) =
            (std::mem::take(&mut self.res), std::mem::take(&mut self.dir), std::mem::take(&mut self.adir));
        let mut u = std::mem::take(&mut self.u);
        self.apply(nodes, springs, weight, &u, &mut res);
        let (mut size, mut rz) = (0.0f64, 0.0f64);
        for &i in nodes {
            let i = i as usize;
            self.pre[i] = (self.pre[i].0.inverse(), self.pre[i].1.inverse());
            let b = self.rhs[i];
            let r = Pair6 { t: b.t - res[i].t, r: b.r - res[i].r };
            let z = Pair6 { t: self.pre[i].0 * r.t, r: self.pre[i].1 * r.r };
            size += b.dot(Pair6 { t: self.pre[i].0 * b.t, r: self.pre[i].1 * b.r });
            rz += r.dot(z);
            res[i] = r;
            dir[i] = z;
        }
        let goal = size * f64::from(enough) * f64::from(enough);
        for _ in 0..rounds {
            if rz <= goal || rz <= 1.0e-12 {
                break;
            }
            self.apply(nodes, springs, weight, &dir, &mut adir);
            let da: f64 = nodes.iter().map(|&i| dir[i as usize].dot(adir[i as usize])).sum();
            if da <= 0.0 {
                break;
            }
            let alpha = (rz / da) as f32;
            let mut next = 0.0;
            for &i in nodes {
                let i = i as usize;
                u[i].t += dir[i].t * alpha;
                u[i].r += dir[i].r * alpha;
                res[i].t -= adir[i].t * alpha;
                res[i].r -= adir[i].r * alpha;
                next += f64::from(res[i].t.dot(self.pre[i].0 * res[i].t)) + f64::from(res[i].r.dot(self.pre[i].1 * res[i].r));
            }
            let beta = (next / rz) as f32;
            for &i in nodes {
                let i = i as usize;
                dir[i] = Pair6 {
                    t: self.pre[i].0 * res[i].t + dir[i].t * beta,
                    r: self.pre[i].1 * res[i].r + dir[i].r * beta,
                };
            }
            rz = next;
        }
        for &i in nodes.iter().filter(|_| history) {
            let i = i as usize;
            let b = self.u0[i];
            self.v[i] = Pair6 { t: (u[i].t - b.t) / self.dt, r: (u[i].r - b.r) / self.dt };
        }
        (self.res, self.dir, self.adir, self.u) = (res, dir, adir, u);
        (rz / size.max(1.0e-9)).sqrt() as f32
    }

    /// How close spring `s` is to breaking: 1 breaks.
    #[must_use]
    pub fn strain(&self, s: u32) -> f32 {
        let (k, j) = (&self.stiff[s as usize], &self.springs[s as usize]);
        let (f, m) = Self::carried(k, &self.u, j.bent);
        let (f, m) = (f * j.left, m * j.left);
        let pull = f.dot(k.n);
        let side = (f - k.n * pull).length();
        // weight on a joint holds it by friction and keeps it from tipping open
        let press = (-pull).max(0.0);
        let axial = if pull > 0.0 { pull / (j.tension * j.left).max(1.0) } else { press / (j.compression * j.left).max(1.0) };
        let shear = side / (j.shear * j.left + 0.5 * press).max(1.0);
        let bend = m.length() / (j.moment * j.left + 0.8 * press * j.lever).max(0.1);
        (axial * axial + shear * shear + bend * bend).sqrt()
    }

    /// Lets an overloaded spring give until it carries no more than its strength. True when it
    /// has given all it can and must break.
    pub fn bend(&mut self, s: u32, strain: f32) -> bool {
        let k = self.stiff[s as usize];
        let j = self.springs[s as usize];
        if j.ductile <= 0.0 {
            return true;
        }
        let (f, m) = Self::carried(&k, &self.u, j.bent);
        let too_much = 1.0 - 1.0 / strain.max(1.0);
        let along = k.n * k.n.dot(f);
        let j = &mut self.springs[s as usize];
        // crushing does not open a joint
        let along = if k.n.dot(f) < 0.0 && j.compression > 2.0 * j.tension { Vec3::ZERO } else { along };
        j.bent.t += (along / k.kn + (f - k.n * k.n.dot(f)) / k.ks) * too_much;
        j.bent.r += m / k.kr.max(1.0e-6) * too_much;
        j.bent.t.length() > j.ductile || j.bent.r.length() > j.ductile * 14.0
    }
}
