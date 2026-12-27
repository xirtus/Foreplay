//! The whole beach in one place: ground, sea, loose sand, flowing sand, lumps in hand and built walls,
//! and the calls that move sand from one to the other. No kilogram is made or lost on the way.
use crate::water::NX;
use crate::{debris::*, field::*, mpm::*, util::*, volume::*, water::*};

/// Where a ray met the beach. `built`: a wall or a tower, not the ground.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    pub p: V3,
    pub n: V3,
    pub built: bool,
    pub wet: f32,
}
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub depth: f32,
    /// flow along the shore and towards the land
    pub u: f32,
    pub w: f32,
    pub table: f32,
    pub surface: f32,
}
/// Every kilogram of sand and where it is.
#[derive(Clone, Copy, Debug)]
pub struct Ledger {
    pub total: f64,
    pub start: f64,
    pub ground: f64,
    pub loose: f64,
    pub flowing: f64,
    pub built: f64,
    pub held: f64,
    pub lost: f64,
    pub suspended: f64,
}
impl Ledger {
    pub fn drift(&self) -> f64 {
        self.total - self.start
    }
}

pub const NB: usize = 2;
pub const NBALL: usize = 13;
#[derive(Debug)]
pub struct Shore {
    pub f: Field,
    pub sea: Water,
    pub d: Debris,
    pub w: World,
    pub dw: World, // drips, on finer bricks
    pub b: [Bubble; NB],
    pub balls: Vec<Ball>,
    pub caps: Vec<Capsule>,
    pub grid: Vec<f32>,
    pub grid_mesh: Mesh,
    pub scratch: Vec<u32>,
    pub mp: Vec<f32>,
    pub skin: [Skin; NB],
    pub lump: Blob,
    /// how wet the sand on a shared tool is; without it, sand let go of is as wet as the ground there
    pub load_wet: Option<f32>,
    pub solid: Solid,
    pub start_mass: f64,
    pub sea_dt: f32,
    pub waves: bool,
    pub erosion: f32,
    frame: usize,
    tick: f32,
    fallt: f32,
    pub obst_dirty: bool,
    bites: Vec<(f32, f32)>,
    pub fell: f32, // kg of built sand that has collapsed since last asked
    snap: Vec<f32>,
    calm: Option<(Water, Damp)>, // the sea as it was when saved
    rocks: Vec<(usize, f32)>,    // water cells under solid scenery and its top
}
const NOBLOB: Blob = Blob {
    c: v3(0.0, 0.0, 0.0),
    r: v3(0.03, 0.03, 0.03),
    q: [0.0, 0.0, 0.0, 1.0],
    rough: 0.5,
    facets: 0.0,
    seed: 1.0,
};
const NOSOLID: Solid = Solid {
    kind: 0,
    c: v3(0.0, 0.0, 0.0),
    yaw: 0.0,
    a: 0.1,
    b: 0.08,
    h: 0.2,
    detail: 0.0,
    rough: 0.0,
    seed: 0.0,
};
impl Default for Shore {
    fn default() -> Self {
        Self::new()
    }
}

impl Shore {
    pub fn new() -> Shore {
        Shore {
            f: Field::new(NX, NZ, Z0),
            sea: Water::new(),
            d: Debris::new(),
            w: World::new(VOX),
            dw: World::new(FINE),
            b: [bubble(), bubble()],
            balls: (0..NBALL).map(|_| Ball::new(0.006)).collect(),
            caps: vec![],
            grid: vec![],
            grid_mesh: Mesh::default(),
            scratch: vec![],
            mp: vec![],
            skin: Default::default(),
            lump: NOBLOB,
            load_wet: None,
            solid: NOSOLID,
            start_mass: 0.0,
            sea_dt: 0.0095,
            waves: true,
            erosion: 1.0,
            frame: 0,
            tick: 0.0,
            fallt: 0.0,
            obst_dirty: false,
            bites: vec![],
            fell: 0.0,
            snap: vec![],
            calm: None,
            rocks: vec![],
        }
    }
    pub fn reset(&mut self) {
        self.f.reset();
        self.sea.reset(&mut self.f);
        self.d.l.clear();
        self.d.g.clear();
        self.w = World::new(VOX);
        self.dw = World::new(FINE);
        self.bites.clear();
        self.obst_dirty = true;
        for b in self.b.iter_mut() {
            b.p.clear();
            b.awake = false;
        }
        for b in self.balls.iter_mut().take(5) {
            b.clear(0.006); // the rest are ready-made shapes
        }
        self.start_mass = self.total();
    }
    pub fn built(&self) -> f32 {
        self.w.volume() * self.w.rho + self.dw.volume() * self.dw.rho
    }
    pub fn total(&self) -> f64 {
        self.f.mass()
            + self.sea.mass_susp()
            + self.d.mass() as f64
            + self.b.iter().map(|b| b.mass() as f64).sum::<f64>()
            + self.built() as f64
            + self.balls.iter().map(|b| b.mass as f64).sum::<f64>()
            + self.f.lost
    }
    pub(crate) fn snapshot(&mut self, x: f32, z: f32, r: f32) -> (usize, usize, usize, usize) {
        let g = |a: f32| (((a + HALF) / CELL) as isize).clamp(1, N as isize - 2) as usize;
        let (i0, i1, j0, j1) = (g(x - r), g(x + r), g(z - r), g(z + r));
        self.snap.clear();
        for j in j0..=j1 {
            for i in i0..=i1 {
                self.snap.push(self.f.h[j * N + i]);
            }
        }
        (i0, i1, j0, j1)
    }
    /// Fill what a carve just removed with MPM particles of the same total mass.
    pub(crate) fn wake_diff(
        &mut self,
        bi: usize,
        bb: (usize, usize, usize, usize),
        kg: f32,
        v: V3,
        jit: f32,
    ) -> f32 {
        let (i0, i1, j0, j1) = bb;
        let dx = self.b[bi].dx;
        let s = (dx * 0.5).max(CELL * 0.5);
        let wn = i1 - i0 + 1;
        let mut pts = vec![];
        let (x0, x1) = (i0 as f32 * CELL - HALF, i1 as f32 * CELL - HALF);
        let (z0, z1) = (j0 as f32 * CELL - HALF, j1 as f32 * CELL - HALF);
        let mut z = z0;
        while z <= z1 {
            let mut x = x0;
            while x <= x1 {
                let i = (((x + HALF) / CELL).round() as usize).clamp(i0, i1);
                let j = (((z + HALF) / CELL).round() as usize).clamp(j0, j1);
                let k = j * N + i;
                let (lo, hi) = (
                    self.f.ground[k] + self.f.h[k],
                    self.f.ground[k] + self.snap[(j - j0) * wn + (i - i0)],
                );
                let mut y = lo + s * 0.5;
                while y < hi {
                    pts.push(v3(x, y, z));
                    y += s;
                }
                x += s;
            }
            z += s;
        }
        if pts.is_empty() {
            return kg;
        }
        // too many for the pool: thin them out, never lose the mass
        let room = MAXP - self.b[bi].p.len();
        let keep = (room as f32 / pts.len() as f32).min(1.0);
        let n = (pts.len() as f32 * keep).max(1.0);
        let m = kg / n;
        let rho = 1600.0;
        let mut left = kg;
        let mut acc = 0.0;
        for p in pts {
            acc += keep;
            if acc < 1.0 {
                continue;
            }
            acc -= 1.0;
            let j = v3(self.d.rng.s(), self.d.rng.s(), self.d.rng.s());
            let wet = self.f.wet_at(p.x, p.y, p.z);
            if self.b[bi].add(p + j * (s * 0.35), v + j * jit, m, rho, wet) {
                left -= m;
            }
        }
        left.max(0.0)
    }
    /// Return `kg` that found no other home to the ground at (x, z).
    pub(crate) fn settle(&mut self, x: f32, z: f32, kg: f32, r: f32, s: f32) {
        if kg > 1e-7 {
            self.f.deposit(x, z, kg, r, r, 0.0, s, 1.0, 0.6);
        }
    }
    pub fn sea_step(&mut self, dt: f32) {
        self.sea.rebed(&mut self.f, false);
        if self.waves {
            let n = (dt / self.sea_dt).ceil().max(1.0);
            for _ in 0..n as usize {
                self.sea.substep(dt / n);
            }
        }
        self.sea.frame(dt, &mut self.f.damp);
    }
    /// Waves against built sand: raise the bed where walls stand, wear them where they are wet.
    fn siege(&mut self, dt: f32) {
        if self.w.bricks.is_empty() && self.dw.bricks.is_empty() && !self.obst_dirty {
            return;
        }
        if self.obst_dirty && self.frame % 10 == 3 {
            self.obst_dirty = false;
            let sea = &mut self.sea;
            sea.obst.fill(-9.0);
            for (k, y) in &self.rocks {
                sea.obst[*k] = *y;
            }
            for w in [&mut self.w, &mut self.dw] {
                let mut acc: std::collections::HashMap<usize, (f32, f32)> = Default::default();
                w.tops(
                    |x, z| Water::cell(x + 0.01, z + 0.01),
                    |k, y, n| {
                        let a = acc.entry(k).or_insert((0.0, 0.0));
                        a.0 += y;
                        a.1 += n;
                    },
                );
                let enough = 0.45 * DX * DX / (w.vox * w.vox);
                for (k, (y, n)) in acc {
                    let (x, z) = Water::xz(k);
                    let g = self.f.surf(x, z);
                    if n > enough && y / n > g + 0.015 {
                        sea.obst[k] = sea.obst[k].max(y / n);
                    }
                }
                for b in &w.bricks {
                    let bw = B as f32 * w.vox;
                    let (x, z) = (b.key.0 as f32 * bw, b.key.2 as f32 * bw);
                    for (a, c) in [(0.0, 0.0), (bw, 0.0), (0.0, bw), (bw, bw)] {
                        if Field::inside(x + a, z + c) {
                            let (i, j) = (
                                ((x + a + HALF) / CELL) as usize,
                                ((z + c + HALF) / CELL) as usize,
                            );
                            self.f.rebed[(j / TILE) * NT + i / TILE] = 1;
                        }
                    }
                }
            }
        }
        if self.erosion > 0.0 {
            const PARTS: usize = 6;
            let part = self.frame % PARTS;
            self.tick = lerp(self.tick, dt, 0.2); // frames come unevenly
            let t = self.tick * PARTS as f32 * self.erosion;
            let sea = &self.sea;
            let at = |x: f32, z: f32| {
                let k = Water::cell(x + 0.01, z + 0.01);
                if sea.h[k] < 0.004 {
                    return (-9.0, 0.0);
                }
                let (u, v) = (sea.u[k], sea.v[k]);
                (sea.bed[k] + sea.h[k], (u * u + v * v).min(3.0))
            };
            let mut gone = self.w.erode(t, part, PARTS, at);
            gone.extend(self.dw.erode(t, part, PARTS, at));
            self.w.dry(t, part, PARTS);
            self.dw.dry(t, part, PARTS);
            for (x, z, kg) in gone {
                self.bites.push((x, z));
                let k = Water::cell(x, z);
                let mut to = usize::MAX;
                'find: for r in 0..4i32 {
                    for b in -r..=r {
                        for a in -r..=r {
                            if a.abs().max(b.abs()) != r {
                                continue;
                            }
                            let n = k as i32 + b * NX as i32 + a;
                            if n >= 0 && (n as usize) < NC && self.sea.h[n as usize] > 0.004 {
                                to = n as usize;
                                break 'find;
                            }
                        }
                    }
                }
                if to == usize::MAX {
                    self.f.drop_grain(x, z, kg, 1.0); // no water left there: it lies at the foot
                } else {
                    self.sea.susp[to] += kg / (DX * DX);
                }
                self.obst_dirty = true;
            }
        }
        self.fallt += dt;
        if self.fallt > 0.09 && !self.bites.is_empty() {
            self.fallt = 0.0;
            let mut b = std::mem::take(&mut self.bites);
            // one box for everything that was bitten close together
            let (x, z) = b[(self.d.rng.u() as usize) % b.len()];
            b.retain(|p| (p.0 - x).abs() > 0.22 || (p.1 - z).abs() > 0.22);
            self.bites = b;
            let y = self.f.surf(x, z) + 0.35;
            self.fall(v3(x, y, z), 0.36);
        }
    }
    pub fn fall(&mut self, c: V3, r: f32) -> usize {
        // damp walls carry about 4 cm of overhang, soaked ones hardly any
        let f = &self.f;
        let mut c1 = vec![];
        for (w, damp, full) in [(&mut self.w, 0.045, 0.028), (&mut self.dw, 0.030, 0.010)] {
            if w.bricks.is_empty() {
                continue;
            }
            let bw = B as f32 * w.vox;
            let (mut a, mut n) = (0.0, 1e-3);
            for b in &w.bricks {
                let q = v3(
                    (b.key.0 as f32 + 0.5) * bw,
                    c.y,
                    (b.key.2 as f32 + 0.5) * bw,
                ) - c;
                if q.len() < r {
                    a += b.soak;
                    n += 1.0;
                }
            }
            let wet = (a / n * 1.6f32).min(1.0);
            let hang = lerp(damp, full, wet);
            c1.extend(w.detach(
                c,
                r,
                (hang / w.vox).round().max(1.0) as u8,
                wet > 0.5,
                |x, z| f.surf(x, z),
            ));
        }
        let n = c1.len();
        for (p, r, kg) in c1 {
            let s = self.f.wet_at(p.x, p.y, p.z).max(0.4);
            self.fell += kg;
            let v = v3(self.d.rng.s() * 0.10, -0.05, self.d.rng.s() * 0.10);
            if !self.d.lump(p, v, r, kg, s, 1.0) {
                self.settle(p.x, p.z, kg, r, s);
            }
        }
        if n > 0 {
            self.obst_dirty = true;
        }
        n
    }
    /// A splat of slurry falls from (x, y, z). It lands, creeps downhill while it still holds water,
    /// then sets as a rounded lobe with a tail. Returns kg set on the pile; out = where, and its size.
    fn splat_(&mut self, x: f32, y: f32, z: f32, kg: f32) -> f32 {
        let rho = self.dw.rho;
        let rad = (kg / rho * 0.2387).dcbrt() * 1.22; // part of every lobe sinks into the one below
        let walls = Walls(&self.w, &self.dw);
        let f = &self.f;
        let sd = |p: V3| (p.y - f.surf(p.x, p.z)).min(walls.sample(p));
        let mut p = v3(x, y, z);
        for _ in 0..400 {
            let d = sd(p);
            if d < 0.0006 {
                break;
            }
            p.y -= (d * 0.7).clamp(0.0006, 0.05);
        }
        let norm = |p: V3| {
            let e = rad * 1.3;
            v3(
                sd(p + v3(e, 0.0, 0.0)) - sd(p - v3(e, 0.0, 0.0)),
                sd(p + v3(0.0, e, 0.0)) - sd(p - v3(0.0, e, 0.0)),
                sd(p + v3(0.0, 0.0, e)) - sd(p - v3(0.0, 0.0, e)),
            )
            .norm()
        };
        let from = p;
        // It runs down one side until what is under it bears it, or until its water is gone. That is
        // what makes a spire taper: the foot has to widen before the tip can climb.
        let far = (0.05 - 0.22 * (1.0 - self.d.rng.f()).max(1e-3).dln()).min(0.45);
        let lean = 1.5 + 2.4 * self.d.rng.f(); // fall over run of the flank it can rest on
        let a = self.d.rng.f() * 6.283;
        let out = v3(a.dcos(), 0.0, a.dsin());
        const DY: f32 = 0.008;
        const LOOK: usize = 5;
        // how far the pile reaches on that side, height by height, down to the ground
        let mut prof: Vec<f32> = vec![];
        let mut rho_ = 0.0f32;
        let steps = (far / DY) as usize + LOOK + 1;
        let mut ground = usize::MAX;
        for i in 0..=steps {
            let y = p.y - i as f32 * DY - 0.002;
            let at = |r: f32| v3(p.x + out.x * r, y, p.z + out.z * r);
            if ground == usize::MAX {
                let g = at(rho_);
                if y < f.surf(g.x, g.z) + 0.001 {
                    ground = i;
                } else {
                    let inside = |r: f32| walls.sample(at(r)) < 0.0;
                    if inside(rho_) {
                        while rho_ < 0.3 && inside(rho_ + 0.003) {
                            rho_ += 0.003;
                        }
                    } else {
                        let mut r = rho_;
                        while r > 0.0 && !inside(r) {
                            r -= 0.003;
                        }
                        rho_ = r.max(0.0);
                    }
                }
            }
            prof.push(rho_);
        }
        let mut i = 0;
        while (i as f32) * DY < far
            && i < ground.saturating_sub(1)
            && prof[i + LOOK] - prof[i] < LOOK as f32 * DY / lean
        {
            i += 1;
        }
        let mut n = norm(p);
        if i > 0 {
            p = v3(
                p.x + out.x * prof[i],
                p.y - i as f32 * DY - 0.002,
                p.z + out.z * prof[i],
            );
            n = if i + 1 >= ground {
                (out * 0.5 + v3(0.0, 1.0, 0.0)).norm()
            } else {
                (out + v3(0.0, 0.25, 0.0)).norm()
            };
        }
        let n = (n + v3(self.d.rng.s(), 0.4, self.d.rng.s()) * 0.18).norm();
        let sq = 0.60 + 0.22 * self.d.rng.f();
        let wide = 1.0 / sq.sqrt();
        let mut b = Blob {
            c: p + n * (rad * 0.42 * sq),
            r: v3(
                rad * wide * (0.92 + 0.22 * self.d.rng.f()),
                rad * sq,
                rad * wide,
            ),
            q: turn(v3(0.0, 1.0, 0.0), n),
            rough: 0.10,
            facets: 0.0,
            seed: self.d.rng.f() * 90.0,
        };
        let mut used = self.dw.add(&b, 0.0011, 0.97);
        let run = p - from;
        if run.len() > rad * 2.0 && n.y < 0.6 {
            // the tail it drew on its way down
            b.c = p + v3(-out.x * 0.15, 1.0, -out.z * 0.15) * (rad * 0.95) + n * (rad * 0.12);
            b.r = v3(rad * 0.62, rad * 0.52, rad * 0.62);
            used += self.dw.add(&b, 0.0016, 0.97);
        }
        self.obst_dirty = true;
        used
    }
    pub fn step(&mut self, dt: f32, budget: u32) {
        self.frame = self.frame.wrapping_add(1);
        self.sea_step(dt);
        self.siege(dt);
        if self.erosion > 0.0 {
            self.f.wash(
                dt * 4.0 * self.erosion,
                self.frame % 4,
                4,
                &self.sea.smooth_k,
                &self.sea.pick,
                &mut self.sea.susp,
            );
        }
        self.f.soak(dt * 5.0, self.frame % 5, 5);
        let has = !self.w.bricks.is_empty() || !self.dw.bricks.is_empty();
        for bi in 0..NB {
            if !self.b[bi].awake {
                continue;
            }
            let (f, w) = (&self.f, Walls(&self.w, &self.dw));
            let b = &mut self.b[bi];
            b.sample_ground(|x, z| (f.surf(x, z), f.normal(x, z, 0.04)));
            let n = ((dt / b.dt_max()).ceil() as u32).clamp(1, budget);
            let h = (dt / n as f32).min(b.dt_max());
            b.substeps = n;
            for _ in 0..n {
                b.step(h, &self.caps, |p| w.sample(p), |p| w.grad(p), has);
            }
            let calm = b.p.iter().filter(|p| p.still > 0.12).count() * 10 > b.p.len() * 7;
            let many = b.p.len() > 2400; // a crowded pool settles sooner, so a long dig stays quick
            let (rest, odds) = if many { (0.10, 0.22) } else { (0.25, 0.08) };
            let bake = if b.age > 3.0 {
                0.14
            } else if b.age > 0.5 && calm {
                0.08
            } else {
                0.0
            };
            let mut i = 0;
            let dx = b.dx;
            while i < self.b[bi].p.len() {
                let p = self.b[bi].p[i];
                let near = p.x.y < self.f.surf(p.x.x, p.x.z) + dx * 3.0;
                if !self.b[bi].holds(p.x) && self.d.carry_on(&p, 0.0025) {
                    self.b[bi].p.swap_remove(i); // flew out of the solver's box: carries on as a loose grain
                    continue;
                }
                if (p.still > rest && near && self.d.rng.f() < odds)
                    || (bake > 0.0 && self.d.rng.f() < bake)
                {
                    self.b[bi].p.swap_remove(i);
                    if near {
                        let r = (dx * 0.62).max(CELL * 0.9);
                        self.f
                            .deposit(p.x.x, p.x.z, p.kg, r, r, 0.0, p.m.s, 0.7, 0.4);
                    } else if !self.d.carry_on(&p, 0.003) {
                        self.settle(p.x.x, p.x.z, p.kg, 0.05, p.m.s);
                    }
                    continue;
                }
                i += 1;
            }
            if self.b[bi].p.is_empty() && self.b[bi].age > 0.4 {
                self.b[bi].awake = false;
            }
        }
        self.d.step(dt, &mut self.f, &Walls(&self.w, &self.dw));
        let pl = std::mem::take(&mut self.d.plops);
        for (x, z, e) in &pl {
            let e = e.min(1.4);
            let y = self.sea.surface(*x, *z);
            self.sea.stir(*x, *z, 0.05, 0.0, 0.0, 0.5);
            self.sea.foam[Water::cell(*x, *z)] += 0.4 * e;
            self.d.splash(
                v3(*x, y, *z),
                v3(0.0, 0.9 * e, 0.0),
                0.03,
                0.9 * e,
                (10.0 * e) as u32,
                1,
            );
        }
        self.d.plops = pl;
        self.f.relax(48);
    }
}

impl Shore {
    /// One frame: waves, water table, erosion, everything loose. `budget` caps the solver's steps.
    pub fn frame(&mut self, dt: f32, budget: u32) {
        self.step(dt, budget);
        self.export_loose();
    }
    fn export_loose(&mut self) {
        self.d.export();
        let g = self;
        g.mp.clear();
        for b in &g.b {
            for p in b.p.iter().filter(|p| p.m.s < LOOSE) {
                g.mp.extend_from_slice(&[
                    p.x.x,
                    p.x.y,
                    p.x.z,
                    b.dx * 0.5,
                    p.v.x,
                    p.v.y,
                    p.v.z,
                    p.m.s,
                ]);
            }
        }
    }
    /// Only the sea and the moisture, for running the tide forward before a scene starts.
    /// Solid scenery that the water has to go round.
    pub fn sea_rock(&mut self, x: f32, z: f32, r: f32, top: f32) {
        let g = self;
        for k in 0..NC {
            let (a, b) = Water::xz(k);
            if (a - x) * (a - x) + (b - z) * (b - z) < r * r {
                g.rocks.push((k, top));
            }
        }
        g.obst_dirty = true;
    }
    /// Keep the running sea, and bring it back later instead of letting it settle again.
    pub fn sea_save(&mut self) {
        let g = self;
        g.calm = Some((g.sea.clone(), g.f.damp.clone()));
    }
    pub fn sea_load(&mut self) -> u32 {
        let g = self;
        if let Some((w, d)) = &g.calm {
            g.sea.clone_from(w);
            g.f.damp.clone_from(d);
            g.sea.rebed(&mut g.f, true);
            g.start_mass = g.total();
            return 1;
        }
        0
    }
    pub fn sea_run(&mut self, seconds: f32) {
        let g = self;
        let n = (seconds * 30.0) as usize;
        for i in 0..n {
            g.sea_step(1.0 / 30.0);
            g.f.soak(1.0 / 6.0, i % 5, 5);
        }
    }
    pub fn ledger_source(&mut self, kg: f32) {
        self.start_mass += kg as f64;
    }

    // ---- sea ----
    /// Water for the picture: surface, flow and foam in `sea.out_a`; depth, table, skin of moisture and stranded foam in `sea.out_b`.
    pub fn sea_export(&mut self) {
        self.sea.export(&self.f.damp);
    }
    /// Tide level (m), wave height scale, erosion rate scale, waves on.
    pub fn sea_set(&mut self, level: f32, height: f32, erosion: f32, waves: u32) {
        let g = self;
        g.sea.level = level;
        g.sea.height = height;
        g.erosion = erosion;
        g.waves = waves != 0;
    }
    pub fn sea_tables(&mut self) {
        let g = self;
        g.sea.table_reset(&mut g.f);
    }
    pub fn sea_stir(&mut self, x: f32, z: f32, r: f32, vx: f32, vz: f32, amt: f32) {
        self.sea.stir(x, z, r, vx, vz, amt);
    }
    pub fn sea_pour(&mut self, x: f32, z: f32, m3: f32) {
        self.sea.pour(x, z, m3);
    }
    pub fn water_depth(&self, x: f32, z: f32) -> f32 {
        self.f.water_depth(x, z)
    }

    // ---- ground ----
    /// Height, packing, moisture offset and looseness of one 32 x 32 tile; clears its mark.
    pub fn pack_tile(&mut self, t: usize) -> &[f32] {
        self.f.pack_tile(t);
        &self.f.staging
    }
    pub fn surf(&self, x: f32, z: f32) -> f32 {
        self.f.surf(x, z)
    }
    pub fn density(&self, x: f32, z: f32) -> f32 {
        self.f.density(x, z)
    }
    pub fn looseness(&self, x: f32, z: f32) -> f32 {
        self.f.looseness(x, z)
    }
    pub fn wetness(&self, x: f32, z: f32) -> f32 {
        self.f.wetness(x, z)
    }
    pub fn wet_at(&self, x: f32, y: f32, z: f32) -> f32 {
        self.f.wet_at(x, y, z)
    }
    pub fn load_foot(&mut self, x: f32, z: f32, yaw: f32, len: f32, amount: f32) {
        self.f.load_foot(x, z, yaw, len, amount);
    }
    /// Press a bare foot into the ground. Returns how deep it sank.
    pub fn stamp_foot(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        len: f32,
        side: f32,
        kpa: f32,
        seed: u32,
    ) -> f32 {
        self.f.stamp_foot(x, z, yaw, len, side, kpa, seed).sink
    }
    pub fn carve(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        yaw: f32,
        rough: f32,
    ) -> f32 {
        self.f.carve(x, y, z, rx, ry, rz, yaw, rough)
    }
    pub fn carve_quad(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        hw: f32,
        hl: f32,
        ybot: f32,
        wander: f32,
    ) -> f32 {
        self.f.carve_quad(x, z, yaw, hw, hl, ybot, wander)
    }
    pub fn deposit(
        &mut self,
        x: f32,
        z: f32,
        kg: f32,
        sx: f32,
        sz: f32,
        yaw: f32,
        wet: f32,
        loose: f32,
        lump: f32,
    ) {
        self.f.deposit(x, z, kg, sx, sz, yaw, wet, loose, lump);
    }
    pub fn press(&mut self, x: f32, z: f32, r: f32, amount: f32, flat: f32) -> f32 {
        self.f.press(x, z, r, amount, flat)
    }
    /// Applies a shared [`foreplay_ground::GroundContact`] event to the shoreline sand.
    pub fn apply_contact(&mut self, contact: &foreplay_ground::GroundContact) -> f32 {
        self.f.apply_contact(contact)
    }
    /// Drag a round body through the sand and throw a share of it.
    pub fn plough(
        &mut self,
        ax: f32,
        az: f32,
        bx: f32,
        bz: f32,
        r: f32,
        ybot: f32,
        ahead: f32,
        spray: f32,
        up: f32,
        dt: f32,
    ) -> f32 {
        let g = self;
        let (m, keep, wet) = g.f.plough(ax, az, bx, bz, r, ybot, ahead, spray);
        if keep > 1e-5 {
            let v = v3((bx - ax) / dt, 0.0, (bz - az) / dt);
            let u = v.norm();
            let sp = v.len();
            let c = v3(bx + u.x * r, g.f.surf(bx, bz) + r * 0.35, bz + u.z * r);
            let left = g.d.burst(
                c,
                u * sp + v3(0.0, up, 0.0),
                keep,
                r * 0.8,
                0.2 + sp * 0.25,
                wet,
                v3(0.0, 1.0, 0.0),
            );
            g.settle(c.x, c.z, left, r * 0.6, wet);
        }
        m
    }

    // ---- loose sand and water ----
    pub fn burst(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        kg: f32,
        r: f32,
        spread: f32,
        wet: f32,
        nx: f32,
        ny: f32,
        nz: f32,
    ) {
        let g = self;
        let left = g.d.burst(
            v3(x, y, z),
            v3(vx, vy, vz),
            kg,
            r,
            spread,
            wet,
            v3(nx, ny, nz),
        );
        g.settle(x, z, left, r.max(0.05), wet);
    }
    pub fn splash(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        r: f32,
        spread: f32,
        drops: u32,
        spray: u32,
    ) {
        self.d
            .splash(v3(x, y, z), v3(vx, vy, vz), r, spread, drops, spray);
    }
    pub fn lump(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        r: f32,
        kg: f32,
        wet: f32,
    ) {
        let g = self;
        if !g.d.lump(v3(x, y, z), v3(vx, vy, vz), r, kg, wet, 1.0) {
            g.settle(x, z, kg, r, wet);
        }
    }
    /// kind: 0 sand, 1 water drop, 2 spray
    pub fn grain(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        r: f32,
        kg: f32,
        wet: f32,
        life: f32,
        kind: u32,
    ) {
        let g = self;
        let k = [Kind::Sand, Kind::Drop, Kind::Spray][kind.min(2) as usize];
        if !g.d.grain(v3(x, y, z), v3(vx, vy, vz), r, kg, wet, life, k) {
            g.settle(x, z, kg, 0.03, wet);
        }
    }
    pub fn spheres_clear(&mut self) {
        self.d.spheres.clear();
    }
    pub fn sphere(&mut self, x: f32, y: f32, z: f32, r: f32, vx: f32, vy: f32, vz: f32) {
        self.d.spheres.push(Sphere {
            c: v3(x, y, z),
            r,
            v: v3(vx, vy, vz),
        });
    }
    pub fn wind(&mut self, x: f32, y: f32, z: f32) {
        self.d.wind = v3(x, y, z);
    }
    pub fn breaks(&mut self) -> u32 {
        std::mem::take(&mut self.d.breaks)
    }
    pub fn fell(&mut self) -> f32 {
        std::mem::take(&mut self.fell)
    }
    pub fn plops(&self) -> f32 {
        self.d.plops.iter().map(|p| p.2).sum()
    }

    // ---- MPM ----
    pub fn caps_clear(&mut self) {
        self.caps.clear();
    }
    pub fn cap(
        &mut self,
        ax: f32,
        ay: f32,
        az: f32,
        bx: f32,
        by: f32,
        bz: f32,
        r: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        stick: f32,
    ) {
        let g = self;
        if g.caps.len() < 40 {
            g.caps.push(Capsule {
                a: v3(ax, ay, az),
                b: v3(bx, by, bz),
                r,
                v: v3(vx, vy, vz),
                stick,
            });
        }
    }
    /// Pick a free bubble (or the oldest) and centre it. Sand in a recycled bubble is baked first.
    pub fn mpm_wake(&mut self, x: f32, y: f32, z: f32, dx: f32) -> usize {
        let g = self;
        // reuse a bubble that already covers this place
        for i in 0..NB {
            if g.b[i].awake && (g.b[i].dx - dx).abs() < 1e-4 {
                let c = g.b[i].org
                    + v3(
                        GX as f32 * dx * 0.5,
                        GY as f32 * dx * 0.38,
                        GZ as f32 * dx * 0.5,
                    );
                let q = c - v3(x, y, z);
                if q.x.abs().max(q.z.abs()) < GX as f32 * dx * 0.16
                    && q.y.abs() < GY as f32 * dx * 0.2
                {
                    g.b[i].age = g.b[i].age.min(0.3);
                    return i;
                }
            }
        }
        let i = (0..NB)
            .find(|&i| !g.b[i].awake)
            .unwrap_or_else(|| if g.b[0].age > g.b[1].age { 0 } else { 1 });
        let ps = std::mem::take(&mut g.b[i].p);
        for p in &ps {
            if !g.d.carry_on(p, 0.003) {
                g.f.deposit(p.x.x, p.x.z, p.kg, 0.04, 0.04, 0.0, p.m.s, 0.9, 0.3);
            }
        }
        g.b[i].wake(v3(x, y, z), dx);
        i
    }
    /// Carve an ellipsoid out of the ground and wake it as MPM sand. Returns kg set moving.
    pub fn mpm_scoop(
        &mut self,
        b: usize,
        x: f32,
        y: f32,
        z: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        yaw: f32,
        vx: f32,
        vy: f32,
        vz: f32,
    ) -> f32 {
        let g = self;
        let bb = g.snapshot(x, z, rx.max(rz) + 0.06);
        let kg = g.f.carve(x, y, z, rx, ry, rz, yaw, 0.7);
        let left = g.wake_diff(b, bb, kg, v3(vx, vy, vz), 0.15);
        let w = g.f.wetness(x, z);
        g.settle(x, z, left, rx, w);
        kg
    }
    pub fn mpm_quad(
        &mut self,
        b: usize,
        x: f32,
        z: f32,
        yaw: f32,
        hw: f32,
        hl: f32,
        ybot: f32,
        wander: f32,
        vx: f32,
        vy: f32,
        vz: f32,
    ) -> f32 {
        let g = self;
        let bb = g.snapshot(x, z, hw + hl + 0.1);
        let kg = g.f.carve_quad(x, z, yaw, hw, hl, ybot, wander);
        let left = g.wake_diff(b, bb, kg, v3(vx, vy, vz), 0.12);
        let w = g.f.wetness(x, z);
        g.settle(x, z, left, hw, w);
        kg
    }
    /// Drop a packed ball of sand into the bubble as MPM particles.
    pub fn mpm_ball(
        &mut self,
        b: usize,
        x: f32,
        y: f32,
        z: f32,
        r: f32,
        kg: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        wet: f32,
    ) {
        let g = self;
        let sp = (r * r * r * 4.18879 / 900.0).dcbrt().max(g.b[b].dx * 0.3);
        let n = (r / sp).ceil() as i32;
        let mut pts = vec![];
        for k in -n..=n {
            for j in -n..=n {
                for i in -n..=n {
                    let p = v3(i as f32, j as f32, k as f32) * sp;
                    if p.len() < r {
                        pts.push(p);
                    }
                }
            }
        }
        let m = kg / pts.len().max(1) as f32;
        let mut left = kg;
        for p in &pts {
            let j = g.d.rng.dir() * (sp * 0.3);
            if g.b[b].add(v3(x, y, z) + *p + j, v3(vx, vy, vz), m, 1600.0, wet) {
                left -= m;
            }
        }
        g.settle(x, z, left.max(0.0), 0.06, wet);
    }
    /// Skin over the damp sand of one bubble; returns its index count.
    pub fn mpm_skin(&mut self, i: usize) -> usize {
        let g = self;
        if !g.b[i].awake {
            return 0;
        }
        g.skin[i].build(&g.b[i], &mut g.scratch)
    }

    // ---- balls ----
    pub fn ball_clear(&mut self, i: usize, vox: f32) {
        self.balls[i].clear(vox);
    }
    pub fn blob(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        qx: f32,
        qy: f32,
        qz: f32,
        qw: f32,
        rough: f32,
        facets: f32,
        seed: f32,
    ) {
        self.lump = Blob {
            c: v3(x, y, z),
            r: v3(rx, ry, rz),
            q: [qx, qy, qz, qw],
            rough,
            facets,
            seed,
        };
    }
    pub fn ball_add(&mut self, i: usize, k: f32, kg: f32) {
        let g = self;
        let b = g.lump;
        g.balls[i].add(&b, k, kg);
    }
    pub fn ball_pat(&mut self, i: usize, nx: f32, ny: f32, nz: f32, amount: f32, spread: f32) {
        self.balls[i].pat(v3(nx, ny, nz), amount, spread);
    }
    pub fn ball_grip(
        &mut self,
        i: usize,
        ax: f32,
        ay: f32,
        az: f32,
        bx: f32,
        by: f32,
        bz: f32,
        r: f32,
    ) {
        self.balls[i].grip(v3(ax, ay, az), v3(bx, by, bz), r);
    }
    pub fn ball_vox(&mut self, i: usize, vox: f32) {
        self.balls[i].resample(vox, v3(0.0, 0.0, 0.0));
    }
    /// Mesh into the ball's own buffers; `join` > 0 merges the current blob live with that neck width.
    pub fn ball_mesh(&mut self, i: usize, join: f32) -> usize {
        let g = self;
        let b = g.lump;
        let e = if join > 0.0 { Some((&b, join)) } else { None };
        g.balls[i].remesh(e, &mut g.scratch);
        g.balls[i].mesh.i.len()
    }
    /// Ball `j` pressed into ball `i`, placed by the current blob's centre and rotation and squashed by
    /// `sx` across and `sz` along its z. `kg` < 0 only shows it (returns the index count); otherwise it becomes part of `i`.
    pub fn ball_join(&mut self, i: usize, j: usize, sx: f32, sz: f32, k: f32, kg: f32) -> usize {
        let g = self;
        let b = g.lump;
        let o = std::mem::replace(&mut g.balls[j], Ball::empty());
        g.balls[i].join(&o, b.c, b.q, (sx, sz), k);
        g.balls[j] = o;
        if kg >= 0.0 {
            g.balls[i].keep(kg);
            return 0;
        }
        g.balls[i].remesh_joined(&mut g.scratch);
        g.balls[i].mesh.i.len()
    }
    pub fn ball_copy(&mut self, i: usize, j: usize) {
        let g = self;
        let o = std::mem::replace(&mut g.balls[j], Ball::empty());
        let b = &mut g.balls[i];
        b.phi.copy_from_slice(&o.phi);
        (b.vox, b.r, b.mass, b.pack) = (o.vox, o.r, o.mass, o.pack);
        g.balls[j] = o;
    }
    pub fn ball_scale(&mut self, i: usize, k: f32) {
        self.balls[i].scale(k);
    }
    pub fn ball_phi(&self, i: usize, x: f32, y: f32, z: f32) -> f32 {
        self.balls[i].sample(v3(x, y, z))
    }
    /// Empty a ball and return its mass (it is about to become something else).
    pub fn ball_take(&mut self, i: usize) -> f32 {
        std::mem::take(&mut self.balls[i].mass)
    }
    pub fn ball_mass(&mut self, i: usize, kg: f32) {
        self.balls[i].mass += kg;
    }

    // ---- built sand ----
    pub fn solid(
        &mut self,
        kind: u32,
        x: f32,
        y: f32,
        z: f32,
        yaw: f32,
        a: f32,
        b: f32,
        h: f32,
        detail: f32,
        rough: f32,
        seed: f32,
    ) {
        self.solid = Solid {
            kind: kind as u8,
            c: v3(x, y, z),
            yaw,
            a,
            b,
            h,
            detail,
            rough,
            seed,
        };
    }
    /// Union the current blob into the built volume. `kg` is what the caller holds; negative for
    /// scenery that stood there before play began.
    pub fn world_add(&mut self, k: f32, kg: f32, wet: f32) -> f32 {
        let g = self;
        let b = g.lump;
        let used = g.w.add(&b, k, wet);
        g.book(kg, used)
    }
    pub fn world_solid(&mut self, k: f32, kg: f32, wet: f32) -> f32 {
        let g = self;
        let b = g.solid;
        let used = g.w.add_solid(&b, k, wet);
        g.book(kg, used)
    }
    fn book(&mut self, kg: f32, used: f32) -> f32 {
        let g = self;
        g.obst_dirty = true;
        if kg < 0.0 {
            g.start_mass += used as f64;
        } else {
            g.f.lost += (kg - used) as f64; // packing varies: booked, shown in the ledger
        }
        used
    }
    pub fn world_sub(&mut self, k: f32) -> f32 {
        let g = self;
        let b = g.lump;
        g.obst_dirty = true;
        g.w.sub(&b, k) + g.dw.sub(&b, k)
    }
    pub fn world_cut(&mut self, k: f32) -> f32 {
        let g = self;
        let b = g.solid;
        g.obst_dirty = true;
        g.w.sub_solid(&b, k) + g.dw.sub_solid(&b, k)
    }
    pub fn world_ball(
        &mut self,
        i: usize,
        x: f32,
        y: f32,
        z: f32,
        qx: f32,
        qy: f32,
        qz: f32,
        qw: f32,
        k: f32,
        wet: f32,
    ) -> f32 {
        let g = self;
        let used =
            g.w.stamp_ball(&g.balls[i], v3(x, y, z), [qx, qy, qz, qw], k, wet);
        let kg = std::mem::take(&mut g.balls[i].mass);
        g.book(kg, used)
    }
    pub fn world_pad(&mut self, x: f32, y: f32, z: f32, r: f32, amount: f32) {
        let g = self;
        let v0 = g.built();
        g.w.pad(v3(x, y, z), r, amount);
        g.dw.pad(v3(x, y, z), r, amount);
        g.f.lost += (v0 - g.built()) as f64;
    }
    /// Knock a hole: the sand leaves as clods, then anything unsupported falls.
    pub fn world_blast(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        r: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        nx: f32,
        ny: f32,
        nz: f32,
    ) -> f32 {
        let g = self;
        let seed = g.d.rng.f() * 100.0;
        let q = qnorm([g.d.rng.s(), g.d.rng.s(), g.d.rng.s(), g.d.rng.s()]);
        let b = Blob {
            c: v3(x, y, z),
            r: v3(r, r * 0.8, r),
            q,
            rough: 0.7,
            facets: 0.4,
            seed,
        };
        let kg = g.w.sub(&b, VOX * 0.7) + g.dw.sub(&b, VOX * 0.4);
        if kg > 0.0 {
            let n = v3(nx, ny, nz);
            let left = g.d.burst(
                v3(x, y, z) + n * (r * 0.6),
                v3(vx, vy, vz) * 0.12 + n * 0.7,
                kg,
                r,
                0.9,
                0.5,
                n,
            );
            g.settle(x + n.x * r, z + n.z * r, left, r, 0.5);
            g.fall(v3(x, y, z), 0.9);
            g.obst_dirty = true;
        }
        kg
    }
    pub fn world_fall(&mut self, x: f32, y: f32, z: f32, r: f32) -> usize {
        self.fall(v3(x, y, z), r)
    }
    pub fn world_kg(&self) -> f32 {
        self.built()
    }
    /// Highest built point within r of (x, z), or -9.
    pub fn world_top(&self, x: f32, z: f32, r: f32) -> f32 {
        let mut t = -9.0f32;
        let g = self;
        for w in [&g.w, &g.dw] {
            w.columns(|a, b, y| {
                if (a - x) * (a - x) + (b - z) * (b - z) < r * r {
                    t = t.max(y);
                }
            });
        }
        t
    }
    /// Metres to the nearest built sand, below 0 inside it, 1 where there is none close by.
    pub fn world_sd(&self, x: f32, y: f32, z: f32) -> f32 {
        let p = v3(x, y, z);
        Walls(&self.w, &self.dw).near(p)
    }
    /// Take one changed brick of the coarse (0) or fine (1) volume and mesh it. Returns its id or -1.
    /// Castles and walls (0) or drips (1).
    pub fn world(&mut self, k: u32) -> &mut World {
        if k == 0 { &mut self.w } else { &mut self.dw }
    }
    pub fn world_mesh(&mut self, k: u32) -> i32 {
        self.world(k).next_mesh()
    }
    /// Sand that ended up somewhere without a mesh of its own: into the water, or flat on the ground.
    pub fn settle_kg(&mut self, x: f32, z: f32, kg: f32, wet: f32) {
        let g = self;
        if g.f.water_depth(x, z) > 0.01 {
            g.sea.susp[Water::cell(x, z)] += kg / (DX * DX);
        } else {
            g.settle(x, z, kg, 0.02, wet);
        }
    }
    /// Let `kg` of slurry fall from here. The difference between what fell and what set is booked.
    pub fn splat(&mut self, x: f32, y: f32, z: f32, kg: f32) -> f32 {
        let g = self;
        let used = g.splat_(x, y, z, kg);
        g.book(kg, used)
    }

    // ---- generic mesher, used once at start-up for gloves, bodies, lumps and splats ----
    pub fn grid_mesh(
        &mut self,
        nx: usize,
        ny: usize,
        nz: usize,
        vox: f32,
        ox: f32,
        oy: f32,
        oz: f32,
    ) -> usize {
        let g = self;
        surface_nets(
            &g.grid,
            [nx, ny, nz],
            vox,
            v3(ox, oy, oz),
            [1; 3],
            [nx - 2, ny - 2, nz - 2],
            &mut g.scratch,
            &mut g.grid_mesh,
        );
        g.grid_mesh.i.len()
    }
    /// Unit lump with its own facets and roughness, n cells across.
    pub fn lump_mesh(
        &mut self,
        n: usize,
        seed: f32,
        facets: f32,
        rough: f32,
        ax: f32,
        ay: f32,
        az: f32,
    ) -> usize {
        let b = Blob {
            c: v3(0.0, 0.0, 0.0),
            r: v3(ax, ay, az),
            q: [0.0, 0.0, 0.0, 1.0],
            rough,
            facets,
            seed,
        };
        // the box has to hold all of it and the cells at its edge that are never meshed, or the clod
        // is cut open where it sticks out
        let half = ax.max(ay).max(az) * (1.0 + rough * 0.6);
        let vox = 2.0 * half / (n as f32 - 1.0);
        let (half, n) = (half + vox * 2.1, n + 5);
        self.grid.clear();
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    self.grid
                        .push(b.sd(v3(i as f32, j as f32, k as f32) * vox - v3(half, half, half)));
                }
            }
        }
        self.grid_mesh(n, n, n, vox, -half, -half, -half)
    }
    /// Move what holds the ball together to its centre; returns the shift in the ball's own space.
    pub fn ball_recenter(&mut self, i: usize) -> V3 {
        self.balls[i].recenter()
    }
    pub fn world_grad(&self, p: V3) -> V3 {
        let drips = self.dw.reach(p) < self.w.reach(p);
        if drips {
            self.dw.grad(p)
        } else {
            self.w.grad(p)
        }
    }
    /// Take the flowing sand inside a sphere, up to `max_kg`. Returns its mass and moisture.
    pub fn mpm_take(&mut self, c: V3, r: f32, max_kg: f32) -> (f32, f32) {
        let (mut kg, mut wet) = (0.0, 0.0);
        for b in self.b.iter_mut() {
            let mut i = 0;
            while i < b.p.len() {
                if kg < max_kg && (b.p[i].x - c).len() < r {
                    kg += b.p[i].kg;
                    wet += b.p[i].kg * b.p[i].m.s;
                    b.p.swap_remove(i);
                } else {
                    i += 1;
                }
            }
        }
        (kg, if kg > 0.0 { wet / kg } else { 0.5 })
    }
    /// What the water does at (x, z).
    pub fn sea_probe(&self, x: f32, z: f32) -> Probe {
        let k = Water::cell(x, z);
        Probe {
            depth: self.sea.h[k],
            u: self.sea.u[k],
            w: self.sea.v[k],
            table: self.f.damp.table[k],
            surface: self.sea.surface(x, z),
        }
    }
    /// Swell parts for the open sea: amplitude, angular speed, phase now, half waves along the shore.
    pub fn swell(&self) -> [[f32; 4]; 5] {
        let mut o = [[0.0; 4]; 5];
        for (o, w) in o.iter_mut().zip(self.sea.swell.iter()) {
            *o = [
                w.amp,
                w.om,
                ((w.om as f64 * self.sea.time + w.ph) % std::f64::consts::TAU) as f32,
                w.kx,
            ];
        }
        o
    }
    pub fn ledger(&self) -> Ledger {
        let sum = |a: &mut dyn Iterator<Item = f32>| a.map(f64::from).sum::<f64>();
        Ledger {
            total: self.total(),
            start: self.start_mass,
            ground: self.f.mass(),
            loose: self.d.mass() as f64,
            flowing: sum(&mut self.b.iter().map(|b| b.mass())),
            built: self.built() as f64,
            held: sum(&mut self.balls.iter().map(|b| b.mass)),
            lost: self.f.lost,
            suspended: self.sea.mass_susp(),
        }
    }
    /// March a ray against the ground and everything built.
    pub fn raycast(&self, o: V3, d: V3, max: f32) -> Option<Hit> {
        let d = d.norm();
        let w = Walls(&self.w, &self.dw);
        let has = !w.none();
        let mut t = 0.0;
        while t < max {
            let p = o + d * t;
            let a = p.y - self.f.surf(p.x, p.z);
            let b = if has { w.sample(p) } else { 1.0 };
            if a < 0.003 {
                let n = self.f.normal(p.x, p.z, 0.04);
                return Some(Hit {
                    t,
                    p,
                    n,
                    built: false,
                    wet: self.f.wetness(p.x, p.z),
                });
            }
            if b < 0.003 {
                return Some(Hit {
                    t,
                    p,
                    n: w.grad(p),
                    built: true,
                    wet: 0.5,
                });
            }
            t += if has {
                (a * 0.45).min(b * 0.9)
            } else {
                a * 0.45
            }
            .clamp(0.004, 0.4);
        }
        None
    }
}

/// The beach as ground for the tools shared with the snow (a big rolled ball, and more to come).
impl foreplay_lattice::ground::Ground for Shore {
    fn surf(&self, x: f32, z: f32) -> f32 {
        self.f.surf(x, z)
    }
    fn depth(&self, x: f32, z: f32) -> f32 {
        self.f.depth(x, z)
    }
    /// Sand carries what is built on it: the lowest of the beach round the edge.
    fn footing(&self, x: f32, z: f32, r: f32) -> f32 {
        let low = (0..12)
            .map(|i| (i as f32 * std::f32::consts::TAU / 12.0).sin_cos())
            .map(|(s, c)| self.f.surf(x + s * r, z + c * r))
            .fold(self.f.surf(x, z), f32::min);
        (low - 0.03).max(self.base(x, z))
    }
    /// Damp sand packs, dry and drowned sand do not: the capillary cohesion over its plateau.
    fn packs(&self, x: f32, z: f32) -> f32 {
        clamp(cohesion(self.f.wetness(x, z)) / 1.2, 0.0, 1.0)
    }
    fn carve(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        yaw: f32,
        rough: f32,
    ) -> f32 {
        Shore::carve(self, x, y, z, rx, ry, rz, yaw, rough)
    }
    fn carve_strip(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        hw: f32,
        hl: f32,
        ybot: f32,
        _clear: f32,
        wander: f32,
    ) -> f32 {
        self.carve_quad(x, z, yaw, hw, hl, ybot, wander)
    }
    fn spill(&mut self, x: f32, z: f32, kg: f32, sx: f32, sz: f32, pack: f32) {
        let wet = self.f.wetness(x, z);
        let (loose, lump) = if pack > 0.0 {
            (1.0 - 0.2 * pack, 0.5 + 0.3 * pack)
        } else {
            (1.0, 0.5)
        };
        self.deposit(x, z, kg, sx, sz, 0.0, wet, loose, lump);
    }
    /// The snow's load in kPa, as how far toward packed the skin is pressed.
    fn press(&mut self, x: f32, z: f32, r: f32, kpa: f32, flat: f32) -> f32 {
        Shore::apply_contact(
            self,
            &foreplay_ground::GroundContact {
                flat,
                ..foreplay_ground::GroundContact::paw([x, z], 0.0, r, clamp(kpa, 0.0, 80.0))
            },
        )
    }
    fn plough(
        &mut self,
        a: (f32, f32),
        b: (f32, f32),
        r: f32,
        ybot: f32,
        ahead: f32,
        spray: f32,
        up: f32,
        dt: f32,
    ) -> f32 {
        Shore::plough(self, a.0, a.1, b.0, b.1, r, ybot, ahead, spray, up, dt)
    }
    fn ball(&self, i: usize) -> &Ball {
        &self.balls[i]
    }
    fn ball_mut(&mut self, i: usize) -> &mut Ball {
        &mut self.balls[i]
    }
    fn ball_mesh(&mut self, i: usize) {
        Shore::ball_mesh(self, i, 0.0);
    }
    fn build_ball(&mut self, i: usize, p: V3, q: Q, k: f32) -> f32 {
        let wet = self.f.wetness(p.x, p.z);
        self.world_ball(i, p.x, p.y, p.z, q[0], q[1], q[2], q[3], k, wet)
    }
    fn rng(&mut self) -> &mut Rng {
        &mut self.d.rng
    }
    /// Sand goes by its own wetness; `rho` is the snow's and is not needed.
    fn burst(&mut self, p: V3, v: V3, kg: f32, r: f32, spread: f32, _rho: f32, n: V3) {
        let wet = self.load_wet.unwrap_or_else(|| self.wetness(p.x, p.z));
        Shore::burst(
            self, p.x, p.y, p.z, v.x, v.y, v.z, kg, r, spread, wet, n.x, n.y, n.z,
        );
    }
    /// Too dry or too wet, it does not stand and falls apart.
    fn build_blob(&mut self, b: &Blob, k: f32, kg: f32) -> f32 {
        let wet = self.load_wet.unwrap_or_else(|| self.wetness(b.c.x, b.c.z));
        if cohesion(wet) < 0.4 {
            Shore::burst(
                self, b.c.x, b.c.y, b.c.z, 0.0, 0.0, 0.0, kg, b.r.y, 0.3, wet, 0.0, 1.0, 0.0,
            );
            return 0.0;
        }
        self.lump = *b;
        self.world_add(k, kg, wet)
    }
    fn dig_built(&mut self, b: &Blob, k: f32) -> f32 {
        self.lump = *b;
        let kg = self.world_sub(k);
        if kg > 0.2 {
            self.world_fall(b.c.x, b.c.y, b.c.z, 0.5);
        }
        kg
    }
    fn built_rho(&self) -> f32 {
        self.w.rho
    }
    fn mpm_wake(&mut self, c: V3, dx: f32) -> usize {
        Shore::mpm_wake(self, c.x, c.y, c.z, dx)
    }
    /// Sand packs by its wetness, not by how hard it was thrown together.
    fn mpm_ball(&mut self, b: usize, c: V3, r: f32, kg: f32, v: V3, _pack: f32) {
        let wet = self.load_wet.unwrap_or_else(|| self.wetness(c.x, c.z));
        Shore::mpm_ball(self, b, c.x, c.y, c.z, r, kg, v.x, v.y, v.z, wet);
    }
}
