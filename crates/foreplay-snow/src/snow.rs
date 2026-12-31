//! The whole state of the snow behind one type. Every kilogram has one owner at any moment: the ground,
//! flowing particles, loose pieces, built snow or a ball in somebody's hands.
use crate::debris::*;
use crate::field::*;
use crate::mpm::*;
use crate::util::*;
use crate::volume::*;

type Saved = ((i32, i32, i32), Vec<f32>);
pub const NB: usize = 2;
/// held ball, left handful, roller, stock, shovel load, then eight ready-made handfuls
pub const NBALL: usize = 13;
#[derive(Debug)]
pub struct Snow {
    pub detail: Detail,
    pub f: Field,
    pub d: Debris,
    pub w: World,
    pub b: [Bubble; NB],
    pub balls: Vec<Ball>,
    saved: Vec<Vec<Saved>>,
    pub caps: Vec<Capsule>,
    pub grid: Vec<f32>,
    pub grid_mesh: Mesh,
    pub scratch: Vec<u32>,
    pub start_mass: f64,
    snap: Vec<f32>,
    /// bricks melted so far; every so often one is checked for snow left hanging
    thinned: u32,
}
/// How finely the snow is resolved. The forms, masses and strengths are the same at every setting;
/// only the size of the pieces that carry them changes.
#[derive(Clone, Copy, Debug)]
pub struct Detail {
    /// ground cells a side and their size in metres
    pub cells: usize,
    pub cell: f32,
    /// grid of a bubble of flowing snow, its particle limit, and particle spacing against the browser's
    pub grid: [usize; 3],
    pub particles: usize,
    pub flow: f32,
    pub substeps: u32,
    /// limits on loose pieces and grains, how many grains one browser grain becomes, smallest solid crumb
    pub lumps: usize,
    pub grains: usize,
    pub split: u32,
    pub crumb: f32,
    /// slumping: sweeps per frame and tiles looked at per frame
    pub passes: usize,
    pub tiles: usize,
    /// sleeping pieces that may sink into the ground in one frame; the rest wait a frame, so a
    /// whole burst settling at once does not cost one long frame
    pub settle: usize,
    pub parallel: bool,
}
impl Detail {
    /// Number for number what the browser version computes, on one core.
    pub const BROWSER: Detail = Detail {
        cells: 2048,
        cell: 0.02,
        grid: [48, 40, 48],
        particles: 9000,
        flow: 1.0,
        substeps: 4,
        lumps: 3600,
        grains: 26000,
        split: 1,
        crumb: 0.007,
        passes: 3,
        tiles: 64,
        settle: usize::MAX,
        parallel: false,
    };
    /// Half the cell size, five grains for one, and every core.
    pub const FINE: Detail = Detail {
        cells: 4096,
        cell: 0.01,
        grid: [70, 58, 70],
        particles: 26000,
        flow: 0.7,
        substeps: 6,
        lumps: 9000,
        grains: 160_000,
        split: 5,
        crumb: 0.0045,
        passes: 6,
        tiles: 1024,
        settle: 400,
        parallel: true,
    };
}
impl Snow {
    pub fn new(q: Detail) -> Snow {
        let bubble = || Bubble::new(q.grid, q.particles, q.flow, q.parallel, SnowPack::default());
        let mut f = Field::new(Grid::new(q.cells, q.cell));
        (f.passes, f.parallel) = (q.passes, q.parallel);
        let mut d = Debris::new(q.lumps, q.grains, q.split, q.crumb, q.parallel);
        d.settle = q.settle;
        Snow {
            detail: q,
            f,
            d,
            w: World::new(),
            b: [bubble(), bubble()],
            saved: vec![],
            balls: (0..NBALL).map(|_| Ball::new(0.006)).collect(),
            caps: vec![],
            grid: vec![],
            grid_mesh: Mesh::default(),
            scratch: vec![],
            start_mass: 0.0,
            snap: vec![],
            thinned: 0,
        }
    }
    pub fn reset(&mut self, t: f32) {
        self.f.reset(t);
        self.d.l.clear();
        self.d.g.clear();
        (self.d.celsius, self.d.water) = (t, crate::debris::water(t));
        self.w = World::new();
        for b in self.b.iter_mut() {
            b.p.clear();
            b.awake = false;
            b.material(t);
        }
        for b in self.balls.iter_mut().take(5) {
            b.clear(0.006);
        }
        self.start_mass = self.f.mass();
    }
    pub fn total(&self) -> f64 {
        self.f.mass()
            + self.d.mass() as f64
            + self.b.iter().map(|b| b.mass() as f64).sum::<f64>()
            + (self.w.volume() * self.w.rho) as f64
            + self.balls.iter().map(|b| b.mass as f64).sum::<f64>()
            + self.f.lost
            + self.f.drained
    }
    pub(crate) fn snapshot(&mut self, x: f32, z: f32, r: f32) -> (usize, usize, usize, usize) {
        let Grid { gn, cell, half, .. } = self.f.g;
        let g = |a: f32| (((a + half) / cell) as isize).clamp(1, gn as isize - 2) as usize;
        let (i0, i1, j0, j1) = (g(x - r), g(x + r), g(z - r), g(z + r));
        self.snap.clear();
        for j in j0..=j1 {
            for i in i0..=i1 {
                self.snap.push(self.f.h[j * gn + i]);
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
        let Grid { gn, cell, half, .. } = self.f.g;
        let (i0, i1, j0, j1) = bb;
        let dx = self.b[bi].dx;
        let s = (dx * 0.5).max(cell * 0.5);
        let wn = i1 - i0 + 1;
        let mut pts = vec![];
        let (x0, x1) = (i0 as f32 * cell - half, i1 as f32 * cell - half);
        let (z0, z1) = (j0 as f32 * cell - half, j1 as f32 * cell - half);
        let mut z = z0;
        while z <= z1 {
            let mut x = x0;
            while x <= x1 {
                let i = (((x + half) / cell).round() as usize).clamp(i0, i1);
                let j = (((z + half) / cell).round() as usize).clamp(j0, j1);
                let k = j * gn + i;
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
        let room = self.b[bi].max - self.b[bi].p.len();
        let keep = (room as f32 / pts.len() as f32).min(1.0);
        let n = (pts.len() as f32 * keep).max(1.0);
        let m = kg / n;
        let rho = (m / (s * s * s) * keep).clamp(60.0, 600.0);
        let mut left = kg;
        let mut acc = 0.0;
        for p in pts {
            acc += keep;
            if acc < 1.0 {
                continue;
            }
            acc -= 1.0;
            let j = v3(self.d.rng.s(), self.d.rng.s(), self.d.rng.s());
            if self.b[bi].add(p + j * (s * 0.35), v + j * jit, m, rho, 1.0) {
                left -= m;
            }
        }
        left.max(0.0)
    }
    /// Return `kg` that found no other home to the ground at (x, z).
    pub(crate) fn settle(&mut self, x: f32, z: f32, kg: f32, r: f32) {
        if kg > 1e-7 {
            self.f.deposit(x, z, kg, r, r, 0.0, 190.0, 1.0, 0.6);
        }
    }
    /// Advance everything by one frame of `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        let budget = self.detail.substeps;
        let has = !self.w.bricks.is_empty();
        for bi in 0..NB {
            if !self.b[bi].awake {
                continue;
            }
            let (f, w) = (&self.f, &self.w);
            let b = &mut self.b[bi];
            b.sample_ground(|x, z| (f.surf(x, z), f.normal(x, z, 0.04)));
            let n = ((dt / b.dt_max()).ceil() as u32).clamp(1, budget);
            let h = (dt / n as f32).min(b.dt_max());
            b.substeps = n;
            let (lo, hi) = b.reach();
            let at = |q: [usize; 3]| b.org + v3(q[0] as f32, q[1] as f32, q[2] as f32) * b.dx;
            let has = has && w.near(at(lo), at(hi));
            if has {
                b.new_frame();
            }
            for _ in 0..n {
                b.step(h, &self.caps, |p| w.sample(p), |p| w.grad(p), has);
            }
            // sleep: hand settled snow back to the ground, a share per frame so nothing pops
            let calm = b.p.iter().filter(|p| p.still > 0.15).count() * 10 > b.p.len() * 8;
            let bake = if b.age > 5.0 {
                0.12
            } else if b.age > 0.6 && calm {
                0.06
            } else {
                0.0
            };
            let mut i = 0;
            let dx = b.dx;
            while i < self.b[bi].p.len() {
                let p = self.b[bi].p[i];
                let near = p.x.y < self.f.surf(p.x.x, p.x.z) + dx * 3.0;
                if (p.still > 0.35 && near && self.d.rng.f() < 0.05)
                    || (bake > 0.0 && self.d.rng.f() < bake)
                {
                    self.b[bi].p.swap_remove(i);
                    if near {
                        let r = (dx * 0.62).max(self.f.g.cell * 0.9);
                        self.f.deposit(
                            p.x.x,
                            p.x.z,
                            p.kg,
                            r,
                            r,
                            0.0,
                            (p.kg / p.vol * 1.1).clamp(90.0, 450.0),
                            0.8,
                            0.4,
                        );
                    } else if !self.d.grain(p.x, p.v, 0.005, p.kg, 6.0, false) {
                        self.settle(p.x.x, p.x.z, p.kg, 0.05);
                    }
                    continue;
                }
                i += 1;
            }
            if self.b[bi].p.is_empty() && self.b[bi].age > 0.5 {
                self.b[bi].awake = false;
            }
        }
        self.melt(dt);
        self.d.step(dt, &mut self.f, &self.w);
        self.f.relax(self.detail.tiles);
    }
}

/// What a ray met first.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    pub p: V3,
    pub n: V3,
    /// on built snow, not on the ground
    pub built: bool,
}
/// Where the snow is, in kilograms.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ledger {
    pub total: f64,
    /// total less what the scene began with: snow made or lost by mistake
    pub drift: f64,
    pub ground: f64,
    pub loose: f64,
    pub flowing: f64,
    pub built: f64,
    pub held: f64,
    /// melt water that ran away
    pub drained: f64,
}

impl Snow {
    pub fn set_temp(&mut self, t: f32) {
        self.f.temp = t;
        for b in self.b.iter_mut() {
            b.material(t);
        }
    }
    /// One step of the weather: the ground, then what is built. What has lost its footing falls.
    pub fn melt(&mut self, dt: f32) {
        self.f.melt(dt, &self.w);
        self.w.melted += self.f.melt_depth(dt, self.w.rho);
        for (c, kg) in self.w.melt(4) {
            self.f.drained += kg as f64;
            self.f.trickle(c.x, c.z, kg);
            self.thinned += 1;
            if self.thinned.is_multiple_of(12) {
                self.world_fall(c, 0.9);
            }
        }
    }
    /// Water that ran off something melting outside the ground: a ball in the hand, one being rolled.
    pub fn drip(&mut self, kg: f32) {
        self.f.drained += kg as f64;
    }
    pub fn ledger(&self) -> Ledger {
        let total = self.total();
        Ledger {
            total,
            drift: total - self.start_mass,
            ground: self.f.mass(),
            loose: self.d.mass() as f64,
            flowing: self.b.iter().map(|b| b.mass() as f64).sum(),
            built: (self.w.volume() * self.w.rho) as f64,
            held: self.balls.iter().map(|b| b.mass as f64).sum(),
            drained: self.f.drained,
        }
    }
    /// Snow that enters from outside the books (off a tree, out of the sky).
    pub fn source(&mut self, kg: f32) {
        self.start_mass += kg as f64;
    }
    /// Wind-aware, mass-conserving snowfall booked into the ledger so [`Self::ledger`] drift stays zero.
    pub fn snowfall_wind(
        &mut self,
        kg_m2: f32,
        rng: &mut Rng,
        tiles: usize,
        wind: [f32; 2],
    ) -> f64 {
        let added = self.f.snowfall_wind(kg_m2, rng, tiles, wind);
        self.start_mass += added;
        added
    }
    pub fn props(&self) -> Props {
        props(self.f.temp)
    }

    // ---- ground ----
    /// Keep the built snow as scene `k`, or bring it back (scenery: it counts as there from the start).
    pub fn world_save(&mut self, k: usize) {
        while self.saved.len() <= k {
            self.saved.push(vec![]);
        }
        self.saved[k] = self
            .w
            .bricks
            .iter()
            .map(|b| (b.key, b.phi.clone()))
            .collect();
    }
    pub fn world_load(&mut self, k: usize) {
        self.w = World::new();
        for (key, phi) in &self.saved[k] {
            self.w.map.insert(*key, self.w.bricks.len());
            self.w.bricks.push(Brick {
                key: *key,
                phi: phi.clone(),
                dirty: true,
                solid: 0,
                melted: 0.0,
            });
        }
        self.start_mass += (self.w.volume() * self.w.rho) as f64;
    }
    pub fn stamp_foot(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        len: f32,
        wid: f32,
        kpa: f32,
        seed: u32,
    ) -> StampOut {
        let r = self.f.stamp_foot(x, z, yaw, len, wid, kpa, seed);
        // powder kicked up at the collar; taken out of the ground so the books balance
        let coh = self.f.props_at(x, z).cohesion;
        let (sn, cs) = (yaw.dsin(), yaw.dcos());
        if r.sink > 0.03 {
            let kg = self.f.carve(
                x + sn * len * 0.55,
                self.f.surf(x + sn * len * 0.55, z + cs * len * 0.55) + 0.02,
                z + cs * len * 0.55,
                0.05,
                0.035,
                0.04,
                yaw,
                1.0,
            );
            let p = v3(
                x + sn * len * 0.5,
                self.f.surf(x, z) + r.sink * 0.8,
                z + cs * len * 0.5,
            );
            let left = self.d.burst(
                p,
                v3(sn * 0.7, 0.9, cs * 0.7),
                kg,
                0.05,
                0.5,
                coh * 0.7,
                200.0,
                v3(0.0, 1.0, 0.0),
            );
            self.settle(x, z, left, 0.06);
        }
        if r.broke > 0.0 {
            // wind crust snaps into plates around the hole
            for _ in 0..(9.0 * r.broke) as i32 {
                let a = self.d.rng.f() * 6.283;
                let q = 0.10 + 0.13 * self.d.rng.f();
                let (px, pz) = (x + a.dcos() * q, z + a.dsin() * q);
                let rr = 0.022 + 0.035 * self.d.rng.f();
                let y = self.f.surf(px, pz);
                let kg = self
                    .f
                    .carve(px, y + 0.012, pz, rr * 1.1, 0.034, rr * 1.1, a, 0.8);
                let v = v3(a.dcos() * 0.5, 1.0 + 0.9 * self.d.rng.f(), a.dsin() * 0.5);
                if kg > 0.0 && !self.d.lump(v3(px, y + 0.03, pz), v, rr, kg, 1.3, 0.3) {
                    self.settle(px, pz, kg, 0.05);
                }
            }
        }
        r
    }
    /// Push a round body through the snow and throw a share of it as chunks and powder.
    pub fn plough(
        &mut self,
        (ax, az): (f32, f32),
        (bx, bz): (f32, f32),
        r: f32,
        ybot: f32,
        ahead: f32,
        spray: f32,
        up: f32,
        dt: f32,
    ) -> f32 {
        let coh = self.f.props_at(bx, bz).cohesion;
        let (m, keep) = self.f.plough(ax, az, bx, bz, r, ybot, ahead, spray);
        if keep > 1e-5 {
            let v = v3((bx - ax) / dt, 0.0, (bz - az) / dt);
            let u = v.norm();
            let sp = v.len();
            let y = self.f.surf(bx, bz) + r * 0.35;
            let c = v3(bx + u.x * r, y, bz + u.z * r);
            let left = self.d.burst(
                c,
                u * (sp * 1.05) + v3(0.0, up, 0.0),
                keep,
                r * 0.8,
                0.3 + sp * 0.35,
                coh * 0.9,
                190.0,
                v3(0.0, 1.0, 0.0),
            );
            self.settle(c.x, c.z, left, r * 0.6);
        }
        m
    }

    // ---- loose snow ----
    pub fn burst(&mut self, p: V3, v: V3, kg: f32, r: f32, spread: f32, rho: f32, n: V3) {
        let coh = self.f.props_at(p.x, p.z).cohesion;
        let left = self.d.burst(p, v, kg, r, spread, coh, rho, n);
        self.settle(p.x, p.z, left, r.max(0.05));
    }
    pub fn lump(&mut self, p: V3, v: V3, r: f32, kg: f32, hard: f32, plate: f32) {
        if !self.d.lump(p, v, r, kg, hard, plate) {
            self.settle(p.x, p.z, kg, r);
        }
    }
    pub fn grain(&mut self, p: V3, v: V3, r: f32, kg: f32, life: f32, mist: bool) {
        if !self.d.grain(p, v, r, kg, life, mist) {
            self.settle(p.x, p.z, kg, 0.03);
        }
    }

    // ---- flowing snow ----
    pub fn cap(&mut self, a: V3, b: V3, r: f32, v: V3, stick: f32) {
        if self.caps.len() < 40 {
            self.caps.push(Capsule { a, b, r, v, stick });
        }
    }
    /// Pick a free bubble (or the oldest) and centre it. Snow in a recycled bubble is baked first.
    pub fn mpm_wake(&mut self, c: V3, dx: f32) -> usize {
        let dx = dx * self.detail.flow;
        // reuse a bubble that already covers this place
        for b in &mut self.b {
            if b.awake && (b.dx - dx).abs() < 1e-4 {
                let [gx, gy, gz] = b.n;
                let q = b.org
                    + v3(
                        gx as f32 * dx * 0.5,
                        gy as f32 * dx * 0.38,
                        gz as f32 * dx * 0.5,
                    )
                    - c;
                if q.x.abs().max(q.z.abs()) < gx as f32 * dx * 0.16
                    && q.y.abs() < gy as f32 * dx * 0.2
                {
                    b.age = b.age.min(0.3);
                    return if std::ptr::eq(b, &self.b[0]) { 0 } else { 1 };
                }
            }
        }
        let i = (0..NB)
            .find(|&i| !self.b[i].awake)
            .unwrap_or(if self.b[0].age > self.b[1].age { 0 } else { 1 });
        let ps = std::mem::take(&mut self.b[i].p);
        for p in &ps {
            if !self.d.grain(p.x, p.v, 0.006, p.kg, 6.0, false) {
                self.f
                    .deposit(p.x.x, p.x.z, p.kg, 0.04, 0.04, 0.0, 200.0, 0.9, 0.3);
            }
        }
        let t = self.f.temp_at(c.x, c.z);
        self.b[i].material(t);
        self.b[i].wake(c, dx);
        i
    }
    /// Carve an ellipsoid out of the ground and set it flowing. Returns kg set moving.
    pub fn mpm_scoop(&mut self, b: usize, c: V3, r: V3, yaw: f32, v: V3) -> f32 {
        let bb = self.snapshot(c.x, c.z, r.x.max(r.z) + 0.06);
        let kg = self.f.carve(c.x, c.y, c.z, r.x, r.y, r.z, yaw, 0.7);
        let left = self.wake_diff(b, bb, kg, v, 0.15);
        self.settle(c.x, c.z, left, r.x);
        kg
    }
    /// Drop a packed ball of snow into the bubble as particles.
    pub fn mpm_ball(&mut self, b: usize, c: V3, r: f32, kg: f32, v: V3, pack: f32) {
        let fine = self.detail.flow;
        let sp = (r * r * r * 4.18879 / 900.0)
            .dcbrt()
            .max(self.b[b].dx / fine * 0.3)
            * fine;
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
            let j = self.d.rng.dir() * (sp * 0.3);
            if self.b[b].add(c + *p + j, v, m, m / (sp * sp * sp), 1.0 - 0.12 * pack) {
                left -= m;
            }
        }
        self.settle(c.x, c.z, left.max(0.0), 0.06);
    }
    /// Let a cupped hand or a shovel keep the flowing snow inside a sphere: returns kg taken out.
    pub fn mpm_take(&mut self, c: V3, r: f32, max_kg: f32) -> f32 {
        let mut kg = 0.0;
        for b in self.b.iter_mut() {
            let mut i = 0;
            while i < b.p.len() {
                if kg < max_kg && (b.p[i].x - c).len() < r {
                    kg += b.p[i].kg;
                    b.p.swap_remove(i);
                } else {
                    i += 1;
                }
            }
        }
        kg
    }
    pub fn flowing(&self) -> usize {
        self.b.iter().map(|b| b.p.len()).sum()
    }

    // ---- balls ----
    /// Mesh into the ball's own buffers; `join` merges a lump live with that neck width.
    pub fn ball_mesh(&mut self, i: usize, join: Option<(&Blob, f32)>) {
        self.balls[i].remesh(join, &mut self.scratch);
    }
    /// Ball `j` pressed into ball `i`, placed at `c`, turned by `q` and squashed by `sq` across and along
    /// its z. Without `kg` it is only meshed that way; with it, it becomes part of `i`.
    pub fn ball_join(
        &mut self,
        i: usize,
        j: usize,
        c: V3,
        q: Q,
        sq: (f32, f32),
        k: f32,
        kg: Option<f32>,
    ) {
        let o = std::mem::replace(&mut self.balls[j], Ball::empty());
        self.balls[i].join(&o, c, q, sq, k);
        self.balls[j] = o;
        match kg {
            Some(kg) => self.balls[i].keep(kg),
            None => self.balls[i].remesh_joined(&mut self.scratch),
        }
    }
    pub fn ball_copy(&mut self, i: usize, j: usize) {
        let o = std::mem::replace(&mut self.balls[j], Ball::empty());
        let b = &mut self.balls[i];
        b.phi.copy_from_slice(&o.phi);
        (b.vox, b.r, b.mass, b.pack) = (o.vox, o.r, o.mass, o.pack);
        self.balls[j] = o;
    }
    /// Empty a ball and return its mass (it is about to become something else).
    pub fn ball_take(&mut self, i: usize) -> f32 {
        std::mem::take(&mut self.balls[i].mass)
    }

    // ---- built snow ----
    /// Union a lump into the built volume. `kg` is what the caller holds; packed density varies, so any
    /// difference is booked. Without it the lump is scenery that was there before play began.
    pub fn world_add(&mut self, b: &Blob, k: f32, kg: Option<f32>) -> f32 {
        let used = self.w.add(b, k);
        match kg {
            None => self.start_mass += used as f64,
            Some(kg) => self.f.lost += (kg - used) as f64,
        }
        used
    }
    pub fn world_sub(&mut self, b: &Blob, k: f32) -> f32 {
        self.w.sub(b, k)
    }
    pub fn world_ball(&mut self, i: usize, p: V3, q: Q, k: f32) -> f32 {
        let used = self.w.stamp_ball(&self.balls[i], p, q, k);
        let kg = std::mem::take(&mut self.balls[i].mass);
        self.f.lost += (kg - used) as f64;
        used
    }
    pub fn world_pad(&mut self, p: V3, r: f32, amount: f32) {
        let v0 = self.w.volume();
        self.w.pad(p, r, amount);
        self.f.lost += ((v0 - self.w.volume()) * self.w.rho) as f64;
    }
    /// Blast a hole: the removed snow leaves as chunks, then anything unsupported falls.
    pub fn world_blast(&mut self, p: V3, r: f32, v: V3, n: V3) -> f32 {
        let seed = self.d.rng.f() * 100.0;
        let q = qnorm([
            self.d.rng.s(),
            self.d.rng.s(),
            self.d.rng.s(),
            self.d.rng.s(),
        ]);
        let b = Blob {
            c: p,
            r: v3(r, r * 0.8, r),
            q,
            rough: 0.7,
            facets: 0.4,
            seed,
        };
        let kg = self.w.sub(&b, VOX * 0.7);
        if kg > 0.0 {
            let coh = props(self.f.temp).cohesion.max(0.6);
            let left = self.d.burst(
                p + n * (r * 0.6),
                v * 0.12 + n * 1.2,
                kg,
                r,
                1.6,
                coh,
                330.0,
                n,
            );
            self.settle(p.x + n.x * r, p.z + n.z * r, left, r);
            self.world_fall(p, 2.0);
        }
        kg
    }
    /// Drop whatever built snow near `c` no longer rests on anything.
    pub fn world_fall(&mut self, c: V3, r: f32) -> usize {
        let f = &self.f;
        let c = self.w.detach(c, r, |x, z| f.surf(x, z));
        let n = c.len();
        for (p, r, kg) in c {
            let v = v3(self.d.rng.s() * 0.2, 0.0, self.d.rng.s() * 0.2);
            if !self.d.lump(p, v, r, kg, 1.1, 1.0) {
                self.settle(p.x, p.z, kg, r);
            }
        }
        n
    }
    /// March a ray against ground snow and built snow.
    pub fn raycast(&self, o: V3, d: V3, max: f32) -> Option<Hit> {
        let d = d.norm();
        let has = !self.w.bricks.is_empty();
        let mut t = 0.0;
        while t < max {
            let p = o + d * t;
            let a = p.y - self.f.surf(p.x, p.z);
            let b = if has { self.w.sample(p) } else { 1.0 };
            if a < 0.003 || b < 0.003 {
                let built = a >= 0.003;
                return Some(Hit {
                    t,
                    p,
                    n: if built {
                        self.w.grad(p)
                    } else {
                        self.f.normal(p.x, p.z, 0.04)
                    },
                    built,
                });
            }
            t += (a * 0.45).min(b * 0.9).clamp(0.004, 0.4);
        }
        None
    }

    // ---- generic mesher, used at start-up for gloves, bodies, lumps and splats ----
    /// Mesh any distance function between two corners.
    pub fn mesh_sdf<F: Fn(V3) -> f32 + Sync + Send>(
        &mut self,
        lo: V3,
        hi: V3,
        vox: f32,
        f: F,
    ) -> Mesh {
        let n = |a: f32, b: f32| ((b - a) / vox).ceil() as usize + 3;
        let d = [n(lo.x, hi.x), n(lo.y, hi.y), n(lo.z, hi.z)];
        self.grid.clear();
        self.grid.resize(d[0] * d[1] * d[2], 1.0);
        slices(true, &mut self.grid, d[0] * d[1], |k, a| {
            for (q, o) in a.iter_mut().enumerate() {
                *o = f(lo
                    + v3(
                        (q % d[0]) as f32 - 1.0,
                        (q / d[0]) as f32 - 1.0,
                        k as f32 - 1.0,
                    ) * vox);
            }
        });
        let mut m = Mesh::default();
        surface_nets(
            &self.grid,
            d,
            vox,
            lo - v3(vox, vox, vox),
            [1; 3],
            [d[0] - 2, d[1] - 2, d[2] - 2],
            &mut self.scratch,
            &mut m,
        );
        m
    }
    /// Unit lump with its own facets and roughness, meshed at n^3.
    pub fn lump_mesh(&mut self, n: usize, seed: f32, facets: f32, rough: f32, r: V3) -> Mesh {
        // the box has to hold all of it and the cells at its edge that are never meshed, or the
        // piece is cut open where it sticks out
        let half = r.x.max(r.y).max(r.z) * (1.0 + rough * 0.6);
        let vox = 2.0 * half / (n as f32 - 1.0);
        let (half, n) = (half + vox * 2.1, n + 5);
        let b = Blob {
            c: v3(0.0, 0.0, 0.0),
            r,
            q: [0.0, 0.0, 0.0, 1.0],
            rough,
            facets,
            seed,
        }
        .shape();
        self.grid.clear();
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    self.grid
                        .push(b.sd(v3(i as f32, j as f32, k as f32) * vox - v3(half, half, half)));
                }
            }
        }
        let mut m = Mesh::default();
        surface_nets(
            &self.grid,
            [n; 3],
            vox,
            v3(-half, -half, -half),
            [1; 3],
            [n - 2; 3],
            &mut self.scratch,
            &mut m,
        );
        m
    }
    /// Impact splat: a mound, radial fingers and satellite blobs on the plane y = 0.
    pub fn splat_mesh(&mut self, n: usize, seed: f32) -> Mesh {
        let ny = n / 3 + 4;
        let vox = 3.2 / (n as f32 - 1.0);
        let mut rg = Rng((seed * 7919.0) as u32 | 1);
        let mut parts: Vec<(V3, V3, f32)> = vec![(v3(0.0, 0.05, 0.0), v3(0.0, 0.05, 0.0), 0.40)];
        for i in 0..13 {
            let a = i as f32 / 13.0 * 6.283 + rg.s() * 0.25;
            let l = 0.55 + 0.85 * rg.f().dpowf(1.4);
            let d = v3(a.dcos(), 0.0, a.dsin());
            parts.push((d * 0.25 + v3(0.0, 0.04, 0.0), d * l, 0.055 + 0.085 * rg.f()));
            if rg.f() > 0.35 {
                let q = l + 0.12 + 0.25 * rg.f();
                parts.push((d * q, d * (q + 0.05), 0.03 + 0.05 * rg.f()));
            }
        }
        self.grid.clear();
        for k in 0..n {
            for j in 0..ny {
                for i in 0..n {
                    let p = v3(i as f32, j as f32, k as f32) * vox - v3(1.6, 3.0 * vox, 1.6);
                    let mut d = 1.0f32;
                    for (a, b, r) in &parts {
                        let ab = *b - *a;
                        let t = clamp((p - *a).dot(ab) / ab.dot(ab).max(1e-6), 0.0, 1.0);
                        let mut q = p - (*a + ab * t);
                        q.y *= 1.9;
                        d = smin(d, q.len() - r * (1.0 - 0.45 * t), 0.09);
                    }
                    d += 0.045 * fbm3(p * 9.0 + v3(seed, 0.0, 0.0), 3) + 0.02 * vn3(p * 22.0);
                    self.grid.push(d.max(-(p.y + vox * 1.2)));
                }
            }
        }
        let mut m = Mesh::default();
        surface_nets(
            &self.grid,
            [n, ny, n],
            vox,
            v3(-1.6, -3.0 * vox, -1.6),
            [1; 3],
            [n - 2, ny - 2, n - 2],
            &mut self.scratch,
            &mut m,
        );
        m
    }
}

/// The snow as ground for the shared tools.
impl foreplay_lattice::ground::Ground for Snow {
    fn surf(&self, x: f32, z: f32) -> f32 {
        self.f.surf(x, z)
    }
    fn depth(&self, x: f32, z: f32) -> f32 {
        self.f.depth(x, z)
    }
    fn base(&self, x: f32, z: f32) -> f32 {
        self.f.ground_h(x, z)
    }
    fn packs(&self, x: f32, z: f32) -> f32 {
        self.f.props_at(x, z).cohesion
    }
    fn burst(&mut self, p: V3, v: V3, kg: f32, r: f32, spread: f32, rho: f32, n: V3) {
        Snow::burst(self, p, v, kg, r, spread, rho, n)
    }
    fn build_blob(&mut self, b: &Blob, k: f32, kg: f32) -> f32 {
        self.world_add(b, k, Some(kg))
    }
    fn dig_built(&mut self, b: &Blob, k: f32) -> f32 {
        self.world_sub(b, k)
    }
    fn built_rho(&self) -> f32 {
        self.w.rho
    }
    fn mpm_wake(&mut self, c: V3, dx: f32) -> usize {
        Snow::mpm_wake(self, c, dx)
    }
    fn mpm_ball(&mut self, b: usize, c: V3, r: f32, kg: f32, v: V3, pack: f32) {
        Snow::mpm_ball(self, b, c, r, kg, v, pack)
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
        self.f.carve(x, y, z, rx, ry, rz, yaw, rough)
    }
    fn carve_strip(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        hw: f32,
        hl: f32,
        ybot: f32,
        clear: f32,
        wander: f32,
    ) -> f32 {
        self.f.carve_quad(x, z, yaw, hw, hl, ybot, clear, wander)
    }
    fn spill(&mut self, x: f32, z: f32, kg: f32, sx: f32, sz: f32, pack: f32) {
        let (rho, loose, lump) = if pack > 0.0 {
            (200.0 + 100.0 * pack, 1.0 - 0.2 * pack, 0.5 + 0.3 * pack)
        } else {
            (200.0, 1.0, 0.5)
        };
        self.f.deposit(x, z, kg, sx, sz, 0.0, rho, loose, lump);
    }
    fn press(&mut self, x: f32, z: f32, r: f32, kpa: f32, flat: f32) -> f32 {
        self.f.apply_contact(&foreplay_ground::GroundContact {
            flat,
            ..foreplay_ground::GroundContact::paw([x, z], 0.0, r, kpa)
        })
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
        Snow::plough(self, a, b, r, ybot, ahead, spray, up, dt)
    }
    fn ball(&self, i: usize) -> &Ball {
        &self.balls[i]
    }
    fn ball_mut(&mut self, i: usize) -> &mut Ball {
        &mut self.balls[i]
    }
    fn ball_mesh(&mut self, i: usize) {
        Snow::ball_mesh(self, i, None)
    }
    fn build_ball(&mut self, i: usize, p: V3, q: Q, k: f32) -> f32 {
        self.world_ball(i, p, q, k)
    }
    fn rng(&mut self) -> &mut Rng {
        &mut self.d.rng
    }
}
