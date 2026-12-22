//! Shallow water over live sand: a staggered momentum-conserving scheme (Stelling and Duinmeijer
//! 2003, the family used by SWASH and XBeach) at 10 cm, with foam, suspended sand, a water table
//! and soaking. Sea at -z. The still water line starts at z = -4 m.
use crate::field::{CELL, DX, Damp, Field, HALF, N, NT, R, TILE};
use crate::util::*;
use foreplay_wetness::Material;

/// The sand's wetting and drying numbers, shared with every other wet surface.
const SAND: Material = Material::SAND;

pub const NX: usize = N / R;
pub const NZ: usize = 280;
pub const Z0: f32 = 7.6 - NZ as f32 * DX; // -20.4
pub const NC: usize = NX * NZ;
const G: f32 = 9.81;
pub const EPS: f32 = 0.0008; // thinner than this does not flow
pub const NW: usize = 5;

/// Smoothstep without branches.
#[inline(always)]
fn sm(a: f32, b: f32, x: f32) -> f32 {
    let t = (x - a) * (1.0 / (b - a));
    let t = pick(t > 0.0, t, 0.0);
    let t = pick(t < 1.0, t, 1.0);
    t * t * (3.0 - 2.0 * t)
}
/// One swell component, shared with the renderer so that the open sea and the grid agree.
#[derive(Debug, Clone, Copy, Default)]
pub struct Swell {
    pub amp: f32,
    pub om: f32,
    pub ph: f64,
    pub kx: f32, // whole number of half waves along the shore, so the side walls stay mirrors
}
#[derive(Debug, Clone)]
pub struct Water {
    pub bed: Vec<f32>,
    pub h: Vec<f32>,
    pub u: Vec<f32>, // on the face towards +x
    pub v: Vec<f32>, // on the face towards +z
    pub foam: Vec<f32>,
    pub lace: Vec<f32>, // foam left lying on the sand
    pub susp: Vec<f32>, // kg/m2
    pub obst: Vec<f32>, // top of built sand, or -9
    pub gnd: Vec<f32>,  // the bed without what is built on it
    pub smooth_k: Vec<f32>,
    pub pick: Vec<f32>,
    zeta: Vec<f32>,
    qx: Vec<f32>,
    qz: Vec<f32>,
    tmp: Vec<f32>,
    tmp2: Vec<f32>,
    pub swell: [Swell; NW],
    pub level: f32,  // tide
    pub height: f32, // wave height scale
    pub time: f64,
    pub top: usize, // highest wet row
    pub lost: f64,  // m3 of water gained or lost by clamping
    pub soaked: f64,
    pub out_a: Vec<f32>,
    pub out_b: Vec<f32>,
    pub runup: f32, // landward z of the water edge near x = 0, for sound and play
    pub surge: f32, // how hard the front is running, for sound
    tickno: usize,
    owed: f32,
    spent: f32,
}
type Row = [f32; NX];
#[inline(always)]
fn row(a: &[f32], j: usize) -> &Row {
    a[j * NX..(j + 1) * NX].try_into().unwrap()
}
#[inline(always)]
fn row_mut(a: &mut [f32], j: usize) -> &mut Row {
    (&mut a[j * NX..(j + 1) * NX]).try_into().unwrap()
}
#[inline(always)]
fn pick(c: bool, a: f32, b: f32) -> f32 {
    if c { a } else { b }
}

impl Water {
    pub fn new() -> Water {
        let z = || vec![0.0f32; NC];
        Water {
            bed: z(),
            h: z(),
            u: z(),
            v: z(),
            foam: z(),
            lace: z(),
            susp: z(),
            obst: vec![-9.0; NC],
            gnd: z(),
            smooth_k: z(),
            pick: z(),
            zeta: z(),
            qx: z(),
            qz: z(),
            tmp: z(),
            tmp2: z(),
            swell: [Swell::default(); NW],
            level: 0.0,
            height: 1.0,
            time: 0.0,
            top: 0,
            lost: 0.0,
            soaked: 0.0,
            out_a: vec![0.0; NC * 4],
            out_b: vec![0.0; NC * 4],
            runup: -4.0,
            surge: 0.0,
            tickno: 0,
            owed: 0.0,
            spent: 0.0,
        }
    }
    pub fn reset(&mut self, f: &mut Field) {
        self.time = 0.0;
        self.lost = 0.0;
        self.soaked = 0.0;
        // two close long swells make sets, a shorter one and two crossed ones keep crests uneven
        let s = |amp, t: f32, ph, kx| Swell {
            amp,
            om: 6.28318 / t,
            ph,
            kx,
        };
        self.swell = [
            s(0.200, 7.4, 0.0, 0.0),
            s(0.110, 6.1, 1.3, 0.0),
            s(0.050, 4.3, 2.1, 1.0),
            s(0.045, 5.2, 4.0, 2.0),
            s(0.030, 3.4, 0.7, 3.0),
        ];
        self.rebed(f, true);
        for a in [
            &mut self.u,
            &mut self.v,
            &mut self.foam,
            &mut self.lace,
            &mut self.susp,
            &mut self.smooth_k,
            &mut self.pick,
        ] {
            a.fill(0.0);
        }
        self.obst.fill(-9.0);
        for k in 0..NC {
            self.h[k] = (self.level - self.bed[k]).max(0.0);
        }
        self.table_reset(f);
        self.top = NZ - 2;
    }
    pub fn table_reset(&mut self, f: &mut Field) {
        for k in 0..NC {
            let t = self.table_eq(k);
            f.damp.table[k] = t;
            // the face starts as the last tide left it
            f.damp.skin[k] = smooth(0.75, 0.35, self.bed[k] - self.level);
            f.damp.zeta[k] = if self.h[k] > 0.002 {
                self.bed[k] + self.h[k]
            } else {
                -9.0
            };
        }
    }
    /// Resting water table: the sea, a little superelevated under the beach by the waves.
    #[inline(always)]
    fn table_eq(&self, k: usize) -> f32 {
        let y =
            self.gnd[k].min(crate::field::profile(Z0 + (k / NX) as f32 * DX) + 0.3) - self.level;
        self.level + if y > 0.0 { (0.55 * y).min(0.36) } else { 0.0 }
    }
    #[inline(always)]
    pub fn xz(k: usize) -> (f32, f32) {
        // centre of the 8 x 8 fine samples a coarse cell covers
        (
            (k % NX) as f32 * DX - HALF + 3.5 * CELL,
            Z0 + (k / NX) as f32 * DX + 3.5 * CELL,
        )
    }
    pub fn cell(x: f32, z: f32) -> usize {
        let i = (((x + HALF) / DX) as isize).clamp(0, NX as isize - 1) as usize;
        let j = (((z - Z0) / DX) as isize).clamp(0, NZ as isize - 1) as usize;
        j * NX + i
    }
    /// Average the fine heights back onto the water grid.
    pub fn rebed(&mut self, f: &mut Field, all: bool) {
        // first fine row and tile offsets: the sand square starts at -HALF, inside the water grid
        let j0 = ((-HALF - Z0) / DX).round() as usize;
        if all {
            for k in 0..j0 * NX {
                let (x, z) = Water::xz(k);
                self.bed[k] = crate::field::base_at(x, z);
            }
        }
        for t in 0..NT * NT {
            if f.rebed[t] == 0 && !all {
                continue;
            }
            f.rebed[t] = 0;
            let (ti, tj) = (t % NT, t / NT);
            for cj in 0..TILE / R {
                let row = j0 + tj * (TILE / R) + cj;
                if row >= NZ {
                    break;
                }
                for ci in 0..TILE / R {
                    let mut s = 0.0;
                    for j in 0..R {
                        let k = (tj * TILE + cj * R + j) * N + ti * TILE + ci * R;
                        for i in 0..R {
                            s += f.ground[k + i] + f.h[k + i];
                        }
                    }
                    let c = row * NX + ti * (TILE / R) + ci;
                    self.gnd[c] = s / (R * R) as f32;
                    self.bed[c] = self.gnd[c].max(self.obst[c]);
                }
            }
        }
    }
    pub fn incoming(&self, x: f32, t: f64) -> f32 {
        let mut e = 0.0;
        for s in &self.swell {
            let c = if s.kx > 0.0 {
                (std::f32::consts::PI * s.kx * (x + HALF) / (2.0 * HALF)).dcos()
            } else {
                1.0
            };
            e += s.amp * c * libm::cos((s.om as f64 * t + s.ph) % std::f64::consts::TAU) as f32;
        }
        // shoaled swell stands taller and narrower than a sine
        let a = e * self.height;
        a + 0.55 * a * a.abs()
    }
    /// Discharge through the faces, with the depth taken from upstream.
    fn fluxes(&mut self, top: usize) {
        for j in 0..top {
            let (h, hu, u, v) = (
                row(&self.h, j),
                row(&self.h, j + 1),
                row(&self.u, j),
                row(&self.v, j),
            );
            let qx = row_mut(&mut self.qx, j);
            for i in 0..NX - 1 {
                qx[i] = u[i] * pick(u[i] > 0.0, h[i], h[i + 1]);
            }
            qx[NX - 1] = 0.0;
            let qz = row_mut(&mut self.qz, j);
            for i in 0..NX {
                qz[i] = v[i] * pick(v[i] > 0.0, h[i], hu[i]);
            }
        }
    }
    /// One explicit step. `dt` must keep (|u| + sqrt(gh)) dt / DX below one.
    pub fn substep(&mut self, dt: f32) {
        let top = (self.top + 3).min(NZ - 1);
        let idx = 1.0 / DX;
        for j in 0..=top {
            let (b, h, z) = (
                row(&self.bed, j),
                row(&self.h, j),
                row_mut(&mut self.zeta, j),
            );
            for i in 0..NX {
                z[i] = b[i] + h[i];
            }
        }
        self.fluxes(top);
        // momentum: pressure, upwind advection, implicit friction
        let vmax = 0.42 * DX / dt;
        let gd = G * dt * idx;
        let di = dt * idx;
        const CF: f32 = 0.012;
        for j in 1..top {
            {
                let (z, b, h) = (row(&self.zeta, j), row(&self.bed, j), row(&self.h, j));
                let (ud, u, uu) = (row(&self.u, j - 1), row(&self.u, j), row(&self.u, j + 1));
                let (vd, v) = (row(&self.v, j - 1), row(&self.v, j));
                let (qx, qzd, qz) = (row(&self.qx, j), row(&self.qz, j - 1), row(&self.qz, j));
                let o = row_mut(&mut self.tmp, j);
                o[0] = 0.0;
                for i in 1..NX - 1 {
                    let c = u[i];
                    let hf = pick(z[i] > z[i + 1], z[i], z[i + 1])
                        - pick(b[i] > b[i + 1], b[i], b[i + 1]);
                    let hb = 0.5 * (h[i] + h[i + 1]);
                    let hb = pick(hb > 0.003, hb, 0.003);
                    let (ql, qr) = (0.5 * (qx[i - 1] + qx[i]), 0.5 * (qx[i] + qx[i + 1]));
                    let (qd, qu) = (0.5 * (qzd[i] + qzd[i + 1]), 0.5 * (qz[i] + qz[i + 1]));
                    let ad = pick(ql > 0.0, ql, 0.0) * (c - u[i - 1])
                        + pick(qr < 0.0, qr, 0.0) * (u[i + 1] - c)
                        + pick(qd > 0.0, qd, 0.0) * (c - ud[i])
                        + pick(qu < 0.0, qu, 0.0) * (uu[i] - c);
                    let vc = 0.25 * (vd[i] + vd[i + 1] + v[i] + v[i + 1]);
                    let sp = (c * c + vc * vc).sqrt();
                    let n = (c - gd * (z[i + 1] - z[i]) - ad * di / hb)
                        / (1.0 + dt * CF * sp / pick(hf > 0.004, hf, 0.004));
                    let n = pick(hf > EPS, n, 0.0);
                    let n = pick(n > vmax, vmax, n);
                    o[i] = pick(n < -vmax, -vmax, n);
                }
                o[NX - 1] = 0.0;
            }
            {
                let (z, zu, b, bu) = (
                    row(&self.zeta, j),
                    row(&self.zeta, j + 1),
                    row(&self.bed, j),
                    row(&self.bed, j + 1),
                );
                let (h, hu) = (row(&self.h, j), row(&self.h, j + 1));
                let (vd, v, vu) = (row(&self.v, j - 1), row(&self.v, j), row(&self.v, j + 1));
                let (u, uu) = (row(&self.u, j), row(&self.u, j + 1));
                let (qzd, qz, qzu) = (row(&self.qz, j - 1), row(&self.qz, j), row(&self.qz, j + 1));
                let (qx, qxu) = (row(&self.qx, j), row(&self.qx, j + 1));
                let o = row_mut(&mut self.tmp2, j);
                for i in 1..NX - 1 {
                    let c = v[i];
                    let hf = pick(z[i] > zu[i], z[i], zu[i]) - pick(b[i] > bu[i], b[i], bu[i]);
                    let hb = 0.5 * (h[i] + hu[i]);
                    let hb = pick(hb > 0.003, hb, 0.003);
                    let (qd, qu) = (0.5 * (qzd[i] + qz[i]), 0.5 * (qz[i] + qzu[i]));
                    let (ql, qr) = (0.5 * (qx[i - 1] + qxu[i - 1]), 0.5 * (qx[i] + qxu[i]));
                    let ad = pick(qd > 0.0, qd, 0.0) * (c - vd[i])
                        + pick(qu < 0.0, qu, 0.0) * (vu[i] - c)
                        + pick(ql > 0.0, ql, 0.0) * (c - v[i - 1])
                        + pick(qr < 0.0, qr, 0.0) * (v[i + 1] - c);
                    let uc = 0.25 * (u[i] + u[i - 1] + uu[i] + uu[i - 1]);
                    let sp = (c * c + uc * uc).sqrt();
                    let n = (c - gd * (zu[i] - z[i]) - ad * di / hb)
                        / (1.0 + dt * CF * sp / pick(hf > 0.004, hf, 0.004));
                    let n = pick(hf > EPS, n, 0.0);
                    let n = pick(n > vmax, vmax, n);
                    o[i] = pick(n < -vmax, -vmax, n);
                }
                o[0] = o[1];
                o[NX - 1] = o[NX - 2];
            }
        }
        // the open side: let waves in, let reflections out
        let t = self.time;
        let d0 = (self.level - self.bed[NX / 2]).max(0.3);
        let cb = (G / d0).sqrt();
        for i in 0..NX {
            let x = i as f32 * DX - HALF;
            let e = self.incoming(x, t);
            let eta = self.zeta[NX + i] - self.level;
            let v = clamp(cb * (2.0 * e - eta), -2.5, 2.5);
            self.tmp2[i] = v;
            self.tmp[i] = 0.0;
        }
        std::mem::swap(&mut self.u, &mut self.tmp);
        std::mem::swap(&mut self.v, &mut self.tmp2);
        // continuity with the new velocities
        self.fluxes(top);
        let mut neg = 0.0f32;
        for j in 1..top {
            let (qx, qd, qu) = (row(&self.qx, j), row(&self.qz, j - 1), row(&self.qz, j));
            let h = row_mut(&mut self.h, j);
            let mut low = 0.0f32;
            h[0] += di * (-qx[0] + qd[0] - qu[0]);
            for i in 1..NX {
                h[i] += di * (qx[i - 1] - qx[i] + qd[i] - qu[i]);
            }
            for v in h.iter_mut() {
                low = pick(*v < low, *v, low);
            }
            if low < 0.0 {
                for v in h.iter_mut().filter(|v| **v < 0.0) {
                    neg += *v;
                    *v = 0.0;
                }
            }
        }
        self.lost += (neg * DX * DX) as f64;
        for i in 0..NX {
            self.h[i] = (self.level + 2.0 * self.incoming(i as f32 * DX - HALF, t)
                - (self.zeta[NX + i] - self.level)
                - self.bed[i])
                .max(0.05);
        }
        self.time += dt as f64;
    }
    /// Slower things, split over frames: foam and suspended sand drift on even frames; breaking,
    /// soaking and the water table follow on odd ones. Dry land and groundwater take turns.
    pub fn frame(&mut self, dt: f32, d: &mut Damp) {
        self.tickno = self.tickno.wrapping_add(1);
        self.owed += dt;
        let top = (self.top + 4).min(NZ - 1);
        if self.tickno & 1 == 0 {
            self.advect(self.owed, top);
            self.spent = self.owed;
            self.owed = 0.0;
            return;
        }
        let dt = (self.spent + self.owed).max(dt); // since the last odd frame
        self.spent = 0.0;
        let mut hi = 1;
        let mut surge = 0.0f32;
        let kf = 1.0 / (1.0 + dt / 3.6);
        let kl = 1.0 / (1.0 + dt / 9.0);
        // breaking, foam and transport on the wet rows
        for j in 1..top {
            let (bu, bd) = (row(&self.bed, j + 1), row(&self.bed, j - 1));
            let (hu, h, hd) = (row(&self.h, j + 1), row(&self.h, j), row(&self.h, j - 1));
            let (u, v, vd) = (row(&self.u, j), row(&self.v, j), row(&self.v, j - 1));
            let f = row_mut(&mut self.foam, j);
            let sk = row_mut(&mut self.smooth_k, j);
            let pk = row_mut(&mut self.pick, j);
            let mut sum = 0.0;
            for i in 1..NX {
                let (uc, vc) = (0.5 * (u[i] + u[i - 1]), 0.5 * (v[i] + vd[i]));
                let sp2 = uc * uc + vc * vc;
                let div = (u[i] - u[i - 1] + v[i] - vd[i]) * (1.0 / DX);
                let slope = (bu[i] + hu[i] - bd[i] - hd[i]) * (0.5 / DX);
                // a front: water piling up on itself, or steeper than about 1 in 5
                let conv = sm(0.9, 5.0, -div) * sm(0.012, 0.05, h[i]);
                let steep = sm(0.16, 0.45, slope.abs()) * sm(0.03, 0.10, h[i]) * sm(0.25, 0.8, sp2);
                let brk = pick(conv > steep, conv, steep);
                let n = f[i] * kf + brk * dt * 7.0;
                f[i] = pick(n > 1.3, 1.3, n);
                sum += brk * h[i];
                // Shields number of 0.25 mm sand is about 2.5 u^2
                let ex = 2.5 * sp2 * sm(0.0, 0.006, h[i]) - 0.043;
                let ex = pick(ex > 0.0, ex, 0.0);
                let ex = pick(ex < 3.0, ex, 3.0);
                let on = pick(h[i] > EPS, 1.0, 0.0);
                sk[i] = on * (4.0e-4 * ex * ex.sqrt() + 1.2e-5 * sm(0.002, 0.01, h[i]));
                pk[i] = on * 0.0032 * ex * (1.0 + 1.5 * brk);
            }
            f[0] = f[1];
            surge += sum;
        }
        // moisture: rows that can be bare. Seaward of them the sand is simply full
        let first = (0..NZ)
            .find(|j| self.bed[j * NX + NX / 2] > self.level - 0.75)
            .unwrap_or(1)
            .max(1);
        for j in 1..first {
            let z = row_mut(&mut d.zeta, j);
            let (b, h) = (row(&self.bed, j), row(&self.h, j));
            for i in 0..NX {
                z[i] = b[i] + h[i];
            }
        }
        for j in first..top {
            let mut any = false;
            for k in j * NX..(j + 1) * NX {
                any |= self.damp_cell(k, dt, kl, d);
            }
            if any {
                hi = j;
            }
        }
        // dry land: an eighth of the rows each time
        let ph = (self.tickno / 2) % 8;
        let k8 = 1.0 / (1.0 + dt * 8.0 / 9.0);
        for j in (top..NZ - 1).filter(|j| j % 8 == ph) {
            for k in j * NX..(j + 1) * NX {
                if self.damp_cell(k, dt * 8.0, k8, d) {
                    hi = hi.max(j);
                }
                self.smooth_k[k] = 0.0;
                self.pick[k] = 0.0;
            }
        }
        // groundwater evens out sideways, so a pit draws the table down around it
        if ph.is_multiple_of(2) {
            for j in first.max(2)..NZ - 2 {
                let (t, td, tu) = (row(&d.table, j), row(&d.table, j - 1), row(&d.table, j + 1));
                let o = row_mut(&mut self.tmp, j);
                for i in 1..NX - 1 {
                    o[i] = t[i] + 0.2 * (t[i - 1] + t[i + 1] + td[i] + tu[i] - 4.0 * t[i]);
                }
            }
            for j in first.max(2)..NZ - 2 {
                d.table[j * NX + 1..j * NX + NX - 1]
                    .copy_from_slice(&self.tmp[j * NX + 1..j * NX + NX - 1]);
            }
        }
        self.top = hi + 1;
        self.surge = surge / NX as f32;
        let mut e = 0.0;
        for i in NX / 2 - 8..NX / 2 + 8 {
            let mut j = self.top.min(NZ - 2);
            while j > 1 && self.h[j * NX + i] < 0.003 {
                j -= 1;
            }
            e += Z0 + j as f32 * DX;
        }
        self.runup = e / 16.0;
    }
    /// Soaking, draining and seepage of one cell. True while it holds flowing water.
    #[inline(always)]
    fn damp_cell(&mut self, k: usize, dt: f32, kl: f32, d: &mut Damp) -> bool {
        let h = self.h[k];
        let y = self.bed[k];
        let sat = d.skin[k];
        let cov = h > 0.0015;
        let eq = self.table_eq(k);
        if cov {
            d.skin[k] = sat + (1.0 - sat) * (dt / 0.25).min(1.0);
            if d.table[k] < y {
                let rate = lerp(SAND.soak_dry, SAND.soak_damp, sat); // quick into dry sand, slow into damp
                d.table[k] = (d.table[k] + rate * dt).min(y);
                let sip = (rate * dt * 0.35 * (1.02 - sat)).min(h);
                self.h[k] -= sip;
                self.soaked += sip as f64;
            }
            let up = k / NX + 8;
            if up >= NZ {
                // the last rows lead off into the dunes: what gets there drains instead of piling up
                let sip = self.h[k] * (dt * 1.2 * (up - NZ + 1) as f32).min(0.8);
                self.h[k] -= sip;
                self.soaked += sip as f64;
            }
            self.lace[k] *= (1.0 - dt * 3.0).max(0.0);
            d.zeta[k] = y + h;
        } else {
            // stranded foam: what the last thin sheet carried stays put and pops
            let f = self.foam[k];
            if f > 0.01 {
                self.lace[k] = self.lace[k].max(f.min(1.0));
                self.foam[k] = 0.0;
            }
            self.lace[k] *= kl;
            // the mirror goes in seconds, the damp in minutes
            d.skin[k] = if sat > SAND.glaze {
                sat - dt * SAND.glaze_drain
            } else {
                sat * (1.0 - dt / SAND.damp_tau).max(0.0)
            };
            d.zeta[k] = if h > SAND.seep_below { y + h } else { -9.0 };
            if h > 0.0 {
                // the last film drains into the sand
                let sip = (SAND.seep * dt).min(h);
                self.h[k] -= sip;
                self.soaked += sip as f64;
            }
            d.table[k] += (eq - d.table[k]) * (dt / 26.0).min(1.0);
        }
        // a hole dug below the table fills from its walls
        let tb = eq.max(d.table[k]);
        let zt = y + h;
        if y < tb - 0.004 && zt < tb {
            let q = (0.055 * (tb - zt) + 0.0006) * dt;
            self.h[k] += q;
            self.soaked -= q as f64;
            return true;
        }
        h > EPS
    }
    fn advect(&mut self, dt: f32, top: usize) {
        let s = dt / DX;
        for j in 1..top {
            for i in 0..NX {
                let k = j * NX + i;
                if self.h[k] <= EPS {
                    self.tmp[k] = self.foam[k];
                    self.tmp2[k] = self.susp[k];
                    continue;
                }
                let il = if i > 0 { k - 1 } else { k };
                let (uc, vc) = (
                    0.5 * (self.u[k] + self.u[il]),
                    0.5 * (self.v[k] + self.v[k - NX]),
                );
                let x = clamp(i as f32 - uc * s, 0.0, NX as f32 - 1.001);
                let z = clamp(j as f32 - vc * s, 0.0, NZ as f32 - 1.001);
                let (a, b) = (x as usize, z as usize);
                let (p, q) = (x - a as f32, z - b as f32);
                let m = b * NX + a;
                let f = &self.foam;
                self.tmp[k] = lerp(
                    lerp(f[m], f[m + 1], p),
                    lerp(f[m + NX], f[m + NX + 1], p),
                    q,
                );
                self.tmp2[k] = self.susp[k];
            }
        }
        for j in 1..top {
            let (a, b) = (j * NX, (j + 1) * NX);
            self.foam[a..b].copy_from_slice(&self.tmp[a..b]);
        }
        // suspended sand moves in flux form, so the ledger closes
        for j in 1..top {
            for i in 0..NX {
                let k = j * NX + i;
                let c = self.susp[k];
                if c <= 1e-7 || self.h[k] <= EPS {
                    continue;
                }
                for (n, w) in [
                    (k + 1, self.u[k]),
                    (k.wrapping_sub(1), if i > 0 { -self.u[k - 1] } else { 0.0 }),
                    (k + NX, self.v[k]),
                    (k - NX, if j > 1 { -self.v[k - NX] } else { 0.0 }),
                ] {
                    if w > 0.0 && !(n == k + 1 && i == NX - 1) {
                        let m = c * (w * s).min(0.24);
                        self.tmp2[k] -= m;
                        self.tmp2[n] += m;
                    }
                }
            }
        }
        let z = top.min(NZ - 1);
        self.susp[NX..z * NX].copy_from_slice(&self.tmp2[NX..z * NX]);
    }
    /// A leg, a hand or a dropped clod pushes the water it is standing in.
    pub fn stir(&mut self, x: f32, z: f32, r: f32, vx: f32, vz: f32, amt: f32) {
        let n = (r / DX).ceil() as isize + 1;
        let c = Water::cell(x, z);
        let (ci, cj) = ((c % NX) as isize, (c / NX) as isize);
        for j in (cj - n).max(1)..=(cj + n).min(NZ as isize - 2) {
            for i in (ci - n).max(1)..=(ci + n).min(NX as isize - 2) {
                let k = j as usize * NX + i as usize;
                if self.h[k] < 0.004 {
                    continue;
                }
                let (px, pz) = Water::xz(k);
                let d = ((px - x) * (px - x) + (pz - z) * (pz - z)).sqrt() / (r + DX * 0.5);
                let w = amt * smooth(1.4, 0.4, d);
                self.u[k] = lerp(self.u[k], vx, w);
                self.v[k] = lerp(self.v[k], vz, w);
                if vx * vx + vz * vz > 0.3 {
                    self.foam[k] = (self.foam[k] + w * 0.25).min(1.0);
                }
            }
        }
    }
    /// Drop `m3` of water at a point (a bucket emptied, a splash).
    pub fn pour(&mut self, x: f32, z: f32, m3: f32) {
        let k = Water::cell(x, z);
        for (d, w) in [
            (0isize, 0.4f32),
            (1, 0.15),
            (-1, 0.15),
            (NX as isize, 0.15),
            (-(NX as isize), 0.15),
        ] {
            let n = k as isize + d;
            if n > 0 && (n as usize) < NC {
                self.h[n as usize] = (self.h[n as usize] + m3 * w / (DX * DX)).max(0.0);
            }
        }
    }
    pub fn volume(&self) -> f64 {
        self.h[NX..]
            .chunks(NX)
            .map(|r| r.iter().sum::<f32>() as f64)
            .sum::<f64>()
            * (DX * DX) as f64
    }
    pub fn mass_susp(&self) -> f64 {
        self.susp
            .chunks(NX)
            .map(|r| r.iter().sum::<f32>() as f64)
            .sum::<f64>()
            * (DX * DX) as f64
    }
    /// Textures for the renderer. A: water surface (continued a little way up the sand so that the
    /// edge can be found per pixel), u, w, foam. B: depth, table, skin wetness, stranded foam.
    pub fn export(&mut self, d: &Damp) {
        let top = (self.top + 6).min(NZ - 1);
        for j in 0..NZ {
            for i in 0..NX {
                let k = j * NX + i;
                let h = self.h[k];
                let mut z = self.bed[k] + h;
                let (mut u, mut v) = (0.0, 0.0);
                // round the foot of a wall the picture needs the ground, not the top of the wall
                let built = self.bed[k] > self.gnd[k] + 0.01 && h < 0.004;
                let bed = if built { self.gnd[k] } else { self.bed[k] };
                if h > 0.0006 && j <= top && !built {
                    if j > 0 {
                        let il = if i > 0 { k - 1 } else { k };
                        u = 0.5 * (self.u[k] + self.u[il]);
                        v = 0.5 * (self.v[k] + self.v[k - NX]);
                    }
                } else {
                    // dry: lean on the wettest neighbour, else sit just under the sand
                    let mut b = -9.0f32;
                    if j > 0 && j < NZ - 1 {
                        for n in [k.saturating_sub(1), (k + 1).min(NC - 1), k - NX, k + NX] {
                            if self.h[n] > 0.0006 {
                                let zn = self.bed[n] + self.h[n];
                                if zn > b {
                                    b = zn;
                                }
                            }
                        }
                    }
                    let lo = bed - 0.012;
                    z = if b > lo {
                        if b < bed - 0.0005 || built {
                            b
                        } else {
                            bed - 0.0005
                        }
                    } else {
                        lo
                    };
                }
                let o = k * 4;
                self.out_a[o] = z;
                self.out_a[o + 1] = u;
                self.out_a[o + 2] = v;
                self.out_a[o + 3] = self.foam[k];
                self.out_b[o] = if built { (z - bed).max(0.0) } else { h };
                self.out_b[o + 1] = d.table[k];
                self.out_b[o + 2] = d.skin[k];
                // foam lying on the sand, or, where there is water, minus how muddy it is
                self.out_b[o + 3] = if h > 0.004 && self.susp[k] > 0.02 {
                    -(1.0 - (-0.45 * self.susp[k]).dexp())
                } else {
                    self.lace[k]
                };
            }
        }
    }
    pub fn surface(&self, x: f32, z: f32) -> f32 {
        let k = Water::cell(x, z);
        if self.h[k] > 0.002 {
            self.bed[k] + self.h[k]
        } else {
            -9.0
        }
    }
}
impl Default for Water {
    fn default() -> Self {
        Self::new()
    }
}
