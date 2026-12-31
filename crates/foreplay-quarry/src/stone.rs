// SPDX-License-Identifier: MPL-2.0
//! The life of one rock, in order: split out of its bed along joints, worn, struck, cracked.

use bevy_math::{Quat, Vec3};

use crate::face::Broken;
use crate::grid::Grid;
use crate::noise::{Rng, cell, fbm, noise, smooth};

/// What the rock is made of: how it splits, how it wears.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lithology {
    Granite,
    Sandstone,
    Limestone,
    Basalt,
    Slate,
    Gneiss,
}

impl Lithology {
    pub const ALL: [Self; 6] = [
        Self::Granite,
        Self::Sandstone,
        Self::Limestone,
        Self::Basalt,
        Self::Slate,
        Self::Gneiss,
    ];
}

/// A rock to cook. Lengths in metres; y is up and the ground is the plane y = 0.
#[derive(Clone, Debug, PartialEq)]
pub struct StoneSpec {
    pub seed: u64,
    pub lithology: Lithology,
    /// Full size along x, y, z, the buried part included.
    pub size: Vec3,
    /// Share of the height below ground, 0..0.8.
    pub buried: f32,
    /// How long it has lain in the weather or rolled in a river: 0 fresh from the face,
    /// 0.5 an old field stone, 1 a cobble.
    pub wear: f32,
    /// Flakes struck off the edges, per rock.
    pub chips: u32,
    /// Open cracks running in from the surface.
    pub cracks: u32,
    /// Corner blocks missing along the joints.
    pub steps: u32,
    /// Roughness of the broken faces, 1 is usual for the rock.
    pub relief: f32,
    /// Thickness of a bed.
    pub bed: f32,
    /// Grid cells along the longest side: 64 for a pebble, 144 for a boulder, 256 for a hero.
    pub cells: u32,
}

impl StoneSpec {
    #[must_use]
    pub fn new(lithology: Lithology, size: Vec3, seed: u64) -> Self {
        let mut r = Rng::new(seed ^ 0xA11);
        let l = size.max_element();
        let k = kind(lithology);
        Self {
            seed,
            lithology,
            size,
            buried: r.range(0.18, 0.36),
            wear: r.range(0.25, 0.6),
            chips: 5 + (r.f() * 8.0) as u32,
            cracks: (r.f() * 2.0) as u32,
            steps: 1 + (r.f() * 3.0) as u32,
            relief: 1.0,
            bed: l * k.bed,
            cells: 144,
        }
    }

    /// # Errors
    /// When a number is not finite or out of its range.
    pub fn check(&self) -> Result<(), String> {
        let ok = |name: &str, v: f32, a: f32, b: f32| {
            if (a..=b).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} must be {a} to {b}, not {v}"))
            }
        };
        for s in self.size.to_array() {
            ok("size", s, 0.002, 200.0)?;
        }
        ok(
            "longest side over shortest",
            self.size.max_element() / self.size.min_element(),
            1.0,
            12.0,
        )?;
        ok("buried", self.buried, 0.0, 0.8)?;
        ok("wear", self.wear, 0.0, 1.0)?;
        ok("relief", self.relief, 0.0, 4.0)?;
        ok("bed", self.bed, 0.0005, 100.0)?;
        ok("cells", self.cells as f32, 24.0, 512.0)?;
        ok("chips", self.chips as f32, 0.0, 200.0)?;
        ok("cracks", self.cracks as f32, 0.0, 32.0)?;
        ok("steps", self.steps as f32, 0.0, 12.0)
    }
}

/// How each rock behaves. Lengths are shares of the longest side.
struct Kind {
    /// Tilt of the joint planes from square, radians.
    skew: f32,
    /// Extra planes across the corners.
    cuts: (u32, u32),
    /// Height of the waves in a broken face, and how stepped (hackly) it is, 0..1.
    rough: f32,
    hackle: f32,
    /// How far a sharp corner recedes at full wear.
    round: f32,
    /// How far beds stand out of a face broken across them, before any wear.
    jut: f32,
    /// How far soft beds recede behind hard ones.
    ledge: f32,
    bed: f32,
    /// Grain-scale pitting.
    pit: f32,
}

fn kind(l: Lithology) -> Kind {
    match l {
        Lithology::Granite => Kind {
            skew: 0.34,
            cuts: (3, 5),
            rough: 0.042,
            hackle: 0.25,
            round: 0.072,
            jut: 0.000,
            ledge: 0.0,
            bed: 0.4,
            pit: 0.0060,
        },
        Lithology::Sandstone => Kind {
            skew: 0.36,
            cuts: (1, 3),
            rough: 0.036,
            hackle: 0.30,
            round: 0.034,
            jut: 0.016,
            ledge: 0.026,
            bed: 0.085,
            pit: 0.0042,
        },
        Lithology::Limestone => Kind {
            skew: 0.36,
            cuts: (2, 4),
            rough: 0.038,
            hackle: 0.2,
            round: 0.066,
            jut: 0.012,
            ledge: 0.028,
            bed: 0.17,
            pit: 0.0060,
        },
        Lithology::Basalt => Kind {
            skew: 0.42,
            cuts: (3, 5),
            rough: 0.034,
            hackle: 0.45,
            round: 0.045,
            jut: 0.000,
            ledge: 0.0,
            bed: 0.4,
            pit: 0.0035,
        },
        Lithology::Slate => Kind {
            skew: 0.30,
            cuts: (3, 5),
            rough: 0.016,
            hackle: 0.75,
            round: 0.030,
            jut: 0.030,
            ledge: 0.030,
            bed: 0.045,
            pit: 0.0012,
        },
        Lithology::Gneiss => Kind {
            skew: 0.32,
            cuts: (3, 5),
            rough: 0.040,
            hackle: 0.3,
            round: 0.066,
            jut: 0.006,
            ledge: 0.014,
            bed: 0.05,
            pit: 0.0035,
        },
    }
}

/// A broken face: the rock is where `n . p < d + relief`.
#[derive(Clone, Copy)]
struct Face {
    n: Vec3,
    d: f32,
    u: Vec3,
    w: Vec3,
    off: Vec3,
    amp: f32,
    hackle: f32,
    freq: f32,
}

impl Face {
    fn new(n: Vec3, d: f32, amp: f32, hackle: f32, freq: f32, r: &mut Rng) -> Self {
        let u = n.any_orthonormal_vector();
        Self {
            n,
            d,
            u,
            w: n.cross(u),
            off: r.offset(),
            amp: amp * r.range(0.6, 1.4),
            hackle: hackle * r.range(0.3, 1.5),
            freq,
        }
    }
    fn plain(&self, p: Vec3) -> f32 {
        self.n.dot(p) - self.d
    }
    fn relief_uv(&self, u: f32, w: f32) -> f32 {
        let q = Vec3::new(u, w, 0.0) * self.freq + self.off;
        let f = fbm(q, 5, 0.47);
        let k = 5.0;
        let t = f * k;
        let i = t.floor();
        let step = (i + smooth(0.40, 0.60, t - i)) / k;
        // some of the face broke clean, some of it crumbled: ridges and sockets there
        let coarse = smooth(-0.15, 0.40, noise(q * 0.8 + Vec3::splat(53.0)));
        let torn = 0.5 - (1.0 - fbm(q * 3.7, 4, 0.55).abs() * 1.7);
        self.amp * (f + (step - f) * self.hackle.min(1.0) + (0.10 + 0.55 * coarse) * torn)
    }
}

/// Cached 2D heightfield of a [`Face`]'s relief over the grid's projected `(u, w)` footprint.
/// `Face::relief` depends only on `(u.dot(p), w.dot(p))`, so evaluating it once on a 2D plane
/// replaces millions of identical-plane 10-octave 3D `fbm` calls with bilinear reads.
struct FaceField {
    u_min: f32,
    w_min: f32,
    inv_step: f32,
    nu: usize,
    nw: usize,
    vals: Vec<f32>,
}

impl FaceField {
    fn build(f: &Face, lo_rel: Vec3, hi_rel: Vec3, step: f32) -> Self {
        let (mut u_min, mut u_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut w_min, mut w_max) = (f32::INFINITY, f32::NEG_INFINITY);
        for k in 0..8 {
            let p = Vec3::new(
                if k & 1 == 0 { lo_rel.x } else { hi_rel.x },
                if k & 2 == 0 { lo_rel.y } else { hi_rel.y },
                if k & 4 == 0 { lo_rel.z } else { hi_rel.z },
            );
            let u = f.u.dot(p);
            let w = f.w.dot(p);
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            w_min = w_min.min(w);
            w_max = w_max.max(w);
        }
        u_min -= step;
        w_min -= step;
        let inv_step = 1.0 / step;
        let nu = ((u_max - u_min) * inv_step).ceil() as usize + 2;
        let nw = ((w_max - w_min) * inv_step).ceil() as usize + 2;
        let mut vals = Vec::with_capacity(nu * nw);
        for iw in 0..nw {
            let w = w_min + iw as f32 * step;
            for iu in 0..nu {
                let u = u_min + iu as f32 * step;
                vals.push(f.relief_uv(u, w));
            }
        }
        Self {
            u_min,
            w_min,
            inv_step,
            nu,
            nw,
            vals,
        }
    }

    #[inline]
    fn at(&self, f: &Face, p: Vec3, band: f32) -> f32 {
        let d = f.plain(p);
        if d.abs() > band {
            return d;
        }
        let fu = ((f.u.dot(p) - self.u_min) * self.inv_step).clamp(0.0, (self.nu - 2) as f32);
        let fw = ((f.w.dot(p) - self.w_min) * self.inv_step).clamp(0.0, (self.nw - 2) as f32);
        let iu = fu as usize;
        let iw = fw as usize;
        let tu = fu - iu as f32;
        let tw = fw - iw as f32;
        let row = iw * self.nu + iu;
        let a = self.vals[row];
        let b = self.vals[row + 1];
        let c = self.vals[row + self.nu];
        let e = self.vals[row + self.nu + 1];
        let r0 = a + (b - a) * tu;
        let r1 = c + (e - c) * tu;
        d - (r0 + (r1 - r0) * tw)
    }
}

/// The beds: their direction, and how hard the bed at a place is, 0..1.
#[derive(Clone, Copy, Debug)]
struct Beds {
    up: Vec3,
    thick: f32,
    off: Vec3,
    salt: u32,
    fold: f32,
}

impl Beds {
    fn hardness(&self, p: Vec3) -> f32 {
        let q = p / self.thick;
        let t = self.up.dot(q)
            + self.fold * noise(q * 0.13 + self.off)
            + 0.22 * noise(q * 0.7 + self.off);
        // thin beds come together, and so do thick ones
        let t = t + 0.8 * noise(Vec3::new(t * 0.38, 0.0, 0.0) + self.off);
        // beds of unequal thickness: the borders wander about the whole numbers
        let i = t.floor() as i32;
        let edge = |i: i32| i as f32 + 0.6 * (cell(i, self.salt ^ 77) - 0.5);
        let i = if t < edge(i) {
            i - 1
        } else if t >= edge(i + 1) {
            i + 1
        } else {
            i
        };
        let f = (t - edge(i)) / (edge(i + 1) - edge(i)).max(0.1);
        let own = cell(i, self.salt);
        // a parting of soft rock between beds
        // open in places, tight in others
        let tight = smooth(-0.50, 0.15, noise(q * 0.11 + self.off + Vec3::splat(5.0)));
        let part = 1.0 - (1.0 - smooth(0.0, 0.16, f) * smooth(1.0, 0.88, f)) * (1.0 - 0.85 * tight);
        own * (0.25 + 0.75 * part)
    }
}

/// The finished volume and the fields the surface is coloured from.
#[derive(Clone, Debug)]
pub struct Volume {
    pub grid: Grid,
    /// 1 where the skin was broken lately, 0 where it is old.
    pub fresh: Vec<f32>,
    /// How hard the bed is, 0..1, near the skin.
    pub hard: Vec<f32>,
}

/// Cook the volume of one rock.
///
/// # Errors
/// When the spec is out of range.
pub fn cook(spec: &StoneSpec) -> Result<Volume, String> {
    spec.check()?;
    let k = kind(spec.lithology);
    let l = spec.size.max_element();
    let h = l / spec.cells as f32;
    let mut r = Rng::new(spec.seed);
    let half = spec.size * 0.5;
    let mid = Vec3::Y * spec.size.y * (0.5 - spec.buried);

    // Joints: three families near square to each other, turned about the vertical, and the
    // whole block tipped a little, as a loose block comes to rest.
    let tip = if spec.lithology == Lithology::Slate {
        0.10
    } else {
        0.22
    };
    let turn = Quat::from_axis_angle(
        Vec3::new(r.s(), 0.0, r.s()).normalize_or(Vec3::X),
        r.s() * tip,
    );
    let yaw = r.s() * 0.35;
    let turn = turn * Quat::from_axis_angle(Vec3::Y, yaw);
    let bend = |n: Vec3, r: &mut Rng| (n + r.dir() * k.skew * (0.3 + r.f())).normalize();
    let bed_up = (turn * bend(Vec3::Y, &mut r)).normalize();
    let mut faces: Vec<Face> = Vec::new();
    let reach = |n: Vec3| (n * half).length();
    let amp = k.rough * l * spec.relief;
    let freq = 2.6 / l;
    for (axis, name) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().zip(0..) {
        for sign in [1.0, -1.0] {
            // beds part along their own direction
            let base = if name == 1 { Vec3::Y } else { axis };
            let n = turn * bend(base * sign, &mut r);
            let d = reach(n) * r.range(0.80, 0.98);
            // a parting between beds is flatter than a break across them
            let a = if name == 1 { amp * 0.7 } else { amp };
            faces.push(Face::new(n, d, a, k.hackle, freq, &mut r));
        }
    }
    let cuts = k.cuts.0 + (r.f() * (k.cuts.1 - k.cuts.0 + 1) as f32) as u32;
    for i in 0..cuts {
        let mut n = r.dir();
        // mostly across the upper corners and edges, where blocks lose them
        n.y = n.y.abs() * if r.f() < 0.75 { 1.0 } else { -1.0 };
        let mut d = reach(n) * r.range(0.56, 0.98);
        if i == 0 {
            // one corner is always well gone, or the rock is a box
            let a = r.f() * std::f32::consts::TAU;
            n = Vec3::new(libm::cosf(a), r.range(0.35, 1.0), libm::sinf(a)).normalize();
            d = reach(n) * r.range(0.50, 0.68);
        }
        faces.push(Face::new(n, d, amp, k.hackle, freq * 1.3, &mut r));
    }
    // whatever the planes say, the rock keeps to its size
    for n in [Vec3::X, Vec3::Y, Vec3::Z] {
        for n in [n, -n] {
            faces.push(Face::new(n, reach(n) * 1.03, amp, k.hackle, freq, &mut r));
        }
    }
    // Missing corner blocks: the solid between two or three joint faces is gone.
    let mut gone: Vec<[Face; 3]> = Vec::new();
    for _ in 0..spec.steps {
        let s = Vec3::new(
            if r.f() < 0.5 { 1.0 } else { -1.0 },
            if r.f() < 0.8 { 1.0 } else { -1.0 },
            if r.f() < 0.5 { 1.0 } else { -1.0 },
        );
        let long = r.f(); // some run the whole length of an edge
        let keep = [
            r.range(0.35, 0.85),
            r.range(0.45, 0.88),
            r.range(0.35, 0.85),
        ];
        let mut f = |a: Vec3, i: usize| {
            let n = turn * bend(a * s[i], &mut r);
            let mut d = reach(n) * keep[i];
            if (i == 0 && long < 0.3) || (i == 2 && long > 0.7) {
                d = -reach(n) * 1.5;
            }
            Face::new(n, d, amp * 0.8, k.hackle, freq, &mut r)
        };
        gone.push([f(Vec3::X, 0), f(Vec3::Y, 1), f(Vec3::Z, 2)]);
    }

    let beds = Beds {
        up: bed_up,
        thick: spec.bed,
        off: r.offset(),
        salt: r.next_u64() as u32,
        fold: match spec.lithology {
            Lithology::Gneiss => 5.0,
            Lithology::Sandstone => 0.8,
            _ => 0.4,
        },
    };
    let pad = Vec3::splat(h * 4.0 + amp * 2.0);
    let lo_rel = -(half * 1.02 + pad);
    let hi_rel = half * 1.02 + pad;
    let mut g = Grid::new(mid + lo_rel, mid + hi_rel, h);
    let band = amp * 3.0 + h * 3.0;
    // Sample each face's 2D heightfield at half a voxel to preserve sub-cell hackle/relief.
    let face_step = h * 0.5;
    let (face_fields, gone_fields) = std::thread::scope(|sc| {
        let ff_jobs: Vec<_> = faces
            .iter()
            .map(|f| sc.spawn(move || FaceField::build(f, lo_rel, hi_rel, face_step)))
            .collect();
        let gf_jobs: Vec<_> = gone
            .iter()
            .map(|c| {
                sc.spawn(move || {
                    [
                        FaceField::build(&c[0], lo_rel, hi_rel, face_step),
                        FaceField::build(&c[1], lo_rel, hi_rel, face_step),
                        FaceField::build(&c[2], lo_rel, hi_rel, face_step),
                    ]
                })
            })
            .collect();
        (
            ff_jobs
                .into_iter()
                .map(|j| j.join().expect("face field"))
                .collect::<Vec<_>>(),
            gf_jobs
                .into_iter()
                .map(|j| j.join().expect("gone field"))
                .collect::<Vec<_>>(),
        )
    });
    g.update(|p, _, _| {
        let p = p - mid;
        let mut m = f32::NEG_INFINITY;
        for f in &faces {
            m = m.max(f.plain(p));
        }
        if m > band {
            return m;
        }
        let mut m = f32::NEG_INFINITY;
        let hard = if k.jut > 0.0 {
            beds.hardness(p) - 0.5
        } else {
            0.0
        };
        let edge = |f: &Face, ff: &FaceField| {
            let a = f.n.dot(beds.up);
            ff.at(f, p, band) - 2.0 * k.jut * l * hard * (1.0 - a * a)
        };
        for (f, ff) in faces.iter().zip(&face_fields) {
            m = m.max(edge(f, ff));
        }
        for (c, cf) in gone.iter().zip(&gone_fields) {
            // inside the missing block when beyond all three of its faces
            let out = c
                .iter()
                .zip(cf)
                .fold(f32::INFINITY, |a, (f, ff)| a.min(edge(f, ff)));
            m = m.max(out);
        }
        m
    });

    let mut fresh = vec![1.0f32; g.v.len()];
    let patch = r.offset();
    let mut old_v = vec![0.0f32; g.v.len()];
    let mut solid_buf = vec![0.0f32; g.v.len()];
    let mut blur_tmp = vec![0.0f32; g.v.len()];

    // Weathering. The air gets at a corner from three sides, at an edge from two: rock wears
    // away as fast as it stands proud, soft beds faster than hard ones, and slowly underground.
    let wear = |g: &mut Grid,
                fresh: &mut Vec<f32>,
                old_v: &mut Vec<f32>,
                solid_buf: &mut Vec<f32>,
                blur_tmp: &mut Vec<f32>,
                amount: f32,
                radius: f32| {
        let deep = k.round * l * amount * 2.2;
        let ledge = k.ledge * l * amount.min(0.6) * 1.6;
        let total = deep * 0.7 + ledge * 1.2;
        // the skin moves a cell or two at a time
        let times = (total / (1.6 * h)).ceil().clamp(1.0, 24.0);
        for _ in 0..times as u32 {
            g.solid_into(radius, solid_buf, blur_tmp);
            let s = solid_buf.as_slice();
            old_v.copy_from_slice(&g.v);
            let old_s = old_v.as_slice();
            let (gn, go, gh) = (g.n, g.origin, g.h);
            crate::grid::layers(&mut g.v, gn[0] * gn[1], |z, sl| {
                for y in 0..gn[1] {
                    for x in 0..gn[0] {
                        let local = x + gn[0] * y;
                        let d = sl[local];
                        if d > gh * 4.0 || d < -(total + gh * 6.0) {
                            continue;
                        }
                        let i = local + z * gn[0] * gn[1];
                        let p = go + Vec3::new(x as f32, y as f32, z as f32) * gh;
                        // what happens at the nearest point of the skin happens to all behind it
                        let q = p - crate::grid::slope_in(old_s, gn, i) * d;
                        let shut = crate::grid::sample_raw(s, gn, go, gh, q);
                        let proud = (1.0 - 2.0 * shut).max(0.0);
                        let air = 0.45 + 0.55 * smooth(-0.25, 0.05, q.y / l);
                        let uneven = 1.0 + 0.8 * noise(q * (4.3 / l) + patch);
                        let mut cut = deep * proud * proud.sqrt() * uneven;
                        if ledge > 0.0 {
                            let soft = 1.0 - beds.hardness(q - mid);
                            // sheltered ground wears less
                            cut += ledge
                                * soft
                                * (0.4 + 1.2 * proud)
                                * uneven
                                * smooth(0.75, 0.45, shut);
                        }
                        sl[local] = d + cut * air / times;
                    }
                }
            });
        }
        let keep = (1.0 - 2.4 * amount).clamp(0.0, 1.0);
        for f in fresh.iter_mut() {
            *f *= keep;
        }
    };
    let river = smooth(0.7, 1.0, spec.wear);
    wear(
        &mut g,
        &mut fresh,
        &mut old_v,
        &mut solid_buf,
        &mut blur_tmp,
        spec.wear,
        l * (0.07 + 0.17 * river),
    );
    if river > 0.0 {
        wear(
            &mut g,
            &mut fresh,
            &mut old_v,
            &mut solid_buf,
            &mut blur_tmp,
            river * 1.5,
            l * 0.24,
        );
    }

    // Flakes: a blow on an edge takes off a thin shell and leaves a shallow, slightly hollow
    // scar. Half the blows are old and wear with the rest.
    let old = spec.chips / 2;
    strike(&mut g, &mut fresh, &mut solid_buf, &mut blur_tmp, old, l, amp, &mut r);
    wear(
        &mut g,
        &mut fresh,
        &mut old_v,
        &mut solid_buf,
        &mut blur_tmp,
        0.06 + 0.35 * spec.wear,
        l * 0.045,
    );
    strike(
        &mut g,
        &mut fresh,
        &mut solid_buf,
        &mut blur_tmp,
        spec.chips - old,
        l * 0.75,
        amp,
        &mut r,
    );
    wear(
        &mut g,
        &mut fresh,
        &mut old_v,
        &mut solid_buf,
        &mut blur_tmp,
        0.03 + 0.10 * spec.wear,
        l * 0.018,
    );

    // Small bites out of the edges, too late to be worn round.
    let bites = (spec.chips as f32 * 2.5 * (1.0 - river) * (1.2 - spec.wear)) as u32;
    strike(&mut g, &mut fresh, &mut solid_buf, &mut blur_tmp, bites, l * 0.32, amp, &mut r);

    // Shells and thin beds, in the shape itself: a river has rolled most of them away.
    let broken = Broken::new(
        spec.lithology,
        l,
        h,
        spec.relief.min(1.5) * (1.0 - 0.75 * river),
        beds.up,
        r.offset(),
        r.next_u64() as u32,
    );
    old_v.copy_from_slice(&g.v);
    let old_s = old_v.as_slice();
    let (gn, go, gh) = (g.n, g.origin, g.h);
    crate::grid::layers(&mut g.v, gn[0] * gn[1], |z, sl| {
        for y in 0..gn[1] {
            for x in 0..gn[0] {
                let local = x + gn[0] * y;
                let d = sl[local];
                if d > 0.004 * l + gh * 3.0 || d < -(0.05 * l + gh * 6.0) {
                    continue;
                }
                let i = local + z * gn[0] * gn[1];
                let p = go + Vec3::new(x as f32, y as f32, z as f32) * gh;
                let n = crate::grid::slope_in(old_s, gn, i);
                sl[local] = d + broken.cut(p - n * d - mid, n);
            }
        }
    });

    crack(&mut g, &mut fresh, spec, &faces, mid, l, &mut r);

    // Grain: pits where a crystal or a shell fell out, coarser on old skin.
    let grain = r.offset();
    let pit = k.pit * l * spec.relief * (1.0 - 0.6 * river);
    let grain_band = pit * 8.0 + h * 4.0;
    let f = (0.16 / h).min(26.0 / l * 1.6);
    g.update(|p, i, d| {
        if d.abs() > grain_band {
            return d;
        }
        let a = 0.55 + 0.45 * (1.0 - fresh[i]);
        let a = a * (0.25 + 1.2 * smooth(-0.3, 0.5, noise(p * (5.0 / l) + grain)));
        let n = fbm(p * f + grain, 3, 0.6);
        let hole = smooth(0.25, 0.75, noise(p * f * 0.62 + grain + Vec3::splat(9.0)));
        // the thin layers a bed was laid down in, etched by rain where the skin is old
        let q = beds.up * beds.up.dot(p - mid);
        let lamina = if k.ledge > 0.0 {
            let along = (p - mid - q) * 0.12;
            noise((q + along) * (f * 0.8) + grain) * smooth(-0.2, 0.4, noise(p * (4.0 / l) + patch))
        } else {
            0.0
        };
        d + pit * a * (0.9 * n + 1.5 * hole + 1.3 * lamina)
    });
    g.keep_largest();
    g.close();
    // Wear made it smaller: give it back the size that was asked for, foot where it was.
    let (lo, hi) = g.bounds();
    let s = l / (hi - lo).max_element();
    let from = Vec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
    let to = Vec3::Y * (-spec.buried * (hi.y - lo.y) * s);
    let mut hard = vec![0.0f32; g.v.len()];
    let gv = &g.v;
    let (gn, go, gh) = (g.n, g.origin, g.h);
    crate::grid::layers(&mut hard, gn[0] * gn[1], |z, sl| {
        let z_off = z * gn[0] * gn[1];
        let pz = go.z + z as f32 * gh;
        for y in 0..gn[1] {
            let y_off = y * gn[0];
            let py = go.y + y as f32 * gh;
            for x in 0..gn[0] {
                let d = gv[z_off + y_off + x];
                if d.abs() < gh * 3.0 {
                    let p = Vec3::new(go.x + x as f32 * gh, py, pz);
                    sl[y_off + x] = beds.hardness(p - mid).clamp(0.0, 1.0);
                }
            }
        }
    });
    g.origin = (g.origin - from) * s + to;
    g.h *= s;
    for d in &mut g.v {
        *d *= s;
    }
    Ok(Volume {
        grid: g,
        fresh,
        hard,
    })
}

/// Points on the surface that stand proud, found by trying at random.
fn proud_point(g: &Grid, s: &[f32], r: &mut Rng) -> Option<(Vec3, Vec3)> {
    let mut best: Option<(f32, Vec3)> = None;
    for _ in 0..4000 {
        let c = |n: usize, r: &mut Rng| 1 + (r.f() * (n - 2) as f32) as usize;
        let (x, y, z) = (c(g.n[0], r), c(g.n[1], r), c(g.n[2], r));
        let i = x + g.n[0] * (y + g.n[1] * z);
        if g.v[i].abs() > g.h {
            continue;
        }
        let p = g.point(x, y, z);
        let p = p - g.slope(i) * g.v[i];
        // proud, above ground, and a little luck
        let score = (0.5 - g.sample_of(s, p)) + 0.06 * r.f() + if p.y < 0.0 { -0.2 } else { 0.0 };
        if best.is_none_or(|b| score > b.0) {
            best = Some((score, p));
        }
        if score > 0.22 {
            break;
        }
    }
    let p = best.filter(|b| b.0 > 0.10)?.1;
    // out of the edge, half way between its two faces
    let e = g.h * 1.5;
    let d = |a: Vec3| g.sample_of(s, p - a * e) - g.sample_of(s, p + a * e);
    let n = Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(Vec3::Y);
    Some((p, n))
}

fn strike(
    g: &mut Grid,
    fresh: &mut [f32],
    solid_buf: &mut Vec<f32>,
    blur_tmp: &mut Vec<f32>,
    count: u32,
    l: f32,
    amp: f32,
    r: &mut Rng,
) {
    if count == 0 {
        return;
    }
    g.solid_into(l * 0.05, solid_buf, blur_tmp);
    let s = solid_buf.as_slice();
    for _ in 0..count {
        let Some((p, n)) = proud_point(g, &s, r) else {
            return;
        };
        // many small flakes, few large
        let u = r.f();
        let wide = l * (0.05 + 0.20 * u * u * u);
        let deep = wide * r.range(0.10, 0.26);
        let n = (n + r.dir() * 0.3).normalize();
        let c = p - n * deep;
        // the scar is a piece of a large sphere: hollow by a fraction of its width
        let big = wide * r.range(4.0, 14.0);
        let centre = c + n * big;
        let off = r.offset();
        let (lo, hi) = (p - Vec3::splat(wide * 2.0), p + Vec3::splat(wide * 2.0));
        let (gn, go, gh) = (g.n, g.origin, g.h);
        let clamp = |v: f32, a: usize| ((v - go[a]) / gh).clamp(0.0, (gn[a] - 1) as f32) as usize;
        for z in clamp(lo.z, 2)..=clamp(hi.z, 2) {
            for y in clamp(lo.y, 1)..=clamp(hi.y, 1) {
                for x in clamp(lo.x, 0)..=clamp(hi.x, 0) {
                    let i = x + gn[0] * (y + gn[1] * z);
                    let q = g.point(x, y, z);
                    let bowl = (q - centre).length() - big;
                    // ripples spreading from the blow
                    let e = (q - p).length();
                    let rough = 0.35 * amp * noise(q * (7.0 / l) + off)
                        + 0.006 * wide * libm::sinf(e / wide * 26.0);
                    // a flake is thin: it never digs a hole
                    let cut = (-(bowl + rough))
                        .min(wide * 1.7 - e)
                        .min(g.v[i] + deep * 1.2);
                    if cut > g.v[i] {
                        g.v[i] = cut;
                        fresh[i] = 1.0;
                    } else if cut > g.v[i] - 1.5 * gh {
                        fresh[i] = fresh[i].max(1.0 - (g.v[i] - cut) / (1.5 * gh));
                    }
                }
            }
        }
    }
}

/// Cracks follow the joint directions, wander, and close as they go in.
fn crack(
    g: &mut Grid,
    fresh: &mut [f32],
    spec: &StoneSpec,
    faces: &[Face],
    mid: Vec3,
    l: f32,
    r: &mut Rng,
) {
    for _ in 0..spec.cracks {
        let f = faces[(r.f() * 6.0) as usize];
        let n = (f.n + r.dir() * 0.18).normalize();
        let d = f.d * r.range(-0.55, 0.65);
        let off = r.offset();
        let h = g.h;
        let open = (l * r.range(0.003, 0.007)).max(g.h * 1.1);
        let depth = l * r.range(0.06, 0.20);
        // A joint opens from an edge and dies out inside the rock, or runs right through.
        let along = n.cross(r.dir()).normalize_or(n.any_orthonormal_vector());
        let end = l * r.range(-0.12, 0.55);
        let old = g.v.clone();
        let old = &old;
        g.update(|p, i, v| {
            let q = p - mid;
            let plain = n.dot(q) - d;
            // fbm(..., 3, 0.45) stays well inside 2.5 in magnitude.
            if plain.abs() > open * 4.0 + 0.045 * l * 2.5 {
                return v;
            }
            let warp = 0.045 * l * fbm(q * (3.0 / l) + off, 3, 0.45);
            let e = (plain + warp).abs();
            if e > open * 4.0 {
                return v;
            }
            let run = smooth(end, end - 0.45 * l, along.dot(q));
            // It ends by getting shallow, not thin: a slit thinner than a cell would break up
            // into a row of holes.
            let deep = depth * run * (1.0 + 0.35 * noise(q * (5.0 / l) + off)) - open * 0.4;
            // narrow at its end, and wider in some stretches than in others
            let wide = (0.55 + 0.75 * run) * (1.0 + 0.55 * noise(q * (6.0 / l) + off));
            let narrow = (1.0 + 0.5 * old[i] / depth).clamp(0.4, 1.0);
            let w = (open * wide * narrow).max(h * 0.8);
            // chips gone from its lips
            let lip = smooth(-3.5 * open, 0.0, old[i])
                * smooth(0.05, 0.45, noise(q * (17.0 / l) + off + Vec3::splat(31.0)));
            v.max((w + 2.2 * open * lip * run - e).min(old[i] + deep))
        });
        for (f, (a, b)) in fresh.iter_mut().zip(g.v.iter().zip(old)) {
            if a > b {
                *f = 0.0;
            }
        }
    }
}
