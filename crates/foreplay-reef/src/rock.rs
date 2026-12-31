// SPDX-License-Identifier: MPL-2.0
//! Reef rock: heads of dead coral grown on one another, undercut, bored and crusted over.

use bevy_math::{Vec2, Vec3};
use foreplay_quarry::grid::Grid;
use foreplay_quarry::noise::{Rng, fbm, noise, smooth};

use crate::piece::{Piece, fill_voids, finish};

/// The shapes of the set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    /// A free-standing bommie, narrow at the foot. Tall sizes make a pinnacle.
    Block,
    /// Shelves over hollows, for a drop-off. Its back, towards -z, goes into the slope.
    Ledge,
    /// Two feet and a span. The way through runs along z.
    Arch,
    /// Broken coral and cobbles lying on sand.
    Rubble,
}

impl Form {
    pub const ALL: [Self; 4] = [Self::Block, Self::Ledge, Self::Arch, Self::Rubble];
}

/// A piece of reef rock to cook. Metres; y is up and the sea floor is the plane y = 0.
#[derive(Clone, Debug, PartialEq)]
pub struct ReefSpec {
    pub form: Form,
    pub seed: u64,
    /// Full size along x, y, z above the sea floor.
    pub size: Vec3,
    /// How far the sea has eaten in under it, 0..1.
    pub undercut: f32,
    /// Pockets and bored holes, 1 is usual.
    pub holes: f32,
    /// Knobs and crusts grown on it, 1 is usual.
    pub growth: f32,
    /// Grid cells along the longest side.
    pub cells: u32,
    /// Triangles of each level of detail, falling.
    pub triangles: [usize; 4],
}

impl ReefSpec {
    #[must_use]
    pub fn new(form: Form, size: Vec3, seed: u64) -> Self {
        let mut r = Rng::new(seed ^ 0x2EEF);
        let big =
            matches!(form, Form::Arch | Form::Block | Form::Ledge) && size.max_element() > 2.5;
        Self {
            form,
            seed,
            size,
            undercut: r.range(0.45, 0.9),
            holes: r.range(0.8, 1.2),
            growth: r.range(0.8, 1.2),
            cells: 224,
            triangles: if big {
                [60_000, 8_000, 1_400, 220]
            } else {
                [30_000, 6_000, 1_200, 200]
            },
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
            ok("size", s, 0.05, 60.0)?;
        }
        ok(
            "longest side over shortest",
            self.size.max_element() / self.size.min_element(),
            1.0,
            12.0,
        )?;
        ok("undercut", self.undercut, 0.0, 1.0)?;
        ok("holes", self.holes, 0.0, 3.0)?;
        ok("growth", self.growth, 0.0, 3.0)?;
        ok("cells", self.cells as f32, 32.0, 512.0)?;
        if self.triangles.windows(2).any(|w| w[0] <= w[1]) || self.triangles[3] < 60 {
            return Err("triangles must fall, and end at 60 or more".into());
        }
        Ok(())
    }

    /// The way through an [`Form::Arch`]: the middle of its opening, and half its clear width and
    /// height. It runs along z and nothing grows into it.
    #[must_use]
    pub fn way_through(&self) -> (Vec3, Vec2) {
        let s = self.size;
        (
            Vec3::new(0.0, 0.30 * s.y, 0.0),
            Vec2::new(0.21 * s.x, 0.29 * s.y),
        )
    }
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}
fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

/// Three random numbers for a cell of space.
fn three(c: [i32; 3], salt: u32) -> Vec3 {
    let mut r = (c[0] as u32)
        .wrapping_mul(0x8DA6_B343)
        .wrapping_add((c[1] as u32).wrapping_mul(0xD816_3841))
        .wrapping_add((c[2] as u32).wrapping_mul(0xCB1A_B31F))
        ^ salt.wrapping_mul(0x9E37_79B1);
    let mut f = || {
        r ^= r >> 15;
        r = r.wrapping_mul(0x2C1B_3C6D);
        r ^= r >> 12;
        r = r.wrapping_mul(0x297A_2D39);
        r ^= r >> 15;
        (r >> 8) as f32 / 16_777_216.0
    };
    Vec3::new(f(), f(), f())
}

/// Balls strewn through space, about one a cell, `share` of them there: distance to the nearest,
/// in cells. Their radii run from `small` to `large`.
fn balls(q: Vec3, share: f32, small: f32, large: f32, salt: u32) -> f32 {
    if share <= 0.0 {
        return 1.0;
    }
    let i = q.floor();
    let f = q - i;
    let i = [i.x as i32, i.y as i32, i.z as i32];
    let mut a = 1.0f32;
    let axis_min = |o: i32, fk: f32| match o {
        -1 => fk + 0.1,
        1 => 1.1 - fk,
        _ => 0.0,
    };
    for oz in -1..=1 {
        let dz = axis_min(oz, f.z);
        let dz2 = dz * dz;
        for oy in -1..=1 {
            let dy = axis_min(oy, f.y);
            let dyz2 = dz2 + dy * dy;
            let lim = a + large;
            if dyz2 >= lim * lim {
                continue;
            }
            for ox in -1..=1 {
                let dx = axis_min(ox, f.x);
                let lim = a + large;
                if dyz2 + dx * dx >= lim * lim {
                    continue;
                }
                let c = [i[0] + ox, i[1] + oy, i[2] + oz];
                let r = three(c, salt ^ 0x51);
                if r.x >= share {
                    continue;
                }
                let at = Vec3::new(ox as f32, oy as f32, oz as f32) + 0.1 + 0.8 * three(c, salt);
                a = a.min((f - at).length() - (small + (large - small) * r.y * r.y));
            }
        }
    }
    a
}

/// Distance to the nearest of the points strewn one to a cell, in cells.
fn nearest(q: Vec3, salt: u32) -> f32 {
    let i = q.floor();
    let f = q - i;
    let i = [i.x as i32, i.y as i32, i.z as i32];
    // Visit home cell first so neighbor slabs prune tightly without altering exact parity.
    let mut a = (f - (0.12 + 0.76 * three(i, salt))).length_squared();
    let axis_min = |o: i32, fk: f32| match o {
        -1 => fk + 0.12,
        1 => 1.12 - fk,
        _ => 0.0,
    };
    for oz in -1..=1 {
        let dz = axis_min(oz, f.z);
        let dz2 = dz * dz;
        if dz2 >= a {
            continue;
        }
        for oy in -1..=1 {
            let dy = axis_min(oy, f.y);
            let dyz2 = dz2 + dy * dy;
            if dyz2 >= a {
                continue;
            }
            for ox in -1..=1 {
                if ox == 0 && oy == 0 && oz == 0 {
                    continue;
                }
                let dx = axis_min(ox, f.x);
                if dyz2 + dx * dx >= a {
                    continue;
                }
                let c = [i[0] + ox, i[1] + oy, i[2] + oz];
                let at =
                    Vec3::new(ox as f32, oy as f32, oz as f32) + 0.12 + 0.76 * three(c, salt);
                a = a.min((f - at).length_squared());
            }
        }
    }
    a.sqrt()
}

/// The rough outline before anything grows on it. Good distances are not needed, only a sound
/// sign and about the right slope near the skin.
struct Outline {
    form: Form,
    size: Vec3,
    undercut: f32,
    off: Vec3,
    /// Shelves of a ledge: height, half thickness, reach.
    shelves: Vec<[f32; 3]>,
    way: (Vec3, Vec2),
}

impl Outline {
    fn at(&self, p: Vec3) -> f32 {
        let s = self.size;
        let l = s.max_element();
        // Nothing the sea made is straight.
        let w = Vec3::new(
            noise(p * (1.7 / l) + self.off),
            noise(p * (1.7 / l) + self.off + Vec3::splat(31.0)),
            noise(p * (1.7 / l) + self.off + Vec3::splat(67.0)),
        ) * (0.16 * l);
        let q = p + Vec3::new(w.x, w.y * 0.4, w.z);
        let t = (q.y / s.y).clamp(-0.2, 1.2);
        match self.form {
            Form::Ledge => {
                let half = 0.5 * s;
                let back = -half.z;
                // the wall behind the shelves, standing out in buttresses
                let rib = smooth(
                    -0.05,
                    0.45,
                    noise(Vec3::new(q.x * 0.9, q.y * 0.35, 2.0) + self.off),
                );
                let wall = 0.34 - 0.16 * self.undercut + 0.34 * rib + 0.10 * (1.0 - t);
                let mut d = q.z - (back + s.z * wall);
                for (i, [y, thick, reach]) in self.shelves.iter().enumerate() {
                    let lobe = noise(Vec3::new(q.x * 2.6 / s.x, i as f32 * 5.0, 0.0) + self.off);
                    let sag = noise(Vec3::new(q.x * 1.9 / s.x, i as f32 * 9.0, 7.0) + self.off);
                    // it is broken away in bays, and reaches furthest over the buttresses
                    let bay = noise(Vec3::new(q.x * 1.15, 3.0 + i as f32 * 1.7, 0.0) + self.off);
                    let z = q.z
                        - (back
                            + s.z * reach * (0.92 + 0.40 * lobe + 0.85 * bay).clamp(0.30, 1.08));
                    // a shelf thins to its lip
                    let th = thick * (1.0 - 0.45 * smooth(-0.5 * s.z, 0.0, z));
                    let e = (q.y - y - 0.30 * s.y * sag).abs() - th;
                    let r = 0.5 * thick;
                    let box_ = Vec2::new((e + r).max(0.0), (z + r).max(0.0)).length()
                        + (e + r).max(z + r).min(0.0)
                        - r;
                    d = smin(d, box_, 0.09 * l);
                }
                let side = q.x.abs() - half.x * (0.92 + 0.10 * noise(q * (2.0 / l) + self.off));
                smax(smax(d, side, 0.10 * l), q.y - s.y, 0.08 * l).max(back - p.z)
            }
            Form::Arch => {
                let (c, r) = self.way;
                // round the opening: measured in opening sizes
                let e = Vec2::new(
                    (q.x - c.x) / (r.x * 1.12),
                    ((q.y - c.y) / (r.y * 1.12)).max(0.0),
                );
                let near = (1.0 - e.length()) * r.min_element();
                let foot = 0.20 * s.x * smooth(0.45, 0.0, t);
                let out = Vec2::new(q.x / (0.5 * s.x), (q.y / s.y).max(0.0));
                let k = (out.x.abs().powi(3) + out.y.powi(3)).cbrt() - 0.96;
                let far = k * 0.5 * s.x - 0.3 * foot;
                let deep = q.z.abs()
                    - 0.5 * s.z * (0.62 + 0.30 * smooth(0.6, 0.0, t) + 0.12 * w.z / l * 6.0);
                smax(smax(near, far, 0.10 * l), deep, 0.18 * l)
            }
            Form::Block | Form::Rubble => {
                // narrow at the foot, where sand scours and the shade kills what grows
                let neck = 1.0 - 0.42 * self.undercut * smooth(0.42, 0.10, t);
                // lobed in plan, and leaning into its own shape
                let lobe = noise(Vec3::new(q.x, q.y * 0.5, q.z) * (2.4 / s.x.min(s.z)) + self.off);
                let e = Vec2::new(q.x / (0.5 * s.x * neck), q.z / (0.5 * s.z * neck));
                let wide = 0.88 + 0.34 * lobe - 0.20 * smooth(0.55, 1.05, t);
                let side = (e.length() - wide) * 0.5 * s.x.min(s.z) * neck;
                let hump = noise(
                    Vec3::new(q.x, 0.0, q.z) * (2.0 / s.x.min(s.z)) + self.off + Vec3::splat(13.0),
                );
                let crown = q.y - s.y * (0.90 + 0.22 * hump - 0.34 * e.length_squared().min(1.5));
                smax(side, crown, 0.34 * s.min_element())
            }
        }
    }
}

/// Cook a piece of reef rock.
///
/// `uv.x` of its vertices is how much a crust has grown there, 0 bare to 1 thick.
///
/// # Errors
/// When the spec is out of range.
pub fn reef_rock(spec: &ReefSpec) -> Result<Piece, String> {
    spec.check()?;
    if spec.form == Form::Rubble {
        return Ok(rubble(spec));
    }
    let mut r = Rng::new(spec.seed);
    let s = spec.size;
    let l = s.max_element();
    let h = l * 1.1 / spec.cells as f32;
    let buried = 0.10 * s.y.min(s.x);
    let shelves = if spec.form == Form::Ledge {
        let n = 2 + usize::from(s.y > 0.55 * s.x) + usize::from(r.f() < 0.4);
        (0..n)
            .map(|i| {
                let t = (i as f32 + 0.75 + 0.22 * r.s()) / n as f32;
                [
                    t * s.y * 0.92,
                    s.y / n as f32 * r.range(0.16, 0.27),
                    r.range(0.62, 0.95) * (1.0 - 0.12 * t),
                ]
            })
            .collect()
    } else {
        Vec::new()
    };
    let outline = Outline {
        form: spec.form,
        size: s,
        undercut: spec.undercut,
        off: r.offset(),
        shelves,
        way: spec.way_through(),
    };

    // Heads of old coral, sitting in the outline and bulging out of it.
    let mut heads: Vec<(Vec3, Vec3)> = Vec::new();
    let half = 0.5 * s;
    for _ in 0..6000 {
        if heads.len() >= 90 {
            break;
        }
        let c = Vec3::new(r.s() * half.x, r.f() * s.y, r.s() * half.z);
        let u = r.f();
        let a = (l * 0.045 + l * 0.12 * u * u).min(0.9 + 0.1 * l);
        let d = outline.at(c);
        // most of a head shows on the top and the shoulders, few under the overhangs
        let under = outline.at(c - Vec3::Y * a * 1.6) > 0.0;
        if d > -0.25 * a || d < -1.1 * a || (under && r.f() < 0.75) {
            continue;
        }
        let flat = r.range(0.55, 0.95);
        heads.push((c, Vec3::new(a, a * flat, a * r.range(0.8, 1.2))));
    }

    let pad = Vec3::splat(l * 0.09 + h * 4.0);
    let lo = Vec3::new(-half.x, -buried, -half.z) - pad * Vec3::new(1.0, 0.25, 1.0);
    let hi = Vec3::new(half.x, s.y, half.z) + pad;
    let blend = 0.030 * l;
    let warp = r.offset();
    // The big shape is smooth: work it out on wider cells and read it between them.
    let mut big = Grid::new(
        lo - Vec3::splat(3.0 * h),
        hi + Vec3::splat(6.0 * h),
        3.0 * h,
    );
    big.update(|p, _, _| {
        let mut d = outline.at(p);
        if d.abs() > 0.35 * l {
            return d;
        }
        let q = p + Vec3::new(
            noise(p * 2.1 + warp),
            noise(p * 2.1 + warp + 9.0),
            noise(p * 2.1 + warp + 19.0),
        ) * 0.10;
        for (c, a) in &heads {
            let k = ((q - *c) / *a).length();
            if k < 2.2 {
                d = smin(d, (k - 1.0) * a.y, blend);
            }
        }
        d
    });
    let mut g = Grid::new(lo, hi, h);
    g.update(|p, _, _| big.sample(p));

    // What the sea takes away: crevices along old seams, pockets, then bored holes.
    let (seam, gate) = (r.offset(), r.offset());
    let old = g.clone();
    let k = spec.holes;
    let shade = |p: Vec3, i: usize| {
        // the undersides and flanks are eaten most
        let up = old.slope(i).y;
        (0.35 + 0.65 * smooth(0.75, -0.2, up)) * smooth(-0.35, 0.35, noise(p * 1.9 + gate))
    };
    g.update(|p, i, d| {
        if d > h * 3.0 || d < -0.5 {
            return d;
        }
        let a = shade(p, i) * k.min(1.6);
        let bend = Vec3::new(
            noise(p * 3.7 + seam),
            noise(p * 3.7 + seam + 40.0),
            noise(p * 3.7 + seam + 80.0),
        );
        let mut d = d;
        // seams between old growths, wide at the mouth
        let q = p * Vec3::new(1.0, 1.7, 1.0) * 0.95 + bend * 0.22 + seam;
        let n = (noise(q) + 0.35 * noise(q * 2.3)).abs() / 1.6;
        let open = (0.030 + 0.045 * a) * (1.0 + 2.2 * old.v[i]).clamp(0.25, 1.0);
        let deep = old.v[i] + 0.10 + 0.34 * a;
        d = smax(d, (open - n).min(deep), 0.05);
        for (cell, share, small, large, deep, salt) in [
            (0.62f32, 0.42f32, 0.10f32, 0.42f32, 0.42f32, 1u32),
            (0.27, 0.40, 0.10, 0.36, 0.16, 2),
            (0.115, 0.50, 0.12, 0.36, 0.07, 3),
        ] {
            if large * cell < 1.6 * h {
                continue;
            }
            let b = balls(
                (p + bend * cell * 0.35) / cell,
                (share * a * 1.5).min(0.85),
                small,
                large,
                salt ^ 0x3C,
            ) * cell;
            d = smax(d, (-b).min(old.v[i] + deep), 0.22 * cell * large + h);
        }
        d
    });

    // What grows back: knobs on everything that stands in the light, and thin crusts that round
    // off the lips of the holes.
    let old = g.clone();
    let lit = old.solid(0.05 * l);
    let grow = r.offset();
    let g1 = spec.growth;
    let mut crust = vec![0.0f32; g.v.len()];
    {
        let old = &old;
        let lit = &lit;
        let amount = |p: Vec3, i: usize| -> f32 {
            let n = old.slope(i);
            let open = smooth(0.78, 0.48, lit[i]);
            let patch = smooth(
                -0.30,
                0.35,
                noise(p * 2.3 + grow) + 0.4 * noise(p * 6.1 + grow),
            );
            open * (0.25 + 0.75 * smooth(-0.35, 0.55, n.y)) * patch
        };
        foreplay_quarry::grid::layers(&mut crust, 1, |i, c| {
            if old.v[i].abs() < 0.36 {
                c[0] = amount(old.place(i), i);
            }
        });
        let crust = &crust;
        g.update(|p, i, d| {
            if !(-0.15..0.34).contains(&d) {
                return d;
            }
            let a = crust[i] * g1;
            let bend = Vec3::new(
                noise(p * 9.0 + grow),
                noise(p * 9.0 + grow + 40.0),
                noise(p * 9.0 + grow + 80.0),
            );
            let q = p + bend * 0.02;
            // Growth swells into domes that meet in creases, small domes on large ones.
            let mut out = 0.0;
            for (cell, salt) in [(0.42f32, 11u32), (0.17, 12), (0.075, 13), (0.036, 14)] {
                if cell < 4.0 * h {
                    continue;
                }
                let e = nearest(q / cell, salt);
                out += cell * (0.34 * (1.0 - (e * 1.25).min(1.0).powi(2)).sqrt() - 0.10);
            }
            let d = d - out * (0.30 + 0.70 * a.min(1.3));
            // and everything is rough to the hand
            d + 0.010 * fbm(p * 11.0 + grow, 4, 0.62)
                + 0.006 * fbm(p * 34.0 + grow, 2, 0.6) * smooth(0.06, 0.03, h)
        });
    }
    if spec.form == Form::Arch {
        // whatever grew, a swimmer gets through
        let (c, r) = spec.way_through();
        g.update(|p, _, d| {
            let e = Vec2::new((p.x - c.x) / r.x, (p.y - c.y).max(0.0) / r.y);
            smax(d, (1.0 - e.length()) * r.min_element(), 0.06)
        });
    }
    fill_voids(&mut g);
    g.keep_largest();
    g.close();
    Ok(finish(&g, 0, &spec.triangles, false, &|p| {
        g.sample_of(&crust, p)
    }))
}

/// One loose thing in a rubble bed.
struct Bit {
    /// Ends and radii of its parts.
    parts: Vec<(Vec3, Vec3, f32, f32)>,
    lump: f32,
}

fn rubble(spec: &ReefSpec) -> Piece {
    let mut r = Rng::new(spec.seed);
    let s = spec.size;
    let l = s.max_element();
    let h = l * 1.05 / spec.cells as f32;
    let half = 0.5 * s;
    let mut g = Grid::new(
        Vec3::new(-half.x, -0.10 * l, -half.z) - Vec3::splat(4.0 * h),
        Vec3::new(half.x, s.y, half.z) + Vec3::new(1.0, 1.0, 1.0) * (0.12 * l),
        h,
    );
    g.v.fill(l);
    let [nx, ny, nz] = g.n;
    // height of what lies there already
    let mut floor = vec![0.0f32; nx * nz];
    let area = s.x * s.z;
    let count = (area * 60.0).clamp(24.0, 900.0) as usize;
    for i in 0..count {
        // large ones first, small ones fall between them
        let t = i as f32 / count as f32;
        let big = (0.16 * (1.0 - t) * (1.0 - t) + 0.045) * r.range(0.7, 1.3);
        let a = r.f() * std::f32::consts::TAU;
        let e = r.f().sqrt() * (0.96 - 0.2 * r.f());
        let c = Vec3::new(
            libm::cosf(a) * e * (half.x - big),
            0.0,
            libm::sinf(a) * e * (half.z - big),
        );
        let flat = Vec3::new(r.s(), 0.16 * r.s(), r.s()).normalize_or(Vec3::X);
        let kind = r.f();
        let bit = if kind < 0.62 {
            // a stick of staghorn with the stubs of its side branches
            let rad = (big * r.range(0.13, 0.20)).max(1.7 * h);
            let mut parts = Vec::new();
            let mut at = -flat * big;
            let mut dir = flat;
            for k in 0..3 {
                let to = at + dir * big * 0.7;
                let w = |k: i32| rad * (1.0 - 0.12 * k as f32);
                parts.push((at, to, w(k), w(k + 1)));
                if r.f() < 0.75 {
                    let side = (dir + r.dir() * Vec3::new(1.0, 0.45, 1.0) * 1.3).normalize();
                    parts.push((
                        to,
                        to + side * big * r.range(0.15, 0.5),
                        rad * 0.8,
                        rad * 0.6,
                    ));
                }
                at = to;
                dir = (dir + r.dir() * 0.35).normalize();
            }
            Bit { parts, lump: 0.10 }
        } else {
            // a cobble or a broken piece of plate
            let a = big * r.range(0.35, 0.6);
            Bit {
                parts: vec![(
                    -flat * big * 0.35,
                    flat * big * 0.35,
                    a,
                    a * r.range(0.6, 1.0),
                )],
                lump: 0.45,
            }
        };
        let low = bit
            .parts
            .iter()
            .fold(f32::INFINITY, |m, p| m.min(p.0.y - p.2).min(p.1.y - p.3));
        // it comes to rest on the highest thing below its middle parts
        let cell = |p: Vec3| {
            let x = ((p.x - g.origin.x) / h).clamp(0.0, (nx - 1) as f32) as usize;
            let z = ((p.z - g.origin.z) / h).clamp(0.0, (nz - 1) as f32) as usize;
            x + nx * z
        };
        let rest = bit
            .parts
            .iter()
            .fold(0.0f32, |m, p| m.max(floor[cell(c + (p.0 + p.1) * 0.5)]));
        // it slides off a heap and finds a gap
        let rest = rest * 0.45;
        let sink = if rest <= 0.0 {
            big * r.range(0.10, 0.35)
        } else {
            big * 0.10
        };
        let up = rest - low - sink;
        if up + big * 0.5 > s.y {
            continue;
        }
        let c = c + Vec3::Y * up;
        let off = r.offset();
        let pad = 4.0 * h + 0.05 * big;
        let (mut plo, mut phi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        let pre: Vec<(Vec3, Vec3, f32, f32, f32)> = bit
            .parts
            .iter()
            .map(|&(a, b, ra, rb)| {
                let ab = b - a;
                let inv_l2 = 1.0 / ab.length_squared().max(1e-12);
                let rm = ra.max(rb) + pad;
                plo = plo.min(a.min(b) - Vec3::splat(rm));
                phi = phi.max(a.max(b) + Vec3::splat(rm));
                (a, ab, inv_l2, ra, rb - ra)
            })
            .collect();
        let k = |v: f32, a: usize| ((v - g.origin[a]) / h).clamp(0.0, (g.n[a] - 1) as f32) as usize;
        let (x0, x1) = (k(c.x + plo.x, 0), k(c.x + phi.x, 0));
        let (y0, y1) = (k(c.y + plo.y, 1), k(c.y + phi.y, 1));
        let (z0, z1) = (k(c.z + plo.z, 2), k(c.z + phi.z, 2));
        let k_smin = 0.05 * big;
        let d_lim = 4.0 * h;
        let rough_amp = bit.lump * big * 0.55;
        let rough_freq = 1.5 / big;
        // Unit-stride (z, y, x) sweep over the tight part-aligned bounding box.
        for z in z0..=z1 {
            let pz = g.origin.z + z as f32 * h - c.z;
            let zb = z * ny * nx;
            for y in y0..=y1 {
                let py = g.origin.y + y as f32 * h - c.y;
                let row = zb + y * nx;
                for x in x0..=x1 {
                    let p = Vec3::new(g.origin.x + x as f32 * h - c.x, py, pz);
                    let mut d = f32::INFINITY;
                    for &(a, ab, inv_l2, ra, dr) in &pre {
                        let pa = p - a;
                        let t = (pa.dot(ab) * inv_l2).clamp(0.0, 1.0);
                        let e = (pa - ab * t).length() - (ra + dr * t);
                        d = smin(d, e, k_smin);
                    }
                    if d > d_lim {
                        continue;
                    }
                    let rough = rough_amp * fbm(p * rough_freq + off, 3, 0.55)
                        + 0.0035 * fbm(p * 70.0 + off, 2, 0.6);
                    let d = d + rough;
                    let i = row + x;
                    if d < g.v[i] {
                        g.v[i] = d;
                    }
                    if d < 0.0 {
                        let f = &mut floor[x + nx * z];
                        *f = f.max(py + c.y);
                    }
                }
            }
        }
    }
    // far cells only know that they are far
    fill_voids(&mut g);
    g.close();
    let off = r.offset();
    finish(&g, 1, &spec.triangles, false, &|p| {
        0.5 + 0.8 * noise(p * 7.0 + off)
    })
}
