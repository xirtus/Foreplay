// SPDX-License-Identifier: MPL-2.0
//! Dripstone grown by the water that makes it. Water enters where joints cross the ceiling and
//! creeps down the rock. Where the rock leans too far it lets go: a stalactite grows there, and
//! a stalagmite where the drop lands. Along a sloping ceiling the creeping line grows a curtain,
//! and down a wall many lines side by side build flowstone.

use bevy_math::{Vec2, Vec3};
use foreplay_quarry::grid::Grid;
use foreplay_quarry::noise::{Rng, noise, smooth};

use crate::shaft::{self, Job};
use crate::space::{Space, join};
use crate::spec::{CaveKind, CaveSpec, Walker};
use crate::{Formation, Growth, Piece};

pub struct Dripstone {
    /// Signed distance to the calcite laid on the rock, positive outside it.
    pub coat: Vec<f32>,
    pub pieces: Vec<Vec<Piece>>,
    pub formations: Vec<Formation>,
    jobs: Vec<Job>,
}

struct Creep {
    path: Vec<(Vec3, Vec3)>,
    /// Let go of the ceiling here.
    drop: bool,
}

/// Follow a film of water down the rock from `p`.
fn creep(g: &Grid, mut p: Vec3, r: &mut Rng) -> Creep {
    let step = g.h * 0.8;
    let mut path = Vec::new();
    for _ in 0..600 {
        let e = g.gradient(p);
        let l2 = e.length_squared();
        if l2 < 1e-4 {
            break;
        }
        let n = e / l2.sqrt();
        p -= (e * (g.sample(p) / l2.max(0.2))).clamp_length_max(g.h);
        path.push((p, n));
        let along = Vec3::NEG_Y + n * n.y;
        let slope = along.length();
        if n.y < -0.40 && (slope < 0.30 || r.f() < 0.012) {
            return Creep { path, drop: true };
        }
        if n.y > 0.85 {
            break;
        }
        // films wander
        let side = along.cross(n).normalize_or_zero() * (0.35 * r.s());
        p += (along / slope.max(1e-3) + side).normalize() * step;
    }
    Creep { path, drop: false }
}

/// First rock straight below `p`.
fn below(g: &Grid, p: Vec3) -> Option<Vec3> {
    let mut y = p.y - g.h * 2.0;
    while y > g.origin.y + g.h * 2.0 {
        let d = g.sample(Vec3::new(p.x, y, p.z));
        if d <= 0.0 {
            return Some(Vec3::new(p.x, y + d, p.z));
        }
        y -= d.max(g.h * 0.25);
    }
    None
}

pub fn grow(
    spec: &CaveSpec,
    space: &Space,
    g: &Grid,
    off: Vec3,
    joints: impl Fn(Vec3) -> f32,
) -> Dripstone {
    let mut out = Dripstone {
        coat: vec![f32::INFINITY; g.v.len()],
        pieces: Vec::new(),
        formations: Vec::new(),
        jobs: Vec::new(),
    };
    if spec.kind == CaveKind::LavaTube {
        lava_drips(spec, space, g, off, &mut out);
    }
    if spec.drip <= 0.0 {
        return out;
    }
    let mut r = Rng::new(spec.seed ^ 0xD21F);
    let [nx, ny, nz] = g.n;
    let mut stem: Vec<(Vec3, f32)> = Vec::new();
    let mut lines: Vec<(Vec<(Vec3, Vec3)>, f32)> = Vec::new();
    // One look per column of about 11 cm: is there a ceiling, and does it weep?
    let stride = ((0.11 / g.h).round() as usize).max(1);
    let share = (stride as f32 * g.h / 0.11).powi(2).min(4.0);
    for z in (2..nz - 2).step_by(stride) {
        for x in (2..nx - 2).step_by(stride) {
            for y in 2..ny - 2 {
                if !(g.at(x, y, z) > 0.0 && g.at(x, y + 1, z) <= 0.0) {
                    continue;
                }
                let p = g.point(x, y, z) + Vec3::new(r.f(), 0.0, r.f()) * g.h * stride as f32;
                let q = p + off;
                let damp = smooth(
                    0.62 - 0.85 * spec.drip,
                    1.05 - 0.75 * spec.drip,
                    0.5 + 0.9 * noise(q * 0.21) + 0.45 * noise(q * 0.75),
                );
                let seam = smooth(0.09, 0.0, joints(p));
                if r.f() < share * damp * (0.035 + 0.30 * seam) * (0.30 + 0.8 * spec.drip) {
                    let c = creep(g, p, &mut r);
                    if let (true, Some((at, _))) = (c.drop, c.path.last()) {
                        let w = damp * (0.6 + 0.8 * seam);
                        stem.push((*at, w));
                    }
                    if c.path.len() > 6 {
                        lines.push((c.path, damp));
                    }
                }
            }
        }
    }
    curtains(spec, space, &lines, &mut r, &mut out);
    flowstone(spec, space, g, off, &mut r, &mut stem, &mut out);
    stems(spec, space, g, &mut r, stem, &mut out);
    out.pieces.extend(shaft::all(&out.jobs, |j| {
        // thin ones are drawn as a simple turned shape
        if j.kind == Growth::Straw || (j.radius < 0.02 && j.kind != Growth::Stalagmite) {
            crate::lathe::stem_levels(j.kind, j.at, j.len, j.radius, j.seed)
        } else {
            shaft::levels(j, spec.fine)
        }
    }));
    out
}

/// The roof of a lava tube melted again in the hot gas, and dripped as it froze: short teeth, in
/// patches and in rows along the ribs of the lining.
fn lava_drips(spec: &CaveSpec, space: &Space, g: &Grid, off: Vec3, out: &mut Dripstone) {
    let mut r = Rng::new(spec.seed ^ 0x1A7A);
    let [nx, ny, nz] = g.n;
    for z in 2..nz - 2 {
        for x in 2..nx - 2 {
            for y in 2..ny - 2 {
                if !(g.at(x, y, z) > 0.0 && g.at(x, y + 1, z) <= 0.0) {
                    continue;
                }
                let p = g.point(x, y, z) + Vec3::new(r.f(), 0.0, r.f()) * g.h;
                let q = p + off;
                let patch = smooth(-0.05, 0.45, noise(q * 0.8) + 0.4 * noise(q * 2.9));
                if r.f() > 42.0 * g.h * g.h * patch || space.at(p).floor < 1.8 {
                    continue;
                }
                let e = g.gradient(p);
                let n = e.normalize_or_zero();
                if n.y > -0.30 {
                    continue;
                }
                let at = p - e * (g.sample(p) / e.length_squared().max(0.2));
                let len = 0.025 + 0.13 * r.f() * r.f() * patch;
                let radius = (0.010 + 0.13 * len) * r.range(0.8, 1.3);
                let mut p = crate::lathe::stem_levels(
                    Growth::Stalactite,
                    at + Vec3::Y * 0.02,
                    len + 0.02,
                    radius,
                    r.next_u64(),
                );
                for v in p.iter_mut().flat_map(|p| &mut p.vertices) {
                    v.calcite = 0.0;
                    v.wet = 0.15;
                }
                out.pieces.push(p);
                out.formations.push(Formation {
                    kind: Growth::LavaDrip,
                    at,
                    length: len,
                    radius,
                });
            }
        }
    }
}

/// Drops that fall close together feed one stalactite.
fn stems(
    spec: &CaveSpec,
    space: &Space,
    g: &Grid,
    r: &mut Rng,
    stem: Vec<(Vec3, f32)>,
    out: &mut Dripstone,
) {
    let mut kept: Vec<(Vec3, f32)> = Vec::new();
    let near = 0.10;
    let mut cells: std::collections::BTreeMap<[i32; 3], Vec<usize>> =
        std::collections::BTreeMap::new();
    for (p, w) in stem {
        let c = (p / 0.4).floor();
        let c = [c.x as i32, c.y as i32, c.z as i32];
        let mut own = None;
        for k in 0..27 {
            let q = [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1];
            for &i in cells.get(&q).into_iter().flatten() {
                // a big one drinks from further away
                if kept[i].0.distance(p) < near + 0.045 * kept[i].1.min(5.0) {
                    own = Some(i);
                }
            }
        }
        if let Some(i) = own {
            kept[i].1 += w;
        } else {
            cells.entry(c).or_default().push(kept.len());
            kept.push((p, w));
        }
    }
    let age = 0.35 + 1.1 * spec.drip;
    for (p, w) in kept {
        let Some(foot) = below(g, p) else { continue };
        let gap = p.y - foot.y;
        if gap < 0.35 {
            continue;
        }
        let luck = r.f();
        let mut len = age * (0.07 + 0.11 * w + 1.7 * luck.powi(9)) * r.range(0.6, 1.4);
        let route = space.route(Vec3::new(p.x, foot.y, p.z));
        let Walker {
            half_width, height, ..
        } = spec.walker;
        let on_route = route < half_width + 0.25;
        if on_route {
            len = len.min(gap - height - 0.30);
        }
        len = len.min(gap * 0.8);
        if len < 0.05 {
            continue;
        }
        let straw = w < 1.3 && r.f() < 0.35;
        let radius = if straw {
            0.0045 + 0.003 * r.f()
        } else {
            (0.012 + 0.062 * len) * r.range(0.75, 1.35)
        };
        let seed = r.next_u64();
        // the floor builds up when the drip is steady and lands on dry, still ground
        let wet = space.water(p.x, p.z).is_some_and(|y| y > foot.y);
        let mut clear = route > half_width + 0.45;
        let mut tall = 0.0;
        if clear && !wet && !straw && (w > 1.7 || luck > 0.86) && r.f() < 0.8 {
            tall = (len * r.range(0.25, 1.0) + 0.05 * w).min(gap * 0.7);
        }
        let wide = (0.035 + 0.10 * tall) * (0.6 + 1.3 * r.f() * r.f());
        clear &= route > half_width + 0.15 + 2.6 * wide;
        if !clear {
            tall = 0.0;
        }
        if tall > 0.08 && len + tall > gap * 0.80 {
            let waist = radius.max(wide * 0.6).max(0.05);
            add(out, g, Growth::Column, foot, gap, waist, seed);
            continue;
        }
        add(
            out,
            g,
            if straw {
                Growth::Straw
            } else {
                Growth::Stalactite
            },
            p,
            len,
            radius,
            seed,
        );
        if tall > 0.05 {
            add(out, g, Growth::Stalagmite, foot, tall, wide, seed ^ 7);
        }
    }
}

fn add(out: &mut Dripstone, g: &Grid, kind: Growth, at: Vec3, len: f32, radius: f32, seed: u64) {
    let up = |y: f32| at + Vec3::Y * y;
    match kind {
        Growth::Straw | Growth::Curtain | Growth::LavaDrip => {}
        Growth::Stalactite => {
            lay(
                out,
                g,
                up(0.06),
                up(-0.10 * len),
                radius * 1.45,
                radius * 0.7,
            );
        }
        Growth::Stalagmite => lay(out, g, up(-0.03), up(0.05), radius * 1.45, radius * 1.0),
        Growth::Column => {
            lay(
                out,
                g,
                up(-0.04),
                up(0.09 * len),
                radius * 1.6,
                radius * 0.8,
            );
            lay(
                out,
                g,
                up(len + 0.05),
                up(len * 0.88),
                radius * 1.9,
                radius * 0.8,
            );
        }
    }
    out.jobs.push(Job {
        kind,
        at,
        len,
        radius,
        seed,
    });
    out.formations.push(Formation {
        kind,
        at,
        length: len,
        radius,
    });
}

/// Calcite in the shape of a rounded cone from `a` to `b`.
fn lay(out: &mut Dripstone, g: &Grid, a: Vec3, b: Vec3, ra: f32, rb: f32) {
    let m = Vec3::splat(ra.max(rb) + g.h * 3.0);
    let lo = ((a.min(b) - m - g.origin) / g.h).floor().max(Vec3::ZERO);
    let hi = ((a.max(b) + m - g.origin) / g.h).ceil();
    let hi: [usize; 3] = std::array::from_fn(|k| (hi[k].max(0.0) as usize).min(g.n[k] - 1));
    let ab = b - a;
    let l2 = ab.length_squared().max(1e-9);
    for z in lo.z as usize..=hi[2] {
        for y in lo.y as usize..=hi[1] {
            for x in lo.x as usize..=hi[0] {
                let p = g.point(x, y, z);
                let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
                let d = p.distance(a + ab * t) - (ra + (rb - ra) * t);
                let c = &mut out.coat[x + g.n[0] * (y + g.n[1] * z)];
                *c = if c.is_finite() {
                    -join(-*c, -d, 0.05)
                } else {
                    d
                };
            }
        }
    }
}

/// Sheets of many thin runs down a wall.
fn flowstone(
    spec: &CaveSpec,
    space: &Space,
    g: &Grid,
    off: Vec3,
    r: &mut Rng,
    stem: &mut Vec<(Vec3, f32)>,
    out: &mut Dripstone,
) {
    // walls that weep: tried at random, kept where the damp is
    let [nx, ny, nz] = g.n;
    let area = (nx * nz) as f32 * g.h * g.h;
    let want = (area * 0.11 * spec.drip * spec.drip) as usize;
    let mut made = 0;
    for _ in 0..want * 400 {
        if made >= want {
            break;
        }
        let i = [nx, ny, nz].map(|n| 2 + (r.f() * (n - 4) as f32) as usize);
        let d = g.at(i[0], i[1], i[2]);
        if d.abs() > g.h * 0.7 {
            continue;
        }
        let p = g.point(i[0], i[1], i[2]);
        let n = g.gradient(p).normalize_or_zero();
        let q = p + off;
        if n.y.abs() > 0.5 || noise(q * 0.21) < 0.55 - spec.drip || space.at(p).floor < 1.2 {
            continue;
        }
        made += 1;
        let across = n.cross(Vec3::Y).normalize();
        let wide = r.range(0.35, 1.5);
        let runs = (wide / 0.045) as usize;
        for k in 0..runs {
            let s = (k as f32 + r.f()) / runs as f32 * 2.0 - 1.0;
            // the sheet starts higher in the middle
            let from = p + across * (s * wide) + Vec3::Y * (0.5 * (1.0 - s * s) + 0.25 * r.s());
            let e = g.gradient(from);
            if e.length_squared() < 0.05 || g.sample(from).abs() > 0.6 {
                continue;
            }
            let c = creep(g, from, r);
            let big = 0.028 + 0.055 * r.f() * r.f() + 0.02 * (1.0 - s * s);
            let count = c.path.len();
            for (j, w) in c.path.windows(2).enumerate() {
                let t = j as f32 / count as f32;
                // swells in slow waves on the way down, and thins out at the start
                let y = w[0].0.y;
                let swell =
                    1.0 + 0.30 * noise(Vec3::new(k as f32 * 0.35, y * 2.3, made as f32 * 9.0));
                let a = big * smooth(-0.05, 0.12, t) * swell * (1.0 + 0.5 * t);
                if space.route(w[0].0) > spec.walker.half_width + a + 0.1 || w[0].1.y < -0.3 {
                    lay(out, g, w[0].0, w[1].0, a, a);
                }
            }
            if let (true, Some((at, _))) = (c.drop, c.path.last()) {
                stem.push((*at, r.range(0.8, 2.4)));
            }
        }
    }
}

/// Thin folded sheets along the lines where water creeps down a sloping ceiling.
fn curtains(
    spec: &CaveSpec,
    space: &Space,
    lines: &[(Vec<(Vec3, Vec3)>, f32)],
    r: &mut Rng,
    out: &mut Dripstone,
) {
    let mut placed: Vec<Vec3> = Vec::new();
    for (path, damp) in lines {
        let run: Vec<Vec3> = path
            .iter()
            .take_while(|(_, n)| n.y < -0.12)
            .map(|(p, _)| *p)
            .collect();
        let Some((first, last)) = run.first().zip(run.last()) else {
            continue;
        };
        let flat = Vec2::new(last.x - first.x, last.z - first.z).length();
        if flat < 0.35 || r.f() > 0.75 * damp {
            continue;
        }
        let mid = run[run.len() / 2];
        if placed.iter().any(|q| q.distance(mid) < 0.28)
            || run.iter().any(|p| {
                space.route(*p) < spec.walker.half_width + 0.2 && space.at(*p).clear > -1.0
            })
        {
            continue;
        }
        placed.push(mid);
        let hang = (0.14 + 0.5 * flat * r.f()) * (0.4 + spec.drip);
        out.pieces
            .push(crate::lathe::curtain_levels(&run, hang, r.next_u64()));
        out.formations.push(Formation {
            kind: Growth::Curtain,
            at: mid,
            length: flat,
            radius: hang,
        });
    }
}
