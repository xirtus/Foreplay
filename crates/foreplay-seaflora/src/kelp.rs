// SPDX-License-Identifier: MPL-2.0
//! Giant kelp, *Macrocystis pyrifera*. One plant is many fronds that rise from one holdfast and
//! wind round each other to the surface, where they lie down and make the canopy. A frond is a thin
//! rope with a blade every hand's breadth, each held up by a pear-shaped float. New blades split off
//! one by one from the curved blade at its tip. At its foot stands a skirt of narrow blades that
//! carry the spores, and under it a mound of forked roots that grip the rock.
use crate::drape::{Drape, Draped, Hung, settle_all};
use crate::frill::{Frill, Sheet};
use crate::mesh::{Part, Path, Place, SeaMesh, SeaVertex, Skin};
use crate::rng::{Rng, wander};
use crate::{Dial, SeaLod, SeaPlant, Style};
use bevy_math::Vec3;
use std::borrow::Cow;
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// One plant. `Default` stands in 12 m of water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KelpSpec {
    /// From the rock to the surface at rest, in metres. The canopy lies exactly there.
    pub depth_m: f32,
    /// How many ropes: 1 or 2 for a young plant, 40 for an old one in quiet water.
    pub fronds: u32,
    /// How far the canopy reaches over the surface, in metres.
    pub canopy_m: f32,
    /// Which way the canopy lies in the plant's own space, in radians: `cos` on x, `sin` on z.
    pub canopy_heading: f32,
}

impl Default for KelpSpec {
    fn default() -> Self {
        Self {
            depth_m: 12.0,
            fronds: 11,
            canopy_m: 4.0,
            canopy_heading: 0.0,
        }
    }
}

const OLIVE: Vec3 = Vec3::new(0.066, 0.043, 0.0070);
const GOLD: Vec3 = Vec3::new(0.150, 0.098, 0.010);

/// A rope of a frond, and where it stops standing and starts to float.
struct Rope {
    path: Path,
    /// Its share of the way at which it reaches the surface; 1 or more when it never does.
    surface: f32,
    phase: f32,
}

impl Rope {
    fn afloat(&self, t: f32) -> f32 {
        let x = ((t - self.surface + 0.05) / 0.07).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    }

    /// The `sway` and `hold` of the rope itself at a place on it.
    fn sway(&self, t: f32, p: Vec3, depth: f32) -> ([f32; 4], [f32; 4]) {
        (
            [
                t * self.path.length() * 0.12,
                0.34 * p.y.max(0.0) / depth,
                self.phase,
                0.05 * t,
            ],
            p.extend(0.0).to_array(),
        )
    }
}

#[must_use]
pub fn grow(spec: &KelpSpec, seed: u64, lod: SeaLod) -> SeaMesh {
    styled(spec, &Style::new(SeaPlant::GiantKelp), seed, lod)
}

/// The blades of `style` on the ropes of `spec`.
pub(crate) fn styled(spec: &KelpSpec, style: &Style, seed: u64, lod: SeaLod) -> SeaMesh {
    let cloths = Cloths::new(style);
    let depth = spec.depth_m.max(1.0);
    let rng = Rng::new(seed ^ 0x6E1B);
    let mut mesh = SeaMesh::default();
    holdfast(&mut mesh, &mut rng.fork(900), lod);
    for f in 0..spec.fronds.max(1) {
        let (rope, mut own) = rope(spec, seed, f);
        frond(&mut mesh, &cloths, &rope, &mut own, depth, lod);
    }
    skirt(
        &mut mesh,
        &cloths,
        &mut rng.fork(901),
        spec.fronds,
        spec.canopy_heading,
        lod,
    );
    mesh
}

/// Rope `f` of a plant, and the dice for what grows on it.
fn rope(spec: &KelpSpec, seed: u64, f: u32) -> (Rope, Rng) {
    let plant = Rng::new(seed ^ 0x6E1B);
    let lean = plant.fork(5).range(0.0, TAU);
    let mut rng = plant.fork(u64::from(f) + 1);
    let depth = spec.depth_m.max(1.0);
    let wave = seed as u32 ^ (f * 77);
    let a = f as f32 * 2.4 + rng.range(-0.3, 0.3);
    // a third are still on their way up
    let young = spec.fronds > 2 && f % 3 == 2;
    let height = if young {
        depth * rng.range(0.25, 0.85)
    } else {
        depth * 1.2
    };
    let foot = 0.05 + 0.10 * rng.f();
    let wide = rng.range(0.05, 0.21);
    let over = rng.range(-0.55, 0.55) + spec.canopy_heading;
    let reach = spec.canopy_m * rng.range(0.45, 1.1);
    let bank = 0.8_f32.min(depth * 0.3);
    let up = height.min(depth - 0.05);
    let winds = rng.range(0.25, 0.6) * if rng.f() < 0.5 { -1.0 } else { 1.0 };
    let column = |y: f32| {
        // ropes wind round a common middle that itself wanders a little
        let b = a + y * winds + 0.9 * wander(y * 0.5, wave);
        let r =
            foot + (wide - foot) * (y / 2.5).min(1.0) * (0.75 + 0.35 * wander(y * 0.7, wave ^ 3));
        let middle = Vec3::new(lean.cos(), 0.0, lean.sin()) * (0.05 * y + 0.22 * (y * 0.55).sin());
        middle + Vec3::new(b.cos() * r, y, b.sin() * r)
    };
    let step = 0.12;
    let mut points: Vec<Vec3> = Vec::new();
    let straight = if height > depth { up - bank } else { up };
    let n = (straight / step).ceil().max(2.0) as usize;
    for i in 0..=n {
        points.push(column(0.22 + (straight - 0.22) * i as f32 / n as f32));
    }
    let mut surface = 2.0;
    if height > depth {
        let from = points[points.len() - 1];
        let quarter = bank * PI * 0.5;
        let total = quarter + reach;
        let m = (total / step).ceil() as usize;
        let mut p = from;
        for i in 1..=m {
            let s = (i as f32 - 0.5) / m as f32 * total;
            let pitch = (s / quarter).min(1.0) * PI * 0.5;
            // it takes up its heading while it bends over, then meanders
            let h = over + 0.7 * wander(s * 0.55, wave ^ 8) * (s / quarter).min(1.0);
            p += (Vec3::Y * pitch.cos() + Vec3::new(h.cos(), 0.0, h.sin()) * pitch.sin())
                * (total / m as f32);
            points.push(Vec3::new(
                p.x,
                p.y.min(depth - 0.03 - 0.03 * (0.5 + 0.5 * wander(s * 2.0, wave ^ 4))),
                p.z,
            ));
        }
        let lengths = points.len() as f32 - 1.0;
        surface = (n as f32 + quarter / total * m as f32) / lengths;
    }
    let phase = rng.range(0.0, TAU);
    (
        Rope {
            path: Path::through(&points),
            surface,
            phase,
        },
        rng,
    )
}

fn frond(mesh: &mut SeaMesh, cloths: &Cloths, rope: &Rope, rng: &mut Rng, depth: f32, lod: SeaLod) {
    let long = rope.path.length();
    let part = Part {
        skin: Skin::Stem,
        age: 0.2,
        color: Vec3::new(0.115, 0.072, 0.016),
        thin: 0.25,
        phase: 0.0,
        afloat: 0.0,
    };
    let (sides, gap, thick) = lod.pick([
        (6, 0.10, 1.0),
        (3, 0.30, 1.15),
        (2, 0.85, 1.7),
        (2, 2.6, 3.2),
    ]);
    let first = mesh.vertices.len();
    let rings = (long / gap).ceil().max(2.0) as usize + 1;
    mesh.tube(
        &rope.path,
        sides,
        rings,
        &part,
        |t| thick * (0.0058 - 0.0030 * t),
        |t, p| rope.sway(t, p, depth),
    );
    for (k, v) in mesh.vertices[first..].iter_mut().enumerate() {
        v.look[3] = rope.afloat((k / sides as usize) as f32 / (rings - 1) as f32);
    }

    // the last hand's breadth is where blades are being made
    let making = 0.36_f32.min(long * 0.3);
    let mut s = 0.45;
    let mut turn = rng.range(0.0, TAU);
    let mut k = 0;
    while s < long - making {
        let mut own = rng.fork(k + 1000);
        k += 1;
        turn += PI * 0.86 + own.range(-0.5, 0.5);
        let t = s / long;
        // light is what blades are for: few and worn at the bottom, close together at the top
        let shade = 1.0 - (s / depth).min(1.0);
        let old = cloths
            .style
            .aged((shade * 0.95 + own.range(-0.2, 0.15)).clamp(0.0, 0.95));
        let size = own.range(0.75, 1.15) * (1.0 - 0.45 * shade * own.f());
        let lost = own.f() < 0.40 * shade * shade * shade;
        s += (0.092 + 0.085 * (s / long * PI).sin()) * own.range(0.8, 1.25)
            / cloths.style.times(Dial::Branching);
        let rank = own.f();
        if lost || rank > lod.pick([0.95, 0.85, 0.66, 0.145]) {
            continue;
        }
        let grow = lod.pick([1.0, 1.0, 1.25, 2.2]);
        blade(
            mesh, cloths, rope, &mut own, t, turn, size, old, grow, depth, lod,
        );
    }
    tip(mesh, cloths, rope, rng, making, turn, depth, lod);
}

/// A blade with its float.
#[allow(clippy::too_many_arguments)]
fn blade(
    mesh: &mut SeaMesh,
    cloths: &Cloths,
    rope: &Rope,
    rng: &mut Rng,
    t: f32,
    turn: f32,
    size: f32,
    old: f32,
    grow: f32,
    depth: f32,
    lod: SeaLod,
) {
    let at = rope.path.at(t);
    let afloat = rope.afloat(t);
    let out = out_of(&at, turn, afloat);
    let azimuth = out.z.atan2(out.x);
    let (sway, hold) = rope.sway(t, at.point, depth);
    let far = sway[0];
    let hang = move |p: Vec3, loose: f32| {
        (
            [far, sway[1], azimuth, loose],
            [hold[0], hold[1], hold[2], p.distance(at.point)],
        )
    };
    let fresh = OLIVE.lerp(GOLD, rng.f() * 0.5 + 0.5 * (1.0 - old)) * rng.range(0.72, 1.25);

    // stalk and float point up and out, the blade streams from there
    let along = (out * 0.8 + at.along * 0.35 + Vec3::Y * (0.75 - 0.75 * afloat)).normalize();
    let bulb = 0.052 * size.sqrt() * rng.range(0.85, 1.15);
    let root = at.point + along * (0.012 + bulb * 0.95);
    if lod <= SeaLod::Near {
        float_(
            mesh,
            at.point,
            along,
            bulb,
            fresh.lerp(GOLD, 0.4),
            afloat,
            &hang,
            lod,
        );
    }
    let cloth = cloths.pick(azimuth - rope.phase, afloat > 0.5, rng);
    let scale = size * rng.range(0.82, 1.22) * cloths.style.times(Dial::Length);
    let hung = Hung {
        at: root,
        yaw: -rope.phase,
        scale,
        wider: grow * rng.range(0.85, 1.2) * cloths.style.times(Dial::Width),
        skip: lod.pick([[1, 2, 1], [3, 6, 1], [6, 6, 1], [6, 18, 1]]),
    };
    let first = mesh.vertices.len();
    let worn = old * rng.range(0.0, 0.5);
    mesh.drape(
        cloth,
        &hung,
        Skin::Wrinkled,
        afloat,
        |u, _, t| {
            // old blades fray and pale from the tip
            let pale = ((t - 1.0 + worn) * 3.0).clamp(0.0, 1.0);
            let rim = u.abs().powi(3);
            let c = fresh.lerp(GOLD, 0.5 * rim) * (0.85 + 0.25 * t);
            (
                c.lerp(Vec3::new(0.19, 0.145, 0.055), pale * 0.7),
                0.48 + 0.22 * rim - 0.22 * old,
                (old * 0.8 + pale * 0.3).min(0.95),
            )
        },
        |t, p| {
            let (mut sway, hold) = hang(p, 0.040 * scale * t * t);
            sway[2] = rope.phase;
            (sway, hold)
        },
    );
    if lod == SeaLod::Hero {
        teeth(mesh, first, [6, 18], 0.09 * scale);
    }
}

/// The settled blades one plant is hung with, in its own style.
struct Cloths<'a> {
    style: &'a Style,
    all: Cow<'static, [Draped]>,
}

impl<'a> Cloths<'a> {
    fn new(style: &'a Style) -> Self {
        let all = ribbons();
        let plain = style.plain(Dial::Softness) && style.plain(Dial::Ruffle);
        Self {
            style,
            all: if plain {
                Cow::Borrowed(all)
            } else {
                all.iter().map(|r| r.styled(style).into_owned()).collect()
            },
        }
    }

    /// A blade that starts `turn` radians from the stream, under water or in the canopy.
    fn pick(&self, turn: f32, afloat: bool, rng: &mut Rng) -> &Draped {
        let way = (turn / TAU * WAYS as f32).round().rem_euclid(WAYS as f32) as usize % WAYS;
        &self.all
            [(usize::from(afloat) * WAYS + way) * EACH + (rng.next_u64() % EACH as u64) as usize]
    }
}

const WAYS: usize = 8;
const EACH: usize = 3;

/// The blades of giant kelp: long limp ribbons, settled for every way they can start against the
/// stream, under water and then hanging from the canopy.
fn ribbons() -> &'static [Draped] {
    static RIBBONS: OnceLock<Vec<Draped>> = OnceLock::new();
    RIBBONS.get_or_init(|| {
        let mut rng = Rng::new(31);
        let shapes = (0..2 * WAYS * EACH).map(|k| {
            let a = (k / EACH % WAYS) as f32 / WAYS as f32 * TAU;
            let canopy = k >= WAYS * EACH;
            Drape {
                length: rng.range(0.58, 0.80),
                half_width: rng.range(0.040, 0.054),
                outline: |t| {
                    (0.10 + t * 5.0).min(1.0).powf(0.7)
                        * (1.0 - ((t - 0.35) / 0.65).max(0.0).powf(2.6) * 0.70)
                },
                straps: 1,
                excess: rng.range(0.16, 0.34),
                stiff: rng.range(0.15, 0.4),
                base: Vec3::new(a.cos(), if canopy { -0.25 } else { 0.8 }, a.sin()),
                curl: 0.0,
                weight: if canopy {
                    rng.range(0.10, 0.25)
                } else {
                    rng.range(0.02, 0.24)
                },
                stream: Vec3::new(rng.range(0.05, 0.11), 0.0, 0.0),
                eddies: 1.6,
                floor: -9.0,
                grid: [7, 37],
            }
        });
        settle_all(shapes.collect(), 300)
    })
}

/// The rim of a kelp blade carries a row of soft spines that point to its tip.
fn teeth(mesh: &mut SeaMesh, first: usize, [cols, rows]: [usize; 2], wide: f32) {
    let w = cols + 1;
    for r in 1..rows - 1 {
        for (edge, inner) in [(0, 1), (cols, cols - 1)] {
            let at = |r: usize, c: usize| mesh.vertices[first + r * w + c];
            let (a, b, mid) = (at(r, edge), at(r + 1, edge), at(r, inner));
            let (pa, pb) = (Vec3::from(a.position), Vec3::from(b.position));
            let out = (pa - Vec3::from(mid.position)).normalize_or(Vec3::Y);
            for k in 0..2 {
                let from = pa.lerp(pb, k as f32 * 0.5);
                let root = pa.lerp(pb, k as f32 * 0.5 + 0.11);
                let point = root
                    + (out * 0.75 + (pb - pa).normalize_or(out))
                        * (0.0065 * (wide / 0.085).min(1.3));
                let [x, y, z] = [from, root, point].map(|p| {
                    mesh.put(SeaVertex {
                        position: p.to_array(),
                        ..a
                    })
                });
                mesh.tri(x, y, z);
            }
        }
    }
}

/// Which way a blade grows out of the rope: to the side, and never down through the canopy's roof.
fn out_of(at: &Place, turn: f32, afloat: f32) -> Vec3 {
    let out = at.side * turn.cos() + at.face * turn.sin();
    let mut flat = Vec3::new(out.x, 0.0, out.z);
    if flat.length_squared() < 0.04 {
        flat = Vec3::Y.cross(at.along);
    }
    (flat.normalize_or(Vec3::X) - Vec3::Y * (0.35 * afloat * turn.sin().abs())).normalize()
}

/// The pear-shaped float between the rope and the blade, on a short stalk.
#[allow(clippy::too_many_arguments)]
fn float_(
    mesh: &mut SeaMesh,
    from: Vec3,
    along: Vec3,
    long: f32,
    color: Vec3,
    afloat: f32,
    hang: &impl Fn(Vec3, f32) -> ([f32; 4], [f32; 4]),
    lod: SeaLod,
) {
    let path = Path::through(&[
        from,
        from + along * (long * 0.5 + 0.006),
        from + along * (long + 0.012),
    ]);
    let shape = |t: f32| {
        // stalk, belly, neck
        let belly = ((t - 0.16) / 0.84).clamp(0.0, 1.0);
        0.0022 + long * 0.27 * (PI * belly.powf(0.80)).sin().max(0.0).powf(0.7)
    };
    let (sides, rings) = if lod == SeaLod::Hero {
        (10, 11)
    } else {
        (3, 3)
    };
    let part = Part {
        skin: Skin::Float,
        age: 0.0,
        color,
        thin: 0.5,
        phase: 0.0,
        afloat,
    };
    let first = mesh.vertices.len();
    mesh.tube(&path, sides, rings, &part, shape, |_, p| hang(p, 0.0));
    // a tube's normals look straight out: lean them with the pear
    for (k, v) in mesh.vertices[first..].iter_mut().enumerate() {
        let t = (k / sides as usize) as f32 / (rings - 1) as f32;
        let slope = (shape(t + 0.02) - shape(t - 0.02)) / (0.04 * path.length());
        v.normal = (Vec3::from(v.normal) - along * slope)
            .normalize()
            .to_array();
    }
}

/// The growing end: a curved blade from whose inner side young blades split, smaller and smaller.
#[allow(clippy::too_many_arguments)]
fn tip(
    mesh: &mut SeaMesh,
    cloths: &Cloths,
    rope: &Rope,
    rng: &mut Rng,
    making: f32,
    turn: f32,
    depth: f32,
    lod: SeaLod,
) {
    let long = rope.path.length();
    let count = lod.pick([13, 9, 3, 1]);
    for k in 0..count {
        let f = k as f32 / count as f32;
        // each step is shorter than the last
        let t = 1.0 - making / long * (1.0 - f).powi(2);
        let size = (1.0 - f) * 0.62 + 0.10;
        let mut own = rng.fork(3000 + k);
        // all on one side, like the teeth of a comb
        let side = turn + own.range(-0.18, 0.18);
        blade(
            mesh,
            cloths,
            rope,
            &mut own,
            t,
            side,
            size,
            0.0,
            lod.pick([1.0, 1.0, 1.5, 3.0]),
            depth,
            lod,
        );
    }
    if lod >= SeaLod::Middle {
        return;
    }
    let at = rope.path.at(1.0);
    let afloat = rope.afloat(1.0);
    let out = out_of(&at, turn, afloat);
    let (sway, hold) = rope.sway(1.0, at.point, depth);
    let path = Path::walk(at.point, at.along, out, 0.24, 14, |t| {
        Vec3::new(1.2, -7.5 * (1.0 - 0.5 * t), 1.5)
    });
    let part = Part {
        skin: Skin::Wrinkled,
        age: 0.0,
        color: GOLD,
        thin: 0.8,
        phase: rope.phase,
        afloat,
    };
    mesh.blade(
        &path,
        &blades()[0],
        [0.62; 2],
        lod.pick([[6, 16], [2, 6], [2, 2], [1, 2]]),
        &part,
        |u, _| (GOLD * (0.9 + 0.2 * u.abs()), 0.8, 0.0),
        |t, p| {
            (
                [sway[0], sway[1], rope.phase, 0.012 * t],
                [hold[0], hold[1], hold[2], p.distance(at.point)],
            )
        },
    );
}

/// Narrow blades without floats, close to the rock.
#[allow(clippy::too_many_arguments)]
fn skirt(
    mesh: &mut SeaMesh,
    cloths: &Cloths,
    rng: &mut Rng,
    fronds: u32,
    heading: f32,
    lod: SeaLod,
) {
    let count = (fronds.min(16) * 2 + 8) as usize;
    let keep = lod.pick([1.0, 0.8, 0.35, 0.10]);
    for k in 0..count {
        let mut own = rng.fork(k as u64);
        if own.f() > keep {
            continue;
        }
        let a = k as f32 * 2.4 + own.range(-0.5, 0.5);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let root = out * own.range(0.04, 0.14) + Vec3::Y * own.range(0.20, 0.50);
        let color = Vec3::new(0.110, 0.080, 0.011).lerp(OLIVE, own.f()) * own.range(0.85, 1.2);
        let hung = Hung {
            at: root,
            yaw: -heading,
            scale: own.range(0.50, 0.95) * cloths.style.times(Dial::Length),
            wider: own.range(0.55, 0.85)
                * lod.pick([1.0, 1.0, 1.5, 2.8])
                * cloths.style.times(Dial::Width),
            skip: lod.pick([[1, 2, 1], [3, 6, 1], [6, 9, 1], [6, 18, 1]]),
        };
        let cloth = cloths.pick(a - heading, false, &mut own);
        mesh.drape(
            cloth,
            &hung,
            Skin::Leather,
            0.0,
            |u, _, t| (color * (0.75 + 0.4 * t + 0.2 * u.abs()), 0.7, 0.1 + 0.4 * t),
            |t, p| {
                (
                    [0.3, 0.02, heading, 0.03 * t * t],
                    [root.x, root.y, root.z, p.distance(root)],
                )
            },
        );
    }
}

/// A mound of forked roots. It reaches a little below zero, so it can stand on uneven rock.
fn holdfast(mesh: &mut SeaMesh, rng: &mut Rng, lod: SeaLod) {
    let rust = Vec3::new(0.125, 0.066, 0.024);
    let still = |p: Vec3| ([0.0; 4], p.extend(0.0).to_array());
    if lod >= SeaLod::Middle {
        let path = Path::through(&[Vec3::Y * -0.06, Vec3::Y * 0.12, Vec3::Y * 0.42]);
        let part = Part {
            skin: Skin::Stem,
            age: 0.6,
            color: rust * 1.5,
            thin: 0.0,
            phase: 0.0,
            afloat: 0.0,
        };
        let first = mesh.vertices.len();
        mesh.tube(
            &path,
            lod.pick([0, 0, 9, 5]),
            lod.pick([0, 0, 5, 3]),
            &part,
            |t| 0.21 * (1.0 - t).powf(0.8) + 0.03,
            |_, p| still(p),
        );
        // a mound of roots has no smooth outline: dents with light and dark in them
        for v in &mut mesh.vertices[first..] {
            let bump = rng.range(-1.0, 1.0);
            v.position[0] *= 1.0 + 0.22 * bump;
            v.position[2] *= 1.0 + 0.22 * bump;
            v.hold[..3].copy_from_slice(&v.position);
            for c in &mut v.color[..3] {
                *c *= 1.15 + 0.45 * bump;
            }
        }
        // and roots that stick out of it
        for k in 0..lod.pick([0, 0, 26, 0]) {
            let a = k as f32 * 2.4 + rng.range(-0.4, 0.4);
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            let y = 0.05 + 0.30 * k as f32 / 26.0;
            let from = out * (0.17 - 0.30 * y) + Vec3::Y * y;
            let reach = rng.range(0.10, 0.19);
            let path = Path::through(&[
                from,
                from + out * (reach * 0.65) + Vec3::Y * 0.01,
                from + out * reach - Vec3::Y * rng.range(0.04, 0.11),
            ]);
            let part = Part {
                color: rust * rng.range(0.9, 1.9),
                ..part
            };
            mesh.tube(
                &path,
                2,
                3,
                &part,
                |t| 0.013 * (1.0 - 0.6 * t),
                |_, p| still(p),
            );
        }
        return;
    }
    // roots start round the stem at every height; the old low ones are thick and dark, new high ones pale
    let core = Path::through(&[Vec3::Y * -0.05, Vec3::Y * 0.10, Vec3::Y * 0.36]);
    let part = Part {
        skin: Skin::Stem,
        age: 0.6,
        color: rust * 0.75,
        thin: 0.0,
        phase: 0.0,
        afloat: 0.0,
    };
    mesh.tube(
        &core,
        lod.pick([14, 7, 0, 0]),
        lod.pick([9, 4, 0, 0]),
        &part,
        |t| 0.115 * (1.0 - t).powf(0.8) + 0.02,
        |_, p| still(p),
    );
    let count = lod.pick([190, 52, 0, 0]);
    for k in 0..count {
        let f = k as f32 / count as f32;
        let mut own = rng.fork(k);
        let a = k as f32 * 2.4 + own.range(-0.4, 0.4);
        let height = 0.03 + 0.34 * f;
        let color = (rust * 0.45).lerp(Vec3::new(0.235, 0.145, 0.055), f * f) * own.range(0.8, 1.2);
        let start = Vec3::new(a.cos(), 0.0, a.sin()) * (0.112 - 0.075 * f) + Vec3::Y * height;
        let thick = 0.0062 * own.range(0.8, 1.25) * lod.pick([1.0, 1.35, 1.0, 1.0]);
        root(mesh, &mut own, start, a, thick, color, 0, lod);
    }
}

#[allow(clippy::too_many_arguments)]
fn root(
    mesh: &mut SeaMesh,
    rng: &mut Rng,
    from: Vec3,
    heading: f32,
    thick: f32,
    color: Vec3,
    order: u32,
    lod: SeaLod,
) {
    let out = Vec3::new(heading.cos(), 0.0, heading.sin());
    let along = if order == 0 {
        out * 0.75 - Vec3::Y * rng.range(0.1, 0.7)
    } else {
        out - Vec3::Y * rng.range(0.5, 1.1)
    };
    // the first piece arches out over the ones below, the last ones run into the rock
    let long = if order == 0 {
        0.05 + from.y * 0.30
    } else {
        rng.range(0.04, 0.08) + from.y * 0.30
    };
    let sag = if order == 0 {
        rng.range(-0.9, -0.2)
    } else {
        rng.range(-0.8, 0.5)
    };
    let veer = rng.gauss() * 1.1;
    let path = Path::walk(from, along, Vec3::Y.cross(out), long, 6, |_| {
        Vec3::new(sag, veer, 0.0) / long * -1.0
    });
    let part = Part {
        skin: Skin::Stem,
        age: 0.3,
        color,
        thin: 0.05,
        phase: 0.0,
        afloat: 0.0,
    };
    let last = order == 2 || from.y < 0.0;
    mesh.tube(
        &path,
        lod.pick([6, 3, 0, 0]),
        lod.pick([6, 3, 0, 0]),
        &part,
        |t| thick * (1.0 - 0.25 * t) * if last { 1.0 - 0.8 * t * t } else { 1.0 },
        |_, p| ([0.0; 4], p.extend(0.0).to_array()),
    );
    if !last {
        let end = path.at(0.97).point;
        for s in [-1.0, 1.0] {
            let turn = heading + s * rng.range(0.25, 0.75);
            if end.y > -0.03 {
                root(
                    mesh,
                    &mut rng.fork((s + 2.0) as u64),
                    end,
                    turn,
                    thick * 0.78,
                    color,
                    order + 1,
                    lod,
                );
            }
        }
    }
}

/// Six grown blades, 0.40 by 0.10 m.
fn blades() -> &'static [Sheet; 6] {
    static SHEETS: OnceLock<[Sheet; 6]> = OnceLock::new();
    SHEETS.get_or_init(|| {
        [0, 1, 2, 3, 4, 5].map(|k| {
            Frill {
                length: 0.40,
                half_width: 0.05,
                outline: |t| {
                    (0.10 + t * 5.5).min(1.0).powf(0.7)
                        * (1.0 - ((t - 0.25) / 0.75).max(0.0).powf(2.4))
                            .max(0.0)
                            .powf(0.62)
                },
                excess: 0.30,
                edge: 2.4,
                crown: 0.0,
                stiff: 0.55,
                grid: [13, 49],
            }
            .grow(k * 7 + 3)
        })
    })
}

/// For hands that grab it and fish that hide in it: where rope `frond` of this plant runs, foot first.
#[must_use]
pub fn rope_points(spec: &KelpSpec, seed: u64, frond: u32) -> Vec<Vec3> {
    let (rope, _) = rope(spec, seed, frond);
    let n = (rope.path.length() / 0.25).ceil() as usize;
    (0..=n)
        .map(|i| rope.path.at(i as f32 / n as f32).point)
        .collect()
}
