//! A young California sea lion just out of the water, on a barnacled rock.
//! Its stance and outline are measured on a photograph (iNaturalist, CC0),
//! its face on a second one. It looks along +x, its left is -z.

use crate::otter::{WHISKER, bristle};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::shape::{both, cut, egg, flow, join, limb, nets, noise, slope};
use std::f32::consts::{PI, TAU};

const HAIR: u16 = 1;
const HIDE: u16 = 2;
const ROCK: u16 = 3;
const SEA: u16 = 4;
const EYE: u16 = 5;
const SHELL: u16 = 8;

/// The photograph's dots, and the ground it stands on.
fn dot(x: f32, y: f32) -> Vec3 {
    vec3((x - 400.0) / 364.0, (440.0 - y) / 364.0, 0.0)
}

/// Spine: dots across and down, half height, half width.
const SPINE: [[f32; 4]; 9] = [
    [205.0, 340.0, 50.0, 46.0],
    [232.0, 333.0, 76.0, 78.0],
    [268.0, 333.0, 82.0, 88.0],
    [325.0, 338.0, 79.0, 88.0],
    [390.0, 322.0, 88.0, 94.0],
    [440.0, 288.0, 92.0, 92.0],
    [482.0, 236.0, 75.0, 74.0],
    [512.0, 190.0, 57.0, 56.0],
    [532.0, 166.0, 45.0, 43.0],
];

/// The middle of the head, a little behind the eyes.
fn skull() -> Vec3 {
    dot(555.0, 162.0)
}

const EYE_AT: Vec3 = vec3(0.0600, 0.0060, 0.0620);
const BALL: f32 = 0.0250;
const EAR: [Vec3; 2] = [vec3(-0.070, -0.004, 0.0880), vec3(-0.118, -0.022, 0.1020)];

fn look() -> Vec3 {
    vec3(0.56, 0.12, 0.82).normalize()
}

/// Height of the line of the mouth.
fn lips(x: f32) -> f32 {
    -0.0700 - 0.0130 * smooth(0.18, 0.10, x) + 0.0060 * smooth(0.10, 0.065, x)
}

fn head(q: Vec3) -> f32 {
    let m = both(q);
    let mut d = egg(q - vec3(-0.028, -0.006, 0.0), vec3(0.122, 0.098, 0.094));
    d = join(
        d,
        egg(m - vec3(0.030, -0.052, 0.034), vec3(0.092, 0.060, 0.056)),
        0.045,
    );
    d = join(
        d,
        limb(
            q,
            vec3(0.050, -0.020, 0.0),
            vec3(0.150, -0.0440, 0.0),
            0.056,
            0.0335,
        ),
        0.040,
    );
    // The pads that carry the whiskers, and the narrow chin.
    d = join(
        d,
        egg(
            m - vec3(0.1440, -0.0540, 0.0200),
            vec3(0.0400, 0.0250, 0.0265),
        ),
        0.016,
    );
    d = join(
        d,
        egg(q - vec3(0.1150, -0.0870, 0.0), vec3(0.0560, 0.0170, 0.0270)),
        0.014,
    );
    // Brow over the eye.
    d = join(
        d,
        egg(m - vec3(0.046, 0.034, 0.054), vec3(0.036, 0.016, 0.022)),
        0.020,
    );
    // The mouth is cut, never drawn.
    let gap = ((q.y - lips(q.x)).abs() - 0.0009).max(0.066 - q.x);
    d = cut(d, gap.max(-d - 0.0100), 0.0040);
    let groove = (m.z - 0.0008).max(0.176 - q.x).max(q.y + 0.052);
    d = cut(d, groove.max(-d - 0.0040), 0.0030);
    // Lids round the ball, open in an almond.
    let e = m - EYE_AT;
    let look = look();
    d = join(d, e.length() - (BALL + 0.0045), 0.022);
    let side = look.cross(Vec3::Y).normalize();
    let up = side.cross(look);
    let s = e.dot(side) / 0.0220;
    let slit = vec2(s, (e.dot(up) + 0.0010 + 0.0030 * s * s) / 0.0138);
    let hole = ((slit.length() - 1.0) * 0.0135).max(-e.dot(look));
    d = cut(d, hole, 0.0040);
    d = d.max(BALL + 0.0003 - e.length());
    // Nose and its two slanted slits.
    let n = m - vec3(0.1800, -0.0400, 0.0);
    d = join(d, egg(n, vec3(0.0155, 0.0165, 0.0200)), 0.008);
    let hole = limb(
        n,
        vec3(0.0150, -0.0050, 0.0050),
        vec3(0.0075, 0.0080, 0.0150),
        0.0036,
        0.0022,
    );
    d = cut(d, hole, 0.0024);
    // The small rolled ear.
    let ear = limb(m, EAR[0], EAR[1], 0.0098, 0.0036);
    let slot = limb(
        m,
        EAR[0].lerp(EAR[1], 0.42) + vec3(0.0, -0.0058, 0.0045),
        EAR[1] + vec3(0.0, -0.0030, 0.0020),
        0.0030,
        0.0016,
    );
    join(d, cut(ear, slot, 0.0018), 0.011)
}

/// The rock, without its grain.
fn bed(p: Vec2) -> f32 {
    0.072 * smooth(0.10, -0.24, p.x) + 0.30 * smooth(-0.80, -1.7, p.x)
        - 0.10 * smooth(0.45, 1.05, p.x)
        - 1.7
            * smooth(
                0.85,
                1.75,
                p.x + 0.25 * noise(vec3(p.x * 1.6, 3.0, p.y * 1.6)),
            )
        - 1.9
            * smooth(
                0.55,
                1.55,
                -p.y + 0.30 * noise(vec3(p.x * 1.5, 8.0, p.y * 1.5)),
            )
        - 0.10 * smooth(0.40, 1.1, p.y)
        + 0.020 * noise(vec3(p.x * 3.4, 1.0, p.y * 3.4))
}

fn stone(p: Vec2) -> f32 {
    let v = |k: f32, o: f32| noise(vec3(p.x * k, o, p.y * k));
    let pits = v(26.0, 4.0).max(-0.2) + 0.55 * v(57.0, 6.0);
    let crack = smooth(
        0.07,
        0.0,
        (v(4.6, 11.0) + 0.35 * v(11.0, 12.0)).abs() * (1.0 + 0.3 * v(30.0, 13.0)),
    );
    bed(p) + 0.018 * v(9.0, 2.0) + 0.0095 * pits + 0.0034 * v(130.0, 7.0) + 0.0014 * v(310.0, 9.0)
        - 0.030 * crack
}

/// A flipper laid on the rock: where it starts, the way it points, its length.
struct Blade {
    root: Vec2,
    way: f32,
    long: f32,
    hind: bool,
    /// Which side its leading edge is on.
    lead: f32,
}

const BLADES: [Blade; 4] = [
    Blade {
        root: vec2(0.165, 0.215),
        way: 0.62,
        long: 0.375,
        hind: false,
        lead: -1.0,
    },
    Blade {
        root: vec2(0.205, -0.200),
        way: -0.42,
        long: 0.375,
        hind: false,
        lead: 1.0,
    },
    Blade {
        root: vec2(-0.455, 0.165),
        way: 0.50,
        long: 0.370,
        hind: true,
        lead: -1.0,
    },
    Blade {
        root: vec2(-0.555, -0.110),
        way: 3.45,
        long: 0.340,
        hind: true,
        lead: 1.0,
    },
];

impl Blade {
    /// Along it, across it (towards the leading edge), and above the rock.
    fn local(&self, p: Vec3) -> Vec3 {
        let d = vec2(p.x, p.z) - self.root;
        let way = Vec2::from_angle(self.way);
        vec3(d.dot(way), way.perp_dot(d) * self.lead, p.y)
    }
    fn far(&self, p: Vec3) -> f32 {
        let q = self.local(p);
        let t = q.x / self.long;
        let rough = vec3(
            (q.x - self.long * 0.5).abs() - self.long * 0.6,
            q.y.abs() - 0.12,
            q.z.abs() - 0.25,
        )
        .max_element();
        if rough > 0.06 {
            return rough;
        }
        let u = t.clamp(0.0, 1.0);
        let (mid, half, end, thick) = if self.hind {
            let half = 0.040 + 0.040 * smooth(0.0, 0.85, u);
            let toe = (q.y / half * 2.4).clamp(-2.4, 2.4);
            // Long flaps of skin past five toes, the outer ones longest.
            let lobe = 0.055 * (toe * PI).cos().abs().powf(0.6) + 0.012 * toe * toe;
            (0.0, half, 0.90 + lobe, 0.0165 - 0.0115 * u.powf(0.7))
        } else {
            let half = 0.060 + 0.022 * smooth(0.0, 0.35, u) - 0.058 * smooth(0.35, 1.02, u);
            let edge = 0.010 * (u * 21.0).sin() * smooth(0.45, 0.8, u);
            (
                -0.055 * u * u + edge * 0.3,
                half,
                1.0,
                0.0220 - 0.0165 * u.powf(0.8),
            )
        };
        let v = ((q.y - mid) / half).clamp(-1.0, 1.0);
        // Thick in front, thin behind; bones show through.
        let bones = (v * 2.5 * PI + 0.4).cos().max(0.0) * 0.0030 * smooth(0.02, 0.25, u);
        let foil = if self.hind {
            (1.0 - v * v).max(0.0).sqrt() * thick
        } else {
            thick * (0.42 + 0.58 * smooth(-0.6, 0.75, v)) * (1.0 - v.abs().powi(5)).max(0.0).sqrt()
        };
        let foil = foil + bones * (1.0 - v * v).max(0.0);
        let lift = foil * 0.8 + 0.055 * smooth(0.22, -0.10, t);
        let up = q.z - bed(vec2(p.x, p.z)) - 0.012 - lift;
        let out = vec3(
            ((q.y - mid).abs() - half).max(0.0),
            (q.x - self.long * end).max(-q.x).max(0.0),
            (up.abs() - foil).max(0.0),
        );
        let inside = (up.abs() - foil).max((q.y - mid).abs() - half);
        0.72 * if out.length() > 0.0 {
            out.length()
        } else {
            inside
        }
    }
}

/// Distance to the skin of the whole animal.
fn far(p: Vec3) -> f32 {
    let mut d = f32::MAX;
    let mut along = 0.0;
    for (i, w) in SPINE.windows(2).enumerate() {
        let ([a, b], [ra, rb]) = (
            [dot(w[0][0], w[0][1]), dot(w[1][0], w[1][1])],
            [w[0][2] / 392.0, w[1][2] / 392.0],
        );
        let flat = (w[0][3] + w[1][3]) / (w[0][2] + w[1][2]);
        let q = vec3(p.x, p.y, p.z / flat);
        let way = b - a;
        let t = ((q - a).dot(way) / way.length_squared()).clamp(0.0, 1.0);
        let e = (q - a - way * t).length() - (ra + (rb - ra) * t);
        if e < d {
            along = i as f32 + t;
        }
        d = join(d, e, 0.045);
    }
    let q = p - skull();
    if q.length() < 0.36 {
        d = join(d, head(q), 0.060);
    }
    if d > 0.35 {
        return d - 0.15;
    }
    let m = both(p);
    // Shoulder blade, upper arm and forearm in their sleeve of skin.
    d = join(
        d,
        egg(m - dot(448.0, 282.0) - vec3(0.0, 0.0, 0.185), {
            vec3(0.085, 0.135, 0.075)
        }),
        0.060,
    );
    for (i, blade) in BLADES.iter().enumerate() {
        let side = if blade.root.y > 0.0 { 1.0 } else { -1.0 };
        let root = vec3(blade.root.x, 0.0, blade.root.y);
        let (top, knee, r) = if blade.hind {
            (
                dot(252.0, 345.0) + Vec3::Z * 0.105 * side,
                root + vec3(-0.005, bed(blade.root) + 0.040, 0.0),
                [0.135, 0.038],
            )
        } else {
            (
                dot(440.0, 330.0) + Vec3::Z * 0.150 * side,
                root + vec3(0.0, bed(blade.root) + 0.050, 0.0),
                [0.092, 0.043],
            )
        };
        let mut arm = limb(p, top, knee, r[0], r[1]);
        arm = join(arm, blade.far(p), 0.040);
        d = join(d, arm, if i < 2 { 0.050 } else { 0.035 });
    }
    d = join(
        d,
        limb(p, dot(186.0, 352.0), dot(160.0, 366.0), 0.034, 0.012),
        0.030,
    );
    if d.abs() < 0.03 {
        // Folds: rings where the neck bends back, creases behind the arm.
        let n = noise(p * 7.0);
        let nape = smooth(5.6, 6.2, along)
            * smooth(7.9, 7.2, along)
            * smooth(0.02, 0.12, p.y - 0.66 + 0.9 * (0.27 - p.x));
        d += 0.0019 * nape * (along * 21.0 + 2.6 * n).sin();
        let pit = (m - dot(405.0, 372.0) - vec3(0.0, 0.0, 0.215)) * vec3(1.0, 0.75, 1.0);
        d += 0.0034
            * smooth(0.13, 0.02, pit.length())
            * ((p.x * 0.9 - p.y * 0.45) * 210.0 + 3.0 * n).sin();
        d += 0.0016 * noise(p * vec3(16.0, 16.0, 16.0));
    }
    d
}

/// The way the hair lies.
fn lie(p: Vec3) -> Vec3 {
    let mut best = (f32::MAX, Vec3::NEG_X);
    for w in SPINE.windows(2) {
        let (a, b) = (dot(w[0][0], w[0][1]), dot(w[1][0], w[1][1]));
        let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
        let e = (p - a).distance(b - a) * 0.0 + p.distance(a + (b - a) * t);
        if e < best.0 {
            best = (e, a - b);
        }
    }
    let mut way = best.1.normalize();
    let q = p - skull();
    let face = smooth(-0.10, 0.05, q.x) * smooth(0.30, 0.20, q.length());
    way = way.lerp((q - vec3(0.21, -0.03, 0.0)).normalize(), face);
    way + vec3(0.0, -0.40, 0.0) * smooth(0.05, 0.20, p.z.abs())
}

/// Colour, and how much hair there is.
fn coat(p: Vec3) -> (Vec3, f32) {
    let q = p - skull();
    let m = both(q);
    let blot = noise(p * 6.0) + 0.5 * noise(p * 15.0);
    let mut c = vec3(0.030, 0.0215, 0.0155) * (1.0 + 0.22 * blot);
    // Throat, chest and belly keep a warm brown even when wet.
    let front = smooth(
        -0.02,
        0.10,
        (p.x - 0.20) * 0.86 - (p.y - 0.50) * 0.50 + 0.05 * blot,
    ) * smooth(0.82, 0.64, p.y);
    c = c.lerp(vec3(0.120, 0.062, 0.027), 0.85 * front);
    let low = smooth(0.18, 0.09, p.y) * smooth(-0.40, -0.25, p.x) * smooth(0.10, 0.0, p.x);
    c = c.lerp(vec3(0.068, 0.038, 0.020), 0.7 * low);
    if q.length() < 0.30 {
        let muzzle = smooth(0.075, 0.15, q.x);
        c = c.lerp(vec3(0.060, 0.041, 0.027), 0.6 * muzzle);
        let ring = smooth(0.048, 0.030, (m - EYE_AT).length());
        c = c.lerp(vec3(0.013, 0.010, 0.009), ring);
    }
    let mut hair = 1.0f32;
    for b in &BLADES {
        let q = b.local(p);
        let t = q.x / b.long;
        let on = smooth(-0.30, 0.10, t) * smooth(0.19, 0.05, p.y - bed(vec2(p.x, p.z)));
        let on = on * smooth(0.14, 0.11, q.y.abs());
        c = c.lerp(vec3(0.0150, 0.0135, 0.0130), on);
        hair *= 1.0 - on;
    }
    if q.length() < 0.30 {
        let e = (m - EYE_AT).length() - BALL;
        let nose = (m - vec3(0.186, -0.040, 0.0)).length();
        let mouth = (q.y - lips(q.x)).abs();
        let bare = smooth(0.0085, 0.0050, e)
            .max(smooth(0.0240, 0.0200, nose))
            .max(smooth(0.0050, 0.0025, mouth) * smooth(0.055, 0.065, q.x));
        c = c.lerp(vec3(0.0105, 0.0095, 0.0095), bare);
        hair *= 1.0 - bare;
    }
    (c, hair)
}

pub struct SeaLion {
    pub tris: Vec<Tri>,
}

impl SeaLion {
    pub fn new(cells: [f32; 2], hairs: usize, eye: Vec3, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        // Head and neck fine, the rest coarser; both are the same skin.
        let cut = vec3(0.33, 0.55, -0.24);
        let fine = nets(cut, vec3(0.66, 0.90, 0.24), cells[0], &far);
        let rest = nets(
            vec3(-0.98, -0.12, -0.56),
            vec3(0.62, 0.92, 0.62),
            cells[1],
            &far,
        );
        let within = |p: Vec3| p.x > cut.x + 0.006 && p.y > cut.y + 0.006;
        let mut share = Vec::new();
        let mut all = 0.0;
        for (skin, small) in [(&fine, true), (&rest, false)] {
            let own: Vec<(Vec3, f32)> = skin.p.iter().map(|&p| coat(p)).collect();
            for t in &skin.tris {
                if !small && t.iter().all(|&i| within(skin.p[i])) {
                    continue;
                }
                let c = t.map(|i| Corner {
                    p: skin.p[i],
                    n: skin.n[i],
                    colour: own[i].0,
                    uv: vec2(own[i].1, 0.0),
                });
                let area = (c[1].p - c[0].p).cross(c[2].p - c[0].p).length();
                let dense = area * c[0].uv.x * if small { 2.2 } else { 1.0 };
                if dense > 0.0 {
                    all += dense;
                    share.push((c, dense));
                }
                tris.push(Tri { c, kind: HIDE });
            }
        }
        let mut due = 0.0;
        for (c, dense) in share {
            due += dense / all * hairs as f32;
            while due >= 1.0 {
                due -= 1.0;
                hair(&mut tris, &c, rng);
            }
        }
        for s in [1.0f32, -1.0] {
            sheet(&mut tris, EYE + u16::from(s < 0.0), 60, 40, |u, v| {
                let (a, b) = (u * TAU, v * PI);
                let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                corner(
                    skull() + EYE_AT * vec3(1.0, 1.0, s) + n * BALL,
                    n,
                    Vec3::ZERO,
                )
            });
        }
        whiskers(&mut tris, rng);
        coast(&mut tris, eye, rng);
        Self { tris }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        };
        Some(match kind {
            HAIR => Matter {
                through: c.colour * 0.12,
                ..plain(c.colour, 0.23, 0.052, c.n)
            },
            WHISKER => Matter {
                through: c.colour * 0.25,
                ..plain(c.colour, 0.25, 0.045, c.n)
            },
            HIDE => {
                // Wet hair pressed flat: fine streaks along the way it lies.
                let way = lie(c.p);
                let way = (way - c.n * way.dot(c.n)).normalize_or(Vec3::X);
                let across = c.n.cross(way);
                let near = smooth(0.0030, 0.0006, fine);
                let bend = 0.010 * noise(c.p * 30.0);
                let (a, b) = (c.p.dot(way), c.p.dot(across) + bend);
                let streak = noise(vec3(a * 90.0, b * 850.0, 0.0))
                    + 0.7 * noise(vec3(a * 45.0, b * 330.0, 5.0));
                let tilt = across * streak * 0.20 * near * c.uv.x
                    + flow(c.p * 420.0) * 0.16 * near * (1.0 - c.uv.x)
                    + flow(c.p * 45.0) * 0.045;
                plain(
                    c.colour * (1.0 + 0.30 * streak * near * c.uv.x),
                    0.21,
                    0.050,
                    (c.n + tilt).normalize(),
                )
            }
            ROCK => {
                let near = smooth(0.006, 0.001, fine);
                let k = noise(c.p * 700.0);
                let speck = 1.0 + near * 0.40 * k + 0.22 * noise(c.p * 90.0);
                plain(
                    c.colour * speck,
                    0.55 - 0.25 * c.uv.x,
                    0.030,
                    (c.n + flow(c.p * 480.0) * 0.22 * near).normalize(),
                )
            }
            SHELL => plain(c.colour, 0.6, 0.030, c.n),
            SEA => {
                let foam = c.uv.x;
                plain(
                    c.colour.lerp(vec3(0.80, 0.84, 0.84), foam),
                    0.05 + 0.6 * foam,
                    0.020,
                    c.n,
                )
            }
            _ => {
                let s = if kind == EYE { 1.0 } else { -1.0 };
                let q = (c.p - skull()) * vec3(1.0, 1.0, s) - EYE_AT;
                let look = look();
                let side = look.cross(Vec3::Y).normalize();
                let flat = vec2(q.dot(side), q.dot(side.cross(look))) / BALL;
                let rho = flat.length() / 0.74;
                let lines = 0.8 + 0.4 * noise(vec3(flat.y.atan2(flat.x) * 14.0, rho * 6.0, 1.0));
                let brown = vec3(0.030, 0.0125, 0.0055) * lines;
                let colour = brown
                    .lerp(Vec3::splat(0.002), smooth(0.60, 0.50, rho))
                    .lerp(vec3(0.030, 0.018, 0.014), smooth(0.95, 1.05, rho));
                plain(colour, 0.03, 0.045, c.n)
            }
        })
    }
}

/// One short hair, flat on the skin.
fn hair(tris: &mut Vec<Tri>, c: &[Corner; 3], rng: &mut Rng) {
    let (mut u, mut v) = (rng.next(), rng.next());
    if u + v > 1.0 {
        (u, v) = (1.0 - u, 1.0 - v);
    }
    let w = 1.0 - u - v;
    let root = c[0].p * w + c[1].p * u + c[2].p * v;
    let n = (c[0].n * w + c[1].n * u + c[2].n * v).normalize();
    let way = lie(root) + flow(root * 60.0) * 0.16 + flow(root * 260.0) * 0.12;
    let way = (way - n * way.dot(n)).normalize_or(Vec3::X);
    let long = (0.0058 + 0.0045 * rng.next()) * (0.4 + 0.6 * c[0].uv.x);
    let start = (way + n * (0.12 + 0.20 * rng.next())).normalize();
    let at = |t: f32| root + (start * t - n * 0.16 * t * t) * long;
    let across = way.cross(n) * (0.000_16 + 0.000_10 * rng.next());
    let face = (n + across.normalize() * (rng.next() - 0.5) * 0.45).normalize();
    let shade = 0.75 + 0.75 * rng.next();
    let k = |t: f32, x: f32| Corner {
        p: at(t) + across * (1.0 - 0.8 * t) * x,
        n: face,
        colour: c[0].colour * shade * (0.7 + 0.5 * t),
        uv: Vec2::ZERO,
    };
    tris.push(Tri {
        c: [k(0.0, -1.0), k(0.0, 1.0), k(0.55, -1.0)],
        kind: HAIR,
    });
    tris.push(Tri {
        c: [k(0.0, 1.0), k(0.55, 1.0), k(0.55, -1.0)],
        kind: HAIR,
    });
    tris.push(Tri {
        c: [k(0.55, -1.0), k(0.55, 1.0), k(1.0, 0.0)],
        kind: HAIR,
    });
}

/// Long pale bristles in rows on each pad, and two over each eye.
fn whiskers(tris: &mut Vec<Tri>, rng: &mut Rng) {
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        for row in 0..5 {
            for k in 0..7 {
                let (r, t) = (row as f32 / 4.0, k as f32 / 6.0);
                let mut q = vec3(
                    0.174 - 0.050 * t + 0.002 * (row % 2) as f32,
                    -0.046 - 0.020 * r - 0.004 * t,
                    0.024 + 0.022 * t,
                );
                for _ in 0..12 {
                    q -= slope(&head, q, 0.0006) * head(q);
                }
                let n = slope(&head, q, 0.0010);
                let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
                let way = vec3(0.15 - 0.85 * t, -0.05 - 0.75 * r, 0.6) + n * 0.5 + own * 0.25;
                let way = way.normalize();
                let long =
                    (0.030 + 0.105 * t.powf(0.8) * (1.0 - 0.35 * r)) * (0.8 + 0.4 * rng.next());
                let end = q + way * long * 0.92 + Vec3::NEG_Y * long * 0.32;
                let pts = [q - n * 0.001, q + way * long * 0.55, end];
                bristle(
                    tris,
                    pts.map(|p| skull() + p * side),
                    0.000_40 + 0.000_30 * t,
                    vec3(0.62, 0.53, 0.40),
                );
            }
        }
    }
}

/// Swell and chop.
fn wave(p: Vec2) -> f32 {
    let mut y = 0.0;
    for (i, (way, long, high)) in [
        (1.35f32, 5.2f32, 0.120f32),
        (1.80, 2.9, 0.070),
        (0.70, 1.7, 0.040),
        (2.30, 0.93, 0.022),
        (1.10, 0.52, 0.012),
        (2.90, 0.31, 0.007),
        (0.20, 0.19, 0.004),
    ]
    .into_iter()
    .enumerate()
    {
        let d = p.dot(Vec2::from_angle(way));
        let drift = 2.2 * noise(vec3(p.x / long * 0.45, i as f32 * 9.0, p.y / long * 0.45));
        let s = (d * TAU / long + drift).sin();
        y += high * (1.0 - s.abs().powf(0.8)) * 1.2;
    }
    y
}

const TIDE: f32 = -1.15;

/// Rock, barnacles and the sea behind.
fn coast(tris: &mut Vec<Tri>, eye: Vec3, rng: &mut Rng) {
    let normal = |f: &dyn Fn(Vec2) -> f32, p: Vec2, e: f32| {
        vec3(
            f(p - Vec2::X * e) - f(p + Vec2::X * e),
            2.0 * e,
            f(p - Vec2::Y * e) - f(p + Vec2::Y * e),
        )
        .normalize()
    };
    sheet(tris, ROCK, 1700, 1500, |u, v| {
        let p = vec2(-2.3 + 4.6 * u, -1.9 + 3.6 * v);
        let y = stone(p);
        let k = |s: f32, o: f32| noise(vec3(p.x * s, o, p.y * s));
        // Brown stone, olive weed in the hollows, pale crusts on top.
        let mut c = vec3(0.150, 0.118, 0.082) * (1.0 + 0.35 * k(5.0, 1.0));
        let weed = smooth(
            -0.15,
            0.45,
            k(3.1, 21.0) + 0.6 * k(12.0, 22.0) - (y - bed(p)) * 26.0,
        );
        c = c.lerp(vec3(0.050, 0.056, 0.018), 0.85 * weed);
        let crust = smooth(0.30, 0.75, k(17.0, 31.0) + (y - bed(p)) * 20.0);
        c = c.lerp(vec3(0.36, 0.32, 0.25), 0.7 * crust);
        let wet = smooth(-0.2, 0.4, k(2.2, 41.0) + weed * 0.4);
        let mut out = corner(
            vec3(p.x, y, p.y),
            normal(&stone, p, 0.0022),
            c * (1.0 - 0.45 * wet),
        );
        out.uv = vec2(wet, 0.0);
        out
    });
    for _ in 0..9000 {
        let p = vec2(-1.9 + 3.6 * rng.next(), -0.9 + 2.2 * rng.next());
        if noise(vec3(p.x * 2.6, 51.0, p.y * 2.6)) + 0.5 * noise(vec3(p.x * 9.0, 52.0, p.y * 9.0))
            < 0.10
        {
            continue;
        }
        let r = 0.0035 + 0.0085 * rng.next() * rng.next();
        let base = vec3(p.x, stone(p) - 0.0015, p.y);
        let up = normal(&bed, p, 0.02);
        let side = up.cross(Vec3::X).normalize();
        let fore = side.cross(up);
        let (turn, tint) = (rng.next() * TAU, 0.75 + 0.4 * rng.next());
        sheet(tris, SHELL, 18, 5, |u, v| {
            let a = u * TAU;
            let rib = 1.0 + 0.10 * (a * 6.0 + turn).sin();
            // Outside, over the rim, and down into the dark mouth.
            let (wide, high, dark) = [
                (1.0, 0.0, 1.0),
                (0.78, 0.55, 1.0),
                (0.50, 1.0, 1.1),
                (0.38, 0.92, 0.5),
                (0.20, 0.45, 0.08),
                (0.0, 0.40, 0.04),
            ][(v * 5.0).round() as usize];
            let d = fore * a.cos() + side * a.sin();
            corner(
                base + d * r * wide * rib + up * r * 1.05 * high,
                (d + up * 0.6).normalize(),
                vec3(0.50, 0.46, 0.40) * tint * dark,
            )
        });
    }
    // Rings of water widening from under the eye to the horizon.
    sheet(tris, SEA, 1500, 1500, |u, v| {
        let r = 0.8 * (420.0f32 / 0.8).powf(v);
        let a = -PI * (0.02 + 0.96 * u);
        let p = vec2(eye.x + r * a.cos(), eye.z + r * a.sin());
        let calm = smooth(160.0, 25.0, r);
        let e = (r * 0.004).max(0.01);
        let y = wave(p) * (0.25 + 0.75 * calm);
        let mut n = normal(&wave, p, e);
        n = Vec3::Y.lerp(n, 0.35 + 0.65 * calm).normalize();
        let k = |s: f32, o: f32| noise(vec3(p.x * s, o, p.y * s));
        // Foam in torn nets, thickest against the rock.
        let net = 1.0 - (k(1.6, 3.0) + 0.5 * k(4.1, 4.0) + 0.25 * k(9.0, 5.0)).abs() * 3.0;
        let shore = smooth(3.6, 0.9, vec2(p.x * 0.8, p.y + 0.2).length());
        let foam = smooth(0.25, 0.9, net + 0.9 * shore - 0.75 + 0.6 * k(0.35, 6.0));
        let deep = vec3(0.004, 0.090, 0.120).lerp(vec3(0.030, 0.235, 0.245), {
            smooth(-0.10, 0.28, y + 0.12 * k(0.25, 7.0))
        });
        let mut c = corner(vec3(p.x, TIDE + y, p.y), n, deep);
        c.uv = vec2(foam * calm, 0.0);
        c
    });
}
