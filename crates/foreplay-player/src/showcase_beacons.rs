// SPDX-License-Identifier: MPL-2.0
//! Golden route markers. All dimensions are local metres. The colored seam
//! follows the crossing plane, with the brasswork outside the opening.
use bevy_math::{Vec3, vec3};
use foreplay_player::showcase::{
    Game,
    api::{Item, Shape},
    terrain,
};
use std::f32::consts::{PI, TAU};

type Faces<'a> = dyn FnMut([Vec3; 3], u32) + 'a;
const GOLD: u32 = 0x05f7bf65;
const BRASS: u32 = 0x05b97832;
const OXIDE: u32 = 0x0543322c;
const INK: u32 = 0x0a213142;
const IVORY: u32 = 0x14fff0bd;
const GLOW: u32 = 20 << 24;
const SPARK: u32 = 21 << 24;
const ACTIVE: u32 = 0xffbe23;

fn quad(f: &mut Faces, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: u32) {
    f([a, b, c], color);
    f([c, d, a], color);
}

fn radial(a: f32) -> Vec3 {
    let (s, c) = a.sin_cos();
    vec3(c, s, 0.)
}

// Raised, four-facet enamel lozenges, also used for the rays of a compass.
fn lozenge(f: &mut Faces, p: Vec3, along: Vec3, across: Vec3, c: u32) {
    let e = [p + along, p + across, p - along, p - across];
    let tip = p + Vec3::Z * across.length() * 0.55;
    for i in 0..4 {
        f([tip, e[i], e[(i + 1) % 4]], c);
    }
}

fn mote(f: &mut Faces, p: Vec3, r: f32, c: u32) {
    let x = Vec3::X * r;
    let y = Vec3::Y * r;
    quad(
        f,
        p + y * 1.65,
        p - x * 0.52,
        p - y * 1.65,
        p + x * 0.52,
        SPARK | c,
    );
    quad(f, p + x, p + y * 0.21, p - x, p - y * 0.21, SPARK | c);
}

// A narrow strip of a surface of revolution. Radius and height pairs allow
// straight flutes, domed shoulders, cut glass and upturned lamp roofs.
fn turned(f: &mut Faces, n: usize, profile: &[(f32, f32, u32)]) {
    let meridian = |i| {
        let (s, c) = (TAU * i as f32 / n as f32).sin_cos();
        vec3(s, 0., c)
    };
    let mut a = Vec3::Z;
    for i in 1..=n {
        let b = meridian(i);
        for w in profile.windows(2) {
            let (r, y, _) = w[0];
            let (s, h, mat) = w[1];
            let p = Vec3::Y * y;
            let q = Vec3::Y * h;
            if r > 0. {
                f([p + a * r, p + b * r, q + b * s], mat);
            }
            if s > 0. {
                f([q + b * s, q + a * s, p + a * r], mat);
            }
        }
        a = b;
    }
}

struct Dial {
    rx: f32,
    ry: f32,
}
impl Dial {
    fn point(&self, a: f32, r: f32, z: f32) -> Vec3 {
        let (s, c) = a.sin_cos();
        vec3(self.rx * r * c, self.ry * r * s, z)
    }
    // Sweep a radial cross section along the ellipse. Limiting the sweep
    // leaves openings in temporary effects without breaking the gate seam.
    fn arc(&self, f: &mut Faces, range: [f32; 2], steps: usize, profile: &[(f32, f32, u32)]) {
        let at = |a| self.point(a, 1., 0.);
        let mut p = at(range[0]);
        for i in 1..=steps {
            let q = at(range[0] + range[1] * (i as f32 / steps as f32));
            for w in profile.windows(2) {
                let (r, z, _) = w[0];
                let (s, h, c) = w[1];
                quad(
                    f,
                    p * r + Vec3::Z * z,
                    q * r + Vec3::Z * z,
                    q * s + Vec3::Z * h,
                    p * s + Vec3::Z * h,
                    c,
                );
            }
            p = q;
        }
    }
    fn compass(&self, f: &mut Faces, time: f32, c: u32, sky: bool) {
        let r = self.rx.min(self.ry);
        let z = 0.015 * r;
        let current = c == ACTIVE || !sky;
        let n = if sky { 112 } else { 64 };
        // Inset glass between a rolled inner lip and the outer gold bevel.
        self.arc(
            f,
            [0., TAU],
            n,
            &[
                (0.996, -z, 0),
                (0.996, z * 0.52, OXIDE),
                (1., z, GOLD),
                (1.020, z, GLOW | c),
                (1.029, z * 0.63, BRASS),
                (1.029, -z, OXIDE),
                (0.996, -z, BRASS),
            ],
        );
        for i in 0..12 {
            let a = i as f32 * TAU / 12.;
            self.arc(
                f,
                [a + 0.034, TAU / 12. - 0.068],
                8,
                &[
                    (1.047, 0., 0),
                    (1.053, z * 0.35, if i % 3 == 0 { GOLD } else { BRASS }),
                ],
            );
            for j in 0..4 {
                let b = a + j as f32 * TAU / 48.;
                let v = radial(b) * r;
                let t = Vec3::Z.cross(v);
                if j > 0 {
                    lozenge(f, self.point(b, 1.041, z), v * 0.012, t * 0.0036, GOLD);
                } else {
                    let cardinal = i % 3 == 0;
                    let center = self.point(a, 1.049, z * 1.15);
                    let scale = if cardinal { 1. } else { 0.48 };
                    lozenge(f, center, v * 0.065 * scale, t * 0.038 * scale, BRASS);
                    lozenge(
                        f,
                        center + Vec3::Z * z * 1.52,
                        v * 0.045 * scale,
                        t * 0.022 * scale,
                        GLOW | c,
                    );
                    if cardinal {
                        for side in [-1., 1.] {
                            for k in 0..3 {
                                let q = side * (0.049 + 0.022 * k as f32);
                                let length = 0.042 - 0.009 * k as f32;
                                lozenge(
                                    f,
                                    self.point(a + q, 1.031 + length, z),
                                    (v + t * (q * 3.)) * length,
                                    t * 0.008,
                                    GOLD,
                                );
                            }
                        }
                    }
                }
            }
        }
        if current {
            for i in 0..36 {
                let u = (i as f32 * 0.618034 + time * 0.29).fract();
                let a = i as f32 * 2.4 + time * 0.14;
                let p = self.point(a, 1.03 + 0.114 * u, z * 1.9);
                mote(
                    f,
                    p,
                    r * (0.003 + 0.009 * (u * PI).sin()),
                    if i % 3 == 0 { 0xfff8dc } else { c },
                );
            }
        }
    }

    fn pulse(&self, f: &mut Faces, time: f32, c: u32) {
        let warning = c == 0xff5225;
        let shield = c == 0x92f7ff;
        let r = self.rx.min(self.ry);
        let n = if shield { 6 } else { 4 };
        let step = TAU / n as f32;
        let speed = if warning { 0.3 } else { -0.64 };
        for i in 0..n {
            let a = time * speed + i as f32 * step;
            // Two tapering calligraphic strokes and a suspended seed at
            // each gap. Radius comes from the simulation's cast countdown.
            for (radius, width, offset, span, tag) in [
                (
                    1.,
                    if warning { 0.040 } else { 0.027 },
                    0.06,
                    0.88,
                    GLOW | c,
                ),
                (
                    0.947,
                    0.011,
                    0.12,
                    0.52,
                    if warning { GLOW | 0xff9b48 } else { IVORY },
                ),
            ] {
                let mut prior = self.point(a + step * offset, radius, 0.);
                let mut edge = prior;
                for j in 1..=18 {
                    let u = j as f32 / 18.;
                    let b = a + step * (offset + span * u);
                    let d = width * (PI * u).sin();
                    let p = self.point(b, radius, 0.);
                    let q = self.point(b, radius - d, 0.);
                    if j > 1 {
                        f([prior, edge, p], tag);
                    }
                    if j < 18 {
                        f([edge, q, p], tag);
                    }
                    prior = p;
                    edge = q;
                }
            }
            let v = radial(a) * r;
            lozenge(
                f,
                self.point(a, 1., 0.),
                v * 0.069,
                Vec3::Z.cross(v) * 0.028,
                GLOW | c,
            );
            for j in 0..5 {
                let u = (time * 0.58 + j as f32 * 0.27 + i as f32 * 0.39).fract();
                let p = self.point(
                    a + step * (j as f32 * 0.17 + u * 0.11),
                    1. + 0.14 * u,
                    r * 0.10 * u,
                );
                mote(f, p, r * (0.008 + 0.012 * (u * PI).sin()), c);
            }
        }
    }
}

fn lamp(f: &mut Faces, t: f32) {
    turned(
        f,
        8,
        &[
            (0.24, -0.69, 0),
            (0.24, -0.55, 0x0751453e),
            (0.16, -0.49, BRASS),
            (0.108, -0.47, GOLD),
            (0.081, -0.09, OXIDE),
            (0.19, -0.035, BRASS),
            (0.19, -0.008, GOLD),
            (0.146, 0.008, OXIDE),
            (0.166, 0.33, 0x06ffa640),
            (0.24, 0.35, BRASS),
            (0.26, 0.38, GOLD),
            (0.15, 0.408, OXIDE),
            (0.054, 0.525, 0x05446b63),
            (0.056, 0.56, GOLD),
            (0., 0.64, BRASS),
        ],
    );
    for i in 0..8 {
        let a = TAU * i as f32 / 8.;
        let (s, c) = a.sin_cos();
        let v = vec3(s, 0., c);
        let d = vec3(c, 0., -s) * 0.012;
        let low = v * 0.152;
        let high = v * 0.172 + Vec3::Y * 0.334;
        quad(f, low - d, low + d, high + d, high - d, OXIDE);
        let (s, c) = (a + PI / 8.).sin_cos();
        let p = vec3(s * 0.157, 0.16 + 0.012 * t.sin(), c * 0.157);
        let x = vec3(c, 0., -s) * 0.037;
        quad(
            f,
            p - Vec3::Y * 0.125,
            p + x,
            p + Vec3::Y * 0.125,
            p - x,
            IVORY,
        );
    }
    for i in 0..4 {
        let u = (t * 0.37 + i as f32 * 0.27).rem_euclid(1.);
        mote(
            f,
            vec3((t + i as f32 * 2.4).sin() * 0.24, 0.35 + u * 0.58, u * 0.18),
            0.009 + 0.012 * (u * PI).sin(),
            0xffd166,
        );
    }
}

fn bloom(f: &mut Faces, t: f32, c: u32, orb: bool) {
    // The glass heart stays at the Item origin. Petals circle it in two
    // interleaved crowns, the pickup and the well share this motif.
    let a = if orb { 0.34 } else { 0.24 };
    turned(
        f,
        10,
        &[
            (0., -a, 0),
            (a * 0.76, -a * 0.26, 0x09000000 | c),
            (a * 0.82, a * 0.24, GLOW | c),
            (0., a, IVORY),
        ],
    );
    for i in 0..10 {
        let angle = i as f32 * TAU / 10. + t * if orb { 2.8 } else { 0.54 };
        let (s, b) = angle.sin_cos();
        let v = vec3(s, 0., b);
        let x = vec3(b, 0., -s);
        let sign = if i % 2 == 0 { 1. } else { -1. };
        let y = Vec3::Y * sign;
        let p = v * (a + 0.018);
        let left = p - x * 0.084;
        let right = p + x * 0.084;
        let tip = v * (0.31 + 0.053 * (angle + t).sin()) + y * 0.38 + x * 0.12;
        let root = v * 0.065 - y * 0.32;
        let ridge = p + v * 0.079;
        let edge = if orb { GLOW | c } else { GOLD };
        f([root, left, ridge], edge);
        f([ridge, left, tip], edge);
        f([ridge, right, root], 0x06000000 | c);
        f([ridge, tip, right], GLOW | c);
    }
    for i in 0..24 {
        let u = (i as f32 * 0.458 + t * if orb { 1.66 } else { 0.4 }).fract();
        let a = i as f32 * 2.4 + t;
        let p = radial(a) * (0.35 + 0.27 * u) + vec3(0., u * 0.16, a.cos() * 0.28);
        mote(
            f,
            p,
            0.009 + 0.030 * (PI * u).sin(),
            if i % 2 == 0 { 0xfff8df } else { c },
        );
    }
}

fn upright(f: &mut Faces, h: f32, c: u32, t: f32) {
    turned(
        f,
        8,
        &[
            (0.18, -h - 0.045, 0),
            (0.18, -h + 0.18, INK),
            (0.116, -h + 0.26, GOLD),
            (0.093, -h + 0.34, BRASS),
            (0.068, h - 0.26, OXIDE),
            (0.126, h - 0.22, BRASS),
            (0.126, h - 0.17, GOLD),
            (0.083, h + 0.12, INK),
            (0.15, h + 0.155, GOLD),
            (0.07, h + 0.23, BRASS),
            (0., h + 0.52, GLOW | c),
        ],
    );
    let low = vec3(0., -h + 0.25, 0.118);
    let high = vec3(0., h - 0.18, 0.1);
    let d = Vec3::X * 0.055;
    quad(f, low - d, low + d, high + d, high - d, GLOW | c);
    for j in 0..4 {
        let u = (j as f32 * 0.25 + t * 0.4).fract();
        let p = low.lerp(high, u) + Vec3::Z * 0.025;
        lozenge(f, p, Vec3::Y * 0.126, d * 1.5, IVORY);
    }
}

fn arch(f: &mut Faces, part: &Item, c: u32, t: f32) {
    // detail() has already grounded each upright. Sample those two exact
    // heights to fit the crosspiece even across the camber of the road.
    let half = part.size.x * 0.5;
    let offset = |x| terrain::offset(Game::Driving, part.position.x + x, part.position.z);
    let ends = [offset(-half), offset(half)];
    let path = |u: f32| {
        vec3(
            half * u,
            ends[0] + (ends[1] - ends[0]) * (0.5 + 0.5 * u) + 0.35 * (1. - u * u),
            0.,
        )
    };
    for i in 0..24 {
        let u = i as f32 / 12. - 1.;
        let a = path(u);
        let b = path(u + 1. / 12.);
        for (y, h, z, mat) in [
            (-0.054, 0.084, 0.08, GLOW | c),
            (0.03, 0.046, 0.08, BRASS),
            (0.122, 0.033, 0., GOLD),
            (-0.082, 0.028, 0.08, OXIDE),
        ] {
            let p = vec3(0., y, z);
            let q = p + Vec3::Y * h;
            quad(f, a + p, b + p, b + q, a + q, mat);
        }
        if i % 2 == 0 {
            lozenge(
                f,
                a + vec3(0., 0.085, 0.096),
                Vec3::Y * 0.13,
                Vec3::X * 0.048,
                GOLD,
            );
        }
    }
    let center = path(0.) + Vec3::Z * 0.11;
    for side in [-1., 1.] {
        for j in 0..3 {
            let n = j as f32;
            let p = center + vec3(side * (0.48 + n * 0.19), 0.105 + n * 0.012, 0.);
            lozenge(
                f,
                p,
                vec3(side * (0.33 - n * 0.03), 0.21 - 0.051 * n, 0.),
                Vec3::Y * 0.059,
                if j == 1 { GLOW | c } else { GOLD },
            );
        }
    }
    lozenge(f, center, Vec3::Y * 0.41, Vec3::X * 0.27, OXIDE);
    lozenge(
        f,
        center + Vec3::Z * 0.074,
        Vec3::Y * 0.354,
        Vec3::X * 0.222,
        GOLD,
    );
    lozenge(
        f,
        center + Vec3::Z * 0.155,
        Vec3::Y * 0.24,
        Vec3::X * 0.144,
        GLOW | c,
    );
    if c == ACTIVE {
        for i in 0..18 {
            let u = (i as f32 * 0.618034 + t * 0.36).fract();
            let p = path((i as f32 * 1.71).sin()) + vec3(0., 0.18 + u * 0.43, 0.11);
            mote(f, p, 0.014 + 0.032 * (PI * u).sin(), c);
        }
    }
}

fn health(f: &mut Faces, width: f32, c: u32) {
    // Match the full 1.55 m simulation scale. Leave a dark well behind
    // missing HP and keep the red fill length exactly equal to Item.size.x.
    let h = 0.775;
    let bar = |f: &mut Faces, x: f32, w: f32, y: f32, z: f32, color: u32| {
        let a = vec3(x, 0., z);
        let b = a + Vec3::X * w;
        let d = Vec3::Y * y;
        quad(f, a - d, b - d, b + d, a + d, color);
    };
    bar(f, -h, 2. * h, 0.049, 0., BRASS);
    bar(f, -h, 2. * h, 0.038, 0.007, INK);
    if width > 0. {
        bar(f, -h, width, 0.024, 0.014, GLOW | c);
    }
    for side in [-1., 1.] {
        let p = vec3(side * h, 0., 0.02);
        lozenge(f, p, Vec3::Y * 0.074, Vec3::X * 0.048, GOLD);
        lozenge(
            f,
            p + Vec3::Z * 0.021,
            Vec3::Y * 0.039,
            Vec3::X * 0.024,
            IVORY,
        );
    }
}

pub(crate) fn emit(
    game: Game,
    part: &Item,
    time: f32,
    mut face: impl FnMut([Vec3; 3], u32),
) -> bool {
    let c = part.color & 0x00ff_ffff;
    let mut local = |tri: [Vec3; 3], mat| face(tri.map(|p| part.position + part.rotation * p), mat);
    match part.shape {
        Shape::Ring => {
            let dial = Dial {
                rx: part.size.x * 0.5,
                ry: part.size.y * 0.5,
            };
            if game == Game::Flying || matches!(c, 0x72f5e0 | 0xffdc62) {
                dial.compass(&mut local, time, c, game == Game::Flying);
            } else {
                dial.pulse(&mut local, time, c);
            }
        }
        Shape::Crystal if game == Game::Adventure && c == 0xffc957 => {
            lamp(&mut local, time + part.position.z * 0.83 + part.position.x);
        }
        Shape::Crystal | Shape::Sphere => {
            bloom(
                &mut |tri, mat| local(tri.map(|p| p * part.size), mat),
                time,
                c,
                part.shape == Shape::Sphere,
            );
        }
        Shape::Box if game == Game::Adventure && c == 0xff554d => {
            health(&mut local, part.size.x, c)
        }
        Shape::Box if game == Game::Driving && matches!(c, 0x48d881 | ACTIVE | 0x69e4fc) => {
            if part.size.x > part.size.y {
                arch(&mut local, part, c, time);
            } else {
                upright(&mut local, part.size.y * 0.5, c, time);
            }
        }
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::showcase::Session;

    #[test]
    fn course_budget_and_materials() {
        for game in Game::ALL {
            let mut session = Session::new(game, true).unwrap();
            let mut peak = 0;
            for tick in 0..=game.replay_ticks() {
                if !cfg!(debug_assertions) || tick % 30 == 0 {
                    let mut count = 0;
                    for item in session.view().items {
                        emit(game, &item, tick as f32 / 120., |[a, b, c], mat| {
                            let area = (b - a).cross(c - a);
                            assert!(
                                area.is_finite() && area.length_squared() > 0.,
                                "{game:?} {item:?}"
                            );
                            assert!(matches!(mat >> 24, 5 | 6 | 7 | 9 | 10 | 20 | 21));
                            count += 1;
                        });
                    }
                    peak = peak.max(count);
                }
                session.step(Default::default());
            }
            eprintln!("{game:?} peak {peak} triangles");
            assert!(peak < 12_000);
            assert_eq!(peak == 0, game == Game::Skating);
        }
    }

    #[test]
    fn tagged_gate_preserves_opening_and_simulation_color() {
        let p = vec3(10., 17., -220.);
        for c in [ACTIVE, 0x48d881, 0x69e4fc] {
            let item = Item::new(Shape::Ring, p, vec3(16., 12., 0.5), 0x06000000 | c);
            let mut seam = false;
            assert!(emit(Game::Flying, &item, 3.25, |tri, mat| {
                seam |= mat == GLOW | c;
                for v in tri {
                    let q = (v - p) / vec3(8., 6., 1.);
                    assert!(q.truncate().length() > 0.96);
                }
            }));
            assert!(seam);
        }
    }

    #[test]
    fn barriers_are_untouched_and_health_is_not_rescaled() {
        for c in [0x0af84b2a, 0x0affe8ba, 0x06199674] {
            let item = Item::new(Shape::Box, Vec3::ZERO, Vec3::ONE, c);
            assert!(!emit(Game::Driving, &item, 0., |_, _| panic!(
                "unowned item"
            )));
        }
        for width in [0.01, 0.535, 1.55] {
            let item = Item::new(Shape::Box, Vec3::ZERO, vec3(width, 0.14, 0.13), 0x0aff554d);
            let mut left = f32::INFINITY;
            let mut right = f32::NEG_INFINITY;
            assert!(emit(Game::Adventure, &item, 0., |tri, mat| {
                if mat == GLOW | 0xff554d {
                    for p in tri {
                        left = left.min(p.x);
                        right = right.max(p.x);
                    }
                }
            }));
            assert!((right - left - width).abs() < 1e-6);
        }
    }
}
