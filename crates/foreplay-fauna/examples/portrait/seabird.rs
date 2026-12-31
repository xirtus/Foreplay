//! The birds of the sea in the light over it, in millimetres: on an old
//! piling before the surf, and in the air. They look along +z, their left is
//! +x. All shapes come from their [`Kind`].

use crate::down::{BARB, fluff};
use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw::{noise, quilt, top};
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{corner, save, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{EyeAnatomy, IrisMaps, ScleraMaps};
use foreplay_fauna::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use foreplay_fauna::seabird::gazing;
use foreplay_fauna::seabird::{COVERT, DOWNY, Kind, MANTLE, QUILL, TAIL, TERTIAL, THIGH};
use foreplay_fauna::habits::Habit;
use foreplay_fauna::seabird_life::Perch;
use foreplay_fauna::webfoot::{Fine, Part, Piece};
use foreplay_fauna::wing::{Held, RUDDER, SKULL, TRUNK, Wing};
use foreplay_fauna::{Feather3, Loft, cormorant, crane, eagle, fowl, frigatebird, griffon, gull, chick, hawk, hen, pelican, penguin, tern, vulture};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const UPPER: u16 = 2;
const LOWER: u16 = 3;
const EYE: u16 = 5;
const LEG: u16 = 6;
const CLAW: u16 = 7;
const WOOD: u16 = 8;
const LID: u16 = 9;
const LAND: u16 = 12;
const WEB: u16 = 11;
/// Comb, wattles and ear lobes.
const FLAP: u16 = 13;
const PLUME: u16 = 64;
/// A bird may have more feathers than there are numbers: every so many of them
/// begin anew, that far to the side on the feather.
const BANK: usize = 60_000;
const ASIDE: f32 = 1.0e3;

/// The bird a picture asks for.
pub fn called(what: &str) -> Option<&'static Kind> {
    let who = what.trim_start_matches("game-");
    [
        ("gull", &gull::WESTERN),
        ("pelican", &pelican::CALIFORNIAN),
        ("cormorant", &cormorant::DOUBLE_CRESTED),
        ("goldfinch", &foreplay_fauna::goldfinch::MALE),
        ("tern", &tern::ELEGANT),
        ("eagle", &eagle::GOLDEN),
        ("hawk", &hawk::RED_TAILED),
        ("crane", &crane::SANDHILL),
        ("duck", &foreplay_fauna::duck::MALLARD),
        ("goose", &foreplay_fauna::goose::GREYLAG),
        ("turkey", &foreplay_fauna::turkey::GOBBLER),
        ("roadrunner", &foreplay_fauna::roadrunner::ROADRUNNER),
        ("vulture", &vulture::TURKEY),
        ("griffon", &griffon::WHITE_BACKED),
        ("frigatebird", &frigatebird::MAGNIFICENT),
        ("emperor", &penguin::EMPEROR),
        ("king", &penguin::KING),
        ("african", &penguin::AFRICAN),
        ("rooster", &fowl::COCK),
        ("hen", &hen::HEN),
        ("chick", &chick::CHICK),
    ]
    .into_iter()
    .find_map(|(name, kind)| who.starts_with(name).then_some(kind))
}

/// One of our own eyes: ball, clear front, grown iris and white.
struct Sight {
    kind: &'static Kind,
    shape: EyeAnatomy,
    iris: [IrisMaps; 2],
    white: ScleraMaps,
    dye: Vec3,
}

impl Sight {
    fn new(kind: &'static Kind) -> Self {
        let r = kind.sight(7);
        let mut other = r.iris.clone();
        other.seed += 1;
        let iris = [&r.iris, &other].map(|i| IrisMaps::grow(i, 2048, 384));
        let edge = (r.anatomy.limbus_radius / r.anatomy.globe_radius).asin();
        Self {
            kind,
            shape: r.anatomy,
            dye: kind.dye(&iris[0]),
            iris,
            white: ScleraMaps::grow(&r.sclera, edge, 1024, 256),
        }
    }

    /// What is seen at `p` on the outside when looking along `d`, both in the
    /// eye's own frame. The clear front bends the look towards the iris, which
    /// lies deep behind it.
    fn look(&self, i: usize, p: Vec3, d: Vec3) -> Vec3 {
        let a = &self.shape;
        let white = self.white.sample_dir(p.normalize());
        let r = p.truncate().length();
        if r > a.limbus_radius || p.z < a.limbus_z() - 0.2 {
            return white;
        }
        let haze = smooth(a.limbus_radius - 0.5 * a.limbus_width, a.limbus_radius, r) * 0.45;
        let n = a.outer_normal(p);
        let bent = |d: Vec3, n: Vec3, k: f32| {
            let c = -d.dot(n);
            let q = 1.0 - k * k * (1.0 - c * c);
            (d * k + n * (k * c - q.max(0.0).sqrt())).normalize()
        };
        let d = bent(d, n, 1.0 / a.aqueous_ior);
        let mut q = p;
        for _ in 0..400 {
            q += d * 0.02;
            let (r, th) = (q.truncate().length(), q.y.atan2(q.x));
            if r > a.iris_radius() * 1.03 {
                return Vec3::splat(0.010).lerp(white, haze);
            }
            // The edge of the pupil is never quite round.
            let edge = a.pupil_edge(th) * (1.0 + 0.012 * (5.0 * th + 1.3).sin());
            let s = self.iris[i].sample(a.iris_rho(r, th).max(0.0), th);
            if q.z <= a.iris_base_z(r.max(edge), th) + s.height {
                if r < edge {
                    return Vec3::splat(0.0015);
                }
                let c = self.kind.flecked(
                    s.albedo * self.dye * s.cavity * s.shade,
                    q.truncate() / a.iris_radius(),
                );
                return c.lerp(white, haze);
            }
        }
        Vec3::splat(0.0015)
    }
}

pub struct Bird {
    pub tris: Vec<Tri>,
    kind: &'static Kind,
    flying: bool,
    feathers: Vec<Feather3>,
    /// Which feathers' normals are on their own upper side.
    up: Vec<bool>,
    eye: [Vec3; 2],
    gaze: [Vec3; 2],
    sight: Sight,
    /// Where it is seen from.
    pub from: Vec3,
}

/// How far ahead that leg stands at that height: a fowl puts one foot before
/// the other.
fn stride(kind: &Kind, side: f32, y: f32) -> f32 {
    if kind.fowl.is_none() {
        return 0.0;
    }
    let step = if side > 0.0 { -0.55 } else { 0.55 } * kind.legs.toe;
    step * ((kind.legs.hip.y - y) / (kind.legs.hip.y - kind.legs.foot.y)).clamp(0.0, 1.0)
}

/// Every grain of a foot, laid on ground of that height if there is any.
fn shoe(tris: &mut Vec<Tri>, all: Vec<Piece>, ground: Option<(&dyn Fn(Vec3) -> f32, f32, f32)>) {
    for mut one in all {
        if let Some((high, level, reach)) = ground {
            for s in &mut one.skin {
                // The toes give with the ground, the shank does not.
                let low = smooth(reach, 0.0, s.p.y - level);
                s.p.y += (high(s.p) - level) * low;
            }
        }
        let kind = match one.part {
            Part::Shank | Part::Toe => LEG,
            Part::Web => WEB,
            Part::Claw => CLAW,
        };
        let (nu, nv) = (one.across, one.rows);
        sheet(tris, kind, nu, nv, |u, v| {
            let (i, j) = (
                (u * nu as f32).round() as usize,
                (v * nv as f32).round() as usize,
            );
            let k = j * (nu + 1) + i;
            let mut c = corner(one.skin[k].p, one.normal(k), one.skin[k].colour);
            c.uv = one.skin[k].uv;
            c
        });
    }
}

/// The head of an old piling under it: `at` is the middle of its top.
fn piling(tris: &mut Vec<Tri>, at: Vec3, wide: f32) -> impl Fn(Vec3) -> f32 + use<> {
    let high = move |p: Vec3| {
        let q = vec2(p.x - at.x, p.z - at.z);
        let r = q.length() / wide;
        let ring = 0.8 * (r * 46.0 + 1.5 * noise(q * 0.02)).sin();
        at.y + 2.2 * noise(q * 0.022) + 0.8 * noise(q * 0.09) + ring * 0.5
            - 14.0 * smooth(0.86, 1.02, r)
    };
    let bark = move |u: f32, v: f32| {
        let a = u * TAU;
        let (s, c) = a.sin_cos();
        let round = 1.0 + 0.020 * noise(vec2(s, c) * 1.6 + 3.0);
        if v < 0.4 {
            let r = v / 0.4 * wide * round;
            let p = at + vec3(c * r, 0.0, s * r);
            // Deep splits run in from the edge.
            let split = splits(a, 0.0) * smooth(0.25, 0.9, v / 0.4);
            return p.with_y(high(p) - 16.0 * split);
        }
        let down = ((v - 0.4) / 0.6).powf(1.3) * 900.0;
        let grain = noise(vec2(a * 34.0, down * 0.006)) + 0.5 * noise(vec2(a * 90.0, down * 0.012));
        let r = wide * round + 1.6 * grain - 13.0 * splits(a, down) + 0.004 * down;
        let edge = at + vec3(c, 0.0, s) * wide;
        vec3(at.x + c * r, high(edge) - down, at.z + s * r)
    };
    sheet(tris, WOOD, 1500, 900, |u, v| {
        let mut c = corner(bark(u, v), crate::bent(bark, u, v), Vec3::ZERO);
        if c.n.dot(c.p - at - Vec3::Y * -300.0) < 0.0 {
            c.n = -c.n;
        }
        c.uv = vec2(u, v);
        c
    });
    high
}

/// Cracks that the sun has drawn into the wood.
fn splits(a: f32, down: f32) -> f32 {
    let a = a + 0.05 * noise(vec2(a * 3.0, down * 0.004));
    let own = |k: f32| 0.5 + 0.5 * noise(vec2(k * 5.3, 7.7));
    let x = a / TAU * 23.0;
    let k = x.floor().rem_euclid(23.0);
    let mid = 0.3 + 0.4 * own(k);
    let wide = 0.10 * own(k + 40.0) * smooth(900.0 * own(k + 9.0), 0.0, down);
    smooth(wide, wide * 0.2, (x.fract() - mid).abs()) * smooth(0.45, 0.55, own(k + 70.0))
}

/// A hair through four places.
fn strand(tris: &mut Vec<Tri>, line: [Vec3; 4], wide: f32, colour: Vec3) {
    let at = |k: usize, i: usize| {
        let run = (line[(k + 1).min(3)] - line[k.saturating_sub(1)]).normalize_or(Vec3::Y);
        let side = run.any_orthonormal_vector();
        let turn = Quat::from_axis_angle(run, i as f32 * TAU / 3.0) * side;
        corner(
            line[k] + turn * wide * (1.0 - 0.75 * k as f32 / 3.0),
            turn,
            colour,
        )
    };
    for k in 0..3 {
        for i in 0..3 {
            let j = (i + 1) % 3;
            for c in [
                [at(k, i), at(k, j), at(k + 1, i)],
                [at(k, j), at(k + 1, j), at(k + 1, i)],
            ] {
                tris.push(Tri { c, kind: BARB });
            }
        }
    }
}

impl Bird {
    /// Standing, or in the air at that place of a beat with so much work.
    /// `coat`: 2 whole, 1 its muscles, 0 opened.
    pub fn new(
        kind: &'static Kind,
        beat: Option<[f32; 3]>,
        coat: u8,
        part: &str,
        rng: &mut Rng,
    ) -> Self {
        let close = matches!(part, "head" | "face" | "eye" | "front" | "wink" | "doze" | "asleep");
        let whole = coat == 2;
        let flying = beat.is_some();
        let body = kind.trunk(flying);
        let mut tris = Vec::new();
        for (what, upper) in [(UPPER, true), (LOWER, false)] {
            let (nu, nv) = (360, 900);
            let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
                .map(|k| {
                    let (u, v) = (k % (nu + 1), k / (nu + 1));
                    kind.beak(flying, upper, u as f32 / nu as f32, v as f32 / nv as f32)
                })
                .collect();
            sheet(&mut tris, what, nu, nv, |u, v| {
                let (i, j) = (
                    (u * nu as f32).round() as usize,
                    (v * nv as f32).round() as usize,
                );
                let at = |i: usize, j: usize| grid[j * (nu + 1) + i].0;
                let (p, q, h) = grid[j * (nu + 1) + i];
                let mut n = (at((i + 1).min(nu), j) - at(i.saturating_sub(1), j))
                    .cross(at(i, (j + 1).min(nv)) - at(i, j.saturating_sub(1)))
                    .normalize_or(Vec3::Z);
                let mid = (at(0, j) + at(nu, j)) * 0.5;
                if n.dot(p - mid) < 0.0 {
                    n = -n;
                }
                // The place on the bill before it is bowed.
                let mut c = corner(p, n, q);
                c.uv = vec2(h, v);
                c
            });
        }
        if whole {
            let eye = kind.eye(&body, flying);
            // The face, fine enough for its folds, and all that is behind it.
            let face = 0.45 * kind.shape(flying).marks[0];
            let end = kind.shape(flying).marks[2] + 10.0;
            for (from, to, nu, nv) in [(-body.start, face, 1000, 700), (face - 0.5, end, 300, 600)]
            {
                let place = |i: usize, j: usize| {
                    let v = j as f32 / nv as f32;
                    let v = if from < 0.0 { v } else { v * v.sqrt() };
                    (from + (to - from) * v, i as f32 / nu as f32 * TAU - PI)
                };
                let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
                    .map(|k| {
                        let (a, r) = place(k % (nu + 1), k / (nu + 1));
                        let (p, bare) = kind.hide_at(&body, flying, a, r);
                        let near = if a < face {
                            let d = Kind::off(eye, p);
                            d.length() / kind.lid.clear(d.y.atan2(d.x))
                        } else {
                            99.0
                        };
                        let sink =
                            0.5 * kind.ball * smooth(
                                kind.open * (1.22 - 0.12 * kind.lid.corners[0]),
                                kind.open * 0.85,
                                near,
                            );
                        (p - body.out(a, r) * sink, bare)
                    })
                    .collect();
                sheet(&mut tris, SKIN, nu, nv, |u, v| {
                    let (i, j) = (
                        (u * nu as f32).round() as usize,
                        (v * nv as f32).round() as usize,
                    );
                    let at = |i: usize, j: usize| grid[j * (nu + 1) + i].0;
                    let (a, r) = place(i, j);
                    let hint = body.out(a, r);
                    let mut n = (at((i + 1).min(nu), j) - at(i.saturating_sub(1), j))
                        .cross(at(i, (j + 1).min(nv)) - at(i, j.saturating_sub(1)))
                        .normalize_or(hint);
                    if n.dot(hint) < 0.0 {
                        n = -n;
                    }
                    let (p, bare) = grid[j * (nu + 1) + i];
                    let mut c = corner(p, n, bare.unwrap_or(Vec3::NEG_ONE));
                    // Naked skin has no feathers to know its place for, so
                    // there the second says where one looks through it.
                    c.uv = if bare.is_some() {
                        let on = kind.unbowed(flying, body.at(a, r));
                        vec2(a, (kind.face.through)(on))
                    } else {
                        vec2(a, r)
                    };
                    c
                });
            }
        }
        let sight = Sight::new(kind);
        let (mut eyes, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        let (at, n) = kind.eye(&body, flying);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let flip = vec3(side, 1.0, 1.0);
            let (at, n) = (at * flip, n * flip);
            (eyes[i], gaze[i]) = (at, n);
            let [x, y] = gazing(n);
            sheet(&mut tris, EYE + i as u16 * 32, 160, 200, |u, v| {
                // Closest where it is clear.
                // Under a brow the rest of the ball lies in the skull.
                let end = if kind.lid.shade > 0.05 {
                    (1.12 * kind.open / kind.ball).asin()
                } else {
                    PI
                };
                let (sin, cos) = (v * v.sqrt() * end).sin_cos();
                let a = u * TAU;
                let (p, out) = sight
                    .shape
                    .outer_point(vec3(a.cos() * sin, a.sin() * sin, cos));
                let on = |q: Vec3| x * q.x + y * q.y + n * q.z;
                corner(
                    at + on(p) * kind.ball / sight.shape.globe_radius,
                    on(out),
                    Vec3::ZERO,
                )
            });
            let rim = |u: f32, v: f32| {
                let a = u * TAU;
                let (r, h, colour) = kind.lid.at(a, v, kind.ball, kind.open);
                (at + (x * a.cos() + y * a.sin()) * r + n * h, colour)
            };
            sheet(&mut tris, LID, 900, 70, |u, v| {
                let e = 0.002;
                let (p, colour) = rim(u, v);
                let mut out = (rim(u + e, v).0 - rim(u - e, v).0)
                    .cross(rim(u, (v + 0.01).min(1.0)).0 - rim(u, (v - 0.01).max(0.0)).0)
                    .normalize_or(n);
                if out.dot(n) < 0.0 {
                    out = -out;
                }
                let mut c = corner(p, out, colour);
                c.uv = vec2(u, v);
                c
            });
            let shut = match part {
                "wink" => [0.60, 0.0, 0.13],
                "doze" => [0.0, 0.55, 0.28],
                "asleep" => [0.0, 1.0, 0.52],
                _ => [0.0; 3],
            };
            for (lid, shut) in shut.into_iter().enumerate().filter(|s| s.1 > 0.0) {
                let socket = kind.socket((at, n));
                let turn = socket.winked(lid, shut);
                sheet(&mut tris, LID, 160, 200, |u, v| {
                    let hinge = socket.hinge;
                    let at_ = |u: f32, v: f32| hinge + turn * (socket.lidded(lid, u, v).0 - hinge);
                    let e = 0.002;
                    let p = at_(u, v);
                    let out = (at_(u + e, v) - at_(u - e, v)).cross(at_(u, v + e) - at_(u, v - e));
                    let out = out.normalize_or(n);
                    let out = if out.dot(p - hinge) < 0.0 { -out } else { out };
                    let mut c = corner(p, out, socket.lidded(lid, u, v).1);
                    // The third one lets half of the light through.
                    c.uv = vec2(u + if lid == 0 { 10.0 } else { 0.0 }, 0.1 + 0.9 * smooth(0.0, 0.03, v));
                    c
                });
            }
        }
        let mut bird = Self {
            tris,
            kind,
            flying,
            feathers: Vec::new(),
            up: Vec::new(),
            eye: eyes,
            gaze,
            sight,
            from: Vec3::Z,
        };
        if whole {
            // Of the rest nothing is seen in a picture of its face.
            let end = if close {
                kind.shape(flying).marks[0] * 1.25 + 90.0
            } else {
                f32::MAX
            };
            if kind.flipper.is_some() {
                bird.blades(&body, part, rng);
            }
            for (i, l) in kind.shelves(&body, flying).iter().enumerate() {
                let brown = kind.tint(
                    &foreplay_fauna::seabird::plume(
                        vec2(30.0, 0.3),
                        DOWNY,
                        foreplay_fauna::seabird::vane(1.0, 1.0, 0.0),
                        [0.0; 2],
                        1,
                    ),
                    flying,
                    0.3,
                    0.3,
                    false,
                );
                sheet(&mut bird.tris, SKIN, 60, 120, |u, v| {
                    let (a, r) = (v * l.long(), u * TAU - PI);
                    let mut c = corner(l.at(a, r), l.out(a, r), brown * 0.6);
                    c.uv = vec2(a, -1.0);
                    c
                });
                for f in kind.browed(l, 170 + i as u64) {
                    bird.put(f, l, rng);
                }
            }
            for (line, wide, colour) in kind.hairs(&body, flying) {
                strand(&mut bird.tris, line, wide, colour);
            }
            bird.adorn();
            if !close {
                for one in kind.train(flying) {
                    bird.put(one.feather, &one.way, rng);
                }
            }
            for f in kind.dress(&body, flying) {
                let far = body
                    .at(f.root.x, f.root.y)
                    .distance(kind.legs.hock.with_x(0.0));
                if f.root.x > end || (part == "toes" && far > 2.2 * kind.legs.toe) {
                    continue;
                }
                bird.put(f, &body, rng);
            }
        } else {
            crate::seabird_inside::build(&mut bird.tris, kind, &kind.flesh(), eyes, coat == 0);
        }
        if let Some(beat) = beat {
            bird.aloft(beat);
        } else if !close {
            for (i, side) in [1.0f32, -1.0]
                .into_iter()
                .enumerate()
                .filter(|_| whole && !close)
            {
                let l = kind.drumstick(side);
                let from = bird.tris.len();
                for f in kind.stocking(&l, 60 + i as u64) {
                    bird.put(f, &l, rng);
                }
                for c in bird.tris[from..].iter_mut().flat_map(|t| &mut t.c) {
                    c.p.z += stride(kind, side, c.p.y);
                }
            }
            let foot_ = kind.legs.foot;
            if let Some(one) = crate::penguin::mover(kind, part) {
                bird.laid(&one);
                if part == "slide" {
                    let at = vec3(0.0, foot_.y, 0.0);
                    let far = -14.0 * foot_.y;
                    let _ = crate::penguin::land(
                        &mut bird.tris,
                        LAND,
                        kind.who,
                        at,
                        -0.8 * foot_.y,
                        far,
                    );
                }
                println!("{} feathers", bird.feathers.len());
                return bird;
            }
            let wide = (2.3 * kind.legs.toe).min(1.35 * kind.legs.toe + 62.0) + foot_.x;
            let at = vec3(0.0, foot_.y, foot_.z + 0.25 * kind.legs.toe);
            let ground: Box<dyn Fn(Vec3) -> f32> = if kind.flipper.is_some() {
                let far = -14.0 * foot_.y;
                Box::new(crate::penguin::land(
                    &mut bird.tris,
                    LAND,
                    kind.who,
                    at,
                    wide,
                    far,
                ))
            } else if kind.fowl.is_some() {
                let far = -14.0 * foot_.y;
                Box::new(crate::yard::land(&mut bird.tris, [LAND, BARB], at, far))
            } else {
                Box::new(piling(&mut bird.tris, at, wide))
            };
            for side in [1.0, -1.0] {
                let reach = 2.5 * kind.legs.thick;
                let mut skin = kind.standing_foot(side, Fine::All);
                if !whole {
                    crate::seabird_inside::foot(&mut bird.tris, kind, side);
                    // With only its skin off, the webs are still there.
                    skin.retain(|one| match one.part {
                        Part::Claw | Part::Web => coat == 1,
                        _ => false,
                    });
                }
                for s in skin.iter_mut().flat_map(|one| &mut one.skin) {
                    s.p.z += stride(kind, side, s.p.y);
                }
                shoe(&mut bird.tris, skin, Some((&*ground, foot_.y, reach)));
                let spur = kind.spur();
                if !spur.is_empty() && whole {
                    let n = spur.len() - 1;
                    let place = |u: f32, v: f32| {
                        let x = v * n as f32;
                        let k = (x as usize).min(n - 1);
                        let (a, b) = (spur[k], spur[k + 1]);
                        let mid = a.0.lerp(b.0, x - k as f32);
                        let run = (b.0 - a.0).normalize();
                        let out = run.cross(Vec3::Y).normalize();
                        let (s, c) = (u * TAU).sin_cos();
                        let wide = a.1 + (b.1 - a.1) * (x - k as f32);
                        (mid + (out * c + out.cross(run) * s) * wide) * vec3(side, 1.0, 1.0)
                            + Vec3::Z * stride(kind, side, mid.y)
                    };
                    let mid = |v: f32| (place(0.0, v) + place(0.5, v)) * 0.5;
                    sheet(&mut bird.tris, CLAW, 32, 60, |u, v| {
                        let p = place(u, v);
                        let tone = vec3(0.34, 0.27, 0.19).lerp(vec3(0.13, 0.10, 0.08), smooth(0.4, 1.0, v));
                        let mut c = corner(p, (p - mid(v)).normalize_or(Vec3::NEG_Z), tone);
                        c.uv = vec2(v * 27.0, u * 9.0);
                        c
                    });
                }
            }
        }
        println!("{} feathers", bird.feathers.len());
        bird
    }

    /// Comb, wattles and ear lobes.
    fn adorn(&mut self) {
        let kind = self.kind;
        let bow = Quat::from_rotation_x(kind.shape(self.flying).bow);
        for flap in kind.flaps() {
            let skin = flap.grow(0.32);
            for side in [1.0f32, -1.0].into_iter().take(1 + usize::from(flap.pair)) {
                let flip = vec3(side, 1.0, 1.0);
                for t in &skin.tris {
                    let c = t.map(|k| {
                        let mut c = corner(bow * (skin.p[k] * flip), bow * (skin.n[k] * flip), (flap.paint)(skin.p[k]));
                        c.uv = vec2(skin.p[k].z, skin.p[k].y);
                        c
                    });
                    self.tris.push(Tri { c, kind: FLAP });
                }
            }
        }
    }

    /// Both flippers, every scale of them.
    fn blades(&mut self, body: &Loft, part: &str, rng: &mut Rng) {
        let l = self.kind.blade(body);
        if matches!(part, "face" | "eye" | "front" | "toes" | "wink" | "doze" | "asleep") {
            return;
        }
        let from = self.tris.len();
        sheet(&mut self.tris, SKIN, 200, 600, |u, v| {
            let (a, r) = (l.long() * (1.09 * v - 0.09), u * TAU - PI);
            let mut c = corner(l.at(a, r), l.out(a, r), Vec3::NEG_ONE);
            // The number of a place that no trunk has.
            c.uv = vec2(1.0e4 + a, if r.abs() > 0.5 * PI { -1.0 } else { 1.0 });
            c
        });
        for f in self.kind.scales(&l, 90) {
            self.put(f, &l, rng);
        }
        let mirror = |mut t: Tri| {
            for c in &mut t.c {
                (c.p.x, c.n.x) = (-c.p.x, -c.n.x);
                if t.kind >= PLUME {
                    c.colour.x = -c.colour.x;
                }
            }
            t
        };
        let other: Vec<Tri> = self.tris[from..]
            .iter()
            .map(|t| mirror(*t))
            .collect();
        self.tris.extend(other);
    }

    fn put(&mut self, mut f: Feather3, l: &Loft, rng: &mut Rng) {
        let chick = self.kind.fowl.is_some_and(|fowl| fowl.train.is_empty());
        if matches!(f.kind, DOWNY | THIGH) || chick && matches!(f.kind, COVERT | MANTLE | TAIL | TERTIAL) {
            let size = self.kind.shut.long / 304.0;
            // A penguin has so many feathers that each needs only a few barbs.
            let (many, thick) = if chick {
                (9, 0.46 / size)
            } else if self.kind.flipper.is_some() {
                (6, 1.7)
            } else {
                ((20.0 + 2.0 * f.vane.long / size) as usize, 1.0)
            };
            if chick {
                // Down hangs together in wisps, each its own way.
                let q = vec2(f.root.x * 0.24, f.root.y * 4.6);
                let wisp = vec2(noise(q), noise(q * 1.7 + 9.0)) * 2.0 - 1.0;
                f.aim += 0.34 * wisp.x;
                f.rise[1] *= 1.0 + 0.20 * wisp.y;
            }
            let (kind, flying) = (self.kind, self.flying);
            let g = f.clone();
            let dye =
                |v: f32, s: f32| kind.tint(&g, flying, v * 0.8, s * 0.4, false) * (0.90 + 0.12 * v);
            let from = self.tris.len();
            fluff(&mut self.tris, &f, l, 4.6 * size * thick, many, dye, rng);
            // How far along the body its barbs hang, for one that bends.
            let hang = if f.kind == THIGH { -1.0e4 } else { f.root.x };
            for c in self.tris[from..].iter_mut().flat_map(|t| &mut t.c) {
                c.uv.x = hang;
            }
            if chick {
                // A chick has no feathers under it.
                return;
            }
            f.rise[0] -= 0.1;
            f.rise[1] *= 0.6;
        }
        if chick {
            // Its first quills are still rolled up in their sheaths.
            f.vane.half = f.vane.half.map(|h| h * 0.42);
        }
        let rows = (f.vane.long / 2.8).clamp(4.0, 80.0) as usize;
        let mut grid = Vec::with_capacity((rows + 1) * 9);
        f.grid(l, 8, rows, |p, uv| {
            grid.push(Corner {
                p,
                n: Vec3::ZERO,
                colour: Vec3::ZERO,
                uv,
            });
        });
        // Where the skin folds in on itself a feather would tear.
        let far = 3.0 * f.vane.long / rows as f32 + 1.0;
        if (0..rows * 9).any(|k| grid[k].p.distance(grid[k + 9].p) > far) {
            return;
        }
        self.up.push(top(
            [0, 8, 9 * rows].map(|k| grid[k].p),
            l.out(f.root.x, f.root.y),
        ));
        let many = self.feathers.len();
        for c in &mut grid {
            c.uv.x += (many / BANK) as f32 * ASIDE;
        }
        quilt(&mut self.tris, grid, 8, rows, PLUME + (many % BANK) as u16);
        self.feathers.push(f);
    }

    /// Turns all of a standing one, but for its feet, into that pose, and adds
    /// those. One millimetre there is one here.
    fn laid(&mut self, one: &foreplay_fauna::penguin::Penguin) {
        let kind = self.kind;
        let (pose, rest) = (one.pose(), kind.joints());
        let bend = |p: Vec3, (bones, weights): Held| -> Vec3 {
            let mut sum = Vec3::ZERO;
            for (b, w) in bones.into_iter().zip(weights) {
                let (turn, start) = pose.joints[usize::from(b)];
                sum += (start * 1000.0 + turn * (p - rest[usize::from(b)])) * w;
            }
            sum
        };
        let lone = |b: u8| -> Held { ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]) };
        let trunk = kind.held(false);
        for t in &mut self.tris {
            for c in &mut t.c {
                let right = c.p.x < 0.0;
                let on = if t.kind >= PLUME {
                    let bank = ((c.uv.x + 0.5 * ASIDE) / ASIDE).floor() as usize;
                    let f = &self.feathers[usize::from(t.kind - PLUME) + bank * BANK];
                    match f.kind {
                        UPPER_COVERT | LINING => kind.paddled(right, f.root.x + 0.7 * c.uv.y),
                        THIGH => lone(if right { 7 } else { 4 }),
                        k => trunk(k == TAIL, f.root.x + 0.7 * c.uv.y),
                    }
                } else if t.kind == SKIN && c.uv.x > 9.0e3 {
                    kind.paddled(right, c.uv.x - 1.0e4)
                } else if t.kind == SKIN {
                    trunk(false, c.uv.x)
                } else if t.kind == BARB && c.uv.x > -5.0e3 {
                    trunk(false, c.uv.x)
                } else if t.kind == BARB {
                    lone(if right { 7 } else { 4 })
                } else {
                    lone(SKULL)
                };
                let at = bend(c.p, on);
                if t.kind >= PLUME {
                    c.colour = (bend(c.p + c.colour, on) - at).normalize_or(Vec3::X);
                }
                c.n = (bend(c.p + c.n, on) - at).normalize_or(c.n);
                c.p = at;
            }
        }
        for i in 0..2 {
            let tip = bend(self.eye[i] + self.gaze[i], lone(SKULL));
            self.eye[i] = bend(self.eye[i], lone(SKULL));
            self.gaze[i] = (tip - self.eye[i]).normalize();
        }
        for (i, side) in [1.0, -1.0].into_iter().enumerate() {
            let mut skin = kind.standing_foot(side, Fine::All);
            for piece in &mut skin {
                let part = piece.part;
                for s in &mut piece.skin {
                    let on = kind.booted(i, part, s);
                    let at = bend(s.p, on);
                    s.out = (bend(s.p + s.out, on) - at).normalize_or(s.out);
                    s.p = at;
                }
            }
            shoe(&mut self.tris, skin, None);
        }
    }

    /// Opens its wings, in the pose that the game's has there: where in a
    /// beat, how hard it works and how far it leans.
    fn aloft(&mut self, [phase, work, bank]: [f32; 3]) {
        let kind = self.kind;
        let body = kind.trunk(true);
        let mut flight = kind.flight(Vec3::ZERO, 0.0, 1.0);
        (flight.phase, flight.beat, flight.bank) = (phase, work, bank);
        let pose = flight.pose();
        let bend = |p: Vec3, (bones, weights): Held| -> Vec3 {
            let mut sum = Vec3::ZERO;
            for (b, w) in bones.into_iter().zip(weights) {
                let (turn, start) = pose.joints[usize::from(b)];
                sum += (start + turn * (p * 0.001 - flight.rest[usize::from(b)])) * w * 1000.0;
            }
            sum
        };
        let lone = |b: u8| -> Held { ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]) };
        // Feet under the tail.
        for side in [1.0f32, -1.0] {
            shoe(
                &mut self.tris,
                kind.trailing_foot(&body, side, Fine::All),
                None,
            );
        }
        // Portrait triangles have positions but no bind weights. For the
        // drake estimate station from the depth of its extended neck.
        let neck = kind.fly.marks[0];
        let drake = (kind.who == foreplay_eyes::AnimalEye::Mallard)
            .then(|| (kind.held(true), neck / -body.slice(neck).at.z));
        let held = |p: Vec3| -> Held {
            if let Some((bind, scale)) = &drake {
                return bind(false, -p.z * scale);
            }
            let head = smooth(0.95 * neck, 0.30 * neck, -p.z);
            ([SKULL, TRUNK, 0, 0], [head, 1.0 - head, 0.0, 0.0])
        };
        for t in &mut self.tris {
            let tail = t.kind >= PLUME && self.feathers[usize::from(t.kind - PLUME)].kind == TAIL;
            for c in &mut t.c {
                let on = if tail { lone(RUDDER) } else { held(c.p) };
                let tip = bend(c.p + c.n, on);
                if t.kind >= PLUME {
                    let across = bend(c.p + c.colour, on);
                    c.colour = (across - bend(c.p, on)).normalize_or(Vec3::X);
                }
                c.p = bend(c.p, on);
                c.n = (tip - c.p).normalize_or(c.n);
            }
        }
        for i in 0..2 {
            let tip = bend(self.eye[i] + self.gaze[i], lone(SKULL));
            self.eye[i] = bend(self.eye[i], lone(SKULL));
            self.gaze[i] = (tip - self.eye[i]).normalize();
        }
        for side in [1.0f32, -1.0] {
            let w = Wing {
                arm: kind.arm,
                side,
            };
            for laid in kind.wing(side, false) {
                let mut f = laid.feather.clone();
                f.root = laid.root;
                let long = f.vane.long;
                let rows = (long / 4.0).clamp(7.0, 90.0) as usize;
                let x = laid.root.x;
                let far = f.kind == HAND_QUILL;
                let grid = laid.grid(&w, 8, rows);
                self.up
                    .push(top([0, 8, 9 * rows].map(|k| grid[k].0), Vec3::Y));
                let grid = grid
                    .into_iter()
                    .map(|(p, uv)| {
                        let on = if far {
                            w.quill(x, uv.y / long)
                        } else {
                            w.held(x)
                        };
                        Corner {
                            p: bend(p, on),
                            n: Vec3::ZERO,
                            colour: Vec3::ZERO,
                            uv,
                        }
                    })
                    .collect();
                quilt(
                    &mut self.tris,
                    grid,
                    8,
                    rows,
                    PLUME + self.feathers.len() as u16,
                );
                self.feathers.push(f);
            }
            let s = kind.arm.tips / 262.0;
            sheet(&mut self.tris, SKIN, 60, 200, |u, v| {
                let x = -22.0 * s + (kind.arm.tips + 18.0 * s) * v;
                let y = (2.0 * u - 1.0) * kind.arm.chord * 0.9 * (1.0 - 0.4 * v);
                let on = w.held(x);
                let p = bend(w.skin(x, y), on);
                let n = bend(w.skin(x, y) + w.out(x, y), on) - p;
                let mut c = corner(p, n.normalize_or(Vec3::Y), Vec3::NEG_ONE);
                // The number of a place that no trunk has.
                c.uv = vec2(1.0e4 + x, y);
                c
            });
        }
    }

    pub fn matter(&self, kind: u16, c: &Corner, front: bool, fine: f32) -> Option<Matter> {
        let k = self.kind;
        let make = |colour: Vec3, through: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            make(colour, Vec3::ZERO, rough, gloss, n)
        };
        if kind >= PLUME {
            let bank = ((c.uv.x + 0.5 * ASIDE) / ASIDE).floor();
            let i = usize::from(kind - PLUME) + bank as usize * BANK;
            let f = &self.feathers[i];
            let b = f.look(c.uv.x - bank * ASIDE, c.uv.y, fine)?;
            let mut below = front == self.up[i];
            if matches!(f.kind, LINING) {
                below = true;
            }
            let mut colour = k.tint(f, self.flying, b.u, b.v, below) * b.shade;
            let big = matches!(f.kind, QUILL | TERTIAL | TAIL | HAND_QUILL | ARM_QUILL);
            if b.shaft > 0.0 && big {
                let dark = colour.max_element() < 0.2;
                colour = colour.lerp(
                    if dark && k.fowl.is_some() {
                        vec3(0.012, 0.010, 0.010)
                    } else if dark {
                        vec3(0.05, 0.042, 0.038)
                    } else {
                        colour * 0.85
                    },
                    b.shaft,
                );
            }
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let (rough, gloss) = match f.kind {
                _ if big && k.fowl.is_some() && k.face.sheen > 0.5 => (0.36, 0.030),
                _ if big && k.fowl.is_some() => (0.62, 0.016),
                _ if big => (0.46, 0.036),
                MANTLE if k.fowl.is_some() && k.face.sheen > 0.5 => (0.36, 0.026),
                MANTLE if k.fowl.is_some() => (0.50, 0.012),
                COVERT | MANTLE | UPPER_COVERT => (0.58, 0.024),
                _ => (0.72 - 0.27 * k.face.sheen, 0.012 + 0.026 * k.face.sheen),
            };
            let film = k.fowl.map(|fowl| fowl.sheen).or(k.face.film).map_or(Vec2::ZERO, |film| {
                film(k.spot(f, self.flying, b.u, b.v, below)) * vec2(1.0, b.shade)
            });
            // What shines in colours is smooth, and dark where the light misses.
            let rough = if f.kind == MANTLE && film.y > 0.03 { 0.30 } else { rough };
            return make(colour, colour * 0.42, rough, gloss, n).map(|m| Matter { film, ..m });
        }
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                plain(colour, rough, gloss, n)
            }
            BARB => make(c.colour, c.colour * 0.5, 0.6 - 0.2 * k.face.sheen, 0.012 + 0.018 * k.face.sheen, c.n),
            SKIN if c.colour.min_element() > 0.0 && c.uv.y > 0.0 => None,
            SKIN if c.colour.min_element() > 0.0 => {
                let q = c.p * 3.4;
                let fine = noise(vec2(q.z, q.y)) + 0.6 * noise(vec2(q.z, q.y) * 2.6 + 3.0);
                make(
                    c.colour * (1.0 + 0.08 * fine),
                    c.colour * 0.30,
                    0.46,
                    0.034 * smooth(0.004, 0.05, c.colour.max_element()),
                    (c.n + vec3(noise(vec2(q.y, q.z) + 7.0), fine, -fine) * 0.07).normalize(),
                )
            }
            SKIN => {
                let q = c.uv;
                let mut f = foreplay_fauna::seabird::plume(
                    vec2(q.x.min(5.0e3), q.y),
                    DOWNY,
                    foreplay_fauna::seabird::vane(1.0, 1.0, 0.0),
                    [0.0; 2],
                    1,
                );
                if q.x > 9.0e3 {
                    f.kind = if q.y < 0.0 { LINING } else { UPPER_COVERT };
                    f.root.x = q.x - 1.0e4;
                }
                plain(
                    k.tint(&f, self.flying, 0.5, 0.3, q.y < 0.0)
                        * if q.x > 9.0e3 || k.flipper.is_some() { 0.95 } else { 0.6 },
                    0.8,
                    0.008,
                    c.n,
                )
            }
            LID => {
                if c.uv.x > 9.0 {
                    let q = c.p * 60.0;
                    if noise(vec2(q.z, q.y)) + noise(vec2(q.y, q.z + 31.0)) > 0.94 {
                        return None;
                    }
                }
                let wet = smooth(0.24, 0.10, c.uv.y);
                let fine = noise(vec2(c.uv.x * 420.0, c.uv.y * 9.0));
                make(
                    c.colour * (1.0 + 0.10 * fine),
                    c.colour * 0.25,
                    0.42 - 0.34 * wet,
                    0.032,
                    (c.n + vec3(fine, -fine, fine) * 0.05 * (1.0 - wet)).normalize(),
                )
            }
            UPPER | LOWER => {
                let p = c.colour;
                if (k.face.through)(p) > -0.45 {
                    return None;
                }
                let upper = kind == UPPER;
                let colour = (k.bill.horn)(p, c.uv.x, upper);
                // Lines of growth, fine scratches, and worn spots that shine less.
                let run =
                    noise(vec2(p.y * 6.0, p.z * 0.35)) + 0.5 * noise(vec2(p.y * 15.0, p.z * 1.1));
                let run = run * (0.12 + 0.88 * k.bill.wear);
                let grow = noise(vec2(p.z * 3.2 + 0.8 * p.y, p.y * 0.35));
                let dent = noise(vec2(p.y, p.z) * 0.9 + 4.0);
                let worn = smooth(0.1, 0.8, noise(vec2(p.z * 0.4, p.y * 0.8 + 9.0)));
                let n = c.n
                    + vec3(
                        run * 0.022,
                        run * 0.034 + dent * 0.020,
                        dent * 0.020 + grow * 0.030,
                    );
                make(
                    colour * (1.0 + 0.05 * run + 0.03 * grow),
                    colour * k.bill.clear,
                    0.40 + 0.14 * worn + 0.04 * dent,
                    // Nothing shines out of a nostril.
                    0.042 * smooth(0.002, 0.008, colour.max_element()),
                    n.normalize(),
                )
            }
            LEG | WEB => {
                let q = c.uv / k.legs.thick * 5.0;
                let fine = noise(q * 3.1) + 0.6 * noise(q * 7.3 + 4.0);
                let leather = kind == WEB;
                make(
                    c.colour * (1.0 + 0.09 * fine),
                    c.colour * if leather { 0.75 } else { 0.30 },
                    0.43 + 0.05 * fine,
                    0.040,
                    (c.n + vec3(noise(q * 4.7 + 2.0), fine, -fine) * 0.055).normalize(),
                )
            }
            CLAW => {
                let q = c.uv / k.legs.thick * 5.0;
                let run = noise(vec2(q.x * 0.5, q.y * 6.0));
                make(
                    c.colour,
                    c.colour * 0.4,
                    0.30 + 0.06 * run,
                    0.045,
                    (c.n + vec3(run, 0.0, -run) * 0.05).normalize(),
                )
            }
            FLAP => {
                let q = c.uv;
                let fine = noise(q * 2.6) + 0.6 * noise(q * 6.1 + 3.0);
                make(
                    c.colour * (1.0 + 0.06 * fine),
                    c.colour * vec3(0.55, 0.35, 0.35),
                    0.36,
                    0.036,
                    (c.n + vec3(noise(q * 3.3 + 7.0), fine, -fine) * 0.06).normalize(),
                )
            }
            LAND if k.fowl.is_some() => Some(crate::yard::look(c.p, c.n)),
            LAND => Some(crate::penguin::look(k.who, c.p, c.n)),
            WOOD => plain(self.wood(c), 0.86, 0.018, {
                let q = vec2(c.uv.x * 900.0, c.p.y * 0.05);
                let g = noise(q) + 0.6 * noise(q * vec2(2.7, 2.0));
                (c.n + vec3(-c.n.z, 0.0, c.n.x) * g * 0.35).normalize()
            }),
            _ => {
                let i = usize::from(kind / 32);
                let n = self.gaze[i];
                let [x, y] = gazing(n);
                let own = |d: Vec3| vec3(d.dot(x), d.dot(y), d.dot(n));
                let p = own(c.p - self.eye[i]) * self.sight.shape.globe_radius / k.ball;
                let colour = self.sight.look(i, p, own((c.p - self.from).normalize()));
                plain(colour, 0.03, 0.028, c.n)
            }
        }
    }

    /// Silver-grey wood, whitewashed by generations of birds.
    fn wood(&self, c: &Corner) -> Vec3 {
        let foot = self.kind.legs.foot;
        let a = c.uv.x * TAU;
        let down = (foot.y - c.p.y).max(0.0);
        let side = c.uv.y > 0.4;
        let q = if side {
            vec2(a * 60.0, down * 0.03)
        } else {
            vec2(c.p.x, c.p.z) * 0.10
        };
        let grain = noise(q) + 0.5 * noise(q * vec2(2.6, 2.0));
        let base = vec3(0.23, 0.205, 0.175).lerp(vec3(0.40, 0.375, 0.34), smooth(-0.8, 1.0, grain));
        let split = splits(a, if side { down } else { 0.0 })
            * if side {
                1.0
            } else {
                smooth(0.25, 0.9, c.uv.y / 0.4)
            };
        let base = base * (1.0 - 0.85 * split);
        let run = noise(vec2(a * 7.0, 3.0)) + 0.45 * noise(vec2(a * 23.0, down * 0.008));
        let wash = if side {
            smooth(0.0, 0.35, run - down / 420.0 + 0.10)
        } else {
            let p = vec2(c.p.x, c.p.z);
            smooth(0.05, 0.35, noise(p * 0.017 + 5.0) + 0.5 * noise(p * 0.06))
        };
        base.lerp(vec3(0.70, 0.69, 0.64) * (0.9 + 0.1 * grain), 0.80 * wash)
    }
}

/// The sea behind it, out of focus: swell in rows, the white of surf, and the
/// sun in discs of the lens.
fn surf(ahead: Vec3) -> impl Fn(Vec3) -> Vec3 + Sync {
    let right = ahead.cross(Vec3::Y).normalize();
    let up = right.cross(ahead);
    let mut r = Rng(41);
    let glints: Vec<[f32; 4]> = (0..26)
        .map(|_| {
            let y = 0.02 + 0.10 * r.next();
            [
                0.75 * (r.next() - 0.5),
                y,
                0.0045 + 0.0035 * r.next(),
                r.next(),
            ]
        })
        .collect();
    move |d: Vec3| {
        let z = d.dot(ahead).max(0.05);
        let (x, y) = (d.dot(right) / z, d.dot(up) / z);
        // Lines of swell come closer together towards the edge of the sea.
        let far = 1.0 / (0.175 - y).max(0.012);
        let q = vec2(x * far * 0.9, far * 2.3);
        let swell = noise(q * vec2(0.5, 1.0)) + 0.5 * noise(q * vec2(1.4, 2.3) + 9.0);
        let deep =
            vec3(0.018, 0.064, 0.092).lerp(vec3(0.062, 0.150, 0.185), smooth(-0.8, 0.9, swell));
        let deep = deep.lerp(vec3(0.19, 0.29, 0.35), 0.75 * smooth(-0.10, 0.15, y));
        let band = noise(vec2(
            x * 2.2 + 3.0,
            far * 0.62 + 0.5 * noise(vec2(x * 5.0, 4.0)),
        ));
        let torn = noise(q * vec2(1.6, 1.4) + 30.0) + 0.6 * noise(q * vec2(4.1, 3.0));
        let foam = smooth(0.42, 0.85, band + 0.30 * torn);
        let mut c = deep.lerp(vec3(0.66, 0.72, 0.74), 0.72 * foam);
        for [a, b, size, k] in &glints {
            let on = smooth(1.12, 0.88, vec2(x - a, y - b).length() / size);
            c += vec3(0.80, 0.84, 0.82) * 0.12 * k * k * on;
        }
        let sky = vec3(0.60, 0.70, 0.78).lerp(vec3(0.34, 0.51, 0.72), smooth(0.17, 0.5, y));
        c.lerp(sky, smooth(0.140, 0.172, y))
    }
}

/// Mountains behind it, out of focus: a far blue range, and firs on the slopes
/// before it.
fn range(ahead: Vec3) -> impl Fn(Vec3) -> Vec3 + Sync {
    let right = ahead.cross(Vec3::Y).normalize();
    let up = right.cross(ahead);
    move |d: Vec3| {
        let z = d.dot(ahead).max(0.05);
        let (x, y) = (d.dot(right) / z, d.dot(up) / z);
        let cloud = noise(vec2(x * 3.0, y * 9.0)) + 0.5 * noise(vec2(x * 7.0, y * 17.0) + 4.0);
        let mut c = vec3(0.66, 0.74, 0.82).lerp(vec3(0.30, 0.47, 0.70), smooth(0.05, 0.42, y));
        c = c.lerp(vec3(0.80, 0.82, 0.84), 0.55 * smooth(-0.2, 0.9, cloud));
        for (k, (high, tone, rough)) in [
            (0.115, vec3(0.330, 0.410, 0.500), 0.050),
            (0.045, vec3(0.165, 0.225, 0.260), 0.045),
            (-0.045, vec3(0.062, 0.092, 0.075), 0.040),
        ]
        .into_iter()
        .enumerate()
        {
            let at = x * (3.4 + 1.3 * k as f32) + 11.0 * k as f32;
            let top = high
                + rough * (noise(vec2(at, 2.0)) + 0.45 * noise(vec2(at * 2.7, 5.0)))
                + 0.006 * noise(vec2(at * 17.0, 8.0)) * k as f32;
            let light = noise(vec2(at * 2.4 + 9.0 * (top - y), (top - y) * 14.0));
            let snow = if k == 0 {
                smooth(0.075, 0.0, top - y) * smooth(-0.3, 0.3, light)
            } else {
                0.0
            };
            let hill = (tone * (1.0 + 0.22 * light)).lerp(vec3(0.72, 0.76, 0.80), 0.6 * snow);
            c = c.lerp(hill, smooth(-0.006, 0.006, top - y));
        }
        c
    }
}

/// Open air over the sea.
fn heaven(d: Vec3) -> Vec3 {
    let el = d.y / vec2(d.x, d.z).length().max(1.0e-3);
    let a = d.x.atan2(d.z);
    let haze = vec3(0.64, 0.73, 0.80);
    if el < 0.0 {
        let far = 1.0 / (0.012 - el);
        let q = vec2(a.sin(), a.cos()) * far * 5.0;
        // Swell from one side, wind waves over it.
        let run = q.dot(vec2(0.86, 0.50));
        let swell = (run * 0.55 + 1.8 * noise(q * 0.10)).sin() * 0.6
            + noise(q * 0.45)
            + 0.7 * noise(q * 1.1 + 5.0)
            + 0.4 * noise(q * 2.6);
        let calm = smooth(26.0, 6.0, far);
        let swell = swell * (0.25 + 0.75 * calm);
        let c = vec3(0.016, 0.062, 0.090).lerp(vec3(0.070, 0.165, 0.205), smooth(-1.2, 1.5, swell));
        let shine = (1.0 + el * 1.4).clamp(0.0, 1.0).powi(5);
        let lace = noise(q * 3.1) + 0.7 * noise(q * 6.7 + 3.0);
        let white = smooth(
            1.35,
            1.85,
            swell + 0.7 * noise(q * 0.23 + 40.0) + 0.35 * lace,
        );
        return c
            .lerp(haze * 0.82, 0.9 * shine)
            .lerp(Vec3::splat(0.70), 0.75 * white * calm);
    }
    let blue = haze.lerp(vec3(0.115, 0.27, 0.58), smooth(0.0, 0.85, el).powf(0.6));
    let p = vec2(a * 3.0, el * 9.0);
    let puff =
        noise(p) + 0.5 * noise(p * 2.2 + 7.0) + 0.25 * noise(p * 4.6) + 0.12 * noise(p * 9.7);
    blue.lerp(
        vec3(0.90, 0.90, 0.90),
        0.65 * smooth(0.15, 1.1, puff) * smooth(0.02, 0.15, el),
    )
}

pub fn picture(out: &str, what: &str, kind: &'static Kind, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let part = what.rsplit('-').next().unwrap_or("");
    let game = what.starts_with("game-");
    if matches!(what, "game-hen-lids" | "game-hen-bills") {
        return lids(out, w / 6, rays, part == "bills");
    }
    if what == "game-hen-film" {
        return film(out, (w, h), rays);
    }
    if game {
        return in_game(out, part, kind, (w, h), rays);
    }
    let beat = match part {
        "fly" => Some([0.24, 0.8, 0.22]),
        "glide" => Some([0.0, 0.0, 0.42]),
        "under" => Some([0.12, 0.35, -0.15]),
        _ => None,
    };
    let mut bird = Bird::new(
        kind,
        beat,
        match part {
            "muscles" => 1,
            "inside" | "bones" => 0,
            _ => 2,
        },
        part,
        &mut Rng(3),
    );
    println!("{} triangles", bird.tris.len());
    // Sizes go by the bird: its middle, and how long it is.
    let line = kind.shape(beat.is_some()).line;
    let tip = line[line.len() - 1];
    let nose = kind.tip(beat.is_some());
    let (long, feet) = (nose.z - tip[1], kind.legs.foot.y);
    let mid = vec3(
        0.0,
        0.5 * (line[2][0] + line[2][2] + feet),
        0.5 * (nose.z + tip[1]),
    );
    // The whole face, from the tip of the bill to the nape.
    let sight = kind.sees(beat.is_some());
    let face = nose.z - 2.0 * sight.y;
    let head = vec3(
        0.0,
        0.5 * (sight.x + 0.6 * nose.y),
        0.5 * nose.z + 0.8 * sight.y,
    );
    // One that stands up tall needs more room than its length.
    let (face, head) = if kind.fowl.is_some() {
        // With its comb and its wattles.
        (1.30 * face, head + vec3(0.0, 4.0, -2.0))
    } else {
        (face, head)
    };
    let long = long.max(0.95 * (line[2][0] + line[2][2] - feet));
    // A cock is as tall as its tail and as long.
    let (long, mid) = if kind.fowl.is_some() && matches!(part, "muscles" | "inside") {
        // Without its coat there is much less of it.
        (0.98 * long.max(-feet), vec3(0.0, 0.43 * feet, 0.42 * tip[1]))
    } else if kind.fowl.is_some() && beat.is_none() {
        let (mut low, mut high) = (nose, nose);
        for p in kind.train(false).iter().map(|one| one.way.at(one.feather.vane.long, 0.0)) {
            (low, high) = (low.min(p), high.max(p));
        }
        let top = high.y.max(line[0][0] + if kind.train(false).is_empty() { 18.0 } else { 75.0 }) + if kind.train(false).is_empty() { 4.0 } else { 12.0 };
        // One without a tail ends at its back.
        low.z = low.z.min(line[line.len() / 2][1] - line[line.len() / 2][2]);
        let all = vec3(0.0, 0.5 * (top + feet), 0.5 * (nose.z + low.z));
        ((nose.z - low.z).max(1.36 * (top - feet)), all)
    } else {
        (long, mid)
    };
    let span = kind.arm.tips + kind.hand[kind.hand.len() - 1];
    let (eye, to, view, open) = match part {
        "head" => (vec3(4.6, 0.40, 2.6) * face, head, 0.30, 1.1),
        "face" => (
            vec3(5.2, 0.35, 0.25) * face,
            vec3(
                0.0,
                0.62 * sight.x + 0.38 * nose.y,
                0.45 * nose.z + 0.75 * sight.y,
            ),
            0.24,
            0.6,
        ),
        "front" => (vec3(1.4, 0.55, 5.0) * face, head, 0.24, 0.8),
        "eye" | "wink" | "doze" | "asleep" => (
            vec3(5.0, 0.35, 0.8) * face,
            vec3(0.0, sight.x, sight.y + 0.7 * kind.open),
            9.5 * kind.open / (5.1 * face),
            0.25,
        ),
        "back" => (vec3(1.7, 0.75, -1.9) * long, mid, 0.50, 5.0),
        "past" => (vec3(2.9, 0.45, -1.9) * long, mid, 0.31, 5.0),
        "muscles" | "inside" => (vec3(3.4, 0.15, 0.7) * long, mid, 0.36, 3.0),
        "flank" => (vec3(3.6, 0.10, 0.0) * long, vec3(0.0, 0.33 * feet, 0.33 * tip[1]), 0.10, 5.0),
        "side" => (vec3(3.6, 0.10, 0.0) * long, mid, 0.31, 5.0),
        "toes" | "bones" => {
            let toe = kind.legs.toe;
            (
                vec3(4.4 * toe, 5.0 * toe, 7.4 * toe),
                kind.legs.foot + vec3(0.02 * toe, 0.10 * toe, 0.42 * toe),
                0.185,
                0.6,
            )
        }
        "feet" => {
            let (foot, toe) = (kind.legs.foot, kind.legs.toe);
            let high = kind.legs.hock.y - foot.y + 5.0 * kind.legs.thick;
            (
                vec3(5.2 * toe, 4.6 * toe, 7.6 * toe),
                foot * vec3(0.35, 1.0, 1.0) + vec3(0.0, 0.33 * high, 0.42 * toe),
                (1.5 * high).max(2.9 * toe) / (10.1 * toe),
                1.0,
            )
        }
        "swim" | "turn" | "slide" => {
            let mid = vec3(
                0.0,
                if part == "slide" { 0.80 } else { 1.0 } * feet,
                0.12 * long,
            );
            let from = match part {
                "swim" => vec3(2.9, 0.55, 2.0),
                "turn" => vec3(1.6, -1.6, 2.6),
                _ => vec3(3.1, 0.75, 2.0),
            };
            (from * long, mid, 0.38, 3.0)
        }
        "fly" => (
            vec3(3.3, 0.55, 2.7) * span,
            vec3(0.0, 40.0, mid.z),
            0.36,
            6.0,
        ),
        "glide" => (
            vec3(1.9, 1.5, 3.4) * span,
            vec3(0.0, 20.0, -0.36 * long),
            0.36,
            6.0,
        ),
        "under" => (
            vec3(1.5, -2.8, 2.6) * span,
            vec3(0.0, 0.0, -0.36 * long),
            0.42,
            6.0,
        ),
        _ => (vec3(2.7, 0.22, 1.75) * long, mid, 0.40, 7.0),
    };
    let view = if kind.fowl.is_some() && beat.is_none() && matches!(part, "side" | "rooster" | "back" | "past") { 0.74 * view } else { view };
    let (eye, ahead) = (to + eye, -eye.normalize());
    let sea = surf(ahead);
    let hills = range(ahead);
    let backdrop = |d: Vec3| {
        if beat.is_some() {
            heaven(d)
        } else if matches!(part, "swim" | "turn") {
            crate::penguin::deep(d)
        } else if kind.fowl.is_some() {
            crate::yard::behind(d)
        } else if kind.flipper.is_some() {
            crate::penguin::behind(kind.who, d)
        } else if ["American goldfinch", "golden eagle", "red-tailed hawk", "sandhill crane", "greater roadrunner", "mallard drake", "greylag goose", "wild turkey", "turkey vulture", "white-backed vulture"].contains(&kind.name) {
            hills(d)
        } else {
            sea(d)
        }
    };
    let wet = kind.flipper.is_some() && matches!(part, "swim" | "turn");
    let sky = |d: Vec3| {
        if wet {
            return crate::penguin::deep(d) * 1.6;
        }
        vec3(0.16, 0.24, 0.28).lerp(vec3(0.60, 0.76, 1.0), smooth(-0.2, 0.5, d.y)) * 0.92
    };
    let sun = if wet {
        // From above, blue and soft after some metres of water.
        (
            vec3(0.30, 0.93, 0.20),
            vec3(1.5, 2.5, 2.7) * PI * 0.50,
            0.12,
        )
    } else {
        // `SUN=x,y,z`: from where it shines on the photograph.
        let said = std::env::var("SUN").ok().map(|s| {
            let n: Vec<f32> = s.split(',').map(|v| v.parse().expect("SUN is three numbers")).collect();
            vec3(n[0], n[1], n[2]).normalize()
        });
        (
            said.unwrap_or(vec3(0.62, 0.78, 0.50)),
            vec3(3.4, 3.05, 2.5) * PI * 0.62,
            0.02,
        )
    };
    bird.from = eye;
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, front: bool, fine: f32| bird.matter(k, c, front, fine);
    let mut scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let from = (eye - to).normalize();
    scene.cloud = Some(((from + Vec3::Y * 1.0).normalize(), 14.0));
    let lens = Lens {
        eye,
        to,
        view,
        open: open * long / 500.0,
        focus: (to - eye).length()
            - if matches!(part, "head" | "face" | "eye" | "front" | "wink" | "doze" | "asleep") {
                0.6 * kind.open + 0.5 * kind.bill.wide[0][1]
            } else {
                0.05 * long
            },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// The eyes of all the birds that get their lids from [`Body::with_face`]: open,
/// with the third lid half over them, and asleep. Two kinds to a row. Or their
/// bills from the side, shut, half and wide open.
///
/// [`Body::with_face`]: foreplay_fauna::Body::with_face
fn lids(out: &str, w: usize, rays: usize, bills: bool) {
    use foreplay_fauna::{Effort, Pose, condor, crow, flamingo, hummingbird, macaw, ostrich, toucan, wink::Wink};
    let all = [
        ("own emperor", penguin::EMPEROR.standing()),
        ("own king", penguin::KING.standing()),
        ("own african", penguin::AFRICAN.standing()),
        ("own gull", gull::WESTERN.standing()),
        ("crow", crow::stand()),
        ("macaw", macaw::grow()),
        ("toucan", toucan::grow()),
        ("flamingo", flamingo::grow()),
        ("condor", condor::grow()),
        ("hummingbird", hummingbird::grow(hummingbird::Kind::Ruby)),
        ("ostrich", ostrich::grow()),
        ("owl", foreplay_fauna::owl::grow()),
    ];
    let kinds = [&penguin::EMPEROR, &penguin::KING, &penguin::AFRICAN, &gull::WESTERN];
    let rows = all.len().div_ceil(2);
    let mut sheet = vec![Vec3::ZERO; 6 * w * rows * w];
    let sky = |d: Vec3| vec3(0.42, 0.55, 0.78) * (0.7 + 0.3 * d.y) * 0.9;
    for (i, (name, body)) in all.into_iter().enumerate() {
        let bones = body.rest.len();
        println!("{name}: {bones} bones, {} eyes", body.eyes.len());
        let own = name.starts_with("own");
        let body = if own { body } else { body.with_face() };
        let eye = &body.eyes[0];
        for (j, shut) in [[0.0; 3], [0.55, 0.0, 0.12], [0.0, 1.0, 0.52]].into_iter().enumerate() {
            let mut wink = Wink::default();
            wink.shut = shut;
            let mut pose = Pose {
                joints: body.rest[..bones].iter().map(|&p| (Quat::IDENTITY, p)).collect(),
                stream: Vec3::ZERO,
                effort: Effort::default(),
            }
            .with_face(&body, &wink, [0.0, 0.5, 1.0][j]);
            if own {
                // Bodies on their feet have a bone for each lid, the last six.
                for (k, one) in pose.joints[bones - 6..].iter_mut().enumerate() {
                    let gaze = body.eyes[k / 3].gaze;
                    one.0 = kinds[i].socket((Vec3::ZERO, gaze)).winked(k % 3, shut[k % 3]);
                }
                pose.joints[bones - 7].0 = Quat::from_rotation_x([0.0, 0.2, 0.4][j]);
            }
            let posed = body.posed(&pose);
            // In units of its ball, or of its head, so that every bird is as large.
            let tip = body.vertices.iter().filter(|v| usize::from(v.bones[0]) == eye.bone).map(|v| v.pos).max_by(|a, b| a.z.total_cmp(&b.z)).unwrap_or(eye.at);
            let (mid, size) = if bills {
                (eye.at.with_x(0.0).lerp(tip, 0.45), 0.25 * eye.at.distance(tip))
            } else {
                (eye.at, eye.radius)
            };
            let place = |p: Vec3| (p - mid) / size;
            let tris: Vec<Tri> = body
                .indices
                .chunks_exact(3)
                .map(|t| Tri {
                    c: [t[0], t[1], t[2]].map(|k| Corner {
                        p: place(posed[k as usize].0),
                        n: posed[k as usize].1,
                        colour: body.vertices[k as usize].colour,
                        uv: vec2(body.vertices[k as usize].rough, 0.0),
                    }),
                    kind: 1,
                })
                .filter(|t| t.c.iter().any(|c| c.p.length() < 9.0))
                .collect();
            let matter = |_: u16, c: &Corner, _: bool, _: f32| {
                Some(Matter { colour: c.colour, through: Vec3::ZERO, rough: c.uv.x, gloss: 0.03, n: c.n, film: Vec2::ZERO })
            };
            let sun = ((eye.gaze + vec3(0.3, 1.0, 0.5)).normalize(), vec3(3.5, 3.1, 2.6) * PI * 0.5, 0.03);
            let scene = Scene::new(tris, &matter, &sky, &sky, sun);
            let to = if bills { vec3(1.0, 0.12, 0.45) } else { eye.gaze + vec3(0.0, 0.1, 0.25) }.normalize();
            let lens = Lens { eye: to * 30.0, to: Vec3::ZERO, view: 0.20, open: 0.0, focus: 30.0 };
            for (k, c) in scene.picture(&lens, (w, w), rays).into_iter().enumerate() {
                sheet[(i / 2 * w + k / w) * 6 * w + (i % 2 * 3 + j) * w + k % w] = c;
            }
        }
    }
    save(out, &sheet, 6 * w, 0.62);
}

/// A yard for fifteen seconds, in the bodies that games get: a hen comes with
/// her chicks, scratches and picks, and the rooster crows. One picture for each
/// twenty-fourth of a second, to `OUT` with its number for the `#`; `START` and
/// `END` name the first and the one after the last.
fn film(out: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::{chick::CHICK, fowl::COCK, hen::HEN};
    let env = |k: &str, or: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
    let (from, to) = (env("START", 0), env("END", 360));
    let mut land = Vec::new();
    let high = crate::yard::land(&mut land, [2, 1], Vec3::ZERO, 9000.0);
    for c in land.iter_mut().flat_map(|t| &mut t.c) {
        c.p *= 0.001;
    }
    let ground = |p: Vec3| high(p * 1000.0) * 0.001;
    let bodies = [COCK.standing(), HEN.standing(), CHICK.standing()];
    let winged = [&COCK, &HEN].map(|k| [[true, false], [false, true], [true; 2]].map(|o| k.winged(o)));
    let mut cock = Perch::new(&COCK, vec3(0.60, 0.0, -0.50), -1.15, 0.0);
    let mut hen = Perch::new(&HEN, vec3(-0.85, 0.0, -0.10), 1.45, 0.0);
    let mut brood: Vec<_> = (0..6)
        .map(|i| {
            let at = vec3(-1.08 - 0.13 * (i / 2) as f32, 0.0, 0.16 * (i % 2) as f32 - 0.12);
            Perch::new(&CHICK, at, 1.2 + 0.2 * i as f32, 0.31 * i as f32)
        })
        .collect();
    hen.pace = 0.34;
    cock.pace = 0.3;
    hen.goal = Some(vec3(0.02, 0.0, 0.10));
    let sky = |d: Vec3| vec3(0.42, 0.55, 0.78) * (0.7 + 0.3 * d.y) * 0.9;
    let sun = (vec3(0.45, 0.80, 0.75), vec3(3.5, 3.1, 2.6) * PI * 0.5, 0.03);
    let matter = |kind: u16, c: &Corner, _: bool, _: f32| {
        Some(if kind == 2 {
            crate::yard::look(c.p * 1000.0, c.n)
        } else {
            Matter {
                colour: c.colour,
                through: Vec3::ZERO,
                rough: if kind == 1 { 0.8 } else { c.uv.x },
                gloss: 0.03,
                n: c.n,
                film: Vec2::ZERO,
            }
        })
    };
    // Its seam lies behind the camera.
    let behind = |d: Vec3| crate::yard::behind(d * vec3(1.0, 1.0, -1.0));
    let mut scene = Scene::new(land, &matter, &sky, &behind, sun);
    let lens = Lens {
        eye: vec3(0.24, 0.46, 3.4),
        to: vec3(0.17, 0.24, 0.0),
        view: 0.29,
        open: 0.004,
        focus: 3.3,
    };
    // The empty yard is drawn once; then only where birds and their shadows are.
    let empty = scene.picture(&lens, (w, h), 3 * rays);
    let (ahead, right, up) = lens.axes();
    let pixel = |p: Vec3| {
        let d = p - lens.eye;
        let q = vec2(d.dot(right), -d.dot(up)) / (d.dot(ahead) * lens.view);
        (0.5 * w as f32 + q.x * h as f32, 0.5 * h as f32 + q.y * h as f32)
    };
    let mut luck = Rng(5);
    for i in 0..to {
        let t = i as f32 / 24.0;
        for k in 0..4 {
            let now = |at: f32| i == (at * 24.0) as usize && k == 0;
            if now(3.4) {
                hen.act(Some(Habit::Scratch));
            }
            if now(5.9) {
                hen.pick(2);
            }
            if now(8.0) {
                hen.act(Some(Habit::Stretch));
                // The side that is seen.
                hen.left = false;
            }
            if now(11.4) {
                hen.act(Some(Habit::Bathe));
                hen.left = false;
            }
            // He claps his wings before he crows.
            if now(0.4) {
                cock.act(Some(Habit::Flap));
            }
            if now(2.9) {
                cock.act(Some(Habit::Crow));
            }
            if now(8.6) {
                cock.act(Some(Habit::Preen));
            }
            for one in &mut brood {
                one.follow(&hen);
                if t > 5.0 && one.goal.is_none() && !one.picking() && one.doing().is_none() && luck.next() < 0.006 {
                    if luck.next() < 0.7 {
                        one.pick(2);
                    } else {
                        one.act(Some(Habit::Scratch));
                    }
                }
            }
            for one in brood.iter_mut().chain([&mut hen, &mut cock]) {
                one.step(1.0 / 96.0, ground, |_| -9.0);
            }
        }
        if i < from {
            continue;
        }
        let mut parts = Vec::new();
        let worn = |k: usize, one: &Perch| if one.opens() != [false; 2] { &winged[k][which(one)] } else { &bodies[k] };
        for (body, one) in [(worn(0, &cock), &cock), (worn(1, &hen), &hen)].into_iter().chain(brood.iter().map(|c| (&bodies[2], c))) {
            let posed = body.posed(&if one.opens() != [false; 2] { one.pose_winged() } else { one.pose() });
            parts.push(
                body.indices
                    .chunks_exact(3)
                    .map(|t| Tri {
                        c: [t[0], t[1], t[2]].map(|k| Corner {
                            p: posed[k as usize].0,
                            n: posed[k as usize].1,
                            colour: body.vertices[k as usize].colour,
                            uv: vec2(body.vertices[k as usize].rough, 0.0),
                        }),
                        kind: 0,
                    })
                    .collect(),
            );
        }
        let mut drawn = vec![false; w * h];
        let cell = (w / 160).max(1);
        for p in parts.iter().flatten().flat_map(|t: &Tri| t.c.map(|c| c.p)) {
            let falls = |low: f32| p - sun.0 * ((p.y - low) / sun.0.y);
            for q in [p, falls(ground(falls(0.0)))] {
                let (x, y) = pixel(q);
                let (x, y) = (x as isize / cell as isize, y as isize / cell as isize);
                if drawn.get((y.max(0) as usize * w + x.max(0) as usize) * cell) == Some(&true) {
                    continue;
                }
                for b in (y - 2) * cell as isize..(y + 3) * cell as isize {
                    for a in (x - 2) * cell as isize..(x + 3) * cell as isize {
                        if (0..w as isize).contains(&a) && (0..h as isize).contains(&b) {
                            drawn[b as usize * w + a as usize] = true;
                        }
                    }
                }
            }
        }
        scene.only = Some((drawn, empty.clone()));
        scene.change(parts);
        save(&out.replace('#', &format!("{i:04}")), &scene.picture(&lens, (w, h), rays), w, 0.62);
    }
}

/// Which of its bodies with a wing open it wears: left, right, both.
fn which(one: &Perch) -> usize {
    match one.opens() {
        [true, false] => 0,
        [false, true] => 1,
        _ => 2,
    }
}

/// Moments of what a fowl does on the spot, seconds in, and how it is turned.
const WAYS: [(Habit, f32, f32); 12] = [
    (Habit::Scratch, 0.12, 1.4),
    (Habit::Scratch, 0.20, 1.4),
    (Habit::Scratch, 0.52, 1.4),
    (Habit::Scratch, 2.10, 1.4),
    (Habit::Crow, 0.55, 1.4),
    (Habit::Crow, 1.55, 1.4),
    (Habit::Crow, 1.55, 0.6),
    (Habit::Preen, 2.6, 0.5),
    (Habit::Preen, 3.4, 1.4),
    (Habit::Sit, 4.0, 1.4),
    (Habit::Sleep, 6.0, 1.4),
    (Habit::Sleep, 6.0, 0.5),
];

/// And twelve with its wings, its throat and the dust.
const ARTS: [(Habit, f32, f32); 12] = [
    (Habit::Drink, 0.5, 1.4),
    (Habit::Drink, 1.6, 1.4),
    (Habit::Stretch, 1.6, 1.4),
    (Habit::Stretch, 1.6, 2.6),
    (Habit::Flap, 0.30, 0.5),
    (Habit::Flap, 0.92, 0.5),
    (Habit::Flap, 0.98, 0.5),
    (Habit::Flap, 1.05, 1.4),
    (Habit::Flap, 1.12, 3.0),
    (Habit::Bathe, 4.7, 1.4),
    (Habit::Bathe, 5.6, 0.5),
    (Habit::Bathe, 12.8, 1.4),
];

/// What a game gets, near and far.
fn in_game(out: &str, part: &str, kind: &'static Kind, (w, h): (usize, usize), rays: usize) {
    let mut tris = Vec::new();
    let far = part == "far";
    let (flying, standing) = if far {
        (kind.grow_far(), kind.standing_far())
    } else {
        (kind.grow(), kind.standing())
    };
    for (name, b) in [("flying", &flying), ("standing", &standing)] {
        println!("{name}: {} triangles", b.indices.len() / 3);
    }
    let size = (kind.arm.tips + kind.hand[kind.hand.len() - 1]) * 0.001;
    let mut add = |body: &foreplay_fauna::Body, pose: &foreplay_fauna::Pose| {
        let posed = body.posed(pose);
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| Corner {
                p: posed[k as usize].0,
                n: posed[k as usize].1,
                colour: body.vertices[k as usize].colour,
                uv: vec2(body.vertices[k as usize].rough, 0.0),
            });
            tris.push(Tri { c, kind: 1 });
        }
    };
    let penguin = kind.flipper.is_some();
    // What it does on the spot, twelve moments: a scratch from the first foot
    // to the look, a crow, a preen, sitting, asleep.
    let ways = matches!(part, "ways" | "arts");
    let winged = if part == "arts" { [[true, false], [false, true], [true; 2]].map(|o| kind.winged(o)) } else { Default::default() };
    for i in 0..if ways { WAYS.len() } else { 0 } {
        let (habit, t, yaw) = if part == "arts" { ARTS[i] } else { WAYS[i] };
        let cell = -0.0014 * kind.legs.foot.y;
        let at = vec3((i % 4) as f32, -((i / 4) as f32), 0.0) * cell;
        let mut one = Perch::new(kind, at, yaw, 0.0);
        one.pace = 0.35;
        one.act(Some(habit));
        for _ in 0..(t * 60.0) as usize {
            one.step(1.0 / 60.0, |_| at.y, |_| at.y - 9.0);
        }
        if one.opens() != [false; 2] {
            add(&winged[which(&one)], &one.pose_winged());
        } else {
            add(&standing, &one.pose());
        }
        println!("{habit:?} {t}: moved {:.3} m, height {:.3}", one.at.distance(at), one.at.y - at.y);
    }
    let tall = -0.0011 * kind.legs.foot.y;
    for i in 0..if penguin { 12 } else { 0 } {
        let mut one = crate::penguin::moment(kind, i, if part == "swim" { 1 } else { 0 });
        one.at += vec3((i % 4) as f32 * 1.12, -1.25 * (i / 4) as f32, 0.0) * tall;
        if !matches!(part, "face" | "feet") {
            add(&standing, &one.pose());
        }
    }
    // Its strokes: eight moments of one under water, four afloat.
    if part == "swim" && !penguin {
        for i in 0..12 {
            let deep = i < 8;
            let at = vec3((i % 4) as f32 * 1.05, -0.62 * (i / 4) as f32, 0.0) * size;
            let mut bird = Perch::new(kind, at, 1.35, 0.0);
            for _ in 0..90 {
                if deep {
                    bird.swim(1.0 / 60.0, bird.at + vec3(6.0, 0.0, 1.3), 1.4);
                } else {
                    bird.goal = Some(bird.at + vec3(5.0, 0.0, 1.1));
                    bird.step(1.0 / 60.0, |_| at.y - 9.0, |_| at.y);
                }
            }
            bird.phase = if deep {
                i as f32 / 8.0
            } else {
                (i - 8) as f32 / 4.0
            };
            bird.at = at;
            add(&standing, &bird.pose());
        }
    }
    let close = matches!(part, "face" | "feet");
    if close && penguin {
        let bird = crate::penguin::moment(kind, 0, 2);
        add(&standing, &bird.pose());
    } else if close {
        let bird = Perch::new(kind, Vec3::ZERO, 0.0, 0.0);
        add(&standing, &bird.pose());
    }
    // In the air: gliding, three moments of a beat, bent to fall, laid back.
    let all = part != "swim" && !close && !penguin && !ways;
    for i in 0..if all { 6 } else { 0 } {
        let mut bird = kind.flight(Vec3::ZERO, 0.0, 1.0);
        let row = (i / 3) as f32;
        bird.at = vec3((i % 3) as f32 * 2.15, -1.2 * row, 0.0) * size;
        (bird.beat, bird.phase) = (
            if matches!(i, 1..4) { 1.0 } else { 0.0 },
            0.23 * i as f32 - 0.21,
        );
        if i > 3 {
            (bird.tuck, bird.pitch) = ([0.55, 1.0][i - 4], -1.1);
        }
        add(&flying, &bird.pose());
    }
    // And with its wings shut: on its feet, pecking, afloat, under water.
    let row = -2.35 * size;
    for i in 0..if all { 5 } else { 0 } {
        let at = vec3((i as f32 * 1.05) * size, row, 0.0);
        let mut bird = Perch::new(kind, at, 1.0, 0.0);
        let sea = if i == 3 { row } else { row - 9.0 };
        if i == 1 {
            bird.goal = Some(at + vec3(5.0, 0.0, 3.0));
        }
        if i == 2 {
            bird.pick(1);
        }
        for _ in 0..[60, 75, 26, 300, 0][i] {
            bird.step(
                1.0 / 60.0,
                |_| if i == 3 { row - 9.0 } else { row },
                |_| sea,
            );
        }
        bird.at = at;
        for _ in 0..if i == 4 { 50 } else { 0 } {
            bird.swim(1.0 / 60.0, at + vec3(6.0, -3.0, 3.0), 1.4);
        }
        if i == 4 {
            bird.at = at + Vec3::Y * 0.12 * size;
        }
        add(&standing, &bird.pose());
    }
    let to = vec3(2.15, -1.25, 0.0) * size;
    let sky = |d: Vec3| vec3(0.42, 0.55, 0.78) * (0.7 + 0.3 * d.y) * 0.9;
    let sun = (vec3(0.5, 0.75, 0.75), vec3(3.5, 3.1, 2.6) * PI * 0.5, 0.03);
    let matter = |_: u16, c: &Corner, _: bool, _: f32| {
        Some(Matter {
            colour: c.colour,
            through: Vec3::ZERO,
            rough: c.uv.x,
            gloss: 0.03,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let (to, eye, view) = match part {
        "ways" | "arts" => {
            let to = vec3(1.5, -0.70, 0.0) * -0.0014 * kind.legs.foot.y;
            (to, to + vec3(0.0, 1.2, 12.0) * -0.0014 * kind.legs.foot.y, 0.36)
        }
        "swim" | "side" | "far" if penguin => {
            let to = vec3(1.7, -0.80, 0.0) * tall;
            (to, to + vec3(1.0, 1.4, 12.0) * tall, 0.40)
        }
        "swim" => {
            let to = vec3(1.6, -0.55, 0.0) * size;
            (to, to + vec3(0.5, 0.6, 9.0) * size, 0.50)
        }
        "face" => {
            // The bird stands on its feet; the tables count from its bill.
            let base = kind.legs.foot.with_x(0.0);
            let [y, z] = kind.sees(false).to_array();
            let to = (vec3(
                0.0,
                y * 0.5 + 0.25 * kind.tip(false).y,
                0.5 * z + 0.4 * kind.tip(false).z,
            ) - base)
                * 0.001;
            let far = kind.tip(false).z - 2.0 * z;
            (to, to + vec3(4.6, 0.4, 2.2) * far * 0.001, 0.26)
        }
        "feet" => {
            let toe = kind.legs.toe * 0.001;
            let to = vec3(0.0, 0.15, 0.40) * toe;
            (to, to + vec3(5.2, 4.6, 7.6) * toe, 0.27)
        }
        _ => (to, to + vec3(2.0, 2.2, 9.0) * size, 0.45),
    };
    let lens = Lens {
        eye,
        to,
        view,
        open: 0.0,
        focus: 5.0,
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}
