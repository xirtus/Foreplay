//! The birds of the sea in the light over it, in millimetres: on an old
//! piling before the surf, and in the air. They look along +z, their left is
//! +x. All shapes come from their [`Kind`].

use crate::down::{BARB, fluff};
use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw::{noise, quilt, top, tube};
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{corner, save, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{EyeAnatomy, IrisMaps, ScleraMaps};
use foreplay_fauna::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use foreplay_fauna::seabird::{COVERT, DOWNY, Kind, MANTLE, QUILL, TAIL, TERTIAL, THIGH};
use foreplay_fauna::seabird_life::Perch;
use foreplay_fauna::wing::{Held, RUDDER, SKULL, TRUNK, Wing};
use foreplay_fauna::{Feather3, Loft, cormorant, frigatebird, gull, pelican, tern};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const UPPER: u16 = 2;
const LOWER: u16 = 3;
const EYE: u16 = 5;
const LEG: u16 = 6;
const CLAW: u16 = 7;
const WOOD: u16 = 8;
const LID: u16 = 9;
const WEB: u16 = 11;
const PLUME: u16 = 64;

/// The bird a picture asks for.
pub fn called(what: &str) -> Option<&'static Kind> {
    let who = what.trim_start_matches("game-");
    [
        ("gull", &gull::WESTERN),
        ("pelican", &pelican::CALIFORNIAN),
        ("cormorant", &cormorant::DOUBLE_CRESTED),
        ("tern", &tern::ELEGANT),
        ("frigatebird", &frigatebird::MAGNIFICENT),
    ]
    .into_iter()
    .find_map(|(name, kind)| who.starts_with(name).then_some(kind))
}

/// One of our own eyes: ball, clear front, grown iris and white.
struct Sight {
    shape: EyeAnatomy,
    iris: [IrisMaps; 2],
    white: ScleraMaps,
    dye: Vec3,
}

impl Sight {
    fn new(kind: &Kind) -> Self {
        let r = kind.sight(7);
        let mut other = r.iris.clone();
        other.seed += 1;
        let iris = [&r.iris, &other].map(|i| IrisMaps::grow(i, 2048, 384));
        let edge = (r.anatomy.limbus_radius / r.anatomy.globe_radius).asin();
        Self {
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
                let c = s.albedo * self.dye * s.cavity * s.shade;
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

/// Shank, toes and the skin between them, on ground of that height.
fn foot(tris: &mut Vec<Tri>, k: &Kind, side: f32, ground: &dyn Fn(Vec3) -> f32) {
    let l = &k.legs;
    let flip = vec3(side, 1.0, 1.0);
    let hock = l.hock * flip;
    let foot = l.foot * flip;
    let sole = foot.with_y(ground(foot) + l.thick * 1.1);
    let run = (sole - hock).normalize();
    tube(
        tris,
        LEG,
        &[
            hock - run * l.thick * 3.0 + Vec3::Z * l.thick,
            hock,
            hock.lerp(sole, 0.5),
            sole - run * l.thick * 0.6,
            sole,
        ],
        |t| {
            l.thick
                * (0.94
                    + 0.34 * smooth(0.36, 0.22, t) * smooth(0.05, 0.2, t)
                    + 0.25 * smooth(0.8, 1.0, t))
        },
        36,
        160,
    );
    let mut ways = Vec::new();
    for (turn, long) in k.toes(side) {
        let way: Vec<Vec3> = (0..=12)
            .map(|i| {
                let t = i as f32 / 12.0;
                let p = sole + vec3(turn.sin(), 0.0, turn.cos()) * long * t;
                let high =
                    l.thick * (0.95 - 0.40 * t) + 0.25 * l.thick * (t * 3.0 * PI).sin().abs();
                p.with_y(ground(p) + high)
            })
            .collect();
        tube(
            tris,
            LEG,
            &way,
            |t| l.thick * (0.92 - 0.46 * t + 0.07 * (t * 3.0 * TAU).cos()),
            26,
            120,
        );
        let end = way[12];
        let on = (way[12] - way[11]).with_y(0.0).normalize() * l.thick;
        let nail: Vec<Vec3> = (0..=6)
            .map(|i| {
                let t = i as f32 / 6.0;
                end + on * (2.6 * t - 0.3)
                    + Vec3::Y * l.thick * (0.10 + 0.30 * (t * PI).sin() - 0.45 * t * t)
            })
            .collect();
        tube(
            tris,
            CLAW,
            &nail,
            |t| l.thick * (0.46 * (1.0 - t).powf(0.7) + 0.02),
            18,
            40,
        );
        ways.push(way);
    }
    let on = |way: &[Vec3], t: f32| {
        let x = (t * 12.0).min(11.999);
        way[x as usize].lerp(way[x as usize + 1], x.fract())
    };
    for pair in ways.windows(2) {
        sheet(tris, WEB, 60, 80, |u, v| {
            let edge = 1.0 - 0.20 * (u * PI).sin();
            let t = v * edge * 0.97;
            let p = on(&pair[0], t).lerp(on(&pair[1], t), u);
            // It lies on the ground, in soft folds along the toes.
            let fold = 0.35 * (u * PI * 5.0 + noise(vec2(v * 4.0, u)) * 1.2).sin() * v;
            let p = p.with_y(ground(p) + l.thick * (0.30 + 0.5 * (2.0 * u - 1.0).powi(4)) + fold);
            let mut c = corner(
                p,
                vec3(fold * 0.5 * (u * PI * 5.0).cos(), 1.0, 0.0).normalize(),
                Vec3::ZERO,
            );
            c.uv = vec2(u, v);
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

impl Bird {
    /// Standing, or in the air at that place of a beat with so much work.
    /// `coat`: 2 whole, 1 its muscles, 0 opened.
    pub fn new(kind: &'static Kind, beat: Option<[f32; 3]>, coat: u8, rng: &mut Rng) -> Self {
        let whole = coat == 2;
        let flying = beat.is_some();
        let body = kind.trunk(flying);
        let mut tris = Vec::new();
        for (what, upper) in [(UPPER, true), (LOWER, false)] {
            let at = |u: f32, v: f32| kind.beak(flying, upper, u, v).0;
            sheet(&mut tris, what, 200, 380, |u, v| {
                let e = 0.004;
                let mut n = (at((u + e).min(1.0), v) - at((u - e).max(0.0), v))
                    .cross(at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0)))
                    .normalize_or(Vec3::Z);
                let p = at(u, v);
                let mid = (at(0.0, v) + at(1.0, v)) * 0.5;
                if n.dot(p - mid) < 0.0 {
                    n = -n;
                }
                // The place on the bill before it is bowed.
                let q = Quat::from_rotation_x(-kind.shape(flying).bow) * p;
                let mut c = corner(p, n, q);
                c.uv = vec2(1.0 - (2.0 * u - 1.0).abs(), v);
                c
            });
        }
        let eye = kind.shape(flying).eye;
        if whole {
            sheet(&mut tris, SKIN, 300, 700, |u, v| {
                let r = u * TAU - PI;
                let end = kind.shape(flying).marks[2] + 10.0;
                let a = v * v.sqrt() * end;
                let p = body.at(a, r);
                let n = body.out(a.max(1.6), r);
                let near = if a < kind.shape(flying).marks[0] {
                    vec2(p.y - eye.x, p.z - eye.y).length()
                } else {
                    99.0
                };
                let sink = 0.5 * kind.ball * smooth(kind.open + 0.8, kind.open - 0.8, near);
                let mut c = corner(
                    p - n * sink,
                    n,
                    kind.skin(flying, p, a, r).unwrap_or(Vec3::NEG_ONE),
                );
                c.uv = vec2(a, r);
                c
            });
        }
        let sight = Sight::new(kind);
        let (mut eyes, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        let (at, n) = kind.eye(&body, flying);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let flip = vec3(side, 1.0, 1.0);
            let (at, n) = (at * flip, n * flip);
            (eyes[i], gaze[i]) = (at, n);
            let x = Vec3::Y.cross(n).normalize();
            let y = n.cross(x);
            sheet(&mut tris, EYE + i as u16 * 32, 160, 200, |u, v| {
                // Closest where it is clear.
                let (sin, cos) = (v * v.sqrt() * PI).sin_cos();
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
            for (big, fat, beads) in [(0.90, 0.075, 0.0f32), (1.04, 0.10, 0.18)] {
                let big = big * kind.open;
                let way: Vec<Vec3> = (0..=48)
                    .map(|j| {
                        let a = j as f32 / 48.0 * TAU;
                        at + (x * a.cos() * 1.04 + y * a.sin() * 0.90) * big
                            + n * ((kind.ball.powi(2) - big * big).max(0.0).sqrt() + 0.02 * big)
                    })
                    .collect();
                tube(
                    &mut tris,
                    LID,
                    &way,
                    |t| fat * kind.open * (1.0 + beads * (t * TAU * 40.0).sin()),
                    12,
                    560,
                );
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
            for f in kind.dress(&body, flying) {
                bird.put(f, &body, rng);
            }
        } else {
            crate::seabird_inside::build(&mut bird.tris, kind, &body, eyes, coat == 0);
        }
        if let Some(beat) = beat {
            bird.aloft(beat);
        } else {
            for (i, side) in [1.0f32, -1.0].into_iter().enumerate().filter(|_| whole) {
                let l = kind.drumstick(side);
                for f in kind.stocking(&l, 60 + i as u64) {
                    bird.put(f, &l, rng);
                }
            }
            let foot_ = kind.legs.foot;
            let wide = (2.3 * kind.legs.toe).min(1.35 * kind.legs.toe + 62.0) + foot_.x;
            let at = vec3(0.0, foot_.y, foot_.z + 0.25 * kind.legs.toe);
            let ground = piling(&mut bird.tris, at, wide);
            for side in [1.0, -1.0] {
                foot(&mut bird.tris, kind, side, &ground);
            }
        }
        println!("{} feathers", bird.feathers.len());
        bird
    }

    fn put(&mut self, mut f: Feather3, l: &Loft, rng: &mut Rng) {
        if matches!(f.kind, DOWNY | THIGH) {
            let size = self.kind.shut.long / 304.0;
            let many = (20.0 + 2.0 * f.vane.long / size) as usize;
            let (kind, flying) = (self.kind, self.flying);
            let g = f.clone();
            let dye =
                |v: f32, s: f32| kind.tint(&g, flying, v * 0.8, s * 0.4, false) * (0.90 + 0.12 * v);
            fluff(&mut self.tris, &f, l, 4.6 * size, many, dye, rng);
            f.rise[0] -= 0.1;
            f.rise[1] *= 0.6;
        }
        let rows = (f.vane.long / 2.8).clamp(6.0, 80.0) as usize;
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
        quilt(
            &mut self.tris,
            grid,
            8,
            rows,
            PLUME + self.feathers.len() as u16,
        );
        self.feathers.push(f);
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
        let legs = &kind.legs;
        let first = self.tris.len();
        for side in [1.0f32, -1.0] {
            let hock = body.at(legs.tucked, side * 2.75);
            let sole = hock + vec3(0.0, -3.0, -legs.foot.distance(legs.hock) * 0.8);
            tube(
                &mut self.tris,
                LEG,
                &[hock, hock.lerp(sole, 0.5), sole],
                |_| legs.thick,
                28,
                120,
            );
            let mut ends = Vec::new();
            for (turn, long) in kind.toes(side) {
                let turn = turn * 0.30;
                let way: Vec<Vec3> = (0..=8)
                    .map(|i| {
                        let t = i as f32 / 8.0;
                        sole + vec3(turn.sin(), -0.05 - 0.10 * t * t, -turn.cos()) * long * t
                    })
                    .collect();
                tube(
                    &mut self.tris,
                    LEG,
                    &way,
                    |t| legs.thick * (0.9 - 0.5 * t),
                    22,
                    80,
                );
                ends.push(way);
            }
            for pair in ends.windows(2) {
                sheet(&mut self.tris, WEB, 30, 40, |u, v| {
                    let x = (v * 0.95 * 8.0).min(7.99);
                    let on = |w: &[Vec3]| w[x as usize].lerp(w[x as usize + 1], x.fract());
                    let mut c = corner(on(&pair[0]).lerp(on(&pair[1]), u), Vec3::Y, Vec3::ZERO);
                    c.uv = vec2(u, v);
                    c
                });
            }
        }
        // Trunk and head, by how far back they lie.
        let neck = kind.fly.marks[0];
        let tail_at = kind.fly.marks[2];
        let held = |p: Vec3| -> Held {
            let head = smooth(0.95 * neck, 0.30 * neck, -p.z);
            ([SKULL, TRUNK, 0, 0], [head, 1.0 - head, 0.0, 0.0])
        };
        let _ = (first, tail_at);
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
            let i = usize::from(kind - PLUME);
            let f = &self.feathers[i];
            let b = f.look(c.uv.x, c.uv.y, fine)?;
            let mut below = front == self.up[i];
            if matches!(f.kind, LINING) {
                below = true;
            }
            let mut colour = k.tint(f, self.flying, b.u, b.v, below) * b.shade;
            let big = matches!(f.kind, QUILL | TERTIAL | TAIL | HAND_QUILL | ARM_QUILL);
            if b.shaft > 0.0 && big {
                let dark = colour.max_element() < 0.2;
                colour = colour.lerp(
                    if dark {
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
                _ if big => (0.46, 0.036),
                COVERT | MANTLE | UPPER_COVERT => (0.58, 0.024),
                _ => (0.72, 0.012),
            };
            return make(colour, colour * 0.42, rough, gloss, n);
        }
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                plain(colour, rough, gloss, n)
            }
            BARB => make(c.colour, c.colour * 0.5, 0.6, 0.012, c.n),
            SKIN if c.colour.x > 0.0 => {
                // Naked: fine folds round the eye.
                let q = c.uv * vec2(0.55, 11.0);
                let fold = noise(q) + 0.6 * noise(q * vec2(2.3, 1.9));
                let colour = c.colour * (0.86 + 0.22 * fold);
                make(
                    colour,
                    colour * 0.2,
                    0.44,
                    0.035,
                    (c.n + vec3(fold, noise(q + 7.0), noise(q + 3.0)) * 0.12).normalize(),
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
                        * if q.x > 9.0e3 { 0.95 } else { 0.6 },
                    0.8,
                    0.008,
                    c.n,
                )
            }
            LID => {
                let bead = (c.uv.y * 9.0).sin();
                plain(k.ring * (0.85 + 0.25 * bead), 0.4, 0.035, c.n)
            }
            UPPER | LOWER => {
                let p = c.colour;
                let h = c.uv.x;
                let run =
                    noise(vec2(p.y * 3.0, p.z * 0.18)) + 0.5 * noise(vec2(p.y * 7.0, p.z * 0.8));
                let dent = noise(vec2(p.y, p.z) * 0.45 + 4.0);
                let nick = smooth(
                    0.80,
                    0.95,
                    noise(vec2(p.y * 1.7 + p.z * 1.1, p.z * 0.4 - p.y)),
                );
                let mut colour = (k.bill.horn)(p, h, kind == UPPER);
                // A slit for the breath, and dirt in the corner of the mouth.
                if kind == UPPER {
                    let long = k.bill.ridge[8][0];
                    let d = vec2(
                        (p.z - 0.36 * long) / (0.085 * long),
                        (p.y - 0.085 * long) / (0.018 * long),
                    );
                    colour *= 1.0 - 0.93 * smooth(1.1, 0.7, d.length());
                }
                colour *= 1.0 - 0.12 * nick;
                let n = c.n + vec3(run * 0.015, run * 0.022 + dent * 0.025, dent * 0.025);
                make(
                    colour,
                    colour * k.bill.clear,
                    0.27 + 0.05 * dent,
                    0.045,
                    n.normalize(),
                )
            }
            LEG => {
                // Plates across the front, beads behind.
                let (u, s) = (c.uv.x * TAU, c.uv.y / k.legs.thick * 4.0);
                let plate = (s / 3.6).fract();
                let face = smooth(-0.2, 0.3, c.n.z.max(c.n.y));
                let seam = smooth(0.0, 0.10, plate) * smooth(1.0, 0.92, plate);
                let bead = noise(vec2(u * 3.0, s * 1.4));
                let h = seam * face + (0.70 + 0.30 * bead) * (1.0 - face);
                let tilt = (0.5 - plate) * 0.25 * face;
                let colour = k.legs.colour * (0.62 + 0.42 * h);
                make(
                    colour,
                    colour * 0.2,
                    0.48,
                    0.035,
                    (c.n + vec3(0.0, tilt, tilt * 0.3) + Vec3::splat(bead * 0.06)).normalize(),
                )
            }
            WEB => {
                let (u, v) = (c.uv.x, c.uv.y * k.legs.toe);
                let net = noise(vec2(u * 26.0, v * 0.55)) + 0.6 * noise(vec2(u * 60.0, v * 1.4));
                let vein = smooth(0.12, 0.0, noise(vec2(u * 5.0 + 0.04 * v, v * 0.05)).abs());
                let colour = k.legs.web * (0.88 + 0.16 * net) * (1.0 - 0.22 * vein);
                make(
                    colour,
                    colour * 0.5,
                    0.46,
                    0.035,
                    (c.n + vec3(net * 0.08, 0.0, net * 0.05)).normalize(),
                )
            }
            CLAW => plain(Vec3::splat(0.014), 0.3, 0.05, c.n),
            WOOD => plain(self.wood(c), 0.86, 0.018, {
                let q = vec2(c.uv.x * 900.0, c.p.y * 0.05);
                let g = noise(q) + 0.6 * noise(q * vec2(2.7, 2.0));
                (c.n + vec3(-c.n.z, 0.0, c.n.x) * g * 0.35).normalize()
            }),
            _ => {
                let i = usize::from(kind / 32);
                let n = self.gaze[i];
                let x = Vec3::Y.cross(n).normalize();
                let y = n.cross(x);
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
            "inside" => 0,
            _ => 2,
        },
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
    let sight = kind.shape(beat.is_some()).eye;
    let face = nose.z - 2.0 * sight.y;
    let head = vec3(
        0.0,
        0.5 * (sight.x + 0.6 * nose.y),
        0.5 * nose.z + 0.8 * sight.y,
    );
    // One that stands up tall needs more room than its length.
    let long = long.max(0.95 * (line[2][0] + line[2][2] - feet));
    let span = kind.arm.tips + kind.hand[kind.hand.len() - 1];
    let (eye, to, view, open) = match part {
        "head" => (vec3(4.6, 0.40, 2.6) * face, head, 0.30, 1.1),
        "back" => (vec3(1.7, 0.75, -1.9) * long, mid, 0.50, 5.0),
        "muscles" | "inside" => (vec3(3.4, 0.15, 0.7) * long, mid, 0.36, 3.0),
        "side" => (vec3(3.6, 0.10, 0.0) * long, mid, 0.31, 5.0),
        "feet" => (
            vec3(0.62, 0.32, 0.95) * long,
            kind.legs.foot * vec3(0.0, 1.0, 1.0) + vec3(0.0, 0.05 * long, 0.03 * long),
            0.30,
            2.0,
        ),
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
    let (eye, ahead) = (to + eye, -eye.normalize());
    let sea = surf(ahead);
    let backdrop = |d: Vec3| if beat.is_some() { heaven(d) } else { sea(d) };
    let sky =
        |d: Vec3| vec3(0.16, 0.24, 0.28).lerp(vec3(0.60, 0.76, 1.0), smooth(-0.2, 0.5, d.y)) * 0.92;
    let sun = (
        vec3(0.62, 0.78, 0.50),
        vec3(3.4, 3.05, 2.5) * PI * 0.62,
        0.02,
    );
    bird.from = eye;
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, front: bool, fine: f32| bird.matter(k, c, front, fine);
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open: open * long / 500.0,
        focus: (to - eye).length() - if part == "head" { 0.0 } else { 0.05 * long },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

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
    // In the air: gliding, three moments of a beat, bent to fall, laid back.
    for i in 0..6 {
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
    for i in 0..5 {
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
    let eye = to + vec3(2.0, 2.2, 9.0) * size;
    let lens = Lens {
        eye,
        to,
        view: 0.45,
        open: 0.0,
        focus: 5.0,
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}
