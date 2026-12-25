//! Lobsters, crabs and prawns where they live. All of it is the armour of the
//! library's plan, drawn finer.

use crate::bee_inside::cut;
use crate::decapod_inside as inside;
use crate::garibaldi::ripple;
use crate::hummingbird_inside::{BONE, Clay, SOFT, look};
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{corner, save, sheet};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::bony::soft_noise;
use foreplay_fauna::decapod::{House, Look, Part, Piece, Plan, dots, stand::Stance};
use std::f32::consts::{PI, TAU};

pub const ARMOUR: u16 = 1100;
/// Skin with dye in it: `colour` says which triangle, `uv` where on it.
pub const LIVING: u16 = 1104;
const GROUND: u16 = 1101;
const WEED: u16 = 1102;
const INNER: u16 = 1103;

pub fn called(what: &str) -> Option<&'static Plan> {
    foreplay_fauna::decapod::called(what.split('-').next()?)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Home {
    /// Rock with pink crust and turf.
    Reef,
    /// Rippled sand with shell grit.
    Sand,
    /// Wet lava in the sun.
    Shore,
}

/// Height of the ground, in millimetres.
pub fn high(home: Home, x: f32, z: f32) -> f32 {
    let p = vec2(x, z);
    let far = smooth(90.0, 420.0, p.length());
    match home {
        Home::Reef => {
            (9.0 + 60.0 * far) * soft_noise(p / 150.0 + 3.0)
                + 3.6 * soft_noise(p / 34.0)
                + 2.0 * (0.4 - soft_noise(p / 8.0).abs())
                + 0.7 * soft_noise(p / 3.4)
                + 0.35 * soft_noise(p / 1.5)
                + 120.0 * smooth(-180.0, -620.0, z)
        }
        Home::Sand => {
            let bent = p.y / 46.0 + 0.8 * soft_noise(p / 130.0);
            (1.6 + 2.0 * far) * (bent * TAU).sin() * (0.7 + 0.5 * soft_noise(p / 90.0))
                + 6.0 * far * soft_noise(p / 160.0)
                + 0.9 * soft_noise(p / 14.0)
                + 0.45 * soft_noise(p / 1.9)
        }
        Home::Shore => {
            let hole = smooth(0.42, 0.05, dots(vec3(p.x / 13.0, 0.0, p.y / 13.0)).0);
            (5.0 + 34.0 * far) * soft_noise(p / 95.0 + 7.0) + 2.6 * soft_noise(p / 21.0)
                - 2.4 * hole
                + 0.8 * soft_noise(p / 5.0)
                + 0.22 * soft_noise(p / 1.4)
        }
    }
}

fn floor(
    tris: &mut Vec<Tri>,
    home: Home,
    k: f32,
    rng: &mut Rng,
    fine: f32,
    clear: [Vec3; 2],
    bare: f32,
) {
    let place = |u: f32, v: f32| {
        let far = |t: f32| (t * 2.0 - 1.0) * (170.0 + 1500.0 * (t * 2.0 - 1.0).powi(4));
        vec2(far(u), far(v) - 40.0)
    };
    let n = (1500.0 * fine) as usize;
    sheet(tris, GROUND, n, n, |u, v| {
        let p = place(u, v);
        let e = 0.25 + 0.002 * p.length();
        let y = |d: Vec2| high(home, p.x + d.x, p.y + d.y);
        let n = vec3(
            y(-Vec2::X * e) - y(Vec2::X * e),
            2.0 * e,
            y(-Vec2::Y * e) - y(Vec2::Y * e),
        );
        let (a, b, c) = (
            soft_noise(p / 62.0 + 17.0),
            soft_noise(p / 13.0),
            soft_noise(p / 2.6),
        );
        let grit = |s: f32| dots(vec3(p.x / s, 0.0, p.y / s));
        let (colour, rough) = match home {
            Home::Reef => {
                let olive = vec3(0.090, 0.070, 0.032) * (1.0 + 0.5 * b + 0.4 * c);
                let pink = vec3(0.165, 0.070, 0.082) * (1.0 + 0.30 * b + 0.25 * c);
                let sand = vec3(0.34, 0.29, 0.22) * (1.0 + 0.4 * c);
                // Crusts of several tints side by side, each with a pale rim.
                let (rim, sort) = dots(vec3(p.x / 38.0, 0.0, p.y / 38.0) + 0.35 * vec3(b, 0.0, c));
                let wine = vec3(0.105, 0.030, 0.042) * (1.0 + 0.4 * c);
                let rust = vec3(0.230, 0.075, 0.026) * (1.0 + 0.4 * c);
                let pink = if sort < 0.35 {
                    wine
                } else if sort < 0.5 {
                    rust
                } else {
                    pink
                };
                let pink = pink.lerp(vec3(0.30, 0.17, 0.18), 0.45 * smooth(0.50, 0.62, rim));
                let col = olive.lerp(pink, smooth(-0.06, 0.12, a + 0.8 * b + 0.3 * c));
                let (d, own) = grit(17.0);
                let pale = smooth(0.42, 0.36, d) * smooth(0.72, 0.76, own);
                let col = col.lerp(vec3(0.40, 0.25, 0.28), 0.5 * pale);
                (
                    col.lerp(sand, 0.85 * smooth(0.10, 0.32, -a + 0.4 * b)),
                    0.75,
                )
            }
            Home::Sand => {
                let (_, own) = grit(1.15);
                let sand = vec3(0.40, 0.33, 0.235) * (0.62 + 0.62 * own) * (1.0 + 0.18 * a);
                let (d, k) = grit(9.0);
                let shell = smooth(0.24, 0.20, d) * smooth(0.90, 0.92, k);
                (sand.lerp(vec3(0.72, 0.66, 0.58), 0.85 * shell), 0.80)
            }
            Home::Shore => {
                let lava = vec3(0.060, 0.054, 0.050) * (1.0 + 0.5 * b + 0.6 * c);
                let weed = vec3(0.095, 0.085, 0.030) * (1.0 + 0.5 * c);
                let (d, k) = grit(6.5);
                let limpet = smooth(0.36, 0.30, d) * smooth(0.70, 0.74, k + 0.3 * a);
                (
                    lava.lerp(weed, smooth(0.0, 0.3, a))
                        .lerp(vec3(0.46, 0.42, 0.36), 0.8 * limpet),
                    0.34,
                )
            }
        };
        let mut c = corner(
            vec3(p.x, high(home, p.x, p.y), p.y) * k,
            n.normalize(),
            colour,
        );
        c.uv = vec2(rough, 0.0);
        c
    });
    if home == Home::Reef {
        for _ in 0..2600 {
            let at = place(rng.next(), rng.next());
            let there = soft_noise(at / 70.0 + 5.0);
            if at.length() < bare || there < 0.05 || (at.length() < 120.0 && there < 0.3) {
                continue;
            }
            // None grows between the lens and the animal.
            let [eye, to] = clear.map(|v| vec2(v.x, v.z) / k);
            let t = ((at - to).dot(eye - to) / (eye - to).length_squared()).clamp(0.0, 1.0);
            if at.distance(to.lerp(eye, t)) < (0.16 + 0.20 * t) / k {
                continue;
            }
            let kind = soft_noise(at / 120.0 - 9.0);
            let (tint, tall, wide) = if kind > 0.12 {
                (vec3(0.30, 0.045, 0.055), 22.0, 1.0)
            } else if kind > -0.25 {
                (vec3(0.22, 0.140, 0.026), 34.0, 1.9)
            } else {
                (vec3(0.33, 0.17, 0.21), 12.0, 1.0)
            };
            let base = vec3(at.x, high(home, at.x, at.y) - 0.8, at.y);
            for _ in 0..14 {
                let a = rng.next() * TAU;
                let out = vec3(a.cos(), 0.0, a.sin());
                let long = tall * (0.5 + 0.8 * rng.next());
                let lean = out * (0.35 + 0.6 * rng.next()) + vec3(0.35, 0.0, 0.05);
                let side = vec3(-a.sin(), 0.0, a.cos());
                let shade = tint * (0.6 + 0.8 * rng.next());
                let turn = rng.next() * TAU;
                sheet(tris, WEED, 2, 8, |u, v| {
                    let wave = side * 0.12 * (v * 6.0 + turn).sin() * v;
                    let mid = base + out * 2.0 + (Vec3::Y * v + lean * v * v * 0.8 + wave) * long;
                    let half = wide * (v * PI * 0.92 + 0.15).sin().max(0.0);
                    let n = (out + Vec3::Y * 0.4).normalize();
                    corner(
                        (mid + side * half * (u * 2.0 - 1.0)) * k,
                        n,
                        shade * (0.55 + 0.6 * v),
                    )
                });
            }
        }
    }
}

/// Lays its limbs along the pixels of the photograph. `LIMBS` says, parted by
/// `;`, the bone a limb begins at, how far it is wrung in degrees, and for each
/// stretch where on the photograph it ends and whether that end is nearer to
/// the lens than its beginning (1) or farther (-1): the length is the plan's,
/// so its depth follows.
fn pose(plan: &Plan, l: &Like, bones: &mut [(Quat, Vec3)]) {
    let Ok(said) = std::env::var("LIMBS") else {
        return;
    };
    for limb in said.split(';').filter(|v| !v.trim().is_empty()) {
        let n: Vec<f32> = limb
            .split(',')
            .map(|v| v.trim().parse().expect("a number"))
            .collect();
        let first = n[0] as usize;
        let mut at = bones[first].1;
        let mut ways = Vec::new();
        for (k, end) in n[2..].chunks_exact(3).enumerate() {
            let long = plan.reach(first + k);
            let to = l.before([end[0], end[1]], at, long, end[2]);
            println!("limb {first}.{k}: {:.2} of its length", to.distance(at) / long);
            ways.push((at, (to - at).normalize()));
            at += (to - at).normalize() * long;
        }
        // It bends about one axis.
        let axle = ways
            .windows(2)
            .map(|w| w[0].1.cross(w[1].1))
            .fold(Vec3::ZERO, |a, b| a + b)
            .normalize_or(Vec3::X);
        for (k, &(at, way)) in ways.iter().enumerate() {
            let up = way.cross(axle).normalize_or(way.any_orthonormal_vector());
            let up = Quat::from_axis_angle(way, n[1].to_radians()) * up;
            let old = bones[first + k];
            let x = up.cross(way).normalize();
            bones[first + k] = (Quat::from_mat3(&Mat3::from_cols(x, way.cross(x), way)), at);
            // The moving finger goes with its hand.
            if plan.is_hand(first + k) {
                let turn = bones[first + k].0 * old.0.inverse();
                let (q, p) = bones[first + k + 1];
                bones[first + k + 1] = (turn * q, at + turn * (p - old.1));
            }
        }
    }
}

/// One piece of armour, in a net of `step` millimetres.
fn plate(tris: &mut Vec<Tri>, plan: &Plan, p: &Piece, put: &dyn Fn(Vec3) -> Vec3, step: f32) {
    let (long, round) = p.span();
    let hair = p.part == Part::Hair;
    let least = if hair { 4.0 } else { 12.0 };
    let nu = (round / step).clamp(least, 1400.0) as usize;
    let nv = (long / step).clamp(least, 1400.0) as usize;
    let grid: Vec<(Vec3, Look)> = (0..=nv)
        .flat_map(|j| (0..=nu).map(move |i| (i, j)))
        .map(|(i, j)| {
            let (q, look) = p.skin(plan.paint, i as f32 / nu as f32, j as f32 / nv as f32);
            (put(q), look)
        })
        .collect();
    sheet(tris, ARMOUR, nu, nv, |u, v| {
        let (i, j) = (
            (u * nu as f32).round() as usize,
            (v * nv as f32).round() as usize,
        );
        let at = |i: usize, j: usize| grid[j * (nu + 1) + i].0;
        // Round it the net closes on itself.
        let du =
            at(if i == nu { 1 } else { i + 1 }, j) - at(if i == 0 { nu - 1 } else { i - 1 }, j);
        let dv = at(i, (j + 1).min(nv)) - at(i, j.saturating_sub(1));
        let (form, out) = p.form(u, v);
        let hint = put(form + out) - put(form);
        let n = du.cross(dv).normalize_or(hint.normalize_or(Vec3::Y));
        let look = grid[j * (nu + 1) + i].1;
        let mut c = corner(
            at(i, j),
            if n.dot(hint) < 0.0 { -n } else { n },
            look.colour,
        );
        c.uv = vec2(look.rough, look.clear);
        c
    });
}

/// The snail shell of a hermit crab: outside, lip and pearl.
fn house(tris: &mut Vec<Tri>, h: &House, put: &dyn Fn(Vec3) -> Vec3, fine: f32) {
    for inside in [false, true] {
        let nv = (560.0 * fine) as usize;
        let nu = if inside { nv / 2 } else { 6 * nv };
        let skin = |u: f32, v: f32| {
            let (p, to, look) = if inside { h.inside(u, v) } else { h.skin(u, v) };
            (put(p), put(to), look)
        };
        let grid: Vec<_> = (0..=nv)
            .flat_map(|j| (0..=nu).map(move |i| (i, j)))
            .map(|(i, j)| skin(i as f32 / nu as f32, j as f32 / nv as f32))
            .collect();
        sheet(tris, ARMOUR, nu, nv, |u, v| {
            let (i, j) = (
                (u * nu as f32).round() as usize,
                (v * nv as f32).round() as usize,
            );
            let at = |i: usize, j: usize| grid[j * (nu + 1) + i].0;
            let du = at((i + 1).min(nu), j) - at(i.saturating_sub(1), j);
            let dv = at(i, (j + 1).min(nv)) - at(i, j.saturating_sub(1));
            let (p, to, look) = grid[j * (nu + 1) + i];
            let hint = (to - p).normalize_or(Vec3::Y);
            let n = du.cross(dv).normalize_or(hint);
            let mut c = corner(p, if n.dot(hint) < 0.0 { -n } else { n }, look.colour);
            c.uv = vec2(look.rough, look.clear);
            c
        });
    }
}

/// Places to find on a photograph, for `tools/lay_over.py`, in millimetres.
fn marks(plan: &Plan, bones: &[(Quat, Vec3)]) {
    let say = |name: &str, p: Vec3| println!("mark {name} {:.2} {:.2} {:.2}", p.x, p.y, p.z);
    say("near", Vec3::ONE);
    for p in plan.pieces(0.0) {
        let (q, at) = bones[p.bone];
        let put = |v: Vec3| at + q * v;
        let side = if p.side > 0.0 {
            "L"
        } else if p.side < 0.0 {
            "R"
        } else {
            ""
        };
        let tip = put(p.way[p.way.len() - 1]);
        match p.part {
            Part::Shell => {
                if p.fork.is_some() {
                    say("thorn0L", put(p.form(1.0 / 12.0, 1.0).0));
                    say("thorn0R", put(p.form(-1.0 / 12.0, 1.0).0));
                }
                for i in 0..=20 {
                    let t = i as f32 / 20.0 * plan.trunk();
                    say(&format!("shell{i}"), put(p.form(0.0, t).0));
                    say(&format!("shell{i}L"), put(p.form(0.25, t).0));
                    say(&format!("shell{i}R"), put(p.form(-0.25, t).0));
                }
            }
            Part::Thorn if p.seg == 0 && p.nth < 100 => {
                let nth = p.nth + usize::from(plan.fork.is_some());
                say(&format!("thorn{nth}{side}"), tip);
            }
            Part::Eye => say(&format!("eye{side}"), put(p.way[p.way.len() / 2])),
            Part::Ring | Part::Fan => {
                say(&format!("{:?}{}{side}", p.part, p.nth), tip);
                for (n, u) in [("top", 0.0), ("L", 0.25), ("R", -0.25)] {
                    say(&format!("{:?}{}{n}", p.part, p.nth), put(p.form(u, 0.55).0));
                }
            }
            Part::Base => say(&format!("base{}.{}{side}", p.nth, p.seg), tip),
            Part::Leg | Part::Arm | Part::Hand | Part::Finger => {
                say(&format!("{:?}{}.{}{side}", p.part, p.nth, p.seg), tip);
            }
            _ => {}
        }
    }
}

/// From where a photograph was taken, as `tools/lay_over.py` found it: the
/// turn, pixels for a unit, where the middle of the marks is, how many units
/// off the lens stands, the piece to draw, that middle and the unit.
pub struct Like {
    pub turn: Quat,
    big: f32,
    shift: Vec2,
    off: f32,
    part: [f32; 2],
    corner: [f32; 2],
    mid: Vec3,
    pub unit: f32,
}

impl Like {
    /// As said in the environment.
    pub fn read() -> Self {
        like()
    }

    /// How high the picture is.
    pub fn high(&self, w: usize) -> usize {
        (w as f32 * self.part[1] / self.part[0]).round() as usize
    }

    /// A place of the animal, turned and moved before the lens.
    pub fn place(&self, p: Vec3) -> Vec3 {
        self.turn * (p - self.mid) + vec3(self.shift.x, -self.shift.y, 0.0) * self.unit
    }

    /// The place of the animal that lies on this pixel of the photograph, and
    /// so many millimetres nearer to the lens than its middle.
    pub fn under(&self, [x, y]: [f32; 2], near: f32) -> Vec3 {
        let mid = vec2(self.corner[0] + 0.5 * self.part[0], self.corner[1] + 0.5 * self.part[1]);
        let wide = self.unit / self.big * (1.0 - near / self.unit / self.off);
        let p = vec3((x - mid.x) * wide, (mid.y - y) * wide, near);
        self.turn.inverse() * (p - vec3(self.shift.x, -self.shift.y, 0.0) * self.unit) + self.mid
    }

    /// The place before the lens, in millimetres, that lies on this pixel and
    /// `long` away from `at`, on the near side or the far one. The nearest there
    /// is, when none is so near.
    pub fn before(&self, [x, y]: [f32; 2], at: Vec3, long: f32, side: f32) -> Vec3 {
        let mid = vec2(
            self.corner[0] + 0.5 * self.part[0],
            self.corner[1] + 0.5 * self.part[1],
        );
        let wide = self.unit / self.big;
        let eye = vec3(0.0, 0.0, self.off * self.unit);
        let ray = (vec3((x - mid.x) * wide, (mid.y - y) * wide, 0.0) - eye).normalize();
        let foot = eye + ray * (at - eye).dot(ray);
        let rest = (long * long - foot.distance_squared(at)).max(0.0).sqrt();
        foot - ray * rest * side
    }

    /// Limb `k` along the pixels of the photograph, in metres: `ARMk` says the
    /// joint it begins at, then x, y and how near each place is, and
    /// `ROLLk` how far it is wrung, in degrees.
    pub fn arm(&self, k: usize) -> Option<(usize, Vec<Vec3>, f32)> {
        let said = std::env::var(format!("ARM{k}")).ok()?;
        let n: Vec<f32> = said
            .split(',')
            .map(|v| v.trim().parse().expect("a number"))
            .collect();
        let path = n[1..]
            .chunks_exact(3)
            .map(|c| self.under([c[0], c[1]], c[2]) * 0.001)
            .collect();
        let roll = std::env::var(format!("ROLL{k}"))
            .ok()
            .and_then(|v| v.parse().ok());
        Some((n[0] as usize, path, roll.unwrap_or(0.0f32).to_radians()))
    }

    /// From where, to where and how wide the lens looks.
    pub fn lens(&self) -> (Vec3, Vec3, f32) {
        (
            vec3(0.0, 0.0, self.off),
            Vec3::ZERO,
            self.part[1] / self.big / self.off,
        )
    }
}

fn like() -> Like {
    let said = std::env::var("LIKE").expect("LIKE from lay_over.py");
    let n: Vec<f32> = said
        .split(',')
        .map(|v| v.parse().expect("a number"))
        .collect();
    let row = |i: usize| vec3(n[i], n[i + 1], n[i + 2]);
    let turn = Mat3::from_cols(row(0), row(3), row(6)).transpose();
    Like {
        turn: Quat::from_mat3(&turn),
        big: n[9],
        shift: vec2(n[10], n[11]),
        off: n[12],
        part: [n[15], n[16]],
        corner: [n[13], n[14]],
        mid: row(17),
        unit: n[20],
    }
}

pub fn picture(out: &str, what: &str, plan: &'static Plan, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let view = what.split_once('-').map_or("", |v| v.1);
    let like = (view == "like").then(like);
    let h = like.as_ref().map_or(h, |l| l.high(w));
    let home = match plan.name {
        "dungeness" | "lobster" | "sheepcrab" => Home::Sand,
        "sallylightfoot" => Home::Shore,
        _ => Home::Reef,
    };
    let close = matches!(
        view,
        "head" | "face" | "claw" | "claw-muscles" | "fan" | "like"
    );
    let fine = (w as f32 / 1400.0).clamp(0.3, 1.0);
    // Its size sets the scale: one unit of the scene is this long.
    let front = plan.shell[plan.shell.len() - 1][0];
    let broad = plan.shell.iter().map(|r| r[2]).fold(0.0, f32::max);
    let unit = if let Some(l) = &like {
        l.unit
    } else if let Some(h) = &plan.house {
        1.35 * h.tall
    } else if plan.sideways {
        2.6 * broad
    } else {
        3.0 * front
    };
    let k = 1.0 / unit;
    let mut tris = Vec::new();
    let ground = |x: f32, z: f32| high(home, x, z);
    let stance = Stance {
        phase: 0.0,
        step: [0.0; 2],
        lift: 0.0,
        time: 0.6,
        threat: 0.0,
    };
    let mut bones = plan.stand(&stance, &ground);
    if view == "marks" {
        return marks(plan, &bones);
    }
    if let Some(l) = &like {
        for (q, at) in &mut bones {
            (*q, *at) = (l.turn * *q, l.place(*at));
        }
        pose(plan, l, &mut bones);
    }
    let opened = match view {
        "muscles" | "claw-muscles" => Some(false),
        "inside" => Some(true),
        _ => None,
    };
    if let Some(deep) = opened {
        let mut c = Clay {
            tris: &mut tris,
            mm: k,
        };
        inside::build(&mut c, plan, &bones, deep);
    }
    let hide = like.is_some() && std::env::var("HIDE").is_ok_and(|v| v == "limbs");
    let step = unit * if close { 0.0010 } else { 0.0020 } / fine;
    for p in plan.pieces(if close { 1.0 } else { 0.7 }) {
        if hide
            && matches!(
                p.part,
                Part::Arm | Part::Hand | Part::Finger | Part::Leg | Part::Knob
            )
            || hide && p.part == Part::Thorn && p.seg == Part::Arm as usize
            || hide && p.part == Part::Thorn && p.seg == Part::Hand as usize
        {
            continue;
        }
        let (q, at) = bones[p.bone];
        let own = tris.len();
        plate(&mut tris, plan, &p, &|v| (at + q * v) * k, step);
        let Some(gone) = opened.and_then(|_| inside::gone(plan, &p)) else {
            continue;
        };
        let gone = |v: Vec3| gone(q.inverse() * (v / k - at));
        if matches!(p.part, Part::Shell | Part::Ring | Part::Flap | Part::Hand) {
            let whole = tris.split_off(own);
            let wall = 0.022 * if p.part == Part::Hand { 0.6 } else { 1.0 };
            tris.extend(cut(&whole, &gone, wall * plan.high * k, INNER));
        } else if gone((at + q * p.way[0]) * k) > -1.0 {
            // What stood on it goes with it.
            tris.truncate(own);
        }
    }
    if let Some(h) = &plan.house {
        let (q, at) = *bones.last().expect("the house has a bone");
        let own = tris.len();
        house(&mut tris, h, &|v| (at + q * v) * k, fine);
        let low = tris[own..].iter().flat_map(|t| t.c).map(|c| {
            let p = c.p / k;
            p.y - ground(p.x, p.z)
        });
        println!(
            "its house is {:.1} mm off the ground",
            low.fold(f32::MAX, f32::min)
        );
    }
    println!(
        "{} triangles of armour, {:.1} s",
        tris.len(),
        start.elapsed().as_secs_f32()
    );
    let body = bones[0].1;
    let nose = body + bones[0].0 * vec3(0.0, 0.0, front);
    let tail = bones
        .get(7)
        .filter(|_| plan.tail.is_some())
        .map_or(body, |b| b.1);
    let mid = |v: Vec3| v * k;
    let (from, to, wide) = match view {
        "like" => like.as_ref().expect("a camera").lens(),
        "" | "house" if plan.house.is_some() => (
            if view.is_empty() {
                vec3(-1.1, 0.75, 1.9)
            } else {
                vec3(-2.0, 0.9, -0.6)
            },
            mid(body + vec3(1.0, 2.5, -1.0)),
            0.62,
        ),
        "head" | "face" if plan.house.is_some() => (
            vec3(if view == "head" { 0.8 } else { 0.1 }, 0.55, 1.6),
            mid(nose - vec3(0.0, 1.5, 0.0)),
            0.30,
        ),
        "side" => (
            vec3(3.0, 0.35, 0.10),
            mid(0.5 * (nose + tail) - vec3(0.0, 0.2 * plan.high, 0.0)),
            if plan.sideways { 0.36 } else { 0.62 },
        ),
        "top" => (vec3(0.02, 3.0, 0.20), mid(0.6 * nose + 0.4 * tail), 0.44),
        "head" => (
            vec3(0.95, 0.75, 1.5),
            mid(nose - vec3(0.0, 0.05 * front, 0.25 * front)),
            if plan.sideways { 0.20 } else { 0.21 },
        ),
        "face" => (
            vec3(0.14, 0.38, 1.5),
            mid(nose - vec3(0.0, 0.12 * plan.high, 0.0)),
            if plan.name == "sallylightfoot" {
                0.27
            } else if plan.sideways {
                0.20
            } else {
                0.34
            },
        ),
        "claw" | "claw-muscles" => {
            let at = if plan.claw.is_some() {
                bones[if plan.tail.is_some() { 10 } else { 3 }].1
            } else {
                nose
            };
            (vec3(1.1, 0.8, 1.2), mid(at) + vec3(0.0, 0.0, 0.10), 0.20)
        }
        "inside" | "muscles" if plan.sideways => (vec3(0.25, 2.5, 1.0), mid(body), 0.27),
        "inside" | "muscles" => (vec3(1.8, 2.2, 0.30), mid(0.52 * nose + 0.48 * tail), 0.37),
        "fan" => (vec3(0.8, 1.2, -1.2), mid(tail + 0.25 * (tail - nose)), 0.34),
        "" if plan.name == "lobster" => (vec3(1.30, 1.75, 1.35), mid(nose), 0.62),
        _ => (
            vec3(1.05, 0.95, 1.75),
            mid(0.70 * nose + 0.30 * tail),
            if plan.sideways { 0.40 } else { 0.47 },
        ),
    };
    let shot = Shot {
        skin: None,
        home,
        k,
        from,
        to,
        wide,
        close,
        opened: opened.is_some(),
        bare: like.is_some(),
        clear: if plan.house.is_some() { 62.0 } else { 0.0 },
    };
    stage(out, tris, &shot, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
}

/// Where it is and how it is looked at.
pub struct Shot<'a> {
    /// What a skin with dye in it looks like, on a triangle and there.
    pub skin: Option<&'a (dyn Fn(usize, Vec2, Vec3) -> Matter + Sync)>,
    pub home: Home,
    /// One millimetre in the scene.
    pub k: f32,
    pub from: Vec3,
    pub to: Vec3,
    pub wide: f32,
    pub close: bool,
    pub opened: bool,
    /// Without ground, all of it sharp, as over a photograph.
    pub bare: bool,
    /// No weed grows this near, in millimetres; endless in open water, which
    /// has no ground.
    pub clear: f32,
}

/// One corner of an animal for [`stage`].
pub fn flesh(p: Vec3, n: Vec3, colour: Vec3, [rough, clear]: [f32; 2]) -> Corner {
    let mut c = corner(p, n, colour);
    c.uv = vec2(rough, clear);
    c
}

/// Puts `tris` on the ground of its home and draws it.
pub fn stage(out: &str, mut tris: Vec<Tri>, shot: &Shot<'_>, (w, h): (usize, usize), rays: usize) {
    let &Shot {
        skin,
        home,
        k,
        from,
        to,
        wide,
        close,
        opened,
        bare,
        clear,
    } = shot;
    let fine = (w as f32 / 1400.0).clamp(0.3, 1.0);
    let mut rng = Rng(5);
    if !bare && clear.is_finite() {
        floor(&mut tris, home, k, &mut rng, fine, [to + from, to], clear);
    }
    // Daylight on land.
    let day = bare && std::env::var("DAY").is_ok();
    let (up, level, down) = match home {
        Home::Reef => (
            vec3(0.60, 0.95, 1.05) * 1.25,
            vec3(0.08, 0.24, 0.30),
            vec3(0.085, 0.095, 0.095),
        ),
        Home::Sand => (
            vec3(0.52, 0.95, 0.86) * 1.35,
            vec3(0.08, 0.26, 0.24),
            vec3(0.150, 0.150, 0.110),
        ),
        Home::Shore => (
            vec3(0.42, 0.62, 1.00) * 0.95,
            vec3(0.75, 0.82, 0.90),
            vec3(0.090, 0.085, 0.080),
        ),
    };
    // Flash lamps in dark water, as at night: for each the way to it, half its
    // width in degrees and how bright it is.
    let lamps: Vec<(Vec3, f32, f32)> = std::env::var("LAMPS")
        .ok()
        .filter(|_| bare)
        .iter()
        .flat_map(|s| s.split(';'))
        .map(|s| {
            let v: Vec<f32> = s.split(',').map(|v| v.parse().expect("a number")).collect();
            (vec3(v[0], v[1], v[2]).normalize(), v[3].to_radians(), v[4])
        })
        .collect();
    let sky = |d: Vec3| {
        if !lamps.is_empty() {
            return vec3(0.020, 0.026, 0.040) * (1.2 + d.y);
        }
        if day {
            let cloud = soft_noise(vec2(d.x, d.y) * 1.7);
            return vec3(0.75, 0.80, 0.86) * (0.55 + 0.45 * d.y + 0.35 * d.z + 0.25 * cloud);
        }
        let wave = if home == Home::Shore {
            0.0
        } else {
            soft_noise(vec2(d.x, d.z) / (d.y.abs() + 0.25) * 2.4)
        };
        let t = d.y + 0.10 * wave;
        if t > 0.0 {
            level.lerp(up, smooth(0.05, 0.80, t)) * (1.0 + 0.30 * wave)
        } else {
            level.lerp(down, smooth(0.0, -0.4, t))
        }
    };
    let backdrop = |d: Vec3| {
        if bare {
            return Vec3::splat(if lamps.is_empty() { 0.16 } else { 0.002 });
        }
        let t = smooth(-0.35, 0.30, d.y);
        match home {
            Home::Reef => vec3(0.006, 0.060, 0.085).lerp(vec3(0.030, 0.220, 0.290), t),
            Home::Sand => vec3(0.012, 0.085, 0.080).lerp(vec3(0.055, 0.255, 0.230), t),
            Home::Shore => vec3(0.42, 0.52, 0.60).lerp(vec3(0.30, 0.48, 0.80), t),
        }
    };
    let eye = to + from;
    let near = from.length();
    let wet = home != Home::Shore && !day;
    let matter = |kind: u16, c: &Corner, _: bool, fine: f32| {
        let light = if wet {
            0.80 + 0.55 * ripple(c.p) * smooth(-0.2, 0.7, c.n.y)
        } else {
            1.0
        };
        let mut m = Matter {
            colour: c.colour * light,
            through: Vec3::ZERO,
            rough: c.uv.x,
            // Under water a shell mirrors less than in air.
            gloss: if wet { 0.026 } else { 0.045 },
            n: c.n,
            film: Vec2::ZERO,
        };
        match kind {
            LIVING => {
                let i = (c.colour.x.round() * 4096.0 + c.colour.y.round()) as usize;
                m = skin.expect("a skin")(i, c.uv, c.n);
                m.colour *= light;
                m.through *= light;
            }
            ARMOUR => {
                m.through = c.colour * c.uv.y * 1.3 * light;
                m.colour *= 1.0 - 0.6 * c.uv.y;
            }
            WEED => {
                m.through = c.colour * 0.55;
                (m.rough, m.gloss) = (0.45, 0.022);
            }
            INNER => (m.rough, m.gloss) = (0.45, 0.022),
            BONE..=SOFT => {
                let near = Corner {
                    p: c.p * 500.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(kind, &near);
                (m.colour, m.rough, m.gloss, m.n) = (colour * light, rough, gloss, n);
            }
            _ => m.gloss = if wet { 0.015 } else { 0.035 },
        }
        let far = (c.p.distance(eye) - near - 0.3).max(0.0);
        if wet && fine > 0.0 && far > 0.0 {
            let murk = 1.0 - (-0.42 * far).exp();
            m.colour = m
                .colour
                .lerp(backdrop((c.p - eye).normalize()) * 0.55, murk);
            m.through *= 1.0 - murk;
        }
        Some(m)
    };
    let sun = match home {
        _ if bare => (
            vec3(-0.45, 0.62, 0.75),
            vec3(3.2, 3.1, 2.9) * PI * 0.34,
            0.06,
        ),
        Home::Reef => (
            vec3(0.20, 0.86, 0.62),
            vec3(3.2, 3.1, 2.8) * PI * 0.48,
            0.06,
        ),
        Home::Sand => (
            vec3(-0.35, 0.86, 0.50),
            vec3(3.0, 3.2, 2.7) * PI * 0.44,
            0.06,
        ),
        Home::Shore => (
            vec3(0.65, 0.72, 0.42),
            vec3(3.4, 3.2, 2.8) * PI * 0.62,
            0.012,
        ),
    };
    // Light falls into the opening.
    let to_sun = if opened {
        vec3(0.42, 0.86, 0.35)
    } else if let Some(s) = std::env::var("SUN").ok().filter(|_| bare) {
        // As the flash of the photograph.
        let mut s = s.split(',').map(|v| v.parse().expect("a number"));
        let mut next = || s.next().expect("three numbers");
        vec3(next(), next(), next())
    } else {
        sun.0
    };
    let sun = (to_sun.normalize(), sun.1, sun.2);
    let mut scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    scene.lamps = lamps
        .iter()
        .map(|(way, wide, power)| (*way, (0.95 * wide).cos(), vec3(0.92, 0.98, 1.10) * *power))
        .collect();
    scene.under = home != Home::Shore && (!bare || !lamps.is_empty());
    let lens = Lens {
        eye,
        to,
        view: wide,
        open: if bare {
            0.0
        } else if close {
            0.010
        } else {
            0.012
        },
        focus: near - 0.05,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    save(out, &pic, w, if home == Home::Shore { 0.56 } else { 0.66 });
}
