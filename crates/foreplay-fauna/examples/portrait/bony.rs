//! Bony fishes, all from [`foreplay_fauna::bony`]. Views of each kind: `NAME`,
//! `NAME-side`, `NAME-head`, `NAME-face` (from ahead), `NAME-back`,
//! `NAME-eye`, `NAME-school` and `NAME-tail`; without its skin `NAME-muscles`,
//! `NAME-inside` and `NAME-skull`.

use crate::eye;
use crate::garibaldi::ripple;
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::macaw::tube;
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri, lamps_said};
use crate::{bony_inside, corner, garibaldi, salmon, save, sheet, smooth};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::bony::{Hide, Plan, Seat, Texel, soft_noise};
use std::f32::consts::PI;

const SKIN: u16 = 1000;
const FIN: u16 = 1001;
const GUM: u16 = 1002;
const TOOTH: u16 = 1003;
const MAW: u16 = 1006;
const FAT: u16 = 1004;
const SAND: u16 = 1005;

/// The plan and the view of a name such as `trout-head`.
pub fn called(what: &str) -> Option<&'static Plan> {
    foreplay_fauna::bony::called(what.split('-').next()?)
}

/// The skin laid out flat, so that every ray finds it at once.
struct Map {
    size: [usize; 2],
    /// What part of the fish it shows: from where to where, along it and
    /// round it.
    part: [f32; 4],
    cells: Vec<Texel>,
}

impl Map {
    fn new(hide: &Hide, part: [f32; 4], size: [usize; 2]) -> Self {
        let mut cells = vec![Texel::default(); size[0] * size[1]];
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let next = std::sync::Mutex::new(cells.chunks_mut(size[0]).enumerate());
        let fine = 0.7 * (part[1] - part[0]) / size[0] as f32;
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let row = next.lock().expect("no row failed").next();
                        let Some((j, row)) = row else { break };
                        let a = part[2] + (part[3] - part[2]) * (j as f32 + 0.5) / size[1] as f32;
                        for (i, t) in row.iter_mut().enumerate() {
                            let x =
                                part[0] + (part[1] - part[0]) * (i as f32 + 0.5) / size[0] as f32;
                            *t = hide.texel(x, a, fine);
                        }
                    }
                });
            }
        });
        Self { size, part, cells }
    }

    fn at(&self, x: f32, a: f32) -> Option<Texel> {
        let [x0, x1, a0, a1] = self.part;
        let (u, v) = ((x - x0) / (x1 - x0), (a - a0) / (a1 - a0));
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        let f = vec2(u * self.size[0] as f32, v * self.size[1] as f32) - 0.5;
        let f = f.clamp(
            Vec2::ZERO,
            vec2(self.size[0] as f32 - 1.001, self.size[1] as f32 - 1.001),
        );
        let (i, j) = (f.x as usize, f.y as usize);
        let t = f - f.floor();
        let at = |i: usize, j: usize| &self.cells[j * self.size[0] + i];
        let four = [
            (at(i, j), (1.0 - t.x) * (1.0 - t.y)),
            (at(i + 1, j), t.x * (1.0 - t.y)),
            (at(i, j + 1), (1.0 - t.x) * t.y),
            (at(i + 1, j + 1), t.x * t.y),
        ];
        let mut sum = Texel::default();
        for (c, w) in four {
            sum.colour += c.colour * w;
            sum.silver += c.silver * w;
            sum.play += c.play * w;
            sum.rough += c.rough * w;
            sum.slope += c.slope * w;
        }
        Some(sum)
    }
}

/// How one of them is bent and where it is.
#[derive(Clone, Copy)]
struct Stand {
    at: Vec3,
    turn: Quat,
    size: f32,
    /// How far its tail swings to its left, and where in its beat it is.
    swing: f32,
    beat: f32,
    /// How it goes in curves down its whole length, if it is an eel.
    coils: f32,
}

impl Stand {
    fn put(&self, p: Vec3) -> Vec3 {
        // The wave runs down the spine.
        let side = |x: f32| {
            if self.coils > 0.0 {
                let grown = 0.045 + 0.060 * x;
                return self.coils * grown * (self.beat + 9.5 * x).sin();
            }
            let t = (x - 0.28).max(0.0);
            self.swing * (t * t * 1.5 * (self.beat + 2.6 * t).cos())
                + 0.06 * self.swing * (0.28 - x).max(0.0)
        };
        let e = 0.005;
        let z = side(p.x);
        let dz = (side(p.x + e) - side(p.x - e)) / (2.0 * e);
        let q = vec3(
            p.x - dz * p.z / (1.0 + dz * dz).sqrt(),
            p.y + if self.coils > 0.0 {
                0.45 * side(p.x + 0.12)
            } else {
                0.0
            },
            z + p.z / (1.0 + dz * dz).sqrt(),
        );
        self.at + self.turn * (q - vec3(0.45, 0.0, 0.0)) * self.size
    }

    fn way(&self, p: Vec3, d: Vec3) -> Vec3 {
        let e = 0.002;
        (self.put(p + d * e) - self.put(p - d * e)).normalize_or(d)
    }
}

/// One fish; `fine` is 1 for the net of a portrait. Without its skin it shows
/// its muscles, or with its left side opened what lies within.
fn build(tris: &mut Vec<Tri>, hide: &Hide, st: &Stand, fine: f32, opened: Option<bool>) {
    match opened {
        Some(deep) => bony_inside::build(tris, hide, &|p| st.put(p), deep),
        None => outside(tris, hide, st, fine),
    }
    rest(tris, hide, st, fine);
}

/// Its skin, its mouth and its teeth.
fn outside(tris: &mut Vec<Tri>, hide: &Hide, st: &Stand, fine: f32) {
    let many = |n: f32| ((n * fine) as usize).max(6);
    for side in [1.0f32, -1.0] {
        for upper in [true, false] {
            let from = hide.front(upper);
            let x = |u: f32, v: f32| {
                // It ends in tongues, not along a line.
                let rag = if hide.plan.end() > 1.02 {
                    0.016 * (0.5 + 0.5 * soft_noise(vec2(v * 9.0, if upper { 3.0 } else { 8.0 })))
                } else {
                    0.0
                };
                let end = if hide.plan.dress.trap.is_some() {
                    let s = hide.split(hide.plan.end(), upper);
                    let v = v.powf(1.35);
                    hide.ends(if upper { s + (1.0 - s) * v } else { s * (1.0 - v) })
                } else {
                    hide.plan.end() - rag
                };
                from + (end - from) * u.powf(1.5)
            };
            let a = |x: f32, v: f32| {
                let s = hide.split(x, upper);
                let v = v.powf(1.35);
                if upper {
                    s + (1.0 - s) * v
                } else {
                    s * (1.0 - v)
                }
            };
            let at = |u: f32, v: f32| {
                let x = x(u, v);
                st.put(hide.skin(x, a(x, v), side, upper))
            };
            let (nu, nv) = (many(1300.0), many(420.0));
            let grid: Vec<Vec3> = (0..=nv)
                .flat_map(|j| (0..=nu).map(move |i| (i, j)))
                .map(|(i, j)| at(i as f32 / nu as f32, j as f32 / nv as f32))
                .collect();
            let way = if upper { 1.0 } else { -1.0 };
            sheet(tris, SKIN, nu, nv, |u, v| {
                let (i, j) = (
                    (u * nu as f32).round() as usize,
                    (v * nv as f32).round() as usize,
                );
                let g = |i: usize, j: usize| grid[j * (nu + 1) + i];
                let du = g((i + 1).min(nu), j) - g(i.saturating_sub(1), j);
                let dv = g(i, (j + 1).min(nv)) - g(i, j.saturating_sub(1));
                let hint = st.turn * vec3(0.0, a(x(u, v), v) - 0.5, side * 0.3);
                let n = (du.cross(dv) * side * way).normalize_or(hint);
                let mut c = corner(g(i, j), n, du.normalize_or(Vec3::X));
                // Right ones are told apart by where they lie on the map.
                c.uv = vec2(x(u, v) + if side < 0.0 { 10.0 } else { 0.0 }, a(x(u, v), v));
                c
            });
            if fine < 0.12 {
                continue;
            }
            let inner = |u: f32, v: f32| st.put(hide.inner(u, v, side, upper).0);
            let trap = hide.plan.dress.trap.is_some();
            let (kind, more) = if trap { (MAW, 4.0) } else { (GUM, 1.0) };
            sheet(tris, kind, many(120.0 * more), many(70.0 * more), |u, v| {
                let n = crate::bent(inner, u.clamp(0.004, 0.996), v.clamp(0.004, 0.99));
                let down = st.turn * if upper { Vec3::NEG_Y } else { Vec3::Y };
                let n = if n.dot(down) < 0.0 { -n } else { n };
                corner(inner(u, v), n, hide.inner(u, v, side, upper).1)
            });
        }
        if let Some((_, colour)) = hide.plan.dress.jaw.filter(|_| hide.gape > 0.15) {
            let at = |u: f32, v: f32| st.put(hide.curtain(u, v, side).expect("it has one").0);
            sheet(tris, GUM, 220, 220, |u, v| {
                let n = crate::bent(at, u.clamp(0.004, 0.996), v.clamp(0.004, 0.996));
                let hint = st.turn * Vec3::Z * side;
                let bone = hide.curtain(u, v, side).expect("it has one").1;
                let q = vec2(u * 9.0, v * 9.0);
                let own = 1.0 + 0.16 * soft_noise(q) + 0.10 * soft_noise(q * vec2(6.0, 1.0));
                let skin = colour * vec3(0.55, 0.50, 0.40);
                corner(
                    at(u, v),
                    if n.dot(hint) < 0.0 { -n } else { n },
                    skin.lerp(colour, bone) * own,
                )
            });
        }
    }
    if let Some(lure) = hide.plan.dress.lure {
        let start = tris.len();
        let way = lure.way.map(|[x, y]| st.put(vec3(x, y, 0.0)));
        tube(tris, GUM, &way, |t| st.size * lure.round(t), 90, 28);
        let (tip, from) = (way[4], way[0]);
        for c in tris[start..].iter_mut().flat_map(|t| &mut t.c) {
            let far = c.p.distance(tip) / tip.distance(from);
            let own = soft_noise(vec2(c.p.x + c.p.z, c.p.y) * 60.0 / st.size);
            c.colour = foreplay_fauna::bony::Lure::colour(far + 0.02 * own) * (1.0 + 0.4 * own);
        }
    }
    for rod in hide.rods() {
        let start = tris.len();
        let (rows, across) = if fine < 0.12 { (6, 5) } else { (28, 14) };
        let sword = rod.thick > 0.01;
        tube(
            tris,
            TOOTH,
            &rod.way.map(|p| st.put(p)),
            |t| rod.thick * st.size * (1.04 - t).max(0.0).powf(if sword { 0.85 } else { 0.7 }),
            rows,
            across,
        );
        for t in &mut tris[start..] {
            for c in &mut t.c {
                c.colour = rod.colour;
            }
        }
    }
    if fine >= 0.12 {
        let sheath = hide.plan.dress.trap.is_some();
        for (way, thick) in hide.teeth() {
            let start = tris.len();
            let way = way.map(|p| st.put(p));
            tube(
                tris,
                TOOTH,
                &way,
                |t| thick * st.size * (1.02 - t).max(0.0).powf(0.7),
                if sheath { 26 } else { 10 },
                12,
            );
            for c in tris[start..].iter_mut().flat_map(|t| &mut t.c) {
                c.colour = vec3(0.66, 0.63, 0.55);
                if sheath {
                    // Dark skin climbs up a fang from its root.
                    let up = 1.0 - c.p.distance(way[2]) / way[0].distance(way[2]);
                    let own = 0.12 * soft_noise(vec2(c.p.x, c.p.y) * 90.0 / st.size);
                    c.colour = vec3(0.86, 0.84, 0.88)
                        .lerp(vec3(0.075, 0.035, 0.042), smooth(0.46, 0.22, up + own));
                }
            }
        }
    }
}

/// `FAR` turns the breast fin of the far side forward and swings it out, in
/// degrees, as it is on a photograph.
fn far_fin() -> Quat {
    let said = std::env::var("FAR").unwrap_or_default();
    let n: Vec<f32> = said.split(',').filter_map(|v| v.parse().ok()).collect();
    match n[..] {
        [turn, out] => {
            Quat::from_rotation_x(-out.to_radians()) * Quat::from_rotation_z(turn.to_radians())
        }
        _ => Quat::IDENTITY,
    }
}

/// Its beak, fins and eyes.
fn rest(tris: &mut Vec<Tri>, hide: &Hide, st: &Stand, fine: f32) {
    let plan = hide.plan;
    let many = |n: f32| ((n * fine) as usize).max(6);
    for side in [1.0f32, -1.0] {
        for upper in [true, false] {
            if hide.beak(0.0, 0.0, side, upper).is_some() {
                let beak =
                    |u: f32, v: f32| st.put(hide.beak(u, v, side, upper).expect("it has a beak"));
                sheet(tris, TOOTH, many(150.0), many(60.0), |u, v| {
                    let n = crate::bent(beak, u.clamp(0.005, 0.99), v.clamp(0.005, 0.99));
                    let hint = st.turn * vec3(-0.6, 0.0, side);
                    let mut c = corner(
                        beak(u, v),
                        if n.dot(hint) < 0.0 { -n } else { n },
                        vec3(0.62, 0.60, 0.50),
                    );
                    c.uv = vec2(u, v);
                    c
                });
            }
        }
    }
    for f in plan.fins {
        let sides: &[f32] = if f.paired() { &[1.0, -1.0] } else { &[1.0] };
        let fat = f.rays < 1.0;
        for &side in sides {
            // The one on the far side may be held another way than ours.
            let hinge = f.at(plan, 0.5, 0.0, side).0;
            let held = match f.seat {
                Seat::Breast { .. } if side < 0.0 => far_fin(),
                _ => Quat::IDENTITY,
            };
            let at = |u: f32, v: f32| {
                let (p, ray) = f.at(plan, u, v, side);
                let p = hinge + held * (p - hinge);
                (st.put(p), if fat { 0.0 } else { ray })
            };
            let nu = if fat { 60.0 } else { f.rays * 46.0 };
            let skin = plan.dress.fleshy > 0.0 && f.seat == Seat::Tail;
            let (nu, nv) = (many(nu), many(if skin { 420.0 } else { 130.0 }));
            sheet(tris, if fat { FAT } else { FIN }, nu, nv, |u, v| {
                let e = 0.3 / nu as f32;
                let du = at((u + e).min(1.0), v).0 - at((u - e).max(0.0), v).0;
                let g = 0.004;
                let dv = at(u, (v + g).min(1.0)).0 - at(u, (v - g).max(0.0)).0;
                let (p, ray) = at(u, v);
                let film = hide.film(f, u, v, ray);
                let mut c = corner(p, du.cross(dv).normalize_or(Vec3::Z), film.colour);
                c.uv = vec2(film.clear, ray);
                c
            });
        }
    }
    if let Some(f) = plan.finlets {
        for [a, b, tip] in hide.finlets() {
            let n = st.turn * Vec3::Z;
            let c = |p: Vec3| {
                let mut c = corner(st.put(p), n, f.colour);
                c.uv = vec2(0.2, 0.0);
                c
            };
            let mid = a.lerp(tip, 0.6) + (a.lerp(b, 0.2) - a) * -0.6;
            tris.push(Tri {
                c: [c(a), c(b), c(mid)],
                kind: FIN,
            });
            tris.push(Tri {
                c: [c(mid), c(b), c(tip)],
                kind: FIN,
            });
        }
    }
    for (at, gaze, r) in hide.eyes() {
        eye::set(
            tris,
            plan.eye.kind,
            st.put(at),
            [st.way(at, gaze), st.way(at, Vec3::NEG_X)],
            [r * st.size, plan.eye.open * st.size],
            |p| p,
        );
    }
}

/// Sand in ripples, heaped a little against what lies on it.
fn sand(tris: &mut Vec<Tri>, plan: &Plan) {
    let high = |p: Vec2| {
        let x = p.x + 0.45;
        let rim = if (0.0..=1.0).contains(&x) {
            (plan.belly_at(x) + p.y).max(-p.y - plan.back_at(x))
        } else {
            0.2
        };
        let wave = (p.x * 9.0 + 5.0 * p.y + 2.2 * soft_noise(p * 1.3)).sin();
        0.016 * wave * smooth(0.02, 0.35, rim)
            + 0.010 * soft_noise(p * 5.0) * smooth(0.0, 0.2, rim)
            + 0.020 * (-(rim / 0.05).powi(2)).exp()
            - 0.026
    };
    sheet(tris, SAND, 900, 700, |u, v| {
        let p = vec2(-1.6 + 4.2 * u, -3.2 + 4.6 * v);
        let e = 0.004;
        let n = vec3(
            high(p - Vec2::X * e) - high(p + Vec2::X * e),
            2.0 * e,
            high(p - Vec2::Y * e) - high(p + Vec2::Y * e),
        );
        corner(vec3(p.x, high(p), p.y), n.normalize(), Vec3::ONE)
    });
}

/// Places that can be found on a photograph too, for `tools/lay_over.py`.
fn marks(hide: &Hide) {
    let plan = hide.plan;
    let skin = |x: f32, y: f32| {
        // The place on its left side that is this high.
        let near = |a: f32| (hide.skin(x, a, 1.0, a > hide.split(x, true)).y - y).abs();
        let best = (0..=400)
            .map(|k| k as f32 / 400.0)
            .min_by(|a, b| near(*a).total_cmp(&near(*b)));
        let a = best.expect("some place");
        vec3(x, y, hide.skin(x, a, 1.0, a > hide.split(x, true)).z)
    };
    let say = |name: &str, p: Vec3| println!("mark {name} {:.4} {:.4} {:.4}", p.x, p.y, p.z);
    let (eye, _, r) = hide.eyes()[0];
    say("eye", eye);
    println!("mark eyesize {r:.4} 0 0");
    say(
        "snout",
        vec3(hide.front(true), plan.back_at(hide.front(true)), 0.0),
    );
    let lips = plan.mouth.cleft;
    let corner = lips[lips.len() - 1];
    say("mouth", skin(corner[0], corner[1]));
    for (i, n) in plan.nostrils.iter().enumerate() {
        say(&format!("nostril{i}"), skin(n[0], n[1]));
    }
    if plan.dress.trap.is_some() {
        // Both sides of its open jaws, in front and half way back.
        for (name, side) in [("near", 1.0f32), ("off", -1.0)] {
            for upper in [true, false] {
                let which = if upper { "lip" } else { "jaw" };
                for t in [0.0f32, 0.35] {
                    let p = hide.rim(t, side, upper);
                    say(&format!("{which}{name}{t}"), p);
                }
            }
        }
    }
    let far = plan.cover.iter().max_by(|a, b| a[0].total_cmp(&b[0]));
    let far = far.expect("a gill cover");
    say("cover", skin(far[0], far[1]));
    for x in [0.25f32, 0.5, 0.75, 0.96] {
        say(&format!("top{x}"), vec3(x, plan.back_at(x), 0.0));
        say(&format!("low{x}"), vec3(x, plan.belly_at(x), 0.0));
    }
    let mut seen = [0; 3];
    for f in plan.fins {
        let (kind, k) = match f.seat {
            Seat::Back(..) => ("back", 0),
            Seat::Belly(..) => ("vent", 1),
            Seat::Tail => ("tail", 2),
            Seat::Pelvic(..) => {
                say("pelvicroot", f.at(plan, 0.0, 0.0, 1.0).0);
                continue;
            }
            Seat::Breast { .. } => {
                say("breastroot", f.at(plan, 0.0, 0.0, 1.0).0);
                continue;
            }
        };
        seen[k] += 1;
        for (end, u) in [("first", 0.0), ("last", 1.0)] {
            say(
                &format!("{kind}{}{end}", seen[k]),
                f.at(plan, u, 0.0, 1.0).0,
            );
            say(
                &format!("{kind}{}{end}tip", seen[k]),
                f.at(plan, u, 1.0, 1.0).0,
            );
        }
    }
}

/// From where a photograph was taken: `LIKE` is what `tools/lay_over.py` says
/// of it. Three rows of the turn, pixels for one length, where the middle of
/// the fish lies on it, how far the tail swings, and the piece to draw: its
/// corner, width and height.
struct Like {
    turn: Quat,
    big: f32,
    mid: Vec2,
    swing: f32,
    part: [f32; 4],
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
        mid: vec2(n[10], n[11]),
        swing: n[12],
        part: [n[13], n[14], n[15], n[16]],
    }
}

/// Where the sun stood over the photograph.
fn sun_said() -> Option<Vec3> {
    let said = std::env::var("SUN").ok()?;
    let n: Vec<f32> = said.split(',').filter_map(|v| v.parse().ok()).collect();
    (n.len() == 3).then(|| Vec3::from_slice(&n).normalize())
}

/// Where a kind is at home.
#[derive(Clone, Copy, PartialEq)]
enum Home {
    River,
    Reef,
    Blue,
}

fn home(plan: &Plan) -> Home {
    match plan.name {
        "trout" | "koi" | "goldkoi" | "carp" | "kingsalmon" | "piranha" => Home::River,
        "tuna" | "roosterfish" | "dorado" | "sardine" | "anchovy" | "greenjack" | "sunfish"
        | "marlin" | "anglerfish" => Home::Blue,
        _ => Home::Reef,
    }
}

pub fn picture(out: &str, what: &str, plan: &'static Plan, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let mut hide = Hide::new(plan);
    if let Some(gape) = std::env::var("GAPE").ok().and_then(|v| v.parse().ok()) {
        hide.gape = gape;
    }
    let view = what.split_once('-').map_or("", |v| v.1);
    if view == "marks" {
        return marks(&hide);
    }
    let like = (view == "like").then(like);
    let h = like
        .as_ref()
        .map_or(h, |l| (w as f32 * l.part[3] / l.part[2]).round() as usize);
    let home = home(plan);
    let opened = match view {
        "muscles" => Some(false),
        "inside" | "skull" => Some(true),
        _ => None,
    };
    let close =
        matches!(view, "head" | "face") || like.as_ref().is_some_and(|l| l.part[2] < 0.6 * l.big);
    // A sketch needs less.
    let fine = if w < 1100 { 0.5 } else { 1.0 };
    let cut = |n: f32| (n * fine) as usize;
    let map = Map::new(
        &hide,
        [0.0, plan.end(), 0.0, 1.0],
        [cut(4096.0), cut(1800.0)],
    );
    // The face again, much finer.
    let face = close.then(|| {
        let to = plan.cover[4][0] * 1.35;
        Map::new(&hide, [0.0, to, 0.0, 1.0], [cut(4096.0), cut(3600.0)])
    });
    // A flatfish has another skin on the side it lies on.
    let under = plan.right().map(|right| {
        let fine = if plan.dress.unlike {
            [cut(4096.0), cut(1800.0)]
        } else {
            [2048, 900]
        };
        Map::new(&right, [0.0, plan.end(), 0.0, 1.0], fine)
    });
    println!("skin {:.1} s", start.elapsed().as_secs_f32());
    let mut tris = Vec::new();
    let mut rng = Rng(3);
    let me = Stand {
        at: Vec3::ZERO,
        turn: Quat::IDENTITY,
        size: 1.0,
        swing: if close || view == "side" || opened.is_some() {
            0.0
        } else {
            0.20
        },
        beat: 0.0,
        coils: 0.0,
    };
    let coils = if plan.stroke.lag > 1.0 && me.swing > 0.0 {
        1.0
    } else {
        0.0
    };
    let me = Stand { coils, ..me };
    // A flatfish lies on the ground with its eyes up.
    let me = if plan.dress.flat.is_some() && view != "side" && opened.is_none() {
        Stand {
            turn: Quat::from_rotation_x(-PI / 2.0),
            swing: 0.0,
            ..me
        }
    } else {
        me
    };
    let me = like.as_ref().map_or(me, |l| Stand {
        turn: l.turn,
        swing: l.swing,
        coils: 0.0,
        ..me
    });
    build(
        &mut tris,
        &hide,
        &me,
        if close { 1.25 } else { 1.0 } * (0.25 + 0.75 * fine),
        opened,
    );
    if view.is_empty() || view == "school" {
        // A moray keeps to itself.
        let many = if coils > 0.0 {
            0
        } else if view.is_empty() {
            4
        } else {
            26
        };
        for i in 0..many {
            let r = |rng: &mut Rng| rng.next() * 2.0 - 1.0;
            let near = if view.is_empty() { 1.0 } else { 0.8 };
            let at = vec3(
                1.7 * r(&mut rng),
                0.05 + 0.42 * r(&mut rng),
                -near - 2.6 * rng.next(),
            );
            let turn = Quat::from_rotation_y(0.22 * r(&mut rng))
                * Quat::from_rotation_z(0.08 * r(&mut rng));
            let st = Stand {
                at,
                turn,
                size: 0.9 + 0.2 * rng.next(),
                swing: 0.22 * r(&mut rng),
                beat: 3.0 * rng.next() + i as f32,
                coils,
            };
            build(&mut tris, &hide, &st, 0.20 * (0.4 + 0.6 * fine), None);
        }
    }
    let floor = tris.len();
    let lies = plan.dress.flat.is_some() && like.is_none() && view != "side" && opened.is_none();
    if lies {
        sand(&mut tris, plan);
    }
    match home {
        _ if like.is_some() || lies => {}
        Home::River => salmon::bed(&mut tris, &mut rng),
        Home::Reef => garibaldi::reef(&mut tris, &mut rng),
        Home::Blue => {}
    }
    // The ground lies a little under the fish.
    for t in tris[floor..].iter_mut().filter(|_| !lies) {
        for c in &mut t.c {
            c.p += if home == Home::Reef {
                vec3(-0.45, 0.34, 0.0)
            } else {
                vec3(-0.45, 0.10, 0.0)
            };
        }
    }
    println!("{} triangles", tris.len());
    let e = plan.eye.at;
    let low = plan.belly[8][1];
    let mid = |x: f32, y: f32| vec3(x - 0.45, y, 0.0);
    // Room for the whole of it, with its fins.
    let (mut lo, mut hi) = (vec2(-plan.dress.bill[0], 0.0), vec2(1.0, 0.0));
    for i in 0..=20 {
        let x = i as f32 / 20.0;
        lo.y = lo.y.min(plan.belly_at(x));
        hi.y = hi.y.max(plan.back_at(x));
    }
    for f in plan
        .fins
        .iter()
        .filter(|f| !matches!(f.seat, Seat::Breast { .. }))
    {
        for p in f.rim {
            lo = lo.min(Vec2::from(*p));
            hi = hi.max(Vec2::from(*p));
        }
    }
    let whole = (0.275 * (hi.x - lo.x)).max(0.62 * (hi.y - lo.y) * 0.75);
    let heart = 0.5 * (lo + hi);
    let (from, to, wide) = match view {
        "head" if lies => (vec3(-1.0, 0.62, 1.05), vec3(-0.36, 0.0, 0.02), 0.19),
        "face" if lies => (vec3(-1.3, 0.35, 0.35), vec3(-0.38, 0.02, 0.0), 0.17),
        _ if lies => (vec3(-1.4, 1.05, 1.9), vec3(0.12, 0.0, 0.0), 0.36),
        "side" | "muscles" | "inside" => (vec3(0.0, 0.0, 3.0), mid(heart.x, heart.y), whole),
        "head" | "skull" => (
            vec3(-0.55, 0.06, 1.5),
            mid(plan.cover[4][0] * 0.56, 0.5 * (e.y + low * 0.35)),
            plan.cover[4][0] * 0.66,
        ),
        "face" => (
            vec3(-1.5, 0.12, 0.42),
            mid(0.05, 0.4 * e.y),
            plan.cover[4][0] * 0.62,
        ),
        "back" => (vec3(-1.0, 1.6, 1.3), mid(0.52, 0.02), 0.38),
        // As one sees them in a pond.
        "above" => (vec3(-0.45, 2.2, 1.35), mid(0.56, 0.0), 1.12 * whole),
        "tail" => (vec3(0.6, 0.3, 1.8), mid(0.98, 0.0), 0.24),
        "" if coils > 0.0 => (vec3(-1.45, 0.95, 1.9), mid(0.40, 0.0), 0.225),
        _ => (
            vec3(-1.15, 0.18, 2.5),
            mid(heart.x - 0.03, heart.y),
            1.06 * whole,
        ),
    };
    let (from, to, wide) = like.as_ref().map_or((from, to, wide), |l| {
        let [x, y, w, h] = l.part;
        let to = vec2(x + 0.5 * w, y + 0.5 * h) - l.mid;
        let far = 9.0;
        (
            vec3(0.0, 0.0, far),
            vec3(to.x, -to.y, 0.0) / l.big,
            h / l.big / far,
        )
    });
    let (up, level, down) = match home {
        Home::River => (
            vec3(0.62, 0.95, 0.88) * 1.5,
            vec3(0.10, 0.25, 0.22),
            vec3(0.080, 0.085, 0.060),
        ),
        Home::Reef => (
            vec3(0.45, 0.95, 1.10) * 1.0,
            vec3(0.08, 0.27, 0.34),
            vec3(0.085, 0.110, 0.105),
        ),
        Home::Blue => (
            vec3(0.42, 0.84, 1.10) * 1.2,
            vec3(0.045, 0.20, 0.42),
            vec3(0.022, 0.095, 0.210),
        ),
    };
    // Silver shows what is round it: a bright window over it, broken by the
    // waves, and dim water beside.
    // Or daylight on land, for a photograph of one out of the water.
    let day = like.is_some() && std::env::var("DAY").is_ok();
    // Or a diver's flash, which drowns the light from above.
    let lamps = if like.is_some() {
        lamps_said()
    } else {
        Vec::new()
    };
    let flash = !lamps.is_empty();
    let sky = |d: Vec3| {
        if day {
            let cloud = 0.25 * soft_noise(vec2(d.x, d.z) / (d.y.abs() + 0.4) * 1.5);
            // Things stand about, dark and light.
            let round = vec2(d.x.atan2(d.z), d.y);
            let things = 0.55 + 0.75 * smooth(-0.15, 0.20, soft_noise(round * 2.6 + 4.0));
            return (vec3(0.24, 0.22, 0.19) * things).lerp(
                vec3(0.86, 0.92, 1.0) * (1.0 + cloud),
                smooth(0.05, 0.50, d.y + 0.35 * soft_noise(round * 2.0)),
            );
        }
        let dim = if flash { 0.45 } else { 1.0 };
        let wave = soft_noise(vec2(d.x, d.z) / (d.y.abs() + 0.25) * 2.4);
        let k = d.y + 0.10 * wave;
        dim * if k > 0.0 {
            level.lerp(up, smooth(0.10, 0.80, k)) * (1.0 + 0.30 * wave * smooth(0.2, 0.7, k))
        } else {
            level.lerp(down, smooth(0.0, -0.6, k))
        }
    };
    // The water behind it on the photograph.
    let back = std::env::var("BACK").ok().map(|said| {
        let n: Vec<f32> = said.split(',').filter_map(|v| v.parse().ok()).collect();
        Vec3::from_slice(&n)
    });
    let backdrop = |d: Vec3| {
        if day || back.is_some() {
            return back.unwrap_or(Vec3::splat(0.16));
        }
        let k = smooth(
            -0.35,
            0.30,
            d.y + 0.03 * soft_noise(vec2(d.x * 3.0, d.y * 2.0)),
        );
        match home {
            Home::River => vec3(0.020, 0.075, 0.066).lerp(vec3(0.090, 0.235, 0.200), k),
            Home::Reef => vec3(0.008, 0.075, 0.105).lerp(vec3(0.035, 0.250, 0.330), k),
            Home::Blue => vec3(0.002, 0.026, 0.105).lerp(vec3(0.018, 0.180, 0.420), k),
        }
    };
    let weed = if home == Home::Reef {
        garibaldi::WEED
    } else {
        salmon::WEED
    };
    let dull = if plan.dress.arm > 0.0 { 0.85 } else { 0.36 };
    let eye = to + from;
    let near = from.length();
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| {
        // Bright nets that waves throw down through the water.
        let light = if day || flash {
            0.95
        } else {
            0.80 + 0.55 * ripple(c.p) * smooth(-0.2, 0.7, c.n.y)
        };
        let plain = |colour: Vec3, rough: f32, gloss: f32| Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n: c.n,
            film: Vec2::ZERO,
        };
        let mut m = match k {
            SKIN => {
                let right = c.uv.x > 5.0;
                let (x, a) = (c.uv.x - if right { 10.0 } else { 0.0 }, c.uv.y);
                let below = under.as_ref().filter(|_| right).and_then(|m| m.at(x, a));
                let t = below
                    .or_else(|| face.as_ref().and_then(|m| m.at(x, a)))
                    .or_else(|| map.at(x, a))
                    .unwrap_or_default();
                let along = (c.colour - c.n * c.colour.dot(c.n)).normalize_or(Vec3::X);
                let up = along.cross(c.n) * if right { 1.0 } else { -1.0 };
                let slope = t.slope.clamp_length_max(1.2);
                let n = (c.n - along * slope.x - up * slope.y).normalize();
                Matter {
                    n,
                    film: vec2(t.play, -t.silver),
                    ..plain(t.colour * light, t.rough, 0.022)
                }
            }
            // Clear as glass there.
            FIN if c.uv.x > 1.0
                && foreplay_fauna::garibaldi::hash(vec2(
                    c.p.x * 7919.0 + c.p.z * 3571.0,
                    c.p.y * 6907.0,
                )) < c.uv.x - 1.0 =>
            {
                return None;
            }
            FIN => Matter {
                through: c.colour * c.uv.x * 1.5 * light,
                ..plain(
                    c.colour * (1.0 - 0.6 * c.uv.x) * light,
                    if c.uv.x > 0.0 { 0.36 } else { dull },
                    0.022,
                )
            },
            FAT => Matter {
                through: c.colour * c.uv.x,
                ..plain(c.colour * light, 0.38, 0.022)
            },
            BONE..=SOFT => {
                let mm = Corner {
                    p: c.p * 500.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(k, &mm);
                Matter {
                    n,
                    ..plain(colour, rough, gloss)
                }
            }
            GUM => plain(c.colour, 0.30, 0.025),
            MAW => plain(c.colour * light, 0.62, 0.020),
            SAND => {
                let q = vec2(c.p.x, c.p.z);
                let (d, own) = foreplay_fauna::bony::flecks(q / 0.0042, 0.9);
                let grain = vec3(0.36, 0.30, 0.21)
                    .lerp(vec3(0.60, 0.55, 0.46), smooth(0.55, 0.95, own))
                    .lerp(vec3(0.10, 0.075, 0.055), smooth(0.16, 0.05, own));
                let shade =
                    (1.0 - 0.55 * smooth(0.30, 0.62, d)) * (1.0 + 0.14 * soft_noise(q * 6.0));
                let lit = 0.65 + 0.9 * ripple(c.p) * smooth(0.0, 0.8, c.n.y);
                plain(grain * shade * lit, 0.7, 0.02)
            }
            TOOTH => plain(c.colour * light, 0.22, 0.035),
            _ if k == weed => Matter {
                through: c.colour * 0.55,
                ..plain(c.colour * light, 0.45, 0.022)
            },
            _ => {
                let lit = 0.65 + 0.9 * ripple(c.p) * smooth(0.0, 0.8, c.n.y);
                plain(c.colour * lit, 0.70, 0.022)
            }
        };
        let far = (c.p.distance(eye) - near - 0.25).max(0.0);
        if fine > 0.0 && far > 0.0 {
            let murk = 1.0 - (-0.34 * far).exp();
            m.colour = m
                .colour
                .lerp(backdrop((c.p - eye).normalize()) * 0.55, murk);
            m.film.y *= 1.0 - murk;
            m.through *= 1.0 - murk;
        }
        Some(m)
    };
    // The colour of the photographer's lamp.
    let tint = std::env::var("TINT").map_or(Vec3::ONE, |said| {
        let n: Vec<f32> = said.split(',').filter_map(|v| v.parse().ok()).collect();
        Vec3::from_slice(&n)
    });
    let sun = match home {
        _ if day => (
            sun_said().unwrap_or(vec3(-0.30, 0.70, 0.75)),
            vec3(3.0, 2.9, 2.7) * PI * 0.30 * tint,
            0.12,
        ),
        Home::River => (
            vec3(-0.35, 0.85, 0.52),
            vec3(3.2, 3.2, 2.7) * PI * 0.50,
            0.05,
        ),
        Home::Reef => (
            vec3(-0.35, 0.82, 0.60),
            vec3(3.0, 3.1, 2.9) * PI * 0.40,
            0.05,
        ),
        Home::Blue => (
            vec3(-0.30, 0.86, 0.50),
            vec3(2.7, 3.0, 3.1) * PI * 0.46,
            0.07,
        ),
    };
    // The first lamp is the main one, and stands in for the sun.
    let mut lamps = lamps.into_iter();
    let sun = lamps.next().map_or(sun, |(way, edge, light)| {
        let wide = edge.acos();
        (way, light * tint * PI * wide.sin().powi(2), wide)
    });
    let mut scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    scene.lamps = lamps
        .map(|(way, wide, light)| (way, wide, light * tint))
        .collect();
    let lens = Lens {
        eye,
        to,
        view: wide,
        open: match view {
            "head" | "face" | "skull" => 0.006,
            "side" | "muscles" | "inside" | "like" => 0.0,
            _ => 0.012,
        },
        focus: near - if view == "face" { 0.02 } else { 0.05 },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.78);
}
