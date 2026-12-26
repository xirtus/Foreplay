//! Apes and monkeys in their forest.

use crate::eye::{self, AnimalEye};
use crate::trace::{Corner, Lens, Matter, Rng, Scene, Tri};
use crate::{save, smooth};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::primate::game::Rig;
use foreplay_fauna::primate::body::{Body, Build, Frame, On, Stance, mirror, on_knuckles, on_palms};
use foreplay_fauna::primate::coat::{Pelt, Tuft, tuft};
use foreplay_fauna::primate::head::Head;
use foreplay_fauna::primate::{self, Kind};
use foreplay_fauna::shape::{Skin, flow, hash, nets, noise};

#[path = "primate_forest.rs"]
pub mod forest;
#[path = "primate_inside.rs"]
mod inside;

/// How far to the right of the camera, and how high, the sun stands.
const SUN: (f32, f32) = (0.75, 0.62);

pub const HAIR: u16 = 1;
pub const HIDE: u16 = 2;
const MM: f32 = 0.001;

pub fn called(what: &str) -> bool {
    primate::called(what).is_some()
}

fn numbers(name: &str) -> Option<Vec<f32>> {
    let text = std::env::var(name).ok()?;
    Some(text.split(',').filter_map(|v| v.trim().parse().ok()).collect())
}

/// A valley at every whole number, 1 at its floor.
fn fold(u: f32, sharp: f32) -> f32 {
    (1.0 - (u * std::f32::consts::PI).sin().abs()).powf(sharp)
}

/// A box in the space of a bone, and how fine the skin is grown in it.
struct Piece {
    frame: Frame,
    low: Vec3,
    high: Vec3,
    cell: f32,
}

impl Piece {
    fn holds(&self, p: Vec3, margin: f32) -> bool {
        let q = self.frame.own(p);
        q.cmpgt(self.low + margin).all() && q.cmplt(self.high - margin).all()
    }
}

/// The skin, piece by piece: each leaves out what an earlier, finer one has.
fn grow(far: &(dyn Fn(Vec3) -> f32 + Sync), pieces: &[Piece]) -> Vec<Skin> {
    let mut out = Vec::new();
    for (i, piece) in pieces.iter().enumerate() {
        let mut s = nets(piece.low, piece.high, piece.cell, &|p| far(piece.frame.put(p)));
        for p in &mut s.p {
            *p = piece.frame.put(*p);
        }
        for n in &mut s.n {
            *n = piece.frame.turn * *n;
        }
        s.tris.retain(|t| !pieces[..i].iter().any(|f| t.iter().all(|&k| f.holds(s.p[k], 2.0 * piece.cell))));
        out.push(s);
    }
    out
}

/// Eyes with their lids, then the bare face.
fn faces(head: &Head, frame: Frame, cells: [f32; 2]) -> Vec<Piece> {
    let e = head.eye;
    let r = 2.3 * head.ball;
    let k = head.scale;
    let mut out: Vec<Piece> = [1.0, -1.0]
        .map(|s| {
            let at = vec3(e.x * s, e.y, e.z + 0.48 * head.ball);
            Piece { frame, low: at - r, high: at + r, cell: cells[0] * (head.ball / 12.5) }
        })
        .into();
    let mouth = head.mouth;
    out.push(Piece {
        frame,
        low: vec3(-2.1 * mouth[1].x, 1.5 * mouth[0].y, e.z - 40.0 * k),
        high: vec3(2.1 * mouth[1].x, 52.0 * k, (mouth[0].z + 26.0 * k).max(95.0 * k)),
        cell: cells[1] * k.max(0.45),
    });
    out
}

/// The skin of the head alone.
fn skins(head: &Head, cells: [f32; 3]) -> Vec<Skin> {
    let still = Frame { at: Vec3::ZERO, turn: Quat::IDENTITY };
    let mut all = faces(head, still, [cells[0], cells[1]]);
    // `CELL` with a nought for the head: a close look at the eyes.
    if cells[2] > 0.0 {
        all.push(Piece { frame: still, low: vec3(-200.0, -245.0, -270.0) * head.scale, high: vec3(200.0, 205.0, 160.0) * head.scale, cell: cells[2] * head.scale });
    }
    grow(&|p| head.far(p), &all)
}

/// The skin of all of it.
fn hide(body: &Body, cells: [f32; 4]) -> Vec<Skin> {
    let mut all = faces(body.build.head, body.bone(0, On::Head), [cells[0], cells[1]]);
    // The ears are thin.
    let head = body.build.head;
    for s in [1.0, -1.0] {
        let (at, wide) = (head.ear * vec3(s, 1.0, 1.0), Vec3::splat(0.85 * head.ear_size.x));
        all.push(Piece { frame: body.bone(0, On::Head), low: at - wide, high: at + wide, cell: cells[2] * head.scale.max(0.4) });
    }
    for side in 0..2 {
        for on in [On::Hand, On::Foot] {
            let f = body.bone(side, on);
            // The right side is told mirrored.
            let frame = if side == 0 { f } else { Frame { at: mirror(f.at), turn: Quat::from_xyzw(f.turn.x, -f.turn.y, -f.turn.z, f.turn.w) } };
            let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for p in body.rays[side][usize::from(on == On::Foot)].iter().flat_map(|r| r.joints) {
                let q = frame.own(if side == 0 { p } else { mirror(p) });
                (low, high) = (low.min(q), high.max(q));
            }
            let heel = if on == On::Foot { vec3(0.0, 0.0, -90.0 * body.build.size) } else { Vec3::ZERO };
            all.push(Piece { frame, low: low.min(heel) - 34.0 * body.build.size.max(0.5), high: high.max(Vec3::ZERO) + 34.0 * body.build.size.max(0.5), cell: cells[2] * body.build.size.max(0.4) });
        }
    }
    let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for side in 0..2 {
        for f in &body.bones[side] {
            let at = if side == 0 { f.at } else { mirror(f.at) };
            (low, high) = (low.min(at), high.max(at));
        }
    }
    let wide = 300.0 * body.build.size.max(0.4);
    for (p, _) in &body.tail {
        (low, high) = (low.min(*p), high.max(*p));
    }
    let still = Frame { at: Vec3::ZERO, turn: Quat::IDENTITY };
    all.push(Piece { frame: still, low: low - wide, high: high + wide, cell: cells[3] * body.build.size.max(0.35) });
    grow(&|p| body.far(p), &all)
}

/// Where the camera stands: `CAM` is turn about the animal and height of the
/// look in degrees, the middle in millimetres, and the height of the picture.
fn camera(or: [f32; 6]) -> (Vec3, Vec3, f32) {
    let c = numbers("CAM").unwrap_or_else(|| or.to_vec());
    let (y, p) = (c[0].to_radians(), c[1].to_radians());
    (vec3(y.sin() * p.cos(), p.sin(), y.cos() * p.cos()), vec3(c[2], c[3], c[4]) * MM, c[5] * MM)
}

/// The grown form, grey.
fn clay(out: &str, body: &Body, (w, h): (usize, usize), rays: usize) {
    let cells = numbers("CELL").unwrap_or_else(|| vec![1.6, 2.4, 2.4, 8.0]);
    let mut tris: Vec<Tri> = Vec::new();
    for grown in hide(body, [cells[0], cells[1], cells[2], cells[3]]) {
        let c = |i: usize| Corner { p: grown.p[i] * MM, n: grown.n[i], colour: Vec3::splat(0.32), uv: Vec2::ZERO };
        tris.extend(grown.tris.iter().map(|t| Tri { c: t.map(c), kind: HIDE }));
    }
    let matter = |_: u16, c: &Corner, _: bool, _: f32| Some(Matter { colour: c.colour, through: Vec3::ZERO, rough: 0.6, gloss: 0.03, n: c.n, film: Vec2::ZERO });
    let sky = |d: Vec3| Vec3::splat(0.25 + 0.55 * smooth(-0.3, 0.9, d.y));
    let behind = |_: Vec3| vec3(0.10, 0.14, 0.08);
    let (way, to, tall) = camera([90.0, 5.0, 0.0, 600.0, 400.0, 1500.0]);
    let scene = Scene::new(tris, &matter, &sky, &behind, (way + vec3(0.2, 1.0, 0.3), Vec3::splat(1.4), 0.10));
    let far = 7.0;
    let lens = Lens { eye: to + way * far, to, view: tall / far, open: 0.0, focus: far };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.8);
}

/// Bare black skin, `p` in millimetres of the head at rest. `uv` holds how wet
/// it is. `fine` is the width of a pixel there, in millimetres.
pub fn bare(p: Vec3, c: &Corner, fine: f32, deep: f32) -> Matter {
    let wet = c.uv.x;
    let near = smooth(0.80, 0.22, fine) * (1.0 - wet);
    // Fine lines that cross, none of them straight or everywhere: some run
    // on for a while and make creases, the rest break the skin into grains.
    let w = flow(p * 0.35) * 0.9 + flow(p * 1.1) * 0.35;
    let some = |k: f32, at: f32| (0.55 + 1.1 * noise(p * k + at)).clamp(0.0, 1.0);
    let (long, short, tiny) = (some(0.21, 3.0), some(0.33, 17.0), some(0.5, 31.0));
    let line = |q: Vec3| {
        let a = fold(q.dot(vec3(0.20, 0.42, 0.12)) + 0.8 * w.x, 3.0) * long;
        let b = fold(q.dot(vec3(-0.62, 0.55, -0.35)) + w.y, 2.0) * 0.5 * short;
        let c = fold(q.dot(vec3(0.95, 0.70, 0.35)) + w.z, 1.6) * 0.32 * tiny;
        a + b + c
    };
    let e = 0.08;
    let h = line(p);
    let tilt = vec3(line(p + Vec3::X * e) - h, line(p + Vec3::Y * e) - h, line(p + Vec3::Z * e) - h) / e;
    let tilt = tilt - c.n * tilt.dot(c.n);
    let grain = flow(p * 3.1) * 0.09 + flow(p * 1.2) * 0.05;
    let shade = 1.0 - 0.35 * deep * h.min(1.0) * near + 0.20 * noise(p * 0.08);
    Matter {
        colour: c.colour * shade,
        through: Vec3::ZERO,
        rough: 0.50 - 0.38 * wet + 0.06 * noise(p * 0.11),
        gloss: 0.045,
        n: (c.n + (tilt * 0.17 * deep + grain) * near).normalize(),
        film: Vec2::ZERO,
    }
}

/// Light of a clearing in the forest: a bright opening overhead and before the
/// animal, leaves with holes in them, dark trunks and ground.
pub fn clearing(d: Vec3) -> Vec3 {
    let leaf = noise(d * 9.0) + 0.6 * noise(d * 21.0 + 5.0);
    let up = d.y + 0.16 * leaf + 0.18 * d.z;
    let sky = vec3(1.05, 1.15, 1.30) * smooth(0.52, 0.70, up);
    let gap = vec3(0.9, 1.0, 0.8) * smooth(0.55, 0.95, leaf) * smooth(-0.05, 0.25, d.y);
    let green = vec3(0.10, 0.15, 0.06) * (1.0 + 0.8 * leaf).max(0.2) * smooth(-0.35, 0.3, d.y);
    let trunk = 1.0 - 0.6 * smooth(0.35, 0.6, noise(vec3(d.x * 7.0, d.y * 0.8, d.z * 7.0)));
    (vec3(0.05, 0.045, 0.03) + green * trunk + gap * 0.6 + sky) * 1.5
}

/// The bare head, seen as one photograph sees it: `POSE` is a turn, where the
/// middle of the eyes falls in the picture, and pixels a millimetre.
fn study(out: &str, head: &Head, who: AnimalEye, w: usize, rays: usize, grey: bool) {
    let pose = numbers("POSE").unwrap_or_else(|| vec![1., 0., 0., 0., 1., 0., 0., 0., 1., 280., 330., 2.1, 560., 800.]);
    let cells = numbers("CELL").unwrap_or_else(|| vec![0.8, 1.6, 2.4]);
    let turn = Mat3::from_cols_slice(&pose[..9]).transpose();
    let (tx, ty, scale, pw, ph) = (pose[9], pose[10], pose[11], pose[12], pose[13]);
    let mut tris: Vec<Tri> = Vec::new();
    for grown in skins(head, [cells[0], cells[1], cells[2]]) {
        let c = |i: usize| {
            let p = grown.p[i];
            let m = head.local(p);
            let wet = smooth(1.12, 1.0, head.slit(m)) * smooth(head.ball + 2.4, head.ball + 1.2, (m - head.eye).length());
            Corner { p: turn * p * MM, n: turn * grown.n[i], colour: if grey { Vec3::splat(0.32) } else { vec3(0.022, 0.020, 0.021) }, uv: vec2(wet, 0.0) }
        };
        tris.extend(grown.tris.iter().map(|t| Tri { c: t.map(c), kind: HIDE }));
    }
    println!("{} triangles", tris.len());
    for s in [1.0, -1.0] {
        let side = vec3(s, 1.0, 1.0);
        eye::set(&mut tris, who, head.eye * side, [head.gaze() * side, Vec3::NEG_X * s], [head.ball, 0.70 * head.ball], |p| turn * p * MM);
    }
    let back = turn.transpose();
    let matter = |_: u16, c: &Corner, _: bool, fine: f32| {
        if grey {
            return Some(Matter { colour: c.colour, through: Vec3::ZERO, rough: 0.45, gloss: 0.04, n: c.n, film: Vec2::ZERO });
        }
        let own = Corner { n: back * c.n, ..*c };
        let m = bare(back * c.p / MM, &own, fine / MM, 1.0);
        Some(Matter { n: turn * m.n, ..m })
    };
    let sky = |d: Vec3| if grey { vec3(0.24, 0.29, 0.21) + vec3(0.60, 0.64, 0.72) * smooth(-0.1, 0.9, d.y) } else { clearing(d) };
    let behind = |_: Vec3| vec3(0.10, 0.14, 0.08);
    let sun = if grey { Vec3::splat(1.6) } else { vec3(3.6, 3.4, 3.1) };
    let scene = Scene::new(tris, &matter, &sky, &behind, (vec3(-0.5, 0.75, 0.6), sun, 0.10));
    let to = vec3((0.5 * pw - tx) / scale, (ty - 0.5 * ph) / scale, 0.0) * MM;
    let far = 5.0;
    let lens = Lens { eye: to + Vec3::Z * far, to, view: ph / scale * MM / far, open: 0.0, focus: far };
    let h = (w as f32 * ph / pw) as usize;
    save(out, &scene.picture(&lens, (w, h), rays), w, if grey { 0.8 } else { 1.0 });
}

/// Skin and hair over a whole animal, in metres.
pub fn clothe(tris: &mut Vec<Tri>, body: &Body, pelt: Pelt, cells: [f32; 4], hairs: usize) {
    let grown = hide(body, cells);
    let head = body.build.head;
    let skull = body.bone(0, On::Head);
    let hands = std::thread::available_parallelism().map_or(4, usize::from);
    let coats: Vec<Vec<Tuft>> = grown
        .iter()
        .map(|s| {
            let part = s.p.len().div_ceil(hands).max(1);
            std::thread::scope(|t| {
                let all: Vec<_> = s.p.chunks(part).zip(s.n.chunks(part)).map(|(p, n)| t.spawn(move || p.iter().zip(n).map(|(&p, &n)| tuft(body, pelt, p, n)).collect::<Vec<_>>())).collect();
                all.into_iter().flat_map(|h| h.join().expect("a coat grew")).collect()
            })
        })
        .collect();
    let near = numbers("NEAR").map_or(1.0, |v| v[0]);
    // How many hairs each face of the skin bears.
    let mut share: Vec<(usize, [usize; 3], f32)> = Vec::new();
    for (k, (s, coat)) in grown.iter().zip(&coats).enumerate() {
        let c = |i: usize| {
            let q = head.local(skull.own(s.p[i]));
            let wet = if (q - head.eye).length() < 2.0 * head.ball { smooth(1.12, 1.0, head.slit(q)) * smooth(head.ball + 2.4, head.ball + 1.2, (q - head.eye).length()) } else { 0.0 };
            let fur = smooth(2.0, 2.0 + 12.0 * body.build.size.max(0.4), coat[i].long) * coat[i].thick.min(1.0);
            Corner { p: s.p[i] * MM, n: s.n[i], colour: coat[i].skin.lerp(coat[i].colour.lerp(coat[i].pale, 0.5 * coat[i].silver) * (0.5 + 0.35 * smooth(0.25, 0.6, coat[i].colour.y)), fur), uv: vec2(wet, fur) }
        };
        for t in &s.tris {
            tris.push(Tri { c: t.map(c), kind: HIDE });
            let long = (coat[t[0]].long + coat[t[1]].long + coat[t[2]].long) / 3.0;
            if long > 1.0 {
                let area = (s.p[t[1]] - s.p[t[0]]).cross(s.p[t[2]] - s.p[t[0]]).length() * 0.5;
                // `NEAR`: how much of the hair grows far from the head.
                let far = if skull.at.distance(s.p[t[0]]) > 420.0 * body.build.size { near } else { 1.0 };
                share.push((k, *t, far * area * coat[t[0]].thick * (40.0 / long).clamp(0.6, 5.0)));
            }
        }
    }
    let all: f32 = share.iter().map(|s| s.2).sum();
    let each = hairs as f32 / all;
    let fine = body.build.size.clamp(0.3, 1.0).sqrt();
    let part = share.len().div_ceil(hands).max(1);
    let (grown, coats) = (&grown, &coats);
    let more: Vec<Vec<Tri>> = std::thread::scope(|scope| {
        let all: Vec<_> = share
            .chunks(part)
            .enumerate()
            .map(|(i, share)| {
                scope.spawn(move || {
                    let mut rng = Rng(77 + i as u64 * 7919);
                    let (mut out, mut due) = (Vec::new(), 0.0);
                    for (k, t, a) in share {
                        due += a * each;
                        while due >= 1.0 {
                            due -= 1.0;
                            let (mut u, mut v) = (rng.next(), rng.next());
                            if u + v > 1.0 {
                                (u, v) = (1.0 - u, 1.0 - v);
                            }
                            let w = [1.0 - u - v, u, v];
                            let (s, coat) = (&grown[*k], &coats[*k]);
                            let mix = |f: &dyn Fn(usize) -> Vec3| -> Vec3 { (0..3).map(|j| f(t[j]) * w[j]).sum() };
                            let rest = mix(&|i| vec3(coat[i].long, coat[i].silver, 0.0));
                            let own = Tuft { long: rest.x, silver: rest.y, lie: mix(&|i| coat[i].lie), colour: mix(&|i| coat[i].colour), pale: mix(&|i| coat[i].pale), ..coat[t[0]] };
                            hair(&mut out, mix(&|i| s.p[i]), mix(&|i| s.n[i]).normalize_or(Vec3::Y), &own, fine, &mut rng);
                        }
                    }
                    out
                })
            })
            .collect();
        all.into_iter().map(|h| h.join().expect("hair grew")).collect()
    });
    for m in more {
        tris.extend(m);
    }
}

/// One hair, `root` in millimetres: it leaves the skin along its lie, is drawn
/// a little to its lock, and sinks under its own weight. `fine` is how thick
/// hair and locks are beside an ape's.
fn hair(tris: &mut Vec<Tri>, root: Vec3, n: Vec3, coat: &Tuft, fine: f32, rng: &mut Rng) {
    let lie = (coat.lie - n * coat.lie.dot(n)).normalize_or(n.any_orthonormal_vector());
    let size = (4.0 + 0.09 * coat.long) * fine;
    let cell = (root / size).floor();
    let mut lock = (f32::MAX, Vec3::ZERO, 0.0);
    for k in 0..27 {
        let c = cell + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let at = (c + vec3(hash(c), hash(c + 71.0), hash(c - 53.0))) * size;
        let far = at.distance_squared(root);
        if far < lock.0 {
            lock = (far, at, hash(c + 13.0));
        }
    }
    let to = lock.1 - root;
    let to = to - n * to.dot(n);
    let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
    let wild = flow(root * 0.009) * 0.35 + flow(root * 0.035) * 0.22 + flow(lock.1 * 0.37) * 0.20;
    let way = lie + wild + own * 0.42;
    let way = (way - n * way.dot(n)).normalize_or(lie);
    let lift = 0.30 + 0.30 * rng.next() + 0.15 * lock.2;
    let start = (way + n * lift).normalize();
    let long = coat.long * (0.75 + 0.45 * lock.2) * (0.45 + 0.55 * rng.next().sqrt());
    // Long hair hangs; what lies on top is held by the skin.
    let down = Vec3::NEG_Y - n * (-n.y).min(0.0);
    let hang = down * (long / 130.0).min(0.9) * 0.75 - n * 0.16;
    let bow = flow(lock.1 * 0.2 + 9.0) * 0.12 + own * 0.12;
    let at = |t: f32| root + (start * t + hang * t * t + bow * (t * 3.0).sin() * t * 0.4) * long + to * 0.55 * t * (0.28 * long / size).min(1.0);
    let half = (0.075 + 0.05 * rng.next()) * (0.55 + 0.012 * long.min(70.0)) * thick() * fine * (0.45 + 0.55 * smooth(3.5, 14.0, long));
    let pale = rng.next() < coat.silver;
    let shade = (0.75 + 0.5 * rng.next()) * (0.85 + 0.3 * lock.2);
    let colour = if pale { coat.pale * (0.45 + 0.75 * rng.next()) } else { coat.colour };
    let roll = Quat::from_axis_angle(start, (rng.next() - 0.5) * 2.6);
    let side = roll * start.cross(n).normalize_or(Vec3::X);
    let face = side.cross(start);
    let face = if face.dot(n) < 0.0 { -face } else { face };
    let steps = if long > 45.0 { 5 } else if long > 12.0 { 4 } else { 2 };
    let c = |t: f32, x: f32| Corner {
        p: (at(t) + side * half * (1.0 - 0.85 * t * t * t) * x) * MM,
        // Round, not a ribbon.
        n: (face + side * x * 1.1).normalize(),
        colour: colour * shade * if pale { 0.55 + 0.45 * t } else { 0.8 + 0.4 * t },
        uv: Vec2::ZERO,
    };
    for i in 0..steps {
        let [t, e] = [i, i + 1].map(|i| i as f32 / steps as f32);
        tris.push(Tri { c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)], kind: HAIR });
        if i + 1 < steps {
            tris.push(Tri { c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)], kind: HAIR });
        }
    }
}

/// `THICK`: fewer hairs are drawn wider in small pictures.
fn thick() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| numbers("THICK").map_or(1.0, |v| v[0]))
}

/// The camera for a whole animal: which way it looks from, at what, and the
/// height of the picture.
fn seen(body: &Body) -> (Vec3, Vec3, f32) {
    let (way, to, tall) = camera([35.0, 6.0, 0.0, 600.0, 450.0, 1500.0]);
    let Some(pose) = numbers("POSE") else { return (way, to, tall) };
    // As one photograph sees the head.
    let skull = body.bone(0, On::Head);
    let back = Mat3::from_cols_slice(&pose[..9]);
    let (tx, ty, scale, pw, ph) = (pose[9], pose[10], pose[11], pose[12], pose[13]);
    (skull.turn * (back * Vec3::Z), skull.put(back * vec3((0.5 * pw - tx) / scale, (ty - 0.5 * ph) / scale, 0.0)) * MM, ph / scale * MM)
}

/// Draws an animal that `tris` hold where its kind lives.
fn picture_of(out: &str, body: &Body, kind: &Kind, mut tris: Vec<Tri>, matter: &(dyn Fn(u16, &Corner, bool, f32) -> Option<Matter> + Sync), (w, h): (usize, usize), rays: usize) {
    let (way, to, tall) = seen(body);
    if std::env::var("PLAIN").is_ok() {
        // To judge a form, before grey.
        let sky = |d: Vec3| Vec3::splat(0.20 + 0.5 * smooth(-0.4, 0.9, d.y));
        let behind = |_: Vec3| Vec3::splat(0.12);
        let scene = Scene::new(tris, matter, &sky, &behind, (way + way.cross(Vec3::Y) * 0.8 + Vec3::Y * 0.8, Vec3::splat(1.8), 0.10));
        let lens = Lens { eye: to + way * 7.0, to, view: tall / 7.0, open: 0.0, focus: 7.0 };
        return save(out, &scene.picture(&lens, (w, h), rays), w, 0.8);
    }
    let floor = forest::grow(&mut tris, body, way, kind);
    println!("{} triangles", tris.len());
    let behind = |d: Vec3| forest::behind(d);
    let scene = Scene::new(tris, matter, &clearing, &behind, (way + way.cross(Vec3::Y) * SUN.0 + Vec3::Y * SUN.1, vec3(4.2, 3.9, 3.4), 0.14));
    let far = 7.0;
    let mut eye = to + way * far;
    eye.y = eye.y.max(floor(eye.x, eye.z) + 0.25);
    let lens = Lens { eye, to, view: tall / far, open: 0.022 * (tall / 0.6).clamp(0.4, 1.3), focus: (eye - body.bone(0, On::Head).at * MM).dot(way) };
    // `LIGHT`: how long the film is lit, less for a pale animal.
    let lit = numbers("LIGHT").map_or(1.0, |v| v[0]);
    save(out, &scene.picture(&lens, (w, h), rays), w, lit);
}

/// The whole animal, alive.
fn alive(out: &str, body: &Body, kind: &Kind, who: AnimalEye, size: (usize, usize), rays: usize) {
    let cells = numbers("CELL").unwrap_or_else(|| vec![0.5, 1.0, 1.5, 8.0]);
    let hairs = numbers("HAIRS").map_or(1_200_000, |v| v[0] as usize);
    let mut tris: Vec<Tri> = Vec::new();
    let head = body.build.head;
    let skull = body.bone(0, On::Head);
    clothe(&mut tris, body, kind.pelt, [cells[0], cells[1], cells[2], cells[3]], hairs);
    for s in [1.0, -1.0] {
        let side = vec3(s, 1.0, 1.0);
        eye::set(&mut tris, who, head.eye * side, [head.gaze() * side, Vec3::NEG_X * s], [head.ball, 0.70 * head.ball], |p| skull.put(p) * MM);
    }
    let matter = |kind: u16, c: &Corner, _: bool, fine: f32| {
        if let Some(m) = forest::matter(kind, c, fine) {
            return Some(m);
        }
        if kind == HAIR {
            return Some(Matter { colour: c.colour, through: c.colour * (0.35 + 0.20 * smooth(0.25, 0.6, c.colour.y)), rough: 0.40, gloss: 0.046, n: c.n, film: Vec2::ZERO });
        }
        let back = skull.turn.inverse();
        let own = Corner { n: back * c.n, ..*c };
        // Lines are finer on small faces.
        let k = head.scale.sqrt();
        // The large apes are the most wrinkled.
        let m = bare(skull.own(c.p / MM) / k, &own, fine / MM / k, 1.0 + 0.7 * smooth(0.85, 1.0, head.scale));
        Some(Matter { n: skull.turn * m.n, ..m })
    };
    picture_of(out, body, kind, tris, &matter, size, rays);
}

/// The body that games get, in its pose or as it is at rest.
fn played(out: &str, kind: &Kind, rest: bool, size: (usize, usize), rays: usize) {
    let rig = Rig::new(kind);
    let grown = kind.grow(1.0, numbers("LOCKS").map_or(60_000, |v| v[0] as usize));
    println!("{}: {} vertices, {} triangles", kind.name, grown.vertices.len(), grown.indices.len() / 3);
    let stance = stance(kind, &rig.build);
    let mut pose = rig.pose(&stance);
    if rest {
        pose.joints = grown.rest.iter().map(|&p| (Quat::IDENTITY, p)).collect();
    }
    let at = grown.posed(&pose);
    let locks = |i: u32| grown.locks.iter().any(|l| l.contains(&i));
    let c = |i: u32| Corner { p: at[i as usize].0, n: at[i as usize].1, colour: grown.vertices[i as usize].colour, uv: vec2(grown.vertices[i as usize].rough, 0.0) };
    let tris: Vec<Tri> = grown.indices.chunks_exact(3).map(|t| Tri { c: [t[0], t[1], t[2]].map(c), kind: if locks(t[0]) { HAIR } else { HIDE } }).collect();
    let matter = |kind: u16, c: &Corner, _: bool, fine: f32| {
        if let Some(m) = forest::matter(kind, c, fine) {
            return Some(m);
        }
        Some(Matter { colour: c.colour, through: Vec3::ZERO, rough: c.uv.x, gloss: 0.045, n: c.n, film: Vec2::ZERO })
    };
    picture_of(out, &Body::new(rig.build.clone(), &stance), kind, tris, &matter, size, rays);
}

/// Its own pose, or on all fours as one photograph shows it, to lay the two
/// over each other: `HOLD` is 1 for palms and 0 for knuckles, the eyes over and
/// before the shoulders, nod, arch of the back, turn and roll of the head, and
/// how much further back or ahead feet and hands are, in lengths of the trunk.
fn stance(kind: &Kind, build: &Build) -> Stance {
    let Some(h) = numbers("HOLD") else { return (kind.stands)(build) };
    let on = if h[0] > 0.5 { on_palms } else { on_knuckles };
    let mut s = on(build, [h[1], h[2]], h[3], h[4]);
    s.head = Quat::from_rotation_y(h[5]) * s.head * Quat::from_rotation_z(h[6]);
    for (reach, by) in s.feet.iter_mut().chain(&mut s.hands).zip(&h[7..]) {
        reach.at.z += by * build.shoulder.y;
    }
    s
}

pub fn picture(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let kind = primate::called(what).expect("a kind we have");
    let who = kind.sight;
    let build = kind.shape.build();
    let within = what.rsplit_once('-').map(|w| w.1).filter(|w| ["bones", "muscles", "organs", "skull"].contains(w));
    if what.contains("-game") {
        return played(out, kind, what.ends_with("-rest"), (w, h), rays);
    }
    if what == kind.name || what.ends_with("-form") || within.is_some() {
        let stance = stance(kind, &build);
        let body = Body::new(build, &stance);
        if let Some(what) = within {
            inside::draw(out, &body, kind, who, what, (w, h), rays);
        } else if what == kind.name {
            alive(out, &body, kind, who, (w, h), rays);
        } else {
            clay(out, &body, (w, h), rays);
        }
    } else {
        study(out, build.head, who, w, rays, what.ends_with("-clay"));
    }
}
