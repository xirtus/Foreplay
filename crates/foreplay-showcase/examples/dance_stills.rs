//! Two people of the cast dance in a ballroom, in real clothes that swing
//! along. Photographed on the processor.
//!
//!   cargo run --release -p foreplay-showcase --example dance_stills -- OUT waltz Cyrus Signe TIME[,TIME..] [WIDTH HEIGHT RAYS] [DEGREES[,DEGREES..]] [HEIGHT_LOOKED_AT] [FIELD] [EDGE]
//!
//! Times are seconds into the music. `FROM..TO@FPS` instead of times makes the
//! frames of a clip, taken from one spot in the room by a camera that turns
//! after them; `OUT` gets the number and `.ppm`. The empty room is then
//! photographed once, very wide, as `OUTroom.ppm`, and used again when it is
//! there already, so that its grain can be cleaned in between; each frame only
//! takes the couple, and what they change on the floor around them.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::dance::{Dance, Floor, Style};
use foreplay_motion::duo::Together;
use foreplay_people::{FaceMuscles, Partner};
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::things::{BRASS, OAK, WALNUT};

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use photo::{Camera, Lamp, Scene, Stuff, noise};
use set::*;
use wear::Clothes;

const HALF: Vec3 = Vec3::new(6.2, 4.3, 5.2);

/// One floor board: its top, a hair hollow, and the eased edges round it.
fn board(s: &mut Set, at: Vec3, turn: Quat, half: Vec3, c: Vec3, stuff: Stuff) {
    let ease = 0.0016;
    let corner = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)];
    let tilt = v(noise(at * 7.0) - 0.5, 0.0, noise(at * 11.0) - 0.5) * 0.006;
    let up = (Vec3::Y + tilt).normalize();
    let (mut p, mut n) = (vec![], vec![]);
    for (x, z) in corner {
        let top = v(x * (half.x - ease), 0.0, z * (half.z - ease));
        p.push(at + turn * (top - Vec3::Y * tilt.dot(top)));
        n.push(turn * (up + v(x, 0.0, z) * 0.02).normalize());
    }
    for (x, z) in corner {
        p.push(at + turn * v(x * half.x, -ease * 1.4, z * half.z));
        n.push(turn * v(x, 0.8, z).normalize());
    }
    let mut tris = vec![[0u32, 1, 2], [0, 2, 3]];
    for i in 0..4 {
        let k = (i + 1) % 4;
        tris.extend([[i, i + 4, k], [k, i + 4, k + 4]]);
    }
    s.scene.add(&p, &n, &[c; 8], tris.into_iter(), |_| stuff);
}

/// A small ballroom: herringbone oak, panelled walls with pilasters, tall
/// windows behind velvet, two chandeliers.
fn ballroom(s: &mut Set) {
    let wax = Stuff::Solid { rough: 0.32, coat: 0.55 };
    // Herringbone, lying at 45 degrees to the walls: `N` boards wide is one long.
    const N: i32 = 6;
    let wide = 0.092;
    let slant = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
    let mut lay = |a: f32, b: f32, along: bool, key: i32| {
        let mid = slant * v(a * wide, 0.0, b * wide);
        if mid.x.abs() > HALF.x + 0.3 || mid.z.abs() > HALF.z + 0.3 {
            return;
        }
        let own = noise(v(a * 3.7, b * 8.1, key as f32));
        let red = noise(v(b * 5.3, a * 2.9, 7.0));
        let (l, w) = (N as f32 * wide * 0.5 - 0.0005, wide * 0.5 - 0.0005);
        let half = if along { v(l, 0.011, w) } else { v(w, 0.011, l) };
        let dye = OAK * v(0.52 + 0.40 * own, 0.47 + 0.38 * own + 0.04 * red, 0.42 + 0.34 * own + 0.06 * red);
        board(s, mid - Vec3::Y * 0.0007 * own, slant, half, dye, wax);
    };
    for r in -100i32..100 {
        for m in -9..=9 {
            let n = N as f32;
            lay(r as f32 + 2.0 * n * m as f32 + n * 0.5, r as f32 + 0.5, true, 1);
            lay(r as f32 + 0.5, r as f32 + 2.0 * n * m as f32 - n + 1.0 - n * 0.5, false, 2);
        }
    }
    // What shows between the boards.
    s.block(v(-HALF.x - 0.5, -0.08, -HALF.z - 0.5), v(HALF.x + 0.5, -0.022, HALF.z + 0.5), 0.002, WALNUT * 0.4, Stuff::Wood);

    let plaster = Stuff::Solid { rough: 0.8, coat: 0.25 };
    let (cream, sage) = (v(0.62, 0.55, 0.44), v(0.20, 0.27, 0.23));
    let gilt = Stuff::Metal { rough: 0.34 };
    for (side, reach, half) in [(0, HALF.z, HALF.x), (1, HALF.x, HALF.z), (2, HALF.z, HALF.x), (3, HALF.x, HALF.z)] {
        let q = Quat::from_rotation_y(side as f32 * std::f32::consts::FRAC_PI_2);
        // Boxes on this wall: along it, up, and out into the room.
        let mut on = |x: [f32; 2], y: [f32; 2], out: [f32; 2], r: f32, c: Vec3, stuff: Stuff| {
            let mid = v((x[0] + x[1]) * 0.5, (y[0] + y[1]) * 0.5, -reach + (out[0] + out[1]) * 0.5);
            let half = v((x[1] - x[0]) * 0.5, (y[1] - y[0]) * 0.5, (out[1] - out[0]) * 0.5);
            let first = s.scene.len();
            s.block(-half, half, r, c, stuff);
            s.scene.place(first, q * mid, q);
        };
        let bays = (half * 2.0 / 2.05).round() as i32;
        let bay = half * 2.0 / bays as f32;
        for i in 0..bays {
            let (a, b) = (-half + i as f32 * bay, -half + (i + 1) as f32 * bay);
            let (l, r) = (a + 0.24, b - 0.24);
            // Dado: two raised fields between rails.
            on([a, b], [0.0, 0.92], [-0.10, 0.0], 0.01, cream * 0.9, plaster);
            on([l, r], [0.27, 0.80], [-0.01, 0.022], 0.016, cream, plaster);
            on([l + 0.07, r - 0.07], [0.34, 0.73], [0.0, 0.036], 0.012, cream * 1.05, plaster);
            let window = side % 2 == 0 && i % 2 == 1;
            if window {
                on([a, l - 0.02], [0.92, 3.4], [-0.10, 0.0], 0.01, sage, plaster);
                on([r + 0.02, b], [0.92, 3.4], [-0.10, 0.0], 0.01, sage, plaster);
                for x in [l, r] {
                    on([x - 0.045, x + 0.045], [0.92, 3.38], [-0.12, 0.05], 0.014, cream, plaster);
                }
                on([l, r], [3.30, 3.42], [-0.12, 0.06], 0.014, cream, plaster);
                on([l - 0.05, r + 0.05], [0.90, 0.965], [-0.10, 0.09], 0.012, cream, plaster);
                for k in 1..3 {
                    let x = l + (r - l) * k as f32 / 3.0;
                    on([x - 0.014, x + 0.014], [0.96, 3.32], [-0.08, -0.03], 0.006, cream, plaster);
                }
                for k in 1..5 {
                    let y = 0.96 + 2.35 * k as f32 / 5.0;
                    on([l, r], [y - 0.013, y + 0.013], [-0.08, -0.034], 0.006, cream, plaster);
                }
            } else {
                on([a, b], [0.92, 3.4], [-0.10, 0.0], 0.01, sage, plaster);
                // A gilded frame round a darker field.
                for (x, y) in [([l, r], [1.12, 1.16]), ([l, r], [3.16, 3.20]), ([l, l + 0.04], [1.12, 3.20]), ([r - 0.04, r], [1.12, 3.20])] {
                    on(x, y, [-0.01, 0.026], 0.012, BRASS * 0.9, gilt);
                }
                on([l + 0.06, r - 0.06], [1.18, 3.14], [-0.02, 0.010], 0.008, sage * 0.82, plaster);
            }
            // Pilasters with a base and a capital.
            on([a - 0.13, a + 0.13], [0.0, 3.4], [-0.05, 0.060], 0.012, cream, plaster);
            for k in -2..=2 {
                let x = a + k as f32 * 0.043;
                on([x - 0.011, x + 0.011], [0.42, 3.10], [0.02, 0.074], 0.010, cream * 1.04, plaster);
            }
            on([a - 0.16, a + 0.16], [0.0, 0.26], [-0.05, 0.095], 0.016, cream, plaster);
            on([a - 0.17, a + 0.17], [3.20, 3.30], [-0.05, 0.105], 0.020, BRASS, gilt);
            on([a - 0.19, a + 0.19], [3.30, 3.42], [-0.05, 0.125], 0.020, cream, plaster);
        }
        on([-half, half], [0.90, 0.955], [-0.05, 0.050], 0.016, cream, plaster);
        on([-half, half], [0.0, 0.17], [-0.05, 0.040], 0.014, cream * 0.95, plaster);
        for (y, out) in [(3.40, 0.13), (3.52, 0.19), (3.66, 0.27)] {
            on([-half, half], [y, y + 0.13], [-0.05, out], 0.030, cream, plaster);
        }
        // Velvet drawn before the windows, on a rail.
        for i in (0..bays).filter(|i| side % 2 == 0 && i % 2 == 1) {
            let (l, r) = (-half + i as f32 * bay + 0.17, -half + (i + 1) as f32 * bay - 0.17);
            for (from, to, key) in [(l, (l + r) * 0.5 + 0.02, 3.0f32), ((l + r) * 0.5 - 0.02, r, 8.0)] {
                let own = side as f32 * 5.0 + i as f32 + key;
                s.sheet(40, 260, false, v(0.105, 0.016, 0.022), Stuff::Solid { rough: 0.85, coat: 0.5 }, |row, col| {
                    let (h, u) = (row as f32 / 39.0, col as f32 / 259.0);
                    let slow = noise(v(u * 7.0, h * 1.3, own)) - 0.5;
                    let pleat = (u * 9.0 + 0.55 * slow + 0.10 * (h * 2.0 + own).sin()) * std::f32::consts::TAU;
                    let deep = 0.030 + 0.022 * h + 0.016 * noise(v(u * 9.0, h * 2.0, own + 40.0));
                    let x = from + (to - from) * u + 0.012 * (pleat * 2.0).sin() + 0.02 * slow * h;
                    q * v(x, 3.27 - 3.245 * h, -reach + 0.150 + deep * pleat.sin() + 0.02 * slow)
                });
            }
            s.pipe(&[q * v(l - 0.05, 3.285, -reach + 0.155), q * v(r + 0.05, 3.285, -reach + 0.155)], 0.016, BRASS, gilt);
        }
    }
    // Soft light from high up at the end the pictures are taken from.
    for x in [-1.0f32, 1.0] {
        s.scene.lamps.push(Lamp {
            at: v(x * (HALF.x - 1.2), 3.3, HALF.z - 0.7),
            u: Vec3::X * 1.1,
            v: v(0.0, 0.42, 0.42),
            light: v(3.6, 3.0, 2.4),
        });
    }
    s.block(v(-HALF.x, 3.80, -HALF.z), v(HALF.x, 3.90, HALF.z), 0.02, cream, plaster);
    for x in [-2.6, 2.6] {
        let at = v(x, 2.75, 0.0);
        s.turned(at, Quat::IDENTITY, [1.0; 2], &[(0.0, -0.10), (0.035, -0.07), (0.05, 0.0), (0.02, 0.06), (0.03, 0.30), (0.012, 0.36), (0.0, 0.37)], 0.012, BRASS, gilt);
        s.pipe(&[at + Vec3::Y * 0.3, at + Vec3::Y * 1.1], 0.008, BRASS, gilt);
        for i in 0..10 {
            let a = i as f32 / 10.0 * std::f32::consts::TAU;
            let to = |r: f32, y: f32| at + v(a.sin() * r, y, a.cos() * r);
            s.pipe(&[to(0.03, 0.05), to(0.16, -0.05), to(0.32, -0.06), to(0.42, 0.0), to(0.44, 0.07)], 0.007, BRASS, gilt);
            s.turned(to(0.44, 0.07), Quat::IDENTITY, [1.0; 2], &[(0.0, 0.0), (0.035, 0.008), (0.036, 0.016), (0.012, 0.02), (0.011, 0.10), (0.0, 0.10)], 0.004, v(0.8, 0.72, 0.58), plaster);
            s.scene.lamps.push(Lamp { at: to(0.44, 0.205), u: Vec3::X * 0.011, v: Vec3::Y * 0.024, light: v(26.0, 16.0, 7.5) });
        }
    }
    // The ceiling gives the light of the candles back.
    s.scene.lamps.push(Lamp { at: v(0.0, 3.74, 0.0), u: Vec3::X * 3.6, v: Vec3::Z * 2.6, light: v(3.3, 2.5, 1.75) });
    s.scene.sky = [v(0.05, 0.042, 0.036), v(0.07, 0.055, 0.045)];
}

/// Where somebody was when they were dressed. Their clothes are hung on them
/// upright and facing ahead, and stay in that room of their own.
#[derive(Clone, Copy)]
struct Home(Vec3, Quat);

impl Home {
    fn new(now: &Together, who: usize) -> Self {
        let b = &now.bodies[who];
        let ahead = b.rot[0] * Vec3::Z;
        Self(b.pos[0].with_y(0.0), Quat::from_rotation_y(ahead.x.atan2(ahead.z)))
    }

    /// The same moment, seen from there.
    fn of(self, now: &Together, who: usize) -> Together {
        let mut now = now.clone();
        let b = &mut now.bodies[who];
        let back = self.1.inverse();
        b.pos.iter_mut().for_each(|p| *p = back * (*p - self.0));
        b.rot.iter_mut().for_each(|r| *r = back * *r);
        now
    }
}

/// The empty room from one spot, much wider than a picture.
struct Backdrop {
    cam: Camera,
    size: [usize; 2],
    dots: Vec<u8>,
}

/// Right, up and ahead of a camera, and half the height it sees a metre away.
fn sight(cam: &Camera) -> (Vec3, Vec3, Vec3, f32) {
    let ahead = (cam.target - cam.eye).normalize();
    let right = ahead.cross(Vec3::Y).normalize();
    (right, right.cross(ahead), ahead, (cam.fov * 0.5).tan())
}

/// Where a camera sees something `to` away from it: 0 to 1 across and down.
fn seen(cam: &Camera, wide: f32, to: Vec3) -> [f32; 2] {
    let (right, up, ahead, k) = sight(cam);
    let far = to.dot(ahead).max(1e-3) * k;
    [0.5 + 0.5 * to.dot(right) / (far * wide), 0.5 - 0.5 * to.dot(up) / far]
}

impl Backdrop {
    fn new(scene: &Scene, cam: Camera, file: &str) -> Self {
        let size = [1500, 900];
        let dots = std::fs::read(file).map(|b| b[b.len() - size[0] * size[1] * 3..].to_vec()).unwrap_or_else(|_| {
            let dots = scene.photograph(&cam, size[0], size[1], 24, EXPOSURE);
            save(file, size, &dots);
            dots
        });
        Self { cam, size, dots }
    }

    /// What `cam`, on the same spot, sees of it.
    fn through(&self, cam: &Camera, w: usize, h: usize) -> Vec<u8> {
        let (right, up, ahead, k) = sight(cam);
        let [sw, sh] = self.size;
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let at = |i: usize, n: usize| (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let to = ahead + right * (at(x, w) * k * w as f32 / h as f32) - up * (at(y, h) * k);
                let [u, v] = seen(&self.cam, sw as f32 / sh as f32, to);
                let (u, v) = ((u * sw as f32 - 0.5).clamp(0.0, sw as f32 - 1.01), (v * sh as f32 - 0.5).clamp(0.0, sh as f32 - 1.01));
                let (i, j) = (u as usize, v as usize);
                let dot = |i: usize, j: usize, c: usize| f32::from(self.dots[(j * sw + i) * 3 + c]);
                for c in 0..3 {
                    let row = |j: usize| dot(i, j, c) + (dot(i + 1, j, c) - dot(i, j, c)) * u.fract();
                    out.push((row(j) + (row(j + 1) - row(j)) * v.fract() + 0.5) as u8);
                }
            }
        }
        out
    }
}

const EXPOSURE: f32 = 1.15;

fn save(file: &str, [w, h]: [usize; 2], dots: &[u8]) {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend(dots);
    std::fs::write(file, out).unwrap();
}

/// What they wear, inner first, and their shoes.
type Look = (Vec<(&'static str, Option<[f32; 3]>)>, &'static str);

fn wardrobe(style: Style, man: bool) -> Look {
    let latin = matches!(style, Style::Rumba | Style::ChaCha | Style::Jive | Style::Salsa);
    match (man, latin) {
        (true, false) => (vec![("shirt and tie", None), ("dress pants", Some([0.012, 0.013, 0.017])), ("suit jacket", Some([0.014, 0.015, 0.021]))], "oxfords"),
        (true, true) => (vec![("dress shirt", Some([0.030, 0.034, 0.045])), ("dress pants", Some([0.012, 0.013, 0.017]))], "oxfords"),
        (false, false) => (vec![("evening gown", Some([0.150, 0.012, 0.030]))], "red flats"),
        (false, true) => (vec![("slip dress", Some([0.150, 0.012, 0.030]))], "red flats"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let num = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let what = arg(2, "waltz");
    let style = Style::ALL.into_iter().find(|s| format!("{s:?}").eq_ignore_ascii_case(&what)).expect("no such dance");
    let when = arg(5, "8");
    let clip = when.split_once('@').and_then(|(span, fps)| {
        let (a, b) = span.split_once("..")?;
        Some((a.parse::<f32>().ok()?, b.parse::<f32>().ok()?, fps.parse::<f32>().ok()?))
    });
    let times: Vec<f32> = match clip {
        Some((a, b, fps)) => (0..((b - a) * fps).round() as usize).map(|i| a + i as f32 / fps).collect(),
        None => when.split(',').filter_map(|t| t.parse().ok()).collect(),
    };
    let (w, h, rays) = (num(6, 620.0) as usize, num(7, 775.0) as usize, num(8, 16.0) as u32);
    let clock = std::time::Instant::now();
    let mut people = [arg(3, "Cyrus"), arg(4, "Signe")].map(|n| GamePerson::named_in(&n, 60_000, |o| *o = o.base_body()).expect("nobody of that name"));
    let mut two = [0, 1].map(|k| Partner::new(&people[k].person).unwrap());
    let mut dance = Dance::new(style, [two[0].build.clone(), two[1].build.clone()], Floor::room(7.6, 5.6), style.beat(), 7);
    let mut now = Together::default();

    // Dressed a little before the first picture, then worn all the way there.
    const DT: f32 = 1.0 / 60.0;
    let mut t = (times[0] - 2.0).max(0.0);
    dance.at(t, &mut now);
    let homes = [0, 1].map(|k| Home::new(&now, k));
    let mut clothes: Vec<Clothes> = std::thread::scope(|s| {
        let all: Vec<_> = people.iter().zip(&mut two).enumerate().map(|(k, (one, body))| {
            let first = body.pose(&homes[k].of(&now, k), k);
            let edge = num(12, 0.022);
            let person = &one.person;
            s.spawn(move || {
                let (set, shoes) = wardrobe(style, person.recipe.sex > 0.5);
                Clothes::new(person, &set, shoes, &first, edge)
            })
        }).collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    println!("dressed after {:.0} s", clock.elapsed().as_secs_f32());
    let mut room = Set { scene: Scene::default() };
    ballroom(&mut room);
    let empty = room.scene;
    let ways: Vec<f32> = arg(9, "60").split(',').filter_map(|a| a.parse::<f32>().ok()).map(f32::to_radians).collect();
    let high = num(10, 0.92);
    // From one spot for a clip, looking calmly after them.
    let spot = v(ways[0].sin() * (HALF.x - 0.7), 1.45, ways[0].cos() * (HALF.z - 0.7));
    let fov = num(11, 0.62);
    let mut paths = vec![];
    let mut backdrop = None;
    if clip.is_some() {
        let mut then = Together::default();
        let mut ahead = Dance::new(style, [two[0].build.clone(), two[1].build.clone()], Floor::room(7.6, 5.6), style.beat(), 7);
        for i in 0..times.len() + 60 {
            ahead.at((times[0] - 1.0 + i as f32 * (times[1] - times[0])).max(0.0), &mut then);
            paths.push(then.bodies[0].pos[0].midpoint(then.bodies[1].pos[0]).with_y(high));
        }
        let mut empty = empty.clone();
        empty.ready();
        let file = format!("{}room.ppm", arg(1, "/tmp/dance"));
        let wide = Camera { eye: spot, target: v(0.0, high, 0.0), fov: 1.25, lens: 0.0 };
        backdrop = Some((Backdrop::new(&empty, wide, &file), empty));
        println!("room after {:.0} s", clock.elapsed().as_secs_f32());
    }
    for (i, &until) in times.iter().enumerate() {
        while t < until - 1e-4 {
            t = (t + DT).min(until);
            dance.at(t, &mut now);
            std::thread::scope(|s| {
                for (k, ((one, body), worn)) in people.iter().zip(&mut two).zip(&mut clothes).enumerate() {
                    let spec = body.pose(&homes[k].of(&now, k), k);
                    let person = &one.person;
                    s.spawn(move || worn.step(&person.pose(&spec).unwrap(), DT));
                }
            });
        }
        let mut room = Set { scene: empty.clone() };
        let mut heads = [Vec3::ZERO; 2];
        for k in 0..2 {
            let Home(origin, facing) = homes[k];
            let spec = two[k].pose(&homes[k].of(&now, k), k);
            let (at, turn) = two[k].skull();
            heads[k] = origin + facing * at;
            let one = &mut people[k];
            let glad = FaceMuscles { zygomaticus_major: [0.38; 2], cheek_raiser: [0.30; 2], ..FaceMuscles::default() };
            for n in 0..if i == 0 { 60 } else { 1 } {
                one.live(&glad, t - if i == 0 { (59 - n) as f32 / 60.0 } else { 0.0 });
            }
            let mut skin = one.person.pose(&spec).unwrap();
            let worn = clothes[k].draw(&one.person, &spec, &mut skin);
            one.let_hair_fall(turn);
            room.person(&one.draws(&skin, at, turn, Mat4::from_rotation_translation(facing, origin)));
            for c in &worn {
                let n = foreplay_drape::trim::normals(&c.at, &c.tris);
                let look = Stuff::Solid { rough: c.rough, coat: c.coat };
                let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.95 + 0.10 * noise(*p * 90.0))).collect();
                let at: Vec<Vec3> = c.at.iter().map(|p| origin + facing * *p).collect();
                let n: Vec<Vec3> = n.into_iter().map(|n| facing * n).collect();
                room.scene.add(&at, &n, &dye, c.tris.iter().copied(), |_| look);
            }
        }
        println!("  worn {:.0} s", clock.elapsed().as_secs_f32());
        room.scene.ready();
        let couple = heads[0].midpoint(heads[1]).with_y(high);
        for (n, way) in ways.iter().enumerate() {
            let name = if times.len() * ways.len() == 1 { arg(1, "/tmp/dance.ppm") } else { format!("{}{:04}.ppm", arg(1, "/tmp/dance"), i * ways.len() + n) };
            if let Some((b, bare)) = &backdrop {
                let near = &paths[i..i + 60];
                let target = near.iter().sum::<Vec3>() / near.len() as f32;
                let cam = Camera { eye: spot, target, fov, lens: 0.0 };
                let mut part = [1.0f32, 0.0, 1.0, 0.0];
                for p in now.bodies.iter().flat_map(|b| &b.pos).flat_map(|p| [*p, p.with_y(0.0)]) {
                    let [x, y] = seen(&cam, w as f32 / h as f32, p - spot);
                    part = [part[0].min(x), part[1].max(x), part[2].min(y), part[3].max(y)];
                }
                // Room for hair, hands and hems, and for shadows on the floor.
                let dots = |x: f32, n: usize| (x * n as f32).clamp(0.0, n as f32) as usize;
                let part = [dots(part[0] - 0.13, w), dots(part[1] + 0.13, w), dots(part[2] - 0.08, h), dots(part[3] + 0.09, h)];
                let inside = |x: usize, y: usize| (part[0]..part[1]).contains(&x) && (part[2]..part[3]).contains(&y);
                // How much of each dot is somebody, and whether floor is behind it.
                let (right, up, ahead, k) = sight(&cam);
                let mut whose = vec![(0u8, false); w * h];
                std::thread::scope(|s| {
                    let rows = h.div_ceil(4);
                    for (n, some) in whose.chunks_mut(w * rows).enumerate() {
                        let (scene, cam) = (&room.scene, &cam);
                        s.spawn(move || {
                            for (i, dot) in some.iter_mut().enumerate() {
                                let (x, y) = (i % w, n * rows + i / w);
                                if !inside(x, y) {
                                    continue;
                                }
                                for (dx, dy) in [(0.125, 0.375), (0.375, 0.875), (0.625, 0.125), (0.875, 0.625)] {
                                    let q = [(x as f32 + dx) / w as f32 * 2.0 - 1.0, 1.0 - (y as f32 + dy) / h as f32 * 2.0];
                                    let to = (ahead + right * (q[0] * k * w as f32 / h as f32) + up * (q[1] * k)).normalize();
                                    let behind = bare.far(cam.eye, to);
                                    dot.0 += u8::from(scene.far(cam.eye, to) < behind - 1e-3);
                                    dot.1 |= (cam.eye + to * behind).y < 0.01;
                                }
                            }
                        });
                    }
                });
                let fresh = room.scene.photograph_where(&cam, w, h, rays, EXPOSURE, |x, y| whose[y * w + x].0 > 0 || inside(x, y) && whose[y * w + x].1);
                let floor = bare.photograph_where(&cam, w, h, rays, EXPOSURE, |x, y| inside(x, y) && whose[y * w + x].1 && whose[y * w + x].0 < 4);
                let mut all = b.through(&cam, w, h);
                for (i, dot) in all.chunks_exact_mut(3).enumerate() {
                    let (x, y, (share, on_floor)) = (i % w, i / w, whose[i]);
                    let share = f32::from(share) / 4.0;
                    // Shadows fade out before the edge of what was looked at.
                    let edge = if inside(x, y) { (x - part[0]).min(part[1] - 1 - x).min(part[3] - 1 - y) as f32 / (0.05 * w as f32) } else { 0.0 };
                    for (c, d) in dot.iter_mut().enumerate() {
                        let at = |p: &[u8]| f32::from(p[i * 3 + c]);
                        let shade = if on_floor && share < 1.0 { (at(&fresh) - at(&floor)) * edge.min(1.0) } else { 0.0 };
                        // On an outline the fresh dot already is part room.
                        let mixed = if share > 0.0 { at(&fresh) } else { f32::from(*d) + shade };
                        *d = (mixed + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
                save(&name, [w, h], &all);
                continue;
            }
            let (sin, cos) = way.sin_cos();
            // Beside them, never behind a wall.
            let eye = couple + v(sin * 3.4, 0.40, cos * 3.4);
            let eye = v(eye.x.clamp(-HALF.x + 0.4, HALF.x - 0.4), eye.y, eye.z.clamp(-HALF.z + 0.4, HALF.z - 0.4));
            let dots = room.scene.photograph(&Camera { eye, target: couple, fov, lens: 0.010 }, w, h, rays, EXPOSURE);
            save(&name, [w, h], &dots);
        }
        println!("{t:.2} s after {:.0} s", clock.elapsed().as_secs_f32());
    }
}
