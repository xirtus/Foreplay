//! Photographs of the cast in deep snow: nothing is posed. The snow says how
//! far a boot goes in, Instinct does the rest, and what the legs push away
//! lies where they pushed it.
//!
//! `snowplay_stills OUT.ppm SCENE SECONDS W H RAYS DEGREES HEIGHT FIELD EYE BACK CLOTH FRAMES`;
//! the scene is `wade`: along a trodden path and off it into fresh snow. With
//! 0 rays it prints what happens when; with more than one frame it writes
//! `OUT` with a number for every `GAP` seconds. `PLAIN=1` is a quick look at
//! the movement in a grey base layer.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::wade::{Wader, Wading, Wish};
use foreplay_people::PoseSpec;
use foreplay_people::playing::Athlete;
use foreplay_powder::mountain::Tree;
use foreplay_powder::spray::{Clump, Spray};
use foreplay_showcase::play::people::GamePerson;
use foreplay_snow::cover::{Column, Cover, Land, Plank};
use std::sync::Arc;

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
#[path = "common/winter.rs"]
mod winter;
use photo::{Camera, Scene, Stuff, noise};
use set::*;
use wear::Clothes;
use winter::{Forest, Gloves};

const DT: f32 = 1.0 / 60.0;
/// Seconds that clothes have to fall into the folds of a movement.
const SETTLE: f32 = 1.2;
/// Under one boot that carries everything, kPa.
const BOOT: f32 = 42.0;

/// A name; jacket, trousers, gloves.
struct Look {
    name: &'static str,
    wear: [[f32; 3]; 3],
}

const LOOKS: [Look; 4] = [
    Look { name: "Signe", wear: [[1.0, 0.262, 0.004], [0.181, 0.014, 0.831], [0.013, 0.610, 0.658]] },
    Look { name: "Kenji", wear: [[0.013, 0.610, 0.658], [0.905, 0.004, 0.254], [0.956, 0.791, 0.013]] },
    Look { name: "Imani", wear: [[0.905, 0.004, 0.254], [0.956, 0.791, 0.013], [0.007, 0.102, 0.956]] },
    Look { name: "Mateo", wear: [[0.305, 0.831, 0.007], [0.007, 0.102, 0.956], [1.0, 0.262, 0.004]] },
];

/// A number from outside, for trying things.
fn num(name: &str, or: f32) -> f32 {
    std::env::var(name).ok().and_then(|x| x.parse().ok()).unwrap_or(or)
}

fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A clearing with a trodden path through it, hills round it.
struct Clearing {
    deep: f32,
    rho: f32,
}

/// Where the path goes.
fn path(z: f32) -> f32 {
    0.5 * (z * 0.21).sin() - 0.08 * z
}

impl Land for Clearing {
    fn column(&self, x: f32, z: f32) -> Column {
        let r = (x * x + z * z).sqrt();
        let hills = 11.0 * step(26.0, 120.0, r) * (0.55 + 0.45 * (x * 0.031 + 1.7).sin() * (z * 0.027).cos());
        let bed = 0.30 * (x * 0.16 + 0.6).sin() * (z * 0.13 + 0.4).cos() + 0.05 * (x * 0.7).sin() * (z * 0.9 + 1.0).sin() + hills;
        let soft = noise(Vec3::new(x * 0.55, 3.0, z * 0.55)) - 0.5;
        let depth = self.deep * (1.0 + 0.22 * soft + 0.10 * (x * 0.45 + z * 0.3).sin());
        // Many have walked here, none in a straight line.
        let off = (x - path(z)).abs() + 0.16 * (noise(Vec3::new(x * 2.3, 7.0, z * 2.3)) - 0.5);
        let trodden = 1.0 - step(0.34, 0.62, off);
        let rough = 0.035 * (noise(Vec3::new(x * 6.0, 1.0, z * 6.0)) - 0.5) + 0.02 * (noise(Vec3::new(x * 15.0, 5.0, z * 15.0)) - 0.5);
        let packed = 0.34 * self.deep + rough;
        Column { bed, depth: depth + (packed - depth) * trodden, rho: self.rho + (430.0 - self.rho) * trodden, loose: 0.0 }
    }
}

fn trees(land: &Clearing) -> Vec<Tree> {
    let mut out = vec![];
    let gap = 4.6;
    for j in -26..=26i32 {
        for i in -26..=26i32 {
            let d = |k: f32| noise(Vec3::new(i as f32 * 3.7 + k, k * 1.9, j as f32 * 5.3 - k) * 7.3);
            let (x, z) = ((i as f32 + d(1.0)) * gap, (j as f32 + d(2.0)) * gap);
            let r = (x * x + z * z).sqrt();
            let group = 0.5 + 0.5 * (x * 0.09 + 2.0 * (z * 0.05).sin()).sin() * (z * 0.08 + 1.0).cos();
            if r < 10.5 + 5.0 * d(5.0) || (x - path(z)).abs() < 2.4 || d(3.0) > 0.40 + 0.5 * group {
                continue;
            }
            out.push(Tree { at: Vec3::new(x, land.column(x, z).bed, z), size: 0.35 + 0.65 * d(4.0), kind: (d(6.0) * 1000.0) as u32 });
        }
    }
    out
}

/// Somebody and all that belongs to them.
struct Who {
    one: GamePerson,
    me: Athlete,
    look: &'static Look,
    gloves: Gloves,
    /// Points of the drawn skin that clothes cover.
    under: Vec<bool>,
    collar: f32,
    clothes: Option<(Clothes, Vec3)>,
    pose: PoseSpec,
}

/// The same pose elsewhere.
fn moved(pose: &PoseSpec, by: Vec3) -> PoseSpec {
    let mut p = pose.clone();
    p.root_translation = (Vec3::from(p.root_translation) + by).to_array();
    p
}

fn shifted(skin: &[[f32; 3]], by: Vec3) -> Vec<[f32; 3]> {
    skin.iter().map(|p| (Vec3::from(*p) + by).to_array()).collect()
}

const BOOTS: &str = "combat boots";

impl Who {
    fn new(k: usize) -> Self {
        let look = &LOOKS[k % LOOKS.len()];
        let one = GamePerson::named_in(look.name, 60_000, |o| *o = o.base_body()).expect("nobody of that name");
        let me = Athlete::new(&one.person).expect("joints");
        let gloves = Gloves::new(&one.person);
        let rest = &one.person.body.rest_positions;
        let front = one.draws(rest, Vec3::ZERO, Quat::IDENTITY, Mat4::IDENTITY);
        let top = rest.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        let collar = top - 0.33 * top / 1.75;
        let under = front[0].mesh.vertices.iter().map(|q| q.pos[1] < collar && q.pos[0].abs() < gloves.wrist - 0.05).collect();
        Self { one, me, look, gloves, under, collar, clothes: None, pose: PoseSpec::default() }
    }

    /// The clothes go with it.
    fn dress(&mut self, now: &Wading, edge: f32) {
        self.pose = self.me.pose(&now.body, now.fingers);
        let skin = self.one.person.pose(&self.pose).unwrap();
        match &mut self.clothes {
            Some((c, at)) => c.step(&shifted(&skin, -*at), DT),
            None => {
                let at = Vec3::from(self.pose.root_translation);
                let set = [("snow pants", Some(self.look.wear[1])), ("ski jacket", Some(self.look.wear[0]))];
                self.clothes = Some((Clothes::new(&self.one.person, &set, BOOTS, &moved(&self.pose, -at), edge), at));
            }
        }
    }

    fn draw(&mut self, s: &mut Set, fine: bool) {
        let mut skin = self.one.person.pose(&self.pose).unwrap();
        let tris = self.one.person.triangles().to_vec();
        self.gloves.draw(s, &skin, &tris, self.look.wear[2].into());
        let mut worn = vec![];
        if let Some((clothes, put)) = &mut self.clothes {
            let put = *put;
            if fine {
                clothes.finer(&shifted(&skin, -put));
            }
            let mut near = shifted(&skin, -put);
            worn = clothes.draw(&self.one.person, &moved(&self.pose, -put), &mut near);
            worn.iter_mut().flat_map(|c| &mut c.at).for_each(|p| *p += put);
            skin = shifted(&near, put);
        }
        let (at, turn) = self.me.skull();
        self.one.let_hair_fall(turn);
        let mut draws = self.one.draws(&skin, at, turn, Mat4::IDENTITY);
        if self.clothes.is_some() {
            // Nobody sees a leg in trousers, and cloth that lies on it is not looked through.
            let mesh = Arc::make_mut(&mut draws[0].mesh);
            mesh.indices = mesh.indices.chunks_exact(3).filter(|t| !t.iter().all(|i| self.under.get(*i as usize).is_some_and(|u| *u))).flatten().copied().collect();
            s.person(&draws);
        } else {
            let rest = &self.one.person.body.rest_positions;
            let at: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
            let n = foreplay_drape::trim::normals(&at, &tris);
            let c: Vec<Vec3> = rest.iter().map(|p| if p[1] > self.collar { v(0.42, 0.24, 0.16) } else { v(0.10, 0.13, 0.20) }).collect();
            s.scene.add(&at, &n, &c, tris.iter().copied(), |_| Stuff::Solid { rough: 0.8, coat: 0.3 });
        }
        for c in &worn {
            let n = foreplay_drape::trim::normals(&c.at, &c.tris);
            let dye: Vec<Vec3> = (0..c.at.len()).map(|i| c.colour * (0.94 + 0.12 * noise(Vec3::splat(i as f32 * 0.61)))).collect();
            let look = Stuff::Solid { rough: c.rough.min(0.75), coat: c.coat.max(0.4) };
            s.scene.add(&c.at, &n, &dye, c.tris.iter().copied(), |_| look);
        }
    }
}

/// The snow with everybody in it.
struct Run {
    land: Clearing,
    cover: Cover,
    spray: Spray,
    waders: Vec<(Wader, Wading)>,
    dice: u32,
}

impl Run {
    fn new(people: &[Who]) -> Self {
        let land = Clearing { deep: num("DEEP", 0.74), rho: num("RHO", 95.0) };
        let cover = Cover::new(0.02);
        let waders = people
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let z = -5.2 - 1.3 * i as f32;
                let at = Vec3::new(path(z), 0.0, z);
                let w = Wader::new(w.me.build().clone(), at, -0.08, &|x, z, load| land.column(x, z).under(BOOT * load), 7 + i as u32);
                (w, Wading::default())
            })
            .collect();
        Self { land, cover, spray: Spray::new(60_000), waders, dice: 5 }
    }

    fn roll(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.dice >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Along the path, then off it.
    fn wish(&self, i: usize) -> Wish {
        let (at, _, _) = self.waders[i].0.place();
        let turns = num("TURNS", -2.2) + 0.5 * i as f32;
        let way = if at.z < turns {
            let to = at.z + 1.0;
            Vec3::new(path(to) - at.x, 0.0, 1.0)
        } else {
            // To a spot in the fresh snow.
            Vec3::new(5.0 + 0.9 * i as f32, 0.0, 6.5) - at.with_y(0.0)
        };
        Wish { velocity: way.with_y(0.0).normalize_or(Vec3::Z) * 1.25, effort: num("EFFORT", 4.2), ..Wish::default() }
    }

    fn step(&mut self) {
        for i in 0..self.waders.len() {
            let wish = self.wish(i);
            let (land, cover) = (&self.land, &self.cover);
            let (wader, now) = &mut self.waders[i];
            wader.step(DT, &wish, &|x, z, load| cover.column(land, x, z).under(BOOT * load), now);
            self.tread(i);
        }
        self.cover.settle(&self.land);
        let (cover, land) = (&self.cover, &self.land);
        for c in self.spray.step(DT, |x, z| cover.top(land, x, z)) {
            let spot = Plank { x: c.at.x, z: c.at.z, along: (0.0, 1.0), half: 0.02, wide: 0.02 };
            self.cover.lay(&self.land, &spot, c.mass, 130.0);
        }
    }

    /// What boots and legs do to the snow.
    fn tread(&mut self, i: usize) {
        let (wader, now) = &self.waders[i];
        let size = wader.build().size;
        let sk = &wader.build().sk;
        let treads = now.treads;
        let legs = ["Left", "Right"].map(|s| ["Shin", "Foot"].map(|n| now.body.pos[sk.find(&[&format!("{s}{n}")]).expect("a leg")]));
        for (t, [knee, ankle]) in treads.into_iter().zip(legs) {
            let along = (t.yaw.sin(), t.yaw.cos());
            let sole = Plank { x: t.at.x, z: t.at.z, along, half: 0.150 * size, wide: 0.055 * size };
            if !t.swings {
                self.cover.press(&self.land, &sole, BOOT * t.load.min(1.0));
                // The rim breaks a little where the boot goes down.
                if t.velocity.y < -0.2 {
                    let rim = Plank { half: 0.19 * size, wide: 0.095 * size, ..sole };
                    self.cover.loosen(&self.land, &rim, 0.25);
                }
            }
            // Whatever of boot and leg is lower than the snow around has pushed it aside.
            let mut flung = 0.0;
            for k in 0..7 {
                let (p, r) = if k == 0 { (t.at + Vec3::Y * 0.05, 0.05) } else { (ankle.lerp(knee, (k - 1) as f32 / 5.0), 0.062 * size) };
                let part = if k == 0 { Plank { half: 0.13 * size, wide: 0.05 * size, ..sole } } else { Plank { x: p.x, z: p.z, along, half: r, wide: r } };
                let top = self.cover.top(&self.land, p.x, p.z);
                let deep = top - (p.y - if k == 0 { 0.02 } else { 0.05 });
                if deep > 0.01 && (t.swings || k > 0) {
                    let side = if self.roll() < 0.5 { 1.0 } else { -1.0 };
                    flung += self.cover.scrape(&self.land, &part, deep.min(0.10), side, 0.5);
                    self.cover.loosen(&self.land, &Plank { half: part.half + 0.03, wide: part.wide + 0.03, ..part }, 0.5);
                }
            }
            // A boot comes out with snow on it that falls off, and throws some up where it lands.
            let here = self.cover.column(&self.land, t.at.x, t.at.z);
            let soft = step(0.05, 0.25, here.depth) * step(330.0, 180.0, here.rho);
            let v = if t.lands { Vec3::Y * 0.9 } else { t.velocity };
            let sheds = if t.lands { 0.045 } else if t.swings && v.y > 0.25 { 0.0035 } else { 0.0 };
            if sheds * soft > 1e-4 {
                let around = Plank { half: 0.17 * size, wide: 0.10 * size, ..sole };
                let got = self.cover.scrape(&self.land, &around, sheds * soft / (here.rho * 0.136 * size * size), 1.0, 1.0);
                flung += got / 0.6;
            }
            // Some of it goes with the boot, the rest falls ahead of it.
            let own: f32 = 0.0004;
            let fly = if t.swings || t.lands { (0.6 * flung).min(0.12) } else { 0.0 };
            let ahead = Plank { x: t.at.x + along.0 * 0.24, z: t.at.z + along.1 * 0.24, along, half: 0.06, wide: 0.09 };
            self.cover.lay(&self.land, &ahead, flung - fly, 150.0);
            for _ in 0..(fly / own).ceil() as usize {
                let r: [f32; 7] = std::array::from_fn(|_| self.roll());
                let size = if r[0] < 0.4 { 0.0006 * 4.0f32.powf(r[0] / 0.4) } else { 0.0025 * 9.0f32.powf((r[0] - 0.4) / 0.6) };
                let at = t.at + Quat::from_rotation_y(t.yaw) * Vec3::new((r[1] - 0.5) * 0.16, 0.03 + 0.14 * r[2], (r[3] - 0.4) * 0.34);
                let at = at.with_y(at.y.max(self.cover.top(&self.land, at.x, at.z) + 0.01));
                let velocity = v * (0.35 + 0.5 * r[4]) + Vec3::new(r[5] - 0.5, 0.5 * r[2], r[6] - 0.5) * if t.lands { 2.0 } else { 0.7 };
                self.spray.clumps.push(Clump { at, velocity, size, mass: fly / (fly / own).ceil() });
            }
        }
    }

    fn note(&self) -> String {
        self.waders.iter().map(|(w, now)| format!("at {:.2} {:.2} m/s, {:.2} deep, strain {:?}, loads {:.1?}, {} in the air; ", w.place().0, w.place().2.length(), now.deep, w.strain(&now.body), now.treads.map(|t| t.load), self.spray.clumps.len())).collect()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let t = arg(3, 3.0);
    let (w, h, rays) = (arg(4, 400.0) as usize, arg(5, 500.0) as usize, arg(6, 0.0) as u32);
    let frames = arg(13, 1.0) as usize;
    let gap = num("GAP", 1.0 / 24.0);
    let plain = std::env::var("PLAIN").is_ok();
    let clock = std::time::Instant::now();
    let mut people: Vec<Who> = (0..num("PEOPLE", 1.0) as usize).map(|k| Who::new(k + num("AS", 0.0) as usize)).collect();
    let last = t + (frames - 1) as f32 * gap;
    let ends = (last / DT).round() as usize + 90;

    // Once through for the camera, which goes along without any of their ups and downs.
    let mut run = Run::new(&people);
    let mut way = vec![];
    for i in 0..=ends {
        run.step();
        way.push(run.waders[0].0.place().0);
        if rays == 0 && i % 10 == 0 {
            println!("{:.2} {}", i as f32 * DT, run.note());
        }
    }
    if rays == 0 {
        return;
    }
    let heart = |i: usize| {
        let near = |k: i32| way[(i as i32 + k).clamp(0, ends as i32) as usize];
        let (sum, all) = (-80..=80).map(|k| (near(k), (-(k as f32 / 34.0).powi(2)).exp())).fold((Vec3::ZERO, 0.0), |a, b| (a.0 + b.0 * b.1, a.1 + b.1));
        sum / all
    };
    let mut forest = Forest::new(trees(&run.land));
    let mut run = Run::new(&people);
    let mut made = 0;
    for i in 0..=(last / DT).round() as usize {
        run.step();
        if (i as f32) * DT < t - SETTLE {
            continue;
        }
        for (one, (_, now)) in people.iter_mut().zip(&run.waders) {
            if plain {
                one.pose = one.me.pose(&now.body, now.fingers);
            } else {
                one.dress(now, arg(12, 0.02));
            }
        }
        if made < frames && i as f32 >= ((t + made as f32 * gap) / DT).round() {
            let name = args.get(1).cloned().unwrap_or("/tmp/snow.ppm".into());
            let name = if frames > 1 { name.replace(".ppm", &format!("_{made:03}.ppm")) } else { name };
            made += 1;
            // Taken up where it was left.
            if std::path::Path::new(&name).exists() && frames > 1 {
                continue;
            }
            let target = heart(i) + Vec3::Y * arg(8, 0.95);
            let a = arg(7, 140.0).to_radians();
            let eye = target + v(a.sin(), 0.0, a.cos()) * arg(11, 4.2) + Vec3::Y * arg(10, 0.35);
            let camera = Camera { eye, target, fov: arg(9, 0.50), lens: 0.005 };
            eprintln!("{made}, {:.1?}: {}", clock.elapsed(), run.note());
            let guides = std::env::var("GUIDES").is_ok().then(|| name.replace(".ppm", ""));
            let bytes = picture(&run, &mut people, &mut forest, &camera, (w, h, rays), frames == 1, guides);
            let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
            file.extend(bytes);
            std::fs::write(name, file).unwrap();
            eprintln!("drawn {:.1?}", clock.elapsed());
        }
    }
}

fn picture(run: &Run, people: &mut [Who], forest: &mut Forest, camera: &Camera, (w, h, rays): (usize, usize, u32), fine: bool, guides: Option<String>) -> Vec<u8> {
    let clock = std::time::Instant::now();
    let mut s = Set { scene: Scene::default() };
    for one in people {
        one.draw(&mut s, fine);
    }
    let here = camera.target.with_y(0.0);
    let drawn = clock.elapsed();
    winter::snow(&mut s, &run.cover, &run.land, here, 150.0);
    let snow = clock.elapsed();
    winter::flying(&mut s, &run.spray.clumps, camera.target - Vec3::Y * 0.4);
    forest.stand(&mut s, camera.eye, (camera.target - camera.eye).normalize());
    s.scene.sky = [v(0.62, 0.74, 0.92), v(0.10, 0.24, 0.62)];
    let a = num("SUN", 75.0).to_radians();
    let sun = v(a.sin(), num("HIGH", 0.42), a.cos()).normalize();
    s.scene.sun = Some((sun, v(4.8, 4.1, 3.3), 0.01));
    s.scene.dot = 2.0 * (camera.fov * 0.5).tan() / h as f32;
    let trees = clock.elapsed();
    s.scene.ready();
    eprintln!("people {drawn:.1?}, snow {snow:.1?}, trees {trees:.1?}, sorted {:.1?}", clock.elapsed());
    // Beside the picture, what a denoiser wants to know: colours and ways out.
    if let Some(to) = guides {
        for (name, g) in ["c", "n"].iter().zip(s.scene.guides(camera, w, h)) {
            std::fs::write(format!("{to}.{name}"), g).expect("guides");
        }
    }
    s.scene.photograph(camera, w, h, rays, num("LIGHT", 0.42))
}
