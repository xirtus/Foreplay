//! Photographs of the cast skiing: nothing is posed. The snow carries them,
//! and the moment asked for is what came of it.
//!
//! `ski_stills OUT.ppm SCENE SECONDS W H RAYS DEGREES HEIGHT FIELD EYE BACK CLOTH FRAMES`;
//! scenes are `groomed`, `moguls`, `powder`, `fall`, and `forest` and `bowl` on a TerrainForge mountain,
//! where nobody steers but the pilot. With 0 rays it prints
//! what happens when; with more than one frame it writes `OUT` with a number
//! for each tenth of a second. `PLAIN=1` is a quick look at the movement: a
//! grey base layer instead of ski clothes.
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_motion::ski::{Skiing, STACK};
use foreplay_people::PoseSpec;
use foreplay_people::playing::Athlete;
use foreplay_powder::mountain::{Mountain, Tree, Winter};
use foreplay_powder::pilot::Pilot;
use foreplay_powder::rider::Rider;
use foreplay_powder::ski::{Skis, Wish};
use foreplay_powder::slope::{Moguls, Slope};
use foreplay_powder::spray::{DUST, Spray};
use foreplay_showcase::mesh::mat;
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::skis::{self, Head, SkiLook};
use foreplay_snow::cover::{Column, Cover, Land, Plank};
use foreplay_flora::{grow, species};
use foreplay_terrain::landform::{MapConfig, MapPlace};
use std::f32::consts::TAU;
use std::sync::Arc;

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
use photo::{Camera, Haze, Scene, Stuff, noise};
use set::*;
use wear::Clothes;

const DT: f32 = 1.0 / 60.0;
/// Seconds that clothes have to fall into the folds of a movement.
const SETTLE: f32 = 1.2;

/// A name; jacket, trousers, boots, helmet; goggles; the paint of the skis.
struct Look {
    name: &'static str,
    wear: [[f32; 3]; 4],
    lens: [[f32; 3]; 2],
    paint: [[f32; 3]; 3],
}

const LOOKS: [Look; 4] = [
    Look { name: "Signe", wear: [[1.0, 0.262, 0.004], [0.181, 0.014, 0.831], [0.62, 0.62, 0.64], [0.013, 0.610, 0.658]], lens: [[0.95, 0.10, 0.45], [1.0, 0.55, 0.05]], paint: [[0.020, 0.022, 0.045], [0.905, 0.004, 0.254], [1.0, 0.45, 0.01]] },
    Look { name: "Kenji", wear: [[0.013, 0.610, 0.658], [0.030, 0.032, 0.050], [0.905, 0.004, 0.254], [0.62, 0.62, 0.64]], lens: [[0.05, 0.45, 0.95], [0.30, 0.95, 0.55]], paint: [[0.60, 0.60, 0.62], [0.007, 0.102, 0.956], [0.305, 0.831, 0.007]] },
    Look { name: "Imani", wear: [[0.905, 0.004, 0.254], [0.956, 0.791, 0.013], [0.030, 0.032, 0.040], [0.905, 0.004, 0.254]], lens: [[0.55, 0.10, 0.95], [0.05, 0.70, 0.95]], paint: [[0.020, 0.022, 0.045], [0.305, 0.831, 0.007], [0.013, 0.610, 0.658]] },
    Look { name: "Mateo", wear: [[0.305, 0.831, 0.007], [0.007, 0.102, 0.956], [0.60, 0.60, 0.62], [0.030, 0.032, 0.050]], lens: [[0.95, 0.45, 0.05], [0.95, 0.08, 0.10]], paint: [[0.020, 0.022, 0.045], [1.0, 0.262, 0.004], [0.956, 0.791, 0.013]] },
];

/// A number from outside, for trying things.
fn num(name: &str, or: f32) -> f32 {
    std::env::var(name).ok().and_then(|x| x.parse().ok()).unwrap_or(or)
}

/// Where they ski.
enum Place {
    Slope(Slope),
    Mountain(Box<Mountain>),
}

impl Land for Place {
    fn column(&self, x: f32, z: f32) -> Column {
        match self {
            Place::Slope(s) => s.column(x, z),
            Place::Mountain(m) => m.column(x, z),
        }
    }
}

/// An alpine kilometre of TerrainForge, kept in a file: growing it takes half a minute.
fn mountain() -> Mountain {
    let (n, size) = (1024u32, num("SIZE", 700.0));
    let seed = num("SEED", 5.0) as u64;
    let file = std::env::temp_dir().join(format!("ski_{seed}_{n}_{size}_{:x}.f32", foreplay_terrain::landform::cook_id()));
    let rock: Vec<f32> = match std::fs::read(&file) {
        Ok(b) => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        Err(_) => {
            let map = MapConfig { seed, size_m: size, cells: n, roads: 0, ..MapConfig::new(MapPlace::Alpine) }.grow().expect("a mountain");
            let h = map.height_field().data.clone();
            std::fs::write(&file, h.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            h
        }
    };
    let n = n as usize;
    Mountain::new(rock, n, size / (n - 1) as f32, bevy_math::Vec2::ZERO, Winter::default())
}

struct Run {
    /// The way down where they start, and what stands there.
    yaw: f32,
    pilot: Option<Pilot>,
    trees: Vec<Tree>,
    slope: Place,
    cover: Cover,
    rider: Rider,
    spray: Spray,
    scene: String,
}

impl Run {
    fn new(scene: &str, me: &Athlete) -> Self {
        if scene == "forest" || scene == "bowl" {
            let m = mountain();
            let line = m.best(num("LONG", 220.0), num("STEEP", 0.52));
            assert!(line.len() > 10, "no line on this mountain");
            let way = line[3] - line[0];
            let yaw = way.x.atan2(way.z);
            let middle = line[line.len() / 2];
            let trees = if scene == "forest" { m.forest(&line, num("OPEN", 5.5), bevy_math::Vec2::new(middle.x, middle.z), 170.0, num("GAP_M", 4.2)) } else { vec![] };
            let mut pilot = Pilot::new(line.clone(), num("FAST", 8.5), num("BEAT", 2.4));
            pilot.shun = trees.iter().map(|t| Vec3::new(t.at.x, t.at.z, 1.2)).collect();
            eprintln!("from {:.0} to {:.0}, {} trees", line[0], line[line.len() - 1], trees.len());
            eprintln!("falls {:.2?}", line.chunks(5).map(|c| (c[0].y - c[c.len() - 1].y) / (2.0 * (c.len() - 1).max(1) as f32)).collect::<Vec<_>>());
            let cover = Cover::new(0.05);
            let mut rider = Rider::new(me.build().clone(), Skis::POWDER, &m, &cover, (line[0].x, line[0].z), yaw);
            rider.skier.velocity = way.normalize() * 7.0;
            return Self { yaw, pilot: Some(pilot), trees, slope: Place::Mountain(Box::new(m)), cover, rider, spray: Spray::new(400_000), scene: scene.into() };
        }
        let (slope, skis, speed) = match scene {
            "groomed" => (Slope::groomed(14.5), Skis::PISTE, 12.0),
            "moguls" => (Slope::moguls(28.0), Skis::MOGUL, 6.0),
            "fall" => (Slope { pit: Some([0.0, 6.0, 2.2, 4.2]), ..Slope::new(20.0, 1.4, 110.0) }, Skis::POWDER, 0.0),
            _ => (Slope::new(num("FALL", 26.0), 2.4, num("RHO", 55.0)), Skis::POWDER, 7.0),
        };
        let cover = Cover::new(0.05);
        let from = if scene == "moguls" { (Moguls::FIELD.line(0.1), 14.0) } else { (0.0, 0.0) };
        let mut rider = Rider::new(me.build().clone(), skis, &slope, &cover, from, 0.0);
        rider.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * speed;
        if scene == "fall" {
            rider.skier.at = Vec3::new(0.0, slope.column(0.0, 6.0).top() + 5.0, 4.6);
            rider.skier.velocity = Vec3::Z * 1.6;
        }
        Self { yaw: 0.0, pilot: None, trees: vec![], slope: Place::Slope(slope), cover, rider, spray: Spray::new(400_000), scene: scene.into() }
    }

    fn step(&mut self, t: f32) {
        let s = &self.rider.skier;
        let wish = match self.scene.as_str() {
            _ if self.pilot.is_some() => self.pilot.as_mut().expect("a pilot").step(DT, s),
            "groomed" => Wish { turn: (t * TAU / 3.0).cos(), ..Wish::default() },
            "moguls" => Moguls::FIELD.ride(s, Moguls::FIELD.line(0.1), 7.5, 0.0),
            "fall" => Wish::default(),
            _ => Wish { turn: (t * TAU / num("BEAT", 2.6)).cos(), ..Wish::default() },
        };
        self.rider.step(DT, &wish, &self.slope, &mut self.cover);
        self.spray.throw(&self.rider.skier, num("PUFF", 0.0003));
        let (cover, slope) = (&self.cover, &self.slope);
        let down = self.spray.step(DT, |x, z| cover.top(slope, x, z));
        for c in down {
            let spot = Plank { x: c.at.x, z: c.at.z, along: (0.0, 1.0), half: 0.05, wide: 0.05 };
            self.cover.lay(&self.slope, &spot, c.mass, 130.0);
        }
    }

    fn note(&self) -> String {
        let s = &self.rider.skier;
        format!("at {:.1} {:.1} m/s yaw {:.2} edge {:.2} legs {:.2} load {:.2} sunk {:.2} spray {:.3} kg, {} in the air, hands {:?}", s.at, s.speed(), s.yaw, s.edge, s.legs, s.load, s.sunk, s.spray.0, self.spray.clumps.len(), self.rider.now.poles.map(|p| p.set))
    }
}

/// Everything of somebody that follows from who they are.
struct Kit {
    look: &'static Look,
    head: Head,
    /// The middle of the head from the skull's joint, at rest.
    middle: Vec3,
    /// For each point of the skin: 1 on a left hand, 2 on a right one.
    hands: Vec<bool>,
    /// How high a collar is on somebody who stands.
    collar: f32,
    ski: SkiLook,
}

impl Kit {
    fn new(one: &GamePerson, look: &'static Look, skis: Skis) -> Self {
        let a = &one.person.anatomy;
        let name = |i: u32| a.bone_name(i as usize).unwrap_or("").to_string();
        let body = &one.person.body;
        let joint = (0..a.bones().len()).find(|i| a.bone_name(*i) == Some("skull")).expect("a skull");
        let h = a.bones()[joint].head;
        let joint = Vec3::new(h[0], h[1], h[2]);
        let front = one.draws(&body.rest_positions, joint, Quat::IDENTITY, Mat4::IDENTITY);
        let balls: Vec<Vec3> = front[1].mesh.vertices.iter().filter(|v| v.mat == mat::GLOSS_PAINT).map(|v| v.pos.into()).collect();
        let eyes = balls.iter().sum::<Vec3>() / balls.len() as f32;
        let skull: Vec<Vec3> = body.rest_positions.iter().map(|p| Vec3::from(*p)).filter(|p| p.y > eyes.y + 0.02).collect();
        let (lo, hi) = skull.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
        let mid = Vec3::new(eyes.x, eyes.y + 0.012, 0.5 * (lo.z + hi.z));
        // Hair is pressed down to a few millimetres.
        let pad = 0.006;
        let head = Head { side: 0.5 * (hi.x - lo.x) + pad, top: hi.y - mid.y + pad, front: hi.z - mid.z + 0.002, back: mid.z - lo.z + pad, eyes: [eyes.y - mid.y, eyes.z - mid.z] };
        let hands = body.bones.iter().map(|b| {
            let n = name(b[0]);
            n.starts_with("finger") || n.starts_with("metacarpal") || n.starts_with("carpal") || n.starts_with("hand")
        });
        let [ground, one_, two] = look.paint.map(Vec3::from);
        let ski = SkiLook { length: skis.length, waist: skis.waist, sidecut: skis.sidecut, rocker: if skis.waist > 0.1 { 0.30 } else { 0.14 }, paint: [ground, one_, two] };
        Self { look, head, middle: mid - joint, hands: hands.collect(), collar: eyes.y - 0.21, ski }
    }

    /// Where the head's middle is, and its turn.
    fn crown(&self, me: &Athlete) -> (Vec3, Quat) {
        let (at, turn) = me.skull();
        (at + turn * self.middle, turn)
    }
}

/// From the world into the axes of a ski and back.
fn boots(now: &Skiing, me: &Athlete, size: f32) -> [(Vec3, Quat, Vec3); 2] {
    [0, 1].map(|k| {
        let ski = now.skis[k];
        let shin = me.build().sk.find(&[["LeftShin", "RightShin"][k]]).expect("a knee");
        let _ = size;
        (ski.at, ski.turn, ski.turn.inverse() * (now.body.pos[shin] - ski.at))
    })
}

/// The skin as the clothes feel it: legs are as thick as the boots there.
fn booted(skin: &[[f32; 3]], boots: &[(Vec3, Quat, Vec3); 2], size: f32, thick: f32) -> Vec<[f32; 3]> {
    skin.iter()
        .map(|p| {
            let p = Vec3::from(*p);
            for (at, turn, knee) in boots {
                let q = turn.inverse() * (p - *at);
                let ankle = Vec3::new(0.0, STACK + 0.08 * size, -0.03 * size);
                let up = (*knee - ankle).normalize();
                let h = (q - ankle).dot(up);
                let out = q - ankle - up * h;
                if out.length() < 0.13 * size && h > -0.14 && h < 0.24 * size {
                    let r = if h < 0.0 && q.z > 0.02 { return p.to_array() } else { thick };
                    let ease = ((0.24 * size - h) / 0.03).clamp(0.0, 1.0);
                    let far = out.length() + (r - out.length()) * ease;
                    return (*at + *turn * (ankle + up * h + out.normalize_or(Vec3::Z) * far)).to_array();
                }
            }
            p.to_array()
        })
        .collect()
}

struct Who {
    one: GamePerson,
    me: Athlete,
    kit: Kit,
    clothes: Option<Clothes>,
    pose: PoseSpec,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let num = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let scene = arg(2, "powder");
    let t = num(3, 3.0);
    let (w, h, rays) = (num(4, 400.0) as usize, num(5, 500.0) as usize, num(6, 0.0) as u32);
    let frames = num(13, 1.0) as usize;
    let gap: f32 = std::env::var("GAP").ok().and_then(|g| g.parse().ok()).unwrap_or(0.1);
    let plain = std::env::var("PLAIN").is_ok();
    let who: usize = std::env::var("AS").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
    let look = &LOOKS[who % LOOKS.len()];
    let one = GamePerson::named_in(look.name, 60_000, |o| *o = o.base_body()).expect("nobody of that name");
    let me = Athlete::new(&one.person).expect("joints");
    let mut run = Run::new(&scene, &me);
    let kit = Kit::new(&one, look, run.rider.skier.skis);
    eprintln!("{:?}", kit.head);
    let mut who = Who { one, me, kit, clothes: None, pose: PoseSpec::default() };
    let clock = std::time::Instant::now();
    let last = t + (frames - 1) as f32 * gap;
    let mut made = 0;
    let mut path = vec![];
    for i in 0..=(last / DT).round() as usize {
        let now = i as f32 * DT;
        run.step(now);
        if rays == 0 {
            if i % 10 == 0 {
                println!("{now:.2} {}", run.note());
            }
            continue;
        }
        path.push(run.rider.skier.at);
        if now < t - SETTLE {
            continue;
        }
        who.pose = who.me.pose_on_snow(&run.rider.now);
        let size = who.me.build().size;
        if !plain {
            let skin = who.one.person.pose(&who.pose).unwrap();
            let skin = booted(&skin, &boots(&run.rider.now, &who.me, size), size, 0.078 * size);
            match &mut who.clothes {
                Some(c) => c.step(&skin, DT),
                None => who.clothes = Some(Clothes::new(&who.one.person, &[("ski pants", Some(look.wear[1])), ("ski jacket", Some(look.wear[0]))], "", &who.pose, num(12, 0.02))),
            }
        }
        if made < frames && i as f32 >= ((t + made as f32 * gap) / DT).round() {
            let n = path.len().min(30);
            let mean = path[path.len() - n..].iter().sum::<Vec3>() / n as f32;
            let heart = Vec3::new(0.5 * (mean.x + path[path.len() - 1].x), path[path.len() - 1].y, path[path.len() - 1].z);
            let target = heart + Vec3::Y * num(8, -0.15);
            let way = num(7, 150.0).to_radians() + run.yaw;
            let out = v(way.sin(), 0.0, way.cos());
            let mut eye = target + out * num(11, 5.0) + Vec3::Y * num(10, 0.3);
            // The slope falls away under whoever stands down the hill.
            eye.y += run.cover.top(&run.slope, eye.x, eye.z) - run.cover.top(&run.slope, target.x, target.z);
            eye.y = eye.y.max(run.cover.top(&run.slope, eye.x, eye.z) + 0.25);
            eprintln!("moved and dressed {:.1?}: {}", clock.elapsed(), run.note());
            let camera = Camera { eye, target, fov: num(9, 0.50), lens: 0.006 };
            let bytes = picture(&run, &mut who, &camera, (w, h, rays), frames == 1);
            eprintln!("drawn {:.1?}", clock.elapsed());
            let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
            file.extend(bytes);
            let name = arg(1, "/tmp/ski.ppm");
            let name = if frames > 1 { name.replace(".ppm", &format!("_{made:03}.ppm")) } else { name };
            std::fs::write(name, file).unwrap();
            made += 1;
        }
    }
}

/// The snow as it lies now, fine where the picture is.
fn snow(s: &mut Set, run: &Run, near: Vec3) {
    let n = 1300usize;
    let grid: Vec<(Vec3, Vec3)> = (0..n * n)
        .map(|i| {
            let f = |k: usize| {
                let u = k as f32 / (n - 1) as f32 * 2.0 - 1.0;
                u * 9.0 + u.powi(7) * if run.pilot.is_some() { 420.0 } else { 70.0 }
            };
            let (x, z) = (near.x + f(i % n), near.z + f(i / n));
            let c = run.cover.column(&run.slope, x, z);
            // Broken snow lies rougher than snow that nobody has touched.
            let rough = if c.loose > 0.0 { 2.2 } else { 1.0 };
            let p = v(x, c.top(), z);
            let p = p + Vec3::Y * (rough * skis::grain(p));
            let snow = v(0.83, 0.87, 0.93) * (0.985 + 0.015 * noise(p * 30.0));
            let rock = v(0.17, 0.155, 0.15) * (0.5 + noise(p * 0.9) * 0.6 + noise(p * 7.0) * 0.4);
            (p, rock.lerp(snow, ((c.depth - 0.02) / 0.05).clamp(0.0, 1.0)))
        })
        .collect();
    s.painted(n, n, false, &grid, Stuff::Solid { rough: 0.95, coat: 0.25 });
}

/// The forest: spruces and firs of the forest crate with snow on what looks up, every one whole near the
/// camera and with fewer, larger needles far away.
fn forest(s: &mut Set, run: &Run, eye: Vec3, ahead: Vec3) {
    let kinds = [species::SPRUCE, species::FIR, species::SPRUCE, species::FIR];
    let grown: Vec<_> = kinds.iter().enumerate().map(|(i, sp)| grow::grow(sp, 31 + i as u64)).collect();
    let mut drawn = 0;
    for t in &run.trees {
        let off = t.at - eye;
        let far = off.length();
        // What is behind the camera only throws a shadow if it is near.
        if far > 25.0 && off.normalize().dot(ahead) < 0.55 {
            continue;
        }
        drawn += 1;
        let (m, sp) = (&grown[t.kind as usize % 4], &kinds[t.kind as usize % 4]);
        let turn = Quat::from_rotation_y(t.kind as f32 * 0.37);
        let put = |p: [f32; 3]| t.at + turn * Vec3::from(p) * t.size;
        let normal = |o: u32| {
            let f = |x: u32| f32::from(x as u16 as i16) / 32767.0;
            let (x, z) = (f(o), f(o >> 16));
            let y = 1.0 - x.abs() - z.abs();
            let q = if y < 0.0 { v((1.0 - z.abs()) * x.signum(), y, (1.0 - x.abs()) * z.signum()) } else { v(x, y, z) };
            turn * q.normalize_or(Vec3::Y)
        };
        let lod = if far < 10.0 { 0 } else if far < 30.0 { 1 } else if far < 80.0 { 2 } else { 3 };
        let index = &m.bark_index[..m.bark_counts[lod] as usize];
        let p: Vec<Vec3> = m.bark.iter().map(|b| put(b.pos)).collect();
        let nn: Vec<Vec3> = m.bark.iter().map(|b| normal(b.normal)).collect();
        let c: Vec<Vec3> = p.iter().zip(&nn).map(|(q, n)| {
            let bark = Vec3::from(sp.bark) * (0.6 + 0.8 * noise(*q * v(18.0, 4.0, 18.0)));
            bark.lerp(v(0.80, 0.84, 0.90), ((n.y - 0.25) * 2.0).clamp(0.0, 1.0))
        }).collect();
        s.scene.add(&p, &nn, &c, index.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.9, coat: 0.2 });
        let skip = ((far / 14.0).powi(2) as usize).clamp(1, 40);
        let grow = (skip as f32).sqrt();
        let (mut lp, mut ln, mut lc, mut lt) = (vec![], vec![], vec![], vec![]);
        for (i, l) in m.leaves.iter().enumerate().take(m.leaves.len() / skip) {
            let n = normal(l.normal);
            let along = normal(l.axis);
            let side = along.cross(n).normalize_or(Vec3::X);
            let long = l.size * t.size * grow.min(4.0);
            let at = put(l.pos);
            let wide = long * sp.leaf_aspect * 0.34;
            // A winter's load: thick where boughs are broad, gone where they hang.
            let load = ((n.y.abs() - 0.22) * 1.7 + 0.75 * (noise(at * 1.3) - 0.35)).clamp(0.0, 1.0);
            let c = (Vec3::from(sp.leaf_summer) * (0.45 + 0.9 * noise(at * 7.0 + i as f32 * 0.37))).lerp(v(0.80, 0.84, 0.90), load);
            let at = at + Vec3::Y * (0.03 * load);
            let b = lp.len() as u32;
            lp.extend([at, at + along * long * 0.45 + side * wide, at + along * long, at + along * long * 0.45 - side * wide]);
            ln.extend([if n.y < 0.0 { -n } else { n }; 4]);
            lc.extend([c; 4]);
            lt.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
        }
        s.scene.add(&lp, &ln, &lc, lt.into_iter(), |_| Stuff::Solid { rough: 0.8, coat: 0.25 });
    }
    eprintln!("{drawn} trees, {} triangles", s.scene_len());
}

/// Every crumb and lump has its own corners; what is finer is a cloud.
fn flying(s: &mut Set, run: &Run, near: Vec3) {
    const CELL: f32 = 0.055;
    let n = [130, 90, 170];
    let mut haze = Haze::new(near - v(n[0] as f32, 36.0, n[2] as f32) * v(0.5, 1.0, 0.62) * CELL, CELL, n);
    let (mut at, mut n, mut c, mut tris) = (vec![], vec![], vec![], vec![]);
    for (i, q) in run.spray.clumps.iter().enumerate() {
        if q.size < DUST {
            haze.put(q.at, q.shadow());
            continue;
        }
        // A puff of crumbs is as many crumbs as it weighs, near each other.
        let own = foreplay_powder::spray::LUMP * std::f32::consts::FRAC_PI_6 * q.size.powi(3);
        for j in 0..(q.mass / own).round().clamp(1.0, 24.0) as usize {
            let e = (i * 31 + j) as f32;
            let off = if j == 0 { Vec3::ZERO } else { (v(noise(v(e, 0.3, 0.0) * 1.7), noise(v(0.7, e, 0.0) * 1.7), noise(v(0.0, 0.1, e) * 1.7)) - 0.5) * 0.22 };
            let turn = Quat::from_rotation_y(e * 2.4) * Quat::from_rotation_x(e * 1.3);
            let b = at.len() as u32;
            for (k, way) in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Y, Vec3::NEG_Z].into_iter().enumerate() {
                let r = 0.5 * q.size * (0.7 + 0.6 * noise(v(e * 1.7, k as f32 * 3.1, 0.0)));
                at.push(q.at + off + turn * way * r);
                n.push(turn * way);
                c.push(v(0.86, 0.90, 0.95));
            }
            for t in [[0, 1, 2], [2, 1, 3], [3, 1, 5], [5, 1, 0], [2, 4, 0], [3, 4, 2], [5, 4, 3], [0, 4, 5]] {
                tris.push([b + t[0], b + t[1], b + t[2]]);
            }
        }
    }
    s.scene.haze = Some(haze);
    if !at.is_empty() {
        s.scene.add(&at, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.95, coat: 0.2 });
    }
}

fn picture(run: &Run, who: &mut Who, camera: &Camera, (w, h, rays): (usize, usize, u32), fine: bool) -> Vec<u8> {
    let mut s = Set { scene: Scene::default() };
    let now = &run.rider.now;
    let size = who.me.build().size;
    let kit = &who.kit;
    let feet = boots(now, &who.me, size);
    let mut skin = who.one.person.pose(&who.pose).unwrap();
    // Gloves: the hands themselves, padded.
    let tris = who.one.person.triangles().to_vec();
    let at: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
    let out = foreplay_drape::trim::normals(&at, &tris);
    let glove: Vec<Vec3> = at.iter().zip(&out).map(|(p, n)| *p + *n * 0.0042).collect();
    let on = |t: &[u32; 3]| t.iter().all(|i| kit.hands[*i as usize]);
    let glove_n = foreplay_drape::trim::normals(&glove, &tris);
    let dye: Vec<Vec3> = glove.iter().map(|p| v(0.030, 0.031, 0.036) * (0.8 + 0.4 * noise(*p * 260.0))).collect();
    s.scene.add(&glove, &glove_n, &dye, tris.iter().copied().filter(|t| on(t)), |_| Stuff::Solid { rough: 0.6, coat: 0.6 });

    let mut worn = vec![];
    if let Some(clothes) = &mut who.clothes {
        let thick = booted(&skin, &feet, size, 0.078 * size);
        if fine {
            clothes.finer(&thick);
        }
        worn = clothes.draw(&who.one.person, &who.pose, &mut skin);
    }
    // Feet are inside the boots.
    let mut skin = booted(&skin, &feet, size, 0.030);
    for p in &mut skin {
        for (at, turn, _) in &feet {
            let q = turn.inverse() * (Vec3::from(*p) - *at);
            if q.y < 0.17 * size && q.x.abs() < 0.09 && q.z > -0.16 && q.z < 0.26 {
                *p = (*at + *turn * v(0.0, STACK + 0.06, 0.0)).to_array();
            }
        }
    }
    let (at, turn) = who.me.skull();
    who.one.let_hair_fall(turn);
    let mut draws = who.one.draws(&skin, at, turn, Mat4::IDENTITY);
    // Under the helmet hair lies flat.
    let joint = who.me.skull();
    let (mid, _) = kit.crown(&who.me);
    let hair = Arc::make_mut(&mut draws[2].mesh);
    let (model, back) = (draws[2].model, draws[2].model.inverse());
    for q in &mut hair.vertices {
        let p = turn.inverse() * (model.transform_point3(q.pos.into()) - mid);
        let way = p.normalize_or(Vec3::Y);
        let round = way.x.atan2(way.z);
        if way.y.asin() > kit.head.rim(round) - 0.10 {
            let most = kit.head.shell(way, 0.002).length();
            if p.length() > most {
                q.pos = back.transform_point3(mid + turn * (way * most)).to_array();
            }
        }
    }
    let _ = joint;
    if who.clothes.is_some() {
        s.person(&draws);
    } else {
        let rest = &who.one.person.body.rest_positions;
        let neck = kit.collar;
        let at: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let n = foreplay_drape::trim::normals(&at, &tris);
        let c: Vec<Vec3> = rest.iter().map(|p| if p[1] > neck { v(0.42, 0.24, 0.16) } else { v(0.10, 0.13, 0.20) }).collect();
        s.scene.add(&at, &n, &c, tris.iter().copied(), |_| Stuff::Solid { rough: 0.8, coat: 0.3 });
    }
    for c in &worn {
        let n = foreplay_drape::trim::normals(&c.at, &c.tris);
        let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.92 + 0.16 * noise(*p * 140.0))).collect();
        let look = Stuff::Solid { rough: c.rough.min(0.75), coat: c.coat.max(0.4) };
        s.scene.add(&c.at, &n, &dye, c.tris.iter().copied(), |_| look);
    }
    let [_, _, shell, helmet] = kit.look.wear.map(Vec3::from);
    for (at, turn, knee) in feet {
        let first = s.scene_len();
        skis::ski(&mut s, &kit.ski, (0.10 * run.rider.skier.sunk).min(0.05));
        skis::boot(&mut s, size, knee, shell, kit.look.paint[1].into());
        s.scene.place(first, at, turn);
    }
    for p in &now.poles {
        let long = p.top.distance(p.tip);
        let up = (p.top - p.tip).normalize_or(Vec3::Y);
        let side = up.cross(run.rider.skier.velocity.normalize_or(Vec3::Z)).normalize_or(Vec3::X);
        let turn = Quat::from_mat3(&Mat3::from_cols(side, up, side.cross(up)));
        let first = s.scene_len();
        skis::pole(&mut s, long, kit.look.paint[1].into());
        s.scene.place(first, p.top, turn);
    }
    let (mid, turn) = kit.crown(&who.me);
    let first = s.scene_len();
    skis::helmet(&mut s, &kit.head, helmet, kit.look.paint[1].into());
    skis::goggles(&mut s, &kit.head, kit.look.lens.map(Vec3::from), v(0.022, 0.022, 0.026));
    s.scene.place(first, mid, turn);
    snow(&mut s, run, run.rider.skier.at);
    flying(&mut s, run, run.rider.skier.at);
    forest(&mut s, run, camera.eye, (camera.target - camera.eye).normalize());
    s.scene.sky = [v(0.62, 0.74, 0.92), v(0.10, 0.24, 0.62)];
    let sun = Quat::from_rotation_y(num("SUN", -52.0).to_radians()) * (camera.eye - camera.target).with_y(0.0).normalize() + Vec3::Y * num("HIGH", 0.65);
    s.scene.sun = Some((sun.normalize(), v(4.6, 4.1, 3.5), 0.01));
    let clock = std::time::Instant::now();
    s.scene.ready();
    eprintln!("{} triangles sorted {:.1?}", s.scene_len(), clock.elapsed());
    s.scene.photograph(camera, w, h, rays, 0.42)
}
