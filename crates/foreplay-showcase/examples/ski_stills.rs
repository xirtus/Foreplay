//! Photographs of the cast skiing: nothing is posed. The snow carries them,
//! and the moment asked for is what came of it.
//!
//! `ski_stills OUT.ppm SCENE SECONDS W H RAYS DEGREES HEIGHT FIELD EYE BACK CLOTH FRAMES`;
//! scenes are `chasm`, `groomed`, `moguls`, `powder`, `fall`, and `forest` and `bowl` on a TerrainForge mountain,
//! where nobody steers but the pilot. With 0 rays it prints
//! what happens when; with more than one frame it writes `OUT` with a number
//! for each tenth of a second. `PLAIN=1` is a quick look at the movement: a
//! grey base layer instead of ski clothes.
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_motion::ski::{Skiing, STACK};
use foreplay_people::PoseSpec;
use foreplay_people::playing::Athlete;
use foreplay_powder::mountain::{Mountain, Tree, Winter};
use foreplay_motion::lounge::Waits;
use foreplay_powder::pilot::{Jump, Pilot};
use foreplay_powder::rider::Rider;
use foreplay_powder::ski::{Skis, Wish};
use foreplay_powder::slope::{Pipe, Kicker, Moguls, Slope};
use foreplay_powder::race::Cross;
use foreplay_powder::slab::{Slab, Weak};
use foreplay_powder::sluff::Sluff;
use foreplay_powder::spray::{DUST, Spray};
use foreplay_showcase::play::people::GamePerson;
use foreplay_showcase::play::skis::{self, Head, SkiLook};
use foreplay_snow::cover::{Column, Cover, Land, Plank};
use foreplay_fauna::{Head as Neck, Intent, Plan, Walker};
use foreplay_flora::{grow, species};
use foreplay_terrain::landform::{MapConfig, MapPlace};
use std::f32::consts::{FRAC_PI_2, TAU};
use std::sync::Arc;

#[path = "common/photo.rs"]
mod photo;
#[path = "common/set.rs"]
mod set;
#[path = "common/wear.rs"]
mod wear;
/// The coat of the elk, hair by hair, from the pictures of `foreplay-fauna`.
#[allow(dead_code)]
#[path = "../../foreplay-fauna/examples/portrait/beast.rs"]
mod beast;
#[allow(dead_code)]
#[path = "../../foreplay-fauna/examples/portrait/eye.rs"]
mod eye;
#[allow(dead_code)]
#[path = "../../foreplay-fauna/examples/portrait/floor.rs"]
mod floor;
#[allow(dead_code)]
#[path = "../../foreplay-fauna/examples/carcass/macaw.rs"]
mod macaw;
#[allow(dead_code)]
#[path = "../../foreplay-fauna/examples/portrait/trace.rs"]
mod trace;
#[path = "common/sheets.rs"]
mod sheets;
#[path = "common/slabs.rs"]
mod slabs;
#[path = "common/trails.rs"]
mod trails;
#[path = "common/towers.rs"]
mod towers;
use sheets::{bent, corner, sheet, smooth};
use photo::{Camera, Haze, Scene, Stand, Stuff, noise};
use set::*;
use wear::Clothes;

const DT: f32 = 1.0 / 60.0;
/// Seconds that clothes have to fall into the folds of a movement.
const SETTLE: f32 = 1.2;
/// How hard the wind of their own speed pulls at clothes, 1/s. A guess.
const WIND: f32 = 0.35;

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
    Towers(Box<towers::Towers>),
}

impl Land for Place {
    fn column(&self, x: f32, z: f32) -> Column {
        match self {
            Place::Slope(s) => s.column(x, z),
            Place::Mountain(m) => m.column(x, z),
            Place::Towers(t) => t.column(x, z),
        }
    }

    fn hollow(&self, x: f32, z: f32) -> Option<Column> {
        match self {
            Place::Slope(s) => s.hollow(x, z),
            Place::Mountain(m) => m.hollow(x, z),
            Place::Towers(t) => t.hollow(x, z),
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
    Mountain::new(rock, n, size / (n - 1) as f32, bevy_math::Vec2::ZERO, Winter { gaps: num("GAPS", 0.0), weak: weak(), ..Winter::default() })
}

/// `SLAB=0.46,0.55,140`: a layer that hardly holds, so many metres under the snow, that bears so many kPa, and how dense the
/// snow over it is.
fn weak() -> Option<Weak> {
    let all: Vec<f32> = std::env::var("SLAB").ok()?.split(',').map(|x| x.parse().expect("SLAB=0.46,0.55,140")).collect();
    Some(Weak { over: all[0], kpa: all[1], rho: all[2], ..Weak::default() })
}

/// A steep face to ski down, about 50 degrees, that runs out below. TerrainForge cuts its rock out of it, and winter
/// lays its snow on that. `SIZE` metres a side, downhill along Z.
fn face() -> Mountain {
    use foreplay_terrain::HeightField;
    let (n, size) = (1024u32, num("SIZE", 340.0));
    let seed = num("SEED", 8.0);
    let file = std::env::temp_dir().join(format!("face_{seed}_{n}_{size}_{:x}.f32", foreplay_terrain::landform::cook_id()));
    let cell = size / (n - 1) as f32;
    let rock: Vec<f32> = match std::fs::read(&file) {
        Ok(b) => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        Err(_) => {
            let mut g = HeightField::new(n, n, bevy_math::Vec2::ZERO, cell).expect("a grid");
            let hash = |i: f32, j: f32| ((i * 127.1 + j * 311.7 + seed * 74.7).sin() * 43758.547).rem_euclid(1.0);
            let wave = |x: f32, z: f32| {
                let (i, j) = (x.floor(), z.floor());
                let (u, w) = (smooth(0.0, 1.0, x - i), smooth(0.0, 1.0, z - j));
                let (a, b) = (hash(i, j) * (1.0 - u) + hash(i + 1.0, j) * u, hash(i, j + 1.0) * (1.0 - u) + hash(i + 1.0, j + 1.0) * u);
                a * (1.0 - w) + b * w
            };
            for i in 0..n {
                let x = i as f32 * cell;
                // The ridge is no straight line.
                let mut h = 260.0 + 26.0 * (wave(x / 55.0, 9.0) - 0.5) + 7.0 * (wave(x / 13.0, 19.0) - 0.5);
                let crest = size * (0.10 + 0.07 * (wave(x / 70.0, 3.0) - 0.5));
                for j in 0..n {
                    let z = j as f32 * cell;
                    let down = (z - crest) / (size - crest);
                    let degrees: f32 = if down < 0.0 { -40.0 } else { 52.0 - 32.0 * smooth(0.50, 0.95, down) + 9.0 * (wave(x / 60.0, z / 45.0) - 0.5) };
                    h -= degrees.to_radians().tan() * cell;
                    // Buttresses stand out between chutes, more of them higher up.
                    let bent = x + 22.0 * (wave(x / 80.0, z / 60.0 + 40.0) - 0.5);
                    let rib = |wide: f32, long: f32, k: f32| 1.0 - (2.0 * wave(bent / wide + k, z / long + k) - 1.0).abs();
                    let out = smooth(-0.02, 0.12, down) * (1.0 - smooth(0.55, 0.85, down));
                    let ribs = 17.0 * rib(34.0, 150.0, 5.0).powi(2) + 6.0 * rib(13.0, 60.0, 71.0).powi(2);
                    g.data[(j * n + i) as usize] = h + out * ribs;
                }
            }
            let map = MapConfig { seed: seed as u64, size_m: size, cells: n, roads: 0, ..MapConfig::new(MapPlace::Alpine) }.grow_on(&g).expect("a face");
            let h = map.height_field().data.clone();
            std::fs::write(&file, h.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            h
        }
    };
    let m = Mountain::new(rock.clone(), n as usize, cell, bevy_math::Vec2::ZERO, Winter { gaps: num("GAPS", 0.0), weak: weak(), ..Winter::FACE });
    if let Ok(to) = std::env::var("DUMP") {
        use foreplay_snow::cover::Land;
        let top = (0..n * n).map(|k| m.column((k % n) as f32 * cell, (k / n) as f32 * cell).top());
        std::fs::write(to, rock.iter().copied().chain(top).flat_map(f32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
        std::process::exit(0);
    }
    m
}

/// What one of the others goes by: a line down the mountain, or a trough between two columns of bumps and a
/// speed for it.
/// An elk on the herd's own trail beside the run.
struct Elk {
    walker: Walker,
    /// 0 a bull, 1 and 2 cows.
    kind: usize,
    pace: f32,
    /// Which hooves stand, and have left their print.
    down: [bool; 4],
}

/// Elk keep out of deep snow and go in single file where others have trodden it down.
struct Herd {
    elk: Vec<Elk>,
}

/// How deep the trail is trodden (m): a guess, as deep as an elk's hock.
const TRAIL: f32 = 0.42;

impl Herd {
    /// `at` on the trail, which goes `yaw`'s way; `n` animals, the first one there.
    fn new(at: Vec3, yaw: f32, n: usize, land: &impl Land, cover: &mut Cover) -> Self {
        let ahead = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let side = Vec3::new(ahead.z, 0.0, -ahead.x);
        let way = |s: f32| at + ahead * s + side * (0.9 * (s * 0.21).sin() + 0.3 * (s * 0.63).sin());
        for i in -260..200 {
            let s = i as f32 * 0.1;
            let p = way(s) + side * (0.16 * (noise(Vec3::splat(s * 1.9)) - 0.5));
            // Trodden most in the middle, crumbled at the edges.
            for (wide, share) in [(0.34, 0.35), (0.25, 0.8), (0.17, 1.0)] {
                let c = land.column(p.x, p.z);
                let deep = (TRAIL * share * (0.85 + 0.3 * noise(p * 1.7))).min(0.8 * c.depth);
                let wide = wide * (0.8 + 0.4 * noise(p * 2.3 + 4.0));
                cover.press(land, &Plank { x: p.x, z: p.z, along: (ahead.x, ahead.z), half: 0.10, wide }, c.push(c.top() - deep));
            }
        }
        let elk = (0..n).map(|k| {
            let back = -3.4 * k as f32 - 0.8 * noise(Vec3::splat(k as f32 * 7.3 + 0.5));
            let (p, q) = (way(back), way(back + 0.5));
            let kind = if k + 1 == n { 0 } else { 1 + k % 2 };
            let plan = Self::plan(kind);
            let go = q - p;
            let mut walker = Walker::new(&plan, p.with_y(cover.top(land, p.x, p.z)), go.x.atan2(go.z));
            for _ in 0..30 {
                walker.step(DT, &Intent::STAND, |p| cover.top(land, p.x, p.y));
            }
            Elk { walker, kind, pace: 1.0, down: [true; 4] }
        }).collect();
        Self { elk }
    }

    fn plan(kind: usize) -> Plan {
        if kind == 0 { Plan::elk(5) } else { Plan::elk_cow(7 + kind as u64) }
    }

    /// They walk on until somebody comes close, then stand and look.
    fn step(&mut self, skier: Vec3, land: &impl Land, cover: &mut Cover) {
        for (k, e) in self.elk.iter_mut().enumerate() {
            let near = e.walker.at.distance(skier);
            let sees = near < 26.0 - 3.0 * k as f32;
            e.pace += ((if sees { 0.0 } else { 1.1 }) - e.pace) * DT * 2.0;
            let mut want = Intent::go(if e.pace < 0.12 { 0.0 } else { e.pace });
            if sees {
                want.head = Neck::Look(skier + Vec3::Y);
                want.alarm = 0.6;
            }
            e.walker.step(DT, &want, |p| cover.top(land, p.x, p.y));
            let (stands, hooves) = (e.walker.standing(), e.walker.hooves());
            for i in 0..4 {
                if stands[i] && !e.down[i] {
                    let (p, yaw) = (hooves[i], e.walker.yaw);
                    let c = cover.column(land, p.x, p.z);
                    cover.press(land, &Plank { x: p.x, z: p.z, along: (yaw.sin(), yaw.cos()), half: 0.05, wide: 0.04 }, c.push(c.top() - 0.05_f32.min(0.5 * c.depth)));
                }
            }
            e.down = stands;
        }
    }
}

/// Every elk in its winter coat, hair by hair, with what snow lies on its back.
fn elk(s: &mut Set, herd: &Herd, eye: Vec3, fine: bool) {
    let coats: Vec<_> = std::thread::scope(|on| {
        let all: Vec<_> = herd.elk.iter().enumerate().map(|(k, e)| {
            on.spawn(move || {
                let plan = Herd::plan(e.kind);
                let mut body = plan.grow(if fine { 0.008 } else { 0.014 });
                for q in body.vertices.iter_mut().filter(|q| q.hair > 0.004) {
                    let lies = ((q.normal.y - 0.62) * 3.0).clamp(0.0, 1.0) * ((noise(q.pos * 9.0) + 0.6 * noise(q.pos * 41.0) - 0.86) * 4.0).clamp(0.0, 1.0);
                    q.colour = q.colour.lerp(v(0.80, 0.84, 0.90), 0.85 * lies);
                }
                let pose = e.walker.pose();
                // As many hairs as can be told apart from there.
                let far = (e.walker.at.distance(eye) / 6.0).clamp(1.0, 4.0);
                let hairs = (if fine { 900_000.0 } else { 250_000.0 }) / far;
                let mut tris = beast::Beast::coated_afar(&plan, &body, &pose, (hairs as usize, (2_400_000.0 / hairs).sqrt()), &mut trace::Rng(3 + k as u64));
                // The eye stands there as one triangle that is never drawn: ours are plain wet balls.
                tris.retain(|t| t.kind != eye::SIGHT);
                (body, pose, tris)
            })
        }).collect();
        all.into_iter().map(|t| t.join().expect("a coat")).collect()
    });
    // A coat is as bright as `r` when each of its hairs, in the shade of the others, sends on this
    // much of the light it gets (two streams of light in a deep layer).
    let hair_of = |c: Vec3| c.to_array().map(|r| 1.0 - ((1.0 - r) / (1.0 + r)).powi(2));
    for (body, pose, tris) in coats {
        for t in &tris {
            let hair = t.kind == beast::HAIR;
            let rough = if hair { 0.55 } else { t.c[0].uv.x };
            s.scene.add(&t.c.map(|c| c.p), &t.c.map(|c| c.n), &t.c.map(|c| if hair { hair_of(c.colour.clamp(Vec3::ZERO, Vec3::ONE)).into() } else { c.colour }), std::iter::once([0, 1, 2]), |_| Stuff::Solid { rough, coat: if hair { 0.15 } else { 0.25 } });
        }
        let posed = body.posed(&pose);
        let (at, n): (Vec<Vec3>, Vec<Vec3>) = posed.iter().map(|p| (p.0, p.1)).unzip();
        let dark = vec![v(0.010, 0.007, 0.005); at.len()];
        for e in &body.eyes {
            s.scene.add(&at, &n, &dark, body.indices[e.indices.clone()].chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.08, coat: 1.0 });
        }
    }
}

enum Lane {
    Line(Pilot),
    Bumps(f32, f32),
    /// Straight down, tucked this much.
    Race(f32),
    /// Down the ski cross course, so far to the left of its middle, off so many seconds after the gate falls.
    Cross(f32, f32),
    /// Standing about with the others.
    Stand,
}

/// Where three friends wait for a fourth: metres down the run, to the left, and the way their skis point.
const FRIENDS: [(f32, f32, f32); 3] = [(17.7, -7.9, 1.40), (20.4, -6.7, 1.70), (20.9, -4.4, -1.45)];

struct Run {
    /// Dead trunks over a winter trail.
    logs: Vec<trails::Log>,
    /// The way down where they start, and what stands there.
    yaw: f32,
    pilot: Option<Pilot>,
    trees: Vec<Tree>,
    slope: Place,
    cover: Cover,
    rider: Rider,
    /// The others who ski there, uphill of the first at the start.
    crew: Vec<(Rider, Lane)>,
    spray: Spray,
    /// What slides down beside them where it is steep; `SLUFF=0` holds it.
    sluff: Sluff,
    /// Snow that breaks off as one piece, with `SLAB`.
    slab: Option<Slab>,
    scene: String,
    time: f32,
    /// Which way a carved turn goes, and how far they are into it.
    side: f32,
    swing: f32,
    /// For a shot of a film: the middle and half the size of the ground that is drawn fine all through it, X and Z.
    stage: Option<[[f32; 2]; 2]>,
    /// And the way from there to its camera, which the sun goes by.
    seen: Vec3,
    /// `HERD=metres down the run,metres to its left,degrees off the level,how many`.
    herd: Option<Herd>,
}

/// Where racers stand in the gate, metres down the course.
const START: f32 = -1.5;

/// Hands on the posts of the start hold a racer back until the gate falls.
fn hold(r: &mut Rider) {
    r.skier.at.z = START;
    r.skier.velocity.z = 0.0;
}

impl Run {
    fn new(scene: &str, crew: &[Who]) -> Self {
        let me = &crew[0].me;
        if scene == "forest" || scene == "bowl" || scene == "steep" || scene == "trail" {
            let trail = (scene == "trail").then(trails::Trail::grow);
            let logs = trail.as_ref().map_or(vec![], |t| t.logs.clone());
            let mut m = if let Some(t) = &trail { t.land.clone() } else if scene == "steep" { face() } else { mountain() };
            let mut line = if let Some(t) = &trail { t.line.iter().step_by(2).copied().collect() } else { m.best(num("LONG", 220.0), num("STEEP", if scene == "steep" { 0.8 } else { 0.52 })) };
            assert!(line.len() > 10, "no line on this mountain");
            let start = line[0];
            m.shift(-start);
            line.iter_mut().for_each(|p| *p -= start);
            let way = line[3] - line[0];
            let yaw = way.x.atan2(way.z);
            let middle = line[line.len() / 2];
            let trees = if scene == "forest" { m.forest(&line, num("OPEN", 5.5), bevy_math::Vec2::new(middle.x, middle.z), 170.0, num("GAP_M", 4.2)) } else if let Some(t) = trail { t.trees } else { vec![] };
            // Jumps along the way: the first after so many metres, and how many.
            let mut jumps = vec![];
            for k in 0..if scene == "trail" { 0 } else { num("JUMPS", 0.0) as usize } {
                jumps.extend(m.dig(&line, num("JUMP_AT", 40.0) + 55.0 * k as f32, Kicker::booter(0.0, 0.0)));
            }
            eprintln!("jumps {jumps:.1?}");
            let mut pilot = Pilot::new(line.clone(), num("FAST", 8.5), num("BEAT", 2.4));
            (pilot.jumps, pilot.bold) = (jumps, num("BOLD", 0.9));
            pilot.shun = trees.iter().map(|t| Vec3::new(t.at.x, t.at.z, if scene == "trail" { 0.45 } else { 1.2 })).collect();
            if scene == "trail" {
                pilot.swing = num("SWING", 0.35);
                pilot.narrow = Some(1.1);
                pilot.low = logs.iter().map(|l| l.over).collect();
            }
            eprintln!("from {:.0} to {:.0}, {} trees", line[0], line[line.len() - 1], trees.len());
            eprintln!("falls {:.2?}", line.chunks(5).map(|c| (c[0].y - c[c.len() - 1].y) / (2.0 * (c.len() - 1).max(1) as f32)).collect::<Vec<_>>());
            let cover = Cover::new(0.05);
            let mut rider = Rider::new(me.build().clone(), Skis::POWDER, &m, &cover, (line[0].x, line[0].z), yaw);
            rider.skier.velocity = way.normalize() * 7.0;
            // Everybody at their own pace, the first one furthest down.
            let last = 3 * (crew.len() - 1);
            let from = |k: usize| line[last - 3 * k];
            // Each the way the line goes there.
            let goes = |k: usize| {
                let i = last - 3 * k;
                let way = line[i + 1] - line[i];
                (way.x.atan2(way.z), way.normalize() * 7.0)
            };
            let shift = from(0);
            rider = if last > 0 { Rider::new(me.build().clone(), Skis::POWDER, &m, &cover, (shift.x, shift.z), goes(0).0) } else { rider };
            rider.skier.velocity = goes(0).1;
            let others = crew.iter().enumerate().skip(1).map(|(k, w)| {
                let mut r = Rider::new(w.me.build().clone(), Skis::POWDER, &m, &cover, (from(k).x, from(k).z), goes(k).0);
                r.skier.velocity = goes(k).1;
                let mut p = Pilot::new(line.clone(), pilot.fast + 0.4 * k as f32, pilot.beat - 0.17 * k as f32);
                p.shun.clone_from(&pilot.shun);
                p.low.clone_from(&pilot.low);
                (p.narrow, p.swing) = (pilot.narrow, pilot.swing);
                p.jumps.clone_from(&pilot.jumps);
                p.bold = [0.9, 0.5, 0.0, 0.9][k % 4];
                (r, Lane::Line(p))
            }).collect();
            let mut cover = cover;
            let mut trees = trees;
            let herd = std::env::var("HERD").ok().map(|h| {
                let n: Vec<f32> = h.split(',').map(|x| x.parse().expect("a number")).collect();
                let mut left = n[0];
                let k = (1..line.len() - 1).find(|&k| {
                    left -= line[k].distance(line[k - 1]);
                    left <= 0.0
                }).unwrap_or(line.len() - 2);
                let way = line[k + 1] - line[k];
                let yaw = way.x.atan2(way.z);
                let at = line[k] + Vec3::new(yaw.cos(), 0.0, -yaw.sin()) * n[1];
                // Across the fall of the land towards the run, as they walk on steep ground.
                let up = |x: f32, z: f32| m.column(at.x + x, at.z + z).bed;
                let fall = Vec3::new(up(-4.0, 0.0) - up(4.0, 0.0), 0.0, up(0.0, -4.0) - up(0.0, 4.0)).normalize_or(Vec3::Z);
                let level = Vec3::new(fall.z, 0.0, -fall.x);
                let level = if level.dot(line[k] - at) < 0.0 { -level } else { level };
                let yaw = level.x.atan2(level.z) + n[2].to_radians();
                let herd = Herd::new(at, yaw, n[3] as usize, &m, &mut cover);
                // A trail goes round the trees.
                let ahead = Vec3::new(yaw.sin(), 0.0, yaw.cos());
                trees.retain(|t| {
                    let d = (t.at - at).with_y(0.0);
                    d.dot(ahead) > 20.0 || d.dot(ahead) < -26.0 || (d - ahead * d.dot(ahead)).length() > 1.9
                });
                herd
            });
            let (mut slab, mut sluff) = (m.slab(), Sluff::default());
            if let Some(s) = &mut slab {
                s.far = num("FAR", 40.0);
                sluff.most = 40_000;
            }
            return Self { logs, time: 0.0, side: 1.0, swing: 0.0, herd, stage: None, seen: Vec3::ZERO, crew: others, yaw, pilot: Some(pilot), trees, slab, slope: Place::Mountain(Box::new(m)), cover, rider, spray: Spray::new(400_000), sluff, scene: scene.into() };
        }
        if scene == "chasm" {
            let slope = Place::Towers(Box::new(towers::Towers::on(face())));
            let mut cover = Cover::new(0.05);
            cover.pours = true;
            let mut rider = Rider::new(me.build().clone(), Skis::POWDER, &slope, &cover, (num("FROM_X", 0.0), num("FROM_Z", -7.0)), 0.0);
            rider.skier.velocity = Vec3::new(0.0, -0.64, 0.77) * num("FAST", 2.0);
            return Self { logs: vec![], time: 0.0, side: 1.0, swing: 0.0, herd: None, stage: Some([[0.0, 1.5], [12.0, 12.5]]), seen: Vec3::new(0.35, 0.0, 1.0), crew: vec![], yaw: 0.0, pilot: None, trees: if let Place::Towers(t) = &slope { t.trees() } else { vec![] }, slope, cover, rider, spray: Spray::new(400_000), sluff: Sluff::default(), slab: None, scene: scene.into() };
        }
        let (slope, skis, speed) = match scene {
            "groomed" => (Slope::groomed(14.5), Skis::PISTE, 12.0),
            "friends" => (Slope::groomed(num("FALL", 14.5)), Skis::PISTE, 9.0),
            "carve" => (Slope::groomed(num("FALL", 20.0)), Skis::PISTE, num("FAST", 17.0)),
            "moguls" => (Slope::moguls(28.0), Skis::MOGUL, 6.0),
            "drop" => (Slope { cliff: Some([12.0, num("CLIFF", 5.0)]), ..Slope::new(num("FALL", 34.0), 2.6, num("RHO", 70.0)) }, Skis::POWDER, 8.5),
            "rollers" => (Slope { rollers: Some([10.0, 90.0, num("LONG", 8.6), num("HIGH", 0.55)]), ..Slope::groomed(num("FALL", 12.0)) }, Skis::PISTE, num("FAST", 14.5)),
            "cross" => (Slope { cross: Some(Cross::RUN), ..Slope::groomed(num("FALL", 15.0)) }, Skis::PISTE, 0.0),
            "pipe" => (Slope { pipe: Some(Pipe::BIG), ..Slope::groomed(num("FALL", 18.0)) }, Skis::PISTE, num("FAST", 9.0)),
            "shelf" => (Slope { cliff: Some([num("EDGE", 1.8), num("CLIFF", 2.0)]), ..Slope::new(num("FALL", 34.0), 2.6, num("RHO", 70.0)) }, Skis::POWDER, num("FAST", 3.2)),
            "jump" => (Slope { kicker: Some(Kicker::booter(0.0, 9.0)), ..Slope::new(num("FALL", 28.0), 1.2, num("RHO", 220.0)) }, Skis::MOGUL, num("FAST", 6.0)),
            "tumble" => (Slope::new(26.0, 2.4, num("RHO", 110.0)), Skis::POWDER, 4.0),
            "fall" => (Slope { pit: Some([0.0, 6.0, 2.2, 5.0]), ..Slope::new(20.0, 1.4, 110.0) }, Skis::POWDER, 0.0),
            _ => (Slope::new(num("FALL", 26.0), 2.4, num("RHO", 55.0)), Skis::POWDER, 7.0),
        };
        let cover = Cover::new(0.05);
        let from = match scene { "moguls" => (Moguls::FIELD.line(0.1), 14.0), "cross" => (LANES[0], START), _ => (0.0, 0.0) };
        let mut rider = Rider::new(me.build().clone(), skis, &slope, &cover, from, 0.0);
        rider.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * speed;
        if scene == "fall" {
            rider.skier.at = Vec3::new(0.0, slope.column(0.0, 6.0).top() + 5.0, 4.6);
            rider.skier.velocity = Vec3::Z * 1.6;
        }
        // In the bumps everybody has a trough of their own, now on one side of the first and now on the other.
        let others = crew.iter().enumerate().skip(1).filter(|_| scene == "moguls" || scene == "rollers" || scene == "cross" || scene == "friends").map(|(k, w)| {
            if scene == "friends" {
                let (z, x, yaw) = FRIENDS[(k - 1) % 3];
                return (Rider::new(w.me.build().clone(), skis, &slope, &cover, (x, z), yaw), Lane::Stand);
            }
            if scene == "cross" {
                // How long each of them takes to see the gate fall: a few hundredths apart, as on a results list.
                let r = Rider::new(w.me.build().clone(), skis, &slope, &cover, (LANES[k % 4], START), 0.0);
                return (r, Lane::Cross(LANES[k % 4], [0.0, 0.04, 0.11, 0.06][k % 4]));
            }
            let side = if k % 2 == 1 { 1.0 } else { -1.0 };
            if scene == "rollers" {
                // Side by side and behind each other, as in the clips of ski cross.
                let start = [(1.9, 1.7), (-2.1, 3.4), (0.4, 5.6)][(k - 1) % 3];
                let mut r = Rider::new(w.me.build().clone(), skis, &slope, &cover, (start.0, -start.1), 0.0);
                r.skier.velocity = rider.skier.velocity * (1.0 + 0.012 * k as f32);
                return (r, Lane::Race([0.9, 0.35, 0.0][(k - 1) % 3]));
            }
            let home = from.0 + side * Moguls::FIELD.wide * k.div_ceil(2) as f32;
            let mut r = Rider::new(w.me.build().clone(), skis, &slope, &cover, (home, from.1 - 2.3 * k as f32), 0.0);
            r.skier.velocity = rider.skier.velocity;
            (r, Lane::Bumps(home, 7.5 + 0.25 * side))
        }).collect();
        Self { logs: vec![], time: 0.0, side: 1.0, swing: 0.0, herd: None, stage: None, seen: Vec3::ZERO, crew: others, yaw: 0.0, pilot: None, trees: if let "groomed" | "carve" | "rollers" | "moguls" | "drop" | "pipe" | "jump" | "fall" | "tumble" | "cross" | "friends" | "powder" = scene { beside(&slope) } else { vec![] }, slope: Place::Slope(slope), cover, rider, spray: Spray::new(400_000), sluff: Sluff::default(), slab: None, scene: scene.into() }
    }

    /// Whoever skis there, the first one first.
    fn riders(&self) -> impl Iterator<Item = &Rider> {
        std::iter::once(&self.rider).chain(self.crew.iter().map(|c| &c.0))
    }

    fn step(&mut self, t: f32) {
        self.time = t;
        let all: Vec<(Vec3, Vec3)> = self.riders().map(|r| (r.skier.at, r.skier.velocity)).collect();
        let but = |k: usize| all.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, x)| *x).collect::<Vec<_>>();
        if let Some(p) = &mut self.pilot {
            p.mates = but(0);
        }
        // One of them talks for a while, then the next; the others look at that one, or at who comes down to them.
        let turn = (t / 4.5) as usize;
        let comes = all[0].1.length() > 1.0;
        let chat = |k: usize| {
            let speaker = if comes { 0 } else { [1, 0, 2, 3][turn % 4] % all.len() };
            let to = if speaker != k { speaker } else { (k + 1 + turn % 2) % all.len() };
            Some(Waits { looks: all[to].0 + Vec3::Y * 0.72, talks: speaker == k })
        };
        for (k, (r, p)) in self.crew.iter_mut().enumerate() {
            let waits = if let Lane::Cross(_, late) = &p { 0.7 + *late } else { 0.0 };
            let wish = match p {
                Lane::Stand => Wish { brake: 1.0, waits: chat(k + 1), ..Wish::default() },
                Lane::Line(p) => {
                    p.mates = but(k + 1);
                    p.step(DT, &r.skier)
                }
                Lane::Bumps(home, fast) => Moguls::FIELD.ride(&r.skier, *home, *fast, 0.0),
                Lane::Cross(lane, late) => if t < 0.7 + *late { Wish { tuck: 0.55 * LOW[(k + 1) % 4], ..Wish::default() } } else { Cross::RUN.ride(&r.skier, *lane, LOW[(k + 1) % 4], &but(k + 1)) },
                Lane::Race(tuck) => Wish { tuck: *tuck, ..Wish::default() },
            };
            r.step(DT, &wish, &self.slope, &mut self.cover);
            if waits > t {
                hold(r);
            }
            self.spray.throw(&r.skier, num("PUFF", 0.0003));
            self.spray.wade(&r.cuts, 0.0006);
            let (cover, slope) = (&self.cover, &self.slope);
            self.spray.splash(&r.skier, 0.0015, |x, z| cover.top(slope, x, z));
        }
        let s = &self.rider.skier;
        let wish = match self.scene.as_str() {
            _ if self.pilot.is_some() => self.pilot.as_mut().expect("a pilot").step(DT, s),
            "tumble" => Wish { turn: (t * TAU / 2.6).cos(), ..Wish::default() },
            "friends" => Wish { turn: if t < 1.1 { -0.8 * (t * TAU / 2.6).cos() } else { 0.0 }, brake: f32::from(u8::from(t > 1.1)), waits: chat(0), ..Wish::default() },
            "groomed" => Wish { turn: (t * TAU / 3.0).cos(), ..Wish::default() },
            // Laid over as far as the edges hold.
            "carve" => {
                // Round until they go this far across the hill, and then the other way.
                let way = s.velocity.x.atan2(s.velocity.z);
                if way * self.side > num("ACROSS", 0.8) {
                    self.side = -self.side;
                }
                self.swing += (self.side - self.swing) * (6.0 * DT);
                Wish { turn: num("OVER", 1.7) * self.swing, ..Wish::default() }
            }
            "moguls" => Moguls::FIELD.ride(s, Moguls::FIELD.line(0.1), 7.5, 0.0),
            "fall" | "shelf" => Wish::default(),
            // Slowly down to the edge, to look for a way.
            "chasm" => Wish { brake: if s.speed() > num("SLOW", 3.0) { num("BRAKE", 0.5) } else { 0.0 }, ..Wish::default() },
            "pipe" => Pipe::BIG.ride(s, &mut self.side),
            "rollers" => Wish { tuck: num("TUCK", 0.0), ..Wish::default() },
            "cross" if t < 0.7 => Wish { tuck: 0.55, ..Wish::default() },
            "cross" => Cross::RUN.ride(s, LANES[0], LOW[0], &but(0)),
            "jump" => Wish { turn: if t > 4.0 { ((t - 4.0) * TAU / 1.8).sin() } else { 0.0 }, pop: if s.air > 0.0 || s.at.z > 9.4 { 0.0 } else if s.at.z + 0.12 * s.velocity.z > 9.0 { 1.0 } else if s.at.z > 5.0 { 0.33 } else { 0.0 }, ..Wish::default() },
            "drop" => Wish { turn: if t > 3.2 { (0.7 * ((t - 3.2) * TAU / 2.8).sin()).clamp(-0.8, 0.8) } else { 0.0 }, ..Wish::default() },
            _ => Wish { turn: (t * TAU / num("BEAT", 2.6)).cos(), ..Wish::default() },
        };
        // `STOP=1.2`: from then on they swing across the hill to stop.
        let wish = if t > num("STOP", 1e9) { Wish { turn: 0.0, brake: 1.0, ..Wish::default() } } else { wish };
        // `TRICK=full` or `cross`, `OTHER=1` the other way round.
        let wish = match std::env::var("TRICK").as_deref() {
            Ok("full") => Wish { trick: Some((&foreplay_motion::trick::BACK_FULL, num("OTHER", 0.0) > 0.0)), ..wish },
            Ok("spin") => Wish { trick: Some((&foreplay_motion::trick::SPIN_GRAB, num("OTHER", 0.0) > 0.0)), ..wish },
            Ok("cross") => Wish { trick: Some((&foreplay_motion::trick::IRON_CROSS, num("OTHER", 0.0) > 0.0)), ..wish },
            _ => wish,
        };
        self.rider.step(DT, &wish, &self.slope, &mut self.cover);
        if self.scene == "cross" && t < 0.7 {
            hold(&mut self.rider);
        }
        if let Some(herd) = &mut self.herd {
            herd.step(self.rider.skier.at, &self.slope, &mut self.cover);
        }
        self.rider.may_fall = num("FALLS", 0.0) > 0.0;
        if t < num("TRIP", 1e9) && t + DT >= num("TRIP", 1e9) {
            self.rider.trip(DT, num("CATCH", 0.8), num("SLIP", 0.0));
        }
        if let Some(tumble) = &self.rider.tumble {
            self.spray.plough(DT, &tumble.hits, self.rider.skier.snow, 0.0008);
        }
        self.spray.throw(&self.rider.skier, num("PUFF", 0.0003));
        self.spray.wade(&self.rider.cuts, 0.0006);
        if self.rider.skier.buried > 0.0 {
            self.cover.settle(&self.slope);
        }
        if let Some(slab) = &mut self.slab {
            for r in std::iter::once(&self.rider).chain(self.crew.iter().map(|c| &c.0)) {
                let s = &r.skier;
                // `SLAB_AT=2.4`: before that nobody is heavy enough.
                if s.air <= 0.0 && t >= num("SLAB_AT", 0.0) && slab.load(&self.slope, s.feet(), s.load, s.sunk) {
                    println!("{t:.2} the layer cracks at {:.1}", s.feet());
                }
                slab.crush(s.feet(), 0.5, &mut self.sluff);
            }
            let trees = &self.trees;
            slab.step(DT, &self.slope, &mut self.cover, &mut self.sluff, |x, z| trees.iter().any(|t| (t.at.x - x).powi(2) + (t.at.z - z).powi(2) < 0.25));
        }
        if num("SLUFF", 1.0) > 0.0 {
            self.sluff.feed(DT, &self.rider.skier, &self.slope, &mut self.cover);
            self.crew.iter().for_each(|(r, _)| self.sluff.feed(DT, &r.skier, &self.slope, &mut self.cover));
            self.sluff.step(DT, &self.slope, &mut self.cover, &mut self.spray, if self.slab.is_some() { 0.06 } else { 0.015 });
        }
        let (cover, slope) = (&self.cover, &self.slope);
        self.spray.splash(&self.rider.skier, 0.0015, |x, z| cover.top(slope, x, z));
        self.spray.limbs = std::iter::once(&self.rider).chain(self.crew.iter().map(|c| &c.0)).flat_map(Rider::limbs).collect();
        let deep = !matches!(self.slope, Place::Slope(_));
        let down = if deep { self.spray.step_among(DT, |p| cover.below(slope, p.x, p.y, p.z).top(), true) } else { self.spray.step(DT, |x, z| cover.top(slope, x, z)) };
        for c in down {
            let spot = Plank { x: c.at.x, z: c.at.z, along: (0.0, 1.0), half: c.size.max(0.05), wide: c.size.max(0.05) };
            self.cover.lay_at(&self.slope, &spot, c.mass, 130.0, c.at.y);
        }
        if deep {
            if matches!(self.slope, Place::Towers(_)) {
                self.cover.settle(&self.slope);
            }
            let falls = std::mem::take(&mut self.cover.falls);
            self.spray.pour(&falls, num("PER", 0.005));
        }
    }

    fn note(&self) -> String {
        let s = &self.rider.skier;
        if let Some(t) = &self.rider.tumble {
            return format!("tumbles at {:.1} stirs {:.1} blow {:.1} skis {:?} still {:.1} torn {:.3}, {} in the air", s.at, t.stirs(), t.blow, t.worn(), t.still, t.torn(), self.spray.clumps.len());
        }
        if let Some(r) = &self.rider.rise {
            return format!("gets up {:.1} s, hips {:.2}", r.clock, s.at);
        }
        if let Some(slab) = &self.slab {
            println!("     {:?} {} blocks, {:.0} t broke off, {:.0} t crumbled, {} parcels, pull and rim {:.0?}", slab.fate, slab.blocks.len(), slab.broke / 1e3, slab.crumbled / 1e3, self.sluff.parcels.len(), slab.balance());
        }
        format!("at {:.1} {:.1} m/s yaw {:.2} edge {:.2} legs {:.2} load {:.2} sunk {:.2} spray {:.3} kg, {} in the air, {} lumps, {} parcels slide, shaken {:.1} hands {:?}{}", s.at, s.speed(), s.yaw, s.edge, s.legs, s.load, s.sunk, s.spray.0, self.spray.clumps.len(), self.spray.lumps.len(), self.sluff.parcels.len(), self.rider.shaken.length(), self.rider.now.poles.map(|p| p.set), self.rider.rise.as_ref().map_or("", |r| if r.rolls() { " on their back" } else { " getting up" }))
    }
}

/// Everything of somebody that follows from who they are.
struct Kit {
    look: &'static Look,
    head: Head,
    /// The middle of the head from the skull's joint, at rest.
    middle: Vec3,
    /// Compacted hand-only glove topology for exact bit-identical `trim::normals` without full-body work.
    hand_v2: Vec<u32>,
    hand_adj2_local: Vec<[u32; 3]>,
    hand_v1_in_v2: Vec<usize>,
    hand_padded: Vec<f32>,
    hand_adj1_local: Vec<[u32; 3]>,
    hand_tris_local: Vec<[u32; 3]>,
    /// Points of the drawn skin that clothes and gloves cover.
    under: Vec<bool>,
    /// Pre-filtered skin indices excluding triangles completely under clothes.
    visible_skin_indices: Vec<u32>,
    full_skin_indices_len: usize,
    /// Cached rigid helmet + goggles scene (`Stand`), reused across frames when `VIEW != "eyes"`.
    head_gear: Option<Arc<Scene>>,
    /// Cached rigid ski pole scenes keyed by pole length (matched within 0.1 mm).
    poles_cache: Vec<(f32, Arc<Scene>)>,
    /// How high a collar is on somebody who stands.
    collar: f32,
    ski: SkiLook,
}

impl Kit {
    fn new(one: &GamePerson, look: &'static Look, skis: Skis) -> Self {
        let a = &one.person.anatomy;
        let name = |i: u32| a.bone_name(i as usize).unwrap_or("").to_string();
        let body = &one.person.body;
        let (head, middle) = Head::of(one);
        let hands: Vec<bool> = body.bones.iter().map(|b| {
            let n = name(b[0]);
            n.starts_with("finger") || n.starts_with("metacarpal") || n.starts_with("carpal") || n.starts_with("hand")
        }).collect();
        // At rest the arms point sideways. A glove goes on over the wrist.
        let wrist = body.rest_positions.iter().zip(&hands).filter(|(_, h)| **h).map(|(p, _)| p[0].abs()).fold(f32::INFINITY, f32::min);
        let hands: Vec<bool> = body.rest_positions.iter().zip(&hands).map(|(p, h)| *h || p[0].abs() > wrist - 0.075).collect();
        let padded: Vec<f32> = body.rest_positions.iter().map(|p| 0.0042 + 0.007 * ((wrist + 0.02 - p[0].abs()) / 0.03).clamp(0.0, 1.0)).collect();

        // Build compact 2-ring hand sub-mesh so glove `trim::normals` is bit-identical to full-body normals.
        let body_tris = one.person.triangles();
        let n_body = body.rest_positions.len();
        let mut in_v1 = vec![false; n_body];
        let mut hand_adj1_orig: Vec<[u32; 3]> = Vec::new();
        let mut hand_tris_orig: Vec<[u32; 3]> = Vec::new();
        for &t in body_tris {
            if t.iter().any(|&i| hands[i as usize]) {
                hand_adj1_orig.push(t);
                for &i in &t {
                    in_v1[i as usize] = true;
                }
                if t.iter().all(|&i| hands[i as usize]) {
                    hand_tris_orig.push(t);
                }
            }
        }
        let mut v1_to_local = vec![u32::MAX; n_body];
        let mut hand_v1: Vec<u32> = Vec::new();
        let mut hand_padded: Vec<f32> = Vec::new();
        for i in 0..n_body {
            if in_v1[i] {
                v1_to_local[i] = hand_v1.len() as u32;
                hand_v1.push(i as u32);
                hand_padded.push(padded[i]);
            }
        }
        let mut in_v2 = vec![false; n_body];
        let mut hand_adj2_orig: Vec<[u32; 3]> = Vec::new();
        for &t in body_tris {
            if t.iter().any(|&i| in_v1[i as usize]) {
                hand_adj2_orig.push(t);
                for &i in &t {
                    in_v2[i as usize] = true;
                }
            }
        }
        let mut v2_to_local = vec![u32::MAX; n_body];
        let mut hand_v2: Vec<u32> = Vec::new();
        for i in 0..n_body {
            if in_v2[i] {
                v2_to_local[i] = hand_v2.len() as u32;
                hand_v2.push(i as u32);
            }
        }
        let hand_v1_in_v2: Vec<usize> = hand_v1.iter().map(|&i| v2_to_local[i as usize] as usize).collect();
        let hand_adj2_local: Vec<[u32; 3]> = hand_adj2_orig.iter().map(|t| t.map(|i| v2_to_local[i as usize])).collect();
        let hand_adj1_local: Vec<[u32; 3]> = hand_adj1_orig.iter().map(|t| t.map(|i| v1_to_local[i as usize])).collect();
        let hand_tris_local: Vec<[u32; 3]> = hand_tris_orig.iter().map(|t| t.map(|i| v1_to_local[i as usize])).collect();

        let joint = (0..a.bones().len()).find(|i| a.bone_name(*i) == Some("skull")).map_or(Vec3::ZERO, |i| Vec3::from_slice(&a.bones()[i].head));
        let collar = joint.y + middle.y - 0.222;
        let rest_draw0 = &one.draws(&body.rest_positions, joint, Quat::IDENTITY, Mat4::IDENTITY)[0].mesh;
        let under: Vec<bool> = rest_draw0.vertices.iter().map(|q| q.pos[1] < collar - 0.05 || q.pos[0].abs() > wrist - 0.10).collect();
        let full_skin_indices_len = rest_draw0.indices.len();
        let visible_skin_indices: Vec<u32> = rest_draw0
            .indices
            .chunks_exact(3)
            .filter(|t| !t.iter().all(|i| under.get(*i as usize).is_some_and(|u| *u)))
            .flatten()
            .copied()
            .collect();
        let [ground, one_, two] = look.paint.map(Vec3::from);
        let ski = SkiLook { length: skis.length, waist: skis.waist, sidecut: skis.sidecut, rocker: if skis.waist > 0.1 { 0.30 } else { 0.14 }, paint: [ground, one_, two] };
        Self {
            look,
            head,
            middle,
            hand_v2,
            hand_adj2_local,
            hand_v1_in_v2,
            hand_padded,
            hand_adj1_local,
            hand_tris_local,
            under,
            visible_skin_indices,
            full_skin_indices_len,
            head_gear: None,
            poles_cache: Vec::new(),
            collar,
            ski,
        }
    }

    /// Where the head's middle is, and its turn.
    fn crown(&self, me: &Athlete) -> (Vec3, Quat) {
        let (at, turn) = me.skull();
        (at + turn * self.middle, turn)
    }

    /// Returns the cached rigid helmet + goggles [`Scene`] for instancing via [`Stand`].
    fn head_gear_scene(&mut self) -> Arc<Scene> {
        if let Some(cached) = &self.head_gear {
            return cached.clone();
        }
        let [_, _, _, helmet] = self.look.wear.map(Vec3::from);
        let mut s = Set { scene: Scene::default() };
        skis::helmet(&mut s, &self.head, helmet, self.look.paint[1].into());
        skis::goggles(&mut s, &self.head, self.look.lens.map(Vec3::from), v(0.022, 0.022, 0.026));
        s.scene.ready();
        let arc = Arc::new(s.scene);
        self.head_gear = Some(arc.clone());
        arc
    }

    /// Returns a cached rigid ski pole [`Scene`] matched within 0.1 mm of `long`.
    fn pole_scene(&mut self, long: f32) -> Arc<Scene> {
        if let Some((_, cached)) = self.poles_cache.iter().find(|(k, _)| (*k - long).abs() < 1e-4) {
            return cached.clone();
        }
        let mut s = Set { scene: Scene::default() };
        skis::pole(&mut s, long, self.look.paint[1].into());
        s.scene.ready();
        let arc = Arc::new(s.scene);
        if self.poles_cache.len() >= 8 {
            self.poles_cache.clear();
        }
        self.poles_cache.push((long, arc.clone()));
        arc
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

/// The skin as the clothes feel it: legs stand in the middle of the boots and are as thick as those,
/// or as there is room for between the two.
fn booted(skin: &[[f32; 3]], boots: &[(Vec3, Quat, Vec3); 2], size: f32, thick: f32, on: f32) -> Vec<[f32; 3]> {
    let top = 0.285 * size;
    // Each shaft from the ankle to the knee, in the world.
    let shafts = boots.map(|(at, turn, knee)| {
        let ankle = Vec3::new(0.0, STACK + 0.08 * size, -0.03 * size);
        (at + turn * ankle, turn * (knee - ankle).normalize(), turn * Vec3::Z)
    });
    // The leg a point belongs to is the nearer one: which, how high up it and how far from its middle.
    let part = |p: Vec3| {
        let [a, b] = shafts.map(|(ankle, up, _)| {
            let h = (p - ankle).dot(up);
            (h, p - ankle - up * h)
        });
        let k = usize::from(b.1.length() < a.1.length());
        let (h, out) = [a, b][k];
        (out.length() < 0.13 * size && h > -0.14 && h < top).then_some((k, h, out))
    };
    // The leg itself does not run through the middle of the boot.
    let mut ends = [[(f32::MAX, f32::MIN); 2]; 2];
    for (k, h, out) in skin.iter().filter_map(|p| part(Vec3::from(*p))) {
        if h > 0.04 && h < 0.2 {
            let (_, up, ahead) = shafts[k];
            let side = up.cross(ahead).normalize();
            for (e, way) in ends[k].iter_mut().zip([side, side.cross(up)]) {
                *e = (e.0.min(out.dot(way)), e.1.max(out.dot(way)));
            }
        }
    }
    let middles = [0, 1].map(|k| {
        let (_, up, ahead) = shafts[k];
        let side = up.cross(ahead).normalize();
        let [a, b] = ends[k].map(|(low, high)| if low < high { 0.5 * (low + high) } else { 0.0 });
        side * a + side.cross(up) * b
    });
    skin.iter()
        .map(|p| {
            let p = Vec3::from(*p);
            let Some((k, h, out)) = part(p) else { return p.to_array() };
            let ((ankle, up, ahead), other) = (shafts[k], shafts[1 - k]);
            // The foot below the ankle already stands where it should.
            let off = middles[k] * ((h + 0.04) / 0.08).clamp(0.0, 1.0);
            let own = out - off;
            let way = own.normalize_or(ahead);
            // Over the instep the shell is as thick, and no step up from it to the shaft.
            let r = if h < 0.0 && out.dot(ahead) > 0.05 { thick.max(own.length()) } else { thick };
            let axis = ankle + up * h;
            let across = other.0 + other.1 * (axis - other.0).dot(other.1) - axis;
            let room = 0.5 * across.length() - 0.004;
            let r = r.min(room / way.dot(across.normalize_or(way)).max(0.01));
            let ease = ((top - h) / 0.05).clamp(0.0, 1.0) * on;
            (axis + (off + own).lerp(way * r, ease)).to_array()
        })
        .collect()
}

/// Axes of their own somewhere.
#[derive(Clone, Copy)]
struct Place3 {
    at: Vec3,
    turn: Quat,
}

impl Place3 {
    fn inside(&self, skin: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let back = self.turn.inverse();
        skin.iter().map(|p| (back * (Vec3::from(*p) - self.at)).to_array()).collect()
    }
    fn outside(&self, p: Vec3) -> Vec3 {
        self.at + self.turn * p
    }
}

struct Who {
    one: GamePerson,
    me: Athlete,
    kit: Kit,
    /// The clothes, and the place they are worked out in: it goes along with the hips and turns with them.
    clothes: Option<(Clothes, Place3)>,
    /// How the hips stood when the clothes were put on.
    stood: Quat,
    /// How fast that place goes.
    speed: Vec3,
    /// How far the boots are on, 0 to 1.
    boots: f32,
    pose: PoseSpec,
    /// Raw posed skin cached by [`Self::follow`] so [`person`] avoids redundant skinning on the same tick.
    last_skin: Option<Vec<[f32; 3]>>,
    /// Cached crown-local face (`draws[1]`: eyes, lashes, brows) [`Scene`] keyed by mesh `Weak` pointer.
    face_cache: Option<(std::sync::Weak<foreplay_showcase::mesh::Mesh>, Arc<Scene>)>,
    /// Cached crown-local, helmet-culled hair [`Scene`] keyed by skull-space gravity direction (`turn.inverse() * NEG_Y`).
    hair_cache: Option<(Vec3, Arc<Scene>)>,
}

impl Who {
    fn new(look: &'static Look, skis: Skis) -> Self {
        let one = GamePerson::named_in(look.name, 60_000, |o| *o = o.base_body()).expect("nobody of that name");
        let me = Athlete::new(&one.person).expect("joints");
        let kit = Kit::new(&one, look, skis);
        eprintln!("{:?}", kit.head);
        Self { one, me, kit, clothes: None, stood: Quat::IDENTITY, speed: Vec3::ZERO, boots: 0.0, pose: PoseSpec::default(), last_skin: None, face_cache: None, hair_cache: None }
    }
}

impl Who {
    /// The body as it is now, and the clothes a step on.
    fn follow(&mut self, now: &Skiing, plain: bool, cloth: f32) {
        self.pose = self.me.pose_on_snow(now);
        let size = self.me.build().size;
        if plain {
            self.last_skin = None;
            return;
        }
        let skin = self.one.person.pose(&self.pose).unwrap();
        self.last_skin = Some(skin.clone());
        // The boots grow into the trousers, or they would stand outside them at once.
        self.boots = (self.boots + DT / 0.7).min(1.0);
        let skin = booted(&skin, &boots(now, &self.me, size), size, 0.088 * size, self.boots);
        let sk = &self.me.build().sk;
        let hips = sk.find(&["Hips"]).expect("hips");
        let (at, hips) = (now.body.pos[hips], now.body.rot[hips]);
        match &mut self.clothes {
            Some((c, place)) => {
                // They are worked out in a place that goes along, or a fast skier would run out of the cloth.
                // What that leaves out comes back as a pull: the push of the start or the landing, and the wind.
                // Its middle is in the hips, or a flip would swing the body round in there.
                let speed = (at - place.at) / DT;
                let push = if self.speed == Vec3::ZERO { Vec3::ZERO } else { ((speed - self.speed) / DT).clamp_length_max(30.0) };
                self.speed = speed;
                // Nor does cloth keep up with legs that go round with a flip.
                let turn = (hips * self.stood.inverse()).normalize();
                c.turned((place.turn.inverse() * turn).normalize(), DT);
                *place = Place3 { at, turn };
                let pull = Vec3::NEG_Y * 9.81 - push - speed * WIND;
                c.pull(turn.inverse() * pull, 0.25);
                c.step(&place.inside(&skin), DT);
            }
            None => {
                let wear = self.kit.look.wear;
                self.clothes = Some((Clothes::new(&self.one.person, &[("ski pants", Some(wear[1])), ("ski jacket", Some(wear[0]))], "", &moved(&self.pose, -at), cloth), Place3 { at, turn: Quat::IDENTITY }));
                self.stood = hips;
            }
        }
    }
}

/// The same pose elsewhere.
fn moved(pose: &PoseSpec, by: Vec3) -> PoseSpec {
    let mut p = pose.clone();
    p.root_translation = (Vec3::from(p.root_translation) + by).to_array();
    p
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let num_env = num;
    let num = |i: usize, or: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(or);
    let scene = arg(2, "powder");
    let t = num(3, 3.0);
    let (w, h, rays) = (num(4, 400.0) as usize, num(5, 500.0) as usize, num(6, 0.0) as u32);
    let frames = num(13, 1.0) as usize;
    let gap: f32 = std::env::var("GAP").ok().and_then(|g| g.parse().ok()).unwrap_or(0.1);
    let plain = std::env::var("PLAIN").is_ok();
    let who: usize = std::env::var("AS").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
    // `CREW=3`: that many of the cast on one run.
    let mut crew: Vec<Who> = (who..who + num_env("CREW", 1.0) as usize).map(|k| Who::new(&LOOKS[k % LOOKS.len()], match scene.as_str() { "groomed" | "friends" | "carve" | "rollers" | "pipe" | "cross" => Skis::PISTE, "moguls" | "jump" => Skis::MOGUL, _ => Skis::POWDER })).collect();
    let mut run = Run::new(&scene, &crew);
    let clock = std::time::Instant::now();
    // `FILM=degrees from the way down,metres away,share of the picture a skier fills,height of the camera`: a shot.
    let film = std::env::var("FILM").ok().map(|f| {
        let mut f = f.split(',').map(|x| x.parse::<f32>().expect("FILM=30,14,0.4,1.4"));
        let mut next = || f.next().expect("four numbers");
        let how = [next().to_radians(), next(), next(), next()];
        plan(&mut run, &mut Run::new(&scene, &crew), t, frames, gap, how)
    });
    let view = std::env::var("VIEW").ok().filter(|_| scene == "chasm" && rays > 0).map(|view| {
        let mut scout = Run::new(&scene, &crew);
        let head = crew[0].kit.middle;
        towers::film(&view, &mut scout, &mut crew[0].me, head, t, frames, gap)
    });
    // `FROM=48`: the frames before were drawn already, or are drawn elsewhere.
    let skip = num_env("FROM", 0.0) as usize;
    // `UNTIL=60`: the rest is drawn elsewhere. FRAMES stays the length of the whole, or the camera slows down here.
    let until = (num_env("UNTIL", frames as f32) as usize).clamp(1, frames);
    let last = t + (until - 1) as f32 * gap;
    let mut made = 0;
    let mut path = vec![];
    let mut still_cache: Option<StillCache> = None;
    let mut snow_look_cache = SnowLookCache::default();
    let mut snow_bvh_cache = SnowBvhCache::default();
    let mut haze_reuse = HazeReuse::default();
    let static_eye = film.is_some() && std::env::var("ALONG").is_err();
    let every = num_env("EVERY", 1.0) as usize;
    let forest_views: Vec<(Vec3, Vec3)> = film
        .as_ref()
        .filter(|_| static_eye && view.is_none())
        .map(|f| {
            f.iter()
                .enumerate()
                .filter(|(m, _)| *m >= skip && m.is_multiple_of(every))
                .map(|(_, c)| (c.eye, (c.target - c.eye).normalize()))
                .collect()
        })
        .unwrap_or_default();
    for i in 0..=(last / DT).round() as usize {
        let now = i as f32 * DT;
        run.step(now);
        if rays == 0 {
            // Seen from the side of the run, as a tracker of films would write it down.
            if let Ok(to) = std::env::var("POINTS") {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(to).expect("points");
                let bones = ["Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot"];
                if i == 0 {
                    let head: Vec<String> = ["shoulder", "elbow", "hand", "hip", "knee", "ankle"].iter().flat_map(|n| ["l", "r"].map(|s| format!("{s}_{n}_x,{s}_{n}_y"))).collect();
                    writeln!(f, "frame,{}", head.join(",")).unwrap();
                }
                let (sin, cos) = run.yaw.sin_cos();
                let sk = &crew[0].me.build().sk;
                let row: Vec<String> = bones.iter().flat_map(|b| ["Left", "Right"].map(|s| {
                    let p = run.rider.now.body.pos[sk.find(&[&format!("{s}{b}")]).expect("a joint")];
                    format!("{:.4},{:.4}", p.x * sin + p.z * cos, -p.y)
                })).collect();
                writeln!(f, "{i},{}", row.join(",")).unwrap();
            }
            // The same joints in space, metres, to lay beside what was tracked in the films.
            if let Ok(to) = std::env::var("JOINTS") {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(to).expect("joints");
                let sk = &crew[0].me.build().sk;
                let now = &run.rider.now;
                let mut at: Vec<Vec3> = ["Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot"].iter().flat_map(|b| ["Left", "Right"].map(|s| now.body.pos[sk.find(&[&format!("{s}{b}")]).expect("a joint")])).collect();
                at.extend([at[10] + now.skis[0].turn * Vec3::Z * 0.2, at[11] + now.skis[1].turn * Vec3::Z * 0.2]);
                writeln!(f, "{}", at.iter().map(|p| format!("{:.4},{:.4},{:.4}", p.x, p.y, p.z)).collect::<Vec<_>>().join(",")).unwrap();
            }
            // `POKES=1`: how far each ski is clear of the rock and snow as they are drawn, from tail to tip; 2 on the
            // snow too, which is slow.
            if std::env::var("POKES").is_ok() && (run.rider.skier.air > 0.1 || std::env::var("POKES").is_ok_and(|p| p == "2")) && i % 3 == 0 {
                pokes(&run, now);
            }
            if i % 10 == 0 {
                println!("{now:.2} {}", run.note());
                if std::env::var("LOOK").is_ok() {
                    let k = &run.rider.skier;
                    let ring: Vec<String> = (-3..=3).map(|a| {
                        let w = k.yaw + a as f32 * 0.5;
                        let h: Vec<String> = [0.8f32, 1.6, 3.0, 6.0].iter().map(|d| format!("{:.1}", run.cover.top(&run.slope, k.at.x + w.sin() * d, k.at.z + w.cos() * d) - k.feet().y)).collect();
                        h.join("/")
                    }).collect();
                    println!("     round {ring:?}");
                }
            }
            continue;
        }
        path.push(run.rider.skier.at);
        if now < t - SETTLE {
            continue;
        }
        // Everybody's clothes at the same time.
        let cloth = num(12, 0.02);
        std::thread::scope(|on| {
            for (who, rider) in crew.iter_mut().zip(run.riders()) {
                on.spawn(move || who.follow(&rider.now, plain, cloth));
            }
        });
        if made < until && i as f32 >= ((t + made as f32 * gap) / DT).round() {
            let n = path.len().min(30);
            let mean = path[path.len() - n..].iter().sum::<Vec3>() / n as f32;
            let heart = if let (Some(herd), true) = (&run.herd, std::env::var("AT_HERD").is_ok()) { herd.elk[0].walker.at + Vec3::Y * 1.0 } else { Vec3::new(0.5 * (mean.x + path[path.len() - 1].x), path[path.len() - 1].y, path[path.len() - 1].z) };
            let target = heart + Vec3::Y * num(8, -0.15);
            // `OVER=0.4`: past the first elk to the skiers, looking that far on from it to them.
            let over = run.herd.as_ref().filter(|_| std::env::var("OVER").is_ok()).map(|h| {
                let (elk, to) = (h.elk[0].walker.at + Vec3::Y, path[path.len() - 1]);
                (elk.lerp(to, num_env("OVER", 0.4)), elk - to)
            });
            let target = over.map_or(target, |o| o.0 + Vec3::Y * num(8, -0.15));
            let way = num(7, 150.0).to_radians() + over.map_or(run.yaw, |o| o.1.x.atan2(o.1.z));
            let out = v(way.sin(), 0.0, way.cos());
            let mut eye = target + out * num(11, 5.0) + Vec3::Y * num(10, 0.3);
            // The slope falls away under whoever stands down the hill.
            eye.y += run.cover.top(&run.slope, eye.x, eye.z) - run.cover.top(&run.slope, target.x, target.z);
            if !run.trees.is_empty() && over.is_none() && film.is_none() {
                eye = run.open_view(target, eye);
            }
            if run.scene == "pipe" {
                // From the floor of the pipe.
                eye.x = 0.2 * target.x;
                eye.y = run.cover.top(&run.slope, eye.x, eye.z) + 1.6;
            }
            eye.y = eye.y.max(run.cover.top(&run.slope, eye.x, eye.z) + 0.25);
            if let Some(h) = &run.herd {
                eprintln!("elk {:.1?} m from the first skier", h.elk.iter().map(|e| e.walker.at.distance(path[path.len() - 1])).collect::<Vec<_>>());
            }
            eprintln!("moved and dressed {:.1?}: {}", clock.elapsed(), run.note());
            let camera = film.as_ref().map_or(Camera { eye, target, fov: num(9, 0.50), lens: 0.006 }, |f| Camera { ..f[made] });
            if made < skip || !made.is_multiple_of(num_env("EVERY", 1.0) as usize) {
                made += 1;
                continue;
            }
            let (camera, up) = view.as_ref().map_or((camera, Vec3::Y), |f| (Camera { ..f[made].0 }, f[made].1));
            let bytes = picture(&run, &mut crew, (&camera, up), (w, h, rays), frames == 1 || rays > 6, &forest_views, &mut still_cache, &mut snow_look_cache, &mut snow_bvh_cache, &mut haze_reuse);
            if let (Ok(to), true) = (std::env::var("GUIDES"), frames > 1) {
                // The light itself too, or the next picture writes over it.
                for name in ["c", "n", "f"].into_iter().filter(|n| *n != "f" || std::env::var("RAW").is_ok()) {
                    std::fs::rename(format!("{to}.{name}"), format!("{to}_{made:03}.{name}")).expect("guides");
                }
            }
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

impl Run {
    /// How much room a sight from `a` to `b` has beside the crowns and over the snow, in metres.
    fn room(&self, a: Vec3, b: Vec3) -> f32 {
        // A crown is a cone, about 0.17 of its height wide at the foot (`foreplay_flora::species`).
        const HIGH: f32 = 30.0;
        let n = (a.distance(b) / 0.4).ceil().max(1.0) as usize;
        let mut room = f32::MAX;
        for p in (0..=n).map(|k| a.lerp(b, k as f32 / n as f32)) {
            for t in self.trees.iter().filter(|t| t.at.distance_squared(p) < 1600.0) {
                let up = p.y - t.at.y;
                let wide = (0.19 * (HIGH * t.size - up)).max(0.0);
                room = room.min((p - t.at).with_y(0.0).length() - wide);
            }
            room = room.min(2.0 * (p.y - self.cover.top(&self.slope, p.x, p.z)));
        }
        room
    }

    /// The sun stands `SUN` degrees round from `seen`. On a mountain a ridge may hide it there: then `seen` turns as far
    /// as it must for the sun to reach most of the way down.
    fn sunny(&self, way: &[Vec3], seen: Vec3) -> Vec3 {
        if matches!(self.slope, Place::Slope(_)) {
            return seen;
        }
        let lit = |turn: f32| {
            let seen = Quat::from_rotation_y(turn) * seen.with_y(0.0).normalize();
            let sun = (Quat::from_rotation_y(num("SUN", -52.0).to_radians()) * seen + Vec3::Y * num("HIGH", 0.65)).normalize();
            let reached = way.iter().step_by(4).filter(|p| (1..150).all(|k| {
                let q = **p + Vec3::Y + sun * (1.5 * k as f32);
                q.y > self.cover.top(&self.slope, q.x, q.z)
            }));
            reached.count() as f32 / way.len().div_ceil(4) as f32
        };
        let turns = (-18..=18).map(|k| (k as f32 * 10.0).to_radians());
        let (share, turn) = turns.map(|a| (lit(a), a)).max_by(|a, b| (a.0 - 0.15 * a.1.abs()).total_cmp(&(b.0 - 0.15 * b.1.abs()))).expect("some way round");
        eprintln!("sun on {:.0} % of the way, {:.0} degrees round; {:.0} % where it was asked for", share * 100.0, turn.to_degrees(), lit(0.0) * 100.0);
        Quat::from_rotation_y(turn) * seen
    }

    /// The place nearest to `eye` from which no tree stands before `target`; the most open one where there is none.
    fn open_view(&self, target: Vec3, eye: Vec3) -> Vec3 {
        let out = eye - target;
        let mut best = (f32::MIN, eye);
        for turn in -35..=36 {
            for (far, up) in [1.0, 1.25, 0.8, 1.5, 0.6].into_iter().flat_map(|f| [0.0, 1.0, -0.8, 2.0].map(|u| (f, u))) {
                let mut at = target + Quat::from_rotation_y((turn as f32 * 5.0).to_radians()) * out * far;
                at.y = target.y + out.y * far + up;
                at.y = at.y.max(self.cover.top(&self.slope, at.x, at.z) + 0.3);
                let score = self.room(at, target).min(0.8) - 0.004 * (turn as f32).abs() - 0.2 * (far - 1.0).abs() - 0.03 * up.abs();
                if score > best.0 {
                    best = (score, at);
                }
            }
        }
        eprintln!("seen from {:.1} m with {:.2} m of room", best.1.distance(target), self.room(best.1, target));
        best.1
    }
}

/// The cameras of a shot of a film, one for each frame. It is skied once beforehand; then somebody stands where they
/// see all of it between the trees, `from` radians from the way down, and pans along, with the lens so long that a
/// skier fills `share` of the picture.
fn plan(run: &mut Run, scout: &mut Run, t: f32, frames: usize, gap: f32, [from, far, share, high]: [f32; 4]) -> Vec<Camera> {
    let (mut path, mut both) = (vec![], vec![]);
    // Some way before and after, so that the camera is in motion already.
    const MORE: usize = 24;
    for i in 0..=((t + (frames + MORE) as f32 * gap) / DT).round() as usize {
        scout.step(i as f32 * DT);
        let skiers = scout.riders().map(|r| r.skier.at).fold(Vec3::ZERO, |a, b| a + b) / scout.riders().count() as f32;
        // With elk the picture stays with them, and turns a little towards the skiers who come by.
        let elk = scout.herd.as_ref().map_or(skiers, |h| h.elk.iter().map(|e| e.walker.at).sum::<Vec3>() / h.elk.len() as f32 + Vec3::Y);
        let off = skiers - elk;
        path.push(if scout.herd.is_some() { elk + off * 0.6 * (-(off.length() / 11.0).powi(2)).exp() } else { skiers });
        both.push((elk, skiers));
    }
    let first: Vec<Vec3> = (0..frames + 2 * MORE).map(|k| path[(((t + (k as f32 - MORE as f32) * gap) / DT).round().max(0.0) as usize).min(path.len() - 1)]).collect();
    // A hand on a tripod head is slow to follow.
    let even = |all: &[Vec3], wide: f32| -> Vec<Vec3> {
        (0..all.len()).map(|k| {
            let (mut sum, mut by) = (Vec3::ZERO, 0.0);
            for (j, p) in all.iter().enumerate() {
                let w = (-0.5 * ((j as f32 - k as f32) * gap / wide).powi(2)).exp();
                sum += *p * w;
                by += w;
            }
            sum / by
        }).collect()
    };
    let aim = even(&first, 0.16);
    let shot = &aim[MORE..MORE + frames];
    let of = |k: usize| (((t + k as f32 * gap) / DT).round() as usize).min(both.len() - 1);
    let (lo, hi) = (0..frames).map(|k| both[of(k)]).chain(shot.iter().map(|p| (*p, *p))).fold((Vec3::MAX, Vec3::MIN), |(l, h), (p, q)| (l.min(p).min(q), h.max(p).max(q)));
    run.stage = Some([[0.5 * (lo.x + hi.x), 0.5 * (lo.z + hi.z)], [0.5 * (hi.x - lo.x) + 4.0, 0.5 * (hi.z - lo.z) + 4.0]]);
    let way = shot[frames - 1] - shot[0];
    let (way, middle) = if scout.herd.is_some() { (both[of(frames - 1)].1 - both[of(0)].1, both[of(frames / 2)].0) } else { (way, shot[frames * 3 / 5]) };
    // What has to be seen all the time: every elk, and the skiers while they are near them.
    let mut watched: Vec<Vec3> = shot.iter().step_by(6).copied().collect();
    if let Some(h) = &scout.herd {
        watched = (0..frames).step_by(8).map(|k| both[of(k)]).filter(|(e, s)| e.distance(*s) < 14.0).map(|b| b.1).collect();
        watched.extend(h.elk.iter().flat_map(|e| [0.8, -0.8].map(|d| e.walker.at + v(e.walker.yaw.sin() * d, 1.1, e.walker.yaw.cos() * d))));
    }
    let base = way.x.atan2(way.z) + from;
    let mut best = (f32::MIN, Vec3::ZERO);
    for turn in -30..=30 {
        for step in 0..9 {
            for up in [0.0, 0.7, 1.5, 2.6] {
                let a = base + (turn as f32 * 4.0).to_radians();
                let d = far * (0.6 + 0.12 * step as f32);
                let mut eye = middle + v(a.sin(), 0.0, a.cos()) * d;
                eye.y = scout.cover.top(&scout.slope, eye.x, eye.z) + high + up;
                // Nobody skis over the camera.
                let close = shot.iter().chain(&watched).map(|p| p.distance(eye)).fold(f32::MAX, f32::min);
                let see = |p: &Vec3| scout.room(eye, *p).min(scout.room(eye, *p - Vec3::Y * 0.7) + 0.6).clamp(-1.0, 0.7);
                let n = watched.len() as f32;
                let (sum, least) = watched.iter().map(see).fold((0.0, f32::MAX), |(s, l), r| (s + r, l.min(r)));
                let score = sum / n + least - 0.006 * (turn as f32).abs() - 0.3 * ((d / far) - 1.0).abs() - 0.05 * up - (2.6 - close).max(0.0) * 3.0;
                if score > best.0 {
                    best = (score, eye);
                }
            }
        }
    }
    // `ALONG=metres ahead,to the left,above the hips,degrees high`: it goes down with them, as on a stick held out.
    if let Ok(f) = std::env::var("ALONG") {
        let f: Vec<f32> = f.split(',').map(|x| x.parse().expect("ALONG=1.9,0.3,0.1,55")).collect();
        let calm = even(&first, 0.30);
        let (n, back) = (calm.len() - 1, (0.35 / gap) as usize);
        let ways: Vec<Vec3> = (0..=n).map(|k| (calm[(k + back).min(n)] - calm[k.saturating_sub(back)]).with_y(0.0).normalize_or(Vec3::Z)).collect();
        let ways = even(&ways, 0.35);
        run.seen = ways[n / 2];
        // Between trees it keeps to the trail: so many metres further down it than they are, or behind.
        if let (true, Some(pilot)) = (scout.scene == "trail", &scout.pilot) {
            let line = &pilot.line;
            let mut long = vec![0.0f32];
            line.windows(2).for_each(|w| long.push(long[long.len() - 1] + (w[1] - w[0]).with_y(0.0).length()));
            let at = |s: f32| {
                let i = long.partition_point(|l| *l < s).clamp(1, line.len() - 1);
                line[i - 1].lerp(line[i], ((s - long[i - 1]) / (long[i] - long[i - 1]).max(1e-3)).clamp(0.0, 1.0))
            };
            let (mut off, mut offs) = (0.0f32, vec![]);
            let been: Vec<Vec3> = calm.iter().map(|p| {
                let s = (0..=(long[long.len() - 1] / 0.1) as usize).map(|k| k as f32 * 0.1).min_by(|a, b| (at(*a) - *p).with_y(0.0).length().total_cmp(&(at(*b) - *p).with_y(0.0).length())).unwrap_or(0.0);
                let aside = (at(s) - *p).with_y(0.0).length();
                off = off.max(aside);
                offs.push((aside * 100.0) as i32);
                Vec3::splat(s + f[0])
            }).collect();
            eprintln!("they stay within {off:.2} m of the middle of the trail: {:?} cm", offs.iter().step_by(6).collect::<Vec<_>>());
            let eyes: Vec<Vec3> = even(&been, 0.5).iter().map(|s| {
                let (p, way) = (at(s.x), (at(s.x + 1.0) - at(s.x - 1.0)).with_y(0.0).normalize_or(Vec3::Z));
                let p = p + Vec3::Y.cross(way) * f[1];
                p.with_y(scout.slope.column(p.x, p.z).top() + f[2])
            }).collect();
            let eyes = even(&eyes, 0.35);
            return (MORE..MORE + frames).map(|k| {
                let target = if f[0] > 0.0 { calm[k] } else { calm[k].lerp(eyes[(k + (0.5 / gap) as usize).min(n)] + (calm[k] - eyes[k]) * 2.0, 0.3) };
                Camera { eye: eyes[k], target, fov: f[3].to_radians(), lens: 0.002 }
            }).collect();
        }
        return (MORE..MORE + frames).map(|k| {
            let way = ways[k].normalize();
            let mut eye = calm[k] + way * f[0] + Vec3::Y.cross(way) * f[1] + Vec3::Y * f[2];
            eye.y = eye.y.max(scout.cover.top(&scout.slope, eye.x, eye.z) + 0.35);
            Camera { eye, target: calm[k].lerp(aim[k], 0.5) + Vec3::Y * 0.12, fov: f[3].to_radians(), lens: 0.002 }
        }).collect();
    }
    let eye = best.1;
    run.seen = scout.sunny(shot, eye - middle);
    eprintln!("camera at {eye:.1}, score {:.2}, {:.1} to {:.1} m away", best.0, shot.iter().map(|p| p.distance(eye)).fold(f32::MAX, f32::min), shot.iter().map(|p| p.distance(eye)).fold(0.0, f32::max));
    let fov: Vec<Vec3> = aim.iter().map(|p| Vec3::splat((2.0 * (0.5 * 1.8 / share / p.distance(eye)).atan()).clamp(0.10, 1.05))).collect();
    let fov = even(&fov, 0.35);
    (0..frames).map(|k| Camera { eye, target: aim[MORE + k], fov: fov[MORE + k].x, lens: 0.004 }).collect()
}

/// How far both skis are over what is drawn under them, in metres, from tail to tip; below 0 they are in it.
fn pokes(run: &Run, now: f32) {
    let mut s = Set { scene: Scene::default() };
    snow(&mut s, run, run.rider.skier.at, false, None);
    if let Place::Slope(slope) = &run.slope {
        crag(&mut s, slope);
    }
    s.scene.ready();
    for (side, ski) in ["left", "right"].iter().zip(&run.rider.now.skis) {
        let clear: Vec<f32> = (-4..=4).map(|k| {
            let p = ski.at + ski.turn * Vec3::Z * (k as f32 / 8.0 * run.rider.skier.skis.length);
            3.0 - s.scene.far(p + Vec3::Y * 3.0, Vec3::NEG_Y)
        }).map(|above| -above).collect();
        println!("{now:.2} {side:5} tips {:4.0} degrees down {clear:5.2?}", -(ski.turn * Vec3::Z).y.asin().to_degrees());
    }
}

/// How far granite stands out at a place, in metres: joints cut it into blocks, some of them have come out, and what
/// is left has broken rough.
fn broken(p: Vec3) -> f32 {
    let bent = p + (v(noise(p * 0.9), noise(p * 0.9 + 7.0), noise(p * 0.9 + 13.0)) - 0.5) * 0.55;
    // Three sets of joints, never quite square to each other.
    let q = v(bent.dot(v(0.93, 0.30, 0.21)) / 0.95, bent.dot(v(-0.24, 0.95, 0.20)) / 0.62, bent.dot(v(-0.20, -0.17, 0.96)) / 0.80);
    let stands = |c: Vec3| noise(c * 0.77 + 0.31);
    let (cell, f) = (q.floor(), q - q.floor());
    // Each block has a face of its own, and between two there is a crack.
    let tilt = (f - 0.5).dot(v(noise(cell + 0.5), noise(cell + 3.5), noise(cell + 9.5)) - 0.5) * 0.30;
    let rim = f.min(Vec3::ONE - f);
    let crack = (1.0 - rim.x.min(rim.y) / 0.045).max(0.0);
    0.42 * (stands(cell) - 0.5) + tilt - 0.07 * crack * crack + 0.10 * (noise(p * 3.1) - 0.5) + 0.075 * (noise(p * 9.0) - 0.5) + 0.03 * (noise(p * 27.0) - 0.5)
}

/// Static geometry cached across frames of a shot (`FP_STILL_BVH=1`).
struct StillCache {
    scene: Arc<Scene>,
    has_forest: bool,
}

/// Edge size (in quads) for 2D cached snow BVH tiles (`FP_BVH_CACHE=1`).
const SNOW_TILE: usize = 128;

/// Cross-frame 2D tile BVH cache for the snow sheet (`FP_BVH_CACHE=1`).
/// Only tiles whose vertices or neighbor normals (radius `[-3..+2]`) changed are rebuilt.
#[derive(Default)]
struct SnowBvhCache {
    sig: Option<SnowGridSig>,
    gpu_rt_only: bool,
    tiles_x: usize,
    tiles_z: usize,
    tiles: Vec<Arc<Scene>>,
    last_rebuilt: usize,
    last_total: usize,
    last_bvh_ms: f64,
    last_mesh_ms: f64,
}

/// Reusable backing buffers for [`Haze`] so frames avoid repeated 8 MB allocations.
#[derive(Default)]
struct HazeReuse {
    thick: Vec<f32>,
    blocks: Vec<f32>,
}

/// Bit-exact cross-frame cache for `matsynth::snow::look` and incremental dirty-tile
/// sampling/smoothing inside `snow()` (`FP_SNOW_LOOK_CACHE=1`).
/// Only `Look::height` is consumed by `snow()`.
/// - `FP_SNOW_PAR=0` (and `!dug.is_empty()` fallback) keys each slot by exact `f32::to_bits()` for all 7
///   `matsynth::snow::At` fields that can differ from `At::powder()`.
/// - `FP_SNOW_PAR=1` (`dug.is_empty()`) caches `par_raw`/`par_hx2`/`par_vx1`/`par_all` across frames
///   and incrementally re-samples and box-filters only dirty `Cover::tiles()` + `sluff` regions.
#[derive(Clone, PartialEq, Eq)]
struct SnowGridSig {
    scene: String,
    n: usize,
    near_x: u32,
    near_z: u32,
    groomed: u32,
    cover_cell: u32,
    is_pipe: bool,
    is_cross: bool,
    is_towers: bool,
    cliff: Option<[u32; 2]>,
    track_unsafe: bool,
    across_bits: Vec<[u32; 2]>,
    down_bits: Vec<[u32; 2]>,
}

#[derive(Default)]
struct SnowLookCache {
    keys: Vec<[u32; 7]>,
    heights: Vec<f32>,
    valid: bool,
    par_sig: Option<SnowGridSig>,
    par_raw: Vec<[f32; 4]>,
    par_hx2: Vec<[f32; 4]>,
    par_vx1: Vec<[f32; 4]>,
    par_all: Vec<[f32; 4]>,
    par_prev_all: Vec<[u32; 4]>,
    par_grid: Vec<(Vec3, Vec3)>,
    par_safe: Vec<u8>,
    par_tile_versions: Vec<((i32, i32), u32)>,
    par_sluff_cols: Vec<(usize, usize)>,
    par_valid: bool,
    last_hits: usize,
    last_total: usize,
    last_dirty_rows: usize,
}

#[inline]
fn merge_col_span(slot: &mut (usize, usize), lo: usize, hi: usize) {
    if lo <= hi {
        if slot.0 > slot.1 {
            *slot = (lo, hi);
        } else {
            slot.0 = slot.0.min(lo);
            slot.1 = slot.1.max(hi);
        }
    }
}

#[inline]
fn push_col_run(runs: &mut Vec<(usize, usize)>, lo: usize, hi: usize) {
    if lo <= hi {
        runs.push((lo, hi));
    }
}

/// Sorts and merges overlapping or nearly-touching `[lo, hi]` column intervals (`gap` = max bridge).
fn normalize_runs(runs: &mut Vec<(usize, usize)>, gap: usize) {
    if runs.len() <= 1 {
        return;
    }
    runs.sort_unstable_by_key(|r| r.0);
    let mut w = 0usize;
    for i in 1..runs.len() {
        let (lo, hi) = runs[i];
        if lo <= runs[w].1.saturating_add(1 + gap) {
            runs[w].1 = runs[w].1.max(hi);
        } else {
            w += 1;
            runs[w] = (lo, hi);
        }
    }
    runs.truncate(w + 1);
}

#[inline]
fn smooth_h_range(src: &[[f32; 4]], dst: &mut [[f32; 4]], across_reach: &[usize], n: usize, lo: usize, hi: usize) {
    for c in lo..=hi {
        let reach = across_reach[c];
        if reach > 0 && c >= reach && c + reach < n {
            let denom = (2 * reach + 1) as f32;
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for v in &src[c - reach..=c + reach] {
                s0 += v[0];
                s1 += v[1];
                s2 += v[2];
                s3 += v[3];
            }
            dst[c] = [s0 / denom, s1 / denom, s2 / denom, s3 / denom];
        } else {
            dst[c] = src[c];
        }
    }
}

#[inline]
fn smooth_v_range(src: &[[f32; 4]], dst_row: &mut [[f32; 4]], n: usize, r: usize, reach: usize, c_lo: usize, c_hi: usize) {
    if reach > 0 && r >= reach && r + reach < n {
        let denom = (2 * reach + 1) as f32;
        let start = r - reach;
        let mut c0 = c_lo;
        let c_end = c_hi + 1;
        while c0 < c_end {
            let len = (c_end - c0).min(32);
            let mut sums = [[0.0f32; 4]; 32];
            for d in 0..=2 * reach {
                let s = &src[(start + d) * n + c0..(start + d) * n + c0 + len];
                for (acc, val) in sums[..len].iter_mut().zip(s) {
                    acc[0] += val[0];
                    acc[1] += val[1];
                    acc[2] += val[2];
                    acc[3] += val[3];
                }
            }
            for (out, acc) in dst_row[c0..c0 + len].iter_mut().zip(&sums[..len]) {
                out[0] = acc[0] / denom;
                out[1] = acc[1] / denom;
                out[2] = acc[2] / denom;
                out[3] = acc[3] / denom;
            }
            c0 += len;
        }
    } else {
        dst_row[c_lo..=c_hi].copy_from_slice(&src[r * n + c_lo..=r * n + c_hi]);
    }
}

impl SnowLookCache {
    fn prepare(&mut self, total: usize) {
        if self.keys.len() != total {
            self.keys.clear();
            self.keys.resize(total, [0; 7]);
            self.heights.clear();
            self.heights.resize(total, 0.0);
            self.valid = false;
        }
    }

    fn prepare_par(&mut self, n: usize, total: usize) {
        if self.par_prev_all.len() != total {
            self.par_raw.clear();
            self.par_raw.resize(total, [0.0; 4]);
            self.par_hx2.clear();
            self.par_hx2.resize(total, [0.0; 4]);
            self.par_vx1.clear();
            self.par_vx1.resize(total, [0.0; 4]);
            self.par_all.clear();
            self.par_all.resize(total, [0.0; 4]);
            self.par_prev_all.clear();
            self.par_prev_all.resize(total, [0; 4]);
            self.heights.clear();
            self.heights.resize(total, 0.0);
            self.par_grid.clear();
            self.par_grid.resize(total, (Vec3::ZERO, Vec3::ZERO));
            self.par_safe.clear();
            self.par_safe.resize(total, 0);
            self.par_tile_versions.clear();
            self.par_sluff_cols.clear();
            self.par_sluff_cols.resize(n, (usize::MAX, 0));
            self.par_valid = false;
            self.par_sig = None;
        } else if self.par_sluff_cols.len() != n {
            self.par_sluff_cols.clear();
            self.par_sluff_cols.resize(n, (usize::MAX, 0));
            self.par_valid = false;
            self.par_sig = None;
        }
    }

    #[inline]
    fn get_or_compute(&mut self, i: usize, p: Vec3, px: f32, rho: f32, broken: f32, groomed: f32, hits: &mut usize) -> f32 {
        let key = [
            p.x.to_bits(),
            p.y.to_bits(),
            p.z.to_bits(),
            px.to_bits(),
            rho.to_bits(),
            broken.to_bits(),
            groomed.to_bits(),
        ];
        if self.valid && self.keys[i] == key {
            *hits += 1;
            return self.heights[i];
        }
        let h = matsynth::snow::look(&matsynth::snow::At {
            p: p.into(),
            px,
            rho,
            broken,
            groomed,
            ..matsynth::snow::At::powder()
        })
        .height;
        self.keys[i] = key;
        self.heights[i] = h;
        h
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn snow_vertex_finish(
    run: &Run,
    all: &[[f32; 4]],
    across: &[(f32, f32)],
    down: &[(f32, f32)],
    n: usize,
    i: usize,
    p: Vec3,
    rho: f32,
    loose: f32,
    depth: f32,
    wide: f32,
    long: f32,
    groomed: f32,
    wild: f32,
    look_height: f32,
    is_pipe: bool,
    cliff: Option<[f32; 2]>,
    track_unsafe: bool,
    dug_here: f32,
) -> (Vec3, Vec3, bool) {
    // Rock without snow is broken, not smooth.
    // Packed snow is thin and covers it all the same.
    let bare = ((0.30 - depth * (rho / 200.0).max(1.0)) / 0.22).clamp(0.0, 1.0);
    // A sheet too coarse for that shows it as teeth.
    let bare = if matches!(run.slope, Place::Towers(_)) {
        bare * (1.0 - smooth(0.08, 0.20, wide.max(long)))
    } else {
        bare
    };
    let p = if bare > 0.0 {
        let up = |idx: usize| all[idx][0];
        let (a, b, c, d) = (
            i - usize::from(i % n > 0),
            i + usize::from(i % n < n - 1),
            if i < n { i } else { i - n },
            if i + n < n * n { i + n } else { i },
        );
        let run_len = |i0: usize, j0: usize| {
            ((across[j0 % n].0 - across[i0 % n].0) + (down[j0 / n].0 - down[i0 / n].0)).max(1e-3)
        };
        p + v((up(a) - up(b)) / run_len(a, b), 1.0, (up(c) - up(d)) / run_len(c, d)).normalize()
            * (bare * (broken(p) - 0.32))
    } else {
        p
    };
    let (p, depth) = if let Place::Slope(Slope { pipe: Some(pipe), .. }) = &run.slope {
        cut(pipe, p, depth)
    } else {
        (p, depth)
    };
    let depth = if let Place::Slope(Slope { cross: Some(c), .. }) = &run.slope {
        let dye = marks(c, p) * (1.0 - wild);
        if dye > 0.02 { 50.0 + 950.0 * dye } else { depth.min(50.0) }
    } else {
        depth
    };
    let safe = if track_unsafe {
        let near_cliff = cliff.is_some_and(|[edge, _]| (p.z - Slope::brink(edge, p.x)).abs() < 6.0);
        !is_pipe && !near_cliff && bare == 0.0 && dug_here == 0.0 && depth > 0.10
    } else {
        false
    };
    (
        p + Vec3::Y * (look_height + skis::grain(p) * (1.0 - 0.7 * groomed)),
        v(rho / 1000.0, loose, depth),
        safe,
    )
}

/// Parallel, bit-exact replacement for `Build::painted(n, n, false, grid, stuff)` that avoids
/// allocating a `tris` Vec and skips the discarded `volume` pass over 4.5M triangles.
fn add_snow_sheet(s: &mut Set, n: usize, grid: &[(Vec3, Vec3)], stuff: Stuff) {
    use rayon::prelude::*;
    let total = n * n;
    let mut at = vec![Vec3::ZERO; total];
    let mut colours = vec![Vec3::ZERO; total];
    let mut normals = vec![Vec3::ZERO; total];

    at.par_chunks_mut(n)
        .zip(colours.par_chunks_mut(n))
        .zip(normals.par_chunks_mut(n))
        .enumerate()
        .for_each(|(r, ((at_row, col_row), n_row))| {
            let base = r * n;
            let face = |i0: usize, i1: usize, i2: usize| -> Vec3 {
                (grid[i1].0 - grid[i0].0).cross(grid[i2].0 - grid[i0].0)
            };
            for c in 0..n {
                let i = base + c;
                at_row[c] = grid[i].0;
                col_row[c] = grid[i].1;
                // Accumulate touching triangles in the exact (cell_r, cell_c, tri_idx) order
                // used by `Build::painted` so vertex normals are bit-for-bit identical.
                let mut acc = Vec3::ZERO;
                if r > 0 && c > 0 {
                    let b = (r - 1) * n + c;
                    let cc = r * n + c - 1;
                    acc += face(b, cc, i);
                }
                if r > 0 && c + 1 < n {
                    let a = (r - 1) * n + c;
                    let b = a + 1;
                    let d = i + 1;
                    acc += face(a, i, b);
                    acc += face(b, i, d);
                }
                if r + 1 < n && c > 0 {
                    let a = r * n + c - 1;
                    let cc = (r + 1) * n + c - 1;
                    let d = cc + 1;
                    acc += face(a, cc, i);
                    acc += face(i, cc, d);
                }
                if r + 1 < n && c + 1 < n {
                    let cc = (r + 1) * n + c;
                    let b = i + 1;
                    acc += face(i, cc, b);
                }
                n_row[c] = acc.normalize_or(Vec3::Y);
            }
        });

    let n_u32 = n as u32;
    let tris = (0..n_u32 - 1).flat_map(move |r| {
        (0..n_u32 - 1).flat_map(move |c| {
            let a = r * n_u32 + c;
            let b = a + 1;
            let cc = a + n_u32;
            let d = cc + 1;
            [[a, cc, b], [b, cc, d]]
        })
    });
    s.scene.add(&at, &normals, &colours, tris, |_| stuff);
}

/// Builds one `(r0..r1, c0..c1)` snow quad tile with exact bit-identical vertex normals matching
/// [`add_snow_sheet`], returning `(ready_scene, mesh_ns, bvh_ns)`.
#[allow(clippy::too_many_arguments)]
fn build_snow_tile(
    n: usize,
    grid: &[(Vec3, Vec3)],
    stuff: Stuff,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    gpu_rt_only: bool,
) -> (Arc<Scene>, u64, u64) {
    let t_mesh = std::time::Instant::now();
    let rows_v = r1 - r0 + 1;
    let cols_v = c1 - c0 + 1;
    let v_count = rows_v * cols_v;
    let mut at = Vec::with_capacity(v_count);
    let mut colours = Vec::with_capacity(v_count);
    let mut normals = Vec::with_capacity(v_count);
    let face = |i0: usize, i1: usize, i2: usize| -> Vec3 {
        (grid[i1].0 - grid[i0].0).cross(grid[i2].0 - grid[i0].0)
    };
    for r in r0..=r1 {
        let base = r * n;
        for c in c0..=c1 {
            let i = base + c;
            at.push(grid[i].0);
            colours.push(grid[i].1);
            let mut acc = Vec3::ZERO;
            if r > 0 && c > 0 {
                let b = (r - 1) * n + c;
                let cc = r * n + c - 1;
                acc += face(b, cc, i);
            }
            if r > 0 && c + 1 < n {
                let a = (r - 1) * n + c;
                let b = a + 1;
                let d = i + 1;
                acc += face(a, i, b);
                acc += face(b, i, d);
            }
            if r + 1 < n && c > 0 {
                let a = r * n + c - 1;
                let cc = (r + 1) * n + c - 1;
                let d = cc + 1;
                acc += face(a, cc, i);
                acc += face(i, cc, d);
            }
            if r + 1 < n && c + 1 < n {
                let cc = (r + 1) * n + c;
                let b = i + 1;
                acc += face(i, cc, b);
            }
            normals.push(acc.normalize_or(Vec3::Y));
        }
    }
    let cols_u32 = cols_v as u32;
    let q_rows = (r1 - r0) as u32;
    let q_cols = (c1 - c0) as u32;
    let tris = (0..q_rows).flat_map(move |lr| {
        (0..q_cols).flat_map(move |lc| {
            let a = lr * cols_u32 + lc;
            let b = a + 1;
            let cc = a + cols_u32;
            let d = cc + 1;
            [[a, cc, b], [b, cc, d]]
        })
    });
    let mut tile = Scene::default();
    tile.reserve((q_rows as usize) * (q_cols as usize) * 2);
    tile.add(&at, &normals, &colours, tris, |_| stuff);
    let mesh_ns = t_mesh.elapsed().as_nanos() as u64;
    let t_bvh = std::time::Instant::now();
    if gpu_rt_only {
        tile.ready_gpu_only_no_glass();
    } else {
        tile.ready();
    }
    let bvh_ns = t_bvh.elapsed().as_nanos() as u64;
    (Arc::new(tile), mesh_ns, bvh_ns)
}

/// Conservative per-cell lower bound built from `snow()`'s smoothed, displaced mesh.
/// Returns `None` near bare rock, jumps, halfpipes, cliffs, or actors so BVH handles them.
struct SnowHeight {
    origin_x: f32,
    origin_z: f32,
    across: Vec<f32>,
    down: Vec<f32>,
    min_y: Vec<f32>,
}

impl SnowHeight {
    fn sample(&self, x: f32, z: f32) -> Option<f32> {
        let n_x = self.across.len();
        let n_z = self.down.len();
        if n_x < 2 || n_z < 2 {
            return None;
        }
        let lx = x - self.origin_x;
        let lz = z - self.origin_z;
        if lx < self.across[0] || lx > self.across[n_x - 1] || lz < self.down[0] || lz > self.down[n_z - 1] {
            return None;
        }
        let i = self.across.partition_point(|&v| v <= lx).saturating_sub(1).min(n_x - 2);
        let j = self.down.partition_point(|&v| v <= lz).saturating_sub(1).min(n_z - 2);
        let y = self.min_y[j * (n_x - 1) + i];
        y.is_finite().then_some(y)
    }
}

/// The snow as it lies now, fine where the picture is.
/// Returns an optional conservative lower-bound heightfield (`FP_SNOW_HEIGHT=1`) for skipping
/// deep interior BVH calls during the 90-step snow random walk.
#[allow(dead_code)]
fn snow(s: &mut Set, run: &Run, near: Vec3, want_height: bool, look_cache: Option<&mut SnowLookCache>) -> Option<photo::Height> {
    let use_snow_par = std::env::var("FP_SNOW_PAR").map_or(true, |v| v != "0");
    snow_with_mode(s, run, near, want_height, look_cache, None, use_snow_par, false)
}

#[allow(clippy::too_many_arguments)]
fn snow_with_mode(
    s: &mut Set,
    run: &Run,
    near: Vec3,
    want_height: bool,
    mut look_cache: Option<&mut SnowLookCache>,
    mut bvh_cache: Option<&mut SnowBvhCache>,
    use_snow_par: bool,
    gpu_rt_only: bool,
) -> Option<photo::Height> {
    use rayon::prelude::*;
    let t_snow = std::time::Instant::now();
    // On a big face all of it is in the picture.
    let face = run.scene == "steep";
    let n = if face { 2300usize } else if run.scene == "chasm" { 1100 } else if run.stage.is_some() { 1500 } else { num("GRID", 1300.0) as usize };
    let total_verts = n * n;
    let far = if run.scene == "chasm" { 150.0 } else if face { 190.0 } else if run.pilot.is_some() { 420.0 } else { 70.0 };
    // Where a point of a row lies from the middle, and how far it is to the next one.
    let along = |k: usize, half: Option<f32>| {
        let u = k as f32 / (n - 1) as f32 * 2.0 - 1.0;
        let each = 2.0 / (n - 1) as f32;
        let Some(half) = half else { return (u * 9.0 + u.powi(7) * far, (9.0 + 7.0 * u.powi(6) * far) * each) };
        // Even over the whole stage, then wider and wider.
        let (even, wider) = if run.scene == "chasm" { (0.35, 2.5f32) } else if face { (0.55, 2.5) } else { (0.82, 4.0) };
        let out = ((u.abs() - even) / (1.0 - even)).max(0.0);
        (u * half / even + u.signum() * out.powf(wider) * far, (half / even + wider * out.powf(wider - 1.0) / (1.0 - even) * far) * each)
    };
    let near = run.stage.map_or(near, |[mid, _]| v(mid[0], near.y, mid[1]));
    let (across, down): (Vec<_>, Vec<_>) = (0..n).map(|k| (along(k, run.stage.map(|s| s[1][0])), along(k, run.stage.map(|s| s[1][1])))).unzip();
    let sheet = run.sluff.sheet();
    let dug = jumps(run);
    let groomed = f32::from(u8::from(run.scene == "groomed" || run.scene == "friends" || run.scene == "carve" || run.scene == "cross"));
    let is_pipe = matches!(&run.slope, Place::Slope(Slope { pipe: Some(_), .. }));
    let is_cross = matches!(&run.slope, Place::Slope(Slope { cross: Some(_), .. }));
    let is_towers = matches!(&run.slope, Place::Towers(_));
    let cliff = match &run.slope { Place::Slope(Slope { cliff, .. }) => *cliff, _ => None };
    let track_unsafe = want_height && !is_towers;

    let mut look_hits = 0usize;
    let mut dirty_rows = n;
    let mut local_grid: Vec<(Vec3, Vec3)> = Vec::new();
    let mut local_safe: Vec<u8> = Vec::new();
    let mut use_par_cached_grid = false;
    let mut current_sig: Option<SnowGridSig> = None;
    let tiles_x = if n >= 2 { (n - 1).div_ceil(SNOW_TILE) } else { 0 };
    let tiles_z = tiles_x;
    let tile_dirty_flags: Vec<std::sync::atomic::AtomicBool> = (0..tiles_x * tiles_z)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let mut tile_dirty_valid = false;

    let sample_ms: f64;
    let smooth_ms: f64;
    let look_ms: f64;

    if use_snow_par && dug.is_empty() && !is_towers && look_cache.is_some() {
        let cache = look_cache.as_deref_mut().unwrap();
        // Cross-invalidate non-incremental `keys`/`valid` cache since `heights` is shared.
        cache.valid = false;
        cache.prepare_par(n, total_verts);
        let sig = SnowGridSig {
            scene: run.scene.clone(),
            n,
            near_x: near.x.to_bits(),
            near_z: near.z.to_bits(),
            groomed: groomed.to_bits(),
            cover_cell: run.cover.cell().to_bits(),
            is_pipe,
            is_cross,
            is_towers,
            cliff: cliff.map(|[a, b]| [a.to_bits(), b.to_bits()]),
            track_unsafe,
            across_bits: across.iter().map(|&(a, b)| [a.to_bits(), b.to_bits()]).collect(),
            down_bits: down.iter().map(|&(a, b)| [a.to_bits(), b.to_bits()]).collect(),
        };
        let grid_dirty = !cache.par_valid || cache.par_sig.as_ref() != Some(&sig);
        if bvh_cache.is_some() {
            current_sig = Some(sig.clone());
        }
        let across_reach: Vec<usize> = (0..n).map(|k| (0.040 / across[k].1).min(4.0) as usize).collect();
        let down_reach: Vec<usize> = (0..n).map(|k| (0.040 / down[k].1).min(4.0) as usize).collect();
        let cur_tile_versions: Vec<((i32, i32), u32)> = run.cover.tiles().map(|(&k, t)| (k, t.version)).collect();
        // Conservative sluff parcel support radius: `1.0 m >= 2.0 * foreplay_powder::sluff::WIDE (0.45 m) = 0.90 m`.
        const SLUFF_SUPPORT_M: f32 = 1.0;
        let mut cur_sluff_cols: Vec<(usize, usize)> = vec![(usize::MAX, 0); n];
        for p in run.sluff.parcels.iter().filter(|p| !p.falls) {
            let z_lo = p.at.z - SLUFF_SUPPORT_M - near.z;
            let z_hi = p.at.z + SLUFF_SUPPORT_M - near.z;
            let r_lo = down.partition_point(|d| d.0 < z_lo);
            let r_hi = down.partition_point(|d| d.0 <= z_hi);
            if r_lo < r_hi {
                let x_lo = p.at.x - SLUFF_SUPPORT_M - near.x;
                let x_hi = p.at.x + SLUFF_SUPPORT_M - near.x;
                let c_lo = across.partition_point(|a| a.0 < x_lo);
                let c_hi = across.partition_point(|a| a.0 <= x_hi);
                if c_lo < c_hi {
                    for slot in &mut cur_sluff_cols[r_lo..r_hi] {
                        merge_col_span(slot, c_lo, c_hi - 1);
                    }
                }
            }
        }

        let mut look_dirty_runs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];

        if grid_dirty {
            cache.par_sig = Some(sig);
            cache.par_valid = false;
            // Cold frame: full parallel sample directly into cached `par_raw`.
            cache.par_raw.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                let z = near.z + down[r].0;
                for (c, slot) in row.iter_mut().enumerate() {
                    let x = near.x + across[c].0;
                    let col = run.cover.column(&run.slope, x, z);
                    let slides = sheet.thick(x, z);
                    *slot = [col.top() + slides, col.rho, col.loose.max(smooth(0.0, 0.05, slides)), col.depth + slides];
                }
            });
            sample_ms = t_snow.elapsed().as_secs_f64() * 1e3;
            let t_smooth = std::time::Instant::now();
            // H1 (thread-reused scratch) + H2 -> `par_hx2`.
            let par_raw = &cache.par_raw;
            cache
                .par_hx2
                .par_chunks_mut(n)
                .enumerate()
                .for_each_init(|| vec![[0.0f32; 4]; n], |hx1, (r, hx2_row)| {
                    let raw_row = &par_raw[r * n..(r + 1) * n];
                    smooth_h_range(raw_row, hx1, &across_reach, n, 0, n - 1);
                    smooth_h_range(hx1, hx2_row, &across_reach, n, 0, n - 1);
                });
            // V1: `par_hx2` -> `par_vx1`.
            let par_hx2 = &cache.par_hx2;
            cache.par_vx1.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                smooth_v_range(par_hx2, row, n, r, down_reach[r], 0, n - 1);
            });
            // V2: `par_vx1` -> `par_all`.
            let par_vx1 = &cache.par_vx1;
            cache.par_all.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                smooth_v_range(par_vx1, row, n, r, down_reach[r], 0, n - 1);
            });
            smooth_ms = t_smooth.elapsed().as_secs_f64() * 1e3;
            for runs in &mut look_dirty_runs {
                runs.push((0, n - 1));
            }
        } else {
            // Warm frame: diff sorted Cover tile versions + prev/cur sluff bounds into disjoint column runs.
            let mut sample_runs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
            let cell = run.cover.cell();
            let span = run.cover.span();
            let pad = 2.0 * cell;
            let mut mark_tile = |(tx, tz): (i32, i32)| {
                let z_lo = tz as f32 * span - pad - near.z;
                let z_hi = (tz + 1) as f32 * span + pad - near.z;
                let r_lo = down.partition_point(|d| d.0 < z_lo);
                let r_hi = down.partition_point(|d| d.0 <= z_hi);
                if r_lo < r_hi {
                    let x_lo = tx as f32 * span - pad - near.x;
                    let x_hi = (tx + 1) as f32 * span + pad - near.x;
                    let c_lo = across.partition_point(|a| a.0 < x_lo);
                    let c_hi = across.partition_point(|a| a.0 <= x_hi);
                    if c_lo < c_hi {
                        for runs in &mut sample_runs[r_lo..r_hi] {
                            push_col_run(runs, c_lo, c_hi - 1);
                        }
                    }
                }
            };
            let prev_tv = &cache.par_tile_versions;
            let (mut i_p, mut i_c) = (0usize, 0usize);
            while i_p < prev_tv.len() && i_c < cur_tile_versions.len() {
                let (kp, vp) = prev_tv[i_p];
                let (kc, vc) = cur_tile_versions[i_c];
                match kp.cmp(&kc) {
                    std::cmp::Ordering::Equal => {
                        if vp != vc {
                            mark_tile(kc);
                        }
                        i_p += 1;
                        i_c += 1;
                    }
                    std::cmp::Ordering::Less => {
                        mark_tile(kp);
                        i_p += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        mark_tile(kc);
                        i_c += 1;
                    }
                }
            }
            while i_p < prev_tv.len() {
                mark_tile(prev_tv[i_p].0);
                i_p += 1;
            }
            while i_c < cur_tile_versions.len() {
                mark_tile(cur_tile_versions[i_c].0);
                i_c += 1;
            }
            for r in 0..n {
                let (pl, ph) = cache.par_sluff_cols[r];
                push_col_run(&mut sample_runs[r], pl, ph);
                let (cl, ch) = cur_sluff_cols[r];
                push_col_run(&mut sample_runs[r], cl, ch);
                normalize_runs(&mut sample_runs[r], 0);
            }

            // 1+2. Fused L1-hot pass: sample ONLY dirty tile/sluff column runs into `par_raw`,
            // detect exact changed runs, and immediately apply H1 + H2 into `par_hx2`.
            let raw_changed_runs: Vec<Vec<(usize, usize)>> = cache
                .par_raw
                .par_chunks_mut(n)
                .zip(cache.par_hx2.par_chunks_mut(n))
                .enumerate()
                .map_init(|| vec![[0.0f32; 4]; n], |hx1, (r, (raw_row, hx2_row))| {
                    let runs = &sample_runs[r];
                    if runs.is_empty() {
                        return Vec::new();
                    }
                    let z = near.z + down[r].0;
                    let mut changed: Vec<(usize, usize)> = Vec::new();
                    for &(c_lo, c_hi) in runs {
                        let mut run_lo = usize::MAX;
                        let mut run_hi = 0usize;
                        for c in c_lo..=c_hi {
                            let x = near.x + across[c].0;
                            let col = run.cover.column(&run.slope, x, z);
                            let slides = sheet.thick(x, z);
                            let nv = [col.top() + slides, col.rho, col.loose.max(smooth(0.0, 0.05, slides)), col.depth + slides];
                            let ov = raw_row[c];
                            if nv[0].to_bits() != ov[0].to_bits()
                                || nv[1].to_bits() != ov[1].to_bits()
                                || nv[2].to_bits() != ov[2].to_bits()
                                || nv[3].to_bits() != ov[3].to_bits()
                            {
                                raw_row[c] = nv;
                                if run_lo == usize::MAX {
                                    run_lo = c;
                                    run_hi = c;
                                } else if c <= run_hi + 16 {
                                    run_hi = c;
                                } else {
                                    changed.push((run_lo, run_hi));
                                    run_lo = c;
                                    run_hi = c;
                                }
                            }
                        }
                        if run_lo != usize::MAX {
                            changed.push((run_lo, run_hi));
                        }
                    }
                    if !changed.is_empty() {
                        let mut h1_runs: Vec<(usize, usize)> = changed
                            .iter()
                            .map(|&(lo, hi)| (lo.saturating_sub(12), (hi + 12).min(n - 1)))
                            .collect();
                        normalize_runs(&mut h1_runs, 0);
                        for (lo, hi) in h1_runs {
                            smooth_h_range(raw_row, hx1, &across_reach, n, lo, hi);
                        }
                        let mut h2_runs: Vec<(usize, usize)> = changed
                            .iter()
                            .map(|&(lo, hi)| (lo.saturating_sub(8), (hi + 8).min(n - 1)))
                            .collect();
                        normalize_runs(&mut h2_runs, 0);
                        for (lo, hi) in h2_runs {
                            smooth_h_range(hx1, hx2_row, &across_reach, n, lo, hi);
                        }
                    }
                    changed
                })
                .collect();
            sample_ms = t_snow.elapsed().as_secs_f64() * 1e3;
            let t_smooth = std::time::Instant::now();

            // 3. Propagate true changed runs by ±4 rows and ±8 cols for V1.
            let mut v1_runs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
            for r in 0..n {
                if raw_changed_runs[r].is_empty() {
                    continue;
                }
                let rr_lo = r.saturating_sub(4);
                let rr_hi = (r + 4).min(n - 1);
                for &(c_lo, c_hi) in &raw_changed_runs[r] {
                    let hc_lo = c_lo.saturating_sub(8);
                    let hc_hi = (c_hi + 8).min(n - 1);
                    for slot in &mut v1_runs[rr_lo..=rr_hi] {
                        push_col_run(slot, hc_lo, hc_hi);
                    }
                }
            }
            for runs in &mut v1_runs {
                normalize_runs(runs, 8);
            }
            let par_hx2 = &cache.par_hx2;
            cache.par_vx1.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                let runs = &v1_runs[r];
                if runs.is_empty() {
                    return;
                }
                let reach = down_reach[r];
                for &(c_lo, c_hi) in runs {
                    smooth_v_range(par_hx2, row, n, r, reach, c_lo, c_hi);
                }
            });

            // 4. Propagate V1 runs by ±4 rows for V2.
            let mut v2_runs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
            for r in 0..n {
                if v1_runs[r].is_empty() {
                    continue;
                }
                let rr_lo = r.saturating_sub(4);
                let rr_hi = (r + 4).min(n - 1);
                for &(c_lo, c_hi) in &v1_runs[r] {
                    for slot in &mut v2_runs[rr_lo..=rr_hi] {
                        push_col_run(slot, c_lo, c_hi);
                    }
                }
            }
            for runs in &mut v2_runs {
                normalize_runs(runs, 8);
            }
            let par_vx1 = &cache.par_vx1;
            cache.par_all.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                let runs = &v2_runs[r];
                if runs.is_empty() {
                    return;
                }
                let reach = down_reach[r];
                for &(c_lo, c_hi) in runs {
                    smooth_v_range(par_vx1, row, n, r, reach, c_lo, c_hi);
                }
            });
            smooth_ms = t_smooth.elapsed().as_secs_f64() * 1e3;

            // Expand V2 runs by ±1 row/col for `bare > 0.0` normal gradient neighbors.
            for r in 0..n {
                if v2_runs[r].is_empty() {
                    continue;
                }
                let rr_lo = r.saturating_sub(1);
                let rr_hi = (r + 1).min(n - 1);
                for &(c_lo, c_hi) in &v2_runs[r] {
                    let ec_lo = c_lo.saturating_sub(1);
                    let ec_hi = (c_hi + 1).min(n - 1);
                    for slot in &mut look_dirty_runs[rr_lo..=rr_hi] {
                        push_col_run(slot, ec_lo, ec_hi);
                    }
                }
            }
            for runs in &mut look_dirty_runs {
                normalize_runs(runs, 0);
            }
            tile_dirty_valid = tiles_x > 0;
        }

        let t_look = std::time::Instant::now();
        let all = &cache.par_all;
        let track_tiles = tile_dirty_valid && bvh_cache.is_some();
        let (hits_sum, dirty_sum): (usize, usize) = cache
            .par_grid
            .par_chunks_mut(n)
            .zip(cache.par_safe.par_chunks_mut(n))
            .zip(cache.heights.par_chunks_mut(n))
            .zip(cache.par_prev_all.par_chunks_mut(n))
            .enumerate()
            .map(|(r, (((grid_row, safe_row), h_row), prev_row))| {
                let runs = &look_dirty_runs[r];
                if runs.is_empty() {
                    return (n, 0);
                }
                let (z, long) = down[r];
                let base = r * n;
                let visited: usize = runs.iter().map(|&(lo, hi)| hi - lo + 1).sum();
                let mut hits = n - visited;
                let qr_lo = r.saturating_sub(2);
                let qr_hi = (r + 1).min(n.saturating_sub(2));
                let ty_lo = qr_lo / SNOW_TILE;
                let ty_hi = qr_hi / SNOW_TILE;
                for &(c_lo, c_hi) in runs {
                    for c in c_lo..=c_hi {
                        let i = base + c;
                        let [top, rho, loose, depth] = all[i];
                        let in_bits = [top.to_bits(), rho.to_bits(), loose.to_bits(), depth.to_bits()];
                        // Fast-skip unchanged snow vertices that have no bare-rock neighbor dependence,
                        // using conservative `rho_min` so groomed wild-edge lowering (`rho_eff <= 120`) never false-skips.
                        let rho_min = if groomed > 0.0 { rho.min(120.0) } else { rho };
                        if !grid_dirty && prev_row[c] == in_bits && depth * (rho_min / 200.0).max(1.0) >= 0.30 {
                            hits += 1;
                            continue;
                        }
                        let (x, wide) = across[c];
                        let p = v(near.x + x, top, near.z + z);
                        // Beside the run no machine has been.
                        let wild = if groomed > 0.0 { smooth(-1.6, 0.0, beyond(&run.slope, p.x, p.z)) } else { 0.0 };
                        let p = p + Vec3::Y * (wild * (0.22 + 0.5 * (noise(p * 0.33) - 0.5) + 0.12 * (noise(p * 1.3) - 0.5)));
                        let (rho_eff, groomed_eff) = (rho + (120.0 - rho).min(0.0) * wild, groomed * (1.0 - wild));
                        let loose_eff = loose.max(0.999 * wild * f32::from(u8::from(wild > 0.0)));
                        let px = wide.max(long);
                        let broken_at = loose_eff.clamp(0.0, 1.0);
                        let groomed_at = groomed_eff * (1.0 - loose_eff).clamp(0.0, 1.0);
                        let look_height = if !grid_dirty && prev_row[c][0..3] == in_bits[0..3] {
                            hits += 1;
                            h_row[c]
                        } else {
                            let h = matsynth::snow::look(&matsynth::snow::At {
                                p: p.into(),
                                px,
                                rho: rho_eff,
                                broken: broken_at,
                                groomed: groomed_at,
                                ..matsynth::snow::At::powder()
                            })
                            .height;
                            h_row[c] = h;
                            h
                        };
                        let changed = grid_dirty || prev_row[c] != in_bits;
                        prev_row[c] = in_bits;
                        let (pos, col, safe) = snow_vertex_finish(
                            run, all, &across, &down, n, i, p, rho_eff, loose_eff, depth, wide, long, groomed_eff, wild, look_height, is_pipe, cliff, track_unsafe, 0.0,
                        );
                        if track_tiles && (changed || grid_row[c] != (pos, col)) {
                            let qc_lo = c.saturating_sub(2);
                            let qc_hi = (c + 1).min(n.saturating_sub(2));
                            let tx_lo = qc_lo / SNOW_TILE;
                            let tx_hi = qc_hi / SNOW_TILE;
                            for ty in ty_lo..=ty_hi {
                                for tx in tx_lo..=tx_hi {
                                    tile_dirty_flags[ty * tiles_x + tx].store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        grid_row[c] = (pos, col);
                        if track_unsafe {
                            safe_row[c] = u8::from(safe);
                        }
                    }
                }
                (hits, 1)
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        look_hits = hits_sum;
        dirty_rows = dirty_sum;
        cache.par_tile_versions = cur_tile_versions;
        cache.par_sluff_cols = cur_sluff_cols;
        cache.par_valid = true;
        cache.last_hits = look_hits;
        cache.last_total = total_verts;
        cache.last_dirty_rows = dirty_rows;
        use_par_cached_grid = true;
        look_ms = t_look.elapsed().as_secs_f64() * 1e3;
    } else {
        if let Some(cache) = look_cache.as_deref_mut() {
            // Cross-invalidate incremental `par` state because this path mutates shared `heights`.
            cache.par_valid = false;
        }
        // Height, density, lumps, depth.
        let mut all: Vec<[f32; 4]> = if use_snow_par {
            let mut buf = vec![[0.0f32; 4]; total_verts];
            buf.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                let z = near.z + down[r].0;
                for (c, slot) in row.iter_mut().enumerate() {
                    let x = near.x + across[c].0;
                    let col = run.cover.column(&run.slope, x, z);
                    let slides = sheet.thick(x, z);
                    *slot = [col.top() + slides, col.rho, col.loose.max(smooth(0.0, 0.05, slides)), col.depth + slides];
                }
            });
            buf
        } else {
            (0..total_verts)
                .map(|i| {
                    let (x, z) = (near.x + across[i % n].0, near.z + down[i / n].0);
                    let c = run.cover.column(&run.slope, x, z);
                    let slides = sheet.thick(x, z);
                    [c.top() + slides, c.rho, c.loose.max(smooth(0.0, 0.05, slides)), c.depth + slides]
                })
                .collect()
        };
        sample_ms = t_snow.elapsed().as_secs_f64() * 1e3;
        let t_smooth = std::time::Instant::now();
        // A track is kept in cells of five centimetres, and its wall would show them as teeth.
        if use_snow_par {
            let across_reach: Vec<usize> = (0..n).map(|k| (0.040 / across[k].1).min(4.0) as usize).collect();
            let down_reach: Vec<usize> = (0..n).map(|k| (0.040 / down[k].1).min(4.0) as usize).collect();
            let mut was = vec![[0.0f32; 4]; total_verts];
            for _ in 0..2 {
                std::mem::swap(&mut all, &mut was);
                all.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                    let src = &was[r * n..(r + 1) * n];
                    for (c, a) in row.iter_mut().enumerate() {
                        let reach = across_reach[c];
                        if reach > 0 && c >= reach && c + reach < n {
                            let denom = (2 * reach + 1) as f32;
                            for (ch, out) in a.iter_mut().enumerate() {
                                *out = (0..=2 * reach).map(|d| src[c + d - reach][ch]).sum::<f32>() / denom;
                            }
                        } else {
                            *a = src[c];
                        }
                    }
                });
            }
            for _ in 0..2 {
                std::mem::swap(&mut all, &mut was);
                all.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                    let reach = down_reach[r];
                    if reach > 0 && r >= reach && r + reach < n {
                        let denom = (2 * reach + 1) as f32;
                        let start = r - reach;
                        let mut c0 = 0;
                        while c0 < n {
                            let len = (n - c0).min(32);
                            let mut sums = [[0.0f32; 4]; 32];
                            for d in 0..=2 * reach {
                                let src = &was[(start + d) * n + c0..(start + d) * n + c0 + len];
                                for (acc, val) in sums[..len].iter_mut().zip(src) {
                                    for ch in 0..4 {
                                        acc[ch] += val[ch];
                                    }
                                }
                            }
                            for (out, acc) in row[c0..c0 + len].iter_mut().zip(&sums[..len]) {
                                for ch in 0..4 {
                                    out[ch] = acc[ch] / denom;
                                }
                            }
                            c0 += len;
                        }
                    } else {
                        row.copy_from_slice(&was[r * n..(r + 1) * n]);
                    }
                });
            }
            // Round the towers a drop follows the cells of the ground, or is narrower than one of the sheet, and would run in teeth
            // across it. Snow is round there over a hand's length or two.
            if matches!(run.slope, Place::Towers(_)) {
                const TIMES: usize = 22;
                let part = |cell: f32| ((0.04 / (cell * cell)).max(1.5) / (2 * TIMES) as f32).min(0.25);
                let across_part: Vec<f32> = (0..n).map(|k| part(across[k].1)).collect();
                let down_part: Vec<f32> = (0..n).map(|k| part(down[k].1)).collect();
                for _ in 0..TIMES {
                    std::mem::swap(&mut all, &mut was);
                    all.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                        let src = &was[r * n..(r + 1) * n];
                        for (c, a) in row.iter_mut().enumerate() {
                            if c > 0 && c + 1 < n {
                                let p = across_part[c];
                                for ch in 0..4 {
                                    a[ch] = src[c][ch] + p * (src[c - 1][ch] + src[c + 1][ch] - 2.0 * src[c][ch]);
                                }
                            } else {
                                *a = src[c];
                            }
                        }
                    });
                    std::mem::swap(&mut all, &mut was);
                    all.par_chunks_mut(n).enumerate().for_each(|(r, row)| {
                        let src = &was[r * n..(r + 1) * n];
                        if r > 0 && r + 1 < n {
                            let p = down_part[r];
                            let prev = &was[(r - 1) * n..r * n];
                            let next = &was[(r + 1) * n..(r + 2) * n];
                            for c in 0..n {
                                for ch in 0..4 {
                                    row[c][ch] = src[c][ch] + p * (prev[c][ch] + next[c][ch] - 2.0 * src[c][ch]);
                                }
                            }
                        } else {
                            row.copy_from_slice(src);
                        }
                    });
                }
            }
        } else {
            for stride in [1, n] {
                for _ in 0..2 {
                    let was = all.clone();
                    for (i, a) in all.iter_mut().enumerate() {
                        let k = i / stride % n;
                        let reach = (0.040 / if stride == 1 { across[k].1 } else { down[k].1 }).min(4.0) as usize;
                        if reach > 0 && k >= reach && k + reach < n {
                            for (c, a) in a.iter_mut().enumerate() {
                                *a = (0..=2 * reach).map(|d| was[i + d * stride - reach * stride][c]).sum::<f32>() / (2 * reach + 1) as f32;
                            }
                        }
                    }
                }
            }
            // Round the towers a drop follows the cells of the ground, or is narrower than one of the sheet, and would run in teeth
            // across it. Snow is round there over a hand's length or two.
            if matches!(run.slope, Place::Towers(_)) {
                const TIMES: usize = 22;
                let part = |cell: f32| ((0.04 / (cell * cell)).max(1.5) / (2 * TIMES) as f32).min(0.25);
                for _ in 0..TIMES {
                    for (stride, cells) in [(1, &across), (n, &down)] {
                        let was = all.clone();
                        for (i, a) in all.iter_mut().enumerate() {
                            let k = i / stride % n;
                            if k > 0 && k + 1 < n {
                                let part = part(cells[k].1);
                                for (c, a) in a.iter_mut().enumerate() {
                                    *a += part * (was[i - stride][c] + was[i + stride][c] - 2.0 * was[i][c]);
                                }
                            }
                        }
                    }
                }
            }
        }
        smooth_ms = t_smooth.elapsed().as_secs_f64() * 1e3;
        let t_look = std::time::Instant::now();
        if use_snow_par {
            local_grid.resize(total_verts, (Vec3::ZERO, Vec3::ZERO));
            if track_unsafe {
                local_safe.resize(total_verts, 0);
            }
            if let Some(cache) = look_cache.as_deref_mut() {
                cache.prepare(total_verts);
                let cache_valid = cache.valid;
                let mut safe_opt = track_unsafe.then_some(local_safe.as_mut_slice());
                if let Some(safe_slice) = safe_opt.as_deref_mut() {
                    look_hits = local_grid
                        .par_chunks_mut(n)
                        .zip(safe_slice.par_chunks_mut(n))
                        .zip(cache.keys.par_chunks_mut(n))
                        .zip(cache.heights.par_chunks_mut(n))
                        .enumerate()
                        .map(|(r, (((grid_row, safe_row), key_row), h_row))| {
                            let (z, long) = down[r];
                            let base = r * n;
                            let mut hits = 0usize;
                            for c in 0..n {
                                let i = base + c;
                                let [top, rho, loose, depth] = all[i];
                                let (x, wide) = across[c];
                                let dug_here = dug.iter().map(|j| room(run, j, near.x + x, near.z + z)).fold(0.0, f32::max);
                                let top = top - dug_here;
                                let p = v(near.x + x, top, near.z + z);
                                let wild = if groomed > 0.0 { smooth(-1.6, 0.0, beyond(&run.slope, p.x, p.z)) } else { 0.0 };
                                let p = p + Vec3::Y * (wild * (0.22 + 0.5 * (noise(p * 0.33) - 0.5) + 0.12 * (noise(p * 1.3) - 0.5)));
                                let (rho_eff, groomed_eff) = (rho + (120.0 - rho).min(0.0) * wild, groomed * (1.0 - wild));
                                let loose_eff = loose.max(0.999 * wild * f32::from(u8::from(wild > 0.0)));
                                let px = wide.max(long);
                                let broken_at = loose_eff.clamp(0.0, 1.0);
                                let groomed_at = groomed_eff * (1.0 - loose_eff).clamp(0.0, 1.0);
                                let key = [
                                    p.x.to_bits(),
                                    p.y.to_bits(),
                                    p.z.to_bits(),
                                    px.to_bits(),
                                    rho_eff.to_bits(),
                                    broken_at.to_bits(),
                                    groomed_at.to_bits(),
                                ];
                                let look_height = if cache_valid && key_row[c] == key {
                                    hits += 1;
                                    h_row[c]
                                } else {
                                    let h = matsynth::snow::look(&matsynth::snow::At {
                                        p: p.into(),
                                        px,
                                        rho: rho_eff,
                                        broken: broken_at,
                                        groomed: groomed_at,
                                        ..matsynth::snow::At::powder()
                                    })
                                    .height;
                                    key_row[c] = key;
                                    h_row[c] = h;
                                    h
                                };
                                let (pos, col, safe) = snow_vertex_finish(
                                    run, &all, &across, &down, n, i, p, rho_eff, loose_eff, depth, wide, long, groomed_eff, wild, look_height, is_pipe, cliff, true, dug_here,
                                );
                                grid_row[c] = (pos, col);
                                safe_row[c] = u8::from(safe);
                            }
                            hits
                        })
                        .sum();
                } else {
                    look_hits = local_grid
                        .par_chunks_mut(n)
                        .zip(cache.keys.par_chunks_mut(n))
                        .zip(cache.heights.par_chunks_mut(n))
                        .enumerate()
                        .map(|(r, ((grid_row, key_row), h_row))| {
                            let (z, long) = down[r];
                            let base = r * n;
                            let mut hits = 0usize;
                            for c in 0..n {
                                let i = base + c;
                                let [top, rho, loose, depth] = all[i];
                                let (x, wide) = across[c];
                                let dug_here = dug.iter().map(|j| room(run, j, near.x + x, near.z + z)).fold(0.0, f32::max);
                                let top = top - dug_here;
                                let p = v(near.x + x, top, near.z + z);
                                let wild = if groomed > 0.0 { smooth(-1.6, 0.0, beyond(&run.slope, p.x, p.z)) } else { 0.0 };
                                let p = p + Vec3::Y * (wild * (0.22 + 0.5 * (noise(p * 0.33) - 0.5) + 0.12 * (noise(p * 1.3) - 0.5)));
                                let (rho_eff, groomed_eff) = (rho + (120.0 - rho).min(0.0) * wild, groomed * (1.0 - wild));
                                let loose_eff = loose.max(0.999 * wild * f32::from(u8::from(wild > 0.0)));
                                let px = wide.max(long);
                                let broken_at = loose_eff.clamp(0.0, 1.0);
                                let groomed_at = groomed_eff * (1.0 - loose_eff).clamp(0.0, 1.0);
                                let key = [
                                    p.x.to_bits(),
                                    p.y.to_bits(),
                                    p.z.to_bits(),
                                    px.to_bits(),
                                    rho_eff.to_bits(),
                                    broken_at.to_bits(),
                                    groomed_at.to_bits(),
                                ];
                                let look_height = if cache_valid && key_row[c] == key {
                                    hits += 1;
                                    h_row[c]
                                } else {
                                    let h = matsynth::snow::look(&matsynth::snow::At {
                                        p: p.into(),
                                        px,
                                        rho: rho_eff,
                                        broken: broken_at,
                                        groomed: groomed_at,
                                        ..matsynth::snow::At::powder()
                                    })
                                    .height;
                                    key_row[c] = key;
                                    h_row[c] = h;
                                    h
                                };
                                let (pos, col, _) = snow_vertex_finish(
                                    run, &all, &across, &down, n, i, p, rho_eff, loose_eff, depth, wide, long, groomed_eff, wild, look_height, is_pipe, cliff, false, dug_here,
                                );
                                grid_row[c] = (pos, col);
                            }
                            hits
                        })
                        .sum();
                }
                cache.valid = true;
                cache.last_hits = look_hits;
                cache.last_total = total_verts;
                cache.last_dirty_rows = n;
            } else if track_unsafe {
                local_grid
                    .par_chunks_mut(n)
                    .zip(local_safe.par_chunks_mut(n))
                    .enumerate()
                    .for_each(|(r, (grid_row, safe_row))| {
                        let (z, long) = down[r];
                        let base = r * n;
                        for c in 0..n {
                            let i = base + c;
                            let [top, rho, loose, depth] = all[i];
                            let (x, wide) = across[c];
                            let dug_here = dug.iter().map(|j| room(run, j, near.x + x, near.z + z)).fold(0.0, f32::max);
                            let top = top - dug_here;
                            let p = v(near.x + x, top, near.z + z);
                            let wild = if groomed > 0.0 { smooth(-1.6, 0.0, beyond(&run.slope, p.x, p.z)) } else { 0.0 };
                            let p = p + Vec3::Y * (wild * (0.22 + 0.5 * (noise(p * 0.33) - 0.5) + 0.12 * (noise(p * 1.3) - 0.5)));
                            let (rho_eff, groomed_eff) = (rho + (120.0 - rho).min(0.0) * wild, groomed * (1.0 - wild));
                            let loose_eff = loose.max(0.999 * wild * f32::from(u8::from(wild > 0.0)));
                            let px = wide.max(long);
                            let broken_at = loose_eff.clamp(0.0, 1.0);
                            let groomed_at = groomed_eff * (1.0 - loose_eff).clamp(0.0, 1.0);
                            let look_height = matsynth::snow::look(&matsynth::snow::At {
                                p: p.into(),
                                px,
                                rho: rho_eff,
                                broken: broken_at,
                                groomed: groomed_at,
                                ..matsynth::snow::At::powder()
                            })
                            .height;
                            let (pos, col, safe) = snow_vertex_finish(
                                run, &all, &across, &down, n, i, p, rho_eff, loose_eff, depth, wide, long, groomed_eff, wild, look_height, is_pipe, cliff, true, dug_here,
                            );
                            grid_row[c] = (pos, col);
                            safe_row[c] = u8::from(safe);
                        }
                    });
            } else {
                local_grid
                    .par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(r, grid_row)| {
                        let (z, long) = down[r];
                        let base = r * n;
                        for c in 0..n {
                            let i = base + c;
                            let [top, rho, loose, depth] = all[i];
                            let (x, wide) = across[c];
                            let dug_here = dug.iter().map(|j| room(run, j, near.x + x, near.z + z)).fold(0.0, f32::max);
                            let top = top - dug_here;
                            let p = v(near.x + x, top, near.z + z);
                            let wild = if groomed > 0.0 { smooth(-1.6, 0.0, beyond(&run.slope, p.x, p.z)) } else { 0.0 };
                            let p = p + Vec3::Y * (wild * (0.22 + 0.5 * (noise(p * 0.33) - 0.5) + 0.12 * (noise(p * 1.3) - 0.5)));
                            let (rho_eff, groomed_eff) = (rho + (120.0 - rho).min(0.0) * wild, groomed * (1.0 - wild));
                            let loose_eff = loose.max(0.999 * wild * f32::from(u8::from(wild > 0.0)));
                            let px = wide.max(long);
                            let broken_at = loose_eff.clamp(0.0, 1.0);
                            let groomed_at = groomed_eff * (1.0 - loose_eff).clamp(0.0, 1.0);
                            let look_height = matsynth::snow::look(&matsynth::snow::At {
                                p: p.into(),
                                px,
                                rho: rho_eff,
                                broken: broken_at,
                                groomed: groomed_at,
                                ..matsynth::snow::At::powder()
                            })
                            .height;
                            let (pos, col, _) = snow_vertex_finish(
                                run, &all, &across, &down, n, i, p, rho_eff, loose_eff, depth, wide, long, groomed_eff, wild, look_height, is_pipe, cliff, false, dug_here,
                            );
                            grid_row[c] = (pos, col);
                        }
                    });
            }
        } else {
            if track_unsafe {
                local_safe.reserve(total_verts);
            }
            if let Some(cache) = look_cache.as_deref_mut() {
                cache.prepare(total_verts);
            }
            local_grid = all
                .iter()
                .enumerate()
                .map(|(i, &[top, rho, loose, depth])| {
                    let ((x, wide), (z, long)) = (across[i % n], down[i / n]);
                    let dug_here = dug.iter().map(|j| room(run, j, near.x + x, near.z + z)).fold(0.0, f32::max);
                    let top = top - dug_here;
                    let p = v(near.x + x, top, near.z + z);
                    // Beside the run no machine has been.
                    let wild = if groomed > 0.0 { smooth(-1.6, 0.0, beyond(&run.slope, p.x, p.z)) } else { 0.0 };
                    let p = p + Vec3::Y * (wild * (0.22 + 0.5 * (noise(p * 0.33) - 0.5) + 0.12 * (noise(p * 1.3) - 0.5)));
                    let (rho, groomed) = (rho + (120.0 - rho).min(0.0) * wild, groomed * (1.0 - wild));
                    let loose = loose.max(0.999 * wild * f32::from(u8::from(wild > 0.0)));
                    let px = wide.max(long);
                    let broken_at = loose.clamp(0.0, 1.0);
                    let groomed_at = groomed * (1.0 - loose).clamp(0.0, 1.0);
                    let look_height = if let Some(cache) = look_cache.as_deref_mut() {
                        cache.get_or_compute(i, p, px, rho, broken_at, groomed_at, &mut look_hits)
                    } else {
                        matsynth::snow::look(&matsynth::snow::At {
                            p: p.into(),
                            px,
                            rho,
                            broken: broken_at,
                            groomed: groomed_at,
                            ..matsynth::snow::At::powder()
                        })
                        .height
                    };
                    let (pos, col, safe) = snow_vertex_finish(
                        run, &all, &across, &down, n, i, p, rho, loose, depth, wide, long, groomed, wild, look_height, is_pipe, cliff, track_unsafe, dug_here,
                    );
                    if track_unsafe {
                        local_safe.push(u8::from(safe));
                    }
                    (pos, col)
                })
                .collect();
            if let Some(cache) = look_cache.as_deref_mut() {
                cache.valid = true;
                cache.last_hits = look_hits;
                cache.last_total = total_verts;
                cache.last_dirty_rows = n;
            }
        }
        look_ms = t_look.elapsed().as_secs_f64() * 1e3;
    }
    let t_add = std::time::Instant::now();
    let (grid, vert_safe): (&[(Vec3, Vec3)], &[u8]) = if use_par_cached_grid {
        let cache = look_cache.as_deref().unwrap();
        (&cache.par_grid, &cache.par_safe)
    } else {
        (&local_grid, &local_safe)
    };
    if let Place::Towers(t) = &run.slope {
        // Round the towers it is a body and no sheet.
        let (at, normals): (Vec<Vec3>, Vec<Vec3>) = (0..n * n).map(|i| {
            let (a, b) = (grid[if i % n + 1 < n { i + 1 } else { i }].0 - grid[if i % n > 0 { i - 1 } else { i }].0, grid[if i + n < n * n { i + n } else { i }].0 - grid[if i >= n { i - n } else { i }].0);
            (grid[i].0 + Vec3::Y * t.dive(grid[i].0), b.cross(a).normalize_or(Vec3::Y))
        }).unzip();
        let colours: Vec<Vec3> = grid.iter().map(|g| g.1).collect();
        let tris = (0..(n - 1) * (n - 1)).map(|k| k / (n - 1) * n + k % (n - 1)).filter(|i| ![*i, i + 1, i + n, i + n + 1].iter().all(|k| t.within(at[*k])));
        s.scene.add(&at, &normals, &colours, tris.flat_map(|i| { let (i, n) = (i as u32, n as u32); [[i, i + n, i + 1], [i + 1, i + n, i + n + 1]] }), |_| Stuff::Snow { groomed });
        eprintln!("  snow_split sample={sample_ms:.1}ms smooth={smooth_ms:.1}ms look={look_ms:.1}ms add={:.1}ms height=off snow_par={} look_hits={look_hits}/{total_verts} dirty_rows={dirty_rows}/{n}", t_add.elapsed().as_secs_f64() * 1e3, u8::from(use_snow_par));
        return None;
    }
    let add_ms;
    if let Some(cache) = bvh_cache.as_deref_mut() {
        let total_tiles = tiles_x * tiles_z;
        let can_reuse = tile_dirty_valid
            && cache.gpu_rt_only == gpu_rt_only
            && cache.tiles_x == tiles_x
            && cache.tiles_z == tiles_z
            && cache.tiles.len() == total_tiles
            && current_sig.is_some()
            && cache.sig == current_sig;
        let t_tiles = std::time::Instant::now();
        if !can_reuse {
            cache.sig = current_sig;
            cache.gpu_rt_only = gpu_rt_only;
            cache.tiles_x = tiles_x;
            cache.tiles_z = tiles_z;
            cache.tiles.clear();
            let built: Vec<(Arc<Scene>, u64, u64)> = (0..total_tiles)
                .into_par_iter()
                .map(|idx| {
                    let ty = idx / tiles_x;
                    let tx = idx % tiles_x;
                    let r0 = ty * SNOW_TILE;
                    let r1 = (r0 + SNOW_TILE).min(n - 1);
                    let c0 = tx * SNOW_TILE;
                    let c1 = (c0 + SNOW_TILE).min(n - 1);
                    build_snow_tile(n, grid, Stuff::Snow { groomed }, r0, r1, c0, c1, gpu_rt_only)
                })
                .collect();
            let sum_mesh: u64 = built.iter().map(|b| b.1).sum();
            let sum_bvh: u64 = built.iter().map(|b| b.2).sum();
            let wall_ms = t_tiles.elapsed().as_secs_f64() * 1e3;
            let frac = if sum_mesh + sum_bvh > 0 { sum_bvh as f64 / (sum_mesh + sum_bvh) as f64 } else { 0.0 };
            cache.last_bvh_ms = wall_ms * frac;
            cache.last_mesh_ms = wall_ms * (1.0 - frac);
            cache.tiles = built.into_iter().map(|b| b.0).collect();
            cache.last_rebuilt = total_tiles;
            cache.last_total = total_tiles;
        } else {
            let dirty_indices: Vec<usize> = (0..total_tiles)
                .filter(|&idx| tile_dirty_flags[idx].load(std::sync::atomic::Ordering::Relaxed))
                .collect();
            if !dirty_indices.is_empty() {
                let rebuilt: Vec<(usize, Arc<Scene>, u64, u64)> = dirty_indices
                    .into_par_iter()
                    .map(|idx| {
                        let ty = idx / tiles_x;
                        let tx = idx % tiles_x;
                        let r0 = ty * SNOW_TILE;
                        let r1 = (r0 + SNOW_TILE).min(n - 1);
                        let c0 = tx * SNOW_TILE;
                        let c1 = (c0 + SNOW_TILE).min(n - 1);
                        let (tile, m_ns, b_ns) = build_snow_tile(n, grid, Stuff::Snow { groomed }, r0, r1, c0, c1, gpu_rt_only);
                        (idx, tile, m_ns, b_ns)
                    })
                    .collect();
                let sum_mesh: u64 = rebuilt.iter().map(|b| b.2).sum();
                let sum_bvh: u64 = rebuilt.iter().map(|b| b.3).sum();
                let wall_ms = t_tiles.elapsed().as_secs_f64() * 1e3;
                let frac = if sum_mesh + sum_bvh > 0 { sum_bvh as f64 / (sum_mesh + sum_bvh) as f64 } else { 0.0 };
                cache.last_bvh_ms = wall_ms * frac;
                cache.last_mesh_ms = wall_ms * (1.0 - frac);
                cache.last_rebuilt = rebuilt.len();
                for (idx, tile, _, _) in rebuilt {
                    cache.tiles[idx] = tile;
                }
            } else {
                cache.last_bvh_ms = 0.0;
                cache.last_mesh_ms = 0.0;
                cache.last_rebuilt = 0;
            }
            cache.last_total = total_tiles;
        }
        let t_set = std::time::Instant::now();
        if gpu_rt_only {
            s.scene.set_layers_gpu_only(cache.tiles.clone());
        } else {
            s.scene.set_layers(cache.tiles.clone());
        }
        cache.last_bvh_ms += t_set.elapsed().as_secs_f64() * 1e3;
        add_ms = cache.last_mesh_ms;
    } else if use_snow_par {
        add_snow_sheet(s, n, grid, Stuff::Snow { groomed });
        add_ms = t_add.elapsed().as_secs_f64() * 1e3;
    } else {
        s.painted(n, n, false, grid, Stuff::Snow { groomed });
        add_ms = t_add.elapsed().as_secs_f64() * 1e3;
    }
    let _ = add_ms;
    let height: Option<photo::Height> = if track_unsafe && n >= 2 {
        let min_y = if use_snow_par {
            let mut my = vec![f32::NEG_INFINITY; (n - 1) * (n - 1)];
            my.par_chunks_mut(n - 1).enumerate().for_each(|(j, row)| {
                let row0 = j * n;
                for (i, slot) in row.iter_mut().enumerate() {
                    let k00 = row0 + i;
                    let k10 = k00 + 1;
                    let k01 = k00 + n;
                    let k11 = k01 + 1;
                    if vert_safe[k00] != 0 && vert_safe[k10] != 0 && vert_safe[k01] != 0 && vert_safe[k11] != 0 {
                        let y00 = grid[k00].0.y;
                        let y10 = grid[k10].0.y;
                        let y01 = grid[k01].0.y;
                        let y11 = grid[k11].0.y;
                        let lo = y00.min(y10).min(y01).min(y11);
                        let hi = y00.max(y10).max(y01).max(y11);
                        if hi - lo <= 0.10 {
                            *slot = lo - 0.015;
                        }
                    }
                }
            });
            my
        } else {
            let mut my = Vec::with_capacity((n - 1) * (n - 1));
            for j in 0..n - 1 {
                for i in 0..n - 1 {
                    let k00 = j * n + i;
                    let k10 = k00 + 1;
                    let k01 = k00 + n;
                    let k11 = k01 + 1;
                    if vert_safe[k00] != 0 && vert_safe[k10] != 0 && vert_safe[k01] != 0 && vert_safe[k11] != 0 {
                        let y00 = grid[k00].0.y;
                        let y10 = grid[k10].0.y;
                        let y01 = grid[k01].0.y;
                        let y11 = grid[k11].0.y;
                        let lo = y00.min(y10).min(y01).min(y11);
                        let hi = y00.max(y10).max(y01).max(y11);
                        my.push(if hi - lo <= 0.10 { lo - 0.015 } else { f32::NEG_INFINITY });
                    } else {
                        my.push(f32::NEG_INFINITY);
                    }
                }
            }
            my
        };
        let sh = Arc::new(SnowHeight {
            origin_x: near.x,
            origin_z: near.z,
            across: across.into_iter().map(|a| a.0).collect(),
            down: down.into_iter().map(|d| d.0).collect(),
            min_y,
        });
        Some(Arc::new(move |x: f32, z: f32| sh.sample(x, z)))
    } else {
        None
    };
    eprintln!("  snow_split sample={sample_ms:.1}ms smooth={smooth_ms:.1}ms look={look_ms:.1}ms add={add_ms:.1}ms height={} snow_par={} look_hits={look_hits}/{total_verts} dirty_rows={dirty_rows}/{n}", if height.is_some() { "on" } else { "off" }, u8::from(use_snow_par));
    height
}

/// A halfpipe as its machine leaves it: smooth walls, blue lines sprayed across it and along its edge so that they can
/// see it, crumbs and boot prints on the deck. Lines three metres apart are a guess by eye from a reference clip.
fn cut(pipe: &foreplay_powder::slope::Pipe, p: Vec3, depth: f32) -> (Vec3, f32) {
    let lip = pipe.flat + pipe.round * pipe.steep.sin();
    let out = p.x.abs() - lip;
    // Where the machine drove a little in and out.
    let wave = 0.10 * (noise(v(p.z * 0.23, 3.0, p.x.signum())) - 0.5);
    let down = pipe.at(lip) - pipe.at(p.x);
    let deck = smooth(0.0, 0.25, out);
    let line = (p.z + 0.25 * (noise(v(p.x * 0.35, 1.0, (p.z / 3.0).round())) - 0.5)) / 3.0;
    let off = (line - line.round()).abs() * 3.0;
    let across = (1.0 - smooth(0.03, 0.09, off)) * (0.35 + 0.65 * noise(v(p.x * 0.9, p.y * 0.9, p.z * 3.0))) * (1.0 - deck);
    let along = (1.0 - smooth(0.18, 0.55 + 0.25 * noise(p * 1.7), down)) * (1.0 - smooth(0.0, 0.06, out)) * (0.55 + 0.45 * noise(p * v(2.0, 2.0, 0.8)));
    let dye = (0.75 * across).max(0.9 * along);
    let rough = deck * (0.12 * (noise(p * 0.9) - 0.4) + 0.09 * (noise(p * 3.7) - 0.5) + 0.05 * (noise(p * 11.0) - 0.5));
    // Ripples from the drum, no higher than a finger is thick.
    let ripple = 0.006 * (p.z * TAU / 0.35 + 2.0 * noise(p * 0.6)).sin() * (1.0 - deck);
    (p + v(wave * smooth(0.4, 0.8, down / pipe.at(lip) * -1.0 + 1.0) * p.x.signum(), rough + ripple, 0.0), if dye > 0.02 { 50.0 + 950.0 * dye } else { depth.min(50.0) })
}

/// Half the width of a groomed run; its edge winds a little.
fn run_edge(z: f32) -> f32 {
    15.0 + 2.2 * (z * 0.045).sin() + 0.9 * (z * 0.13 + 1.0).sin()
}

/// How far beside the run a place is; below 0 it is on it.
fn off_run(slope: &Slope, x: f32, z: f32) -> f32 {
    slope.cross.map_or(x.abs() - run_edge(z), |c| (x - c.mid(z)).abs() - run_edge(z) + 1.5)
}

fn beyond(place: &Place, x: f32, z: f32) -> f32 {
    match place {
        Place::Slope(slope) => off_run(slope, x, z),
        Place::Mountain(_) | Place::Towers(_) => x.abs() - run_edge(z),
    }
}

/// Where the four start on the ski cross course.
const LANES: [f32; 4] = [-2.7, -0.9, 0.9, 2.7];
/// How low each of them tucks.
const LOW: [f32; 4] = [1.0, 0.7, 0.85, 0.6];

/// The blue marks of a ski cross course, sprayed by hand so that racers see the ground: along both edges, across the
/// top of every roller, and across the way before and after a turn. How much dye there is, 0 to 1.
fn marks(c: &Cross, p: Vec3) -> f32 {
    let off = c.off(p.x, p.z);
    let hand = 0.22 * (noise(p * 0.8) - 0.5);
    let band = |d: f32, wide: f32| 1.0 - smooth(0.4 * wide, wide, (d + hand).abs());
    let inside = 1.0 - smooth(0.0, 0.3, off.abs() - c.half);
    let [from, to, long, _] = c.rollers;
    let k = ((p.z - from) / long - 0.5).round();
    let top = from + (k + 0.5) * long;
    let rolls = if top > from && top < to { band(p.z - top, 0.26) } else { 0.0 };
    let gate = ((p.z - c.bends[0]) / (0.25 * c.long)).round() * 0.25 * c.long + c.bends[0];
    let across = if gate >= c.bends[0] - 1.0 { 0.8 * band(p.z - gate, 0.16) } else { 0.0 };
    let start = band(p.z - 1.2, 0.2);
    let edge = if p.z > -1.0 { band(off.abs() - c.half - 0.35, 0.20) } else { 0.0 };
    // The can goes over it in strokes, skis have scraped some of it off.
    let worn = (0.25 + 1.1 * noise(p * v(1.3, 1.0, 1.3) + 7.0) - 0.5 * noise(p * 6.0)).clamp(0.0, 1.0);
    (edge.max(rolls.max(across).max(start) * inside) * worn).clamp(0.0, 1.0)
}

/// Cloth between two posts, blown about a little: from the foot of one to the foot of the other, how high it is at both
/// ends and how far over the snow. Bright, and with a pattern of our own.
fn banner(s: &mut Set, a: Vec3, b: Vec3, (low, high): (f32, f32), off: f32, (one, two): (Vec3, Vec3), seed: f32) {
    let (n, m) = (72usize, 28usize);
    let (along, side) = (b - a, (b - a).cross(Vec3::Y).normalize_or(Vec3::X));
    let point = |i: usize, j: usize| {
        let (u, w) = (i as f32 / (n - 1) as f32, j as f32 / (m - 1) as f32);
        // The top edge hangs in a curve between the ends.
        let tall = low + (high - low) * (0.35 * u + 0.65 * u * u);
        let slack = (u * (1.0 - u) * 4.0).sqrt();
        let blown = slack * (0.10 * (noise(v(u * along.length() * 0.9 + seed, w * 1.1, seed)) - 0.4) + 0.035 * (noise(v(u * along.length() * 3.1, w * 2.0 + seed, 2.0)) - 0.5) + 0.012 * (noise(v(u * 40.0, w * 9.0, seed)) - 0.5));
        a + along * u + Vec3::Y * (off + tall * w - 0.02 * slack * w) + side * blown
    };
    let at: Vec<Vec3> = (0..n * m).map(|k| point(k % n, k / n)).collect();
    let mut tris = vec![];
    for j in 0..m - 1 {
        for i in 0..n - 1 {
            let k = (j * n + i) as u32;
            tris.extend([[k, k + 1, k + n as u32], [k + 1, k + 1 + n as u32, k + n as u32]]);
        }
    }
    let normal = foreplay_drape::trim::normals(&at, &tris);
    let c: Vec<Vec3> = (0..n * m)
        .map(|k| {
            let (u, w) = ((k % n) as f32 / n as f32 * along.length(), (k / n) as f32 / m as f32);
            // Ridges of a mountain, one behind the other.
            let ridge = |k: f32, up: f32| smooth(-0.03, 0.03, up + 0.45 * noise(v(u * k + seed * 3.0, k, seed)) - w);
            let hill = 0.5 * ridge(0.8, 0.30) + 0.5 * ridge(1.7, 0.05);
            let hem = if w > 0.955 || w < 0.045 { 0.6 } else { 1.0 };
            one.lerp(two, hill) * hem * (0.94 + 0.12 * noise(at[k] * 90.0))
        })
        .collect();
    s.scene.add(&at, &normal, &c, tris.iter().copied(), |_| Stuff::Solid { rough: 0.75, coat: 0.15 });
}

/// A post: a tube that bends a little, with a cap, pushed into the snow.
fn post(s: &mut Set, foot: Vec3, tall: f32, thick: f32, c: Vec3, seed: f32) {
    const ROUND: usize = 18;
    let lean = v(noise(v(seed, 1.0, 0.0)) - 0.5, 0.0, noise(v(seed, 2.0, 0.0)) - 0.5) * 0.10;
    let rings: Vec<(f32, f32)> = (0..=14).map(|k| (-0.3 + (tall + 0.3) * k as f32 / 14.0, 1.0)).chain([(tall + 0.006, 0.93), (tall + 0.011, 0.72), (tall + 0.013, 0.02)]).collect();
    let mut at = vec![];
    for (up, wide) in &rings {
        for k in 0..ROUND {
            let (sin, cos) = (k as f32 / ROUND as f32 * TAU).sin_cos();
            at.push(foot + lean * (up / tall).max(0.0).powi(2) * tall + v(cos, 0.0, sin) * (thick * wide) + Vec3::Y * *up);
        }
    }
    let tris: Vec<[u32; 3]> = (0..rings.len() - 1)
        .flat_map(|r| (0..ROUND).flat_map(move |k| {
            let (a, b) = ((r * ROUND + k) as u32, (r * ROUND + (k + 1) % ROUND) as u32);
            [[a, a + ROUND as u32, b], [b, a + ROUND as u32, b + ROUND as u32]]
        }))
        .collect();
    let normal = foreplay_drape::trim::normals(&at, &tris);
    let dye: Vec<Vec3> = at.iter().map(|p| {
        // Scuffed, and rimed on the side the wind comes from.
        let rime = smooth(0.62, 0.8, noise(*p * v(30.0, 9.0, 30.0)));
        c.lerp(v(0.82, 0.86, 0.92), 0.7 * rime) * (0.9 + 0.2 * noise(*p * 60.0))
    }).collect();
    s.scene.add(&at, &normal, &dye, tris.iter().copied(), |_| Stuff::Solid { rough: 0.35, coat: 0.5 });
}

/// What stands along a ski cross course: the start gate, a gate at every turn, and banners up on the outer walls.
fn stands(s: &mut Set, run: &Run) {
    let Place::Slope(Slope { cross: Some(c), .. }) = &run.slope else { return };
    let ground = |x: f32, z: f32| v(x, run.cover.top(&run.slope, x, z), z);
    let (pink, cyan, lime, violet, orange) = (v(0.86, 0.05, 0.33), v(0.02, 0.55, 0.72), v(0.42, 0.78, 0.04), v(0.25, 0.06, 0.62), v(0.95, 0.33, 0.02));
    let across = |z: f32| v((c.mid(z + 0.5) - c.mid(z - 0.5)).atan().cos(), 0.0, -(c.mid(z + 0.5) - c.mid(z - 0.5)).atan().sin());
    // The start: a post on each side of everybody, with a flap that has swung away, and a wall of cloth behind.
    for k in 0..5 {
        let x = -3.6 + 1.8 * k as f32;
        let foot = ground(x, -1.15);
        post(s, foot, 1.02, 0.045, violet, k as f32);
        if k < 4 {
            banner(s, foot + Vec3::X * 0.05, foot + v(0.16, 0.0, 0.62), (0.42, 0.42), 0.45, (pink, orange), k as f32 + 20.0);
        }
    }
    for k in 0..4 {
        let (a, b) = (ground(-5.4 + 2.7 * k as f32, -4.6), ground(-2.7 + 2.7 * k as f32, -4.6));
        post(s, a, 2.55, 0.035, violet, k as f32 + 30.0);
        if k == 3 {
            post(s, b, 2.55, 0.035, violet, 34.0);
        }
        banner(s, a, b, (2.2, 2.2), 0.28, if k % 2 == 0 { (cyan, violet) } else { (orange, pink) }, k as f32 + 40.0);
    }
    // At the inside of every turn a gate, at its outside the banners.
    let mut z = c.bends[0] + 6.0;
    while z < c.bends[1] - 4.0 {
        let bend = c.bend(z);
        if bend.abs() > 0.012 {
            let out = -bend.signum();
            let rim = out * (1.1 * c.half + 1.4);
            let (a, b) = (v(c.mid(z), 0.0, z) + across(z) * rim, v(c.mid(z + 3.4), 0.0, z + 3.4) + across(z + 3.4) * rim);
            let (a, b) = (ground(a.x, a.z), ground(b.x, b.z));
            post(s, a, 1.15, 0.025, violet, z);
            post(s, b, 1.15, 0.025, violet, z + 1.0);
            banner(s, a, b, (0.85, 0.85), 0.22, if (z as i32 / 4) % 2 == 0 { (cyan, violet) } else { (pink, orange) }, z);
            z += 4.4;
        } else {
            z += 1.0;
        }
    }
    let quarter = 0.25 * c.long;
    for k in 0..4 {
        let z = c.bends[0] + quarter * (1.0 + 2.0 * k as f32);
        if z > c.bends[1] {
            break;
        }
        let inside = c.bend(z).signum();
        let low = v(c.mid(z), 0.0, z) + across(z) * (inside * (c.half - 0.6));
        let tall = v(c.mid(z), 0.0, z) + across(z) * (inside * (c.half + 0.7));
        let (low, tall) = (ground(low.x, low.z), ground(tall.x, tall.z));
        let two = if k % 2 == 0 { (pink, orange) } else { (lime, cyan) };
        post(s, low, 0.42, 0.014, two.0, z + 50.0);
        post(s, tall, 2.0, 0.017, two.0, z + 51.0);
        banner(s, low, tall, (0.25, 1.35), 0.06, two, z + 60.0);
    }
}

/// The forest on both sides of a groomed run.
fn beside(slope: &Slope) -> Vec<Tree> {
    const APART: f32 = 4.6;
    let mut trees = vec![];
    for i in -16..=16 {
        for j in -12..=44 {
            let dice = |k: f32| noise(v(i as f32 * 1.37 + 0.2, j as f32 * 1.91 + 0.4, k));
            let (x, z) = ((i as f32 + 0.9 * (dice(1.0) - 0.5)) * APART, (j as f32 + 0.9 * (dice(3.0) - 0.5)) * APART);
            let inside = off_run(slope, x, z) - 1.6;
            if inside < 0.0 || dice(5.0) < 0.30 {
                continue;
            }
            // Those at the edge are younger.
            let size = (0.24 + 0.05 * inside.min(9.0) + 0.45 * (dice(7.0) - 0.4)).clamp(0.16, 1.0);
            trees.push(Tree { at: v(x, slope.column(x, z).bed, z), size, kind: (dice(9.0) * 997.0) as u32 });
        }
    }
    trees
}

/// How far the wall of a dug jump stands out, in metres, so far along it and so high up it: it is cut and stacked
/// with a shovel, in blocks as wide as its blade, and patted smooth here and there.
fn shovelled(along: f32, up: f32) -> f32 {
    let wave = |k: f32, seed: f32| noise(v(along * k, up * k, seed)) - 0.5;
    let bent = v(along + 0.30 * wave(1.1, 2.0) + 0.07 * wave(5.0, 3.0), up + 0.42 * wave(0.9, 8.0) + 0.07 * wave(5.0, 9.0), 0.0);
    let row = (bent.y / 0.33).floor();
    let q = bent.x / (0.30 + 0.34 * noise(v(row * 3.7, 1.3, 0.2))) + 7.3 * noise(v(row * 1.9, 4.1, 0.7));
    let (block, f) = (q.floor(), [q - q.floor(), bent.y / 0.33 - row]);
    let dice = |k: f32| noise(v(block * 2.31 + 0.3, row * 1.73 + 0.6, k)) - 0.5;
    let rim = |x: f32| (1.0 - x.min(1.0 - x) / 0.13).max(0.0).powi(2);
    // Loose snow fills most of the gaps.
    let gap = 0.030 * (0.5 + 2.4 * wave(2.3, 14.0)).clamp(0.0, 1.0);
    let cut = 0.13 * dice(1.0) + 0.16 * dice(5.0) * (f[0] - 0.5) + 0.20 * dice(9.0) * (f[1] - 0.5) - gap * rim(f[0]).max(rim(f[1]));
    // The back of the blade, drawn down over it, leaves shallow troughs as wide as itself.
    let stroke = (along + 0.35 * up * wave(0.5, 40.0) + 0.1 * wave(1.7, 41.0)) / 0.27;
    let trough = 0.006 * (1.0 + (stroke * TAU).cos()) * (1.0 + wave(1.5, 43.0));
    let patted = (0.68 + 4.0 * wave(0.7, 21.0)).clamp(0.0, 1.0);
    cut * (1.0 - patted) + trough * patted + 0.16 * wave(0.9, 31.0) + 0.045 * wave(5.0, 32.0) + 0.016 * wave(21.0, 33.0)
}

/// All that has been dug to jump off.
fn jumps(run: &Run) -> Vec<Jump> {
    let mut jumps: Vec<Jump> = run.pilot.iter().flat_map(|p| p.jumps.clone()).collect();
    if let Place::Slope(slope) = &run.slope {
        jumps.extend(slope.kicker.map(|k| k.jump(slope.fall)));
    }
    jumps
}

/// The sheet over the wall of a jump starts so far in from the edge, and rounds it off: the snow under it comes up to
/// an edge in steps.
const IN: f32 = 0.25;

/// How far down the drawn snow goes to make room for that sheet: two skins of snow close together swallow the light.
fn room(run: &Run, jump: &Jump, x: f32, z: f32) -> f32 {
    let on = Quat::from_rotation_y(jump.yaw);
    let l = on.inverse() * v(x - jump.lip.x, 0.0, z - jump.lip.z);
    let (dx, dz) = (l.x.abs() - (0.5 * jump.wide - IN), l.z + IN);
    let q = if dx > 0.0 && dz > 0.0 { dx.hypot(dz) } else { dx.max(dz) };
    if !(0.04..0.75).contains(&q) || l.z < -8.9 {
        return 0.0;
    }
    let out = on * if dx > 0.0 && dz > 0.0 { v(dx * l.x.signum(), 0.0, dz) / q } else if dx > dz { v(l.x.signum(), 0.0, 0.0) } else { Vec3::Z };
    let top = |d: f32| run.cover.top(&run.slope, x + out.x * (d - q), z + out.z * (d - q));
    0.30 * smooth(0.04, 0.09, q) * (1.0 - smooth(0.45, 0.75, q)) * smooth(0.20, 0.40, top(0.10) - top(0.65))
}

/// The walls of the jumps. The snow is drawn from above and has few points on what stands upright, so these get a
/// sheet of their own that goes down over them.
fn walls(s: &mut Set, run: &Run) {
    let jumps = jumps(run);
    const STEP: f32 = 0.018;
    const HIGH: usize = 250;
    for jump in jumps {
        let on = Quat::from_rotation_y(jump.yaw);
        let half = 0.5 * jump.wide - IN;
        // Along the left side to the lip, round the corner, along the lip, round and back: a place and the way out.
        let (long, turn) = (9.0, 0.5);
        let rim = |d: f32| {
            let side = |back: f32, x: f32| (v(x * half, 0.0, -IN - back), v(x, 0.0, 0.0));
            let corner = |x: f32, k: f32| (v(x * half, 0.0, -IN), v(x * (k * FRAC_PI_2).cos(), 0.0, (k * FRAC_PI_2).sin()));
            let d = [d, d - long, d - long - turn, d - long - turn - 2.0 * half, d - long - 2.0 * turn - 2.0 * half];
            if d[1] < 0.0 {
                side(-d[1], -1.0)
            } else if d[2] < 0.0 {
                corner(-1.0, d[1] / turn)
            } else if d[3] < 0.0 {
                (v(d[2] - half, 0.0, -IN), Vec3::Z)
            } else if d[4] < 0.0 {
                corner(1.0, 1.0 - d[3] / turn)
            } else {
                side(d[4], 1.0)
            }
        };
        let cols = ((2.0 * (long + turn + half)) / STEP) as usize;
        let mut grid = vec![(Vec3::ZERO, Vec3::ZERO); cols * HIGH];
        let mut lifts = vec![Vec3::ZERO; cols * HIGH];
        for c in 0..cols {
            let (from, out) = rim(c as f32 * STEP);
            let (from, out) = (jump.lip + on * from, on * out);
            // Down the wall as the snow lies.
            let mut way = vec![];
            for k in 0..=170 {
                let p = from + out * (k as f32 * 0.01);
                let col = run.cover.column(&run.slope, p.x, p.z);
                way.push((p.with_y(col.top()), v(col.rho / 1000.0, col.loose, col.depth)));
            }
            let mut gone = vec![0.0];
            way.windows(2).for_each(|w| gone.push(gone[gone.len() - 1] + w[0].0.distance(w[1].0)));
            let all = gone[gone.len() - 1];
            let at = |d: f32| {
                let k = gone.partition_point(|g| *g <= d).clamp(1, way.len() - 1);
                way[k - 1].0.lerp(way[k].0, ((d - gone[k - 1]) / (gone[k] - gone[k - 1])).clamp(0.0, 1.0))
            };
            // Up on the jump, behind a wall, it lies on the snow: that is drawn rounder there and would leave a gutter.
            let brink = smooth(0.20, 0.40, at(0.10).y - at(0.65).y);
            for r in 0..HIGH {
                let d = r as f32 / (HIGH - 1) as f32 * all;
                let (a, b) = (at((d - 0.10).max(0.0)), at((d + if d < 0.5 { 0.20 } else { 0.10 }).min(all)));
                let down = (b - a).normalize_or(Vec3::Y);
                let steep = ((-down.y - 0.62) / 0.22).clamp(0.0, 1.0);
                let n = (out * -down.y + Vec3::Y * down.dot(out)).normalize_or(Vec3::Y);
                let p = at(d);
                let look = way[(gone.partition_point(|g| *g <= d)).min(way.len() - 1)].1;
                // Where nothing is steep it goes under the snow.
                let edge = smooth(0.12, 0.55, d);
                let lift = steep * (0.13 + smooth(0.28, 0.8, d) * shovelled(c as f32 * STEP, p.y - jump.lip.y)).max(0.09) + (1.0 - steep) * (0.058 * brink * smooth(0.0, 0.03, d) * (1.0 - smooth(0.45, 0.6, d)) - 0.05);
                // At the edge it goes out over the steps, not up: nobody has built a kerb there.
                lifts[r * cols + c] = v(n.x, n.y * (0.15 + 0.85 * edge), n.z) * lift;
                grid[r * cols + c] = (p, look);
            }
        }
        // The snow is kept in cells of five centimetres, which would show along the edge as a row of scallops.
        for _ in 0..2 {
            let was = grid.clone();
            for (i, g) in grid.iter_mut().enumerate() {
                let (r, c) = (i / cols, i % cols);
                let (a, b) = (c.saturating_sub(5), (c + 5).min(cols - 1));
                g.0 = (a..=b).map(|k| was[r * cols + k].0).sum::<Vec3>() / (b - a + 1) as f32;
            }
        }
        grid.iter_mut().zip(&lifts).for_each(|(g, l)| g.0 += *l);
        s.painted(HIGH, cols, false, &grid, Stuff::Snow { groomed: 0.0 });
    }
}

/// The green ends of boughs, with needles all round and the snow that lies on them.
#[derive(Default)]
struct Shoots {
    at: Vec<Vec3>,
    n: Vec<Vec3>,
    c: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
}

impl Shoots {
    fn put(&mut self, p: Vec3, n: Vec3, c: Vec3) -> u32 {
        self.at.push(p);
        self.n.push(n);
        self.c.push(c);
        self.at.len() as u32 - 1
    }

    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, at: Vec3, along: Vec3, up: Vec3, long: f32, broad: f32, green: Vec3, load: f32, needles: usize) {
        let side = along.cross(up).normalize_or(Vec3::X);
        let up = side.cross(along);
        let wide = long * broad * 0.5;
        let frost = v(0.80, 0.84, 0.90);
        for k in 0..needles {
            let e = k as f32 + 0.5;
            let u = e / needles as f32;
            // By the golden angle, few of them straight down, all leaning to the tip.
            let round = e * 2.399_963;
            let out = side * round.cos() + up * (0.62 * round.sin() + 0.18);
            let way = (out * 0.86 + along * 0.62).normalize();
            let size = (1.0 - 0.55 * u * u) * wide * 0.92;
            let from = at + along * (long * u * 0.94);
            let thick = (0.0012 + 0.030 * long / needles as f32) * (1.0 + 0.3 * (k % 3) as f32);
            let flat = way.cross(up).normalize_or(side) * thick;
            let n = up.lerp(out, 0.5).normalize_or(up);
            let c = green.lerp(frost, 0.03 + 0.35 * load * f32::from(k % 4 == 0));
            let b = self.put(from - flat, n, c);
            self.put(from + flat, n, c);
            self.put(from + way * size, n, c * 1.25);
            self.tris.push([b, b + 1, b + 2]);
        }
        if needles == 0 {
            let b = self.put(at, up, green);
            self.put(at + along * long * 0.45 + side * wide * 0.7, up, green);
            self.put(at + along * long, up, green);
            self.put(at + along * long * 0.45 - side * wide * 0.7, up, green);
            self.tris.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
        } else {
            // Its wood.
            let wood = v(0.10, 0.062, 0.040);
            for w in [side, up] {
                let b = self.put(at - w * 0.0022, up, wood);
                self.put(at + w * 0.0022, up, wood);
                self.put(at + along * long, up, wood);
                self.tris.push([b, b + 1, b + 2]);
            }
        }
        if load < 0.12 {
            return;
        }
        // A pillow: a ring round a ridge.
        let (r, high) = (wide * (0.45 + 0.75 * load), long * (0.05 + 0.24 * load));
        let foot = at + along * (long * 0.48) + up * (0.05 * long);
        let ring = if needles > 20 { 9 } else { 5 };
        let first = self.at.len() as u32;
        for k in 0..ring {
            let a = k as f32 / ring as f32 * TAU;
            let bump = 0.82 + 0.36 * noise((at + along * a.cos() + side * a.sin()) * 23.0);
            let out = along * (a.cos() * long * 0.56) + side * (a.sin() * r);
            self.put(foot + out * bump, (out.normalize_or(up) + Vec3::Y * 0.35).normalize(), frost);
        }
        for k in 0..ring {
            let a = k as f32 / ring as f32 * TAU;
            let out = along * (a.cos() * long * 0.36) + side * (a.sin() * r * 0.62);
            self.put(foot + out + Vec3::Y * (high * 0.78), (out.normalize_or(up) * 0.5 + Vec3::Y).normalize(), frost);
        }
        let top = self.put(foot + Vec3::Y * high, Vec3::Y, frost);
        for k in 0..ring as u32 {
            let l = (k + 1) % ring as u32;
            let (a, b, c, d) = (first + k, first + l, first + ring as u32 + k, first + ring as u32 + l);
            self.tris.extend([[a, b, d], [a, d, c], [c, d, top]]);
        }
    }
}

/// One tree of the forest crate with a winter's snow on it; near ones have every needle, far ones the
/// outlines of their shoots.
fn tree(sp: &foreplay_flora::species::Species, m: &grow::TreeModel, near: usize) -> Scene {
    let normal = |o: u32| {
        let f = |x: u32| f32::from(x as u16 as i16) / 32767.0;
        let (x, z) = (f(o), f(o >> 16));
        let y = 1.0 - x.abs() - z.abs();
        let q = if y < 0.0 { v((1.0 - z.abs()) * x.signum(), y, (1.0 - x.abs()) * z.signum()) } else { v(x, y, z) };
        q.normalize_or(Vec3::Y)
    };
    let mut s = Scene::default();
    let index = &m.bark_index[..m.bark_counts[near] as usize];
    let p: Vec<Vec3> = m.bark.iter().map(|b| b.pos.into()).collect();
    let nn: Vec<Vec3> = m.bark.iter().map(|b| normal(b.normal)).collect();
    let c: Vec<Vec3> = p.iter().zip(&nn).map(|(q, n)| {
        let bark = Vec3::from(sp.bark) * (0.6 + 0.8 * noise(*q * v(18.0, 4.0, 18.0)));
        bark.lerp(v(0.80, 0.84, 0.90), ((n.y - 0.25) * 2.0).clamp(0.0, 1.0))
    }).collect();
    s.add(&p, &nn, &c, index.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.9, coat: 0.2 });
    // Fuller trees have more and shorter shoots: as many needles for every metre of a shoot, not more for every tree.
    let full = (45_000.0 / m.leaves.len() as f32).sqrt().min(1.0);
    let needles = [(26.0 * full) as usize, (8.0 * full).ceil() as usize, 0][near];
    let skip = [1, 1, 4][near];
    let grow = (skip as f32).sqrt();
    let mut shoots = Shoots::default();
    for (i, l) in m.leaves.iter().enumerate().take(m.leaves.len() / skip) {
        let n = normal(l.normal);
        let n = if n.y < 0.0 { -n } else { n };
        let at = Vec3::from(l.pos);
        // A winter's load: thick where boughs are broad, gone where they hang.
        let load = ((n.y - 0.34) * 1.7 + 1.5 * (noise(at * 1.3) - 0.52)).clamp(0.0, 1.0);
        let green = Vec3::from(sp.leaf_summer) * (0.55 + 0.9 * noise(at * 7.0 + i as f32 * 0.37));
        shoots.add(at, normal(l.axis), n, l.size * grow, sp.leaf_aspect, green, load, needles);
    }
    let Shoots { at, n, c, tris } = shoots;
    s.add(&at, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.8, coat: 0.25 });
    s.ready();
    s
}

/// The forest: spruces and firs, each kind made once.
/// Keeps every tree visible (or within shadow range) from at least one view in `views`
/// (or all trees when `views` is empty).
fn forest(s: &mut Set, run: &Run, views: &[(Vec3, Vec3)]) {
    type Made = std::collections::HashMap<(usize, usize), Arc<Scene>>;
    // Grown once for all pictures of a row.
    static KINDS: std::sync::OnceLock<(Vec<grow::TreeModel>, std::sync::Mutex<Made>)> = std::sync::OnceLock::new();
    let kinds = [species::SPRUCE, species::FIR, species::SPRUCE, species::FIR];
    let (grown, made) = KINDS.get_or_init(|| (kinds.iter().enumerate().map(|(i, sp)| grow::grow(sp, 31 + i as u64)).collect(), std::sync::Mutex::default()));
    let mut made = made.lock().expect("trees");
    for t in &run.trees {
        let mut min_far = f32::MAX;
        let mut keep = views.is_empty();
        for &(eye, ahead) in views {
            let off = t.at - eye;
            let far = off.length();
            min_far = min_far.min(far);
            // What is behind the camera only throws a shadow if it is near.
            if far <= 25.0 || off.normalize().dot(ahead) >= 0.55 {
                keep = true;
            }
        }
        if !keep {
            continue;
        }
        let kind = t.kind as usize % 4;
        let near = if min_far < 13.0 { 0 } else if min_far < 45.0 { 1 } else { 2 };
        let of = made.entry((kind, near)).or_insert_with(|| Arc::new(tree(&kinds[kind], &grown[kind], near))).clone();
        s.scene.stands.push(Stand { of, at: t.at, turn: Quat::from_rotation_y(t.kind as f32 * 0.37), size: t.size });
    }
    eprintln!("{} trees, {:?} leaves, {:?} triangles", s.scene.stands.len(), grown.iter().map(|m| m.leaves.len()).collect::<Vec<_>>(), made.iter().map(|(k, m)| (*k, m.len())).collect::<Vec<_>>());
}

/// Granite of RockForge along the edge of a rock band, with the snow that holds on it.
fn crag(s: &mut Set, slope: &Slope) {
    let Some([edge, high]) = slope.cliff else { return };
    // The same rocks in every picture of a row; `ROCKS=0` leaves them out, to look at movement alone.
    if num("ROCKS", 1.0) == 0.0 {
        return;
    }
    static KINDS: std::sync::OnceLock<Vec<Arc<Scene>>> = std::sync::OnceLock::new();
    let kinds = KINDS.get_or_init(|| {
        std::thread::scope(|on| {
            let all: Vec<_> = (0..6u64).map(|k| on.spawn(move || Arc::new(boulder(k, high)))).collect();
            all.into_iter().map(|t| t.join().expect("a rock")).collect()
        })
    });
    // Big ones carry the edge, small ones lie at the foot and stick out above.
    // They reach up to the bank of snow, so that no bare wall shows over them.
    let tall = (high + 1.6) / (1.1 * high);
    let mut x = -34.0;
    let mut i = 0usize;
    while x < 34.0 {
        let e = i as f32;
        let pick = |k: f32| noise(v(e * 1.7, k * 3.3, 0.4));
        let z = Slope::brink(edge, x);
        let foot = slope.column(x, z + 1.7).top();
        // Where they jump the rock stays under the snow.
        let calm = (1.0 - (x / 3.0).powi(2)).max(0.0);
        let grown = 1.0 + (tall - 1.0) * ((x.abs() - 2.2) / 2.5).clamp(0.0, 1.0);
        let size = grown * (0.86 + 0.42 * pick(1.0) * (1.0 - calm));
        let turn = Quat::from_rotation_y(0.9 * (pick(2.0) - 0.5) + if i % 2 == 0 { 0.0 } else { std::f32::consts::PI });
        s.scene.stands.push(Stand { of: kinds[(i * 5 + i / 6) % 4].clone(), at: v(x, foot - 0.5, z + 0.5 + 0.8 * (pick(3.0) - 0.5)), turn, size });
        // Where they jump a second row, set back, takes the wall up to the snow.
        if grown < tall {
            let turn = turn * Quat::from_rotation_y(std::f32::consts::PI);
            s.scene.stands.push(Stand { of: kinds[(i * 3 + 1) % 4].clone(), at: v(x + 0.2 * high, foot + 0.62 * high, z - 0.40), turn, size: 0.84 });
        }
        if pick(4.0) > 0.45 {
            let (x, z) = (x + 3.0 * (pick(5.0) - 0.5), z + 2.4 + 2.5 * pick(6.0));
            if x.abs() > 2.0 {
                s.scene.stands.push(Stand { of: kinds[4 + i % 2].clone(), at: v(x, slope.column(x, z).top() - 0.3, z), turn: Quat::from_rotation_y(e * 2.4), size: 0.6 + 0.8 * pick(7.0) });
            }
        }
        x += grown * high * (0.42 + 0.30 * pick(8.0));
        i += 1;
    }
}

fn boulder(k: u64, high: f32) -> Scene {
    use foreplay_quarry::{Lithology, StoneSpec, quarry};
    let big = k < 4;
    let size = if big { v(high * (0.95 + 0.12 * k as f32), high * 1.26, high * 0.66) } else { v(1.7, 1.2, 1.4) };
    let spec = StoneSpec { buried: 0.08, wear: 0.18, cracks: 3, steps: 6, chips: 14, relief: 1.3, cells: if big { 200 } else { 110 }, ..StoneSpec::new(Lithology::Granite, size, 71 + k) };
    let rock = quarry(&spec).expect("a rock");
    let lod = &rock.lods[0];
    let frost = v(0.80, 0.84, 0.90);
    // Snow holds on what is flat enough and open to the sky.
    let mut holds: Vec<f32> = lod.vertices.iter().map(|q| {
        let p = Vec3::from(q.pos);
        let flat = ((q.normal[1] - 0.50 - 0.25 * (noise(p * 2.1) - 0.5)) / 0.28).clamp(0.0, 1.0);
        flat * flat * (3.0 - 2.0 * flat) * (0.35 + 0.65 * q.aux)
    }).collect();
    // It bridges little gaps and lets go of little knobs, so it lies in drifts.
    for _ in 0..30 {
        let mut sum = vec![(0.0f32, 0.0f32); holds.len()];
        for t in lod.indices.as_chunks::<3>().0 {
            let mean = t.iter().map(|i| holds[*i as usize]).sum::<f32>() / 3.0;
            t.iter().for_each(|i| sum[*i as usize] = (sum[*i as usize].0 + mean, sum[*i as usize].1 + 1.0));
        }
        holds.iter_mut().zip(&sum).for_each(|(h, s)| *h = s.0 / s.1.max(1.0));
    }
    holds.iter_mut().for_each(|h| *h = ((*h - 0.34) / 0.30).clamp(0.0, 1.0));
    let mut at: Vec<Vec3> = lod.vertices.iter().zip(&holds).map(|(q, h)| Vec3::from(q.pos) + Vec3::Y * (0.24 * h)).collect();
    // Snow has no folds: its own weight and the wind round it off.
    for _ in 0..14 {
        let mut sum = vec![(Vec3::ZERO, 0.0f32); at.len()];
        for t in lod.indices.as_chunks::<3>().0 {
            let mean = t.iter().map(|i| at[*i as usize]).sum::<Vec3>() / 3.0;
            t.iter().for_each(|i| sum[*i as usize] = (sum[*i as usize].0 + mean, sum[*i as usize].1 + 1.0));
        }
        for ((p, s), h) in at.iter_mut().zip(&sum).zip(&holds) {
            *p = p.lerp(s.0 / s.1.max(1.0), (h * 8.0).min(1.0));
        }
    }
    let mut n = foreplay_drape::trim::normals(&at, &lod.indices.as_chunks::<3>().0.to_vec());
    for ((n, q), h) in n.iter_mut().zip(&lod.vertices).zip(&holds) {
        if *h < 0.02 {
            *n = Vec3::from(q.normal);
        }
    }
    let c: Vec<Vec3> = lod.vertices.iter().zip(&holds).map(|(q, h)| {
        let p = Vec3::from(q.pos);
        // Feldspar, quartz and mica as RockForge has them, water stains and lichen.
        let pink = noise(p * 0.7 + 9.0);
        let stone = v(0.25, 0.245, 0.24).lerp(v(0.27, 0.215, 0.185), pink * pink);
        let stain = noise(p * v(2.2, 0.35, 2.2) + 3.0);
        let stone = stone * (0.55 + 0.75 * stain) * (0.45 + 0.55 * q.aux);
        let grows = ((noise(p * 3.1 + 5.0) + 0.5 * noise(p * 17.0) - 0.95) * 5.0).clamp(0.0, 1.0) * (1.0 - q.uv[1]);
        let stone = stone.lerp(v(0.30, 0.33, 0.16), 0.55 * grows);
        // Rime clings to rough places before snow does.
        stone.lerp(frost, (h * 6.0).min(1.0))
    }).collect();
    let mut s = Scene::default();
    s.add(&at, &n, &c, lod.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |i| {
        if holds[i as usize] > 0.16 { Stuff::Solid { rough: 0.9, coat: 0.1 } } else { Stuff::Stone }
    });
    s.ready();
    s
}

/// A ball of eight triangles, or of four times as many for each step: ways out from its middle, and the triangles.
fn ball(steps: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut at = vec![Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Y, Vec3::NEG_Z];
    let mut tris: Vec<[u32; 3]> = vec![[0, 1, 2], [2, 1, 3], [3, 1, 5], [5, 1, 0], [2, 4, 0], [3, 4, 2], [5, 4, 3], [0, 4, 5]];
    for _ in 0..steps {
        let mut mids = std::collections::HashMap::new();
        let mut mid = |a: u32, b: u32| {
            *mids.entry((a.min(b), a.max(b))).or_insert_with(|| {
                at.push((at[a as usize] + at[b as usize]).normalize());
                at.len() as u32 - 1
            })
        };
        tris = tris
            .iter()
            .flat_map(|&[a, b, c]| {
                let (ab, bc, ca) = (mid(a, b), mid(b, c), mid(c, a));
                [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
            })
            .collect();
    }
    (at, tris)
}

/// Every crumb and lump has a shape of its own, as fine as `eye` can see it; what is finer is a cloud.
fn flying(s: &mut Set, run: &Run, near: Vec3, eye: Vec3, haze_reuse: &mut HazeReuse) {
    use rayon::prelude::*;
    static BALLS: std::sync::OnceLock<Vec<(Vec<Vec3>, Vec<[u32; 3]>)>> = std::sync::OnceLock::new();
    let balls = BALLS.get_or_init(|| (0..5).map(ball).collect());
    const CELL: f32 = 0.055;
    let n = [130, 90, 170];
    // Over the snow, also when they are deep in it.
    let near = near.with_y(near.y.max(run.slope.column(near.x, near.z).top() + 0.8));
    let mut reuse_haze = |from: Vec3, cell: f32, dims: [usize; 3]| {
        let len = dims[0] * dims[1] * dims[2];
        let mut thick = std::mem::take(&mut haze_reuse.thick);
        thick.resize(len, 0.0);
        thick.par_chunks_mut(16_384).for_each(|c| c.fill(0.0));
        let blocks = std::mem::take(&mut haze_reuse.blocks);
        Haze {
            from,
            cell,
            n: dims,
            thick,
            most: 0.0,
            blocks,
            occ_lo: Vec3::INFINITY,
            occ_hi: Vec3::NEG_INFINITY,
            occ_bmin: [0; 3],
            occ_bmax: [0; 3],
            inner: None,
        }
    };
    let mut haze = if matches!(run.slope, Place::Towers(_)) {
        // All of the crack and the air before it; finer when the eye is in there itself.
        if eye.distance(run.rider.skier.at) < 3.0 {
            reuse_haze(eye - v(4.0, 4.5, 4.0), 0.05, [160, 180, 160])
        } else {
            reuse_haze(v(-6.0, -17.0, -4.0), 0.09, [134, 220, 200])
        }
    } else {
        let mut h = reuse_haze(near - v(n[0] as f32, 36.0, n[2] as f32) * v(0.5, 1.0, 0.62) * CELL, CELL, n);
        if let Some(blocks) = run.slab.as_ref().map(|s| &s.blocks).filter(|b| !b.is_empty()) {
            // All of a slab on its way: its dust is seen from afar.
            let (lo, hi) = blocks.iter().map(|b| b.at).chain(run.sluff.parcels.iter().map(|p| p.at)).chain([near]).fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(p), h.max(p)));
            let (lo, hi) = (lo - v(3.0, 2.0, 3.0), hi + v(3.0, 9.0, 3.0));
            let cell = ((hi - lo).element_product() / 9.0e6).cbrt().max(0.16);
            // The skier's own cloud stays as fine as it was.
            let own = std::mem::take(&mut h);
            h = Haze { inner: Some(Box::new(own)), ..Haze::new(lo, cell, ((hi - lo) / cell).ceil().as_uvec3().to_array().map(|n| n as usize)) };
        }
        h
    };
    // Evenly all through a ball.
    let around: Vec<Vec3> = (0..16)
        .map(|k| {
            let (up, round) = (1.0 - (2.0 * k as f32 + 1.0) / 16.0, k as f32 * 2.399_963);
            let flat = (1.0 - up * up).sqrt();
            v(flat * round.cos(), up, flat * round.sin()) * ((k * 7 % 16) as f32 / 16.0 + 0.03).cbrt()
        })
        .collect();
    let fine = |points: f32| if points < 2.5 { 0 } else { ((points / 2.5).log2() * 0.9 + 1.0) as usize }.min(if run.spray.clumps.len() > 100_000 { 3 } else { 4 });

    #[derive(Clone, Copy)]
    struct KnobSpec {
        mid: Vec3,
        turn: Quat,
        size: f32,
        thick: f32,
        e: f32,
        lod: usize,
    }

    let mut specs: Vec<KnobSpec> = Vec::with_capacity(run.spray.lumps.len() + run.spray.clumps.len());
    let mut t_total = 0usize;
    let mut push_knob = |mid: Vec3, turn: Quat, size: f32, thick: f32, e: f32| {
        let points = size / mid.distance(eye).max(0.05) / 0.001;
        let lod = fine(points);
        let (_, corners) = &balls[lod];
        specs.push(KnobSpec { mid, turn, size, thick, e, lod });
        t_total += corners.len();
    };
    for l in &run.spray.lumps {
        // As much snow in it as it weighs, whatever its shape.
        push_knob(l.at, l.turn, l.size / l.thick().cbrt(), l.thick(), (l.id % 65_521) as f32 * 0.713);
    }
    // A puff of crumbs is as many crumbs as it weighs, near each other.
    let crumbs = |q: &foreplay_powder::spray::Clump| (q.mass / (foreplay_powder::spray::LUMP * std::f32::consts::FRAC_PI_6 * q.size.powi(3))).round().clamp(1.0, 24.0) as usize;
    let wide = |q: &foreplay_powder::spray::Clump| q.size / q.at.distance(eye).max(0.05);
    // Where tons of it fall, only the biggest crumbs, as the lens sees them, are drawn one by one: the rest are a cloud.
    const MOST: usize = 3_000_000;
    let mut all: Vec<(f32, usize)> = run.spray.clumps.iter().filter(|q| q.size >= DUST).map(|q| (wide(q), crumbs(q) * (8 << (2 * fine(wide(q) / 0.001))))).collect();
    all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let least = all.iter().scan(0, |sum, (w, n)| { *sum += n; Some((*w, *sum)) }).find(|(_, sum)| *sum > MOST).map_or(0.0, |(w, _)| w);
    eprintln!("{} puffs of crumbs, drawn from {:.1} thousandths on", all.len(), least * 1000.0);
    for (i, q) in run.spray.clumps.iter().enumerate() {
        if q.size < DUST || wide(q) < least {
            // A puff that has slowed down has spread: as wide as a hand at first, as an arm in the end.
            let wide = 0.20 * (1.0 - q.velocity.length() / 2.5).clamp(0.0, 1.0).max(f32::from(u8::from(q.mass > 0.01)) * 1.4);
            if wide < 0.02 {
                haze.put(q.at, q.shadow());
            } else {
                around.iter().for_each(|o| haze.put(q.at + *o * wide, q.shadow() / around.len() as f32));
            }
            continue;
        }
        for j in 0..crumbs(q) {
            let e = (i * 31 + j) as f32;
            let off = if j == 0 { Vec3::ZERO } else { (v(noise(v(e, 0.3, 0.0) * 1.7), noise(v(0.7, e, 0.0) * 1.7), noise(v(0.0, 0.1, e) * 1.7)) - 0.5) * 0.22 };
            let turn = Quat::from_rotation_y(e * 2.4) * Quat::from_rotation_x(e * 1.3);
            push_knob(q.at + off, turn, q.size, 1.0, e);
        }
    }
    // What of a slide falls over an edge comes apart into a cloud, as bits of a millimetre. It takes a dot for every cell
    // it fills, or they stand in the air as blocks; and it is ragged, thick here and thin there.
    const DOTS: usize = 700;
    let cloud: Vec<Vec3> = (0..DOTS)
        .map(|k| {
            let (up, round) = (1.0 - (2.0 * k as f32 + 1.0) / DOTS as f32, k as f32 * 2.399_963);
            let flat = (1.0 - up * up).sqrt();
            v(flat * round.cos(), up, flat * round.sin()) * ((k * 277 % DOTS) as f32 / DOTS as f32 + 0.001).powf(0.45)
        })
        .collect();
    for (i, p) in run.sluff.parcels.iter().filter(|p| p.falls).enumerate() {
        let dark = foreplay_powder::spray::Clump { at: p.at, velocity: p.velocity, size: 0.001, mass: p.kg / DOTS as f32 }.shadow();
        // Heavier ones are a wider cloud, and all are drawn out along the way they go.
        let wide = 0.35 * (p.kg / 1.5).cbrt().clamp(1.0, 3.0);
        let seed = v(p.kg * 91.7, i as f32 * 3.7, 0.4);
        for o in &cloud {
            let rag = (noise(*o * 2.3 + seed) + 0.6 * noise(*o * 6.1 + seed) - 0.45).max(0.0) * 2.6;
            haze.put(p.at + *o * wide + p.velocity * (0.03 * o.dot(p.velocity.normalize_or_zero())), dark * rag);
        }
    }
    if run.slab.is_some() {
        haze.soften();
    }
    if matches!(run.slope, Place::Towers(_)) {
        // There are more puffs than any computer follows: each stands for many, that have drifted apart.
        for _ in 0..2 {
            haze.soften();
        }
    }
    s.scene.haze = Some(haze);
    if !specs.is_empty() {
        let mut parts: Vec<Scene> = specs
            .par_chunks(64)
            .map(|chunk| {
                let tc: usize = chunk.iter().map(|k| balls[k.lod].1.len()).sum();
                let mut part = Scene::default();
                part.reserve(tc);
                let mut at = Vec::new();
                let mut n = Vec::new();
                let mut c = Vec::new();
                for k in chunk {
                    let (ways, corners) = &balls[k.lod];
                    let seed = v(k.e * 1.7, k.e * 0.37, k.e * 0.91);
                    let lump = |way: Vec3| way * v(1.0, k.thick, 1.0) * (0.5 * k.size * (0.42 + 0.62 * noise(way * 1.3 + seed) + 0.36 * noise(way * 3.1 + seed) + 0.16 * noise(way * 7.3 + seed)));
                    let step = if ways.len() > 6 { 0.12 } else { 0.7 };
                    at.clear();
                    n.clear();
                    for &way in ways {
                        let x = way.any_orthonormal_vector();
                        let z = way.cross(x);
                        let p = lump(way);
                        let up = (lump((way + x * step).normalize()) - p).cross(lump((way + z * step).normalize()) - p).normalize_or(way);
                        at.push(k.mid + k.turn * p);
                        n.push(k.turn * if up.dot(way) < 0.0 { -up } else { up });
                    }
                    c.resize(at.len(), v(0.86, 0.90, 0.95));
                    part.add(&at, &n, &c[..at.len()], corners.iter().copied(), |_| Stuff::Solid { rough: 0.95, coat: 0.2 });
                }
                part
            })
            .collect();
        s.scene.reserve(t_total);
        for part in &mut parts {
            s.scene.append_tris_from(part);
        }
    }
}

fn smooth_step(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Where both hands are, those at x above 0 at rest first, and how far each has to give way so that it passes before
/// a camera in the helmet, given as its place and the way it looks: a fall flings an arm across the face, as near as
/// 10 cm, and the camera would look out of the glove.
fn off_the_lens(who: &Who, skin: &[[f32; 3]], now: &Skiing, lens: Option<(Vec3, Vec3)>) -> [(Vec3, Vec3); 2] {
    let rest = &who.one.person.body.rest_positions;
    [1.0f32, -1.0].map(|side| {
        let own = who.kit.hand_v2.iter().map(|i| *i as usize).filter(|i| rest[*i][0] * side > 0.0);
        let near = own.map(|i| Vec3::from(skin[i])).fold((Vec3::ZERO, 0.0), |(p, n), q| (p + q, n + 1.0));
        let glove = near.0 / near.1;
        // The fist, not the middle of glove and cuff.
        let hand = now.poles.iter().map(|p| p.top + (p.tip - p.top).normalize_or(Vec3::NEG_Y) * 0.06).min_by(|a, b| a.distance(glove).total_cmp(&b.distance(glove))).unwrap_or(glove);
        let by = lens.map_or(Vec3::ZERO, |(eye, look)| {
            let off = hand - eye;
            // One behind it is out of the picture anyway.
            let much = smooth_step((0.25 - off.length()) / 0.07) * smooth_step((off.dot(look) + 0.02) / 0.06);
            ((off + look * 0.10).normalize_or(look) * 0.22 - off) * much
        });
        (hand, by)
    })
}

/// Puts a point of a sleeve under the cuff of a glove, given as its points and the ways out of it: all the way where
/// the cuff lies over it, and less and less in the 3.5 cm above.
fn tuck_in(p: &mut Vec3, cuffs: &[(Vec3, Vec3)]) {
    let Some((at, out)) = cuffs.iter().min_by(|a, b| a.0.distance_squared(*p).total_cmp(&b.0.distance_squared(*p))) else { return };
    let off = *p - *at;
    let high = off.dot(*out);
    let beside = (off - *out * high).length();
    // What is further away is the jacket's body, that the arm lies along.
    let much = smooth_step((0.035 - beside) / 0.02) * smooth_step((0.060 - high) / 0.015);
    if high > -0.003 {
        *p -= *out * ((high + 0.003) * much);
    }
}

/// Somebody on their skis, with all they wear.
fn person(s: &mut Set, run: &Run, rider: &Rider, who: &mut Who, fine: bool, lens: Option<(Vec3, Vec3)>) {
    use rayon::prelude::*;
    let prof = std::env::var("FP_GPU_PROFILE").ok().as_deref() == Some("1");
    let t_p0 = std::time::Instant::now();
    let tri_start = s.scene_len();
    let now = &rider.now;
    let size = who.me.build().size;
    let feet = boots(now, &who.me, size);
    let mut skin = who.last_skin.clone().unwrap_or_else(|| who.one.person.pose(&who.pose).unwrap());
    // Gloves: exact hand-only 2-ring normals and padding (bit-identical to full-body pass).
    let clear = off_the_lens(who, &skin, now, lens);
    let cuffs: Vec<(Vec3, Vec3)> = {
        let kit = &who.kit;
        let rest = &who.one.person.body.rest_positions;
        let at2: Vec<Vec3> = kit.hand_v2.iter().map(|&i| Vec3::from(skin[i as usize]) + clear[usize::from(rest[i as usize][0] < 0.0)].1).collect();
        let out2 = foreplay_drape::trim::normals(&at2, &kit.hand_adj2_local);
        let glove: Vec<Vec3> = kit.hand_v1_in_v2.iter().zip(&kit.hand_padded).map(|(&j, &by)| at2[j] + out2[j] * by).collect();
        let glove_n = foreplay_drape::trim::normals(&glove, &kit.hand_adj1_local);
        let dye: Vec<Vec3> = glove.iter().map(|p| v(0.030, 0.031, 0.036) * (0.8 + 0.4 * noise(*p * 260.0))).collect();
        s.scene.add(&glove, &glove_n, &dye, kit.hand_tris_local.iter().copied(), |_| Stuff::Solid { rough: 0.6, coat: 0.6 });
        glove.iter().zip(&glove_n).zip(&kit.hand_padded).filter(|(_, by)| **by > 0.0075).map(|((p, n), _)| (*p, *n)).collect()
    };
    let t_gloves = t_p0.elapsed().as_secs_f64() * 1e3;
    let tri_gloves = s.scene_len() - tri_start;

    let t_cl0 = std::time::Instant::now();
    let mut worn = vec![];
    if let Some((clothes, put)) = &mut who.clothes {
        let put = *put;
        if fine && !clothes.is_fine() {
            let thick = booted(&skin, &feet, size, 0.088 * size, 1.0);
            clothes.finer(&put.inside(&thick));
        }
        let mut near = put.inside(&skin);
        worn = clothes.draw(&who.one.person, &who.pose, &mut near);
        worn.iter_mut().flat_map(|c| &mut c.at).for_each(|p| *p = put.outside(*p));
        // A sleeve goes into the cuff of the glove, however it bunches above it.
        let [jacket, trousers, ..] = who.kit.look.wear.map(Vec3::from);
        for c in worn.iter_mut().filter(|c| c.colour.distance(jacket) <= c.colour.distance(trousers)) {
            c.at.par_iter_mut().for_each(|p| {
                let from = *p;
                for (hand, by) in &clear {
                    *p += *by * smooth_step((0.30 - from.distance(*hand)) / 0.18);
                }
                tuck_in(p, &cuffs);
            });
        }
        skin = near.iter().map(|p| put.outside(Vec3::from(*p)).to_array()).collect();
    }
    let t_cloth_draw = t_cl0.elapsed().as_secs_f64() * 1e3;
    let t_boot0 = std::time::Instant::now();
    // Feet are inside the boots.
    let mut skin = booted(&skin, &feet, size, 0.030, 1.0);
    for p in &mut skin {
        for (at, turn, _) in &feet {
            let q = turn.inverse() * (Vec3::from(*p) - *at);
            if q.y < 0.17 * size && q.x.abs() < 0.09 && q.z > -0.16 && q.z < 0.26 {
                *p = (*at + *turn * v(0.0, STACK + 0.06, 0.0)).to_array();
            }
        }
    }
    let t_booted = t_boot0.elapsed().as_secs_f64() * 1e3;
    let eyes_view = std::env::var("VIEW").is_ok_and(|v| v == "eyes");
    let mut t_hair_fall = 0.0;
    let mut t_draws = 0.0;
    let mut t_body = 0.0;
    let mut t_hair = 0.0;
    let mut tri_body = 0usize;
    let mut tri_hair = 0usize;
    let mut hair_stand_tris = 0usize;
    if who.clothes.is_some() {
        let (at, turn) = who.me.skull();
        let (mid, _) = who.kit.crown(&who.me);
        let down = turn.inverse() * Vec3::NEG_Y;
        let reuse_hair = !eyes_view && who.hair_cache.as_ref().is_some_and(|(d, _)| d.angle_between(down) < 0.05);
        if !reuse_hair {
            let t_hf0 = std::time::Instant::now();
            who.one.let_hair_fall(turn);
            t_hair_fall = t_hf0.elapsed().as_secs_f64() * 1e3;
        }
        let t_d0 = std::time::Instant::now();
        let draws = who.one.draws(&skin, at, turn, Mat4::IDENTITY);
        t_draws = t_d0.elapsed().as_secs_f64() * 1e3;
        let t_b0 = std::time::Instant::now();
        let tri_b_start = s.scene_len();
        // Body draw (`draws[0]`): skip transforming vertices under clothes without cloning `draws[0].mesh`.
        {
            let d0 = &draws[0];
            assert_eq!(d0.mesh.vertices.len(), who.kit.under.len(), "another skin");
            let vis_idx_owned: Vec<u32>;
            let vis_idx: &[u32] = if d0.mesh.indices.len() == who.kit.full_skin_indices_len {
                &who.kit.visible_skin_indices
            } else {
                vis_idx_owned = d0
                    .mesh
                    .indices
                    .chunks_exact(3)
                    .filter(|t| !t.iter().all(|i| who.kit.under.get(*i as usize).is_some_and(|u| *u)))
                    .flatten()
                    .copied()
                    .collect();
                &vis_idx_owned
            };
            let vs = &d0.mesh.vertices;
            let mut used = vec![false; vs.len()];
            for &idx in vis_idx {
                used[idx as usize] = true;
            }
            let mut v_at = vec![Vec3::ZERO; vs.len()];
            let mut v_n = vec![Vec3::Y; vs.len()];
            let mut v_c = vec![Vec3::ZERO; vs.len()];
            let mut v_st = vec![Stuff::Skin; vs.len()];
            let model = d0.model;
            v_at.par_iter_mut()
                .zip(v_n.par_iter_mut())
                .zip(v_c.par_iter_mut())
                .zip(v_st.par_iter_mut())
                .enumerate()
                .for_each(|(i, (((a, no), co), st))| {
                    if used[i] {
                        let vtx = &vs[i];
                        let (col, stuff) = set::colour(vtx);
                        *a = model.transform_point3(vtx.pos.into());
                        *no = model.transform_vector3(vtx.normal.into()).normalize_or(Vec3::Y);
                        *co = col;
                        *st = stuff;
                    }
                });
            s.scene.add_indexed_par(&v_at, &v_n, &v_c, vis_idx, |i| v_st[i as usize]);
        }
        // Face draw (`draws[1]`): rigid skull-attached eyes/lashes/brows, cached as crown-local `Stand`.
        {
            let d1 = &draws[1];
            let face_hit = !eyes_view
                && who
                    .face_cache
                    .as_ref()
                    .is_some_and(|(w, _)| w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, &d1.mesh)));
            if let Some((_, cached)) = who.face_cache.as_ref().filter(|_| face_hit) {
                if cached.len() > 0 {
                    s.scene.stands.push(Stand { of: cached.clone(), at: mid, turn, size: 1.0 });
                }
            } else if eyes_view {
                s.person(&draws[1..2]);
            } else {
                let mut sub = Set { scene: Scene::default() };
                sub.person(&draws[1..2]);
                let inv_turn = turn.inverse();
                sub.scene.place(0, inv_turn * -mid, inv_turn);
                sub.scene.ready();
                let arc = Arc::new(sub.scene);
                who.face_cache = Some((Arc::downgrade(&d1.mesh), arc.clone()));
                if arc.len() > 0 {
                    s.scene.stands.push(Stand { of: arc, at: mid, turn, size: 1.0 });
                }
            }
        }
        tri_body = s.scene_len() - tri_b_start;
        t_body = t_b0.elapsed().as_secs_f64() * 1e3;
        let t_h0 = std::time::Instant::now();
        let tri_h_start = s.scene_len();
        // Hair draw (`draws[2]`): cull triangles strictly enclosed inside the opaque helmet shell and
        // cache as a crown-local `Stand` while head tilt relative to gravity stays within 0.05 rad.
        if let Some((_, cached)) = who.hair_cache.as_ref().filter(|_| reuse_hair) {
            hair_stand_tris = cached.len();
            if hair_stand_tris > 0 {
                s.scene.stands.push(Stand { of: cached.clone(), at: mid, turn, size: 1.0 });
            }
        } else {
            let d2 = &draws[2];
            let vs = &d2.mesh.vertices;
            let indices = &d2.mesh.indices;
            if !vs.is_empty() && indices.len() >= 3 {
                let model = d2.model;
                let back = model.inverse();
                let inv_turn = turn.inverse();
                let head = who.kit.head;
                let mut h_at = vec![Vec3::ZERO; vs.len()];
                let mut h_n = vec![Vec3::Y; vs.len()];
                let mut h_c = vec![Vec3::ZERO; vs.len()];
                let mut h_st = vec![Stuff::Skin; vs.len()];
                let mut inside_helmet = vec![false; vs.len()];
                h_at.par_iter_mut()
                    .zip(h_n.par_iter_mut())
                    .zip(h_c.par_iter_mut())
                    .zip(h_st.par_iter_mut())
                    .zip(inside_helmet.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, ((((a, no), co), st), inh))| {
                        let vtx = &vs[i];
                        let world = model.transform_point3(vtx.pos.into());
                        let p = inv_turn * (world - mid);
                        let way = p.normalize_or(Vec3::Y);
                        let round = way.x.atan2(way.z);
                        let elev = way.y.asin();
                        let rim = head.rim(round);
                        let pos_local = if elev > rim - 0.10 {
                            let most = head.shell(way, 0.002).length();
                            if p.length() > most {
                                back.transform_point3(mid + turn * (way * most))
                            } else {
                                Vec3::from(vtx.pos)
                            }
                        } else {
                            Vec3::from(vtx.pos)
                        };
                        let (col, stuff) = set::colour(vtx);
                        let world_clamped = model.transform_point3(pos_local);
                        *a = world_clamped;
                        *no = model.transform_vector3(vtx.normal.into()).normalize_or(Vec3::Y);
                        *co = col;
                        *st = stuff;
                        if !eyes_view {
                            let pc = inv_turn * (world_clamped - mid);
                            let wc = pc.normalize_or(Vec3::Y);
                            let rc = wc.x.atan2(wc.z);
                            *inh = wc.y.asin() > head.rim(rc) + 0.06 && pc.length() <= head.shell(wc, 0.003).length();
                        }
                    });
                if vs.first().is_some_and(|v| v.mat != foreplay_showcase::mesh::mat::PERSON_SKIN && v.mat != foreplay_showcase::mesh::mat::GLOSS_PAINT) {
                    set::strands(&h_at, &mut h_n, &mut h_c, indices);
                }
                if eyes_view {
                    s.scene.add_indexed_par(&h_at, &h_n, &h_c, indices, |i| h_st[i as usize]);
                } else {
                    let vis_hair: Vec<u32> = indices
                        .chunks_exact(3)
                        .filter(|t| !(inside_helmet[t[0] as usize] && inside_helmet[t[1] as usize] && inside_helmet[t[2] as usize]))
                        .flatten()
                        .copied()
                        .collect();
                    let mut hair_scene = Scene::default();
                    if !vis_hair.is_empty() {
                        let mut loc_at = vec![Vec3::ZERO; vs.len()];
                        let mut loc_n = vec![Vec3::Y; vs.len()];
                        let mut used = vec![false; vs.len()];
                        for &idx in &vis_hair {
                            used[idx as usize] = true;
                        }
                        loc_at
                            .par_iter_mut()
                            .zip(loc_n.par_iter_mut())
                            .enumerate()
                            .for_each(|(i, (la, ln))| {
                                if used[i] {
                                    *la = inv_turn * (h_at[i] - mid);
                                    *ln = (inv_turn * h_n[i]).normalize_or(Vec3::Y);
                                }
                            });
                        hair_scene.add_indexed_par(&loc_at, &loc_n, &h_c, &vis_hair, |i| h_st[i as usize]);
                        hair_scene.ready();
                    }
                    let arc = Arc::new(hair_scene);
                    hair_stand_tris = arc.len();
                    who.hair_cache = Some((down, arc.clone()));
                    if hair_stand_tris > 0 {
                        s.scene.stands.push(Stand { of: arc, at: mid, turn, size: 1.0 });
                    }
                }
            }
        }
        tri_hair = s.scene_len() - tri_h_start;
        t_hair = t_h0.elapsed().as_secs_f64() * 1e3;
    } else {
        let tris = who.one.person.triangles();
        let rest = &who.one.person.body.rest_positions;
        let neck = who.kit.collar;
        let at: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let n = foreplay_drape::trim::normals(&at, tris);
        let c: Vec<Vec3> = rest.iter().map(|p| if p[1] > neck { v(0.42, 0.24, 0.16) } else { v(0.10, 0.13, 0.20) }).collect();
        s.scene.add_tris_par(&at, &n, &c, tris, |_| Stuff::Solid { rough: 0.8, coat: 0.3 });
    }
    let t_w0 = std::time::Instant::now();
    let tri_w_start = s.scene_len();
    let worn_prepped: Vec<(Vec<Vec3>, Vec<Vec3>, Stuff)> = worn
        .par_iter()
        .map(|c| {
            let n = foreplay_drape::trim::normals(&c.at, &c.tris);
            let dye: Vec<Vec3> = c.at.iter().map(|p| c.colour * (0.92 + 0.16 * noise(*p * 140.0))).collect();
            let look = Stuff::Solid { rough: c.rough.min(0.75), coat: c.coat.max(0.4) };
            (n, dye, look)
        })
        .collect();
    for (c, (n, dye, look)) in worn.iter().zip(worn_prepped) {
        s.scene.add_tris_par(&c.at, &n, &dye, &c.tris, |_| look);
    }
    let tri_worn = s.scene_len() - tri_w_start;
    let t_worn = t_w0.elapsed().as_secs_f64() * 1e3;
    let t_gear0 = std::time::Instant::now();
    let tri_g_start = s.scene_len();
    let [_, _, shell, helmet] = who.kit.look.wear.map(Vec3::from);
    let paint1: Vec3 = who.kit.look.paint[1].into();
    let ski_look = &who.kit.ski;
    let build_foot = |(at, turn, knee): (Vec3, Quat, Vec3)| {
        let mut sub = Set { scene: Scene::default() };
        // They bend with the ground: in a dip it pushes tip and tail up, and nowhere does it lie over them.
        let deep = (0.10 * rider.skier.sunk).min(0.05);
        let bow = [-1.0f32, 1.0].map(|way| {
            if rider.skier.air > 0.0 || deep > 0.004 {
                return deep;
            }
            let needs = |share: f32| {
                let p = at + turn * Vec3::Z * (way * 0.5 * share * ski_look.length);
                (run.cover.top(&run.slope, p.x, p.z) - p.y) / (share * share)
            };
            [0.45, 0.65, 0.92].map(needs).into_iter().fold(0.0, f32::max).min(0.16)
        });
        skis::ski(&mut sub, ski_look, bow);
        skis::boot(&mut sub, size, knee, shell, paint1);
        sub.scene.place(0, at, turn);
        sub.scene
    };
    let (mut left_ski, mut right_ski) = rayon::join(|| build_foot(feet[0]), || build_foot(feet[1]));
    s.scene.append_tris_from(&mut left_ski);
    s.scene.append_tris_from(&mut right_ski);
    for p in &now.poles {
        let long = p.top.distance(p.tip);
        let up = (p.top - p.tip).normalize_or(Vec3::Y);
        let side = up.cross(rider.skier.velocity.normalize_or(Vec3::Z)).normalize_or(Vec3::X);
        let turn = Quat::from_mat3(&Mat3::from_cols(side, up, side.cross(up)));
        if eyes_view {
            let first = s.scene_len();
            skis::pole(s, long, who.kit.look.paint[1].into());
            let grip = p.top - up * 0.06;
            let by = clear.iter().min_by(|a, b| a.0.distance(grip).total_cmp(&b.0.distance(grip))).map_or(Vec3::ZERO, |c| c.1);
            s.scene.place(first, p.top + by, turn);
        } else {
            let of = who.kit.pole_scene(long);
            s.scene.stands.push(Stand { of, at: p.top, turn, size: 1.0 });
        }
    }
    let (mid, turn) = who.kit.crown(&who.me);
    if eyes_view {
        let first = s.scene_len();
        skis::helmet(s, &who.kit.head, helmet, who.kit.look.paint[1].into());
        skis::goggles(s, &who.kit.head, who.kit.look.lens.map(Vec3::from), v(0.022, 0.022, 0.026));
        s.scene.place(first, mid, turn);
        // The camera sits on this head, so it is left out, and the collar round it. Hands and sleeves stay whole, also
        // where a fall throws them before the face.
        let from = mid - turn * v(0.0, 0.04, -0.02);
        let close = |p: Vec3| p.distance_squared(from) < 0.20 * 0.20;
        s.scene.leave_out(first..usize::MAX, close);
        s.scene.leave_out(tri_w_start..tri_g_start, |p| {
            let off = turn.inverse() * (p - from);
            close(p) && off.y < -0.02 && off.with_y(0.0).length() < 0.13
        });
        s.scene.leave_out(tri_start + tri_gloves..tri_w_start, close);
    } else {
        let of = who.kit.head_gear_scene();
        s.scene.stands.push(Stand { of, at: mid, turn, size: 1.0 });
    }
    if prof {
        let tri_gear = s.scene_len() - tri_g_start;
        let t_gear = t_gear0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "  [person_profile] gloves={t_gloves:.1}ms({tri_gloves}) cloth_draw={t_cloth_draw:.1}ms booted={t_booted:.1}ms hair_fall={t_hair_fall:.1}ms draws={t_draws:.1}ms body={t_body:.1}ms({tri_body}) hair={t_hair:.1}ms({tri_hair},stand={hair_stand_tris}) worn={t_worn:.1}ms({tri_worn}) gear={t_gear:.1}ms({tri_gear}) total_tris={}",
            s.scene_len() - tri_start
        );
    }
}

/// Snow that falls, `rate` mm of water an hour. How many and how big: Gunn and Marshall 1958; how heavy a flake
/// of a size and how fast it falls: Locatelli and Hobbs 1974, dendrites that hold together. Those too far off
/// to be seen one by one are left to the air. The wind is a guess.
fn snowfall(s: &mut Set, camera: &Camera, rate: f32, t: f32) {
    const BOX: f32 = 16.0;
    // Melted diameters in mm, a cubic metre at a time.
    let (most, falls) = (3.8e3 * rate.powf(-0.87), 2.55 * rate.powf(-0.48));
    const SMALL: f32 = 0.35;
    let count = (most / falls * (-falls * SMALL).exp() * BOX.powi(3)) as usize;
    let ahead = (camera.target - camera.eye).normalize();
    let roll = |i: usize, k: u32| {
        let mut x = (i as u32).wrapping_mul(0x9E37_79B9) ^ k.wrapping_mul(0x85EB_CA6B);
        x = (x ^ (x >> 15)).wrapping_mul(0x2C1B_3C6D);
        x = (x ^ (x >> 12)).wrapping_mul(0x297A_2D39);
        ((x ^ (x >> 15)) >> 8) as f32 / 16_777_216.0
    };
    let (mut at, mut n, mut c, mut tris) = (vec![], vec![], vec![], vec![]);
    for i in 0..count {
        let melted = SMALL - (1.0 - roll(i, 0)).max(1e-6).ln() / falls;
        let mass = std::f32::consts::FRAC_PI_6 * melted.powi(3);
        let wide = (mass / 0.037).powf(1.0 / 1.9).min(14.0);
        let down = 0.8 * wide.powf(0.16);
        let sway = 0.05 * v((t * 2.1 + i as f32).sin(), 0.0, (t * 1.7 + i as f32 * 2.3).cos());
        let p = v(roll(i, 1), roll(i, 2), roll(i, 3)) * BOX + v(0.7, -down, 0.4) * t + sway;
        let low = camera.eye - BOX * 0.5;
        let p = low + (p - low).rem_euclid(Vec3::splat(BOX));
        let far = (p - camera.eye).dot(ahead);
        if !(0.4..8.0).contains(&far) || (p - camera.eye).normalize().dot(ahead) < 0.6 {
            continue;
        }
        // Stars that caught in each other, each its own way.
        let r = wide * 0.5e-3;
        let turn = Quat::from_rotation_y(roll(i, 4) * TAU + t * 2.0) * Quat::from_rotation_x(roll(i, 5) * TAU + t * 1.3);
        for k in 0..3 {
            let own = turn * Quat::from_rotation_z(k as f32 * 1.1) * Quat::from_rotation_x(k as f32 * 2.0 + roll(i, 6 + k));
            let mid = p + own * v(0.4 * r * roll(i, 9 + k), 0.0, 0.0);
            for a in 0..3 {
                let a = a as f32 * TAU / 6.0;
                let (x, y) = (own * v(a.cos(), a.sin(), 0.0), own * v(-a.sin(), a.cos(), 0.0));
                let b = at.len() as u32;
                at.extend([mid - x * r * 0.8 - y * r * 0.12, mid - x * r * 0.8 + y * r * 0.12, mid + x * r * 0.8 + y * r * 0.12, mid + x * r * 0.8 - y * r * 0.12]);
                n.extend([own * Vec3::Z; 4]);
                c.extend([v(0.90, 0.92, 0.95); 4]);
                tris.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
            }
        }
    }
    eprintln!("{} flakes in sight", at.len() / 36);
    if !at.is_empty() {
        s.scene.add(&at, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.95, coat: 0.1 });
    }
}

#[allow(clippy::too_many_arguments)]
fn picture(run: &Run, crew: &mut [Who], (camera, up): (&Camera, Vec3), (w, h, rays): (usize, usize, u32), fine: bool, forest_views: &[(Vec3, Vec3)], still_cache: &mut Option<StillCache>, snow_look_cache: &mut SnowLookCache, snow_bvh_cache: &mut SnowBvhCache, haze_reuse: &mut HazeReuse) -> Vec<u8> {
    let use_snow_height = std::env::var("FP_SNOW_HEIGHT").map_or(true, |v| v != "0");
    let use_still_bvh = std::env::var("FP_STILL_BVH").map_or(true, |v| v != "0");
    let use_merge_guides = std::env::var("FP_MERGE_GUIDES").map_or(true, |v| v != "0");
    let use_snow_look_cache = std::env::var("FP_SNOW_LOOK_CACHE").map_or(true, |v| v != "0");
    let use_snow_par = std::env::var("FP_SNOW_PAR").map_or(true, |v| v != "0");
    let use_snow_sss_lut = std::env::var("FP_SNOW_SSS_LUT").map_or(true, |v| v != "0");
    let use_bvh_cache = std::env::var("FP_BVH_CACHE").map_or(true, |v| v != "0");
    let use_fast_bvh = std::env::var("FP_FAST_BVH").map_or(true, |v| v != "0");
    let use_fast_shade = std::env::var("FP_FAST_SHADE").map_or(true, |v| v != "0");
    let use_gpu_trace = std::env::var("FP_GPU_TRACE").map_or(false, |v| v != "0");
    let gpu_rt_only = use_gpu_trace
        && use_merge_guides
        && use_snow_sss_lut
        && std::env::var("SKY").is_err()
        && photo::gpu_rt_available();
    let t_picture = std::time::Instant::now();
    let mut s = Set { scene: Scene::default() };
    s.scene.up = Some(up);
    let t_actors = std::time::Instant::now();
    let lens = std::env::var("VIEW").is_ok_and(|v| v == "eyes").then(|| (camera.eye, (camera.target - camera.eye).normalize_or(Vec3::Z)));
    for (who, rider) in crew.iter_mut().zip(run.riders()) {
        person(&mut s, run, rider, who, fine, lens);
    }
    let person_ms = t_actors.elapsed().as_secs_f64() * 1e3;
    let t_elk = std::time::Instant::now();
    if let Some(herd) = &run.herd {
        elk(&mut s, herd, camera.eye, fine);
    }
    let elk_ms = t_elk.elapsed().as_secs_f64() * 1e3;
    let clock = std::time::Instant::now();
    s.scene.height = snow_with_mode(
        &mut s,
        run,
        if std::env::var("AT_HERD").is_ok() || std::env::var("OVER").is_ok() { camera.target } else { run.rider.skier.at },
        use_snow_height && !gpu_rt_only,
        use_snow_look_cache.then_some(snow_look_cache),
        (use_bvh_cache && !matches!(run.slope, Place::Towers(_))).then_some(snow_bvh_cache),
        use_snow_par,
        gpu_rt_only,
    );
    let (look_hits, look_total) = if use_snow_look_cache { (snow_look_cache.last_hits, snow_look_cache.last_total) } else { (0, 0) };
    let (tile_rebuilt, tile_total, tile_bvh_ms) = if use_bvh_cache && !matches!(run.slope, Place::Towers(_)) {
        (snow_bvh_cache.last_rebuilt, snow_bvh_cache.last_total, snow_bvh_cache.last_bvh_ms)
    } else {
        (0, 0, 0.0)
    };
    if let Place::Towers(t) = &run.slope {
        let limbs = if run.rider.tumble.is_some() { run.rider.limbs() } else { vec![] };
        towers::body(&mut s, run, t, &limbs, camera.eye);
    }
    let snow_ms = (clock.elapsed().as_secs_f64() * 1e3 - tile_bvh_ms).max(0.0);
    eprintln!("snow {:.1?}", clock.elapsed());
    let t_misc = std::time::Instant::now();
    if let Some(slab) = &run.slab {
        slabs::blocks(&mut s, run, slab);
    }
    flying(&mut s, run, run.rider.skier.at, camera.eye, haze_reuse);
    let flying_ms = t_misc.elapsed().as_secs_f64() * 1e3;
    let t_still = std::time::Instant::now();
    let ahead = (camera.target - camera.eye).normalize();
    let cache_forest = !forest_views.is_empty();
    let mut static_ms = 0.0;
    let mut trees_ms = 0.0;
    if use_still_bvh {
        if still_cache.is_none() {
            let mut st = Set { scene: Scene::default() };
            run.logs.iter().for_each(|l| trails::log(&mut st, l));
            walls(&mut st, run);
            stands(&mut st, run);
            if let Place::Slope(slope) = &run.slope {
                crag(&mut st, slope);
            }
            if cache_forest {
                forest(&mut st, run, forest_views);
            }
            st.scene.ready();
            *still_cache = Some(StillCache {
                scene: Arc::new(st.scene),
                has_forest: cache_forest,
            });
            static_ms = t_still.elapsed().as_secs_f64() * 1e3;
        }
        let cache = still_cache.as_ref().unwrap();
        s.scene.still = Some(cache.scene.clone());
        if !cache.has_forest {
            let t_trees = std::time::Instant::now();
            forest(&mut s, run, &[(camera.eye, ahead)]);
            trees_ms = t_trees.elapsed().as_secs_f64() * 1e3;
        }
    } else {
        run.logs.iter().for_each(|l| trails::log(&mut s, l));
        walls(&mut s, run);
        stands(&mut s, run);
        if let Place::Slope(slope) = &run.slope {
            crag(&mut s, slope);
        }
        static_ms = t_still.elapsed().as_secs_f64() * 1e3;
        let t_trees = std::time::Instant::now();
        forest(&mut s, run, &[(camera.eye, ahead)]);
        trees_ms = t_trees.elapsed().as_secs_f64() * 1e3;
    }
    eprintln!("and all that flies {:.1?}", clock.elapsed());
    s.scene.sky = [v(0.62, 0.74, 0.92), v(0.10, 0.24, 0.62)];
    let sun = Quat::from_rotation_y(num("SUN", -52.0).to_radians()) * if run.stage.is_some() { run.seen } else { camera.eye - camera.target }.with_y(0.0).normalize() + Vec3::Y * num("HIGH", 0.65);
    s.scene.sun = Some((sun.normalize(), v(4.6, 4.1, 3.5), 0.01));
    // `FALLING=2`: under clouds, that many millimetres of water an hour.
    let falling = num("FALLING", 0.0);
    if falling > 0.0 {
        s.scene.sun = None;
        // Clouds let most light through overhead.
        s.scene.sky = [v(0.66, 0.70, 0.76), v(1.42, 1.48, 1.56)];
        // One sees half a kilometre at 2 mm/h.
        s.scene.air = 3.9 / 500.0 * falling / 2.0;
        snowfall(&mut s, camera, falling, run.time);
    }
    let clock = std::time::Instant::now();
    s.scene.dot = 2.0 * (camera.fov * 0.5).tan() / h as f32;
    if gpu_rt_only {
        s.scene.ready_gpu_only();
    } else {
        s.scene.ready();
    }
    let bvh_ms = clock.elapsed().as_secs_f64() * 1e3 + tile_bvh_ms;
    eprintln!("{} triangles sorted {:.1?} (+{} layers)", s.scene.total_len(), clock.elapsed(), s.scene.layer_count());
    if std::env::var("SKY").is_ok() {
        // `SKY=1`: which way one sees out from here, for `LIGHT_AT`.
        let ways: Vec<Vec3> = (0..20000).map(|k| { let (y, a) = (1.0 - 2.0 * (k as f32 + 0.5) / 20000.0, k as f32 * 2.399_963); v((1.0 - y * y).sqrt() * a.cos(), y, (1.0 - y * y).sqrt() * a.sin()) }).collect();
        let out: Vec<Vec3> = ways.into_iter().filter(|w| s.scene.far(camera.eye + *w * 0.12, *w) > 80.0).collect();
        let mean = out.iter().sum::<Vec3>().normalize_or_zero();
        let off = out.iter().map(|w| w.angle_between(mean)).sum::<f32>() / out.len().max(1) as f32;
        eprintln!("sky {} of 20000, towards {mean:.2}, {:.0} degrees about it; the camera at {:.2} looks {:.2}", out.len(), off.to_degrees(), camera.eye, (camera.target - camera.eye).normalize());
    }
    // A camera on a helmet sees to its light by itself, as far as it can.
    let light = if std::env::var("VIEW").is_ok_and(|v| v != "out") { settle(s.scene.meters(camera, num("GREY", 0.4)).clamp(num("LIGHT", 0.42), num("MOST", 8.0))) } else { num("LIGHT", 0.42) };
    eprintln!("light {light:.2}");
    let _ = photo::take_stats();
    // Beside the picture, what a denoiser wants to know: colours and ways out.
    if let Ok(to) = std::env::var("GUIDES") {
        // `RAW=1`: the light itself too, for dark places.
        s.scene.raw = std::env::var("RAW").ok().map(|_| format!("{to}.f"));
        // `MORE=6`: so many times the rays among needles. In the shade a denoiser smears them otherwise.
        let more = num("MORE", 1.0) as u32;
        let (out, guides_ms, trace_ms) = if use_merge_guides {
            let t_tr = std::time::Instant::now();
            let (out, [c, n]) = s.scene.photograph_with_guides(camera, w, h, rays, more, light);
            let trace_ms = t_tr.elapsed().as_secs_f64() * 1e3;
            for (name, g) in [("c", c), ("n", n)] {
                std::fs::write(format!("{to}.{name}"), g).expect("guides");
            }
            (out, 0.0, trace_ms)
        } else {
            let t_g = std::time::Instant::now();
            let [c, n, many] = s.scene.guides(camera, w, h);
            let guides_ms = t_g.elapsed().as_secs_f64() * 1e3;
            for (name, g) in [("c", c), ("n", n)] {
                std::fs::write(format!("{to}.{name}"), g).expect("guides");
            }
            eprintln!("and guides {:.1?}", clock.elapsed());
            let t_tr = std::time::Instant::now();
            let out = s.scene.photograph_with(camera, w, h, |x, y| if many[y * w + x] > 0 { rays * more } else { rays }, light);
            let trace_ms = t_tr.elapsed().as_secs_f64() * 1e3;
            (out, guides_ms, trace_ms)
        };
        let st = photo::take_stats();
        let gt = photo::take_gpu_timing();
        let total_ms = t_picture.elapsed().as_secs_f64() * 1e3;
        let gpu_tag = if gt.used {
            format!(
                " gpu_up={:.1}ms gpu_run={:.1}ms gpu_rb={:.1}ms gpu_dirty={}/{} gpu_blas={}",
                gt.upload_ms, gt.dispatch_ms, gt.readback_ms, gt.dirty_layers, gt.total_layers, gt.blas_uploads
            )
        } else {
            String::new()
        };
        eprintln!(
            "[phase] snow_h={} still_bvh={} merge_guides={} snow_cache={} snow_par={} sss_lut={} bvh_cache={} fast_bvh={} fast_shade={} gpu_trace={} bvh_tiles={tile_rebuilt}/{tile_total} look_hits={look_hits}/{look_total} person={person_ms:.1}ms elk={elk_ms:.1}ms snow={snow_ms:.1}ms flying={flying_ms:.1}ms static={static_ms:.1}ms trees={trees_ms:.1}ms bvh={bvh_ms:.1}ms guides={guides_ms:.1}ms trace={trace_ms:.1}ms{gpu_tag} total={total_ms:.1}ms | rays primary={} guides={} snow_walk={} sss_hits={} skip_h={} bvh_hits={} shadow={}",
            u8::from(use_snow_height),
            u8::from(use_still_bvh),
            u8::from(use_merge_guides),
            u8::from(use_snow_look_cache),
            u8::from(use_snow_par),
            u8::from(use_snow_sss_lut),
            u8::from(use_bvh_cache),
            u8::from(use_fast_bvh),
            u8::from(use_fast_shade),
            u8::from(use_gpu_trace),
            st.primary,
            st.guides,
            st.snow_walk,
            st.snow_sss_lut,
            st.snow_walk_skip_height,
            st.bvh_hits,
            st.shadow,
        );
        if let Some(mut hz) = s.scene.haze.take() {
            let hz = match hz.inner.take() {
                Some(inner) => *inner,
                None => hz,
            };
            haze_reuse.thick = hz.thick;
            haze_reuse.blocks = hz.blocks;
        }
        return out;
    }
    let t_tr = std::time::Instant::now();
    let out = s.scene.photograph(camera, w, h, rays, light);
    let trace_ms = t_tr.elapsed().as_secs_f64() * 1e3;
    if let Some(mut hz) = s.scene.haze.take() {
        let hz = match hz.inner.take() {
            Some(inner) => *inner,
            None => hz,
        };
        haze_reuse.thick = hz.thick;
        haze_reuse.blocks = hz.blocks;
    }
    let st = photo::take_stats();
    let gt = photo::take_gpu_timing();
    let total_ms = t_picture.elapsed().as_secs_f64() * 1e3;
    let gpu_tag = if gt.used {
        format!(
            " gpu_up={:.1}ms gpu_run={:.1}ms gpu_rb={:.1}ms gpu_dirty={}/{} gpu_blas={}",
            gt.upload_ms, gt.dispatch_ms, gt.readback_ms, gt.dirty_layers, gt.total_layers, gt.blas_uploads
        )
    } else {
        String::new()
    };
    eprintln!(
        "[phase] snow_h={} still_bvh={} merge_guides={} snow_cache={} snow_par={} sss_lut={} bvh_cache={} fast_bvh={} fast_shade={} gpu_trace={} bvh_tiles={tile_rebuilt}/{tile_total} look_hits={look_hits}/{look_total} person={person_ms:.1}ms elk={elk_ms:.1}ms snow={snow_ms:.1}ms flying={flying_ms:.1}ms static={static_ms:.1}ms trees={trees_ms:.1}ms bvh={bvh_ms:.1}ms guides=0.0ms trace={trace_ms:.1}ms{gpu_tag} total={total_ms:.1}ms | rays primary={} guides={} snow_walk={} sss_hits={} skip_h={} bvh_hits={} shadow={}",
        u8::from(use_snow_height),
        u8::from(use_still_bvh),
        u8::from(use_merge_guides),
        u8::from(use_snow_look_cache),
        u8::from(use_snow_par),
        u8::from(use_snow_sss_lut),
        u8::from(use_bvh_cache),
        u8::from(use_fast_bvh),
        u8::from(use_fast_shade),
        u8::from(use_gpu_trace),
        st.primary,
        st.guides,
        st.snow_walk,
        st.snow_sss_lut,
        st.snow_walk_skip_height,
        st.bvh_hits,
        st.shadow,
    );
    out
}

/// A camera's meter does not leap: with every picture of a film it goes a
/// quarter of the way to the light it now finds. `METER=0.82` goes on from there, for a film that was stopped (each
/// picture's log says its light).
fn settle(found: f32) -> f32 {
    static LAST: std::sync::Mutex<Option<f32>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().expect("one picture at a time");
    let before = last.or_else(|| std::env::var("METER").ok().and_then(|m| m.parse().ok()));
    let light = before.map_or(found, |was: f32| was * (found / was).powf(0.25));
    *last = Some(light);
    light
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snow_look_cache_is_bit_exact_and_detects_every_field_change() {
        let mut cache = SnowLookCache::default();
        cache.prepare(2);
        let p = Vec3::new(1.25, -0.4, 3.75);
        let (px, rho, broken, groomed) = (0.04, 420.0, 0.2, 0.8);
        let expected = |p: Vec3, px: f32, rho: f32, broken: f32, groomed: f32| {
            matsynth::snow::look(&matsynth::snow::At {
                p: p.into(),
                px,
                rho,
                broken,
                groomed,
                ..matsynth::snow::At::powder()
            })
            .height
        };

        let mut hits = 0;
        let h0 = cache.get_or_compute(0, p, px, rho, broken, groomed, &mut hits);
        let h1 = cache.get_or_compute(1, p + Vec3::X, px, rho, broken, groomed, &mut hits);
        cache.valid = true;
        assert_eq!(hits, 0);
        assert_eq!(h0.to_bits(), expected(p, px, rho, broken, groomed).to_bits());
        assert_eq!(h1.to_bits(), expected(p + Vec3::X, px, rho, broken, groomed).to_bits());

        // Warm hit.
        let h0_hit = cache.get_or_compute(0, p, px, rho, broken, groomed, &mut hits);
        assert_eq!(hits, 1);
        assert_eq!(h0_hit.to_bits(), h0.to_bits());

        // Mutating any single input must miss and match uncached bit-for-bit.
        let cases = [
            (p + Vec3::Y * 1e-4, px, rho, broken, groomed),
            (p, px + 1e-4, rho, broken, groomed),
            (p, px, rho + 0.5, broken, groomed),
            (p, px, rho, broken + 0.05, groomed),
            (p, px, rho, broken, groomed - 0.05),
        ];
        for (cp, cpx, crho, cbroken, cgroomed) in cases {
            let prev = hits;
            let got = cache.get_or_compute(0, cp, cpx, crho, cbroken, cgroomed, &mut hits);
            assert_eq!(hits, prev, "expected cache miss on mutated input");
            assert_eq!(got.to_bits(), expected(cp, cpx, crho, cbroken, cgroomed).to_bits());
        }

        // Resizing invalidates cache cleanly.
        cache.prepare(4);
        assert!(!cache.valid);
    }

    #[test]
    fn snow_par_matches_sequential_bit_for_bit() {
        let crew = vec![Who::new(&LOOKS[1], Skis::PISTE)];
        let mut run = Run::new("carve", &crew);
        run.stage = Some([[0.0, 2.0], [3.0, 3.0]]);
        let near = Vec3::new(0.0, 0.0, 2.0);
        // Step a few ticks so tracks appear inside the stage.
        for i in 0..8 {
            run.step(i as f32 * DT);
        }

        let mut cache_seq = SnowLookCache::default();
        let mut cache_par = SnowLookCache::default();

        // Compare cold frame 0, then warm frame 1 after stepping physics (partial dirty rows).
        for frame in 0..2 {
            if frame == 1 {
                for i in 8..14 {
                    run.step(i as f32 * DT);
                }
            }
            let mut s_seq = Set { scene: Scene::default() };
            let mut s_par = Set { scene: Scene::default() };
            let h_seq = snow_with_mode(&mut s_seq, &run, near, true, Some(&mut cache_seq), None, false, false).expect("seq height");
            let h_par = snow_with_mode(&mut s_par, &run, near, true, Some(&mut cache_par), None, true, false).expect("par height");

            assert_eq!(cache_seq.last_hits, cache_par.last_hits, "frame {frame}: hit count mismatch");
            assert_eq!(cache_seq.last_total, cache_par.last_total, "frame {frame}: total mismatch");
            if frame == 1 {
                assert!(
                    cache_par.last_dirty_rows < 1500,
                    "expected dirty-row cache to skip clean rows, got {}/1500",
                    cache_par.last_dirty_rows
                );
            }
            assert_eq!(s_seq.scene_len(), s_par.scene_len(), "frame {frame}: tri count mismatch");

            // Check heightfield samples bit-for-bit over a grid covering tracks and clean snow.
            for j in 0..16 {
                for i in 0..16 {
                    let x = -4.0 + i as f32 * 0.55;
                    let z = -2.0 + j as f32 * 0.55;
                    assert_eq!(
                        h_seq(x, z).map(f32::to_bits),
                        h_par(x, z).map(f32::to_bits),
                        "frame {frame}: height mismatch at ({x}, {z})"
                    );
                }
            }

            // Verify both scenes produce bit-identical pixels for a quick pinhole render.
            s_seq.scene.height = Some(h_seq);
            s_par.scene.height = Some(h_par);
            s_seq.scene.sky = [v(0.62, 0.74, 0.92), v(0.10, 0.24, 0.62)];
            s_par.scene.sky = s_seq.scene.sky;
            s_seq.scene.sun = Some((v(0.4, 0.7, 0.5).normalize(), v(4.6, 4.1, 3.5), 0.01));
            s_par.scene.sun = s_seq.scene.sun;
            s_seq.scene.dot = 0.01;
            s_par.scene.dot = 0.01;
            s_seq.scene.ready();
            s_par.scene.ready();
            let cam = Camera { eye: v(0.5, 2.5, -2.5), target: v(0.0, -0.5, 2.0), fov: 0.6, lens: 0.0 };
            let px_seq = s_seq.scene.photograph(&cam, 16, 12, 1, 0.55);
            let px_par = s_par.scene.photograph(&cam, 16, 12, 1, 0.55);
            assert_eq!(px_seq, px_par, "frame {frame}: rendered pixels differ between FP_SNOW_PAR=0 and 1");
        }
    }

    #[test]
    fn snow_bvh_cache_reuses_clean_tiles_and_matches_monolithic() {
        let crew = vec![Who::new(&LOOKS[1], Skis::PISTE)];
        let mut run = Run::new("carve", &crew);
        run.stage = Some([[0.0, 2.0], [3.0, 3.0]]);
        let near = Vec3::new(0.0, 0.0, 2.0);
        for i in 0..8 {
            run.step(i as f32 * DT);
        }

        let mut look_mono = SnowLookCache::default();
        let mut look_tile = SnowLookCache::default();
        let mut bvh_cache = SnowBvhCache::default();
        let mut prev_tiles: Vec<Arc<Scene>> = Vec::new();

        for frame in 0..2 {
            if frame == 1 {
                for i in 8..14 {
                    run.step(i as f32 * DT);
                }
            }
            let mut s_mono = Set { scene: Scene::default() };
            let mut s_tile = Set { scene: Scene::default() };
            let h_mono = snow_with_mode(&mut s_mono, &run, near, true, Some(&mut look_mono), None, true, false).expect("mono height");
            let h_tile = snow_with_mode(&mut s_tile, &run, near, true, Some(&mut look_tile), Some(&mut bvh_cache), true, false).expect("tile height");

            if frame == 0 {
                assert_eq!(bvh_cache.last_rebuilt, bvh_cache.last_total);
                prev_tiles = bvh_cache.tiles.clone();
            } else {
                let reused = prev_tiles.iter().zip(&bvh_cache.tiles).filter(|(a, b)| Arc::ptr_eq(a, b)).count();
                assert!(reused > 0, "expected clean snow tiles to be reused via Arc::ptr_eq");
                assert!(
                    bvh_cache.last_rebuilt < bvh_cache.last_total,
                    "expected fewer rebuilt tiles than total, got {}/{}",
                    bvh_cache.last_rebuilt,
                    bvh_cache.last_total
                );
            }

            s_mono.scene.height = Some(h_mono);
            s_tile.scene.height = Some(h_tile);
            s_mono.scene.sky = [v(0.62, 0.74, 0.92), v(0.10, 0.24, 0.62)];
            s_tile.scene.sky = s_mono.scene.sky;
            s_mono.scene.sun = Some((v(0.4, 0.7, 0.5).normalize(), v(4.6, 4.1, 3.5), 0.01));
            s_tile.scene.sun = s_mono.scene.sun;
            s_mono.scene.dot = 0.01;
            s_tile.scene.dot = 0.01;
            s_mono.scene.ready();
            s_tile.scene.ready();
            assert_eq!(s_mono.scene.total_len(), s_tile.scene.total_len());

            let cam = Camera { eye: v(0.5, 2.5, -2.5), target: v(0.0, -0.5, 2.0), fov: 0.6, lens: 0.0 };
            let px_mono = s_mono.scene.photograph(&cam, 16, 12, 1, 0.55);
            let px_tile = s_tile.scene.photograph(&cam, 16, 12, 1, 0.55);
            assert_eq!(px_mono, px_tile, "frame {frame}: cached tile BVH pixels differ from monolithic BVH");
        }
    }

    #[test]
    fn clothes_finer_is_idempotent_across_frames() {
        let who = Who::new(&LOOKS[0], Skis::PISTE);
        let pose = PoseSpec::default();
        let skin = who.one.person.pose(&pose).expect("pose");
        let mut clothes = Clothes::new(&who.one.person, &[("ski pants", Some(LOOKS[0].wear[1])), ("ski jacket", Some(LOOKS[0].wear[0]))], "", &pose, 0.04);
        let coarse_pts = clothes.points().len();
        assert!(!clothes.is_fine());

        clothes.finer(&skin);
        assert!(clothes.is_fine());
        let fine_pts = clothes.points().len();
        assert!(fine_pts > coarse_pts * 2, "expected first finer() to subdivide cloth: {coarse_pts} -> {fine_pts}");
        let snap: Vec<Vec3> = clothes.points().to_vec();

        // Second call across subsequent frames must be a no-op (no 16x blowup or extra cloth steps).
        clothes.finer(&skin);
        assert_eq!(clothes.points().len(), fine_pts, "second finer() must not re-subdivide");
        assert_eq!(clothes.points(), snap.as_slice(), "second finer() must not mutate settled points");
    }

    #[test]
    fn snow_dirty_row_cache_matches_sequential_multi_frame() {
        let crew = vec![Who::new(&LOOKS[0], Skis::POWDER)];
        let mut run = Run::new("powder", &crew);
        run.stage = Some([[0.0, 4.0], [4.0, 4.0]]);
        let near = Vec3::new(0.0, 0.0, 4.0);
        for i in 0..10 {
            run.step(i as f32 * DT);
        }

        let mut cache_seq = SnowLookCache::default();
        let mut cache_par = SnowLookCache::default();
        for frame in 0..3 {
            if frame > 0 {
                for i in 0..4 {
                    run.step((10 + (frame - 1) * 4 + i) as f32 * DT);
                }
            }
            let mut s_seq = Set { scene: Scene::default() };
            let mut s_par = Set { scene: Scene::default() };
            let h_seq = snow_with_mode(&mut s_seq, &run, near, true, Some(&mut cache_seq), None, false, false).expect("seq height");
            let h_par = snow_with_mode(&mut s_par, &run, near, true, Some(&mut cache_par), None, true, false).expect("par height");

            assert_eq!(cache_seq.last_hits, cache_par.last_hits, "frame {frame}: hit mismatch");
            assert_eq!(s_seq.scene_len(), s_par.scene_len(), "frame {frame}: tri count mismatch");
            if frame > 0 {
                assert!(
                    cache_par.last_dirty_rows < 1500,
                    "frame {frame}: expected incremental dirty-row skip, got {}/1500",
                    cache_par.last_dirty_rows
                );
            }
            for j in 0..12 {
                for i in 0..12 {
                    let x = -4.0 + i as f32 * 0.72;
                    let z = 0.0 + j as f32 * 0.72;
                    assert_eq!(
                        h_seq(x, z).map(f32::to_bits),
                        h_par(x, z).map(f32::to_bits),
                        "frame {frame}: height bit mismatch at ({x}, {z})"
                    );
                }
            }
        }
    }

    #[test]
    fn snow_dirty_row_cache_carve_wild_thin_snow_and_mode_switch_bit_exact() {
        let crew = vec![Who::new(&LOOKS[0], Skis::PISTE)];
        let mut run = Run::new("carve", &crew);
        // Center on the wild edge beside the groomed piste (`beyond(&slope, 18.0, 4.0) > 0 => wild == 1.0`).
        let near = Vec3::new(18.0, 0.0, 4.0);
        run.stage = Some([[near.x, near.z], [3.0, 3.0]]);
        // Carve thin dense snow (`depth ~= 0.22, rho >= 350`) on the wild side so raw `depth*(rho/200) >= 0.30`
        // while effective wild `depth*(rho_eff/200).max(1.0) = depth < 0.30` (`bare > 0.0` neighbor-gradient dependent).
        let base_col = run.cover.column(&run.slope, near.x, near.z);
        assert!(beyond(&run.slope, near.x, near.z) > 0.5, "test point must lie in wild snow outside piste");
        let cut = (base_col.depth - 0.22).max(0.0);
        let patch = Plank { x: near.x, z: near.z, along: (0.0, 1.0), half: 1.0, wide: 1.0 };
        run.cover.scrape(&run.slope, &patch, cut, 1.0, 1.0);
        run.cover.press(&run.slope, &patch, 400.0);
        let thin = run.cover.column(&run.slope, near.x, near.z);
        assert!(thin.depth > 0.05 && thin.depth < 0.29, "expected thin wild snow, got depth={}", thin.depth);
        assert!(thin.rho > 280.0, "expected dense raw rho > 280, got rho={}", thin.rho);
        assert!(thin.depth * (thin.rho / 200.0).max(1.0) >= 0.30, "test must exercise raw >= 0.30 vs wild < 0.30");

        let mut cache_seq = SnowLookCache::default();
        let mut cache_par = SnowLookCache::default();
        for frame in 0..2 {
            if frame == 1 {
                // Perturb a neighbor strip adjacent to the thin wild patch so 4-neighbor bare-rock gradient changes.
                let neighbor = Plank { x: near.x + 0.14, z: near.z, along: (0.0, 1.0), half: 0.4, wide: 0.06 };
                run.cover.lay(&run.slope, &neighbor, 12.0, 320.0);
            }
            let mut s_seq = Set { scene: Scene::default() };
            let mut s_par = Set { scene: Scene::default() };
            let _ = snow_with_mode(&mut s_seq, &run, near, true, Some(&mut cache_seq), None, false, false).expect("seq");
            let _ = snow_with_mode(&mut s_par, &run, near, true, Some(&mut cache_par), None, true, false).expect("par");

            assert_eq!(s_seq.scene_len(), s_par.scene_len(), "carve wild frame {frame}: tri count mismatch");
            assert_eq!(
                cache_par.par_grid.len(),
                1500 * 1500,
                "expected full par_grid cached"
            );
            // Bit-exact verification across every emitted triangle vertex position and normal in the sheet.
            assert_eq!(
                s_seq.scene.geometry_digest(),
                s_par.scene.geometry_digest(),
                "carve wild frame {frame}: vertex/normal bits diverged on thin wild bare-rock snow"
            );
            let mut seq_s = s_seq.scene;
            let mut par_s = s_par.scene;
            seq_s.sky = [v(0.62, 0.74, 0.92), v(0.10, 0.24, 0.62)];
            par_s.sky = seq_s.sky;
            seq_s.sun = Some((v(0.4, 0.7, 0.5).normalize(), v(4.6, 4.1, 3.5), 0.01));
            par_s.sun = seq_s.sun;
            seq_s.dot = 0.01;
            par_s.dot = 0.01;
            seq_s.ready();
            par_s.ready();
            let cam = Camera { eye: Vec3::new(near.x, base_col.top() + 3.0, near.z - 3.0), target: Vec3::new(near.x, base_col.top(), near.z), fov: 0.7, lens: 0.0 };
            let p_seq = seq_s.photograph(&cam, 16, 12, 1, 0.55);
            let p_par = par_s.photograph(&cam, 16, 12, 1, 0.55);
            assert_eq!(p_seq, p_par, "carve wild frame {frame}: rendered pixels diverged on thin wild bare-rock snow");
        }

        // P2-1 check: alternating `par` -> `seq` -> `par` on a shared `SnowLookCache` must cross-invalidate cleanly.
        let mut shared = SnowLookCache::default();
        let mut s_a = Set { scene: Scene::default() };
        let mut s_b = Set { scene: Scene::default() };
        let mut s_c = Set { scene: Scene::default() };
        let h_a = snow_with_mode(&mut s_a, &run, near, true, Some(&mut shared), None, true, false).expect("par1");
        assert!(shared.par_valid && !shared.valid);
        let h_b = snow_with_mode(&mut s_b, &run, near, true, Some(&mut shared), None, false, false).expect("seq");
        assert!(shared.valid && !shared.par_valid);
        let h_c = snow_with_mode(&mut s_c, &run, near, true, Some(&mut shared), None, true, false).expect("par2");
        assert!(shared.par_valid && !shared.valid);
        for k in 0..8 {
            let x = near.x - 1.0 + k as f32 * 0.28;
            let z = near.z - 1.0 + k as f32 * 0.28;
            assert_eq!(h_a(x, z).map(f32::to_bits), h_b(x, z).map(f32::to_bits));
            assert_eq!(h_b(x, z).map(f32::to_bits), h_c(x, z).map(f32::to_bits));
        }
    }
}
