//! Photographs of the cast in deep snow: nothing is posed. The snow says how
//! far a boot goes in, Instinct does the rest, and what the legs push away
//! lies where they pushed it.
//!
//! `snowplay_stills OUT.ppm SCENE SECONDS W H RAYS DEGREES HEIGHT FIELD EYE BACK CLOTH FRAMES`;
//! the scene is `wade`: along a trodden path and off it into fresh snow, or
//! `fight`: two with snowballs, one of them behind a wall of snow (`AT` is
//! whom the camera follows, 2 both). With
//! 0 rays it prints what happens when; with more than one frame it writes
//! `OUT` with a number for every `GAP` seconds. `PLAIN=1` is a quick look at
//! the movement in a grey base layer.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::snowball::{Order, Playing, Thrower};
use foreplay_motion::wade::{Wading, Wish};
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
    /// Somebody has built a wall here, and there is no path.
    wall: Option<Vec3>,
}

/// How high a wall of snow stands there: patted by hand, no two metres alike.
fn wall(x: f32, z: f32) -> f32 {
    let lumps = |k: f32| noise(Vec3::new(x * k, k, z * k)) - 0.5;
    let high = 0.74 + 0.10 * lumps(2.1) + 0.07 * lumps(5.0) - 0.05 * (x * 1.3 + 0.4).cos();
    let z = z + 0.10 * (x * 1.1).sin() - 0.10 * x * x;
    let side = 1.0 - step(0.17, 0.30, z.abs() + 0.05 * lumps(6.0));
    let end = 1.0 - step(0.85, 1.25, x.abs() + 0.12 * lumps(4.0));
    (high + 0.03 * lumps(13.0)) * side * end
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
        let trodden = if self.wall.is_some() { 0.0 } else { 1.0 - step(0.34, 0.62, off) };
        let rough = 0.035 * (noise(Vec3::new(x * 6.0, 1.0, z * 6.0)) - 0.5) + 0.02 * (noise(Vec3::new(x * 15.0, 5.0, z * 15.0)) - 0.5);
        let packed = 0.34 * self.deep + rough;
        let built = self.wall.map_or(0.0, |at| wall(x - at.x, z - at.z));
        Column { bed, depth: depth + (packed - depth) * trodden + built, rho: self.rho + (430.0 - self.rho) * trodden.max(step(0.0, 0.3, built) * 0.75), loose: 0.0 }
    }
}

/// The way to the sun over the ground, for `SUN=80`.
const SUN: (f32, f32) = (0.985, 0.174);

fn trees(land: &Clearing) -> Vec<Tree> {
    let mut out = vec![];
    let gap = 4.6;
    for j in -26..=26i32 {
        for i in -26..=26i32 {
            let d = |k: f32| noise(Vec3::new(i as f32 * 3.7 + k, k * 1.9, j as f32 * 5.3 - k) * 7.3);
            let (x, z) = ((i as f32 + d(1.0)) * gap, (j as f32 + d(2.0)) * gap);
            let r = (x * x + z * z).sqrt();
            let group = 0.5 + 0.5 * (x * 0.09 + 2.0 * (z * 0.05).sin()).sin() * (z * 0.08 + 1.0).cos();
            // Where they fight, the forest is open to the sun.
            let open = land.wall.is_some() && r < 30.0 && (x * SUN.0 + z * SUN.1) / r.max(1e-3) > 0.72;
            if open || r < 10.5 + 5.0 * d(5.0) || (x - path(z)).abs() < 2.4 || d(3.0) > 0.40 + 0.5 * group {
                continue;
            }
            out.push(Tree { at: Vec3::new(x, land.column(x, z).bed, z), size: 0.35 + 0.65 * d(4.0), kind: (d(6.0) * 1000.0) as u32 });
        }
    }
    out
}

/// Snow on a jacket: on which garment and which of its triangles, where in it, and how big.
struct Crumb {
    on: usize,
    tri: usize,
    at: Vec3,
    size: f32,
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
    /// Snow that sticks to them.
    stuck: Vec<Crumb>,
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
        Self { one, me, look, gloves, under, collar, clothes: None, pose: PoseSpec::default(), stuck: vec![] }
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

    fn draw(&mut self, s: &mut Set, fine: bool, hits: &[Vec3]) {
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
        self.sticks(s, &worn, hits);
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

impl Who {
    /// What is left of a ball on a jacket: crumbs that stay where they stuck.
    fn sticks(&mut self, s: &mut Set, worn: &[wear::Cloth], hits: &[Vec3]) {
        const EACH: usize = 160;
        for (h, hit) in hits.iter().enumerate().skip(self.stuck.len() / EACH) {
            for k in 0..EACH {
                let e = (h * EACH + k) as f32;
                let dice = |o: f32| noise(Vec3::new(e * 3.7 + o, o * 5.1, e * 1.3)) + noise(Vec3::new(o, e * 7.7, 0.4)) - 1.0;
                let spot = *hit + v(dice(0.1), dice(1.3), dice(2.9)) * 0.13;
                let mid = |c: &wear::Cloth, t: &[u32; 3]| t.iter().map(|i| c.at[*i as usize]).sum::<Vec3>() / 3.0;
                let near = worn.iter().enumerate().flat_map(|(g, c)| c.tris.iter().enumerate().map(move |(i, t)| (g, i, mid(c, t).distance_squared(spot)))).min_by(|a, b| a.2.total_cmp(&b.2));
                let (on, tri, _) = near.unwrap_or((usize::MAX, 0, 0.0));
                let (a, b) = ((dice(4.4) * 0.8 + 0.5).clamp(0.0, 1.0), (dice(6.1) * 0.8 + 0.5).clamp(0.0, 1.0));
                let (a, b) = if a + b > 1.0 { (1.0 - a, 1.0 - b) } else { (a, b) };
                self.stuck.push(Crumb { on, tri, at: v(a, b, 1.0 - a - b), size: 0.002 + 0.016 * noise(Vec3::splat(e * 2.3)).powi(3) });
            }
        }
        for (n, q) in self.stuck.iter().enumerate() {
            if let Some(c) = worn.get(q.on) {
                let t = c.tris[q.tri].map(|i| c.at[i as usize]);
                snowball(s, t[0] * q.at.x + t[1] * q.at.y + t[2] * q.at.z, Quat::from_rotation_y(n as f32), q.size, 1.0);
            }
        }
    }
}

/// A lump of pressed snow; the less it is pressed, the rougher.
fn snowball(s: &mut Set, at: Vec3, turn: Quat, r: f32, pressed: f32) {
    let fine = r > 0.02;
    let (rows, cols) = if fine { (40, 64) } else { (5, 7) };
    let bump = |d: Vec3| {
        let k = |f: f32| noise(d * f + Vec3::splat(3.0 + f)) - 0.5;
        1.0 + if fine { (0.16 - 0.08 * pressed) * k(2.2) + (0.12 - 0.05 * pressed) * k(5.0) + 0.05 * k(13.0) + 0.03 * k(31.0) } else { 0.5 * k(1.7) }
    };
    let grid: Vec<Vec3> = (0..=rows)
        .flat_map(|j| (0..=cols).map(move |i| (j as f32 / rows as f32 * std::f32::consts::PI, (i % cols) as f32 / cols as f32 * std::f32::consts::TAU)))
        .map(|(a, b)| {
            let d = v(a.sin() * b.cos(), a.cos(), a.sin() * b.sin());
            at + turn * (d * r * bump(d))
        })
        .collect();
    let wide = cols as u32 + 1;
    let tris: Vec<[u32; 3]> = (0..rows as u32).flat_map(|j| (0..cols as u32).flat_map(move |i| { let a = j * wide + i; [[a, a + 1, a + wide], [a + 1, a + wide + 1, a + wide]] })).collect();
    let n: Vec<Vec3> = if fine {
        let mut n = foreplay_drape::trim::normals(&grid, &tris);
        for (n, p) in n.iter_mut().zip(&grid) {
            let out = *p - at;
            *n = if n.dot(out) < 0.0 { -*n } else { *n }.normalize_or(out.normalize_or(Vec3::Y));
        }
        // One seam, one way out.
        for j in 0..=rows {
            n[j * wide as usize + cols] = n[j * wide as usize];
        }
        n
    } else {
        grid.iter().map(|p| (*p - at).normalize_or(Vec3::Y)).collect()
    };
    let c = vec![v(0.86, 0.90, 0.95); grid.len()];
    s.scene.add(&grid, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.95, coat: 0.2 });
}

/// A ball on its way.
struct Ball {
    at: Vec3,
    velocity: Vec3,
    radius: f32,
    by: usize,
    age: f32,
}

/// The start of a snowman, as it lies there.
struct Big {
    at: Vec3,
    turn: Quat,
    kg: f32,
    /// Rolled since it last took up snow.
    way: f32,
    /// Cut and patted, not rolled.
    block: bool,
}

/// Half the sides of a block of snow, along, up and across, metres, and its weight.
const SIDES: Vec3 = Vec3::new(0.20, 0.10, 0.11);
const BLOCK: f32 = 8.0 * 0.20 * 0.10 * 0.11 * ROLLED;
/// When it is put down.
const LAYS: f32 = 8.2;

/// Snow that has been rolled, kg/m3 (`foreplay_lattice::kit::Roller`).
const ROLLED: f32 = 330.0;

impl Big {
    /// Its middle over what it lies on.
    fn high(&self) -> f32 {
        if self.block { SIDES.y } else { 0.97 * self.radius() }
    }

    fn radius(&self) -> f32 {
        if self.block {
            return SIDES.x;
        }
        (self.kg / ROLLED * 0.2387).cbrt()
    }

    /// Lumpy, with the edges of the strips it took up.
    fn draw(&self, s: &mut Set) {
        const ROWS: usize = 180;
        const COLS: usize = 320;
        let r = self.radius();
        let bump = |d: Vec3| {
            let k = |f: f32| noise(d * f + Vec3::splat(3.0 + f)) - 0.5;
            // It rolls about its own x: strips lie round that.
            let strip = (d.x * 7.0 + 1.4 * k(2.3)).rem_euclid(1.0);
            let flake = (d.z.atan2(d.y) * 2.2 + 2.0 * k(1.7) + (d.x * 7.0).floor() * 0.37).rem_euclid(1.0);
            1.0 + 0.12 * k(1.6) + 0.07 * k(4.0) + 0.030 * k(11.0) + 0.018 * k(27.0) + 0.012 * k(60.0) + 0.018 * (strip * (1.0 - strip) * 4.0).powf(0.4) + 0.022 * flake * step(1.0, 0.90, flake)
        };
        let at = |i: usize, j: usize| {
            let (a, b) = (j as f32 / ROWS as f32 * std::f32::consts::PI, (i % COLS) as f32 / COLS as f32 * std::f32::consts::TAU);
            v(a.cos(), a.sin() * b.cos(), a.sin() * b.sin())
        };
        let ways: Vec<Vec3> = (0..=ROWS).flat_map(|j| (0..=COLS).map(move |i| (i, j))).map(|(i, j)| at(i, j)).collect();
        let grid: Vec<Vec3> = ways
            .iter()
            .map(|d| {
                let p = if self.block {
                    // A cut block: edges worn round, faces patted flat but never quite.
                    let k = |f: f32| noise(*d * f + self.turn * Vec3::splat(9.0 + f)) - 0.5;
                    let q = *d / SIDES;
                    let far = (q.x.powi(8) + q.y.powi(8) + q.z.powi(8)).powf(-0.125);
                    *d * far * (1.0 + 0.05 * k(3.0) + 0.035 * k(8.0) + 0.02 * k(21.0) + 0.012 * k(50.0))
                } else {
                    *d * r * 0.97 * bump(*d)
                };
                self.at + self.turn * p
            })
            .collect();
        let wide = COLS as u32 + 1;
        let tris: Vec<[u32; 3]> = (0..ROWS as u32).flat_map(|j| (0..COLS as u32).flat_map(move |i| { let a = j * wide + i; [[a, a + 1, a + wide], [a + 1, a + wide + 1, a + wide]] })).collect();
        let mut n = foreplay_drape::trim::normals(&grid, &tris);
        for (n, d) in n.iter_mut().zip(&ways) {
            let out = self.turn * *d;
            *n = if n.dot(out) < 0.0 { -*n } else { *n }.normalize_or(out);
        }
        for j in 0..=ROWS {
            n[j * wide as usize + COLS] = n[j * wide as usize];
        }
        let c = vec![v(0.86, 0.90, 0.95); grid.len()];
        s.scene.add(&grid, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.95, coat: 0.2 });
    }
}

/// Pressed snow, kg/m3.
const BALL: f32 = 420.0;

/// What there is to see.
#[derive(Clone, Copy, PartialEq)]
enum Play {
    Wade,
    Fight,
    Roll,
    /// The middle of a snowman goes on top.
    Stack,
    /// Blocks of snow for a wall.
    Build,
}

/// The snow with everybody in it.
struct Run {
    land: Clearing,
    cover: Cover,
    spray: Spray,
    folk: Vec<(Thrower, Playing)>,
    balls: Vec<Ball>,
    /// Who was hit, at which joint and where from it.
    hits: Vec<(usize, usize, Vec3)>,
    plan: Vec<(f32, usize, Order)>,
    /// How far beside the other's chest each of them aims.
    off: [Vec3; 2],
    big: Vec<Big>,
    /// Which of them they are busy with.
    now: usize,
    /// How it lies in the hands.
    held: Option<Quat>,
    play: Play,
    fight: bool,
    t: f32,
    dice: u32,
}

/// Who throws, ducks and hides when; where the balls go is up to them.
fn plan() -> Vec<(f32, usize, Order)> {
    use Order::*;
    // So far from the other's chest; where that is comes later.
    let throw = Throw(Vec3::ZERO);
    let low = Throw(Vec3::new(0.12, -0.72, 0.0));
    let chest = Throw(Vec3::new(-0.12, -0.02, 0.0));
    vec![(0.3, 1, Scoop), (0.9, 0, Scoop), (5.0, 0, Hide), (5.3, 1, low), (7.3, 1, Scoop), (8.2, 0, Rise), (10.0, 0, chest), (13.0, 1, throw), (14.3, 0, Duck)]
}

impl Run {
    fn new(people: &[Who], play: Play) -> Self {
        let (fight, roll) = (play == Play::Fight, play != Play::Fight && play != Play::Wade);
        // No path where they roll either.
        let wall = if roll { Some(Vec3::X * 900.0) } else { fight.then_some(Vec3::new(0.0, 0.0, -1.95)) };
        let land = Clearing { deep: num("DEEP", if roll { 0.19 } else if fight { 0.60 } else { 0.74 }), rho: num("RHO", if roll { 115.0 } else if fight { 108.0 } else { 95.0 }), wall };
        let cover = Cover::new(0.02);
        let folk = people
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let z = -5.2 - 1.3 * i as f32;
                let (at, yaw) = match (fight, i) {
                    (false, _) if roll => (Vec3::new(1.6 * i as f32, 0.0, -2.0), 0.0),
                    (false, _) => (Vec3::new(path(z), 0.0, z), -0.08),
                    (true, 0) => (Vec3::new(0.0, 0.0, -3.2), 0.05),
                    (true, _) => (Vec3::new(0.35, 0.0, 3.4), 3.19),
                };
                let w = Thrower::new(w.me.build().clone(), at, yaw, &|x, z, load| land.column(x, z).under(BOOT * load), 7 + i as u32);
                (w, Playing::default())
            })
            .collect();
        let mut folk: Vec<(Thrower, Playing)> = folk;
        let ball = |x: f32, z: f32, kg: f32| Big { at: Vec3::new(x, 0.0, z), turn: Quat::from_rotation_y(0.4 + kg), kg, way: 0.0, block: false };
        let block = |x: f32, z: f32| Big { block: true, kg: BLOCK, ..ball(x, z, BLOCK) };
        let mut big = match play {
            Play::Roll => vec![ball(0.0, 0.0, num("KG", 26.0))],
            // The one below was rolled here; the middle one lies ready.
            Play::Stack => vec![ball(0.0, -1.55, 11.5), ball(0.10, 0.15, 74.0)],
            Play::Build => vec![block(0.0, -1.55), block(0.42, 0.15), block(-0.02, 0.17), block(0.20, 0.16)],
            _ => vec![],
        };
        if play == Play::Roll {
            let one = &folk[0].0;
            big[0].at = one.legs.place().0 + Vec3::Z * (0.8 * big[0].radius() + 0.44 * one.build().size);
        }
        for b in &mut big {
            b.at.y = land.column(b.at.x, b.at.z).under(6.0) + b.high();
            if b.block {
                b.turn = Quat::from_rotation_y(0.06 * (b.at.x * 9.0).sin());
            }
        }
        if play == Play::Build {
            big[3].at.y += 2.0 * big[1].high();
        }
        if roll {
            folk[0].0.block = play == Play::Build;
        }
        Self { big, now: 0, held: None, play, land, cover, spray: Spray::new(60_000), folk, balls: vec![], hits: vec![], plan: if fight { plan() } else if play == Play::Roll { vec![(0.6, 0, Order::Push)] } else if roll { vec![(0.6, 0, Order::Lift), (LAYS, 0, Order::Set(Vec3::ZERO))] } else { vec![] }, off: [Vec3::ZERO; 2], fight, t: 0.0, dice: 5 }
    }

    fn roll(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.dice >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Along the path, then off it.
    fn wish(&self, i: usize) -> Wish {
        let (at, _, _) = self.folk[i].0.legs.place();
        if self.fight {
            let other = self.chest(1 - i);
            let way = other - at;
            return Wish { face: Some(way.x.atan2(way.z)), look: Some(other + Vec3::Y * 0.25), effort: num("EFFORT", 4.2), ..Wish::default() };
        }
        if matches!(self.play, Play::Stack | Play::Build) {
            // Over to where it goes, as near as the arms like it.
            let to = self.goal();
            let way = (to - at).with_y(0.0);
            let left = way.length() - 0.60 * self.folk[i].0.build().size;
            let go = if self.t > 4.2 && self.t < LAYS { (1.6 * left).clamp(0.0, 0.75 * step(4.2, 4.8, self.t)) } else { 0.0 };
            return Wish { velocity: way.normalize_or(Vec3::Z) * go, face: Some(if self.t > 4.2 { way.x.atan2(way.z) } else { 0.0 }), effort: 4.2, ..Wish::default() };
        }
        if self.play == Play::Roll {
            let to = 0.10 + 0.16 * (at.z * 0.5).sin();
            let go = if self.t > 2.0 { 0.42 * step(2.0, 2.8, self.t) } else { 0.0 };
            return Wish { velocity: Quat::from_rotation_y(to) * Vec3::Z * go, face: Some(to), effort: 4.2, ..Wish::default() };
        }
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

    fn joint(&self, i: usize, name: &str) -> Vec3 {
        let (one, now) = &self.folk[i];
        one.build().sk.find(&[name]).and_then(|j| now.wading.body.pos.get(j)).copied().unwrap_or_else(|| one.legs.place().0 + Vec3::Y * 1.3)
    }

    fn chest(&self, i: usize) -> Vec3 {
        self.joint(i, "Chest")
    }

    fn step(&mut self) {
        self.t += DT;
        while let Some((_, i, order)) = self.plan.first().copied().filter(|p| p.0 <= self.t) {
            self.plan.remove(0);
            let order = if let Order::Set(_) = order { Order::Set(self.goal()) } else { order };
            if let Order::Throw(off) = order {
                self.off[i] = off;
            }
            self.folk[i].0.order(order);
        }
        for i in 0..if self.fight { 2 } else { 0 } {
            // The air holds the ball back; who throws knows, and aims higher.
            let (from, to) = (self.chest(i), self.chest(1 - i) + self.off[i]);
            let far = (to - from).with_y(0.0).length();
            self.folk[i].0.aim(to + Vec3::Y * (0.5 * 9.81 * (far / 10.0).powi(2) * 0.013 * far));
        }
        for i in 0..self.folk.len() {
            let wish = self.wish(i);
            let (land, cover) = (&self.land, &self.cover);
            let (one, now) = &mut self.folk[i];
            one.big = self.big.get(self.now).filter(|_| i == 0).map(|b| (b.at, b.radius()));
            one.step(DT, &wish, &|x, z, load| cover.column(land, x, z).under(BOOT * load), now);
            self.tread(i);
            self.hands(i);
        }
        self.roll_on();
        self.fly();
        self.cover.settle(&self.land);
        let (cover, land) = (&self.cover, &self.land);
        for c in self.spray.step(DT, |x, z| cover.top(land, x, z)) {
            let spot = Plank { x: c.at.x, z: c.at.z, along: (0.0, 1.0), half: 0.02, wide: 0.02 };
            self.cover.lay(&self.land, &spot, c.mass, 130.0);
        }
    }

    /// Where what they carry belongs: a little pressed into what is below.
    fn goal(&self) -> Vec3 {
        let (one, below) = (&self.big[0], &self.big[self.big.len() - 1]);
        if one.block {
            below.at + Vec3::new(0.21, below.high() + one.high() - 0.004, 0.01)
        } else {
            below.at + Vec3::Y * (0.90 * below.radius() + 0.93 * one.radius())
        }
    }

    /// The big ball goes where it is pushed, turns as far as it goes and takes up what it rolls over.
    fn roll_on(&mut self) {
        let carried = self.folk[0].1.load;
        let Some(big) = self.big.get_mut(self.now) else { return };
        if self.play != Play::Roll {
            if let Some(l) = carried {
                // It turns with whoever carries it.
                let first = *self.held.get_or_insert(l.turn.inverse() * big.turn);
                (big.at, big.turn) = (l.at, l.turn * first);
            }
            return;
        }
        let r = big.radius();
        let to = self.folk[0].0.pushes().unwrap_or(big.at);
        let by = (to - big.at).with_y(0.0);
        let l = by.length();
        if l > 1e-6 {
            big.turn = (Quat::from_axis_angle(Vec3::Y.cross(by / l), l / r) * big.turn).normalize();
            big.at += by;
            big.way += l;
        }
        if big.way > 0.02 {
            let along = (by.x / l, by.z / l);
            let long = 0.5 * std::mem::take(&mut big.way);
            // Round below: deepest in the middle.
            for k in -4..=4 {
                let u = k as f32 / 4.5;
                let side = u * 0.62 * r;
                let (x, z) = (big.at.x + along.1 * side, big.at.z - along.0 * side);
                let part = Plank { x, z, along, half: long.max(0.02), wide: 0.075 * r };
                let deep = self.cover.column(&self.land, x, z).depth * (0.85 - 0.5 * u * u);
                big.kg += self.cover.scrape(&self.land, &part, deep, 1.0, 1.0);
                self.cover.press(&self.land, &part, 9.0);
            }
        }
        let floor = self.cover.top(&self.land, big.at.x, big.at.z) + big.radius() * 0.97;
        big.at.y += (floor - big.at.y) * (1.0 - (-8.0 * DT).exp());
    }

    /// What hands do to the snow.
    fn hands(&mut self, i: usize) {
        let now = &self.folk[i].1;
        let (scooped, thrown, ball) = (now.scooped, now.thrown, now.ball);
        if !self.fight {
            return;
        }
        for side in ["LeftHand", "RightHand"] {
            let p = self.joint(i, side);
            let part = Plank { x: p.x, z: p.z, along: (0.0, 1.0), half: 0.07, wide: 0.05 };
            if p.y - 0.03 < self.cover.top(&self.land, p.x, p.z) {
                self.cover.loosen(&self.land, &part, 0.5);
                self.cover.press(&self.land, &part, 4.0);
            }
        }
        if let Some(p) = scooped {
            let part = Plank { x: p.x, z: p.z, along: (1.0, 0.0), half: 0.13, wide: 0.09 };
            let got = self.cover.scrape(&self.land, &part, 0.06, 1.0, 1.0);
            self.burst(p, Vec3::Y * 0.8, (got * 0.2).min(0.08), 0.6);
        }
        // Until it is pressed, some of it runs through the fingers.
        if let Some(b) = ball.filter(|b| b.pressed < 0.8 && b.at.y > self.cover.top(&self.land, b.at.x, b.at.z) + 0.05) {
            self.burst(b.at - Vec3::Y * b.radius, Vec3::ZERO, 0.0002, 0.25);
        }
        if let Some((at, velocity, radius)) = thrown {
            self.balls.push(Ball { at, velocity, radius, by: i, age: 0.0 });
        }
    }

    /// Snow that flies apart.
    fn burst(&mut self, at: Vec3, velocity: Vec3, kg: f32, wild: f32) {
        let own = if kg < 0.002 { 0.0002 } else { 0.0004 };
        let n = (kg / own).ceil() as usize;
        for _ in 0..n {
            let r: [f32; 6] = std::array::from_fn(|_| self.roll());
            let size = if r[0] < 0.4 && kg > 0.002 { 0.0006 * 4.0f32.powf(r[0] / 0.4) } else { 0.0025 * 8.0f32.powf((r[0] - 0.4).max(0.0) / 0.6) };
            let (up, round) = (2.0 * r[1] - 1.0, r[2] * std::f32::consts::TAU);
            let flat = (1.0 - up * up).sqrt();
            let way = Vec3::new(flat * round.cos(), up, flat * round.sin());
            self.spray.clumps.push(Clump { at: at + way * (0.03 * r[3]), velocity: velocity * (0.4 + 0.9 * r[4]) + way * (wild * (0.3 + r[5])), size, mass: kg / n as f32 });
        }
    }

    /// Balls on their way, until they meet snow or somebody.
    fn fly(&mut self) {
        let mut on = vec![];
        for mut b in std::mem::take(&mut self.balls) {
            let kg = BALL * 4.189 * b.radius.powi(3);
            let drag = 0.5 * 1.25 * 0.47 * std::f32::consts::PI * b.radius * b.radius / kg;
            let from = b.at;
            b.velocity += (Vec3::NEG_Y * 9.81 - b.velocity * (b.velocity.length() * drag)) * DT;
            b.at += b.velocity * DT;
            b.age += DT;
            let mut met = None;
            for k in 0..8 {
                let p = from.lerp(b.at, (k + 1) as f32 / 8.0);
                if p.y - b.radius < self.cover.top(&self.land, p.x, p.z) {
                    met = Some((p, None));
                }
                for (i, (one, now)) in self.folk.iter().enumerate() {
                    let sk = &one.build().sk;
                    if i == b.by || met.is_some() {
                        continue;
                    }
                    for j in 0..sk.len() {
                        let Some(up) = sk.parents[j] else { continue };
                        let (name, body) = (&sk.names[up], &now.wading.body);
                        // Flesh and clothes round each bone, metres.
                        let thick = if name.contains("Spine") || name.contains("Hips") { 0.16 } else if name.contains("Head") || name.contains("Neck") { 0.11 } else if name.contains("Leg") || name.contains("Shin") { 0.09 } else { 0.065 };
                        let (a, c) = (body.pos[up], body.pos[j]);
                        let u = ((p - a).dot(c - a) / (c - a).length_squared().max(1e-6)).clamp(0.0, 1.0);
                        if p.distance(a.lerp(c, u)) < thick + b.radius {
                            met = Some((p, Some((i, up))));
                            break;
                        }
                    }
                }
                if met.is_some() {
                    break;
                }
            }
            let Some((p, who)) = met else {
                on.push(b);
                continue;
            };
            eprintln!("a ball at {:.1} m/s bursts at {p:.2} after {:.2} s, {who:?}", b.velocity.length(), b.age);
            // Most of its way is gone, the pieces spread along what they met.
            self.burst(p, b.velocity * 0.10 + Vec3::Y * 0.5, kg * 0.85, 2.2);
            if let Some((i, j)) = who {
                self.folk[i].0.struck(b.velocity, p);
                let body = &self.folk[i].1.wading.body;
                self.hits.push((i, j, body.rot[j].inverse() * (p - body.pos[j])));
            } else {
                let spot = Plank { x: p.x, z: p.z, along: (0.0, 1.0), half: 0.05, wide: 0.05 };
                self.cover.scrape(&self.land, &spot, 0.03, 1.0, 0.4);
                self.cover.loosen(&self.land, &spot, 0.8);
            }
        }
        self.balls = on;
    }

    /// Where balls have hit somebody, as they stand now.
    fn marks(&self, who: usize) -> Vec<Vec3> {
        let body = &self.folk[who].1.wading.body;
        self.hits.iter().filter(|h| h.0 == who).map(|h| body.pos[h.1] + body.rot[h.1] * h.2).collect()
    }

    /// What boots and legs do to the snow.
    fn tread(&mut self, i: usize) {
        let (wader, now) = (&self.folk[i].0, &self.folk[i].1.wading);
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
                // Thickest at the boot, less and less away from it.
                let (off, round) = ((-2.0 * (1.0 - 0.98 * r[1]).ln()).sqrt(), r[3] * std::f32::consts::TAU);
                let at = t.at + Quat::from_rotation_y(t.yaw) * Vec3::new(0.045 * off * round.sin(), 0.02 + 0.05 * -(1.0 - 0.95 * r[2]).ln(), 0.03 + 0.09 * off * round.cos());
                let at = at.with_y(at.y.max(self.cover.top(&self.land, at.x, at.z) + 0.01));
                let velocity = v * (0.35 + 0.5 * r[4]) + Vec3::new(r[5] - 0.5, 0.5 * r[2], r[6] - 0.5) * if t.lands { 2.0 } else { 0.7 };
                self.spray.clumps.push(Clump { at, velocity, size, mass: fly / (fly / own).ceil() });
            }
        }
    }

    fn note(&self) -> String {
        self.folk.iter().map(|(w, p)| (&w.legs, &p.wading)).map(|(w, now)| format!("at {:.2} {:.2} m/s, {:.2} deep, strain {:?}, loads {:.1?}, {} in the air; ", w.place().0, w.place().2.length(), now.deep, w.strain(&now.body), now.treads.map(|t| t.load), self.spray.clumps.len())).collect()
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
    let play = match args.get(2).map(String::as_str) {
        Some("fight") => Play::Fight,
        Some("roll") => Play::Roll,
        Some("stack") => Play::Stack,
        Some("build") => Play::Build,
        _ => Play::Wade,
    };
    let fight = play == Play::Fight;
    let mut people: Vec<Who> = (0..num("PEOPLE", if fight { 2.0 } else { 1.0 }) as usize).map(|k| Who::new(k + num("AS", 0.0) as usize)).collect();
    let last = t + (frames - 1) as f32 * gap;
    let ends = (last / DT).round() as usize + 90;

    // Once through for the camera, which goes along without any of their ups and downs.
    let mut run = Run::new(&people, play);
    let mut way = vec![];
    for i in 0..=ends {
        run.step();
        let place = |i: usize| run.folk[i].0.legs.place().0;
        way.push(match num("AT", 0.0) as usize {
            2 if fight => 0.5 * (place(0) + place(1)),
            k => place(k.min(people.len() - 1)),
        });
        if rays == 0 && i % 10 == 0 {
            println!("{:.2} {} {:?}", i as f32 * DT, run.note(), run.big.first().map(|b| (b.radius(), b.kg, b.at)));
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
    let mut run = Run::new(&people, play);
    let mut made = 0;
    for i in 0..=(last / DT).round() as usize {
        run.step();
        if (i as f32) * DT < num("FROM", t - SETTLE) {
            continue;
        }
        for (k, (one, (_, now))) in people.iter_mut().zip(&run.folk).enumerate() {
            let now = &now.wading;
            // Who is not in the picture stays as they are.
            if fight && num("AT", 0.0) < 2.0 && num("AT", 0.0) as usize != k {
                continue;
            }
            one.one.live(&foreplay_showcase::play::people::snow_face(now), i as f32 * DT);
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
    for (i, one) in people.iter_mut().enumerate() {
        if run.fight && num("AT", 0.0) < 2.0 && num("AT", 0.0) as usize != i {
            continue;
        }
        one.draw(&mut s, fine, &run.marks(i));
        if let Some(b) = run.folk[i].1.ball {
            snowball(&mut s, b.at, b.turn, b.radius, b.pressed);
        }
    }
    for b in &run.big {
        b.draw(&mut s);
    }
    for b in &run.balls {
        snowball(&mut s, b.at, Quat::from_rotation_x(9.0 * b.age), b.radius, 1.0);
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
