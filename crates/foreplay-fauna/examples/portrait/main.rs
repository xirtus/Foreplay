//! Portraits: one animal in the light it lives in.
//!
//! `cargo run --release -p foreplay-fauna --example portrait -- OUT.png [crocodile|crocodile-head|crocodile-eye|crocodile-top|alligator|alligator-head|alligator-eye|alligator-top|seal|seal-head|seal-face|seal-front|seal-eye|seal-muscles|seal-inside|elephant-bull|elephant-cow|elephant-pup|whale|whale-head|whale-calf|whale-tail|whale-top|whale-side|whale-muscles|whale-inside|whale-heart|humpback|humpback-head|humpback-near|humpback-calf|humpback-tail|humpback-top|humpback-side|humpback-under|humpback-eye|humpback-muscles|humpback-inside|game-humpback|orca|orca-head|orca-side|orca-muscles|orca-face|orca-inside|dolphin|dolphin-head|dolphin-muscles|dolphin-inside|sperm|sperm-head|sperm-near|sperm-front|sperm-side|sperm-eye|sperm-muscles|sperm-face|sperm-inside|sperm-heart|beluga|beluga-head|beluga-near|beluga-front|beluga-side|beluga-top|beluga-under|beluga-tail|beluga-eye|beluga-muscles|beluga-face|beluga-inside|beluga-heart|manatee|manatee-head|manatee-near|manatee-front|manatee-side|manatee-top|manatee-under|manatee-tail|manatee-eye|manatee-muscles|manatee-inside|manatee-skull|game-manatee|game-manatee-near|game-beluga|game-beluga-near|game-beluga-face|manta|manta-head|manta-front|manta-above|manta-under|manta-belly|manta-eye|manta-muscles|manta-inside|game-manta|stingray|stingray-above|stingray-head|stingray-eye|stingray-muscles|stingray-inside|game-stingray|megalodon|megalodon-head|megalodon-mouth|megalodon-side|megalodon-front|megalodon-muscles|megalodon-face|megalodon-inside|megalodon-heart|game-megalodon|white|white-head|white-mouth|white-side|white-front|white-muscles|white-face|white-inside|white-heart|game-white|game-white-bite|hammer|hammer-head|hammer-near|hammer-under|hammer-above|hammer-face|hammer-muscles|hammer-inside|game-hammer|reef|reef-head|reef-near|reef-under|reef-face|reef-muscles|reef-inside|game-reef|game-reef-face|turtle|turtle-head|turtle-muscles|turtle-inside|salmon|salmon-head|salmon-back|salmon-muscles|salmon-inside|crow|crow-head|crow-side|crow-back|crow-feet|crow-muscles|crow-inside|owl|owl-head|owl-face|owl-side|owl-back|owl-feet|owl-muscles|owl-inside|game-owl-sit|condor|condor-head|condor-side|condor-front|condor-wing|condor-muscles|condor-inside|bee|bee-head|bee-wing|bee-muscles|bee-inside|hippo|hippo-head|hippo-front|hippo-eye|sealion|sealion-head|sealion-front|sealion-face|sealion-eye|sealion-bare|game-sealion|game-sealion-land|game-sealion-land-fast|sealion-muscles|sealion-inside|batray|batray-head|batray-front|batray-eye|batray-muscles|batray-inside|shark|shark-head|shark-face|shark-muscles|shark-inside|BEAST|BEAST-head|BEAST-front|BEAST-face|BEAST-bare|toucan|toucan-head|toucan-front|toucan-wing|toucan-feet|toucan-fly|toucan-under|toucan-muscles|toucan-inside|morpho|morpho-near|morpho-scales|garibaldi|garibaldi-head|garibaldi-muscles|garibaldi-inside|jelly|jelly-side|jelly-near|jelly-inside|flower|monarch-muscles|monarch-inside|wing|scales|microscope|macaw|macaw-head|macaw-front|macaw-wing|macaw-barbs|macaw-fly|macaw-under|macaw-muscles|macaw-inside|otter|otter-head|otter-front|otter-profile|otter-side|otter-bare|otter-muscles|otter-inside|flamingo|flamingo-head|flamingo-front|flamingo-feet|flamingo-muscles|flamingo-inside|hummingbird|hummingbird-head|hummingbird-front|hummingbird-wing|hummingbird-muscles|hummingbird-inside|camel|camel-head|camel-side|camel-bare|BIRD|BIRD-head|BIRD-face|BIRD-front|BIRD-toes|BIRD-bones|BIRD-side|BIRD-back|BIRD-feet|BIRD-fly|BIRD-glide|BIRD-under|BIRD-muscles|BIRD-inside|ostrich|ostrich-run|ostrich-front-on|ostrich-face|ostrich-head|ostrich-front|ostrich-eye|ostrich-toes|ostrich-hock|ostrich-bones|ostrich-skull|ostrich-muscles|ostrich-inside|ostrich-heart|game-ostrich|game-ostrich-run|game-ostrich-turn|game-ostrich-graze|game-ostrich-side|game-ostrich-far|game-BIRD|game-BIRD-far|game-BIRD-face|game-BIRD-feet|game-BIRD-swim] [width] [rays]`, with gull, pelican,
//! cormorant, tern or frigatebird for BIRD, and wolf, bear, polar_bear, raccoon, lynx, mouse,
//! horse or deer for BEAST. Apes and monkeys: gorilla, chimpanzee, orangutan, gibbon, mandrill,
//! macaque or capuchin, alone or with -game, -game-rest, -bones, -muscles, -organs or -skull.
//! `NAME-eye` is one eye of any of them from close by.
//! Snakes and spiders: see [`snake`] and [`spider`], or the crate's README.

mod batray;
mod batray_inside;
mod beast;
mod bee;
mod bee_inside;
mod bony;
mod bony_inside;
mod bug;
mod butterfly_inside;
mod camel;
mod condor;
mod condor_inside;
mod crow;
mod crow_inside;
mod decapod;
mod decapod_inside;
mod dolphin;
mod dolphin_inside;
mod down;
mod eye;
mod flamingo;
mod flamingo_inside;
mod floor;
mod garibaldi;
mod garibaldi_inside;
mod hummingbird;
mod hummingbird_inside;
mod jelly;
mod leopard;
mod leopard_inside;
mod macaw;
mod manatee;
mod manatee_inside;
mod macaw_inside;
mod living;
mod octopus;
mod squid;
mod ostrich;
mod ostrich_inside;
mod otter;
mod otter_inside;
mod owl;
mod owl_inside;
mod primate;
mod penguin;
mod salmon;
mod salmon_inside;
mod seabird;
mod yard;
mod seabird_inside;
mod croc;
mod elephant;
mod hippo;
mod seal;
mod seal_inside;
mod sealion;
mod shark;
mod snake;
mod snake_inside;
mod spider;
mod spider_inside;
mod tide;
mod toucan;
mod toucan_inside;
mod trace;
mod turtle;
mod herp;
mod turtle_inside;
mod whale;
mod whale_inside;

use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::dolphin::Coat;
use foreplay_fauna::{Act, Creature, Plan, WingSkin};
use std::f32::consts::{PI, TAU};
use trace::{Corner, Lens, Matter, Rng, Scene, Tri, develop};

const PLAIN: u16 = 0;
const FUR: u16 = 1;
const PETAL: u16 = 2;
const CONE: u16 = 3;
/// Four wings from here: front left, front right, hind left, hind right.
const WING: u16 = 8;

fn corner(p: Vec3, n: Vec3, colour: Vec3) -> Corner {
    Corner {
        p,
        n,
        colour,
        uv: Vec2::ZERO,
    }
}

/// A sheet of `nu` by `nv` faces.
fn sheet(tris: &mut Vec<Tri>, kind: u16, nu: usize, nv: usize, at: impl Fn(f32, f32) -> Corner) {
    let grid: Vec<Corner> = (0..=nv)
        .flat_map(|j| (0..=nu).map(move |i| (i, j)))
        .map(|(i, j)| at(i as f32 / nu as f32, j as f32 / nv as f32))
        .collect();
    for j in 0..nv {
        for i in 0..nu {
            let a = j * (nu + 1) + i;
            let (b, c, d) = (a + 1, a + nu + 1, a + nu + 2);
            for t in [[a, b, c], [b, d, c]] {
                tris.push(Tri {
                    c: t.map(|k| grid[k]),
                    kind,
                });
            }
        }
    }
}

/// Where a surface leans, from its own shape.
fn bent(at: impl Fn(f32, f32) -> Vec3, u: f32, v: f32) -> Vec3 {
    let e = 0.004;
    (at(u + e, v) - at(u - e, v))
        .cross(at(u, v + e) - at(u, v - e))
        .normalize_or(Vec3::Y)
}

fn hair(
    tris: &mut Vec<Tri>,
    root: Vec3,
    way: Vec3,
    bend: Vec3,
    half: f32,
    colour: [Vec3; 2],
    rng: &mut Rng,
) {
    let side = way
        .cross(vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5))
        .normalize_or(Vec3::X);
    let n = side.cross(way).normalize_or(Vec3::Y);
    let at = |t: f32| root + way * t + bend * t * t;
    let steps = 4;
    for i in 0..steps {
        let [t, e] = [i, i + 1].map(|i| i as f32 / steps as f32);
        let w = |t: f32| half * (1.0 - t * t).max(0.02);
        let c = |t: f32, x: f32| corner(at(t) + side * w(t) * x, n, colour[0].lerp(colour[1], t));
        for c in [
            [c(t, -1.0), c(t, 1.0), c(e, -1.0)],
            [c(t, 1.0), c(e, 1.0), c(e, -1.0)],
        ] {
            tris.push(Tri { c, kind: FUR });
        }
    }
}

struct Stage {
    tris: Vec<Tri>,
    wings: WingSkin,
}

/// From the plane of a wing, in millimetres, to the world.
#[derive(Clone, Copy)]
struct Hinge {
    at: Vec3,
    turn: Quat,
    side: f32,
}

impl Hinge {
    fn put(&self, p: Vec2, up: f32) -> Vec3 {
        let q = self.turn * vec3(p.x, up, p.y);
        self.at + vec3(q.x * self.side, q.y, q.z)
    }
    fn way(&self, v: Vec3) -> Vec3 {
        let q = self.turn * v;
        vec3(q.x * self.side, q.y, q.z)
    }
}

/// Up and forward, in radians, for both pairs.
fn hinges(middle: Vec3, open: f32) -> [Hinge; 4] {
    let one = |side: f32, w: usize| Hinge {
        at: middle
            + if w == 0 {
                vec3(2.1 * side, 2.0, 6.7)
            } else {
                vec3(1.9 * side, 1.7, 4.2)
            },
        turn: Quat::from_rotation_z(open + if w == 0 { 0.03 } else { -0.015 })
            * Quat::from_rotation_y(if w == 0 { 0.10 } else { -0.02 })
            * Quat::from_rotation_x(-0.10),
        side,
    };
    [one(1.0, 0), one(-1.0, 0), one(1.0, 1), one(-1.0, 1)]
}

fn wings(stage: &mut Stage, hinges: &[Hinge; 4]) {
    for (i, h) in hinges.iter().enumerate() {
        let w = i / 2;
        let (low, size) = stage.wings.reach(w);
        let (nu, nv) = ((size.x * 4.0) as usize, (size.y * 4.0) as usize);
        let mut all = Vec::new();
        let skin = &stage.wings;
        sheet(&mut all, WING + i as u16, nu, nv, |u, v| {
            let p = low + size * vec2(u, v);
            let e = 0.08;
            let z = |p| skin.height(w, p);
            let n = vec3(
                z(p - Vec2::X * e) - z(p + Vec2::X * e),
                2.0 * e,
                z(p - Vec2::Y * e) - z(p + Vec2::Y * e),
            );
            Corner {
                p: h.put(p, z(p)),
                n: h.way(n.normalize()),
                colour: Vec3::ZERO,
                uv: p,
            }
        });
        all.retain(|t| t.c.iter().any(|c| skin.outside(w, c.uv) < 0.35));
        stage.tris.extend(all);
    }
}

/// `open` cuts its left side away: 1 to the muscles, 2 to the organs.
fn insect(stage: &mut Stage, middle: Vec3, open: u8, dye: impl Fn(Vec3) -> Vec3, rng: &mut Rng) {
    let it = Creature::monarch(4);
    let mm = 1000.0;
    let body = it.grow(0.00016);
    let posed = body.posed(&it.pose(Act::Rest, 0.4));
    let base = posed
        .iter()
        .zip(&body.vertices)
        .filter(|(_, v)| v.bones[0] == 2)
        .map(|(p, _)| p.0)
        .sum::<Vec3>()
        / body.vertices.iter().filter(|v| v.bones[0] == 2).count() as f32;
    let place = |p: Vec3| (p - vec3(0.0, base.y, 0.0)) * mm + middle;
    let drop = middle - Vec3::Y * base.y * mm;
    let gone = |p: Vec3| butterfly_inside::gone(p - drop);
    let mut shell = Vec::new();
    for t in body.indices.chunks(3) {
        let ids = [0, 1, 2].map(|k| t[k] as usize);
        let v = ids.map(|i| &body.vertices[i]);
        // The wings are grown apart.
        if (27..35).contains(&v[0].bones[0]) {
            continue;
        }
        let c = [0, 1, 2].map(|k| {
            let mut c = corner(place(posed[ids[k]].0), posed[ids[k]].1, dye(v[k].colour));
            c.uv = vec2(v[k].rough, 0.0);
            c
        });
        let on = v[0].bones[0];
        if open > 0 && matches!(on, 0 | 1 | 2 | 5 | 8) {
            shell.push(Tri { c, kind: PLAIN });
        } else {
            stage.tris.push(Tri { c, kind: PLAIN });
        }
        let area = (c[1].p - c[0].p).cross(c[2].p - c[0].p).length() * 0.5;
        // Long silky hair on the chest, flat scales behind it.
        let (many, long, half, lift) = match on {
            2 => (70.0, 1.9, 0.016, 0.75),
            5 => (60.0, 0.40, 0.012, 0.6),
            0 | 1 | 8 => (120.0, 0.55, 0.045, 0.16),
            _ if v[0].hair > 0.0 => (40.0, 0.35, 0.02, 0.3),
            _ => continue,
        };
        for _ in 0..(area * many + rng.next()) as usize {
            let (mut a, mut b) = (rng.next(), rng.next());
            if a + b > 1.0 {
                (a, b) = (1.0 - a, 1.0 - b);
            }
            let k = [1.0 - a - b, a, b];
            let mix = |f: &dyn Fn(usize) -> Vec3| f(0) * k[0] + f(1) * k[1] + f(2) * k[2];
            let (p, n) = (mix(&|i| c[i].p), mix(&|i| c[i].n).normalize());
            let lie = mix(&|i| posed[ids[i]].2).normalize_or(Vec3::NEG_Z);
            if open > 0 && gone(p) > -0.12 {
                continue;
            }
            let own = dye(mix(&|i| v[i].colour));
            let stray = vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5)
                * if lift > 0.5 { 0.9 } else { 0.25 };
            let way = (lie + n * lift + stray).normalize() * long * (0.6 + 0.7 * rng.next());
            let tip = own * 1.5 + Vec3::splat(0.012);
            hair(
                &mut stage.tris,
                p,
                way,
                Vec3::NEG_Y * long * 0.12,
                half,
                [own, tip],
                rng,
            );
        }
    }
    if open > 0 {
        stage
            .tris
            .append(&mut bee_inside::cut(&shell, &gone, 0.13, PLAIN));
        butterfly_inside::build(&mut stage.tris, open == 2, drop);
    }
}

/// A purple coneflower: florets on a dome, each a golden angle from the last.
fn flower(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let golden = PI * (3.0 - 5f32.sqrt());
    let dome = |r: f32| 9.5 * (1.0 - (r / 15.5f32).powi(2)).max(0.0).sqrt() - 9.5;
    sheet(tris, CONE, 60, 20, |u, v| {
        let (a, r) = (u * TAU, v * 15.4);
        let p = vec3(a.cos() * r, dome(r) - 0.6, a.sin() * r);
        corner(
            p,
            vec3(a.cos() * r, 14.0, a.sin() * r).normalize(),
            vec3(0.060, 0.022, 0.006),
        )
    });
    let count = 520;
    for i in 0..count {
        let t = (i as f32 + 0.5) / count as f32;
        let (r, a) = (15.0 * t.sqrt(), i as f32 * golden);
        let foot = vec3(a.cos() * r, dome(r) - 0.8, a.sin() * r);
        let out = vec3(a.cos(), 0.0, a.sin());
        let up =
            (Vec3::Y * 1.0 + out * 0.95 * (r / 15.0).powi(2) - out * 0.15 * (1.0 - t)).normalize();
        let long = (2.0 + 2.7 * (t * 1.4).min(1.0)) * (0.9 + 0.2 * rng.next());
        let half = 0.42;
        let side = up.any_orthonormal_vector();
        let other = up.cross(side);
        let tip = vec3(0.88, 0.22, 0.020).lerp(vec3(0.62, 0.36, 0.05), smooth(0.25, 0.0, t));
        let low = vec3(0.12, 0.035, 0.012).lerp(vec3(0.12, 0.16, 0.02), smooth(0.35, 0.0, t));
        sheet(tris, CONE, 7, 6, |u, v| {
            let w = half * (1.0 - v.powi(3)).max(0.0) * (0.75 + 0.25 * (v * PI).sin());
            let n = side * (u * TAU).cos() + other * (u * TAU).sin();
            corner(
                foot + up * long * v + n * w,
                (n + up * 0.25).normalize(),
                low.lerp(tip, smooth(0.25, 0.85, v)),
            )
        });
    }
    let petals = 17;
    for i in 0..petals {
        let a = (i as f32 + 0.35 * (rng.next() - 0.5)) / petals as f32 * TAU;
        let (out, side) = (vec3(a.cos(), 0.0, a.sin()), vec3(-a.sin(), 0.0, a.cos()));
        let long = 44.0 * (0.9 + 0.2 * rng.next());
        let droop = 0.45 + 0.35 * rng.next();
        let twist = 0.5 * (rng.next() - 0.5);
        let tint = 0.88 + 0.24 * rng.next();
        let at = |u: f32, v: f32| {
            let x = u * 2.0 - 1.0;
            let wide = 6.6
                * (0.42 + 0.58 * smooth(0.0, 0.45, v))
                * (1.0 - smooth(0.86, 1.04, v + 0.09 * (x * 4.5).cos().abs()) * 0.95)
                    .max(0.0)
                    .sqrt();
            let along = 13.0 + long * v * (1.0 - 0.18 * droop * v);
            // Two folds run the length of it.
            let fold = 0.75 * (x * PI * 1.5).cos() * smooth(0.0, 0.2, v) + 0.9 * x * x;
            out * along
                + side * (x * wide)
                + Vec3::Y * (-9.2 - droop * 22.0 * v.powf(1.7) + fold + x * wide * twist * v)
        };
        sheet(tris, PETAL, 26, 46, |u, v| {
            let mut c = corner(at(u, v), bent(at, u, v), vec3(0.50, 0.085, 0.27) * tint);
            c.uv = vec2(u, v + i as f32 * 2.0);
            c
        });
    }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("where to put the picture");
    let mut what = args.next().unwrap_or_else(|| "flower".into());
    if let Some(who) = what.strip_suffix("-eye") {
        eye::ALONE.store(true, std::sync::atomic::Ordering::Relaxed);
        what = format!("{who}-head");
    }
    let w: usize = args.next().map_or(800, |v| v.parse().expect("a width"));
    let rays: usize = args
        .next()
        .map_or(24, |v| v.parse().expect("a number of rays"));
    let h = w * 3 / 4;
    if let Some(plan) = bony::called(&what) {
        return bony::picture(&out, &what, plan, (w, h), rays);
    }
    if let Some(kind) = seabird::called(&what) {
        return seabird::picture(&out, &what, kind, (w, h), rays);
    }
    if what.starts_with("game-elephant") || what.starts_with("game-seal") {
        return seal::game(&out, &what, (w, h), rays);
    }
    if seal::called(&what) && (what.contains("-inside") || what.contains("-muscles")) {
        return seal_inside::picture(&out, &what, (w, h), rays);
    }
    if seal::called(&what) {
        return seal::picture(&out, &what, (w, h), rays);
    }
    if let Some(plan) = squid::called(&what) {
        return squid::picture(&out, &what, plan, (w, h), rays);
    }
    if let Some(plan) = octopus::called(&what) {
        return octopus::picture(&out, &what, plan, (w, h), rays);
    }
    if let Some(kind) = tide::called(&what) {
        return tide::picture(&out, &what, kind, (w, h), rays);
    }
    if let Some(plan) = snake::called(&what) {
        return snake::picture(&out, &what, plan, (w, h), rays);
    }
    if let Some(plan) = bug::called(&what) {
        return bug::picture(&out, &what, plan, (w, h), rays);
    }
    if let Some(plan) = spider::called(&what) {
        return spider::picture(&out, &what, plan, (w, h), rays);
    }
    if let Some(plan) = decapod::called(&what) {
        return decapod::picture(&out, &what, plan, (w, h), rays);
    }
    if primate::called(&what) {
        return primate::picture(&out, &what, (w, h), rays);
    }
    if what.starts_with("camel") {
        return desert(&out, &what, (w, h), rays);
    }
    if what.starts_with("morpho") {
        return jungle(&out, &what, (w, h), rays);
    }
    if what.starts_with("salmon")
        || what.starts_with("garibaldi")
        || what.starts_with("shark")
        || what.starts_with("batray")
        || what.starts_with("stingray")
    {
        return reef(&out, &what, (w, h), rays);
    }
    if shark::kind(&what).is_some()
        || ["whale", "humpback", "manatee", "beluga", "orca", "dolphin", "sperm", "turtle", "manta"]
            .iter()
            .any(|t| what.starts_with(t))
    {
        return ocean(&out, &what, (w, h), rays);
    }
    if what.starts_with("bee") {
        return garden_bee(&out, &what, (w, h), rays);
    }
    if herp::kind(&what).is_some() {
        return save(&out, &herp::picture(&what, (w, h), rays), w, 0.62);
    }
    if what.starts_with("crocodile") || what.starts_with("alligator") {
        return bank(&out, &what, (w, h), rays);
    }
    if what.starts_with("savanna-elephant") {
        return dry_land(&out, &what, (w, h), rays);
    }
    if what.starts_with("hippo") {
        return river(&out, &what, (w, h), rays);
    }
    if what.starts_with("ostrich") {
        return veld(&out, &what, (w, h), rays);
    }
    if what.starts_with("jelly") || what.starts_with("game-jelly") {
        return deep(&out, &what, (w, h), rays);
    }
    if what.starts_with("otter") {
        return kelp(&out, &what, (w, h), rays);
    }
    if what.starts_with("flamingo") {
        return lagoon(&out, &what, (w, h), rays);
    }
    if what.starts_with("hummingbird") {
        return hover(&out, &what, (w, h), rays);
    }
    if let Some(i) = what.strip_prefix("film-") {
        let (who, i) = i.split_once('-').unwrap_or((i, "0"));
        return film(&out, who, i.parse().unwrap_or(0), (w, h), rays);
    }
    let tiny = ["game-hummingbird", "game-monarch", "game-morpho"];
    if tiny.iter().any(|t| what.starts_with(t)) {
        return small(&out, &what, (w, h), rays);
    }
    if what.starts_with("game-otter") {
        return raft(&out, &what, (w, h), rays);
    }
    if what.starts_with("game-bee") {
        return swarm(&out, &what, (w, h), rays);
    }
    if [
        "game-garibaldi",
        "game-whale",
        "game-humpback",
        "game-orca",
        "game-turtle",
        "game-dolphin",
        "game-sperm",
        "game-beluga",
        "game-beluga-near",
        "game-beluga-face",
        "game-manatee",
        "game-manatee-near",
        "game-white",
        "game-megalodon",
        "game-hammer",
        "game-reef",
        "game-whaleshark",
        "game-goblin",
        "game-salmon",
        "game-koi",
        "game-leopard",
        "game-batray",
        "game-stingray",
        "game-manta",
    ]
    .iter()
    .any(|w| what.starts_with(w))
    {
        return shoal(&out, &what, (w, h), rays);
    }
    if what == "game-crow-walk" {
        return stroll(&out, (w, h), rays);
    }
    if what.starts_with("game-ostrich") {
        return paces(&out, &what, (w, h), rays);
    }
    if what == "game-owl-sit" {
        return roost(&out, (w, h), rays);
    }
    if what.starts_with("game-") {
        return aloft(&out, &what, (w, h), rays);
    }
    if beast_of(&what).is_some() {
        return winter(&out, &what, (w, h), rays);
    }
    if what.starts_with("condor") {
        return soar(&out, &what, (w, h), rays);
    }
    if what.starts_with("crow") {
        return misty(&out, &what, (w, h), rays);
    }
    if what.starts_with("owl") {
        return watching(&out, &what, (w, h), rays);
    }
    if what.starts_with("toucan") {
        return perched(&out, &what, (w, h), rays);
    }
    if what.starts_with("macaw") {
        return parrot(&out, &what, (w, h), rays);
    }
    let mut rng = Rng(5);
    let mut stage = Stage {
        tris: Vec::new(),
        wings: WingSkin::monarch(4),
    };
    let middle = vec3(0.0, 11.6, 0.0);
    let hinges = hinges(middle, 0.40);
    let open = match what.as_str() {
        "monarch-muscles" => 1,
        "monarch-inside" => 2,
        _ => 0,
    };
    let close = what != "flower" && open == 0;
    wings(&mut stage, &hinges);
    if open > 0 {
        // The left wings go with their side of the chest.
        stage.tris.retain(|t| t.kind != WING && t.kind != WING + 2);
    }
    if !close || what == "wing" {
        insect(&mut stage, middle, open, |c| c, &mut rng);
        flower(&mut stage.tris, &mut rng);
    }
    println!("{} triangles", stage.tris.len());

    let skin = &stage.wings;
    let matter = move |kind: u16, c: &Corner, front: bool, fine: f32| {
        let plain = |colour: Vec3, through: Vec3, rough: f32| {
            Some(Matter {
                colour,
                through,
                rough,
                gloss: 0.04,
                n: c.n,
                film: Vec2::ZERO,
            })
        };
        match kind {
            PLAIN => plain(c.colour, Vec3::ZERO, c.uv.x.clamp(0.2, 0.9)),
            FUR => Some(Matter {
                colour: c.colour,
                through: c.colour * 0.4,
                rough: 0.55,
                gloss: 0.018,
                n: c.n,
                film: Vec2::ZERO,
            }),
            CONE => plain(c.colour, Vec3::ZERO, 0.40),
            hummingbird_inside::BONE..=hummingbird_inside::SOFT => {
                let c = Corner {
                    p: c.p * 10.0,
                    uv: vec2(c.uv.x, c.uv.y * 10.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = hummingbird_inside::look(kind, &c);
                Some(Matter {
                    colour,
                    through: Vec3::ZERO,
                    rough,
                    gloss,
                    n,
                    film: Vec2::ZERO,
                })
            }
            PETAL => {
                // Fine veins from end to end.
                let line = (c.uv.x * 150.0 + (c.uv.y * 9.0).sin() * 0.8).sin() * 0.5 + 0.5;
                let v = c.uv.y % 2.0;
                let colour = c.colour * (0.80 + 0.24 * line) * (0.72 + 0.4 * smooth(0.0, 0.7, v));
                plain(colour, colour * vec3(0.85, 0.55, 0.75), 0.5)
            }
            _ => {
                let i = (kind - WING) as usize;
                let h = hinges[i];
                // The mesh is mirrored on the right.
                let above = c.n.dot(h.way(Vec3::Y)) > 0.0;
                let up = front == (h.side < 0.0);
                let s = skin.look(i / 2, c.uv, !up, fine)?;
                let _ = above;
                let lean = h.way(vec3(s.lean.x, 0.0, s.lean.y));
                let face = if up { c.n } else { -c.n };
                Some(Matter {
                    colour: s.colour,
                    through: s.through,
                    rough: s.rough,
                    gloss: 0.045,
                    n: (face + lean).normalize(),
                    film: Vec2::ZERO,
                })
            }
        }
    };
    let sky = |d: Vec3| {
        let up = d.y * 0.5 + 0.5;
        vec3(0.16, 0.20, 0.07).lerp(vec3(0.62, 0.80, 1.05), smooth(0.40, 0.75, up)) * 0.95
    };
    // A garden far behind: leaves in shade, gaps of sun.
    let mut blots = Vec::new();
    let mut r = Rng(77);
    for i in 0..150 {
        let d = vec3((r.next() - 0.5) * 2.6, (r.next() - 0.62) * 1.5, -1.0).normalize();
        let kind = r.next();
        let c = if kind < 0.50 {
            vec3(0.045, 0.10, 0.020)
        } else if kind < 0.82 {
            vec3(0.16, 0.28, 0.045)
        } else if kind < 0.95 {
            vec3(0.50, 0.62, 0.16)
        } else {
            vec3(0.62, 0.16, 0.36)
        };
        blots.push((d, 0.05 + 0.13 * r.next(), c * (0.7 + 0.6 * r.next()), i));
    }
    let backdrop = move |d: Vec3| {
        let mut c = vec3(0.050, 0.095, 0.025).lerp(vec3(0.20, 0.30, 0.10), smooth(-0.5, 0.35, d.y));
        let e = vec3(d.x, d.y, -d.z.abs()).normalize();
        for (at, size, colour, _) in &blots {
            let away = e.distance(*at) / size;
            c = c.lerp(*colour, 0.55 * smooth(1.25, 0.55, away));
        }
        c
    };
    let sun = vec3(-0.55, 0.80, 0.12);
    let lens = |eye: Vec3, to: Vec3, view: f32, open: f32| Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length(),
    };
    let (lens, light, sun) = match what.as_str() {
        "flower" => (
            lens(vec3(74.0, 150.0, 175.0), vec3(-1.0, 9.0, 4.0), 0.325, 1.3),
            1.0,
            sun,
        ),
        "monarch-muscles" | "monarch-inside" => (
            lens(vec3(215.0, 62.0, 40.0), vec3(0.0, 11.3, 1.1), 0.108, 0.8),
            1.0,
            vec3(0.62, 0.72, 0.16),
        ),
        "wing" => (
            lens(
                vec3(30.0, 74.0, 82.0),
                hinges[0].put(vec2(13.0, 1.0), 0.0),
                0.34,
                0.7,
            ),
            1.0,
            sun,
        ),
        _ => {
            // Straight down on a white spot between orange and black.
            let at = if what == "scales" {
                vec2(29.3, 9.1)
            } else {
                vec2(30.25, 6.9)
            };
            let to = hinges[0].put(at, skin.height(0, at));
            let up = hinges[0].way(Vec3::Y);
            let view = if what == "scales" { 0.048 } else { 0.0034 };
            (
                lens(
                    to + up * 100.0 + hinges[0].way(Vec3::X) * 14.0,
                    to,
                    view,
                    0.4,
                ),
                1.15,
                up * 0.55 + hinges[0].way(vec3(-0.75, 0.0, 0.55)),
            )
        }
    };
    let mut lens = lens;
    if close && what != "wing" {
        lens.open = 0.0;
    }
    let scene = Scene::new(
        stage.tris.clone(),
        &matter,
        &sky,
        &backdrop,
        (sun, vec3(3.3, 3.0, 2.5) * PI * 0.85, 0.02),
    );
    let start = std::time::Instant::now();
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(&out, &pic, w, light * 0.62);
}

fn save(out: &str, pic: &[Vec3], w: usize, light: f32) {
    let mut img = image::RgbImage::new(w as u32, (pic.len() / w) as u32);
    for (i, c) in pic.iter().enumerate() {
        img.put_pixel(
            (i % w) as u32,
            (i / w) as u32,
            image::Rgb(develop(*c, light)),
        );
    }
    img.save(out).expect("the picture");
}

/// Blurred leaves and light far behind.
fn garden(seed: u64, ahead: Vec3) -> impl Fn(Vec3) -> Vec3 + Sync {
    let mut r = Rng(seed);
    let right = ahead.cross(Vec3::Y).normalize();
    let mut blots = Vec::new();
    for _ in 0..170 {
        let d =
            (ahead + right * (r.next() - 0.5) * 1.8 + Vec3::Y * (r.next() - 0.5) * 1.6).normalize();
        let k = r.next();
        let c = if k < 0.55 {
            vec3(0.030, 0.070, 0.018)
        } else if k < 0.85 {
            vec3(0.10, 0.19, 0.040)
        } else {
            vec3(0.42, 0.52, 0.24)
        };
        blots.push((d, 0.05 + 0.12 * r.next(), c * (0.7 + 0.6 * r.next())));
    }
    move |d: Vec3| {
        let mut c = vec3(0.035, 0.070, 0.022).lerp(vec3(0.12, 0.19, 0.08), smooth(-0.5, 0.4, d.y));
        for (at, size, colour) in &blots {
            c = c.lerp(*colour, 0.55 * smooth(1.25, 0.55, d.distance(*at) / size));
        }
        c
    }
}

/// A salt lagoon from above in the morning: shallows over sand and weed, and a
/// line of mangroves before low hills.
fn shallows(d: Vec3, gone: Vec2) -> Vec3 {
    let one = |d: Vec3| {
        let a = d.x.atan2(d.z);
        let air = |up: f32| {
            let warm = vec3(0.92, 0.78, 0.66).lerp(vec3(0.62, 0.74, 0.86), smooth(0.0, 0.16, up));
            warm.lerp(vec3(0.16, 0.36, 0.70), smooth(0.08, 0.8, up))
        };
        let hill = 0.022 + 0.030 * macaw::noise(vec2(a * 2.1, 9.0));
        let trees = 0.006 + 0.004 * macaw::noise(vec2(a * 60.0, 2.0));
        if d.y > hill.max(trees) {
            let veil = macaw::noise(vec2(a * 2.6, d.y * 13.0))
                + 0.6 * macaw::noise(vec2(a * 8.0, d.y * 40.0));
            return air(d.y).lerp(
                vec3(0.98, 0.93, 0.90),
                0.5 * smooth(0.1, 1.0, veil) * smooth(0.02, 0.2, d.y),
            );
        }
        if d.y > trees {
            return vec3(0.50, 0.55, 0.63);
        }
        if d.y > 0.0 {
            return vec3(0.17, 0.21, 0.16);
        }
        let far = 1.0 / (0.012 - d.y);
        let p = vec2(d.x, d.z).normalize() * far * 9.0 + gone;
        let bed = macaw::noise(p * 0.35) + 0.6 * macaw::noise(p * 0.9 + 3.0);
        let weed = smooth(0.15, 0.7, macaw::noise(p * 0.55 + 21.0));
        let sand = vec3(0.30, 0.40, 0.34).lerp(vec3(0.52, 0.50, 0.38), smooth(-0.2, 0.9, bed));
        let sand = sand.lerp(vec3(0.07, 0.15, 0.13), weed * 0.75);
        let wave = 0.5 + 0.5 * macaw::noise(p * vec2(7.0, 3.0));
        let shine = (1.0 + d.y).powi(5).clamp(0.02, 0.92);
        let up = -d.y + 0.05 * wave;
        sand.lerp(air(up), (shine * 0.9 + 0.05 * wave).min(0.95))
    };
    let (x, y) = d.any_orthonormal_pair();
    (0..10)
        .map(|i| {
            let (s, c) = (i as f32 * 2.4).sin_cos();
            let r = 0.0050 * ((i as f32 + 0.5) / 10.0).sqrt();
            one((d + (x * c + y * s) * r).normalize()) / 10.0
        })
        .sum()
}

/// Rain forest from above, miles of it, going pale towards the hills.
fn canopy(d: Vec3, gone: Vec2) -> Vec3 {
    let one = |d: Vec3| {
        let a = d.x.atan2(d.z);
        let hill =
            0.020 * macaw::noise(vec2(a * 2.6, 1.0)) + 0.012 * macaw::noise(vec2(a * 7.0, 5.0));
        let ridge = 0.035 * macaw::noise(vec2(a * 1.7, 9.0)) + 0.02;
        let haze = vec3(0.60, 0.72, 0.84);
        if d.y > hill.max(ridge) {
            let cloud = smooth(
                0.0,
                0.9,
                macaw::noise(vec2(a * 3.0, d.y * 9.0))
                    + 0.6 * macaw::noise(vec2(a * 9.0, d.y * 26.0)),
            );
            let blue = haze.lerp(vec3(0.13, 0.33, 0.72), smooth(0.0, 0.7, d.y));
            return blue.lerp(
                vec3(0.95, 0.95, 0.95),
                cloud * 0.55 * smooth(0.02, 0.2, d.y),
            );
        }
        if d.y > hill {
            return haze * 0.72;
        }
        let far = 1.0 / (0.02 + hill - d.y);
        let p = vec2(d.x, d.z).normalize() * far * 9.0 + gone;
        let crown = macaw::noise(p * 2.2) + 0.6 * macaw::noise(p * 5.1 + 3.0);
        let kind = macaw::noise(p * 1.1 + 40.0);
        let green =
            vec3(0.030, 0.075, 0.016).lerp(vec3(0.115, 0.190, 0.030), smooth(-0.7, 0.9, crown));
        let green = green.lerp(vec3(0.16, 0.17, 0.05), smooth(0.4, 0.9, kind) * 0.5);
        green.lerp(haze * 0.72, smooth(4.0, 42.0, far) * 0.9)
    };
    let (x, y) = d.any_orthonormal_pair();
    (0..10)
        .map(|i| {
            let (s, c) = (i as f32 * 2.4).sin_cos();
            let r = 0.0060 * ((i as f32 + 0.5) / 10.0).sqrt();
            one((d + (x * c + y * s) * r).normalize()) / 10.0
        })
        .sum()
}

fn parrot(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let tall = matches!(what, "macaw" | "macaw-inside" | "macaw-muscles");
    let (w, h) = if tall { (h, w) } else { (w, h) };
    let start = std::time::Instant::now();
    let mut bird = macaw::Macaw::new(
        match what {
            "macaw-fly" => Some(0.93),
            "macaw-under" => Some(0.16),
            _ => None,
        },
        match what {
            "macaw-inside" => 0,
            "macaw-muscles" => 1,
            _ => 2,
        },
        &mut Rng(3),
    );
    println!("{} triangles", bird.tris.len());
    let (eye, to, view, open) = match what {
        "macaw" => (
            vec3(1380.0, 330.0, -560.0),
            vec3(0.0, -232.0, -140.0),
            0.44,
            8.0,
        ),
        "macaw-front" => (vec3(60.0, 40.0, 640.0), vec3(0.0, -14.0, 0.0), 0.22, 3.5),
        "macaw-head" => (
            vec3(620.0, 60.0, 130.0),
            vec3(10.0, -14.0, -18.0),
            0.26,
            3.5,
        ),
        "macaw-inside" | "macaw-muscles" => (
            vec3(1750.0, 40.0, 130.0),
            vec3(0.0, -126.0, -72.0),
            0.235,
            4.0,
        ),
        "macaw-fly" => (
            vec3(3500.0, 560.0, 2300.0),
            vec3(0.0, 40.0, -180.0),
            0.235,
            9.0,
        ),
        "macaw-under" => (
            vec3(2200.0, -2600.0, 2600.0),
            vec3(0.0, -10.0, -190.0),
            0.25,
            9.0,
        ),
        "macaw-wing" => {
            let to = bird.place(190.0, 1.0);
            (to + vec3(620.0, 190.0, -230.0), to, 0.30, 3.0)
        }
        _ => {
            let to = bird.place(182.0, 0.9);
            (to + vec3(300.0, 100.0, -120.0), to, 0.055, 0.6)
        }
    };
    let ahead = (to - eye).normalize();
    let garden = garden(9, ahead);
    let air = matches!(what, "macaw-fly" | "macaw-under");
    let backdrop = |d: Vec3| {
        if air {
            canopy(d, Vec2::ZERO)
        } else {
            garden(d)
        }
    };
    let sky = |d: Vec3| {
        vec3(0.10, 0.13, 0.05).lerp(vec3(0.66, 0.80, 0.98), smooth(-0.25, 0.55, d.y)) * 0.95
    };
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, front: bool, fine: f32| bird.matter(k, c, front, fine);
    let sun = (
        vec3(0.75, 0.85, 0.30),
        vec3(3.3, 3.0, 2.5) * PI * 0.80,
        0.04,
    );
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length() - if what == "macaw" { 40.0 } else { 20.0 },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// Two birds as a game has them, over the forest: picture `i` of a film with
/// 24 a second.
fn film(out: &str, who: &str, i: usize, (w, h): (usize, usize), rays: usize) {
    let (body, flight, size) = flyer(who);
    let size = size / 0.40;
    let time = i as f32 / 24.0;
    let mut birds: [foreplay_fauna::wing::Flight; 2] = [
        flight(vec3(0.0, 0.0, 0.0), 0.0, 9.2),
        flight(vec3(1.5, 0.5, -1.3), 0.0, 31.0),
    ];
    let mut eye = Vec3::ZERO;
    let mut near = Vec3::ZERO;
    let mut tris = Vec::new();
    for (k, bird) in birds.iter_mut().enumerate() {
        // A wide circle to their left.
        let centre = vec3(-60.0, 0.4 * k as f32, 0.0);
        let steps = (time * 240.0) as usize + 480;
        for _ in 0..steps {
            bird.step(1.0 / 240.0, centre, 60.0 + 1.5 * k as f32);
        }
        if k == 0 {
            near = bird.at;
            let ahead = vec3(bird.yaw.sin(), 0.0, bird.yaw.cos());
            let left = vec3(ahead.z, 0.0, -ahead.x);
            // The camera drifts from beside them to before and above them.
            let t = smooth(0.0, 4.5, time);
            eye = near
                + (left * (3.9 - 0.9 * t) + ahead * (0.7 + 2.0 * t) + Vec3::Y * (0.1 + 1.1 * t))
                    * size;
        }
        if k == 1 {
            // It keeps by the first, a little behind and beyond it.
            let ahead = vec3(bird.yaw.sin(), 0.0, bird.yaw.cos());
            let left = vec3(ahead.z, 0.0, -ahead.x);
            let sway = vec2((time * 0.9).sin(), (time * 1.3 + 1.0).sin()) * 0.08;
            bird.at =
                near + (Vec3::Y * (0.30 + sway.y) - ahead * (0.75 + sway.x) - left * 0.95) * size;
        }
        let posed = body.posed(&bird.pose());
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| Corner {
                p: posed[k as usize].0,
                n: posed[k as usize].1,
                colour: body.vertices[k as usize].colour,
                uv: vec2(body.vertices[k as usize].rough, 0.0),
            });
            tris.push(Tri { c, kind: 1 });
        }
    }
    let to = near + (birds[1].at - near) * 0.42;
    let gone = vec2(near.x, near.z) * 0.9;
    let sea = who == "flamingo";
    let backdrop = |d: Vec3| {
        if sea {
            shallows(d, gone)
        } else {
            canopy(d, gone)
        }
    };
    let below = if sea {
        vec3(0.34, 0.36, 0.32)
    } else {
        vec3(0.10, 0.13, 0.05)
    };
    let sky = |d: Vec3| below.lerp(vec3(0.66, 0.80, 0.98), smooth(-0.25, 0.55, d.y)) * 0.95;
    let sun = (
        vec3(0.75, 0.85, 0.30),
        vec3(3.3, 3.0, 2.5) * PI * 0.80,
        0.04,
    );
    let matter = |_: u16, c: &Corner, _: bool, _: f32| {
        Some(trace::Matter {
            colour: c.colour,
            through: c.colour * 0.2,
            rough: c.uv.x,
            gloss: 0.03,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view: 0.34,
        open: 0.0,
        focus: (to - eye).length(),
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}

/// A fish as a game has it: five moments of its way, or with `-near` one close
/// by, or with `-bite` the head of one that bites.
fn shoal(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::{Pose, batray, dolphin, garibaldi, leopard, salmon, turtle, whale};
    // Goes on for so many pictures, and is then put where it is wanted.
    macro_rules! gone {
        ($one:expr, $way:ident => $swims:expr, $i:ident, $at:ident, $n:ident) => {{
            let mut one = $one;
            let place = if $i < 3 {
                vec3(0.0, 0.0, 60.0)
            } else {
                vec3(40.0, 0.0, 9.0)
            };
            for _ in 0..$n {
                one.step(1.0 / 60.0, place, $i != 0);
            }
            let $way = &mut one;
            $swims.at = $at;
            $swims.yaw -= if $i < 3 { 0.0 } else { 0.8 };
            one.pose()
        }};
    }
    type Goes = fn(usize, Vec3, usize) -> Pose;
    let (body, goes): (_, Goes) = if what.starts_with("game-leopard") {
        (
            leopard::grow(),
            |i, at, n| gone!(leopard::swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-whaleshark") {
        (
            foreplay_fauna::whale_shark::WHALE_SHARK.grow(),
            |i, at, n| gone!(biter(&foreplay_fauna::whale_shark::WHALE_SHARK, i, at), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-goblin") {
        (
            foreplay_fauna::goblin_shark::GOBLIN.grow(),
            |i, at, n| gone!(biter(&foreplay_fauna::goblin_shark::GOBLIN, i, at), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-humpback") {
        (
            foreplay_fauna::humpback::HUMPBACK.grow(false),
            |i, at, n| gone!(foreplay_fauna::humpback::HUMPBACK.swimmer(false, at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-whale-calf") {
        (
            whale::grow(true),
            |i, at, n| gone!(whale::swimmer(true, at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-whale") {
        (
            whale::grow(false),
            |i, at, n| gone!(whale::swimmer(false, at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-turtle") {
        (
            turtle::grow(),
            |i, at, n| gone!(turtle::Rower::new(at, 0.0, 0.17 * i as f32), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-orca") {
        (
            dolphin::ORCA_BULL.grow(),
            |i, at, n| gone!(dolphin::ORCA_BULL.swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-manatee") {
        use foreplay_fauna::manatee_life;
        (
            manatee_life::grow(),
            |i, at, n| gone!(manatee_life::swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-beluga") {
        (
            dolphin::BELUGA.grow(),
            |i, at, n| gone!(dolphin::BELUGA.swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-sperm") {
        (
            dolphin::SPERM_BULL.grow(),
            |i, at, n| gone!(dolphin::SPERM_BULL.swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-white") {
        (
            foreplay_fauna::shark::GREAT_WHITE.grow(),
            |i, at, n| gone!(biter(&foreplay_fauna::shark::GREAT_WHITE, i, at), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-megalodon") {
        (
            foreplay_fauna::megalodon::MEGALODON.grow(),
            |i, at, n| gone!(biter(&foreplay_fauna::megalodon::MEGALODON, i, at), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-hammer") {
        (
            foreplay_fauna::hammerhead::GREAT_HAMMERHEAD.grow(),
            |i, at, n| gone!(biter(&foreplay_fauna::hammerhead::GREAT_HAMMERHEAD, i, at), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-reef") {
        (
            foreplay_fauna::reef_shark::GREY_REEF.grow(),
            |i, at, n| gone!(biter(&foreplay_fauna::reef_shark::GREY_REEF, i, at), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-dolphin") {
        (
            dolphin::BOTTLENOSE.grow(),
            |i, at, n| gone!(dolphin::BOTTLENOSE.swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-koi") {
        use foreplay_fauna::bony::{Near, koi::KOI};
        (
            KOI.grow(Near::Close),
            |i, at, n| gone!(KOI.swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-salmon") {
        (
            salmon::grow(),
            |i, at, n| gone!(salmon::swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    } else if what.starts_with("game-batray") {
        (
            batray::grow(),
            |i, at, n| gone!(batray::Ray::new(at, 0.0, 0.17 * i as f32), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-stingray") {
        (
            foreplay_fauna::stingray::STINGRAY.grow(),
            |i, at, n| gone!(foreplay_fauna::stingray::STINGRAY.swimmer(at, 0.0, 0.17 * i as f32), w => w.way, i, at, n),
        )
    } else if what.starts_with("game-manta") {
        (
            foreplay_fauna::manta::MANTA.grow(),
            |i, at, n| gone!(foreplay_fauna::manta::MANTA.swimmer(at, 0.0, 0.17 * i as f32), w => w.way, i, at, n),
        )
    } else {
        (
            garibaldi::grow(),
            |i, at, n| gone!(garibaldi::swimmer(at, 0.0, 0.17 * i as f32), w => w, i, at, n),
        )
    };
    let bite = what.ends_with("bite");
    let face = what.ends_with("face");
    let close = bite || face || what.ends_with("near");
    let zs = body.vertices.iter().map(|v| v.pos.z);
    let long = zs.clone().fold(f32::MIN, f32::max) - zs.fold(f32::MAX, f32::min);
    let mut tris = Vec::new();
    for i in 0..if close { 1 } else { 6 } {
        let at = vec3(0.0, (i / 3) as f32 * -0.95, (i % 3) as f32 * 1.35) * long;
        let posed = body.posed(&goes(
            i + usize::from(bite),
            at,
            if close { 20 } else { 30 + 23 * i },
        ));
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| Corner {
                p: posed[k as usize].0,
                n: posed[k as usize].1,
                colour: body.vertices[k as usize].colour,
                uv: vec2(body.vertices[k as usize].rough, 0.0),
            });
            tris.push(Tri { c, kind: 1 });
        }
    }
    let (to, view) = if bite || face {
        (vec3(0.0, -0.01, 0.20) * long, 0.075)
    } else if close {
        (vec3(0.0, 0.0, -0.08) * long, 0.23)
    } else {
        (vec3(0.0, -0.45, 1.3) * long, 0.70)
    };
    let eye = if bite {
        to + vec3(3.6, -0.9, 3.6) * long
    } else if face {
        to + vec3(5.1, -0.4, 1.0) * long
    } else {
        to + vec3(5.0, if what.ends_with("top") { 5.0 } else { 0.9 }, 1.6) * long
    };
    let sky =
        |d: Vec3| vec3(0.02, 0.13, 0.20).lerp(vec3(0.30, 0.72, 0.80), smooth(-0.5, 0.9, d.y)) * 0.9;
    let sun = (vec3(0.45, 0.85, 0.25), vec3(2.6, 2.9, 2.6) * PI * 0.7, 0.05);
    let matter = |_: u16, c: &Corner, _: bool, _: f32| {
        Some(trace::Matter {
            colour: c.colour,
            through: Vec3::ZERO,
            rough: c.uv.x,
            gloss: 0.03,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open: 0.0,
        focus: (to - eye).length(),
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}

/// Sea otters as a game has them: `game-otter` shows one at rest, one that
/// rubs its face, one under way and one rolling over; `-near` and `-face` the
/// first from close by.
fn raft(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::sea_otter::{self, Raft};
    let body = sea_otter::grow(60_000);
    println!("{} triangles", body.indices.len() / 3);
    let one = !what.ends_with("otter");
    let swell = |p: Vec2| {
        0.030 * (p.x * 2.1 + 0.6 * p.y).sin()
            + 0.022 * (p.y * 3.3 - p.x).sin()
            + 0.006 * (p.x * 9.0 + 1.7 * (p.y * 5.0).sin()).sin()
            + 0.004 * (p.y * 14.0 + 1.3 * (p.x * 8.0).sin()).sin()
    };
    let mut tris = Vec::new();
    for i in 0..if one { 1 } else { 4 } {
        let at = vec3((i % 2) as f32 * 1.35, 0.0, (i / 2) as f32 * -1.1);
        let start = [2.0, 14.0, 3.0, 22.5][i];
        let mut otter = Raft::new(at, 0.0, start);
        let place = if i == 2 { at + Vec3::Z * 90.0 } else { at };
        for _ in 0..[120, 240, 200, 100][i] {
            otter.step(1.0 / 60.0, place, swell);
        }
        otter.at = at + Vec3::Y * swell(vec2(at.x, at.z));
        otter.yaw = -1.9;
        let posed = body.posed(&otter.pose());
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| {
                let k = k as usize;
                Corner {
                    p: posed[k].0,
                    n: posed[k].1,
                    colour: body.vertices[k].colour,
                    uv: vec2(body.vertices[k].rough, 0.0),
                }
            });
            tris.push(Tri { c, kind: 1 });
        }
    }
    sheet(&mut tris, 2, 700, 700, |u, v| {
        let far = |t: f32| (t * 2.0 - 1.0) * (2.0 + 26.0 * (t * 2.0 - 1.0).powi(4));
        let p = vec2(0.6 + far(u), -0.6 + far(v));
        let e = 0.004;
        let n = vec3(
            swell(p - Vec2::X * e) - swell(p + Vec2::X * e),
            2.0 * e,
            swell(p - Vec2::Y * e) - swell(p + Vec2::Y * e),
        );
        corner(vec3(p.x, swell(p), p.y), n.normalize(), Vec3::ZERO)
    });
    let (from, to, view) = match what {
        "game-otter-face" => (vec3(0.75, 0.55, 1.2), vec3(-0.17, 0.09, -0.05), 0.17),
        "game-otter-near" => (vec3(0.7, 0.75, 1.5), vec3(0.22, 0.02, 0.08), 0.42),
        _ => (vec3(0.9, 1.5, 2.9), vec3(0.80, 0.0, -0.45), 0.46),
    };
    let sky =
        |d: Vec3| vec3(0.62, 0.68, 0.72).lerp(vec3(0.24, 0.42, 0.68), smooth(0.0, 0.6, d.y)) * 0.95;
    let sun = (
        vec3(-0.55, 0.62, 0.35),
        vec3(3.6, 3.1, 2.5) * PI * 0.7,
        0.03,
    );
    let matter = |k: u16, c: &Corner, _: bool, _: f32| {
        let water = k == 2;
        Some(Matter {
            colour: if water {
                vec3(0.010, 0.030, 0.034)
            } else {
                c.colour
            },
            through: Vec3::ZERO,
            rough: if water { 0.03 } else { c.uv.x },
            gloss: if water { 0.02 } else { 0.035 },
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye: to + from,
        to,
        view,
        open: 0.0,
        focus: from.length(),
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.8);
}

/// Honey bees as a game has them, in millimetres: `game-bee` shows four in the
/// air and two that stand, `-near` one in the air, `-sits` one that stands.
fn swarm(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::honey_bee::{self, Buzz};
    let (body, wings) = honey_bee::grow();
    println!(
        "{} triangles",
        (body.indices.len() + wings.body.indices.len()) / 3
    );
    let sits = what.ends_with("sits");
    let one = sits || what.ends_with("near");
    let mut tris = Vec::new();
    for i in 0..if one { 1 } else { 6 } {
        let mut bee = Buzz::new(Vec3::ZERO, 0.0, 2.0 + 0.9 * i as f32);
        for _ in 0..90 + i {
            let place = if i < 4 { Vec3::ZERO } else { Vec3::Y * -0.0037 };
            bee.step(1.0 / 60.0, place, sits || i > 3);
        }
        bee.at = vec3((i % 3) as f32 * 0.024, (i / 3) as f32 * -0.020, 0.0);
        bee.yaw = 0.75;
        let pose = bee.pose();
        for (body, stop) in [(&body, None), (&wings.body, Some(&wings.stop))] {
            let posed = body.posed(&pose);
            for t in body.indices.chunks_exact(3) {
                let c = [t[0], t[1], t[2]].map(|k| {
                    let k = k as usize;
                    Corner {
                        p: posed[k].0 * 1000.0,
                        n: posed[k].1,
                        colour: body.vertices[k].colour,
                        uv: vec2(body.vertices[k].rough, stop.map_or(1.0, |s| s[k])),
                    }
                });
                tris.push(Tri { c, kind: 1 });
            }
        }
    }
    let (to, view) = if one {
        (vec3(-1.5, 0.0, -1.5), 0.17)
    } else {
        (vec3(23.0, -11.0, 0.0), 0.62)
    };
    let eye = to + vec3(0.25, 0.42, 1.0) * 95.0;
    let sky = |d: Vec3| {
        vec3(0.20, 0.27, 0.10).lerp(vec3(0.50, 0.62, 0.72), smooth(-0.35, 0.65, d.y)) * 0.9
    };
    let sun = (vec3(0.5, 0.8, 0.6), vec3(3.5, 3.1, 2.6) * PI * 0.6, 0.03);
    let matter = |_: u16, c: &Corner, _: bool, _: f32| {
        // Clear wings let most of the light by.
        let salt = c.p * 9973.0;
        let luck = (salt.x.sin() * 43758.547 + salt.y.sin() * 22578.146 + salt.z.sin() * 19642.35)
            .rem_euclid(1.0);
        (luck <= c.uv.y).then_some(Matter {
            colour: c.colour,
            through: Vec3::ZERO,
            rough: c.uv.x,
            gloss: 0.045,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open: 0.0,
        focus: (to - eye).length(),
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}

/// The smallest flyers as a game has them, `game-hummingbird`, `-ruby`,
/// `-monarch` and `-morpho`: six moments, or with `-near` one close by.
fn small(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::butterfly::{self, Flutter};
    use foreplay_fauna::hummingbird::{self, Hover};
    let kind = if what.contains("morpho") {
        butterfly::Kind::Morpho
    } else {
        butterfly::Kind::Monarch
    };
    let flutters = what.contains("morpho") || what.contains("monarch");
    let body = if flutters {
        butterfly::grow(kind)
    } else if what.contains("ruby") {
        hummingbird::grow(hummingbird::Kind::Ruby)
    } else {
        hummingbird::grow(hummingbird::Kind::Anna)
    };
    println!(
        "{} vertices, {} triangles",
        body.vertices.len(),
        body.indices.len() / 3
    );
    let close = what.ends_with("near");
    let mut tris = Vec::new();
    for i in 0..if close { 1 } else { 6 } {
        let at = vec3((i % 3) as f32 * 0.12, (i / 3) as f32 * -0.11, 0.0);
        let phase = [0.08, 0.27, 0.48, 0.60, 0.78, 0.25][i];
        let pose = if flutters {
            let mut one = Flutter::new(kind, at, 0.7, 2.0 + 0.9 * i as f32);
            // The last two sit.
            for _ in 0..if i < 4 { 0 } else { 120 } {
                one.step(1.0 / 60.0, at, true);
            }
            (one.yaw, one.phase) = (0.7, phase);
            one.pose()
        } else {
            let mut bird = Hover::new(at, 0.9, 2.0 + i as f32);
            if i == 5 {
                for _ in 0..40 {
                    bird.step(1.0 / 60.0, vec3(9.0, 0.0, 9.0), Vec3::ZERO);
                }
            }
            (bird.at, bird.yaw, bird.phase) = (at, 0.9, phase);
            bird.pose()
        };
        let posed = body.posed(&pose);
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| Corner {
                p: posed[k as usize].0 * 1000.0,
                n: posed[k as usize].1,
                colour: body.vertices[k as usize].colour,
                uv: vec2(body.vertices[k as usize].rough, 0.0),
            });
            tris.push(Tri { c, kind: 1 });
        }
    }
    let (to, view) = match (close, flutters) {
        (true, true) => (vec3(0.0, 12.0, 0.0), 0.14),
        (true, false) => (vec3(0.0, -14.0, 0.0), 0.11),
        (_, true) => (vec3(120.0, -35.0, 0.0), 0.42),
        _ => (vec3(125.0, -70.0, 0.0), 0.42),
    };
    let eye = to + vec3(0.12, if flutters { 0.7 } else { 0.10 }, 1.0) * 800.0;
    let sky = |d: Vec3| vec3(0.42, 0.55, 0.78) * (0.7 + 0.3 * d.y) * 0.9;
    let sun = (vec3(0.5, 0.75, 0.75), vec3(3.5, 3.1, 2.6) * PI * 0.6, 0.03);
    let matter = |_: u16, c: &Corner, _: bool, _: f32| {
        Some(trace::Matter {
            colour: c.colour,
            through: c.colour * 0.3,
            rough: c.uv.x,
            gloss: 0.03,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open: 0.0,
        focus: (to - eye).length(),
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}

type Fly = fn(Vec3, f32, f32) -> foreplay_fauna::wing::Flight;

/// The body of a bird that flies in a game, its flight, and how large it is
/// against a condor.
fn flyer(who: &str) -> (foreplay_fauna::Body, Fly, f32) {
    use foreplay_fauna::{condor, flamingo, macaw, owl, toucan};
    match who {
        "macaw" => (macaw::grow(), macaw::flight, 0.40),
        "crow" => (
            foreplay_fauna::crow::grow(),
            foreplay_fauna::crow::flight,
            0.34,
        ),
        "owl" => (owl::grow(), owl::flight, 0.50),
        "toucan" => (toucan::grow(), toucan::flight, 0.27),
        "flamingo" => (flamingo::grow(), flamingo::flight, 0.62),
        _ => (condor::grow(), condor::flight, 1.0),
    }
}

/// A bird as a game has it, in air of nothing but light.
fn aloft(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let who = what.split('-').nth(1).unwrap_or("condor");
    let (body, flight, size) = flyer(who);
    let small = size < 1.0;
    println!(
        "{} vertices, {} triangles",
        body.vertices.len(),
        body.indices.len() / 3
    );
    let mut tris = Vec::new();
    // On still wings, and at three moments of a beat.
    for i in 0..4 {
        let mut bird = flight(Vec3::ZERO, 0.0, 1.0);
        let at = vec3((i % 2) as f32 * 3.4, 0.0, (i / 2) as f32 * 2.2) * size;
        if i == 0 {
            bird.bank = 0.4;
        } else {
            for _ in 0..240 + if small { 8 } else { 16 } * i {
                bird.step(1.0 / 120.0, Vec3::Y * 1.0e3, 1.0e6);
            }
            bird.bank = 0.0;
        }
        (bird.at, bird.yaw) = (at, 0.0);
        let posed = body.posed(&bird.pose());
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| Corner {
                p: posed[k as usize].0,
                n: posed[k as usize].1,
                colour: body.vertices[k as usize].colour,
                uv: vec2(body.vertices[k as usize].rough, 0.0),
            });
            tris.push(Tri { c, kind: 1 });
        }
    }
    let to = vec3(1.7, 0.0, 1.0) * size;
    let (eye, to, view) = match what.rsplit('-').next() {
        Some("top") => (to + vec3(3.0, 12.0, 9.0) * size, to, 0.42),
        Some("front") => (to + vec3(1.0, 1.0, 14.0) * size, to, 0.42),
        Some("near") => (vec3(1.1, 0.6, 2.0), vec3(0.0, 0.0, 0.1), 0.42),
        Some("head") if who == "flamingo" => (vec3(0.62, 0.05, 0.92), vec3(0.0, 0.01, 0.60), 0.42),
        Some("head") => (
            vec3(0.75, 0.10, 1.0) * size,
            vec3(0.0, 0.03, 0.10) * size,
            0.45,
        ),
        _ => (to + vec3(3.0, -12.0, 7.0) * size, to, 0.42),
    };
    let sky = |d: Vec3| vec3(0.42, 0.55, 0.78) * (0.7 + 0.3 * d.y) * 0.9;
    let sun = (vec3(0.5, 0.75, 0.45), vec3(3.5, 3.1, 2.6) * PI * 0.6, 0.03);
    let matter = |_: u16, c: &Corner, _: bool, _: f32| {
        Some(trace::Matter {
            colour: c.colour,
            through: Vec3::ZERO,
            rough: c.uv.x,
            gloss: 0.03,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open: 0.0,
        focus: (to - eye).length(),
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}

/// The four-legged ones that share one way of standing for their picture.
fn beast_of(what: &str) -> Option<Plan> {
    use foreplay_fauna::Breed;
    // `BREED=3` for the fourth one.
    let nth = std::env::var("BREED").ok().and_then(|b| b.parse().ok()).unwrap_or(0usize);
    let breed = Breed::ALL[nth % Breed::ALL.len()];
    Some(match what.split('-').next()? {
        "cow" => Plan::cow_of(5, breed),
        "boar" => Plan::boar(5),
        "bison" => Plan::bison(5),
        "buffalo" => Plan::buffalo(5),
        "wildebeest" => Plan::wildebeest(5),
        "gazelle" => Plan::gazelle(5),
        "bighorn" => Plan::bighorn(5),
        "llama" => Plan::llama(5),
        "giraffe" => Plan::giraffe(5),
        "pig" => Plan::pig_of(5, foreplay_fauna::Sty::ALL[nth % 5]),
        "calf" => Plan::calf(5, breed),
        "bull" => Plan::bull(5, breed),
        "wolf" | "wolf_female" => Plan::wolf_female(3),
        "wolf_male" => Plan::wolf_male(3),
        "wolf_lean" => Plan::wolf_lean(3, false),
        "wolf_lean_male" => Plan::wolf_lean(3, true),
        "labrador" => Plan::labrador(3),
        "shepherd" => Plan::german_shepherd(3),
        "coyote" => Plan::coyote(3),
        "coyote_lean" => Plan::coyote_lean(3),
        "hyena" => Plan::hyena(3),
        "fox" => Plan::fox(3),
        "fox_lean" => Plan::fox_lean(3),
        "foxtoon" => Plan::fox_cartoon(3),
        "husky" => Plan::husky(3),
        "dachshund" => Plan::dachshund(3),
        "greyhound" => Plan::greyhound(3),
        "bulldog" => Plan::bulldog(3),
        "bear" => Plan::bear(3),
        "polar_bear" => Plan::polar_bear(3),
        "raccoon" => Plan::raccoon(3),
        "lynx" => Plan::lynx(3),
        "puma" => Plan::puma(3),
        "lion" => Plan::lion(3),
        "lioness" => Plan::lioness(3),
        "tiger" => Plan::tiger(3),
        "whitetiger" => Plan::white_tiger(3),
        "leopard" => Plan::leopard(3),
        "bobcat" => Plan::bobcat(3),
        "house" => Plan::house_cat(&(&foreplay_fauna::house::SILVER_TABBY).into(), 3),
        what if let Some(b) = foreplay_fauna::house::ALL.iter().find(|b| b.name.replace(' ', "_") == what) => Plan::house_cat(&b.into(), 3),
        "mouse" => Plan::mouse(3),
        "rat" => Plan::rat(3),
        "horse" => Plan::horse(3),
        "zebra" => Plan::zebra(3),
        // It stands in the snow; `deersummer` on the forest floor.
        "deer" => Plan::deer(3).in_winter(1.0),
        "deerfall" => Plan::deer(3).in_winter(0.58),
        "deersummer" => Plan::deer(3),
        "buck" => Plan::buck(3),
        "hare" => Plan::hare(3, 0.0),
        "squirrel" => Plan::squirrel(3),
        "elk" => Plan::elk(3),
        "stag" => Plan::stag(3),
        "elkcow" => Plan::elk_cow(3),
        "snowhare" => Plan::hare(3, 1.0),
        "moulthare" => Plan::hare(3, 0.5),
        _ => return None,
    })
}

/// From where one of the photographs in `tools/marks` was taken: `CAMERA` is
/// what `photo_points.py camera` says of it, two directions (to the camera and
/// up) and the middle of the picture on the skull, and its height in metres.
/// An eleventh number is how far away the camera stood. A cat whose face was
/// solved from photographs takes `FACE` instead, see [`face_like`].
fn like(plan: &Plan, beast: &beast::Beast) -> (Vec3, Vec3, f32) {
    if let Ok(said) = std::env::var("FACE") {
        return face_like(plan, beast, &said);
    }
    let said = std::env::var("CAMERA").expect("CAMERA from photo_points.py camera");
    let n: Vec<f32> = said.split(',').map(|v| v.parse().unwrap()).collect();
    let (turn, start) = beast.posed;
    let back = turn * vec3(n[0], n[1], n[2]);
    let up = turn * vec3(n[3], n[4], n[5]);
    let to = start + turn * vec3(n[6], n[7], n[8]);
    let right = Vec3::Y.cross(back).normalize();
    println!(
        "turn the picture by {:.1} degrees",
        up.dot(right).atan2(up.dot(back.cross(right))).to_degrees()
    );
    // To take what `PROBE` finds back to the head at rest.
    println!("posed {:?} {:?}", turn.to_array(), start.to_array());
    let far = n.get(10).copied().unwrap_or(2.2);
    (to + back * far, to, n[9] / far)
}

/// `FACE` is the camera that `tools/cat_face.py` knows of a photograph: yaw,
/// pitch and roll, the logarithm of pixels in a millimetre, where the zero of
/// the face lies on the photograph, and the middle and height of the piece that
/// is drawn. `TRACE=X,Y;X,Y` says where on the face these pixels are.
fn face_like(plan: &Plan, beast: &beast::Beast, said: &str) -> (Vec3, Vec3, f32) {
    let n: Vec<f32> = said.split(',').map(|v| v.trim().parse().expect("a number")).collect();
    let [yaw, pitch, roll, scale, x, y, across, down, high] = n[..] else { panic!("FACE is nine numbers") };
    // A row of the camera's turn is a direction on the head: out, up, ahead.
    let seen = Quat::from_rotation_z(roll) * Quat::from_rotation_x(pitch) * Quat::from_rotation_y(yaw);
    let px = scale.exp();
    let at = |mm: Vec3| plan.face_at([mm.x, mm.z, mm.y]).expect("a cat whose face was solved from photographs");
    let zero = at(Vec3::ZERO);
    let own = |way: Vec3| seen.inverse() * way;
    let eye = plan.face_mm(plan.eyes[0]).expect("a face")[0];
    let deep = (seen * vec3(eye.x, eye.z, eye.y)).z;
    let to = at(own(vec3((across - x) / px, (y - down) / px, deep)));
    let big = at(Vec3::X).distance(zero);
    let (turn, start) = beast.posed;
    let back = turn * ((at(own(Vec3::Z)) - zero) / big);
    let up = turn * ((at(own(Vec3::Y)) - zero) / big);
    let right = Vec3::Y.cross(back).normalize();
    let lean = up.dot(right).atan2(up.dot(back.cross(right)));
    println!("turn the picture by {:.1} degrees", lean.to_degrees());
    if let Ok(all) = std::env::var("TRACE") {
        let (s, c) = lean.sin_cos();
        let one = |p: &str| {
            let (u, v) = p.split_once(',').expect("X,Y");
            let (u, v): (f32, f32) = (u.trim().parse().expect("a number"), v.trim().parse().expect("a number"));
            let (u, v) = ((u - across) / high, (down - v) / high);
            [c * u + s * v, c * v - s * u]
        };
        let plan = plan.clone();
        let say = move |p: Vec3| {
            let [own, then] = plan.face_mm(turn.inverse() * (p - start)).expect("a face");
            format!("{:.1},{:.1},{:.1} own {:.1},{:.1},{:.1}", then.x, then.y, then.z, own.x, own.y, own.z)
        };
        let _ = trace::ASKED.set((all.split(';').map(one).collect(), Box::new(say)));
    }
    let (to, far) = (start + turn * to, 2.2);
    (to + back * far, to, high / px * big / far)
}

fn winter(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let plan = beast_of(what).expect("one that stands in the snow");
    let plan = if std::env::var_os("GAPE").is_some() { plan.with_jaws() } else { plan };
    let view = what.split_once('-').map_or("", |v| v.1);
    // As many times as long as the head of the wolf as its own is.
    let skull = plan.bones[foreplay_fauna::bone::HEAD];
    println!("size {}", plan.skin.size);
    let k = skull.head.distance(skull.tail) / 0.29;
    let farm = beast::grazes(plan.name);
    let close = matches!(view, "head" | "front" | "face" | "lids" | "bust");
    let (cell, hairs) = match view {
        "bare" => (0.006, 0),
        "head" | "like" | "bust" => (0.0018, 3_200_000),
        "lids" => (0.0013, 2_400_000),
        "paws" => (0.0023, 1_600_000),
        // Its wet nose has a clear edge.
        "front" if what == "elk-front" => (0.0018, 1_800_000),
        _ if close => (0.0024, 1_800_000),
        // Small enough for the fingers of a squirrel.
        _ if what == "squirrel" => (0.0026, 2_400_000),
        _ => (0.005, 2_400_000),
    };
    // `DRAFT=1` for a quick look: a third of the hairs.
    // Its head is a small part of it, and the net is laid through all of it.
    let cell = match plan.name {
        "house cat" => 1.5 * cell,
        "bobcat" => 1.3 * cell,
        _ => cell,
    };
    // His mane is long and thick.
    let hairs = if plan.name == "lion" { hairs / 5 * if std::env::var_os("DRAFT").is_some() { 10 } else { 6 } } else { hairs };
    let hairs = if std::env::var_os("DRAFT").is_some() {
        hairs / 3
    } else {
        hairs
    };
    // Places on the face are looked for on its skin, which need not be fine.
    let (cell, hairs) = if std::env::var_os("TRACE").is_some() { (0.004, 0) } else { (cell, hairs) };
    let near = if view == "paws" {
        f32::NAN
    } else if matches!(view, "head" | "like" | "bust") {
        skull.head.z - 1.3 * k
    } else if close {
        skull.head.z - 0.465 * k
    } else {
        -9.0
    };
    // The brown hare has the forest floor under it, not snow.
    let summer = ["tiger", "whitetiger", "hare", "squirrel", "elk", "stag", "mouse", "rat", "deersummer", "deerfall"]
        .iter()
        .any(|n| what.starts_with(n)) || plan.name == "house cat";
    // `WALK=3.4`: from the side it walks, and is drawn after so many seconds.
    let walk = std::env::var("WALK").ok().map(|t| t.parse().expect("WALK is seconds"));
    let mut beast = beast::Beast::new(&plan, cell * k, hairs, near, walk.unwrap_or(3.62), (summer, matches!(view, "side" | "paws") && walk.is_none()), &mut Rng(3));
    // Some were taken from below: the ground makes room.
    if view == "like" {
        for t in beast.tris.iter_mut().filter(|t| matches!(t.kind, beast::SNOW | beast::TRUNK | beast::EARTH | beast::GRASS)) {
            t.c.iter_mut().for_each(|c| c.p.y -= 2.0);
        }
    }
    if std::env::var_os("PLAIN").is_some() || what == "fox-like" {
        beast.tris.retain(|t| !matches!(t.kind, beast::SNOW | beast::TRUNK | beast::EARTH | beast::GRASS));
    }
    println!(
        "{} triangles, {:.1} s",
        beast.tris.len(),
        start.elapsed().as_secs_f32()
    );
    let at = beast.body;
    // A hare is looked at from as near as it is small.
    let far = match plan.name {
        "snowshoe hare" => 0.235,
        "red squirrel" => 0.138,
        "house mouse" => 0.064,
        "brown rat" => 0.142,
        "coyote" => 0.74,
        "house cat" => 0.40 * plan.skin.size / 0.36,
        "red fox" | "cartoon fox" => 0.52,
        "raccoon" => 0.42,
        "bull elk" => 2.45,
        "red stag" => 1.90,
        "cow elk" => 1.75,
        "dog" => (plan.bones[foreplay_fauna::bone::CHEST].head.y / 0.58).max(0.52),
        // Any other big one from further off.
        _ => (plan.bones[foreplay_fauna::bone::CHEST].head.y / 0.58).max(0.8),
    };
    let level = (beast.ahead * vec3(1.0, 0.0, 1.0)).normalize();
    let left = Vec3::Y.cross(level);
    // How big the whole animal is beside a wolf.
    let g = if farm { plan.hip / 0.72 } else { 1.0 };
    let view_is = view;
    // A long neck needs the picture farther ahead.
    let ahead = if plan.name == "polar bear" { 0.24 } else { 0.0 };
    let (eye, to, view, open) = match view {
        "lids" => {
            let to = beast.eye;
            let way = (left + level * 0.42 + Vec3::Y * 0.06).normalize();
            (to + way * 0.62 * k, to, 0.17, 0.0015 * k)
        }
        "side" if farm => (
            at + left * 4.4 * g + (beast.head - at) * vec3(0.40, 0.0, 0.40),
            at + (beast.head - at) * vec3(0.40, 0.0, 0.40) - Vec3::Y * 0.12 * g,
            0.40,
            0.010,
        ),
        "front" | "face" => {
            let to = beast.head + (vec3(0.0, 0.01, 0.0) - level * 0.02) * k;
            let way = if view == "front" { level } else { left };
            (to + way * 1.7 * k, to, 0.24, 0.004 * k)
        }
        // Head, ruff and breast from the front, as most photographs show them.
        "bust" => {
            let to = beast.head - Vec3::Y * 0.045 * k;
            (to + (level + left * 0.12) * 2.6 * k, to, 0.26, 0.006 * k)
        }
        // Its front paws from ahead and a little from above; `ROUND` turns the
        // camera about them, in degrees.
        "paws" => {
            let round: f32 = std::env::var("ROUND").ok().and_then(|r| r.parse().ok()).unwrap_or(25.0);
            let to = beast.paw + Vec3::Y * 0.028 * g;
            let way = Quat::from_rotation_y(round.to_radians()) * level + Vec3::Y * 0.22;
            (to + way.normalize() * 1.3 * g, to, 0.13, 0.0)
        }
        // From ahead, a little to one side: how broad it is.
        "ahead" => {
            let to = at + (beast.head - at) * 0.30 - Vec3::Y * 0.16 * g;
            // Room for antlers.
            let (to, wide) = if plan.antlers.is_empty() { (to, 0.19) } else { (to + Vec3::Y * 0.22 * g, 0.24) };
            (to + (level + left * 0.42 + Vec3::Y * 0.10).normalize() * 5.5 * far, to, wide, 0.0)
        }
        "like" | "whole" => {
            let (eye, to, view) = like(&plan, &beast);
            (eye, to, view, 0.0015 * k)
        }
        "head" => (
            beast.head + vec3(1.05, 0.02, 1.25) * k,
            beast.head + vec3(0.0, -0.07, -0.06) * k,
            0.36,
            0.010 * k,
        ),
        // From the side, far off, to lay over a photograph.
        "side" => (
            at + vec3(9.0, 0.0, 0.10 + ahead) * far,
            at + vec3(0.0, -0.14, 0.10 + ahead) * far,
            0.165,
            0.0,
        ),
        // Room for its neck.
        _ if plan.name == "giraffe" => (
            at + vec3(3.9, -0.10, 1.35) * g,
            at + (beast.head - at) * vec3(0.45, 0.18, 0.45) - Vec3::Y * 0.17 * g,
            0.46,
            0.012,
        ),
        // Room for its horns.
        _ if plan.name == "gazelle" => (
            at + vec3(2.9, -0.06, 1.95) * g,
            at + (beast.head - at) * vec3(0.45, 0.0, 0.45) - Vec3::Y * 0.02 * g,
            0.56,
            0.020,
        ),
        _ if farm => (
            at + vec3(2.9, -0.06, 1.95) * g,
            at + (beast.head - at) * vec3(0.45, 0.0, 0.45) - Vec3::Y * 0.16 * g,
            0.47,
            0.020,
        ),
        // Room for the antlers.
        _ if matches!(plan.name, "bull elk" | "red stag") => (
            at + vec3(2.9, -0.08, 1.75) * far,
            at + vec3(0.0, 0.06, 0.15) * far,
            0.41,
            0.012 * far,
        ),
        // Room for the tail.
        _ if plan.name == "red squirrel" => (
            at + vec3(2.9, 0.20, 1.85) * far,
            at + vec3(0.0, 0.06, 0.17) * far,
            0.41,
            0.020 * far,
        ),
        _ => (
            at + vec3(2.9, -0.06, 1.95) * far,
            at + vec3(0.0, -0.20, 0.27) * far,
            0.41,
            0.020 * far,
        ),
    };
    let sky = |d: Vec3| {
        let up = d.y.max(0.0);
        let c = vec3(0.60, 0.66, 0.74).lerp(vec3(0.30, 0.42, 0.62), 1.0 - (-2.5 * up).exp());
        c.lerp(vec3(0.62, 0.68, 0.76), smooth(0.0, -0.05, d.y)) * 0.85
    };
    let ahead = (to - eye).normalize();
    // Trees stand where the ground ends, below the level of the eye.
    let drop = eye.y / (40.0 + vec2(eye.x, eye.z).length());
    let backdrop: Box<dyn Fn(Vec3) -> Vec3 + Sync> = if matches!(plan.name, "bison" | "boar") {
        let wood = snowed(ahead, false);
        Box::new(move |d| wood(long_lens(d, ahead, view, drop)))
    } else if farm && !beast::savanna(plan.name) {
        Box::new(move |d| pasture(d, ahead))
    } else if beast::savanna(plan.name) {
        let trees = dry_trees(ahead);
        Box::new(move |d| trees(long_lens(d, ahead, view, drop)))
    } else if summer {
        Box::new(mist(ahead))
    } else {
        Box::new(snowed(ahead, true))
    };
    // `PLAIN=1`: before a pale wall.
    let plain = std::env::var_os("PLAIN").is_some();
    let backdrop = |d: Vec3| if plain { Vec3::splat(0.68) } else { backdrop(d) };
    // A photograph is mostly taken with the sun behind the camera.
    let behind = (view_is == "like").then(|| {
        let back = (eye - to).normalize();
        (back * 1.0 + Vec3::Y * 0.70 + Vec3::Y.cross(back) * 0.48).normalize()
    });
    // `CLOUDY=1`: the soft light of most photographs, to be compared with them.
    let cloudy = std::env::var_os("CLOUDY").is_some();
    // A black animal wants a longer exposure.
    let open_up = if matches!(plan.name, "bison" | "buffalo") { 1.55 } else { 1.15 };
    // The photographs of the fox were taken before a wood: dark up to the tops of
    // the trees, with a bright sky over them. Its eyes mirror that.
    let wood = view_is == "like" && plan.name == "red fox";
    let sky = |d: Vec3| {
        if wood && !plain {
            let edge = 0.34 + 0.05 * (d.x * 23.0).sin() + 0.04 * (d.z * 31.0).sin();
            // A bright cloud over the camera.
            let back = (eye - to).normalize();
            let cloud = smooth(0.35, 0.60, d.dot(back)) * smooth(0.40, 0.46, d.y) * smooth(0.80, 0.70, d.y);
            vec3(0.46, 0.45, 0.42).lerp(vec3(1.25, 1.38, 1.60) + vec3(3.2, 3.8, 5.0) * cloud, smooth(edge - 0.04, edge + 0.04, d.y))
        } else if plain {
            // A studio: broad light from above and in front, a dark floor.
            // A wide lamp over the camera lies as a pale sheet on the nose, one on
            // either side of it on the eyes, which look outwards.
            let back = (eye - to).normalize();
            let side = Vec3::Y.cross(back).normalize();
            let lamp = smooth(0.42, 0.52, d.y) * smooth(0.86, 0.76, d.y) * smooth(0.50, 0.40, d.dot(side).abs()) * smooth(0.0, 0.1, d.dot(back));
            let across = d.dot(side).abs();
            let flank = smooth(0.16, 0.22, d.y) * smooth(0.52, 0.46, d.y) * smooth(0.52, 0.58, across) * smooth(0.88, 0.82, across) * smooth(-0.2, 0.0, d.dot(back));
            Vec3::splat(0.95 + 1.25 * smooth(-0.35, 0.65, d.y)) + vec3(4.6, 4.9, 5.3) * lamp + vec3(9.0, 10.0, 11.5) * flank
        } else if cloudy {
            vec3(1.0, 1.02, 1.06) * (1.0 + 0.9 * d.y.max(0.0)) * open_up
        } else {
            sky(d)
        }
    };
    // `SUN=x,y,z`: from where it shines on the photograph.
    let from = std::env::var("SUN").ok().map(|s| {
        let n: Vec<f32> = s.split(',').map(|v| v.parse().expect("SUN is three numbers")).collect();
        vec3(n[0], n[1], n[2]).normalize()
    });
    // Lower without snow to light it from below.
    let sun = (
        if let Some(from) = from {
            from
        } else if let Some(behind) = behind {
            behind
        } else if summer {
            vec3(0.78, 0.36, 0.66)
        } else {
            vec3(0.60, 0.52, 0.75)
        },
        vec3(3.5, 3.0, 2.35) * PI * if cloudy { 0.10 } else if wood { 0.32 } else { 0.55 },
        if cloudy { 0.30 } else if wood { 0.12 } else { 0.03 },
    );
    let tris = std::mem::take(&mut beast.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| beast.matter(k, c, fine);
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length() - if close { 0.10 * k } else { 0.18 * far },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, if what.ends_with("-like") { 0.80 } else { 0.62 });
}

/// Rippled water far behind an animal, out of focus, through a long lens.
fn open_water(d: Vec3, tint: Vec3) -> Vec3 {
    let (x, y) = (d.x * 620.0, d.y * 3400.0);
    let bend = 0.8 * hippo::hum(0.35 * x, 0.12 * y);
    let wave = 0.6 * hippo::hum(0.30 * x, y * 0.42 + bend) + 0.4 * hippo::hum(0.9 * x + 7.0, y + bend);
    tint * (1.0 + 0.55 * wave)
}

/// A long lens keeps the trees behind an animal as small as they look beside it:
/// the way `d` as a picture `view` wide sees it, `drop` below the level.
fn long_lens(d: Vec3, ahead: Vec3, view: f32, drop: f32) -> Vec3 {
    let level = vec3(ahead.x, 0.0, ahead.z).normalize();
    let near = (0.55 / view).max(1.0);
    let d = d / d.dot(level).max(0.05);
    level + (d - level + Vec3::Y * drop) * near
}

/// Behind a meadow: a hedge with trees in it, a hill, and a summer sky.
fn pasture(d: Vec3, level: Vec3) -> Vec3 {
    let along = d.x.atan2(d.z) - level.x.atan2(level.z);
    let up = d.y;
    let p = vec2(along * 9.0, 3.0);
    let hill = 0.050 + 0.022 * macaw::noise(p * 0.45) + 0.008 * macaw::noise(p * 1.7);
    let crown = 0.052 + 0.030 * macaw::noise(p * 1.1 + 7.0) + 0.016 * macaw::noise(p * 3.7) + 0.006 * macaw::noise(p * 11.0);
    let sky = vec3(0.70, 0.78, 0.86).lerp(vec3(0.27, 0.46, 0.78), smooth(0.0, 0.55, up));
    let cloud = macaw::noise(vec2(along * 3.0, up * 11.0)) + 0.5 * macaw::noise(vec2(along * 8.0, up * 26.0) + 4.0);
    let mut c = sky.lerp(vec3(0.95, 0.95, 0.94), 0.75 * smooth(0.05, 0.75, cloud));
    let q = vec2(along * 60.0, up * 80.0);
    let far = vec3(0.17, 0.24, 0.13) * (1.0 + 0.25 * macaw::noise(q * 0.3));
    c = c.lerp(far.lerp(sky, 0.30), smooth(hill + 0.004, hill - 0.004, up));
    let leaf = 0.55 + 0.45 * macaw::noise(q * 0.8) + 0.35 * macaw::noise(q * 2.1);
    let tree = vec3(0.045, 0.080, 0.022) * (0.75 + leaf) * (0.7 + 6.0 * up.max(0.0));
    c = c.lerp(tree, smooth(crown + 0.005, crown - 0.005, up));
    c.lerp(vec3(0.15, 0.22, 0.055), smooth(0.004, -0.006, up)) * 1.05
}

fn perched(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let mut bird = toucan::Toucan::new(
        match what {
            "toucan-fly" => Some(0.94),
            "toucan-under" => Some(0.14),
            _ => None,
        },
        match what {
            "toucan-inside" => 0,
            "toucan-muscles" => 1,
            _ => 2,
        },
        &mut Rng(3),
    );
    let air = matches!(what, "toucan-fly" | "toucan-under");
    println!("{} triangles", bird.tris.len());
    let (eye, to, view, open) = match what {
        "toucan" => (
            vec3(1000.0, 10.0, 560.0),
            vec3(0.0, -118.0, -18.0),
            0.315,
            7.0,
        ),
        "toucan-front" => (vec3(70.0, 30.0, 720.0), vec3(0.0, -22.0, 34.0), 0.22, 3.0),
        "toucan-head" => (vec3(620.0, 40.0, 330.0), vec3(0.0, -12.0, 34.0), 0.27, 3.0),
        "toucan-inside" | "toucan-muscles" => {
            (vec3(1500.0, 40.0, 110.0), vec3(0.0, -94.0, 2.0), 0.215, 3.0)
        }
        "toucan-fly" => (
            vec3(2600.0, 330.0, 850.0),
            vec3(0.0, 25.0, -90.0),
            0.225,
            6.0,
        ),
        "toucan-under" => (
            vec3(1900.0, -1500.0, 1000.0),
            vec3(0.0, 0.0, -90.0),
            0.235,
            6.0,
        ),
        "toucan-wing" => {
            let to = bird.place(165.0, 1.1);
            (to + vec3(560.0, 150.0, -60.0), to, 0.26, 2.5)
        }
        _ => (
            vec3(420.0, -110.0, 330.0),
            vec3(0.0, -196.0, -50.0),
            0.26,
            2.5,
        ),
    };
    let backdrop = garden(23, (to - eye).normalize());
    let backdrop = |d: Vec3| {
        if air {
            canopy(d, vec2(7.0, 3.0))
        } else {
            backdrop(d) * 0.75
        }
    };
    let sky = |d: Vec3| {
        vec3(0.07, 0.10, 0.04).lerp(vec3(0.78, 0.88, 0.98), smooth(-0.15, 0.75, d.y)) * 1.0
    };
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, front: bool, fine: f32| bird.matter(k, c, front, fine);
    let sun = if air {
        (
            vec3(0.75, 0.85, 0.30),
            vec3(3.3, 3.0, 2.5) * PI * 0.80,
            0.04,
        )
    } else {
        (
            vec3(0.62, 0.95, 0.55),
            vec3(3.2, 3.0, 2.6) * PI * 0.62,
            0.09,
        )
    };
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length() - 18.0,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// A great horned owl in a northern forest at the end of the day.
fn watching(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let turn = match what {
        "owl" | "owl-head" => 0.55,
        "owl-back" => 2.5,
        _ => 0.0,
    };
    let mut bird = owl::Owl::new(
        turn,
        match what {
            "owl-inside" => 0,
            "owl-muscles" => 1,
            _ => 2,
        },
        &mut Rng(3),
    );
    println!("{} triangles", bird.tris.len());
    let (eye, to, view, open) = match what {
        "owl" => (
            vec3(1900.0, 60.0, 1500.0),
            vec3(0.0, -205.0, -100.0),
            0.255,
            9.0,
        ),
        "owl-head" => (
            vec3(1000.0, 40.0, 1300.0),
            vec3(6.0, -10.0, -50.0),
            0.145,
            4.0,
        ),
        "owl-face" => (vec3(0.0, 0.0, 1500.0), vec3(0.0, 5.0, 0.0), 0.12, 3.0),
        "owl-side" => (vec3(2300.0, 0.0, 0.0), vec3(0.0, -230.0, -110.0), 0.32, 9.0),
        "owl-inside" | "owl-muscles" => (
            vec3(2300.0, 60.0, 500.0),
            vec3(0.0, -200.0, -100.0),
            0.225,
            4.0,
        ),
        "owl-back" => (
            vec3(900.0, 100.0, -2100.0),
            vec3(0.0, -230.0, -120.0),
            0.32,
            9.0,
        ),
        _ => (
            vec3(350.0, -300.0, 900.0),
            vec3(0.0, -350.0, -100.0),
            0.20,
            4.0,
        ),
    };
    let ahead = (to - eye).normalize();
    let backdrop = conifers(ahead);
    let sky = |d: Vec3| {
        vec3(0.05, 0.06, 0.035).lerp(vec3(0.66, 0.78, 0.95), smooth(-0.15, 0.75, d.y)) * 0.85
    };
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| bird.matter(k, c, fine);
    let sun = (
        vec3(0.95, 0.62, 0.50),
        vec3(3.6, 2.9, 2.0) * PI * 0.72,
        0.07,
    );
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length() - 40.0,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// The owl as a game has it, four times: it sits, looks round, and dozes.
fn roost(out: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::owl::{Watch, sit};
    let body = sit();
    println!(
        "{} vertices, {} triangles",
        body.vertices.len(),
        body.indices.len() / 3
    );
    let mut tris = Vec::new();
    for (i, look) in [0.0, 1.2, 2.9, -0.5].into_iter().enumerate() {
        let k = i as f32;
        let mut bird = Watch::new(vec3(k * 0.42, 0.0, 0.0), if i == 2 { PI } else { 0.0 }, 0.0);
        bird.drowsy = if i == 3 { 1.0 } else { 0.0 };
        bird.step(3.0);
        bird.look = vec3(look, 0.0, if i == 1 { 0.3 } else { 0.0 });
        let posed = body.posed(&bird.pose());
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| Corner {
                p: posed[k as usize].0,
                n: posed[k as usize].1,
                colour: body.vertices[k as usize].colour,
                uv: vec2(body.vertices[k as usize].rough, 0.0),
            });
            tris.push(Tri { c, kind: 1 });
        }
    }
    plain(out, tris, vec3(0.63, 0.17, 0.0), 0.27, (w, h), rays);
}

/// Crows that stand, walk and pick things up.
fn stroll(out: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::crow::{Walk, stand};
    let body = stand();
    println!(
        "{} vertices, {} triangles",
        body.vertices.len(),
        body.indices.len() / 3
    );
    let mut tris = Vec::new();
    for i in 0..4 {
        let at = vec3(0.46 * i as f32, 0.0, 0.0);
        let mut bird = Walk::new(at, PI * 0.5, 0.0);
        match i {
            0 => {}
            3 => {
                bird.pick(3);
                for _ in 0..19 {
                    bird.step(1.0 / 60.0, |_| 0.0);
                }
            }
            _ => {
                bird.goal = Some(at + Vec3::X * 9.0);
                for _ in 0..100 + 13 * i {
                    bird.step(1.0 / 60.0, |_| 0.0);
                }
            }
        }
        (bird.at, bird.yaw) = (at, PI * 0.5 - 0.35);
        let posed = body.posed(&bird.pose());
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| Corner {
                p: posed[k as usize].0,
                n: posed[k as usize].1,
                colour: body.vertices[k as usize].colour,
                uv: vec2(body.vertices[k as usize].rough, 0.0),
            });
            tris.push(Tri { c, kind: 1 });
        }
    }
    let far = 6.0;
    let floor = [(-far, -far), (far, -far), (far, far), (-far, far)].map(|(x, z)| Corner {
        p: vec3(x, 0.0, z),
        n: Vec3::Y,
        colour: vec3(0.16, 0.15, 0.10),
        uv: vec2(0.9, 0.0),
    });
    for k in [[0, 1, 2], [0, 2, 3]] {
        tris.push(Tri {
            c: k.map(|i| floor[i]),
            kind: 1,
        });
    }
    plain(out, tris, vec3(0.70, 0.12, 0.0), 0.19, (w, h), rays);
}

/// Game bodies in plain light.
/// Ostriches as a game has them, eight moments of one double step side by
/// side: `game-ostrich` at a walk, `-run`, `-graze` its bill going down,
/// `-turn` one that leans in; `-side`, `-face` and `-feet` one that stands,
/// `-far` the body for afar.
fn paces(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    use foreplay_fauna::ostrich::{self, Strider, Wish};
    let part = what.strip_prefix("game-ostrich").unwrap_or_default();
    let body = if part == "-far" {
        ostrich::grow_far()
    } else {
        ostrich::grow()
    };
    println!("{} triangles", body.indices.len() / 3);
    let one = matches!(part, "-side" | "-face" | "-feet" | "-far");
    let dt = 1.0 / 240.0;
    // Eight of them stand further off, so that none is seen from the side.
    let size = if one { 1.0 } else { 0.4 };
    let mut tris = Vec::new();
    let mut bird = Strider::new(Vec3::ZERO, 0.0, 0.4);
    let far = Vec3::Z * 900.0;
    bird.wish = match part {
        "-run" | "-turn" => Wish::Go {
            to: far,
            pace: 13.0,
        },
        "-graze" | "-side" | "-face" | "-feet" | "-far" => Wish::Stand,
        _ => Wish::Go {
            to: far,
            pace: ostrich::WALK,
        },
    };
    let warm = if part == "-run" || part == "-turn" {
        9.0
    } else {
        4.0
    };
    for _ in 0..(warm / dt) as usize {
        bird.step(dt, |_| 0.0);
    }
    if part == "-turn" {
        bird.wish = Wish::Go {
            to: bird.at + vec3(60.0, 0.0, 10.0),
            pace: 13.0,
        };
        for _ in 0..(0.9 / dt) as usize {
            bird.step(dt, |_| 0.0);
        }
    }
    if part == "-graze" {
        bird.wish = Wish::Graze;
    }
    for i in 0..if one { 1 } else { 8 } {
        let mut still = bird.clone();
        let turn = if part == "-turn" { 0.0 } else { 1.35 };
        // Laid out beside each other, each the same way round.
        let place = vec3(
            (i % 4) as f32 * 1.8 - 2.7,
            -(i as f32 / 4.0).floor() * 2.5,
            0.0,
        );
        let place = if one { Vec3::ZERO } else { place };
        let round = Quat::from_rotation_y(turn - still.yaw);
        let from = still.at;
        still.at.y = 0.0;
        let posed = body.posed(&still.pose());
        for t in body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| Corner {
                p: (round * (posed[k as usize].0 - from) + place) * size,
                n: round * posed[k as usize].1,
                colour: body.vertices[k as usize].colour,
                uv: vec2(body.vertices[k as usize].rough, 0.0),
            });
            tris.push(Tri { c, kind: 1 });
        }
        // The ground under it.
        let g = |x: f32, z: f32| Corner {
            p: (place + vec3(x, 0.0, z)) * size,
            n: Vec3::Y,
            colour: vec3(0.32, 0.22, 0.13),
            uv: vec2(0.9, 0.0),
        };
        tris.push(Tri {
            c: [g(-0.9, -1.2), g(0.9, -1.2), g(0.9, 1.2)],
            kind: 1,
        });
        tris.push(Tri {
            c: [g(-0.9, -1.2), g(0.9, 1.2), g(-0.9, 1.2)],
            kind: 1,
        });
        let begun = bird.phase;
        if part == "-graze" {
            for _ in 0..(0.28 / dt) as usize {
                bird.step(dt, |_| 0.0);
            }
        } else {
            while (bird.phase - begun).rem_euclid(1.0) < 0.125 && !one {
                bird.step(dt, |_| 0.0);
            }
        }
    }
    let (to, view) = match part {
        "-face" => (vec3(0.60, 1.93, 0.05), 0.055),
        "-feet" => (vec3(0.05, 0.12, 0.0), 0.075),
        "-side" | "-far" => (vec3(0.0, 1.0, 0.0), 0.25),
        _ => (vec3(0.0, -0.10, 0.0), 0.40),
    };
    plain(out, tris, to, view, (w, h), rays);
}

fn plain(out: &str, tris: Vec<Tri>, to: Vec3, view: f32, (w, h): (usize, usize), rays: usize) {
    let eye = to + vec3(0.6, 0.5, 5.0);
    let sky = |d: Vec3| vec3(0.42, 0.55, 0.78) * (0.7 + 0.3 * d.y) * 0.9;
    let sun = (vec3(0.5, 0.75, 0.75), vec3(3.5, 3.1, 2.6) * PI * 0.6, 0.03);
    let matter = |_: u16, c: &Corner, _: bool, _: f32| {
        Some(trace::Matter {
            colour: c.colour,
            through: Vec3::ZERO,
            rough: c.uv.x,
            gloss: 0.03,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open: 0.0,
        focus: 5.0,
    };
    save(out, &scene.picture(&lens, (w, h), rays), w, 0.62);
}

/// An American crow on an old branch in the morning mist.
fn misty(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let coat = match what {
        "crow-inside" => 0,
        "crow-muscles" => 1,
        _ => 2,
    };
    let mut bird = crow::Crow::new(coat, &mut Rng(3));
    println!("{} triangles", bird.tris.len());
    let (eye, to, view, open) = match what {
        "crow" => (
            vec3(1500.0, 60.0, 900.0),
            vec3(0.0, -115.0, -140.0),
            0.27,
            6.0,
        ),
        "crow-head" => (vec3(620.0, 40.0, 330.0), vec3(0.0, -6.0, -4.0), 0.135, 2.0),
        "crow-back" => (
            vec3(1100.0, 420.0, -1300.0),
            vec3(0.0, -110.0, -170.0),
            0.27,
            5.0,
        ),
        "crow-feet" => (
            vec3(420.0, -120.0, 420.0),
            vec3(0.0, -215.0, -125.0),
            0.20,
            2.0,
        ),
        _ => (
            vec3(1900.0, 0.0, -120.0),
            vec3(0.0, -110.0, -165.0),
            0.225,
            5.0,
        ),
    };
    let ahead = (to - eye).normalize();
    let backdrop = mist(ahead);
    let sky =
        |d: Vec3| vec3(0.16, 0.16, 0.13).lerp(vec3(1.05, 1.12, 1.22), smooth(-0.2, 0.7, d.y)) * 1.1;
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| bird.matter(k, c, fine);
    let sun = (
        vec3(0.55, 0.85, 0.35),
        vec3(3.3, 3.0, 2.6) * PI * 0.85,
        0.13,
    );
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length() - 20.0,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// Fog between firs: every row of them paler than the one before.
fn mist(ahead: Vec3) -> impl Fn(Vec3) -> Vec3 + Sync {
    let right = ahead.cross(Vec3::Y).normalize();
    let up = right.cross(ahead);
    move |d: Vec3| {
        let z = d.dot(ahead).max(0.05);
        let (x, y) = (d.dot(right) / z, d.dot(up) / z);
        let n = |a: f32, b: f32| macaw::noise(vec2(a, b));
        let fog = vec3(0.40, 0.44, 0.46).lerp(vec3(0.62, 0.65, 0.66), smooth(-0.25, 0.35, y));
        let mut c = fog;
        for row in 0..4 {
            let k = row as f32;
            let deep = 0.16 + 0.17 * k;
            let gap = 0.085 + 0.045 * k;
            let cell = (x / gap + 7.3 * k).floor();
            for step in -1..=1 {
                let own = cell + step as f32;
                let luck =
                    |j: f32| (n(own * 3.7 + j * 11.0, k * 5.0 + j) * 0.5 + 0.5).clamp(0.0, 1.0);
                let mid = (own - 7.3 * k + 0.2 + 0.6 * luck(1.0)) * gap;
                let tip = 0.10 + 0.22 * luck(2.0) + 0.05 * k;
                let down = (tip - y).max(0.0);
                // A cone of boughs with a soft ragged rim.
                let wide =
                    0.16 * down + 0.010 * n(y * 60.0 + own * 9.0, k) * smooth(0.0, 0.1, down);
                let on = smooth(
                    1.0 + 0.012 / (wide + 0.004),
                    0.75,
                    (x - mid).abs() / (wide + 0.004),
                );
                let dark = vec3(0.075, 0.098, 0.090).lerp(fog, 1.0 - deep * 1.25);
                c = c.lerp(dark, on * smooth(0.0, 0.03, down) * 0.85);
            }
        }
        c.lerp(fog, 0.35 * smooth(0.0, -0.3, y))
    }
}

/// Acacias on a hazy grassland, far out of focus.
fn dry_trees(ahead: Vec3) -> impl Fn(Vec3) -> Vec3 + Sync {
    let right = ahead.cross(Vec3::Y).normalize();
    let mut r = Rng(29);
    let mut trees: Vec<[f32; 4]> = (0..46).map(|_| [0; 4].map(|_| r.next())).collect();
    trees.sort_by(|a, b| b[3].total_cmp(&a[3]));
    move |d: Vec3| {
        let (x, y) = (d.dot(right) / d.dot(ahead).max(0.05), d.y);
        let n = |a: f32, b: f32| macaw::noise(vec2(a, b));
        let mut c = vec3(0.70, 0.70, 0.66).lerp(vec3(0.42, 0.55, 0.72), smooth(0.02, 0.45, y));
        // Hills in the haze.
        let hill = 0.030 + 0.022 * n(x * 2.1, 3.0) + 0.008 * n(x * 6.0, 9.0);
        c = c.lerp(
            vec3(0.40, 0.42, 0.42),
            smooth(hill + 0.012, hill - 0.012, y) * 0.75,
        );
        for [at, wide, tall, far] in &trees {
            // A flat crown on a thin stem.
            let k = 1.30 - 0.95 * far;
            let (at, top) = ((at - 0.5) * 2.4, (0.045 + 0.055 * tall) * k);
            let half = (0.040 + 0.045 * wide) * k;
            let out = (x - at) / half;
            let deep = (0.022 * k * (1.0 - out * out).max(0.0).sqrt())
                * (1.0 + 0.5 * n(x * 40.0, 7.0 * wide));
            let crown = smooth(1.35, 0.55, (y - top).abs() / deep.max(0.004))
                * smooth(1.15, 0.80, out.abs());
            let stem = smooth(0.006, 0.002, (x - at).abs())
                * smooth(top, top - 0.01, y)
                * smooth(-0.03, -0.01, y);
            let green = vec3(0.105, 0.115, 0.050).lerp(vec3(0.40, 0.41, 0.36), 0.75 * far);
            c = c.lerp(green, crown.max(0.7 * stem));
        }
        // The grass goes on to the foot of the trees.
        c.lerp(
            vec3(0.44, 0.34, 0.19),
            smooth(0.004, -0.012, y + 0.004 * n(x * 9.0, 1.0)),
        )
    }
}

/// A wood of spruces far out of focus, under snow or in summer.
fn snowed(ahead: Vec3, white: bool) -> impl Fn(Vec3) -> Vec3 + Sync {
    let right = ahead.cross(Vec3::Y).normalize();
    let mut r = Rng(41);
    let mut trees: Vec<[f32; 5]> = (0..240).map(|_| [0; 5].map(|_| r.next())).collect();
    trees.sort_by(|a, b| b[4].total_cmp(&a[4]));
    let sharp = |x: f32, y: f32| {
        let n = |a: f32, b: f32| macaw::noise(vec2(a, b));
        let mut c = vec3(0.50, 0.56, 0.64) * (0.9 + 0.3 * smooth(0.0, 0.5, y));
        if !white {
            // More of the wood stands behind the first trees.
            c = vec3(0.060, 0.085, 0.038) * (1.0 + 0.35 * n(x * 22.0, y * 6.0) + 0.25 * n(x * 90.0, y * 60.0));
        }
        for [at, wide, tall, k, far] in &trees {
            let (at, foot) = ((at - 0.5) * 2.4, -0.02 - 0.03 * (1.0 - far));
            let tall = (0.10 + 0.13 * tall) * (1.35 - 0.8 * far);
            let up = (y - foot) / tall;
            if !(0.0..1.0).contains(&up) {
                continue;
            }
            // Boughs hang in tiers, each with its load.
            let tier = (up * 9.0 + 3.0 * k + 0.35 * n(x * 150.0 + 9.0 * k, y * 70.0)).fract();
            let half =
                (0.018 + 0.016 * wide) * (1.35 - 0.8 * far) * (1.02 - up) * (1.15 - 0.45 * tier);
            let on = smooth(1.30, 0.55, (x - at).abs() / half);
            let snow = smooth(0.55, 0.15, tier + 0.45 * n(x * 260.0, y * 200.0 + 7.0 * k));
            if !white {
                // Lit tips on dark boughs, yellower on the young trees.
                let deep = vec3(0.026, 0.046, 0.018).lerp(vec3(0.060, 0.085, 0.026), *k);
                let tips = vec3(0.130, 0.170, 0.050).lerp(vec3(0.215, 0.235, 0.075), *k);
                let one = deep.lerp(tips, 0.75 * snow);
                c = c.lerp(one.lerp(vec3(0.30, 0.36, 0.33), 0.35 * far), on);
                continue;
            }
            let green = vec3(0.020, 0.036, 0.028).lerp(vec3(0.050, 0.070, 0.052), *k);
            let one = green.lerp(vec3(0.52, 0.57, 0.65), 0.70 * snow);
            c = c.lerp(one.lerp(vec3(0.46, 0.52, 0.60), 0.62 * far), on);
        }
        c
    };
    // What a long lens makes of it: painted once, then blurred.
    let (nx, ny) = (1300usize, 480usize);
    let mut pic: Vec<Vec3> = (0..nx * ny)
        .map(|i| {
            sharp(
                (i % nx) as f32 / 500.0 - 1.3,
                (i / nx) as f32 / 500.0 - 0.30,
            )
        })
        .collect();
    for _ in 0..3 {
        for (step, across, lines, long) in [(1, nx, ny, nx), (nx, 1, nx, ny)] {
            for line in 0..lines {
                let at = |i: usize| line * across + i * step;
                let old: Vec<Vec3> = (0..long).map(|i| pic[at(i)]).collect();
                for i in 0..long {
                    let near = &old[i.saturating_sub(5)..(i + 6).min(long)];
                    pic[at(i)] = near.iter().sum::<Vec3>() / near.len() as f32;
                }
            }
        }
    }
    move |d: Vec3| {
        let x = (d.dot(right) / d.dot(ahead).max(0.05) + 1.3) * 500.0;
        let y = (d.y + 0.30) * 500.0;
        let (x, y) = (x.clamp(0.0, 1298.0), y.clamp(0.0, 478.0));
        let (i, j) = (x as usize, y as usize);
        let row = |j: usize| pic[j * nx + i].lerp(pic[j * nx + i + 1], x.fract());
        row(j).lerp(row(j + 1), y.fract())
    }
}

/// Trunks and boughs of a conifer forest far out of focus, light between them.
fn conifers(ahead: Vec3) -> impl Fn(Vec3) -> Vec3 + Sync {
    let right = ahead.cross(Vec3::Y).normalize();
    let up = right.cross(ahead);
    let mut r = Rng(77);
    let trunks: Vec<[f32; 4]> = (0..11)
        .map(|i| {
            [
                (i as f32 - 5.0) * 0.085 + 0.05 * (r.next() - 0.5),
                0.008 + 0.020 * r.next() * r.next(),
                0.10 * (r.next() - 0.5),
                r.next(),
            ]
        })
        .collect();
    let lights: Vec<[f32; 4]> = (0..90)
        .map(|_| {
            [
                0.9 * (r.next() - 0.5),
                0.55 * r.next() - 0.16,
                0.008 + 0.012 * r.next(),
                r.next(),
            ]
        })
        .collect();
    move |d: Vec3| {
        let z = d.dot(ahead).max(0.05);
        let (x, y) = (d.dot(right) / z, d.dot(up) / z);
        let n = |a: f32, b: f32| macaw::noise(vec2(a, b));
        let glow = smooth(-0.25, 0.30, y + 0.10 * n(x * 5.0, 2.0));
        let mut c = vec3(0.020, 0.030, 0.014).lerp(vec3(0.150, 0.165, 0.085), glow);
        let bough = smooth(
            -0.2,
            0.7,
            n(x * 9.0, y * 14.0) + 0.5 * n(x * 19.0 + 4.0, y * 30.0),
        );
        c = c.lerp(vec3(0.022, 0.040, 0.016), 0.65 * bough);
        for [at, wide, lean, k] in &trunks {
            let on = smooth(1.35, 0.65, (x - at - lean * y).abs() / wide);
            let lit = smooth(-1.0, 1.0, (x - at - lean * y) / wide);
            let bark =
                vec3(0.030, 0.022, 0.016).lerp(vec3(0.17, 0.105, 0.055), lit * (0.4 + 0.6 * k));
            c = c.lerp(bark, 0.85 * on);
        }
        for [a, b, size, k] in &lights {
            let on = smooth(1.15, 0.90, vec2(x - a, y - b).length() / size);
            c += vec3(0.42, 0.34, 0.15) * (0.15 + 0.6 * k * k) * on * glow;
        }
        c
    }
}

/// A desert canyon far off, its walls one behind the other, and the sky over it.
fn canyon(d: Vec3) -> Vec3 {
    let (az, el) = (d.x.atan2(-d.z), d.y.asin());
    let n = |x: f32, y: f32| macaw::noise(vec2(x, y));
    // Fair-weather clouds, long and thin.
    let p = vec2(az * 5.0, el * 15.0);
    let puff = n(p.x, p.y) + 0.5 * n(p.x * 2.1 + 7.0, p.y * 2.3) + 0.25 * n(p.x * 4.7, p.y * 5.1);
    let mut c = vec3(0.58, 0.72, 0.86).lerp(vec3(0.070, 0.235, 0.62), smooth(0.02, 0.50, el));
    c = c.lerp(vec3(0.95, 0.91, 0.87), 0.70 * smooth(0.05, 1.05, puff));
    let haze = vec3(0.56, 0.60, 0.70);
    for k in 0..5 {
        let k = k as f32;
        // Mesas: flat tops, steep sides, screes below.
        let q = az * (6.0 + 2.6 * k) + 11.3 * k;
        let step = |x: f32| smooth(-0.07, 0.07, n(x, 3.0 + k));
        let top = 0.120 - 0.030 * k
            + 0.040 * step(q)
            + 0.020 * step(q * 2.3 + 5.0)
            + 0.008 * step(q * 5.1 + 2.0)
            + 0.003 * n(q * 13.0, 1.0);
        let on = smooth(0.0015, -0.0015, el - top);
        if on <= 0.0 {
            continue;
        }
        // Beds lie level, whatever the top does.
        let bed = n(el * 150.0, 40.0 + k + 0.15 * q) + 0.7 * n(el * 420.0, 70.0 + k + 0.3 * q);
        let gully = n(q * 6.0, 20.0 + el * 9.0)
            + 0.7 * n(q * 15.0, 50.0 + el * 16.0)
            + 0.5 * n(q * 37.0, 80.0 + el * 30.0);
        // Walls take the low sun, gullies keep their shade.
        let rock = vec3(0.47, 0.170, 0.080).lerp(vec3(0.66, 0.36, 0.21), smooth(-0.6, 1.2, bed))
            * (0.80 + 0.45 * smooth(-0.9, 0.9, gully));
        let scree = vec3(0.30, 0.21, 0.13) * (0.9 + 0.2 * gully);
        let rock = rock.lerp(scree, smooth(0.050, 0.085, top - el + 0.012 * gully));
        let far = 0.50 - 0.10 * k;
        c = c.lerp(rock.lerp(haze, far), on);
    }
    c
}

fn soar(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    // Seen from below and ahead of it, one wing up: it leans into its turn.
    let seen = vec3(0.42, -0.70, 0.58).normalize();
    let to_eye = vec3(0.0, -0.20, 1.0).normalize();
    let frame = |z: Vec3, x: Vec3| {
        let x = (x - z * x.dot(z)).normalize();
        Mat3::from_cols(x, z.cross(x), z)
    };
    let slant = if what == "condor-inside" {
        0.12f32
    } else {
        0.50
    };
    // Opened it is seen from its left, a little below.
    let (seen, right) = if what == "condor-inside" {
        (vec3(0.93, -0.30, 0.22).normalize(), Vec3::NEG_Z)
    } else {
        (seen, Vec3::X)
    };
    let turn = Quat::from_mat3(
        &(frame(to_eye, vec3(slant.cos(), slant.sin(), 0.0)) * frame(seen, right).transpose()),
    );
    let open_to = match what {
        "condor-muscles" => 1,
        "condor-inside" => 2,
        _ => 0,
    };
    let cell = if what == "condor-head" { 0.62 } else { 0.9 };
    let mut bird = condor::Condor::new(cell, turn, open_to, &mut Rng(3));
    println!("{} triangles", bird.tris.len());
    let (eye, to, view, open) = match what {
        "condor" => {
            let to = turn * vec3(60.0, 0.0, -150.0);
            (to + to_eye * 9000.0, to, 0.240, 12.0)
        }
        "condor-muscles" => {
            let to = turn * vec3(60.0, 0.0, -150.0);
            (to + to_eye * 9000.0, to, 0.222, 8.0)
        }
        "condor-inside" => {
            let to = turn * vec3(0.0, -20.0, -230.0);
            (to + to_eye * 5000.0, to, 0.150, 4.0)
        }
        // Straight from the side, and from the front.
        "condor-side" | "condor-front" => {
            let to = bird.face(vec3(-10.0, -18.0, 0.0));
            let way = if what == "condor-side" { Vec3::Z } else { Vec3::X };
            let way = (bird.face(way) - bird.face(Vec3::ZERO)).normalize();
            (to + way * 2200.0, to, 0.105, 7.0)
        }
        "condor-head" => {
            let to = bird.face(vec3(-20.0, -14.0, 0.0));
            (to + to_eye * 2200.0, to, 0.105, 7.0)
        }
        _ => {
            let to = bird.wing(520.0, -190.0);
            (to + to_eye * 4200.0, to, 0.14, 6.0)
        }
    };
    let sky = |d: Vec3| {
        // Red rock below throws its light back up.
        vec3(0.34, 0.185, 0.105).lerp(vec3(0.42, 0.60, 0.92), smooth(-0.20, 0.35, d.y))
    };
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| bird.matter(k, c, fine);
    let sun = (
        vec3(-0.50, 0.16, 0.85),
        vec3(3.4, 2.80, 2.05) * PI * 0.72,
        0.03,
    );
    // Miles behind the bird, so out of focus.
    let backdrop = |d: Vec3| {
        let (x, y) = d.any_orthonormal_pair();
        (0..12)
            .map(|i| {
                let (s, c) = (i as f32 * 2.4).sin_cos();
                let r = 0.0042 * ((i as f32 + 0.5) / 12.0).sqrt();
                canyon((d + (x * c + y * s) * r).normalize()) / 12.0
            })
            .sum::<Vec3>()
    };
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length() - if what == "condor-head" { 25.0 } else { 0.0 },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

fn hover(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let mut bird = hummingbird::Hummingbird::new(
        &mut Rng(3),
        match what {
            "hummingbird-inside" => 0,
            "hummingbird-muscles" => 1,
            _ => 2,
        },
    );
    println!("{} triangles", bird.tris.len());
    let mm = hummingbird::MM;
    let (from, to, view, open) = match what {
        "hummingbird" => (
            vec3(0.84, 0.10, 0.54) * 620.0,
            vec3(4.0, -5.0, -13.0),
            0.150,
            3.2,
        ),
        "hummingbird-inside" | "hummingbird-muscles" => (
            vec3(0.90, 0.06, 0.42) * 620.0,
            vec3(2.0, -10.0, -15.0),
            0.092,
            0.8,
        ),
        "hummingbird-front" => (
            vec3(0.10, 0.06, 1.0) * 420.0,
            vec3(0.0, -4.0, -5.0),
            0.078,
            1.0,
        ),
        "hummingbird-head" => (
            vec3(0.82, 0.06, 0.57) * 420.0,
            vec3(1.0, -4.0, -5.0),
            0.078,
            1.0,
        ),
        _ => (
            vec3(0.84, 0.10, 0.54) * 460.0,
            vec3(22.0, 9.0, -34.0),
            0.115,
            1.0,
        ),
    };
    let (eye, to) = ((to + from) * mm, to * mm);
    let backdrop = garden(21, (to - eye).normalize());
    let sky = |d: Vec3| {
        vec3(0.11, 0.14, 0.06).lerp(vec3(0.66, 0.80, 0.98), smooth(-0.25, 0.55, d.y)) * 0.95
    };
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| bird.matter(k, c, fine);
    let sun = (
        vec3(0.80, 0.34, 0.62),
        vec3(3.3, 3.0, 2.5) * PI * 0.72,
        0.05,
    );
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open: open * mm,
        focus: (to - eye).length() - 5.0 * mm,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

fn lagoon(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let mut bird = flamingo::Flamingo::new(
        &mut Rng(3),
        match what {
            "flamingo-inside" => 0,
            "flamingo-muscles" => 1,
            _ => 2,
        },
    );
    println!("{} triangles", bird.tris.len());
    let (from, to, view, open) = match what {
        "flamingo" => (
            vec3(5200.0, 330.0, 900.0),
            vec3(0.0, -178.0, 6.0),
            0.172,
            14.0,
        ),
        "flamingo-inside" | "flamingo-muscles" => (
            vec3(5200.0, 330.0, 900.0),
            vec3(0.0, -60.0, 20.0),
            0.108,
            5.0,
        ),
        "flamingo-front" => (
            vec3(150.0, 150.0, 2500.0),
            flamingo::at(103.0, 100.0),
            0.115,
            6.0,
        ),
        "flamingo-head" => (
            vec3(2300.0, 150.0, 700.0),
            flamingo::at(103.0, 100.0),
            0.115,
            6.0,
        ),
        _ => (
            vec3(1500.0, 900.0, 1100.0),
            bird.feet[0] + vec3(-25.0, 22.0, -2.0),
            0.128,
            5.0,
        ),
    };
    let eye = to + from;
    let ahead = (to - eye).normalize();
    // Mangroves on the far side: leaves in sun and shade, trunks, gaps.
    let side = ahead.cross(Vec3::Y).normalize();
    let level = vec3(ahead.x, 0.0, ahead.z).normalize();
    let mut r = Rng(12);
    let mut leaves = Vec::new();
    for _ in 0..900 {
        let up = r.next();
        let d = level + side * (r.next() - 0.5) * 0.5 + Vec3::Y * (0.16 * up - 0.004);
        let k = r.next() + 0.35 * up;
        let c = if k < 0.55 {
            vec3(0.018, 0.030, 0.012)
        } else if k < 1.0 {
            vec3(0.075, 0.125, 0.030)
        } else if k < 1.27 {
            vec3(0.19, 0.27, 0.075)
        } else {
            vec3(0.50, 0.58, 0.42)
        };
        leaves.push((
            d.normalize(),
            0.004 + 0.011 * r.next(),
            c * (0.7 + 0.6 * r.next()),
        ));
    }
    let trees = move |d: Vec3| {
        let mut c = vec3(0.045, 0.070, 0.022);
        for (at, size, colour) in &leaves {
            let away = d.distance(*at) / size;
            if away < 1.3 {
                c = c.lerp(*colour, 0.6 * smooth(1.3, 0.4, away));
            }
        }
        c
    };
    let sky = |d: Vec3| {
        let blue = vec3(0.70, 0.78, 0.86).lerp(vec3(0.22, 0.38, 0.62), smooth(0.05, 0.8, d.y));
        let far = vec3(0.075, 0.105, 0.050);
        far.lerp(blue, smooth(0.10, 0.24, d.y)) * 0.95
    };
    let backdrop = |d: Vec3| trees(d) * 1.1;
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| bird.matter(k, c, fine);
    let sun = (
        vec3(0.72, 0.80, 0.42),
        vec3(3.3, 3.0, 2.5) * PI * 0.72,
        0.03,
    );
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length() - 25.0,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

fn desert(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let close = what == "camel-head";
    let (cell, hairs) = match what {
        "camel-bare" => (0.010, 0),
        "camel-head" => (0.0026, 1_500_000),
        _ => (0.007, 1_900_000),
    };
    let mut camel = camel::Camel::new(cell, hairs, close, &mut Rng(3));
    println!(
        "{} triangles, {} steps, {:.1} s",
        camel.tris.len(),
        camel.steps(),
        start.elapsed().as_secs_f32()
    );
    let at = camel.body;
    // Ahead is along Z; the camera stands on its left.
    let (eye, to, view, open) = match what {
        "camel" => (
            at + vec3(6.6, -0.35, 5.2),
            at + vec3(0.0, -0.45, 0.42),
            0.40,
            0.012,
        ),
        "camel-head" => (
            camel.head + vec3(1.75, 0.06, 1.05),
            camel.head + vec3(0.0, -0.06, -0.04),
            0.33,
            0.007,
        ),
        _ => (
            at + vec3(9.0, -0.35, 0.45),
            at + vec3(0.0, -0.42, 0.45),
            0.35,
            0.004,
        ),
    };
    let sky = |d: Vec3| {
        let up = d.y.max(0.0);
        let blue = vec3(0.58, 0.66, 0.74).lerp(vec3(0.105, 0.235, 0.52), 1.0 - (-3.4 * up).exp());
        let sand = vec3(0.46, 0.29, 0.16);
        blue.lerp(sand, smooth(0.0, -0.05, d.y)) * 1.35
    };
    let sun = (
        vec3(0.80, 0.40, 0.42),
        vec3(3.6, 3.05, 2.30) * PI * 0.80,
        0.006,
    );
    let tris = std::mem::take(&mut camel.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| camel.matter(k, c, fine);
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    println!("{:.1} s to sort", start.elapsed().as_secs_f32());
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length() - if close { 0.12 } else { 0.0 },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

fn kelp(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let (cells, hairs) = match what {
        "otter-bare" => ([0.0010, 0.0024], [0, 0]),
        "otter-inside" | "otter-muscles" => ([0.002; 2], [0, 0]),
        "otter-head" | "otter-front" | "otter-profile" => {
            if std::env::var_os("DRAFT").is_some() {
                ([0.0010, 0.0030], [500_000, 150_000])
            } else {
                ([0.0006, 0.0024], [1_100_000, 700_000])
            }
        }
        _ => ([0.0010, 0.0020], [600_000, 1_500_000]),
    };
    let mut otter = otter::Otter::new(
        cells,
        hairs,
        match what {
            "otter-inside" => 0,
            "otter-muscles" => 1,
            _ => 2,
        },
        &mut Rng(3),
    );
    println!(
        "{} triangles, {:.1} s",
        otter.tris.len(),
        start.elapsed().as_secs_f32()
    );
    let (from, to, view, open) = match what {
        "otter-head" => (
            vec3(1.55, 0.42, 2.1),
            otter.face + vec3(0.028, 0.0, 0.0),
            0.096,
            0.010,
        ),
        "otter-front" | "otter-profile" => {
            let head = otter::Head::asleep();
            let way = if what == "otter-front" {
                vec3(1.0, 0.22, 0.10)
            } else {
                vec3(0.25, 0.22, 1.0)
            };
            let from = head.turn * way.normalize() * 2.6;
            (from, head.world(vec3(0.02, -0.005, 0.0)), 0.092, 0.006)
        }
        "otter-inside" | "otter-muscles" => {
            (vec3(1.0, 3.6, 4.3), vec3(0.50, 0.16, 0.0), 0.146, 0.003)
        }
        "otter-side" => (vec3(0.0, 1.4, 5.0), vec3(0.44, 0.06, 0.0), 0.17, 0.004),
        _ => (vec3(2.0, 1.05, 4.3), vec3(0.41, 0.050, 0.0), 0.156, 0.014),
    };
    let close = matches!(what, "otter-head" | "otter-front" | "otter-profile");
    let eye = to + from;
    let sky = |d: Vec3| {
        let up = d.y.max(0.0);
        let blue = vec3(0.80, 0.84, 0.88).lerp(vec3(0.16, 0.32, 0.62), 1.0 - (-3.0 * up).exp());
        let cloud = smooth(
            0.1,
            0.8,
            (d.x * 7.0 + 2.0 * d.z).sin() * (d.z * 5.0 - d.x).cos() + 0.4 * (d.y * 17.0).sin(),
        );
        blue.lerp(vec3(0.95, 0.95, 0.95), 0.55 * cloud * smooth(0.02, 0.3, up)) * 0.95
    };
    let sun = (
        vec3(0.10, 0.62, 0.72),
        vec3(3.5, 3.05, 2.45) * PI * 0.74,
        0.012,
    );
    let tris = std::mem::take(&mut otter.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| otter.matter(k, c, fine);
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: from.length() - if close { 0.05 } else { 0.06 },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// A honey bee on a coneflower.
fn garden_bee(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let mut rng = Rng(5);
    let turn = Quat::from_rotation_y(0.35) * Quat::from_rotation_z(-0.10);
    let open = match what {
        "bee-muscles" => 1,
        "bee-inside" => 2,
        _ => 0,
    };
    let cell = if matches!(what, "bee-head" | "bee-face") { 0.018 } else { 0.026 };
    let mut bee = bee::Bee::new(cell, open, vec3(1.6, 6.2, 0.6), turn, &mut rng);
    let mut tris = std::mem::take(&mut bee.tris);
    flower(&mut tris, &mut rng);
    println!("{} triangles", tris.len());
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| {
        let (through, rough, gloss, colour) = match k {
            FUR => (c.colour * 0.45, 0.45, 0.022, c.colour),
            CONE => (c.colour * 0.15, 0.40, 0.040, c.colour),
            PETAL => {
                let line = (c.uv.x * 150.0 + (c.uv.y * 9.0).sin() * 0.8).sin() * 0.5 + 0.5;
                let v = c.uv.y % 2.0;
                let colour = c.colour * (0.80 + 0.24 * line) * (0.72 + 0.4 * smooth(0.0, 0.7, v));
                (colour * vec3(0.85, 0.55, 0.75), 0.5, 0.040, colour)
            }
            _ => return bee.matter(k, c, fine),
        };
        Some(Matter {
            colour,
            through,
            rough,
            gloss,
            n: c.n,
            film: Vec2::ZERO,
        })
    };
    let (from, to, view, open) = match what {
        "bee-head" => (
            vec3(76.0, 13.0, 40.0),
            bee.put(vec3(2.7, -0.7, 0.3)),
            0.052,
            0.60,
        ),
        "bee-muscles" | "bee-inside" => (
            vec3(38.0, 20.0, 88.0),
            bee.put(vec3(-2.35, -1.25, 0.0)),
            0.108,
            0.45,
        ),
        "bee-side" => (
            turn * vec3(8.0, 6.0, 100.0),
            bee.put(vec3(-1.7, -0.9, 0.0)),
            0.125,
            0.60,
        ),
        "bee-face" => (
            turn * (foreplay_fauna::honey_bee::turned() * vec3(72.0, 40.0, 11.0)),
            bee.put(vec3(2.9, -0.9, 0.0)),
            0.075,
            0.60,
        ),
        "bee-wing" => (
            vec3(-12.0, 78.0, 44.0),
            bee.put(vec3(-4.6, 0.8, 2.6)),
            0.075,
            0.45,
        ),
        _ => (
            vec3(44.0, 40.0, 84.0),
            bee.put(vec3(-1.7, -0.9, 0.0)),
            0.108,
            0.95,
        ),
    };
    let sky = |d: Vec3| {
        let up = d.y * 0.5 + 0.5;
        vec3(0.16, 0.20, 0.07).lerp(vec3(0.62, 0.80, 1.05), smooth(0.40, 0.75, up)) * 0.95
    };
    let backdrop = garden(23, -from.normalize());
    let sun = (
        // Its face looks down, so the sun stands behind the camera for it.
        if what == "bee-face" {
            from.normalize() + Vec3::Y * 0.55 + Vec3::X * 0.35
        } else {
            vec3(0.50, 0.70, 0.52)
        },
        vec3(3.3, 3.0, 2.5) * PI * 0.85,
        0.02,
    );
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye: to + from,
        to,
        view,
        open,
        focus: from.length() - 1.6,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// A crocodile or an alligator that suns itself on a bank of mud.
fn bank(out: &str, what: &str, (w, mut h): (usize, usize), rays: usize) {
    use foreplay_fauna::croc::{Croc, Stance};
    let start = std::time::Instant::now();
    let (who, green) = if what.starts_with("croc") {
        (Croc::Crocodile, 0.0)
    } else {
        (Croc::Alligator, 1.0)
    };
    let head = what.contains("-head");
    let near = what.contains("-eye") || eye::ALONE.load(std::sync::atomic::Ordering::Relaxed);
    let cells = if near {
        [0.00035, 0.0016, 0.0]
    } else if head {
        [0.0005, 0.0012, 0.0032]
    } else {
        [0.0008, 0.0020, 0.0028]
    };
    // For looking at it beside a photograph: turned as its camera was found.
    let shot: Vec<f32> = std::env::var("LAID")
        .map(|s| s.split(',').filter_map(|n| n.parse().ok()).collect())
        .unwrap_or_default();
    let put = if let [y, q, r, ..] = shot[..] {
        let hide = foreplay_fauna::croc::Hide::new(who, Stance::Lying);
        let tip = hide.from_head(Vec3::ZERO);
        let axis = |a: Vec3| (hide.from_head(a) - tip).normalize();
        let head = Mat3::from_cols(axis(Vec3::X), axis(Vec3::Y), axis(Vec3::Z)).transpose();
        bevy_math::Affine3A::from_mat3(
            Mat3::from_rotation_z(r) * Mat3::from_rotation_x(q) * Mat3::from_rotation_y(y) * head,
        ) * bevy_math::Affine3A::from_translation(-tip)
    } else {
        bevy_math::Affine3A::IDENTITY
    };
    let mut beast = croc::Beast::new(who, Stance::Lying, cells, put);
    println!("{} triangles", beast.tris.len());
    let sky = |d: Vec3| {
        let up = d.y.max(0.0);
        vec3(1.00, 0.92, 0.80).lerp(vec3(0.26, 0.42, 0.66), 1.0 - (-3.6 * up).exp())
            * if d.y < 0.0 { vec3(0.38, 0.33, 0.24) } else { Vec3::ONE }
    };
    // Over the water: a bank of dry grass and acacias, or cypresses and moss.
    // The photos were taken on bare light ground, which lights them from below.
    let grown = if shot.is_empty() { green } else { 0.0 };
    let glow = if shot.is_empty() { 1.0 } else { 1.7 };
    let land = |d: Vec3| {
        let a = d.x.atan2(d.z.abs());
        let wood = |k: f32, o: f32| hippo::hum(a * k, o);
        let hill = 0.028 + 0.010 * wood(5.0, 1.0);
        let crown = hill + (0.060 + 0.26 * grown) * (wood(9.0, 3.0) * 0.5 + 0.4 * wood(23.0, 7.0) + 0.35 + 0.5 * grown).max(0.0);
        let far = sky(d);
        let trees = vec3(0.115, 0.125, 0.060).lerp(vec3(0.062, 0.098, 0.036), grown)
            * (1.0 + 0.7 * hippo::hum(a * 34.0, d.y * 40.0));
        let grass = vec3(0.50, 0.37, 0.185).lerp(vec3(0.16, 0.22, 0.070), grown)
            * glow
            * (1.0 + 0.25 * hippo::hum(a * 30.0, d.y * 90.0));
        let c = far.lerp(trees.lerp(far, 0.14), smooth(crown + 0.015, crown - 0.015, d.y));
        c.lerp(grass, smooth(hill + 0.008, hill - 0.012, d.y))
    };
    // From a photo's camera the light comes from beside the camera.
    let high = if shot.is_empty() { vec3(0.50, 0.72, 0.42) } else { vec3(-0.40, 0.42, 0.85) };
    // `CLOUDY=1`: the soft white light of most photographs.
    let cloudy = std::env::var_os("CLOUDY").is_some();
    let land = |d: Vec3| {
        if !cloudy {
            land(d)
        } else {
            // No hard horizon: it would lie as a line across the eye. The sun
            // behind the clouds is a wide pale patch.
            let up = Vec3::splat(1.35) * (0.80 + 0.95 * d.y.max(0.0));
            let patch = 2.4 * d.dot(high).max(0.0).powi(8);
            vec3(0.50, 0.44, 0.36).lerp(up, smooth(-0.15, 0.45, d.y)) + Vec3::splat(patch)
        }
    };
    let sun = if cloudy {
        (high, vec3(3.2, 3.0, 2.7) * PI * 0.04, 0.45)
    } else {
        (high, vec3(3.5, 3.0, 2.4) * PI * 0.72, 0.030)
    };
    let long = who.long();
    let mut lens = if head || near {
        let to = beast.hide.from_head(vec3(0.0, -0.02, -0.50));
        let from = vec3(1.0, 0.20, 0.52).normalize() * 4.4;
        Lens { eye: to + from, to, view: 1.02 * long / 4.4, open: 0.011, focus: from.length() - 0.18 * long }
    } else if what.ends_with("-top") {
        let to = vec3(0.0, 0.05, -1.15 * long);
        let from = vec3(0.45, 1.0, 0.25).normalize() * 9.0;
        Lens { eye: to + from, to, view: 0.47 * long / 0.52, open: 0.0, focus: from.length() }
    } else {
        // A long low picture for a long low animal.
        h = w * 47 / 100;
        let to = vec3(0.16, 0.34 * long, 0.27 * long);
        let from = vec3(0.92, 0.20, 0.90).normalize() * 6.0;
        Lens { eye: to + from, to, view: 0.186 * long / 0.52, open: 0.012, focus: from.length() - 1.15 * long }
    };
    if let [_, _, _, s, x, y, tall] = shot[..] {
        // Dots to a head, and where the tip of its nose is.
        h = tall as usize;
        let dots = s / long;
        let to = vec3((w as f32 / 2.0 - x) / dots, (y - h as f32 / 2.0) / dots, 0.0);
        lens = Lens { eye: to + Vec3::Z * 30.0, to, view: h as f32 / dots / 30.0, open: 0.0, focus: 30.0 };
    } else {
        croc::setting(&mut beast.tris, lens.to - lens.eye, 1.15, green, &mut Rng(5));
    }
    let tris = std::mem::take(&mut beast.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| beast.matter(k, c, fine);
    // A photo's long lens sees a sliver of the far bank: here it is drawn wide.
    let bank = |d: Vec3| {
        if shot.is_empty() {
            land(d)
        } else if green > 0.5 {
            // Dry earth and flattened straw, out of focus.
            let (x, y) = (d.x / d.z.abs(), d.y / d.z.abs());
            let soft = hippo::hum(x * 260.0 + 3.0 * hippo::hum(y * 300.0, 2.0), 5.0)
                * 0.5
                + hippo::hum(y * 620.0 + 2.0 * hippo::hum(x * 190.0, 9.0), 7.0);
            vec3(0.36, 0.285, 0.195) * (1.0 + 0.22 * soft)
        } else {
            open_water(d, vec3(0.50, 0.46, 0.42))
        }
    };
    let scene = Scene::new(tris, &matter, &land, &bank, sun);
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// An ostrich on the dry grass of the veld, in the light of the afternoon.
fn veld(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let brow = foreplay_fauna::ostrich::BROW;
    let close = matches!(
        what,
        "ostrich-face" | "ostrich-front" | "ostrich-head" | "ostrich-eye"
    );
    let (from, to, view, blur) = match what {
        "ostrich-face" => (
            vec3(2400.0, 60.0, 380.0),
            brow + vec3(0.0, -45.0, 12.0),
            0.105,
            9.0,
        ),
        "ostrich-head" => (
            vec3(1700.0, 120.0, 1700.0),
            brow + vec3(0.0, -45.0, 12.0),
            0.105,
            9.0,
        ),
        "ostrich-front" => (
            vec3(520.0, -40.0, 2340.0),
            brow + vec3(0.0, -30.0, 0.0),
            0.085,
            7.0,
        ),
        "ostrich-eye" => (
            vec3(1150.0, 60.0, 560.0),
            brow + vec3(30.0, 0.0, 6.0),
            0.070,
            2.5,
        ),
        "ostrich-toes" => (
            vec3(1300.0, 700.0, 1100.0),
            vec3(60.0, 110.0, 40.0),
            0.230,
            6.0,
        ),
        "ostrich-hock" => (
            vec3(1900.0, 300.0, 700.0),
            vec3(60.0, 520.0, -20.0),
            0.230,
            6.0,
        ),
        "ostrich-skull" => (
            vec3(2400.0, 60.0, 380.0),
            brow + vec3(0.0, -35.0, 12.0),
            0.095,
            4.0,
        ),
        "ostrich-heart" => (
            vec3(5200.0, 500.0, 900.0),
            vec3(60.0, 1090.0, 20.0),
            0.115,
            6.0,
        ),
        "ostrich-run" => (
            vec3(7200.0, 150.0, 2600.0),
            vec3(0.0, 960.0, 60.0),
            0.300,
            12.0,
        ),
        "ostrich-front-on" => (
            vec3(900.0, 100.0, 7600.0),
            vec3(0.0, 1010.0, 0.0),
            0.300,
            12.0,
        ),
        _ => (
            vec3(7600.0, 200.0, 900.0),
            vec3(0.0, 1010.0, -10.0),
            0.300,
            12.0,
        ),
    };
    let open = |part: ostrich_inside::Open| ostrich::Ostrich::opened(part, &mut Rng(5));
    let mut bird = match what {
        "ostrich-bones" | "ostrich-skull" => open(ostrich_inside::Open::Bones),
        "ostrich-muscles" => open(ostrich_inside::Open::Muscles),
        "ostrich-inside" | "ostrich-heart" => open(ostrich_inside::Open::Inside),
        _ => ostrich::Ostrich::new(close, what == "ostrich-run", &mut Rng(5)),
    };
    println!("{} triangles", bird.tris.len());
    let sky = |d: Vec3| {
        let up = d.y.max(0.0);
        vec3(0.80, 0.84, 0.86).lerp(vec3(0.16, 0.34, 0.66), 1.0 - (-2.8 * up).exp())
    };
    let behind = |d: Vec3| ostrich::behind(d);
    let sun = (
        vec3(0.62, 0.66, 0.42),
        vec3(3.6, 3.15, 2.5) * PI * 0.72,
        0.010,
    );
    let tris = std::mem::take(&mut bird.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| bird.matter(k, c, fine);
    let scene = Scene::new(tris, &matter, &sky, &behind, sun);
    let lens = Lens {
        eye: to + from,
        to,
        view,
        open: blur,
        focus: from.length() - if close { 40.0 } else { 80.0 },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// An elephant in dry bush, under a white sky.
fn dry_land(out: &str, what: &str, (w, mut h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let shot: Vec<f32> = std::env::var("LAID")
        .map(|s| s.split(',').filter_map(|n| n.parse().ok()).collect())
        .unwrap_or_default();
    let turn = if let [y, q, r, ..] = shot[..] {
        Mat3::from_rotation_z(r) * Mat3::from_rotation_x(q) * Mat3::from_rotation_y(y)
    } else {
        Mat3::IDENTITY
    };
    let put = if shot.is_empty() {
        bevy_math::Affine3A::IDENTITY
    } else {
        bevy_math::Affine3A::from_mat3(turn)
            * bevy_math::Affine3A::from_translation(-elephant::BROW)
    };
    let cells = match what {
        "savanna-elephant-eye" => [0.0007, 0.0040, 0.0],
        "savanna-elephant-head" => [0.0016, 0.0050, 0.0150],
        "savanna-elephant-rough" => [0.0060, 0.0170, 0.0240],
        _ => [0.0026, 0.0060, 0.0065],
    };
    let mut beast = elephant::Elephant::new(cells, put);
    println!("{} triangles", beast.tris.len());
    let sky = |d: Vec3| {
        if d.y < 0.0 {
            vec3(0.36, 0.28, 0.19)
        } else {
            vec3(1.0, 1.0, 1.0) * (0.85 + 0.75 * d.y)
        }
    };
    let mut lens = {
        let to = vec3(0.0, 1.62, 0.42);
        let from = vec3(1.0, 0.02, 0.42).normalize() * 24.0;
        Lens { eye: to + from, to, view: 0.170, open: 0.06, focus: from.length() - 0.8 }
    };
    if let [_, _, _, s, x, y, tall] = shot[..] {
        // Dots to a metre, and where the middle between its eyes is.
        h = tall as usize;
        let to = vec3((w as f32 / 2.0 - x) / s, (y - h as f32 / 2.0) / s, 0.0);
        lens = Lens { eye: to + Vec3::Z * 60.0, to, view: h as f32 / s / 60.0, open: 0.0, focus: 60.0 };
    }
    if what != "savanna-elephant-head" && what != "savanna-elephant-eye" {
        let ground = turn * Vec3::Y;
        elephant::ground(&mut beast.tris, put, ground, &mut Rng(7));
    }
    let backdrop = dry_trees((lens.to - lens.eye).normalize());
    let sun = (vec3(0.30, 0.90, 0.45), vec3(3.2, 3.0, 2.7) * PI * 0.22, 0.25);
    let tris = std::mem::take(&mut beast.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| beast.matter(k, c, fine);
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.70);
}

/// A hippopotamus on the bank of a river, late in the day.
fn river(out: &str, what: &str, (w, mut h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    // For looking at it beside a photograph: turned as its camera was found.
    let shot: Vec<f32> = std::env::var("LAID")
        .map(|s| s.split(',').filter_map(|n| n.parse().ok()).collect())
        .unwrap_or_default();
    let put = if let [y, q, r, ..] = shot[..] {
        // About its head.
        bevy_math::Affine3A::from_mat3(
            Mat3::from_rotation_z(r) * Mat3::from_rotation_x(q) * Mat3::from_rotation_y(y),
        ) * bevy_math::Affine3A::from_rotation_x(-hippo::HANG)
            * bevy_math::Affine3A::from_translation(-hippo::BROW)
    } else {
        bevy_math::Affine3A::IDENTITY
    };
    let cells = match what {
        "hippo-head" | "hippo-front" => [0.0008, 0.0020, 0.0060],
        "hippo-lid" => [0.0009, 0.0045, 0.0],
        "hippo-rough" => [0.0016, 0.0040, 0.0100],
        _ => [0.0012, 0.0030, 0.0045],
    };
    let mut hippo = hippo::Hippo::new(cells, put);
    println!("{} triangles", hippo.tris.len());
    let sky = |d: Vec3| {
        let up = d.y.max(0.0);
        vec3(1.02, 0.90, 0.74).lerp(vec3(0.26, 0.42, 0.66), 1.0 - (-3.6 * up).exp())
            * if d.y < 0.0 {
                vec3(0.42, 0.34, 0.24)
            } else {
                Vec3::ONE
            }
    };
    // Across the river: dry grass, a line of acacias, haze, all far off.
    let land = |d: Vec3| {
        let a = d.x.atan2(d.z.abs());
        let wood = |k: f32, o: f32| hippo::hum(a * k, o);
        let hill = 0.030 + 0.012 * wood(5.0, 1.0);
        let crown = hill + 0.060 * (wood(9.0, 3.0) * 0.6 + 0.5 * wood(23.0, 7.0) + 0.35).max(0.0);
        let far = sky(d);
        let trees = vec3(0.115, 0.125, 0.060) * (1.0 + 0.5 * hippo::hum(a * 40.0, d.y * 60.0));
        let grass = vec3(0.50, 0.37, 0.185) * (1.0 + 0.25 * hippo::hum(a * 30.0, d.y * 90.0));
        let c = far.lerp(
            trees.lerp(far, 0.18),
            smooth(crown + 0.012, crown - 0.012, d.y),
        );
        c.lerp(grass, smooth(hill + 0.008, hill - 0.012, d.y))
    };
    let high = if shot.is_empty() { vec3(0.45, 0.75, 0.55) } else { vec3(0.52, 0.42, 0.75) };
    let sun = (
        high,
        vec3(3.5, 3.0, 2.4) * PI * 0.72,
        0.030,
    );
    let mut lens = match what {
        "hippo-head" => {
            let a = 0.86f32;
            let to = vec3(0.02, 0.74, 1.72);
            let from = vec3(a.sin(), 0.10, a.cos()) * 5.2;
            Lens {
                eye: to + from,
                to,
                view: 0.205,
                open: 0.020,
                focus: from.length() - 0.24,
            }
        }
        "hippo-front" => {
            let to = vec3(0.0, 0.74, 1.30);
            let from = vec3(0.10, 0.02, 1.0) * 6.5;
            Lens {
                eye: to + from,
                to,
                view: 0.24,
                open: 0.018,
                focus: from.length() - 0.72,
            }
        }
        _ => {
            let a = 1.05f32;
            let to = vec3(0.0, 0.66, 0.50);
            let from = vec3(a.sin(), 0.085, a.cos()) * 9.5;
            Lens {
                eye: to + from,
                to,
                view: 0.278,
                open: 0.020,
                focus: from.length() - 0.45,
            }
        }
    };
    if let [_, _, _, s, x, y, tall] = shot[..] {
        // Millimetres to dots, and where the middle of the head is.
        h = tall as usize;
        let dots = s * 1000.0;
        let to = vec3(
            (w as f32 / 2.0 - x) / dots,
            (y - h as f32 / 2.0) / dots,
            0.0,
        );
        lens = Lens {
            eye: to + Vec3::Z * 30.0,
            to,
            view: h as f32 / dots / 30.0,
            open: 0.0,
            focus: 30.0,
        };
    } else if what != "hippo-rough" {
        hippo::river(&mut hippo.tris, lens.to - lens.eye, &mut Rng(5));
    }
    let tris = std::mem::take(&mut hippo.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| hippo.matter(k, c, fine);
    // A photo's long lens sees a sliver of the far bank: here it is drawn wide.
    let bank = |d: Vec3| {
        if shot.is_empty() { land(d) } else { open_water(d, vec3(0.20, 0.33, 0.56)) }
    };
    let scene = Scene::new(tris, &matter, &land, &bank, sun);
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

fn deep(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let game = what.starts_with("game-");
    let tris = if game {
        jelly::moments(what.ends_with("near"))
    } else {
        jelly::bloom(what == "jelly-inside", &mut Rng(3))
    };
    println!("{} triangles", tris.len());
    let (from, to, view, open) = match what {
        "game-jelly" => (vec3(0.5, -0.25, 5.2), vec3(0.0, -0.04, 0.0), 0.62, 0.0),
        "jelly-side" => (vec3(0.9, 0.35, 5.1), vec3(0.02, -0.08, 0.0), 0.25, 0.018),
        "jelly-inside" => (vec3(0.5, -0.25, 5.2), vec3(-0.02, -0.06, 0.0), 0.23, 0.006),
        "jelly-near" => (vec3(0.5, -0.25, 5.2), vec3(0.04, 0.05, 0.10), 0.115, 0.020),
        _ => (vec3(0.5, -0.25, 5.2), vec3(-0.02, -0.04, 0.0), 0.25, 0.026),
    };
    let sky = |d: Vec3| {
        let up = d.y + 0.05 * (d.x * 3.0).sin();
        let deep = vec3(0.0015, 0.013, 0.042);
        let high = vec3(0.016, 0.170, 0.36);
        // Shafts of sun from the surface.
        let lean = d.x + 0.35 * d.y;
        let shaft = 0.5 + 0.28 * (lean * 41.0).sin() + 0.22 * (lean * 97.0 + 1.0).sin();
        let k = smooth(-0.16, 0.26, up);
        deep.lerp(high, k * k * 0.9 + k * 0.10 * (0.6 + 0.8 * shaft))
    };
    let matter = |k: u16, c: &Corner, _: bool, _: f32| jelly::matter(k, c);
    let sun = (
        vec3(-0.35, 0.86, 0.36).normalize(),
        vec3(2.2, 2.7, 3.0),
        0.01,
    );
    let scene = Scene::new(tris, &matter, &sky, &sky, sun);
    let lens = Lens {
        eye: to + from,
        to,
        view,
        open,
        focus: from.length() - 0.30,
    };
    let pic = scene.glow(&lens, (w, h), rays, 0.34);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 1.0);
}

/// Every other one opens its jaw.
fn biter(plan: &foreplay_fauna::shark::Shark, i: usize, at: Vec3) -> foreplay_fauna::shark::Hunter {
    let mut one = plan.swimmer(at, 0.0, 0.17 * i as f32);
    one.bite = (i % 2) as f32;
    one
}

fn reef(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    type Look = Box<dyn Fn(u16, &Corner, f32) -> Option<Matter> + Sync>;
    let (tris, look): (Vec<Tri>, Look) = if what.starts_with("shark") {
        let mut fish = leopard::Leopard::new(
            match what {
                "shark-muscles" => 1,
                "shark-inside" => 2,
                _ => 0,
            },
            &mut Rng(3),
        );
        let tris = std::mem::take(&mut fish.tris);
        (tris, Box::new(move |k, c, fine| fish.matter(k, c, fine)))
    } else if what.starts_with("batray") || what.starts_with("stingray") {
        let mut fish = batray::Batray::new(
            if what.starts_with("stingray") {
                &foreplay_fauna::stingray::STINGRAY
            } else {
                &foreplay_fauna::batray::BAT_RAY
            },
            0.0021,
            match what {
                "batray-muscles" | "stingray-muscles" => 1,
                "batray-inside" | "stingray-inside" => 2,
                _ => 0,
            },
        )
        .over_sand(&mut Rng(3));
        let tris = std::mem::take(&mut fish.tris);
        (tris, Box::new(move |k, c, fine| fish.matter(k, c, fine)))
    } else if what.starts_with("salmon") {
        let mut fish = salmon::Salmon::new(
            match what {
                "salmon-muscles" => 1,
                "salmon-inside" => 2,
                _ => 0,
            },
            &mut Rng(3),
        );
        let tris = std::mem::take(&mut fish.tris);
        (tris, Box::new(move |k, c, fine| fish.matter(k, c, fine)))
    } else {
        let mut fish = garibaldi::Garibaldi::new(
            match what {
                "garibaldi-muscles" => 1,
                "garibaldi-inside" => 2,
                _ => 0,
            },
            &mut Rng(3),
        );
        let tris = std::mem::take(&mut fish.tris);
        (tris, Box::new(move |k, c, fine| fish.matter(k, c, fine)))
    };
    println!("{} triangles", tris.len());
    let (from, to, view, open) = match what {
        "garibaldi-head" => (vec3(-1.5, 0.35, 4.6), vec3(0.17, 0.025, 0.05), 0.095, 0.030),
        "salmon-head" => (
            vec3(-0.75, 0.12, 1.5),
            vec3(0.185, -0.060, 0.0),
            0.165,
            0.008,
        ),
        "salmon-back" => (vec3(-1.3, 1.1, 1.9), vec3(0.50, -0.03, 0.0), 0.29, 0.012),
        "salmon-muscles" | "salmon-inside" => (
            vec3(-0.80, 0.24, 2.4),
            vec3(0.560, -0.040, 0.02),
            0.262,
            0.010,
        ),
        "salmon" => (
            vec3(-0.95, 0.24, 2.5),
            vec3(0.575, -0.035, 0.02),
            0.345,
            0.014,
        ),
        "stingray" => (vec3(-1.75, 1.15, 1.10), vec3(0.52, 0.02, 0.02), 0.56, 0.012),
        "stingray-above" => (vec3(0.02, 2.4, 0.0), vec3(0.62, 0.0, 0.0), 0.60, 0.004),
        "stingray-head" => (vec3(-1.10, 0.62, 0.95), vec3(0.24, 0.03, 0.04), 0.26, 0.008),
        "stingray-eye" => (vec3(-0.45, 0.42, 1.10), vec3(0.265, 0.045, 0.09), 0.075, 0.004),
        "stingray-muscles" | "stingray-inside" => {
            (vec3(-1.55, 2.05, 0.35), vec3(0.50, 0.03, 0.0), 0.46, 0.010)
        }
        "batray" => (vec3(-1.80, 1.35, 0.80), vec3(0.46, 0.03, 0.0), 0.50, 0.012),
        "batray-muscles" | "batray-inside" => {
            (vec3(-1.55, 2.05, 0.35), vec3(0.37, 0.07, 0.0), 0.335, 0.010)
        }
        "batray-front" => (vec3(-1.60, 0.36, 0.10), vec3(0.14, 0.02, 0.0), 0.24, 0.008),
        "batray-eye" => (vec3(-0.45, 0.30, 1.10), vec3(0.110, 0.020, 0.080), 0.085, 0.004),
        "batray-head" => (vec3(-1.25, 0.42, 0.95), vec3(0.14, 0.02, 0.03), 0.24, 0.008),
        "shark" | "shark-muscles" | "shark-inside" => (
            vec3(-1.15, 0.16, 2.2),
            vec3(0.47, -0.030, 0.0),
            0.325,
            0.012,
        ),
        "shark-face" => (vec3(-0.42, 0.62, 1.05), vec3(0.075, 0.0, 0.030), 0.125, 0.006),
        "shark-head" => (vec3(-0.75, -0.10, 1.5), vec3(0.135, 0.0, 0.0), 0.17, 0.008),
        _ => (vec3(-1.3, 0.45, 4.6), vec3(0.60, 0.0, 0.03), 0.225, 0.040),
    };
    let sky = |d: Vec3| {
        let up = vec3(0.30, 0.62, 0.60) * 1.25;
        let level = vec3(0.045, 0.150, 0.150);
        let down = vec3(0.030, 0.050, 0.045);
        if d.y > 0.0 {
            level.lerp(up, smooth(0.05, 0.9, d.y))
        } else {
            level.lerp(down, smooth(0.0, -0.6, d.y))
        }
    };
    let backdrop = |d: Vec3| {
        // Lighter up to the surface, with a few dim shafts in it.
        let k = smooth(-0.30, 0.10, d.y);
        let shaft = 1.0 + 0.12 * (9.0 * d.x - 5.0 * d.y).sin() * (17.0 * d.x - 8.0 * d.y + 1.3).sin();
        vec3(0.012, 0.055, 0.060)
            .lerp(vec3(0.040, 0.175, 0.180), k)
            .lerp(vec3(0.110, 0.370, 0.350), smooth(-0.02, 0.24, d.y) * shaft)
    };
    let sun = (
        vec3(-0.35, 0.85, 0.52),
        vec3(3.0, 3.3, 2.9) * PI * 0.62,
        0.05,
    );
    let tiny = what.starts_with("shark");
    // The way back to the eye takes red first, then the rest.
    let eye = to + from;
    let near = from.length();
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| {
        let mut m = look(k, c, fine)?;
        if tiny && matches!(k, leopard::SKIN | leopard::FIN) {
            m = shark::pelt(m, c, fine, 1.3, [eye, sun.0]);
        }
        let far = (c.p.distance(eye) - near - 0.4).max(0.0);
        if fine > 0.0 && far > 0.0 {
            let murk = 1.0 - (-0.30 * far).exp();
            m.colour = m.colour.lerp(vec3(0.030, 0.110, 0.110), murk);
        }
        Some(m)
    };
    let scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    let lens = Lens {
        eye,
        to,
        view,
        open,
        focus: near
            - if !what.starts_with("garibaldi") {
                0.05
            } else {
                0.10
            },
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.72);
}

/// A blue whale and her calf in open water, under the light of the waves.
fn ocean(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let open = match what {
        _ if what.ends_with("-muscles") || what.ends_with("-face") => 1,
        "orca-inside" | "orca-heart" | "dolphin-inside" | "dolphin-heart" | "whale-inside" | "humpback-inside"
        | "sperm-inside" | "beluga-inside" | "manatee-inside" | "manatee-skull" | "beluga-heart" | "white-inside" | "megalodon-inside" | "white-heart" | "hammer-inside" | "reef-inside" | "whaleshark-inside" | "goblin-inside" | "sperm-heart" | "whale-heart"
        | "turtle-inside" | "turtle-heart" | "manta-inside" => 2,
        _ => 0,
    };
    // `DRAFT=1` for a quick look at the shape.
    let draft = std::env::var_os("DRAFT").is_some();
    let detail = |much: usize, some: usize| if draft { 220 } else if w > 1000 { much } else { some };
    let fine = detail(800, 500);
    let calf = matches!(what, "whale" | "whale-calf" | "humpback" | "humpback-calf");
    let coat = if what.starts_with("orca") {
        Some(Coat::Orca)
    } else if what.starts_with("dolphin") {
        Some(Coat::Dolphin)
    } else if what.starts_with("sperm") {
        Some(Coat::Sperm)
    } else if what.starts_with("beluga") {
        Some(Coat::Beluga)
    } else {
        None
    };
    let turtle = what.starts_with("turtle");
    let mut pair = whale::Whale { tris: Vec::new() };
    let big = shark::kind(what);
    let manta = what.starts_with("manta").then(|| {
        let cell = if w > 1000 { 0.0016 } else { 0.0022 };
        batray::Batray::new(&foreplay_fauna::manta::MANTA, cell, open)
    });
    let cow = what.starts_with("manatee");
    let tris = if cow {
        manatee::build(open, matches!(what, "manatee-near" | "manatee-head" | "manatee-front" | "manatee-eye"), &mut Rng(3))
    } else if let Some(plan) = big {
        shark::build(plan, open, detail(800, 500), &mut Rng(3))
    } else if let Some(ray) = &manta {
        let mut tris = ray.tris.clone();
        whale::motes_beyond(&mut tris, 0.6, &mut Rng(3));
        tris
    } else if turtle {
        turtle::build(what, open, detail(420, 260), &mut Rng(3))
    } else if let Some(coat) = coat {
        let alone = !matches!(what, "orca" | "dolphin" | "sperm" | "beluga");
        dolphin::pod(
            coat,
            alone,
            open,
            detail(800, 450),
            &mut Rng(3),
        )
    } else {
        let who = if what.starts_with("humpback") {
            &foreplay_fauna::humpback::HUMPBACK
        } else {
            &foreplay_fauna::whale::BLUE
        };
        pair = whale::Whale::new(who, open, calf, fine, &mut Rng(3));
        std::mem::take(&mut pair.tris)
    };
    println!("{} triangles", tris.len());
    let (from, to, view) = match what {
        "manatee" => (vec3(-1.10, 0.10, 1.05), vec3(0.440, 0.030, -0.02), 0.50),
        "manatee-muscles" | "manatee-inside" => (vec3(-0.62, 0.12, 1.45), vec3(0.470, 0.030, 0.0), 0.46),
        "manatee-skull" => (vec3(-0.14, 0.05, 0.75), vec3(0.130, 0.020, 0.0), 0.30),
        "manatee-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.040, 0.0), 0.44),
        "manatee-top" => (vec3(0.0, 2.0, 0.10), vec3(0.50, 0.0, 0.0), 0.44),
        "manatee-under" => (vec3(-0.75, -0.16, 0.95), vec3(0.34, 0.01, 0.0), 0.46),
        "manatee-head" => (vec3(-0.12, 0.03, 0.75), vec3(0.120, 0.040, 0.0), 0.27),
        "manatee-near" => (vec3(-0.50, 0.10, 0.36), vec3(0.090, 0.030, 0.0), 0.30),
        "manatee-front" => (vec3(-0.80, 0.06, 0.04), vec3(0.100, 0.020, 0.0), 0.34),
        "manatee-tail" => (vec3(1.25, 0.95, 0.35), vec3(0.88, 0.0, 0.0), 0.36),
        "manatee-eye" => (vec3(-0.14, 0.04, 0.40), vec3(0.070, 0.040, 0.03), 0.11),
        "humpback" => (vec3(-1.05, -0.02, 1.25), vec3(0.500, -0.020, 0.06), 0.52),
        "humpback-head" => (vec3(-0.34, 0.08, 0.62), vec3(0.150, -0.020, 0.03), 0.40),
        "humpback-near" => (vec3(-0.75, 0.02, 0.42), vec3(0.220, -0.040, 0.03), 0.52),
        "humpback-calf" => (vec3(-0.45, 0.14, 0.9), vec3(0.52, 0.12, 0.14), 0.36),
        "humpback-tail" => (vec3(0.65, -0.30, 0.75), vec3(0.93, 0.0, 0.0), 0.46),
        "humpback-top" => (vec3(-0.10, 1.9, 0.15), vec3(0.50, 0.0, 0.0), 0.50),
        "humpback-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, -0.060, 0.0), 0.46),
        "humpback-under" => (vec3(-0.55, -1.40, 0.70), vec3(0.45, -0.02, 0.0), 0.52),
        "humpback-eye" => (vec3(-0.10, 0.02, 0.40), vec3(0.200, -0.032, 0.05), 0.16),
        "humpback-muscles" | "humpback-inside" => {
            (vec3(-0.42, 0.12, 1.62), vec3(0.512, -0.040, 0.0), 0.500)
        }
        "whale-head" => (vec3(-0.30, 0.04, 0.62), vec3(0.150, -0.012, 0.03), 0.31),
        "whale-calf" => (vec3(-0.45, 0.14, 0.9), vec3(0.52, 0.12, 0.14), 0.36),
        "whale-tail" => (vec3(0.55, 0.22, 0.75), vec3(0.90, 0.0, 0.0), 0.40),
        "whale-top" => (vec3(-0.10, 1.9, 0.15), vec3(0.50, 0.0, 0.0), 0.46),
        "whale-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.0, 0.0), 0.42),
        "whale-muscles" | "whale-inside" => {
            (vec3(-0.42, 0.12, 1.62), vec3(0.512, -0.020, 0.0), 0.465)
        }
        "orca-muscles" | "orca-inside" | "dolphin-muscles" | "dolphin-inside"
        | "beluga-muscles" | "beluga-inside" | "sperm-muscles" | "sperm-inside" => {
            (vec3(-0.50, 0.14, 1.60), vec3(0.500, 0.020, 0.0), 0.470)
        }
        "manta" => (vec3(-1.05, -0.12, 0.92), vec3(0.150, 0.040, 0.0), 0.46),
        "manta-head" => (vec3(-0.72, 0.10, 0.44), vec3(0.030, 0.0, 0.03), 0.34),
        "manta-front" => (vec3(-1.6, 0.03, 0.05), vec3(0.10, 0.05, 0.0), 0.40),
        "manta-near" => (vec3(-0.80, -0.06, 0.05), vec3(0.03, -0.005, 0.0), 0.36),
        "manta-above" => (vec3(0.05, 2.0, 0.0), vec3(0.20, 0.0, 0.0), 0.40),
        "manta-under" => (vec3(0.05, -2.0, 0.0), vec3(0.20, 0.0, 0.0), 0.40),
        "manta-belly" => (vec3(-0.55, -0.95, 0.65), vec3(0.17, 0.02, 0.0), 0.48),
        "manta-eye" => (vec3(-0.16, 0.05, 0.34), vec3(0.028, 0.0, 0.125), 0.20),
        "manta-muscles" | "manta-inside" => (vec3(-1.05, 1.45, 0.55), vec3(0.20, 0.03, 0.0), 0.44),
        "manta-face" => (vec3(-0.62, 0.62, 0.40), vec3(0.06, 0.0, 0.0), 0.36),
        "megalodon" => (vec3(-0.92, -0.10, 1.10), vec3(0.420, 0.020, 0.0), 0.47),
        "megalodon-head" => (vec3(-0.40, -0.13, 0.52), vec3(0.120, -0.008, 0.0), 0.40),
        "megalodon-mouth" => (vec3(-0.30, -0.16, 0.30), vec3(0.070, -0.012, 0.0), 0.24),
        "megalodon-jaw" => (vec3(-0.40, -0.16, 0.12), vec3(0.090, -0.030, 0.010), 0.20),
        "megalodon-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.015, 0.0), 0.44),
        "megalodon-front" => (vec3(-1.6, -0.05, 0.10), vec3(0.20, 0.0, 0.0), 0.36),
        "megalodon-muscles" | "megalodon-inside" => {
            (vec3(-0.50, 0.10, 1.60), vec3(0.500, 0.010, 0.0), 0.470)
        }
        "megalodon-face" => (vec3(-0.30, 0.03, 0.62), vec3(0.130, -0.010, 0.0), 0.42),
        "megalodon-heart" => (vec3(-0.12, 0.04, 0.80), vec3(0.340, -0.010, 0.0), 0.50),
        "megalodon-top" => (vec3(0.0, 2.0, 0.10), vec3(0.50, 0.0, 0.0), 0.44),
        "white" => (vec3(-0.92, -0.10, 1.10), vec3(0.420, 0.020, 0.0), 0.47),
        "white-head" => (vec3(-0.40, -0.13, 0.52), vec3(0.120, -0.008, 0.0), 0.40),
        "white-mouth" => (vec3(-0.30, -0.16, 0.30), vec3(0.070, -0.012, 0.0), 0.24),
        "white-jaw" => (vec3(-0.40, -0.16, 0.12), vec3(0.090, -0.030, 0.010), 0.20),
        "white-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.015, 0.0), 0.44),
        "white-front" => (vec3(-1.6, -0.05, 0.10), vec3(0.20, 0.0, 0.0), 0.36),
        "white-muscles" | "white-inside" => {
            (vec3(-0.50, 0.10, 1.60), vec3(0.500, 0.010, 0.0), 0.470)
        }
        "white-face" => (vec3(-0.30, 0.03, 0.62), vec3(0.130, -0.010, 0.0), 0.42),
        "white-heart" => (vec3(-0.12, 0.04, 0.80), vec3(0.340, -0.010, 0.0), 0.50),
        "white-top" => (vec3(0.0, 2.0, 0.10), vec3(0.50, 0.0, 0.0), 0.44),
        "whaleshark" => (vec3(-1.02, 0.10, 1.05), vec3(0.430, 0.010, 0.0), 0.48),
        "whaleshark-head" => (vec3(-0.36, 0.06, 0.52), vec3(0.120, -0.004, 0.0), 0.42),
        "whaleshark-near" => (vec3(-0.62, 0.05, 0.26), vec3(0.120, 0.000, 0.0), 0.46),
        "whaleshark-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.010, 0.0), 0.44),
        "whaleshark-above" => (vec3(0.02, 2.0, 0.10), vec3(0.50, 0.0, 0.0), 0.44),
        "whaleshark-under" => (vec3(-0.75, -0.70, 1.0), vec3(0.45, 0.0, 0.0), 0.48),
        "whaleshark-eye" => (vec3(-0.10, 0.02, 0.34), vec3(0.047, -0.008, 0.09), 0.20),
        "whaleshark-face" => (vec3(-0.40, 0.16, 0.50), vec3(0.120, 0.000, 0.0), 0.42),
        "whaleshark-muscles" | "whaleshark-inside" => {
            (vec3(-0.50, 0.10, 1.60), vec3(0.500, 0.010, 0.0), 0.470)
        }
        "goblin" => (vec3(-1.02, 0.10, 1.05), vec3(0.430, 0.010, 0.0), 0.48),
        "goblin-head" => (vec3(-0.36, 0.06, 0.52), vec3(0.120, -0.004, 0.0), 0.42),
        "goblin-near" => (vec3(-0.62, 0.05, 0.26), vec3(0.120, 0.000, 0.0), 0.46),
        "goblin-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.010, 0.0), 0.44),
        "goblin-above" => (vec3(0.02, 2.0, 0.10), vec3(0.50, 0.0, 0.0), 0.44),
        "goblin-under" => (vec3(-0.75, -0.70, 1.0), vec3(0.45, 0.0, 0.0), 0.48),
        "goblin-eye" => (vec3(-0.10, 0.02, 0.34), vec3(0.127, -0.004, 0.03), 0.20),
        "goblin-face" => (vec3(-0.40, 0.16, 0.50), vec3(0.120, 0.000, 0.0), 0.42),
        "goblin-muscles" | "goblin-inside" => {
            (vec3(-0.50, 0.10, 1.60), vec3(0.500, 0.010, 0.0), 0.470)
        }
        "reef" => (vec3(-1.02, -0.06, 1.05), vec3(0.430, 0.010, 0.0), 0.47),
        "reef-head" => (vec3(-0.36, -0.06, 0.52), vec3(0.120, 0.004, 0.0), 0.40),
        "reef-near" => (vec3(-0.62, -0.16, 0.34), vec3(0.120, 0.000, 0.0), 0.40),
        "reef-face" => (vec3(-0.40, 0.06, 0.52), vec3(0.120, 0.000, 0.0), 0.40),
        "reef-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.015, 0.0), 0.44),
        "reef-above" => (vec3(0.02, 2.0, 0.10), vec3(0.50, 0.0, 0.0), 0.44),
        "reef-under" => (vec3(-0.75, -0.70, 1.0), vec3(0.45, 0.0, 0.0), 0.48),
        "reef-eye" => (vec3(-0.10, 0.02, 0.34), vec3(0.094, 0.007, 0.04), 0.20),
        "reef-muscles" | "reef-inside" => {
            (vec3(-0.50, 0.10, 1.60), vec3(0.500, 0.010, 0.0), 0.470)
        }
        "hammer" => (vec3(-1.02, 0.02, 1.05), vec3(0.430, 0.030, 0.0), 0.47),
        "hammer-head" => (vec3(-0.34, 0.02, 0.48), vec3(0.090, 0.004, 0.030), 0.42),
        "hammer-near" => (vec3(-0.62, -0.13, 0.20), vec3(0.070, 0.000, 0.0), 0.42),
        "hammer-face" => (vec3(-0.40, 0.30, 0.38), vec3(0.075, 0.000, 0.0), 0.46),
        "hammer-under" => (vec3(-0.12, -0.62, 0.02), vec3(0.090, 0.000, 0.0), 0.44),
        "hammer-above" => (vec3(0.02, 2.0, 0.10), vec3(0.50, 0.0, 0.0), 0.44),
        "hammer-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.040, 0.0), 0.44),
        "hammer-front" => (vec3(-1.6, -0.02, 0.10), vec3(0.20, 0.03, 0.0), 0.30),
        "hammer-eye" => (vec3(-0.18, 0.03, 0.34), vec3(0.036, 0.0, 0.112), 0.20),
        "hammer-muscles" | "hammer-inside" => {
            (vec3(-0.50, 0.10, 1.60), vec3(0.500, 0.030, 0.0), 0.470)
        }
        "whale-heart" => (vec3(-0.16, 0.03, 0.70), vec3(0.355, -0.010, 0.02), 0.42),
        "orca-face" | "dolphin-face" | "beluga-face" => (vec3(-0.30, 0.10, 0.62), vec3(0.135, -0.005, 0.0), 0.42),
        "orca-heart" | "dolphin-heart" | "beluga-heart" | "sperm-heart" => (vec3(-0.12, 0.08, 0.80), vec3(0.200, 0.010, 0.0), 0.50),
        "beluga" => (vec3(-1.00, 0.02, 1.15), vec3(0.440, -0.010, -0.06), 0.52),
        "beluga-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, -0.01, 0.0), 0.44),
        "beluga-head" => (vec3(0.0, 0.02, 0.80), vec3(0.110, -0.010, 0.0), 0.30),
        "beluga-near" => (vec3(-0.44, 0.04, 0.50), vec3(0.095, -0.012, 0.01), 0.30),
        "beluga-front" => (vec3(-0.80, -0.10, 0.10), vec3(0.08, -0.010, 0.0), 0.30),
        "beluga-top" => (vec3(0.05, 2.0, 0.10), vec3(0.50, 0.0, 0.0), 0.46),
        "beluga-under" => (vec3(-0.70, -1.10, 0.70), vec3(0.34, -0.01, 0.0), 0.50),
        "beluga-tail" => (vec3(1.35, 0.95, 0.35), vec3(0.95, 0.0, 0.0), 0.36),
        "beluga-eye" => (vec3(-0.05, 0.02, 0.36), vec3(0.090, -0.008, 0.05), 0.16),
        "sperm" => (vec3(-0.80, -0.05, 1.20), vec3(0.420, 0.010, -0.05), 0.54),
        "sperm-near" => (vec3(-0.62, -0.10, 0.62), vec3(0.150, -0.005, 0.02), 0.42),
        "sperm-front" => (vec3(-1.10, -0.05, 0.22), vec3(0.10, 0.0, 0.0), 0.36),
        "sperm-eye" => (vec3(0.08, -0.02, 0.62), vec3(0.205, -0.045, 0.06), 0.26),
        "sperm-face" => (vec3(-0.22, 0.06, 0.90), vec3(0.170, 0.005, 0.0), 0.42),
        "sperm-side" => (vec3(0.0, 0.0, 2.0), vec3(0.50, 0.0, 0.0), 0.44),
        "sperm-head" => (vec3(-0.34, -0.10, 0.80), vec3(0.165, -0.005, 0.0), 0.44),
        "orca" => (vec3(-0.88, 0.02, 1.35), vec3(0.455, 0.030, -0.10), 0.52),
        "orca-side" => (vec3(0.0, 0.03, 2.0), vec3(0.50, 0.04, 0.0), 0.44),
        "orca-head" => (vec3(-0.42, 0.05, 0.62), vec3(0.150, -0.010, 0.03), 0.42),
        "orca-under" => (vec3(-0.45, -0.75, 1.0), vec3(0.45, 0.0, 0.0), 0.52),
        "dolphin" => (vec3(-0.95, 0.04, 1.20), vec3(0.430, 0.000, -0.10), 0.50),
        "dolphin-side" => (vec3(0.0, 0.03, 2.0), vec3(0.50, 0.03, 0.0), 0.44),
        "dolphin-head" => (vec3(-0.36, 0.06, 0.52), vec3(0.120, -0.005, 0.02), 0.36),
        "turtle" => (vec3(-1.10, 0.36, 1.15), vec3(0.30, 0.02, -0.05), 0.52),
        "turtle-muscles" | "turtle-inside" => {
            (vec3(-0.55, 1.15, 1.25), vec3(0.330, 0.0, 0.03), 0.60)
        }
        "turtle-face" => (vec3(-0.35, 0.22, 0.62), vec3(-0.080, 0.040, 0.03), 0.42),
        "turtle-heart" => (vec3(-0.20, 0.75, 0.62), vec3(0.300, 0.0, 0.06), 0.44),
        "turtle-side" => (vec3(0.0, 0.10, 2.0), vec3(0.36, 0.0, 0.0), 0.44),
        "turtle-top" => (vec3(0.0, 2.0, 0.10), vec3(0.36, 0.0, 0.0), 0.44),
        "turtle-head" => (vec3(-0.42, 0.10, 0.52), vec3(-0.150, 0.060, 0.04), 0.36),
        "turtle-under" => (vec3(-0.75, -0.40, 1.35), vec3(0.30, 0.0, 0.0), 0.46),
        "turtle-shell" => (vec3(0.05, 0.75, 0.55), vec3(0.42, 0.12, 0.10), 0.34),
        _ => (vec3(-1.02, -0.02, 1.08), vec3(0.395, -0.005, 0.02), 0.44),
    };
    let dark = what.starts_with("goblin");
    let hump = what.starts_with("humpback");
    // What is opened is shown in clearer water.
    // Smaller animals are seen from nearer by, through less of it.
    let clear = match coat {
        _ if cow => 0.42,
        _ if open > 0 || turtle || big.is_some() || manta.is_some() => 0.30,
        Some(Coat::Orca | Coat::Beluga) => 0.30,
        Some(Coat::Sperm) => 0.50,
        Some(Coat::Dolphin) => 0.32,
        None if hump => 0.42,
        None => 1.0,
    };
    // What is opened is lit all round, as a diver's lamps would.
    let cold = cow || hump || matches!(coat, Some(Coat::Orca | Coat::Beluga));
    let lamp = if manta.is_some() && open == 0 {
        // Sand below, and a diver's lamp.
        vec3(0.230, 0.250, 0.250)
    } else if big.is_some() || manta.is_some() {
        if open > 0 {
            vec3(0.20, 0.21, 0.22)
        } else {
            vec3(0.105, 0.130, 0.150)
        }
    } else if hump && open == 0 {
        vec3(0.035, 0.055, 0.060)
    } else if cold && open == 0 {
        // Cold green water full of light, which comes back from all sides.
        vec3(0.160, 0.195, 0.190)
    } else if turtle && open > 0 {
        vec3(0.07, 0.07, 0.07)
    } else if open > 0 {
        vec3(0.20, 0.21, 0.22)
    } else if coat == Some(Coat::Sperm) {
        vec3(0.060, 0.080, 0.095)
    } else if coat == Some(Coat::Dolphin) {
        // Clear water near the top, and the photographer's lamp.
        vec3(0.170, 0.175, 0.165)
    } else {
        Vec3::ZERO
    };
    let sky = move |d: Vec3| {
        if dark {
            // What the water throws back of the lamp.
            return vec3(0.030, 0.050, 0.070) + if open > 0 { lamp } else { Vec3::ZERO };
        }
        let up = if cold {
            vec3(0.17, 0.60, 0.76)
        } else {
            vec3(0.24, 0.60, 0.92) * 1.35
        } + lamp;
        let level = vec3(0.030, 0.150, 0.330) + lamp;
        let down = vec3(0.022, 0.100, 0.215) + lamp * if big.is_some() { 1.25 } else { 0.8 };
        if d.y > 0.0 {
            level.lerp(up, smooth(0.0, 0.95, d.y))
        } else {
            level.lerp(down, smooth(0.0, -0.7, d.y))
        }
    };
    // Shafts of light fan out from where the sun stands over the water; where
    // the goblin shark lives there is only the lamp of a submersible.
    let sun_way = if dark {
        (from.normalize() + vec3(-0.45, 0.55, 0.0)).normalize()
    } else if cold && open == 0 {
        vec3(-0.40, 0.74, 0.54).normalize()
    } else if coat == Some(Coat::Sperm) {
        vec3(-0.46, 0.66, 0.60).normalize()
    } else if coat == Some(Coat::Dolphin) && open == 0 {
        vec3(-0.35, 0.62, 0.70).normalize()
    } else {
        vec3(-0.30, 0.86, 0.42).normalize()
    };
    let water = move |d: Vec3| {
        if dark {
            let k = smooth(-0.9, 0.7, d.y);
            return vec3(0.0006, 0.0030, 0.0075).lerp(vec3(0.0016, 0.0105, 0.0230), k);
        }
        let [deep, level, high] = if cold {
            [
                vec3(0.0015, 0.0240, 0.0480),
                vec3(0.0080, 0.1150, 0.1900),
                vec3(0.080, 0.400, 0.520),
            ]
        } else {
            [
                vec3(0.0010, 0.0130, 0.0560),
                vec3(0.0050, 0.0640, 0.2000),
                vec3(0.045, 0.260, 0.500),
            ]
        };
        let base = if d.y > 0.0 {
            level.lerp(high, smooth(0.0, 0.55, d.y))
        } else {
            level.lerp(deep, smooth(0.0, -0.45, d.y))
        };
        let a = sun_way.any_orthonormal_vector();
        let b = sun_way.cross(a);
        let round = d.dot(b).atan2(d.dot(a));
        let q = vec2(round * 26.0, 2.0);
        let ray = garibaldi::noise(q) + 0.7 * garibaldi::noise(q * 2.7 + 5.0);
        let ray = smooth(-0.2, 1.3, ray) * smooth(-0.42, 0.30, d.y);
        base * (1.0 + 0.42 * ray)
    };
    let eye = to + from;
    // The skin of the sea from below: a window to the sky where a wave lets
    // it through, a mirror of the deep elsewhere.
    let roof = 0.33 - eye.y;
    let backdrop = move |d: Vec3| {
        let far = roof / d.y.max(1e-4);
        if dark || roof <= 0.0 || far > 14.0 {
            return water(d);
        }
        let p = vec2(eye.x + d.x * far, eye.z + d.z * far);
        let high = |p: Vec2| {
            let q = p + 0.05 * vec2(garibaldi::noise(p * 4.0), garibaldi::noise(p * 4.0 + 7.0));
            0.020 * garibaldi::noise(q * vec2(5.0, 9.0))
                + 0.0085 * garibaldi::noise(q * vec2(15.0, 26.0) + 3.0)
                + 0.0034 * garibaldi::noise(q * vec2(44.0, 60.0) + 9.0)
        };
        let e = 0.004;
        let n = vec3(
            high(p + Vec2::X * e) - high(p - Vec2::X * e),
            -2.0 * e,
            high(p + Vec2::Y * e) - high(p - Vec2::Y * e),
        )
        .normalize();
        let cos = -d.dot(n);
        let through = 1.0 - 1.77 * (1.0 - cos * cos);
        let seen = if through > 0.0 {
            let out = through.sqrt();
            let mirror = 0.03 + 0.97 * (1.0 - out).powi(4);
            let bent = d * 1.33 + n * (1.33 * cos - out);
            let glare = 26.0 * bent.normalize().dot(sun_way).max(0.0).powi(90);
            (vec3(0.55, 0.85, 1.05) + vec3(1.0, 0.97, 0.9) * glare) * (1.0 - mirror)
        } else {
            let back = d + n * 2.0 * cos;
            water(vec3(back.x, -back.y.abs(), back.z)) * 1.1
        };
        let stays = (-0.30 * far).exp();
        let dim = vec3(-0.62 * far, -0.17 * far, -0.10 * far);
        seen * vec3(dim.x.exp(), dim.y.exp(), dim.z.exp()) * stays + water(d) * (1.0 - stays)
    };
    let near = from.length();
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| {
        if big.is_some() && k != whale::MOTE {
            return shark::matter(k, c, if dark { 0.0 } else { 1.0 }).map(|m| match k {
                shark::SKIN | shark::FIN => shark::pelt(m, c, fine, big.map_or(4.5, |b| b.long * 0.00098), [eye, sun_way]),
                _ => m,
            });
        }
        if cow {
            return manatee::matter(k, c, fine);
        }
        if let Some(ray) = manta.as_ref().filter(|_| k != whale::MOTE) {
            return ray.matter(k, c, fine);
        }
        if turtle && k != whale::MOTE {
            return turtle::matter(k, c, fine);
        }
        coat.filter(|_| k != whale::MOTE)
            .and_then(|_| dolphin::matter(k, c, fine))
            .or_else(|| pair.matter(k, c, fine))
    };
    // Water takes the light on its way to the eye, red first.
    let murk = |d: Vec3, far: f32| {
        let stays = if turtle {
            (-(0.27 * far).powi(2)).exp()
        } else {
            (-0.34 * clear * far).exp()
        };
        let dim = vec3(0.62, 0.17, 0.10) * -far * clear;
        let dim = vec3(dim.x.exp(), dim.y.exp(), dim.z.exp());
        (dim * stays, water(d) * (1.0 - stays))
    };
    let light = if dark {
        vec3(3.7, 3.7, 3.5)
    } else if big.is_some() && open > 0 {
        vec3(2.1, 2.3, 2.2)
    } else if big.is_some() || manta.is_some() {
        vec3(2.9, 3.4, 3.4)
    } else if cold {
        vec3(3.1, 3.4, 3.2)
    } else {
        vec3(2.3, 3.3, 3.5)
    };
    let sun = (sun_way, light * PI * 0.72, 0.09);
    let mut scene = Scene::new(tris, &matter, &sky, &backdrop, sun);
    scene.water = Some(&murk);
    let lens = Lens {
        eye,
        to,
        view,
        open: 0.002,
        focus: near - 0.04,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.95);
}

/// A blue morpho with open wings on a leaf of the forest floor.
fn jungle(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    let start = std::time::Instant::now();
    let mut rng = Rng(5);
    let mut stage = Stage {
        tris: Vec::new(),
        wings: WingSkin::morpho(4),
    };
    let middle = vec3(0.0, 11.6, 0.0);
    let mut hinges = hinges(middle, 0.30);
    for (i, hinge) in hinges.iter_mut().enumerate() {
        // Forewings drawn back a little over the hind ones.
        let back = if i < 2 { 0.16 } else { -0.10 };
        hinge.turn *= Quat::from_rotation_y(back);
    }
    wings(&mut stage, &hinges);
    if what != "morpho-scales" {
        let brown = |c: Vec3| {
            let k = c.max_element().min(0.16);
            vec3(0.030, 0.019, 0.013) + vec3(0.42, 0.29, 0.21) * k
        };
        insect(&mut stage, middle, 0, brown, &mut rng);
        for (at, turn, long) in [
            (vec3(-8.0, 0.0, 70.0), 0.12, 150.0),
            (vec3(-70.0, -34.0, 20.0), 1.25, 170.0),
            (vec3(95.0, -42.0, 70.0), -0.75, 190.0),
            (vec3(10.0, -70.0, -30.0), 2.4, 180.0),
            (vec3(-30.0, -62.0, 120.0), 0.6, 160.0),
        ] {
            leaf(&mut stage.tris, at, turn, long);
        }
    }
    println!("{} triangles", stage.tris.len());
    let skin = &stage.wings;
    let matter = |kind: u16, c: &Corner, front: bool, fine: f32| {
        let plain = |colour: Vec3, through: Vec3, rough: f32, gloss: f32| Matter {
            colour,
            through,
            rough,
            gloss,
            n: c.n,
            film: Vec2::ZERO,
        };
        Some(match kind {
            PLAIN => plain(c.colour, Vec3::ZERO, c.uv.x.clamp(0.2, 0.9), 0.04),
            FUR => plain(c.colour, c.colour * 0.4, 0.55, 0.018),
            PETAL => {
                // Cells between the smallest veins.
                let q = c.uv * vec2(90.0, 260.0);
                let cell = (q.x.sin() * q.y.sin()).abs().powf(0.4);
                let colour = c.colour * (0.86 + 0.20 * cell);
                plain(colour, colour * vec3(1.0, 1.25, 0.35) * 0.9, 0.40, 0.032)
            }
            _ => {
                let i = (kind - WING) as usize;
                let h = hinges[i];
                let up = front == (h.side < 0.0);
                let s = skin.look(i / 2, c.uv, !up, fine)?;
                let lean = h.way(vec3(s.lean.x, 0.0, s.lean.y));
                let face = if up { c.n } else { -c.n };
                Matter {
                    colour: s.colour,
                    through: s.through,
                    rough: s.rough,
                    gloss: if s.film.y > 0.0 { 0.030 } else { 0.010 },
                    n: (face + lean).normalize(),
                    film: s.film,
                }
            }
        })
    };
    let sky = |d: Vec3| {
        let up = d.y * 0.5 + 0.5;
        let gap = smooth(0.86, 0.97, d.dot(vec3(-0.25, 0.92, 0.30).normalize()));
        vec3(0.10, 0.16, 0.05).lerp(vec3(0.46, 0.62, 0.60), smooth(0.45, 0.85, up))
            + vec3(1.5, 1.6, 1.6) * gap
    };
    let look = |eye: Vec3, to: Vec3, view: f32, open: f32| Lens {
        eye,
        to,
        view,
        open,
        focus: (to - eye).length(),
    };
    let mut sun = vec3(0.16, 0.86, -0.36);
    let lens = match what {
        "morpho" => look(vec3(62.0, 235.0, 180.0), vec3(-7.0, 14.0, -4.0), 0.345, 1.5),
        "morpho-near" => look(
            vec3(38.0, 105.0, 78.0),
            hinges[0].put(vec2(15.0, 7.0), 2.0),
            0.33,
            0.6,
        ),
        _ => {
            let at = vec2(36.6, 13.5);
            let to = hinges[0].put(at, skin.height(0, at));
            let up = hinges[0].way(Vec3::Y);
            let side = hinges[0].way(Vec3::X);
            sun = up * 0.9 - side * 0.35;
            look(to + up * 100.0 + side * 24.0, to, 0.036, 0.0)
        }
    };
    let backdrop = garden(41, (lens.to - lens.eye).normalize());
    let backdrop = |d: Vec3| backdrop(d) * 0.45;
    let light = (sun, vec3(3.3, 3.0, 2.5) * PI * 0.80, 0.05);
    let scene = Scene::new(stage.tris.clone(), &matter, &sky, &backdrop, light);
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    save(out, &pic, w, 0.62);
}

/// A broad leaf with a drawn out tip; its side veins lift the skin between.
fn leaf(tris: &mut Vec<Tri>, base: Vec3, turn: f32, long: f32) {
    let spin = Quat::from_rotation_y(turn);
    let at = |u: f32, v: f32| {
        let x = u * 2.0 - 1.0;
        let wide = 0.27 * long * (v * PI).sin().max(0.0).powf(0.62) * (1.0 - 0.55 * v) + 0.012;
        let side = v * 13.0 - 1.9 * x.abs();
        let rib = (-((side - side.round()) / 0.075).powi(2)).exp() * smooth(0.02, 0.12, x.abs());
        let main = (-(x * wide / 1.1).powi(2)).exp();
        let swell = 1.5 * (side * PI).sin().abs() * smooth(0.0, 0.4, x.abs());
        let y = 0.09 * wide * x.abs() * 2.0 + swell
            - 1.1 * main
            - 0.5 * rib
            - 0.10 * long * (v - 0.45).powi(2) * 2.0
            + 1.2 * (v * 23.0 + 3.0 * x).sin() * x * x;
        let p = base + spin * vec3(x * wide, y - 1.4, -v * long);
        (p, rib.max(main))
    };
    sheet(tris, PETAL, 160, 520, |u, v| {
        let n = -bent(
            |u, v| at(u, v).0,
            u.clamp(0.004, 0.996),
            v.clamp(0.004, 0.996),
        );
        let (p, rib) = at(u, v);
        let green = vec3(0.022, 0.066, 0.015).lerp(vec3(0.10, 0.165, 0.050), rib);
        let blot = 0.5 + 0.5 * (p.x * 0.31 + (p.z * 0.23).sin() * 2.0).sin();
        let mut c = corner(
            p,
            if n.y < 0.0 { -n } else { n },
            green * (0.85 + 0.25 * blot),
        );
        c.uv = vec2(u, v);
        c
    });
}
