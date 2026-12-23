// SPDX-License-Identifier: MPL-2.0
//! The pictures of the way itself: from the judgement to the empty grave.

use crate::cast::{Hat, Part, Played, play, stuff};
use crate::cloth::Garment;
use crate::figure::{Foot, Hand, Stance};
use crate::hair::Cut;
use crate::props::{ball, beam, block, column, cross, grass, noise, rope, rough, sheet, town, tube, wall, with};
use crate::stage::{Eye, Light, Thing, look};
use crate::stations::{BROWN, Scene, grief, ground, man, measure, nail, rack::*, sky, soil, woman};
use crate::wardrobe::{knot, loincloth, mantle, plate, tunic, veil};
use bevy_math::{Mat3, Quat, Vec3, vec2, vec3};
use foreplay_people::{FaceMuscles, Person};

const SIDES: [f32; 2] = [1.0, -1.0];

/// Where someone stands, to turn places in the scene into their own.
#[derive(Clone, Copy)]
pub(crate) struct Spot {
    pub at: Vec3,
    pub turn: f32,
    pub k: f32,
}

impl Spot {
    pub(crate) fn new(who: &Person, at: Vec3, turn: f32) -> Self {
        Self { at, turn, k: who.height_m / 1.75 }
    }
    fn q(&self) -> Quat {
        Quat::from_rotation_y(self.turn.to_radians())
    }
    pub(crate) fn to(&self, p: Vec3) -> Vec3 {
        self.q().inverse() * (p - self.at) / self.k
    }
    pub(crate) fn way(&self, d: Vec3) -> Vec3 {
        self.q().inverse() * d
    }
    /// Forwards and to the left of them.
    pub(crate) fn front(&self) -> Vec3 {
        self.q() * Vec3::Z
    }
    pub(crate) fn left(&self) -> Vec3 {
        self.q() * Vec3::X
    }
    /// A hand at a place in the scene.
    pub(crate) fn hand(&self, at: Vec3, elbow: Vec3, fingers: Vec3, palm: Vec3, curl: f32) -> Hand {
        Hand { at: self.to(at), elbow, fingers: self.way(fingers), palm: self.way(palm), curl }
    }
}

fn easy(s: f32) -> Hand {
    Hand { at: vec3(0.27 * s, 0.84, 0.07), elbow: vec3(0.4 * s, 0.0, -1.0), fingers: vec3(0.0, -1.0, 0.2), palm: vec3(-s, 0.0, 0.1), curl: 0.35 }
}

pub(crate) fn standing() -> Stance {
    Stance { hands: SIDES.map(easy), hips: vec3(0.02, 0.925, 0.0), ..Stance::default() }
}

fn walking() -> Stance {
    let mut s = standing();
    s.hips = vec3(0.0, 0.885, 0.0);
    s.feet = [Foot { at: vec3(0.09, 0.075, 0.24), toes: vec3(0.05, 0.0, 1.0), knee: vec3(0.05, 0.0, 1.0), up: Vec3::Y }, Foot { at: vec3(-0.09, 0.12, -0.30), toes: vec3(-0.05, -0.45, 1.0), knee: vec3(-0.05, 0.0, 1.0), up: vec3(0.0, 1.0, 0.45) }];
    s
}

pub(crate) fn kneeling() -> Stance {
    Stance {
        hips: vec3(0.0, 0.50, -0.12),
        tilt: vec3(8.0, 0.0, 0.0),
        bend: vec3(6.0, 0.0, 0.0),
        feet: SIDES.map(|s| Foot { at: vec3(0.12 * s, 0.09, -0.52), toes: vec3(0.1 * s, -0.6, -0.8), knee: vec3(0.12 * s, -0.5, 1.0), up: vec3(0.0, 0.7, -0.8) }),
        ..standing()
    }
}

pub(crate) fn sitting() -> Stance {
    Stance { hips: vec3(0.0, 0.53, 0.0), feet: SIDES.map(|s| Foot { at: vec3(0.15 * s, 0.075, 0.44), toes: vec3(0.2 * s, 0.0, 1.0), knee: vec3(0.2 * s, 0.6, 0.6), up: Vec3::Y }), ..standing() }
}

fn stern() -> FaceMuscles {
    FaceMuscles { corrugator: [0.75; 2], frontalis_outer: [0.2; 2], depressor_anguli_oris: [0.35; 2], blink: [0.30; 2], ..FaceMuscles::default() }
}

fn christ(stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let who = man(7, 1.78, 68.0);
    let m = measure(&who);
    Part {
        stance,
        at,
        turn,
        face: grief(0.3),
        clothes: vec![(tunic(&m, 0.8, 0.04, 0.95, true), RUBY), (mantle(&m, 0.6, 0.30, true, 0.0), WHITE)],
        hair: Cut { beard: 0.05, long: 0.13, colour: BROWN, seed: 3, ..Cut::default() },
        flesh: FLESH,
        halo: Some((HALO, 0.20)),
        thorns: true,
        ..Part::new(who)
    }
}

/// Under the cross he wears the robe alone.
fn laden(stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let mut p = christ(stance, at, turn);
    p.clothes.truncate(1);
    p
}

fn bare(stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let mut p = christ(stance, at, turn);
    let m = measure(&p.who);
    p.clothes = vec![(loincloth(&m), WHITE), (knot(&m, 1.0, 0.34), WHITE)];
    p.fall = 1.5;
    p
}

pub(crate) fn mary(stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let who = woman(5, 1.68, 58.0);
    let m = measure(&who);
    Part {
        stance,
        at,
        turn,
        face: grief(0.2),
        clothes: vec![(tunic(&m, 0.7, 0.03, 0.95, true), ROSE), (mantle(&m, 0.7, 0.07, false, 0.09), BLUE), (veil(&m, 0.22), WHITE)],
        hair: Cut { long: -0.02, full: 0.2, under: true, colour: BROWN, seed: 5, ..Cut::default() },
        flesh: FLESH + 1,
        halo: Some((HALO, 0.18)),
        ..Part::new(who)
    }
}

fn john(stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let who = man(12, 1.76, 68.0);
    let m = measure(&who);
    Part {
        stance,
        at,
        turn,
        face: grief(0.15),
        clothes: vec![(tunic(&m, 0.6, 0.04, 0.95, true), GREEN), (mantle(&m, 0.7, 0.16, true, 0.0), AMBER)],
        hair: Cut { long: 0.04, wave: 0.8, colour: vec3(0.72, 0.45, 0.18), seed: 8, ..Cut::default() },
        flesh: FLESH + 2,
        halo: Some((HALO, 0.18)),
        ..Part::new(who)
    }
}

fn magdalene(stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let who = woman(9, 1.66, 56.0);
    let m = measure(&who);
    Part {
        stance,
        at,
        turn,
        face: grief(0.25),
        clothes: vec![(tunic(&m, 0.7, 0.02, 0.95, true), BROCADE), (mantle(&m, 0.6, 0.14, true, 0.0), VIOLET)],
        hair: Cut { long: 0.24, wave: 0.9, colour: vec3(0.85, 0.50, 0.15), seed: 6, ..Cut::default() },
        flesh: FLESH + 3,
        halo: Some((HALO, 0.17)),
        ..Part::new(who)
    }
}

/// Soldiers: `n` picks the man and his colours.
fn soldier(n: usize, stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let seed = [21, 33, 47][n % 3];
    let who = man(seed, 1.80, 82.0);
    let m = measure(&who);
    let [cloth, metal, cloak, crest] = [[RUBY, AMBER, TEAL, RUBY], [GREEN, STEEL, VIOLET, AMBER], [VIOLET, AMBER, GREEN, WHITE]][n % 3];
    let mut clothes = vec![(Garment { ample: 1.0, ..tunic(&m, 0.05, 0.58, -0.2, false) }, cloth), (plate(&m), metal)];
    if n != 1 {
        clothes.push((mantle(&m, 0.2, 0.35, true, 0.0), cloak));
    }
    Part {
        stance,
        at,
        turn,
        face: stern(),
        clothes,
        hair: Cut { long: -0.11, beard: if n == 1 { 0.022 } else { 0.0 }, wave: 0.4, full: 0.05, under: true, colour: vec3(0.22, 0.13, 0.07), seed: 11 + n as u32 },
        flesh: FLESH + 4 + n as u16,
        hat: Hat::Helmet(metal, crest),
        ..Part::new(who)
    }
}

/// Workmen and bystanders.
fn fellow(n: usize, stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let seed = [52, 61, 66, 41][n % 4];
    let who = man(seed, 1.76, 78.0);
    let m = measure(&who);
    let grey = vec3(0.86, 0.84, 0.78);
    let (clothes, hair, hat) = match n % 4 {
        // Simon of Cyrene
        0 => (vec![(tunic(&m, 0.35, 0.42, 0.1, true), TEAL)], Cut { beard: 0.045, long: -0.6, wave: 0.9, colour: vec3(0.20, 0.12, 0.07), seed: 21, ..Cut::default() }, Hat::Turban(AMBER)),
        // Joseph of Arimathea
        1 => (vec![(tunic(&m, 0.6, 0.04, 0.95, true), VIOLET), (mantle(&m, 0.5, 0.2, false, 0.12), BROCADE)], Cut { beard: 0.13, long: -0.6, wave: 0.8, colour: grey, seed: 22, ..Cut::default() }, Hat::Turban(WHITE)),
        // Nicodemus
        2 => (vec![(tunic(&m, 0.5, 0.04, 0.95, true), RUBY), (mantle(&m, 0.5, 0.2, true, 0.0), TEAL)], Cut { beard: 0.08, long: -0.6, wave: 0.8, colour: vec3(0.45, 0.36, 0.28), seed: 23, ..Cut::default() }, Hat::Turban(ROSE)),
        // Pilate
        _ => (vec![(tunic(&m, 0.6, 0.04, 0.6, true), WHITE), (mantle(&m, 0.6, 0.12, true, 0.0), VIOLET)], Cut { long: -0.17, wave: 0.9, full: 0.6, colour: vec3(0.35, 0.28, 0.22), seed: 24, ..Cut::default() }, Hat::None),
    };
    Part { stance, at, turn, face: if n.is_multiple_of(4) { stern() } else { grief(0.15) }, clothes, hair, hat, flesh: FLESH + 8 + n as u16, ..Part::new(who) }
}

/// Women of Jerusalem; the first is Veronica.
fn lady(n: usize, stance: Stance, at: Vec3, turn: f32) -> Part<'static> {
    let who = woman([14, 23, 31][n % 3], 1.67, 58.0);
    let m = measure(&who);
    let [dress, cloak, scarf] = [[BROCADE, TEAL, WHITE], [VIOLET, AMBER, ROSE], [GREEN, RUBY, WHITE]][n % 3];
    Part {
        stance,
        at,
        turn,
        face: grief(0.2),
        clothes: vec![(tunic(&m, 0.7, 0.03, 0.95, true), dress), (mantle(&m, 0.6, 0.12, n == 0, 0.09), cloak), (veil(&m, 0.12), scarf)],
        hair: Cut { long: -0.02, full: 0.2, under: true, colour: vec3(0.3, 0.17, 0.08), seed: 31 + n as u32, ..Cut::default() },
        flesh: FLESH + 12 + n as u16,
        ..Part::new(who)
    }
}

pub(crate) type Land = fn(f32, f32) -> f32;

pub(crate) fn cast(parts: Vec<Part<'static>>, land: Land) -> Vec<Played> {
    // as many at a time as there are hands
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut out = Vec::new();
    for some in parts.chunks(n) {
        out.extend(std::thread::scope(|s| some.iter().map(|p| s.spawn(move || play(p, &land, Vec3::Z).expect("every bone is there"))).collect::<Vec<_>>().into_iter().map(|h| h.join().expect("the cloth fell")).collect::<Vec<_>>()));
    }
    out
}

pub(crate) fn take(p: &mut [Played]) -> Vec<Thing> {
    p.iter_mut().flat_map(|p| std::mem::take(&mut p.things)).collect()
}

pub(crate) fn path(x: f32, z: f32) -> f32 {
    ground(0.07)(x, z)
}

pub(crate) fn made(piece: u16, stuff: u8, t: Thing) -> Thing {
    Thing { piece, stuff, ..t }
}

pub(crate) fn shaded(t: Thing, by: f32) -> Thing {
    let n = t.at.len();
    Thing { tint: if t.tint.is_empty() { vec![Vec3::splat(by); n] } else { t.tint.iter().map(|c| *c * by).collect() }, ..t }
}

/// Open country before the walls of the city.
fn outdoors(land: Land, seed: i32, storm: f32) -> Vec<Thing> {
    let mut out = vec![soil(land), sky(-7.0, 11.0, -1.0, 7.0, storm)];
    let f = |i: i32, k: f32| noise(vec3((i + seed * 17) as f32 * 7.1, k, 0.0));
    for i in 0..8 {
        let (x, z) = ((f(i, 1.0) - 0.5) * 2.4, 0.55 + 0.45 * f(i, 2.0));
        out.push(made(LEAF, stuff::LEAF, grass(vec3(x, land(x, z) - 0.01, z), 0.11 + 0.09 * f(i, 3.0), i + seed)));
    }
    let shift = (f(3, 9.0) - 0.5) * 1.6;
    out.push(made(TOWN, stuff::STONE, town(vec3(shift, 0.70, -4.6), 5.4, 1.9, 3 + seed)));
    let hill = sheet(
        [140, 40],
        |u, v| {
            let x = (u - 0.5) * 8.0;
            vec3(x, (0.55 + 0.45 * noise(vec3(x * 0.8 + seed as f32 * 3.7, 4.0, 0.0))) * (1.0 - v) - v * 0.5, -3.6 + v * 1.6)
        },
        |p| Vec3::splat(0.55 + 0.7 * rough(p * 5.0, 4)),
    );
    out.push(made(HILL, stuff::LEAF, hill));
    // a tree at the edge of the picture, on one side or the other
    let side = if seed % 2 == 0 { 1.0 } else { -1.0 };
    out.extend(tree(vec3(side * 0.86, 0.0, -1.7), 2.6, seed));
    out
}

/// A gnarled olive tree.
pub(crate) fn tree(at: Vec3, high: f32, seed: i32) -> Vec<Thing> {
    let r = |i: i32, k: f32| noise(vec3(i as f32 * 5.3 + 0.5, k * 3.1, seed as f32 * 2.7)) * 2.0 - 1.0;
    let mut wood = Thing::default();
    let mut tips = Vec::new();
    let trunk: Vec<Vec3> = (0..=10)
        .map(|i| {
            let t = i as f32 / 10.0;
            at + vec3(0.10 * (t * 5.0).sin(), t * high * 0.55, 0.0)
        })
        .collect();
    wood = with(wood, tube(&trunk, |t| 0.10 - 0.04 * t, 14));
    for i in 0..9 {
        let from = trunk[(5 + i as usize * 5 / 9).min(10)];
        let to = vec3(r(i, 1.0) * 0.75, 0.35 + 0.5 * (r(i, 2.0) + 1.0) * 0.5, r(i, 3.0) * 0.4) * high * 0.42;
        let limb: Vec<Vec3> = (0..=6)
            .map(|k| {
                let t = k as f32 / 6.0;
                from + to * t + vec3((t * 6.0 + i as f32).sin(), 0.3, 0.0) * 0.05 * t
            })
            .collect();
        tips.extend([limb[4], limb[6]]);
        wood = with(wood, tube(&limb, |t| 0.045 * (1.0 - 0.75 * t), 8));
    }
    let mut leaves = Thing { both: true, ..Thing::default() };
    for (i, tip) in tips.iter().enumerate() {
        for k in 0..150 {
            let g = |n: f32| noise(vec3(k as f32 * 3.7 + 0.5, n * 5.1, i as f32 * 2.3 + 0.5)) * 2.0 - 1.0;
            let p = *tip + vec3(g(1.0), g(2.0) * 0.7, g(3.0)) * high * 0.105;
            let d = vec3(g(4.0), g(5.0) + 0.2, g(6.0) * 0.4).normalize_or(Vec3::Y);
            leaves = with(leaves, tube(&[p, p + d * 0.030, p + d * 0.062], |t| 0.012 * (1.0 - (2.0 * t - 0.8).abs()).max(0.05), 5));
        }
    }
    vec![made(EARTH, stuff::WOOD, wood), made(LEAF, stuff::LEAF, leaves)]
}

fn grip(p: &Played, n: usize, fingers: Vec3, palm: Vec3) -> Vec3 {
    p.joints.wrist[n] + fingers.normalize() * 0.085 + palm.normalize() * 0.028
}

/// Christ under the cross: the stance, and the cross as it lies on his right shoulder. `low` is
/// the height of the shoulder, `fore` how far it leans forwards, `rise` how steeply the beam goes.
fn under(spot: &Spot, low: f32, fore: f32, rise: f32) -> (Thing, Vec3, Vec3) {
    let (f, l) = (spot.front(), spot.left());
    let rest = spot.at + Vec3::Y * (low + 0.085) + f * fore - l * 0.185;
    let u = (f + Vec3::Y * rise).normalize();
    let down = (f * rise - Vec3::Y).normalize();
    let foot = rest - u * ((rest.y - 0.07) / u.y).min(2.1);
    let top = rest + u * 0.80;
    let at = 1.0 - 0.52 / foot.distance(top);
    let c = cross(foot, top, down, at, 1.25);
    // where the hands go: ahead on the long beam, and on the arm that hangs before him
    (made(WOOD, stuff::WOOD, c), rest + u * 0.40 + Vec3::Y * 0.02, rest + u * 0.28 + down * 0.36)
}

fn carrying(at: Vec3, turn: f32) -> (Part<'static>, Thing) {
    let who = man(7, 1.78, 68.0);
    let spot = Spot::new(&who, at, turn);
    let (wood, ahead, below) = under(&spot, 1.36, 0.16, 0.85);
    let f = spot.front();
    let mut s = walking();
    s.tilt = vec3(9.0, 0.0, 0.0);
    s.bend = vec3(24.0, 6.0, 0.0);
    s.head = vec3(-12.0, 30.0, 10.0);
    s.hands = [
        spot.hand(below + spot.left() * 0.08 - Vec3::Y * 0.21 - f * 0.12, vec3(0.7, -1.0, -0.2), Vec3::Y * 0.5 - spot.left() * 0.5 + f * 0.7, -spot.left() + f * 0.2, 0.55),
        spot.hand(ahead - spot.left() * 0.02 - Vec3::Y * 0.10, vec3(-0.6, -1.0, 0.1), Vec3::Y * 0.8 + f * 0.5 + spot.left() * 0.3, spot.left() * 0.4 + Vec3::Y * 0.6 + f * 0.3, 0.5),
    ];
    let mut p = laden(s, at, turn);
    p.look = vec3(0.8, 1.2, 1.5);
    (p, wood)
}

fn outdoor_scene(mut played: Vec<Played>, extra: Vec<Thing>, seed: i32, high: f32) -> Scene {
    let mut things = take(&mut played);
    things.extend(extra);
    things.extend(outdoors(path, seed, 0.2));
    Scene { things, at: vec3(0.0, high * 0.5 - 0.09, 0.0), high, lamp: vec3(-0.66, 0.66, 0.70), glow: None }
}

/// A soldier who holds a spear upright in his right hand.
fn guard(n: usize, at: Vec3, turn: f32) -> (Part<'static>, Vec3) {
    let who = man([21, 33, 47][n % 3], 1.80, 82.0);
    let spot = Spot::new(&who, at, turn);
    let hold = at + spot.front() * 0.22 - spot.left() * 0.36 + Vec3::Y * 1.18;
    let mut s = standing();
    s.hands[1] = spot.hand(hold, vec3(-0.7, -1.0, -0.2), spot.front() + spot.left() * 0.35 + Vec3::Y * 0.1, spot.left(), 0.85);
    s.head = vec3(6.0, -spot.turn * 0.35, 0.0);
    (soldier(n, s, at, turn), hold + spot.front() * 0.075 + spot.left() * 0.035)
}

fn spear(at: Vec3, high: f32) -> Vec<Thing> {
    let foot = vec3(at.x, 0.02, at.z);
    let top = vec3(at.x, high, at.z);
    let shaft = tube(&[foot, top], |_| 0.013, 9);
    let head = tube(&[top - Vec3::Y * 0.05, top, top + Vec3::Y * 0.07, top + Vec3::Y * 0.24], |t| if t < 0.2 { 0.018 } else { 0.036 * (1.0 - t) / 0.7 + 0.002 }, 4);
    vec![made(WOOD, stuff::WOOD, shaft), made(STEEL, stuff::METAL, head)]
}

/// Someone who lifts an arm to strike, with a knotted rope or a rod in the hand.
fn striking(n: usize, at: Vec3, turn: f32) -> (Part<'static>, Vec3, Vec3) {
    let who = man([21, 33, 47][n % 3], 1.80, 82.0);
    let spot = Spot::new(&who, at, turn);
    let (f, l) = (spot.front(), spot.left());
    let up = at + Vec3::Y * 1.92 - l * 0.36 - f * 0.02;
    let mut s = walking();
    s.tilt = vec3(4.0, -8.0, 0.0);
    s.bend = vec3(8.0, -12.0, -6.0);
    s.head = vec3(20.0, 6.0, 0.0);
    s.hands[1] = spot.hand(up, vec3(-1.0, 0.1, -0.2), Vec3::Y * 0.8 - f * 0.6, f + Vec3::Y * 0.3, 0.9);
    s.hands[0] = spot.hand(at + Vec3::Y * 1.08 + f * 0.42 + l * 0.16, vec3(0.7, -1.0, -0.2), f - Vec3::Y * 0.2, -l, 0.85);
    (soldier(n, s, at, turn), up + Vec3::Y * 0.06 + f * 0.0, at + Vec3::Y * 1.08 + f * 0.50 + l * 0.14)
}

/// Before the first. He prays on the Mount of Olives while his friends sleep.
pub fn garden() -> Scene {
    let who = man(7, 1.78, 68.0);
    let spot = Spot::new(&who, vec3(0.02, 0.0, 0.02), 52.0);
    let stone = vec3(0.52, 0.42, 0.14);
    let mut s = kneeling();
    s.tilt = vec3(4.0, 0.0, 0.0);
    s.head = vec3(-20.0, 8.0, 0.0);
    let hold = vec3(0.34, 1.03, 0.26);
    s.hands = [
        spot.hand(hold + spot.left() * 0.03, vec3(0.8, -1.0, 0.0), Vec3::Y * 0.8 + spot.front() * 0.5 - spot.left() * 0.35, -spot.left() - spot.front() * 0.2, 0.42),
        spot.hand(hold - spot.left() * 0.03, vec3(-0.8, -1.0, 0.0), Vec3::Y * 0.8 + spot.front() * 0.5 + spot.left() * 0.35, spot.left() - spot.front() * 0.2, 0.42),
    ];
    let mut c = christ(s, spot.at, spot.turn);
    c.thorns = false;
    c.look = vec3(0.8, 2.2, 0.6);
    // Peter has nodded off against a rock, John sleeps on his arms
    let asleep = |lean: f32| {
        let mut s = sitting();
        s.hips = vec3(0.0, 0.19, -0.05);
        s.tilt = vec3(-6.0, 0.0, 0.0);
        s.bend = vec3(26.0, 0.0, lean);
        s.head = vec3(26.0, 8.0, 2.0 * lean);
        s.feet = SIDES.map(|e| Foot { at: vec3(0.16 * e, 0.075, 0.52), toes: vec3(0.3 * e, 0.0, 1.0), knee: vec3(0.25 * e, 1.0, 0.3), up: Vec3::Y });
        s.hands = SIDES.map(|e| Hand { at: vec3(0.10 * e, 0.62, 0.44), elbow: vec3(0.9 * e, -0.3, 0.0), fingers: vec3(-0.8 * e, -0.3, 0.4), palm: vec3(0.0, -0.8, -0.2), curl: 0.4 });
        s
    };
    let mut p = fellow(1, asleep(6.0), vec3(-0.56, 0.02, 0.44), 30.0);
    p.hat = Hat::None;
    p.face = grief(1.0);
    p.halo = Some((HALO, 0.17));
    let mut j = john(asleep(-7.0), vec3(-0.60, 0.16, -0.62), 24.0);
    j.face = grief(1.0);
    let cast = cast(vec![c, p, j], path);
    let mut boulder = sheet(
        [240, 160],
        |u, v| {
            let (a, b) = (v * std::f32::consts::PI, -u * std::f32::consts::TAU);
            stone + vec3(a.sin() * b.cos(), -a.cos(), a.sin() * b.sin()) * vec3(0.42, 0.52, 0.36)
        },
        |_| Vec3::ONE,
    );
    for p in &mut boulder.at {
        // split into slabs, weathered at the edges
        let h = rough(vec3(p.x * 2.2 + p.y * 0.7, p.y * 4.2, p.z * 2.2 + 3.0), 4) * 7.0;
        let slab = (h.floor() + ((h - h.floor() - 0.5) * 3.0 + 0.5).clamp(0.0, 1.0)) / 7.0;
        let out = (*p - stone) * vec3(1.0, 0.35, 1.0);
        *p += out * (1.5 * (slab - 0.5) + 0.25 * (rough(*p * 9.0, 3) - 0.5));
    }
    boulder.smooth();
    boulder.tint = boulder.at.iter().map(|p| Vec3::splat(0.60 + 0.5 * rough(*p * vec3(3.0, 9.0, 3.0), 4))).collect();
    let mut extra = vec![made(STONE, stuff::STONE, boulder)];
    // the cup, in light
    let cup = vec3(0.46, 1.98, -0.30);
    let bowl = |r: f32, y: f32| cup + vec3(0.0, y, 0.0) + vec3(r, 0.0, 0.0) * 0.0;
    let gold = with(
        with(tube(&[bowl(0.0, -0.13), bowl(0.0, -0.115), bowl(0.0, -0.02)], |t| if t < 0.3 { 0.062 } else { 0.014 }, 20), ball(bowl(0.0, -0.065), Vec3::splat(0.024))),
        tube(&[bowl(0.0, -0.025), bowl(0.0, 0.02), bowl(0.0, 0.09)], |t| 0.030 + 0.034 * t.sqrt(), 24),
    );
    extra.push(made(BROCADE, stuff::METAL, gold));
    extra.push(Thing { piece: HALO, stuff: stuff::HALO, ..crate::props::disc(cup - Vec3::Z * 0.12, Vec3::Z, 0.21) });
    let mut s = outdoor_scene(cast, extra, 2, 2.74);
    s.things.extend(tree(vec3(-0.70, 0.0, -1.5), 2.7, 9));
    s
}

/// I. Pilate washes his hands.
pub fn condemned() -> Scene {
    let bound = Stance {
        hips: vec3(0.02, 0.925, 0.0),
        bend: vec3(5.0, 0.0, 0.0),
        head: vec3(14.0, 12.0, 8.0),
        hands: SIDES.map(|s| Hand { at: vec3(0.055 * s, 0.99, 0.27), elbow: vec3(0.9 * s, -0.8, -0.3), fingers: vec3(-0.55 * s, -0.55, 0.6), palm: vec3(-0.5 * s, 0.1, -0.8), curl: 0.3 }),
        ..standing()
    };
    let c = christ(bound, vec3(-0.22, 0.0, 0.30), 12.0);
    let judge = man(41, 1.76, 78.0);
    let spot = Spot::new(&judge, vec3(0.50, 0.20, -0.12), -38.0);
    let bowl = vec3(0.24, 0.98, 0.42);
    let mut s = sitting();
    s.bend = vec3(8.0, 0.0, 0.0);
    s.head = vec3(4.0, 24.0, 0.0);
    s.hands =
        [spot.hand(bowl + vec3(0.09, 0.15, 0.02), vec3(0.9, -0.7, 0.0), vec3(-0.75, -0.55, 0.3), vec3(-0.3, -0.4, -0.8), 0.25), spot.hand(bowl + vec3(0.03, 0.14, -0.14), vec3(-0.9, -0.7, 0.0), vec3(-0.35, -0.6, 0.7), vec3(0.5, -0.4, 0.5), 0.25)];
    let pilate = fellow(3, s, spot.at, spot.turn);
    let (g, hold) = guard(0, vec3(-0.62, 0.0, -0.28), 22.0);
    let mut cast = cast(vec![c, pilate, g], |_, _| 0.0);
    let wrists = cast[0].joints.wrist;
    let mut things = take(&mut cast);
    things.extend(spear(hold, 2.35));
    let mid = (wrists[0] + wrists[1]) * 0.5;
    things.push(made(
        EARTH,
        stuff::WOOD,
        rope(
            &(0..=26)
                .map(|i| {
                    let a = i as f32 * 0.9;
                    mid + vec3(a.cos() * 0.062, (i as f32 / 26.0 - 0.5) * 0.05, a.sin() * 0.042)
                })
                .collect::<Vec<_>>(),
            0.0,
            0.008,
        ),
    ));
    things.push(made(EARTH, stuff::WOOD, rope(&[mid + vec3(0.03, -0.03, 0.03), mid + vec3(0.05, -0.38, 0.05)], 0.0, 0.008)));
    // the bowl on its stand
    let shape = |p: &[(f32, f32)], at: Vec3| {
        let path: Vec<Vec3> = p.iter().map(|q| at + Vec3::Y * q.0).collect();
        let r: Vec<f32> = p.iter().map(|q| q.1).collect();
        let n = r.len() as f32 - 1.0;
        tube(&path, move |t| r[(t * n).round() as usize], 40)
    };
    things.push(made(BROCADE, stuff::METAL, shape(&[(-0.08, 0.02), (-0.07, 0.10), (-0.03, 0.17), (0.02, 0.20), (0.03, 0.205), (0.031, 0.18), (0.0, 0.15), (-0.03, 0.02)], bowl)));
    things.push(made(STONE, stuff::STONE, column(vec3(bowl.x, 0.0, bowl.z), bowl.y - 0.08, 0.055)));
    // throne, step, hall
    things.push(made(STONE, stuff::STONE, block(vec3(0.55, 0.10, -0.15), vec3(1.3, 0.20, 1.15), 3)));
    let q = Quat::from_rotation_y(-38f32.to_radians());
    let seat = spot.at;
    let chair = |at: Vec3, size: Vec3, n| {
        let mut b = beam(seat + q * at, size, q, n);
        b.tint = b.at.iter().map(|p| Vec3::splat(0.7 + 0.4 * rough(*p * 7.0, 3))).collect();
        b
    };
    things.push(made(
        AMBER,
        stuff::WOOD,
        [(vec3(0.0, 0.21, -0.02), vec3(0.62, 0.42, 0.5)), (vec3(0.0, 0.85, -0.30), vec3(0.66, 1.7, 0.08)), (vec3(0.33, 0.55, -0.05), vec3(0.07, 0.30, 0.5)), (vec3(-0.33, 0.55, -0.05), vec3(0.07, 0.30, 0.5))]
            .into_iter()
            .enumerate()
            .map(|(i, (a, s))| chair(a, s, i as i32))
            .reduce(with)
            .unwrap_or_default(),
    ));
    things.push(made(TOWN, stuff::STONE, wall(vec3(0.0, 0.0, -1.6), 3.4, 3.2, [-0.28, 0.42, 1.75], 4)));
    for x in [-0.90, 0.34] {
        things.push(made(STONE, stuff::STONE, column(vec3(x, 0.0, -1.15), 2.05, 0.10)));
    }
    let floor = sheet(
        [260, 220],
        |u, v| vec3((u - 0.5) * 3.6, 0.0, 1.0 - v * 3.0),
        |p| {
            let (a, b) = ((p.x + p.z) / 0.34, (p.x - p.z) / 0.34);
            let edge = (a - a.round()).abs().min((b - b.round()).abs());
            Vec3::splat(if edge < 0.04 {
                0.2
            } else if (a.floor() + b.floor()) as i32 % 2 == 0 {
                1.1
            } else {
                0.55
            })
        },
    );
    things.push(made(ROSE, stuff::STONE, floor));
    things.push(sky(-6.0, 9.0, -1.0, 7.0, 0.0));
    Scene { things, at: vec3(0.0, 1.27, 0.0), high: 2.74, lamp: vec3(-0.66, 0.66, 0.70), glow: None }
}

/// II. He takes the cross.
pub fn takes_the_cross() -> Scene {
    let who = man(7, 1.78, 68.0);
    let spot = Spot::new(&who, vec3(-0.16, 0.0, 0.20), 38.0);
    let (foot, top) = (vec3(0.42, 0.05, 0.52), vec3(-0.02, 2.55, -0.12));
    let on = |y: f32| foot.lerp(top, (y - foot.y) / (top.y - foot.y));
    let mut s = standing();
    s.head = vec3(-16.0, 4.0, 6.0);
    s.bend = vec3(4.0, 0.0, 0.0);
    s.hands =
        [spot.hand(on(1.52) + vec3(0.02, 0.0, -0.10), vec3(0.9, -0.8, 0.0), vec3(0.55, 0.75, 0.3), vec3(0.3, 0.0, 0.9), 0.35), spot.hand(on(1.20) + vec3(-0.11, 0.0, 0.05), vec3(-0.9, -0.8, 0.0), vec3(0.6, 0.6, 0.5), vec3(0.9, -0.1, -0.2), 0.35)];
    let c = christ(s, spot.at, spot.turn);
    let helper = man(52, 1.76, 78.0);
    let sp = Spot::new(&helper, vec3(0.62, 0.0, -0.20), -42.0);
    let mut s = walking();
    s.head = vec3(-6.0, 10.0, 0.0);
    s.hands = [sp.hand(vec3(0.44, 1.76, 0.02), vec3(0.9, -0.6, 0.0), vec3(-0.4, 0.9, 0.0), vec3(-0.4, 0.2, 0.8), 0.6), sp.hand(on(1.36) + vec3(0.10, 0.0, -0.08), vec3(-0.6, -1.0, 0.0), vec3(-0.6, 0.6, 0.4), vec3(-0.7, 0.0, 0.7), 0.6)];
    let h = fellow(0, s, sp.at, sp.turn);
    let (g, hold) = guard(1, vec3(-0.66, 0.0, -0.34), 24.0);
    let cast = cast(vec![c, h, g], path);
    let mut extra = spear(hold, 2.42);
    extra.push(made(WOOD, stuff::WOOD, cross(foot, top, vec3(1.0, 0.12, -0.25), 0.74, 1.30)));
    outdoor_scene(cast, extra, 2, 2.80)
}

/// III. He falls the first time.
pub fn first_fall() -> Scene {
    let who = man(7, 1.78, 68.0);
    let spot = Spot::new(&who, vec3(0.16, 0.0, 0.34), -58.0);
    let (wood, ahead, _) = under(&spot, 0.93, 0.36, 0.50);
    let mut s = kneeling();
    s.hips = vec3(0.0, 0.50, -0.10);
    s.tilt = vec3(24.0, 0.0, 0.0);
    s.bend = vec3(26.0, 8.0, 0.0);
    s.head = vec3(-22.0, 30.0, 6.0);
    s.hands = [
        Hand { at: vec3(0.24, 0.10, 0.60), elbow: vec3(0.9, 0.3, -0.6), fingers: vec3(0.1, -0.15, 1.0), palm: vec3(0.0, -1.0, -0.1), curl: 0.1 },
        spot.hand(ahead - Vec3::Y * 0.10, vec3(-0.8, -0.8, 0.0), Vec3::Y * 0.8 + spot.front() * 0.4 + spot.left() * 0.3, spot.left() * 0.4 + Vec3::Y * 0.6, 0.5),
    ];
    let mut c = laden(s, spot.at, spot.turn);
    c.look = vec3(1.2, 0.6, 1.4);
    let (a, whip, _) = striking(0, vec3(0.46, 0.0, -0.52), -34.0);
    let puller = man(33, 1.80, 82.0);
    let sp = Spot::new(&puller, vec3(-0.58, 0.0, -0.22), 48.0);
    let mut s = walking();
    s.tilt = vec3(-12.0, 0.0, 0.0);
    s.head = vec3(16.0, 0.0, 0.0);
    let (h0, h1) = (vec3(-0.30, 1.08, 0.14), vec3(-0.44, 1.18, 0.12));
    s.hands = [sp.hand(h0, vec3(0.8, -0.8, 0.0), vec3(0.3, -0.2, 0.9), vec3(-0.6, 0.6, 0.0), 0.9), sp.hand(h1, vec3(-0.9, -0.6, 0.0), vec3(0.6, -0.2, 0.6), vec3(0.2, -0.9, 0.0), 0.9)];
    let b = soldier(1, s, sp.at, sp.turn);
    let cast = cast(vec![c, a, b], path);
    let waist = cast[0].joints.waist + vec3(-0.12, 0.02, 0.16);
    let mut extra = vec![wood];
    extra.push(made(EARTH, stuff::WOOD, rope(&[h1 + vec3(0.02, 0.0, 0.07), h0 + vec3(0.02, 0.0, 0.08), waist], 0.05, 0.010)));
    extra.push(made(EARTH, stuff::WOOD, rope(&[whip, whip + vec3(0.10, 0.28, -0.05), whip + vec3(0.30, 0.34, 0.0), whip + vec3(0.42, 0.12, 0.05)], -0.03, 0.009)));
    outdoor_scene(cast, extra, 3, 2.74)
}

/// IV. He meets his mother.
pub fn mother() -> Scene {
    let (c, wood) = carrying(vec3(0.26, 0.0, 0.10), -56.0);
    let who = woman(5, 1.68, 58.0);
    let sp = Spot::new(&who, vec3(-0.48, 0.0, 0.34), 62.0);
    let mut s = walking();
    s.head = vec3(-10.0, 0.0, 0.0);
    s.bend = vec3(6.0, 0.0, 0.0);
    s.hands = [sp.hand(vec3(-0.12, 1.22, 0.24), vec3(0.8, -1.0, 0.0), vec3(0.8, 0.4, 0.1), vec3(0.2, 0.6, 0.6), 0.15), sp.hand(vec3(-0.14, 1.10, 0.52), vec3(-0.8, -1.0, 0.0), vec3(0.8, 0.35, -0.1), vec3(0.0, 0.8, -0.4), 0.15)];
    let m = mary(s, sp.at, sp.turn);
    let mut s = standing();
    s.head = vec3(4.0, -8.0, 6.0);
    s.hands[0] = Hand { at: vec3(0.02, 1.26, 0.23), elbow: vec3(0.8, -0.9, 0.1), fingers: vec3(-0.75, 0.6, 0.1), palm: vec3(0.0, 0.0, -1.0), curl: 0.15 };
    let j = john(s, vec3(-0.66, 0.0, -0.38), 40.0);
    let (g, hold) = guard(0, vec3(0.70, 0.0, -0.75), -20.0);
    let cast = cast(vec![c, m, j, g], path);
    let mut extra = spear(hold, 2.4);
    extra.push(wood);
    outdoor_scene(cast, extra, 4, 2.78)
}

/// V. Simon helps him.
pub fn simon() -> Scene {
    let (c, wood) = carrying(vec3(-0.16, 0.0, 0.22), -56.0);
    let who = man(52, 1.76, 78.0);
    let sp = Spot::new(&who, vec3(0.62, 0.0, -0.62), -30.0);
    let mut s = walking();
    s.tilt = vec3(8.0, 0.0, 0.0);
    s.bend = vec3(14.0, 0.0, 0.0);
    s.head = vec3(-10.0, 24.0, 0.0);
    // under the long beam
    let on = |x: f32| {
        let q = Spot::new(&who, vec3(-0.16, 0.0, 0.22), -56.0);
        let (f, l) = (q.front(), q.left());
        let rest = q.at + Vec3::Y * 1.445 + f * 0.16 - l * 0.185;
        let u = (f + Vec3::Y * 0.85).normalize();
        rest - u * x
    };
    s.hands = [sp.hand(on(1.12) + vec3(0.0, -0.05, -0.12), vec3(0.8, -0.8, 0.0), vec3(-0.1, -0.2, 0.9), vec3(0.0, 0.9, 0.2), 0.6), sp.hand(on(0.78) + vec3(0.0, -0.05, -0.12), vec3(-0.8, -0.8, 0.0), vec3(0.1, -0.2, 0.9), vec3(0.0, 0.9, 0.2), 0.6)];
    let h = fellow(0, s, sp.at, sp.turn);
    let g1 = man(33, 1.80, 82.0);
    let sg = Spot::new(&g1, vec3(-0.64, 0.0, -0.42), 30.0);
    let mut s = standing();
    s.head = vec3(8.0, 20.0, 0.0);
    s.hands[1] = sg.hand(vec3(-0.92, 1.40, -0.10), vec3(-0.6, -0.8, -0.2), vec3(-0.9, 0.1, 0.3), vec3(0.2, -0.4, -0.8), 0.25);
    let g = soldier(1, s, sg.at, sg.turn);
    let (g2, hold) = guard(0, vec3(0.28, 0.0, -0.80), -8.0);
    let cast = cast(vec![c, h, g, g2], path);
    let mut extra = spear(hold, 2.42);
    extra.push(wood);
    outdoor_scene(cast, extra, 5, 2.78)
}

/// Cloth held by its two upper corners, or by one edge: `n` folds, `drop` long.
pub(crate) fn held(a: Vec3, b: Vec3, drop: f32, n: f32, out: Vec3, tint: impl Fn(f32, f32) -> Vec3) -> Thing {
    let cloth = |u: f32, v: f32| {
        let sag = 4.0 * u * (1.0 - u);
        // folds wander, split and die out on the way down
        let w = u + 0.10 * (rough(vec3(u * 2.0, v * 1.6, a.x * 7.0), 2) - 0.5) + 0.05 * v * (u - 0.5);
        let fold = rough(vec3(w * n * 3.2, v * 0.8, 3.0 + a.y), 2).mul_add(1.6, -0.3).clamp(0.0, 1.0) * 0.6 + 0.4 * ((w - 0.5) * n * std::f32::consts::TAU).cos().mul_add(0.5, 0.5);
        let deep = 0.012 + 0.075 * v.sqrt() * (0.4 + 0.6 * rough(vec3(u * 3.0, v * 2.0, 9.0), 2));
        // the threads run together towards the hands
        let narrow = 0.5 + (u - 0.5) * (1.0 - 0.10 * v) + 0.05 * v * (rough(vec3(u * 4.0, v * 2.5, 1.0), 2) - 0.5);
        a.lerp(b, narrow) - Vec3::Y * (drop * v + 0.10 * drop * sag * (1.0 - 0.5 * v)) + out * (deep * fold + 0.03 * sag * v + 0.012 * (v * 9.0 + u * 14.0).sin() * sag)
    };
    let size = [200u32, 220u32];
    let t = sheet(size, cloth, |_| Vec3::ONE);
    let w = size[0] as usize + 1;
    let tint = (0..t.at.len()).map(|i| tint((i % w) as f32 / size[0] as f32, (i / w) as f32 / size[1] as f32)).collect();
    Thing { tint, stuff: stuff::CLOTH, ..t }
}

/// The face on the cloth, taken from the man himself.
fn likeness() -> impl Fn(f32, f32) -> Vec3 {
    let mut p = christ(Stance::default(), Vec3::ZERO, 0.0);
    p.fall = 0.3;
    p.face = grief(0.05);
    p.halo = None;
    p.look = vec3(0.0, 1.65, 3.0);
    p.clothes.truncate(1);
    let played = play(&p, &|_, _| 0.0, Vec3::Z).expect("every bone is there");
    let at = played.joints.crown - vec3(0.0, 0.16, 0.0);
    let things: Vec<Thing> = played.things.into_iter().filter(|t| t.stuff != stuff::CLOTH).collect();
    const N: usize = 420;
    let v = look(&things, &Eye { at, from: Vec3::Z, far: 6.0, high: 0.40, size: [N, N] }, &Light { lamp: vec3(-0.5, 0.6, 0.8), key: 0.8, sky: 0.45, glow: None });
    let neck = 0.80;
    move |u, w| {
        let (x, y) = (((u * N as f32) as usize).min(N - 1), ((w * N as f32) as usize).min(N - 1));
        let d = &v.dots[y * N + x];
        if d.piece == 0 || w > neck + 0.06 * (u * 21.0).sin() {
            return Vec3::ONE;
        }
        let l = (d.light * d.tint.element_sum() / 3.0 * 1.25).clamp(0.06, 1.0);
        vec3(1.0, 0.90, 0.74) * l.powf(1.25)
    }
}

/// VI. Veronica and the cloth.
pub fn veronica() -> Scene {
    let (c, wood) = carrying(vec3(0.34, 0.0, 0.02), -52.0);
    let who = woman(14, 1.67, 58.0);
    let sp = Spot::new(&who, vec3(-0.46, 0.0, 0.30), 48.0);
    let (a, b) = (vec3(-0.42, 1.00, 0.70), vec3(0.10, 1.04, 0.62));
    let mut s = kneeling();
    s.head = vec3(-20.0, 6.0, 0.0);
    s.hands = [sp.hand(b + vec3(0.03, -0.04, -0.09), vec3(0.8, -0.6, 0.0), vec3(-0.1, 0.5, 0.85), vec3(-0.9, 0.0, 0.0), 0.7), sp.hand(a + vec3(-0.03, -0.04, -0.09), vec3(-0.8, -0.6, 0.0), vec3(0.1, 0.5, 0.85), vec3(0.9, 0.0, 0.0), 0.7)];
    let v = lady(0, s, sp.at, sp.turn);
    let mut s = standing();
    s.head = vec3(4.0, 0.0, 6.0);
    s.hands = [
        Hand { at: vec3(0.05, 1.20, 0.25), elbow: vec3(0.8, -1.0, 0.0), fingers: vec3(-0.6, 0.8, 0.1), palm: vec3(-0.5, -0.2, -0.8), curl: 0.3 },
        Hand { at: vec3(-0.05, 1.18, 0.26), elbow: vec3(-0.8, -1.0, 0.0), fingers: vec3(0.6, 0.8, 0.1), palm: vec3(0.5, -0.2, -0.8), curl: 0.3 },
    ];
    let w = lady(1, s, vec3(-0.66, 0.0, -0.42), 34.0);
    let (g, hold) = guard(0, vec3(0.02, 0.0, -0.85), 6.0);
    let cast = cast(vec![c, v, w, g], path);
    let face = likeness();
    let mut extra = spear(hold, 2.45);
    extra.push(wood);
    extra.push(made(
        VEIL,
        stuff::CLOTH,
        held(a, b, 0.60, 1.5, vec3(0.15, 0.05, 1.0), |u, v| {
            let (x, y) = ((u - 0.5) * 1.35 + 0.5, (v - 0.10) * 1.35);
            if (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y) { face(x, y) } else { Vec3::ONE }
        }),
    ));
    outdoor_scene(cast, extra, 6, 2.78)
}

/// VII. He falls the second time.
pub fn second_fall() -> Scene {
    let who = man(7, 1.78, 68.0);
    let spot = Spot::new(&who, vec3(0.10, 0.0, 0.38), -66.0);
    let (wood, _, _) = under(&spot, 0.80, 0.42, 0.42);
    let mut s = kneeling();
    s.hips = vec3(0.0, 0.47, -0.14);
    s.tilt = vec3(44.0, 0.0, 0.0);
    s.bend = vec3(24.0, 6.0, 0.0);
    s.head = vec3(-44.0, 44.0, 0.0);
    s.hands = SIDES.map(|e| Hand { at: vec3(0.22 * e, 0.10, 0.52 + 0.08 * e), elbow: vec3(0.9 * e, 0.4, -0.5), fingers: vec3(0.1 * e, -0.15, 1.0), palm: vec3(0.0, -1.0, -0.1), curl: 0.12 });
    let mut c = laden(s, spot.at, spot.turn);
    c.look = vec3(1.4, 0.5, 1.3);
    let helper = man(52, 1.76, 78.0);
    let sp = Spot::new(&helper, vec3(0.60, 0.0, -0.36), -30.0);
    let mut s = walking();
    s.tilt = vec3(22.0, 0.0, 0.0);
    s.bend = vec3(20.0, 0.0, 0.0);
    s.head = vec3(-6.0, 6.0, 0.0);
    s.hands = [sp.hand(vec3(0.62, 0.72, 0.14), vec3(0.8, -0.4, -0.4), vec3(-0.2, -0.3, 0.9), vec3(-0.5, 0.8, 0.0), 0.6), sp.hand(vec3(0.34, 0.82, 0.16), vec3(-0.8, -0.4, -0.4), vec3(0.1, -0.3, 0.9), vec3(0.5, 0.8, 0.0), 0.6)];
    let h = fellow(0, s, sp.at, sp.turn);
    let (a, rod, _) = striking(1, vec3(-0.30, 0.0, -0.62), 20.0);
    let cast = cast(vec![c, h, a], path);
    let mut extra = vec![wood];
    extra.push(made(EARTH, stuff::WOOD, tube(&[rod + vec3(-0.06, -0.10, 0.06), rod + vec3(0.30, 0.42, -0.20)], |_| 0.011, 8)));
    outdoor_scene(cast, extra, 7, 2.74)
}

/// VIII. The women of Jerusalem.
pub fn women() -> Scene {
    let (mut c, wood) = carrying(vec3(0.34, 0.0, 0.06), -48.0);
    let spot = Spot { at: c.at, turn: c.turn, k: 1.78 / 1.75 };
    // his free hand is lifted over them
    c.stance.hands[0] = spot.hand(vec3(0.0, 1.42, 0.55), vec3(0.8, -0.9, 0.0), vec3(-0.35, 0.9, 0.1), vec3(-0.8, -0.2, 0.5), 0.2);
    c.stance.bend = vec3(14.0, 6.0, 0.0);
    c.stance.head = vec3(6.0, 6.0, 4.0);
    c.look = vec3(0.0, 0.8, 1.5);
    let mut s = kneeling();
    s.head = vec3(-26.0, 0.0, 0.0);
    s.hands = [
        Hand { at: vec3(0.05, 1.02, 0.40), elbow: vec3(0.8, -0.9, 0.0), fingers: vec3(-0.15, 0.95, 0.25), palm: vec3(-1.0, 0.0, 0.0), curl: 0.05 },
        Hand { at: vec3(-0.05, 1.02, 0.40), elbow: vec3(-0.8, -0.9, 0.0), fingers: vec3(0.15, 0.95, 0.25), palm: vec3(1.0, 0.0, 0.0), curl: 0.05 },
    ];
    let a = lady(0, s, vec3(-0.36, 0.0, 0.40), 62.0);
    let mut s = standing();
    s.head = vec3(14.0, 0.0, 8.0);
    // weeping into her hand
    s.hands[0] = Hand { at: vec3(0.06, 1.42, 0.24), elbow: vec3(0.8, -0.9, 0.2), fingers: vec3(-0.4, 0.9, -0.2), palm: vec3(-0.2, 0.0, -1.0), curl: 0.2 };
    let b = lady(1, s, vec3(-0.68, 0.0, -0.05), 46.0);
    let mut s = standing();
    s.head = vec3(-6.0, 0.0, -4.0);
    s.hands[1] = Hand { at: vec3(-0.02, 1.24, 0.24), elbow: vec3(-0.8, -0.9, 0.1), fingers: vec3(0.75, 0.6, 0.1), palm: vec3(0.0, 0.0, -1.0), curl: 0.15 };
    let d = lady(2, s, vec3(-0.30, 0.0, -0.45), 30.0);
    let (g, hold) = guard(0, vec3(0.66, 0.0, -0.85), -16.0);
    let cast = cast(vec![c, a, b, d, g], path);
    let mut extra = spear(hold, 2.42);
    extra.push(wood);
    outdoor_scene(cast, extra, 8, 2.78)
}

/// IX. He falls the third time.
pub fn third_fall() -> Scene {
    let who = man(7, 1.78, 68.0);
    let spot = Spot::new(&who, vec3(0.20, 0.0, 0.40), -76.0);
    let (wood, _, _) = under(&spot, 0.50, 0.48, 0.26);
    let mut s = kneeling();
    s.hips = vec3(0.0, 0.30, -0.10);
    s.tilt = vec3(66.0, 0.0, 0.0);
    s.bend = vec3(8.0, 8.0, 0.0);
    s.head = vec3(-40.0, 56.0, 0.0);
    s.feet = SIDES.map(|e| Foot { at: vec3(0.13 * e, 0.09, -0.86 - 0.05 * e), toes: vec3(0.1 * e, -0.5, -0.9), knee: vec3(0.2 * e, -1.0, 0.2), up: vec3(0.0, 0.8, -0.6) });
    s.hands = [
        Hand { at: vec3(0.30, 0.09, 0.62), elbow: vec3(0.9, 0.2, -0.5), fingers: vec3(-0.3, -0.1, 1.0), palm: vec3(0.0, -1.0, 0.0), curl: 0.2 },
        Hand { at: vec3(-0.20, 0.09, 0.80), elbow: vec3(-0.9, 0.2, -0.4), fingers: vec3(0.1, -0.1, 1.0), palm: vec3(0.0, -1.0, 0.0), curl: 0.2 },
    ];
    let mut c = laden(s, spot.at, spot.turn);
    c.look = vec3(1.6, 0.3, 1.0);
    c.face = grief(0.45);
    let (a, whip, _) = striking(2, vec3(-0.34, 0.0, -0.55), 24.0);
    let who = man(21, 1.80, 82.0);
    let sp = Spot::new(&who, vec3(0.50, 0.0, -0.42), -28.0);
    let mut s = walking();
    s.tilt = vec3(26.0, 0.0, 0.0);
    s.bend = vec3(22.0, 0.0, 0.0);
    s.head = vec3(-4.0, 0.0, 0.0);
    s.hands = [sp.hand(vec3(0.58, 0.60, 0.10), vec3(0.8, -0.4, -0.4), vec3(-0.2, -0.3, 0.9), vec3(-0.5, 0.8, 0.0), 0.6), sp.hand(vec3(0.24, 0.68, 0.14), vec3(-0.8, -0.4, -0.4), vec3(0.1, -0.3, 0.9), vec3(0.5, 0.8, 0.0), 0.6)];
    let b = soldier(0, s, sp.at, sp.turn);
    let h = fellow(2, Stance { head: vec3(10.0, -6.0, 0.0), ..standing() }, vec3(0.14, 0.0, -1.05), 4.0);
    let cast = cast(vec![c, a, b, h], path);
    let mut extra = vec![wood];
    extra.push(made(EARTH, stuff::WOOD, rope(&[whip, whip + vec3(-0.10, 0.28, -0.05), whip + vec3(0.14, 0.40, 0.0), whip + vec3(0.36, 0.22, 0.05)], -0.03, 0.009)));
    outdoor_scene(cast, extra, 9, 2.74)
}

/// X. They take his clothes.
pub fn stripped() -> Scene {
    let mut s = standing();
    s.tilt = vec3(0.0, 0.0, 2.0);
    s.bend = vec3(5.0, 0.0, -3.0);
    s.head = vec3(-14.0, 6.0, -8.0);
    s.hands = [
        Hand { at: vec3(0.36, 1.00, 0.18), elbow: vec3(0.8, -0.2, -0.8), fingers: vec3(0.4, -0.5, 0.7), palm: vec3(-0.3, 0.5, 0.8), curl: 0.25 },
        Hand { at: vec3(-0.34, 0.96, 0.16), elbow: vec3(-0.8, -0.2, -0.8), fingers: vec3(-0.35, -0.6, 0.7), palm: vec3(0.3, 0.5, 0.8), curl: 0.25 },
    ];
    let mut c = bare(s, vec3(-0.04, 0.0, 0.18), 4.0);
    c.look = vec3(-0.2, 3.0, 2.0);
    let who = man(33, 1.80, 82.0);
    let sp = Spot::new(&who, vec3(0.62, 0.0, -0.10), -40.0);
    let (a, b) = (vec3(0.14, 1.34, 0.32), vec3(0.50, 1.18, 0.36));
    let mut s = walking();
    s.tilt = vec3(-6.0, 0.0, 0.0);
    s.head = vec3(8.0, 14.0, 0.0);
    s.hands = [sp.hand(b + vec3(0.03, 0.0, -0.08), vec3(0.8, -0.8, 0.0), vec3(-0.3, 0.1, 0.9), vec3(-0.7, -0.4, 0.0), 0.9), sp.hand(a + vec3(0.09, 0.02, -0.05), vec3(-0.8, -0.3, 0.0), vec3(-0.8, 0.0, 0.5), vec3(0.0, -0.9, 0.2), 0.9)];
    let g = soldier(1, s, sp.at, sp.turn);
    // one kneels and throws the dice
    let mut s = kneeling();
    s.tilt = vec3(20.0, 0.0, 0.0);
    s.bend = vec3(16.0, 0.0, 0.0);
    s.head = vec3(8.0, 0.0, 0.0);
    s.hands[1] = Hand { at: vec3(-0.12, 0.42, 0.62), elbow: vec3(-0.8, -0.2, -0.5), fingers: vec3(0.1, -0.5, 0.9), palm: vec3(0.6, 0.8, 0.0), curl: 0.3 };
    s.hands[0] = Hand { at: vec3(0.22, 0.52, 0.30), elbow: vec3(0.9, 0.0, -0.5), fingers: vec3(-0.2, -0.6, 0.7), palm: vec3(0.0, -1.0, 0.0), curl: 0.3 };
    let d = soldier(0, s, vec3(-0.72, 0.0, 0.16), 58.0);
    let (g2, hold) = guard(2, vec3(-0.52, 0.0, -0.70), 16.0);
    let cast = cast(vec![c, g, d, g2], path);
    let mut extra = spear(hold, 2.42);
    extra.push(made(RUBY, stuff::CLOTH, held(a, b, 0.92, 2.5, vec3(-0.1, 0.0, 1.0), |_, _| Vec3::ONE)));
    for (i, p) in [vec3(-0.20, 0.05, 0.58), vec3(-0.10, 0.05, 0.64), vec3(-0.15, 0.05, 0.52)].into_iter().enumerate() {
        let mut die = beam(p + Vec3::Y * path(p.x, p.z), Vec3::splat(0.045), Quat::from_rotation_y(i as f32), 1);
        die.tint = vec![Vec3::ONE; die.at.len()];
        extra.push(made(WHITE, stuff::STONE, die));
    }
    // the cross waits behind
    extra.push(made(WOOD, stuff::WOOD, cross(vec3(0.02, 0.0, -1.3), vec3(0.02, 2.62, -1.5), Vec3::X, 0.77, 1.50)));
    outdoor_scene(cast, extra, 10, 2.80)
}

/// Turns something built upright so that its own up is `up` and its front `front`.
fn laid(t: Thing, foot: Vec3, up: Vec3, front: Vec3) -> Thing {
    let y = up.normalize();
    let z = (front - y * y.dot(front)).normalize();
    let m = Mat3::from_cols(y.cross(z), y, z);
    t.moved(|p| foot + m * p, |n| m * n)
}

/// XI. He is nailed to the cross.
pub fn nailed() -> Scene {
    let hang = Stance {
        hips: vec3(0.03, 0.96, 0.02),
        tilt: vec3(0.0, 6.0, 0.0),
        bend: vec3(-3.0, -6.0, 0.0),
        head: vec3(6.0, 34.0, 8.0),
        hands: SIDES.map(|s| Hand { at: vec3(0.70 * s, 1.50, -0.10), elbow: vec3(0.0, -1.0, 0.0), fingers: vec3(s, 0.05, 0.10), palm: vec3(0.0, 0.0, 1.0), curl: 0.40 }),
        feet: [(0.05, 0.05), (-0.05, 0.0)].map(|(x, z)| Foot { at: vec3(x, 0.14, z), toes: vec3(0.0, -0.8, 0.6), knee: vec3(0.35, 0.0, 1.0), up: vec3(0.0, 0.6, 0.8) }),
    };
    let mut c = bare(hang, Vec3::ZERO, 0.0);
    c.look = vec3(1.0, 1.7, 1.5);
    c.halo = None;
    c.hair = Cut { long: 0.0, beard: 0.035, ..c.hair };
    let mut played = cast(vec![c], |_, _| -9.0);
    let hands = played[0].joints.wrist;
    let crown = played[0].joints.crown;
    let mut lying = take(&mut played);
    lying.push(made(WOOD, stuff::WOOD, cross(vec3(0.0, -0.30, -0.20), vec3(0.0, 2.35, -0.20), Vec3::X, 0.695, 1.86)));
    lying.push(made(FLESH, stuff::METAL, nail(hands[1] + vec3(-0.045, 0.0, 0.03), vec3(0.0, 0.1, 1.0))));
    let (foot, up, front) = (vec3(0.66, 0.26, 0.62), vec3(-0.56, 0.52, -0.62), vec3(0.10, 0.72, 0.68));
    let put = |p: Vec3| {
        let y = up.normalize();
        let z = (front - y * y.dot(front)).normalize();
        foot + Mat3::from_cols(y.cross(z), y, z) * p
    };
    let hit = put(hands[1] + vec3(-0.045, 0.0, 0.08));
    let mut things: Vec<Thing> = lying.into_iter().map(|t| laid(t, foot, up, front)).collect();
    things.push(Thing { piece: HALO, stuff: stuff::HALO, ..crate::props::disc(put(crown - vec3(0.0, 0.10, 0.0)) - Vec3::Z * 0.17, Vec3::Z, 0.20) });
    // the man with the hammer stands behind the beam
    let who = man(33, 1.80, 82.0);
    let sp = Spot::new(&who, vec3(-0.34, 0.0, -0.98), -14.0);
    let mut s = walking();
    s.tilt = vec3(14.0, 0.0, 0.0);
    s.bend = vec3(18.0, 0.0, 0.0);
    s.head = vec3(16.0, -10.0, 0.0);
    let up_hand = vec3(-0.74, 1.72, -0.62);
    s.hands = [sp.hand(hit + vec3(0.16, 0.05, -0.12), vec3(0.8, -0.6, 0.0), vec3(-0.7, -0.4, 0.6), vec3(-0.4, -0.8, 0.0), 0.7), sp.hand(up_hand, vec3(-1.0, 0.0, 0.0), vec3(0.3, 0.7, 0.6), vec3(0.6, -0.3, 0.6), 0.9)];
    let a = soldier(1, s, sp.at, sp.turn);
    let mut s = standing();
    s.head = vec3(16.0, 6.0, 0.0);
    s.hands = [
        Hand { at: vec3(0.07, 1.17, 0.27), elbow: vec3(0.8, -1.0, 0.0), fingers: vec3(-0.75, 0.62, 0.2), palm: vec3(-0.4, -0.3, -0.8), curl: 0.42 },
        Hand { at: vec3(-0.07, 1.15, 0.27), elbow: vec3(-0.8, -1.0, 0.0), fingers: vec3(0.75, 0.62, 0.2), palm: vec3(0.4, -0.3, -0.8), curl: 0.42 },
    ];
    let m = mary(s, vec3(0.74, 0.0, -1.12), -34.0);
    let (g, hold) = guard(0, vec3(0.18, 0.0, -1.35), -4.0);
    let mut played = cast(vec![a, m, g], path);
    let grip = grip(&played[0], 1, vec3(0.3, 0.7, 0.6), vec3(0.6, -0.3, 0.6));
    things.extend(take(&mut played));
    let d = vec3(0.55, 0.65, 0.50).normalize();
    things.push(made(WOOD, stuff::WOOD, tube(&[grip - d * 0.10, grip + d * 0.26], |_| 0.013, 8)));
    things.push(made(STEEL, stuff::METAL, beam(grip + d * 0.27, vec3(0.065, 0.15, 0.065), Quat::from_rotation_arc(Vec3::Y, d.cross(vec3(0.6, -0.3, 0.6)).normalize()), 3)));
    things.extend(spear(hold, 2.5));
    // rocks carry the cross
    things.push(made(
        EARTH,
        stuff::STONE,
        sheet(
            [160, 120],
            |u, v| {
                let (x, z) = ((u - 0.5) * 2.6 - 0.2, 0.7 - v * 1.9);
                vec3(x, (0.05 + 0.75 * (0.62 - x - 0.55 * z).clamp(0.0, 1.2) * 0.55 + 0.16 * rough(vec3(x * 4.0, 1.0, z * 4.0), 4) - 0.18).min(0.95), z)
            },
            |p| Vec3::splat(0.55 + 0.7 * rough(p * 8.0, 4)),
        ),
    ));
    things.extend(outdoors(path, 11, 0.45));
    Scene { things, at: vec3(0.0, 1.38, 0.0), high: 2.90, lamp: vec3(-0.66, 0.66, 0.70), glow: None }
}

/// XIII. His mother holds him.
pub fn mourned() -> Scene {
    let who = man(7, 1.78, 68.0);
    let spot = Spot::new(&who, vec3(-0.02, 0.0, 0.42), 78.0);
    let rest = Stance {
        hips: vec3(0.0, 0.70, 0.0),
        tilt: vec3(-52.0, 0.0, 0.0),
        bend: vec3(12.0, 0.0, -4.0),
        head: vec3(-6.0, -34.0, -14.0),
        // the arm on our side hangs down, the other lies in her lap
        hands: [
            Hand { at: vec3(0.10, 0.92, 0.20), elbow: vec3(1.0, 0.2, -0.4), fingers: vec3(-0.3, -0.2, 0.9), palm: vec3(0.0, -1.0, 0.0), curl: 0.35 },
            Hand { at: vec3(-0.34, 0.32, -0.36), elbow: vec3(-0.8, 0.0, -0.8), fingers: vec3(0.0, -1.0, 0.15), palm: vec3(0.6, 0.0, 0.8), curl: 0.35 },
        ],
        feet: [
            Foot { at: vec3(0.05, 0.13, 0.72), toes: vec3(0.2, -0.45, 0.9), knee: vec3(0.1, 1.0, 0.3), up: vec3(0.0, 0.9, 0.45) },
            Foot { at: vec3(-0.07, 0.11, 0.60), toes: vec3(-0.2, -0.45, 0.9), knee: vec3(-0.1, 1.0, 0.3), up: vec3(0.0, 0.9, 0.45) },
        ],
    };
    let mut c = bare(rest, spot.at, spot.turn);
    c.face = grief(1.0);
    c.thorns = false;
    c.hair = Cut { long: 0.03, beard: 0.035, ..c.hair };
    let mother = woman(5, 1.68, 58.0);
    let sp = Spot::new(&mother, vec3(-0.08, 0.06, -0.10), 0.0);
    let mut s = sitting();
    s.bend = vec3(12.0, 0.0, 0.0);
    s.head = vec3(16.0, -22.0, 8.0);
    s.feet = SIDES.map(|e| Foot { at: vec3(0.22 * e, 0.075, 0.40), toes: vec3(0.3 * e, 0.0, 1.0), knee: vec3(0.4 * e, 0.6, 0.6), up: Vec3::Y });
    s.hands = [sp.hand(vec3(0.16, 0.90, 0.56), vec3(0.45, -1.0, 0.0), vec3(-0.5, 0.0, 0.85), vec3(-0.3, -0.9, 0.1), 0.25), sp.hand(vec3(-0.44, 0.86, 0.36), vec3(-0.45, -1.0, 0.0), vec3(0.3, 0.2, 0.9), vec3(0.8, 0.5, 0.0), 0.3)];
    let mut m = mary(s, sp.at, sp.turn);
    let size = measure(&m.who);
    m.clothes[2].0 = Garment { stiff: 0.25, ..veil(&size, 0.26) };
    let mut s = standing();
    s.tilt = vec3(6.0, 0.0, 0.0);
    s.bend = vec3(12.0, 0.0, 0.0);
    s.head = vec3(16.0, 0.0, 0.0);
    s.hands[0] = Hand { at: vec3(0.02, 1.26, 0.25), elbow: vec3(0.8, -0.9, 0.1), fingers: vec3(-0.75, 0.6, 0.1), palm: vec3(0.0, 0.0, -1.0), curl: 0.15 };
    let j = john(s, vec3(-0.70, 0.0, -0.22), 34.0);
    let mut s = kneeling();
    s.tilt = vec3(14.0, 0.0, 0.0);
    s.bend = vec3(16.0, 0.0, 0.0);
    s.head = vec3(6.0, 0.0, 8.0);
    s.hands = [
        Hand { at: vec3(0.08, 0.92, 0.42), elbow: vec3(0.8, -0.9, 0.0), fingers: vec3(-0.5, 0.8, 0.2), palm: vec3(-0.7, 0.0, -0.4), curl: 0.3 },
        Hand { at: vec3(-0.06, 0.90, 0.43), elbow: vec3(-0.8, -0.9, 0.0), fingers: vec3(0.5, 0.8, 0.2), palm: vec3(0.7, 0.0, -0.4), curl: 0.3 },
    ];
    let g = magdalene(s, vec3(0.66, 0.0, -0.02), -46.0);
    let mut played = cast(vec![c, m, j, g], |x, z| ground(0.20)(x, z) - 0.02);
    let mut things = take(&mut played);
    things.push(made(WOOD, stuff::WOOD, cross(vec3(0.0, -0.1, -0.95), vec3(0.0, 3.02, -1.0), Vec3::X, 0.80, 1.72)));
    // the sheet he was let down with hangs over the arms of the cross
    for s in SIDES {
        things.push(made(WHITE, stuff::CLOTH, held(vec3(0.34 * s, 2.50, -0.84), vec3(0.62 * s, 2.50, -0.84), if s > 0.0 { 1.15 } else { 0.75 }, 2.0, Vec3::Z, |_, _| Vec3::ONE)));
    }
    things.push(made(
        WHITE,
        stuff::CLOTH,
        sheet(
            [120, 40],
            |u, v| {
                let x = (u - 0.5) * 0.9;
                vec3(x, 2.50 - 0.22 * (1.0 - (2.0 * u - 1.0).powi(2)) - v * 0.10, -0.80 + 0.03 * (v * 12.0).sin())
            },
            |_| Vec3::ONE,
        ),
    ));
    // a ladder
    let (a, b) = (vec3(0.78, 0.0, -0.80), vec3(0.42, 2.62, -0.98));
    let side = vec3(0.17, 0.02, 0.0);
    let mut l = with(tube(&[a - side, b - side], |_| 0.020, 8), tube(&[a + side, b + side], |_| 0.020, 8));
    for i in 1..11 {
        let p = a.lerp(b, i as f32 / 11.0);
        l = with(l, tube(&[p - side, p + side], |_| 0.013, 7));
    }
    things.push(made(AMBER, stuff::WOOD, shaded(l, 0.7)));
    // the stone she sits on
    things.push(made(STONE, stuff::STONE, {
        let mut b = ball(vec3(-0.08, 0.18, -0.14), vec3(0.52, 0.36, 0.40));
        for p in &mut b.at {
            *p += (*p - vec3(-0.08, 0.18, -0.14)) * (rough(*p * 5.0, 4) - 0.5) * 0.5;
        }
        b.smooth();
        b
    }));
    let land: Land = |x, z| ground(0.20)(x, z) - 0.02;
    things.extend(outdoors(land, 13, 0.5));
    Scene { things, at: vec3(0.0, 1.40, 0.0), high: 2.98, lamp: vec3(-0.66, 0.66, 0.70), glow: None }
}

/// A cave with the light of evening in its mouth.
fn cave() -> Vec<Thing> {
    let rock = sheet(
        [300, 300],
        |u, v| {
            let (x, y) = ((u - 0.5) * 4.2, v * 3.8 - 0.2);
            // hollow towards the middle
            let r = vec2(x / 1.5, (y - 0.6) / 2.4).length();
            let z = -1.75 + 1.1 * (r - 0.45).clamp(0.0, 1.3);
            let q = vec3(x * 1.0 + y * 0.3, y * 2.4, 5.0);
            let h = rough(q, 5) * 6.0;
            vec3(x, y, z + 0.30 * ((h.floor() + ((h - h.floor() - 0.5) * 2.5 + 0.5).clamp(0.0, 1.0)) / 6.0) + 0.03 * rough(q * 5.0, 3))
        },
        |p| Vec3::splat(0.62 + 0.4 * rough(p * vec3(2.0, 6.0, 2.0), 4)),
    );
    let mut rock = made(STONE, stuff::STONE, rock);
    let own = rock.at.clone();
    rock.tris.retain(|t| {
        !t.iter().all(|i| {
            let p = own[*i as usize];
            vec2((p.x - 0.42) / 0.46, (p.y - 1.55) / 0.85).length() + 0.18 * (rough(p * 3.0, 3) - 0.5) < 1.0 && p.y > 1.1
        })
    });
    vec![rock]
}

/// XIV. He is laid in the grave.
pub fn buried() -> Scene {
    let still = Stance {
        hips: vec3(0.0, 0.925, 0.0),
        head: vec3(16.0, 24.0, 8.0),
        bend: vec3(8.0, 0.0, 0.0),
        hands: [
            Hand { at: vec3(0.05, 0.93, 0.20), elbow: vec3(1.0, 0.0, -0.3), fingers: vec3(-0.6, -0.7, 0.0), palm: vec3(0.0, 0.0, -1.0), curl: 0.25 },
            Hand { at: vec3(-0.06, 0.95, 0.19), elbow: vec3(-1.0, 0.0, -0.3), fingers: vec3(0.6, -0.7, 0.0), palm: vec3(0.0, 0.0, -1.0), curl: 0.25 },
        ],
        feet: SIDES.map(|s| Foot { at: vec3(0.06 * s, 0.08, 0.02), toes: vec3(0.25 * s, -0.35, 1.0), knee: vec3(0.2 * s, 0.0, 1.0), up: vec3(0.0, 1.0, 0.35) }),
        ..Stance::default()
    };
    let mut c = bare(still, Vec3::ZERO, 0.0);
    c.face = grief(1.0);
    c.thorns = false;
    c.halo = None;
    c.hair = Cut { long: -0.01, beard: 0.03, ..c.hair };
    let m = measure(&c.who);
    c.clothes = vec![(loincloth(&m), WHITE)];
    let mut played = cast(vec![c], |_, _| -9.0);
    let crown = played[0].joints.crown;
    let (foot, up, front) = (vec3(0.76, 0.74, 0.36), vec3(-0.86, 0.17, -0.40), vec3(0.06, 0.80, 0.58));
    let frame = {
        let y = up.normalize();
        let z = (front - y * y.dot(front)).normalize();
        Mat3::from_cols(y.cross(z), y, z)
    };
    let put = |p: Vec3| foot + frame * p;
    let mut things: Vec<Thing> = take(&mut played).into_iter().map(|t| laid(t, foot, up, front)).collect();
    things.push(Thing { piece: HALO, stuff: stuff::HALO, ..crate::props::disc(put(crown - vec3(0.0, 0.10, 0.0)) - Vec3::Z * 0.19, Vec3::Z, 0.20) });
    // the sheet he lies in: a trough from head to foot, its near side hanging over the stone
    let linen = sheet(
        [260, 200],
        |u, v| {
            let along = -0.16 + u * 2.06;
            let s = (v - 0.5) * 2.0;
            let fold = 0.012 * (u * 46.0 + s * 5.0).sin() * (0.4 + s.abs());
            let p = put(vec3(s * 0.30, along, -0.17 + 0.16 * s * s + fold));
            // in front it falls straight down
            let over = (s - 0.72).max(0.0).max((-s - 0.72).max(0.0));
            if frame.x_axis.z * s > 0.0 {
                let fall = (over / 0.28).min(1.0);
                let hem = 0.36 + 0.14 * (rough(vec3(u * 5.0, 2.0, 0.0), 2) - 0.5);
                let out = 0.17 * (over * 14.0).min(1.0) + 0.16 * over * (rough(vec3(u * 26.0 + over, over * 2.0, 4.0), 2) - 0.3);
                vec3(p.x, p.y + (hem - p.y) * fall, p.z + out)
            } else {
                p + Vec3::Y * over * 0.25
            }
        },
        |_| Vec3::ONE,
    );
    things.push(made(WHITE, stuff::CLOTH, linen));
    // the stone coffin
    let yaw = Quat::from_rotation_y(-(-up.z).atan2(-up.x));
    let mid = put(vec3(0.0, 0.98, 0.0));
    let mut box_ = beam(vec3(mid.x, 0.27, mid.z), vec3(1.86, 0.54, 0.50), yaw, 5);
    let inv = yaw.inverse();
    let centre = vec3(mid.x, 0.27, mid.z);
    box_.tint = box_
        .at
        .iter()
        .map(|p| {
            let q = inv * (*p - centre);
            // round arches carved along its side
            let a = q.x / 0.25;
            let x = (a - a.floor() - 0.5) * 0.25;
            let d = if q.y < 0.02 { x.abs() } else { vec2(x, q.y - 0.02).length() };
            let line = if q.y > -0.24 && (d - 0.095).abs() < 0.010 || (q.y - 0.18).abs() < 0.010 || (q.y + 0.25).abs() < 0.010 { 0.30 } else { 1.0 };
            Vec3::splat((0.62 + 0.45 * rough(*p * 7.0, 4)) * line)
        })
        .collect();
    things.push(made(TOWN, stuff::STONE, box_));
    let old = man(61, 1.76, 78.0);
    let head = put(vec3(0.0, 1.70, -0.05));
    let sp = Spot::new(&old, vec3(-0.66, 0.0, -0.72), 26.0);
    let mut s = walking();
    s.tilt = vec3(12.0, 0.0, 0.0);
    s.bend = vec3(16.0, 0.0, 0.0);
    s.head = vec3(12.0, -4.0, 0.0);
    s.hands = [sp.hand(head + vec3(0.10, 0.10, -0.20), vec3(0.8, -0.8, 0.0), vec3(0.3, -0.5, 0.8), vec3(-0.3, -0.7, 0.4), 0.5), sp.hand(head + vec3(-0.16, 0.06, 0.06), vec3(-0.9, -0.6, 0.0), vec3(0.4, -0.5, 0.7), vec3(0.8, -0.3, 0.2), 0.5)];
    let a = fellow(1, s, sp.at, sp.turn);
    let n = man(66, 1.76, 78.0);
    let feet = put(vec3(0.0, 0.12, 0.0));
    let sp = Spot::new(&n, vec3(0.74, 0.0, -0.44), -26.0);
    let mut s = walking();
    s.tilt = vec3(14.0, 0.0, 0.0);
    s.bend = vec3(20.0, 0.0, 0.0);
    s.head = vec3(10.0, 16.0, 0.0);
    s.hands = [sp.hand(feet + vec3(0.12, 0.10, -0.12), vec3(0.8, -0.8, 0.0), vec3(-0.2, -0.5, 0.8), vec3(-0.6, -0.6, 0.0), 0.5), sp.hand(feet + vec3(-0.18, 0.12, -0.14), vec3(-0.8, -0.8, 0.0), vec3(0.2, -0.5, 0.8), vec3(0.5, -0.7, 0.0), 0.5)];
    let b = fellow(2, s, sp.at, sp.turn);
    let mut s = standing();
    s.bend = vec3(10.0, 0.0, 0.0);
    s.head = vec3(22.0, -14.0, 8.0);
    s.hands = [
        Hand { at: vec3(0.06, 1.17, 0.27), elbow: vec3(0.8, -1.0, 0.0), fingers: vec3(-0.75, 0.62, 0.2), palm: vec3(-0.4, -0.3, -0.8), curl: 0.42 },
        Hand { at: vec3(-0.07, 1.15, 0.27), elbow: vec3(-0.8, -1.0, 0.0), fingers: vec3(0.75, 0.62, 0.2), palm: vec3(0.4, -0.3, -0.8), curl: 0.42 },
    ];
    let m = mary(s, vec3(0.06, 0.0, -0.62), -6.0);
    let mut s = standing();
    s.head = vec3(18.0, -10.0, 0.0);
    let j = john(s, vec3(0.36, 0.0, -1.05), -10.0);
    let mut played = cast(vec![a, b, m, j], |_, _| 0.0);
    things.extend(take(&mut played));
    things.extend(cave());
    things.push(soil(path));
    things.push(sky(-7.0, 11.0, -1.0, 7.0, 0.0));
    Scene { things, at: vec3(0.0, 1.28, 0.0), high: 2.94, lamp: vec3(-0.50, 0.70, 0.80), glow: None }
}

/// XV. He is risen.
pub fn risen() -> Scene {
    let who = man(7, 1.78, 68.0);
    let spot = Spot::new(&who, vec3(0.0, 0.86, 0.10), 0.0);
    let staff = vec3(0.50, 0.0, 0.34);
    let mut s = walking();
    s.feet = [
        Foot { at: vec3(0.10, 0.09, 0.16), toes: vec3(0.1, -0.45, 1.0), knee: vec3(0.15, 0.0, 1.0), up: vec3(0.0, 1.0, 0.45) },
        Foot { at: vec3(-0.07, 0.05, -0.10), toes: vec3(-0.1, -0.8, 0.7), knee: vec3(-0.05, 0.0, 1.0), up: vec3(0.0, 0.7, 0.8) },
    ];
    s.hips = vec3(0.0, 0.93, 0.0);
    s.bend = vec3(-3.0, 0.0, 3.0);
    s.head = vec3(-2.0, -4.0, 0.0);
    s.hands =
        [spot.hand(vec3(staff.x - 0.02, 2.12, staff.z - 0.09), vec3(0.8, -1.0, 0.0), vec3(-0.3, 0.25, 0.9), vec3(-0.9, 0.0, -0.2), 0.85), spot.hand(vec3(-0.44, 2.58, 0.26), vec3(-0.9, -1.0, 0.0), vec3(0.05, 1.0, 0.1), vec3(0.2, 0.0, 1.0), 0.18)];
    let mut c = christ(s, spot.at, 0.0);
    c.face = FaceMuscles { zygomaticus_major: [0.10; 2], blink: [0.30; 2], ..FaceMuscles::default() };
    c.thorns = false;
    let m = measure(&c.who);
    c.clothes = vec![(tunic(&m, 0.7, 0.04, 0.95, true), WHITE), (mantle(&m, 0.7, 0.24, true, 0.0), RUBY)];
    c.look = vec3(0.0, 2.1, 4.0);
    for (g, _) in &mut c.clothes {
        g.wind = vec3(3.0, 1.0, -1.0);
    }
    // one guard shields his eyes, one has sunk down asleep, one starts back
    let g = man(21, 1.80, 82.0);
    let sp = Spot::new(&g, vec3(-0.58, 0.0, 0.52), 128.0);
    let mut s = kneeling();
    s.tilt = vec3(-6.0, 0.0, 0.0);
    s.bend = vec3(-8.0, 0.0, 0.0);
    s.head = vec3(-14.0, -30.0, 0.0);
    s.hands = [
        sp.hand(vec3(-0.30, 1.32, 0.50), vec3(0.9, -0.2, 0.0), vec3(-0.5, 0.75, 0.2), vec3(0.8, 0.4, -0.2), 0.15),
        Hand { at: vec3(-0.34, 0.44, 0.10), elbow: vec3(-0.6, 0.0, -1.0), fingers: vec3(0.0, -1.0, 0.3), palm: vec3(1.0, 0.0, 0.0), curl: 0.6 },
    ];
    let a = soldier(0, s, sp.at, sp.turn);
    let mut s = sitting();
    s.hips = vec3(0.0, 0.17, -0.05);
    s.tilt = vec3(-6.0, 0.0, 0.0);
    s.bend = vec3(26.0, 0.0, 6.0);
    s.head = vec3(30.0, 6.0, 14.0);
    s.feet = SIDES.map(|e| Foot { at: vec3(0.16 * e, 0.075, 0.52), toes: vec3(0.3 * e, 0.0, 1.0), knee: vec3(0.25 * e, 1.0, 0.3), up: Vec3::Y });
    s.hands = SIDES.map(|e| Hand { at: vec3(0.10 * e, 0.60, 0.44), elbow: vec3(0.9 * e, -0.3, 0.0), fingers: vec3(-0.8 * e, -0.3, 0.4), palm: vec3(0.0, -0.8, -0.2), curl: 0.4 });
    let mut b = soldier(1, s, vec3(0.52, 0.0, 0.62), -30.0);
    b.face = grief(1.0);
    let mut played = cast(vec![c, a, b], |_, _| 0.0);
    let mut things = take(&mut played);
    // his banner
    let top = vec3(staff.x, 3.02, staff.z);
    things.push(made(BROCADE, stuff::WOOD, with(tube(&[vec3(staff.x, 1.05, staff.z), top], |_| 0.012, 9), with(tube(&[top, top + Vec3::Y * 0.17], |_| 0.011, 8), tube(&[top + vec3(-0.055, 0.10, 0.0), top + vec3(0.055, 0.10, 0.0)], |_| 0.011, 8)))));
    let flag = |u: f32, v: f32| top + vec3(0.012 + u * 0.46 * (1.0 - 0.12 * v), -0.02 - 0.44 * v - 0.10 * u + 0.030 * (u * 9.0 + v * 2.0).sin() * u, 0.055 * (u * 10.0 - v * 2.0).sin() * u.sqrt());
    let across = |p: f32, at: f32| (p - at).abs() < 0.075;
    for (piece, red) in [(WHITE, false), (RUBY, true)] {
        let (w, h) = (150usize, 130usize);
        let mut t = sheet([w as u32, h as u32], flag, |_| Vec3::ONE);
        t.tris = t
            .tris
            .chunks_exact(2)
            .enumerate()
            .filter(|(i, _)| {
                let (u, v) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
                (across(u, 0.42) || across(v, 0.5)) == red && u < 0.80 + 0.20 * (2.0 * v - 1.0).abs()
            })
            .flat_map(|(_, t)| t.to_vec())
            .collect();
        things.push(made(piece, stuff::CLOTH, t));
    }
    // the open grave, its lid pushed aside
    let mut tomb = Thing::default();
    for (i, (a, s)) in [(vec3(0.0, 0.36, 0.20), vec3(1.46, 0.72, 0.10)), (vec3(0.0, 0.36, -0.52), vec3(1.46, 0.72, 0.10)), (vec3(-0.70, 0.36, -0.16), vec3(0.10, 0.72, 0.80)), (vec3(0.70, 0.36, -0.16), vec3(0.10, 0.72, 0.80))].into_iter().enumerate()
    {
        tomb = with(tomb, block(a, s, i as i32));
    }
    for (p, c) in tomb.at.iter().zip(&mut tomb.tint) {
        let a = p.x / 0.24;
        let x = (a - a.floor() - 0.5) * 0.24;
        let d = if p.y < 0.40 { x.abs() } else { vec2(x, p.y - 0.40).length() };
        if (p.y > 0.12 && (d - 0.090).abs() < 0.010) || (p.y - 0.62).abs() < 0.010 || (p.y - 0.10).abs() < 0.010 {
            *c *= 0.35;
        }
    }
    things.push(made(STONE, stuff::STONE, tomb));
    let mut lid = beam(vec3(0.42, 0.52, -0.80), vec3(1.5, 0.10, 0.85), Quat::from_rotation_z(-0.55) * Quat::from_rotation_x(0.35), 8);
    lid.tint = lid.at.iter().map(|p| Vec3::splat(0.6 + 0.5 * rough(*p * 6.0, 4))).collect();
    things.push(made(TOWN, stuff::STONE, lid));
    // light breaks from him: rays of gold through blue
    let heart = vec3(0.0, 2.15, 0.0);
    let ray = |p: Vec3| {
        let d = vec2(p.x - heart.x, (p.y - heart.y) * 0.72);
        (d.length(), d.y.atan2(d.x))
    };
    let edge = |a: f32| 0.96 + 0.10 * (1.0 - 2.0 * (a * 8.0).sin().abs().powf(0.7));
    let glory = |inside: bool| {
        let mut t = sheet(
            [1100, 1600],
            |u, v| vec3((u - 0.5) * 3.4, -0.4 + v * 5.0, -1.2),
            |p| {
                let (r, a) = ray(p);
                if inside {
                    let beam = (a * 32.0).cos() * 0.5 + 0.5;
                    let rim = if (r - edge(a) + 0.045).abs() < 0.012 { 0.25 } else { 1.0 };
                    vec3(1.0, 1.0 + 0.25 * (1.0 - r), 1.0 + 1.6 * (0.8 - r).max(0.0)) * ((1.45 - 0.62 * r) * (0.55 + 0.62 * beam.powf(0.7)) * rim)
                } else {
                    Vec3::splat(0.9)
                }
            },
        );
        let own = t.at.clone();
        t.tris.retain(|t| {
            let (r, a) = ray((own[t[0] as usize] + own[t[1] as usize] + own[t[2] as usize]) / 3.0);
            (r < edge(a)) == inside
        });
        t
    };
    things.push(made(HALO, stuff::HALO, glory(true)));
    let mut sky = sky(-1.6, 5.0, -1.0, 5.0, 0.1);
    sky.stuff = stuff::HALO;
    sky.tint.iter_mut().for_each(|c| *c *= 0.72);
    things.push(sky);
    things.push(soil(path));
    for i in 0..7 {
        let x = (i as f32 / 6.0 - 0.5) * 1.7;
        things.push(made(LEAF, stuff::LEAF, grass(vec3(x, path(x, 0.95), 0.95), 0.13, 40 + i)));
    }
    Scene { things, at: vec3(0.0, 1.62, 0.0), high: 3.42, lamp: vec3(-0.78, 0.58, 0.60), glow: None }
}
