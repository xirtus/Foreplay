// SPDX-License-Identifier: MPL-2.0
//! The Way of the Cross in German glass. The compositions are our own.

use crate::cast::{Hat, Part, Played, play, stuff};
use crate::figure::{Foot, Hand, Stance};
use crate::frame::{Opening, frame};
use crate::hair::Cut;
use crate::props::{beam, grass, noise, rock, rough, sheet, town, tube, with};
use crate::stage::{Dot, Eye, Light, Thing, View, look};
use crate::tracery::{MEDALLIONS, medallion};
use crate::wardrobe::{Measures, knot, loincloth, mantle, tunic, veil};
use bevy_math::{Quat, Vec3, vec2, vec3};
use foreplay_people::{FaceMuscles, Person, PersonRecipe};
use foreplay_persona::people_bridge::persona_person;
use matsynth::cartoon::{Cartoon, Glass, Mark};

/// Numbers of the glass on the rack.
pub mod rack {
    pub const SKY: u16 = 1;
    pub const HALO: u16 = 2;
    pub const WOOD: u16 = 3;
    pub const WHITE: u16 = 4;
    pub const RUBY: u16 = 5;
    pub const BLUE: u16 = 6;
    pub const GREEN: u16 = 7;
    pub const VIOLET: u16 = 8;
    pub const BROCADE: u16 = 9;
    pub const AMBER: u16 = 10;
    pub const TOWN: u16 = 11;
    pub const EARTH: u16 = 12;
    pub const LEAF: u16 = 13;
    pub const TEAL: u16 = 14;
    pub const STEEL: u16 = 15;
    pub const FRAME: u16 = 16;
    pub const HILL: u16 = 17;
    pub const ROSE: u16 = 18;
    pub const STONE: u16 = 19;
    /// The cloth of Veronica, one pane.
    pub const VEIL: u16 = 20;
    /// The scroll with the writing, one pane.
    pub const SCROLL: u16 = 21;
    /// Every person's skin has a number of its own from here on, so that two people side by side
    /// are leaded apart.
    pub const FLESH: u16 = 32;
}

/// All the glass.
#[must_use]
pub fn glasses() -> Vec<Glass> {
    let mut all = vec![Glass::default(); 64];
    let g = |hue, other, cut| Glass { hue, other, cut, ..Glass::default() };
    use rack::*;
    for (n, glass) in [
        (SKY, Glass { paint: 0.9, ..g([0.20, 0.38, 0.80], [0.16, 0.08, 0.46], 0.18) }),
        (HALO, g([1.0, 0.80, 0.22], [1.0, 0.66, 0.10], 0.17)),
        (WOOD, g([0.72, 0.30, 0.10], [0.52, 0.19, 0.06], 0.30)),
        (WHITE, g([0.96, 0.95, 0.88], [0.86, 0.90, 0.86], 0.24)),
        (RUBY, g([0.86, 0.03, 0.03], [0.60, 0.01, 0.04], 0.22)),
        (BLUE, g([0.06, 0.16, 0.80], [0.03, 0.08, 0.50], 0.22)),
        (GREEN, g([0.10, 0.52, 0.12], [0.05, 0.33, 0.13], 0.22)),
        (VIOLET, g([0.46, 0.14, 0.52], [0.30, 0.07, 0.44], 0.22)),
        (BROCADE, Glass { weave: Some(([0.78, 0.42, 0.04], 0.17)), ..g([0.97, 0.88, 0.56], [0.95, 0.80, 0.42], 0.22) }),
        (AMBER, g([0.92, 0.40, 0.05], [0.72, 0.22, 0.03], 0.22)),
        (TOWN, g([0.60, 0.34, 0.46], [0.30, 0.22, 0.52], 0.15)),
        (EARTH, g([0.46, 0.27, 0.12], [0.30, 0.22, 0.14], 0.22)),
        (LEAF, g([0.30, 0.62, 0.12], [0.16, 0.44, 0.16], 0.16)),
        (TEAL, g([0.03, 0.55, 0.58], [0.02, 0.34, 0.46], 0.22)),
        (STEEL, g([0.62, 0.70, 0.78], [0.46, 0.54, 0.66], 0.2)),
        (FRAME, g([0.95, 0.93, 0.82], [0.88, 0.88, 0.76], 0.24)),
        (HILL, g([0.16, 0.36, 0.34], [0.12, 0.24, 0.40], 0.22)),
        (ROSE, g([0.90, 0.36, 0.44], [0.78, 0.22, 0.38], 0.22)),
        (VEIL, Glass { paint: 0.95, ..g([0.97, 0.95, 0.88], [0.94, 0.92, 0.86], 0.0) }),
        (SCROLL, g([0.96, 0.95, 0.88], [0.92, 0.90, 0.82], 0.0)),
        (STONE, g([0.60, 0.50, 0.56], [0.46, 0.42, 0.52], 0.2)),
    ] {
        all[n as usize] = glass;
    }
    for f in &mut all[FLESH as usize..] {
        *f = Glass { hue: [0.98, 0.84, 0.68], other: [0.98, 0.78, 0.60], cut: 0.34, close: 0.016, paint: 0.97, weave: None };
    }
    all
}

/// The picture of a station, ready to be lit.
#[derive(Debug)]
pub struct Scene {
    pub things: Vec<Thing>,
    /// Middle of the picture and its height, metres of the scene.
    pub at: Vec3,
    pub high: f32,
    pub lamp: Vec3,
    /// A light among the people, see [`Light::glow`].
    pub glow: Option<(Vec3, f32)>,
}

pub(crate) const BROWN: Vec3 = vec3(0.50, 0.29, 0.13);

/// A man of that height, metres, and mass, kilograms; `seed` picks his face.
#[must_use]
pub fn man(seed: u64, height: f32, mass: f32) -> Person {
    persona_person(&PersonRecipe::man(seed, height, mass)).expect("our own people always stand up")
}
pub(crate) fn woman(seed: u64, height: f32, mass: f32) -> Person {
    persona_person(&PersonRecipe::woman(seed, height, mass)).expect("our own people always stand up")
}

pub(crate) fn grief(eyes: f32) -> FaceMuscles {
    FaceMuscles { frontalis_inner: [0.75; 2], corrugator: [0.35; 2], blink: [eyes; 2], depressor_anguli_oris: [0.45; 2], jaw_open: 0.05, ..FaceMuscles::default() }
}

pub(crate) fn wool(piece: u16, t: Thing) -> Thing {
    Thing { piece, stuff: stuff::CLOTH, ..t }
}

/// Behind everything: a sky of cut glass with banks of cloud.
pub(crate) fn sky(z: f32, wide: f32, low: f32, high: f32, storm: f32) -> Thing {
    let t = sheet(
        [900, 800],
        |u, v| vec3((u - 0.5) * wide, low + v * (high - low), z),
        |p| {
            let q = vec3(p.x * 0.8, p.y * 2.1, 3.0);
            let bend = vec3(noise(q * 1.7), noise(q * 1.3 + 9.0), 0.0) * 0.8;
            let c = rough(q + bend, 5);
            // lit from below, dark on top
            let up = rough(q + bend + vec3(0.0, 0.16, 0.0), 5);
            let bank = ((c - 0.50) * 7.0).clamp(0.0, 1.0);
            let edge = ((up - c) * 9.0 + 0.55).clamp(0.12, 1.0);
            let blue = vec3(1.0, 1.0, 1.0) * (0.95 - 0.45 * storm);
            let cloud = vec3(2.6, 1.9, 1.15) * edge;
            blue.lerp(cloud, bank)
        },
    );
    Thing { piece: rack::SKY, normals: vec![vec3(-0.3, 0.45, 0.84); t.at.len()], ..t }
}

pub(crate) fn ground(rise: f32) -> impl Fn(f32, f32) -> f32 + Sync + Copy {
    move |x, z| rock(x, z, rise) - 0.5 * rise
}

pub(crate) fn soil(f: impl Fn(f32, f32) -> f32) -> Thing {
    let t = sheet(
        [260, 200],
        |u, v| {
            let (x, z) = ((u - 0.5) * 5.0, 1.5 - v * 5.0);
            vec3(x, f(x, z), z)
        },
        |p| Vec3::splat(0.65 + 0.6 * rough(p * 9.0, 3)),
    );
    Thing { piece: rack::EARTH, stuff: stuff::STONE, ..t }
}

/// A nail through a hand or a foot.
pub(crate) fn nail(at: Vec3, to: Vec3) -> Thing {
    let t = with(tube(&[at - to * 0.03, at + to * 0.03], |_| 0.006, 8), crate::props::ball(at + to * 0.032, vec3(0.014, 0.014, 0.010)));
    Thing { tint: vec![Vec3::splat(0.22); t.at.len()], ..t }
}

fn crucifixion() -> Scene {
    use rack::*;
    let land = ground(0.34);
    let christ = man(7, 1.78, 68.0);
    let mary = woman(5, 1.68, 58.0);
    let john = man(12, 1.76, 68.0);
    let magda = woman(9, 1.66, 56.0);
    let lift = 0.78;
    let hang = Stance {
        hips: vec3(0.05, 0.90, 0.02),
        tilt: vec3(0.0, 9.0, 3.0),
        bend: vec3(5.0, -10.0, -4.0),
        head: vec3(24.0, -16.0, -26.0),
        hands: [1.0f32, -1.0].map(|s| Hand { at: vec3(0.665 * s, 1.70, -0.09), elbow: vec3(0.0, -1.0, 0.1), fingers: vec3(s, 0.30, 0.10), palm: vec3(0.0, -0.1, 1.0), curl: 0.42 }),
        feet: [(0.02, 0.07), (-0.02, 0.0)].map(|(x, z)| Foot { at: vec3(x, 0.15, z), toes: vec3(-0.5 * x, -0.95, 0.42), knee: vec3(0.45, 0.0, 1.0), up: vec3(0.05, 0.42, 0.95) }),
    };
    let mourn = Stance {
        hips: vec3(0.03, 0.92, 0.0),
        tilt: vec3(0.0, 6.0, 2.0),
        bend: vec3(6.0, 8.0, 4.0),
        head: vec3(-18.0, 16.0, 6.0),
        // hands wrung before the breast
        hands: [
            Hand { at: vec3(0.07, 1.17, 0.27), elbow: vec3(0.8, -1.0, 0.0), fingers: vec3(-0.75, 0.62, 0.2), palm: vec3(-0.4, -0.3, -0.8), curl: 0.42 },
            Hand { at: vec3(-0.07, 1.15, 0.27), elbow: vec3(-0.8, -1.0, 0.0), fingers: vec3(0.75, 0.62, 0.2), palm: vec3(0.4, -0.3, -0.8), curl: 0.42 },
        ],
        ..Stance::default()
    };
    let call = Stance {
        hips: vec3(-0.03, 0.92, 0.0),
        tilt: vec3(0.0, -8.0, -2.0),
        bend: vec3(-2.0, -8.0, -3.0),
        head: vec3(-24.0, -18.0, -6.0),
        hands: [
            Hand { at: vec3(0.42, 0.98, 0.26), elbow: vec3(0.7, -1.0, -0.4), fingers: vec3(0.5, -0.1, 0.9), palm: vec3(-0.2, 1.0, 0.3), curl: 0.2 },
            Hand { at: vec3(-0.05, 1.24, 0.24), elbow: vec3(-0.8, -0.9, 0.1), fingers: vec3(0.75, 0.6, 0.1), palm: vec3(0.1, 0.0, -1.0), curl: 0.15 },
        ],
        ..Stance::default()
    };
    let kneel = Stance {
        hips: vec3(0.0, 0.50, -0.12),
        tilt: vec3(14.0, 0.0, 0.0),
        bend: vec3(8.0, 0.0, 0.0),
        head: vec3(-34.0, 0.0, 8.0),
        hands: [
            Hand { at: vec3(0.10, 1.10, 0.42), elbow: vec3(0.8, -0.8, 0.0), fingers: vec3(-0.35, 0.8, 0.5), palm: vec3(-0.7, 0.0, 0.6), curl: 0.35 },
            Hand { at: vec3(-0.12, 0.92, 0.42), elbow: vec3(-0.8, -0.8, 0.0), fingers: vec3(0.35, 0.8, 0.5), palm: vec3(0.7, 0.0, 0.6), curl: 0.35 },
        ],
        feet: [1.0f32, -1.0].map(|s| Foot { at: vec3(0.12 * s, 0.09, -0.52), toes: vec3(0.1 * s, -0.6, -0.8), knee: vec3(0.12 * s, -0.5, 1.0), up: vec3(0.0, 0.7, -0.8) }),
    };
    let (mc, mm, mj, mk) = (measure(&christ), measure(&mary), measure(&john), measure(&magda));
    let cross_z = -0.215;
    let parts = [
        Part {
            face: grief(0.92),
            clothes: vec![(loincloth(&mc), WHITE), (knot(&mc, 1.0, 0.36), WHITE)],
            hair: Cut { beard: 0.05, long: 0.13, colour: BROWN, seed: 3, ..Cut::default() },
            flesh: FLESH,
            halo: Some((HALO, 0.21)),
            thorns: true,
            hat: Hat::None,
            look: vec3(-0.6, 0.6, 1.0),
            at: vec3(0.0, lift, 0.0),
            turn: 0.0,
            fall: 1.6,
            stance: hang,
            who: christ,
        },
        Part {
            face: grief(0.2),
            clothes: vec![(tunic(&mm, 0.7, 0.02, 0.95, true), ROSE), (mantle(&mm, 0.7, 0.05, false, 0.09), BLUE), (veil(&mm, 0.22), WHITE)],
            hair: Cut { long: -0.02, full: 0.2, under: true, colour: BROWN, seed: 5, ..Cut::default() },
            flesh: FLESH + 1,
            halo: Some((HALO, 0.18)),
            thorns: false,
            hat: Hat::None,
            look: vec3(0.3, 2.6, 1.2),
            at: vec3(-0.62, 0.02, 0.25),
            turn: 24.0,
            fall: 2.2,
            stance: mourn,
            who: mary,
        },
        Part {
            face: grief(0.1),
            clothes: vec![(tunic(&mj, 0.6, 0.04, 0.95, true), GREEN), (mantle(&mj, 0.7, 0.14, true, 0.0), RUBY)],
            hair: Cut { long: 0.04, wave: 0.8, colour: vec3(0.72, 0.45, 0.18), seed: 8, ..Cut::default() },
            flesh: FLESH + 2,
            halo: Some((HALO, 0.18)),
            thorns: false,
            hat: Hat::None,
            look: vec3(-0.3, 2.6, 1.2),
            at: vec3(0.86, 0.02, -0.05),
            turn: -36.0,
            fall: 2.2,
            stance: call,
            who: john,
        },
        Part {
            face: grief(0.2),
            clothes: vec![(tunic(&mk, 0.7, 0.02, 0.95, true), BROCADE), (mantle(&mk, 0.6, 0.12, true, 0.0), VIOLET)],
            hair: Cut { long: 0.24, wave: 0.9, colour: vec3(0.85, 0.50, 0.15), seed: 6, ..Cut::default() },
            flesh: FLESH + 3,
            halo: Some((HALO, 0.17)),
            thorns: false,
            hat: Hat::None,
            look: vec3(0.0, 2.2, 1.5),
            at: vec3(0.46, 0.02, 0.24),
            turn: 288.0,
            fall: 2.4,
            stance: kneel,
            who: magda,
        },
    ];
    let eye = Vec3::Z;
    let played: Vec<Played> = std::thread::scope(|s| parts.iter().map(|p| s.spawn(move || play(p, &land, eye).expect("every bone is there"))).collect::<Vec<_>>().into_iter().map(|h| h.join().expect("the cloth fell")).collect());
    let hands = played[0].joints.wrist;
    let feet = played[0].joints.ankle;
    let mut things: Vec<Thing> = played.into_iter().flat_map(|p| p.things).collect();
    let bar = (hands[0].y + hands[1].y) * 0.5;
    let wood = with(beam(vec3(0.0, 1.55, cross_z), vec3(0.17, 3.4, 0.13), Quat::IDENTITY, 1), beam(vec3(0.0, bar + 0.02, cross_z + 0.03), vec3(0.16, 1.98, 0.12), Quat::from_rotation_z(std::f32::consts::FRAC_PI_2), 2));
    things.push(Thing { piece: WOOD, stuff: stuff::WOOD, ..wood });
    for h in hands {
        things.push(Thing { piece: FLESH, stuff: stuff::METAL, ..nail(h + vec3(0.045 * h.x.signum(), 0.012, 0.03), vec3(0.0, 0.1, 1.0)) });
    }
    things.push(Thing { piece: FLESH, stuff: stuff::METAL, ..nail(feet[0].midpoint(feet[1]) + vec3(0.0, -0.075, 0.085), vec3(0.0, 0.3, 1.0)) });
    things.push(title(vec3(0.0, bar + 0.345, cross_z + 0.09)));
    things.push(soil(land));
    for i in 0..9 {
        let f = |k: f32| noise(vec3(i as f32 * 7.1, k, 0.0));
        let (x, z) = ((f(1.0) - 0.5) * 2.6, 0.55 + 0.4 * f(2.0));
        things.push(Thing { piece: LEAF, stuff: stuff::LEAF, ..grass(vec3(x, land(x, z) - 0.01, z), 0.13 + 0.10 * f(3.0), i) });
    }
    things.push(Thing { piece: TOWN, stuff: stuff::STONE, ..town(vec3(0.0, 0.75, -4.2), 4.6, 1.5, 3) });
    let hill = sheet(
        [120, 40],
        |u, v| {
            let x = (u - 0.5) * 7.0;
            vec3(x, (0.45 + 0.4 * noise(vec3(x * 0.9, 4.0, 0.0))) * (1.0 - v) + v * -0.5, -3.4 + v * 1.4)
        },
        |p| Vec3::splat(0.6 + 0.6 * rough(p * 5.0, 3)),
    );
    things.push(Thing { piece: HILL, stuff: stuff::LEAF, ..hill });
    things.push(sky(-6.0, 9.0, -1.0, 7.0, 0.55));
    Scene { things, at: vec3(0.0, 1.62, 0.0), high: 3.45, lamp: vec3(-0.66, 0.66, 0.70), glow: None }
}

pub(crate) fn measure(p: &Person) -> Measures {
    Measures::of(p).expect("every bone is there")
}

/// The board over the cross with its four letters.
fn title(at: Vec3) -> Thing {
    let (w, h) = (0.36, 0.15);
    let line = |x: f32, a: [f32; 2], b: [f32; 2], p: Vec3| {
        let q = vec2(p.x - x, p.y);
        let (a, b) = (vec2(a[0], a[1]), vec2(b[0], b[1]));
        let d = b - a;
        let t = ((q - a).dot(d) / d.length_squared()).clamp(0.0, 1.0);
        q.distance(a + d * t)
    };
    let t = sheet(
        [180, 75],
        |u, v| at + vec3((u - 0.5) * w, (v - 0.5) * h, 0.004 * noise(vec3(u * 9.0, v * 5.0, 0.0))),
        |p| {
            let p = p - at;
            let mut d = f32::MAX;
            for x in [-0.12, 0.125] {
                d = d.min(line(x, [0.0, -0.045], [0.0, 0.045], p)).min(line(x, [-0.012, 0.045], [0.012, 0.045], p)).min(line(x, [-0.012, -0.045], [0.012, -0.045], p));
            }
            d = d.min(line(-0.055, [-0.026, -0.045], [-0.026, 0.045], p)).min(line(-0.055, [-0.026, 0.045], [0.026, -0.045], p)).min(line(-0.055, [0.026, -0.045], [0.026, 0.045], p));
            d = d.min(line(0.045, [-0.022, -0.045], [-0.022, 0.045], p)).min(line(0.045, [-0.022, 0.0], [0.026, -0.045], p));
            let bow = (vec2(p.x - 0.045 + 0.002, (p.y - 0.0225) * 1.1).length() - 0.0225).abs();
            if p.x > 0.043 {
                d = d.min(bow);
            }
            d = d.min((bow - 0.0).max(if p.x > 0.043 && p.x < 0.08 { 0.0 } else { 1.0 }));
            Vec3::splat(if d < 0.0055 { 0.05 } else { 1.0 })
        },
    );
    wool(rack::WHITE, Thing { stuff: stuff::WOOD, normals: vec![vec3(-0.6, 0.5, 0.6).normalize(); t.at.len()], ..t })
}

/// The picture of a station by its number: 1 to 14, 0 for the Mount of Olives before them and 15 for the Resurrection.
/// 16 is the holy night.
#[must_use]
pub fn scene(number: usize) -> Scene {
    match number {
        0 => crate::way::garden(),
        1 => crate::way::condemned(),
        2 => crate::way::takes_the_cross(),
        3 => crate::way::first_fall(),
        4 => crate::way::mother(),
        5 => crate::way::simon(),
        6 => crate::way::veronica(),
        7 => crate::way::second_fall(),
        8 => crate::way::women(),
        9 => crate::way::third_fall(),
        10 => crate::way::stripped(),
        11 => crate::way::nailed(),
        12 => crucifixion(),
        13 => crate::way::mourned(),
        14 => crate::way::buried(),
        15 => crate::way::risen(),
        _ => crate::nativity::holy_night(),
    }
}

/// The writing under each picture, by the number of [`scene`].
pub const NAMES: [&str; 17] = [
    "Jesus betet am Ölberg",
    "Jesus wird zum Tode verurteilt",
    "Jesus nimmt das Kreuz auf sich",
    "Jesus fällt zum ersten Mal",
    "Jesus begegnet seiner Mutter",
    "Simon hilft das Kreuz tragen",
    "Veronika reicht das Schweißtuch",
    "Jesus fällt zum zweiten Mal",
    "Jesus tröstet die Frauen",
    "Jesus fällt zum dritten Mal",
    "Jesus wird entkleidet",
    "Jesus wird ans Kreuz genagelt",
    "Jesus stirbt am Kreuz",
    "Jesus wird vom Kreuz genommen",
    "Jesus wird ins Grab gelegt",
    "Christus ist auferstanden",
    "Christus ist geboren",
];

/// The window as built: 1.3 metres wide and 2.9 high.
pub const WINDOW: Opening = Opening { wide: 1.30, high: 2.90, spring: 2.08 };

/// The same with a flat top, to stand over one another in the lights of a large window.
pub const PANEL: Opening = Opening { spring: 2.90, ..WINDOW };

/// Lights a scene for a window with `per` dots to the metre, `per` even.
#[must_use]
pub fn light(s: &Scene, o: &Opening, per: f32) -> View {
    let [_, low, wide, tall] = o.picture();
    let dots = |m: f32| (m * per / 2.0).round() as usize * 2;
    let eye = Eye { at: s.at, from: vec3(0.0, 0.03, 1.0), far: 9.0, high: s.high, size: [dots(wide + 0.03), dots(tall + 0.03)] };
    let lamp = Light { lamp: s.lamp, key: 0.86, sky: 0.36, glow: s.glow };
    let picture = look(&s.things, &eye, &lamp);
    // round it goes black stone, until the frame is set
    let size = [dots(o.wide), dots(o.high)];
    if eye.size[0] == 0 || eye.size[1] == 0 || size[0] < eye.size[0] || size[1] < eye.size[1] {
        return View { size, dots: vec![Dot::NONE; size[0].saturating_mul(size[1])] };
    }
    let mut dots_ = vec![Dot::NONE; size[0] * size[1]];
    let from = [(size[0] - eye.size[0]) / 2, size[1].saturating_sub(dots(low - 0.015) + eye.size[1])];
    for (y, row) in picture.dots.chunks(eye.size[0]).enumerate() {
        let q = (y + from[1]) * size[0] + from[0];
        dots_[q..q + row.len()].copy_from_slice(row);
    }
    View { size, dots: dots_ }
}

/// Sets a lit picture in its frame.
pub fn set(v: &mut View, o: &Opening, number: usize) {
    lay(v, o, &frame(o, number, NAMES[number]));
}

/// A panel without a picture: the medallions `3 * page` and the next two, one over the other, see
/// [`medallion`].
#[must_use]
pub fn field(o: &Opening, per: f32, page: usize) -> View {
    let wide = (o.wide * per / 2.0).round() as usize * 2;
    let third = (o.high / 3.0 * per / 2.0).round() as usize * 2;
    let small = Opening { wide: o.wide, high: o.high / 3.0, spring: o.high / 3.0 };
    let mut all = View { size: [wide, third * 3], dots: Vec::with_capacity(wide * third * 3) };
    for k in [2, 1, 0] {
        let mut v = View { size: [wide, third], dots: vec![Dot::NONE; wide * third] };
        lay(&mut v, &small, &medallion(&small, (page * 3 + k) % MEDALLIONS));
        all.dots.extend(v.dots);
    }
    all
}

fn lay(v: &mut View, o: &Opening, things: &[Thing]) {
    if v.size[0] == 0 || v.size[1] == 0 || !o.high.is_finite() || o.high <= 0.0 {
        return;
    }
    let eye = Eye { at: vec3(0.0, o.high * 0.5, 0.0), from: Vec3::Z, far: 1000.0, high: o.high, size: v.size };
    let f = look(things, &eye, &Light { lamp: vec3(-0.7, 0.75, 0.6), key: 0.85, sky: 0.45, glow: None });
    let per = v.size[1] as f32 / o.high;
    for (i, (d, f)) in v.dots.iter_mut().zip(f.dots).enumerate() {
        let p = vec2(((i % v.size[0]) as f32 + 0.5) / per - o.wide * 0.5, o.high - ((i / v.size[0]) as f32 + 0.5) / per);
        if o.inside(p) < 0.0 {
            *d = Dot::NONE;
        } else if f.piece > 0 {
            *d = Dot { depth: 1.0 + (f.depth - 1000.0), ..f };
        }
    }
}

/// Hands a lit window to the glass painter. `high` is its height in metres.
#[must_use]
pub fn cartoon(v: &View, high: f32) -> Cartoon {
    let step = if v.size[1] == 0 { 0.0 } else { high / v.size[1] as f32 };
    let marks = v
        .dots
        .iter()
        .map(|d| Mark {
            light: match d.stuff {
                stuff::HALO => 0.95,
                // painters never leave a face in the dark
                stuff::FLESH | stuff::HAIR => {
                    let l = d.light * 0.78 + 0.22 * (0.35 + 0.65 * d.face.z.max(0.0)) * d.open.max(0.3);
                    // nor do they let the light wash it out
                    if l > 0.5 { 0.5 + 0.50 * (1.0 - ((0.5 - l) / 0.5).exp()) } else { l }
                }
                _ => d.light,
            },
            open: if d.stuff == stuff::HALO { 1.0 } else { d.open },
            tint: d.tint.to_array(),
            face: d.face.to_array(),
            depth: d.depth.min(50.0),
            pane: d.piece,
            on: d.on.to_array(),
        })
        .collect();
    let n = (high / 0.48).round();
    Cartoon { size: v.size, marks, glass: glasses(), step, bars: (1..n as usize).map(|i| i as f32 * high / n).collect(), lead: 0.0065 }
}

/// The iron bars of a window that stands alone, moved together by up to a hand's breadth so that
/// they cross as few faces as they can. In a wall of lights they stay in line, see [`cartoon`].
#[must_use]
pub fn clear_bars(v: &View, high: f32, bars: &[f32]) -> Vec<f32> {
    if v.size[0] == 0 || v.size[1] == 0 || v.dots.len() < v.size[0].saturating_mul(v.size[1]) || !high.is_finite() || high <= 0.0 {
        return bars.to_vec();
    }
    // a face is flesh next to hair, on squares of two centimetres
    let cell = (0.02 * v.size[1] as f32 / high).round().max(1.0) as usize;
    let [wide, tall] = v.size.map(|n| n / cell);
    let is = |x: usize, y: usize, stuff: u8| v.dots[(y * cell + cell / 2) * v.size[0] + x * cell + cell / 2].stuff == stuff;
    let rows: Vec<f32> = (0..tall)
        .map(|y| {
            let face = |x: &usize| is(*x, y, stuff::FLESH) && (y.saturating_sub(4)..(y + 5).min(tall)).any(|j| (x.saturating_sub(4)..(x + 5).min(wide)).any(|i| is(i, j, stuff::HAIR)));
            (0..wide).filter(face).count() as f32
        })
        .collect();
    let faces = |bar: f32| -> f32 {
        let y = (high - bar) / high * v.size[1] as f32 / cell as f32;
        rows.iter().enumerate().map(|(j, n)| n * (1.6 - (j as f32 + 0.5 - y).abs()).clamp(0.0, 1.0)).sum()
    };
    let cost = |by: f32| bars.iter().map(|b| faces(b + by)).sum::<f32>() + by.abs() * 12.0;
    let by = (-12..=12).map(|i| i as f32 * 0.01).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(0.0);
    bars.iter().map(|b| b + by).collect()
}
