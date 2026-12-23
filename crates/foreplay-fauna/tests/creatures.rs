//! Birds, sea animals, insects and a jelly.
use foreplay_fauna::{Act, Body, Creature};

const ACTS: [Act; 5] = [Act::Rest, Act::Go, Act::Rush, Act::Glide, Act::Hover];

/// Every kind there is, with what a grown one weighs in kilograms.
fn all(seed: u64) -> [(Creature, [f32; 2]); 14] {
    [
        (Creature::condor(seed), [7.0, 14.1]),
        (Creature::flamingo(seed), [2.1, 4.1]),
        (Creature::hummingbird(seed), [0.003, 0.006]),
        (Creature::macaw(seed), [0.9, 1.5]),
        (Creature::toucan(seed), [0.5, 0.86]),
        (Creature::sea_lion(seed), [75.0, 390.0]),
        (Creature::sea_otter(seed), [14.0, 45.0]),
        (Creature::garibaldi(seed), [0.3, 1.4]),
        (Creature::leopard_shark(seed), [5.0, 18.4]),
        (Creature::bat_ray(seed), [9.0, 91.0]),
        (Creature::honey_bee(seed), [0.00008, 0.00016]),
        (Creature::monarch(seed), [0.00025, 0.00075]),
        (Creature::blue_morpho(seed), [0.0003, 0.0012]),
        (Creature::moon_jelly(seed), [0.05, 1.5]),
    ]
}

/// How far the animal reaches from its middle.
fn reach(body: &Body) -> f32 {
    body.vertices.iter().fold(0.0, |m, v| m.max(v.pos.length()))
}

fn sound(name: &str, layer: &str, body: &Body, bones: usize) {
    assert!(!body.indices.is_empty(), "{name}: no {layer}");
    assert_eq!(body.indices.len() % 3, 0);
    let count = body.vertices.len() as u32;
    assert!(body.indices.iter().all(|&i| i < count), "{name}: {layer}");
    for v in &body.vertices {
        assert!(v.pos.is_finite(), "{name}: {layer}");
        let sum: f32 = v.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-3, "{name}: {layer} weights {sum}");
        assert!(v.bones.iter().all(|&b| (b as usize) < bones));
        let long = v.normal.length();
        assert!(
            (long - 1.0).abs() < 1e-2,
            "{name}: {layer} normal {long} at {}",
            v.pos
        );
    }
}

/// Skin, bones, muscles and organs, and every one moves in every act.
#[test]
fn every_creature_is_whole_and_moves() {
    for (c, [low, high]) in all(3) {
        println!("{} {} kg", c.name, c.mass);
        assert!((low..=high).contains(&c.mass), "{} {}", c.name, c.mass);
        let cell = 0.012 * c.size;
        let skin = c.grow(cell);
        let count = c.bones.len();
        sound(c.name, "skin", &skin, count);
        assert_eq!(skin.rest.len(), count);
        assert!(!c.muscles().is_empty(), "{} has no muscles", c.name);
        let far = reach(&skin);
        for act in ACTS {
            for i in 0..7 {
                let pose = c.pose(act, i as f32 * 0.137);
                assert_eq!(pose.joints.len(), count, "{} {act:?}", c.name);
                let moved = skin.posed(&pose);
                for v in &moved {
                    assert!(v.0.is_finite(), "{} {act:?}", c.name);
                }
                let far_now = moved.iter().fold(0.0f32, |m, v| m.max(v.0.length()));
                assert!(
                    far_now < 2.5 * far,
                    "{} flies apart in {act:?}: {far_now} from {far}",
                    c.name
                );
            }
        }
    }
}

/// What is inside stays inside, and weighs less than the whole animal.
#[test]
fn what_is_inside_stays_inside() {
    for (c, _) in all(5) {
        let cell = 0.012 * c.size;
        let skin = c.grow(cell);
        let inside = c.innards(cell);
        sound(c.name, "innards", &inside.body, c.bones.len());
        assert!(inside.organs.len() >= 3, "{}", c.name);
        let kilos: f32 = inside.organs.iter().map(|o| o.litres).sum();
        println!("{}: {kilos} l in {} kg", c.name, c.mass);
        assert!(kilos > 0.0 && kilos < 0.75 * c.mass, "{}", c.name);
        let bones = c.skeleton(cell);
        if c.name != "moon jelly" {
            sound(c.name, "skeleton", &bones, c.bones.len());
        }
        let edge = |b: &Body| {
            b.vertices
                .iter()
                .fold((bevy_math::Vec3::MAX, bevy_math::Vec3::MIN), |(a, b), v| {
                    (a.min(v.pos), b.max(v.pos))
                })
        };
        let (a, b) = edge(&skin);
        let slack = 0.02 * (b - a).max_element();
        for (layer, part) in [("innards", &inside.body), ("skeleton", &bones)] {
            for v in &part.vertices {
                let p = v.pos;
                let in_it = p.cmpge(a - slack).all() && p.cmple(b + slack).all();
                assert!(in_it, "{layer} of the {} at {p}, not {a} to {b}", c.name);
            }
        }
    }
}

/// The same seed grows the same animal.
#[test]
fn a_seed_is_one_animal() {
    for ((a, _), (b, _)) in all(8).into_iter().zip(all(8)) {
        assert_eq!(a.mass, b.mass);
        let cell = 0.03 * a.size;
        let (a, b) = (a.grow(cell), b.grow(cell));
        assert_eq!(a.indices, b.indices);
        assert!(
            a.vertices
                .iter()
                .zip(&b.vertices)
                .all(|(a, b)| a.pos == b.pos)
        );
    }
}
