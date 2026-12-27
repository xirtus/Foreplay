// SPDX-License-Identifier: MPL-2.0
//! Animals, standing, perched, swimming or on the wing.

use std::sync::{Arc, Mutex};

use super::{Stock, card, chance, levels, painted};
use bevy_math::Vec3;
use foreplay_bouquet::{Family, Grown, Habits, Lod, Matter, Part, Setting, Shelf, Skin, grain};
use foreplay_fauna::{Act, Body, Creature, Plan};

#[derive(Clone, Copy)]
enum Grows {
    Walks(fn(u64) -> Plan),
    Lives(fn(u64) -> Creature),
}

#[derive(Clone, Copy, PartialEq)]
enum Home {
    Land,
    Shore,
    /// On the ground, or flying over it.
    Air,
    /// Under water.
    Sea,
}

struct Beast {
    id: &'static str,
    name: &'static str,
    words: &'static str,
    /// Usual distance to the next one.
    apart: f32,
    home: Home,
    from: Grows,
}

const fn beast(id: &'static str, name: &'static str, words: &'static str, apart: f32, home: Home, from: Grows) -> Beast {
    Beast { id, name, words, apart, home, from }
}

const DOES: &[(&str, &str)] = &[("rest", "Resting"), ("go", "Moving")];
const FLIES: &[(&str, &str)] = &[("rest", "Sitting"), ("glide", "Gliding"), ("rush", "Flying")];

pub fn put(shelf: &mut Shelf) {
    use Grows::{Lives, Walks};
    for b in [
        beast("deer", "Deer", "doe forest", 6.0, Home::Land, Walks(Plan::deer)),
        beast("buck", "Buck", "deer stag antlers forest", 9.0, Home::Land, Walks(Plan::buck)),
        beast("wolf", "Wolf", "pack forest dog", 5.0, Home::Land, Walks(Plan::wolf)),
        beast("bear", "Bear", "forest brown grizzly", 14.0, Home::Land, Walks(Plan::bear)),
        beast("lynx", "Lynx", "cat forest", 12.0, Home::Land, Walks(Plan::lynx)),
        beast("mountain_lion", "Mountain lion", "puma cougar cat forest", 14.0, Home::Land, Walks(Plan::puma)),
        beast("bobcat", "Bobcat", "cat lynx forest", 8.0, Home::Land, Walks(Plan::bobcat)),
        beast("lion", "Lion", "cat mane savanna", 9.0, Home::Land, Walks(Plan::lion)),
        beast("lioness", "Lioness", "cat lion savanna", 6.0, Home::Land, Walks(Plan::lioness)),
        beast("tiger", "Tiger", "cat stripes jungle", 14.0, Home::Land, Walks(Plan::tiger)),
        beast("white_tiger", "White tiger", "cat stripes blue eyes", 14.0, Home::Land, Walks(Plan::white_tiger)),
        beast("leopard", "Leopard", "cat spots savanna", 12.0, Home::Land, Walks(Plan::leopard)),
        beast("hyena", "Spotted hyena", "savanna scavenger pack", 10.0, Home::Land, Walks(Plan::hyena)),
        beast("zebra", "Zebra", "horse stripes savanna", 4.0, Home::Land, Walks(Plan::zebra)),
        beast("raccoon", "Raccoon", "forest night", 5.0, Home::Land, Walks(Plan::raccoon)),
        beast("horse", "Horse", "farm riding pony", 6.0, Home::Land, Walks(Plan::horse)),
        beast("cow", "Cow", "farm cattle milk", 5.0, Home::Land, Walks(Plan::cow)),
        beast("pig", "Pig", "farm sow", 3.0, Home::Land, Walks(Plan::pig)),
        beast("boar", "Wild boar", "forest pig tusks", 5.0, Home::Land, Walks(Plan::boar)),
        beast("bison", "American bison", "buffalo prairie herd", 7.0, Home::Land, Walks(Plan::bison)),
        beast("buffalo", "African buffalo", "savanna herd horns", 7.0, Home::Land, Walks(Plan::buffalo)),
        beast("gazelle", "Gazelle", "savanna antelope thomson herd", 2.5, Home::Land, Walks(Plan::gazelle)),
        beast("elephant", "African elephant", "savanna bull tusks trunk herd", 12.0, Home::Land, Walks(Plan::elephant)),
        beast("giraffe", "Masai giraffe", "savanna tall neck spots browser", 14.0, Home::Land, Walks(Plan::giraffe)),
        beast("wildebeest", "Wildebeest", "savanna gnu herd horns antelope", 6.0, Home::Land, Walks(Plan::wildebeest)),
        beast("camel", "Camel", "desert", 7.0, Home::Land, Walks(Plan::camel)),
        beast("mouse", "Mouse", "tiny", 0.6, Home::Land, Walks(Plan::mouse)),
        beast("flamingo", "Flamingo", "bird pink water", 1.2, Home::Shore, Lives(Creature::flamingo)),
        beast("sea_lion", "Sea lion", "seal beach", 3.0, Home::Shore, Lives(Creature::sea_lion)),
        beast("condor", "Condor", "bird vulture", 6.0, Home::Air, Lives(Creature::condor)),
        beast("macaw", "Macaw", "bird parrot jungle", 1.5, Home::Air, Lives(Creature::macaw)),
        beast("toucan", "Toucan", "bird jungle", 1.5, Home::Air, Lives(Creature::toucan)),
        beast("hummingbird", "Hummingbird", "bird tiny", 0.5, Home::Air, Lives(Creature::hummingbird)),
        beast("monarch", "Monarch butterfly", "insect", 0.4, Home::Air, Lives(Creature::monarch)),
        beast("morpho", "Blue morpho butterfly", "insect", 0.5, Home::Air, Lives(Creature::blue_morpho)),
        beast("garibaldi", "Garibaldi", "fish orange reef", 0.8, Home::Sea, Lives(Creature::garibaldi)),
        beast("leopard_shark", "Leopard shark", "fish", 3.0, Home::Sea, Lives(Creature::leopard_shark)),
        beast("bat_ray", "Bat ray", "fish manta", 3.0, Home::Sea, Lives(Creature::bat_ray)),
        beast("moon_jelly", "Moon jelly", "jellyfish", 0.9, Home::Sea, Lives(Creature::moon_jelly)),
    ] {
        shelf.add(animal(b));
    }
}

fn animal(b: Beast) -> Stock {
    let (apart, home, from) = (b.apart, b.home, b.from);
    let mut settings = vec![
        Setting::dial("size", "Size", "from a baby to a giant", [0.3, 4.0], 1.0, "×").front(),
        Setting::colour("coat", "Colour", "any colour; its pattern stays"),
    ];
    match home {
        Home::Air => {
            settings.push(Setting::choice("act", "Doing", "what it is doing", FLIES, "rest").front());
            settings.push(Setting::dial("up", "Flying height", "how high above the ground it flies", [0.2, 60.0], (apart * 2.0).clamp(0.5, 25.0), "m"));
        }
        Home::Sea => {
            settings.push(Setting::dial("up", "Swimming height", "from the bottom to the surface", [0.05, 0.95], 0.5, "").front());
        }
        Home::Shore => settings.push(Setting::choice("act", "Doing", "what it is doing", DOES, "rest").front()),
        Home::Land => {}
    }
    let kept = Kept::default();
    Stock {
        card: card(format!("animal.{}", b.id), b.name, Family::Animals, b.words),
        settings,
        habits: Box::new(move |s, of| {
            let k = s.number(of, "size");
            Habits {
                on: if home == Home::Land { &[Matter::Soil, Matter::Sand, Matter::Gravel, Matter::Snow, Matter::Way] } else { &[] },
                slope: [0.0, if home == Home::Land { 24.0 } else { 60.0 }],
                depth: match home {
                    Home::Land | Home::Air => [f32::NEG_INFINITY, 0.0],
                    Home::Shore => [-1.2, 0.25],
                    Home::Sea => [0.6 * k.max(0.4), 60.0],
                },
                spacing: apart * k,
                size: [0.9, 1.1],
                tilt: if apart < 1.0 { 0.6 } else { 0.0 },
                clump: 0.6,
                variants: 3,
                rank: 200,
                fits_water: (home == Home::Sea).then_some(0.75),
                ..Habits::default()
            }
        }),
        grow: Box::new(move |ask, of| {
            // growing one takes seconds, and its size and colour do not change its body
            let kept: &Kept = &kept;
            let size = ask.settings.number(of, "size");
            let act = if of.iter().any(|s| s.key == "act") { ask.settings.choice(of, "act") } else { String::new() };
            let lift = match home {
                Home::Sea => ask.water_m.unwrap_or(1.0) * ask.settings.number(of, "up"),
                Home::Air if act != "rest" => ask.settings.number(of, "up"),
                _ => 0.0,
            };
            let time = chance(1, ask.seed) * 9.0;
            // detail by how large it is, so a mouse gets as much care as a horse
            let cell = |reach: f32| reach / if ask.draft { 45.0 } else { 105.0 };
            let grow = || -> (Body, Vec<(Vec3, Vec3)>) { match from {
                Grows::Walks(f) => {
                    let b = f(ask.seed).grow(cell(apart.min(8.0) * 0.28));
                    let at = b.vertices.iter().map(|v| (v.pos, v.normal)).collect();
                    (b, at)
                }
                Grows::Lives(f) => {
                    let c = f(ask.seed);
                    let does = match (home, act.as_str()) {
                        (Home::Sea, _) | (_, "go") => Act::Go,
                        (_, "glide") => Act::Glide,
                        (_, "rush") => Act::Rush,
                        _ => Act::Rest,
                    };
                    let b = c.grow(cell(apart.min(6.0) * 0.3));
                    let at = b.posed(&c.pose(does, time)).iter().map(|v| (v.0, v.1)).collect();
                    (b, at)
                }
            } };
            let grown = kept.get((ask.seed, ask.draft, act.clone()), grow);
            let (body, at) = &*grown;
            let low = at.iter().map(|v| v.0.y).fold(f32::MAX, f32::min);
            let reach = at.iter().map(|v| v.0.length()).fold(0.01, f32::max);
            // who stands has its soles on the ground; who flies or swims hangs above it
            let up = if lift > 0.0 { lift / size.max(0.01) } else { -low };
            let mut l = Lod::default();
            for (v, (p, n)) in body.vertices.iter().zip(at) {
                l.vertices.push(painted((*p + Vec3::Y * up) * size, *n, v.colour.to_array()));
            }
            l.indices.clone_from(&body.indices);
            let lods = levels(l, reach * size * 0.012, 4, false);
            let mut p = Part::once(lods, Skin { rough: if home == Home::Sea { 0.35 } else { 0.8 }, ..Skin::new(Skin::PAINT, if home == Home::Land { grain::FUR } else { grain::PLAIN }).dyed("coat") });
            p.two_sided = home != Home::Land;
            let wide = at.iter().map(|v| v.0.x.hypot(v.0.z)).fold(0.0, f32::max);
            Ok(Grown::of(vec![p], if lift > 0.0 { 0.0 } else { wide * size * 0.8 }))
        }),
    }
}

/// One grown body and where its points are in its pose.
type Posed = (Body, Vec<(Vec3, Vec3)>);

/// The last few bodies that one animal grew.
#[derive(Default)]
struct Kept(Mutex<Vec<(Which, Arc<Posed>)>>);

/// Seed, draft or finished, and what it is doing.
type Which = (u64, bool, String);

impl Kept {
    fn get(&self, which: Which, grow: impl FnOnce() -> Posed) -> Arc<Posed> {
        let all = || self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, b)) = all().iter().find(|(w, _)| *w == which) {
            return b.clone();
        }
        let b = Arc::new(grow());
        let mut kept = all();
        if kept.len() >= 12 {
            kept.remove(0);
        }
        kept.push((which, b.clone()));
        b
    }
}
