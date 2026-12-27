//! Hunts on the savanna: who gets whom, how often, after how far, and which one of the herd.
use bevy_math::Vec2;
use foreplay_eris::living::World;
use foreplay_eris::living::chase::born;
use foreplay_eris::living::land::{Land, PlaceKind, Spot};
use foreplay_eris::living::life::{DAY, Soul, Species, hour};
use foreplay_eris::living::nature::YEAR;
use foreplay_eris::living::story::What;
use foreplay_eris::living::web::SAVANNA;
use std::collections::BTreeMap;

fn savanna(seed: u64) -> World {
    let mut spots = Vec::new();
    let mut add = |kind, name, x: f32, y: f32| {
        spots.push(Spot {
            kind,
            name,
            pos: Vec2::new(x, y),
            size: 40.0,
        });
    };
    for i in 0..4 {
        let x = i as f32 * 1000.0;
        add(PlaceKind::Woods, "the spruces", x, 0.0);
        add(PlaceKind::Woods, "the birches", x + 400.0, 900.0);
        add(PlaceKind::Woods, "the old wood", x + 200.0, 2600.0);
        add(PlaceKind::Meadow, "the clearing", x + 500.0, 300.0);
        add(PlaceKind::Meadow, "the burn", x + 100.0, 1800.0);
        add(PlaceKind::Meadow, "the river flat", x + 600.0, 2200.0);
    }
    add(PlaceKind::Waterhole, "the beaver pond", 900.0, 1300.0);
    add(PlaceKind::Waterhole, "the creek", 2600.0, 1200.0);
    add(PlaceKind::Ridge, "the crag", 1500.0, 3200.0);
    add(PlaceKind::Ridge, "the scree", 3300.0, 3100.0);
    World::inhabit(Land::country("the savanna", &spots), &SAVANNA, 16.0, seed)
}

/// Two years on four savannas. The slowest are taken more often than the others, and nobody
/// drew lots for it.
#[test]
fn the_hunters_get_the_slow_ones() {
    // Kills, tries, metres.
    let mut all: BTreeMap<(usize, usize), [f32; 3]> = BTreeMap::new();
    let (mut taken, mut others) = (Vec::new(), Vec::new());
    // Kills from 8 to 16, and all.
    let mut by_day: BTreeMap<usize, [f32; 2]> = BTreeMap::new();
    for seed in 1..=4 {
        let mut w = savanna(seed);
        w.advance(2 * YEAR * DAY);
        let animal = |id| match w.beings[id as usize].soul {
            Soul::Animal(s) => Some(s),
            Soul::Person(_) => None,
        };
        for e in &w.book.events {
            let (hunter, prey) = match (e.what, e.other) {
                (What::Killed, Some(o)) => (e.who, o),
                (What::Escaped, Some(o)) => (o, e.who),
                _ => continue,
            };
            let (Some(h), Some(p)) = (animal(hunter), animal(prey)) else {
                continue;
            };
            let n = all.entry((h as usize, p as usize)).or_default();
            n[1] += 1.0;
            n[2] += e.n as f32;
            if e.what == What::Killed {
                n[0] += 1.0;
                let d = by_day.entry(h as usize).or_default();
                d[0] += f32::from(u8::from((8.0..16.0).contains(&hour(e.when))));
                d[1] += 1.0;
                if p.nature().herd > 1 {
                    taken.push(born(prey));
                }
            }
        }
        others.extend(
            (0..w.beings.len() as u32)
                .filter(|&i| animal(i).is_some_and(|s| s.nature().herd > 1))
                .map(born),
        );
    }
    for (&(h, p), &[kills, tries, metres]) in &all {
        println!(
            "{:?} after {:?}: {kills} of {tries} ({:.0} %), {:.0} m",
            Species::ALL[h],
            Species::ALL[p],
            100.0 * kills / tries,
            metres / tries
        );
    }
    for (&h, d) in &by_day {
        println!(
            "{:?}: {:.0} % of {} kills between 8 and 16",
            Species::ALL[h],
            100.0 * d[0] / d[1],
            d[1]
        );
    }
    let share = |h: Species| by_day.get(&(h as usize)).map_or(0.0, |d| d[0] / d[1]);
    // Measured 0.70 for cheetahs, 0.16 for hyenas (PMC5215178).
    assert!(share(Species::Cheetah) > 0.45 && (0.05..0.4).contains(&share(Species::Hyena)));
    let far = |h: Species, p: Species| all[&(h as usize, p as usize)];
    // Measured: 139 m in the middle for cheetahs, kilometres for hyenas; a third to a half of a
    // cheetah's hunts on small prey work out.
    let [kills, tries, metres] = far(Species::Cheetah, Species::Gazelle);
    assert!((70.0..200.0).contains(&(metres / tries)) && (0.25..0.5).contains(&(kills / tries)));
    let [_, tries, metres] = far(Species::Hyena, Species::Wildebeest);
    assert!(metres / tries > 500.0);
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    println!(
        "born this fit: {:.3} those taken ({}), {:.3} all",
        mean(&taken),
        taken.len(),
        mean(&others)
    );
    assert!(taken.len() > 40 && mean(&taken) < mean(&others) - 0.01);
}
