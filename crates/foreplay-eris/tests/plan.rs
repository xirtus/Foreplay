//! A map made by somebody else becomes quarters that live.

use bevy_math::Vec2;
use foreplay_eris::living::{
    city::City,
    land::PlaceKind,
    life::*,
    plan::{Lot, Plan, Way, Wild},
};

/// Winding streets with nothing but houses and one bar, a lane that leads nowhere,
/// and a lake.
fn map(side: usize) -> Plan {
    let mut p = Plan {
        districts: vec![("Hillside".into(), 1.4), ("Harbour".into(), 0.8)],
        ..Plan::default()
    };
    let at = |x: usize, y: usize| Vec2::new(x as f32 * 110.0, y as f32 * 90.0);
    for y in 0..side {
        for x in 0..side {
            let n = p.junctions.len() as u32;
            p.junctions.push(at(x, y));
            let district = u16::from(x * 2 >= side);
            let ways = [
                (x + 1 < side, n + 1, Vec2::X * 110.0),
                (y + 1 < side, n + side as u32, Vec2::Y * 90.0),
            ];
            for (_, to, along) in ways.into_iter().filter(|w| w.0) {
                let a = at(x, y);
                let bend = a + along * 0.5 + along.perp() * 0.08;
                p.ways.push(Way {
                    ends: [n, to],
                    line: vec![a, bend, a + along],
                    limit: 11.0,
                    width: 10.0,
                });
                for (i, (s, off)) in [(0.3, 15.0), (0.3, -15.0), (0.7, 15.0), (0.7, -15.0)]
                    .into_iter()
                    .enumerate()
                {
                    p.lots.push(Lot {
                        name: format!("house {}", p.lots.len()),
                        kind: if p.lots.len() == 40 {
                            PlaceKind::Bar
                        } else {
                            PlaceKind::Home
                        },
                        at: a + along * s + along.perp().normalize() * off,
                        district,
                        spaces: if i == 0 && x == 0 { 4 } else { 1 },
                    });
                }
            }
        }
    }
    // A road on its own, and a path.
    let n = p.junctions.len() as u32;
    p.junctions
        .extend([Vec2::new(-200.0, -200.0), Vec2::new(-150.0, -200.0)]);
    p.ways.push(Way {
        ends: [n, n + 1],
        line: vec![],
        limit: 11.0,
        width: 10.0,
    });
    p.ways.push(Way {
        ends: [0, n],
        line: vec![],
        limit: 0.0,
        width: 10.0,
    });
    p.wilds.push(Wild {
        name: "the lake".into(),
        kind: PlaceKind::Waterhole,
        at: Vec2::new(-300.0, 200.0),
        size: 80.0,
    });
    p
}

#[test]
fn a_map_becomes_quarters_with_all_they_need() {
    let plan = map(10);
    let cuts = plan.cut(100);
    let mut seen = vec![0; plan.lots.len()];
    for c in &cuts {
        let homes = c.land.in_town(0, PlaceKind::Home).count();
        assert!((40..170).contains(&homes), "{homes} homes");
        for k in [
            PlaceKind::Grocery,
            PlaceKind::Diner,
            PlaceKind::Chapel,
            PlaceKind::Mill,
            PlaceKind::Clinic,
            PlaceKind::Police,
            PlaceKind::Bar,
            PlaceKind::Garage,
        ] {
            assert!(c.land.in_town(0, k).count() > 0, "no {k:?}");
        }
        let mut last = None;
        for (i, lot) in c.places.iter().enumerate() {
            if *lot != last || lot.is_none() {
                if let Some(l) = lot {
                    seen[*l as usize] += 1;
                    assert_eq!(c.land.places[i].pos, plan.lots[*l as usize].at);
                }
                last = *lot;
            }
        }
    }
    assert!(
        seen.iter().all(|&n| n == 1),
        "every building is in one quarter"
    );
    // Everybody can get everywhere in their quarter.
    for mut c in cuts {
        let n = c.land.places.len() as u32;
        for b in (1..n).step_by(3) {
            assert!(!c.land.route(0, b).is_empty(), "no way from 0 to {b}");
        }
    }
}

#[test]
fn people_live_on_a_map_of_their_own() {
    let mut c = City::on(3, &map(10).cut(100));
    let (people, money) = (c.people(), c.all_money());
    c.advance(30 * DAY);
    println!(
        "{} quarters, {people} people, then {}",
        c.quarters.len(),
        c.people()
    );
    assert!(c.people() * 10 > people * 9);
    assert_eq!(c.all_money(), money);
    for i in 0..c.quarters.len() {
        let w = c.read(i);
        let (t, r) = (w.tally, c.quarters[i].report);
        println!("{} {r:?} {t:?}", c.quarters[i].name);
        assert!(t.meals as usize > 20 * r.people as usize, "they eat");
        assert!(r.idle * 2 < r.people, "they work");
    }
}
