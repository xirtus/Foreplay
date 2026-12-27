// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Every body slider moves its own measurement and leaves the others alone.
//! The breasts lie on the chest, so their two sliders move the chest's depth.

use foreplay_people::{BodyArea, Person, PersonRecipe};

fn bodies() -> [PersonRecipe; 4] {
    let plain = |r: PersonRecipe| PersonRecipe { variety: 0.0, ..r };
    [
        plain(PersonRecipe::woman(3, 1.60, 50.0)),
        plain(PersonRecipe::woman(3, 1.70, 95.0)),
        plain(PersonRecipe::man(3, 1.85, 72.0)),
        plain(PersonRecipe::man(3, 1.76, 110.0)),
    ]
}

#[test]
fn a_slider_moves_only_its_own_measurement() {
    let worst = |recipe: PersonRecipe| {
        let mut worst = (0.0, String::new());
        let k = recipe.height_m / 1.727;
        let before = Person::new(&recipe).unwrap().tape;
        let breasts = [BodyArea::Bust, BodyArea::BustLift];
        for area in BodyArea::ALL {
            if breasts.contains(&area) {
                continue;
            }
            for amount in [-2.0, 2.0] {
                // These stop where the skin would sink into the ribs.
                if amount < 0.0 && area == BodyArea::Chest {
                    continue;
                }
                let mut r = recipe;
                r.body.set(area, amount);
                let after = Person::new(&r).unwrap().tape;
                for a in BodyArea::ALL {
                    if breasts.contains(&a) {
                        continue;
                    }
                    let want = if a == area {
                        amount * a.step_cm() * k
                    } else {
                        0.0
                    };
                    let off = (after.cm(a) - before.cm(a) - want).abs();
                    if off > worst.0 {
                        worst = (off, format!("{area:?} {amount}: {a:?} off by {off} cm"));
                    }
                }
            }
        }
        worst
    };
    std::thread::scope(|s| {
        for t in bodies().map(|r| s.spawn(move || worst(r))) {
            let (off, what) = t.join().unwrap();
            println!("worst: {what}");
            // The measured average and the breasts under the sliders bend the
            // tape a little.
            assert!(off < 0.3, "{what}");
        }
    });
}

/// The seat of an ordinary man is round, not a wide flat slab, and no deeper
/// than on 80% of the men of his size in the ANSUR II survey.
#[test]
fn a_mans_seat_is_round_and_of_a_real_depth() {
    let recipe = PersonRecipe {
        variety: 0.0,
        ..PersonRecipe::man(1, 1.79, 77.0)
    };
    let person = Person::new(&recipe).unwrap();
    let skin = &person.body.rest_positions;
    let floor = skin.iter().fold(f32::MAX, |m, p| m.min(p[1]));
    let seat = |p: &&[f32; 3]| (0.84..0.98).contains(&(p[1] - floor)) && p[0].abs() < 0.2;
    let back = skin
        .iter()
        .filter(seat)
        .min_by(|a, b| a[2].total_cmp(&b[2]))
        .unwrap();
    let level = |p: &&[f32; 3]| (p[1] - back[1]).abs() < 0.008 && p[0].abs() < 0.2;
    let front = skin.iter().filter(level).fold(f32::MIN, |m, p| m.max(p[2]));
    let depth = 100.0 * (front - back[2]);
    println!("{depth} cm deep");
    assert!((21.2..24.3).contains(&depth), "{depth} cm deep");
    let side = skin
        .iter()
        .filter(level)
        .filter(|p| (0.11..0.13).contains(&p[0].abs()))
        .fold(f32::MAX, |m, p| m.min(p[2]));
    let falls = 100.0 * (side - back[2]);
    println!("falls {falls} cm");
    assert!(falls > 2.0, "only {falls} cm rounder toward the side");
}
