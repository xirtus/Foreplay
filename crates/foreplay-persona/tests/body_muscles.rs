// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Single muscles grow by themselves, on one side if asked, and tone changes
//! the relief without the size.

use foreplay_people::{Muscle, Person, PersonRecipe, PoseSpec};
use foreplay_persona::people_bridge::defined_person;

fn man() -> PersonRecipe {
    PersonRecipe {
        variety: 0.0,
        ..PersonRecipe::man(3, 1.78, 78.0)
    }
}

fn skin(p: &Person) -> Vec<[f32; 3]> {
    p.pose(&PoseSpec::rest()).expect("rest")
}

fn moved(a: &[[f32; 3]], b: &[[f32; 3]]) -> Vec<f32> {
    a.iter()
        .zip(b)
        .map(|(p, q)| {
            p.iter()
                .zip(q)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt()
        })
        .collect()
}

#[test]
fn each_muscle_grows_alone_and_by_side() {
    let base = skin(&defined_person(&man(), None).expect("person"));
    for m in Muscle::ALL {
        let mut r = man();
        r.layers.set_muscle_side(m, 0, 2.0);
        let v = skin(&defined_person(&r, None).expect("person"));
        let d = moved(&base, &v);
        let most = d.iter().copied().fold(0.0, f32::max);
        assert!(
            (0.001..0.045).contains(&most),
            "{m:?} moved the skin {most} m"
        );
        let far = d.iter().filter(|&&x| x > 0.003).count();
        assert!(far < d.len() / 5, "{m:?} moved {far} of {} points", d.len());
        // The other side stays, apart from muscles that meet in the middle.
        let other = base
            .iter()
            .zip(&d)
            .filter(|(p, _)| p[0] < -0.06)
            .map(|(_, &x)| x)
            .fold(0.0, f32::max);
        assert!(other < 0.004, "{m:?} moved the other side {other} m");
    }
}

#[test]
fn tone_changes_relief_not_size() {
    let of = |tone: f32| {
        let mut r = man();
        r.layers.tone = tone;
        defined_person(&r, None).expect("person")
    };
    let (smooth, cut) = (of(0.0), of(2.0));
    assert!(
        moved(&skin(&smooth), &skin(&cut))
            .iter()
            .any(|&x| x > 0.003)
    );
    assert!((smooth.mass_kg - cut.mass_kg).abs() < 1.5);
}
