// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Finds real head shapes with ideal proportions and prints their numbers for
//! the "genny" cast (`src/face_ideal_cast.rs`), then measures the finished cast.
//!
//! `cargo run --release -p foreplay-persona --example ideal_faces`

use bevy_math::Vec3;
use foreplay_people::ScanFaces;
use foreplay_people::basis::Basis;
use foreplay_persona::face_cast::{all_cast, cast_person};
use foreplay_persona::face_ideal::{FaceSizes, IDEAL_MAN, IDEAL_WOMAN, SIZE_NAMES, ideal_face, rarity};

/// Who to start from: name, seed, sex, how much each group of scans counts
/// (Middle Eastern, Asian, white, black), own variety, body mass index, and how
/// much of what sets their own sizes apart from the ideal stays. Averages are
/// mild, so the last number leans further toward the groups (1 = not).
type Start = (&'static str, u64, f32, [f32; 4], f32, f32, f32, f32);

const PEOPLE: [Start; 18] = [
    ("Thalia", 11, 0.0, [0.3, 0.0, 1.0, 0.0], 0.8, 18.5, 0.12, 1.0),
    ("Selene", 23, 0.0, [0.3, 1.0, 0.3, 0.0], 0.8, 18.5, 0.12, 1.0),
    ("Imani", 5, 0.0, [0.2, 0.0, 0.2, 1.0], 0.8, 18.5, 0.12, 1.0),
    ("Leander", 7, 1.0, [0.4, 0.0, 1.0, 0.0], 0.8, 20.5, 0.12, 1.0),
    ("Cyrus", 31, 1.0, [1.0, 0.0, 0.4, 0.0], 0.8, 20.5, 0.12, 1.0),
    ("Kenji", 14, 1.0, [0.1, 1.0, 0.3, 0.0], 0.8, 20.5, 0.12, 1.0),
    ("Noor", 41, 0.0, [1.0, 0.0, 0.0, 0.0], 1.0, 18.5, 0.3, 1.6),
    ("Zuri", 52, 0.0, [0.0, 0.0, 0.0, 1.0], 1.0, 18.5, 0.45, 1.6),
    ("Hana", 63, 0.0, [0.0, 1.0, 0.0, 0.0], 1.0, 18.5, 0.45, 1.6),
    ("Signe", 74, 0.0, [0.0, 0.0, 1.0, 0.0], 1.0, 18.0, 0.3, 1.6),
    ("Paloma", 85, 0.0, [0.6, 0.1, 0.4, 0.5], 1.0, 19.5, 0.3, 1.6),
    ("Vesna", 96, 0.0, [0.2, 0.0, 1.0, 0.0], 1.0, 20.0, 0.3, 1.6),
    ("Tunde", 17, 1.0, [0.0, 0.0, 0.0, 1.0], 1.0, 21.0, 0.4, 1.6),
    ("Mateo", 28, 1.0, [0.7, 0.3, 0.4, 0.2], 1.0, 20.5, 0.3, 1.6),
    ("Soren", 39, 1.0, [0.0, 0.0, 1.0, 0.0], 1.0, 21.0, 0.3, 1.6),
    ("Arjun", 50, 1.0, [1.0, 0.6, 0.0, 0.2], 1.0, 20.5, 0.3, 1.6),
    ("Haru", 61, 1.0, [0.0, 1.0, 0.0, 0.0], 1.0, 20.0, 0.45, 1.6),
    ("Viggo", 72, 1.0, [0.2, 0.0, 1.0, 0.0], 1.0, 21.5, 0.3, 1.6),
];

fn main() {
    let (b, scan) = (Basis::builtin(), ScanFaces::builtin());
    let mean_cm: Vec<Vec3> = b.base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
    let line = |name: &str, s: &FaceSizes| {
        println!("// {name:15}{}", s.0.iter().map(|v| format!("{v:7.1}")).collect::<String>());
    };
    println!("// {}", SIZE_NAMES.join(", "));
    line("ideal woman", &IDEAL_WOMAN);
    line("ideal man", &IDEAL_MAN);
    let skin = |face: &[f32]| {
        let mut v = b.base.clone();
        scan.add_into(&mut v, face, 1.0);
        v.into_iter().map(Vec3::from).collect::<Vec<Vec3>>()
    };
    line("average woman", &FaceSizes::of(&mean_cm, &skin(&scan.average(0.0, [1.0; 4]))));
    line("average man", &FaceSizes::of(&mean_cm, &skin(&scan.average(1.0, [1.0; 4]))));
    for (name, seed, sex, groups, variety, bmi, apart, lean) in PEOPLE {
        let mut start = scan.average(sex, groups);
        for (s, all) in start.iter_mut().zip(scan.average(sex, [1.0; 4])) {
            *s += (lean - 1.0) * (*s - all);
        }
        scan.set_weight(&mut start, bmi);
        scan.vary(&mut start, seed, variety);
        let own = FaceSizes::of(&mean_cm, &skin(&start));
        let ideal = if sex > 0.5 { IDEAL_MAN } else { IDEAL_WOMAN };
        let c = ideal_face(&start, &ideal.toward(own, apart));
        line(name, &FaceSizes::of(&mean_cm, &skin(&c)));
        println!("// {name}: {:.2} as unusual as a real person", rarity(&c, sex));
        println!("{}", c.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(", "));
    }
    println!("// the cast");
    for c in all_cast() {
        let p = cast_person(c).expect("cast");
        // Back from our head size to the scans'.
        let k = if c.man { 1.0 / 1.03 } else { 1.0 / 1.055 };
        let skin: Vec<Vec3> = p.body.rest_positions.iter().map(|&q| Vec3::from(q) * k).collect();
        line(c.name, &FaceSizes::of(&mean_cm, &skin));
    }
}
