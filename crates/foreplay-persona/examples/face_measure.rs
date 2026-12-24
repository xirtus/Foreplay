// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How far apart the two sides of our people's faces are, in millimetres, as
//! they are and with [`foreplay_persona::face_sides::natural_sides`] on top.
//!
//! Then the proportions of each cast member against 300 random scanned people
//! of the same sex, in standard deviations: past 2, one in twenty people.
//!
//! `cargo run --release -p foreplay-persona --example face_measure`

use bevy_math::Vec3;
use foreplay_people::basis::{Basis, head_size_offset};
use foreplay_people::{Person, ScanFaces};
use foreplay_persona::face_cast::{all_cast, cast_person};
use foreplay_persona::face_control::{Side, handle_position};
use foreplay_persona::face_sides::{SideDifference, natural_sides};

fn line(name: &str, d: &SideDifference) {
    println!(
        "{name:24} {:5.2}   {:5.2} {:5.2} {:5.2} {:5.2} {:5.2} {:5.2}",
        d.whole, d.forehead, d.eyes, d.nose, d.cheeks, d.mouth, d.jaw
    );
}

/// The 5th, middle and 95th of a hundred.
fn spread(name: &str, mut all: Vec<SideDifference>) {
    all.sort_by(|a, b| a.whole.total_cmp(&b.whole));
    let n = all.len() as f32;
    let mean = |f: fn(&SideDifference) -> f32| all.iter().map(f).sum::<f32>() / n;
    let at = |q: f32| all[(q * (n - 1.0)).round() as usize].whole;
    let average = SideDifference {
        whole: mean(|d| d.whole),
        forehead: mean(|d| d.forehead),
        eyes: mean(|d| d.eyes),
        nose: mean(|d| d.nose),
        cheeks: mean(|d| d.cheeks),
        mouth: mean(|d| d.mouth),
        jaw: mean(|d| d.jaw),
    };
    line(name, &average);
    println!("{:24} {:5.2} to {:.2} for nine in ten", "", at(0.05), at(0.95));
}

const RATIOS: [&str; 10] = [
    "eyes-mouth/eyes-chin", "pupils/cheekbones", "jaw/cheekbones", "chin/jaw", "eye width/pupils",
    "nose/inner eyes", "mouth/nose", "nose length/eyes-chin", "lips/mouth", "brow height/pupils",
];

/// Proportions seen from the front, from the named points of the face.
fn ratios(mean_cm: &[Vec3], skin: &[Vec3]) -> [f32; RATIOS.len()] {
    let at = |n: &str| {
        let [l, r] = [Side::Left, Side::Right].map(|s| handle_position(n, s, mean_cm, skin).expect(n));
        (0.5 * (l.x - r.x).abs(), 0.5 * (l.y + r.y))
    };
    let (inner, outer) = (at("eye_inner"), at("eye_outer"));
    let pupils = inner.0 + outer.0;
    let eyes = 0.5 * (at("eye_upper").1 + at("eye_lower").1);
    let mouth = 0.5 * (at("lip_top").1 + at("lip_bottom").1);
    let down = eyes - at("chin").1;
    let cheeks = 2.0 * at("cheekbone_side").0;
    let jaw = 2.0 * at("jaw_line").0;
    let nose = 2.0 * at("nose_wing").0;
    let wide = 2.0 * at("mouth_corner").0;
    [
        (eyes - mouth) / down,
        pupils / cheeks,
        jaw / cheeks,
        2.0 * at("chin_side").0 / jaw,
        (outer.0 - inner.0) / pupils,
        nose / (2.0 * inner.0),
        wide / nose,
        (eyes - at("nose_base").1) / down,
        (at("lip_top").1 - at("lip_bottom").1) / wide,
        (at("brow_middle").1 - eyes) / pupils,
    ]
}

fn proportions() {
    let b = Basis::builtin();
    let scan = ScanFaces::builtin();
    let mean_cm: Vec<Vec3> = b.base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
    for man in [false, true] {
        let sex = if man { 1.0 } else { 0.0 };
        let people: Vec<[f32; RATIOS.len()]> = (0..300)
            .map(|seed| {
                let mut v = b.base.clone();
                scan.add_into(&mut v, &scan.random(seed, sex, 1.0), 1.0);
                let v: Vec<Vec3> = v.iter().zip(&b.base).map(|(&p, &m)| Vec3::from(p) + Vec3::from(head_size_offset(m, sex))).collect();
                ratios(&mean_cm, &v)
            })
            .collect();
        let n = people.len() as f32;
        let mid: [f32; RATIOS.len()] = std::array::from_fn(|k| people.iter().map(|p| p[k]).sum::<f32>() / n);
        let wide: [f32; RATIOS.len()] =
            std::array::from_fn(|k| (people.iter().map(|p| (p[k] - mid[k]).powi(2)).sum::<f32>() / n).sqrt());
        println!("\n{}: {}", if man { "men" } else { "women" }, RATIOS.join(", "));
        println!("{:12} {}", "scans", mid.iter().zip(wide).map(|(m, w)| format!("{m:.3}±{w:.3}")).collect::<Vec<_>>().join(" "));
        for c in all_cast().filter(|c| c.man == man) {
            let p = cast_person(c).expect("cast");
            let skin: Vec<Vec3> = p.body.rest_positions.iter().map(|&p| Vec3::from(p)).collect();
            let r = ratios(&mean_cm, &skin);
            let z: Vec<String> = (0..r.len()).map(|k| format!("{:5.1}", (r[k] - mid[k]) / wide[k])).collect();
            println!("{:12} {}", c.name, z.join(" "));
        }
    }
}

fn main() {
    println!("{:24} whole   forehead eyes nose cheeks mouth jaw", "mm");
    let cast: Vec<Person> = all_cast().map(|c| cast_person(c).expect("cast")).collect();
    spread("the cast", cast.iter().map(SideDifference::of_person).collect());
    let uneven = cast.into_iter().zip(0..).map(|(mut p, seed)| {
        natural_sides(seed, 1.0).apply(&mut p).expect("face rig");
        SideDifference::of_person(&p)
    });
    spread("the cast, natural sides", uneven.collect());
    proportions();
}
