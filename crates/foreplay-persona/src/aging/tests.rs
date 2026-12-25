// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use super::*;
use crate::face_control::{Side, handle_position};
use crate::face_ideal::FaceSizes;

fn average(years: f32, sex: f32) -> FaceAge {
    // Everyone's luck in the middle.
    let all: Vec<FaceAge> = (0..200).map(|s| FaceAge::natural(years, sex, 0.25, s)).collect();
    let mut out = all[0];
    for c in AGE_CONTROLS {
        let mean = all.iter().map(|a| a.get(c.name).unwrap()).sum::<f32>() / 200.0;
        *out.part(c.name).unwrap() = mean;
    }
    out
}

fn moved(age: &FaceAge) -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec3>) {
    let rig = crate::people_bridge::face_rig().unwrap();
    let basis = Basis::builtin();
    let mean: Vec<Vec3> = basis.base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
    let calm: Vec<Vec3> = basis.base.iter().map(|&p| Vec3::from(p)).collect();
    let mesh = FaceMesh { mean_cm: &mean, positions: &calm, triangles: &basis.triangles, eyes: &rig.eyes, scale: 0.01 };
    let moves = folds::offsets(age, &mesh);
    let now = calm.iter().zip(&moves).map(|(p, d)| *p + *d).collect();
    (mean, calm, now)
}

#[test]
fn controls_survive_being_written_down() {
    let mut a = AgeControls::default();
    assert!(a.is_natural() && a.to_string().is_empty());
    for (i, c) in AGE_CONTROLS.iter().enumerate() {
        assert!(a.set(c.name, c.low + (c.high - c.low) * i as f32 / 20.0), "{}", c.name);
        assert!(FaceAge::default().get(c.name).is_some());
    }
    assert_eq!(AgeControls::parse(&a.to_string()).unwrap(), a);
    a.release("lines");
    assert_eq!(a.get("lines"), None);
    assert!(!a.set("wings", 1.0) && !a.set("lines", f32::NAN));
    assert!(AgeControls::parse("wings=1").is_err());
    a.set("age", 5.0);
    assert_eq!(a.get("age"), Some(18.0));
}

#[test]
fn untouched_controls_follow_the_age() {
    let at = |age_years| FaceParams { age_years, seed: 5, ..FaceParams::default() };
    let mut a = AgeControls::default();
    a.set("smiles", 1.2);
    let (young, old) = (a.for_face(&at(25.0)), a.for_face(&at(75.0)));
    assert!(old.lines > young.lines + 0.4 && old.sag > young.sag + 0.4);
    assert_eq!((young.smiles, old.smiles), (1.2, 1.2));
    for (name, _) in AGE_PRESETS {
        assert!(AgeControls::preset(name, &old).is_some(), "{name}");
    }
}

#[test]
fn a_young_face_keeps_its_shape() {
    let (_, calm, now) = moved(&FaceAge::natural(24.0, 0.0, 0.3, 3));
    assert!(calm.iter().zip(&now).all(|(a, b)| a.distance(*b) < 1e-5));
}

#[test]
fn an_old_face_measures_as_people_do() {
    let (old, young) = (average(69.0, 0.0), average(30.0, 0.0));
    let size = |a: &FaceAge| {
        let (mean, _, now) = moved(a);
        FaceSizes::of(&mean, &now).0
    };
    let (a, b) = (size(&young), size(&old));
    let d: Vec<f32> = a.iter().zip(&b).map(|(a, b)| b - a).collect();
    println!("eye {:.2} width {:.2} nose {:.2} philtrum {:.2} lips {:.2}", d[12], 0.5 * (d[1] - d[0]), d[2], d[10], d[9]);
    // Women of 60-79 against 20-39 (PMC7875215): -2.55, +4.24, +2.53 mm.
    assert!((-3.4..-1.2).contains(&d[12]), "eye opening {}", d[12]);
    assert!((1.0..5.5).contains(&d[2]), "nose width {}", d[2]);
    assert!((1.2..4.0).contains(&d[10]), "philtrum {}", d[10]);
    assert!((-6.5..-1.5).contains(&d[9]), "lips {}", d[9]);
}

#[test]
fn folds_stay_out_of_the_eyes_and_the_mouth() {
    let mut age = FaceAge::natural(95.0, 0.5, 0.2, 9);
    (age.sag, age.hollow, age.bone) = (1.5, 1.5, 1.5);
    let (mean, calm, now) = moved(&age);
    let most = calm.iter().zip(&now).map(|(a, b)| a.distance(*b)).fold(0.0, f32::max);
    assert!((0.004..0.02).contains(&most), "{most}");
    let rig = crate::people_bridge::face_rig().unwrap();
    let mesh = FaceMesh { mean_cm: &mean, positions: &calm, triangles: &Basis::builtin().triangles, eyes: &rig.eyes, scale: 0.01 };
    let by_sliders = folds::sliders(&age).offsets(&mesh);
    let bare: Vec<Vec3> = calm.iter().zip(&by_sliders).map(|(p, d)| *p + *d).collect();
    for name in ["eye_upper", "eye_lower", "eye_inner"] {
        let at = |p: &[Vec3]| handle_position(name, Side::Left, &mean, p).unwrap();
        let d = at(&bare).distance(at(&now));
        assert!(d < 0.0006, "{name} moves {d}");
    }
}

fn worn(years: f32, sex: f32, m: &FaceMuscles) -> Creases {
    let mut c = Creases::grow(11);
    c.set(&average(years, sex), m);
    c
}

#[test]
fn wrinkles_lie_across_the_muscle() {
    let c = worn(80.0, 0.0, &FaceMuscles::default());
    // (level, upright) length of deep lines.
    let mut way = [[0.0_f32; 2]; 2];
    for (habit, path) in c.paths() {
        let k = match habit {
            Habit::Raise => 0,
            Habit::Purse => 1,
            _ => continue,
        };
        for w in path.windows(2) {
            let d = w[1].0 - w[0].0;
            // The lips themselves are left out.
            if w[0].1 > 0.05 && w[0].0.x.abs() < 1.6 && (k == 0 || w[0].0.y > 156.6) {
                way[k][usize::from(d.y.abs() > d.x.abs())] += d.length();
            }
        }
    }
    assert!(way[0][0] > 6.0 * way[0][1], "forehead {:?}", way[0]);
    assert!(way[1][1] > 2.0 * way[1][0], "lip {:?}", way[1]);
}

#[test]
fn wrinkles_come_in_the_order_they_do_in_people() {
    let calm = FaceMuscles::default();
    let long = |y, sex, h: Habit| worn(y, sex, &calm).length_cm(h, 0.08);
    assert!(worn(20.0, 0.0, &calm).is_smooth());
    // Women beside the eyes first, men on the forehead.
    assert!(long(45.0, 0.0, Habit::Squint) > long(45.0, 0.0, Habit::Frown));
    assert!(long(45.0, 1.0, Habit::Raise) > long(45.0, 0.0, Habit::Raise));
    // Women get more lines round the lips.
    assert!(long(70.0, 0.0, Habit::Purse) > long(70.0, 1.0, Habit::Purse));
    for h in Habit::ALL {
        let l = [40.0, 55.0, 70.0, 85.0].map(|y| long(y, 0.5, h));
        assert!(l.windows(2).all(|w| w[1] >= w[0]) && l[3] > 1.0, "{h:?} {l:?}");
    }
}

#[test]
fn a_smile_folds_the_same_lines() {
    let smile = foreplay_people::Expression::Smile.muscles();
    let eye = Vec3::new(5.6, 161.8, 10.0);
    let deep = |y, m| worn(y, 0.0, m).deepest(eye, 1.0);
    let calm = FaceMuscles::default();
    assert!(deep(28.0, &smile) > deep(28.0, &calm) + 0.05);
    assert!(deep(70.0, &smile) > deep(28.0, &smile));
}

#[test]
fn relief_and_its_slope_agree() {
    let c = worn(80.0, 1.0, &FaceMuscles::default());
    let (_, path) = c.paths().filter(|p| p.0 == Habit::Raise).max_by(|a, b| a.1.len().cmp(&b.1.len())).unwrap();
    let (p, _) = path[path.len() / 2];
    let n = Vec3::Z;
    let mut good = 0;
    for k in 0..40 {
        let q = p + Vec3::Y * (k as f32 * 0.02 - 0.4);
        let e = 0.001;
        let real = (c.relief(q + Vec3::Y * e, n).0 - c.relief(q - Vec3::Y * e, n).0) / (2.0 * e);
        good += usize::from((real - c.relief(q, n).1.y).abs() < 0.25 * real.abs() + 1.0);
    }
    assert!(good > 32, "{good} of 40");
}

#[test]
fn a_game_person_ages() {
    let mut p = crate::people_bridge::persona_person(&foreplay_people::PersonRecipe::woman(7, 1.66, 60.0)).unwrap();
    let before = p.body.rest_positions.clone();
    let (young, old) = (FaceAge::default(), FaceAge::natural(75.0, 0.0, 0.3, 7));
    age_person(&mut p, &young, &old).unwrap();
    let most = |p: &foreplay_people::Person| {
        let far = |(a, b): (&[f32; 3], &[f32; 3])| Vec3::from(*a).distance(Vec3::from(*b));
        p.body.rest_positions.iter().zip(&before).map(far).fold(0.0, f32::max)
    };
    assert!((0.002..0.02).contains(&most(&p)), "{}", most(&p));
}
