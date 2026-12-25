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
fn weight_comes_and_goes() {
    let at = |y: f32| average(y, 0.5).weight;
    // Round cheeks at 18, slim at 28, heaviest around 60, thin at last.
    assert!(at(18.0) > 0.3 && at(28.0).abs() < 0.02);
    let years = [42.0, 58.0, 80.0, 92.0].map(at);
    assert!(years[1] > 0.4 && years[1] > years[0] && years[2] < years[1] - 0.2 && years[3] < 0.05, "{years:?}");
    let wide = |a: &FaceAge| {
        let (_, _, now) = moved(a);
        // The widest place between the mouth and the chin.
        now.iter().filter(|p| (1.52..1.56).contains(&p.y) && p.z > 0.0).fold(0.0_f32, |w, p| w.max(p.x))
    };
    let slim = average(28.0, 0.5);
    assert!(wide(&FaceAge { weight: 1.0, ..slim }) > wide(&slim) + 0.003);
}

#[test]
fn the_body_ages_with_the_face() {
    let who = crate::face_cast::cast_member("Viggo").unwrap();
    let [young, middle, old] = [28.0, 58.0, 85.0].map(|y| body_at(who, y));
    let kg = |r: &foreplay_people::PersonRecipe| r.mass_kg.unwrap();
    assert!(kg(&middle) > kg(&young) + 4.0 && kg(&old) < kg(&middle), "{} {} {}", kg(&young), kg(&middle), kg(&old));
    assert!(old.muscle < young.muscle && old.body_fat > young.body_fat);
}

#[test]
fn nobody_goes_bald_by_accident() {
    for seed in 0..300 {
        for years in [25.0, 40.0, 60.0, 80.0, 95.0] {
            for sex in [0.0, 1.0] {
                let loss = FaceAge::natural(years, sex, 0.3, seed).hair_loss();
                // The crown and the parting on top.
                for p in [Vec3::new(0.0, 174.5, -4.5), Vec3::new(2.0, 175.5, 0.0)] {
                    assert!(loss.bare(p) < 0.05, "{years} {sex} {seed} {}", loss.bare(p));
                }
            }
        }
    }
}

#[test]
fn ways_of_ageing_mix() {
    let natural = FaceAge::natural(60.0, 0.0, 0.3, 4);
    let round = AgeControls::mix(&[("gets round", 1.0)], &natural).unwrap();
    let half = AgeControls::mix(&[("gets round", 0.5), ("outdoor worker", 0.5)], &natural).unwrap();
    let weight = |c: &AgeControls| c.get("weight").unwrap_or(natural.weight);
    assert!(weight(&round) > weight(&half) && weight(&half) > natural.weight);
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

#[test]
fn a_game_draws_the_same_wrinkles() {
    let shader = format!("@group(0) @binding(0) var<storage, read> rows: array<vec4<f32>>;\nfn crease_row(i: u32) -> vec4<f32> {{ return rows[i]; }}\n{CREASES_WGSL}");
    let m = naga::front::wgsl::parse_str(&shader).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&m).unwrap();

    let c = crate::face_cast::cast_member("Selene").unwrap();
    let mut looks = c.params();
    looks.aging.get_or_insert_default().set("age", 78.0);
    let calm = FaceMuscles::default();
    let smile = foreplay_people::Expression::Smile.muscles();
    let mut table = CreaseTable::pack(&creases_of(&looks, &calm).unwrap(), &looks.aging.as_ref().unwrap().for_face(&looks), Some);
    println!("{} rows, {} KB", table.rows().len(), table.rows().len() * 16 / 1024);
    for m in [calm, smile] {
        let real = creases_of(&looks, &m).unwrap();
        table.express(&m);
        let (mut off, mut all, mut n) = (0.0, 0.0, 0);
        for node in real.nodes.iter().filter(|n| n.now > 0.05).step_by(7) {
            for k in -3..=3 {
                let side = node.n.cross(Vec3::Y).normalize_or(Vec3::X) * 0.03 + Vec3::Y * 0.04;
                let p = node.p + (side - node.n * side.dot(node.n)) * k as f32;
                let (a, b) = (real.relief(p, node.n).0, table.relief(p, node.n).0);
                off += (a - b).abs();
                all += a.abs();
                n += 1;
            }
        }
        println!("{n} places, off by {:.1}%", 100.0 * off / all);
        assert!(n > 1000 && off < 0.12 * all, "{off} of {all}");
    }
}

#[test]
fn wrinkles_lie_on_the_persons_own_face() {
    let c = crate::face_cast::cast_member("Viggo").unwrap();
    let mut looks = c.params();
    looks.aging.get_or_insert_default().set("age", 78.0);
    let person = crate::face_cast::cast_person(c).unwrap();
    let start = std::time::Instant::now();
    let table = CreaseTable::new(&person, &looks).unwrap();
    let [_, high, nodes, lists] = table.rows()[0];
    let most = table.rows()[7..lists as usize].iter().flatten().map(|c| *c as u32 & 127).max().unwrap();
    let mean = table.rows()[7..lists as usize].iter().flatten().map(|c| *c as u32 & 127).filter(|c| *c > 0).collect::<Vec<_>>();
    let mean = mean.iter().sum::<u32>() / mean.len() as u32;
    println!("{:?}, {} rows: {high} high, lists from {lists}, lines from {nodes}; {mean} pieces to a place, at most {most}", start.elapsed(), table.rows().len());
    let rest = person.pose(&foreplay_people::PoseSpec::rest()).unwrap();
    let first = table.rows()[0][2] as usize;
    let far = table.rows()[first..].chunks_exact(2).filter(|r| r[0][1] > 152.0).step_by(11).map(|r| {
        let p = Vec3::new(r[0][0], r[0][1], r[0][2]);
        rest.iter().map(|q| (Vec3::from(*q) * 100.0).distance(p)).fold(f32::MAX, f32::min)
    });
    let far = far.fold(0.0, f32::max);
    assert!(far < 1.0, "{far} cm off the skin");
}
