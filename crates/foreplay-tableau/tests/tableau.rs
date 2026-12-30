// SPDX-License-Identifier: MPL-2.0
//! People take their pose, cloth stays outside them, every window has its caption.
use bevy_math::{Vec3, vec2, vec3};
use foreplay_people::Person;
use foreplay_tableau::beasts;
use foreplay_tableau::cast::stuff;
use foreplay_tableau::cloth::dress;
use foreplay_tableau::figure::{Hand, Stance, pose};
use foreplay_tableau::frame::{Opening, frame};
use foreplay_tableau::nativity::newborn;
use foreplay_tableau::props::ball;
use foreplay_tableau::stage::{Dot, Eye, Light, Thing, View, look};
use foreplay_tableau::stations::rack::FRAME;
use foreplay_tableau::stations::{NAMES, PANEL, WINDOW, clear_bars, glasses};
use foreplay_tableau::tracery::{MEDALLIONS, medallion};
use foreplay_tableau::wardrobe::{Measures, tunic};

fn someone() -> Person {
    foreplay_tableau::stations::man(7, 1.78, 68.0)
}

fn reaching() -> Stance {
    let mut s = Stance::default();
    s.hands[0] = Hand { at: vec3(0.30, 1.20, 0.35), elbow: vec3(0.8, -0.6, 0.0), fingers: vec3(0.0, 0.2, 1.0), palm: vec3(-1.0, 0.0, 0.0), curl: 0.2 };
    s
}

#[test]
fn hands_go_where_they_are_sent() {
    let (_, j) = pose(&someone(), &reaching()).expect("every bone is there");
    let gap = j.wrist[0].distance(vec3(0.30, 1.20, 0.35) * (1.78 / 1.75));
    assert!(gap < 0.03, "the wrist is {gap} m off");
    assert!(j.elbow[0].x > j.shoulder[0].x, "the elbow points inwards");
}

#[test]
fn a_tunic_hangs_on_the_body_and_not_in_it() {
    let who = someone();
    let m = Measures::of(&who).expect("every bone is there");
    let t = tunic(&m, 0.5, 0.05, 0.9, true);
    let d = dress(&who, &reaching(), &[&t], &|_, _| 0.0, 1.0).expect("every bone is there");
    let cloth = &d.clothes[0];
    assert!(cloth.at.iter().all(|p| p.is_finite()));
    let (low, high) = cloth.at.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.y), b.max(p.y)));
    assert!(low > -0.02 && low < 0.25 && high > 1.35, "it reaches from {low} to {high}");
    // seen from the front, skin shows at head, hands and feet only
    let thing = |s: &foreplay_tableau::cloth::Sheet, piece| Thing { at: s.at.clone(), normals: s.normals.clone(), tint: vec![Vec3::ONE; s.at.len()], tris: s.tris.clone(), piece, both: piece == 2, ..Thing::default() };
    let view = look(&[thing(&d.skin, 1), thing(cloth, 2)], &Eye { at: vec3(0.0, 0.9, 0.0), from: Vec3::Z, far: 6.0, high: 2.0, size: [200, 400] }, &Light { lamp: vec3(-0.5, 0.6, 0.7), key: 0.8, sky: 0.4, glow: None });
    let trunk: Vec<u16> = (130..300).flat_map(|y| (85..115).map(move |x| y * 200 + x)).map(|i| view.dots[i].piece).collect();
    let bare = trunk.iter().filter(|p| **p == 1).count();
    assert!(bare * 200 < trunk.len(), "{bare} of {} dots of the trunk are bare", trunk.len());
}

#[test]
fn light_falls_from_the_lamp_and_shadows_away_from_it() {
    let small = Thing { piece: 1, ..ball(vec3(0.0, 0.5, 0.0), Vec3::splat(0.2)) };
    let v = look(&[small], &Eye { at: vec3(0.0, 0.5, 0.0), from: Vec3::Z, far: 6.0, high: 0.6, size: [120, 120] }, &Light { lamp: vec3(-1.0, 0.4, 0.4), key: 0.9, sky: 0.3, glow: None });
    let at = |x: usize| v.dots[60 * 120 + x];
    assert!(at(30).piece == 1 && at(90).piece == 1 && at(2).piece == 0);
    assert!(at(35).light > 2.0 * at(88).light, "{} against {}", at(35).light, at(88).light);
}

#[test]
fn every_window_is_named_and_glazed() {
    assert_eq!(NAMES.len(), 17);
    assert!(NAMES.iter().all(|n| !n.is_empty() && matsynth::script::Line::new(n).long > 10.0));
    assert!(glasses().iter().all(|g| g.hue.iter().all(|c| (0.0..=1.0).contains(c))));
    let o: &Opening = &WINDOW;
    assert!(o.inside(vec2(0.0, 0.5)) > 0.0 && o.inside(vec2(0.0, o.high - 0.1)) > 0.0);
    assert!(PANEL.inside(vec2(o.wide * 0.45, o.high - 0.1)) > 0.0);
    assert!(PANEL.picture().iter().zip(o.picture()).all(|(a, b)| (a - b).abs() < 1e-5));
    assert!(o.inside(vec2(o.wide * 0.45, o.high - 0.1)) < 0.0 && o.inside(vec2(0.0, o.high + 0.1)) < 0.0);
}

#[test]
fn no_two_medallions_are_alike() {
    let o = Opening { wide: 1.3, high: 2.9 / 3.0, spring: 2.9 / 3.0 };
    let all: Vec<Vec<Thing>> = (0..MEDALLIONS).map(|k| medallion(&o, k)).collect();
    for (i, a) in all.iter().enumerate() {
        // everything stays within the panel
        let out = a.iter().flat_map(|t| t.tris.iter().map(|c| t.at[c[0] as usize])).map(|p| (p.x.abs() - 0.65).max(-p.y).max(p.y - o.high)).fold(f32::MIN, f32::max);
        assert!(a.iter().flat_map(|t| &t.at).all(|p| p.is_finite()), "medallion {i}");
        assert!(out < 0.01, "medallion {i} leaves the panel by {out} m");
        for (j, b) in all.iter().enumerate().skip(i + 1) {
            // the squares of a net that the lines of white glass go through
            let net = |m: &[Thing]| m.iter().filter(|t| t.piece == FRAME).flat_map(|t| t.tris.iter().map(|c| t.at[c[0] as usize])).map(|p| ((p.x * 40.0) as i32, (p.y * 40.0) as i32)).collect::<std::collections::BTreeSet<_>>();
            let apart = net(a).symmetric_difference(&net(b)).count();
            assert!(apart > 40, "medallions {i} and {j} differ in {apart} squares only");
        }
    }
}

#[test]
fn neighbours_stand_under_different_canopies() {
    // the lines of white glass tell one design from another
    let white = |n: usize, o: &Opening| frame(o, n, "x").swap_remove(0).at;
    for o in [WINDOW, PANEL] {
        let all: Vec<Vec<Vec3>> = (0..NAMES.len()).map(|n| white(n, &o)).collect();
        for (n, a) in all.iter().enumerate() {
            let out = a.iter().map(|p| o.inside(p.truncate())).fold(f32::MAX, f32::min);
            assert!(out > -0.01, "canopy {n} leaves the opening by {out} m");
        }
        for window in [0..8, 8..16] {
            for i in window.clone() {
                for j in i + 1..window.end {
                    assert_ne!(all[i].len(), all[j].len(), "canopies {i} and {j}");
                }
            }
        }
    }
}

#[test]
fn animals_and_the_child_are_whole() {
    let ox = beasts::ox(vec3(0.0, 1.45, 0.0), vec3(0.0, -0.7, 0.7), 1, 2);
    let donkey = beasts::donkey(vec3(0.0, 1.45, 0.0), vec3(0.0, -0.7, 0.7), 1);
    let lamb = beasts::lamb(vec3(0.3, 0.1, 1.0), 1, 2);
    for (what, high, t) in [("ox", 1.5f32, ox), ("donkey", 1.6, donkey), ("lamb", 0.4, lamb)] {
        let top = t.iter().flat_map(|t| &t.at).map(|p| p.y).fold(f32::MIN, f32::max);
        assert!((high..high + 0.3).contains(&top), "{what} is {top} m high");
        for t in &t {
            assert_eq!(t.at.len(), t.normals.len(), "{what}");
            assert!(t.tint.is_empty() || t.tint.len() == t.at.len(), "{what}");
            assert!(t.at.iter().all(|p| p.is_finite()), "{what}");
        }
    }
    // a newborn's head is about 12 to 16 cm high, the face small under a large skull
    let head = newborn();
    let skin = head.iter().filter(|t| t.stuff == stuff::FLESH).max_by_key(|t| t.at.len()).expect("skin");
    let seen: Vec<f32> = skin.tris.iter().flatten().map(|i| skin.at[*i as usize].y).collect();
    let high = seen.iter().copied().fold(f32::MIN, f32::max);
    assert!((0.07..0.11).contains(&high), "crown at {high}");
}

#[test]
fn the_iron_bars_go_round_a_face() {
    // a face of 8 by 10 cm under hair, as large as they are in the windows, right on the middle bar
    let size = [130, 290];
    let mut v = View { size, dots: vec![Dot::NONE; size[0] * size[1]] };
    for y in 134..150 {
        for x in 60..68 {
            v.dots[y * size[0] + x].stuff = if y < 140 { stuff::HAIR } else { stuff::FLESH };
        }
    }
    let bars = clear_bars(&v, 2.9, &[0.5, 1.45, 2.4]);
    assert!((bars[1] - bars[0] - 0.95).abs() < 1e-4 && (bars[2] - bars[1] - 0.95).abs() < 1e-4, "the bars move together");
    let from_top = 2.9 - bars[1];
    assert!(!(1.39..1.51).contains(&from_top), "a bar crosses the face at {from_top}");
}

#[test]
fn degenerate_props_and_empty_views_do_not_panic() {
    use foreplay_tableau::props::{rope, rough, sheet, tube};
    use foreplay_tableau::stations::cartoon;

    assert!(tube(&[], |_| 0.01, 6).at.is_empty());
    assert!(tube(&[Vec3::ZERO], |_| 0.01, 6).at.is_empty());
    assert!(tube(&[Vec3::ZERO, Vec3::Y], |_| 0.01, 0).at.is_empty());
    assert!(rope(&[], 0.1, 0.01).at.is_empty());
    assert!(rope(&[Vec3::ZERO], 0.1, 0.01).at.is_empty());
    assert!(sheet([0, 4], |u, v| vec3(u, v, 0.0), |_| Vec3::ONE).at.is_empty());
    assert!(sheet([4, 0], |u, v| vec3(u, v, 0.0), |_| Vec3::ONE).at.is_empty());
    assert_eq!(rough(Vec3::ZERO, 0), 0.0);

    let empty = View { size: [0, 0], dots: Vec::new() };
    assert_eq!(clear_bars(&empty, 2.9, &[0.5, 1.5]), vec![0.5, 1.5]);
    assert_eq!(clear_bars(&empty, 0.0, &[0.5]), vec![0.5]);
    let c = cartoon(&empty, 2.9);
    assert!(c.step.is_finite());
}
