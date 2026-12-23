// SPDX-License-Identifier: MPL-2.0
//! People take their pose, cloth stays outside them, every window has its caption.
use bevy_math::{Vec3, vec2, vec3};
use foreplay_people::Person;
use foreplay_tableau::cloth::dress;
use foreplay_tableau::figure::{Hand, Stance, pose};
use foreplay_tableau::frame::Opening;
use foreplay_tableau::props::ball;
use foreplay_tableau::stage::{Eye, Light, Thing, look};
use foreplay_tableau::stations::{NAMES, PANEL, WINDOW, glasses};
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
    let view = look(&[thing(&d.skin, 1), thing(cloth, 2)], &Eye { at: vec3(0.0, 0.9, 0.0), from: Vec3::Z, far: 6.0, high: 2.0, size: [200, 400] }, &Light { lamp: vec3(-0.5, 0.6, 0.7), key: 0.8, sky: 0.4 });
    let trunk: Vec<u16> = (130..300).flat_map(|y| (85..115).map(move |x| y * 200 + x)).map(|i| view.dots[i].piece).collect();
    let bare = trunk.iter().filter(|p| **p == 1).count();
    assert!(bare * 200 < trunk.len(), "{bare} of {} dots of the trunk are bare", trunk.len());
}

#[test]
fn light_falls_from_the_lamp_and_shadows_away_from_it() {
    let small = Thing { piece: 1, ..ball(vec3(0.0, 0.5, 0.0), Vec3::splat(0.2)) };
    let v = look(&[small], &Eye { at: vec3(0.0, 0.5, 0.0), from: Vec3::Z, far: 6.0, high: 0.6, size: [120, 120] }, &Light { lamp: vec3(-1.0, 0.4, 0.4), key: 0.9, sky: 0.3 });
    let at = |x: usize| v.dots[60 * 120 + x];
    assert!(at(30).piece == 1 && at(90).piece == 1 && at(2).piece == 0);
    assert!(at(35).light > 2.0 * at(88).light, "{} against {}", at(35).light, at(88).light);
}

#[test]
fn every_window_is_named_and_glazed() {
    assert_eq!(NAMES.len(), 16);
    assert!(NAMES.iter().all(|n| !n.is_empty() && matsynth::script::Line::new(n).long > 10.0));
    assert!(glasses().iter().all(|g| g.hue.iter().all(|c| (0.0..=1.0).contains(c))));
    let o: &Opening = &WINDOW;
    assert!(o.inside(vec2(0.0, 0.5)) > 0.0 && o.inside(vec2(0.0, o.high - 0.1)) > 0.0);
    assert!(PANEL.inside(vec2(o.wide * 0.45, o.high - 0.1)) > 0.0);
    assert!(PANEL.picture().iter().zip(o.picture()).all(|(a, b)| (a - b).abs() < 1e-5));
    assert!(o.inside(vec2(o.wide * 0.45, o.high - 0.1)) < 0.0 && o.inside(vec2(0.0, o.high + 0.1)) < 0.0);
}
