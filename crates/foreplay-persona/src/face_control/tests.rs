// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use super::*;
use crate::people_bridge::{face_rig, shape_space};

fn mean() -> Vec<Vec3> {
    shape_space().mean.iter().map(|p| *p * 100.0).collect()
}

fn moved(c: &FaceControls, mean: &[Vec3]) -> Vec<Vec3> {
    c.offsets(&FaceMesh {
        mean_cm: mean,
        positions: mean,
        triangles: &shape_space().faces,
        eyes: &face_rig().unwrap().eyes,
        scale: 1.0,
    })
}

#[test]
fn every_control_has_one_name_and_does_something_sane() {
    let mean = mean();
    let mut seen = std::collections::BTreeSet::new();
    for c in controls() {
        assert!(seen.insert(c.name), "{} twice", c.name);
        let mut one = FaceControls::default();
        assert!(one.set(c.name, 1.0));
        let d = moved(&one, &mean);
        let most = d.iter().map(|d| d.length()).fold(0.0, f32::max);
        assert!(most < 1.7, "{} moves {most} cm", c.name);
        // The body never moves.
        assert!(d.iter().zip(&mean).all(|(d, m)| m.y > 138.0 || *d == Vec3::ZERO), "{}", c.name);
        let look = ROWS.iter().any(|r| r.name == c.name && matches!(r.kind, Kind::Look(_)));
        if look {
            let mut p = FaceParams::default();
            one.apply_params(&mut p);
            let eyes = c.name.starts_with("iris") || c.name.starts_with("pupil");
            assert!(eyes || p != FaceParams::default(), "{}", c.name);
        } else {
            assert!(most > 0.03, "{} moves {most} cm", c.name);
        }
    }
    assert!(seen.len() > 170);
}

#[test]
fn neutral_changes_nothing() {
    let mean = mean();
    assert!(moved(&FaceControls::default(), &mean).iter().all(|d| *d == Vec3::ZERO));
}

#[test]
fn one_side_leaves_the_other_alone() {
    let mean = mean();
    for name in ["brow_up", "eye_up", "jaw_width", "cheek_up", "mouth_corner", "ear_size"] {
        let mut c = FaceControls::default();
        c.set_side(name, Side::Left, 1.0);
        let d = moved(&c, &mean);
        let most = |left: bool| {
            let on = d.iter().zip(&mean).filter(|(_, m)| if left { m.x > 1.0 } else { m.x < -1.0 });
            on.map(|(d, _)| d.length()).fold(0.0, f32::max)
        };
        assert!(most(true) > 0.1, "{name}");
        assert_eq!(most(false), 0.0, "{name}");
    }
}

#[test]
fn mirrored_twice_is_the_same_face() {
    let mut c = FaceControls::default();
    c.set_side("eye_up", Side::Left, 0.5);
    c.set("jaw_side", 0.7);
    c.drag("cheek", Side::Right, [0.2, 0.0, 0.1]);
    c.drag("chin", Side::Both, [0.1, 0.0, 0.1]);
    assert_ne!(c.mirrored(), c);
    assert_eq!(c.mirrored().mirrored(), c);
    assert_eq!(c.mirrored().get("eye_up"), [0.0, 0.5]);
}

#[test]
fn dragged_points_arrive_and_pins_hold() {
    let mean = mean();
    let mut c = FaceControls::default();
    assert!(c.drag("nose_tip", Side::Both, [0.0, 0.3, 0.2]));
    assert!(c.pin("nose_wing", Side::Both));
    assert!(c.pin("nose_base", Side::Both));
    assert!(c.pin("lip_top", Side::Both));
    assert!(!c.drag("tail", Side::Both, [0.0; 3]));
    let d = moved(&c, &mean);
    let at = |name, side| handle_position(name, side, &mean, &d).unwrap();
    assert!((at("nose_tip", Side::Left) - Vec3::new(0.0, 0.3, 0.2)).length() < 0.06);
    assert!(at("nose_wing", Side::Left).length() < 0.06);
    assert!(at("nose_wing", Side::Right).length() < 0.06);
    assert!(at("lip_top", Side::Left).length() < 0.06);
    c.release("nose_base", Side::Both);
    let d = moved(&c, &mean);
    assert!(handle_position("nose_base", Side::Left, &mean, &d).unwrap().length() > 0.03);
}

#[test]
fn handles_lie_on_the_face() {
    let mean = mean();
    for (name, at) in HANDLES {
        let p = handle_position(name, Side::Left, &mean, &mean).unwrap();
        assert!((p - at).length() < 0.75, "{name}: {at} is {} cm off", (p - at).length());
    }
}

#[test]
fn text_round_trip_and_bad_text() {
    let text = "jaw_width=0.5,brow_up:l=1,brow_up:r=-0.25,@chin:l=pin,@cheek:r=0.1/0.2/0.3";
    let c = FaceControls::parse(text).unwrap();
    assert_eq!(FaceControls::parse(&c.to_string()).unwrap(), c);
    for bad in ["nope=1", "jaw_width", "jaw_width=x", "jaw_width:q=1", "@cheek=1/2", "jaw_width=NaN"] {
        assert!(FaceControls::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn humanoit_sliders_have_ours() {
    for (theirs, ours) in HUMANOIT {
        let mut c = FaceControls::default();
        assert!(c.set_humanoit(theirs, 50.0), "{theirs}");
        assert_eq!(c.get(ours), [0.5, 0.5]);
    }
}

#[test]
fn sliding_skin_stays_on_the_bone() {
    // A slid brow lies on the old surface: its depth changes far less than
    // moving it straight up would leave it off the forehead.
    let mean = mean();
    let mut c = FaceControls::default();
    c.set("brow_up", 1.0);
    let d = moved(&c, &mean);
    let up = d.iter().map(|d| d.y).fold(0.0, f32::max);
    assert!(up > 0.35);
    // The bone in the middle of the lids stays.
    let lid = handle_position("eye_upper", Side::Left, &mean, &d).unwrap();
    assert!(lid.length() < 0.02, "{lid}");
}

#[test]
fn moved_brows_never_fold_the_skin() {
    let mean = mean();
    let faces = &shape_space().faces;
    let brows = ROWS.iter().filter(|r| r.group == Group::Brows && !matches!(r.kind, Kind::Look(_)));
    for name in brows.map(|r| r.name) {
        for v in [-1.5, 1.5] {
            let mut c = FaceControls::default();
            c.set(name, v);
            let d = moved(&c, &mean);
            for t in faces {
                let m = mean[t[0] as usize];
                // The forehead and temples, above the lids.
                if m.z < 5.0 || !(164.0..170.0).contains(&m.y) {
                    continue;
                }
                let n = |p: [Vec3; 3]| (p[1] - p[0]).cross(p[2] - p[0]);
                let was = n(t.map(|i| mean[i as usize]));
                let is = n(t.map(|i| mean[i as usize] + d[i as usize]));
                assert!(was.dot(is) > 0.0 || was.length() < 1e-4, "{name}={v} folds at {m}");
            }
        }
    }
}
