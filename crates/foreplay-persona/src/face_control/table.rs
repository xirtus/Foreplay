// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The placement controls: what each one moves, in centimetres on the mean
//! head's left half (feet on y = 0, +z forward).

use bevy_math::Vec3;

use super::Group;

/// What a patch of the face does at full strength.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Act {
    /// Moves with the bone under it.
    Shift(Vec3),
    /// Turns in the face plane about the patch centre, radians; positive
    /// lifts the outer side.
    Turn(f32),
    /// Tips forward about the patch centre, radians.
    Nod(f32),
    /// Grows about the patch centre, per axis.
    Grow(Vec3),
    /// Skin only: it slides over the bone, which stays (centimetres).
    Slide(f32, f32),
    /// Skin only, turning over the bone (radians).
    SlideTurn(f32),
    /// Skin only, stretching sideways from the patch's inner edge.
    SlideStretch(f32),
}

/// A soft patch: it moves as one piece inside `core` (a share of `radii`) and
/// fades to nothing at `radii`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Patch {
    pub centre: Vec3,
    pub radii: Vec3,
    pub core: f32,
    pub act: Act,
}

/// A move of the eye opening, measured on the person's own lids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EyeMove {
    Up,
    Apart,
    Forward,
    Size,
    Turn,
    Wide,
    UpperLid,
    LowerLid,
    LidPeak,
    InnerUp,
    InnerIn,
    OuterUp,
    OuterOut,
    Crease,
    Hood,
}

/// A setting that is not a shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LookPart {
    BrowThick,
    BrowDense,
    BrowTailDrop,
    IrisSize,
    PupilSize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Kind {
    /// Each side mirrors the other.
    Pair(&'static [Patch]),
    /// Both sides move the same way: this makes a face lopsided.
    Same(&'static [Patch]),
    /// As `Pair`, for shapes that only go one way: less than none is none.
    OneWay(&'static [Patch]),
    /// Everything between the nose root and the chin moves down.
    Midface,
    Eye(EyeMove),
    Look(LookPart),
}

pub(super) struct Row {
    pub name: &'static str,
    pub group: Group,
    pub low: &'static str,
    pub high: &'static str,
    pub kind: Kind,
}

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const fn patch(centre: Vec3, radii: Vec3, core: f32, act: Act) -> Patch {
    Patch { centre, radii, core, act }
}

const fn row(
    name: &'static str,
    group: Group,
    low: &'static str,
    high: &'static str,
    kind: Kind,
) -> Row {
    Row { name, group, low, high, kind }
}

const NOSE: (Vec3, Vec3) = (v(0.0, 159.6, 14.0), v(3.0, 3.9, 5.0));
const MOUTH: (Vec3, Vec3) = (v(0.0, 155.7, 13.4), v(4.3, 2.9, 5.0));
const JAW: (Vec3, Vec3) = (v(0.0, 152.6, 8.5), v(9.5, 5.2, 12.5));
// Wide enough that the skin around a strongly moved brow never folds over.
const BROW: (Vec3, Vec3) = (v(3.6, 165.8, 12.0), v(4.0, 3.1, 6.5));
const EAR: (Vec3, Vec3) = (v(8.0, 159.6, 2.4), v(2.4, 4.6, 3.6));

pub(super) const ROWS: [Row; 62] = [
    // The skull. The skin rides on it.
    row("skull_width", Group::Bones, "narrow", "wide", Kind::Pair(&[patch(v(0.0, 168.0, 1.0), v(13.0, 12.0, 14.0), 0.45, Act::Grow(v(0.1, 0.0, 0.0)))])),
    row("skull_length", Group::Bones, "short", "long", Kind::Pair(&[patch(v(0.0, 167.0, 3.0), v(14.0, 13.0, 17.0), 0.4, Act::Grow(v(0.0, 0.0, 0.1)))])),
    row("socket_height", Group::Bones, "low sockets", "tall sockets", Kind::Pair(&[patch(v(3.3, 162.6, 12.0), v(3.9, 4.2, 5.5), 0.35, Act::Grow(v(0.0, 0.13, 0.0)))])),
    row("socket_width", Group::Bones, "narrow sockets", "wide sockets", Kind::Pair(&[patch(v(3.3, 162.6, 12.0), v(4.2, 3.6, 5.5), 0.35, Act::Grow(v(0.12, 0.0, 0.0)))])),
    row("socket_rim", Group::Bones, "rim back", "rim forward", Kind::Pair(&[patch(v(3.6, 160.3, 11.9), v(3.6, 2.2, 4.0), 0.1, Act::Shift(v(0.0, 0.0, 0.42)))])),
    row("cheekbone_forward", Group::Bones, "flat", "forward", Kind::Pair(&[patch(v(4.6, 160.2, 11.2), v(4.6, 3.9, 6.0), 0.05, Act::Shift(v(0.16, 0.0, 0.62)))])),
    row("cheekbone_arch", Group::Bones, "slim arch", "wide arch", Kind::Pair(&[patch(v(7.1, 160.8, 6.0), v(4.2, 3.7, 6.4), 0.05, Act::Shift(v(0.55, 0.0, 0.0)))])),
    row("midface_forward", Group::Bones, "back", "forward", Kind::Pair(&[patch(v(0.0, 157.9, 13.0), v(5.6, 4.6, 7.0), 0.35, Act::Shift(v(0.0, 0.0, 0.65)))])),
    row("midface_length", Group::Bones, "short", "long", Kind::Midface),
    row("jaw_forward", Group::Bones, "back", "forward", Kind::Pair(&[patch(JAW.0, JAW.1, 0.4, Act::Shift(v(0.0, 0.0, 0.85)))])),
    row("jaw_side", Group::Bones, "to the right", "to the left", Kind::Same(&[patch(JAW.0, JAW.1, 0.35, Act::Shift(v(0.75, 0.0, 0.0)))])),
    row("jaw_tilt", Group::Bones, "tips right", "tips left", Kind::Same(&[patch(JAW.0, JAW.1, 0.35, Act::Turn(0.11))])),
    row("jaw_height", Group::Bones, "corner high", "corner low", Kind::Pair(&[patch(v(5.8, 152.6, 4.0), v(3.4, 4.2, 6.0), 0.15, Act::Shift(v(0.0, -0.9, 0.0)))])),
    row("chin_cleft", Group::Jaw, "smooth", "cleft", Kind::OneWay(&[patch(v(0.0, 151.75, 13.5), v(0.5, 1.15, 1.6), 0.0, Act::Shift(v(0.0, 0.0, -0.22)))])),
    row("chin_drop", Group::Jaw, "raised", "low", Kind::Pair(&[patch(v(0.0, 151.2, 12.4), v(2.7, 2.2, 3.6), 0.35, Act::Shift(v(0.0, -0.45, 0.0)))])),
    // The brow's hair and skin slide over the bone.
    row("brow_up", Group::Brows, "low", "high", Kind::Pair(&[patch(BROW.0, BROW.1, 0.35, Act::Slide(0.0, 0.6))])),
    row("brow_apart", Group::Brows, "close", "apart", Kind::Pair(&[patch(BROW.0, BROW.1, 0.35, Act::Slide(0.5, 0.0))])),
    row("brow_turn", Group::Brows, "tails low", "tails high", Kind::Pair(&[patch(BROW.0, BROW.1, 0.35, Act::SlideTurn(0.16))])),
    row("brow_inner_up", Group::Brows, "inner end low", "inner end high", Kind::Pair(&[patch(v(1.9, 164.7, 13.0), v(1.9, 1.8, 3.0), 0.2, Act::Slide(0.0, 0.42))])),
    row("brow_arch", Group::Brows, "straight", "arched", Kind::Pair(&[patch(v(4.1, 164.9, 12.4), v(1.9, 1.9, 3.0), 0.15, Act::Slide(0.0, 0.42))])),
    row("brow_arch_out", Group::Brows, "arch inward", "arch outward", Kind::Pair(&[
        patch(v(4.8, 164.9, 11.8), v(1.7, 1.9, 3.4), 0.1, Act::Slide(0.0, 0.3)),
        patch(v(3.1, 164.8, 12.8), v(1.6, 1.9, 3.0), 0.1, Act::Slide(0.0, -0.26)),
    ])),
    row("brow_tail_up", Group::Brows, "tail low", "tail high", Kind::Pair(&[patch(v(5.6, 164.5, 11.0), v(2.0, 1.9, 4.0), 0.2, Act::Slide(0.0, 0.42))])),
    row("brow_long", Group::Brows, "short", "long", Kind::Pair(&[patch(v(3.8, 164.9, 11.8), v(3.6, 2.6, 6.0), 0.4, Act::SlideStretch(0.13))])),
    row("brow_thick", Group::Brows, "fine", "bushy", Kind::Look(LookPart::BrowThick)),
    row("brow_dense", Group::Brows, "sparse", "dense", Kind::Look(LookPart::BrowDense)),
    row("brow_tail_drop", Group::Brows, "level tail", "falling tail", Kind::Look(LookPart::BrowTailDrop)),
    // The eyes: the whole socket's skin moves as one piece, ball included.
    row("eye_up", Group::Eyes, "low", "high", Kind::Eye(EyeMove::Up)),
    row("eye_apart", Group::Eyes, "close", "apart", Kind::Eye(EyeMove::Apart)),
    row("eye_forward", Group::Eyes, "deep-set", "prominent", Kind::Eye(EyeMove::Forward)),
    row("eye_scale", Group::Eyes, "small", "large", Kind::Eye(EyeMove::Size)),
    row("eye_turn", Group::Eyes, "outer end low", "outer end high", Kind::Eye(EyeMove::Turn)),
    row("eye_long", Group::Eyes, "short", "long", Kind::Eye(EyeMove::Wide)),
    row("upper_lid", Group::Eyes, "low lid", "raised lid", Kind::Eye(EyeMove::UpperLid)),
    row("lower_lid", Group::Eyes, "low lid", "raised lid", Kind::Eye(EyeMove::LowerLid)),
    row("lid_peak", Group::Eyes, "peak inward", "peak outward", Kind::Eye(EyeMove::LidPeak)),
    row("inner_corner_up", Group::Eyes, "low", "high", Kind::Eye(EyeMove::InnerUp)),
    row("inner_corner_in", Group::Eyes, "short", "to the nose", Kind::Eye(EyeMove::InnerIn)),
    row("outer_corner_up", Group::Eyes, "low", "high", Kind::Eye(EyeMove::OuterUp)),
    row("outer_corner_out", Group::Eyes, "short", "to the temple", Kind::Eye(EyeMove::OuterOut)),
    row("lid_crease", Group::Eyes, "low crease", "high crease", Kind::Eye(EyeMove::Crease)),
    row("lid_fold", Group::Eyes, "open lid", "hooded", Kind::Eye(EyeMove::Hood)),
    row("iris_size", Group::Eyes, "small iris", "large iris", Kind::Look(LookPart::IrisSize)),
    row("pupil_size", Group::Eyes, "small pupil", "large pupil", Kind::Look(LookPart::PupilSize)),
    row("nose_up", Group::Nose, "low", "high", Kind::Pair(&[patch(NOSE.0, NOSE.1, 0.5, Act::Shift(v(0.0, 0.4, 0.0)))])),
    row("nose_scale", Group::Nose, "small", "large", Kind::Pair(&[patch(v(0.0, 160.2, 13.0), NOSE.1, 0.5, Act::Grow(v(0.14, 0.12, 0.16)))])),
    row("nose_shift", Group::Nose, "to the right", "to the left", Kind::Same(&[patch(v(0.0, 159.2, 14.6), v(2.7, 2.6, 4.0), 0.35, Act::Shift(v(0.28, 0.0, 0.0)))])),
    row("nose_bend", Group::Nose, "bends right", "bends left", Kind::Same(&[patch(v(0.0, 161.3, 14.2), v(1.5, 1.7, 2.0), 0.1, Act::Shift(v(0.2, 0.0, 0.0)))])),
    row("mouth_up", Group::Lips, "low", "high", Kind::Pair(&[patch(MOUTH.0, MOUTH.1, 0.5, Act::Shift(v(0.0, 0.38, 0.0)))])),
    row("mouth_forward", Group::Lips, "back", "forward", Kind::Pair(&[patch(MOUTH.0, MOUTH.1, 0.45, Act::Shift(v(0.0, 0.0, 0.4)))])),
    row("mouth_scale", Group::Lips, "small", "large", Kind::Pair(&[patch(v(0.0, 155.75, 13.4), MOUTH.1, 0.5, Act::Grow(v(0.13, 0.15, 0.0)))])),
    row("mouth_side", Group::Lips, "to the right", "to the left", Kind::Same(&[patch(MOUTH.0, MOUTH.1, 0.4, Act::Shift(v(0.3, 0.0, 0.0)))])),
    row("mouth_tilt", Group::Lips, "right side up", "left side up", Kind::Same(&[patch(MOUTH.0, MOUTH.1, 0.5, Act::Turn(0.08))])),
    row("cheek_up", Group::Cheeks, "low", "lifted", Kind::Pair(&[patch(v(4.2, 158.4, 11.8), v(3.4, 3.2, 5.0), 0.1, Act::Shift(v(0.05, 0.5, 0.15)))])),
    row("cheek_hollow", Group::Cheeks, "full", "hollow", Kind::Pair(&[patch(v(5.7, 156.6, 8.8), v(3.0, 3.4, 5.2), 0.05, Act::Shift(v(-0.5, 0.0, -0.28)))])),
    row("cheek_dimple", Group::Cheeks, "smooth", "dimple", Kind::OneWay(&[patch(v(3.9, 155.9, 12.2), v(0.55, 0.75, 1.6), 0.0, Act::Shift(v(-0.06, 0.0, -0.2)))])),
    row("ear_turn", Group::Ears, "tips back", "tips forward", Kind::Pair(&[patch(EAR.0, EAR.1, 0.62, Act::Nod(0.2))])),
    row("ear_lobe", Group::Ears, "short lobe", "long lobe", Kind::Pair(&[patch(v(7.8, 157.3, 2.9), v(1.5, 1.35, 1.6), 0.1, Act::Shift(v(0.0, -0.45, 0.0)))])),
    row("ear_top", Group::Ears, "round", "pointed", Kind::Pair(&[patch(v(8.6, 162.2, 1.7), v(1.4, 1.35, 1.4), 0.0, Act::Shift(v(0.1, 0.55, -0.12)))])),
    row("neck_up", Group::Neck, "low throat", "high throat", Kind::Pair(&[patch(v(0.0, 149.6, 7.0), v(5.0, 2.6, 5.0), 0.2, Act::Shift(v(0.0, 0.5, -0.3)))])),
    row("adams_apple", Group::Neck, "smooth", "prominent", Kind::Pair(&[patch(v(0.0, 146.6, 6.9), v(1.0, 1.4, 1.8), 0.0, Act::Shift(v(0.0, 0.0, 0.42)))])),
    row("temple_hollow", Group::Bones, "full", "hollow", Kind::Pair(&[patch(v(6.8, 165.2, 7.6), v(3.4, 4.2, 5.4), 0.0, Act::Shift(v(-0.48, 0.0, -0.12)))])),
    row("forehead_round", Group::Bones, "flat", "round", Kind::Pair(&[patch(v(0.0, 168.2, 12.2), v(7.4, 4.6, 6.0), 0.1, Act::Shift(v(0.0, 0.0, 0.7)))])),
];

/// Points to take hold of: name and place on the mean head (x > 0 has a twin).
pub(super) const HANDLES: [(&str, Vec3); 48] = [
    ("crown", v(0.0, 172.5, 4.1)),
    ("forehead", v(0.0, 168.5, 12.2)),
    ("forehead_side", v(4.6, 168.0, 10.6)),
    ("temple", v(7.4, 165.3, 7.2)),
    ("glabella", v(0.0, 165.0, 13.3)),
    ("brow_inner", v(1.9, 164.5, 13.2)),
    ("brow_middle", v(3.6, 164.9, 12.6)),
    ("brow_arch", v(4.5, 164.9, 12.0)),
    ("brow_tail", v(5.7, 164.3, 11.2)),
    ("eye_inner", v(1.85, 162.05, 12.0)),
    ("eye_upper", v(3.3, 162.75, 12.4)),
    ("eye_lower", v(3.3, 161.55, 12.0)),
    ("eye_outer", v(4.75, 162.1, 11.4)),
    ("lid_crease", v(3.3, 163.3, 12.4)),
    ("under_eye", v(3.3, 160.7, 12.2)),
    ("nose_root", v(0.0, 163.0, 13.2)),
    ("nose_bridge", v(0.0, 161.2, 14.5)),
    ("nose_flank", v(1.2, 160.6, 13.6)),
    ("nose_tip", v(0.0, 159.4, 15.5)),
    ("nose_wing", v(1.8, 158.7, 13.3)),
    ("nose_base", v(0.0, 157.9, 14.4)),
    ("nostril", v(1.0, 158.2, 14.1)),
    ("cheekbone", v(5.7, 160.6, 11.0)),
    ("cheekbone_side", v(7.3, 160.8, 7.5)),
    ("cheek_front", v(3.3, 159.4, 12.7)),
    ("cheek", v(4.6, 157.4, 12.0)),
    ("cheek_low", v(5.4, 155.4, 10.8)),
    ("smile_fold", v(2.8, 157.2, 13.1)),
    ("lip_top", v(0.0, 156.5, 14.4)),
    ("lip_peak", v(0.6, 156.6, 14.4)),
    ("lip_side", v(1.7, 156.0, 13.9)),
    ("mouth_corner", v(2.5, 155.5, 13.0)),
    ("lip_bottom", v(0.0, 154.8, 14.1)),
    ("lip_bottom_side", v(1.4, 154.9, 13.7)),
    ("chin_crease", v(0.0, 153.8, 13.7)),
    ("chin", v(0.0, 152.2, 13.7)),
    ("chin_side", v(2.4, 152.2, 12.8)),
    ("chin_under", v(0.0, 150.5, 12.0)),
    ("jaw_line", v(4.3, 151.9, 9.4)),
    ("jaw_middle", v(5.4, 152.8, 6.6)),
    ("jaw_corner", v(5.9, 153.0, 3.4)),
    ("jaw_back", v(6.4, 155.6, 4.2)),
    ("ear_top", v(8.8, 162.2, 1.8)),
    ("ear_back", v(8.8, 160.4, 0.2)),
    ("ear_lobe", v(7.7, 157.2, 3.0)),
    ("ear_front", v(7.5, 159.8, 4.2)),
    ("throat", v(0.0, 148.6, 8.3)),
    ("neck_side", v(5.4, 148.4, 4.0)),
];
