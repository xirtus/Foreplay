// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! True-to-life face forms: a learned head, a share of the CC0 head sculpt and
//! the [`FaceSculpt`] sliders on top, set together so that the whole face has
//! the proportions of well-observed people. [`FormMix`] blends (or slightly
//! overshoots) the two forms of a sex, so every mix is a new face.

use crate::face_sculpt::{FaceSculpt, SCULPT_CONTROLS};
use crate::face_space::HEAD_COMPONENTS;
use foreplay_people::Person;
use foreplay_people::basis::Basis;
use foreplay_people::scan_face::IDENTITY;

/// One form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceForm {
    /// Name for menus and command lines.
    pub name: &'static str,
    /// For men (otherwise women).
    pub man: bool,
    /// Share of the CC0 head sculpt.
    pub sculpted_head: f32,
    /// Learned head identity weights.
    pub head: [f32; HEAD_COMPONENTS],
    /// `(control, value)`; controls not listed are 0.
    pub sliders: &'static [(&'static str, f32)],
}

/// The first generation: two forms for women, then two for men.
pub const FACE_FORMS: [FaceForm; 4] = [
    // Women: an even oval, full lips.
    FaceForm {
        name: "soft",
        man: false,
        sculpted_head: 0.45,
        head: [
            -0.45, -0.13, -0.01, 0.01, -0.24, -0.37, -0.13, -0.00, 0.09, 0.03, -0.22, -0.30, -0.02,
            -0.30, -0.07, 0.06, -0.34, 0.32, -0.03, 0.23,
        ],
        sliders: &[
            ("nose_length", 0.13),
            ("nose_hump", 0.05),
            ("nose_tip_up", -0.06),
            ("nose_projection", 0.13),
            ("nostril_flare", -0.34),
            ("nose_classic", 0.06),
            ("nose_bridge_width", -0.48),
            ("nose_tip_width", -0.04),
            ("eye_spacing", 0.53),
            ("eye_size", 0.27),
            ("eye_tilt", 0.08),
            ("eye_depth", 0.36),
            ("brow_height", 0.06),
            ("cheekbone_height", 0.05),
            ("cheekbone_width", -0.03),
            ("jaw_width", -0.06),
            ("jaw_angle", -0.05),
            ("chin_projection", 0.38),
            ("chin_width", 0.05),
            ("lip_fullness", 0.30),
            ("upper_lip_ratio", 0.17),
            ("forehead_height", -0.17),
            ("feature_level", 0.24),
            ("eye_open", 0.29),
            ("face_taper", -0.29),
            ("neck_width", -0.24),
            ("head_width", 0.06),
            ("upper_lip_height", 0.92),
            ("lower_lip_height", 0.63),
            ("mouth_corner", 0.11),
            ("eye_width", 0.40),
            ("nose_radix", 0.21),
            ("socket_hollow", -0.12),
        ],
    },
    // Women: a narrower nose, wider-set deep eyes, a pointed chin.
    FaceForm {
        name: "keen",
        man: false,
        sculpted_head: 0.26,
        head: [
            -0.59, -0.13, -0.33, -0.05, -0.47, -0.63, -0.11, 0.30, 0.07, -0.17, -0.34, -0.13, 0.26,
            -0.12, -0.10, 0.27, -0.29, 0.21, -0.05, 0.31,
        ],
        sliders: &[
            ("nose_length", -0.06),
            ("nose_tip_up", 0.10),
            ("nose_projection", 0.05),
            ("nostril_flare", -0.51),
            ("nose_bridge_width", -0.75),
            ("eye_spacing", 0.87),
            ("eye_size", 0.29),
            ("eye_tilt", 0.34),
            ("eye_depth", 0.92),
            ("brow_height", 0.10),
            ("brow_ridge", 0.09),
            ("cheekbone_height", 0.13),
            ("cheekbone_width", -0.33),
            ("cheek_fullness", -0.10),
            ("jaw_width", -0.07),
            ("jaw_angle", -0.03),
            ("chin_projection", 0.22),
            ("chin_width", 0.09),
            ("lip_fullness", -0.10),
            ("upper_lip_ratio", 0.14),
            ("mouth_width", 0.17),
            ("forehead_height", -0.32),
            ("face_width", -0.04),
            ("feature_level", 0.31),
            ("eye_open", 0.21),
            ("face_taper", -0.13),
            ("neck_width", -0.20),
            ("face_length", -0.07),
            ("upper_lip_height", 1.18),
            ("lower_lip_height", 0.69),
            ("mouth_corner", -0.10),
            ("eye_width", 0.47),
            ("nose_radix", 0.16),
            ("socket_hollow", -0.17),
        ],
    },
    // Men: a broad, level face with a firm chin.
    FaceForm {
        name: "broad",
        man: true,
        sculpted_head: 0.51,
        head: [
            -0.12, 0.26, 0.25, 0.07, -0.63, -0.17, -0.32, -0.46, 0.08, 0.09, -0.38, -0.26, 0.14,
            -0.33, 0.02, 0.10, -0.27, 0.51, 0.03, 0.20,
        ],
        sliders: &[
            ("nose_length", 0.41),
            ("nose_width", 0.04),
            ("nose_bridge", 0.07),
            ("nose_hump", 0.10),
            ("nose_tip_up", -0.15),
            ("nose_projection", -0.19),
            ("nostril_flare", -0.11),
            ("nose_bridge_width", -0.06),
            ("nose_tip_width", -0.03),
            ("eye_spacing", 0.35),
            ("eye_size", 0.11),
            ("eye_depth", 0.50),
            ("cheekbone_height", 0.07),
            ("cheekbone_width", 0.13),
            ("cheek_fullness", -0.25),
            ("jaw_width", -0.24),
            ("chin_length", 0.14),
            ("chin_projection", 0.61),
            ("chin_width", 0.06),
            ("lip_fullness", 0.13),
            ("upper_lip_ratio", 0.10),
            ("mouth_width", 0.03),
            ("forehead_height", -0.14),
            ("face_width", 0.45),
            ("feature_level", 0.49),
            ("eye_open", 0.14),
            ("face_taper", -0.15),
            ("neck_width", 0.09),
            ("head_width", -0.52),
            ("face_length", -0.06),
            ("upper_lip_height", 0.76),
            ("lower_lip_height", 0.47),
            ("mouth_corner", 0.12),
            ("eye_width", 0.33),
            ("nose_radix", 0.21),
            ("socket_hollow", -0.40),
        ],
    },
    // Men: a leaner, longer face.
    FaceForm {
        name: "spare",
        man: true,
        sculpted_head: 0.39,
        head: [
            -0.27, 0.13, 0.27, -0.10, -0.66, -0.12, -0.47, -0.75, 0.23, 0.19, -0.21, -0.39, 0.18,
            -0.59, 0.06, 0.10, -0.20, 0.65, -0.09, 0.20,
        ],
        sliders: &[
            ("nose_length", 0.44),
            ("nose_bridge", -0.06),
            ("nose_tip_up", -0.07),
            ("nostril_flare", -0.30),
            ("nose_classic", -0.05),
            ("nose_bridge_width", -0.22),
            ("nose_tip_width", -0.08),
            ("eye_spacing", 0.51),
            ("eye_size", 0.18),
            ("eye_tilt", 0.16),
            ("eye_depth", 0.52),
            ("brow_height", -0.05),
            ("brow_ridge", -0.03),
            ("cheekbone_height", 0.18),
            ("cheekbone_width", 0.06),
            ("cheek_fullness", -0.27),
            ("jaw_width", -0.30),
            ("chin_length", 0.26),
            ("chin_projection", 0.43),
            ("lip_fullness", 0.21),
            ("upper_lip_ratio", 0.03),
            ("forehead_height", -0.28),
            ("face_width", 0.45),
            ("feature_level", 0.46),
            ("eye_open", 0.24),
            ("face_taper", -0.17),
            ("head_width", -0.61),
            ("face_length", 0.05),
            ("upper_lip_height", 0.64),
            ("lower_lip_height", 0.38),
            ("mouth_corner", 0.19),
            ("eye_width", 0.33),
            ("nose_radix", 0.08),
            ("socket_hollow", -0.43),
        ],
    },
];

/// The second generation, in the same order: wide almond eyes with a low inner
/// corner, and brow, nose, lips, jaw and chin each set on their own.
pub const REAL_FORMS: [FaceForm; 4] = [
    // Women: an even oval, full lips.
    FaceForm {
        name: "even",
        man: false,
        sculpted_head: 0.45,
        head: [
            -0.42, -0.35, 0.17, -0.76, -0.73, 0.03, 0.07, 0.31, 0.22, 0.37, -0.65, -0.21, 0.06,
            -0.42, -0.21, -0.24, -0.25, 0.92, 0.22, 0.34,
        ],
        sliders: &[
            ("nose_length", 0.05),
            ("nose_width", -0.17),
            ("nose_bridge", -0.08),
            ("nose_hump", 0.16),
            ("nose_tip_up", -0.04),
            ("nose_projection", 0.06),
            ("nostril_flare", -0.21),
            ("nose_classic", 0.05),
            ("nose_bridge_width", -0.45),
            ("eye_spacing", 0.39),
            ("eye_size", 0.14),
            ("eye_tilt", -0.96),
            ("eye_depth", -0.90),
            ("brow_height", 0.19),
            ("brow_ridge", 0.06),
            ("cheekbone_height", -0.37),
            ("cheekbone_width", 0.15),
            ("jaw_width", 0.21),
            ("jaw_angle", 0.11),
            ("chin_length", 0.05),
            ("chin_projection", 0.36),
            ("chin_width", 0.08),
            ("lip_fullness", 1.02),
            ("upper_lip_ratio", 0.24),
            ("mouth_width", -0.09),
            ("forehead_height", -0.37),
            ("face_width", -0.37),
            ("feature_level", 0.38),
            ("eye_open", 0.06),
            ("face_taper", -0.26),
            ("neck_width", -0.82),
            ("head_width", 0.05),
            ("face_length", -0.27),
            ("upper_lip_height", 1.19),
            ("lower_lip_height", 1.23),
            ("mouth_corner", 0.58),
            ("eye_width", 0.41),
            ("nose_radix", 0.33),
            ("socket_hollow", -0.19),
            ("brow_tail", 0.08),
            ("glabella", -0.06),
            ("temple", -0.48),
            ("cheek_line", 0.06),
            ("cheek_front", -0.08),
            ("lid_hood", -0.21),
            ("nose_side", -0.18),
            ("eye_corner_in", 0.52),
            ("eye_corner_out", 0.04),
            ("eye_corner_lift", 0.47),
            ("lid_arch", 0.09),
            ("nostril_height", 0.11),
            ("nose_base", 0.24),
            ("philtrum", -0.24),
            ("chin_crease", 0.37),
            ("chin_side", 0.19),
            ("forehead_slope", 0.14),
            ("skull_height", 0.14),
            ("skull_back", 0.53),
            ("eye_bag", 0.28),
            ("smile_fold", -0.13),
            ("mouth_corner_depth", 0.11),
            ("jowl", -0.20),
            ("chin_under", -0.38),
            ("throat", -0.32),
            ("head_side", -0.58),
            ("forehead_mid", 0.10),
            ("forehead_side", -0.17),
            ("brow_inner", -0.06),
            ("cupid_bow", 0.05),
            ("upper_lip_out", -0.41),
            ("lower_lip_out", -0.62),
            ("lip_side", 0.20),
            ("cheek_mid", -0.07),
            ("jaw_back", -0.28),
            ("jaw_corner", 0.14),
            ("nose_groove", 0.24),
            ("nose_wing", -0.03),
            ("nose_edge", 0.11),
            ("nose_tip_side", 0.04),
            ("nose_tip_ball", 0.16),
            ("nostril_sill", 0.05),
            ("philtrum_dip", 0.03),
            ("lip_under", 0.60),
            ("socket_inner", 0.14),
            ("neck_front", 0.76),
            ("ear_height", 0.78),
            ("ear_size", 0.34),
            ("ear_out", 0.81),
            ("ear_back", 0.64),
            ("ear_free", 1.00),
        ],
    },
    // Women: a narrower nose, wider-set deep eyes, a pointed chin.
    FaceForm {
        name: "fine",
        man: false,
        sculpted_head: 0.15,
        head: [
            -0.61, -0.59, -0.43, -0.72, -0.76, -0.21, -0.11, 0.64, 0.31, -0.12, -0.57, -0.13, 0.48,
            -0.21, -0.15, 0.02, -0.43, 0.44, 0.04, 0.60,
        ],
        sliders: &[
            ("nose_length", -0.16),
            ("nose_width", -0.12),
            ("nose_bridge", -0.04),
            ("nose_hump", -0.04),
            ("nose_tip_up", 0.12),
            ("nostril_flare", -0.51),
            ("nose_classic", -0.06),
            ("nose_bridge_width", -0.93),
            ("eye_spacing", 0.70),
            ("eye_size", 0.13),
            ("eye_tilt", -0.83),
            ("eye_depth", -0.60),
            ("brow_height", 0.23),
            ("cheekbone_height", -0.30),
            ("cheekbone_width", -0.23),
            ("cheek_fullness", -0.18),
            ("jaw_width", 0.27),
            ("jaw_angle", 0.29),
            ("chin_projection", 0.42),
            ("chin_width", 0.15),
            ("lip_fullness", 0.95),
            ("upper_lip_ratio", 0.50),
            ("forehead_height", -0.66),
            ("face_width", -0.29),
            ("feature_level", 0.38),
            ("face_taper", -0.24),
            ("neck_width", -1.21),
            ("head_width", -0.09),
            ("face_length", -0.20),
            ("upper_lip_height", 1.33),
            ("lower_lip_height", 0.91),
            ("mouth_corner", 0.28),
            ("eye_width", 0.38),
            ("nose_radix", 0.13),
            ("socket_hollow", -0.19),
            ("brow_tail", 0.17),
            ("glabella", -0.34),
            ("temple", -0.28),
            ("cheek_line", -0.44),
            ("cheek_front", -0.41),
            ("lid_hood", -0.11),
            ("nose_side", -0.28),
            ("eye_corner_in", 0.54),
            ("eye_corner_out", 0.14),
            ("eye_corner_lift", 0.59),
            ("lid_arch", 0.22),
            ("nostril_height", -0.10),
            ("nose_base", 0.13),
            ("philtrum", -0.65),
            ("chin_crease", 0.14),
            ("chin_side", 0.17),
            ("forehead_slope", 0.22),
            ("skull_height", 0.57),
            ("skull_back", 0.18),
            ("eye_bag", 0.46),
            ("smile_fold", -0.16),
            ("cheek_low", -0.07),
            ("mouth_corner_depth", 0.14),
            ("jowl", -0.70),
            ("chin_under", 0.05),
            ("throat", -0.43),
            ("head_side", -0.63),
            ("forehead_mid", -0.04),
            ("forehead_side", 0.10),
            ("brow_inner", -0.07),
            ("cupid_bow", 0.04),
            ("upper_lip_out", -0.96),
            ("lower_lip_out", -0.80),
            ("lip_side", 0.11),
            ("cheek_mid", -0.40),
            ("jaw_back", -0.10),
            ("jaw_corner", 0.25),
            ("nose_groove", 0.27),
            ("nose_wing", 0.06),
            ("nose_edge", 0.07),
            ("nose_tip_side", 0.03),
            ("nostril_sill", 0.18),
            ("philtrum_dip", 0.10),
            ("lip_under", 0.22),
            ("lip_corner_full", -0.16),
            ("socket_inner", 0.13),
            ("neck_front", 1.19),
            ("ear_height", 1.01),
            ("ear_size", 0.47),
            ("ear_out", 0.82),
            ("ear_back", 0.94),
            ("ear_free", 1.00),
        ],
    },
    // Men: a broad, level face with a firm chin.
    FaceForm {
        name: "firm",
        man: true,
        sculpted_head: 0.59,
        head: [
            -0.80, 1.05, 0.10, -0.45, -0.80, 0.22, -0.27, -0.48, -0.01, 0.65, -0.63, 0.08, 0.27,
            0.07, -0.22, -0.17, 0.07, 0.97, 0.32, 0.09,
        ],
        sliders: &[
            ("nose_length", 0.39),
            ("nose_width", -0.34),
            ("nose_bridge", -0.03),
            ("nose_hump", 0.26),
            ("nose_tip_up", -0.16),
            ("nose_projection", -0.36),
            ("nostril_flare", 0.19),
            ("nose_classic", -0.17),
            ("nose_tip_width", 0.16),
            ("eye_spacing", 0.23),
            ("eye_size", -0.32),
            ("eye_tilt", -0.51),
            ("eye_depth", -0.41),
            ("brow_ridge", -0.26),
            ("cheekbone_height", -0.49),
            ("cheekbone_width", 0.26),
            ("cheek_fullness", -0.24),
            ("jaw_width", -0.54),
            ("jaw_angle", 0.18),
            ("chin_length", 0.20),
            ("chin_projection", 0.54),
            ("chin_width", 0.21),
            ("lip_fullness", 0.82),
            ("upper_lip_ratio", 0.41),
            ("mouth_width", -0.12),
            ("forehead_height", -0.29),
            ("face_width", 0.44),
            ("feature_level", 0.97),
            ("eye_open", -0.47),
            ("face_taper", -0.08),
            ("neck_width", 0.08),
            ("head_width", -0.75),
            ("face_length", -0.37),
            ("upper_lip_height", 1.05),
            ("lower_lip_height", 1.14),
            ("mouth_corner", 0.57),
            ("eye_width", 0.40),
            ("nose_radix", 0.36),
            ("socket_hollow", -0.23),
            ("brow_tail", -0.14),
            ("glabella", -0.16),
            ("temple", -0.59),
            ("cheek_line", -0.47),
            ("cheek_front", 0.27),
            ("nose_side", 0.03),
            ("eye_corner_in", 0.26),
            ("eye_corner_lift", 0.13),
            ("lid_arch", 0.32),
            ("nostril_height", -0.30),
            ("nose_base", 0.27),
            ("philtrum", -0.13),
            ("chin_crease", 0.58),
            ("chin_side", 0.37),
            ("forehead_slope", -0.38),
            ("skull_height", 0.12),
            ("skull_back", 0.10),
            ("cheek_low", -0.14),
            ("mouth_corner_depth", 0.30),
            ("chin_under", -0.14),
            ("throat", 0.23),
            ("head_side", -0.55),
            ("forehead_mid", -0.49),
            ("forehead_side", -0.58),
            ("brow_inner", 0.25),
            ("cupid_bow", -0.06),
            ("upper_lip_out", -0.64),
            ("lower_lip_out", -0.40),
            ("lip_side", 0.05),
            ("jaw_back", -0.20),
            ("jaw_corner", 0.15),
            ("nose_groove", -0.03),
            ("nose_wing", -0.06),
            ("nose_tip_side", 0.17),
            ("nose_tip_ball", 0.40),
            ("nostril_sill", 0.33),
            ("lip_under", 0.30),
            ("lip_corner_full", 0.14),
            ("socket_inner", 0.07),
            ("neck_front", 0.20),
            ("ear_height", -0.29),
            ("ear_size", -0.20),
            ("ear_out", 0.77),
            ("ear_free", 1.00),
        ],
    },
    // Men: a leaner, longer face.
    FaceForm {
        name: "long",
        man: true,
        sculpted_head: 0.50,
        head: [
            -1.27, 1.01, 0.05, -0.86, -0.53, 0.49, -0.47, -0.73, 0.26, 0.86, -0.44, -0.04, 0.19,
            -0.10, -0.18, -0.20, 0.01, 1.10, 0.12, -0.01,
        ],
        sliders: &[
            ("nose_length", 0.71),
            ("nose_width", -0.22),
            ("nose_bridge", -0.20),
            ("nose_hump", 0.05),
            ("nose_tip_up", 0.18),
            ("nostril_flare", 0.06),
            ("nose_classic", -0.03),
            ("nose_bridge_width", -0.19),
            ("eye_spacing", 0.36),
            ("eye_size", -0.31),
            ("eye_tilt", -0.42),
            ("eye_depth", -0.29),
            ("brow_height", -0.13),
            ("brow_ridge", -0.28),
            ("cheekbone_height", -0.30),
            ("cheekbone_width", 0.16),
            ("cheek_fullness", -0.53),
            ("jaw_width", -0.39),
            ("jaw_angle", 0.39),
            ("chin_length", 0.50),
            ("chin_projection", 0.30),
            ("chin_width", 0.15),
            ("lip_fullness", 0.63),
            ("upper_lip_ratio", 0.64),
            ("forehead_height", -0.40),
            ("face_width", 0.38),
            ("feature_level", 1.01),
            ("eye_open", -0.45),
            ("face_taper", -0.09),
            ("neck_width", -0.48),
            ("head_width", -0.96),
            ("face_length", -0.24),
            ("upper_lip_height", 1.04),
            ("lower_lip_height", 0.95),
            ("mouth_corner", 0.75),
            ("eye_width", 0.38),
            ("nose_radix", 0.24),
            ("socket_hollow", -0.23),
            ("brow_tail", -0.35),
            ("glabella", 0.18),
            ("temple", -0.75),
            ("cheek_line", -0.06),
            ("cheek_front", -0.34),
            ("lid_hood", 0.03),
            ("eye_corner_in", 0.26),
            ("eye_corner_out", 0.08),
            ("eye_corner_lift", 0.26),
            ("lid_arch", 0.36),
            ("nostril_height", 0.03),
            ("nose_base", -0.03),
            ("philtrum", 0.31),
            ("chin_crease", 0.19),
            ("chin_side", 0.40),
            ("forehead_slope", -0.51),
            ("skull_height", 0.11),
            ("skull_back", 0.12),
            ("eye_bag", 0.17),
            ("smile_fold", 0.53),
            ("mouth_corner_depth", -0.05),
            ("jowl", 0.11),
            ("chin_under", -0.21),
            ("throat", 0.32),
            ("head_side", -0.59),
            ("forehead_mid", -0.34),
            ("forehead_side", -0.83),
            ("brow_inner", 0.31),
            ("cupid_bow", -0.16),
            ("upper_lip_out", -0.61),
            ("lower_lip_out", -0.05),
            ("lip_side", -0.14),
            ("cheek_mid", -0.35),
            ("jaw_back", 0.21),
            ("jaw_corner", 0.34),
            ("nose_wing", -0.07),
            ("nose_edge", -0.07),
            ("nose_tip_side", 0.07),
            ("nose_tip_ball", 0.11),
            ("nostril_sill", 0.52),
            ("philtrum_dip", -0.07),
            ("lip_under", 0.16),
            ("lip_corner_full", -0.11),
            ("socket_inner", -0.05),
            ("neck_front", 0.41),
            ("ear_height", -0.53),
            ("ear_out", 0.21),
            ("ear_back", 0.22),
            ("ear_free", 1.00),
        ],
    },
];

/// Head weights of the average woman (`sex` 0) or man (1), as people are built
/// with.
#[must_use]
pub fn average_head(sex: f32) -> [f32; HEAD_COMPONENTS] {
    let mut h = [0.0; HEAD_COMPONENTS];
    let w = 1.0 - sex.clamp(0.0, 1.0);
    (h[0], h[1]) = (-1.6 * w, -1.4 * w);
    h
}

/// A face between the two forms of a sex.
#[derive(Debug, Clone, PartialEq)]
pub struct FormMix {
    /// Learned head identity weights.
    pub head: [f32; HEAD_COMPONENTS],
    /// Share of the CC0 head sculpt.
    pub sculpted_head: f32,
    /// The sliders.
    pub sculpt: FaceSculpt,
    /// A scanned head ([`foreplay_people::ScanFaces`] numbers) in place of the
    /// learned head and the CC0 sculpt.
    pub scan: Option<&'static [f32; IDENTITY]>,
}

impl FormMix {
    /// Between the first-generation [`FACE_FORMS`]. `t` = 0 is the first form,
    /// 1 the second; -0.5 .. 1.5 still gives sound faces.
    #[must_use]
    pub fn new(man: bool, t: f32) -> Self {
        Self::between(&FACE_FORMS, man, t)
    }

    /// Between the second-generation [`REAL_FORMS`], as [`FormMix::new`].
    #[must_use]
    pub fn real(man: bool, t: f32) -> Self {
        Self::between(&REAL_FORMS, man, t)
    }

    /// One form as it is.
    #[must_use]
    pub fn of(form: &FaceForm) -> Self {
        let mut mix = Self {
            head: form.head,
            sculpted_head: form.sculpted_head,
            sculpt: FaceSculpt::default(),
            scan: None,
        };
        for &(name, v) in form.sliders {
            mix.add(name, v);
        }
        mix
    }

    /// A form over a scanned head.
    #[must_use]
    pub fn scanned(form: &'static crate::face_lifelike::ScanForm) -> Self {
        let mut mix = Self {
            head: [0.0; HEAD_COMPONENTS],
            sculpted_head: 0.0,
            sculpt: FaceSculpt::default(),
            scan: Some(&form.scan),
        };
        for &(name, v) in form.sliders {
            mix.add(name, v);
        }
        mix
    }

    fn between(forms: &[FaceForm; 4], man: bool, t: f32) -> Self {
        let i = if man { 2 } else { 0 };
        let mut mix = Self {
            head: [0.0; HEAD_COMPONENTS],
            sculpted_head: 0.0,
            sculpt: FaceSculpt::default(),
            scan: None,
        };
        for (form, w) in [(&forms[i], 1.0 - t), (&forms[i + 1], t)] {
            for (h, f) in mix.head.iter_mut().zip(form.head) {
                *h += w * f;
            }
            mix.sculpted_head += w * form.sculpted_head;
            for &(name, v) in form.sliders {
                mix.add(name, w * v);
            }
        }
        mix
    }

    /// Adds to one slider; false if there is no such control.
    pub fn add(&mut self, name: &str, by: f32) -> bool {
        let now = self.sculpt.get(name).unwrap_or(0.0);
        self.sculpt.set(name, now + by)
    }

    /// Adds `amount` of another face (its learned head and sliders), such as a
    /// ready preset's.
    pub fn add_face(&mut self, head: &[f32; HEAD_COMPONENTS], sculpt: &FaceSculpt, amount: f32) {
        for (h, o) in self.head.iter_mut().zip(head) {
            *h += amount * o;
        }
        for name in SCULPT_CONTROLS {
            self.add(name, amount * sculpt.get(name).unwrap_or(0.0));
        }
    }

    /// Gives a person this face in place of the average one of their sex (their
    /// own `face_variety` stays on top). Build the person with
    /// `sculpted_head: self.sculpted_head` in the recipe, or a scanned one with
    /// [`Person::with_scan_face`] and `scan_face: 1.0`.
    pub fn apply(&self, person: &mut Person) {
        if self.scan.is_some() {
            crate::people_bridge::sculpt_face(person, &self.sculpt);
            return;
        }
        let b = Basis::builtin();
        let mut d = vec![[0.0_f32; 3]; b.base.len()];
        let k = person.rest_height() / (crate::face_sculpt::MEAN_HEIGHT_CM * 0.01);
        let mut head = self.head;
        for (h, m) in head.iter_mut().zip(average_head(person.recipe.sex)) {
            *h -= m;
        }
        b.head.add_into(&mut d, &head, k);
        person.add_rest_offsets(&d);
        crate::people_bridge::sculpt_face(person, &self.sculpt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forms_name_real_controls_in_range() {
        for f in FACE_FORMS.iter().chain(&REAL_FORMS) {
            for (name, v) in f.sliders {
                assert!(SCULPT_CONTROLS.contains(name), "{}: {name}", f.name);
                assert!(v.abs() <= 1.5, "{}: {name} {v}", f.name);
            }
            assert!(f.head.iter().all(|h| h.abs() < 2.0));
        }
    }

    #[test]
    fn a_mix_runs_from_one_form_to_the_other() {
        let (a, m, b) = (
            FormMix::new(false, 0.0),
            FormMix::new(false, 0.5),
            FormMix::new(false, 1.0),
        );
        assert_eq!(a.head, FACE_FORMS[0].head);
        for i in 0..HEAD_COMPONENTS {
            assert!((m.head[i] - 0.5 * (a.head[i] + b.head[i])).abs() < 1e-5);
        }
        let get = |f: &FormMix| f.sculpt.get("eye_spacing").unwrap();
        assert!(get(&a) < get(&m) && get(&m) < get(&b));
    }
}
