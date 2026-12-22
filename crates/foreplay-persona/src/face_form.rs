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
        sculpted_head: 0.40,
        head: [
            -0.56, -0.47, 0.31, -0.65, -0.74, 0.00, 0.07, 0.29, 0.19, 0.30, -0.46, -0.46, -0.10,
            -0.72, -0.07, -0.18, -0.48, 0.86, 0.36, 0.41,
        ],
        sliders: &[
            ("nose_length", -0.19),
            ("nose_width", -0.03),
            ("nose_bridge", -0.15),
            ("nose_hump", 0.06),
            ("nose_tip_up", -0.05),
            ("nose_projection", -0.14),
            ("nostril_flare", -0.36),
            ("nose_classic", 0.09),
            ("nose_bridge_width", -0.61),
            ("eye_spacing", 0.37),
            ("eye_size", 0.32),
            ("eye_tilt", -1.29),
            ("eye_depth", -0.61),
            ("brow_height", 0.21),
            ("brow_ridge", 0.06),
            ("cheekbone_height", 0.06),
            ("cheekbone_width", 0.05),
            ("cheek_fullness", -0.15),
            ("jaw_width", 0.28),
            ("jaw_angle", 0.14),
            ("chin_length", 0.07),
            ("chin_projection", 0.25),
            ("chin_width", 0.19),
            ("lip_fullness", 0.54),
            ("forehead_height", -0.44),
            ("face_width", -0.42),
            ("feature_level", 0.14),
            ("eye_open", 0.82),
            ("face_taper", -0.22),
            ("neck_width", -0.80),
            ("head_width", 0.04),
            ("face_length", -0.19),
            ("upper_lip_height", 1.33),
            ("lower_lip_height", 0.85),
            ("mouth_corner", 0.67),
            ("eye_width", 0.19),
            ("nose_radix", 0.25),
            ("socket_hollow", -0.20),
            ("brow_tail", 0.07),
            ("glabella", -0.08),
            ("temple", -0.45),
            ("cheek_line", 0.11),
            ("cheek_front", -0.26),
            ("lid_hood", -0.21),
            ("nose_side", -0.09),
            ("eye_corner_in", 0.50),
            ("eye_corner_out", 0.07),
            ("eye_corner_lift", 0.90),
            ("nostril_height", 0.23),
            ("philtrum", -0.53),
            ("chin_crease", 0.46),
            ("chin_side", 0.29),
            ("forehead_slope", 0.26),
            ("skull_height", 0.09),
            ("skull_back", 0.52),
            ("eye_bag", 0.14),
            ("smile_fold", 0.08),
            ("mouth_corner_depth", 0.14),
            ("jowl", -0.17),
            ("chin_under", -0.36),
            ("throat", -0.44),
            ("head_side", -0.61),
            ("forehead_mid", 0.12),
            ("forehead_side", -0.10),
            ("brow_inner", -0.09),
            ("cupid_bow", 0.25),
            ("upper_lip_out", -0.34),
            ("lower_lip_out", -0.72),
            ("lip_side", 0.38),
            ("cheek_mid", -0.26),
            ("jaw_back", -0.19),
            ("jaw_corner", 0.19),
            ("neck_front", 0.69),
            ("ear_height", 0.89),
            ("ear_size", 0.43),
            ("ear_out", 0.85),
            ("ear_back", 0.66),
        ],
    },
    // Women: a narrower nose, wider-set deep eyes, a pointed chin.
    FaceForm {
        name: "fine",
        man: false,
        sculpted_head: 0.13,
        head: [
            -0.86, -0.61, -0.36, -0.71, -0.74, -0.29, -0.07, 0.70, 0.28, -0.30, -0.35, -0.27, 0.29,
            -0.57, -0.06, 0.06, -0.56, 0.54, 0.16, 0.56,
        ],
        sliders: &[
            ("nose_length", -0.36),
            ("nose_width", 0.07),
            ("nose_bridge", -0.09),
            ("nose_hump", -0.16),
            ("nose_tip_up", 0.16),
            ("nose_projection", -0.21),
            ("nostril_flare", -0.64),
            ("nose_bridge_width", -1.06),
            ("eye_spacing", 0.67),
            ("eye_size", 0.30),
            ("eye_tilt", -1.14),
            ("eye_depth", -0.34),
            ("brow_height", 0.22),
            ("cheekbone_height", 0.28),
            ("cheekbone_width", -0.31),
            ("cheek_fullness", -0.35),
            ("jaw_width", 0.28),
            ("jaw_angle", 0.35),
            ("chin_projection", 0.09),
            ("chin_width", 0.34),
            ("lip_fullness", 0.14),
            ("upper_lip_ratio", 0.31),
            ("mouth_width", 0.06),
            ("forehead_height", -0.66),
            ("face_width", -0.31),
            ("feature_level", 0.26),
            ("eye_open", 0.71),
            ("face_taper", -0.23),
            ("neck_width", -1.20),
            ("head_width", -0.15),
            ("face_length", -0.15),
            ("upper_lip_height", 1.38),
            ("lower_lip_height", 0.78),
            ("mouth_corner", 0.30),
            ("eye_width", 0.16),
            ("nose_radix", 0.03),
            ("socket_hollow", -0.20),
            ("brow_tail", 0.16),
            ("glabella", -0.35),
            ("temple", -0.27),
            ("cheek_line", -0.44),
            ("cheek_front", -0.58),
            ("lid_hood", -0.10),
            ("nose_side", -0.19),
            ("eye_corner_in", 0.52),
            ("eye_corner_out", 0.16),
            ("eye_corner_lift", 0.96),
            ("lid_arch", 0.14),
            ("nostril_height", -0.11),
            ("nose_base", -0.14),
            ("philtrum", -0.93),
            ("chin_crease", 0.28),
            ("chin_side", 0.17),
            ("forehead_slope", 0.27),
            ("skull_height", 0.57),
            ("skull_back", 0.17),
            ("eye_bag", 0.37),
            ("cheek_low", -0.07),
            ("mouth_corner_depth", 0.08),
            ("jowl", -0.74),
            ("throat", -0.40),
            ("head_side", -0.65),
            ("forehead_side", 0.13),
            ("brow_inner", -0.08),
            ("cupid_bow", 0.40),
            ("upper_lip_out", -0.84),
            ("lower_lip_out", -0.75),
            ("lip_side", 0.44),
            ("cheek_mid", -0.61),
            ("jaw_corner", 0.30),
            ("neck_front", 1.16),
            ("ear_height", 1.13),
            ("ear_size", 0.52),
            ("ear_out", 0.84),
            ("ear_back", 0.93),
        ],
    },
    // Men: a broad, level face with a firm chin.
    FaceForm {
        name: "firm",
        man: true,
        sculpted_head: 0.46,
        head: [
            -0.95, 0.90, 0.17, -0.32, -0.77, 0.15, -0.34, -0.57, -0.04, 0.58, -0.44, -0.16, 0.10,
            -0.12, -0.01, -0.15, -0.16, 0.94, 0.48, 0.16,
        ],
        sliders: &[
            ("nose_length", 0.07),
            ("nose_width", -0.21),
            ("nose_bridge", -0.16),
            ("nose_hump", 0.13),
            ("nose_tip_up", -0.19),
            ("nose_projection", -0.58),
            ("nostril_flare", 0.06),
            ("nose_classic", -0.21),
            ("nose_bridge_width", -0.18),
            ("nose_tip_width", 0.13),
            ("eye_spacing", 0.25),
            ("eye_size", 0.22),
            ("eye_tilt", -1.21),
            ("eye_depth", -0.55),
            ("brow_ridge", -0.33),
            ("cheekbone_height", -0.10),
            ("cheekbone_width", 0.16),
            ("cheek_fullness", -0.52),
            ("jaw_width", -0.53),
            ("jaw_angle", 0.18),
            ("chin_length", 0.18),
            ("chin_projection", 0.54),
            ("chin_width", 0.23),
            ("lip_fullness", 0.38),
            ("upper_lip_ratio", 0.24),
            ("forehead_height", -0.29),
            ("face_width", 0.32),
            ("feature_level", 0.83),
            ("eye_open", 0.73),
            ("face_taper", -0.08),
            ("neck_width", 0.19),
            ("head_width", -0.82),
            ("face_length", -0.38),
            ("upper_lip_height", 1.26),
            ("lower_lip_height", 0.61),
            ("mouth_corner", 0.75),
            ("eye_width", 0.27),
            ("nose_radix", 0.11),
            ("socket_hollow", -0.21),
            ("brow_tail", -0.12),
            ("glabella", -0.27),
            ("temple", -0.54),
            ("cheek_line", -0.49),
            ("cheek_front", -0.04),
            ("lid_hood", -0.18),
            ("nose_side", 0.12),
            ("eye_corner_in", 0.42),
            ("eye_corner_out", 0.05),
            ("eye_corner_lift", 0.83),
            ("nostril_height", -0.09),
            ("nose_base", -0.11),
            ("philtrum", -0.59),
            ("chin_crease", 0.67),
            ("chin_side", 0.49),
            ("forehead_slope", -0.36),
            ("skull_height", 0.12),
            ("skull_back", 0.11),
            ("eye_bag", -0.14),
            ("smile_fold", 0.30),
            ("cheek_low", -0.13),
            ("mouth_corner_depth", 0.23),
            ("chin_under", -0.11),
            ("throat", 0.10),
            ("head_side", -0.57),
            ("forehead_mid", -0.51),
            ("forehead_side", -0.54),
            ("brow_inner", 0.21),
            ("cupid_bow", 0.16),
            ("upper_lip_out", -0.68),
            ("lower_lip_out", -0.63),
            ("lip_side", 0.32),
            ("cheek_mid", -0.21),
            ("jaw_back", -0.06),
            ("jaw_corner", 0.18),
            ("neck_front", 0.07),
            ("ear_height", -0.04),
            ("ear_size", -0.15),
            ("ear_out", 0.82),
            ("ear_back", -0.10),
        ],
    },
    // Men: a leaner, longer face.
    FaceForm {
        name: "long",
        man: true,
        sculpted_head: 0.39,
        head: [
            -1.44, 0.83, 0.16, -0.68, -0.51, 0.46, -0.54, -0.86, 0.28, 0.79, -0.23, -0.37, 0.02,
            -0.35, 0.04, -0.18, -0.30, 1.12, 0.26, 0.09,
        ],
        sliders: &[
            ("nose_length", 0.21),
            ("nose_width", -0.04),
            ("nose_bridge", -0.31),
            ("nose_hump", -0.14),
            ("nose_tip_up", 0.06),
            ("nose_projection", -0.38),
            ("nostril_flare", -0.09),
            ("nose_classic", -0.06),
            ("nose_bridge_width", -0.43),
            ("eye_spacing", 0.37),
            ("eye_size", 0.23),
            ("eye_tilt", -1.16),
            ("eye_depth", -0.45),
            ("brow_height", -0.16),
            ("brow_ridge", -0.36),
            ("cheekbone_height", 0.13),
            ("cheek_fullness", -0.88),
            ("jaw_width", -0.36),
            ("jaw_angle", 0.39),
            ("chin_length", 0.43),
            ("chin_projection", 0.40),
            ("chin_width", 0.14),
            ("lip_fullness", 0.21),
            ("upper_lip_ratio", 0.43),
            ("mouth_width", 0.11),
            ("forehead_height", -0.39),
            ("face_width", 0.27),
            ("feature_level", 0.86),
            ("eye_open", 0.76),
            ("face_taper", -0.07),
            ("neck_width", -0.37),
            ("head_width", -1.02),
            ("face_length", -0.25),
            ("upper_lip_height", 1.32),
            ("lower_lip_height", 0.49),
            ("mouth_corner", 0.99),
            ("eye_width", 0.25),
            ("nose_radix", -0.15),
            ("socket_hollow", -0.20),
            ("brow_tail", -0.35),
            ("glabella", 0.04),
            ("temple", -0.69),
            ("cheek_line", -0.06),
            ("cheek_front", -0.71),
            ("lid_hood", -0.17),
            ("nose_side", 0.11),
            ("eye_corner_in", 0.42),
            ("eye_corner_out", 0.10),
            ("eye_corner_lift", 0.91),
            ("lid_arch", 0.03),
            ("nostril_height", 0.19),
            ("nose_base", -0.32),
            ("philtrum", -0.15),
            ("chin_crease", 0.27),
            ("chin_side", 0.56),
            ("forehead_slope", -0.46),
            ("skull_height", 0.08),
            ("skull_back", 0.10),
            ("smile_fold", 0.85),
            ("mouth_corner_depth", -0.07),
            ("jowl", 0.15),
            ("chin_under", -0.12),
            ("throat", 0.16),
            ("head_side", -0.58),
            ("forehead_mid", -0.38),
            ("forehead_side", -0.77),
            ("brow_inner", 0.26),
            ("cupid_bow", 0.09),
            ("upper_lip_out", -0.74),
            ("lower_lip_out", -0.18),
            ("lip_side", 0.14),
            ("cheek_mid", -0.60),
            ("jaw_back", 0.35),
            ("jaw_corner", 0.37),
            ("neck_front", 0.26),
            ("ear_height", -0.31),
            ("ear_size", 0.04),
            ("ear_out", 0.28),
            ("ear_back", 0.18),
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

    fn between(forms: &[FaceForm; 4], man: bool, t: f32) -> Self {
        let i = if man { 2 } else { 0 };
        let mut mix = Self {
            head: [0.0; HEAD_COMPONENTS],
            sculpted_head: 0.0,
            sculpt: FaceSculpt::default(),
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
    /// `sculpted_head: self.sculpted_head` in the recipe.
    pub fn apply(&self, person: &mut Person) {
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
