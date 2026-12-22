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
        sculpted_head: 0.44,
        head: [
            -0.69, -0.08, 0.07, -0.19, -0.35, -0.41, -0.06, 0.27, 0.03, 0.33, -0.55, -0.60, 0.12,
            -0.56, 0.09, -0.07, -0.77, 0.73, 0.25, 0.40,
        ],
        sliders: &[
            ("nose_length", -0.17),
            ("nose_width", -0.05),
            ("nose_bridge", -0.04),
            ("nose_hump", 0.12),
            ("nostril_flare", -0.33),
            ("nose_classic", 0.05),
            ("nose_bridge_width", -0.56),
            ("eye_spacing", 0.46),
            ("eye_size", -0.11),
            ("eye_tilt", -1.06),
            ("eye_depth", -0.49),
            ("brow_height", 0.23),
            ("cheekbone_height", -0.09),
            ("cheekbone_width", -0.05),
            ("cheek_fullness", -0.10),
            ("jaw_width", 0.05),
            ("jaw_angle", -0.09),
            ("chin_projection", 0.43),
            ("chin_width", 0.27),
            ("lip_fullness", 0.16),
            ("upper_lip_ratio", 0.30),
            ("mouth_width", -0.04),
            ("forehead_height", -0.64),
            ("face_width", -0.30),
            ("feature_level", 0.08),
            ("eye_open", 0.91),
            ("face_taper", -0.33),
            ("neck_width", -0.24),
            ("head_width", -0.06),
            ("face_length", -0.10),
            ("upper_lip_height", 1.35),
            ("lower_lip_height", 0.95),
            ("mouth_corner", 0.21),
            ("eye_width", 0.19),
            ("nose_radix", 0.23),
            ("socket_hollow", -0.21),
            ("brow_tail", 0.12),
            ("glabella", -0.13),
            ("temple", -0.42),
            ("cheek_line", 0.22),
            ("cheek_front", -0.26),
            ("lid_hood", -0.14),
            ("eye_corner_in", 1.09),
            ("eye_corner_out", 0.36),
            ("eye_corner_lift", 0.75),
            ("nostril_height", 0.19),
            ("philtrum", -0.37),
            ("chin_crease", 0.34),
            ("chin_side", 0.36),
            ("forehead_slope", 0.18),
            ("skull_height", -0.21),
            ("skull_back", 0.63),
        ],
    },
    // Women: a narrower nose, wider-set deep eyes, a pointed chin.
    FaceForm {
        name: "fine",
        man: false,
        sculpted_head: 0.15,
        head: [
            -0.73, -0.33, -0.51, -0.13, -0.47, -0.67, -0.16, 0.74, -0.02, -0.19, -0.43, -0.44,
            0.47, -0.44, -0.01, 0.39, -0.65, 0.41, 0.09, 0.51,
        ],
        sliders: &[
            ("nose_length", -0.26),
            ("nose_width", 0.06),
            ("nose_bridge", 0.04),
            ("nose_hump", -0.10),
            ("nose_tip_up", 0.23),
            ("nostril_flare", -0.70),
            ("nose_classic", -0.05),
            ("nose_bridge_width", -1.03),
            ("eye_spacing", 0.77),
            ("eye_size", -0.12),
            ("eye_tilt", -0.90),
            ("eye_depth", -0.24),
            ("brow_height", 0.24),
            ("brow_ridge", -0.04),
            ("cheekbone_width", -0.47),
            ("cheek_fullness", -0.29),
            ("jaw_angle", -0.07),
            ("chin_length", 0.04),
            ("chin_projection", 0.15),
            ("chin_width", 0.42),
            ("lip_fullness", -0.46),
            ("upper_lip_ratio", 0.38),
            ("mouth_width", 0.07),
            ("forehead_height", -0.79),
            ("face_width", -0.30),
            ("feature_level", 0.18),
            ("eye_open", 0.81),
            ("face_taper", -0.09),
            ("neck_width", -0.06),
            ("head_width", -0.03),
            ("face_length", -0.12),
            ("upper_lip_height", 1.38),
            ("lower_lip_height", 1.03),
            ("mouth_corner", -0.25),
            ("eye_width", 0.15),
            ("nose_radix", 0.04),
            ("socket_hollow", -0.21),
            ("brow_tail", 0.20),
            ("glabella", -0.39),
            ("temple", -0.27),
            ("cheek_line", -0.16),
            ("cheek_front", -0.48),
            ("lid_hood", -0.04),
            ("nose_side", -0.15),
            ("eye_corner_in", 1.11),
            ("eye_corner_out", 0.46),
            ("eye_corner_lift", 0.84),
            ("lid_arch", 0.15),
            ("nostril_height", -0.18),
            ("nose_base", -0.08),
            ("philtrum", -0.82),
            ("chin_crease", 0.28),
            ("chin_side", 0.40),
            ("forehead_slope", 0.17),
            ("skull_height", 0.35),
            ("skull_back", 0.21),
        ],
    },
    // Men: a broad, level face with a firm chin.
    FaceForm {
        name: "firm",
        man: true,
        sculpted_head: 0.54,
        head: [
            -0.36, 0.58, 0.24, -0.15, -0.87, 0.01, -0.26, -0.54, -0.10, 0.42, -0.58, -0.28, 0.23,
            -0.27, 0.18, 0.02, -0.45, 0.88, 0.36, 0.32,
        ],
        sliders: &[
            ("nose_length", 0.27),
            ("nose_width", -0.22),
            ("nose_hump", 0.20),
            ("nose_tip_up", -0.17),
            ("nose_projection", -0.38),
            ("nostril_flare", 0.03),
            ("nose_classic", -0.33),
            ("nose_bridge_width", -0.16),
            ("nose_tip_width", 0.11),
            ("eye_spacing", 0.32),
            ("eye_size", -0.19),
            ("eye_tilt", -0.99),
            ("eye_depth", -0.43),
            ("brow_ridge", -0.14),
            ("cheekbone_height", -0.12),
            ("cheekbone_width", 0.05),
            ("cheek_fullness", -0.33),
            ("jaw_width", -0.61),
            ("jaw_angle", 0.20),
            ("chin_length", 0.16),
            ("chin_projection", 0.58),
            ("chin_width", 0.26),
            ("upper_lip_ratio", 0.17),
            ("mouth_width", -0.08),
            ("forehead_height", -0.14),
            ("face_width", 0.46),
            ("feature_level", 0.66),
            ("eye_open", 0.83),
            ("face_taper", -0.18),
            ("neck_width", 0.19),
            ("head_width", -0.63),
            ("face_length", -0.20),
            ("upper_lip_height", 1.32),
            ("lower_lip_height", 0.82),
            ("mouth_corner", 0.24),
            ("eye_width", 0.27),
            ("nose_radix", 0.19),
            ("socket_hollow", -0.22),
            ("glabella", -0.19),
            ("temple", -0.44),
            ("cheek_line", -0.48),
            ("cheek_front", -0.08),
            ("lid_hood", -0.13),
            ("nose_side", 0.14),
            ("eye_corner_in", 1.03),
            ("eye_corner_out", 0.34),
            ("eye_corner_lift", 0.69),
            ("lid_arch", 0.03),
            ("nostril_height", -0.28),
            ("nose_base", 0.10),
            ("philtrum", -0.45),
            ("chin_crease", 0.59),
            ("chin_side", 0.35),
            ("forehead_slope", -0.34),
            ("skull_back", 0.52),
        ],
    },
    // Men: a leaner, longer face.
    FaceForm {
        name: "long",
        man: true,
        sculpted_head: 0.49,
        head: [
            -0.59, 0.31, 0.35, -0.53, -0.69, 0.28, -0.51, -0.90, 0.18, 0.51, -0.35, -0.43, 0.40,
            -0.66, 0.33, 0.12, -0.42, 1.15, 0.26, 0.45,
        ],
        sliders: &[
            ("nose_length", 0.46),
            ("nose_width", -0.06),
            ("nose_bridge", -0.13),
            ("nose_hump", -0.08),
            ("nose_tip_up", 0.18),
            ("nose_projection", -0.08),
            ("nostril_flare", -0.20),
            ("nose_classic", -0.16),
            ("nose_bridge_width", -0.41),
            ("nose_tip_width", -0.05),
            ("eye_spacing", 0.43),
            ("eye_size", -0.16),
            ("eye_tilt", -0.93),
            ("eye_depth", -0.35),
            ("brow_height", -0.18),
            ("brow_ridge", -0.13),
            ("cheekbone_height", 0.17),
            ("cheekbone_width", -0.18),
            ("cheek_fullness", -0.45),
            ("jaw_width", -0.62),
            ("jaw_angle", 0.12),
            ("chin_length", 0.36),
            ("chin_projection", 0.37),
            ("chin_width", 0.08),
            ("lip_fullness", 0.31),
            ("upper_lip_ratio", -0.07),
            ("mouth_width", -0.05),
            ("forehead_height", -0.33),
            ("face_width", 0.45),
            ("feature_level", 0.57),
            ("eye_open", 0.86),
            ("face_taper", -0.21),
            ("head_width", -0.79),
            ("upper_lip_height", 1.28),
            ("lower_lip_height", 0.68),
            ("mouth_corner", 0.45),
            ("eye_width", 0.24),
            ("nose_radix", -0.05),
            ("socket_hollow", -0.21),
            ("brow_tail", -0.21),
            ("glabella", 0.14),
            ("temple", -0.54),
            ("cheek_front", -0.63),
            ("lid_hood", -0.12),
            ("nose_side", 0.13),
            ("eye_corner_in", 1.03),
            ("eye_corner_out", 0.40),
            ("eye_corner_lift", 0.77),
            ("lid_arch", 0.06),
            ("nostril_height", -0.06),
            ("nose_base", -0.10),
            ("philtrum", 0.06),
            ("chin_crease", 0.19),
            ("chin_side", 0.24),
            ("forehead_slope", -0.26),
            ("skull_height", -0.08),
            ("skull_back", 0.59),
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
