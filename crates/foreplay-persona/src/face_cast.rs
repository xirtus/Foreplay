// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The house cast: ready people with fixed faces, hair and colours, in named
//! sets ([`CAST_SETS`]): "cavepeople" (soft, light-hearted) and "neighbours"
//! (true to life).
//!
//! Each [`CastMember`] is a set of [`FaceSculpt`] sliders over the shared base
//! head, so a game can ask for "Rosa" by name and always get the same face:
//!
//! ```
//! use foreplay_persona::face_cast::{cast_member, cast_person};
//! let rosa = cast_person(cast_member("Rosa").unwrap()).unwrap();
//! assert!(rosa.height_m > 1.5);
//! ```

use crate::face_sculpt::FaceSculpt;
use crate::face_space::{FaceParams, IrisColour, face_preset};
use crate::people_bridge::{FACE_LOOKS, FaceLook, sculpt_face};
use crate::scalp_hair::HairStyle;
use bevy_math::Vec3;
use foreplay_people::{Hair, Person, PersonError, PersonRecipe};

/// One ready person.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastMember {
    /// Name to ask for.
    pub name: &'static str,
    /// Built on the male base (otherwise female).
    pub man: bool,
    /// Index into [`crate::FACE_PRESETS`] for the learned head under the sliders.
    pub base: usize,
    /// Shared sliders.
    pub look: &'static FaceLook,
    /// Keep the ready face's own sliders under the look (it replaces the ones it names).
    pub keep_base: bool,
    /// This person's own sliders; they replace the look's.
    pub own: &'static [(&'static str, f32)],
    /// Share of the CC0 head sculpt.
    pub sculpted_head: f32,
    /// 0 very fair .. 1 very deep.
    pub skin_tone: f32,
    /// Beard stubble, 0 .. 1.
    pub stubble: f32,
    /// Eye colour.
    pub iris: IrisColour,
    /// Cut.
    pub hair: HairStyle,
    /// Linear hair colour.
    pub hair_colour: [f32; 3],
    /// Linear top colour.
    pub top: [f32; 3],
    /// Brows, lashes, colour in the skin.
    pub groom: Groom,
}

/// The small things that make a face read as real.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Groom {
    /// Fuller, darker brows, 0 .. 1.
    pub brows: f32,
    /// Denser lashes, 0 .. 1.
    pub lashes: f32,
    /// Redness of nose, cheeks and lids, 0 .. 1.
    pub flush: f32,
    /// Lip colour, 0 bare .. 1 deep red.
    pub lips: f32,
    /// Freckle density, 0 .. 1.
    pub freckles: f32,
    /// Dark roots under dyed hair, 0 .. 1.
    pub dark_roots: f32,
    /// Upper lid rest, 0 wide open .. 1 closed.
    pub lids: f32,
    /// Age in years.
    pub age: f32,
}

/// The "cavepeople" keep the plain finish.
const PLAIN: Groom = Groom {
    brows: 0.0,
    lashes: 0.0,
    flush: 0.0,
    lips: 0.0,
    freckles: 0.0,
    dark_roots: 0.0,
    lids: 0.2,
    age: 28.0,
};

/// Women: slim nose, mouth, jaw and neck.
const GENTLE: FaceLook = FaceLook {
    name: "gentle",
    sculpted_head: 0.0,
    sliders: &[
        ("head_width", -0.9),
        ("feature_level", -0.75),
        ("eye_open", 0.65),
        ("eye_size", 0.35),
        ("face_taper", 0.7),
        ("neck_width", -0.9),
        ("nose_width", -0.8),
        ("nostril_flare", -0.35),
        ("nose_bridge_width", -0.45),
        ("nose_tip_width", -0.6),
        ("nose_tip_up", 0.35),
        ("mouth_width", -0.6),
        ("lip_fullness", 0.6),
        ("chin_width", -0.6),
        ("jaw_width", -0.5),
        ("brow_ridge", -0.4),
    ],
};

/// Men: narrow head, firm jaw, lean cheeks.
const FIRM: FaceLook = FaceLook {
    name: "firm",
    sculpted_head: 0.0,
    sliders: &[
        ("face_length", -0.8),
        ("jaw_width", -0.3),
        ("chin_length", -0.2),
        ("head_width", -0.9),
        ("face_width", -0.6),
        ("face_taper", 0.5),
        ("feature_level", -0.5),
        ("eye_open", 0.45),
        ("eye_size", 0.25),
        ("neck_width", -1.0),
        ("nose_width", -0.7),
        ("nostril_flare", -0.3),
        ("nose_bridge_width", -0.4),
        ("nose_tip_width", -0.5),
        ("nose_bridge", 0.2),
        ("mouth_width", -0.2),
        ("lip_fullness", 0.35),
        ("jaw_angle", 0.4),
        ("cheek_fullness", -0.9),
        ("cheekbone_width", 0.3),
        ("brow_ridge", 0.2),
    ],
};

/// The first narrow-nosed woman.
const FIRST: FaceLook = FaceLook {
    name: "first",
    sculpted_head: 0.0,
    sliders: &[
        ("feature_level", -0.6),
        ("eye_open", 0.6),
        ("eye_size", 0.3),
        ("face_taper", 0.7),
        ("neck_width", -0.9),
        ("nose_width", -0.9),
        ("nostril_flare", -0.5),
        ("nose_bridge_width", -0.6),
        ("nose_tip_width", -0.7),
        ("nose_tip_up", 0.35),
        ("nose_bridge", -0.1),
        ("mouth_width", -0.8),
        ("lip_fullness", 0.5),
        ("chin_width", -0.6),
        ("chin_projection", -0.2),
        ("jaw_width", -0.5),
        ("brow_ridge", -0.5),
        ("head_width", -0.9),
    ],
};

/// The "cavepeople" set: neon hair, soft light-hearted faces.
pub const CAVEPEOPLE: [CastMember; 13] = [
    CastMember {
        name: "Rosa",
        man: false,
        base: 0,
        look: &GENTLE,
        keep_base: true,
        own: &[("cheekbone_width", 0.4)],
        sculpted_head: 0.2,
        skin_tone: 0.2,
        stubble: 0.0,
        iris: IrisColour::Green,
        hair: HairStyle::Bob,
        hair_colour: [0.9, 0.02, 0.35],
        top: [0.02, 0.7, 0.75],
        groom: PLAIN,
    },
    CastMember {
        name: "Marina",
        man: false,
        base: 2,
        look: &GENTLE,
        keep_base: true,
        own: &[("lip_fullness", 1.0), ("nose_width", -0.3)],
        sculpted_head: 0.1,
        skin_tone: 0.8,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::Coily,
        hair_colour: [0.02, 0.75, 0.8],
        top: [0.95, 0.05, 0.4],
        groom: PLAIN,
    },
    CastMember {
        name: "Violet",
        man: false,
        base: 10,
        look: &GENTLE,
        keep_base: true,
        own: &[
            ("eye_tilt", 0.6),
            ("nose_bridge", -0.3),
            ("cheekbone_height", 0.4),
        ],
        sculpted_head: 0.3,
        skin_tone: 0.25,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::LongWavy,
        hair_colour: [0.3, 0.05, 0.9],
        top: [0.6, 0.9, 0.02],
        groom: PLAIN,
    },
    CastMember {
        name: "Basil",
        man: true,
        base: 1,
        look: &FIRM,
        keep_base: true,
        own: &[],
        sculpted_head: 1.0,
        skin_tone: 0.3,
        stubble: 0.35,
        iris: IrisColour::Hazel,
        hair: HairStyle::Short,
        hair_colour: [0.05, 0.8, 0.12],
        top: [0.95, 0.1, 0.02],
        groom: PLAIN,
    },
    CastMember {
        name: "Sol",
        man: true,
        base: 9,
        look: &FIRM,
        keep_base: true,
        own: &[("lip_fullness", 0.6), ("nose_width", 0.0)],
        sculpted_head: 0.8,
        skin_tone: 0.9,
        stubble: 0.5,
        iris: IrisColour::Brown,
        hair: HairStyle::Short,
        hair_colour: [0.95, 0.4, 0.01],
        top: [0.25, 0.03, 0.9],
        groom: PLAIN,
    },
    CastMember {
        name: "Cobalt",
        man: true,
        base: 7,
        look: &FIRM,
        keep_base: true,
        own: &[("chin_projection", 0.4)],
        sculpted_head: 1.1,
        skin_tone: 0.1,
        stubble: 0.0,
        iris: IrisColour::Blue,
        hair: HairStyle::Short,
        hair_colour: [0.02, 0.25, 0.95],
        top: [0.95, 0.75, 0.0],
        groom: PLAIN,
    },
    CastMember {
        name: "Lime",
        man: false,
        base: 0,
        look: &FIRST,
        keep_base: true,
        own: &[],
        sculpted_head: 0.0,
        skin_tone: 0.22,
        stubble: 0.0,
        iris: IrisColour::Hazel,
        hair: HairStyle::Long,
        hair_colour: [0.45, 0.9, 0.02],
        top: [0.95, 0.05, 0.4],
        groom: PLAIN,
    },
    CastMember {
        name: "Peony",
        man: false,
        base: 0,
        look: &FACE_LOOKS[0],
        keep_base: false,
        own: &[],
        sculpted_head: 0.2,
        skin_tone: 0.25,
        stubble: 0.0,
        iris: IrisColour::Hazel,
        hair: HairStyle::Bob,
        hair_colour: [0.95, 0.05, 0.6],
        top: [0.02, 0.7, 0.75],
        groom: PLAIN,
    },
    CastMember {
        name: "Azure",
        man: false,
        base: 0,
        look: &FACE_LOOKS[1],
        keep_base: false,
        own: &[],
        sculpted_head: 0.5,
        skin_tone: 0.12,
        stubble: 0.0,
        iris: IrisColour::Blue,
        hair: HairStyle::Long,
        hair_colour: [0.02, 0.25, 0.95],
        top: [0.95, 0.15, 0.02],
        groom: PLAIN,
    },
    CastMember {
        name: "Jade",
        man: false,
        base: 2,
        look: &FACE_LOOKS[1],
        keep_base: false,
        own: &[],
        sculpted_head: 0.5,
        skin_tone: 0.75,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::LongWavy,
        hair_colour: [0.02, 0.8, 0.2],
        top: [0.6, 0.05, 0.9],
        groom: PLAIN,
    },
    CastMember {
        name: "Clover",
        man: true,
        base: 1,
        look: &FACE_LOOKS[2],
        keep_base: false,
        own: &[],
        sculpted_head: 1.0,
        skin_tone: 0.35,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::Short,
        hair_colour: [0.05, 0.8, 0.12],
        top: [0.95, 0.05, 0.4],
        groom: PLAIN,
    },
    CastMember {
        name: "Amber",
        man: true,
        base: 9,
        look: &FACE_LOOKS[3],
        keep_base: false,
        own: &[],
        sculpted_head: 0.9,
        skin_tone: 0.88,
        stubble: 0.7,
        iris: IrisColour::Brown,
        hair: HairStyle::Buzz,
        hair_colour: [0.95, 0.6, 0.01],
        top: [0.25, 0.03, 0.9],
        groom: PLAIN,
    },
    CastMember {
        name: "Ember",
        man: true,
        base: 1,
        look: &FACE_LOOKS[4],
        keep_base: false,
        own: &[],
        sculpted_head: 1.0,
        skin_tone: 0.15,
        stubble: 0.9,
        iris: IrisColour::Green,
        hair: HairStyle::Short,
        hair_colour: [0.9, 0.12, 0.01],
        top: [0.6, 0.9, 0.02],
        groom: PLAIN,
    },
];

/// Women true to life: relaxed lids, level brows, a straight slim nose and an oval jaw.
const OVAL: FaceLook = FaceLook {
    name: "oval",
    sculpted_head: 0.6,
    sliders: &[
        ("head_width", -0.7),
        ("face_taper", 0.45),
        ("neck_width", -0.7),
        ("eye_open", -0.1),
        ("eye_size", 0.35),
        ("eye_depth", 0.35),
        ("brow_height", -0.9),
        ("brow_ridge", -0.1),
        ("nose_classic", 0.5),
        ("nose_width", -0.7),
        ("nostril_flare", -0.3),
        ("nose_bridge_width", -0.35),
        ("nose_tip_width", -0.8),
        ("nose_bridge", 0.25),
        ("mouth_width", -0.5),
        ("lip_fullness", -0.1),
        ("cheekbone_width", 0.2),
        ("jaw_width", -0.35),
        ("chin_width", -0.35),
        ("nose_tip_up", -0.35),
        ("nose_length", 0.35),
        ("upper_lip_ratio", -0.6),
        ("nose_projection", -0.1),
        ("chin_length", -0.25),
    ],
};

/// Men true to life: low level brows, deep eyes, a straight nose, a square jaw.
const SQUARE: FaceLook = FaceLook {
    name: "square",
    sculpted_head: 0.9,
    sliders: &[
        ("face_length", -0.5),
        ("head_width", -0.7),
        ("face_width", -0.4),
        ("face_taper", 0.2),
        ("neck_width", -0.7),
        ("eye_open", -0.25),
        ("eye_size", 0.2),
        ("eye_depth", 0.7),
        ("brow_height", -1.0),
        ("brow_ridge", 0.6),
        ("nose_classic", 0.6),
        ("nose_bridge", 0.35),
        ("nose_width", -0.6),
        ("nose_bridge_width", -0.2),
        ("nose_tip_width", -0.4),
        ("mouth_width", -0.15),
        ("lip_fullness", -0.3),
        ("cheek_fullness", -0.7),
        ("cheekbone_width", 0.25),
        ("jaw_angle", 0.4),
        ("chin_projection", 0.3),
        ("nose_tip_up", -0.6),
        ("nose_length", 0.3),
        ("upper_lip_ratio", -0.7),
    ],
};

/// Women's finish.
const HERS: Groom = Groom {
    brows: 0.75,
    lashes: 0.8,
    flush: 0.8,
    lips: 0.55,
    freckles: 0.3,
    dark_roots: 0.9,
    lids: 0.22,
    age: 27.0,
};

/// Men's finish.
const HIS: Groom = Groom {
    brows: 0.8,
    lashes: 0.3,
    flush: 0.7,
    lips: 0.12,
    freckles: 0.2,
    dark_roots: 0.9,
    lids: 0.28,
    age: 34.0,
};

/// The "neighbours" set: faces true to life under the same neon hair.
pub const NEIGHBOURS: [CastMember; 8] = [
    CastMember {
        name: "Iris",
        man: false,
        base: 0,
        look: &OVAL,
        keep_base: true,
        own: &[
            ("jaw_width", -0.1),
            ("chin_projection", 0.2),
            ("nose_hump", 0.25),
        ],
        sculpted_head: 0.6,
        skin_tone: 0.28,
        stubble: 0.0,
        iris: IrisColour::Green,
        hair: HairStyle::Bob,
        hair_colour: [0.9, 0.02, 0.35],
        top: [0.02, 0.7, 0.75],
        groom: HERS,
    },
    CastMember {
        name: "Freya",
        man: false,
        base: 6,
        look: &OVAL,
        keep_base: true,
        own: &[
            ("face_taper", 0.8),
            ("cheekbone_height", 0.6),
            ("cheekbone_width", 0.6),
            ("cheek_fullness", -0.6),
            ("nose_length", 0.5),
            ("eye_spacing", 0.3),
            ("lip_fullness", -0.2),
        ],
        sculpted_head: 0.6,
        skin_tone: 0.2,
        stubble: 0.0,
        iris: IrisColour::Blue,
        hair: HairStyle::Long,
        hair_colour: [0.02, 0.45, 0.95],
        top: [0.95, 0.15, 0.02],
        groom: Groom {
            freckles: 0.9,
            lips: 0.4,
            ..HERS
        },
    },
    CastMember {
        name: "Naomi",
        man: false,
        base: 2,
        look: &OVAL,
        keep_base: true,
        own: &[
            ("nose_width", 0.1),
            ("nostril_flare", 0.1),
            ("nose_bridge", -0.2),
            ("nose_classic", 0.0),
            ("lip_fullness", 0.4),
            ("upper_lip_ratio", -0.3),
            ("jaw_angle", 0.3),
            ("cheekbone_height", 0.4),
        ],
        sculpted_head: 0.6,
        skin_tone: 0.82,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::Coily,
        hair_colour: [0.3, 0.05, 0.9],
        top: [0.6, 0.9, 0.02],
        groom: Groom { lips: 0.7, ..HERS },
    },
    CastMember {
        name: "Mei",
        man: false,
        base: 10,
        look: &OVAL,
        keep_base: true,
        own: &[
            ("eye_tilt", 0.5),
            ("nose_bridge", -0.3),
            ("nose_classic", 0.1),
            ("eye_depth", -0.2),
            ("face_width", 0.2),
            ("cheek_fullness", 0.3),
            ("chin_length", -0.2),
        ],
        sculpted_head: 0.6,
        skin_tone: 0.24,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::LongWavy,
        hair_colour: [0.95, 0.05, 0.6],
        top: [0.02, 0.8, 0.2],
        groom: HERS,
    },
    CastMember {
        name: "Marco",
        man: true,
        base: 1,
        look: &SQUARE,
        keep_base: true,
        own: &[("nose_hump", 0.4), ("jaw_width", 0.1)],
        sculpted_head: 0.9,
        skin_tone: 0.32,
        stubble: 0.6,
        iris: IrisColour::Hazel,
        hair: HairStyle::Short,
        hair_colour: [0.05, 0.8, 0.12],
        top: [0.95, 0.1, 0.02],
        groom: HIS,
    },
    CastMember {
        name: "Theo",
        man: true,
        base: 7,
        look: &SQUARE,
        keep_base: true,
        own: &[
            ("face_taper", 0.7),
            ("jaw_angle", 0.0),
            ("cheek_fullness", -1.0),
            ("eye_spacing", 0.2),
            ("brow_ridge", 0.3),
        ],
        sculpted_head: 0.9,
        skin_tone: 0.2,
        stubble: 0.25,
        iris: IrisColour::Blue,
        hair: HairStyle::Short,
        hair_colour: [0.02, 0.25, 0.95],
        top: [0.95, 0.75, 0.0],
        groom: Groom {
            freckles: 0.7,
            age: 26.0,
            ..HIS
        },
    },
    CastMember {
        name: "Kofi",
        man: true,
        base: 9,
        look: &SQUARE,
        keep_base: true,
        own: &[
            ("nose_width", 0.2),
            ("nostril_flare", 0.1),
            ("nose_classic", 0.1),
            ("lip_fullness", 0.4),
            ("upper_lip_ratio", -0.2),
            ("jaw_width", 0.2),
        ],
        sculpted_head: 0.9,
        skin_tone: 0.9,
        stubble: 0.5,
        iris: IrisColour::Brown,
        hair: HairStyle::Short,
        hair_colour: [0.95, 0.4, 0.01],
        top: [0.25, 0.03, 0.9],
        groom: HIS,
    },
    CastMember {
        name: "Jun",
        man: true,
        base: 11,
        look: &SQUARE,
        keep_base: true,
        own: &[
            ("nose_bridge", -0.1),
            ("eye_depth", 0.2),
            ("cheekbone_width", 0.6),
            ("eye_tilt", 0.3),
            ("brow_ridge", 0.1),
            ("nose_width", -0.3),
        ],
        sculpted_head: 0.9,
        skin_tone: 0.28,
        stubble: 0.15,
        iris: IrisColour::Brown,
        hair: HairStyle::Short,
        hair_colour: [0.6, 0.05, 0.9],
        top: [0.02, 0.7, 0.75],
        groom: Groom { age: 29.0, ..HIS },
    },
];

/// The named sets of ready people.
pub const CAST_SETS: [(&str, &[CastMember]); 2] =
    [("cavepeople", &CAVEPEOPLE), ("neighbours", &NEIGHBOURS)];

/// Everyone in every set.
pub fn all_cast() -> impl Iterator<Item = &'static CastMember> {
    CAST_SETS.iter().flat_map(|(_, set)| set.iter())
}

/// Finds a cast member by name, ignoring case.
#[must_use]
pub fn cast_member(name: &str) -> Option<&'static CastMember> {
    all_cast().find(|c| c.name.eq_ignore_ascii_case(name))
}

impl CastMember {
    /// The face as sliders.
    #[must_use]
    pub fn sculpt(&self) -> FaceSculpt {
        let mut s = if self.keep_base {
            face_preset(self.base).sculpt
        } else {
            FaceSculpt::default()
        };
        for &(name, v) in self.look.sliders.iter().chain(self.own) {
            s.set(name, v);
        }
        s
    }

    /// Settings for Persona's face rig, skin shader and portrait renderer.
    #[must_use]
    pub fn params(&self) -> FaceParams {
        FaceParams {
            sculpt: self.sculpt(),
            melanin: self.skin_tone,
            stubble: self.stubble,
            iris: self.iris,
            hair: self.hair,
            hair_colour: Vec3::from(self.hair_colour),
            smile: 0.0,
            brow_fullness: self.groom.brows,
            lash_fullness: self.groom.lashes,
            flush: self.groom.flush,
            lip_colour: self.groom.lips,
            freckles: self.groom.freckles,
            dark_roots: self.groom.dark_roots,
            lid_rest: self.groom.lids,
            age_years: self.groom.age,
            ..face_preset(self.base)
        }
    }
}

/// A cast member as a posable game person.
///
/// # Errors
/// As [`Person::new`].
pub fn cast_person(c: &CastMember) -> Result<Person, PersonError> {
    let base = if c.man {
        PersonRecipe::man(1, 1.79, 77.0)
    } else {
        PersonRecipe::woman(1, 1.68, 59.0)
    };
    let mut p = Person::new(&PersonRecipe {
        face_variety: 0.0,
        skin_tone: c.skin_tone,
        sculpted_head: c.sculpted_head,
        ..base
    })?;
    sculpt_face(&mut p, &c.sculpt());
    p.outfit.top = c.top;
    p.outfit.hair_color = c.hair_colour;
    p.outfit.hair = match c.hair {
        HairStyle::None | HairStyle::Buzz => Hair::Shaved,
        HairStyle::Short | HairStyle::Bob => Hair::Short,
        HairStyle::Long | HairStyle::LongWavy | HairStyle::Coily => Hair::Long,
    };
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cast_member_builds_with_known_sliders() {
        for c in all_cast() {
            for (name, _) in c.look.sliders.iter().chain(c.own) {
                assert!(crate::SCULPT_CONTROLS.contains(name), "{}: {name}", c.name);
            }
            assert_eq!(
                cast_member(&c.name.to_lowercase()).map(|m| m.name),
                Some(c.name)
            );
            let p = cast_person(c).unwrap();
            let skin = p.animate(foreplay_people::Motion::Idle, 0.0).unwrap();
            assert!(skin.iter().flatten().all(|v| v.is_finite()), "{}", c.name);
        }
    }
}
