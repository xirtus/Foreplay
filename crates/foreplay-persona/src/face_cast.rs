// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The house cast: ready people with fixed faces, hair and colours, in named
//! sets ([`CAST_SETS`]): "cavepeople" (soft, light-hearted), "first real"
//! and "real" (the first true-to-life generations), "v3" (the women of those
//! two with softer faces), "natural" (four people with the uneven sides and
//! skin of real faces), "eighth wave", and
//! "lifelike" (scanned heads, the closest to real people).
//!
//! Each [`CastMember`] is a set of [`FaceSculpt`] sliders over the shared base
//! head, so a game can ask for "Rosa" by name and always get the same face:
//!
//! ```
//! use foreplay_persona::face_cast::{cast_member, cast_person};
//! let rosa = cast_person(cast_member("Rosa").unwrap()).unwrap();
//! assert!(rosa.height_m > 1.5);
//! ```

pub use crate::face_ideal_cast::{CHARACTERS, GENNY};
use crate::face_control::FaceControls;
use crate::face_form::{FaceForm, FormMix, average_head};
use crate::face_lifelike::{EIGHTH_WAVE, LIFELIKE, ScanForm};
use crate::face_sculpt::FaceSculpt;
use crate::face_sides::natural_sides;
use crate::face_space::{BrowShape, FaceParams, IrisColour, face_preset};
use crate::lid_shape::EyeShape;
use crate::people_bridge::{FACE_LOOKS, FaceLook, sculpt_face, shape_eyes};
use crate::haircut::Haircut;
use crate::scalp_hair::HairStyle;
use bevy_math::Vec3;
use foreplay_people::{FaceMuscles, Hair, Person, PersonError, PersonRecipe, RestingFace};

/// One ready person.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastMember {
    /// Name to ask for.
    pub name: &'static str,
    /// Built on the male base (otherwise female).
    pub man: bool,
    /// Index into [`crate::FACE_PRESETS`] for the learned head under the sliders.
    pub base: usize,
    /// What the face is built from.
    pub shape: Shape,
    /// This person's own sliders: they replace a look's, and add to a form's.
    pub own: &'static [(&'static str, f32)],
    /// Share of the CC0 head sculpt (with a form: times the form's own share).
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

/// Where a cast member's face comes from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// Shared sliders; `true` keeps the ready face's own sliders under them
    /// (the look replaces the ones it names).
    Look(&'static FaceLook, bool),
    /// A mix `t` of the two true-to-life forms ([`crate::face_form`]), with
    /// `heritage` of what sets the ready face apart from the average.
    Form {
        /// 0 first form .. 1 second form.
        t: f32,
        /// 0 none .. 1 all.
        heritage: f32,
    },
    /// One of the eighth wave's own forms ([`crate::face_lifelike`]).
    Own(&'static FaceForm),
    /// A scanned head under the sliders ([`crate::face_lifelike`]).
    Scan(&'static ScanForm),
    /// As `Form`, between the second-generation forms.
    Real {
        /// 0 first form .. 1 second form.
        t: f32,
        /// 0 none .. 1 all.
        heritage: f32,
    },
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
    /// 0 made-up lids and lips .. 1 bare skin.
    pub bare: f32,
    /// Their own brow shape and clustered lashes, or the shared ones.
    pub brow_shape: Option<BrowShape>,
    /// Shading of the thin skin around the eyes, 0 .. 1.
    pub eye_shade: f32,
    /// The eye opening's outline.
    pub eyes: EyeShape,
    /// Body mass index (kg/m^2) of the body under the head; 0 for the usual
    /// slim one.
    pub build: f32,
    /// How tall they stand, metres; 0 for the usual 1.68 or 1.79.
    pub tall: f32,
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
    bare: 0.0,
    brow_shape: None,
    eye_shade: 0.0,
    eyes: EyeShape::Round,
    build: 0.0,
    tall: 0.0,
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
        shape: Shape::Look(&GENTLE, true),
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
        shape: Shape::Look(&GENTLE, true),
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
        shape: Shape::Look(&GENTLE, true),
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
        shape: Shape::Look(&FIRM, true),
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
        shape: Shape::Look(&FIRM, true),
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
        shape: Shape::Look(&FIRM, true),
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
        shape: Shape::Look(&FIRST, true),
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
        shape: Shape::Look(&FACE_LOOKS[0], false),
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
        shape: Shape::Look(&FACE_LOOKS[1], false),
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
        shape: Shape::Look(&FACE_LOOKS[1], false),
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
        shape: Shape::Look(&FACE_LOOKS[2], false),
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
        shape: Shape::Look(&FACE_LOOKS[3], false),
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
        shape: Shape::Look(&FACE_LOOKS[4], false),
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

/// Women's finish.
const HERS: Groom = Groom {
    brows: 1.0,
    lashes: 0.3,
    flush: 1.0,
    lips: 0.7,
    freckles: 0.3,
    dark_roots: 0.9,
    lids: 0.3,
    age: 27.0,
    ..PLAIN
};

/// [`HERS`] with lighter, finer brows.
const HERS_LIGHT: Groom = Groom {
    brows: 0.55,
    lashes: 0.5,
    brow_shape: Some(BrowShape { height: 1.36, arch: 0.3, drop: 0.15, thickness: 0.68, density: 0.7 }),
    ..HERS
};

/// Members of the older sets whose faces were corrected with [`WOMAN`] or
/// [`MAN`]. The rest of those sets stays as it was made; [`V3`] has the
/// corrected versions of the other women.
const REDONE: &[&str] = &["Alma", "Theo"];

/// Ending of the names in [`V3`].
const V3_NAME: &str = " v3";

/// What sets a woman's face apart, on top of the shared forms: those have a
/// wide, square lower face and a low brow, which reads as a man's.
const WOMAN: &[(&str, f32)] = &[
    ("jaw_width", -1.2),
    ("jaw_angle", -0.7),
    ("face_taper", 0.45),
    ("chin_width", -0.6),
    ("chin_length", -0.35),
    ("face_length", -0.3),
    ("brow_ridge", -0.6),
    ("brow_height", 0.6),
    ("glabella", -0.5),
    ("socket_hollow", -0.5),
    ("eye_depth", -0.4),
    ("cheekbone_height", 0.3),
    ("cheek_fullness", 0.35),
    ("eye_size", 0.5),
    ("eye_open", 0.1),
    ("nose_width", -0.6),
    ("nose_length", -0.4),
    ("nose_bridge_width", -0.5),
    ("nose_tip_up", 0.25),
    ("lip_fullness", 0.9),
    ("philtrum", -0.2),
    ("neck_width", -0.5),
];

/// The shared men's forms are longer below the brow than men are.
const MAN: &[(&str, f32)] = &[("face_length", -0.45), ("chin_length", -0.2)];

/// Men's finish.
const HIS: Groom = Groom {
    brows: 1.0,
    lashes: 0.1,
    flush: 0.6,
    lips: 0.12,
    freckles: 0.2,
    dark_roots: 0.9,
    lids: 0.28,
    age: 34.0,
    ..PLAIN
};

/// The "first real" set: the first generation of true-to-life faces, kept as
/// it is. The last four are the plain forms of [`crate::face_form::FACE_FORMS`].
pub const FIRST_REAL: [CastMember; 12] = [
    CastMember {
        name: "Iris",
        man: false,
        base: 0,
        shape: Shape::Form {
            t: 0.0,
            heritage: 0.0,
        },
        own: &[
            ("face_taper", 0.35),
            ("brow_height", 0.3),
            ("nose_tip_up", 0.35),
            ("nose_length", -0.3),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.36,
        stubble: 0.0,
        iris: IrisColour::Hazel,
        hair: HairStyle::Bob,
        hair_colour: [0.9, 0.02, 0.35],
        top: [0.02, 0.7, 0.75],
        groom: HERS,
    },
    CastMember {
        name: "Freya",
        man: false,
        base: 6,
        shape: Shape::Form {
            t: 1.05,
            heritage: 0.2,
        },
        own: &[
            ("face_length", 0.35),
            ("cheekbone_height", 0.5),
            ("cheek_fullness", -0.4),
            ("nose_bridge", 0.35),
            ("nose_hump", 0.35),
            ("lip_fullness", -0.3),
            ("jaw_width", -0.3),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.24,
        stubble: 0.0,
        iris: IrisColour::Blue,
        hair: HairStyle::Long,
        hair_colour: [0.02, 0.45, 0.95],
        top: [0.95, 0.15, 0.02],
        groom: Groom {
            freckles: 0.8,
            lips: 0.4,
            ..HERS
        },
    },
    CastMember {
        name: "Naomi",
        man: false,
        base: 2,
        shape: Shape::Form {
            t: 0.35,
            heritage: 0.6,
        },
        own: &[
            ("lip_fullness", 0.35),
            ("nose_width", 0.5),
            ("nose_tip_up", 0.3),
            ("cheekbone_width", 0.4),
            ("face_taper", 0.4),
            ("eye_tilt", 0.3),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.82,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::Coily,
        hair_colour: [0.3, 0.05, 0.9],
        top: [0.6, 0.9, 0.02],
        groom: Groom { lips: 0.6, ..HERS },
    },
    CastMember {
        name: "Mei",
        man: false,
        base: 10,
        shape: Shape::Form {
            t: 0.4,
            heritage: 0.55,
        },
        own: &[
            ("face_width", 0.35),
            ("nose_bridge", -0.6),
            ("nose_length", -0.4),
            ("nose_projection", -0.35),
            ("eye_depth", -0.5),
            ("eye_tilt", 0.45),
            ("face_length", -0.35),
            ("chin_width", -0.4),
            ("brow_height", 0.4),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.3,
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
        shape: Shape::Form {
            t: 0.0,
            heritage: 0.0,
        },
        own: &[
            ("jaw_width", 0.45),
            ("brow_ridge", 0.5),
            ("nose_hump", 0.45),
            ("nose_width", 0.3),
            ("chin_width", 0.4),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.42,
        stubble: 0.6,
        iris: IrisColour::Hazel,
        hair: HairStyle::Cut(Haircut::Quiff),
        hair_colour: [0.05, 0.8, 0.12],
        top: [0.95, 0.1, 0.02],
        groom: HIS,
    },
    CastMember {
        name: "Theo",
        man: true,
        base: 7,
        shape: Shape::Form {
            t: 1.0,
            heritage: 0.2,
        },
        own: &[
            ("face_width", -0.15),
            ("cheek_fullness", -0.5),
            ("nose_tip_up", 0.3),
            ("nose_width", -0.3),
            ("jaw_width", -0.2),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.28,
        stubble: 0.25,
        iris: IrisColour::Blue,
        hair: HairStyle::Cut(Haircut::SidePart),
        hair_colour: [0.02, 0.25, 0.95],
        top: [0.95, 0.75, 0.0],
        groom: Groom {
            freckles: 0.6,
            age: 26.0,
            ..HIS
        },
    },
    CastMember {
        name: "Kofi",
        man: true,
        base: 9,
        shape: Shape::Form {
            t: 0.2,
            heritage: 0.6,
        },
        own: &[
            ("nose_width", 0.6),
            ("nose_length", -0.4),
            ("nose_bridge", -0.3),
            ("lip_fullness", 0.5),
            ("cheekbone_width", 0.4),
            ("jaw_angle", 0.4),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.9,
        stubble: 0.5,
        iris: IrisColour::Brown,
        hair: HairStyle::Cut(Haircut::CrewCut),
        hair_colour: [0.95, 0.4, 0.01],
        top: [0.25, 0.03, 0.9],
        groom: HIS,
    },
    CastMember {
        name: "Jun",
        man: true,
        base: 11,
        shape: Shape::Form {
            t: 0.6,
            heritage: 0.55,
        },
        own: &[
            ("face_width", 0.3),
            ("nose_bridge", -0.4),
            ("nose_projection", -0.3),
            ("nose_length", -0.3),
            ("eye_depth", -0.5),
            ("eye_tilt", 0.35),
            ("brow_ridge", -0.4),
            ("chin_width", -0.3),
            ("face_length", -0.3),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.3,
        stubble: 0.15,
        iris: IrisColour::Brown,
        hair: HairStyle::Cut(Haircut::TexturedCrop),
        hair_colour: [0.6, 0.05, 0.9],
        top: [0.02, 0.7, 0.75],
        groom: HIS,
    },
    CastMember {
        name: "Alma",
        man: false,
        base: 0,
        shape: Shape::Form {
            t: 0.0,
            heritage: 0.0,
        },
        own: &[],
        sculpted_head: 1.0,
        skin_tone: 0.36,
        stubble: 0.0,
        iris: IrisColour::Hazel,
        hair: HairStyle::Long,
        hair_colour: [0.95, 0.35, 0.01],
        top: [0.25, 0.03, 0.9],
        groom: HERS_LIGHT,
    },
    CastMember {
        name: "Wren",
        man: false,
        base: 6,
        shape: Shape::Form {
            t: 1.0,
            heritage: 0.0,
        },
        own: &[],
        sculpted_head: 1.0,
        skin_tone: 0.3,
        stubble: 0.0,
        iris: IrisColour::Blue,
        hair: HairStyle::Bob,
        hair_colour: [0.02, 0.8, 0.7],
        top: [0.95, 0.15, 0.02],
        groom: HERS,
    },
    CastMember {
        name: "Dorian",
        man: true,
        base: 1,
        shape: Shape::Form {
            t: 0.0,
            heritage: 0.0,
        },
        own: &[],
        sculpted_head: 1.0,
        skin_tone: 0.36,
        stubble: 0.25,
        iris: IrisColour::Hazel,
        hair: HairStyle::Cut(Haircut::Flow),
        hair_colour: [0.95, 0.05, 0.4],
        top: [0.02, 0.7, 0.75],
        groom: HIS,
    },
    CastMember {
        name: "Ellis",
        man: true,
        base: 7,
        shape: Shape::Form {
            t: 1.0,
            heritage: 0.0,
        },
        own: &[],
        sculpted_head: 1.0,
        skin_tone: 0.32,
        stubble: 0.25,
        iris: IrisColour::Blue,
        hair: HairStyle::Cut(Haircut::SidePart),
        hair_colour: [0.6, 0.9, 0.02],
        top: [0.95, 0.05, 0.4],
        groom: HIS,
    },
];

/// Natural finish for the second generation; everyone adds their own brows.
pub(crate) const BARE: Groom = Groom {
    brows: 1.0,
    flush: 0.8,
    freckles: 0.2,
    dark_roots: 0.9,
    lids: 0.2,
    age: 27.0,
    bare: 1.0,
    eye_shade: 0.75,
    eyes: EyeShape::Almond,
    ..PLAIN
};

/// [`BARE`] for men: a flatter, calmer opening.
pub(crate) const BARE_MAN: Groom = Groom {
    eyes: EyeShape::Level,
    ..BARE
};

/// Brows from height, arch, drop, thickness and density.
pub(crate) const fn brows(
    height: f32,
    arch: f32,
    drop: f32,
    thickness: f32,
    density: f32,
) -> Option<BrowShape> {
    Some(BrowShape {
        height,
        arch,
        drop,
        thickness,
        density,
    })
}

/// The "real" set: the second true-to-life generation, each with their own
/// features, brows and make-up.
pub const REAL: [CastMember; 9] = [
    CastMember {
        name: "Nova",
        man: false,
        base: 0,
        shape: Shape::Real {
            t: 0.0,
            heritage: 0.0,
        },
        own: &[("face_taper", 0.3)],
        sculpted_head: 1.0,
        skin_tone: 0.34,
        stubble: 0.0,
        iris: IrisColour::Hazel,
        hair: HairStyle::Bob,
        hair_colour: [0.02, 0.8, 0.7],
        top: [0.95, 0.05, 0.4],
        groom: Groom {
            lips: 0.55,
            bare: 0.35,
            brow_shape: brows(1.40, 0.38, 0.12, 0.95, 0.85),
            ..BARE
        },
    },
    CastMember {
        name: "Sky",
        man: false,
        base: 6,
        shape: Shape::Real {
            t: 1.0,
            heritage: 0.35,
        },
        own: &[
            ("face_length", 0.4),
            ("cheek_line", -0.5),
            ("nose_bridge", 0.35),
            ("nose_hump", 0.4),
            ("lip_fullness", -0.4),
            ("jaw_width", -0.4),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.2,
        stubble: 0.0,
        iris: IrisColour::Blue,
        hair: HairStyle::Long,
        hair_colour: [0.95, 0.35, 0.01],
        top: [0.25, 0.03, 0.9],
        groom: Groom {
            lips: 0.25,
            bare: 0.7,
            freckles: 0.9,
            brow_shape: brows(1.50, 0.30, 0.2, 0.7, 0.6),
            ..BARE
        },
    },
    CastMember {
        name: "Amara",
        man: false,
        base: 2,
        shape: Shape::Real {
            t: 0.3,
            heritage: 0.85,
        },
        own: &[
            ("lip_fullness", 0.9),
            ("nose_width", 1.2),
            ("nostril_flare", 0.9),
            ("nose_tip_width", 0.8),
            ("nose_bridge_width", 0.7),
            ("nose_bridge", -0.7),
            ("nose_length", -0.6),
            ("nose_projection", -0.6),
            ("cheekbone_width", 0.5),
            ("face_taper", 0.4),
            ("forehead_slope", 0.4),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.85,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::Coily,
        hair_colour: [0.95, 0.05, 0.6],
        top: [0.6, 0.9, 0.02],
        groom: Groom {
            lips: 0.4,
            bare: 0.5,
            freckles: 0.1,
            brow_shape: brows(1.45, 0.30, 0.35, 0.65, 0.9),
            ..BARE
        },
    },
    CastMember {
        name: "Yuki",
        man: false,
        base: 10,
        shape: Shape::Real {
            t: 0.3,
            heritage: 0.85,
        },
        own: &[
            ("face_width", 0.5),
            ("nose_bridge", -1.0),
            ("nose_radix", -0.9),
            ("nose_projection", -0.8),
            ("nose_length", -0.7),
            ("nose_tip_width", 0.4),
            ("nose_hump", -0.4),
            ("eye_depth", -0.7),
            ("lid_hood", 0.8),
            ("socket_hollow", -0.6),
            ("face_length", -0.4),
            ("cheek_front", 0.5),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.26,
        stubble: 0.0,
        iris: IrisColour::Brown,
        hair: HairStyle::LongWavy,
        hair_colour: [0.3, 0.05, 0.9],
        top: [0.02, 0.8, 0.2],
        groom: Groom {
            lips: 0.35,
            bare: 0.6,
            freckles: 0.0,
            brow_shape: brows(1.55, 0.15, 0.2, 0.6, 0.75),
            ..BARE
        },
    },
    // A soft, narrow chin under a full lower lip, and a slim jaw.
    CastMember {
        name: "Juno",
        man: false,
        base: 0,
        shape: Shape::Real {
            t: 0.4,
            heritage: 0.0,
        },
        own: &[
            ("chin_width", -0.25),
            ("chin_crease", 0.2),
            ("chin_under", -0.15),
            ("jaw_width", -0.3),
            ("jaw_corner", -0.25),
            ("face_taper", 0.15),
            ("cheek_fullness", 0.35),
            ("cheekbone_width", -0.15),
            ("nose_tip_up", 0.3),
            ("nose_length", -0.25),
            ("lip_fullness", 0.25),
            ("neck_width", -0.3),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.28,
        stubble: 0.0,
        iris: IrisColour::Green,
        hair: HairStyle::LongWavy,
        hair_colour: [0.9, 0.04, 0.35],
        top: [0.05, 0.75, 0.95],
        groom: Groom {
            lips: 0.45,
            freckles: 0.35,
            bare: 0.6,
            brow_shape: brows(1.45, 0.35, 0.15, 0.75, 0.8),
            ..BARE
        },
    },
    CastMember {
        name: "Luca",
        man: true,
        base: 1,
        shape: Shape::Real {
            t: 0.0,
            heritage: 0.0,
        },
        own: &[("jaw_width", 0.5), ("nose_hump", 0.5), ("chin_side", 0.5)],
        sculpted_head: 1.0,
        skin_tone: 0.45,
        stubble: 0.6,
        iris: IrisColour::Hazel,
        hair: HairStyle::Cut(Haircut::TexturedCrop),
        hair_colour: [0.05, 0.8, 0.12],
        top: [0.95, 0.1, 0.02],
        groom: Groom {
            brow_shape: brows(0.95, 0.20, 0.25, 0.85, 0.9),
            ..BARE_MAN
        },
    },
    CastMember {
        name: "Finn",
        man: true,
        base: 7,
        shape: Shape::Real {
            t: 1.0,
            heritage: 0.35,
        },
        own: &[
            ("face_length", 0.4),
            ("face_width", -0.5),
            ("cheek_line", -0.6),
            ("nose_tip_up", 0.4),
            ("nose_width", -0.3),
            ("jaw_width", -0.4),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.2,
        stubble: 0.2,
        iris: IrisColour::Blue,
        hair: HairStyle::Cut(Haircut::CurlyTop),
        hair_colour: [0.95, 0.4, 0.01],
        top: [0.02, 0.45, 0.95],
        groom: Groom {
            freckles: 0.8,
            age: 26.0,
            brow_shape: brows(1.05, 0.25, 0.3, 0.65, 0.65),
            ..BARE_MAN
        },
    },
    CastMember {
        name: "Kwame",
        man: true,
        base: 9,
        shape: Shape::Real {
            t: 0.2,
            heritage: 0.85,
        },
        own: &[
            ("nose_width", 1.3),
            ("nostril_flare", 1.0),
            ("nose_tip_width", 0.9),
            ("nose_bridge_width", 0.8),
            ("nose_bridge", -0.6),
            ("nose_length", -0.6),
            ("nose_projection", -0.5),
            ("lip_fullness", 1.1),
            ("cheekbone_width", 0.4),
            ("forehead_slope", 0.4),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.92,
        stubble: 0.4,
        iris: IrisColour::Brown,
        hair: HairStyle::Coily,
        hair_colour: [0.02, 0.25, 0.95],
        top: [0.95, 0.75, 0.0],
        groom: Groom {
            freckles: 0.0,
            brow_shape: brows(1.05, 0.20, 0.3, 0.75, 0.85),
            ..BARE_MAN
        },
    },
    CastMember {
        name: "Ren",
        man: true,
        base: 11,
        shape: Shape::Real {
            t: 0.5,
            heritage: 0.85,
        },
        own: &[
            ("face_width", 0.5),
            ("nose_bridge", -0.9),
            ("nose_radix", -0.8),
            ("nose_projection", -0.7),
            ("nose_length", -0.5),
            ("nose_hump", -0.4),
            ("eye_depth", -0.7),
            ("lid_hood", 0.8),
            ("socket_hollow", -0.5),
            ("brow_ridge", -0.6),
            ("cheek_front", 0.5),
            ("face_length", -0.3),
        ],
        sculpted_head: 1.0,
        skin_tone: 0.28,
        stubble: 0.1,
        iris: IrisColour::Brown,
        hair: HairStyle::Cut(Haircut::SlickBack),
        hair_colour: [0.6, 0.05, 0.9],
        top: [0.02, 0.7, 0.75],
        groom: Groom {
            freckles: 0.0,
            age: 29.0,
            brow_shape: brows(1.10, 0.12, 0.25, 0.75, 0.75),
            ..BARE_MAN
        },
    },
];

/// `c` under a new name, for [`V3`].
const fn v3(name: &'static str, c: CastMember) -> CastMember {
    CastMember { name, ..c }
}

/// [`v3`] with the lighter brows of [`HERS_LIGHT`]; the "real" women have
/// brows of their own.
const fn v3_light(name: &'static str, c: CastMember) -> CastMember {
    let groom = Groom {
        brows: HERS_LIGHT.brows,
        lashes: HERS_LIGHT.lashes,
        brow_shape: HERS_LIGHT.brow_shape,
        ..c.groom
    };
    CastMember { name, groom, ..c }
}

/// Nose of everyone in [`V3`], on top of [`WOMAN`]: an even ridge, a slim tip,
/// and nostril wings that end level with the tip.
const V3_NOSE: &[(&str, f32)] = &[
    ("nose_bridge_width", 0.6),
    ("nose_tip_width", -0.4),
    ("nose_tip_ball", -0.4),
    ("nose_tip_up", 0.15),
    ("nose_wing_low", -1.2),
    ("nostril_height", 0.2),
];

/// Sky's sliders for [`V3`]: no hump on the nose, and no bump on the jaw's edge
/// beside the mouth. Narrowing the whole lower face for that ruins her.
const SKY_V3: &[(&str, f32)] = &[
    ("face_length", 0.4),
    ("jaw_width", -0.4),
    ("cheek_line", -0.5),
    ("jaw_edge", -0.8),
    ("nose_bridge", 0.35),
    ("nose_bridge_width", 0.2),
    ("nose_tip_width", -0.2),
    ("nose_tip_ball", -0.2),
    ("nose_tip_up", 0.15),
    ("nose_wing", -0.3),
    ("nose_base", -0.4),
    ("lip_fullness", -0.4),
];

/// The women of [`FIRST_REAL`] and [`REAL`] again, with the softer jaw, higher
/// brow and larger eyes of [`WOMAN`]. The originals stay as they were made.
pub const V3: [CastMember; 10] = [
    v3_light("Iris v3", FIRST_REAL[0]),
    v3_light("Freya v3", FIRST_REAL[1]),
    v3_light("Naomi v3", FIRST_REAL[2]),
    v3_light("Mei v3", FIRST_REAL[3]),
    v3_light("Wren v3", FIRST_REAL[9]),
    v3("Nova v3", REAL[0]),
    CastMember {
        own: SKY_V3,
        ..v3("Sky v3", REAL[1])
    },
    v3("Amara v3", REAL[2]),
    v3("Yuki v3", REAL[3]),
    v3("Juno v3", REAL[4]),
];

/// Ending of the names in [`NATURAL`].
const NATURAL_NAME: &str = " natural";

/// Four people again, a little nearer the average of real faces and no longer
/// mirror images. The originals stay as they were made.
pub const NATURAL: [CastMember; 4] = [
    v3("Sky natural", V3[6]),
    v3("Amara natural", V3[7]),
    v3("Luca natural", REAL[5]),
    v3("Ren natural", REAL[8]),
];

/// Which [`natural_sides`] each of [`NATURAL`] was born with.
const NATURAL_SEEDS: [u64; NATURAL.len()] = [3, 5, 8, 12];

/// Nearer the average, for everyone in [`NATURAL`]: shorter eyes, and for the
/// women a jaw less narrow than in [`V3`].
const NEARER_HER: &[(&str, f32)] = &[("eye_long", -0.6), ("eye_scale", -0.25), ("jaw_width", 0.55)];
const NEARER_HIM: &[(&str, f32)] = &[("eye_long", -0.5), ("eye_scale", -0.2)];

/// Visible cast sets for pickers (`foreplay-face-studio` shelf), ordered oldest → newest so the
/// last entry is always the newest face set: `"genny"`, the regular people of our games.
/// `"characters"`, made like them but with features you remember, is there to
/// be picked or mixed in and never comes by default. `"cavepeople"` stays as
/// the "caveman pack". Intermediate waves live in [`LEGACY_CAST_SETS`] so saved
/// drafts and lookup helpers keep resolving with zero data loss.
pub static CAST_SETS: [(&str, &[CastMember]); 3] = [
    ("cavepeople", &CAVEPEOPLE),
    ("characters", &CHARACTERS),
    ("genny", &GENNY),
];

/// Intermediate cast sets kept out of the visible picker ([`CAST_SETS`]) while
/// remaining resolvable through [`all_cast`], [`cast_member`], and
/// [`cast_member_latest`] so existing saves, scenes, and tests keep working.
pub static LEGACY_CAST_SETS: [(&str, &[CastMember]); 6] = [
    ("first real", &FIRST_REAL),
    ("real", &REAL),
    ("v3", &V3),
    ("natural", &NATURAL),
    ("eighth wave", &EIGHTH_WAVE),
    ("lifelike", &LIFELIKE),
];

/// Whether a set in [`CAST_SETS`] is one of the earlier ones, from before our
/// people had measured proportions. They stay as presets, unchanged.
#[must_use]
pub fn is_caveman_pack(set: &str) -> bool {
    !matches!(set, "genny" | "characters")
}

/// Returns the newest face set (`CAST_SETS` last entry: currently `"genny"`).
///
/// Whenever a newer cast set is appended to [`CAST_SETS`], all callers using
/// this helper automatically default to the newest face set.
#[must_use]
pub fn latest_cast_set() -> (&'static str, &'static [CastMember]) {
    CAST_SETS[CAST_SETS.len() - 1]
}

/// Returns the members of the newest face set ([`latest_cast_set`]).
#[must_use]
pub fn latest_cast() -> &'static [CastMember] {
    latest_cast_set().1
}

/// Returns the canonical default face from the newest face set (prefers
/// `"Selene"` inside [`latest_cast`], falling back to its first member).
#[must_use]
pub fn default_cast_member() -> &'static CastMember {
    let newest = latest_cast();
    newest
        .iter()
        .find(|c| c.name.eq_ignore_ascii_case("Selene"))
        .unwrap_or(&newest[0])
}

/// The people made from scan numbers with measured sizes: [`GENNY`], then
/// [`CHARACTERS`].
pub fn measured_cast() -> impl Iterator<Item = &'static CastMember> {
    GENNY.iter().chain(&CHARACTERS)
}

/// Everyone in every set (visible [`CAST_SETS`] and [`LEGACY_CAST_SETS`]).
pub fn all_cast() -> impl Iterator<Item = &'static CastMember> {
    CAST_SETS[..1]
        .iter()
        .chain(&LEGACY_CAST_SETS)
        .chain(&CAST_SETS[1..])
        .flat_map(|(_, set)| set.iter())
}

/// Finds a cast member by name, ignoring case.
#[must_use]
pub fn cast_member(name: &str) -> Option<&'static CastMember> {
    all_cast().find(|c| c.name.eq_ignore_ascii_case(name))
}

/// Finds a cast member by name preferring the newest face set first.
///
/// Searches visible and legacy cast sets from newest to oldest, and if a caller
/// asks for an un-versioned woman from `first real`/`real` (e.g. `"Sky"`),
/// upgrades to her newer `"Sky v3"` entry when present.
#[must_use]
pub fn cast_member_latest(name: &str) -> Option<&'static CastMember> {
    let v3_candidate = format!("{name}{V3_NAME}");
    let newest_first = CAST_SETS[1..]
        .iter()
        .rev()
        .chain(LEGACY_CAST_SETS.iter().rev())
        .chain(CAST_SETS[..1].iter().rev());
    for (_, set) in newest_first {
        if let Some(m) = set
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(&v3_candidate))
        {
            return Some(m);
        }
        if let Some(m) = set.iter().find(|c| c.name.eq_ignore_ascii_case(name)) {
            return Some(m);
        }
    }
    None
}

impl CastMember {
    /// The whole face: learned head, CC0 share and sliders.
    #[must_use]
    pub fn face(&self) -> FormMix {
        let ready = face_preset(self.base);
        match self.shape {
            Shape::Look(look, keep_base) => {
                let mut sculpt = if keep_base {
                    ready.sculpt
                } else {
                    FaceSculpt::default()
                };
                for &(name, v) in look.sliders.iter().chain(self.own) {
                    sculpt.set(name, v);
                }
                FormMix {
                    head: ready.head,
                    sculpted_head: self.sculpted_head,
                    sculpt,
                    scan: None,
                }
            }
            Shape::Own(form) => {
                let mut mix = FormMix::of(form);
                self.finish(&mut mix);
                mix
            }
            Shape::Scan(form) => {
                let mut mix = FormMix::scanned(form);
                self.finish(&mut mix);
                mix
            }
            Shape::Form { t, heritage } | Shape::Real { t, heritage } => {
                let mut mix = if matches!(self.shape, Shape::Real { .. }) {
                    FormMix::real(self.man, t)
                } else {
                    FormMix::new(self.man, t)
                };
                let mean = average_head(if self.man { 1.0 } else { 0.0 });
                let mut apart = ready.head;
                for (a, m) in apart.iter_mut().zip(mean) {
                    *a -= m;
                }
                mix.add_face(&apart, &ready.sculpt, heritage);
                if REDONE.contains(&self.name) || self.is_v3() {
                    for &(name, v) in if self.man { MAN } else { WOMAN } {
                        mix.add(name, v);
                    }
                }
                if self.is_v3() {
                    for &(name, v) in V3_NOSE {
                        mix.add(name, v);
                    }
                }
                self.finish(&mut mix);
                mix
            }
        }
    }

    /// One of [`V3`], or made from her.
    fn is_v3(&self) -> bool {
        self.name.ends_with(V3_NAME) || (!self.man && self.name.ends_with(NATURAL_NAME))
    }

    /// What sets the two sides of this face apart, on top of [`Self::face`];
    /// neutral outside [`NATURAL`]. [`cast_person`] has it already, and
    /// [`Self::params`] has the part for the brow hair.
    #[must_use]
    pub fn sides(&self) -> FaceControls {
        let mut out = FaceControls::default();
        if let Some(k) = NATURAL.iter().position(|c| c.name == self.name) {
            for &(name, v) in if self.man { NEARER_HIM } else { NEARER_HER } {
                out.set(name, v);
            }
            out.add_from(&natural_sides(NATURAL_SEEDS[k], 1.0), 1.0);
        }
        out
    }

    fn finish(&self, mix: &mut FormMix) {
        for &(name, v) in self.own {
            mix.add(name, v);
        }
        mix.sculpted_head *= self.sculpted_head;
    }

    /// Their own face when they do nothing in particular.
    #[must_use]
    pub fn resting_face(&self) -> RestingFace {
        let name = [V3_NAME, NATURAL_NAME].iter().find_map(|end| self.name.strip_suffix(end)).unwrap_or(self.name);
        RestingFace::of(name.bytes().fold(17, |h: u64, b| h.wrapping_mul(31).wrapping_add(b.into())))
    }

    /// Settings for Persona's face rig, skin shader and portrait renderer. A
    /// scanned face also needs [`FormMix::scan`] on the mesh
    /// ([`crate::people_bridge::scan_face_offsets`]).
    #[must_use]
    pub fn params(&self) -> FaceParams {
        let face = self.face();
        let sides = self.sides();
        let mut params = FaceParams {
            head: face.head,
            sculpt: face.sculpt,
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
            bare: self.groom.bare,
            brow_shape: self.groom.brow_shape,
            eye_shade: self.groom.eye_shade * if self.man { 0.6 } else { 1.0 },
            eye_shape: self.groom.eyes,
            natural_lashes: self.groom.brow_shape.is_some(),
            freckles: self.groom.freckles,
            dark_roots: self.groom.dark_roots,
            lid_rest: self.groom.lids,
            age_years: self.groom.age,
            uneven: if sides.is_neutral() { 0.0 } else { 1.0 },
            ..face_preset(self.base)
        };
        sides.apply_params(&mut params);
        // Moles, pores and stray hairs of their own. Selene keeps those she
        // was first drawn with.
        if self.name != GENNY[1].name && measured_cast().any(|c| c.name == self.name) {
            params.seed = self.name.bytes().fold(17, |h: u32, b| h.wrapping_mul(31).wrapping_add(b.into()));
        }
        // The regular people age by the number of their years.
        if measured_cast().any(|c| c.name == self.name) {
            let mut aging = crate::aging::AgeControls::default();
            // A build of their own already has their weight in it.
            if self.groom.build > 0.0 {
                aging.set("weight", 0.0);
            }
            params.aging = Some(aging);
        }
        params
    }
}

/// The body a cast member has of their own.
#[must_use]
pub fn cast_body(c: &CastMember) -> PersonRecipe {
    let height = |usual: f32| if c.groom.tall > 0.0 { c.groom.tall } else { usual };
    // The usual build at any height, unless they have their own.
    let kg = |usual: f32, at: f32, h: f32| if c.groom.build > 0.0 { c.groom.build } else { usual / (at * at) } * h * h;
    let base = if c.man {
        let h = height(1.79);
        PersonRecipe::man(1, h, kg(77.0, 1.79, h))
    } else {
        let h = height(1.68);
        PersonRecipe::woman(1, h, kg(59.0, 1.68, h))
    };
    PersonRecipe { skin_tone: c.skin_tone, ..base }
}

/// A cast member as a posable game person.
///
/// # Errors
/// As [`Person::new`].
pub fn cast_person(c: &CastMember) -> Result<Person, PersonError> {
    cast_person_with(c, &cast_body(c), c.groom.eyes)
}

/// A cast member's face on any body. A body with moved sliders also gets its
/// muscle definition.
///
/// # Errors
/// As [`Person::new`].
pub fn cast_person_with(
    c: &CastMember,
    body: &PersonRecipe,
    eyes: EyeShape,
) -> Result<Person, PersonError> {
    let face = c.face();
    let recipe = PersonRecipe {
        face_variety: 0.0,
        sculpted_head: face.sculpted_head,
        scan_face: if face.scan.is_some() { 1.0 } else { 0.0 },
        ..body.clone()
    };
    let shaped = !body.body.is_scan() || !body.layers.is_none();
    let mut p = match &face.scan {
        scan if shaped => {
            crate::people_bridge::defined_person(&recipe, scan.as_ref().map(|s| &s[..]))?
        }
        Some(scan) => Person::with_scan_face(&recipe, &scan[..])?,
        None => Person::new(&recipe)?,
    };
    match c.shape {
        Shape::Look(..) => sculpt_face(&mut p, &face.sculpt),
        _ => face.apply(&mut p),
    }
    if eyes != EyeShape::Round {
        shape_eyes(&mut p, eyes);
    }
    c.sides().apply(&mut p).map_err(|e| PersonError::Pose(e.to_string()))?;
    // Their lids hang as low as in Persona's portraits. A person with a scanned
    // face goes without the usual rest of the lids, so it comes from here.
    let mut rest = c.resting_face();
    if c.groom.lids > FaceMuscles::LID_REST {
        let low = c.groom.lids - FaceMuscles::LID_REST * (1.0 - recipe.scan_face);
        rest.tone.levator_palpebrae = [0.0; 2];
        rest.tone.blink = rest.tone.blink.map(|b| b + low);
    }
    p.set_resting_face(rest);
    p.outfit.top = c.top;
    p.outfit.hair_color = c.hair_colour;
    p.outfit.hair = match c.hair {
        HairStyle::None | HairStyle::Buzz => Hair::Shaved,
        HairStyle::Short | HairStyle::Bob => Hair::Short,
        HairStyle::Long | HairStyle::LongWavy | HairStyle::Coily => Hair::Long,
        HairStyle::Cut(c) => if c.is_long() { Hair::Long } else { Hair::Short },
    };
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look_sliders(c: &CastMember) -> &'static [(&'static str, f32)] {
        match c.shape {
            Shape::Look(l, _) => l.sliders,
            Shape::Own(form) => form.sliders,
            Shape::Scan(form) => form.sliders,
            Shape::Form { .. } | Shape::Real { .. } => &[],
        }
    }

    #[test]
    fn no_two_people_share_a_name() {
        // `cast_member` would find the first of them only.
        for c in all_cast() {
            assert!(std::ptr::eq(cast_member(c.name).unwrap(), c), "{} is somebody else too", c.name);
        }
    }

    #[test]
    fn every_cast_member_builds_with_known_sliders() {
        for (name, _) in WOMAN.iter().chain(MAN).chain(V3_NOSE) {
            assert!(crate::SCULPT_CONTROLS.contains(name), "{name}");
        }
        for c in all_cast() {
            for (name, _) in look_sliders(c).iter().chain(c.own) {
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

    #[test]
    fn v3_women_are_the_same_people_with_softer_faces() {
        for c in &V3 {
            let old = cast_member(c.name.strip_suffix(V3_NAME).unwrap()).unwrap();
            assert!(!c.man && !old.man, "{}", c.name);
            assert_eq!((old.base, old.shape), (c.base, c.shape));
            assert_ne!(old.face().sculpt, c.face().sculpt, "{}", c.name);
        }
    }

    #[test]
    fn nobody_shares_their_moles() {
        let mut seeds: Vec<u32> = measured_cast().map(|c| c.params().seed).collect();
        seeds.sort_unstable();
        seeds.dedup();
        assert_eq!(seeds.len(), GENNY.len() + CHARACTERS.len());
    }

    #[test]
    fn natural_people_are_the_same_people_with_two_different_sides() {
        use crate::face_sides::SideDifference;
        for (c, from) in NATURAL.iter().zip(["Sky v3", "Amara v3", "Luca", "Ren"]) {
            let old = cast_member(from).unwrap();
            assert_eq!(c.face(), old.face(), "{from}");
            assert_eq!(c.resting_face(), old.resting_face(), "{from}");
            assert!(old.sides().is_neutral() && old.params().uneven == 0.0);
            assert_eq!(old.params().brow_shape_right, None);
            let (a, b) = (c.params(), old.params());
            assert_ne!(a.brow_shape, a.brow_shape_right, "{from}");
            assert_eq!((a.head, a.eye_shade, a.seed), (b.head, b.eye_shade, b.seed));
            let mm = |c| SideDifference::of_person(&cast_person(c).unwrap()).whole;
            let (now, before) = (mm(c), mm(old));
            assert!(before < 0.3 && now > 0.5 && now < 1.7, "{from}: {before} -> {now} mm");
        }
    }

    #[test]
    fn default_cast_always_uses_newest_set() {
        let (set_name, members) = latest_cast_set();
        assert_eq!(set_name, CAST_SETS.last().unwrap().0);
        assert_eq!(set_name, "genny");
        assert!(CHARACTERS.iter().all(|c| members.iter().all(|m| m.name != c.name)), "characters never come by default");
        assert!(!members.is_empty());

        let def = default_cast_member();
        assert!(
            latest_cast().iter().any(|m| m.name == def.name),
            "default_cast_member `{}` must come from latest_cast `{set_name}`",
            def.name
        );
        assert_eq!(cast_member_latest("Sky").map(|m| m.name), Some("Sky v3"));
        assert_eq!(cast_member_latest("Elowen").map(|m| m.name), Some("Elowen"));
    }

    #[test]
    fn visible_cast_sets_trimmed_while_legacy_lookups_preserved() {
        let visible: Vec<&str> = CAST_SETS.iter().map(|s| s.0).collect();
        assert_eq!(visible, vec!["cavepeople", "characters", "genny"]);
        let legacy: Vec<&str> = LEGACY_CAST_SETS.iter().map(|s| s.0).collect();
        assert_eq!(
            legacy,
            vec!["first real", "real", "v3", "natural", "eighth wave", "lifelike"]
        );
        for name in ["Iris", "Nova", "Sky v3", "Luca natural", "Elowen"] {
            assert!(cast_member(name).is_some(), "legacy preset `{name}` must still resolve");
        }
    }
}
