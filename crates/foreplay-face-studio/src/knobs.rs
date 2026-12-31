// SPDX-License-Identifier: GPL-3.0-only
//! Every number that makes a person, as one kind of thing: a [`Knob`]. The
//! panel, the search, shuffling and the check that nothing is out of reach all
//! work on knobs, whichever part of Persona is behind them.

use foreplay_people::FaceMuscles;
use foreplay_people::face_mix::FacePart;
use foreplay_persona::aging::{AGE_CONTROLS, AgeControl, FaceAge};
use foreplay_persona::face_build::FaceBuild;
use foreplay_persona::face_control::{ControlInfo, Group, LIMIT, Side, controls};
use foreplay_persona::face_space::FaceParams;
use foreplay_persona::person_draft::{BodyDial, BodyGroup, PersonDraft, body_dials};
use foreplay_persona::person_looks::{LOOK_DIALS, LookArea, LookDial};

/// A number of the whole person: hormones, age, size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Whole {
    Estrogen,
    Testosterone,
    Age,
    Fat,
    Muscle,
    Height,
    Weight,
    Fitness,
}

/// One muscle of the face, for making an expression by hand.
#[derive(Debug, Clone, Copy)]
pub struct Pull {
    pub name: &'static str,
    title: &'static str,
    range: [f32; 2],
    /// Left and right can differ.
    sides: bool,
    get: fn(&FaceMuscles) -> [f32; 2],
    set: fn(&mut FaceMuscles, usize, f32),
}

macro_rules! pulls {
    ($($kind:ident $field:ident $title:literal [$lo:literal, $hi:literal];)+) => {
        &[$(pulls!(@$kind $field $title [$lo, $hi])),+]
    };
    (@pair $field:ident $title:literal [$lo:literal, $hi:literal]) => {
        Pull { name: stringify!($field), title: $title, range: [$lo, $hi], sides: true, get: |m| m.$field, set: |m, s, v| m.$field[s] = v }
    };
    (@one $field:ident $title:literal [$lo:literal, $hi:literal]) => {
        Pull { name: stringify!($field), title: $title, range: [$lo, $hi], sides: false, get: |m| [m.$field; 2], set: |m, _, v| m.$field = v }
    };
}

/// Every muscle, from the brows down.
pub static PULLS: &[Pull] = pulls! {
    pair frontalis_inner "Inner brow up" [0.0, 1.0];
    pair frontalis_outer "Outer brow up" [0.0, 1.0];
    pair corrugator "Frown" [0.0, 1.0];
    pair levator_palpebrae "Eyes wide" [0.0, 1.0];
    pair orbicularis_oculi "Squint" [0.0, 1.0];
    pair blink "Lids closed" [0.0, 1.0];
    pair look_side "Look sideways" [-1.0, 1.0];
    pair look_up "Look up or down" [-1.0, 1.0];
    pair cheek_raiser "Cheek up" [0.0, 1.0];
    pair cheek_puff "Cheeks blown up" [0.0, 1.0];
    pair cheek_suck "Cheeks sucked in" [0.0, 1.0];
    pair levator_labii_alaeque_nasi "Wrinkle the nose" [0.0, 1.0];
    pair nostril_flare "Nostrils wide" [0.0, 1.0];
    pair nostril_press "Nostrils pressed" [0.0, 1.0];
    pair zygomaticus_major "Smile" [0.0, 1.0];
    pair zygomaticus_minor "Sneer" [0.0, 1.0];
    pair levator_labii "Upper lip up" [0.0, 1.0];
    pair buccinator "Dimple" [0.0, 1.0];
    pair risorius "Mouth stretched" [0.0, 1.0];
    pair depressor_anguli_oris "Corners down" [0.0, 1.0];
    pair depressor_labii "Lower lip down" [0.0, 1.0];
    pair orbicularis_oris "Kiss" [0.0, 1.0];
    pair funnel "Lips out, as in sh" [0.0, 1.0];
    pair roll_upper_lip "Upper lip rolled in" [0.0, 1.0];
    pair roll_lower_lip "Lower lip rolled in" [0.0, 1.0];
    pair lip_press "Lips pressed" [0.0, 1.0];
    pair lip_tighten "Lips tight" [0.0, 1.0];
    pair lips_together "Lips kept closed" [0.0, 1.0];
    one upper_lip_shrug "Lips shrugged" [0.0, 1.0];
    one mentalis "Chin up" [0.0, 1.0];
    one mouth_side "Mouth sideways" [-1.0, 1.0];
    one jaw_open "Mouth open" [0.0, 1.0];
    one jaw_side "Jaw sideways" [-1.0, 1.0];
    one jaw_forward "Jaw forward" [0.0, 1.0];
    one tongue_out "Tongue out" [-1.0, 1.0];
    one tongue_side "Tongue sideways" [-1.0, 1.0];
    one tongue_up "Tongue up" [-1.0, 1.0];
};

/// What knobs read: the person, and what follows from the person.
#[derive(Debug, Clone)]
pub struct Reading {
    /// The looks before anything was changed by hand.
    own: FaceParams,
    age: FaceAge,
    height_m: f32,
    mass_kg: f32,
}

impl Reading {
    #[must_use]
    pub fn of(p: &PersonDraft) -> Self {
        let body = p.body.recipe(&p.face);
        let now = p.face.resolve().params;
        Self {
            own: p.face.without_looks().params,
            age: now.aging.clone().unwrap_or_default().for_face(&now),
            height_m: body.height_m,
            mass_kg: body.mass_kg.unwrap_or(22.0 * body.height_m.powi(2)),
        }
    }
}

/// One number of a person.
#[derive(Debug, Clone, Copy)]
pub enum Knob {
    Face(ControlInfo),
    Look(&'static LookDial),
    Body(BodyDial),
    Whole(Whole),
    Age(&'static AgeControl),
    Pull(&'static Pull),
}

impl PartialEq for Knob {
    fn eq(&self, o: &Self) -> bool {
        self.name() == o.name()
    }
}

/// `brow_inner_up` as "Brow inner up".
pub(crate) fn words(name: &str) -> String {
    let mut c = name.chars();
    let first = c.next().map(char::to_uppercase);
    first
        .into_iter()
        .flatten()
        .chain(c)
        .map(|c| if matches!(c, '_' | '-') { ' ' } else { c })
        .collect()
}

/// What the two ends of a sculpt slider look like, from its name.
fn sculpt_ends(name: &str) -> [&'static str; 2] {
    let is = |list: &[&str]| list.iter().any(|w| name.split('_').any(|p| p == *w));
    if name.ends_with("hump") {
        ["straight", "humped"]
    } else if name.ends_with("flare") {
        ["closed", "flared"]
    } else if name.ends_with("classic") {
        ["their own", "classic"]
    } else if name.ends_with("taper") {
        ["square", "tapered"]
    } else if name.ends_with("open") {
        ["narrow", "wide open"]
    } else if is(&["spacing"]) {
        ["close", "apart"]
    } else if is(&["tilt", "angle", "corner"]) && !is(&["jaw", "tip"]) {
        ["down", "up"]
    } else if is(&["ratio"]) {
        ["thin", "full"]
    } else if is(&["width"]) {
        ["narrow", "wide"]
    } else if is(&["length", "long"]) {
        ["short", "long"]
    } else if is(&["height", "lift", "up"]) {
        ["low", "high"]
    } else if is(&["size"]) {
        ["small", "large"]
    } else if is(&["depth", "hollow", "crease", "groove", "fold", "dip"]) {
        ["soft", "deep"]
    } else if is(&["full", "fullness", "apple", "jowl", "bag"]) {
        ["flat", "full"]
    } else {
        ["back", "forward"]
    }
}

impl Knob {
    /// Its own name, unlike any other's.
    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Self::Face(c) => c.name.into(),
            Self::Look(d) => d.name.into(),
            Self::Body(d) => format!("body {}", d.name),
            Self::Whole(w) => format!("{w:?}").to_lowercase(),
            Self::Age(c) => format!("age {}", c.name),
            Self::Pull(p) => format!("muscle {}", p.name),
        }
    }

    /// Its name on screen.
    #[must_use]
    pub fn title(&self) -> String {
        match self {
            Self::Face(c) => words(c.name),
            Self::Look(d) => d.title.into(),
            Self::Body(d) => words(d.name.trim_end_matches("_cm")),
            Self::Whole(Whole::Fat) => "Body fat".into(),
            Self::Whole(w) => format!("{w:?}"),
            Self::Age(c) => match c.name {
                "sag" => "Sagging".into(),
                "hollow" => "Hollow cheeks".into(),
                "bone" => "Bones".into(),
                "growth" => "Ears and nose".into(),
                "sun" => "Sun on the skin".into(),
                "crepe" => "Thin skin".into(),
                "grey" => "Grey hair".into(),
                n => words(n),
            },
            Self::Pull(p) => p.title.into(),
        }
    }

    /// Its name on its own page, where "Nose length" is just "Length".
    #[must_use]
    pub fn short_title(&self) -> String {
        let all = self.title();
        let first = match Page::of(self) {
            Page::Nose => "Nose ",
            Page::EyeShape => "Eye ",
            Page::Brows => "Brow ",
            Page::Ears => "Ear ",
            Page::Neck => "Neck ",
            _ => return all,
        };
        all.strip_prefix(first).map_or(all.clone(), words)
    }

    /// What its two ends look like.
    #[must_use]
    pub fn ends(&self) -> [&'static str; 2] {
        match self {
            Self::Face(ControlInfo {
                ends: ["", ""],
                name,
                ..
            }) => sculpt_ends(name),
            Self::Face(c) => c.ends,
            Self::Look(d) => d.ends,
            Self::Body(d) => d.ends,
            Self::Whole(w) => match w {
                Whole::Estrogen | Whole::Testosterone => ["low", "high"],
                Whole::Age => ["18", "95"],
                Whole::Fat => ["lean", "heavy"],
                Whole::Muscle => ["slight", "strong"],
                Whole::Height => ["short", "tall"],
                Whole::Weight => ["light", "heavy"],
                Whole::Fitness => ["never moves", "trains hard"],
            },
            Self::Age(c) => c.ends,
            Self::Pull(p) if p.range[0] < 0.0 => match p.name {
                "look_up" | "tongue_up" => ["down", "up"],
                "tongue_out" => ["back", "out"],
                _ => ["their right", "their left"],
            },
            Self::Pull(_) => ["relaxed", "full"],
        }
    }

    #[must_use]
    pub fn range(&self) -> [f32; 2] {
        match self {
            Self::Face(_) => [-LIMIT, LIMIT],
            Self::Look(d) => d.range,
            Self::Body(d) => d.range,
            Self::Whole(w) => match w {
                Whole::Estrogen | Whole::Testosterone | Whole::Fitness => [0.0, 1.0],
                Whole::Age => [18.0, 95.0],
                Whole::Fat => [0.05, 0.5],
                Whole::Muscle => [0.4, 2.0],
                Whole::Height => [1.35, 2.25],
                Whole::Weight => [35.0, 250.0],
            },
            Self::Age(c) => [c.low, c.high],
            Self::Pull(p) => p.range,
        }
    }

    /// Left and right can differ.
    #[must_use]
    pub fn sides(&self) -> bool {
        match self {
            Self::Face(_) => true,
            Self::Body(d) => d.sides,
            Self::Pull(p) => p.sides,
            _ => false,
        }
    }

    /// A value in words people use.
    #[must_use]
    pub fn say(&self, v: f32) -> String {
        match self {
            Self::Whole(Whole::Age) => format!("{v:.0} years"),
            Self::Whole(Whole::Height) => format!("{:.0} cm", v * 100.0),
            Self::Whole(Whole::Weight) => format!("{v:.0} kg"),
            Self::Whole(Whole::Fat) => format!("{:.0}%", v * 100.0),
            Self::Body(d) if d.name.ends_with("_cm") => format!("{v:+.1} cm"),
            _ => {
                let [lo, hi] = self.range();
                format!(
                    "{:.0}",
                    if lo < 0.0 {
                        v / hi.max(-lo)
                    } else {
                        (v - lo) / (hi - lo)
                    } * 100.0
                )
            }
        }
    }

    /// Left and right values.
    #[must_use]
    pub fn get(&self, p: &PersonDraft, read: &Reading, m: &FaceMuscles) -> [f32; 2] {
        let b: &FaceBuild = &p.face.build;
        match self {
            Self::Face(c) => p.face.controls.get(c.name),
            Self::Look(d) => {
                [p.face
                    .looks
                    .dial(d.name)
                    .unwrap_or_else(|| d.get(&read.own)); 2]
            }
            Self::Body(d) => p.body.get(d.name),
            Self::Whole(w) => {
                [match w {
                    Whole::Estrogen => b.estrogen,
                    Whole::Testosterone => b.testosterone,
                    Whole::Age => b.age_years,
                    Whole::Fat => b.body_fat,
                    Whole::Muscle => b.muscle,
                    Whole::Height => read.height_m,
                    Whole::Weight => read.mass_kg,
                    Whole::Fitness => p.body.fitness.unwrap_or(0.5),
                }; 2]
            }
            Self::Age(c) => [read.age.get(c.name).unwrap_or(0.0); 2],
            Self::Pull(u) => (u.get)(m),
        }
    }

    /// Sets both sides, or one (0 the person's left, 1 the right).
    pub fn set(&self, p: &mut PersonDraft, m: &mut FaceMuscles, side: Option<usize>, v: f32) {
        let [lo, hi] = self.range();
        let v = v.clamp(lo, hi);
        let b: &mut FaceBuild = &mut p.face.build;
        match self {
            Self::Face(c) => {
                let side = side.map_or(
                    Side::Both,
                    |s| if s == 0 { Side::Left } else { Side::Right },
                );
                p.face.controls.set_side(c.name, side, v);
            }
            Self::Look(d) => {
                p.face.looks.set(d.name, Some(v));
            }
            Self::Body(d) => {
                p.body.set(d.name, side, v);
            }
            Self::Whole(w) => match w {
                Whole::Estrogen => b.estrogen = v,
                Whole::Testosterone => b.testosterone = v,
                Whole::Age => b.age_years = v,
                Whole::Fat => b.body_fat = v,
                Whole::Muscle => b.muscle = v,
                Whole::Height => p.body.height_m = Some(v),
                Whole::Weight => p.body.mass_kg = Some(v),
                Whole::Fitness => p.body.fitness = Some(v),
            },
            Self::Age(c) => {
                p.face.aging.set(c.name, v);
            }
            Self::Pull(u) => match side {
                Some(s) => (u.set)(m, s.min(1), v),
                None => (0..2).for_each(|s| (u.set)(m, s, v)),
            },
        }
    }

    /// Back to the person's own.
    pub fn reset(&self, p: &mut PersonDraft, m: &mut FaceMuscles) {
        let own = p.face.own_build();
        match self {
            Self::Look(d) => {
                p.face.looks.set(d.name, None);
            }
            Self::Whole(w) => match w {
                Whole::Estrogen => p.face.build.estrogen = own.estrogen,
                Whole::Testosterone => p.face.build.testosterone = own.testosterone,
                Whole::Age => p.face.build.age_years = own.age_years,
                Whole::Fat => p.face.build.body_fat = own.body_fat,
                Whole::Muscle => p.face.build.muscle = own.muscle,
                Whole::Height => p.body.height_m = None,
                Whole::Weight => p.body.mass_kg = None,
                Whole::Fitness => p.body.fitness = None,
            },
            Self::Age(c) => p.face.aging.release(c.name),
            _ => self.set(p, m, None, 0.0),
        }
    }

    /// Moved away from the person's own.
    #[must_use]
    pub fn moved(&self, p: &PersonDraft, m: &FaceMuscles) -> bool {
        let (b, own) = (&p.face.build, p.face.own_build());
        let far = |a: f32, b: f32| (a - b).abs() > 1e-3;
        match self {
            Self::Face(c) => p.face.controls.get(c.name) != [0.0; 2],
            Self::Look(d) => p.face.looks.dial(d.name).is_some(),
            Self::Body(d) => p.body.get(d.name) != [0.0; 2],
            Self::Whole(w) => match w {
                Whole::Estrogen => far(b.estrogen, own.estrogen),
                Whole::Testosterone => far(b.testosterone, own.testosterone),
                Whole::Age => far(b.age_years, own.age_years),
                Whole::Fat => far(b.body_fat, own.body_fat),
                Whole::Muscle => far(b.muscle, own.muscle),
                Whole::Height => p.body.height_m.is_some(),
                Whole::Weight => p.body.mass_kg.is_some(),
                Whole::Fitness => p.body.fitness.is_some(),
            },
            Self::Age(c) => p.face.aging.get(c.name).is_some(),
            Self::Pull(u) => (u.get)(m) != [0.0; 2],
        }
    }
}

/// Every knob there is.
pub fn every_knob() -> impl Iterator<Item = Knob> {
    use Whole as W;
    [
        W::Height,
        W::Weight,
        W::Fat,
        W::Muscle,
        W::Fitness,
        W::Age,
        W::Estrogen,
        W::Testosterone,
    ]
    .into_iter()
    .map(Knob::Whole)
    .chain(controls().map(Knob::Face))
    .chain(LOOK_DIALS.iter().map(Knob::Look))
    .chain(body_dials().map(Knob::Body))
    .chain(AGE_CONTROLS.iter().filter(|c| c.name != "age").map(Knob::Age))
    .chain(PULLS.iter().map(Knob::Pull))
}

/// The buttons down the left side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Area {
    People,
    Face,
    Eyes,
    Mouth,
    Skin,
    Hair,
    Body,
    Clothes,
    Age,
    Feelings,
}

impl Area {
    pub const ALL: [Area; 10] = [
        Area::People,
        Area::Face,
        Area::Eyes,
        Area::Mouth,
        Area::Skin,
        Area::Hair,
        Area::Body,
        Area::Clothes,
        Area::Age,
        Area::Feelings,
    ];

    /// Its pages, first the one that opens.
    pub fn pages(self) -> impl Iterator<Item = Page> {
        Page::ALL.into_iter().filter(move |p| p.area() == self)
    }
}

/// What the right side shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Page {
    Pick,
    Mix,
    Surprise,
    Head,
    Brows,
    Nose,
    Cheeks,
    Jaw,
    Ears,
    Neck,
    EyeShape,
    EyeColour,
    EyeWhites,
    Lips,
    Teeth,
    Bite,
    TeethShade,
    Skin,
    MakeUp,
    Hair,
    HairCurl,
    HairColour,
    HairHand,
    Build,
    Sizes,
    BodyMuscles,
    BodyFat,
    Bones,
    Details,
    Outfits,
    Pieces,
    Tailor,
    Pattern,
    Age,
    AgeSigns,
    Habits,
    Expression,
    FaceMuscles,
    Alive,
}

impl Page {
    pub const ALL: [Page; 39] = [
        Page::Pick,
        Page::Mix,
        Page::Surprise,
        Page::Head,
        Page::Brows,
        Page::Nose,
        Page::Cheeks,
        Page::Jaw,
        Page::Ears,
        Page::Neck,
        Page::EyeShape,
        Page::EyeColour,
        Page::EyeWhites,
        Page::Lips,
        Page::Teeth,
        Page::Bite,
        Page::TeethShade,
        Page::Skin,
        Page::MakeUp,
        Page::Hair,
        Page::HairCurl,
        Page::HairColour,
        Page::HairHand,
        Page::Build,
        Page::Sizes,
        Page::BodyMuscles,
        Page::BodyFat,
        Page::Bones,
        Page::Details,
        Page::Outfits,
        Page::Pieces,
        Page::Tailor,
        Page::Pattern,
        Page::Age,
        Page::AgeSigns,
        Page::Habits,
        Page::Expression,
        Page::FaceMuscles,
        Page::Alive,
    ];

    #[must_use]
    pub fn area(self) -> Area {
        match self {
            Page::Pick | Page::Mix | Page::Surprise => Area::People,
            Page::Head
            | Page::Brows
            | Page::Nose
            | Page::Cheeks
            | Page::Jaw
            | Page::Ears
            | Page::Neck => Area::Face,
            Page::EyeShape | Page::EyeColour | Page::EyeWhites => Area::Eyes,
            Page::Lips | Page::Teeth | Page::Bite | Page::TeethShade => Area::Mouth,
            Page::Skin | Page::MakeUp => Area::Skin,
            Page::Hair | Page::HairCurl | Page::HairColour | Page::HairHand => Area::Hair,
            Page::Build
            | Page::Sizes
            | Page::BodyMuscles
            | Page::BodyFat
            | Page::Bones
            | Page::Details => Area::Body,
            Page::Outfits | Page::Pieces | Page::Tailor | Page::Pattern => Area::Clothes,
            Page::Age | Page::AgeSigns | Page::Habits => Area::Age,
            Page::Expression | Page::FaceMuscles | Page::Alive => Area::Feelings,
        }
    }

    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            Page::Pick => "Pick someone",
            Page::Mix => "Mix",
            Page::Surprise => "Surprise me",
            Page::Head => "Head",
            Page::Brows => "Brows",
            Page::Nose => "Nose",
            Page::Cheeks => "Cheeks",
            Page::Jaw => "Jaw and chin",
            Page::Ears => "Ears",
            Page::Neck => "Neck",
            Page::EyeShape => "Shape",
            Page::EyeColour => "Colour",
            Page::EyeWhites => "Whites and lids",
            Page::Lips => "Lips",
            Page::Teeth => "Teeth",
            Page::Bite => "Bite and gaps",
            Page::TeethShade => "Tooth shade",
            Page::Skin => "Skin",
            Page::MakeUp => "Make-up",
            Page::Hair => "Cut",
            Page::HairCurl => "Volume and curl",
            Page::HairColour => "Hair colour",
            Page::HairHand => "By hand",
            Page::Build => "Build",
            Page::Sizes => "Sizes",
            Page::BodyMuscles => "Muscles",
            Page::BodyFat => "Fat",
            Page::Bones => "Bones",
            Page::Details => "Details",
            Page::Outfits => "Outfits",
            Page::Pieces => "Pieces",
            Page::Tailor => "Colour and cut",
            Page::Pattern => "Pattern",
            Page::Age => "Age and hormones",
            Page::AgeSigns => "Lines and sagging",
            Page::Habits => "Habits",
            Page::Expression => "Expression",
            Page::FaceMuscles => "Every muscle",
            Page::Alive => "Alive",
        }
    }

    /// Parts of a face that can be taken from someone else here.
    #[must_use]
    pub fn parts(self) -> &'static [FacePart] {
        match self {
            Page::Head => &[FacePart::Skull],
            Page::Brows => &[FacePart::Brows],
            Page::Nose => &[FacePart::Nose],
            Page::Cheeks => &[FacePart::Cheeks],
            Page::Jaw => &[FacePart::Jaw, FacePart::Chin],
            Page::Ears => &[FacePart::Ears],
            Page::EyeShape => &[FacePart::Eyes],
            Page::Lips => &[FacePart::Mouth],
            _ => &[],
        }
    }

    /// Where the camera goes: zoom and how far up from the middle of the
    /// head, metres. `None` leaves it.
    #[must_use]
    pub fn view(self) -> Option<(f32, f32)> {
        Some(match self {
            Page::EyeColour | Page::EyeWhites => (2.4, -0.012),
            Page::EyeShape | Page::Brows => (1.9, -0.005),
            Page::Nose => (1.9, -0.035),
            Page::Lips => (2.1, -0.07),
            Page::Teeth | Page::Bite | Page::TeethShade => (2.9, -0.075),
            Page::Jaw => (1.5, -0.07),
            Page::Pick
            | Page::Mix
            | Page::Surprise
            | Page::Head
            | Page::Cheeks
            | Page::Ears
            | Page::Neck
            | Page::Skin
            | Page::MakeUp
            | Page::Age
            | Page::AgeSigns
            | Page::Habits
            | Page::Hair
            | Page::HairCurl
            | Page::HairColour => (0.88, 0.0),
            // Room for long hair, and to turn the head beside it.
            Page::HairHand => (0.72, -0.02),
            _ => return None,
        })
    }

    /// The page of a group of face controls.
    fn of_group(g: Group) -> Self {
        match g {
            Group::Bones => Page::Head,
            Group::Brows => Page::Brows,
            Group::Eyes => Page::EyeShape,
            Group::Nose => Page::Nose,
            Group::Cheeks => Page::Cheeks,
            Group::Lips => Page::Lips,
            Group::Jaw => Page::Jaw,
            Group::Ears => Page::Ears,
            Group::Neck => Page::Neck,
        }
    }

    /// The page for a point on the face.
    #[must_use]
    pub fn of_point(name: &str) -> Self {
        let first = name.split('_').next().unwrap_or(name);
        match first {
            "brow" | "glabella" => Page::Brows,
            "eye" | "lid" | "under" => Page::EyeShape,
            "nose" | "nostril" => Page::Nose,
            "cheekbone" | "cheek" | "smile" => Page::Cheeks,
            "lip" | "mouth" => Page::Lips,
            "chin" | "jaw" => Page::Jaw,
            "ear" => Page::Ears,
            "throat" | "neck" => Page::Neck,
            _ => Page::Head,
        }
    }

    /// The page a knob is on.
    #[must_use]
    pub fn of(k: &Knob) -> Self {
        match k {
            Knob::Face(c) if matches!(c.name, "iris_size" | "pupil_size") => Page::EyeColour,
            Knob::Face(c) if c.name.starts_with("cheekbone") => Page::Cheeks,
            Knob::Face(c) if c.name.starts_with("jaw") => Page::Jaw,
            Knob::Face(c) => Self::of_group(c.group),
            Knob::Look(d) => match d.area {
                LookArea::Iris => Page::EyeColour,
                LookArea::EyeWhites => Page::EyeWhites,
                LookArea::Teeth => Page::Teeth,
                LookArea::TeethPlace => Page::Bite,
                LookArea::TeethColour => Page::TeethShade,
                LookArea::Skin | LookArea::Beard => Page::Skin,
                LookArea::MakeUp => Page::MakeUp,
                LookArea::BrowsLashes if d.name.starts_with("lash") => Page::EyeWhites,
                LookArea::BrowsLashes => Page::Brows,
                LookArea::HairCut => Page::Hair,
                LookArea::HairCurl => Page::HairCurl,
                LookArea::Hair => Page::HairColour,
            },
            Knob::Body(d) => match d.group {
                BodyGroup::Whole => Page::Build,
                BodyGroup::Shape => Page::Sizes,
                BodyGroup::Details => Page::Details,
                BodyGroup::Muscles => Page::BodyMuscles,
                BodyGroup::Fat => Page::BodyFat,
                BodyGroup::Bones => Page::Bones,
            },
            Knob::Whole(Whole::Age | Whole::Estrogen | Whole::Testosterone) => Page::Age,
            Knob::Whole(_) => Page::Build,
            Knob::Age(c) if c.group == "Habits" => Page::Habits,
            Knob::Age(_) => Page::AgeSigns,
            Knob::Pull(_) => Page::FaceMuscles,
        }
    }

    /// The knobs most people want first; the others are under "More".
    fn first(self) -> &'static [&'static str] {
        match self {
            Page::Head => &[
                "face_width",
                "face_length",
                "face_taper",
                "forehead_height",
                "forehead_slope",
                "midface_length",
                "skull_width",
                "feature_level",
            ],
            Page::Brows => &[
                "brow_up",
                "brow_inner_up",
                "brow_arch",
                "brow_turn",
                "brow_apart",
                "brow_thick",
                "brow_dense",
                "brow_fullness",
            ],
            Page::EyeShape => &[
                "eye_size",
                "eye_open",
                "eye_width",
                "eye_spacing",
                "eye_tilt",
                "eye_depth",
                "lid_crease",
                "lid_fold",
                "outer_corner_up",
            ],
            Page::Nose => &[
                "nose_length",
                "nose_width",
                "nose_bridge",
                "nose_hump",
                "nose_tip_up",
                "nose_tip_width",
                "nose_projection",
                "nostril_flare",
            ],
            Page::Cheeks => &[
                "cheekbone_height",
                "cheekbone_width",
                "cheek_fullness",
                "cheek_hollow",
                "cheek_dimple",
                "smile_fold",
            ],
            Page::Lips => &[
                "lip_fullness",
                "mouth_width",
                "upper_lip_height",
                "lower_lip_height",
                "cupid_bow",
                "mouth_corner",
                "mouth_up",
                "philtrum",
            ],
            Page::Jaw => &[
                "jaw_width",
                "jaw_angle",
                "jaw_height",
                "chin_length",
                "chin_width",
                "chin_projection",
                "chin_cleft",
                "jowl",
            ],
            Page::Ears => &["ear_size", "ear_out", "ear_height", "ear_turn", "ear_lobe"],
            Page::EyeColour => &[
                "eye_brown",
                "eye_gold",
                "eye_burst",
                "eye_rim",
                "iris_size",
                "pupil_size",
            ],
            Page::AgeSigns => &[
                "age lines",
                "age sag",
                "age hollow",
                "age grey",
                "age sun",
                "age spots",
                "age lips",
                "age neck",
            ],
            Page::Sizes => &[
                "body shoulder_width",
                "body bust",
                "body waist",
                "body hips",
                "body buttocks",
                "body thighs",
                "body leg_length",
            ],
            _ => &[],
        }
    }

    /// Its knobs: those to show first, and the rest.
    #[must_use]
    pub fn knobs(self) -> (Vec<Knob>, Vec<Knob>) {
        let mut all: Vec<Knob> = every_knob().filter(|k| Self::of(k) == self).collect();
        if all.len() <= 9 {
            return (all, Vec::new());
        }
        let first = self.first();
        let mut front: Vec<Knob> = first
            .iter()
            .filter_map(|n| all.iter().find(|k| k.name() == *n).copied())
            .collect();
        for k in &all {
            if front.len() >= 6 || !first.is_empty() {
                break;
            }
            if !front.contains(k) {
                front.push(*k);
            }
        }
        all.retain(|k| !front.contains(k));
        (front, all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_read_as_words() {
        assert_eq!(words("brow_inner_up"), "Brow inner up");
        assert_eq!(words(""), "");
    }

    #[test]
    fn every_knob_is_on_one_page_and_every_page_is_reached() {
        let all: Vec<Knob> = every_knob().collect();
        assert!(all.len() > 300, "{}", all.len());
        let mut seen = 0;
        for (p, n) in Page::ALL
            .iter()
            .flat_map(|p| p.first().iter().map(move |n| (*p, *n)))
        {
            assert!(
                all.iter().any(|k| k.name() == n && Page::of(k) == p),
                "{p:?} has no {n}"
            );
        }
        for a in Area::ALL {
            assert!(a.pages().next().is_some(), "{a:?} is empty");
            for p in a.pages() {
                let (front, more) = p.knobs();
                assert!(front.len() <= 9);
                seen += front.len() + more.len();
            }
        }
        assert_eq!(seen, all.len());
        for k in &all {
            assert_eq!(all.iter().filter(|o| *o == k).count(), 1, "{}", k.name());
            assert!(k.ends().iter().all(|e| !e.is_empty()), "{}", k.name());
        }
    }

    #[test]
    fn every_knob_keeps_what_it_is_set_to_and_goes_back() {
        let own = PersonDraft::of("Selene").unwrap();
        for k in every_knob() {
            let (mut p, mut m) = (own.clone(), FaceMuscles::default());
            let was = k.get(&p, &Reading::of(&p), &m)[0];
            let [lo, hi] = k.range();
            let to = if was > (lo + hi) * 0.5 {
                lo * 0.75 + hi * 0.25
            } else {
                lo * 0.25 + hi * 0.75
            };
            k.set(&mut p, &mut m, None, to);
            let now = k.get(&p, &Reading::of(&p), &m)[0];
            assert!(
                (now - to).abs() < 0.01 * (hi - lo),
                "{}: {now} for {to}",
                k.name()
            );
            assert!(k.moved(&p, &m), "{}", k.name());
            k.reset(&mut p, &mut m);
            assert!(!k.moved(&p, &m), "{}", k.name());
            assert_eq!(p, own, "{}", k.name());
        }
    }

    #[test]
    fn a_point_opens_a_page_of_the_face() {
        for h in foreplay_persona::face_control::handles() {
            assert!(
                matches!(
                    Page::of_point(h).area(),
                    Area::Face | Area::Eyes | Area::Mouth
                ),
                "{h}"
            );
        }
    }
}
