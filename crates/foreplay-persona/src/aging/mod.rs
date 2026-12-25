// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the years do to a face, on top of any finished adult head.
//!
//! [`AgeControls`] is what a tool edits: the age, and any part of ageing that
//! should not follow it (a life outdoors, a face that always frowned). What
//! nobody touched stays natural for the age. [`AgeControls::for_face`] turns it into
//! the plain numbers of a [`FaceAge`], and from those come
//!
//! * the shape: fat that thins out and slides down, bone that draws back,
//!   longer ears and nose ([`folds`]);
//! * wrinkles, grown from the person's own muscles ([`creases`]);
//! * the skin: sun spots, broken veins, crepe ([`AgedSkin`]).
//!
//! ```no_run
//! # use foreplay_persona::aging::AgeControls;
//! let mut age = AgeControls::default();
//! age.set("age", 70.0);
//! age.set("smiles", 1.0);
//! assert_eq!(AgeControls::parse(&age.to_string()).unwrap(), age);
//! ```
//!
//! Adults only: 18 to 95.
//!
//! Where the amounts come from:
//! * Eye opening 2.6 mm lower and 2.8 mm narrower, philtrum 2.5 mm longer,
//!   lower lip 1.3 mm thinner, nose 4.2 mm wider, women of 60-79 against
//!   20-39, 3D photographs (PMC7875215).
//! * Upper lip 18-19% longer and 33-41% thinner at 65-80 than at 20-30, MRI
//!   (doi 10.1097/PRS.0000000000005190).
//! * Ears 0.22 mm longer a year (Heathcote 1995).
//! * Lines come first beside the eyes in women and on the forehead in men, who
//!   get them earlier and deeper; between the brows not before 40
//!   (doi 10.1111/dsu.12377).
//! * Smoking adds 16% (men) to 31% (women) of wrinkled skin, thinness adds
//!   more, light skin that tans adds more (doi 10.1016/j.jid.2017.04.002).
//! * A deep nose-to-mouth fold is 1 to 3 mm deep (Modified Fitzpatrick scale).
//!
//! How the shape is spread over the face, and how the rest grows between the
//! measured ages, is set by eye.

pub mod creases;
pub mod folds;
pub mod table;

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_people::FaceMuscles;
use foreplay_people::basis::Basis;

pub use creases::{Creases, Habit};
pub use table::{CREASES_WGSL, CreaseTable};

use crate::face_control::FaceMesh;
use crate::face_space::FaceParams;

/// One control, for menus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgeControl {
    pub name: &'static str,
    pub group: &'static str,
    pub low: f32,
    pub high: f32,
    /// What the two ends look like.
    pub ends: [&'static str; 2],
}

const fn row(name: &'static str, group: &'static str, ends: [&'static str; 2]) -> AgeControl {
    AgeControl { name, group, low: 0.0, high: 1.5, ends }
}

/// Every control. 1 is a strong case in the seventies.
pub const AGE_CONTROLS: [AgeControl; 23] = [
    AgeControl { name: "age", group: "Age", low: 18.0, high: 95.0, ends: ["18", "95"] },
    row("lines", "Skin", ["smooth", "deeply lined"]),
    row("crepe", "Skin", ["firm", "thin and crinkled"]),
    row("sun", "Skin", ["never in the sun", "a life outdoors"]),
    row("spots", "Skin", ["none", "many age spots"]),
    row("veins", "Skin", ["none", "broken veins"]),
    AgeControl { name: "weight", group: "Shape", low: -1.0, high: 1.5, ends: ["gaunt", "heavy"] },
    row("sag", "Shape", ["tight", "loose and low"]),
    row("hollow", "Shape", ["full", "hollow"]),
    row("bone", "Shape", ["as at 30", "drawn back"]),
    row("growth", "Shape", ["as at 30", "longer ears and nose"]),
    row("lips", "Shape", ["as at 30", "thin and long"]),
    row("neck", "Shape", ["smooth neck", "cords and rings"]),
    row("eyes", "Eyes and teeth", ["clear", "small pupils, pale ring"]),
    row("teeth", "Eyes and teeth", ["as at 30", "worn and dark"]),
    row("grey", "Hair", ["own colour", "white"]),
    AgeControl { name: "hairloss", group: "Hair", low: 0.0, high: 2.0, ends: ["full head", "bald on top"] },
    row("smiles", "Habits", ["rarely smiles", "always smiled"]),
    row("frowns", "Habits", ["never frowns", "always frowned"]),
    row("raises", "Habits", ["still brows", "always raised brows"]),
    row("squints", "Habits", ["never squints", "always squinted"]),
    row("purses", "Habits", ["loose lips", "always pursed lips"]),
    row("pouts", "Habits", ["mouth at rest", "always turned down"]),
];

/// Ready-made ways to age: name, and what differs from the natural course, as
/// a factor. `weight` and `hairloss` say what is added by the seventies, for
/// they can be nothing by nature. [`AgeControls::mix`] blends several.
pub const AGE_PRESETS: [(&str, &[(&str, f32)]); 12] = [
    ("natural", &[]),
    ("gets round", &[("weight", 0.95), ("hollow", 0.35), ("lines", 0.7), ("sag", 1.2), ("neck", 0.8)]),
    ("gets thin and lined", &[("weight", -0.8), ("hollow", 1.35), ("lines", 1.25), ("neck", 1.3), ("crepe", 1.2)]),
    ("keeps their looks", &[("lines", 0.55), ("sag", 0.55), ("hollow", 0.6), ("spots", 0.3), ("crepe", 0.6), ("neck", 0.6), ("lips", 0.7)]),
    ("goes bald", &[("hairloss", 1.4)]),
    ("sheltered", &[("lines", 0.62), ("sun", 0.0), ("spots", 0.15), ("crepe", 0.7), ("veins", 0.3)]),
    ("outdoor worker", &[("lines", 1.3), ("sun", 2.2), ("spots", 1.5), ("crepe", 1.3), ("squints", 1.7), ("veins", 1.6)]),
    ("long-time smoker", &[("lines", 1.25), ("purses", 1.9), ("crepe", 1.35), ("hollow", 1.25), ("squints", 1.3)]),
    ("a life of laughter", &[("smiles", 1.7), ("squints", 1.3), ("frowns", 0.35), ("pouts", 0.3)]),
    ("a life of worry", &[("frowns", 1.7), ("raises", 1.6), ("pouts", 1.5), ("smiles", 0.5)]),
    ("lost a lot of weight", &[("weight", -0.7), ("hollow", 1.4), ("sag", 1.5), ("neck", 1.4)]),
    ("full face", &[("weight", 0.45), ("hollow", 0.35), ("lines", 0.75), ("sag", 1.15)]),
];

/// How a face has aged, as numbers. 0 is a young adult.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FaceAge {
    pub years: f32,
    pub lines: f32,
    pub crepe: f32,
    pub sun: f32,
    pub spots: f32,
    pub veins: f32,
    /// Fat on the face and neck against the one it was made with: -1 gaunt,
    /// 0 the same, 1 heavy.
    pub weight: f32,
    pub sag: f32,
    pub hollow: f32,
    pub bone: f32,
    pub growth: f32,
    pub lips: f32,
    pub neck: f32,
    /// Smaller pupils, yellower whites, and the pale ring round the iris.
    pub eyes: f32,
    pub teeth: f32,
    pub grey: f32,
    /// [`crate::scalp_hair::HairLoss::line`]; hair also thins by itself.
    pub hairloss: f32,
    /// How much of their life went into each expression; 0.5 is ordinary.
    pub smiles: f32,
    pub frowns: f32,
    pub raises: f32,
    pub squints: f32,
    pub purses: f32,
    pub pouts: f32,
    /// 0 woman .. 1 man.
    pub sex: f32,
    pub seed: u32,
}

fn ramp(a: f32, b: f32, x: f32) -> f32 {
    ((x - a) / (b - a)).max(0.0)
}

pub(crate) fn luck(seed: u32, k: u32) -> f32 {
    let mut h = seed.wrapping_mul(0x9e37_79b9) ^ k.wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) >> 8) as f32 / (1u32 << 24) as f32
}

/// How far a hairline has gone back. Two men in three lose some by 60; most
/// of these keep what grows on top, thinner. Women hardly lose the line.
fn hair_lost(years: f32, sex: f32, luck: f32) -> f32 {
    let pace = ramp(28.0, 74.0, years).powf(1.1).min(1.3);
    let man = pace * (0.12 + 1.15 * (luck - 0.2).max(0.0));
    // A bare crown is a choice (`goes bald`), never an accident.
    (man * ((sex - 0.35) / 0.4).clamp(0.0, 1.0) + 0.14 * pace * luck * (1.0 - sex)).min(0.7)
}

/// How full a face is at an age, against the same face at about 30. Round
/// cheeks slim down in the twenties, most people put weight on from their
/// thirties to their sixties, and old age takes it off again. `gains` and
/// `loses`, 0 .. 1, are how much of each this person gets.
fn weight_at(years: f32, gains: f32, loses: f32) -> f32 {
    let ease = |a: f32, b: f32| {
        let t = ((years - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let young = 0.45 * (1.0 - ease(17.0, 24.0));
    // One in seven or so stays as slim as they were.
    let middle = (1.3 * gains - 0.12).max(0.0) * ease(29.0, 56.0);
    let late = (0.25 + 0.75 * loses) * ease(66.0, 92.0);
    young + middle - late
}

impl FaceAge {
    /// Adds the years to an eyeball that already has its own look.
    pub fn dress_eye(&self, eye: &mut crate::face_space::EyeGlobe) {
        let old = self.eyes.max(0.0);
        if old <= 0.0 {
            return;
        }
        // 0.1 mm of radius in ten years, in ordinary room light.
        eye.pupil_radius *= 1.0 - 0.24 * old.min(1.6);
        let l = &mut eye.look;
        l.white_age = (l.white_age + 0.62 * old).min(1.0);
        l.veins = (l.veins + 0.2 * old).min(1.0);
        l.redness = (l.redness + 0.06 * old).min(1.0);
        // Half of the people past sixty have the ring, nearly all past ninety.
        let ring = 1.5 * old - 0.75 - 0.9 * luck(self.seed, 24);
        l.arcus = (l.arcus + ring.clamp(0.0, 1.0)).min(1.0);
    }

    /// Someone's teeth with the years on them: darker, yellower, worn at the
    /// edges, with more of the neck showing.
    #[must_use]
    pub fn teeth(&self, mut t: crate::person_looks::TeethLook) -> crate::person_looks::TeethLook {
        let old = self.teeth.max(0.0);
        if old > 0.0 {
            t.white = (t.white - 0.55 * old).max(-1.0);
            t.warm = (t.warm + 0.25 * old).min(1.0);
            t.worn = (t.worn + 0.55 * old).min(1.0);
            t.length = (t.length + 0.25 * old).min(1.0);
            t.crooked = (t.crooked + 0.16 * old).min(1.0);
            t.spacing = (t.spacing + 0.08 * old).min(1.0);
        }
        t
    }

    /// Hair gone and grown finer.
    #[must_use]
    pub fn hair_loss(&self) -> crate::scalp_hair::HairLoss {
        let old = ramp(45.0, 90.0, self.years).min(1.0);
        crate::scalp_hair::HairLoss { line: self.hairloss.max(0.0), thin: 0.55 * old, fine: old }
    }

    /// Body weight at this age, from the weight the person was made with.
    #[must_use]
    pub fn body_kg(&self, kg: f32) -> f32 {
        kg * (1.0 + if self.weight > 0.0 { 0.19 } else { 0.14 } * self.weight)
    }

    /// The ordinary course of ageing for this person. Two people of one age
    /// differ, by their seed.
    #[must_use]
    pub fn natural(years: f32, sex: f32, melanin: f32, seed: u32) -> Self {
        let years = if years.is_finite() { years.clamp(18.0, 95.0) } else { 30.0 };
        let sex = sex.clamp(0.0, 1.0);
        // Between 0.8 and 1.2 for most.
        let own = |k: u32| 0.78 + 0.44 * luck(seed, k);
        let habit = |k: u32| 0.25 + 0.5 * luck(seed, k);
        // Dark skin is shielded from the sun and lines about ten years later.
        let skin_years = years - 10.0 * ((melanin - 0.45) / 0.4).clamp(0.0, 1.0);
        let light = 1.0 - 0.75 * melanin.clamp(0.0, 1.0);
        let sun = ramp(28.0, 74.0, years).min(1.3) * (0.35 + 0.5 * luck(seed, 3)) * light;
        // Slow at first, faster after 50; women catch up around then.
        let pace = |a: f32, b: f32, p: f32, y: f32| ramp(a, b, y).powf(p).min(1.45);
        Self {
            years,
            lines: pace(26.0 - 3.0 * sex, 76.0, 1.1, skin_years) * own(1) * (0.85 + 0.3 * sun),
            crepe: pace(40.0, 78.0, 1.4, skin_years) * own(2) * (1.05 - 0.2 * sex),
            sun,
            spots: pace(42.0, 78.0, 1.2, years) * (0.4 + 0.9 * luck(seed, 4)) * light,
            veins: pace(40.0, 80.0, 1.2, years) * (0.2 + 0.8 * luck(seed, 5)) * light,
            weight: weight_at(years, luck(seed, 19), luck(seed, 20)),
            sag: pace(33.0, 73.0, 1.1, years) * own(6),
            hollow: pace(38.0, 76.0, 1.15, years) * own(7),
            bone: pace(40.0, 78.0, 1.2, years) * own(8),
            growth: pace(30.0, 75.0, 1.0, years) * own(9),
            lips: pace(33.0, 74.0, 1.15, years) * own(10),
            neck: pace(40.0, 74.0, 1.2, years) * own(11),
            eyes: pace(30.0, 78.0, 1.0, years) * own(21),
            teeth: pace(30.0, 78.0, 1.0, years) * own(22),
            hairloss: hair_lost(years, sex, luck(seed, 23)),
            grey: (ramp(34.0, 80.0, years).powf(1.8) * (0.7 + 0.6 * luck(seed, 12))).min(1.0),
            smiles: habit(13),
            frowns: habit(14),
            raises: habit(15),
            squints: habit(16),
            purses: habit(17),
            pouts: habit(18),
            sex,
            seed,
        }
    }

    fn part(&mut self, name: &str) -> Option<&mut f32> {
        Some(match name {
            "age" => &mut self.years,
            "lines" => &mut self.lines,
            "crepe" => &mut self.crepe,
            "sun" => &mut self.sun,
            "spots" => &mut self.spots,
            "veins" => &mut self.veins,
            "weight" => &mut self.weight,
            "sag" => &mut self.sag,
            "hollow" => &mut self.hollow,
            "bone" => &mut self.bone,
            "growth" => &mut self.growth,
            "lips" => &mut self.lips,
            "neck" => &mut self.neck,
            "eyes" => &mut self.eyes,
            "teeth" => &mut self.teeth,
            "grey" => &mut self.grey,
            "hairloss" => &mut self.hairloss,
            "smiles" => &mut self.smiles,
            "frowns" => &mut self.frowns,
            "raises" => &mut self.raises,
            "squints" => &mut self.squints,
            "purses" => &mut self.purses,
            "pouts" => &mut self.pouts,
            _ => return None,
        })
    }

    /// A control's value, by the names of [`AGE_CONTROLS`].
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f32> {
        let mut copy = *self;
        copy.part(name).map(|v| *v)
    }

    /// How far a habit's lines have set in, 0 none .. about 1.4.
    #[must_use]
    pub fn set_in(&self, habit: Habit) -> f32 {
        let l = self.lines.max(0.0);
        let man = self.sex;
        let often = |v: f32| 0.45 + 1.1 * v.clamp(0.0, 1.5);
        match habit {
            Habit::Smile => l * often(self.smiles) * 0.95,
            Habit::Squint => l.powf(1.0 + 0.2 * man) * often(self.squints),
            Habit::Raise => l.powf(1.2 - 0.3 * man) * often(self.raises) * (0.85 + 0.25 * man),
            Habit::Frown => l.powf(1.3) * often(self.frowns) * (0.9 + 0.2 * man),
            // A man's beard roots hold the skin round his mouth.
            Habit::Purse => l.powf(1.4) * often(self.purses) * (1.0 - 0.55 * man),
            Habit::Downturn => l.powf(1.2) * often(self.pouts) * 0.85,
            Habit::Nod => 0.9 * self.neck.max(0.0),
        }
    }

    /// What the skin's own colours and texture need to know.
    #[must_use]
    pub fn skin(&self) -> AgedSkin {
        AgedSkin {
            grown: true,
            crepe: self.crepe.max(0.0),
            sun: self.sun.max(0.0),
            spots: self.spots.max(0.0),
            veins: self.veins.max(0.0),
        }
    }
}

/// Ageing of the skin itself, for [`crate::face_detail::SkinLook`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AgedSkin {
    /// Lines and folds come from [`Creases`] and [`folds`]; the skin draws
    /// none of its own.
    pub grown: bool,
    pub crepe: f32,
    pub sun: f32,
    pub spots: f32,
    pub veins: f32,
}

/// The age of a face and what about it is out of the ordinary. The default
/// is the person's own age, aged the ordinary way.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AgeControls {
    own: BTreeMap<&'static str, f32>,
}

impl AgeControls {
    /// A preset of [`AGE_PRESETS`] for someone of this age.
    #[must_use]
    pub fn preset(name: &str, natural: &FaceAge) -> Option<Self> {
        Self::mix(&[(name, 1.0)], natural)
    }

    /// Several ways to age at once, each with its strength, 0 none .. 1 full:
    /// a bit of a life outdoors in somebody who gets round. `None` for a name
    /// that is not in [`AGE_PRESETS`].
    #[must_use]
    pub fn mix(ways: &[(&str, f32)], natural: &FaceAge) -> Option<Self> {
        let grown = ramp(28.0, 72.0, natural.years).min(1.0);
        let mut parts: BTreeMap<&str, f32> = BTreeMap::new();
        for (name, share) in ways {
            let (_, changes) = AGE_PRESETS.iter().find(|p| p.0 == *name)?;
            for (part, by) in *changes {
                let v = natural.get(part)?;
                let more = if matches!(*part, "weight" | "hairloss") { by * grown } else { v * (by - 1.0) };
                *parts.entry(part).or_insert(v) += share * more;
            }
        }
        let mut out = Self::default();
        for (part, v) in parts {
            out.set(part, v);
        }
        Some(out)
    }

    /// Sets a control for good; false for an unknown name.
    pub fn set(&mut self, name: &str, value: f32) -> bool {
        let Some(c) = AGE_CONTROLS.iter().find(|c| c.name == name) else { return false };
        if !value.is_finite() {
            return false;
        }
        self.own.insert(c.name, value.clamp(c.low, c.high));
        true
    }

    /// Lets a control follow the age again.
    pub fn release(&mut self, name: &str) {
        self.own.remove(name);
    }

    /// The value someone set; `None` while it is natural for the age.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f32> {
        self.own.get(name).copied()
    }

    /// Whether nobody has touched anything.
    #[must_use]
    pub fn is_natural(&self) -> bool {
        self.own.is_empty()
    }

    /// The numbers for one person, whose own age is `params.age_years`.
    #[must_use]
    pub fn for_face(&self, params: &FaceParams) -> FaceAge {
        let years = self.get("age").unwrap_or(params.age_years);
        let mut out = FaceAge::natural(years, params.sex_spectrum, params.melanin, params.seed);
        for (name, v) in &self.own {
            if let Some(part) = out.part(name) {
                *part = *v;
            }
        }
        out
    }

    /// Reads what `to_string` wrote: `age=70,smiles=1`.
    ///
    /// # Errors
    /// Names the part that makes no sense.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (name, v) = part.split_once('=').ok_or_else(|| format!("no value: {part}"))?;
            let v: f32 = v.trim().parse().map_err(|_| format!("not a number: {part}"))?;
            if !out.set(name.trim(), v) {
                return Err(format!("no such age control: {part}"));
            }
        }
        Ok(out)
    }
}

impl std::fmt::Display for AgeControls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (name, v)) in self.own.iter().enumerate() {
            write!(f, "{}{name}={v}", if i > 0 { "," } else { "" })?;
        }
        Ok(())
    }
}

/// Ages a finished, calm head: moves `head` and sets the age in `params`.
/// Does nothing to people without [`FaceParams::aging`].
///
/// `mean_cm` and `triangles` are of the mesh `head` is on, `scale` is
/// `head`'s units per centimetre of the mean head.
pub fn age_head(head: &mut [Vec3], mean_cm: &[Vec3], triangles: &[[u32; 3]], eyes: &[crate::face_space::EyeOpening; 2], scale: f32, params: &mut FaceParams) {
    let Some(controls) = &params.aging else { return };
    let age = controls.for_face(params);
    params.age_years = age.years;
    let moves = folds::offsets(&age, &FaceMesh { mean_cm, positions: head, triangles, eyes, scale });
    for (p, d) in head.iter_mut().zip(moves) {
        *p += d;
    }
}

/// The wrinkles of this face while `muscles` are at work; `None` for people
/// without [`FaceParams::aging`]. Growing them takes a moment the first time.
#[must_use]
pub fn creases_of(params: &FaceParams, muscles: &FaceMuscles) -> Option<Creases> {
    use std::sync::{Arc, Mutex};
    static LAST: Mutex<Vec<(u32, Arc<Creases>)>> = Mutex::new(Vec::new());
    let age = params.aging.as_ref()?.for_face(params);
    let kept = |seed: u32| LAST.lock().ok()?.iter().find(|l| l.0 == seed).map(|l| l.1.clone());
    let grown = kept(params.seed).unwrap_or_else(|| {
        let grown = Arc::new(Creases::grow(params.seed));
        if let Ok(mut last) = LAST.lock() {
            if last.len() >= 8 {
                last.remove(0);
            }
            last.push((params.seed, grown.clone()));
        }
        grown
    });
    let mut own = (*grown).clone();
    own.set(&age, muscles);
    Some(own)
}

/// Changes a game person from the shape of one age to another. Use it once,
/// when the rest of the face is made; `from` is [`FaceAge::default`] for a
/// face made young.
///
/// # Errors
/// If the face rig cannot be built.
pub fn age_person(person: &mut foreplay_people::Person, from: &FaceAge, to: &FaceAge) -> Result<(), crate::FaceRigError> {
    if from == to {
        return Ok(());
    }
    let rig = crate::people_bridge::face_rig()?;
    let mean: Vec<Vec3> = Basis::builtin().base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
    let now: Vec<Vec3> = person.body.rest_positions.iter().map(|&p| Vec3::from(p)).collect();
    let mesh = FaceMesh {
        mean_cm: &mean,
        positions: &now,
        triangles: person.triangles(),
        eyes: &rig.eyes,
        scale: person.rest_height() / crate::face_sculpt::MEAN_HEIGHT_CM,
    };
    let moves: Vec<[f32; 3]> = folds::offsets(to, &mesh)
        .into_iter()
        .zip(folds::offsets(from, &mesh))
        .map(|(b, a)| (b - a).to_array())
        .collect();
    person.add_rest_offsets(&moves);
    Ok(())
}

/// Makes a finished game person `years` old: their shape, their hair colour
/// and, through `looks`, their skin and wrinkles.
///
/// # Errors
/// If the face rig cannot be built.
pub fn grow_old(person: &mut foreplay_people::Person, looks: &mut FaceParams, years: f32) -> Result<(), crate::FaceRigError> {
    let controls = looks.aging.get_or_insert_default().clone();
    let from = controls.for_face(looks);
    looks.age_years = years.clamp(18.0, 95.0);
    let to = controls.for_face(looks);
    age_person(person, &from, &to)?;
    let grey = to.grey.clamp(0.0, 1.0);
    let hair = Vec3::from(person.outfit.hair_color).lerp(Vec3::new(0.52, 0.51, 0.50), grey);
    person.outfit.hair_color = hair.to_array();
    looks.hair_colour = hair;
    Ok(())
}

/// The body of a cast member at another age: the weight that comes and goes
/// with their face, the muscle, belly, seat and shoulders of those years.
/// A build of their own is that of the age they were made at.
#[must_use]
pub fn body_at(who: &crate::face_cast::CastMember, years: f32) -> foreplay_people::PersonRecipe {
    let mut looks = who.params();
    let controls = looks.aging.get_or_insert_default().clone();
    let life = |looks: &FaceParams| {
        let age = controls.for_face(looks);
        foreplay_people::Life {
            age_years: age.years,
            fitness: 0.5,
            // A body of factor e^(0.42 w) in mass.
            weight: age.body_kg(1.0).ln() / 0.42,
        }
    };
    let mut body = crate::face_cast::cast_body(who);
    // The usual build is that of a thirty-year-old.
    let own = looks.age_years;
    if who.groom.build <= 0.0 {
        looks.age_years = own.min(30.0);
    }
    let now = life(&looks);
    looks.age_years = years.clamp(18.0, 95.0);
    let then = life(&looks);
    // Only what lies between the two ages.
    body.life = Some(now);
    body.set_life(then);
    body.body_fat = body.body_fat.clamp(0.05, 0.55);
    body
}

/// A cast member at another age, face and body, with the looks to draw them
/// with. Pass poses through [`foreplay_people::Life::stoop`] of the person's
/// own [`life`](foreplay_people::PersonRecipe::life).
///
/// # Errors
/// If the person cannot be built.
pub fn person_at(who: &crate::face_cast::CastMember, years: f32) -> Result<(foreplay_people::Person, FaceParams), Box<dyn std::error::Error>> {
    let mut looks = who.params();
    let mut person = crate::face_cast::cast_person_with(who, &body_at(who, years), who.groom.eyes)?;
    grow_old(&mut person, &mut looks, years)?;
    Ok((person, looks))
}

#[cfg(test)]
mod tests;
