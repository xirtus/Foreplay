// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A whole person as they are being made: a [`FaceDraft`], a [`BodyDraft`] and
//! what they wear. It saves as text and turns into a game [`Person`].
//!
//! [`FaceMix`] mixes people: some of everybody's whole face, and single parts
//! of the face from someone else. [`body_dials`] lists every body control.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use foreplay_people::body_layers::{BodyLayers, Bone, FatPad, Muscle};
use foreplay_people::body_shape::{BodyArea, BodyDetail, BodyShape};
use foreplay_people::face_mix::{FacePart, mix_faces};
use foreplay_people::scan_face::IDENTITY;
use foreplay_people::tailored::Outfit;
use foreplay_people::{
    BodyArchetype, BodyType, Hormones, Life, Person, PersonError, PersonRecipe, body_type,
};

use crate::aging::{FaceAge, age_person};
use crate::face_cast::{CastMember, all_cast, cast_body, cast_member, cast_person_with};
use crate::face_control::{FaceControls, Group, controls};
use crate::face_space::{BrowShape, FaceParams};
use crate::face_studio::FaceDraft;

/// People mixed into a face.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FaceMix {
    /// Whole faces, each with its share (0 to 1). What the shares leave over
    /// is the draft's own person.
    pub people: Vec<(&'static str, f32)>,
    /// One part from someone, and how far it goes to theirs (0 to 1).
    pub parts: Vec<(FacePart, &'static str, f32)>,
}

/// People whose faces can be mixed: those with a scanned head.
#[must_use]
pub fn can_mix(who: &CastMember) -> bool {
    scan_of(who.name).is_some()
}

fn scan_of(name: &str) -> Option<&'static [f32; IDENTITY]> {
    static ALL: OnceLock<BTreeMap<&'static str, Box<[f32; IDENTITY]>>> = OnceLock::new();
    ALL.get_or_init(|| {
        all_cast()
            .filter_map(|c| Some((c.name, c.face().scan?)))
            .collect()
    })
    .get(name)
    .map(|b| &**b)
}

/// The part a slider of the face belongs to.
fn part_of(group: Group, name: &str) -> Option<FacePart> {
    Some(match group {
        Group::Bones => FacePart::Skull,
        Group::Brows => FacePart::Brows,
        Group::Eyes => FacePart::Eyes,
        Group::Nose => FacePart::Nose,
        Group::Cheeks => FacePart::Cheeks,
        Group::Lips => FacePart::Mouth,
        Group::Jaw if name.starts_with("chin") => FacePart::Chin,
        Group::Jaw => FacePart::Jaw,
        Group::Ears => FacePart::Ears,
        Group::Neck => return None,
    })
}

impl FaceMix {
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.people.iter().all(|p| p.1 <= 0.0) && self.parts.iter().all(|p| p.2 <= 0.0)
    }

    /// Shares of the others, never more than 1 together.
    fn shares(&self) -> impl Iterator<Item = (&'static CastMember, f32)> + '_ {
        let sum: f32 = self.people.iter().map(|p| p.1.max(0.0)).sum();
        let k = 1.0 / sum.max(1.0);
        self.people
            .iter()
            .filter(|p| p.1 > 0.0)
            .filter_map(move |(n, w)| Some((cast_member(n)?, w * k)))
    }

    /// How much of the draft's own person is left.
    #[must_use]
    pub fn own_share(&self) -> f32 {
        (1.0 - self.shares().map(|s| s.1).sum::<f32>()).max(0.0)
    }

    /// Who a part comes from, and how much.
    #[must_use]
    pub fn part(&self, part: FacePart) -> Option<(&'static str, f32)> {
        self.parts.iter().find(|p| p.0 == part).map(|p| (p.1, p.2))
    }

    /// Takes a part from someone, or gives it back.
    pub fn set_part(&mut self, part: FacePart, from: Option<(&'static str, f32)>) {
        self.parts.retain(|p| p.0 != part);
        if let Some((name, amount)) = from {
            self.parts.push((part, name, amount.clamp(0.0, 1.0)));
            self.parts.sort_by_key(|p| p.0 as usize);
        }
    }

    /// The change of `own`'s scanned head. People without one are left out.
    #[must_use]
    pub fn scan_change(&self, own: &CastMember) -> [f32; IDENTITY] {
        let none = [0.0; IDENTITY];
        let Some(from) = scan_of(own.name).filter(|_| !self.is_none()) else {
            return none;
        };
        let mut head = *from;
        for (who, w) in self.shares() {
            if let Some(s) = scan_of(who.name) {
                for ((h, s), f) in head.iter_mut().zip(s).zip(from) {
                    *h += w * (s - f);
                }
            }
        }
        let parts: Vec<(FacePart, &[f32], f32)> = self
            .parts
            .iter()
            .filter(|p| p.2 > 0.0)
            .filter_map(|(p, n, w)| Some((*p, &scan_of(n)?[..], *w)))
            .collect();
        if !parts.is_empty() {
            let mixed = mix_faces(&head, &parts);
            head = std::array::from_fn(|i| mixed.get(i).copied().unwrap_or(head[i]));
        }
        std::array::from_fn(|i| head[i] - from[i])
    }

    /// The change of `own`'s sliders.
    #[must_use]
    pub fn control_change(&self, own: &CastMember) -> FaceControls {
        let mut out = FaceControls::default();
        if self.is_none() || !can_mix(own) {
            return out;
        }
        let sliders = |c: &CastMember| c.face().sculpt;
        let mine = sliders(own);
        let people: Vec<_> = self
            .shares()
            .filter(|s| can_mix(s.0))
            .map(|(c, w)| (sliders(c), w))
            .collect();
        let parts: Vec<_> = self
            .parts
            .iter()
            .filter_map(|(p, n, w)| Some((*p, sliders(cast_member(n)?), *w)))
            .collect();
        for c in controls() {
            let Some(from) = mine.get(c.name) else {
                continue;
            };
            let at = |s: &crate::FaceSculpt| s.get(c.name).unwrap_or(from);
            let mut v = from + people.iter().map(|(s, w)| w * (at(s) - from)).sum::<f32>();
            for (p, s, w) in &parts {
                if part_of(c.group, c.name) == Some(*p) {
                    v += w * (at(s) - v);
                }
            }
            if v != from {
                out.set(c.name, v - from);
            }
        }
        out
    }

    /// Skin, brows, eyes and hair colour that come with the others.
    pub fn apply_params(&self, params: &mut FaceParams) {
        if self.is_none() {
            return;
        }
        let own = params.clone();
        for (who, w) in self.shares() {
            let p = who.params();
            macro_rules! blend {
                ($($f:ident)+) => { $(params.$f += w * (p.$f - own.$f);)+ };
            }
            blend!(melanin freckles flush lip_colour brow_fullness lash_fullness eye_shade stubble lid_rest hair_colour dark_roots bare);
            if let (Some(b), Some(a), Some(t)) =
                (&mut params.brow_shape, own.brow_shape, p.brow_shape)
            {
                add_brow(b, w, a, t);
            }
            // Eyes have one colour, that of whoever they are most like.
            if w > self.own_share() && self.shares().all(|o| o.1 <= w) {
                params.iris = p.iris;
            }
        }
        for (part, name, w) in &self.parts {
            let Some(p) = cast_member(name).map(CastMember::params) else {
                continue;
            };
            match part {
                FacePart::Brows => {
                    if let (Some(b), Some(t)) = (&mut params.brow_shape, p.brow_shape) {
                        let a = *b;
                        add_brow(b, *w, a, t);
                    }
                    params.brow_fullness += w * (p.brow_fullness - params.brow_fullness);
                }
                FacePart::Eyes => {
                    if *w >= 0.5 {
                        params.iris = p.iris;
                    }
                    params.lid_rest += w * (p.lid_rest - params.lid_rest);
                    params.lash_fullness += w * (p.lash_fullness - params.lash_fullness);
                }
                FacePart::Mouth => params.lip_colour += w * (p.lip_colour - params.lip_colour),
                _ => {}
            }
        }
    }

    pub(crate) fn parse(people: &str, parts: &str) -> Result<Self, String> {
        let one = |t: &str| {
            let bad = || format!("mix \"{t}\"");
            let (name, w) = t.rsplit_once(':').ok_or_else(bad)?;
            let who =
                cast_member(name.trim()).ok_or_else(|| format!("no one is called \"{name}\""))?;
            let w: f32 = w
                .trim()
                .parse()
                .ok()
                .filter(|w: &f32| w.is_finite())
                .ok_or_else(bad)?;
            Ok::<_, String>((who.name, w.clamp(0.0, 1.0)))
        };
        let list = |t: &str| {
            t.split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(String::from)
                .collect::<Vec<_>>()
        };
        let mut out = Self::default();
        for t in list(people) {
            out.people.push(one(&t)?);
        }
        for t in list(parts) {
            let (part, who) = t.split_once('=').ok_or_else(|| format!("part \"{t}\""))?;
            let part =
                FacePart::from_name(part).ok_or_else(|| format!("no part is called \"{part}\""))?;
            out.set_part(part, Some(one(who)?));
        }
        Ok(out)
    }

    pub(crate) fn lines(&self) -> [String; 2] {
        let people: Vec<String> = self
            .people
            .iter()
            .map(|(n, w)| format!("{n}:{w}"))
            .collect();
        let parts: Vec<String> = self
            .parts
            .iter()
            .map(|(p, n, w)| format!("{}={n}:{w}", p.name()))
            .collect();
        [people.join(","), parts.join(",")]
    }
}

fn add_brow(b: &mut BrowShape, w: f32, from: BrowShape, to: BrowShape) {
    b.height += w * (to.height - from.height);
    b.arch += w * (to.arch - from.arch);
    b.drop += w * (to.drop - from.drop);
    b.thickness += w * (to.thickness - from.thickness);
    b.density += w * (to.density - from.density);
}

/// Where a body dial belongs in a tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BodyGroup {
    /// Of the whole body.
    Whole,
    /// Sizes a tape measure finds.
    Shape,
    Details,
    Muscles,
    Fat,
    Bones,
}

impl BodyGroup {
    pub const ALL: [BodyGroup; 6] = [
        BodyGroup::Whole,
        BodyGroup::Shape,
        BodyGroup::Details,
        BodyGroup::Muscles,
        BodyGroup::Fat,
        BodyGroup::Bones,
    ];
}

/// One body control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyDial {
    pub name: &'static str,
    pub group: BodyGroup,
    pub range: [f32; 2],
    pub ends: [&'static str; 2],
    /// Left and right can differ.
    pub sides: bool,
}

/// Every body control, apart from height, weight and hormones.
pub fn body_dials() -> impl Iterator<Item = BodyDial> {
    let dial = |name, group, range, ends| BodyDial {
        name,
        group,
        range,
        ends,
        sides: matches!(group, BodyGroup::Muscles | BodyGroup::Fat),
    };
    let whole = [
        ("brawn", [-1.2, 1.5], ["slight", "muscular"]),
        ("flesh", [-1.2, 1.5], ["bony", "full"]),
        ("tone", [-1.0, 2.0], ["smooth", "carved"]),
    ];
    whole
        .into_iter()
        .map(move |(n, r, e)| dial(n, BodyGroup::Whole, r, e))
        .chain(BodyArea::ALL.into_iter().map(move |a| {
            let ends = match a {
                BodyArea::ShoulderSlope => ["square", "sloping"],
                BodyArea::BustLift | BodyArea::ButtockLift => ["low", "high"],
                BodyArea::LegLength | BodyArea::ArmLength => ["short", "long"],
                BodyArea::Belly | BodyArea::Bust | BodyArea::Buttocks | BodyArea::Chest => {
                    ["flat", "full"]
                }
                _ => ["narrow", "wide"],
            };
            dial(a.name(), BodyGroup::Shape, [-3.0, 3.0], ends)
        }))
        .chain(BodyDetail::ALL.into_iter().map(move |d| {
            dial(
                d.name(),
                BodyGroup::Details,
                [-d.limit_cm(), d.limit_cm()],
                ["less", "more"],
            )
        }))
        .chain(Muscle::ALL.into_iter().map(move |m| {
            dial(
                m.name(),
                BodyGroup::Muscles,
                [-2.0, 4.0],
                ["wasted", "huge"],
            )
        }))
        .chain(
            FatPad::ALL
                .into_iter()
                .map(move |p| dial(p.name(), BodyGroup::Fat, [-2.0, 6.0], ["lean", "full"])),
        )
        .chain(Bone::ALL.into_iter().map(move |b| {
            let ends = match b {
                Bone::NeckLength | Bone::UpperArm | Bone::Thigh => ["short", "long"],
                Bone::ShoulderHeight => ["low", "high"],
                Bone::PelvisForward => ["back", "forward"],
                Bone::Elbows | Bone::Wrists | Bone::Knees | Bone::Ankles => ["fine", "sturdy"],
                Bone::Hands | Bone::Feet => ["small", "large"],
                _ => ["narrow", "wide"],
            };
            dial(b.name(), BodyGroup::Bones, [-4.0, 4.0], ends)
        }))
}

fn body_dial(name: &str) -> Option<BodyDial> {
    body_dials().find(|d| d.name == name)
}

/// A body as it is being edited. Hormones, age, body fat and muscle are those
/// of the face ([`FaceDraft::build`]): one person has one of each.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BodyDraft {
    /// A named build ([`foreplay_people::BODY_TYPES`]); `None` is the person's own.
    pub build: Option<&'static str>,
    /// Another build mixed in, with its share.
    pub toward: Option<(&'static str, f32)>,
    /// `None`: what the build has.
    pub height_m: Option<f32>,
    pub mass_kg: Option<f32>,
    /// 0 never moves, 0.5 ordinary, 1 trains hard.
    pub fitness: Option<f32>,
    dials: BTreeMap<&'static str, [f32; 2]>,
}

impl BodyDraft {
    /// A dial, left and right; 0 changes nothing.
    #[must_use]
    pub fn get(&self, name: &str) -> [f32; 2] {
        self.dials.get(name).copied().unwrap_or([0.0; 2])
    }

    /// Sets a dial on both sides, or one (0 left, 1 right) where they can
    /// differ. False for an unknown name.
    pub fn set(&mut self, name: &str, side: Option<usize>, v: f32) -> bool {
        let Some(d) = body_dial(name).filter(|_| v.is_finite()) else {
            return false;
        };
        let v = v.clamp(d.range[0], d.range[1]);
        let mut now = self.get(d.name);
        match side.filter(|_| d.sides) {
            Some(s) => now[s.min(1)] = v,
            None => now = [v; 2],
        }
        if now == [0.0; 2] {
            self.dials.remove(d.name);
        } else {
            self.dials.insert(d.name, now);
        }
        true
    }

    /// The dials that were moved.
    pub fn dials(&self) -> impl Iterator<Item = (&'static str, [f32; 2])> + '_ {
        self.dials.iter().map(|(n, v)| (*n, *v))
    }

    /// The body for someone, with the hormones, age, fat and muscle of `face`.
    #[must_use]
    pub fn recipe(&self, face: &FaceDraft) -> PersonRecipe {
        self.recipe_with_archetype(face, None)
    }

    fn recipe_with_archetype(
        &self,
        face: &FaceDraft,
        archetype: Option<BodyArchetype>,
    ) -> PersonRecipe {
        let who = face.member();
        let own = cast_body(who);
        let of = |name: &str| body_type(name).map(|b: &BodyType| own.clone().with_build(b));
        let mut r = self.build.and_then(of).unwrap_or_else(|| own.clone());
        if let Some(arch) = archetype {
            r = arch.apply_to_recipe(r);
        }
        if let Some((b, t)) = self
            .toward
            .and_then(|(n, t)| Some((of(n)?, t.clamp(0.0, 1.0))))
        {
            let mix = |a: f32, b: f32| a + (b - a) * t;
            r.sex = mix(r.sex, b.sex);
            r.height_m = mix(r.height_m, b.height_m);
            r.mass_kg = r.mass_kg.zip(b.mass_kg).map(|(a, b)| mix(a, b));
            r.body_fat = mix(r.body_fat, b.body_fat);
            r.muscle = mix(r.muscle, b.muscle);
            r.measured = mix(r.measured, b.measured);
            r.body = BodyShape::SCAN.plus(&r.body, 1.0 - t).plus(&b.body, t);
            r.layers = BodyLayers::NONE.plus(&r.layers, 1.0 - t).plus(&b.layers, t);
        }
        // Fat and muscle on top of what this body has: the rest of it stays.
        let was = face.own_build();
        let (more_fat, more_muscle) = (
            face.build.body_fat - was.body_fat,
            face.build.muscle - was.muscle,
        );
        let fat = (r.body_fat + more_fat).clamp(0.05, 0.55);
        if let Some(m) = &mut r.mass_kg {
            *m *= (1.0 - r.body_fat) / (1.0 - fat) * (1.0 + 0.3 * more_muscle);
        }
        r.body_fat = fat;
        r.muscle = (r.muscle + more_muscle).clamp(0.4, 2.4);
        r.layers.set("brawn", r.layers.brawn + 1.1 * more_muscle);
        if let Some(h) = self.height_m {
            let h = h.clamp(1.35, 2.25);
            r.mass_kg = r.mass_kg.map(|m| m * (h / r.height_m).powi(2));
            r.height_m = h;
        }
        if let Some(m) = self.mass_kg {
            r.mass_kg = Some(m.clamp(35.0, 250.0));
        }
        let far = |a: f32, b: f32| (a - b).abs() > 1e-3;
        if far(face.build.estrogen, was.estrogen) || far(face.build.testosterone, was.testosterone)
        {
            let had = r.hormones();
            r.set_hormones(Hormones {
                estrogen: had.estrogen + face.build.estrogen - was.estrogen,
                testosterone: had.testosterone + face.build.testosterone - was.testosterone,
            });
        }
        if far(face.build.age_years, was.age_years) || self.fitness.is_some() {
            r.set_life(Life {
                age_years: face.build.age_years,
                fitness: self.fitness.unwrap_or(0.5),
                weight: 0.0,
            });
        }
        for (name, [l, right]) in &self.dials {
            if let Some(m) = Muscle::from_name(name) {
                let had = r.layers.muscle(m);
                r.layers.set_muscle_side(m, 0, had[0] + l);
                r.layers.set_muscle_side(m, 1, had[1] + right);
            } else if let Some(p) = FatPad::from_name(name) {
                r.layers.set_fat_side(p, 0, r.layers.fat_side(p, 0) + l);
                r.layers.set_fat_side(p, 1, r.layers.fat_side(p, 1) + right);
            } else if let Some(b) = Bone::from_name(name) {
                r.layers.set_bone(b, r.layers.bone(b) + l);
            } else if let Some(a) = BodyArea::from_name(name) {
                r.body.set(a, r.body.get(a) + l);
            } else if let Some(d) = BodyDetail::from_name(name) {
                r.body.set_detail(d, r.body.detail(d) + l);
            } else {
                let had = match *name {
                    "tone" => r.layers.tone,
                    "brawn" => r.layers.brawn,
                    _ => r.layers.flesh,
                };
                r.layers.set(name, had + l);
            }
        }
        r
    }

    /// Reads what [`std::fmt::Display`] writes.
    ///
    /// # Errors
    /// Says what is not understood.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let bad = || format!("body \"{part}\"");
            let (name, v) = part.split_once('=').ok_or_else(bad)?;
            let number = |t: &str| {
                t.trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(bad)
            };
            let build = |t: &str| body_type(t.trim()).map(|b| b.name).ok_or_else(bad);
            match name.trim() {
                "build" => out.build = Some(build(v)?),
                "toward" => {
                    let (n, t) = v.split_once(':').ok_or_else(bad)?;
                    out.toward = Some((build(n)?, number(t)?));
                }
                "height" => out.height_m = Some(number(v)?),
                "mass" => out.mass_kg = Some(number(v)?),
                "fitness" => out.fitness = Some(number(v)?),
                n => {
                    let ok = if let Some(base) = n.strip_suffix(".l") {
                        body_dial(base).is_some_and(|d| d.sides)
                            && out.set(base, Some(0), number(v)?)
                    } else if let Some(base) = n.strip_suffix(".r") {
                        body_dial(base).is_some_and(|d| d.sides)
                            && out.set(base, Some(1), number(v)?)
                    } else {
                        match v.split_once('/') {
                            Some((l, r)) => {
                                out.set(n, Some(0), number(l)?) && out.set(n, Some(1), number(r)?)
                            }
                            None => out.set(n, None, number(v)?),
                        }
                    };
                    if !ok {
                        return Err(bad());
                    }
                }
            }
        }
        Ok(out)
    }
}

impl std::fmt::Display for BodyDraft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts: Vec<String> = Vec::new();
        parts.extend(self.build.map(|b| format!("build={b}")));
        parts.extend(self.toward.map(|(b, t)| format!("toward={b}:{t}")));
        parts.extend(self.height_m.map(|v| format!("height={v}")));
        parts.extend(self.mass_kg.map(|v| format!("mass={v}")));
        parts.extend(self.fitness.map(|v| format!("fitness={v}")));
        parts.extend(self.dials.iter().map(|(n, [l, r])| {
            if l == r {
                format!("{n}={l}")
            } else {
                format!("{n}={l}/{r}")
            }
        }));
        f.write_str(&parts.join(","))
    }
}

/// A whole person as they are being made.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PersonDraft {
    pub face: FaceDraft,
    pub body: BodyDraft,
    /// Optional named body archetype applied before body dials.
    pub archetype: Option<BodyArchetype>,
    /// Real clothes; empty is plain sportswear.
    pub wear: Outfit,
}

impl PersonDraft {
    /// Someone from the cast, unchanged.
    #[must_use]
    pub fn of(cast: &str) -> Option<Self> {
        Some(Self {
            face: FaceDraft::of(cast)?,
            body: BodyDraft::default(),
            archetype: None,
            wear: Outfit::default(),
        })
    }

    /// Sets the body archetype applied before body dials.
    #[must_use]
    pub fn with_archetype(mut self, archetype: BodyArchetype) -> Self {
        self.archetype = Some(archetype);
        self
    }

    /// Converts this draft into a [`PersonRecipe`], applying [`Self::archetype`]
    /// before body dials.
    #[must_use]
    pub fn to_recipe(&self) -> PersonRecipe {
        let made = self.face.resolve();
        PersonRecipe {
            skin_tone: made.params.melanin,
            ..self.body.recipe_with_archetype(&self.face, self.archetype)
        }
    }

    /// As a posable game person, in their base body (nothing painted on; hang
    /// [`Self::wear`] on them with [`foreplay_people::hanger`]).
    ///
    /// # Errors
    /// As [`Person::new`].
    pub fn person(&self) -> Result<Person, PersonError> {
        let made = self.face.resolve();
        let recipe = PersonRecipe {
            skin_tone: made.params.melanin,
            ..self.body.recipe_with_archetype(&self.face, self.archetype)
        };
        let mut p = cast_person_with(self.face.member(), &recipe, made.params.eye_shape)?;
        let bad = |e: crate::FaceRigError| PersonError::Pose(e.to_string());
        made.shift.apply(&mut p).map_err(bad)?;
        self.face.controls.apply(&mut p).map_err(bad)?;
        if let Some(aging) = &made.params.aging {
            age_person(&mut p, &FaceAge::default(), &aging.for_face(&made.params)).map_err(bad)?;
        }
        p.set_outfit(p.outfit.base_body());
        p.outfit.hair_color = made.params.hair_colour.to_array();
        Ok(p)
    }

    /// Reads what [`std::fmt::Display`] writes; a saved face is a person too.
    ///
    /// # Errors
    /// Says what is not understood.
    pub fn parse(text: &str) -> Result<Self, String> {
        let line = |k: &str| text.lines().find_map(|l| l.trim().strip_prefix(k));
        let archetype = match line("archetype=").map(str::trim).filter(|s| !s.is_empty()) {
            Some(name) => Some(
                BodyArchetype::ALL
                    .into_iter()
                    .find(|arch| arch.name() == name)
                    .ok_or_else(|| format!("no archetype is called \"{name}\""))?,
            ),
            None => None,
        };
        Ok(Self {
            face: FaceDraft::parse(text)?,
            body: BodyDraft::parse(line("body=").unwrap_or(""))?,
            archetype,
            wear: Outfit::parse(line("wear=").unwrap_or(""))?,
        })
    }
}

impl std::fmt::Display for PersonDraft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.face)?;
        if let Some(arch) = self.archetype {
            writeln!(f, "archetype={}", arch.name())?;
        }
        if self.body != BodyDraft::default() {
            writeln!(f, "body={}", self.body)?;
        }
        if !self.wear.is_empty() {
            writeln!(f, "wear={}", self.wear)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_person_survives_saving() {
        let mut p = PersonDraft::of("Selene").unwrap();
        assert_eq!(PersonDraft::parse(&p.to_string()), Ok(p.clone()));
        p.face.mix.people = vec![("Noor", 0.3), ("Hana", 0.2)];
        p.face.mix.set_part(FacePart::Nose, Some(("Thalia", 0.8)));
        p.face.looks.set("tooth_gap", Some(0.3));
        p.face.aged = Some("a life of laughter");
        p.face.aging.set("sag", 0.4);
        p.body.build = Some("Runway");
        p.body.toward = Some(("Swimmer", 0.25));
        p.body.height_m = Some(1.8);
        assert!(p.body.set("quads", Some(0), 0.5));
        assert!(p.body.set("waist", None, -0.5));
        assert!(!p.body.set("no such dial", None, 1.0));
        p.wear = Outfit::named("office").unwrap();
        assert!(p.wear.get_mut("dress shirt").unwrap().set("sleeves", -0.5));
        assert_eq!(PersonDraft::parse(&p.to_string()), Ok(p));
    }

    #[test]
    fn body_dials_have_names_of_their_own_and_every_one_does_something() {
        let face = FaceDraft::default();
        let own = BodyDraft::default().recipe(&face);
        let all: Vec<BodyDial> = body_dials().collect();
        assert_eq!(all.len(), 3 + 19 + 9 + 17 + 13 + 15);
        for d in &all {
            assert_eq!(
                all.iter().filter(|e| e.name == d.name).count(),
                1,
                "{}",
                d.name
            );
            let mut b = BodyDraft::default();
            assert!(b.set(d.name, None, 0.4), "{}", d.name);
            assert_ne!(b.recipe(&face), own, "{}", d.name);
        }
    }

    #[test]
    fn one_part_changes_that_part_and_all_of_somebody_is_them() {
        let who = cast_member("Selene").unwrap();
        let other = cast_member("Noor").unwrap();
        assert_eq!(FaceMix::default().scan_change(who), [0.0; IDENTITY]);
        let all = FaceMix {
            people: vec![("Noor", 1.0)],
            ..FaceMix::default()
        };
        let (a, b, d) = (
            scan_of("Selene").unwrap(),
            scan_of("Noor").unwrap(),
            all.scan_change(who),
        );
        for i in 0..IDENTITY {
            assert!((a[i] + d[i] - b[i]).abs() < 1e-4);
        }
        assert!(can_mix(other));
        let mut nose = FaceMix::default();
        nose.set_part(FacePart::Nose, Some(("Noor", 1.0)));
        assert_ne!(nose.scan_change(who), [0.0; IDENTITY]);
    }

    #[test]
    fn more_fat_is_more_weight() {
        let mut face = FaceDraft::default();
        let own = BodyDraft::default().recipe(&face);
        face.build.body_fat += 0.12;
        let more = BodyDraft::default().recipe(&face);
        assert!(more.mass_kg.unwrap() > own.mass_kg.unwrap() * 1.1);
        assert_eq!(more.height_m, own.height_m);
    }

    #[test]
    fn asymmetric_fat_pads_round_trip_without_flattening() {
        let base = PersonDraft::of("Selene").unwrap();
        let text = format!("{base}body=lower_belly_fat.l=3, lower_belly_fat.r=-1\n");
        let parsed = PersonDraft::parse(&text).unwrap();
        let saved = parsed.to_string();
        assert!(saved.contains("lower_belly_fat=3/-1"), "{saved}");
        let reparsed = PersonDraft::parse(&saved).unwrap();
        assert_eq!(reparsed, parsed);
        let recipe = reparsed.to_recipe();
        assert!((recipe.layers.fat_side(FatPad::LowerBelly, 0) - 3.0).abs() < 1e-6);
        assert!((recipe.layers.fat_side(FatPad::LowerBelly, 1) - (-1.0)).abs() < 1e-6);
        assert!((recipe.layers.fat(FatPad::LowerBelly) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn archetype_round_trips_through_person_draft() {
        let base = PersonDraft::of("Selene").unwrap();
        let base_recipe = base.to_recipe();
        let text = format!("{base}archetype=powerlifter\n");
        let parsed = PersonDraft::parse(&text).unwrap();
        assert_eq!(parsed.archetype, Some(BodyArchetype::Powerlifter));
        assert_eq!(
            parsed,
            base.clone().with_archetype(BodyArchetype::Powerlifter)
        );
        let saved = parsed.to_string();
        assert!(saved.contains("archetype=powerlifter"), "{saved}");
        let reparsed = PersonDraft::parse(&saved).unwrap();
        assert_eq!(reparsed, parsed);
        let recipe = reparsed.to_recipe();
        assert_ne!(recipe.body_fat, base_recipe.body_fat);
        assert_ne!(recipe.layers.tone, base_recipe.layers.tone);
        assert_ne!(recipe.layers, base_recipe.layers);
        assert!((recipe.body_fat - 0.19).abs() < 1e-6);
        assert!((recipe.layers.tone - 1.25).abs() < 1e-6);
        assert!(PersonDraft::parse(&format!("{base}archetype=not_real\n")).is_err());
    }
}
