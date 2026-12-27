// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Everything about a face that is not its shape, as named dials: teeth,
//! irises, whites of the eyes, skin, brows, lashes and hair.
//!
//! [`EyeLook`] and [`TeethLook`] are part of [`FaceParams`]; at their default
//! nothing changes. [`LOOK_DIALS`] lists every dial with its range and what its
//! two ends look like, so that a tool can offer them all. [`Looks`] holds what
//! someone has changed; a dial that was never touched keeps the person's own.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_eyes::pigment::{Pigment, stroma_albedo};
use foreplay_eyes::{EyeAffect, EyeRecipe, EyeSurface, IrisPreset, IrisRecipe};

use crate::face_space::{FaceParams, IrisColour};
use crate::hair_edit::{MOST_TOUCHES, Touch};
use crate::lid_shape::EyeShape;
use crate::makeup::Style;
use crate::scalp_hair::HairStyle;

/// An eye colour to pick, as pigment near the pupil and in the rest of the iris.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeColour {
    pub name: &'static str,
    /// Brown and golden pigment near the pupil.
    inner: [f32; 2],
    /// The same in the rest of the iris.
    outer: [f32; 2],
}

/// Eye colours from palest to darkest, each clearly its own.
pub static EYE_COLOURS: [EyeColour; 18] = {
    const fn c(name: &'static str, inner: [f32; 2], outer: [f32; 2]) -> EyeColour {
        EyeColour { name, inner, outer }
    }
    [
        c("Ice blue", [0.1, 0.05], [0.02, 0.0]),
        c("Blue", [0.3, 0.1], [0.12, 0.0]),
        c("Deep blue", [0.4, 0.05], [0.3, 0.0]),
        c("Blue and gold", [0.4, 3.0], [0.1, 0.02]),
        c("Blue grey", [0.4, 0.15], [0.26, 0.05]),
        c("Grey", [0.55, 0.14], [0.42, 0.1]),
        c("Sea green", [0.3, 0.4], [0.08, 0.2]),
        c("Green", [0.4, 0.7], [0.14, 0.45]),
        c("Grey green", [0.6, 0.5], [0.42, 0.16]),
        c("Moss", [0.8, 1.4], [0.42, 0.7]),
        c("Hazel", [1.4, 2.6], [0.5, 0.45]),
        c("Golden hazel", [0.8, 4.0], [0.5, 1.1]),
        c("Amber", [0.8, 4.0], [0.75, 4.0]),
        c("Honey", [1.0, 1.6], [0.85, 0.75]),
        c("Chestnut", [1.4, 1.0], [1.1, 0.3]),
        c("Brown", [1.9, 0.8], [1.6, 0.2]),
        c("Dark brown", [2.8, 0.2], [2.3, 0.0]),
        c("Black brown", [4.4, 0.0], [3.8, 0.0]),
    ]
};

impl EyeColour {
    /// The colour with a name.
    #[must_use]
    pub fn named(name: &str) -> Option<&'static Self> {
        EYE_COLOURS
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name))
    }

    /// How it looks from a step away, for a swatch: near the pupil and the
    /// rest, linear.
    #[must_use]
    pub fn swatch(&self) -> [Vec3; 2] {
        [self.inner, self.outer].map(|[brown, gold]| stroma_albedo(Pigment::new(brown, gold), 0.6))
    }
}

/// How the irises and whites differ from the person's plain eye colour. Every
/// number is 0 for no change and goes from -1 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EyeLook {
    /// Eye colours, left and right; `None` keeps [`FaceParams::iris`].
    pub colour: [Option<&'static EyeColour>; 2],
    /// Brown pigment.
    pub brown: f32,
    /// Golden pigment.
    pub gold: f32,
    /// Pigment round the pupil against the rest.
    pub burst: f32,
    /// How far that ring reaches.
    pub burst_size: f32,
    /// How deep the fibres stand.
    pub fibres: f32,
    /// Little wells between the fibres.
    pub wells: f32,
    /// Rings where the iris folds as the pupil opens.
    pub rings: f32,
    /// Brown spots.
    pub spots: f32,
    /// Dark edge of the iris.
    pub rim: f32,
    /// Red in the white.
    pub redness: f32,
    /// Number of fine veins in the white.
    pub veins: f32,
    /// Bluish young white to yellowed old white.
    pub white_age: f32,
    /// Pale ring at the edge of the iris, 0 .. 1.
    pub arcus: f32,
    /// Dynamic physiological affect (`0..=1`: arousal, stress, fatigue, tear).
    /// Neutral ([`EyeAffect::default`]) leaves the recipe, surface, and lid openness bit-identical.
    pub affect: EyeAffect,
}

impl EyeLook {
    /// The recipe for the eye of a side (+1 the person's left).
    #[must_use]
    pub fn recipe(&self, side: f32, iris: IrisColour, seed: u32) -> EyeRecipe {
        let own = match iris {
            IrisColour::Brown => IrisPreset::Brown,
            IrisColour::Hazel => IrisPreset::Hazel,
            IrisColour::Green => IrisPreset::Green,
            IrisColour::Blue => IrisPreset::Blue,
        };
        let mut r = EyeRecipe::preset(own, seed);
        let plain = Self {
            affect: EyeAffect::default(),
            ..*self
        };
        if plain != Self::default() {
            if let Some(c) = self.colour[usize::from(side < 0.0)] {
                // The nearest preset in darkness has the build that goes with it.
                let like = if c.outer[0] < 1.0 {
                    IrisPreset::Blue
                } else {
                    IrisPreset::Brown
                };
                r.iris = IrisRecipe::preset(like, r.iris.seed);
                r.iris.inner = Pigment::new(c.inner[0], c.inner[1]);
                r.iris.outer = Pigment::new(c.outer[0], c.outer[1]);
            }
            let i: &mut IrisRecipe = &mut r.iris;
            // Gold laid over a pale eye turns it green at once, so a pale eye
            // takes less of it and takes it round the pupil.
            let pale = 1.0 / (1.0 + 2.0 * i.outer.eumelanin);
            for (p, more, gold) in [
                (&mut i.inner, 1.0 + self.burst, 1.6 - 0.5 * pale),
                (&mut i.outer, 1.0, 1.6 - 1.35 * pale),
            ] {
                p.eumelanin = (p.eumelanin * (1.1 * self.brown).exp() * more.max(0.2)
                    + 0.9 * self.brown.max(0.0))
                .clamp(0.02, 6.5);
                p.pheomelanin = (p.pheomelanin * more.max(0.2) + gold * self.gold).clamp(0.0, 4.0);
            }
            i.collarette = (i.collarette + 0.16 * self.burst_size).clamp(0.12, 0.6);
            i.relief = (i.relief * (0.8 * self.fibres).exp()).clamp(0.2, 2.6);
            let some = |n: u32, v: f32, most: f32| {
                if v < 0.0 {
                    (n as f32 * (1.0 + v)).round() as u32
                } else {
                    n + (most * v).round() as u32
                }
            };
            i.crypts = some(i.crypts, self.wells, 26.0);
            i.furrows = some(i.furrows, self.rings, 7.0);
            i.freckles = some(i.freckles, self.spots, 12.0);
            i.arcus = self.arcus.clamp(0.0, 1.0);
            i.root_ring = (i.root_ring + self.rim * if self.rim < 0.0 { i.root_ring } else { 1.0 })
                .clamp(0.0, 2.0);
            let s = &mut r.sclera;
            s.redness = (s.redness + 1.1 * self.redness).clamp(0.0, 1.6);
            s.vessels = some(s.vessels, self.veins, 160.0);
            s.age = (s.age + if self.white_age < 0.0 { 12.0 } else { 55.0 } * self.white_age)
                .clamp(18.0, 95.0);
        }
        r.apply_affect(self.affect);
        r
    }

    /// Modulates lid openness (`0.0` closed .. `1.0` normal .. `1.3` wide) with [`Self::affect`].
    #[must_use]
    pub fn lid_open(&self, base: f32) -> f32 {
        self.affect.lid_open(base)
    }

    /// Modulates tear-film roughness and fatigue lid shadow with [`Self::affect`].
    pub fn apply_surface(&self, surface: &mut EyeSurface) {
        self.affect.apply_surface(surface);
    }

    /// For looking up eyes already grown.
    pub(crate) fn key(&self) -> [u32; 18] {
        let c = |p: Option<&EyeColour>| {
            p.and_then(|p| EYE_COLOURS.iter().position(|e| e == p))
                .map_or(0, |k| k as u32 + 1)
        };
        let n = |v: f32| (v * 100.0).round() as i32 as u32;
        let a = self.affect.clamped();
        [
            c(self.colour[0]) * 32 + c(self.colour[1]),
            n(self.brown),
            n(self.gold),
            n(self.burst),
            n(self.burst_size),
            n(self.fibres),
            n(self.wells),
            n(self.rings),
            n(self.spots),
            n(self.rim),
            n(self.redness),
            n(self.veins),
            n(self.white_age),
            n(self.arcus),
            n(a.arousal),
            n(a.stress),
            n(a.fatigue),
            n(a.tear),
        ]
    }
}

/// Someone's teeth and gums. Every number is 0 for the usual adult set and
/// goes from -1 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TeethLook {
    pub size: f32,
    pub width: f32,
    pub length: f32,
    /// The two middle teeth against the others.
    pub front: f32,
    /// The teeth beside them.
    pub beside: f32,
    pub canine_length: f32,
    pub canine_point: f32,
    /// Corners of the front teeth.
    pub corners: f32,
    /// Space between the two middle teeth.
    pub gap: f32,
    /// Space between all of them.
    pub spacing: f32,
    /// How far out of line they stand.
    pub crooked: f32,
    /// Edges worn flat and short.
    pub worn: f32,
    pub arch_width: f32,
    /// How much the upper front teeth cover the lower ones.
    pub overbite: f32,
    /// How far the upper front teeth stand in front of the lower ones.
    pub overjet: f32,
    /// How much gum a smile shows.
    pub gum_show: f32,
    pub white: f32,
    pub warm: f32,
    pub gum_colour: f32,
    /// Which teeth stand out of line, and how.
    pub seed: u32,
}

impl TeethLook {
    /// What the enamel's colour is multiplied with.
    #[must_use]
    pub fn enamel(&self) -> Vec3 {
        let to = if self.white > 0.0 {
            Vec3::new(1.26, 1.32, 1.50)
        } else {
            Vec3::new(0.80, 0.68, 0.47)
        };
        let warm = Vec3::new(
            1.0 + 0.03 * self.warm,
            1.0 - 0.02 * self.warm,
            1.0 - 0.20 * self.warm,
        );
        Vec3::ONE.lerp(to, self.white.abs().min(1.0)) * warm
    }

    /// What the gums' colour is multiplied with.
    #[must_use]
    pub fn gums(&self) -> Vec3 {
        let to = if self.gum_colour > 0.0 {
            Vec3::new(0.52, 0.50, 0.55)
        } else {
            Vec3::new(1.18, 1.45, 1.42)
        };
        Vec3::ONE.lerp(to, self.gum_colour.abs().min(1.0))
    }

    /// The same teeth but for colour.
    #[must_use]
    pub fn shape_only(self) -> Self {
        Self {
            white: 0.0,
            warm: 0.0,
            gum_colour: 0.0,
            ..self
        }
    }
}

/// Where a dial belongs in a tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LookArea {
    /// Colour and pattern of the irises.
    Iris,
    /// The whites and the skin around the eyes.
    EyeWhites,
    Teeth,
    TeethPlace,
    TeethColour,
    Skin,
    MakeUp,
    BrowsLashes,
    /// A grown beard and moustache.
    Beard,
    /// Length and fall of the hair.
    HairCut,
    /// Straight, wavy or curly, and how neat.
    HairCurl,
    Hair,
}

impl LookArea {
    pub const ALL: [LookArea; 12] = [
        LookArea::Iris,
        LookArea::EyeWhites,
        LookArea::Teeth,
        LookArea::TeethPlace,
        LookArea::TeethColour,
        LookArea::Skin,
        LookArea::MakeUp,
        LookArea::BrowsLashes,
        LookArea::Beard,
        LookArea::HairCut,
        LookArea::HairCurl,
        LookArea::Hair,
    ];
}

/// One dial.
#[derive(Debug, Clone, Copy)]
pub struct LookDial {
    /// Name in files.
    pub name: &'static str,
    /// Name on screen.
    pub title: &'static str,
    pub area: LookArea,
    pub range: [f32; 2],
    /// What the two ends look like.
    pub ends: [&'static str; 2],
    get: fn(&FaceParams) -> f32,
    set: fn(&mut FaceParams, f32),
}

impl LookDial {
    #[must_use]
    pub fn get(&self, p: &FaceParams) -> f32 {
        (self.get)(p)
    }

    /// Sets it, held within its range.
    pub fn set(&self, p: &mut FaceParams, v: f32) {
        (self.set)(p, v.clamp(self.range[0], self.range[1]));
    }
}

macro_rules! dials {
    ($($name:literal $title:literal $area:ident [$lo:literal, $hi:literal] $low:literal $high:literal $($field:ident).+;)+) => {
        &[$(LookDial {
            name: $name,
            title: $title,
            area: LookArea::$area,
            range: [$lo, $hi],
            ends: [$low, $high],
            get: |p| p.$($field).+,
            set: |p, v| p.$($field).+ = v,
        }),+]
    };
}

/// Every dial.
pub static LOOK_DIALS: &[LookDial] = dials! {
    "eye_brown" "Brown" Iris [-1.0, 1.0] "paler" "browner" eye_look.brown;
    "eye_gold" "Gold" Iris [-1.0, 1.0] "cool" "golden" eye_look.gold;
    "eye_burst" "Sunburst" Iris [-1.0, 1.0] "even" "strong ring" eye_look.burst;
    "eye_burst_size" "Sunburst size" Iris [-1.0, 1.0] "small" "wide" eye_look.burst_size;
    "eye_rim" "Dark rim" Iris [-1.0, 1.0] "none" "strong" eye_look.rim;
    "eye_fibres" "Fibres" Iris [-1.0, 1.0] "smooth" "deep" eye_look.fibres;
    "eye_wells" "Wells" Iris [-1.0, 1.0] "none" "many" eye_look.wells;
    "eye_rings" "Folds" Iris [-1.0, 1.0] "none" "many" eye_look.rings;
    "eye_spots" "Iris freckles" Iris [-1.0, 1.0] "none" "many" eye_look.spots;
    "eye_arcus" "Pale ring of age" Iris [0.0, 1.0] "none" "strong" eye_look.arcus;
    "white_redness" "Redness" EyeWhites [-1.0, 1.0] "rested" "tired" eye_look.redness;
    "white_veins" "Fine veins" EyeWhites [-1.0, 1.0] "none" "many" eye_look.veins;
    "white_age" "White" EyeWhites [-1.0, 1.0] "bluish" "yellowed" eye_look.white_age;
    "eye_shade" "Shade round the eyes" EyeWhites [0.0, 1.0] "none" "deep" eye_shade;
    "lid_rest" "Resting lids" EyeWhites [0.0, 0.55] "wide awake" "sleepy" lid_rest;
    "tooth_size" "Size" Teeth [-1.0, 1.0] "small" "large" teeth.size;
    "tooth_width" "Width" Teeth [-1.0, 1.0] "narrow" "broad" teeth.width;
    "tooth_length" "Length" Teeth [-1.0, 1.0] "short" "long" teeth.length;
    "tooth_front" "Two front teeth" Teeth [-1.0, 1.0] "smaller" "bigger" teeth.front;
    "tooth_beside" "Teeth beside them" Teeth [-1.0, 1.0] "smaller" "bigger" teeth.beside;
    "tooth_corners" "Corners" Teeth [-1.0, 1.0] "square" "round" teeth.corners;
    "canine_length" "Canine length" Teeth [-1.0, 1.0] "level" "long" teeth.canine_length;
    "canine_point" "Canine point" Teeth [-1.0, 1.0] "blunt" "sharp" teeth.canine_point;
    "tooth_worn" "Wear" Teeth [0.0, 1.0] "fresh" "worn" teeth.worn;
    "tooth_gap" "Gap in the middle" TeethPlace [0.0, 1.0] "closed" "wide" teeth.gap;
    "tooth_spacing" "Spaces" TeethPlace [0.0, 1.0] "closed" "spaced" teeth.spacing;
    "tooth_crooked" "Crooked" TeethPlace [0.0, 1.0] "straight" "crooked" teeth.crooked;
    "tooth_arch" "Arch" TeethPlace [-1.0, 1.0] "narrow" "wide" teeth.arch_width;
    "tooth_overbite" "Overbite" TeethPlace [-1.0, 1.0] "open bite" "deep bite" teeth.overbite;
    "tooth_overjet" "Overjet" TeethPlace [-1.0, 1.0] "lower in front" "upper in front" teeth.overjet;
    "gum_show" "Gum in a smile" TeethPlace [-1.0, 1.0] "hidden" "shown" teeth.gum_show;
    "tooth_white" "Whiteness" TeethColour [-1.0, 1.0] "stained" "bright" teeth.white;
    "tooth_warm" "Warmth" TeethColour [-1.0, 1.0] "cool" "ivory" teeth.warm;
    "gum_colour" "Gums" TeethColour [-1.0, 1.0] "pale pink" "deep brown" teeth.gum_colour;
    "skin_tone" "Skin tone" Skin [0.0, 1.0] "very fair" "very deep" melanin;
    "freckles" "Freckles" Skin [0.0, 1.0] "none" "covered" freckles;
    "flush" "Flush" Skin [0.0, 1.0] "none" "rosy" flush;
    "uneven" "Unevenness" Skin [0.0, 1.0] "even" "natural" uneven;
    "stubble" "Stubble" Skin [0.0, 1.0] "clean shaven" "a few days" stubble;
    "lip_colour" "Lip colour" MakeUp [0.0, 1.0] "bare" "deep red" lip_colour;
    "bare" "Make-up" MakeUp [0.0, 1.0] "made up" "bare skin" bare;
    "makeup_strength" "How much of the style" MakeUp [0.0, 1.5] "none" "heavy" makeup.strength;
    "makeup_skin" "Base and powder" MakeUp [0.0, 1.5] "none" "heavy" makeup.on_skin;
    "makeup_cheeks" "Blush" MakeUp [0.0, 1.5] "none" "heavy" makeup.on_cheeks;
    "makeup_eyes" "Eyes and brows" MakeUp [0.0, 1.5] "none" "heavy" makeup.on_eyes;
    "makeup_lips" "Lipstick" MakeUp [0.0, 1.5] "none" "heavy" makeup.on_lips;
    "makeup_worn" "Worn off" MakeUp [0.0, 1.0] "just put on" "end of the day" makeup.worn;
    "brow_fullness" "Brow fullness" BrowsLashes [0.0, 1.0] "as grown" "strong" brow_fullness;
    "brow_shade" "Brow colour" BrowsLashes [-1.0, 1.0] "darker" "lighter" brow_shade;
    "lash_fullness" "Lashes" BrowsLashes [0.0, 1.0] "as grown" "dense" lash_fullness;
    "beard_moustache" "Moustache" Beard [0.0, 1.0] "none" "long" beard.moustache;
    "beard_patch" "Under the lip" Beard [0.0, 1.0] "none" "long" beard.patch;
    "beard_chin" "Chin beard" Beard [0.0, 1.0] "none" "long" beard.chin;
    "beard_jaw" "Jaw beard" Beard [0.0, 1.0] "none" "long" beard.jaw;
    "beard_cheeks" "Cheek beard" Beard [0.0, 1.0] "none" "long" beard.cheeks;
    "beard_density" "Beard density" Beard [0.0, 1.0] "sparse" "dense" beard.density;
    "beard_droop" "Moustache ends" Beard [0.0, 1.0] "trimmed" "past the mouth" beard.droop;
    "beard_curl" "Beard curl" Beard [0.0, 1.0] "straight" "wiry" beard.curl;
    "beard_grey" "Grey in the beard" Beard [0.0, 1.0] "none" "all" beard.grey;
    "beard_shade" "Beard colour" Beard [-1.0, 1.0] "darker" "lighter" beard.shade;
    "hair_length" "Length" HairCut [-1.0, 1.0] "shorter" "longer" hair_edit.length;
    "hair_fringe" "Fringe" HairCut [-1.0, 1.0] "shorter" "longer" hair_edit.fringe;
    "hair_top" "Top" HairCut [-1.0, 1.0] "shorter" "longer" hair_edit.top;
    "hair_sides" "Sides" HairCut [-1.0, 1.0] "shorter" "longer" hair_edit.sides;
    "hair_back" "Back" HairCut [-1.0, 1.0] "shorter" "longer" hair_edit.back;
    "hair_layers" "Layers" HairCut [-1.0, 1.0] "one length" "choppy" hair_edit.layers;
    "hair_part" "Parting" HairCut [-1.0, 1.0] "their right" "their left" hair_edit.part;
    "hair_fade" "Clipped sides" HairCut [-1.0, 1.0] "grown" "high fade" hair_edit.fade;
    "hair_line" "Hairline" HairCut [0.0, 1.0] "full" "gone back" hair_edit.hairline;
    "hair_volume" "Volume" HairCurl [-1.0, 1.0] "flat" "big" hair_edit.volume;
    "hair_thickness" "Thickness" HairCurl [-1.0, 1.0] "fine" "thick" hair_edit.thickness;
    "hair_curl" "Curl" HairCurl [-1.0, 1.0] "straight" "curly" hair_edit.curl;
    "hair_curl_size" "Size of the curls" HairCurl [-1.0, 1.0] "tight" "wide" hair_edit.curl_size;
    "hair_locks" "Locks" HairCurl [-1.0, 1.0] "loose hairs" "thick locks" hair_edit.locks;
    "hair_mess" "Tousled" HairCurl [-1.0, 1.0] "combed" "wild" hair_edit.mess;
    "hair_frizz" "Frizz" HairCurl [-1.0, 1.0] "sleek" "frizzy" hair_edit.frizz;
    "hair_ends" "Ends" Hair [-1.0, 1.0] "darker" "lighter" hair_edit.ends;
    "dark_roots" "Dark roots" Hair [0.0, 1.0] "none" "grown out" dark_roots;
    "hair_dye" "Dye over grey" Hair [0.0, 1.0] "grown" "fresh" hair_dye;
};

/// The dial of this name.
#[must_use]
pub fn look_dial(name: &str) -> Option<&'static LookDial> {
    LOOK_DIALS.iter().find(|d| d.name == name)
}

/// Several dials set together, by name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookPreset {
    pub name: &'static str,
    pub area: LookArea,
    dials: &'static [(&'static str, f32)],
    /// The make-up style it puts on, by name.
    style: Option<&'static str>,
}

impl LookPreset {
    /// Sets its dials, and puts the others of its kind back.
    pub fn put_on(&self, looks: &mut Looks) {
        for d in LOOK_DIALS.iter().filter(|d| self.reaches(d.area)) {
            looks.set(d.name, None);
        }
        for (name, v) in self.dials {
            looks.set(name, Some(*v));
        }
        if self.area == LookArea::MakeUp {
            looks.makeup = self.style.and_then(Style::named);
        }
    }

    /// The looks have this preset on.
    #[must_use]
    pub fn is_on(&self, looks: &Looks) -> bool {
        let same = self.area != LookArea::MakeUp || looks.makeup.map(|s| s.name) == self.style;
        same && LOOK_DIALS
            .iter()
            .filter(|d| self.reaches(d.area))
            .all(|d| looks.dial(d.name) == self.dials.iter().find(|p| p.0 == d.name).map(|p| p.1))
    }

    fn reaches(&self, a: LookArea) -> bool {
        a == self.area
            || self.area == LookArea::Teeth
                && matches!(a, LookArea::TeethPlace | LookArea::TeethColour)
    }
}

/// Teeth and make-up to begin from.
pub static LOOK_PRESETS: &[LookPreset] = {
    const fn p(
        area: LookArea,
        name: &'static str,
        dials: &'static [(&'static str, f32)],
    ) -> LookPreset {
        LookPreset { name, area, dials, style: None }
    }
    const fn style(name: &'static str) -> LookPreset {
        LookPreset { name, area: LookArea::MakeUp, dials: &[], style: Some(name) }
    }
    use LookArea::{MakeUp, Teeth};
    &[
        p(Teeth, "Their own", &[]),
        p(
            Teeth,
            "Film star",
            &[
                ("tooth_white", 0.9),
                ("tooth_warm", -0.4),
                ("tooth_corners", 0.3),
                ("canine_point", -0.5),
                ("tooth_arch", 0.4),
            ],
        ),
        p(Teeth, "Gap", &[("tooth_gap", 0.7), ("tooth_front", 0.2)]),
        p(
            Teeth,
            "Big front teeth",
            &[
                ("tooth_front", 0.9),
                ("tooth_length", 0.3),
                ("tooth_corners", 0.4),
            ],
        ),
        p(
            Teeth,
            "Small and spaced",
            &[("tooth_size", -0.6), ("tooth_spacing", 0.7)],
        ),
        p(
            Teeth,
            "Crowded",
            &[
                ("tooth_crooked", 0.9),
                ("tooth_arch", -0.6),
                ("tooth_size", 0.2),
            ],
        ),
        p(
            Teeth,
            "Long canines",
            &[("canine_length", 0.8), ("canine_point", 0.8)],
        ),
        p(
            Teeth,
            "Square and strong",
            &[
                ("tooth_size", 0.4),
                ("tooth_width", 0.4),
                ("tooth_corners", -0.8),
                ("canine_point", -0.6),
            ],
        ),
        p(
            Teeth,
            "Gummy smile",
            &[("gum_show", 0.9), ("tooth_length", -0.4)],
        ),
        p(
            Teeth,
            "Lower jaw ahead",
            &[("tooth_overjet", -0.9), ("tooth_overbite", -0.3)],
        ),
        p(
            Teeth,
            "Coffee and tea",
            &[
                ("tooth_white", -0.6),
                ("tooth_warm", 0.7),
                ("tooth_crooked", 0.3),
            ],
        ),
        p(
            Teeth,
            "Worn with age",
            &[
                ("tooth_worn", 0.8),
                ("tooth_white", -0.5),
                ("tooth_warm", 0.6),
                ("tooth_spacing", 0.15),
            ],
        ),
        p(MakeUp, "Their own", &[]),
        p(MakeUp, "None", &[("bare", 1.0), ("lip_colour", 0.0)]),
        p(MakeUp, "Light", &[("bare", 0.5), ("lip_colour", 0.25)]),
        p(MakeUp, "Evening", &[("bare", 0.0), ("lip_colour", 0.65)]),
        p(MakeUp, "Red lips", &[("bare", 0.3), ("lip_colour", 1.0)]),
        style("Barely there"),
        style("Everyday"),
        style("Office"),
        style("Dewy"),
        style("Sun kissed"),
        style("Classic red"),
        style("Soft glam"),
        style("Smoky"),
        style("Pin-up"),
        style("Sixties"),
        style("Disco"),
        style("Goth"),
        style("Grunge"),
        style("Kohl"),
        style("Bride"),
        style("Same as always"),
        style("Glitter"),
        style("Tidied"),
        style("Rock kohl"),
        style("Stage"),
    ]
};

/// Hair colours to pick, linear: grown ones, then dyes.
pub static HAIR_COLOURS: [(&str, [f32; 3]); 20] = [
    ("Black", [0.012, 0.010, 0.010]),
    ("Espresso", [0.036, 0.020, 0.013]),
    ("Chestnut", [0.095, 0.040, 0.020]),
    ("Light brown", [0.17, 0.095, 0.05]),
    ("Auburn", [0.195, 0.044, 0.014]),
    ("Copper", [0.36, 0.105, 0.025]),
    ("Dark blonde", [0.26, 0.165, 0.08]),
    ("Honey", [0.434, 0.262, 0.095]),
    ("Ash blonde", [0.342, 0.283, 0.196]),
    ("Platinum", [0.68, 0.60, 0.46]),
    ("Grey", [0.22, 0.215, 0.21]),
    ("Silver", [0.509, 0.491, 0.474]),
    ("White", [0.78, 0.76, 0.72]),
    ("Hot pink", [0.80, 0.03, 0.28]),
    ("Violet", [0.24, 0.05, 0.62]),
    ("Electric blue", [0.02, 0.16, 0.80]),
    ("Turquoise", [0.01, 0.50, 0.52]),
    ("Lime", [0.36, 0.72, 0.03]),
    ("Sunset orange", [0.86, 0.20, 0.02]),
    ("Cherry", [0.50, 0.006, 0.03]),
];

/// What someone has changed about a person's looks.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Looks {
    dials: BTreeMap<&'static str, f32>,
    /// Eye colours, left and right.
    pub eyes: [Option<&'static EyeColour>; 2],
    pub hair: Option<HairStyle>,
    /// Linear RGB.
    pub hair_colour: Option<[f32; 3]>,
    pub eye_shape: Option<EyeShape>,
    /// The make-up style they wear.
    pub makeup: Option<&'static Style>,
    /// Which teeth stand out of line.
    pub teeth_seed: u32,
    /// Hair that was cut, combed or dyed by hand, the oldest first.
    pub touches: Vec<Touch>,
}

impl Looks {
    #[must_use]
    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }

    /// What a dial was set to; `None` leaves it as the person has it.
    #[must_use]
    pub fn dial(&self, name: &str) -> Option<f32> {
        self.dials.get(name).copied()
    }

    /// Sets a dial, or with `None` gives it back. False for an unknown name.
    pub fn set(&mut self, name: &str, v: Option<f32>) -> bool {
        let Some(d) = look_dial(name) else {
            return false;
        };
        match v.filter(|v| v.is_finite()) {
            Some(v) => self.dials.insert(d.name, v.clamp(d.range[0], d.range[1])),
            None => self.dials.remove(d.name),
        };
        true
    }

    /// The dials that were set.
    pub fn dials(&self) -> impl Iterator<Item = (&'static str, f32)> + '_ {
        self.dials.iter().map(|(n, v)| (*n, *v))
    }

    /// Puts the changes on a person.
    pub fn apply(&self, p: &mut FaceParams) {
        if let Some(s) = self.makeup {
            p.makeup = s.on(self.dial("skin_tone").unwrap_or(p.melanin));
        }
        for (name, v) in &self.dials {
            if let Some(d) = look_dial(name) {
                d.set(p, *v);
            }
        }
        for (to, from) in p.eye_look.colour.iter_mut().zip(self.eyes) {
            *to = from.or(*to);
        }
        if let Some(h) = self.hair {
            p.hair = h;
        }
        if let Some(c) = self.hair_colour {
            p.hair_colour = Vec3::from(c);
            // A colour that was picked is there to be seen, at any age.
            if !self.dials.contains_key("hair_dye") {
                p.hair_dye = 1.0;
            }
        }
        if let Some(e) = self.eye_shape {
            p.eye_shape = e;
        }
        p.teeth.seed = self.teeth_seed;
        p.hair_edit.touches = self.touches.as_slice().into();
    }

    /// Reads what [`std::fmt::Display`] writes.
    ///
    /// # Errors
    /// Says what is not understood.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let bad = || format!("looks \"{part}\"");
            let (name, v) = part.split_once('=').ok_or_else(bad)?;
            let iris = EyeColour::named;
            match name {
                "eye_left" => out.eyes[0] = Some(iris(v).ok_or_else(bad)?),
                "eye_right" => out.eyes[1] = Some(iris(v).ok_or_else(bad)?),
                "hair" => out.hair = Some(HairStyle::parse(v).ok_or_else(bad)?),
                "eye_shape" => out.eye_shape = Some(EyeShape::parse(v).ok_or_else(bad)?),
                "makeup" => out.makeup = Some(Style::named(v).ok_or_else(bad)?),
                "hand" => {
                    if out.touches.len() < MOST_TOUCHES {
                        out.touches.push(v.parse().map_err(|()| bad())?);
                    }
                }
                "teeth_seed" => out.teeth_seed = v.parse().map_err(|_| bad())?,
                "hair_colour" => {
                    let c: Vec<f32> = v
                        .split('/')
                        .filter_map(|t| t.parse().ok())
                        .filter(|v: &f32| v.is_finite())
                        .collect();
                    out.hair_colour = Some(
                        <[f32; 3]>::try_from(c)
                            .map_err(|_| bad())?
                            .map(|v| v.clamp(0.0, 1.0)),
                    );
                }
                _ => {
                    let v = v.parse::<f32>().map_err(|_| bad())?;
                    if !out.set(name, Some(v)) {
                        return Err(bad());
                    }
                }
            }
        }
        Ok(out)
    }
}

/// The word [`HairStyle::parse`] reads.
#[must_use]
pub fn hair_name(h: HairStyle) -> &'static str {
    match h {
        HairStyle::None => "none",
        HairStyle::Buzz => "buzz",
        HairStyle::Short => "short",
        HairStyle::Bob => "bob",
        HairStyle::Long => "long",
        HairStyle::LongWavy => "wavy",
        HairStyle::Coily => "coily",
        HairStyle::Cut(c) => c.name(),
    }
}

/// Every hair style there is.
pub fn hair_styles() -> impl Iterator<Item = HairStyle> {
    use HairStyle as H;
    [
        H::None,
        H::Buzz,
        H::Short,
        H::Bob,
        H::Long,
        H::LongWavy,
        H::Coily,
    ]
    .into_iter()
    .chain(crate::haircut::Haircut::ALL.into_iter().map(H::Cut))
}

impl std::fmt::Display for Looks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts: Vec<String> = self.dials.iter().map(|(n, v)| format!("{n}={v}")).collect();
        for (n, e) in ["eye_left", "eye_right"].iter().zip(self.eyes) {
            parts.extend(e.map(|e| format!("{n}={}", e.name)));
        }
        parts.extend(self.hair.map(|h| format!("hair={}", hair_name(h))));
        parts.extend(
            self.hair_colour
                .map(|[r, g, b]| format!("hair_colour={r}/{g}/{b}")),
        );
        parts.extend(
            self.eye_shape
                .map(|e| format!("eye_shape={}", format!("{e:?}").to_lowercase())),
        );
        parts.extend(self.makeup.map(|s| format!("makeup={}", s.name)));
        if self.teeth_seed != 0 {
            parts.push(format!("teeth_seed={}", self.teeth_seed));
        }
        parts.extend(self.touches.iter().map(|t| format!("hand={t}")));
        f.write_str(&parts.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_dial_reads_back_what_it_sets_and_names_are_unique() {
        for d in LOOK_DIALS {
            let mut p = FaceParams::default();
            for v in d.range {
                d.set(&mut p, v);
                assert_eq!(d.get(&p), v, "{}", d.name);
            }
            assert_eq!(
                LOOK_DIALS.iter().filter(|e| e.name == d.name).count(),
                1,
                "{}",
                d.name
            );
            assert!(!d.ends[0].is_empty() && !d.ends[1].is_empty());
        }
        for a in LookArea::ALL {
            assert!(LOOK_DIALS.iter().any(|d| d.area == a), "{a:?}");
        }
    }

    #[test]
    fn presets_set_dials_that_exist_and_come_off_again() {
        for p in LOOK_PRESETS {
            assert!(
                p.dials.iter().all(|(n, v)| look_dial(n)
                    .is_some_and(|d| p.reaches(d.area) && (d.range[0]..=d.range[1]).contains(v))),
                "{}",
                p.name
            );
            let mut l = Looks::default();
            l.set("tooth_gap", Some(0.9));
            p.put_on(&mut l);
            assert!(p.is_on(&l), "{}", p.name);
        }
    }

    #[test]
    fn looks_survive_saving() {
        let mut l = Looks::default();
        assert_eq!(Looks::parse(&l.to_string()), Ok(l.clone()));
        l.set("tooth_gap", Some(0.4));
        l.set("eye_gold", Some(-0.25));
        l.eyes = [EyeColour::named("Honey"), EyeColour::named("Sea green")];
        l.hair = HairStyle::parse("quiff");
        l.hair_colour = Some([0.1, 0.2, 0.3]);
        l.eye_shape = Some(EyeShape::Level);
        l.teeth_seed = 9;
        l.makeup = Style::named("Classic red");
        l.set("makeup_worn", Some(0.5));
        assert_eq!(Looks::parse(&l.to_string()), Ok(l.clone()));
        assert!(!l.set("no such dial", Some(1.0)));
        assert!(Looks::parse("tooth_gap=much").is_err());
        for h in hair_styles() {
            assert_eq!(HairStyle::parse(hair_name(h)), Some(h));
        }
    }

    #[test]
    fn a_style_goes_on_with_its_dials_and_comes_off() {
        let preset = |n: &str| LOOK_PRESETS.iter().find(|p| p.name == n).unwrap();
        let mut l = Looks::default();
        preset("Smoky").put_on(&mut l);
        l.set("makeup_eyes", Some(0.5));
        let mut p = FaceParams::default();
        l.apply(&mut p);
        assert_eq!(p.makeup.style.map(|s| s.name), Some("Smoky"));
        assert_eq!(p.makeup.on_eyes, 0.5);
        preset("Red lips").put_on(&mut l);
        assert!(l.makeup.is_none() && preset("Red lips").is_on(&l) && !preset("Smoky").is_on(&l));
        for s in &crate::makeup::STYLES {
            assert!(preset(s.name).style.is_some(), "{} is not on the shelf", s.name);
        }
    }

    #[test]
    fn plain_eyes_stay_plain() {
        for side in [1.0, -1.0] {
            assert_eq!(
                EyeLook::default().recipe(side, IrisColour::Green, 5),
                EyeRecipe::preset(IrisPreset::Green, 5)
            );
        }
        let odd = EyeLook {
            colour: [None, EyeColour::named("Blue")],
            ..EyeLook::default()
        };
        assert_ne!(
            odd.recipe(1.0, IrisColour::Brown, 5).iris.outer,
            odd.recipe(-1.0, IrisColour::Brown, 5).iris.outer
        );
    }

    #[test]
    fn neutral_eye_affect_is_bit_identical() {
        for (iris, preset) in [
            (IrisColour::Brown, IrisPreset::Brown),
            (IrisColour::Hazel, IrisPreset::Hazel),
            (IrisColour::Green, IrisPreset::Green),
            (IrisColour::Blue, IrisPreset::Blue),
        ] {
            let expected = EyeRecipe::preset(preset, 17);
            for side in [1.0, -1.0] {
                let got = EyeLook::default().recipe(side, iris, 17);
                assert_eq!(got, expected);
                assert_eq!(
                    got.anatomy.pupil_radius.to_bits(),
                    expected.anatomy.pupil_radius.to_bits()
                );
                assert_eq!(
                    got.sclera.redness.to_bits(),
                    expected.sclera.redness.to_bits()
                );
            }
        }
        let styled = EyeLook {
            brown: 0.25,
            redness: 0.15,
            ..EyeLook::default()
        };
        let base = styled.recipe(1.0, IrisColour::Hazel, 9);
        let neutral = EyeLook {
            affect: EyeAffect::default(),
            ..styled
        };
        let nan_neg = EyeLook {
            affect: EyeAffect {
                arousal: f32::NAN,
                stress: -1.0,
                fatigue: -0.0,
                tear: f32::NEG_INFINITY,
            },
            ..styled
        };
        for l in [neutral, nan_neg] {
            let r = l.recipe(1.0, IrisColour::Hazel, 9);
            assert_eq!(r.anatomy.pupil_radius.to_bits(), base.anatomy.pupil_radius.to_bits());
            assert_eq!(r.sclera.redness.to_bits(), base.sclera.redness.to_bits());
            assert_eq!(r.iris, base.iris);
            assert_eq!(r.sclera, base.sclera);
            assert_eq!(l.key(), styled.key());
            assert_eq!(l.lid_open(1.0).to_bits(), 1.0f32.to_bits());
            let mut surf = EyeSurface::default();
            l.apply_surface(&mut surf);
            assert_eq!(surf, EyeSurface::default());
        }
    }

    #[test]
    fn eye_affect_shifts_pupil_sclera_and_lids_without_changing_mesh() {
        use crate::face_space::EyeGlobe;
        use crate::skin_shading::grown_eye;
        use foreplay_eyes::{MAX_PUPIL_DIAMETER_MM, MIN_PUPIL_DIAMETER_MM, UvLayout};

        let calm_look = EyeLook::default();
        let aroused_look = EyeLook {
            affect: EyeAffect { arousal: 0.9, ..EyeAffect::default() },
            ..EyeLook::default()
        };
        let scared_look = EyeLook {
            affect: EyeAffect { arousal: 0.6, stress: 1.0, ..EyeAffect::default() },
            ..EyeLook::default()
        };
        let tired_look = EyeLook {
            affect: EyeAffect { fatigue: 1.0, tear: 0.8, ..EyeAffect::default() },
            ..EyeLook::default()
        };

        let calm = calm_look.recipe(1.0, IrisColour::Hazel, 5);
        let aroused = aroused_look.recipe(1.0, IrisColour::Hazel, 5);
        let scared = scared_look.recipe(1.0, IrisColour::Hazel, 5);
        let tired = tired_look.recipe(1.0, IrisColour::Hazel, 5);

        let (min_r, max_r) = (0.5 * MIN_PUPIL_DIAMETER_MM, 0.5 * MAX_PUPIL_DIAMETER_MM);
        for r in [&calm, &aroused, &scared, &tired] {
            assert!((min_r..=max_r).contains(&r.anatomy.pupil_radius));
            assert!((0.0..=1.0).contains(&r.sclera.redness));
        }
        assert!(tired.anatomy.pupil_radius < calm.anatomy.pupil_radius);
        assert!(calm.anatomy.pupil_radius < aroused.anatomy.pupil_radius);
        assert!(aroused.anatomy.pupil_radius < scared.anatomy.pupil_radius);
        assert!(scared.sclera.redness > calm.sclera.redness);
        assert!(tired.sclera.redness > calm.sclera.redness);
        assert_eq!(aroused.iris, calm.iris);
        assert_eq!(scared.iris, calm.iris);

        assert!(tired_look.lid_open(1.0) < calm_look.lid_open(1.0));
        assert!(calm_look.lid_open(1.0) < aroused_look.lid_open(1.0));
        assert!(aroused_look.lid_open(1.0) < scared_look.lid_open(1.0));

        let mut tired_surf = EyeSurface::default();
        tired_look.apply_surface(&mut tired_surf);
        assert!(tired_surf.cornea_roughness < EyeSurface::default().cornea_roughness);
        assert!(tired_surf.sclera_roughness < EyeSurface::default().sclera_roughness);
        assert!(tired_surf.lid_shadow_top < EyeSurface::default().lid_shadow_top);

        // 3D outer eyeball mesh shape is untouched across affects.
        let layout = UvLayout::default();
        let mesh_calm = calm.anatomy.outer_mesh(8, 12, layout);
        for r in [&aroused, &scared, &tired] {
            assert_eq!(r.anatomy.outer_mesh(8, 12, layout), mesh_calm);
        }

        // Cache key and grown_eye respect EyeAffect without mutating EyeGlobe mesh geometry.
        assert_ne!(calm_look.key(), scared_look.key());
        assert_ne!(calm_look.key(), aroused_look.key());
        assert_ne!(calm_look.key(), tired_look.key());
        let positions = vec![Vec3::new(0.0, 0.0, 0.012), Vec3::new(0.005, 0.0, 0.011), Vec3::new(0.0, 0.005, 0.011)];
        let indices = vec![0, 1, 2];
        let mk_globe = |look| EyeGlobe {
            side: 1.0,
            centre: Vec3::ZERO,
            radius: 0.012,
            gaze: Vec3::Z,
            iris_radius: 0.00585,
            pupil_radius: 0.00165,
            positions: positions.clone(),
            indices: indices.clone(),
            upper_margin: Vec::new(),
            lower_margin: Vec::new(),
            look,
        };
        let g_calm = mk_globe(calm_look);
        let g_scared = mk_globe(scared_look);
        assert_eq!(g_calm.positions, g_scared.positions);
        assert_eq!(g_calm.indices, g_scared.indices);
        let e_calm = grown_eye(&g_calm, IrisColour::Hazel, 5);
        let e_scared = grown_eye(&g_scared, IrisColour::Hazel, 5);
        assert!(e_scared.anatomy.pupil_radius > e_calm.anatomy.pupil_radius);
        assert!(e_scared.anatomy.pupil_radius <= max_r);
        let mean_rg = |e: &foreplay_eyes::Eye| {
            e.sclera.albedo.iter().map(|c| c.x - c.y).sum::<f32>() / e.sclera.albedo.len() as f32
        };
        assert!(mean_rg(&e_scared) > mean_rg(&e_calm));
    }
}
