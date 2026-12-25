// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Haircuts, described the way a barber and a groomer would.
//!
//! A cut is a handful of [`Stroke`]s drawn on the scalp of the mean head:
//! where the stroke starts, which way hair leaves the skin there, which way
//! it ends up lying, and how long it is. Every hair blends the strokes near
//! its root, and none from across the part. On top come what clippers do (a
//! fade from bare skin upwards), what scissors do (one blunt level), a
//! gathering point for tied hair, waves and curls.
//!
//! Lengths and places are in centimetres on the mean head, +Y up, +Z ahead:
//! the hairline is near (0, 167, 12), the crown near (0, 176, 0), the ears
//! near (±7.5, 161, 3) and the nape near (0, 155, -5).

use bevy_math::Vec3;

use crate::face_detail::value_noise;
use crate::scalp_hair::{above_hairline, rand01, scalp_weight, smooth01};

/// A ready cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Haircut {
    /// Short, choppy top pushed ahead into a blunt fringe; mid fade.
    TexturedCrop,
    /// Classic side part, combed across and back; tapered sides.
    SidePart,
    /// Front swept up and back; mid fade.
    Quiff,
    /// Long top combed flat to the back over clipped sides.
    SlickBack,
    /// Short and upright, longest at the front; high fade.
    CrewCut,
    /// Loose curls on top; mid fade.
    CurlyTop,
    /// Ear-length hair swept back in soft waves.
    Flow,
    /// Clipped all over with a skin fade.
    BuzzFade,
    /// Short all over with a long swept fringe.
    Pixie,
    /// Blunt jaw-length bob with a full fringe.
    FringeBob,
    /// Collarbone length in loose waves.
    WavyLob,
    /// Long layers with curtain bangs.
    CurtainLayers,
    /// Long, full spiral curls.
    LongCurls,
    /// Combed back into a high ponytail.
    Ponytail,
    /// Medium hair brushed back loosely from a low, rounded hairline.
    SweptBack,
    /// Men's hair parted in the middle, falling to the cheekbones.
    MiddlePart,
    /// Short and messy, every lock its own way.
    Tousled,
    /// Short all over, with a straight little fringe combed forward.
    Caesar,
    /// Blunt at the jaw, parted at the side, no fringe.
    SleekBob,
    /// A round bob of loose curls.
    CurlyBob,
    /// Choppy layers to the jaw, with a feathered fringe.
    ShagBob,
    /// Men's hair to the jaw, parted at the side and swept over the forehead.
    SweptBob,
}

/// Hair at one place on the scalp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stroke {
    /// Where on the scalp.
    pub at: Vec3,
    /// The way hair leaves the skin.
    pub root: Vec3,
    /// The way it lies in the end.
    pub tip: Vec3,
    /// Length, cm.
    pub length: f32,
}

/// The line where hair starts on the forehead. It frames the face, and
/// decides where the front can go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hairline {
    /// Soft and rounded.
    Natural,
    /// Squared off crisply with clippers (a line-up).
    LinedUp,
    /// Lowest in the middle.
    WidowsPeak,
    /// Grown-up corners at both temples.
    Corners,
}

impl Hairline {
    /// How far this line sits above the lowest natural one, cm, `ax` out
    /// from the middle.
    fn raise(self, ax: f32) -> f32 {
        // Not the sideburns.
        let temple = 1.0 - smooth01((ax - 5.8) / 1.2);
        temple
            * match self {
                Self::Natural => 0.0,
                Self::LinedUp => 0.6 + 1.0 * smooth01((ax - 2.5) / 3.5),
                Self::WidowsPeak => 1.2 * smooth01((ax - 0.2) / 2.8),
                Self::Corners => 1.5 * smooth01((ax - 2.2) / 2.4),
            }
    }
}

/// Clipper work from the hairline up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fade {
    /// Height where the shortest hair ends, at the temples.
    pub from: f32,
    /// How much lower that is at the back.
    pub drop: f32,
    /// Shortest hair, cm (0.03 is down to the skin).
    pub shortest: f32,
    /// How many centimetres up until hair is 1 cm long.
    pub over: f32,
}

/// Everything about a cut.
#[derive(Debug, Clone, PartialEq)]
pub struct CutPlan {
    /// What was drawn on the scalp.
    pub strokes: Vec<Stroke>,
    /// The hairline.
    pub hairline: Hairline,
    /// Sideways place of the part, which hair doesn't cross.
    pub part: Option<f32>,
    /// Clipper fade.
    pub fade: Option<Fade>,
    /// Hair is cut off level at this height, except the fringe.
    pub level: Option<f32>,
    /// Where hair is tied together, and how the tail leaves it.
    pub gather: Option<(Vec3, Vec3)>,
    /// How strongly long hair hangs.
    pub gravity: f32,
    /// How far from the middle of the face long hair hangs beside it, cm; 7 is
    /// at its edge, less covers some of the cheeks.
    pub frame: f32,
    /// How far hair stands off the scalp in layers, cm.
    pub volume: f32,
    /// Curl radius, cm.
    pub curl: f32,
    /// Length of one turn of the curl, cm.
    pub turn: f32,
    /// 0 a flat wave .. 1 a spiral.
    pub spiral: f32,
    /// How much neighbouring locks disagree on direction.
    pub mess: f32,
    /// How tightly locks hold together at the tips.
    pub clump: f32,
    /// Hairs per lock.
    pub per_lock: usize,
    /// Loose fibres, cm.
    pub frizz: f32,
    /// How uneven the lengths are.
    pub uneven: f32,
    /// What somebody changed about it ([`CutPlan::edited`]).
    pub edit: crate::hair_edit::HairEdit,
}

impl Haircut {
    /// Every cut, men's first.
    pub const ALL: [Self; 22] = [
        Self::TexturedCrop,
        Self::SidePart,
        Self::Quiff,
        Self::SlickBack,
        Self::CrewCut,
        Self::CurlyTop,
        Self::Flow,
        Self::BuzzFade,
        Self::Pixie,
        Self::FringeBob,
        Self::WavyLob,
        Self::CurtainLayers,
        Self::LongCurls,
        Self::Ponytail,
        Self::SweptBack,
        Self::MiddlePart,
        Self::Tousled,
        Self::Caesar,
        Self::SleekBob,
        Self::CurlyBob,
        Self::ShagBob,
        Self::SweptBob,
    ];

    /// Its name, such as `textured-crop`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::TexturedCrop => "textured-crop",
            Self::SidePart => "side-part",
            Self::Quiff => "quiff",
            Self::SlickBack => "slick-back",
            Self::CrewCut => "crew-cut",
            Self::CurlyTop => "curly-top",
            Self::Flow => "flow",
            Self::BuzzFade => "buzz-fade",
            Self::Pixie => "pixie",
            Self::FringeBob => "fringe-bob",
            Self::WavyLob => "wavy-lob",
            Self::CurtainLayers => "curtain-layers",
            Self::LongCurls => "long-curls",
            Self::Ponytail => "ponytail",
            Self::SweptBack => "swept-back",
            Self::MiddlePart => "middle-part",
            Self::Tousled => "tousled",
            Self::Caesar => "caesar",
            Self::SleekBob => "sleek-bob",
            Self::CurlyBob => "curly-bob",
            Self::ShagBob => "shag-bob",
            Self::SweptBob => "swept-bob",
        }
    }

    /// The short cuts for men.
    pub const MENS: [Self; 7] = [
        Self::TexturedCrop,
        Self::SidePart,
        Self::Quiff,
        Self::SlickBack,
        Self::CrewCut,
        Self::CurlyTop,
        Self::Flow,
    ];

    /// Whether it reaches past the jaw.
    #[must_use]
    pub fn is_long(self) -> bool {
        matches!(
            self,
            Self::FringeBob
                | Self::WavyLob
                | Self::CurtainLayers
                | Self::LongCurls
                | Self::Ponytail
                | Self::SleekBob
                | Self::CurlyBob
                | Self::ShagBob
                | Self::SweptBob
        )
    }

    /// Finds a cut by [`Haircut::name`].
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == s)
    }

    /// How the cut is made.
    #[must_use]
    pub fn plan(self) -> CutPlan {
        let base = CutPlan {
            strokes: Vec::new(),
            hairline: Hairline::Natural,
            part: None,
            fade: None,
            level: None,
            gather: None,
            gravity: 0.0,
            frame: 7.0,
            volume: 0.15,
            curl: 0.0,
            turn: 5.0,
            spiral: 0.0,
            mess: 0.12,
            clump: 0.4,
            per_lock: 14,
            frizz: 0.04,
            uneven: 0.2,
            edit: Default::default(),
        };
        // Clipped sides that lie down, and the crown where a cut turns.
        let sides = |len: f32| {
            both(&[
                ([7.0, 168.0, 5.0], [0.55, -0.7, -0.1], [0.05, -1.0, -0.35], len),
                ([7.4, 163.0, 5.0], [0.35, -0.9, -0.1], [0.0, -1.0, -0.3], len * 0.8),
                ([7.0, 164.0, -3.0], [0.4, -0.9, -0.3], [0.0, -1.0, -0.2], len * 0.8),
                ([4.0, 164.0, -7.5], [0.15, -0.8, -0.5], [0.0, -1.0, 0.0], len * 0.8),
                ([2.5, 157.5, -6.0], [0.0, -0.9, -0.4], [0.0, -1.0, 0.0], len * 0.5),
            ])
        };
        let fade = |from: f32| Some(Fade { from, drop: 2.0, shortest: 0.04, over: 4.5 });
        let with = |a: Vec<Stroke>, b: &[Drawn]| [a, both(b)].concat();
        match self {
            Self::TexturedCrop => CutPlan {
                hairline: Hairline::LinedUp,
                strokes: with(sides(1.2), &[
                    ([1.5, 167.8, 12.0], [0.0, 0.55, 0.9], [0.0, -0.9, 0.55], 3.2),
                    ([5.0, 167.5, 9.5], [0.2, 0.4, 0.9], [0.1, -0.9, 0.5], 2.8),
                    ([2.0, 173.0, 8.0], [0.0, 0.8, 0.6], [0.0, 0.0, 1.0], 3.6),
                    ([3.5, 175.0, 2.0], [0.3, 0.7, 0.5], [0.15, -0.1, 1.0], 3.0),
                    ([5.8, 171.5, 3.0], [0.8, 0.5, 0.4], [0.4, -0.5, 0.8], 2.6),
                    ([2.0, 173.5, -5.0], [0.0, 0.7, -0.4], [0.0, -0.6, -0.7], 2.6),
                ]),
                fade: fade(161.5),
                volume: 0.7,
                mess: 0.45,
                clump: 0.7,
                per_lock: 34,
                uneven: 0.4,
                ..base
            },
            Self::SidePart => CutPlan {
                hairline: Hairline::Corners,
                strokes: [
                    sides(2.4),
                    drawn(&[
                        // Combed over from the part, highest at the front.
                        ([2.0, 168.0, 12.0], [-0.35, 0.9, 0.35], [-1.0, -0.05, -0.75], 7.5),
                        ([-2.0, 168.0, 12.0], [-0.5, 0.8, 0.25], [-0.9, -0.3, -0.9], 7.0),
                        ([-5.5, 168.0, 8.5], [-0.8, 0.4, -0.1], [-0.4, -0.7, -0.9], 5.0),
                        ([1.0, 174.0, 7.0], [-0.6, 0.7, 0.0], [-1.0, -0.1, -0.7], 7.0),
                        ([-3.5, 174.0, 4.0], [-0.8, 0.5, -0.2], [-0.8, -0.6, -0.7], 6.0),
                        ([0.0, 175.5, -2.0], [-0.4, 0.5, -0.6], [-0.5, -0.5, -1.0], 5.0),
                        ([0.0, 170.0, -8.0], [0.0, 0.1, -0.7], [0.0, -1.0, -0.2], 3.5),
                        // The short side of the part.
                        ([5.0, 169.5, 9.0], [0.7, 0.3, -0.1], [0.4, -0.8, -0.7], 3.2),
                        ([5.5, 172.0, 3.0], [0.8, 0.3, -0.2], [0.4, -0.9, -0.5], 3.0),
                    ]),
                ]
                .concat(),
                part: Some(3.6),
                fade: Some(Fade { from: 158.0, drop: 2.0, shortest: 0.15, over: 5.0 }),
                volume: 0.5,
                mess: 0.06,
                clump: 0.45,
                per_lock: 26,
                uneven: 0.1,
                ..base
            },
            Self::Quiff => CutPlan {
                hairline: Hairline::Corners,
                strokes: with(sides(1.4), &[
                    ([1.5, 168.0, 12.0], [0.05, 0.95, 0.5], [0.05, 0.35, -1.0], 7.0),
                    ([4.5, 168.5, 9.5], [0.25, 0.9, 0.25], [0.0, 0.2, -1.0], 5.5),
                    ([2.0, 173.0, 7.5], [0.0, 0.9, 0.0], [0.0, -0.05, -1.0], 5.5),
                    ([3.0, 175.0, 1.0], [0.25, 0.45, -0.7], [0.1, -0.4, -1.0], 3.4),
                    ([5.8, 171.5, 3.0], [0.8, 0.5, -0.2], [0.25, -0.1, -1.0], 3.2),
                    ([2.0, 173.0, -5.5], [0.0, 0.3, -0.8], [0.0, -0.9, -0.4], 2.6),
                ]),
                fade: fade(161.5),
                volume: 0.6,
                mess: 0.16,
                clump: 0.6,
                per_lock: 34,
                uneven: 0.2,
                ..base
            },
            Self::SlickBack => CutPlan {
                hairline: Hairline::WidowsPeak,
                strokes: with(sides(0.8), &[
                    ([1.5, 168.0, 12.0], [0.03, 0.65, -0.55], [0.0, 0.1, -1.0], 12.0),
                    ([4.5, 169.0, 9.0], [0.15, 0.55, -0.7], [-0.02, -0.05, -1.0], 11.0),
                    ([2.0, 174.0, 6.0], [0.03, 0.35, -0.9], [0.0, -0.2, -1.0], 10.0),
                    ([3.0, 175.0, 0.0], [0.05, 0.2, -1.0], [-0.05, -0.6, -0.9], 7.5),
                    ([6.0, 171.0, 4.0], [0.6, 0.3, -0.7], [0.1, -0.2, -1.0], 6.0),
                    ([2.0, 172.0, -6.5], [0.0, 0.0, -0.8], [0.0, -1.0, -0.2], 4.5),
                ]),
                fade: Some(Fade { from: 160.0, drop: 2.0, shortest: 0.12, over: 6.0 }),
                gravity: 1.2,
                volume: 0.45,
                mess: 0.03,
                clump: 0.6,
                per_lock: 40,
                frizz: 0.015,
                uneven: 0.08,
                ..base
            },
            Self::CrewCut => CutPlan {
                hairline: Hairline::LinedUp,
                strokes: with(sides(0.8), &[
                    ([1.5, 168.0, 12.0], [0.0, 0.9, 0.55], [0.0, 0.9, 0.1], 2.2),
                    ([4.5, 168.5, 9.5], [0.3, 0.9, 0.35], [0.1, 0.9, 0.1], 1.8),
                    ([2.0, 174.0, 6.0], [0.0, 1.0, 0.25], [0.0, 1.0, 0.1], 1.7),
                    ([3.0, 175.0, 0.0], [0.2, 0.9, -0.1], [0.1, 0.8, -0.2], 1.2),
                    ([2.0, 172.0, -6.5], [0.0, 0.4, -0.7], [0.0, -0.4, -0.7], 0.9),
                ]),
                fade: fade(163.0),
                volume: 0.1,
                mess: 0.14,
                clump: 0.3,
                per_lock: 10,
                uneven: 0.15,
                ..base
            },
            Self::CurlyTop => CutPlan {
                hairline: Hairline::LinedUp,
                strokes: with(sides(1.2), &[
                    ([1.5, 168.0, 12.0], [0.05, 0.6, 0.8], [0.1, -0.7, 0.9], 6.5),
                    ([4.5, 168.5, 9.5], [0.5, 0.6, 0.5], [0.6, -0.7, 0.5], 5.5),
                    ([2.0, 174.0, 6.0], [0.2, 0.9, 0.4], [0.4, -0.1, 0.8], 5.5),
                    ([4.0, 174.0, 0.0], [0.7, 0.8, 0.0], [0.9, -0.3, 0.0], 5.0),
                    ([6.0, 171.0, 3.0], [0.9, 0.4, 0.1], [0.7, -0.7, 0.1], 4.2),
                    ([2.0, 173.0, -5.5], [0.1, 0.5, -0.8], [0.1, -0.6, -0.9], 4.5),
                ]),
                fade: fade(161.5),
                volume: 1.0,
                curl: 0.5,
                turn: 2.1,
                spiral: 1.0,
                mess: 0.4,
                clump: 0.95,
                per_lock: 60,
                frizz: 0.04,
                uneven: 0.25,
                ..base
            },
            Self::Flow => CutPlan {
                strokes: both(&[
                    ([1.0, 168.0, 12.0], [0.2, 0.9, 0.0], [0.3, 0.0, -1.0], 13.0),
                    ([4.5, 168.5, 9.5], [0.35, 0.6, -0.4], [0.1, -0.35, -1.0], 13.0),
                    ([2.5, 174.0, 6.0], [0.25, 0.4, -0.8], [0.12, -0.4, -1.0], 13.0),
                    ([3.5, 175.0, -1.0], [0.15, 0.1, -0.9], [0.0, -1.0, -0.3], 11.5),
                    ([7.0, 167.0, 5.0], [0.35, -0.1, -0.9], [-0.05, -0.55, -1.0], 10.0),
                    ([7.0, 162.0, 6.0], [0.2, -0.6, -0.6], [0.0, -0.6, -1.0], 4.0),
                    ([6.0, 165.0, -4.0], [0.2, -0.6, -0.6], [-0.2, -1.0, 0.1], 6.0),
                    ([2.0, 166.0, -8.0], [0.0, -0.7, -0.6], [-0.05, -1.0, 0.25], 6.0),
                    ([2.5, 158.0, -6.0], [0.0, -0.9, -0.3], [0.0, -1.0, 0.0], 3.0),
                ]),
                gravity: 1.8,
                volume: 0.35,
                curl: 0.35,
                turn: 7.0,
                mess: 0.07,
                clump: 0.5,
                per_lock: 44,
                frizz: 0.04,
                uneven: 0.18,
                ..base
            },
            Self::BuzzFade => CutPlan {
                hairline: Hairline::LinedUp,
                strokes: with(sides(0.5), &[
                    ([1.5, 168.0, 12.0], [0.0, 0.7, 0.8], [0.0, 0.5, 0.8], 0.6),
                    ([2.0, 174.0, 4.0], [0.0, 0.9, 0.5], [0.0, 0.8, 0.5], 0.6),
                    ([2.0, 172.0, -6.5], [0.0, 0.2, -0.8], [0.0, -0.5, -0.8], 0.55),
                ]),
                fade: Some(Fade { from: 162.0, drop: 2.5, shortest: 0.03, over: 7.0 }),
                volume: 0.02,
                mess: 0.05,
                clump: 0.05,
                per_lock: 8,
                frizz: 0.01,
                uneven: 0.2,
                ..base
            },
            Self::Pixie => CutPlan {
                strokes: [
                    both(&[
                        ([7.0, 167.0, 5.0], [0.5, -0.6, 0.2], [0.05, -1.0, 0.1], 4.0),
                        ([7.2, 162.5, 5.5], [0.3, -0.9, 0.2], [0.0, -1.0, 0.25], 3.0),
                        ([6.5, 165.0, -3.0], [0.4, -0.6, -0.3], [0.05, -1.0, 0.0], 4.0),
                        ([2.5, 165.0, -8.0], [0.1, -0.5, -0.7], [0.0, -1.0, 0.1], 4.5),
                        ([2.5, 157.5, -6.0], [0.05, -0.9, -0.3], [0.05, -1.0, 0.1], 2.2),
                    ]),
                    drawn(&[
                        ([3.5, 168.0, 11.0], [-0.4, 0.7, 0.7], [-1.0, -0.6, 0.35], 9.0),
                        ([-1.0, 168.0, 12.2], [-0.5, 0.6, 0.7], [-0.9, -0.75, 0.25], 8.0),
                        ([-5.0, 168.0, 9.5], [-0.6, 0.3, 0.4], [-0.5, -1.0, 0.2], 6.0),
                        ([1.0, 174.0, 6.0], [-0.4, 0.7, 0.5], [-0.8, -0.2, 0.8], 7.5),
                        ([5.0, 172.0, 5.0], [0.7, 0.5, 0.2], [0.4, -0.9, 0.2], 5.5),
                        ([-4.5, 173.0, 2.0], [-0.7, 0.5, 0.1], [-0.5, -0.9, 0.2], 6.0),
                        ([0.0, 175.0, -2.0], [0.0, 0.7, -0.5], [0.0, -0.4, -1.0], 5.5),
                        ([0.0, 171.0, -7.5], [0.0, 0.3, -0.8], [0.0, -1.0, -0.2], 5.0),
                    ]),
                ]
                .concat(),
                part: Some(4.2),
                volume: 0.45,
                mess: 0.12,
                clump: 0.6,
                per_lock: 36,
                uneven: 0.3,
                ..base
            },
            Self::FringeBob => CutPlan {
                strokes: both(&[
                    ([1.5, 168.0, 12.0], [0.0, 0.3, 1.0], [0.0, -1.0, 0.22], 6.2),
                    ([4.0, 168.0, 10.5], [0.15, 0.2, 1.0], [0.08, -1.0, 0.2], 6.4),
                    ([1.5, 171.5, 10.0], [0.0, 0.4, 1.0], [0.0, -1.0, 0.3], 10.0),
                    ([6.2, 167.0, 8.0], [0.7, 0.1, 0.1], [0.12, -1.0, 0.05], 30.0),
                    ([3.5, 174.5, 4.0], [0.7, 0.3, 0.0], [0.35, -0.8, 0.0], 32.0),
                    ([7.0, 164.0, 3.0], [0.6, -0.5, 0.0], [0.08, -1.0, 0.0], 30.0),
                    ([3.0, 174.5, -3.0], [0.4, 0.2, -0.7], [0.15, -1.0, -0.2], 32.0),
                    ([2.0, 164.0, -8.0], [0.1, -0.5, -0.6], [0.0, -1.0, 0.0], 30.0),
                ]),
                part: Some(0.0),
                level: Some(150.5),
                gravity: 2.5,
                volume: 0.9,
                mess: 0.03,
                clump: 0.35,
                per_lock: 24,
                uneven: 0.03,
                ..base
            },
            Self::WavyLob => CutPlan {
                strokes: falling(1.0, 40.0, 2.4),
                part: Some(2.4),
                level: Some(143.5),
                gravity: 3.2,
                volume: 1.2,
                curl: 0.75,
                turn: 11.0,
                spiral: 0.12,
                mess: 0.05,
                clump: 0.6,
                per_lock: 80,
                frizz: 0.06,
                uneven: 0.12,
                ..base
            },
            Self::CurtainLayers => CutPlan {
                strokes: [
                    falling(1.0, 50.0, 0.0).into_iter().filter(|s| s.at.z < 9.0).collect(),
                    both(&[
                        // Curtain bangs: up and out from the middle, round the eyes.
                        ([1.0, 167.6, 12.2], [0.3, 0.45, 1.0], [0.5, -1.0, 0.15], 11.0),
                        ([2.8, 167.6, 11.6], [0.4, 0.35, 1.0], [0.5, -1.0, 0.1], 12.5),
                        ([1.2, 170.6, 10.6], [0.4, 0.5, 0.9], [0.6, -0.9, 0.2], 14.0),
                        ([3.4, 170.0, 9.8], [0.5, 0.4, 0.8], [0.5, -1.0, 0.1], 15.0),
                        ([5.0, 168.3, 9.3], [0.6, 0.2, 0.5], [0.3, -1.0, 0.0], 17.0),
                    ]),
                ]
                .concat(),
                part: Some(0.0),
                gravity: 2.2,
                volume: 1.3,
                curl: 0.7,
                turn: 15.0,
                spiral: 0.1,
                mess: 0.08,
                clump: 0.6,
                per_lock: 60,
                frizz: 0.05,
                uneven: 0.38,
                ..base
            },
            Self::LongCurls => CutPlan {
                strokes: falling(1.1, 42.0, 2.0),
                part: Some(2.0),
                gravity: 1.8,
                volume: 2.4,
                curl: 0.72,
                turn: 3.6,
                spiral: 1.0,
                mess: 0.12,
                clump: 0.86,
                per_lock: 80,
                frizz: 0.05,
                uneven: 0.2,
                ..base
            },
            Self::Ponytail => CutPlan {
                strokes: both(&[([0.0, 172.0, 0.0], [0.0, 0.2, -1.0], [0.0, -1.0, -0.3], 42.0)]),
                gather: Some((Vec3::new(0.0, 171.0, -5.5), Vec3::new(0.0, 0.1, -1.0))),
                gravity: 0.0,
                volume: 0.25,
                curl: 0.5,
                turn: 16.0,
                mess: 0.02,
                clump: 0.5,
                per_lock: 40,
                frizz: 0.03,
                uneven: 0.2,
                ..base
            },
            Self::SweptBack => CutPlan {
                strokes: with(sides(3.2), &[
                    ([1.5, 167.6, 12.0], [0.25, 0.8, 0.1], [0.35, 0.05, -1.0], 9.5),
                    ([4.5, 168.2, 9.5], [0.4, 0.6, -0.3], [0.3, -0.25, -1.0], 9.0),
                    ([2.0, 173.5, 7.0], [0.15, 0.6, -0.6], [0.2, -0.1, -1.0], 9.0),
                    ([3.0, 175.0, 0.0], [0.2, 0.3, -0.9], [0.1, -0.6, -0.9], 8.0),
                    ([6.2, 170.5, 4.0], [0.7, 0.2, -0.5], [0.2, -0.5, -1.0], 6.5),
                    ([2.0, 172.0, -6.5], [0.0, 0.0, -0.8], [0.0, -1.0, -0.2], 6.0),
                ]),
                gravity: 0.6,
                volume: 0.9,
                curl: 0.3,
                turn: 12.0,
                spiral: 0.1,
                mess: 0.14,
                clump: 0.6,
                per_lock: 34,
                uneven: 0.2,
                ..base
            },
            Self::MiddlePart => CutPlan {
                strokes: with(sides(1.8), &[
                    ([1.0, 167.8, 12.2], [0.5, 0.8, 0.6], [0.6, -1.0, -0.05], 8.5),
                    ([3.5, 168.0, 10.8], [0.6, 0.5, 0.5], [0.3, -1.0, -0.15], 8.0),
                    ([1.5, 173.0, 8.0], [0.6, 0.6, 0.3], [0.6, -0.9, 0.05], 10.0),
                    ([3.5, 174.5, 2.0], [0.7, 0.5, -0.1], [0.35, -1.0, -0.2], 8.5),
                    ([6.2, 170.0, 5.0], [0.7, 0.1, 0.0], [0.05, -1.0, -0.25], 4.5),
                    ([1.5, 174.0, -4.0], [0.2, 0.3, -0.8], [0.1, -0.8, -0.6], 7.5),
                ]),
                part: Some(0.0),
                gravity: 1.8,
                volume: 0.5,
                curl: 0.25,
                turn: 13.0,
                spiral: 0.1,
                mess: 0.07,
                clump: 0.55,
                per_lock: 34,
                uneven: 0.12,
                ..base
            },
            Self::Tousled => CutPlan {
                strokes: with(sides(1.8), &[
                    ([1.5, 167.6, 12.0], [0.35, 0.6, 0.8], [0.9, -0.7, 0.45], 4.8),
                    ([-2.5, 167.8, 11.5], [0.3, 0.6, 0.8], [0.7, -0.8, 0.5], 4.6),
                    ([2.0, 173.0, 8.0], [0.2, 0.9, 0.3], [0.7, -0.3, 0.7], 5.0),
                    ([3.0, 175.0, 1.0], [0.3, 0.8, -0.2], [0.6, -0.3, -0.5], 4.4),
                    ([5.8, 171.0, 3.5], [0.9, 0.4, 0.1], [0.5, -0.9, 0.1], 3.2),
                    ([2.0, 173.0, -5.5], [0.0, 0.5, -0.8], [0.0, -0.7, -0.7], 3.4),
                ]),
                volume: 0.8,
                curl: 0.28,
                turn: 6.0,
                spiral: 0.3,
                mess: 0.38,
                clump: 0.75,
                per_lock: 30,
                uneven: 0.4,
                ..base
            },
            Self::Caesar => CutPlan {
                strokes: with(sides(1.0), &[
                    ([1.5, 167.8, 12.0], [0.0, 0.3, 1.0], [0.0, -1.0, 0.35], 2.7),
                    ([4.5, 167.6, 10.0], [0.15, 0.2, 1.0], [0.0, -1.0, 0.3], 2.8),
                    ([2.0, 173.0, 8.0], [0.0, 0.5, 0.9], [0.0, -0.2, 1.0], 2.8),
                    ([3.0, 175.0, 1.0], [0.1, 0.5, 0.8], [0.05, 0.0, 1.0], 2.2),
                    ([5.8, 171.0, 3.0], [0.7, 0.2, 0.5], [0.3, -0.7, 0.6], 1.7),
                    ([2.0, 173.0, -5.5], [0.0, 0.4, -0.7], [0.0, -0.8, -0.6], 1.8),
                ]),
                fade: Some(Fade { from: 158.0, drop: 2.0, shortest: 0.3, over: 5.0 }),
                volume: 0.3,
                mess: 0.1,
                clump: 0.4,
                per_lock: 24,
                uneven: 0.1,
                ..base
            },
            Self::SleekBob => CutPlan {
                strokes: falling(0.55, 34.0, 2.8),
                part: Some(2.8),
                level: Some(152.0),
                gravity: 4.5,
                volume: 0.45,
                mess: 0.02,
                clump: 0.3,
                per_lock: 24,
                frizz: 0.02,
                uneven: 0.02,
                ..base
            },
            Self::CurlyBob => CutPlan {
                strokes: falling(1.3, 13.0, 1.2),
                part: Some(1.2),
                gravity: 1.2,
                volume: 2.0,
                curl: 0.6,
                turn: 3.2,
                spiral: 1.0,
                mess: 0.18,
                clump: 0.82,
                per_lock: 70,
                frizz: 0.07,
                uneven: 0.25,
                ..base
            },
            Self::ShagBob => CutPlan {
                strokes: [
                    falling(1.0, 17.0, 0.8).into_iter().filter(|s| s.at.z < 9.0).collect(),
                    both(&[
                        ([1.2, 167.8, 12.1], [0.1, 0.4, 1.0], [0.25, -1.0, 0.25], 6.0),
                        ([3.2, 167.8, 11.2], [0.3, 0.3, 1.0], [0.4, -1.0, 0.15], 7.5),
                        ([1.5, 171.0, 10.2], [0.2, 0.5, 0.9], [0.35, -1.0, 0.25], 9.5),
                        ([5.0, 168.2, 9.3], [0.6, 0.2, 0.5], [0.35, -1.0, 0.0], 12.0),
                    ]),
                ]
                .concat(),
                part: Some(0.8),
                gravity: 2.4,
                volume: 1.1,
                curl: 0.5,
                turn: 9.0,
                spiral: 0.15,
                mess: 0.2,
                clump: 0.72,
                per_lock: 44,
                frizz: 0.06,
                uneven: 0.42,
                ..base
            },
            Self::SweptBob => CutPlan {
                strokes: drawn(&[
                    // From the part across the forehead to the other temple.
                    ([2.8, 168.2, 11.6], [-0.8, 0.12, 0.45], [-0.9, -0.8, 0.12], 18.0),
                    ([0.0, 168.2, 12.2], [-0.8, 0.0, 0.45], [-0.62, -0.95, 0.12], 16.5),
                    ([-3.0, 168.0, 11.2], [-0.7, -0.2, 0.4], [-0.25, -1.0, 0.12], 15.5),
                    ([-5.5, 167.5, 8.8], [-0.5, -0.5, 0.25], [0.05, -1.0, 0.16], 14.5),
                    ([1.5, 173.0, 8.0], [-0.8, 0.3, 0.35], [-0.85, -0.7, 0.08], 20.0),
                    ([-3.0, 173.5, 6.0], [-0.9, 0.2, 0.2], [-0.3, -1.0, 0.08], 18.5),
                    ([0.0, 175.8, 0.0], [-0.8, 0.2, 0.0], [-0.45, -0.95, 0.02], 20.5),
                    ([-6.3, 170.0, 3.0], [-0.9, -0.3, 0.0], [-0.12, -1.0, 0.04], 15.5),
                    ([-7.2, 163.5, 4.0], [-0.2, -1.0, 0.0], [0.08, -1.0, 0.08], 9.5),
                    // The other side of the part, down past the ear.
                    ([4.6, 168.6, 10.2], [0.7, -0.1, 0.1], [0.22, -1.0, 0.0], 15.0),
                    ([4.4, 172.5, 6.5], [0.8, -0.1, 0.1], [0.25, -1.0, 0.03], 17.5),
                    ([3.5, 175.0, 0.0], [0.8, 0.2, -0.1], [0.35, -1.0, 0.0], 20.0),
                    ([6.3, 169.5, 4.0], [0.9, -0.3, 0.0], [0.12, -1.0, 0.0], 15.5),
                    ([7.2, 163.5, 4.0], [0.2, -1.0, 0.0], [-0.05, -1.0, 0.02], 9.5),
                    // The back.
                    ([-3.0, 173.0, -6.0], [-0.2, 0.1, -0.8], [-0.25, -1.0, -0.35], 19.0),
                    ([3.0, 173.0, -6.0], [0.2, 0.1, -0.8], [0.25, -1.0, -0.35], 19.0),
                    ([-5.0, 165.0, -6.5], [-0.3, -0.6, -0.5], [-0.05, -1.0, -0.1], 12.0),
                    ([5.0, 165.0, -6.5], [0.3, -0.6, -0.5], [0.05, -1.0, -0.1], 12.0),
                    ([-2.5, 157.5, -6.0], [0.0, -0.9, -0.4], [0.0, -1.0, 0.0], 5.0),
                    ([2.5, 157.5, -6.0], [0.0, -0.9, -0.4], [0.0, -1.0, 0.0], 5.0),
                ]),
                part: Some(3.7),
                gravity: 4.0,
                frame: 6.0,
                volume: 0.7,
                curl: 0.22,
                turn: 12.0,
                spiral: 0.1,
                mess: 0.1,
                clump: 0.55,
                per_lock: 30,
                frizz: 0.05,
                uneven: 0.2,
                ..base
            },
        }
    }
}

type Drawn = ([f32; 3], [f32; 3], [f32; 3], f32);

fn drawn(s: &[Drawn]) -> Vec<Stroke> {
    s.iter()
        .map(|&(at, root, tip, length)| Stroke { at: at.into(), root: root.into(), tip: tip.into(), length })
        .collect()
}

/// Strokes on the +X side, and the same on the other.
fn both(s: &[Drawn]) -> Vec<Stroke> {
    let flip = Vec3::new(-1.0, 1.0, 1.0);
    let a = drawn(s);
    let b = a.iter().map(|s| Stroke { at: s.at * flip, root: s.root * flip, tip: s.tip * flip, ..*s });
    a.iter().copied().chain(b).collect()
}

/// Long hair falling to both sides of a part.
fn falling(out: f32, length: f32, part: f32) -> Vec<Stroke> {
    let o = out;
    let mut strokes = both(&[
        // Past the forehead first, then down.
        ([1.0, 168.0, 12.0], [0.6 * o, 0.7, 0.1], [1.0, -0.25, -0.6], length),
        ([4.5, 168.5, 9.5], [0.7 * o, 0.4, -0.1], [0.5, -0.6, -0.7], length),
        ([2.0, 174.5, 5.0], [0.8 * o, 0.45, -0.1], [0.7, -0.6, -0.3], length),
        ([6.8, 166.0, 6.0], [0.6 * o, -0.1, -0.3], [0.1, -1.0, -0.4], length),
        ([7.0, 162.0, 4.0], [0.5 * o, -0.6, -0.2], [0.05, -1.0, -0.2], length),
        ([3.0, 174.5, -3.0], [0.4 * o, 0.3, -0.7], [0.2, -0.8, -0.5], length),
        ([2.0, 164.0, -8.0], [0.15 * o, -0.4, -0.7], [0.0, -1.0, 0.0], length),
    ]);
    // Drawn about the middle; the part takes the top along.
    for s in &mut strokes {
        s.at.x += part * (1.0 - s.at.x.abs() / 7.0).max(0.0) * smooth01((s.at.y - 165.0) / 3.0);
    }
    strokes
}

impl CutPlan {
    /// The same cut on another head: a little longer or shorter, and parted
    /// on the other side for some. No two people wear it quite alike.
    #[must_use]
    pub fn varied(mut self, seed: u32) -> Self {
        let [long, side, wave] = [1, 2, 3].map(|i| rand01(seed ^ 0xC07, i));
        for s in &mut self.strokes {
            s.length *= 0.92 + 0.16 * long;
        }
        self.curl *= 0.85 + 0.3 * wave;
        if side < 0.35 {
            let flip = Vec3::new(-1.0, 1.0, 1.0);
            for s in &mut self.strokes {
                (s.at, s.root, s.tip) = (s.at * flip, s.root * flip, s.tip * flip);
            }
            self.part = self.part.map(|p| -p);
        }
        self
    }

    /// The share of hairs that this cut's hairline lets grow at a root.
    #[must_use]
    pub fn grows(&self, q: Vec3) -> f32 {
        let left = self.edit.grows(q);
        let (above, front) = above_hairline(q);
        let inside = above - front * self.hairline.raise(q.x.abs());
        left * match self.hairline {
            Hairline::Natural => 1.0,
            // Even the neatest line is single hairs from close by, few at first.
            Hairline::LinedUp => 1.0 - front + front * smooth01((inside + 0.3 * value_noise(q / 0.22, 0x1E)) / 1.3),
            _ => smooth01(inside / 0.7 + 0.5 * (1.0 - front)),
        }
    }

    /// Which side of the part a root is on, where there is one.
    pub(crate) fn side(&self, q: Vec3) -> f32 {
        self.part.filter(|_| q.z > -3.0).map_or(0.0, |p| (q.x - p).signum())
    }

    /// How close a root of long hair is to the part, 0 .. 1. Hair leaves the
    /// skin nearly flat there: standing up, it would show the scalp below.
    fn flat(&self, q: Vec3, length: f32) -> f32 {
        self.part.map_or(0.0, |p| {
            (1.0 - smooth01((q.x - p).abs() / 4.0)) * smooth01((q.z + 7.0) / 4.0) * smooth01((q.y - 166.0) / 3.0)
        }) * smooth01((length - 10.0) / 10.0)
    }

    /// How much a root of long loose hair belongs to the whorl behind the
    /// crown, 0 .. 1.
    fn whorled(&self, q: Vec3, length: f32) -> f32 {
        if self.gather.is_some() { 0.0 } else { smooth01((-1.0 - q.z) / 4.0) * (1.0 - smooth01((q.x.abs() - 3.5) / 3.5)) * smooth01((length - 10.0) / 10.0) }
    }

    /// The way hair of the whorl goes on from `p`: out from the crown, then
    /// straight down, so that no two hairs ever cross.
    fn from_crown(&self, p: Vec3) -> Vec3 {
        let out = Vec3::new(p.x - 0.6 * self.part.unwrap_or(0.0), 0.0, (p.z + 3.0).min(-0.4)).normalize_or(Vec3::NEG_Z);
        let low = smooth01((173.0 - p.y) / 7.0);
        (out * (0.95 - 0.7 * low) - Vec3::Y * (0.3 + 0.7 * low)).normalize_or(Vec3::NEG_Y)
    }

    /// How dark hair makes the skin at `q` seen from a few metres, 0 .. 1.
    #[must_use]
    pub fn shadow(&self, q: Vec3) -> f32 {
        self.under(q, (Vec3::ZERO, 0.0), Vec3::ZERO, 0, 1.0).1
    }

    /// What to paint on the skin below this cut: `paint` (a colour and how
    /// much it hides, from [`crate::scalp_hair::hair_under_hair`]) under
    /// long hair, and the shadow of stubble where it is clipped.
    #[must_use]
    pub fn under(&self, q: Vec3, paint: (Vec3, f32), hair: Vec3, seed: u32, px: f32) -> (Vec3, f32) {
        let w = scalp_weight(q) * self.grows(q);
        if w <= 0.0 {
            return (hair, 0.0);
        }
        let l = self.stroke_at(q).length.min(self.edit.cut_at(q));
        let long = smooth01((l - 0.5) / 1.3);
        // Single stubs, too fine to see from afar.
        let near = (0.05 / px.max(0.05)).min(1.0);
        let shadow = 0.14 + 0.8 * smooth01(l.sqrt() * 1.25);
        let stubs = 1.0 + 0.8 * (1.0 - shadow) * near * value_noise(q / px.max(0.035), seed ^ 0x57);
        let stubble = w * shadow * stubs;
        // No scalp shows further in than the first hairs.
        let full = 0.94 * self.grows(q) * smooth01((above_hairline(q).0 - 0.6) / 1.8);
        let colour = (hair * 0.45).lerp(paint.0, long);
        (colour, (stubble + ((paint.1 * self.grows(q)).max(full) - stubble) * long).clamp(0.0, 1.0))
    }

    /// The hair at a root: the strokes nearby, blended. The part is a wall
    /// on top of the head and ends behind the crown.
    #[must_use]
    pub fn stroke_at(&self, q: Vec3) -> Stroke {
        let mut out = Stroke { at: q, root: Vec3::ZERO, tip: Vec3::ZERO, length: 0.0 };
        let mut all = 0.0;
        for s in &self.strokes {
            let mut w = 1.0 / ((s.at - q).length_squared() + 1.5).powi(2);
            if let Some(part) = self.part {
                let across = (s.at.x - part) * (q.x - part) < 0.0;
                if across {
                    w *= 1.0 - 0.99 * smooth01((q.z + 5.0) / 4.0);
                }
            }
            out.root += s.root * w;
            out.tip += s.tip * w;
            out.length += s.length * w;
            all += w;
        }
        let all = all.max(1e-9);
        out.root /= all;
        out.tip /= all;
        out.length = (out.length / all * self.edit.longer(q)).clamp(0.03, 90.0).min(self.fade_length(q));
        if self.hairline == Hairline::LinedUp && out.length < 1.5 {
            // Down-like hair along the front of cropped hair.
            let (above, front) = above_hairline(q);
            out.length *= 1.0 - 0.6 * front * (1.0 - smooth01((above - self.hairline.raise(q.x.abs())) / 1.4));
        }
        out.tip = self.edit.combed(q, out.tip);
        out.root = out.root.lerp(self.edit.combed(q, out.root), 0.5);
        out
    }

    /// The longest hair the clippers leave at a root, cm.
    fn fade_length(&self, q: Vec3) -> f32 {
        let Some(f) = self.fade else { return f32::MAX };
        let line = f.from - f.drop * smooth01((1.0 - q.z) / 6.0);
        let up = ((q.y - line) / f.over).max(0.0);
        f.shortest * (1.0 / f.shortest).powf(up)
    }

    /// One guide hair in mean-head centimetres, from `root` along `n`.
    /// `slide` keeps a point outside the head and body, given how far off it
    /// should stay; `luck` is three random numbers for this hair.
    #[must_use]
    pub fn guide(&self, root: Vec3, n: Vec3, seed: u32, luck: [f32; 3], slide: impl Fn(Vec3, f32) -> Vec3) -> Vec<Vec3> {
        let s = self.stroke_at(root);
        // Locks a couple of centimetres wide lean their own way.
        let lean = |salt: u32| value_noise(root / 1.4, seed ^ salt) + 0.5 * (luck[1] - 0.5);
        let lean = Vec3::new(lean(1), 0.6 * lean(2), lean(3)) * self.mess;
        let mut length = s.length * (0.94 + 0.12 * luck[0]);
        if let Some((tie, _)) = self.gather {
            length += (tie - root).length() * 1.25;
        }
        let step = if self.curl > 0.0 { (self.turn / 13.0).min(0.9) } else { 0.8 }.min(length / 5.0);
        let steps = ((length / step).ceil() as usize).clamp(3, 220);
        let step = length / steps as f32;
        let turn_in = (0.75 * length).min(7.0);
        let off = 0.1 + self.volume * luck[2];
        let mut p = root;
        let mut spine = vec![root];
        let mut tied = false;
        // Hair from the forehead gets round it before it hangs.
        let late = 3.0 + 4.0 * smooth01((root.z - 5.0) / 5.0);
        let beside = if s.length > 15.0 { (root.x - self.part.unwrap_or(0.0)).signum() } else { 0.0 };
        let tie_at = self.gather.map(|(tie, _)| slide(tie, 0.7));
        let flat = self.flat(root, s.length);
        let first = s.root.normalize_or(n);
        let first = (first - n * (first.dot(n).max(0.0) * 0.75 * flat)).normalize_or(n);
        let whorl = self.whorled(root, s.length);
        let first = first.lerp(self.from_crown(root) + n * 0.35, whorl).normalize_or(n);
        let lean = lean * (1.0 - 0.6 * whorl);
        // Short hair that somebody let grow gets heavy and falls.
        let heavy = 1.3 * smooth01((s.length - 6.0) / 8.0) * smooth01((self.edit.longer(root) - 1.15) / 0.6);
        let gravity = self.gravity.max(heavy);
        let mut dir = (first + n * 0.12 + lean).normalize_or(n);
        for i in 0..steps {
            let gone = step * (i + 1) as f32;
            let mut want = first.lerp(s.tip.normalize_or(n), smooth01(gone / turn_in)) + lean;
            want = want.lerp(self.from_crown(p) + lean, whorl);
            want.y -= gravity * smooth01((gone - late) / 7.0);
            // Long hair follows the round of the head on top. Shooting straight
            // off it, it makes the head look square.
            let out = (p - Vec3::new(0.0, 165.0, 1.0)).normalize_or(n);
            let round = smooth01((p.y - 165.0) / 5.0) * smooth01(gone / 1.5) * smooth01((s.length - 10.0) / 10.0);
            want -= out * (want.normalize_or(n).dot(out) + 0.12).max(0.0) * want.length() * round;
            if let Some((tie, (_, tail))) = tie_at.zip(self.gather) {
                let to = tie - p;
                tied |= to.length() < 1.3;
                if tied {
                    let free = gone - (length - s.length);
                    want = tail.lerp(Vec3::new(0.0, -1.0, 0.0), smooth01(free / 5.0)) + (Vec3::from(luck) - 0.5) * 0.25;
                } else {
                    want = to.normalize_or(n);
                }
            }
            dir = dir.lerp(want.normalize_or(dir), (step / 1.1).min(0.6)).normalize_or(want);
            let near = (1.0 - 0.8 * self.flat(p, s.length)) * (1.0 - 0.5 * whorl);
            // Lying hair still clears the skin within a few millimetres.
            let clear = 0.16 * flat * smooth01(gone / 0.6);
            let mut q = slide(p + dir * step, (off * near * smooth01(gone / 2.5)).max(clear));
            // Long hair frames the face and doesn't cover it.
            let face = smooth01((q.z - 4.0) / 3.0) * smooth01((165.5 - q.y) / 3.0);
            let short_of = self.frame - q.x * beside;
            if beside != 0.0 && short_of > 0.0 {
                q.x += beside * short_of * 0.5 * face;
            }
            // Along the head the hair keeps going the way it slid.
            dir = (q - p).normalize_or(dir);
            p = q;
            spine.push(p);
        }
        spine
    }

    /// How far a hair's wave or curl takes it off its lock's smooth line, cm,
    /// `gone` centimetres from the root where the line runs `along`. `lock`
    /// is the luck of the whole lock and `own` that of this hair (0 .. 1).
    ///
    /// Kept apart from [`CutPlan::guide`], so that the way hair falls is
    /// solved for smooth lines and the curl never bends it. The hairs of a
    /// lock wind next to each other, which makes a ribbon and not a wire.
    #[must_use]
    pub fn wave(&self, root: Vec3, n: Vec3, along: Vec3, gone: f32, seed: u32, lock: [f32; 3], own: [f32; 2]) -> Vec3 {
        if self.curl <= 0.0 {
            return Vec3::ZERO;
        }
        // Waves run together across locks; spirals each start anywhere.
        let shared = value_noise(root / 3.0, seed ^ 0x77) * 2.0;
        let phase = shared + lock[1] * (0.6 + 5.7 * self.spiral) + (own[0] - 0.5) * (0.5 + 0.4 * self.spiral);
        let turn = self.turn * (1.0 + (lock[0] - 0.5) * (0.15 + 0.5 * self.spiral));
        let hand = if lock[2] < 0.5 { 1.0 } else { -1.0 };
        let side = along.cross(n).normalize_or(Vec3::X);
        let out = side.cross(along);
        let r = self.curl
            * (1.0 + (lock[1] - 0.5) * 0.6 * self.spiral)
            * (0.85 + 0.3 * own[1])
            * smooth01(gone / (1.5 + self.turn * 0.8));
        let (sin, cos) = (gone / turn * std::f32::consts::TAU + phase).sin_cos();
        side * (r * sin * hand) + out * (r * cos * (0.25 + 0.75 * self.spiral))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for c in Haircut::ALL {
            assert_eq!(Haircut::parse(c.name()), Some(c));
        }
    }

    #[test]
    fn a_fade_grows_from_skin_to_top() {
        for c in [Haircut::TexturedCrop, Haircut::Quiff, Haircut::CrewCut, Haircut::BuzzFade] {
            let plan = c.plan();
            let at = |y: f32| plan.stroke_at(Vec3::new(7.2, y, 3.0)).length;
            assert!(at(160.0) <= 0.05, "{c:?} is down to the skin: {}", at(160.0));
            assert!(at(160.0) < at(164.0) && at(164.0) < at(166.0), "{c:?} grows upwards");
        }
    }

    #[test]
    fn a_lock_curls_as_one() {
        let plan = Haircut::LongCurls.plan();
        let at = |lock: f32, own: f32| {
            let root = Vec3::new(5.0, 170.0, 3.0);
            plan.wave(root, Vec3::X, Vec3::NEG_Y, 20.0, 1, [0.5, lock, 0.2], [own, 0.5])
        };
        assert!((at(0.3, 0.0) - at(0.3, 1.0)).length() < plan.curl, "hairs of a lock stay together");
        assert!((at(0.3, 0.5) - at(0.8, 0.5)).length() > plan.curl, "locks go their own way");
        assert_eq!(plan.wave(Vec3::Y, Vec3::X, Vec3::NEG_Y, 0.0, 1, [0.5; 3], [0.5; 2]), Vec3::ZERO);
    }

    #[test]
    fn hair_does_not_cross_the_part() {
        let plan = Haircut::SidePart.plan();
        let part = plan.part.unwrap();
        let tip = |x: f32| plan.stroke_at(Vec3::new(x, 172.0, 7.0)).tip.x;
        assert!(tip(part - 0.3) < -0.2 && tip(part + 0.3) > 0.1);
    }

    #[test]
    fn a_ponytail_meets_at_the_tie() {
        let plan = Haircut::Ponytail.plan();
        for root in [Vec3::new(0.0, 168.0, 12.0), Vec3::new(7.0, 165.0, 4.0), Vec3::new(2.0, 158.0, -6.0)] {
            // A round head of 9 cm.
            let c = Vec3::new(0.0, 166.0, 1.0);
            let slide = |p: Vec3, off: f32| {
                let d = p - c;
                if d.length() < 9.0 + off { c + d.normalize() * (9.0 + off) } else { p }
            };
            let tie = slide(plan.gather.unwrap().0, 0.7);
            let g = plan.guide(root, (root - c).normalize(), 1, [0.5; 3], slide);
            let near = g.iter().map(|p| (*p - tie).length()).fold(f32::MAX, f32::min);
            assert!(near < 2.5, "from {root}: {near}");
        }
    }
}
