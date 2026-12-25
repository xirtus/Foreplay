// SPDX-License-Identifier: MPL-2.0
//! What a person drew. The only thing that is saved.

use crate::{Habits, Settings, Shelf};
use bevy_math::Vec2;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type PatchId = u64;

/// One pull of the brush.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stroke {
    /// Points on the map, x and z.
    pub points: Vec<Vec2>,
    pub radius: f32,
    /// How thickly things grow under it, 0 to 1.
    #[serde(default = "one")]
    pub amount: f32,
    /// Takes ground away from the strokes before it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub erase: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spot {
    pub at: Vec2,
    /// Degrees. `None` turns it the way the kind likes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw: Option<f32>,
    #[serde(default = "one")]
    pub scale: f32,
}

const fn one() -> f32 {
    1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    /// Painted ground, in the order it was painted.
    Painted(Vec<Stroke>),
    /// The inside of a closed line, for pulling at its corners. Strokes add to it or cut into it.
    Outline {
        points: Vec<Vec2>,
        strokes: Vec<Stroke>,
    },
    /// A smooth curve through the points, with the width of its band.
    Line { points: Vec<Vec2>, width: f32 },
    /// One thing a spot.
    Spots(Vec<Spot>),
}

pub(crate) fn to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn to_line(p: Vec2, l: &[Vec2]) -> f32 {
    match l {
        [] => f32::INFINITY,
        [a] => p.distance(*a),
        _ => l
            .windows(2)
            .map(|w| to_segment(p, w[0], w[1]))
            .fold(f32::INFINITY, f32::min),
    }
}

/// A smooth curve through the points (centripetal, so it never loops at a sharp corner), with a
/// point at least every `step` metres.
pub(crate) fn smooth_line(points: &[Vec2], step: f32) -> Vec<Vec2> {
    let mut l: Vec<Vec2> = Vec::with_capacity(points.len());
    for p in points {
        if l.last().is_none_or(|q| q.distance(*p) > 1e-3) {
            l.push(*p);
        }
    }
    if l.len() < 3 {
        return l;
    }
    let n = l.len();
    let first = 2.0 * l[0] - l[1];
    let last = 2.0 * l[n - 1] - l[n - 2];
    let at = |i: isize| match i {
        i if i < 0 => first,
        i if i as usize >= n => last,
        i => l[i as usize],
    };
    let mut out = vec![l[0]];
    for i in 0..n as isize - 1 {
        let p = [at(i - 1), at(i), at(i + 1), at(i + 2)];
        let d = |a: Vec2, b: Vec2| a.distance(b).sqrt();
        let t1 = d(p[0], p[1]);
        let t2 = t1 + d(p[1], p[2]);
        let t3 = t2 + d(p[2], p[3]);
        let count = (p[1].distance(p[2]) / step).ceil().clamp(1.0, 4096.0) as usize;
        for k in 1..=count {
            let t = t1 + (t2 - t1) * k as f32 / count as f32;
            let mix = |a: Vec2, b: Vec2, ta: f32, tb: f32| a + (b - a) * ((t - ta) / (tb - ta));
            let a1 = mix(p[0], p[1], 0.0, t1);
            let a2 = mix(p[1], p[2], t1, t2);
            let a3 = mix(p[2], p[3], t2, t3);
            let b1 = mix(a1, a2, 0.0, t2);
            let b2 = mix(a2, a3, t1, t3);
            out.push(mix(b1, b2, t1, t2));
        }
    }
    out
}

impl Shape {
    /// Metres from the edge of the drawn ground: negative inside, positive outside. Spots have no
    /// ground, so this is the distance to the nearest one.
    #[must_use]
    pub fn edge(&self, p: Vec2) -> f32 {
        let paint = |mut d: f32, strokes: &[Stroke]| {
            for s in strokes {
                let e = to_line(p, &s.points) - s.radius;
                d = if s.erase { d.max(-e) } else { d.min(e) };
            }
            d
        };
        match self {
            Self::Painted(s) => paint(f32::INFINITY, s),
            Self::Outline { points, strokes } => {
                let n = points.len();
                let (mut d, mut inside) = (f32::INFINITY, false);
                for i in 0..n {
                    let (a, b) = (points[i], points[(i + 1) % n]);
                    d = d.min(to_segment(p, a, b));
                    if (a.y > p.y) != (b.y > p.y)
                        && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x
                    {
                        inside = !inside;
                    }
                }
                paint(if inside { -d } else { d }, strokes)
            }
            Self::Line { points, width } => to_line(p, &smooth_line(points, 0.5)) - width * 0.5,
            Self::Spots(s) => s
                .iter()
                .map(|s| s.at.distance(p))
                .fold(f32::INFINITY, f32::min),
        }
    }
    /// The lowest and the highest corner of everything drawn, or `None` when nothing is.
    #[must_use]
    pub fn bounds(&self) -> Option<[Vec2; 2]> {
        let mut b = [Vec2::INFINITY, Vec2::NEG_INFINITY];
        let mut add = |p: Vec2, r: f32| {
            b[0] = b[0].min(p - r);
            b[1] = b[1].max(p + r);
        };
        let mut paint = |s: &[Stroke]| {
            for s in s.iter().filter(|s| !s.erase) {
                s.points.iter().for_each(|p| add(*p, s.radius));
            }
        };
        match self {
            Self::Painted(s) => paint(s),
            Self::Outline { points, strokes } => {
                paint(strokes);
                points.iter().for_each(|p| add(*p, 0.0));
            }
            Self::Line { points, width } => {
                smooth_line(points, 0.5)
                    .iter()
                    .for_each(|p| add(*p, width * 0.5));
            }
            Self::Spots(s) => s.iter().for_each(|s| add(s.at, 0.0)),
        }
        (b[0].x <= b[1].x).then_some(b)
    }
    /// Moves everything drawn.
    pub fn shift(&mut self, by: Vec2) {
        let strokes = |s: &mut Vec<Stroke>| {
            s.iter_mut()
                .flat_map(|s| &mut s.points)
                .for_each(|p| *p += by);
        };
        match self {
            Self::Painted(s) => strokes(s),
            Self::Outline { points, strokes: s } => {
                points.iter_mut().for_each(|p| *p += by);
                strokes(s);
            }
            Self::Line { points, .. } => points.iter_mut().for_each(|p| *p += by),
            Self::Spots(s) => s.iter_mut().for_each(|s| s.at += by),
        }
    }
    /// The curve of a line, with a point at least every `step` metres. Empty for other shapes.
    #[must_use]
    pub fn curve(&self, step: f32) -> Vec<Vec2> {
        match self {
            Self::Line { points, .. } => smooth_line(points, step),
            _ => Vec::new(),
        }
    }
}

/// One kind in the mix of a patch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pick {
    /// [`crate::Card::id`].
    pub kind: String,
    #[serde(default)]
    pub settings: Settings,
    /// How much of it, against the others in the mix.
    #[serde(default = "one")]
    pub share: f32,
    /// Width of the cells its places are found in, in metres. Set when it is first picked, from
    /// the usual spacing, and then left alone: so no dial ever shuffles the places. `None` takes
    /// the usual spacing of the kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell: Option<f32>,
    /// What it took over when it was swapped, which keeps every place where it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub places_of: Option<PlacesOf>,
    /// [`crate::Kind::edition`] when somebody last looked at it. A newer builder grows it anew
    /// from the same settings; this only tells that it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edition: Option<u32>,
}

impl Pick {
    #[must_use]
    pub fn new(kind: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            settings: Settings::default(),
            share: 1.0,
            cell: None,
            places_of: None,
            edition: None,
        }
    }

    /// The name its places are found by: its own, or the one it took over.
    #[must_use]
    pub fn places_name(&self) -> &str {
        self.places_of.as_ref().map_or(&self.kind, |p| &p.kind)
    }

    /// Puts another kind in its place. Everything stands where it stood, and settings that both
    /// kinds have, such as height or colour, are taken along.
    pub fn swap(&mut self, shelf: &Shelf, to: &str) -> bool {
        let Some(new) = shelf.get(to) else { return false };
        let old = shelf.get(&self.kind);
        let old_settings = old.map_or(&[][..], |k| k.settings());
        let old = old.map(|k| k.habits(&self.settings));
        if self.cell.is_none() {
            self.cell = old.as_ref().map(|h| h.spacing);
        }
        if self.places_of.is_none() {
            let h = old.unwrap_or_else(|| new.habits(&Settings::default()));
            self.places_of = Some(PlacesOf {
                kind: self.kind.clone(),
                spacing: h.spacing,
                size: h.size,
                clump: h.clump,
                rank: h.rank,
            });
        }
        let mut settings = Settings::default();
        for s in new.settings() {
            // a size means the same for both only in the same unit and when it fits
            let same = old_settings.iter().any(|o| o.key == s.key && o.unit() == s.unit());
            if let Some(v) = self.settings.0.get(s.key).filter(|v| same && s.fit(v) == **v) {
                settings.set(s, v);
            }
        }
        self.kind.clone_from(&new.card().id);
        self.settings = settings;
        self.edition = Some(new.edition());
        true
    }
}

/// How the first kind of a swapped pick stood on the map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacesOf {
    pub kind: String,
    pub spacing: f32,
    pub size: [f32; 2],
    pub clump: f32,
    pub rank: i32,
}

/// Something that needs more than this many times the room of what it replaces takes that room,
/// and some places are lost: an oak wood in place of a poppy field.
const FITS: f32 = 2.0;

impl Pick {
    /// The habits it is placed by: its own, or after a swap those of what stood there before.
    #[must_use]
    pub fn placed_by(&self, own: &Habits) -> Habits {
        let mut h = own.clone();
        if let Some(p) = &self.places_of {
            h.size = p.size;
            h.clump = p.clump;
            h.rank = p.rank;
            if own.spacing < FITS * p.spacing {
                h.spacing = p.spacing;
            }
        }
        h
    }
}

/// Something about a place that a rule can follow.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FollowWhat {
    /// Metres above the sea or the bottom of the map.
    Height,
    /// Degrees.
    Slope,
    /// Metres of water.
    Depth,
    /// Metres in from the edge of the patch.
    Edge,
    /// Metres to the nearest way.
    Way,
    /// Patches of about this many metres, 0 to 1.
    Patchy(f32),
}

/// "Smaller towards the top": between two readings the rule goes from one factor to the other.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Follow {
    pub what: FollowWhat,
    /// Reading at which `factor[0]` holds, and the one for `factor[1]`.
    pub from_to: [f32; 2],
    pub factor: [f32; 2],
}

impl Follow {
    #[must_use]
    pub fn at(&self, reading: f32) -> f32 {
        let [a, b] = self.from_to;
        let t = if a == b {
            f32::from(reading >= a)
        } else {
            ((reading - a) / (b - a)).clamp(0.0, 1.0)
        };
        self.factor[0] + (self.factor[1] - self.factor[0]) * t
    }
}

/// How a patch grows. Every usual value leaves the kinds their own habits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Rules {
    /// Times as many for the same ground.
    pub thick: f32,
    /// Times as large.
    pub size: f32,
    /// 0 bare, 1 full grown. The small and the late are gone first; nothing moves.
    pub grown: f32,
    /// Metres the drawn ground is pushed out, or pulled in when negative.
    pub wider: f32,
    /// How different the sizes are: 0 all alike, 1 as the kind has it, 2 twice as much.
    pub vary: f32,
    /// 0 evenly spread, 1 in tight groups. `None` is the kind's own way.
    pub clump: Option<f32>,
    /// 0 stands straight up, 1 square on the slope. `None` is the kind's own way.
    pub tilt: Option<f32>,
    /// All look this way, in degrees, as trees bent by one wind. `None` is the kind's own way.
    pub facing: Option<f32>,
    /// Metres over which it thins out towards the edge.
    pub soft_edge: f32,
    /// Ignore steepness, water and kind of ground.
    pub anywhere: bool,
    pub thick_follows: Vec<Follow>,
    pub size_follows: Vec<Follow>,
    #[serde(skip_serializing_if = "Own::is_empty")]
    pub own: Own,
}

/// Rules somebody wrote as a [`crate::Formula`]. An empty one does nothing, and so does one that
/// cannot be read.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Own {
    /// Times as many, such as `slope < 20 and noise(30) > 0.4`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub thick: String,
    /// Times as large, up to [`Own::LARGEST`].
    #[serde(skip_serializing_if = "String::is_empty")]
    pub size: String,
    /// Degrees it faces, such as `to_road + 90`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub facing: String,
}

impl Own {
    pub const LARGEST: f32 = 5.0;

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.thick.is_empty() && self.size.is_empty() && self.facing.is_empty()
    }

    /// The names of the other patches these rules ask about.
    #[must_use]
    pub fn patches(&self) -> Vec<String> {
        let all = [&self.thick, &self.size, &self.facing].map(|t| crate::Formula::read(t).ok().flatten());
        all.iter().flatten().flat_map(|f| f.patches()).map(String::from).collect()
    }
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            thick: 1.0,
            size: 1.0,
            grown: 1.0,
            wider: 0.0,
            vary: 1.0,
            clump: None,
            tilt: None,
            facing: None,
            soft_edge: 1.0,
            anywhere: false,
            thick_follows: Vec::new(),
            size_follows: Vec::new(),
            own: Own::default(),
        }
    }
}

/// The name of one place in a patch. It stays the same when the patch changes round it.
pub type SlotKey = u64;

/// What somebody did to one place by hand. Unset fields follow the patch.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Edit {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub gone: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<Vec2>,
    /// Metres up from the ground.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lift: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yaw: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
    /// Another seed: a different one of the same kind.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Its own settings instead of the patch's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pick: Option<Pick>,
}

/// One thing that was drawn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Patch {
    pub id: PatchId,
    pub name: String,
    pub seed: u64,
    pub shape: Shape,
    pub mix: Vec<Pick>,
    #[serde(default)]
    pub rules: Rules,
    /// What was changed by hand, by place.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub edits: BTreeMap<SlotKey, Edit>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
    /// The tool leaves it alone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
}

/// Everything drawn on a map.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// Oldest first.
    pub patches: Vec<Patch>,
}

impl Plan {
    /// Adds a patch and gives it an id no patch has.
    pub fn add(&mut self, name: impl Into<String>, shape: Shape, mix: Vec<Pick>) -> PatchId {
        let id = self.patches.iter().map(|p| p.id).max().unwrap_or(0) + 1;
        self.patches.push(Patch {
            id,
            name: name.into(),
            seed: id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32,
            shape,
            mix,
            rules: Rules::default(),
            edits: BTreeMap::new(),
            hidden: false,
            locked: false,
        });
        id
    }
    #[must_use]
    pub fn get(&self, id: PatchId) -> Option<&Patch> {
        self.patches.iter().find(|p| p.id == id)
    }
    pub fn get_mut(&mut self, id: PatchId) -> Option<&mut Patch> {
        self.patches.iter_mut().find(|p| p.id == id)
    }

    /// Swaps a kind for another everywhere on the map, also where it was picked by hand. Every
    /// place, every size and every change by hand stays. Returns how many patches it was in.
    pub fn swap(&mut self, shelf: &Shelf, from: &str, to: &str) -> usize {
        let mut count = 0;
        for p in &mut self.patches {
            let picks = p.mix.iter_mut().chain(p.edits.values_mut().filter_map(|e| e.pick.as_mut()));
            let mut hit = false;
            for k in picks.filter(|k| k.kind == from) {
                hit |= k.swap(shelf, to);
            }
            count += usize::from(hit);
        }
        count
    }

    /// Kinds on this map whose builder is newer now than when the map was last looked at.
    #[must_use]
    pub fn renewed(&self, shelf: &Shelf) -> Vec<String> {
        let mut all: Vec<String> = self
            .patches
            .iter()
            .flat_map(|p| &p.mix)
            .filter(|k| k.edition.is_some_and(|e| shelf.get(&k.kind).is_some_and(|n| n.edition() > e)))
            .map(|k| k.kind.clone())
            .collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    /// Writes down that somebody has seen the map with the builders of today.
    pub fn seen(&mut self, shelf: &Shelf) {
        for k in self.patches.iter_mut().flat_map(|p| &mut p.mix) {
            k.edition = shelf.get(&k.kind).map(|n| n.edition()).or(k.edition);
        }
    }
}
