// SPDX-License-Identifier: MPL-2.0
//! Ground that means something and shows nothing: "people relax here", "keep this free".
//!
//! An area is a kind like any other, of the family [`Family::Areas`], so it is painted, moved,
//! mixed, named and saved like a meadow. Nothing grows from it. A game asks [`Areas`] what a
//! place is for.

use crate::fill::{Drawn, soft};
use crate::{Dial, Family, PatchId, Pick, Plan, Setting, SettingKind, Shape, Shelf};
use bevy_math::Vec2;

/// Setting of an area: how strongly it holds, 0 to 1.
pub const STRENGTH: &str = "strength";
/// Setting of an area: metres round a single spot.
pub const REACH: &str = "reach";
/// The area in which nobody plants or builds: every other patch leaves it free.
pub const KEEP_FREE: &str = "area.keep_free";

/// The settings every area has. A kind may add its own.
#[must_use]
pub fn settings() -> Vec<Setting> {
    vec![
        Setting::dial(STRENGTH, "How much", "A little, or as much as can be", [0.0, 1.0], 1.0, "").front(),
        Setting::dial(REACH, "How far around", "For a single spot", [0.5, 200.0], 6.0, "m").front(),
    ]
}

/// One painted area of one kind.
#[derive(Clone, Debug)]
pub struct Area {
    /// The id of the kind, such as "area.relax".
    pub kind: String,
    /// What the person called the patch.
    pub name: String,
    pub patch: PatchId,
    /// With its settings, for kinds that have more of them.
    pub pick: Pick,
    pub strength: f32,
    /// The lowest and the highest corner of the ground it is on.
    pub bounds: [Vec2; 2],
    drawn: Drawn,
    /// Metres round its spots; the drawing is pushed out by so much.
    reach: f32,
    soft: f32,
}

impl Area {
    /// Metres from its edge, negative inside.
    #[must_use]
    pub fn edge(&self, at: Vec2) -> f32 {
        self.drawn.edge(at).0 - self.reach
    }

    /// How much of it is at a place: nothing outside, up to [`Area::strength`] inside. It fades
    /// out over the soft edge of the patch.
    #[must_use]
    pub fn at(&self, at: Vec2) -> f32 {
        let [lo, hi] = self.bounds;
        if !(at.cmpge(lo).all() && at.cmple(hi).all()) {
            return 0.0;
        }
        let (edge, amount) = self.drawn.edge(at);
        self.strength * soft(edge - self.reach, self.soft) * amount.clamp(0.0, 1.0)
    }
}

/// All areas of a plan, made ready to be asked often.
#[derive(Clone, Debug, Default)]
pub struct Areas {
    pub all: Vec<Area>,
}

impl Areas {
    #[must_use]
    pub fn of(plan: &Plan, shelf: &Shelf) -> Self {
        let mut all = Vec::new();
        for p in plan.patches.iter().filter(|p| !p.hidden) {
            for pick in &p.mix {
                let Some(kind) = shelf.get(&pick.kind).filter(|k| k.card().family == Family::Areas) else { continue };
                let number = |key: &str, usual: f32| {
                    let s = kind.settings().iter().find(|s| s.key == key);
                    s.filter(|s| matches!(s.kind, SettingKind::Dial(Dial { .. }))).map_or(usual, |_| pick.settings.number(kind.settings(), key))
                };
                let round = if matches!(p.shape, Shape::Spots(_)) { number(REACH, 6.0).max(0.0) } else { 0.0 };
                let reach = round + p.rules.wider;
                let fade = p.rules.soft_edge.max(0.0);
                let Some([lo, hi]) = p.shape.bounds() else { continue };
                all.push(Area {
                    kind: pick.kind.clone(),
                    name: p.name.clone(),
                    patch: p.id,
                    pick: pick.clone(),
                    strength: number(STRENGTH, 1.0),
                    bounds: [lo - reach - fade, hi + reach + fade],
                    drawn: Drawn::new(p),
                    reach,
                    soft: fade,
                });
            }
        }
        Self { all }
    }

    /// Every area at a place and how much of it is there, those that were painted later first.
    pub fn at(&self, at: Vec2) -> impl Iterator<Item = (&Area, f32)> {
        self.all.iter().rev().map(move |a| (a, a.at(at))).filter(|(_, much)| *much > 0.0)
    }

    /// How much of one kind is at a place, 0 to 1.
    #[must_use]
    pub fn much(&self, kind: &str, at: Vec2) -> f32 {
        self.at(at).filter(|(a, _)| a.kind == kind).map(|(_, m)| m).fold(0.0, f32::max)
    }

    /// The ground nobody plants on.
    pub fn free(&self) -> impl Iterator<Item = &Area> {
        self.all.iter().filter(|a| a.kind == KEEP_FREE && a.strength > 0.0)
    }
}
