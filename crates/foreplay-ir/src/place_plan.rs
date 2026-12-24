// SPDX-License-Identifier: MPL-2.0
//! A drawing of what grows and lies where: beds of rocks and corals, the areas, lines and spots
//! they are drawn with, and the touches given to single pieces by hand.
//!
//! The plan holds only intent. Where each piece stands is worked out from it, always the same way,
//! so a plan stays small and can be changed at any time.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{EditorCommand, IrNode, IrValue, NodeId};

pub const PLACE_PLAN_CLASS: &str = "PlacePlan3D";
pub const PLACE_PLAN_PROPERTY: &str = "place_plan";
const VERSION: u32 = 1;
/// Marks, beds and hand touches a plan may hold.
pub const MOST_MARKS: usize = 512;
const MOST_BEDS: usize = 64;
const MOST_TOUCHES: usize = 20_000;

/// What a piece of a bed stands on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandOn {
    #[default]
    Ground,
    /// The rocks that this plan has put down.
    Rocks,
    Both,
}

/// Which way a piece looks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Facing {
    #[default]
    Any,
    /// Its front away from the hill.
    Downhill,
    /// Along the line it was drawn with.
    AlongLine,
}

/// One kind of piece in a bed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BedPiece {
    /// Its name in the stock, such as `reef/arch`, `stone/granite` or `coral/table`.
    pub piece: String,
    /// How much of the bed it fills, 0 to 1.
    pub share: f32,
    /// Smallest and largest, 1 is the usual size of its kind.
    pub size: [f32; 2],
    pub on: StandOn,
    /// Steepest and most level ground it takes, as the height of the surface normal: 1 is level.
    pub level: [f32; 2],
    /// Lowest and highest place, metres.
    pub height: [f32; 2],
    pub facing: Facing,
    /// Room round it: 1 just touches its neighbours, less lets them lean together.
    pub room: f32,
    /// How deep it sits in the ground, as a share of its height.
    pub sunk: f32,
}

impl Default for BedPiece {
    fn default() -> Self {
        Self {
            piece: "stone/granite".into(),
            share: 0.5,
            size: [0.5, 1.2],
            on: StandOn::Ground,
            level: [0.4, 1.0],
            height: [-1.0e4, 1.0e4],
            facing: Facing::Any,
            room: 1.0,
            sunk: 0.08,
        }
    }
}

/// A mixture of pieces that belong together.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Bed {
    pub name: String,
    /// Another number, another layout.
    pub seed: u64,
    /// Bigger pieces first: what stands higher in the list finds its place first.
    pub pieces: Vec<BedPiece>,
    /// 0 spreads evenly, 1 gathers in groups with bare ground between.
    pub groups: f32,
    /// Size of such a group, metres.
    pub group_m: f32,
}

impl Default for Bed {
    fn default() -> Self {
        Self {
            name: "Stones".into(),
            seed: 1,
            pieces: vec![BedPiece::default()],
            groups: 0.4,
            group_m: 6.0,
        }
    }
}

/// What was drawn, seen from above: x and z, metres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarkShape {
    /// Round an area.
    Area { points: Vec<[f32; 2]> },
    /// Along a line, `width` across.
    Line { points: Vec<[f32; 2]>, width: f32 },
    /// Round a spot.
    Spot { at: [f32; 2], radius: f32 },
}

impl MarkShape {
    fn points_mut(&mut self) -> &mut [[f32; 2]] {
        match self {
            Self::Area { points } | Self::Line { points, .. } => points,
            Self::Spot { at, .. } => std::slice::from_mut(at),
        }
    }

    #[must_use]
    pub fn points(&self) -> &[[f32; 2]] {
        match self {
            Self::Area { points } | Self::Line { points, .. } => points,
            Self::Spot { at, .. } => std::slice::from_ref(at),
        }
    }

    /// Lowest and highest corner.
    #[must_use]
    pub fn bounds(&self) -> ([f32; 2], [f32; 2]) {
        let pad = match self {
            Self::Area { .. } => 0.0,
            Self::Line { width, .. } => 0.5 * width,
            Self::Spot { radius, .. } => *radius,
        };
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for p in self.points() {
            for a in 0..2 {
                lo[a] = lo[a].min(p[a] - pad);
                hi[a] = hi[a].max(p[a] + pad);
            }
        }
        (lo, hi)
    }

    /// Metres to its edge, below zero inside.
    #[must_use]
    pub fn distance(&self, at: [f32; 2]) -> f32 {
        let to_line = |points: &[[f32; 2]], closed: bool| {
            let n = points.len();
            let last = if closed { n } else { n.saturating_sub(1) };
            (0..last)
                .map(|i| from_segment(at, points[i], points[(i + 1) % n]))
                .fold(f32::INFINITY, f32::min)
        };
        match self {
            Self::Spot { at: c, radius } => (at[0] - c[0]).hypot(at[1] - c[1]) - radius,
            Self::Line { points, width } => to_line(points, false) - 0.5 * width,
            Self::Area { points } => {
                let mut inside = false;
                for (i, a) in points.iter().enumerate() {
                    let b = points[(i + 1) % points.len()];
                    if (a[1] > at[1]) != (b[1] > at[1])
                        && at[0] < (b[0] - a[0]) * (at[1] - a[1]) / (b[1] - a[1]) + a[0]
                    {
                        inside = !inside;
                    }
                }
                let d = to_line(points, true);
                if inside { -d } else { d }
            }
        }
    }

    pub fn shift(&mut self, by: [f32; 2]) {
        for p in self.points_mut() {
            p[0] += by[0];
            p[1] += by[1];
        }
    }

    /// Push the edge out by some metres, or draw it in.
    pub fn widen(&mut self, by: f32) {
        match self {
            Self::Spot { radius, .. } => *radius = (*radius + by).max(0.25),
            Self::Line { width, .. } => *width = (*width + 2.0 * by).max(0.25),
            Self::Area { points } => {
                let n = points.len();
                let turn: f32 = (0..n)
                    .map(|i| {
                        let (a, b) = (points[i], points[(i + 1) % n]);
                        a[0] * b[1] - b[0] * a[1]
                    })
                    .sum();
                let side = if turn >= 0.0 { 1.0 } else { -1.0 };
                let unit = |v: [f32; 2]| {
                    let l = v[0].hypot(v[1]).max(1.0e-6);
                    [v[0] / l, v[1] / l]
                };
                let old = points.clone();
                for i in 0..n {
                    let (a, b, c) = (old[(i + n - 1) % n], old[i], old[(i + 1) % n]);
                    let e = unit([b[0] - a[0], b[1] - a[1]]);
                    let f = unit([c[0] - b[0], c[1] - b[1]]);
                    let out = unit([e[1] + f[1], -e[0] - f[0]]);
                    // a corner goes further, so that both of its sides move by as much
                    let by = by / (out[0] * e[1] - out[1] * e[0]).max(0.4);
                    points[i] = [b[0] + side * by * out[0], b[1] + side * by * out[1]];
                }
            }
        }
    }
}

fn from_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (d, q) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
    let t = (q[0] * d[0] + q[1] * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1.0e-9);
    let t = t.clamp(0.0, 1.0);
    (q[0] - t * d[0]).hypot(q[1] - t * d[1])
}

/// A drawn mark: a shape, and the bed that fills it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mark {
    pub id: u32,
    pub shape: MarkShape,
    /// Name of the bed, or nothing to keep the place clear.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bed: Option<String>,
    /// 0 empty, 1 as the bed says, 2 twice as thick.
    #[serde(default = "one")]
    pub amount: f32,
    /// Size of everything in it.
    #[serde(default = "one")]
    pub size: f32,
    /// Metres over which its edge thins out.
    #[serde(default = "one")]
    pub soft: f32,
    /// 0 bare, 1 full grown.
    #[serde(default = "one")]
    pub grown: f32,
}

fn one() -> f32 {
    1.0
}

/// A touch by hand to one piece, named by the number it has kept since it was placed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Touch {
    pub gone: bool,
    pub shift: [f32; 3],
    pub turn_deg: f32,
    pub size: f32,
}

impl Default for Touch {
    fn default() -> Self {
        Self {
            gone: false,
            shift: [0.0; 3],
            turn_deg: 0.0,
            size: 1.0,
        }
    }
}

/// One piece put down by hand.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Single {
    pub id: u32,
    pub piece: String,
    pub at: [f32; 2],
    #[serde(default)]
    pub turn_deg: f32,
    #[serde(default = "one")]
    pub size: f32,
    /// Bed that settles on it, if it is a rock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bed: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacePlan {
    pub version: u32,
    pub beds: Vec<Bed>,
    #[serde(default)]
    pub marks: Vec<Mark>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub singles: Vec<Single>,
    /// By the number of the piece, written as text.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub touches: BTreeMap<String, Touch>,
}

impl Default for PlacePlan {
    fn default() -> Self {
        Self {
            version: VERSION,
            beds: Bed::presets(),
            marks: Vec::new(),
            singles: Vec::new(),
            touches: BTreeMap::new(),
        }
    }
}

impl PlacePlan {
    #[must_use]
    pub fn bed(&self, name: &str) -> Option<&Bed> {
        self.beds.iter().find(|b| b.name == name)
    }

    /// A number no mark or single has yet.
    #[must_use]
    pub fn next_id(&self) -> u32 {
        let marks = self.marks.iter().map(|m| m.id);
        marks
            .chain(self.singles.iter().map(|s| s.id))
            .max()
            .unwrap_or(0)
            + 1
    }

    /// Draw a shape and fill it with a bed, or keep it clear. Returns the number of the mark.
    pub fn draw(&mut self, shape: MarkShape, bed: Option<&str>) -> u32 {
        let id = self.next_id();
        self.marks.push(Mark {
            id,
            shape,
            bed: bed.map(Into::into),
            amount: 1.0,
            size: 1.0,
            soft: 1.0,
            grown: 1.0,
        });
        id
    }

    /// # Errors
    /// When a number is out of its range or a name is not known.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != VERSION {
            return Err(format!("place plan version {} is not known", self.version));
        }
        if self.beds.len() > MOST_BEDS
            || self.marks.len() > MOST_MARKS
            || self.singles.len() > MOST_MARKS
            || self.touches.len() > MOST_TOUCHES
        {
            return Err("the place plan holds too many beds, marks or touches".into());
        }
        let within = |what: &str, v: f32, a: f32, b: f32| {
            if (a..=b).contains(&v) {
                Ok(())
            } else {
                Err(format!("{what} must be {a} to {b}, not {v}"))
            }
        };
        let mut names = BTreeSet::new();
        for bed in &self.beds {
            if bed.name.is_empty() || !names.insert(bed.name.as_str()) {
                return Err(format!("two beds are called \"{}\"", bed.name));
            }
            within("groups", bed.groups, 0.0, 1.0)?;
            within("group_m", bed.group_m, 0.2, 500.0)?;
            if bed.pieces.len() > 32 {
                return Err(format!("{} holds more than 32 kinds", bed.name));
            }
            for p in &bed.pieces {
                if p.piece.is_empty() {
                    return Err(format!("a piece of {} has no name", bed.name));
                }
                within("share", p.share, 0.0, 1.0)?;
                within("size", p.size[0], 0.05, 10.0)?;
                within("size", p.size[1], p.size[0], 10.0)?;
                within("level", p.level[0], -1.0, 1.0)?;
                within("level", p.level[1], p.level[0], 1.0)?;
                within("height", p.height[0], -1.0e5, 1.0e5)?;
                within("height", p.height[1], p.height[0], 1.0e5)?;
                within("room", p.room, 0.2, 10.0)?;
                within("sunk", p.sunk, 0.0, 0.8)?;
            }
        }
        let known = |bed: &Option<String>| match bed {
            Some(b) if !names.contains(b.as_str()) => Err(format!("no bed is called \"{b}\"")),
            _ => Ok(()),
        };
        let mut ids = BTreeSet::new();
        for m in &self.marks {
            if !ids.insert(m.id) {
                return Err(format!("two marks have the number {}", m.id));
            }
            known(&m.bed)?;
            within("amount", m.amount, 0.0, 4.0)?;
            within("mark size", m.size, 0.1, 10.0)?;
            within("soft", m.soft, 0.0, 200.0)?;
            within("grown", m.grown, 0.0, 1.0)?;
            let (least, most) = match &m.shape {
                MarkShape::Area { .. } => (3, 4096),
                MarkShape::Line { width, .. } => {
                    within("width", *width, 0.1, 2000.0)?;
                    (2, 4096)
                }
                MarkShape::Spot { radius, .. } => {
                    within("radius", *radius, 0.1, 5000.0)?;
                    (1, 1)
                }
            };
            let points = m.shape.points();
            if points.len() < least || points.len() > most {
                return Err(format!("mark {} has {} points", m.id, points.len()));
            }
            if points.iter().flatten().any(|v| !(v.abs() <= 1.0e5)) {
                return Err(format!("mark {} lies out of the world", m.id));
            }
        }
        for s in &self.singles {
            if !ids.insert(s.id) {
                return Err(format!("two marks have the number {}", s.id));
            }
            known(&s.bed)?;
            within("single size", s.size, 0.05, 10.0)?;
            if s.piece.is_empty()
                || s.at.iter().any(|v| !(v.abs() <= 1.0e5))
                || !s.turn_deg.is_finite()
            {
                return Err(format!("single {} is not whole", s.id));
            }
        }
        for (id, t) in &self.touches {
            if id.parse::<u64>().is_err() {
                return Err(format!("\"{id}\" is not the number of a piece"));
            }
            within("touch size", t.size, 0.05, 20.0)?;
            if !t.turn_deg.is_finite() || t.shift.iter().any(|v| !(v.abs() <= 1.0e4)) {
                return Err(format!("the touch to piece {id} is out of range"));
            }
        }
        Ok(())
    }

    /// # Errors
    /// When the text is no plan or the plan is not valid.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let plan: Self = serde_json::from_str(json).map_err(|e| format!("place plan: {e}"))?;
        plan.validate()?;
        Ok(plan)
    }

    /// # Errors
    /// When the plan is not valid.
    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string(self).map_err(|e| e.to_string())
    }

    #[must_use]
    pub fn is_plan(node: &IrNode) -> bool {
        node.class_name == PLACE_PLAN_CLASS
    }

    /// # Errors
    /// When the node holds no valid plan.
    pub fn from_node(node: &IrNode) -> Result<Self, String> {
        match node.properties.get(PLACE_PLAN_PROPERTY) {
            Some(IrValue::String(json)) if Self::is_plan(node) => Self::from_json(json),
            _ => Err(format!("{} holds no place plan", node.name)),
        }
    }

    /// # Errors
    /// When the plan is not valid.
    pub fn insert_command(&self, id: NodeId, name: String) -> Result<EditorCommand, String> {
        Ok(EditorCommand::InsertNode {
            node: IrNode {
                id,
                name,
                class_name: PLACE_PLAN_CLASS.into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::from([(
                    PLACE_PLAN_PROPERTY.into(),
                    IrValue::String(self.to_json()?),
                )]),
                groups: Vec::new(),
            },
        })
    }

    /// # Errors
    /// When the plan is not valid or the node is no plan.
    pub fn update_command(&self, node: &IrNode) -> Result<EditorCommand, String> {
        if !Self::is_plan(node) {
            return Err(format!("{} is no place plan", node.name));
        }
        Ok(EditorCommand::SetProperty {
            node_id: node.id,
            key: PLACE_PLAN_PROPERTY.into(),
            old_value: node.properties.get(PLACE_PLAN_PROPERTY).cloned(),
            new_value: Some(IrValue::String(self.to_json()?)),
        })
    }
}

impl Bed {
    /// Beds to begin with. Change them freely.
    #[must_use]
    pub fn presets() -> Vec<Self> {
        let p = |piece: &str, share: f32, size: [f32; 2]| BedPiece {
            piece: piece.into(),
            share,
            size,
            ..BedPiece::default()
        };
        let on = |piece: BedPiece, on: StandOn| BedPiece { on, ..piece };
        let life = |k: f32| -> Vec<BedPiece> {
            [
                ("table", 0.7),
                ("boulder", 0.8),
                ("brain", 0.7),
                ("staghorn", 1.0),
                ("pillar", 0.45),
                ("plate", 0.8),
                ("sea_fan", 0.9),
                ("plume", 0.6),
                ("tube_sponge", 0.5),
                ("barrel_sponge", 0.25),
            ]
            .map(|(n, share)| {
                on(
                    p(&format!("coral/{n}"), share * k, [0.25, 0.8]),
                    StandOn::Rocks,
                )
            })
            .to_vec()
        };
        let bed = |name: &str, seed, groups, group_m, pieces| Self {
            name: name.into(),
            seed,
            pieces,
            groups,
            group_m,
        };
        let mut reef = vec![
            BedPiece {
                room: 1.15,
                ..p("reef/arch", 0.10, [0.8, 1.2])
            },
            BedPiece {
                room: 0.85,
                ..p("reef/block", 0.55, [0.5, 1.3])
            },
            BedPiece {
                room: 0.8,
                facing: Facing::Downhill,
                ..p("reef/ledge", 0.20, [0.6, 1.1])
            },
            BedPiece {
                room: 0.7,
                ..p("reef/block", 0.45, [0.2, 0.45])
            },
            BedPiece {
                sunk: 0.05,
                ..p("reef/rubble", 0.40, [0.6, 1.2])
            },
        ];
        reef.extend(life(1.0));
        let garden = [
            ("staghorn", 0.5),
            ("table", 0.25),
            ("boulder", 0.35),
            ("brain", 0.3),
            ("pillar", 0.2),
            ("plume", 0.3),
            ("sea_fan", 0.15),
        ]
        .map(|(n, share)| BedPiece {
            level: [0.6, 1.0],
            ..p(&format!("coral/{n}"), share, [0.35, 1.1])
        })
        .to_vec();
        vec![
            bed("Coral reef", 1, 0.35, 9.0, reef),
            bed("Coral garden", 2, 0.5, 4.0, garden),
            bed(
                "Reef rubble",
                3,
                0.5,
                5.0,
                vec![
                    BedPiece {
                        sunk: 0.05,
                        room: 0.8,
                        ..p("reef/rubble", 0.8, [0.6, 1.3])
                    },
                    p("reef/block", 0.12, [0.15, 0.35]),
                ],
            ),
            bed(
                "Cold granite",
                4,
                0.45,
                12.0,
                vec![
                    BedPiece {
                        room: 1.1,
                        ..p("cold/pinnacle", 0.12, [0.7, 1.2])
                    },
                    BedPiece {
                        room: 0.8,
                        ..p("cold/pile", 0.40, [0.6, 1.3])
                    },
                    BedPiece {
                        room: 0.8,
                        ..p("cold/block", 0.45, [0.4, 1.2])
                    },
                    BedPiece {
                        room: 0.75,
                        ..p("cold/boulder", 0.5, [0.2, 0.8])
                    },
                ],
            ),
            bed(
                "Granite boulders",
                5,
                0.5,
                10.0,
                vec![
                    BedPiece {
                        room: 0.85,
                        sunk: 0.15,
                        ..p("stone/granite/worn", 0.35, [1.0, 2.6])
                    },
                    BedPiece {
                        room: 0.8,
                        sunk: 0.12,
                        ..p("stone/granite/worn", 0.5, [0.35, 0.9])
                    },
                    BedPiece {
                        room: 0.8,
                        ..p("stone/granite/worn", 0.5, [0.1, 0.3])
                    },
                ],
            ),
            bed(
                "Broken rock",
                6,
                0.35,
                8.0,
                vec![
                    BedPiece {
                        room: 0.75,
                        level: [0.2, 1.0],
                        ..p("stone/gneiss/broken", 0.45, [0.6, 1.6])
                    },
                    BedPiece {
                        room: 0.7,
                        level: [0.2, 1.0],
                        ..p("stone/slate/broken", 0.55, [0.3, 0.8])
                    },
                    BedPiece {
                        room: 0.7,
                        level: [0.2, 1.0],
                        ..p("stone/gneiss/broken", 0.7, [0.1, 0.3])
                    },
                ],
            ),
            bed(
                "Desert sandstone",
                7,
                0.6,
                14.0,
                vec![
                    BedPiece {
                        room: 0.9,
                        sunk: 0.18,
                        ..p("stone/sandstone", 0.35, [1.0, 2.8])
                    },
                    BedPiece {
                        room: 0.8,
                        ..p("stone/sandstone/broken", 0.45, [0.2, 0.8])
                    },
                ],
            ),
            bed(
                "River cobbles",
                8,
                0.25,
                5.0,
                vec![
                    BedPiece {
                        room: 0.85,
                        sunk: 0.25,
                        ..p("stone/basalt/round", 0.35, [0.35, 0.7])
                    },
                    BedPiece {
                        room: 0.8,
                        sunk: 0.25,
                        ..p("stone/granite/round", 0.6, [0.1, 0.3])
                    },
                    BedPiece {
                        room: 0.8,
                        sunk: 0.25,
                        ..p("stone/limestone/round", 0.6, [0.08, 0.2])
                    },
                ],
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IrScene;

    fn square() -> MarkShape {
        MarkShape::Area {
            points: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 6.0], [0.0, 6.0]],
        }
    }

    #[test]
    fn a_plan_is_saved_in_the_scene_and_undone() {
        let mut scene = IrScene::new("Bay");
        let id = NodeId::new(1, 1).unwrap();
        let mut plan = PlacePlan::default();
        plan.draw(square(), Some("Coral reef"));
        plan.insert_command(id, "Reef".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        assert_eq!(PlacePlan::from_node(&scene.nodes[&id]).unwrap(), plan);

        let mut wider = plan.clone();
        wider.marks[0].shape.widen(2.0);
        wider.touches.insert(
            "77".into(),
            Touch {
                gone: true,
                ..Touch::default()
            },
        );
        let change = wider.update_command(&scene.nodes[&id]).unwrap();
        change.apply(&mut scene).unwrap();
        assert_eq!(PlacePlan::from_node(&scene.nodes[&id]).unwrap(), wider);
        change.inverse().apply(&mut scene).unwrap();
        assert_eq!(PlacePlan::from_node(&scene.nodes[&id]).unwrap(), plan);
    }

    #[test]
    fn distance_is_right_inside_and_out() {
        let s = square();
        assert!((s.distance([5.0, 3.0]) + 3.0).abs() < 1.0e-5);
        assert!((s.distance([5.0, 8.0]) - 2.0).abs() < 1.0e-5);
        let l = MarkShape::Line {
            points: vec![[0.0, 0.0], [10.0, 0.0]],
            width: 4.0,
        };
        assert!((l.distance([5.0, 1.0]) + 1.0).abs() < 1.0e-5);
        assert!((l.distance([13.0, 4.0]) - 3.0).abs() < 1.0e-5);
    }

    #[test]
    fn widening_pushes_the_edge_out_whichever_way_it_was_drawn() {
        let mut s = square();
        s.widen(1.0);
        assert!(s.distance([5.0, 6.8]) < 0.0 && s.distance([5.0, -0.8]) < 0.0);
        let MarkShape::Area { mut points } = square() else {
            unreachable!()
        };
        points.reverse();
        let mut s = MarkShape::Area { points };
        s.widen(1.0);
        assert!(s.distance([5.0, 6.8]) < 0.0 && s.distance([-0.5, 3.0]) < 0.0);
    }

    #[test]
    fn plans_that_make_no_sense_are_refused() {
        PlacePlan::default().validate().unwrap();
        let bad = |f: &dyn Fn(&mut PlacePlan)| {
            let mut p = PlacePlan::default();
            p.draw(square(), Some("Coral reef"));
            f(&mut p);
            assert!(p.validate().is_err());
        };
        bad(&|p| p.marks[0].bed = Some("Nowhere".into()));
        bad(&|p| p.marks[0].amount = f32::NAN);
        bad(&|p| {
            p.marks[0].shape = MarkShape::Area {
                points: vec![[0.0; 2]; 2],
            }
        });
        bad(&|p| p.marks.push(p.marks[0].clone()));
        bad(&|p| p.beds[0].pieces[0].size = [2.0, 1.0]);
        bad(&|p| {
            p.singles.push(Single {
                id: 9,
                piece: "x".into(),
                at: [f32::NAN, 0.0],
                turn_deg: 0.0,
                size: 1.0,
                bed: None,
            })
        });
        assert!(PlacePlan::from_json("{\"version\":1,\"beds\":[],\"other\":3}").is_err());
    }
}
