// SPDX-License-Identifier: MPL-2.0
//! Authored road corridor shared by the scene editor and agent tools.

use crate::{EditorCommand, IrNode, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

mod bmx;
pub use bmx::BmxTrailProfile;

/// Serialized Causeway station-space paint rules for an authored carriageway.
pub const ROAD_MARKINGS_PROPERTY: &str = "road_family_markings";
pub const ROAD_CLASS: &str = "RoadCorridor";
pub const ROAD_SPEC_PROPERTY: &str = "road_spec";
pub const ROAD_TERRAIN_PROPERTY: &str = "road_terrain";
pub const ROAD_JUNCTION_PROPERTY: &str = "road_junction";
pub const ROAD_CROSSING_CLASS: &str = "RoadCrossing";
pub const ROAD_CROSSING_PROPERTY: &str = "road_crossing";
pub const ROAD_SURFACE_STATE_PROPERTY: &str = "road_surface_state";
pub const ROAD_NEPTUNE_STATE_PROPERTY: &str = "road_neptune_state";
pub const MAX_ROAD_POINTS: usize = 4096;
pub const MAX_ROAD_TERRAIN_SAMPLES: usize = 262_144;
pub const MAX_ROAD_SURFACE_STATE_BYTES: usize = 16 * 1024 * 1024;

pub(crate) fn validate_surface_checkpoint(value: &IrValue) -> Result<(), String> {
    match value {
        IrValue::String(state)
            if !state.is_empty() && state.len() <= MAX_ROAD_SURFACE_STATE_BYTES =>
        {
            Ok(())
        }
        _ => Err("road surface checkpoint must be a bounded serialized state".into()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadCrossingKind {
    Bridge { thickness_m: f32 },
    Ford,
}

/// Stable geometry and layer intent for one authored crossing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadCrossingSpec {
    pub start_m: [f32; 3],
    pub end_m: [f32; 3],
    pub half_width_m: f32,
    pub kind: RoadCrossingKind,
}

impl RoadCrossingSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self
            .start_m
            .iter()
            .chain(&self.end_m)
            .any(|v| !v.is_finite())
            || !self.half_width_m.is_finite()
            || self.half_width_m < 0.5
        {
            return Err(
                "a crossing requires finite endpoints and a half-width of at least 0.5 m".into(),
            );
        }
        let length = (self.end_m[0] - self.start_m[0]).hypot(self.end_m[2] - self.start_m[2]);
        if !length.is_finite() || length < 0.01 {
            return Err("crossing endpoints must be separated in XZ".into());
        }
        if let RoadCrossingKind::Bridge { thickness_m } = self.kind
            && (!thickness_m.is_finite() || thickness_m <= 0.0)
        {
            return Err("bridge deck thickness must be positive and finite".into());
        }
        Ok(())
    }

    pub fn to_value(&self) -> Result<IrValue, String> {
        self.validate()?;
        let mut fields = BTreeMap::from([
            ("start_m".into(), IrValue::Vec3(self.start_m)),
            ("end_m".into(), IrValue::Vec3(self.end_m)),
            (
                "half_width_m".into(),
                IrValue::F64(f64::from(self.half_width_m)),
            ),
        ]);
        let kind = match self.kind {
            RoadCrossingKind::Bridge { thickness_m } => {
                fields.insert("thickness_m".into(), IrValue::F64(f64::from(thickness_m)));
                "bridge"
            }
            RoadCrossingKind::Ford => "ford",
        };
        fields.insert("kind".into(), IrValue::String(kind.into()));
        Ok(IrValue::Map(fields))
    }

    pub fn from_node(node: &IrNode) -> Result<Self, String> {
        if node.class_name != ROAD_CROSSING_CLASS {
            return Err(format!("node {} is not a {ROAD_CROSSING_CLASS}", node.name));
        }
        Self::from_value(node.properties.get(ROAD_CROSSING_PROPERTY))
    }

    pub(crate) fn from_value(value: Option<&IrValue>) -> Result<Self, String> {
        let Some(IrValue::Map(fields)) = value else {
            return Err("road_crossing must be a map".into());
        };
        let vector = |key: &str| match fields.get(key) {
            Some(IrValue::Vec3(position)) => Ok(*position),
            _ => Err(format!("crossing {key} must be a Vec3")),
        };
        let scalar = |key: &str| {
            fields
                .get(key)
                .and_then(ir_number)
                .ok_or_else(|| format!("crossing {key} must be numeric"))
        };
        let kind = match fields.get("kind") {
            Some(IrValue::String(kind)) if kind == "bridge" => RoadCrossingKind::Bridge {
                thickness_m: scalar("thickness_m")?,
            },
            Some(IrValue::String(kind)) if kind == "ford" => RoadCrossingKind::Ford,
            _ => return Err("unknown crossing kind".into()),
        };
        let spec = Self {
            start_m: vector("start_m")?,
            end_m: vector("end_m")?,
            half_width_m: scalar("half_width_m")?,
            kind,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn insert_command(
        &self,
        id: NodeId,
        name: String,
        terrain: &RoadTerrain,
    ) -> Result<EditorCommand, String> {
        Ok(EditorCommand::InsertNode {
            node: IrNode {
                id,
                name,
                class_name: ROAD_CROSSING_CLASS.into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::from([
                    (ROAD_CROSSING_PROPERTY.into(), self.to_value()?),
                    (ROAD_TERRAIN_PROPERTY.into(), terrain.to_value()?),
                ]),
                groups: Vec::new(),
            },
        })
    }
}

/// An explicit at-grade attachment of a branch endpoint to a through road.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadTJunction {
    pub through: NodeId,
    pub position_xz_m: [f32; 2],
    pub pinned_height_m: f32,
}

impl RoadTJunction {
    pub fn validate(&self) -> Result<(), String> {
        if !self.pinned_height_m.is_finite() || self.position_xz_m.iter().any(|v| !v.is_finite()) {
            return Err("road junction requires a finite position and height".into());
        }
        Ok(())
    }

    pub fn to_value(&self) -> Result<IrValue, String> {
        self.validate()?;
        Ok(IrValue::Map(BTreeMap::from([
            (
                "through_index".into(),
                IrValue::I64(i64::from(self.through.index)),
            ),
            (
                "through_generation".into(),
                IrValue::I64(i64::from(self.through.generation.get())),
            ),
            ("position_xz_m".into(), IrValue::Vec2(self.position_xz_m)),
            (
                "pinned_height_m".into(),
                IrValue::F64(f64::from(self.pinned_height_m)),
            ),
        ])))
    }

    pub fn from_node(node: &IrNode) -> Result<Option<Self>, String> {
        node.properties
            .get(ROAD_JUNCTION_PROPERTY)
            .map(Self::from_value)
            .transpose()
    }

    pub(crate) fn from_value(value: &IrValue) -> Result<Self, String> {
        let IrValue::Map(properties) = value else {
            return Err("road_junction must be a map".into());
        };
        let integer = |name: &str| match properties.get(name) {
            Some(IrValue::I64(v)) => u32::try_from(*v).ok(),
            _ => None,
        };
        let index = integer("through_index").ok_or("invalid through road index")?;
        let generation = integer("through_generation").ok_or("invalid through road generation")?;
        let through = NodeId::new(index, generation).ok_or("invalid through road ID")?;
        let Some(IrValue::Vec2(position_xz_m)) = properties.get("position_xz_m").cloned() else {
            return Err("road junction position_xz_m must be a Vec2".into());
        };
        let pinned_height_m = properties
            .get("pinned_height_m")
            .and_then(ir_number)
            .ok_or("missing road junction pinned_height_m")?;
        let junction = Self {
            through,
            position_xz_m,
            pinned_height_m,
        };
        junction.validate()?;
        Ok(junction)
    }

    pub(crate) fn validate_attachment(
        &self,
        scene: &crate::IrScene,
        branch: NodeId,
    ) -> Result<(), String> {
        if branch == self.through {
            return Err("a road cannot join itself".into());
        }
        let through = scene
            .nodes
            .get(&self.through)
            .filter(|node| node.class_name == ROAD_CLASS)
            .ok_or("missing through road")?;
        if Self::from_node(through)?.is_some() {
            return Err("an attached branch cannot serve as a through road".into());
        }
        if scene.nodes.values().any(|node| {
            Self::from_node(node)
                .is_ok_and(|junction| junction.is_some_and(|j| j.through == branch))
        }) {
            return Err("detach the incoming branch before turning this road into a branch".into());
        }
        Ok(())
    }
}

/// Vertex-aligned base terrain for an independently playable corridor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadTerrain {
    pub width: u32,
    pub height: u32,
    pub origin_xz_m: [f32; 2],
    pub cell_size_m: f32,
    /// Row-major world height, with X varying fastest.
    pub heights_m: Vec<f32>,
}

impl RoadTerrain {
    pub fn bounds_max_xz_m(&self) -> [f32; 2] {
        [
            self.origin_xz_m[0] + self.width.saturating_sub(1) as f32 * self.cell_size_m,
            self.origin_xz_m[1] + self.height.saturating_sub(1) as f32 * self.cell_size_m,
        ]
    }

    pub fn overlaps_interior(&self, other: &Self) -> bool {
        let a_max = self.bounds_max_xz_m();
        let b_max = other.bounds_max_xz_m();
        (0..2).all(|axis| {
            self.origin_xz_m[axis] < b_max[axis] && other.origin_xz_m[axis] < a_max[axis]
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        let count = u64::from(self.width) * u64::from(self.height);
        if self.width < 2 || self.height < 2 || count > MAX_ROAD_TERRAIN_SAMPLES as u64 {
            return Err(format!(
                "road terrain must have at least 2×2 and at most {MAX_ROAD_TERRAIN_SAMPLES} samples"
            ));
        }
        if self.heights_m.len() as u64 != count {
            return Err(format!("road terrain expects {count} height samples"));
        }
        if !self.cell_size_m.is_finite()
            || self.cell_size_m <= 0.0
            || self.heights_m.iter().any(|height| !height.is_finite())
            || self.origin_xz_m.iter().any(|coord| !coord.is_finite())
        {
            return Err(
                "road terrain requires finite bounds, positive spacing, and finite heights".into(),
            );
        }
        for (origin, samples) in self.origin_xz_m.into_iter().zip([self.width, self.height]) {
            let first_step = origin + self.cell_size_m;
            let end = origin + (samples - 1) as f32 * self.cell_size_m;
            if first_step <= origin || !end.is_finite() || end - self.cell_size_m >= end {
                return Err("road terrain coordinates cannot represent the sample spacing".into());
            }
        }
        Ok(())
    }

    pub fn to_value(&self) -> Result<IrValue, String> {
        self.validate()?;
        Ok(IrValue::Map(BTreeMap::from([
            ("width".into(), IrValue::I64(i64::from(self.width))),
            ("height".into(), IrValue::I64(i64::from(self.height))),
            ("origin_xz_m".into(), IrValue::Vec2(self.origin_xz_m)),
            (
                "cell_size_m".into(),
                IrValue::F64(f64::from(self.cell_size_m)),
            ),
            (
                "heights_m".into(),
                IrValue::Array(
                    self.heights_m
                        .iter()
                        .map(|&h| IrValue::F64(f64::from(h)))
                        .collect(),
                ),
            ),
        ])))
    }

    pub fn from_node(node: &IrNode) -> Result<Option<Self>, String> {
        node.properties
            .get(ROAD_TERRAIN_PROPERTY)
            .map(Self::from_value)
            .transpose()
    }

    pub(crate) fn from_value(value: &IrValue) -> Result<Self, String> {
        let IrValue::Map(properties) = value else {
            return Err("road_terrain must be a map".into());
        };
        let dimension = |name: &str| match properties.get(name) {
            Some(IrValue::I64(value)) => {
                u32::try_from(*value).map_err(|_| "invalid terrain dimension")
            }
            _ => Err("missing terrain dimension"),
        };
        let Some(IrValue::Vec2(origin_xz_m)) = properties.get("origin_xz_m").cloned() else {
            return Err("road terrain origin_xz_m must be a Vec2".into());
        };
        let Some(IrValue::Array(heights)) = properties.get("heights_m") else {
            return Err("road terrain heights_m must be an array".into());
        };
        if heights.len() > MAX_ROAD_TERRAIN_SAMPLES {
            return Err("too many road terrain samples".into());
        }
        let terrain = Self {
            width: dimension("width")?,
            height: dimension("height")?,
            origin_xz_m,
            cell_size_m: properties
                .get("cell_size_m")
                .and_then(ir_number)
                .ok_or("missing terrain cell_size_m")?,
            heights_m: heights
                .iter()
                .map(|v| ir_number(v).ok_or("invalid road terrain height"))
                .collect::<Result<_, _>>()?,
        };
        terrain.validate()?;
        Ok(terrain)
    }
}

fn ir_number(value: &IrValue) -> Option<f32> {
    match value {
        IrValue::F64(number) => Some(*number as f32),
        IrValue::I64(number) => Some(*number as f32),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadMaterial {
    Dirt,
    Gravel,
    Cobblestone,
    CrackedConcrete,
    Asphalt,
}

impl RoadMaterial {
    pub const ALL: [Self; 5] = [
        Self::Dirt,
        Self::Gravel,
        Self::Cobblestone,
        Self::CrackedConcrete,
        Self::Asphalt,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dirt => "dirt",
            Self::Gravel => "gravel",
            Self::Cobblestone => "cobblestone",
            Self::CrackedConcrete => "cracked_concrete",
            Self::Asphalt => "asphalt",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadEdgeStyle {
    SoftVerge,
    RaisedBank,
    AngledDitch,
    Divider,
}

impl RoadEdgeStyle {
    pub const ALL: [Self; 4] = [
        Self::SoftVerge,
        Self::RaisedBank,
        Self::AngledDitch,
        Self::Divider,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SoftVerge => "soft_verge",
            Self::RaisedBank => "raised_bank",
            Self::AngledDitch => "angled_ditch",
            Self::Divider => "divider",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoadSpec {
    /// World-space XYZ points in metres. The terrain cook fits their XZ route.
    pub points_m: Vec<[f32; 3]>,
    pub material: RoadMaterial,
    /// Negative and positive sides of the signed road chart, in that order.
    pub edges: [RoadEdgeStyle; 2],
    pub half_width_m: f32,
    pub shoulder_m: f32,
    pub apron_m: f32,
    pub seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bmx: Option<BmxTrailProfile>,
}

impl Default for RoadSpec {
    fn default() -> Self {
        Self {
            points_m: Vec::new(),
            material: RoadMaterial::Gravel,
            edges: [RoadEdgeStyle::RaisedBank, RoadEdgeStyle::AngledDitch],
            half_width_m: 2.0,
            shoulder_m: 0.75,
            apron_m: 5.5,
            seed: 0,
            bmx: None,
        }
    }
}

impl RoadSpec {
    pub fn validate(&self) -> Result<(), String> {
        if let Some(bmx) = self.bmx {
            bmx.validate()?;
            if self.material != RoadMaterial::Dirt || self.half_width_m > 2.0 {
                return Err("BMX singletrack requires dirt and a half-width of at most 2 m".into());
            }
        }
        if !(2..=MAX_ROAD_POINTS).contains(&self.points_m.len()) {
            return Err(format!("road requires 2–{MAX_ROAD_POINTS} control points"));
        }
        if self
            .points_m
            .iter()
            .flatten()
            .any(|coord| !coord.is_finite())
        {
            return Err("road points must have finite world coordinates".into());
        }
        for pair in self.points_m.windows(2) {
            let [x0, _, z0] = pair[0];
            let [x1, _, z1] = pair[1];
            let distance = (x1 - x0).hypot(z1 - z0);
            if !distance.is_finite() || distance < 0.001 {
                return Err("adjacent road points must be at least 1 mm apart in XZ".into());
            }
        }
        if !self.half_width_m.is_finite()
            || self.half_width_m < 0.5
            || !self.shoulder_m.is_finite()
            || self.shoulder_m < 0.0
            || !self.apron_m.is_finite()
            || self.apron_m <= 0.0
            || !(self.half_width_m + self.shoulder_m + self.apron_m).is_finite()
        {
            return Err(
                "road half-width must be at least 0.5 m, apron must be positive, and shoulder must be nonnegative".into(),
            );
        }
        Ok(())
    }

    fn to_value(&self) -> IrValue {
        let string = |value: &str| IrValue::String(value.into());
        let scalar = |value: f32| IrValue::F64(f64::from(value));
        let mut values = BTreeMap::from([
            (
                "points_m".into(),
                IrValue::Array(self.points_m.iter().copied().map(IrValue::Vec3).collect()),
            ),
            ("material".into(), string(self.material.as_str())),
            (
                "edges".into(),
                IrValue::Array(
                    self.edges
                        .iter()
                        .map(|side| string(side.as_str()))
                        .collect(),
                ),
            ),
            ("half_width_m".into(), scalar(self.half_width_m)),
            ("shoulder_m".into(), scalar(self.shoulder_m)),
            ("apron_m".into(), scalar(self.apron_m)),
            ("seed".into(), IrValue::String(self.seed.to_string())),
        ]);
        if let Some(bmx) = self.bmx {
            values.insert(
                "bmx".into(),
                IrValue::Map(BTreeMap::from([
                    ("spacing_m".into(), scalar(bmx.spacing_m)),
                    ("roller_height_m".into(), scalar(bmx.roller_height_m)),
                    ("dip_depth_m".into(), scalar(bmx.dip_depth_m)),
                    ("berm_height_m".into(), scalar(bmx.berm_height_m)),
                ])),
            );
        }
        IrValue::Map(values)
    }

    pub(crate) fn from_value(value: Option<&IrValue>) -> Result<Self, String> {
        let Some(IrValue::Map(properties)) = value else {
            return Err("road_spec must be a map".into());
        };
        let scalar = |key: &str| match properties.get(key) {
            Some(IrValue::F64(number)) => Ok(*number as f32),
            Some(IrValue::I64(number)) => Ok(*number as f32),
            _ => Err(format!("road {key} must be a number")),
        };
        let Some(IrValue::Array(points)) = properties.get("points_m") else {
            return Err("road points_m must be a list of Vec3 points".into());
        };
        if !(2..=MAX_ROAD_POINTS).contains(&points.len()) {
            return Err(format!("road requires 2–{MAX_ROAD_POINTS} control points"));
        }
        let points_m = points
            .iter()
            .map(|point| match point {
                IrValue::Vec3(position) => Ok(*position),
                _ => Err("road points_m must be a list of Vec3 points"),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let Some(IrValue::String(material)) = properties.get("material") else {
            return Err("road material must be a string".into());
        };
        let material = RoadMaterial::ALL
            .into_iter()
            .find(|m| m.as_str() == material)
            .ok_or("unknown road material")?;
        let Some(IrValue::Array(edges)) = properties.get("edges") else {
            return Err("road edges must be a pair of edge styles".into());
        };
        let [IrValue::String(left), IrValue::String(right)] = edges.as_slice() else {
            return Err("road edges must be a pair of edge styles".into());
        };
        let edge = |name: &str| {
            RoadEdgeStyle::ALL
                .into_iter()
                .find(|side| side.as_str() == name)
                .ok_or("unknown road edge style")
        };
        let seed = match properties.get("seed") {
            Some(IrValue::String(value)) => {
                value.parse::<u64>().map_err(|_| "invalid road seed")?
            }
            Some(IrValue::I64(value)) => u64::try_from(*value).map_err(|_| "invalid road seed")?,
            _ => return Err("road seed must be an unsigned integer".into()),
        };
        let spec = Self {
            points_m,
            material,
            edges: [edge(left)?, edge(right)?],
            half_width_m: scalar("half_width_m")?,
            shoulder_m: scalar("shoulder_m")?,
            apron_m: scalar("apron_m")?,
            seed,
            bmx: match properties.get("bmx") {
                None => None,
                Some(IrValue::Map(profile)) => {
                    let number = |key| match profile.get(key) {
                        Some(IrValue::F64(value)) => Ok(*value as f32),
                        Some(IrValue::I64(value)) => Ok(*value as f32),
                        _ => Err(format!("road BMX {key} must be a number")),
                    };
                    Some(BmxTrailProfile {
                        spacing_m: number("spacing_m")?,
                        roller_height_m: number("roller_height_m")?,
                        dip_depth_m: number("dip_depth_m")?,
                        berm_height_m: number("berm_height_m")?,
                    })
                }
                _ => return Err("road BMX profile must be a map".into()),
            },
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn from_node(node: &IrNode) -> Result<Self, String> {
        if node.class_name != ROAD_CLASS {
            return Err(format!("node {} is not a {ROAD_CLASS}", node.name));
        }
        Self::from_value(node.properties.get(ROAD_SPEC_PROPERTY))
    }

    pub fn insert_command(
        &self,
        id: NodeId,
        name: String,
        parent: Option<NodeId>,
    ) -> Result<EditorCommand, String> {
        self.validate()?;
        Ok(EditorCommand::InsertNode {
            node: IrNode {
                id,
                name,
                class_name: ROAD_CLASS.into(),
                parent,
                instance_scene: None,
                properties: BTreeMap::from([(ROAD_SPEC_PROPERTY.into(), self.to_value())]),
                groups: Vec::new(),
            },
        })
    }

    pub fn update_command(&self, node: &IrNode) -> Result<EditorCommand, String> {
        self.validate()?;
        Self::from_node(node)?;
        Ok(EditorCommand::SetProperty {
            node_id: node.id,
            key: ROAD_SPEC_PROPERTY.into(),
            old_value: node.properties.get(ROAD_SPEC_PROPERTY).cloned(),
            new_value: Some(self.to_value()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IrScene;

    #[test]
    fn road_roundtrips_with_full_seed_and_undo() {
        let mut scene = IrScene::new("Wooded approach");
        let id = NodeId::new(7, 1).unwrap();
        let spec = RoadSpec {
            points_m: vec![[1.0, 4.25, 2.0], [11.0, 5.0, 4.0], [14.0, 4.0, 8.0]],
            seed: u64::MAX,
            ..RoadSpec::default()
        };
        spec.insert_command(id, "Logging road".into(), None)
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        let contents = scene.to_fscn_string();
        let mut restored = IrScene::from_fscn_str(&contents).unwrap();
        assert_eq!(RoadSpec::from_node(&restored.nodes[&id]).unwrap(), spec);
        let changed = RoadSpec {
            shoulder_m: 0.25,
            ..spec
        };
        let command = changed.update_command(&restored.nodes[&id]).unwrap();
        command.apply(&mut restored).unwrap();
        assert_eq!(RoadSpec::from_node(&restored.nodes[&id]).unwrap(), changed);
        command.inverse().apply(&mut restored).unwrap();
        assert_eq!(restored.to_fscn_string(), contents);
    }

    #[test]
    fn rejects_invalid_road_property_before_mutating() {
        let mut scene = IrScene::new("Approach");
        let id = NodeId::new(1, 1).unwrap();
        let spec = RoadSpec {
            points_m: vec![[0.0; 3], [5.0, 0.0, 0.0]],
            ..RoadSpec::default()
        };
        spec.insert_command(id, "Road".into(), None)
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        let node = &scene.nodes[&id];
        let command = EditorCommand::SetProperty {
            node_id: id,
            key: ROAD_SPEC_PROPERTY.into(),
            old_value: node.properties.get(ROAD_SPEC_PROPERTY).cloned(),
            new_value: Some(IrValue::Nil),
        };
        assert!(command.apply(&mut scene).is_err());
        assert_eq!(RoadSpec::from_node(&scene.nodes[&id]).unwrap(), spec);
        assert!(
            RoadSpec {
                points_m: vec![[0.0; 3], [0.0, 5.0, 0.0]],
                ..spec
            }
            .validate()
            .is_err()
        );
    }
}
