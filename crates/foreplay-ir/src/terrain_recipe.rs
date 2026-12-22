// SPDX-License-Identifier: MPL-2.0
//! Authored feature recipes and their atomically accepted local terrain.

use crate::{
    EditorCommand, IrNode, IrValue, NodeId,
    road::RoadTerrain,
    rock_recipe::{RockOutput, RockRecipe, RockRecipeBinding},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const TERRAIN_RECIPE_CLASS: &str = "TerrainRecipe";
pub const TERRAIN_RECIPE_PROPERTY: &str = "terrain_recipe_binding";
pub const ROCK_TERRAIN_GEOLOGY_PROPERTY: &str = "rockforge_geology";
pub const ROCK_TERRAIN_CAVES_PROPERTY: &str = "rockforge_caves";
pub const MAX_TERRAIN_ROCK_CAVES: usize = 16;
pub const TERRAIN_RECIPE_VERSION: u32 = 1;
pub const MAX_TERRAIN_FEATURES: usize = 32;
pub const MAX_TERRAIN_BRUSH_STROKES: usize = 512;

/// A compact-support elevation stroke in world metres. Negative strength carves.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainBrushStroke {
    pub center_xz_m: [f32; 2],
    pub radius_m: f32,
    pub strength_m: f32,
}

/// Accepted RockForge passages on a terrain tile, keyed by the authoring node.
/// Stored floor waypoints are in the tile's world coordinate frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TerrainRockCaveBindings {
    pub caves: BTreeMap<NodeId, RockRecipe>,
}

impl TerrainRockCaveBindings {
    pub fn from_node(node: &IrNode) -> Result<Self, String> {
        if node.class_name != TERRAIN_RECIPE_CLASS {
            return Err("expected a TerrainRecipe node for RockForge passages".into());
        }
        node.properties
            .get(ROCK_TERRAIN_CAVES_PROPERTY)
            .map(Self::from_value)
            .transpose()
            .map(Option::unwrap_or_default)
    }

    pub fn from_value(value: &IrValue) -> Result<Self, String> {
        let IrValue::Map(entries) = value else {
            return Err("terrain RockForge passages must be a source-node map".into());
        };
        if entries.len() > MAX_TERRAIN_ROCK_CAVES {
            return Err(format!(
                "a terrain tile supports at most {MAX_TERRAIN_ROCK_CAVES} cave bindings"
            ));
        }
        let caves = entries
            .iter()
            .map(|(key, value)| {
                let (index, generation) =
                    key.split_once(':').ok_or("invalid RockForge source ID")?;
                let id = index
                    .parse::<u32>()
                    .ok()
                    .zip(generation.parse::<u32>().ok())
                    .and_then(|(index, generation)| NodeId::new(index, generation))
                    .filter(|id| Self::source_key(*id) == *key)
                    .ok_or("invalid RockForge source ID")?;
                let recipe = RockRecipeBinding::from_value(value)?.recipe;
                Self::validate_recipe(&recipe)?;
                Ok((id, recipe))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { caves })
    }

    pub fn to_value(&self) -> Result<Option<IrValue>, String> {
        if self.caves.len() > MAX_TERRAIN_ROCK_CAVES {
            return Err(format!(
                "a terrain tile supports at most {MAX_TERRAIN_ROCK_CAVES} cave bindings"
            ));
        }
        if self.caves.is_empty() {
            return Ok(None);
        }
        let entries = self
            .caves
            .iter()
            .map(|(&id, recipe)| {
                Self::validate_recipe(recipe)?;
                let binding = RockRecipeBinding {
                    recipe: recipe.clone(),
                };
                Ok((Self::source_key(id), binding.to_value()?))
            })
            .collect::<Result<_, String>>()?;
        Ok(Some(IrValue::Map(entries)))
    }

    pub fn update_command(&self, node: &IrNode) -> Result<EditorCommand, String> {
        Self::from_node(node)?;
        Ok(EditorCommand::SetProperty {
            node_id: node.id,
            key: ROCK_TERRAIN_CAVES_PROPERTY.into(),
            old_value: node.properties.get(ROCK_TERRAIN_CAVES_PROPERTY).cloned(),
            new_value: self.to_value()?,
        })
    }

    #[must_use]
    pub fn contains_source(node: &IrNode, source: NodeId) -> bool {
        node.class_name == TERRAIN_RECIPE_CLASS
            && matches!(
                node.properties.get(ROCK_TERRAIN_CAVES_PROPERTY),
                Some(IrValue::Map(entries)) if entries.contains_key(&Self::source_key(source))
            )
    }

    fn source_key(id: NodeId) -> String {
        format!("{}:{}", id.index, id.generation)
    }

    fn validate_recipe(recipe: &RockRecipe) -> Result<(), String> {
        if !matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel)
            || recipe.passages.is_empty()
        {
            return Err(
                "terrain cave bindings require a cave or tunnel with explicit floor waypoints"
                    .into(),
            );
        }
        recipe.validate()
    }
}

/// Surface relief presets at world scale. Road profiles and structural pads are authored separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroundProfile {
    Meadow,
    Forest,
    Desert,
    MaintainedGrade,
}

impl GroundProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Meadow => "meadow",
            Self::Forest => "forest",
            Self::Desert => "desert",
            Self::MaintainedGrade => "maintained_grade",
        }
    }

    fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "meadow" => Ok(Self::Meadow),
            "forest" => Ok(Self::Forest),
            "desert" => Ok(Self::Desert),
            "maintained_grade" => Ok(Self::MaintainedGrade),
            _ => Err(format!("unknown terrain ground profile {name}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TerrainFeature {
    Ridge {
        id: String,
        points_m: Vec<[f32; 3]>,
        half_width_m: f32,
        height_m: f32,
    },
    Stream {
        id: String,
        points_m: Vec<[f32; 3]>,
        half_width_m: f32,
        depth_m: f32,
        outlet_id: String,
    },
    RockBreak {
        id: String,
        points_m: Vec<[f32; 3]>,
        half_width_m: f32,
        height_m: f32,
    },
    ProtectedPad {
        id: String,
        center_xz_m: [f32; 2],
        radius_m: f32,
        elevation_m: f32,
    },
    ProtectedCorridor {
        id: String,
        points_xz_m: Vec<[f32; 2]>,
        radius_m: f32,
    },
    WeatheredHillside {
        id: String,
        channel_depth_m: f32,
        channel_area_m2: f32,
        terrace_rise_m: f32,
        terrace_strength: f32,
        rock_relief_m: f32,
        #[serde(default)]
        drainage_probes_xz_m: Vec<[f32; 2]>,
    },
    NaturalizedGround {
        id: String,
        profile: GroundProfile,
        /// Multiplier for the metre-valued process presets, in (0, 1].
        strength: f32,
        /// Desert transport direction, measured from +X toward +Z.
        #[serde(default)]
        wind_direction_deg: f32,
        #[serde(default)]
        drainage_probes_xz_m: Vec<[f32; 2]>,
    },
    GroundSculpt {
        id: String,
        strokes: Vec<TerrainBrushStroke>,
    },
}

impl TerrainFeature {
    pub fn id(&self) -> &str {
        match self {
            Self::Ridge { id, .. }
            | Self::Stream { id, .. }
            | Self::RockBreak { id, .. }
            | Self::ProtectedPad { id, .. }
            | Self::ProtectedCorridor { id, .. }
            | Self::WeatheredHillside { id, .. }
            | Self::NaturalizedGround { id, .. }
            | Self::GroundSculpt { id, .. } => id,
        }
    }

    pub fn drainage_probes(&self) -> &[[f32; 2]] {
        match self {
            Self::WeatheredHillside {
                drainage_probes_xz_m,
                ..
            }
            | Self::NaturalizedGround {
                drainage_probes_xz_m,
                ..
            } => drainage_probes_xz_m,
            _ => &[],
        }
    }

    /// Whether this feature reserves its surface at world XZ, with extra clearance in metres.
    pub fn protects_surface(&self, xz_m: [f32; 2], clearance_m: f32) -> bool {
        let [x, z] = xz_m.map(f64::from);
        let distance_sq =
            |[px, pz]: [f32; 2]| (x - f64::from(px)).powi(2) + (z - f64::from(pz)).powi(2);
        match self {
            Self::ProtectedPad {
                center_xz_m,
                radius_m,
                ..
            } => distance_sq(*center_xz_m) <= f64::from(radius_m + clearance_m).powi(2),
            Self::ProtectedCorridor {
                points_xz_m,
                radius_m,
                ..
            } => {
                let radius_sq = f64::from(radius_m + clearance_m).powi(2);
                points_xz_m.windows(2).any(|pair| {
                    let [ax, az] = pair[0].map(f64::from);
                    let [bx, bz] = pair[1].map(f64::from);
                    let [dx, dz] = [bx - ax, bz - az];
                    let length_sq = dx * dx + dz * dz;
                    let along = if length_sq > 0.0 {
                        (((x - ax) * dx + (z - az) * dz) / length_sq).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (x - (ax + dx * along)).powi(2) + (z - (az + dz * along)).powi(2) <= radius_sq
                })
            }
            _ => false,
        }
    }

    fn points_and_radius(&self) -> Option<(&[[f32; 3]], f32)> {
        match self {
            Self::Ridge {
                points_m,
                half_width_m,
                ..
            }
            | Self::Stream {
                points_m,
                half_width_m,
                ..
            }
            | Self::RockBreak {
                points_m,
                half_width_m,
                ..
            } => Some((points_m, *half_width_m)),
            Self::ProtectedPad { .. }
            | Self::ProtectedCorridor { .. }
            | Self::WeatheredHillside { .. }
            | Self::NaturalizedGround { .. }
            | Self::GroundSculpt { .. } => None,
        }
    }

    fn to_value(&self) -> IrValue {
        let scalar = |x: f32| IrValue::F64(f64::from(x));
        let mut fields = BTreeMap::from([("id".into(), IrValue::String(self.id().into()))]);
        if let Some((points, width)) = self.points_and_radius() {
            fields.insert(
                "points_m".into(),
                IrValue::Array(points.iter().copied().map(IrValue::Vec3).collect()),
            );
            fields.insert("half_width_m".into(), scalar(width));
        }
        let kind = match self {
            Self::Ridge { height_m, .. } => {
                fields.insert("height_m".into(), scalar(*height_m));
                "ridge"
            }
            Self::Stream {
                depth_m, outlet_id, ..
            } => {
                fields.insert("depth_m".into(), scalar(*depth_m));
                fields.insert("outlet_id".into(), IrValue::String(outlet_id.clone()));
                "stream"
            }
            Self::RockBreak { height_m, .. } => {
                fields.insert("height_m".into(), scalar(*height_m));
                "rock_break"
            }
            Self::ProtectedPad {
                center_xz_m,
                radius_m,
                elevation_m,
                ..
            } => {
                fields.insert("center_xz_m".into(), IrValue::Vec2(*center_xz_m));
                fields.insert("radius_m".into(), scalar(*radius_m));
                fields.insert("elevation_m".into(), scalar(*elevation_m));
                "protected_pad"
            }
            Self::ProtectedCorridor {
                points_xz_m,
                radius_m,
                ..
            } => {
                fields.insert("points_xz_m".into(), points_value(points_xz_m));
                fields.insert("radius_m".into(), scalar(*radius_m));
                "protected_corridor"
            }
            Self::WeatheredHillside {
                channel_depth_m,
                channel_area_m2,
                terrace_rise_m,
                terrace_strength,
                rock_relief_m,
                drainage_probes_xz_m,
                ..
            } => {
                fields.insert("channel_depth_m".into(), scalar(*channel_depth_m));
                fields.insert("channel_area_m2".into(), scalar(*channel_area_m2));
                fields.insert("terrace_rise_m".into(), scalar(*terrace_rise_m));
                fields.insert("terrace_strength".into(), scalar(*terrace_strength));
                fields.insert("rock_relief_m".into(), scalar(*rock_relief_m));
                fields.insert(
                    "drainage_probes_xz_m".into(),
                    points_value(drainage_probes_xz_m),
                );
                "weathered_hillside"
            }
            Self::NaturalizedGround {
                profile,
                strength,
                wind_direction_deg,
                drainage_probes_xz_m,
                ..
            } => {
                fields.insert("profile".into(), IrValue::String(profile.as_str().into()));
                fields.insert("strength".into(), scalar(*strength));
                fields.insert("wind_direction_deg".into(), scalar(*wind_direction_deg));
                fields.insert(
                    "drainage_probes_xz_m".into(),
                    points_value(drainage_probes_xz_m),
                );
                "naturalized_ground"
            }
            Self::GroundSculpt { strokes, .. } => {
                fields.insert(
                    "strokes".into(),
                    IrValue::Array(
                        strokes
                            .iter()
                            .map(|stroke| {
                                IrValue::Map(BTreeMap::from([
                                    ("center_xz_m".into(), IrValue::Vec2(stroke.center_xz_m)),
                                    ("radius_m".into(), scalar(stroke.radius_m)),
                                    ("strength_m".into(), scalar(stroke.strength_m)),
                                ]))
                            })
                            .collect(),
                    ),
                );
                "ground_sculpt"
            }
        };
        fields.insert("kind".into(), IrValue::String(kind.into()));
        IrValue::Map(fields)
    }

    fn from_value(value: &IrValue) -> Result<Self, String> {
        let fields = as_map(value)?;
        let id = string(fields, "id")?.to_owned();
        match string(fields, "kind")? {
            "protected_pad" => {
                let Some(IrValue::Vec2(center_xz_m)) = fields.get("center_xz_m") else {
                    return Err("protected pad requires center_xz_m".into());
                };
                Ok(Self::ProtectedPad {
                    id,
                    center_xz_m: *center_xz_m,
                    radius_m: number(fields, "radius_m")?,
                    elevation_m: number(fields, "elevation_m")?,
                })
            }
            "protected_corridor" => Ok(Self::ProtectedCorridor {
                id,
                points_xz_m: parse_points(fields, "points_xz_m", 128)?,
                radius_m: number(fields, "radius_m")?,
            }),
            "weathered_hillside" => Ok(Self::WeatheredHillside {
                id,
                channel_depth_m: number(fields, "channel_depth_m")?,
                channel_area_m2: number(fields, "channel_area_m2")?,
                terrace_rise_m: number(fields, "terrace_rise_m")?,
                terrace_strength: number(fields, "terrace_strength")?,
                rock_relief_m: number(fields, "rock_relief_m")?,
                drainage_probes_xz_m: parse_points(fields, "drainage_probes_xz_m", 16)?,
            }),
            "naturalized_ground" => Ok(Self::NaturalizedGround {
                id,
                profile: GroundProfile::from_name(string(fields, "profile")?)?,
                strength: number(fields, "strength")?,
                wind_direction_deg: number(fields, "wind_direction_deg")?,
                drainage_probes_xz_m: parse_points(fields, "drainage_probes_xz_m", 16)?,
            }),
            "ground_sculpt" => Ok(Self::GroundSculpt {
                id,
                strokes: array(fields, "strokes", MAX_TERRAIN_BRUSH_STROKES)?
                    .iter()
                    .map(|value| {
                        let stroke = as_map(value)?;
                        let Some(IrValue::Vec2(center_xz_m)) = stroke.get("center_xz_m") else {
                            return Err("terrain brush stroke requires center_xz_m".into());
                        };
                        Ok(TerrainBrushStroke {
                            center_xz_m: *center_xz_m,
                            radius_m: number(stroke, "radius_m")?,
                            strength_m: number(stroke, "strength_m")?,
                        })
                    })
                    .collect::<Result<_, String>>()?,
            }),
            kind @ ("ridge" | "stream" | "rock_break") => {
                let points_m = array(fields, "points_m", 128)?
                    .iter()
                    .map(|value| match value {
                        IrValue::Vec3(point) => Ok(*point),
                        _ => Err("terrain stroke point requires a Vec3"),
                    })
                    .collect::<Result<_, _>>()?;
                let half_width_m = number(fields, "half_width_m")?;
                match kind {
                    "ridge" => Ok(Self::Ridge {
                        id,
                        points_m,
                        half_width_m,
                        height_m: number(fields, "height_m")?,
                    }),
                    "rock_break" => Ok(Self::RockBreak {
                        id,
                        points_m,
                        half_width_m,
                        height_m: number(fields, "height_m")?,
                    }),
                    _ => Ok(Self::Stream {
                        id,
                        points_m,
                        half_width_m,
                        depth_m: number(fields, "depth_m")?,
                        outlet_id: string(fields, "outlet_id")?.to_owned(),
                    }),
                }
            }
            _ => Err("unknown terrain feature kind".into()),
        }
    }
}

fn points_value(points: &[[f32; 2]]) -> IrValue {
    IrValue::Array(points.iter().copied().map(IrValue::Vec2).collect())
}

fn parse_points(
    fields: &BTreeMap<String, IrValue>,
    key: &str,
    limit: usize,
) -> Result<Vec<[f32; 2]>, String> {
    array(fields, key, limit)?
        .iter()
        .map(|value| match value {
            IrValue::Vec2(point) => Ok(*point),
            _ => Err(format!("{key} requires Vec2 points")),
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TerrainRecipe {
    pub version: u32,
    pub seed: u64,
    pub features: Vec<TerrainFeature>,
    /// Empty uses the whole tile. A supplied open polygon bounds the editable area.
    pub footprint_xz_m: Vec<[f32; 2]>,
    pub max_delta_m: f32,
    pub max_added_grade: f32,
}

impl Default for TerrainRecipe {
    fn default() -> Self {
        Self {
            version: TERRAIN_RECIPE_VERSION,
            seed: 0,
            features: Vec::new(),
            footprint_xz_m: Vec::new(),
            max_delta_m: 12.0,
            max_added_grade: 1.25,
        }
    }
}

impl TerrainRecipe {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != TERRAIN_RECIPE_VERSION
            || !(1..=MAX_TERRAIN_FEATURES).contains(&self.features.len())
        {
            return Err(format!(
                "terrain recipe version {TERRAIN_RECIPE_VERSION} requires 1–{MAX_TERRAIN_FEATURES} features"
            ));
        }
        if !(0.01..=256.0).contains(&self.max_delta_m)
            || !(0.01..=12.0).contains(&self.max_added_grade)
        {
            return Err(
                "terrain change and added-grade budgets must be finite and positive".into(),
            );
        }
        if !self.footprint_xz_m.is_empty() {
            if !(3..=64).contains(&self.footprint_xz_m.len())
                || self
                    .footprint_xz_m
                    .iter()
                    .flatten()
                    .any(|coord| !coord.is_finite())
            {
                return Err("the editable footprint requires 3–64 finite points".into());
            }
            let points = &self.footprint_xz_m;
            let edges = points
                .iter()
                .copied()
                .zip(points.iter().copied().cycle().skip(1));
            let area: f64 = edges
                .map(|(a, b)| f64::from(a[0]) * f64::from(b[1]) - f64::from(a[1]) * f64::from(b[0]))
                .sum();
            if area.abs() <= 1.0e-6
                || points
                    .iter()
                    .enumerate()
                    .any(|(i, p)| points[..i].contains(p))
                || footprint_crosses(points)
            {
                return Err(
                    "terrain footprint must be a non-degenerate polygon with unique vertices"
                        .into(),
                );
            }
        }
        let mut ids = BTreeSet::new();
        let mut weathering = false;
        let mut naturalized = false;
        let mut sculpted = false;
        let mut protected_segments = 0;
        for feature in &self.features {
            if !valid_id(feature.id()) || !ids.insert(feature.id()) {
                return Err("feature IDs must be unique ASCII names, 1–64 characters".into());
            }
            if let Some((points, radius)) = feature.points_and_radius() {
                if !(0.1..=1000.0).contains(&radius)
                    || !(2..=128).contains(&points.len())
                    || points.iter().flatten().any(|coord| !coord.is_finite())
                    || points
                        .windows(2)
                        .any(|p| p[0][0] == p[1][0] && p[0][2] == p[1][2])
                {
                    return Err(format!("invalid width or centerline for {}", feature.id()));
                }
            }
            match feature {
                TerrainFeature::Ridge { height_m, .. }
                | TerrainFeature::RockBreak { height_m, .. } => {
                    if !(0.01..=256.0).contains(height_m) {
                        return Err(format!("invalid relief for {}", feature.id()));
                    }
                }
                TerrainFeature::Stream {
                    points_m,
                    depth_m,
                    outlet_id,
                    ..
                } => {
                    if !(0.01..=64.0).contains(depth_m)
                        || !valid_id(outlet_id)
                        || !ids.insert(outlet_id)
                        || points_m.windows(2).any(|p| p[1][1] >= p[0][1])
                    {
                        return Err(format!(
                            "stream {} requires a descending invert, positive depth, and unique named outlet",
                            feature.id()
                        ));
                    }
                }
                TerrainFeature::ProtectedPad {
                    center_xz_m,
                    radius_m,
                    elevation_m,
                    ..
                } => {
                    if !center_xz_m.iter().all(|c| c.is_finite())
                        || !(0.1..=1000.0).contains(radius_m)
                        || !elevation_m.is_finite()
                    {
                        return Err(format!("invalid protected pad {}", feature.id()));
                    }
                }
                TerrainFeature::ProtectedCorridor {
                    points_xz_m,
                    radius_m,
                    ..
                } => {
                    if !(2..=128).contains(&points_xz_m.len())
                        || points_xz_m.iter().flatten().any(|coord| !coord.is_finite())
                        || points_xz_m.windows(2).any(|pair| pair[0] == pair[1])
                        || !(0.1..=1000.0).contains(radius_m)
                    {
                        return Err(format!("invalid protected corridor {}", feature.id()));
                    }
                    protected_segments += points_xz_m.len() - 1;
                    if protected_segments > 256 {
                        return Err(
                            "terrain protection is limited to 256 corridor segments per tile"
                                .into(),
                        );
                    }
                }
                TerrainFeature::WeatheredHillside {
                    channel_depth_m,
                    channel_area_m2,
                    terrace_rise_m,
                    terrace_strength,
                    rock_relief_m,
                    ..
                } => {
                    if weathering
                        || !(0.0..=32.0).contains(channel_depth_m)
                        || !(1.0..=1_000_000.0).contains(channel_area_m2)
                        || !(0.1..=64.0).contains(terrace_rise_m)
                        || !(0.0..=1.0).contains(terrace_strength)
                        || !(0.0..=8.0).contains(rock_relief_m)
                    {
                        return Err(format!(
                            "invalid or repeated hillside weathering {}",
                            feature.id()
                        ));
                    }
                    weathering = true;
                }
                TerrainFeature::NaturalizedGround {
                    strength,
                    wind_direction_deg,
                    ..
                } => {
                    if naturalized
                        || !(0.0 < *strength && *strength <= 1.0)
                        || !(0.0..360.0).contains(wind_direction_deg)
                    {
                        return Err(format!(
                            "invalid or repeated ground naturalization {}",
                            feature.id()
                        ));
                    }
                    naturalized = true;
                }
                TerrainFeature::GroundSculpt { strokes, .. } => {
                    if sculpted
                        || !(1..=MAX_TERRAIN_BRUSH_STROKES).contains(&strokes.len())
                        || strokes.iter().any(|stroke| {
                            stroke.center_xz_m.iter().any(|coord| !coord.is_finite())
                                || !(0.1..=96.0).contains(&stroke.radius_m)
                                || !(0.0001..=16.0).contains(&stroke.strength_m.abs())
                        })
                    {
                        return Err(format!(
                            "invalid or repeated terrain brush history {}",
                            feature.id()
                        ));
                    }
                    sculpted = true;
                }
            }
            let probes = feature.drainage_probes();
            if probes.len() > 16 || probes.iter().flatten().any(|coord| !coord.is_finite()) {
                return Err(format!("invalid drainage probes for {}", feature.id()));
            }
        }
        Ok(())
    }

    pub fn validate_on(&self, terrain: &RoadTerrain) -> Result<(), String> {
        self.validate()?;
        terrain.validate()?;
        if terrain.width < 3 || terrain.height < 3 {
            return Err("a terrain recipe requires at least three source samples per axis".into());
        }
        let min = terrain.origin_xz_m;
        let max = terrain.bounds_max_xz_m();
        let inside = |p: [f32; 2], pad: f32| {
            (0..2).all(|ax| p[ax] - pad >= min[ax] && p[ax] + pad <= max[ax])
        };
        if self.footprint_xz_m.iter().any(|p| !inside(*p, 0.0)) {
            return Err("editable footprint extends outside the terrain tile".into());
        }
        for feature in &self.features {
            let fits = match feature {
                TerrainFeature::ProtectedPad {
                    center_xz_m,
                    radius_m,
                    ..
                } => inside(*center_xz_m, *radius_m),
                TerrainFeature::ProtectedCorridor {
                    points_xz_m,
                    radius_m,
                    ..
                } => points_xz_m.iter().all(|p| inside(*p, *radius_m)),
                TerrainFeature::WeatheredHillside {
                    drainage_probes_xz_m,
                    terrace_rise_m,
                    terrace_strength,
                    ..
                } => {
                    if *terrace_strength > 0.0 && *terrace_rise_m < terrain.cell_size_m * 0.25 {
                        return Err(
                            "hillside terraces need a rise of at least one quarter grid spacing"
                                .into(),
                        );
                    }
                    drainage_probes_xz_m.iter().all(|p| inside(*p, 0.0))
                }
                TerrainFeature::NaturalizedGround {
                    drainage_probes_xz_m,
                    ..
                } => drainage_probes_xz_m.iter().all(|p| inside(*p, 0.0)),
                TerrainFeature::GroundSculpt { strokes, .. } => {
                    stages_fit(terrain, strokes)
                        && strokes.iter().all(|stroke| inside(stroke.center_xz_m, 0.0))
                }
                _ => feature.points_and_radius().is_some_and(|(points, radius)| {
                    points.iter().all(|p| inside([p[0], p[2]], radius))
                }),
            };
            if !fits {
                return Err(format!(
                    "feature {} extends outside the terrain tile",
                    feature.id()
                ));
            }
        }
        Ok(())
    }

    fn to_value(&self) -> IrValue {
        IrValue::Map(BTreeMap::from([
            ("version".into(), IrValue::I64(i64::from(self.version))),
            ("seed".into(), IrValue::String(self.seed.to_string())),
            (
                "features".into(),
                IrValue::Array(self.features.iter().map(TerrainFeature::to_value).collect()),
            ),
            (
                "footprint_xz_m".into(),
                IrValue::Array(
                    self.footprint_xz_m
                        .iter()
                        .copied()
                        .map(IrValue::Vec2)
                        .collect(),
                ),
            ),
            (
                "max_delta_m".into(),
                IrValue::F64(f64::from(self.max_delta_m)),
            ),
            (
                "max_added_grade".into(),
                IrValue::F64(f64::from(self.max_added_grade)),
            ),
        ]))
    }

    fn from_value(value: &IrValue) -> Result<Self, String> {
        let fields = as_map(value)?;
        let version = match fields.get("version") {
            Some(IrValue::I64(version)) => {
                u32::try_from(*version).map_err(|_| "invalid terrain recipe version")?
            }
            _ => return Err("missing terrain recipe version".into()),
        };
        Ok(Self {
            version,
            seed: string(fields, "seed")?
                .parse()
                .map_err(|_| "invalid terrain recipe seed")?,
            features: array(fields, "features", MAX_TERRAIN_FEATURES)?
                .iter()
                .map(TerrainFeature::from_value)
                .collect::<Result<_, _>>()?,
            footprint_xz_m: array(fields, "footprint_xz_m", 64)?
                .iter()
                .map(|value| match value {
                    IrValue::Vec2(point) => Ok(*point),
                    _ => Err("terrain footprint requires Vec2 vertices"),
                })
                .collect::<Result<_, _>>()?,
            max_delta_m: number(fields, "max_delta_m")?,
            max_added_grade: number(fields, "max_added_grade")?,
        })
    }
}

fn stages_fit(terrain: &RoadTerrain, strokes: &[TerrainBrushStroke]) -> bool {
    // Upper bound on total patch work, including the one-ring drainage reads.
    strokes
        .iter()
        .map(|stroke| {
            let side = (2.0 * stroke.radius_m / terrain.cell_size_m).ceil() + 5.0;
            side.min(terrain.width as f32) * side.min(terrain.height as f32)
        })
        .sum::<f32>()
        <= 8_000_000.0
}

/// Keep the immutable source, feature recipe and accepted sampled terrain as one replaceable value.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainRecipeBinding {
    pub recipe: TerrainRecipe,
    pub source: RoadTerrain,
    /// Optional pre-aligned, row-major elevation proposal in metres.
    pub residual_m: Option<Vec<f32>>,
    pub terrain: RoadTerrain,
}

impl TerrainRecipeBinding {
    pub fn validate(&self) -> Result<(), String> {
        self.recipe.validate_on(&self.source)?;
        self.terrain.validate()?;
        if self.residual_m.as_ref().is_some_and(|residual| {
            residual.len() != self.source.heights_m.len() || residual.iter().any(|v| !v.is_finite())
        }) {
            return Err(
                "terrain residual must contain one finite metre value per source sample".into(),
            );
        }
        if self.source.width != self.terrain.width
            || self.source.height != self.terrain.height
            || self.source.origin_xz_m != self.terrain.origin_xz_m
            || self.source.cell_size_m != self.terrain.cell_size_m
        {
            return Err("accepted terrain must use the source terrain grid".into());
        }
        let width = self.source.width as usize;
        let height = self.source.height as usize;
        let pins: Vec<_> = self
            .recipe
            .features
            .iter()
            .filter(|feature| {
                matches!(
                    feature,
                    TerrainFeature::ProtectedPad { .. } | TerrainFeature::ProtectedCorridor { .. }
                )
            })
            .collect();
        for (index, (&before, &after)) in self
            .source
            .heights_m
            .iter()
            .zip(&self.terrain.heights_m)
            .enumerate()
        {
            if before.to_bits() == after.to_bits() {
                continue;
            }
            let x = index % width;
            let z = index / width;
            if x == 0 || z == 0 || x == width - 1 || z == height - 1 {
                return Err("accepted terrain changed a fixed boundary sample".into());
            }
            if (f64::from(after) - f64::from(before)).abs()
                > f64::from(self.recipe.max_delta_m) + 0.001
            {
                return Err("accepted terrain exceeds its displacement budget".into());
            }
            let [bx, bz] = self.source.origin_xz_m;
            let wx = bx + x as f32 * self.source.cell_size_m;
            let wz = bz + z as f32 * self.source.cell_size_m;
            if pins.iter().any(|pin| pin.protects_surface([wx, wz], 0.0)) {
                return Err("accepted terrain changed a protected surface sample".into());
            }
        }
        Ok(())
    }

    pub fn to_value(&self) -> Result<IrValue, String> {
        self.validate()?;
        let mut fields = BTreeMap::from([
            ("recipe".into(), self.recipe.to_value()),
            ("source".into(), self.source.to_value()?),
            ("terrain".into(), self.terrain.to_value()?),
        ]);
        if let Some(residual) = &self.residual_m {
            fields.insert(
                "residual_m".into(),
                IrValue::Array(
                    residual
                        .iter()
                        .map(|&v| IrValue::F64(f64::from(v)))
                        .collect(),
                ),
            );
        }
        Ok(IrValue::Map(fields))
    }

    pub(crate) fn from_value(value: &IrValue) -> Result<Self, String> {
        let fields = as_map(value)?;
        let field = |key| {
            fields
                .get(key)
                .ok_or_else(|| format!("terrain recipe binding requires {key}"))
        };
        let source = RoadTerrain::from_value(field("source")?)?;
        let residual_m = fields
            .get("residual_m")
            .map(|_| {
                array(fields, "residual_m", source.heights_m.len())?
                    .iter()
                    .map(|v| match v {
                        IrValue::F64(value) => Ok(*value as f32),
                        IrValue::I64(value) => Ok(*value as f32),
                        _ => Err("terrain residual requires numbers".to_owned()),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        let binding = Self {
            recipe: TerrainRecipe::from_value(field("recipe")?)?,
            source,
            residual_m,
            terrain: RoadTerrain::from_value(field("terrain")?)?,
        };
        binding.validate()?;
        Ok(binding)
    }

    pub fn from_node(node: &IrNode) -> Result<Self, String> {
        if node.class_name != TERRAIN_RECIPE_CLASS {
            return Err("expected an authored TerrainRecipe node".into());
        }
        Self::from_value(
            node.properties
                .get(TERRAIN_RECIPE_PROPERTY)
                .ok_or("missing terrain recipe binding")?,
        )
    }

    pub fn insert_command(&self, id: NodeId, name: String) -> Result<EditorCommand, String> {
        Ok(EditorCommand::InsertNode {
            node: IrNode {
                id,
                name,
                class_name: TERRAIN_RECIPE_CLASS.into(),
                parent: None,
                instance_scene: None,
                groups: Vec::new(),
                properties: BTreeMap::from([(TERRAIN_RECIPE_PROPERTY.into(), self.to_value()?)]),
            },
        })
    }

    pub fn update_command(&self, node: &IrNode) -> Result<EditorCommand, String> {
        Self::from_node(node)?;
        Ok(EditorCommand::SetProperty {
            node_id: node.id,
            key: TERRAIN_RECIPE_PROPERTY.into(),
            old_value: node.properties.get(TERRAIN_RECIPE_PROPERTY).cloned(),
            new_value: Some(self.to_value()?),
        })
    }
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}

fn footprint_crosses(points: &[[f32; 2]]) -> bool {
    let cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        let ax = f64::from(a[0]);
        let ay = f64::from(a[1]);
        (f64::from(b[0]) - ax) * (f64::from(c[1]) - ay)
            - (f64::from(b[1]) - ay) * (f64::from(c[0]) - ax)
    };
    let between = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| {
        (0..2).all(|i| p[i] >= a[i].min(b[i]) && p[i] <= a[i].max(b[i]))
    };
    let n = points.len();
    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j + 1 == n {
                continue;
            }
            let c = points[j];
            let d = points[(j + 1) % n];
            let (ab_c, ab_d, cd_a, cd_b) = (
                cross(a, b, c),
                cross(a, b, d),
                cross(c, d, a),
                cross(c, d, b),
            );
            if (ab_c * ab_d < 0.0 && cd_a * cd_b < 0.0)
                || (ab_c == 0.0 && between(a, b, c))
                || (ab_d == 0.0 && between(a, b, d))
                || (cd_a == 0.0 && between(c, d, a))
                || (cd_b == 0.0 && between(c, d, b))
            {
                return true;
            }
        }
    }
    false
}
fn as_map(value: &IrValue) -> Result<&BTreeMap<String, IrValue>, String> {
    match value {
        IrValue::Map(fields) => Ok(fields),
        _ => Err("expected a terrain property map".into()),
    }
}
fn string<'a>(fields: &'a BTreeMap<String, IrValue>, key: &str) -> Result<&'a str, String> {
    match fields.get(key) {
        Some(IrValue::String(value)) => Ok(value),
        _ => Err(format!("terrain property requires {key}")),
    }
}
fn number(fields: &BTreeMap<String, IrValue>, key: &str) -> Result<f32, String> {
    match fields.get(key) {
        Some(IrValue::F64(value)) => Ok(*value as f32),
        Some(IrValue::I64(value)) => Ok(*value as f32),
        _ => Err(format!("terrain property requires {key}")),
    }
}
fn array<'a>(
    fields: &'a BTreeMap<String, IrValue>,
    key: &str,
    limit: usize,
) -> Result<&'a [IrValue], String> {
    match fields.get(key) {
        Some(IrValue::Array(value)) if value.len() <= limit => Ok(value),
        _ => Err(format!("terrain property requires bounded {key}")),
    }
}
