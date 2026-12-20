// SPDX-License-Identifier: MPL-2.0
//! Saved RockForge authoring intent. Geometry, collision and material bakes are derived.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{EditorCommand, IrNode, IrValue, NodeId, rock_finish::RockFinish};

pub const ROCK_RECIPE_VERSION: u32 = 1;
pub const ROCK_RECIPE_CLASS: &str = "RockForgeNode";
pub const ROCK_RECIPE_PROPERTY: &str = "rock_recipe";
pub const MAX_ROCK_WEATHERING_LAYERS: usize = 16;
pub const MAX_ROCK_ATTRIBUTE_SPLATS: usize = 4;
pub const MAX_ROCK_PASSAGES: usize = 16;
pub const MAX_ROCK_PASSAGE_WAYPOINTS: usize = 64;

macro_rules! rock_choices {
    ($(#[$meta:meta])* $name:ident { $($variant:ident => $key:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum $name {
            $(#[serde(rename = $key)] $variant),+
        }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            pub const fn key(self) -> &'static str {
                match self { $(Self::$variant => $key),+ }
            }

            pub fn from_key(key: &str) -> Option<Self> {
                match key {
                    $($key => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

rock_choices! {
    /// Formation rules and default material family.
    RockFormation {
        ColumnarBasalt => "columnar_basalt",
        SlateSlabs => "slate_slabs",
        BlockyGranite => "blocky_granite",
        LayeredSandstone => "layered_sandstone",
        RiverCobble => "river_cobble",
        Shale => "shale",
        Gneiss => "gneiss",
        Limestone => "limestone",
        CrushedGravel => "crushed_gravel",
        Jade => "jade",
        Ruby => "ruby",
        Emerald => "emerald",
        Diamond => "diamond",
        Ice => "ice",
        Quartz => "quartz",
    }
}

rock_choices! {
    RockOutput {
        SingleStone => "single_stone",
        FractureKit => "fracture_kit",
        GravelPatch => "gravel_patch",
        Cliff => "cliff",
        Mountain => "mountain",
        Cave => "cave",
        Tunnel => "tunnel",
        RawCrystal => "raw_crystal",
        CutGem => "cut_gem",
    }
}

rock_choices! {
    /// Overall form for loose rocks and freestanding formations.
    RockSilhouette {
        Natural => "natural",
        LayeredStack => "layered_stack",
        UprightShard => "upright_shard",
        JointBlock => "joint_block",
        FlatCobble => "flat_cobble",
        CliffKit => "cliff_kit",
        LayeredArch => "layered_arch",
        TalusOutcrop => "talus_outcrop",
        BlockWall => "block_wall",
        RakedSlabs => "raked_slabs",
        ShardCluster => "shard_cluster",
        RockWindow => "rock_window",
    }
}

impl Default for RockSilhouette {
    fn default() -> Self {
        Self::Natural
    }
}

rock_choices! {
    RockWeatheringKind {
        WindAbrasion => "wind_abrasion",
        RiverAbrasion => "river_abrasion",
        Hydraulic => "hydraulic",
        FreezeThaw => "freeze_thaw",
        Dissolution => "dissolution",
        Salt => "salt",
        Oxidation => "oxidation",
        Lichen => "lichen",
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RockWeathering {
    pub kind: RockWeatheringKind,
    pub intensity: f32,
    pub feature_scale_m: f32,
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
    /// Optional local height limits in metres. None affects the whole rock.
    pub height_range_m: Option<[f32; 2]>,
}

impl Default for RockWeathering {
    fn default() -> Self {
        Self {
            kind: RockWeatheringKind::WindAbrasion,
            intensity: 0.35,
            feature_scale_m: 0.25,
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            height_range_m: None,
        }
    }
}

rock_choices! {
    /// MatSynth attribute raised toward full coverage inside a Gaussian field.
    RockSplatTarget {
        Moisture => "moisture",
        Oxidation => "oxidation",
        Lichen => "lichen",
        Salt => "salt",
    }
}

/// Axis-aligned Gaussian in the recipe's local frame, in metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RockAttributeSplat {
    pub target: RockSplatTarget,
    pub center_m: [f32; 3],
    pub sigma_m: [f32; 3],
    pub strength: f32,
}

impl RockAttributeSplat {
    fn validate(&self) -> Result<(), String> {
        bounded("splat strength", self.strength, 0.0, 1.0)?;
        for coordinate in self.center_m {
            bounded("splat centre", coordinate, -1000.0, 1000.0)?;
        }
        for axis in self.sigma_m {
            bounded("splat sigma", axis, 0.001, 1000.0)?;
        }
        Ok(())
    }

    fn to_value(self) -> IrValue {
        IrValue::Map(BTreeMap::from([
            ("target".into(), string(self.target.key())),
            ("center_m".into(), IrValue::Vec3(self.center_m)),
            ("sigma_m".into(), IrValue::Vec3(self.sigma_m)),
            ("strength".into(), number(self.strength)),
        ]))
    }

    fn from_value(value: &IrValue) -> Result<Self, String> {
        let fields = Fields::read(value)?;
        let vec = |key: &str| match fields.0.get(key) {
            Some(IrValue::Vec3(v)) => Ok(*v),
            _ => Err(format!("{key} requires a Vec3")),
        };
        Ok(Self {
            target: fields.choice("target", RockSplatTarget::from_key)?,
            center_m: vec("center_m")?,
            sigma_m: vec("sigma_m")?,
            strength: fields.float("strength")?,
        })
    }
}

/// Local-space floor waypoints and protected clearances for a cave or tunnel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RockPassageSpec {
    pub waypoints_m: Vec<[f32; 3]>,
    pub half_width_m: f32,
    pub headroom_m: f32,
    pub vault_rise_m: f32,
    pub flat_floor_allowance_m: f32,
}

impl RockPassageSpec {
    fn validate(&self) -> Result<(), String> {
        if !(2..=MAX_ROCK_PASSAGE_WAYPOINTS).contains(&self.waypoints_m.len()) {
            return Err("a RockForge passage must have 2–64 floor waypoints".into());
        }
        for &coordinate in self.waypoints_m.iter().flatten() {
            bounded("passage waypoint", coordinate, -1_000_000.0, 1_000_000.0)?;
        }
        if self.waypoints_m.windows(2).any(|pair| {
            (pair[1][0] - pair[0][0]).powi(2) + (pair[1][2] - pair[0][2]).powi(2) < 1e-4
        }) {
            return Err(
                "successive passage waypoints must differ horizontally by at least one centimetre"
                    .into(),
            );
        }
        bounded("passage half width", self.half_width_m, 0.10, 100.0)?;
        bounded("passage headroom", self.headroom_m, 0.10, 100.0)?;
        bounded("passage vault rise", self.vault_rise_m, 0.0, 50.0)?;
        bounded(
            "passage floor allowance",
            self.flat_floor_allowance_m,
            0.0,
            2.0,
        )
    }

    fn to_value(&self) -> IrValue {
        let waypoints = self
            .waypoints_m
            .iter()
            .copied()
            .map(IrValue::Vec3)
            .collect();
        IrValue::Map(BTreeMap::from([
            ("waypoints_m".into(), IrValue::Array(waypoints)),
            ("half_width_m".into(), number(self.half_width_m)),
            ("headroom_m".into(), number(self.headroom_m)),
            ("vault_rise_m".into(), number(self.vault_rise_m)),
            (
                "flat_floor_allowance_m".into(),
                number(self.flat_floor_allowance_m),
            ),
        ]))
    }

    fn from_value(value: &IrValue) -> Result<Self, String> {
        let fields = Fields::read(value)?;
        let waypoints_m = match fields.0.get("waypoints_m") {
            Some(IrValue::Array(values)) if values.len() <= MAX_ROCK_PASSAGE_WAYPOINTS => values
                .iter()
                .map(|value| match value {
                    IrValue::Vec3(point) => Ok(*point),
                    _ => Err("passage waypoint must be a Vec3 in metres".to_owned()),
                })
                .collect::<Result<_, _>>()?,
            _ => return Err("passage waypoints must be a bounded array".into()),
        };
        Ok(Self {
            waypoints_m,
            half_width_m: fields.float("half_width_m")?,
            headroom_m: fields.float("headroom_m")?,
            vault_rise_m: fields.float("vault_rise_m")?,
            flat_floor_allowance_m: fields.float("flat_floor_allowance_m")?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RockStructure {
    pub joint_azimuth_deg: f32,
    pub joint_dip_deg: f32,
    pub column_tilt_deg: f32,
    pub column_width_m: Option<f32>,
    pub fold_amplitude_m: Option<f32>,
    /// Peak recess depth on natural passages and the associated live rock surface.
    pub surface_relief_m: Option<f32>,
    /// Maximum depth of coherent bedding ledges and joint recesses.
    pub face_detail_m: Option<f32>,
    /// Density of support-sampled cave breakdown and embedded chips.
    pub embedded_dressing: Option<f32>,
    /// Maximum scale of support-sampled entrance ledges. Zero omits the ledges.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub portal_ledge_m: Option<f32>,
    /// Strength of sharp bedding lips and narrow seams on layered cave faces.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rib_definition: Option<f32>,
    /// Use asymmetric natural passage profiles and soft chamber junctions.
    pub natural_passage: bool,
    pub fault_throw_m: f32,
    pub facet_count: Option<u8>,
    pub crown_fraction: f32,
}

impl Default for RockStructure {
    fn default() -> Self {
        Self {
            joint_azimuth_deg: 0.0,
            joint_dip_deg: 0.0,
            column_tilt_deg: 0.0,
            column_width_m: None,
            fold_amplitude_m: None,
            surface_relief_m: None,
            face_detail_m: None,
            embedded_dressing: None,
            portal_ledge_m: None,
            rib_definition: None,
            natural_passage: false,
            fault_throw_m: 0.0,
            facet_count: None,
            crown_fraction: 0.5,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RockRecipe {
    pub version: u32,
    pub seed: u64,
    /// A locked shape seed overrides the general seed when surface variation is rerolled.
    pub shape_seed: Option<u64>,
    /// A locked weathering seed keeps the exposure pattern when the shape is rerolled.
    pub weathering_seed: Option<u64>,
    pub formation: RockFormation,
    pub output: RockOutput,
    pub silhouette: RockSilhouette,
    pub diameter_m: f32,
    pub height_m: f32,
    pub subdivisions: u8,
    /// Position of the local origin in the shared formation frame, in metres.
    pub geology_origin_m: [f32; 3],
    pub bedding_strike_deg: f32,
    pub bedding_dip_deg: f32,
    pub strata_spacing_m: Option<f32>,
    pub fracture_count: Option<u8>,
    pub roundness: Option<f32>,
    pub structure: RockStructure,
    pub weathering: Vec<RockWeathering>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub attribute_splats: Vec<RockAttributeSplat>,
    /// Empty uses the preview specimen's default passage.
    pub passages: Vec<RockPassageSpec>,
    pub material_id: String,
    pub finish: RockFinish,
}

impl Default for RockRecipe {
    fn default() -> Self {
        Self {
            version: ROCK_RECIPE_VERSION,
            seed: 1,
            shape_seed: None,
            weathering_seed: None,
            formation: RockFormation::LayeredSandstone,
            output: RockOutput::SingleStone,
            silhouette: RockSilhouette::Natural,
            diameter_m: 2.4,
            height_m: 1.4,
            subdivisions: 12,
            geology_origin_m: [0.0; 3],
            bedding_strike_deg: 35.0,
            bedding_dip_deg: 14.0,
            strata_spacing_m: None,
            fracture_count: None,
            roundness: None,
            structure: RockStructure::default(),
            weathering: Vec::new(),
            attribute_splats: Vec::new(),
            passages: Vec::new(),
            material_id: "rockforge/auto".into(),
            finish: RockFinish::default(),
        }
    }
}

impl RockRecipe {
    pub fn preset(formation: RockFormation, diameter_m: f32, height_m: f32, seed: u64) -> Self {
        Self {
            formation,
            diameter_m,
            height_m,
            seed,
            ..Self::default()
        }
    }

    pub fn silhouette_preset(silhouette: RockSilhouette, seed: u64) -> Self {
        use RockFormation as Formation;
        use RockSilhouette as Shape;

        let (formation, diameter, height) = match silhouette {
            Shape::Natural => (Formation::LayeredSandstone, 2.4, 1.4),
            Shape::LayeredStack => (Formation::LayeredSandstone, 2.7, 1.25),
            Shape::UprightShard => (Formation::SlateSlabs, 1.3, 2.9),
            Shape::JointBlock => (Formation::BlockyGranite, 1.85, 1.25),
            Shape::FlatCobble => (Formation::RiverCobble, 1.45, 0.62),
            Shape::CliffKit => (Formation::BlockyGranite, 5.5, 4.4),
            Shape::LayeredArch => (Formation::LayeredSandstone, 7.6, 4.7),
            Shape::TalusOutcrop => (Formation::SlateSlabs, 4.6, 3.2),
            Shape::BlockWall => (Formation::BlockyGranite, 5.4, 3.6),
            Shape::RakedSlabs => (Formation::SlateSlabs, 3.6, 2.0),
            Shape::ShardCluster => (Formation::Gneiss, 3.8, 3.4),
            Shape::RockWindow => (Formation::Limestone, 3.5, 5.1),
        };
        Self {
            silhouette,
            ..Self::preset(formation, diameter, height, seed)
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version != ROCK_RECIPE_VERSION {
            return Err(format!(
                "unsupported RockForge recipe version {}",
                self.version
            ));
        }
        bounded("diameter_m", self.diameter_m, 0.02, 1000.0)?;
        bounded("height_m", self.height_m, 0.01, 500.0)?;
        if !(2..=48).contains(&self.subdivisions) || !self.subdivisions.is_multiple_of(2) {
            return Err("subdivisions must be even and between 2 and 48".into());
        }
        for coord in self.geology_origin_m {
            bounded("geology_origin_m", coord, -1_000_000.0, 1_000_000.0)?;
        }
        bounded("bedding_strike_deg", self.bedding_strike_deg, -360.0, 360.0)?;
        bounded("bedding_dip_deg", self.bedding_dip_deg, -90.0, 90.0)?;
        if let Some(spacing) = self.strata_spacing_m {
            bounded("strata_spacing_m", spacing, 0.001, 1000.0)?;
        }
        if let Some(roundness) = self.roundness {
            bounded("roundness", roundness, 0.0, 1.0)?;
        }
        if self
            .fracture_count
            .is_some_and(|count| !(2..=64).contains(&count))
        {
            return Err("fracture_count must be between 2 and 64".into());
        }
        let structure = &self.structure;
        bounded(
            "joint_azimuth_deg",
            structure.joint_azimuth_deg,
            -360.0,
            360.0,
        )?;
        bounded("joint_dip_deg", structure.joint_dip_deg, -90.0, 90.0)?;
        bounded("column_tilt_deg", structure.column_tilt_deg, -85.0, 85.0)?;
        bounded("fault_throw_m", structure.fault_throw_m, -500.0, 500.0)?;
        bounded("crown_fraction", structure.crown_fraction, 0.18, 0.86)?;
        if let Some(width) = structure.column_width_m {
            bounded("column_width_m", width, 0.005, 500.0)?;
        }
        if let Some(depth) = structure.face_detail_m {
            bounded("face_detail_m", depth, 0.0, 0.32)?;
        }
        if let Some(density) = structure.embedded_dressing {
            bounded("embedded_dressing", density, 0.0, 1.0)?;
        }
        if let Some(span) = structure.portal_ledge_m {
            bounded("portal_ledge_m", span, 0.0, 0.65)?;
        }
        if let Some(definition) = structure.rib_definition {
            bounded("rib_definition", definition, 0.0, 1.0)?;
        }
        if let Some(relief) = structure.surface_relief_m {
            bounded("surface_relief_m", relief, 0.0, 0.60)?;
        }
        if let Some(amplitude) = structure.fold_amplitude_m {
            bounded("fold_amplitude_m", amplitude, 0.0, 100.0)?;
        }
        if structure
            .facet_count
            .is_some_and(|count| !(3..=64).contains(&count))
        {
            return Err("facet_count must be between 3 and 64".into());
        }
        if self.weathering.len() > MAX_ROCK_WEATHERING_LAYERS {
            return Err(format!(
                "RockForge supports up to {MAX_ROCK_WEATHERING_LAYERS} weathering layers"
            ));
        }
        if self.attribute_splats.len() > MAX_ROCK_ATTRIBUTE_SPLATS {
            return Err(format!(
                "RockForge supports up to {MAX_ROCK_ATTRIBUTE_SPLATS} attribute splats"
            ));
        }
        for splat in &self.attribute_splats {
            splat.validate()?;
        }
        if self.passages.len() > MAX_ROCK_PASSAGES {
            return Err(format!(
                "RockForge supports up to {MAX_ROCK_PASSAGES} passages"
            ));
        }
        for passage in &self.passages {
            passage.validate()?;
        }
        for layer in &self.weathering {
            bounded("intensity", layer.intensity, 0.0, 1.0)?;
            bounded("feature_scale_m", layer.feature_scale_m, 0.001, 1000.0)?;
            bounded("azimuth_deg", layer.azimuth_deg, -360.0, 360.0)?;
            bounded("elevation_deg", layer.elevation_deg, -90.0, 90.0)?;
            if let Some([min, max]) = layer.height_range_m {
                bounded("height_range_m lower limit", min, -500.0, 500.0)?;
                bounded("height_range_m upper limit", max, min, 500.0)?;
            }
        }
        if self.material_id.is_empty()
            || self.material_id.len() > 128
            || self.material_id.chars().any(|c| c.is_control())
        {
            return Err("material_id must contain 1–128 bytes and no control characters".into());
        }
        self.finish.validate()
    }
}

fn bounded(label: &str, value: f32, min: f32, max: f32) -> Result<(), String> {
    if (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(format!("{label} must be between {min} and {max}"))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RockRecipeBinding {
    pub recipe: RockRecipe,
}

impl RockRecipeBinding {
    pub fn to_value(&self) -> Result<IrValue, String> {
        let recipe = &self.recipe;
        recipe.validate()?;
        let weathering = recipe
            .weathering
            .iter()
            .map(|layer| {
                let mut fields = BTreeMap::from([
                    ("kind".into(), string(layer.kind.key())),
                    ("intensity".into(), number(layer.intensity)),
                    ("feature_scale_m".into(), number(layer.feature_scale_m)),
                    ("azimuth_deg".into(), number(layer.azimuth_deg)),
                    ("elevation_deg".into(), number(layer.elevation_deg)),
                ]);
                if let Some(range) = layer.height_range_m {
                    fields.insert("height_range_m".into(), IrValue::Vec2(range));
                }
                IrValue::Map(fields)
            })
            .collect();
        let mut fields = BTreeMap::from([
            ("version".into(), IrValue::I64(i64::from(recipe.version))),
            ("seed".into(), string(&recipe.seed.to_string())),
            ("formation".into(), string(recipe.formation.key())),
            ("output".into(), string(recipe.output.key())),
            ("silhouette".into(), string(recipe.silhouette.key())),
            ("diameter_m".into(), number(recipe.diameter_m)),
            ("height_m".into(), number(recipe.height_m)),
            (
                "subdivisions".into(),
                IrValue::I64(i64::from(recipe.subdivisions)),
            ),
            (
                "geology_origin_m".into(),
                IrValue::Vec3(recipe.geology_origin_m),
            ),
            (
                "bedding_strike_deg".into(),
                number(recipe.bedding_strike_deg),
            ),
            ("bedding_dip_deg".into(), number(recipe.bedding_dip_deg)),
            ("weathering".into(), IrValue::Array(weathering)),
            ("material_id".into(), string(&recipe.material_id)),
            ("finish".into(), recipe.finish.to_value()),
            ("structure".into(), recipe.structure.to_value()),
        ]);
        for (key, value) in [
            ("shape_seed", recipe.shape_seed),
            ("weathering_seed", recipe.weathering_seed),
        ] {
            if let Some(value) = value {
                fields.insert(key.into(), string(&value.to_string()));
            }
        }
        for (key, value) in [
            ("strata_spacing_m", recipe.strata_spacing_m),
            ("roundness", recipe.roundness),
        ] {
            if let Some(value) = value {
                fields.insert(key.into(), number(value));
            }
        }
        if let Some(count) = recipe.fracture_count {
            fields.insert("fracture_count".into(), IrValue::I64(i64::from(count)));
        }
        if !recipe.passages.is_empty() {
            fields.insert(
                "passages".into(),
                IrValue::Array(
                    recipe
                        .passages
                        .iter()
                        .map(RockPassageSpec::to_value)
                        .collect(),
                ),
            );
        }
        if !recipe.attribute_splats.is_empty() {
            fields.insert(
                "attribute_splats".into(),
                IrValue::Array(
                    recipe
                        .attribute_splats
                        .iter()
                        .copied()
                        .map(RockAttributeSplat::to_value)
                        .collect(),
                ),
            );
        }
        Ok(IrValue::Map(fields))
    }

    pub fn from_value(value: &IrValue) -> Result<Self, String> {
        let fields = Fields::read(value)?;
        let weathering = match fields.0.get("weathering") {
            None => Vec::new(),
            Some(IrValue::Array(layers)) if layers.len() <= MAX_ROCK_WEATHERING_LAYERS => layers
                .iter()
                .map(|layer| {
                    let fields = Fields::read(layer)?;
                    Ok(RockWeathering {
                        kind: fields.choice("kind", RockWeatheringKind::from_key)?,
                        intensity: fields.float("intensity")?,
                        feature_scale_m: fields.float("feature_scale_m")?,
                        azimuth_deg: fields.float("azimuth_deg")?,
                        elevation_deg: fields.float("elevation_deg")?,
                        height_range_m: match fields.0.get("height_range_m") {
                            None => None,
                            Some(IrValue::Vec2(range)) => Some(*range),
                            _ => return Err("height_range_m requires a Vec2".to_owned()),
                        },
                    })
                })
                .collect::<Result<_, String>>()?,
            _ => return Err("weathering requires a bounded array".into()),
        };
        let recipe = RockRecipe {
            version: fields.integer("version")?,
            seed: fields.seed("seed")?,
            shape_seed: fields.optional("shape_seed", Fields::seed)?,
            weathering_seed: fields.optional("weathering_seed", Fields::seed)?,
            formation: fields.choice("formation", RockFormation::from_key)?,
            output: fields.choice("output", RockOutput::from_key)?,
            silhouette: if fields.0.contains_key("silhouette") {
                fields.choice("silhouette", RockSilhouette::from_key)?
            } else {
                RockSilhouette::Natural
            },
            diameter_m: fields.float("diameter_m")?,
            height_m: fields.float("height_m")?,
            subdivisions: fields.integer("subdivisions")?,
            geology_origin_m: match fields.0.get("geology_origin_m") {
                None => [0.0; 3],
                Some(IrValue::Vec3(origin)) => *origin,
                _ => return Err("geology_origin_m requires a Vec3".into()),
            },
            bedding_strike_deg: fields.float("bedding_strike_deg")?,
            bedding_dip_deg: fields.float("bedding_dip_deg")?,
            strata_spacing_m: fields.optional("strata_spacing_m", Fields::float)?,
            fracture_count: fields.optional("fracture_count", Fields::integer)?,
            roundness: fields.optional("roundness", Fields::float)?,
            structure: fields
                .0
                .get("structure")
                .map(RockStructure::from_value)
                .transpose()?
                .unwrap_or_default(),
            weathering,
            attribute_splats: match fields.0.get("attribute_splats") {
                None => Vec::new(),
                Some(IrValue::Array(splats)) if splats.len() <= MAX_ROCK_ATTRIBUTE_SPLATS => splats
                    .iter()
                    .map(RockAttributeSplat::from_value)
                    .collect::<Result<_, _>>()?,
                _ => return Err("attribute_splats requires a bounded array".into()),
            },
            passages: match fields.0.get("passages") {
                None => Vec::new(),
                Some(IrValue::Array(passages)) if passages.len() <= MAX_ROCK_PASSAGES => passages
                    .iter()
                    .map(RockPassageSpec::from_value)
                    .collect::<Result<_, _>>()?,
                _ => return Err("passages must be a bounded array".into()),
            },
            material_id: fields.text("material_id")?.into(),
            finish: fields
                .0
                .get("finish")
                .map(RockFinish::from_value)
                .transpose()?
                .unwrap_or_default(),
        };
        recipe.validate()?;
        Ok(Self { recipe })
    }

    pub fn from_node(node: &IrNode) -> Result<Self, String> {
        if node.class_name != ROCK_RECIPE_CLASS && !node.properties.contains_key("rock_archetype") {
            return Err("expected a RockForge node".into());
        }
        if let Some(value) = node.properties.get(ROCK_RECIPE_PROPERTY) {
            return Self::from_value(value);
        }
        let formation = match node.properties.get("rock_archetype") {
            Some(IrValue::String(archetype)) => match archetype.to_ascii_lowercase().as_str() {
                "basalt" | "columnar_basalt" | "columnarbasalt" => RockFormation::ColumnarBasalt,
                "slate" | "slate_slabs" | "slateslabs" => RockFormation::SlateSlabs,
                "sandstone" | "layered_sandstone" | "layeredsandstone" => {
                    RockFormation::LayeredSandstone
                }
                "cobble" | "river_cobble" | "rivercobble" => RockFormation::RiverCobble,
                _ => RockFormation::BlockyGranite,
            },
            _ => RockFormation::BlockyGranite,
        };
        let seed = match node.properties.get("seed") {
            Some(IrValue::I64(value)) => (*value).max(1) as u64,
            _ => u64::from(node.id.index).max(1),
        };
        // Match the bedding plane normals used by the old fixed preview.
        let [dx, dz]: [f32; 2] = match formation {
            RockFormation::ColumnarBasalt => [0.06, 0.04],
            RockFormation::SlateSlabs => [0.32, 0.14],
            RockFormation::LayeredSandstone => [0.24, -0.18],
            RockFormation::RiverCobble => [0.0, 0.0],
            _ => [0.12, -0.11],
        };
        Ok(Self {
            recipe: RockRecipe {
                formation,
                seed,
                bedding_strike_deg: dz.atan2(dx).to_degrees() - 90.0,
                bedding_dip_deg: dx.hypot(dz).atan().to_degrees(),
                ..RockRecipe::default()
            },
        })
    }

    pub fn insert_command(&self, id: NodeId, name: String) -> Result<EditorCommand, String> {
        Ok(EditorCommand::InsertNode {
            node: IrNode {
                id,
                name,
                class_name: ROCK_RECIPE_CLASS.into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::from([(ROCK_RECIPE_PROPERTY.into(), self.to_value()?)]),
                groups: Vec::new(),
            },
        })
    }

    pub fn update_command(&self, node: &IrNode) -> Result<EditorCommand, String> {
        Self::from_node(node)?;
        Ok(EditorCommand::SetProperty {
            node_id: node.id,
            key: ROCK_RECIPE_PROPERTY.into(),
            old_value: node.properties.get(ROCK_RECIPE_PROPERTY).cloned(),
            new_value: Some(self.to_value()?),
        })
    }
}

fn number(value: f32) -> IrValue {
    IrValue::F64(f64::from(value))
}

impl RockStructure {
    fn to_value(&self) -> IrValue {
        let mut fields = BTreeMap::from([
            ("joint_azimuth_deg".into(), number(self.joint_azimuth_deg)),
            ("joint_dip_deg".into(), number(self.joint_dip_deg)),
            ("column_tilt_deg".into(), number(self.column_tilt_deg)),
            ("fault_throw_m".into(), number(self.fault_throw_m)),
            ("crown_fraction".into(), number(self.crown_fraction)),
        ]);
        if let Some(width) = self.column_width_m {
            fields.insert("column_width_m".into(), number(width));
        }
        if self.natural_passage {
            fields.insert("natural_passage".into(), IrValue::Bool(true));
        }
        if let Some(depth) = self.face_detail_m {
            fields.insert("face_detail_m".into(), number(depth));
        }
        if let Some(density) = self.embedded_dressing {
            fields.insert("embedded_dressing".into(), number(density));
        }
        if let Some(span) = self.portal_ledge_m {
            fields.insert("portal_ledge_m".into(), number(span));
        }
        if let Some(definition) = self.rib_definition {
            fields.insert("rib_definition".into(), number(definition));
        }
        if let Some(relief) = self.surface_relief_m {
            fields.insert("surface_relief_m".into(), number(relief));
        }
        if let Some(amplitude) = self.fold_amplitude_m {
            fields.insert("fold_amplitude_m".into(), number(amplitude));
        }
        if let Some(count) = self.facet_count {
            fields.insert("facet_count".into(), IrValue::I64(i64::from(count)));
        }
        IrValue::Map(fields)
    }

    fn from_value(value: &IrValue) -> Result<Self, String> {
        let fields = Fields::read(value)?;
        Ok(Self {
            joint_azimuth_deg: fields.float("joint_azimuth_deg")?,
            joint_dip_deg: fields.float("joint_dip_deg")?,
            column_tilt_deg: fields.float("column_tilt_deg")?,
            column_width_m: fields.optional("column_width_m", Fields::float)?,
            fold_amplitude_m: fields.optional("fold_amplitude_m", Fields::float)?,
            surface_relief_m: fields.optional("surface_relief_m", Fields::float)?,
            face_detail_m: fields.optional("face_detail_m", Fields::float)?,
            embedded_dressing: fields.optional("embedded_dressing", Fields::float)?,
            portal_ledge_m: fields.optional("portal_ledge_m", Fields::float)?,
            rib_definition: fields.optional("rib_definition", Fields::float)?,
            natural_passage: match fields.0.get("natural_passage") {
                Some(IrValue::Bool(value)) => *value,
                None => false,
                _ => return Err("natural_passage must be a boolean".into()),
            },
            fault_throw_m: fields.float("fault_throw_m")?,
            facet_count: fields.optional("facet_count", Fields::integer)?,
            crown_fraction: fields.float("crown_fraction")?,
        })
    }
}

fn string(value: &str) -> IrValue {
    IrValue::String(value.into())
}

struct Fields<'a>(&'a BTreeMap<String, IrValue>);

impl<'a> Fields<'a> {
    fn read(value: &'a IrValue) -> Result<Self, String> {
        match value {
            IrValue::Map(fields) => Ok(Self(fields)),
            _ => Err("RockForge recipe requires a map".into()),
        }
    }

    fn text(&self, key: &str) -> Result<&'a str, String> {
        match self.0.get(key) {
            Some(IrValue::String(value)) => Ok(value),
            _ => Err(format!("{key} requires text")),
        }
    }

    fn seed(&self, key: &str) -> Result<u64, String> {
        match self.0.get(key) {
            Some(IrValue::I64(value)) => u64::try_from(*value).map_err(|err| err.to_string()),
            _ => self
                .text(key)?
                .parse()
                .map_err(|_| format!("{key} requires an unsigned 64-bit seed")),
        }
    }

    fn choice<T>(&self, key: &str, parse: impl FnOnce(&str) -> Option<T>) -> Result<T, String> {
        parse(self.text(key)?).ok_or_else(|| format!("unsupported {key}"))
    }

    fn float(&self, key: &str) -> Result<f32, String> {
        match self.0.get(key) {
            Some(IrValue::F64(value)) => Ok(*value as f32),
            Some(IrValue::I64(value)) => Ok(*value as f32),
            _ => Err(format!("{key} requires a number")),
        }
    }

    fn integer<T: TryFrom<i64>>(&self, key: &str) -> Result<T, String> {
        match self.0.get(key) {
            Some(IrValue::I64(value)) => {
                T::try_from(*value).map_err(|_| format!("{key} exceeds its range"))
            }
            _ => Err(format!("{key} requires an integer")),
        }
    }

    fn optional<T>(
        &self,
        key: &str,
        read: impl FnOnce(&Self, &str) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        self.0
            .contains_key(key)
            .then(|| read(self, key))
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use crate::{IrError, IrScene};

    use super::*;

    #[test]
    fn rock_recipe_round_trips_versioned_fields_and_full_width_seeds() {
        let binding = RockRecipeBinding {
            recipe: RockRecipe {
                seed: u64::MAX,
                silhouette: RockSilhouette::LayeredStack,
                shape_seed: Some(0),
                weathering_seed: Some(u64::MAX - 1),
                fracture_count: Some(7),
                roundness: Some(0.8),
                strata_spacing_m: Some(0.125),
                geology_origin_m: [-7.25, 12.0, -0.25],
                structure: RockStructure {
                    portal_ledge_m: Some(0.57),
                    rib_definition: Some(0.85),
                    ..RockStructure::default()
                },
                weathering: vec![RockWeathering {
                    elevation_deg: 17.0,
                    height_range_m: Some([-0.375, 0.25]),
                    ..RockWeathering::default()
                }],
                attribute_splats: vec![RockAttributeSplat {
                    target: RockSplatTarget::Oxidation,
                    center_m: [0.35, -0.12, 0.8],
                    sigma_m: [0.45, 0.17, 0.22],
                    strength: 0.84,
                }],
                passages: vec![RockPassageSpec {
                    waypoints_m: vec![[0.0, -1.25, -8.0], [0.5, -0.75, 6.0]],
                    half_width_m: 0.65,
                    headroom_m: 1.85,
                    vault_rise_m: 0.45,
                    flat_floor_allowance_m: 0.03,
                }],
                ..RockRecipe::default()
            },
        };
        let mut scene = IrScene::default();
        let id = NodeId::new(5, 1).unwrap();
        binding
            .insert_command(id, "Cliff shoulder".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        let saved = scene.to_fscn_string();
        let reopened = IrScene::from_fscn_str(&saved).unwrap();
        assert_eq!(
            RockRecipeBinding::from_node(&reopened.nodes[&id]),
            Ok(binding)
        );
        assert_eq!(saved, reopened.to_fscn_string());
    }

    #[test]
    fn rock_recipe_migration_rejects_stale_edits_and_undoes_to_legacy() {
        let id = NodeId::new(20, 1).unwrap();
        let mut scene = IrScene::default();
        let node = IrNode {
            id,
            name: "Basalt".into(),
            class_name: ROCK_RECIPE_CLASS.into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::from([("rock_archetype".into(), string("basalt"))]),
            groups: Vec::new(),
        };
        EditorCommand::InsertNode { node: node.clone() }
            .apply(&mut scene)
            .unwrap();
        let mut binding = RockRecipeBinding::from_node(&node).unwrap();
        assert_eq!(binding.recipe.formation, RockFormation::ColumnarBasalt);
        assert_eq!(binding.recipe.seed, 20);
        assert_eq!(binding.recipe.diameter_m, 2.4);
        assert_eq!(binding.recipe.height_m, 1.4);

        binding.recipe.diameter_m = 3.0;
        let first = binding.update_command(&node).unwrap();
        binding.recipe.diameter_m = 3.4;
        let stale = binding.update_command(&node).unwrap();
        first.apply(&mut scene).unwrap();
        assert!(matches!(
            stale.apply(&mut scene),
            Err(IrError::InvalidRockRecipe(_))
        ));
        first.inverse().apply(&mut scene).unwrap();
        assert_eq!(scene.nodes[&id], node);
    }

    #[test]
    fn rock_recipe_rejects_unbounded_and_non_finite_authored_values() {
        let recipe = RockRecipe {
            version: ROCK_RECIPE_VERSION + 1,
            ..RockRecipe::default()
        };
        assert!(recipe.validate().is_err());
        let recipe = RockRecipe {
            bedding_dip_deg: f32::NAN,
            ..RockRecipe::default()
        };
        assert!(recipe.validate().is_err());
        let recipe = RockRecipe {
            subdivisions: 5,
            ..RockRecipe::default()
        };
        assert!(recipe.validate().is_err());
        let recipe = RockRecipe {
            weathering: vec![RockWeathering::default(); MAX_ROCK_WEATHERING_LAYERS + 1],
            ..RockRecipe::default()
        };
        assert!(recipe.validate().is_err());
    }
}
