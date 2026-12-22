//! Versioned inputs for the same Flora tree in a scene, editor and player.

use crate::{EditorCommand, IrNode, IrValue};
use serde::{Deserialize, Serialize};

pub const FLORA_TREE_CLASS: &str = "FloraTree3D";
pub const FLORA_RECIPE_PROPERTY: &str = "flora_recipe";
pub const FLORA_RECIPE_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloraSpecies {
    Hornbeam,
}

/// Metres, degrees, Earth-relative gravity and dimensionless growth controls.
/// The seed selects an individual within the saved settings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FloraRecipe {
    pub version: u32,
    pub species: FloraSpecies,
    pub seed: u64,
    pub height_m: f32,
    pub crown_radius_m: f32,
    pub crown_base_fraction: f32,
    pub crown_taper: f32,
    pub branch_angle_deg: f32,
    pub canopy_density: f32,
    pub leaf_length_m: [f32; 2],
    pub leaf_width_ratio: [f32; 2],
    pub leaf_cup: f32,
    pub serration: f32,
    pub vein_pairs: u8,
    pub leaf_pairs_per_shoot: u8,
    pub translucency: f32,
    pub maturity: f32,
    pub gravity: f32,
    pub light: f32,
    pub aridity: f32,
    pub wind: [f32; 3],
}

impl Default for FloraRecipe {
    fn default() -> Self {
        Self::hornbeam(1337)
    }
}

impl FloraRecipe {
    pub const fn hornbeam(seed: u64) -> Self {
        Self {
            version: FLORA_RECIPE_VERSION,
            species: FloraSpecies::Hornbeam,
            seed,
            height_m: 10.8,
            crown_radius_m: 4.1,
            crown_base_fraction: 0.32,
            crown_taper: 0.36,
            branch_angle_deg: 51.0,
            canopy_density: 1.0,
            leaf_length_m: [0.053, 0.117],
            leaf_width_ratio: [0.37, 0.56],
            leaf_cup: 0.45,
            serration: 0.74,
            vein_pairs: 13,
            leaf_pairs_per_shoot: 6,
            translucency: 0.60,
            maturity: 0.93,
            gravity: 1.0,
            light: 0.78,
            aridity: 0.22,
            wind: [0.65, 0.0, 0.32],
        }
    }

    /// Shared specimen used by the WorldForge preset and Rainline comparison.
    pub fn rainline_hero() -> Self {
        Self::from_json(include_str!("../data/rainline-hornbeam.flora.json"))
            .expect("the built-in Rainline hornbeam recipe is valid")
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version != FLORA_RECIPE_VERSION {
            return Err(format!("unsupported Flora recipe version {}", self.version));
        }
        for (name, value, min, max) in [
            ("height_m", self.height_m, 2.5, 25.0),
            ("crown_radius_m", self.crown_radius_m, 0.65, 12.0),
            ("crown_base_fraction", self.crown_base_fraction, 0.12, 0.78),
            ("crown_taper", self.crown_taper, 0.0, 1.0),
            ("branch_angle_deg", self.branch_angle_deg, 20.0, 85.0),
            ("canopy_density", self.canopy_density, 0.2, 1.8),
            ("leaf_cup", self.leaf_cup, 0.0, 1.0),
            ("serration", self.serration, 0.0, 1.0),
            ("translucency", self.translucency, 0.0, 1.0),
            ("maturity", self.maturity, 0.1, 1.0),
            ("gravity", self.gravity, 0.2, 2.0),
            ("light", self.light, 0.0, 1.0),
            ("aridity", self.aridity, 0.0, 1.0),
        ] {
            if !(min..=max).contains(&value) {
                return Err(format!("{name} must be in {min}–{max}"));
            }
        }
        for (name, [low, high], min, max) in [
            ("leaf_length_m", self.leaf_length_m, 0.020, 0.24),
            ("leaf_width_ratio", self.leaf_width_ratio, 0.18, 0.85),
        ] {
            if !(min..=high).contains(&low) || high > max {
                return Err(format!(
                    "{name} must be an ordered range inside {min}–{max}"
                ));
            }
        }
        if !(4..=22).contains(&self.vein_pairs) {
            return Err("vein_pairs must be in 4–22".into());
        }
        if !(2..=12).contains(&self.leaf_pairs_per_shoot) {
            return Err("leaf_pairs_per_shoot must be in 2–12".into());
        }
        if self
            .wind
            .iter()
            .any(|speed| !(-35.0..=35.0).contains(speed))
        {
            return Err("wind components must be in -35–35 m/s".into());
        }
        Ok(())
    }

    pub fn from_json(source: &str) -> Result<Self, String> {
        let recipe: Self =
            serde_json::from_str(source).map_err(|error| format!("Flora recipe: {error}"))?;
        recipe.validate()?;
        Ok(recipe)
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|error| format!("Flora recipe: {error}"))
    }

    pub fn from_value(value: &IrValue) -> Result<Self, String> {
        match value {
            IrValue::String(source) => Self::from_json(source),
            _ => Err("Flora recipe must be a JSON string".into()),
        }
    }

    pub fn to_value(&self) -> Result<IrValue, String> {
        self.validate()?;
        serde_json::to_string(self)
            .map(IrValue::String)
            .map_err(|error| format!("Flora recipe: {error}"))
    }

    pub fn from_node(node: &IrNode) -> Result<Option<Self>, String> {
        let Some(value) = node.properties.get(FLORA_RECIPE_PROPERTY) else {
            return Ok(None);
        };
        if node.class_name != FLORA_TREE_CLASS {
            return Err(format!(
                "Flora recipes are attached to {FLORA_TREE_CLASS} nodes"
            ));
        }
        Self::from_value(value).map(Some)
    }

    pub fn update_command(&self, node: &IrNode) -> Result<EditorCommand, String> {
        if node.class_name != FLORA_TREE_CLASS {
            return Err(format!(
                "Flora recipes are attached to {FLORA_TREE_CLASS} nodes"
            ));
        }
        Ok(EditorCommand::SetProperty {
            node_id: node.id,
            key: FLORA_RECIPE_PROPERTY.into(),
            old_value: node.properties.get(FLORA_RECIPE_PROPERTY).cloned(),
            new_value: Some(self.to_value()?),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IrError, IrScene, NodeId, fscn::parse_fscn};
    use std::collections::BTreeMap;

    #[test]
    fn recipe_scene_round_trip_preserves_edit_and_undo() {
        let original = FloraRecipe {
            seed: u64::MAX,
            ..FloraRecipe::rainline_hero()
        };
        let id = NodeId::new(1, 1).unwrap();
        let node = IrNode {
            id,
            name: "Creek hornbeam".into(),
            class_name: FLORA_TREE_CLASS.into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::from([(
                FLORA_RECIPE_PROPERTY.into(),
                original.to_value().unwrap(),
            )]),
            groups: Vec::new(),
        };
        let mut scene = IrScene::default();
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .unwrap();
        let mut saved = parse_fscn(&scene.to_fscn_string()).unwrap();
        let node = &saved.nodes[&id];
        assert_eq!(FloraRecipe::from_node(node).unwrap(), Some(original));

        let edited = FloraRecipe {
            leaf_cup: 0.77,
            ..original
        };
        let first = edited.update_command(node).unwrap();
        let stale = original.update_command(node).unwrap();
        first.apply(&mut saved).unwrap();
        assert!(matches!(
            stale.apply(&mut saved),
            Err(IrError::InvalidFloraRecipe(_))
        ));
        assert_eq!(
            FloraRecipe::from_node(&saved.nodes[&id]).unwrap(),
            Some(edited)
        );
        first.inverse().apply(&mut saved).unwrap();
        assert_eq!(
            FloraRecipe::from_node(&saved.nodes[&id]).unwrap(),
            Some(original)
        );

        let invalid = FloraRecipe {
            leaf_length_m: [0.15, 0.05],
            ..original
        };
        assert!(invalid.to_value().is_err());
    }
}
