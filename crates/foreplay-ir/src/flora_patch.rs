// SPDX-License-Identifier: MPL-2.0
//! Saved companion plants and a sparse edit to one hornbeam lamina.

use serde::{Deserialize, Serialize};

use crate::{
    EditorCommand, IrNode, IrValue,
    flora_recipe::{FLORA_TREE_CLASS, FloraRecipe},
};

pub const FLORA_PATCH_PROPERTY: &str = "flora_patch";
const VERSION: u32 = 1;

/// Address the leaf by growth ownership and its slot before tessellation.
/// The rest attachment is a guard against accidentally reusing a regenerated slot.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FloraLeafAnchor {
    pub seed: u64,
    pub branch: u32,
    pub shoot: u32,
    pub leaf_slot: u8,
    pub rest_attachment_m: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FloraLeafEdit {
    pub anchor: FloraLeafAnchor,
    pub cup_delta: f32,
    pub twist_delta_rad: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloraPatchKind {
    RedFescue,
    WildGeranium,
}

impl FloraPatchKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::RedFescue => "Red fescue",
            Self::WildGeranium => "Wild geranium",
        }
    }
}

/// Position relative to the tree's root, in metres in the planting frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FloraPatchPlant {
    pub id: u32,
    pub kind: FloraPatchKind,
    pub seed: u64,
    pub offset_m: [f32; 3],
    pub scale: f32,
    pub flex: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FloraPatchRecipe {
    pub version: u32,
    pub members: Vec<FloraPatchPlant>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_edit: Option<FloraLeafEdit>,
}

impl FloraPatchRecipe {
    pub fn new(members: Vec<FloraPatchPlant>) -> Result<Self, String> {
        let patch = Self {
            version: VERSION,
            members,
            leaf_edit: None,
        };
        patch.validate()?;
        Ok(patch)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version != VERSION || self.members.len() > 32 {
            return Err("unsupported Flora patch version or more than 32 plants".into());
        }
        let mut ids = std::collections::BTreeSet::new();
        for plant in &self.members {
            if plant.id == 0 || !ids.insert(plant.id) {
                return Err(format!(
                    "duplicate or reserved Flora patch plant ID {}",
                    plant.id
                ));
            }
            if !(0.25..=2.5).contains(&plant.scale)
                || !(0.0..=2.5).contains(&plant.flex)
                || plant.offset_m.iter().any(|c| !(-25.0..=25.0).contains(c))
            {
                return Err(format!(
                    "Flora patch plant {} is outside its edit range",
                    plant.id
                ));
            }
        }
        if let Some(edit) = self.leaf_edit
            && (!(0.0..=0.9).contains(&edit.cup_delta.abs())
                || !(-0.65..=0.65).contains(&edit.twist_delta_rad)
                || edit.anchor.rest_attachment_m.iter().any(|v| !v.is_finite()))
        {
            return Err("the hornbeam leaf correction is outside its edit range".into());
        }
        Ok(())
    }

    pub fn from_value(value: &IrValue) -> Result<Self, String> {
        let IrValue::String(json) = value else {
            return Err("Flora patch must be a JSON string".into());
        };
        let patch: Self = serde_json::from_str(json).map_err(|e| format!("Flora patch: {e}"))?;
        patch.validate()?;
        Ok(patch)
    }

    pub fn to_value(&self) -> Result<IrValue, String> {
        self.validate()?;
        serde_json::to_string(self)
            .map(IrValue::String)
            .map_err(|e| e.to_string())
    }

    pub fn from_node(node: &IrNode) -> Result<Option<Self>, String> {
        let Some(value) = node.properties.get(FLORA_PATCH_PROPERTY) else {
            return Ok(None);
        };
        if node.class_name != FLORA_TREE_CLASS || FloraRecipe::from_node(node)?.is_none() {
            return Err("attach the Flora patch to a tree with a saved Flora recipe".into());
        }
        Self::from_value(value).map(Some)
    }

    pub fn update_command(&self, node: &IrNode) -> Result<EditorCommand, String> {
        if node.class_name != FLORA_TREE_CLASS || FloraRecipe::from_node(node)?.is_none() {
            return Err("attach the Flora patch to a tree with a saved Flora recipe".into());
        }
        Ok(EditorCommand::SetProperty {
            node_id: node.id,
            key: FLORA_PATCH_PROPERTY.into(),
            old_value: node.properties.get(FLORA_PATCH_PROPERTY).cloned(),
            new_value: Some(self.to_value()?),
        })
    }
}
