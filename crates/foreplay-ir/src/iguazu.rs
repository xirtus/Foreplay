// SPDX-License-Identifier: MPL-2.0
//! Iguazu: GPU particle recipes and the scene node that carries one.
//!
//! Iguazu is the new name of Continuum. Write new code against the names here; the `Continuum*`
//! names stay as they are until every caller has moved. Stored data does not change: recipe
//! schema ids, property names and digests keep their old spelling so saved scenes still load.

/// Class name of the scene node that places an Iguazu effect. Scenes may use this or the older
/// [`crate::CONTINUUM_EFFECT_NODE_CLASS`]; both mean the same node.
pub const IGUAZU_EFFECT_NODE_CLASS: &str = "IguazuEffect3D";

/// True for either spelling of the effect node's class name.
#[must_use]
pub fn is_iguazu_effect_class(class_name: &str) -> bool {
    class_name == IGUAZU_EFFECT_NODE_CLASS || class_name == crate::CONTINUUM_EFFECT_NODE_CLASS
}

pub use crate::continuum_recipe::{
    CONTINUUM_CANONICAL_SOURCE_REVISION as IGUAZU_CANONICAL_SOURCE_REVISION,
    CONTINUUM_EFFECT_DEFAULT_ENABLED as IGUAZU_EFFECT_DEFAULT_ENABLED,
    CONTINUUM_EFFECT_ENABLED_PROPERTY as IGUAZU_EFFECT_ENABLED_PROPERTY,
    CONTINUUM_EFFECT_RECIPE_PROPERTY as IGUAZU_EFFECT_RECIPE_PROPERTY,
    CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY as IGUAZU_EFFECT_RENDER_RADIUS_SCALE_PROPERTY,
    CONTINUUM_PROOF_SOURCE_REVISION as IGUAZU_PROOF_SOURCE_REVISION,
    CONTINUUM_RECIPE_FORMAT_VERSION as IGUAZU_RECIPE_FORMAT_VERSION,
    CONTINUUM_RECIPE_KIND as IGUAZU_RECIPE_KIND,
    CONTINUUM_RECIPE_SCHEMA as IGUAZU_RECIPE_SCHEMA,
    ContinuumBudget as IguazuBudget,
    ContinuumBudgetTier as IguazuBudgetTier,
    ContinuumCapability as IguazuCapability,
    ContinuumEffectNode as IguazuEffectNode,
    ContinuumEffectRecipeSource as IguazuEffectRecipeSource,
    ContinuumEmitterConfigValues as IguazuEmitterConfigValues,
    ContinuumEmitterRecipe as IguazuEmitterRecipe,
    ContinuumEmitterShape as IguazuEmitterShape,
    ContinuumFallback as IguazuFallback,
    ContinuumForces as IguazuForces,
    ContinuumLengthUnit as IguazuLengthUnit,
    ContinuumRecipe as IguazuRecipe,
    ContinuumRecipeError as IguazuRecipeError,
    ContinuumRibbonRecipe as IguazuRibbonRecipe,
    ContinuumTimeUnit as IguazuTimeUnit,
    ContinuumUnits as IguazuUnits,
};

#[cfg(test)]
mod tests {
    use super::{IGUAZU_EFFECT_NODE_CLASS, IguazuEffectNode, IguazuEffectRecipeSource};
    use crate::{CONTINUUM_EFFECT_NODE_CLASS, NodeId, get_node_class};

    #[test]
    fn both_spellings_of_the_scene_node_load_the_same_effect() {
        let effect = IguazuEffectNode {
            recipe: IguazuEffectRecipeSource::Path("res://ember.json".into()),
            enabled: true,
            render_radius_scale: Some(2.0),
        };
        let mut node = effect.to_ir_node(NodeId::new(7, 1).expect("a real id"), "embers");
        for class in [CONTINUUM_EFFECT_NODE_CLASS, IGUAZU_EFFECT_NODE_CLASS] {
            node.class_name = class.to_owned();
            assert_eq!(IguazuEffectNode::from_node(&node), Ok(Some(effect.clone())), "{class}");
            assert!(get_node_class(class).is_some(), "{class} is in the node catalog");
        }
        node.class_name = "Node3D".to_owned();
        assert!(IguazuEffectNode::from_node(&node).is_err(), "a recipe on any other node is refused");
    }
}
