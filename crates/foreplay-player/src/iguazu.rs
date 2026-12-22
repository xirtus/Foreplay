// SPDX-License-Identifier: MPL-2.0
//! Iguazu in the player: the producer that runs a recipe, and the binding to a scene node.
//!
//! Iguazu is the new name of Continuum. Write new code against the names here; the `Continuum*`
//! names stay as they are until every caller has moved.

pub use crate::continuum_producer::{
    CONTINUUM_IR_RECIPE_JSON as IGUAZU_IR_RECIPE_JSON,
    CONTINUUM_IR_RECIPE_PATH as IGUAZU_IR_RECIPE_PATH,
    CONTINUUM_PRODUCER_RECIPE_SCHEMA as IGUAZU_PRODUCER_RECIPE_SCHEMA,
    ContinuumParticleProducer as IguazuParticleProducer,
    ContinuumProducerStats as IguazuProducerStats,
    ContinuumRecipePlayerBridge as IguazuRecipePlayerBridge,
    continuum_recipe_emitter_config as iguazu_recipe_emitter_config,
    continuum_recipe_seed_input as iguazu_recipe_seed_input,
};
pub use crate::continuum_scene::{
    ContinuumRecipeReferenceKind as IguazuRecipeReferenceKind,
    ContinuumSceneBinding as IguazuSceneBinding,
    resolve_continuum_recipe_path as resolve_iguazu_recipe_path,
    resolve_scene_continuum_effect as resolve_scene_iguazu_effect,
};
pub use crate::continuum_producer::SustainedEmission;
