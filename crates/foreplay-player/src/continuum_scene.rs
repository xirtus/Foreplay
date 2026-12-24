// SPDX-License-Identifier: MPL-2.0
//! Scene-authored Continuum effect binding: a persistent `ContinuumEffect3D` `IrNode` is
//! resolved into the `PlayerRuntime`'s resident [`ContinuumParticleProducer`].
//!
//! This is the scene/cook-data path that replaces the proof-only
//! `PlayerRuntime::attach_continuum_particle_effect(...)` call for authored scenes. The IR owns
//! the persisted representation (`foreplay_ir::ContinuumEffectNode` and the
//! `foreplay.ir.continuum-recipe/v1` asset it references); this module owns the one load hook
//! the runtime performs during scene sync:
//!
//! ```text
//! IrScene node `ContinuumEffect3D`
//!   property continuum_recipe = ResourcePath("res://.../recipe.json") | inline recipe JSON
//!   property continuum_enabled = true|false                     (optional, default true)
//!   property continuum_render_radius_scale = 0.16               (optional, renderer-only)
//!     -> PlayerRuntime::new -> sync_continuum_effect_from_scene
//!          -> resolve path against the asset root
//!          -> ContinuumParticleProducer::from_path / from_json_str (validates the recipe)
//!          -> runtime owns the producer; unified_scene_input calls frame_input every frame
//! ```
//!
//! The existing explicit attach API is unchanged and still wins if called after scene sync.
//! The runtime still owns exactly one producer, so a scene with more than one
//! `ContinuumEffect3D` node is an explicit error (fail closed: nothing is attached, the error is
//! reported through `PlayerRuntime::continuum_scene_error`).

use std::path::{Path, PathBuf};

use foreplay_ir::{
    CONTINUUM_EFFECT_NODE_CLASS, ContinuumEffectNode, ContinuumEffectRecipeSource, IrScene, NodeId,
};

use crate::continuum_producer::ContinuumParticleProducer;

/// Receipt-friendly record of what scene sync actually resolved into the runtime producer.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuumSceneBinding {
    /// Node that carried the binding (the persistent scene identity).
    pub node_id: NodeId,
    /// Node display name (e.g. `EmberShell`).
    pub node_name: String,
    /// Authored reference as stored in the node (resource path text or the inline document).
    pub recipe_reference: String,
    /// The filesystem path the authored resource path resolved to (`None` for inline recipes).
    pub resolved_recipe_path: Option<PathBuf>,
    /// `ContinuumRecipe::asset_id` of the loaded recipe.
    pub recipe_id: String,
    /// SHA-256 of the recipe source document (file bytes for a path, canonical JSON for inline).
    pub recipe_sha256: String,
    /// SHA-256 of the immutable resident particle seed built from the recipe.
    pub seed_sha256: String,
    /// Whether the scene-defined producer starts enabled (from `continuum_enabled`).
    pub enabled: bool,
    /// Renderer-only billboard radius multiplier carried by the producer (default 1.0).
    pub render_radius_scale: f32,
}

/// How a `continuum_recipe` reference was interpreted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinuumRecipeReferenceKind {
    /// A filesystem/`res://` path to a recipe document.
    AssetPath,
    /// An inline `foreplay.ir.continuum-recipe/v1` JSON document.
    InlineDocument,
}

impl ContinuumSceneBinding {
    /// Whether the recipe came from a path reference or an inline document.
    #[must_use]
    pub const fn reference_kind(&self) -> ContinuumRecipeReferenceKind {
        if self.resolved_recipe_path.is_some() {
            ContinuumRecipeReferenceKind::AssetPath
        } else {
            ContinuumRecipeReferenceKind::InlineDocument
        }
    }
}

/// Resolve a `continuum_recipe` path reference against the runtime's asset root.
///
/// Rules (deterministic, no implicit filesystem search):
/// * `res://foo/bar.json` -> `asset_root/foo/bar.json` (project-root relative; `res://` itself
///   is never passed to the filesystem);
/// * an absolute path is used as-is;
/// * any other relative path is joined to `asset_root`.
///
/// Existence/parse/validation is the caller's job (`ContinuumParticleProducer::from_path`).
pub fn resolve_continuum_recipe_path(
    authored: &str,
    asset_root: &Path,
) -> Result<PathBuf, String> {
    let authored = authored.trim();
    if authored.is_empty() {
        return Err("empty continuum_recipe path".into());
    }
    let relative = authored.strip_prefix("res://").unwrap_or(authored);
    if relative.is_empty() {
        return Err(format!("continuum_recipe path `{authored}` has no file component"));
    }
    let path = Path::new(relative);
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(asset_root.join(path))
    }
}

/// Resolve the scene's persistent `ContinuumEffect3D` node(s) into a producer.
///
/// * `Ok(None)` — the scene declares no `ContinuumEffect3D` node.
/// * `Ok(Some((producer, binding)))` — the one authored effect, loaded and validated with its
///   `enabled` / `render_radius_scale` properties applied.
/// * `Err(message)` — malformed binding, missing/ambiguous nodes, or a recipe that failed
///   validation. The caller must fail closed (attach nothing) and record the message.
pub fn resolve_scene_continuum_effect(
    scene: &IrScene,
    asset_root: &Path,
) -> Result<Option<(ContinuumParticleProducer, ContinuumSceneBinding)>, String> {
    let mut nodes: Vec<(&foreplay_ir::IrNode, ContinuumEffectNode)> = Vec::new();
    for node in scene.nodes.values() {
        if let Some(effect) = ContinuumEffectNode::from_node(node)? {
            nodes.push((node, effect));
        }
    }
    let Some((node, effect)) = nodes.first() else {
        return Ok(None);
    };
    if nodes.len() > 1 {
        let ids: Vec<String> = nodes
            .iter()
            .map(|(node, _)| format!("`{}` {:?}", node.name, node.id))
            .collect();
        return Err(format!(
            "scene `{}` declares {} {CONTINUUM_EFFECT_NODE_CLASS} nodes ({}) but one PlayerRuntime \
             owns one Continuum producer; keep exactly one",
            scene.name,
            nodes.len(),
            ids.join(", ")
        ));
    }
    let node = *node;
    let (producer, recipe_reference, resolved_recipe_path) = match &effect.recipe {
        ContinuumEffectRecipeSource::Path(authored) => {
            let resolved = resolve_continuum_recipe_path(authored, asset_root)?;
            let producer = ContinuumParticleProducer::from_path(&resolved).map_err(|error| {
                format!(
                    "{CONTINUUM_EFFECT_NODE_CLASS} `{}` recipe `{}` (resolved to `{}`): {error}",
                    node.name,
                    authored,
                    resolved.display()
                )
            })?;
            (producer, authored.clone(), Some(resolved))
        }
        ContinuumEffectRecipeSource::Document(document) => {
            let producer = ContinuumParticleProducer::from_json_str(document).map_err(|error| {
                format!(
                    "{CONTINUUM_EFFECT_NODE_CLASS} `{}` inline continuum_recipe: {error}",
                    node.name
                )
            })?;
            (producer, "<inline continuum_recipe>".to_string(), None)
        }
    };
    let mut producer = producer;
    producer.set_enabled(effect.enabled);
    if let Some(scale) = effect.render_radius_scale {
        producer.set_render_radius_scale(scale).map_err(|error| {
            format!(
                "{CONTINUUM_EFFECT_NODE_CLASS} `{}` continuum_render_radius_scale: {error}",
                node.name
            )
        })?;
    }
    let binding = ContinuumSceneBinding {
        node_id: node.id,
        node_name: node.name.clone(),
        recipe_reference,
        resolved_recipe_path,
        recipe_id: producer.recipe_id().to_string(),
        recipe_sha256: producer.recipe_sha256().to_string(),
        seed_sha256: producer.seed_sha256().to_string(),
        enabled: producer.enabled(),
        render_radius_scale: producer.render_radius_scale(),
    };
    Ok(Some((producer, binding)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn res_paths_resolve_against_the_asset_root_and_absolutes_stay_absolute() {
        let root = Path::new("/tmp/foreplay-project");
        assert_eq!(
            resolve_continuum_recipe_path("res://effects/ember.json", root).unwrap(),
            PathBuf::from("/tmp/foreplay-project/effects/ember.json")
        );
        assert_eq!(
            resolve_continuum_recipe_path("effects/ember.json", root).unwrap(),
            PathBuf::from("/tmp/foreplay-project/effects/ember.json")
        );
        assert_eq!(
            resolve_continuum_recipe_path("/abs/ember.json", root).unwrap(),
            PathBuf::from("/abs/ember.json")
        );
        assert!(resolve_continuum_recipe_path("", root).is_err());
        assert!(resolve_continuum_recipe_path("res://", root).is_err());
    }

    #[test]
    fn inline_recipe_node_resolves_without_io_and_defaults_to_enabled() {
        use foreplay_ir::{ContinuumRecipe, IrScene, NodeId};
        let recipe = ContinuumRecipe::ember();
        let effect = ContinuumEffectNode::from_inline_recipe(&recipe).unwrap();
        let id = NodeId::new(0, 1).unwrap();
        let mut scene = IrScene::new("Inline");
        scene.nodes.insert(id, effect.to_ir_node(id, "InlineEmber"));
        let (producer, binding) =
            resolve_scene_continuum_effect(&scene, Path::new("/nonexistent")).unwrap().unwrap();
        assert_eq!(
            binding.reference_kind(),
            ContinuumRecipeReferenceKind::InlineDocument
        );
        assert_eq!(binding.node_id, id);
        assert_eq!(binding.node_name, "InlineEmber");
        assert_eq!(binding.recipe_id, recipe.asset_id);
        assert!(binding.enabled);
        assert_eq!(binding.render_radius_scale, 1.0);
        assert_eq!(producer.particle_count(), 160);
        assert!(producer.enabled());
    }

    #[test]
    fn two_effect_nodes_are_an_explicit_error_rather_than_a_silent_pick() {
        use foreplay_ir::{ContinuumRecipe, IrScene, NodeId};
        let effect = ContinuumEffectNode::from_inline_recipe(&ContinuumRecipe::ember()).unwrap();
        let mut scene = IrScene::new("TwoEffects");
        for index in 0..2 {
            let id = NodeId::new(index, 1).unwrap();
            scene
                .nodes
                .insert(id, effect.to_ir_node(id, format!("Ember{index}")));
        }
        let error = resolve_scene_continuum_effect(&scene, Path::new(".")).unwrap_err();
        assert!(error.contains("2 ContinuumEffect3D nodes"), "{error}");
        assert!(error.contains("one PlayerRuntime"), "{error}");
    }
}
