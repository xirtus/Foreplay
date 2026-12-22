// SPDX-License-Identifier: GPL-3.0-only
//! Smallest editor surface for the persistent Continuum scene node (Wave M G4p).
//!
//! The authored state lives in `foreplay-ir` (a `ContinuumEffect3D` `IrNode` whose
//! `continuum_recipe` property is a `ResourcePath` to a `foreplay.ir.continuum-recipe/v1`
//! document, or inline recipe JSON). This module is the editor-side entry point: insertion goes
//! through [`ForeplayEditorApp::execute_command`] / `EditorCommand::InsertNode`, so undo,
//! redo, history, and the AI/harness command bus behave exactly like any other scene mutation.
//!
//! No dedicated inspector panel is added. The node appears in the scene tree like any other
//! node; change its recipe with a normal `EditorCommand::SetProperty` on `continuum_recipe`
//! (or edit the `.fscn` property), and toggle `continuum_enabled` / resize with
//! `continuum_render_radius_scale`. `PlayerRuntime::new` resolves the node's recipe at scene
//! sync; see `crates/foreplay-player/src/continuum_scene.rs`.

use foreplay_ir::{ContinuumEffectNode, ContinuumEffectRecipeSource, NodeId};

use crate::ForeplayEditorApp;

/// Decode the node binding that [`insert_continuum_effect_node`] authors.
#[must_use]
pub fn continuum_effect_node(
    recipe_resource_path: &str,
    enabled: bool,
    render_radius_scale: Option<f32>,
) -> ContinuumEffectNode {
    ContinuumEffectNode {
        recipe: ContinuumEffectRecipeSource::Path(recipe_resource_path.to_string()),
        enabled,
        render_radius_scale,
    }
}

/// Insert a persistent `ContinuumEffect3D` node through the editor command bus.
///
/// `recipe_resource_path` is the same `res://...` (project-root relative) or absolute path the
/// runtime resolves at scene sync. Returns the binding that was inserted (the node itself is in
/// `app.session.tree.active_scene.nodes[id]`).
pub fn insert_continuum_effect_node(
    app: &mut ForeplayEditorApp,
    id: NodeId,
    name: &str,
    recipe_resource_path: &str,
    enabled: bool,
    render_radius_scale: Option<f32>,
) -> ContinuumEffectNode {
    let effect = continuum_effect_node(recipe_resource_path, enabled, render_radius_scale);
    app.execute_command(effect.insert_command(id, name));
    effect
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::CONTINUUM_EFFECT_NODE_CLASS;

    #[test]
    fn insert_continuum_effect_node_goes_through_editor_command_and_undo() {
        let mut app = ForeplayEditorApp::new("ContinuumNodeEditor");
        let before = app.session.tree.active_scene.nodes.len();
        let id = NodeId::new(42, 1).unwrap();
        let effect = insert_continuum_effect_node(
            &mut app,
            id,
            "EmberShell",
            "res://docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json",
            true,
            Some(0.16),
        );
        let node = app
            .session
            .tree
            .active_scene
            .nodes
            .get(&id)
            .expect("ContinuumEffect3D inserted through EditorCommand");
        assert_eq!(node.class_name, CONTINUUM_EFFECT_NODE_CLASS);
        assert_eq!(ContinuumEffectNode::from_node(node).unwrap(), Some(effect));
        assert_eq!(app.session.tree.active_scene.nodes.len(), before + 1);

        app.undo();
        assert!(
            app.session.tree.active_scene.nodes.get(&id).is_none(),
            "the insert is a normal undoable EditorCommand"
        );
    }
}
