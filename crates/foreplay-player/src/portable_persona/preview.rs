//! Single-character preview using the same pose and deformation path as Player.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use foreplay_ir::IrNode;
use foreplay_render::{
    HardwareDrawItem3D, ImportedPbrTextures, unified_pipeline::UnifiedAuthoredGroomDraw,
};

use super::{PersonaTissueMetrics, PortablePersonaScene, load_instance, load_take, stage_instance};

/// The skinned surfaces and optional bound groom at one preview time.
#[derive(Debug)]
pub struct PersonaClipFrame {
    pub meshes: Vec<(HardwareDrawItem3D, Option<Arc<ImportedPbrTextures>>)>,
    pub groom: Option<UnifiedAuthoredGroomDraw>,
}

/// An isolated playback clock. Preparing and previewing a clip leaves the input scene unchanged.
#[derive(Debug)]
pub struct PersonaClipPreview {
    scene: PortablePersonaScene,
    initial_node: IrNode,
    elapsed: f64,
}

impl PersonaClipPreview {
    /// Stage the selected clip from a pinned document or an imported local GLB.
    pub fn open(
        scene_path: Option<&Path>,
        source_path: &Path,
        node: &IrNode,
    ) -> Result<Self, String> {
        let instance = if node.properties.contains_key("persona_document") {
            let scene = scene_path.ok_or("Open the published character with its scene.")?;
            load_instance(scene, node)?
        } else {
            let bytes = std::fs::read(source_path).map_err(|error| error.to_string())?;
            let take = scene_path
                .map(|path| load_take(path, node))
                .transpose()?
                .flatten();
            stage_instance(node, 0, BTreeMap::new(), &bytes, None, take, None, None)?
        };
        Self::from_instance(node, instance)
    }

    /// Preview a transient GLB draft without publishing a character revision.
    pub fn open_glb_bytes(bytes: &[u8], node: &IrNode) -> Result<Self, String> {
        let instance = stage_instance(node, 0, BTreeMap::new(), bytes, None, None, None, None)?;
        Self::from_instance(node, instance)
    }

    fn from_instance(node: &IrNode, instance: super::PersonaInstance) -> Result<Self, String> {
        if instance.selected_clip().is_none() && instance.selected_take().is_none() {
            return Err("Choose a character animation or control take to preview.".into());
        }
        let mut scene = PortablePersonaScene {
            instances: BTreeMap::from([(node.id, instance)]),
            ..PortablePersonaScene::default()
        };
        scene.advance_actor(node, 0.0);
        Ok(Self {
            scene,
            initial_node: node.clone(),
            elapsed: 0.0,
        })
    }

    /// Advance the same secondary-motion clock used by the ordinary Player simulation.
    pub fn advance(&mut self, dt: f32) {
        if self.advance_clock(dt) {
            self.scene.advance_actor(&self.initial_node, self.elapsed);
        }
    }

    /// Drive the preview from an updated scene placement for the same actor.
    pub fn advance_for(&mut self, node: &IrNode, dt: f32) {
        if node.id == self.initial_node.id && self.advance_clock(dt) {
            self.scene.advance_actor(node, self.elapsed);
        }
    }

    fn advance_clock(&mut self, dt: f32) -> bool {
        if !dt.is_finite() || dt <= 0.0 {
            return false;
        }
        self.elapsed += f64::from(dt);
        true
    }

    pub fn elapsed_seconds(&self) -> f64 {
        self.elapsed
    }

    /// The active close-up regions. The spring path has no tetrahedral diagnostics.
    pub fn tissue_metrics(&self) -> Vec<PersonaTissueMetrics> {
        self.scene.instances[&self.initial_node.id]
            .playback
            .as_ref()
            .map_or_else(Vec::new, |playback| playback.tissue_metrics())
    }

    /// Source GLB node and primitive selectors in the same order as frame meshes.
    pub fn mesh_sources(&self) -> &[(usize, usize)] {
        &self.scene.instances[&self.initial_node.id].draw_sources
    }

    pub fn frame(&self, node: &IrNode) -> Result<PersonaClipFrame, String> {
        self.frame_at(node, self.elapsed)
    }

    /// Sample an authored clip at an arbitrary time if its geometry does not
    /// depend on a secondary-motion simulation history.
    pub fn kinematic_frame_at(
        &self,
        node: &IrNode,
        seconds: f64,
    ) -> Result<PersonaClipFrame, String> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err("Invalid character preview time.".into());
        }
        if self.scene.instances[&self.initial_node.id]
            .tissue_quality()
            .is_some()
        {
            return Err("This character needs a secondary-motion playback history.".into());
        }
        self.frame_at(node, seconds)
    }

    fn frame_at(&self, node: &IrNode, seconds: f64) -> Result<PersonaClipFrame, String> {
        if node.id != self.initial_node.id {
            return Err("The character changed while previewing its clip.".into());
        }
        let draws = self
            .scene
            .draws(node, seconds)
            .ok_or("The preview character is missing.")?;
        let (surfaces, maps): (Vec<_>, Vec<_>) = draws.map(|draw| (draw.item, draw.maps)).unzip();
        let groom = self.scene.groom_draw(node, &surfaces)?;
        Ok(PersonaClipFrame {
            meshes: surfaces.into_iter().zip(maps).collect(),
            groom,
        })
    }
}
