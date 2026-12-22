// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_InteractionPad_OpenLevel::OpenLevelBySoftObjectPtr in
//! LI_LoadingScreens. The presentation layer owns the return latch. Querying
//! this contact never consumes a gameplay action or changes the save.
use super::*;

#[derive(Debug, Default, Clone)]
pub(super) struct Portal {
    pub(super) volume: Option<(Vec3, f32)>,
    pub(super) inside: bool,
}
impl Portal {
    pub(super) fn load(scene: &IrScene) -> Result<Self, String> {
        let mut result = Self::default();
        for n in scene
            .nodes
            .values()
            .filter(|n| n.class_name == "BP_InteractionPad_OpenLevel_C")
        {
            let p = &n.properties;
            if p.get("package_id") != Some(&IrValue::I64(9113))
                || p.get("export_id") != Some(&IrValue::I64(21))
                || p.get("hidden") == Some(&IrValue::Bool(true))
            {
                continue;
            }
            let Some(IrValue::String(fields)) = p.get("fields") else {
                return Err("Missing destination".into());
            };
            let values: serde_json::Value =
                serde_json::from_str(fields).map_err(|e| e.to_string())?;
            if values["Level To Open"]["WorldAsset"][1] != "Map_LoadingScreenOverview"
                || result.volume.is_some()
            {
                return Err("Unexpected loading portal".into());
            }
            result.volume = Some(social::sphere(p, 110., 100.)?);
        }
        Ok(result)
    }
}
impl PlayState {
    pub fn has_loading_portal(&self) -> bool {
        self.portal.volume.is_some()
    }
    /// Standalone only. Open on the rising edge; require exit before reopening.
    pub fn loading_request(&self) -> Option<u32> {
        (self.portal.inside
            && !self.in_room
            && self.walking()
            && self.respawn_seconds().is_none()
            && self.cinematic().is_none())
        .then_some(14008)
    }
}
