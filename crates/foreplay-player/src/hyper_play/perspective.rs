// SPDX-License-Identifier: MPL-2.0
//! LI_FirstPerson actor 32. BP_Example_CameraMode::HandleExample calls the
//! parameterless Switch Camera Mode event. CameraMode is annotation only.
use super::*;

#[derive(Debug, Default)]
pub(super) struct Control {
    pub(super) center: Option<Vec3>,
    pub(super) focused: bool,
}
impl Control {
    pub(super) fn load(scene: &IrScene) -> Result<Self, String> {
        let mut result = Self::default();
        for n in scene
            .nodes
            .values()
            .filter(|n| n.class_name == "BP_Example_CameraMode_C")
        {
            let p = &n.properties;
            if p.get("package_id") != Some(&IrValue::I64(1683))
                || p.get("export_id") != Some(&IrValue::I64(32))
                || p.get("hidden") == Some(&IrValue::Bool(true))
            {
                continue;
            }
            let Some(IrValue::String(fields)) = p.get("fields") else {
                return Err("Missing camera control".into());
            };
            let values: serde_json::Value =
                serde_json::from_str(fields).map_err(|e| e.to_string())?;
            let center = social::matrix(p)?.transform_point3(Vec3::Z * 75.);
            if !center.is_finite()
                || result.center.replace(center).is_some()
                || values["CameraMode"] != "E_Camera_Mode::NewEnumerator4"
            {
                return Err("Invalid camera switch".into());
            }
        }
        Ok(result)
    }
}
impl PlayState {
    pub(crate) fn camera_focus(&mut self, feet: Vec3) {
        self.portal.inside = self
            .portal
            .volume
            .is_some_and(|(c, r)| social::overlaps(feet, c, r));
        self.perspective.focused = self
            .perspective
            .center
            .is_some_and(|pos| feet.distance_squared(pos) < 9.);
    }
    pub fn at_camera_switch(&self) -> bool {
        self.walking()
            && self.near.is_none()
            && self.perspective.focused
            && !self.showing_sequence()
    }
}
