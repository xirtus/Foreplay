// SPDX-License-Identifier: GPL-3.0-only

//! Instinct `.fipack` (`FPACK01` / `FPACK02`) multi-bus router & UI state for
//! Super Persona Studio.
//!
//! Loads any `.fipack` pack, exposes its OSC/MIDI buses (`/rig/biped/core`,
//! `/rig/biped/aux`, `/rig/biped/anatomy`, `/rig/quadruped`, `/rig/arachnid`,
//! etc.) with per-bus enable/mute toggles, and routes strictly through
//! [`InstinctBus::route_checked`] and [`RigInstinct::predict_checked`] so
//! [`RigError::ClassMismatch`] prevents cross-class signals and
//! `/rig/biped/anatomy` stays silent unless the anatomy plugin is enabled.

use std::path::Path;

use bevy_math::{Quat, Vec3};
use foreplay_motion::pack::{InstinctPack, PackMetadata};
use foreplay_motion::rig_instinct::{
    InstinctBus, RigClass, RigError, RigInstinct,
};

/// Canonical OSC namespace for the separate pelvic/anatomy bus.
pub const ANATOMY_BUS_NAMESPACE: &str = "/rig/biped/anatomy";

/// Read-only descriptor for one bus in the loaded `.fipack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstinctBusEntry {
    pub namespace: String,
    pub rig_class: RigClass,
    pub schema_hash: u64,
    pub channel_count: usize,
    pub muted: bool,
    pub is_core_v1: bool,
}

/// Studio state managing a loaded `.fipack` (`FPACK01` or `FPACK02`) and its
/// isolated [`InstinctBus`] router.
#[derive(Clone, Debug, Default)]
pub struct SuperPersonaInstinctState {
    pub pack_path_input: String,
    pub metadata: Option<PackMetadata>,
    pub has_core_v1: bool,
    pub router: InstinctBus,
    pub anatomy_plugin_enabled: bool,
    pub last_status: Option<String>,
    pub last_error: Option<String>,
}

impl SuperPersonaInstinctState {
    /// Loads a `.fipack` (`FPACK01` or `FPACK02`) from disk.
    pub fn load_path(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let path_ref = path.as_ref();
        let pack = InstinctPack::load(path_ref)
            .map_err(|err| format!("failed to load '{}': {err}", path_ref.display()))?;
        self.pack_path_input = path_ref.display().to_string();
        self.install_pack(pack);
        Ok(())
    }

    /// Loads a `.fipack` (`FPACK01` or `FPACK02`) from raw bytes.
    pub fn load_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let pack = InstinctPack::from_bytes(bytes)
            .map_err(|err| format!("invalid .fipack bytes: {err}"))?;
        self.install_pack(pack);
        Ok(())
    }

    fn install_pack(&mut self, pack: InstinctPack) {
        let has_core_v1 = pack.core().is_some();
        let metadata = pack.metadata().clone();
        let mut router = pack.router();
        // Safety gate: `/rig/biped/anatomy` stays silent unless anatomy plugin is enabled.
        if !self.anatomy_plugin_enabled && router.get(ANATOMY_BUS_NAMESPACE).is_some() {
            router.set_muted(ANATOMY_BUS_NAMESPACE, true);
        }
        let bus_count = router.buses().len() + usize::from(has_core_v1);
        self.metadata = Some(metadata);
        self.has_core_v1 = has_core_v1;
        self.router = router;
        self.last_error = None;
        self.last_status = Some(format!(
            "Loaded .fipack ({bus_count} bus(es), anatomy_plugin={})",
            self.anatomy_plugin_enabled
        ));
    }

    /// Enables or disables the anatomy plugin, automatically muting
    /// `/rig/biped/anatomy` whenever disabled.
    pub fn set_anatomy_plugin_enabled(&mut self, enabled: bool) {
        self.anatomy_plugin_enabled = enabled;
        if self.router.get(ANATOMY_BUS_NAMESPACE).is_some() {
            self.router.set_muted(ANATOMY_BUS_NAMESPACE, !enabled);
        }
    }

    /// Sets mute state for `namespace`. Refuses to unmute `/rig/biped/anatomy`
    /// while `anatomy_plugin_enabled` is `false`.
    pub fn set_bus_muted(&mut self, namespace: &str, muted: bool) -> Result<(), String> {
        if namespace == ANATOMY_BUS_NAMESPACE && !muted && !self.anatomy_plugin_enabled {
            let msg = "cannot unmute /rig/biped/anatomy while anatomy plugin is disabled".to_string();
            self.last_error = Some(msg.clone());
            return Err(msg);
        }
        self.router.set_muted(namespace, muted);
        self.last_error = None;
        Ok(())
    }

    /// Returns all buses in the loaded `.fipack` in display order.
    #[must_use]
    pub fn bus_entries(&self) -> Vec<InstinctBusEntry> {
        let mut out = Vec::new();
        if self.has_core_v1 {
            out.push(InstinctBusEntry {
                namespace: "/rig/biped/core".to_string(),
                rig_class: RigClass::BipedCore,
                schema_hash: 0,
                channel_count: 22,
                muted: self.router.is_muted("/rig/biped/core"),
                is_core_v1: true,
            });
        }
        for bus in self.router.buses() {
            let ns = bus.namespace().to_string();
            let muted = self.router.is_muted(&ns)
                || (ns == ANATOMY_BUS_NAMESPACE && !self.anatomy_plugin_enabled);
            out.push(InstinctBusEntry {
                namespace: ns,
                rig_class: bus.rig_class().clone(),
                schema_hash: bus.schema_hash(),
                channel_count: bus.schema.channels.len(),
                muted,
                is_core_v1: false,
            });
        }
        out
    }

    /// Routes and predicts a single bus strictly through [`InstinctBus::route_checked`]
    /// and [`RigInstinct::predict_checked`], enforcing [`RigError::ClassMismatch`]
    /// and anatomy plugin isolation.
    pub fn predict_bus_checked(
        &self,
        namespace: &str,
        target_class: &RigClass,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Vec<(Quat, Option<Vec3>)>, RigError> {
        if namespace == ANATOMY_BUS_NAMESPACE && !self.anatomy_plugin_enabled {
            return Err(RigError::BusMuted(namespace.to_string()));
        }
        let bus: &RigInstinct = self.router.route_checked(namespace, target_class, None)?;
        bus.predict_checked(target_class, root, tips)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::pack::{PackLicense, PackMetadata};
    use foreplay_motion::rig_instinct::{RigChannel, RigInstinct, RigSchema};

    fn make_bus(class: RigClass, bone: &str) -> RigInstinct {
        let ch = RigChannel::new(
            &class,
            bone.into(),
            "root".into(),
            false,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        );
        let schema = RigSchema::new(class, "root".into(), 1.0, vec!["tip".into()], vec![ch]);
        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        RigInstinct {
            schema,
            mean: vec![0.0; in_dim],
            scale: vec![1.0; in_dim],
            sizes: vec![in_dim, out_dim],
            layers: vec![(vec![0.0; in_dim * out_dim], vec![0.0; out_dim])],
            sources: "open test".into(),
        }
    }

    #[test]
    fn fpack02_bus_isolation_and_anatomy_plugin_gate() {
        let buses = vec![
            make_bus(RigClass::BipedAux, "hair_root"),
            make_bus(RigClass::BipedAnatomy, "pelvis_tissue"),
            make_bus(RigClass::Quadruped, "tail_01"),
            make_bus(RigClass::Arachnid, "leg_fl_1"),
        ];
        let meta = PackMetadata {
            name: "multi-rig-test".into(),
            license: PackLicense::Open.as_str().into(),
            author: "test".into(),
            rig_mode: "multi-bus".into(),
            ..PackMetadata::default()
        };
        let pack = InstinctPack::new_multi_bus(meta, None, buses);
        let bytes = pack.to_bytes();

        let mut state = SuperPersonaInstinctState::default();
        state.load_bytes(&bytes).expect("load FPACK02");

        let entries = state.bus_entries();
        assert_eq!(entries.len(), 4);

        // `/rig/biped/anatomy` stays silent while `anatomy_plugin_enabled == false`.
        let anat_err = state
            .predict_bus_checked(
                "/rig/biped/anatomy",
                &RigClass::BipedAnatomy,
                (Vec3::ZERO, Quat::IDENTITY),
                &[],
            )
            .unwrap_err();
        assert!(matches!(anat_err, RigError::BusMuted(_)));
        assert!(state.set_bus_muted("/rig/biped/anatomy", false).is_err());

        // Cross-class routing returns `RigError::ClassMismatch`.
        let mismatch = state
            .predict_bus_checked(
                "/rig/quadruped",
                &RigClass::BipedAux,
                (Vec3::ZERO, Quat::IDENTITY),
                &[],
            )
            .unwrap_err();
        assert!(matches!(mismatch, RigError::ClassMismatch { .. }));

        // Matching class succeeds when unmuted.
        let ok = state
            .predict_bus_checked(
                "/rig/biped/aux",
                &RigClass::BipedAux,
                (Vec3::ZERO, Quat::IDENTITY),
                &[],
            )
            .expect("matching class routes cleanly");
        assert_eq!(ok.len(), 1);

        // Enabling anatomy plugin unmutes `/rig/biped/anatomy` and allows checked routing.
        state.set_anatomy_plugin_enabled(true);
        let anat_ok = state
            .predict_bus_checked(
                "/rig/biped/anatomy",
                &RigClass::BipedAnatomy,
                (Vec3::ZERO, Quat::IDENTITY),
                &[],
            )
            .expect("anatomy bus routes when plugin enabled");
        assert_eq!(anat_ok.len(), 1);
    }
}
