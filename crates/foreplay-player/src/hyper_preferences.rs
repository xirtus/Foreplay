// SPDX-License-Identifier: MPL-2.0
//! Desktop settings are independent of the campaign and protected by the
//! same compare-and-publish protocol. Galleries always use defaults.
use crate::{hyper_keys::Overrides, hyper_widgets::settings::Options};
use foreplay_platform::save_slot::SaveSlot;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, PartialEq, Clone, Default, Debug)]
pub(crate) struct Values {
    pub options: Options,
    pub keys: Overrides,
    #[serde(default)]
    pub secondary: bool,
}
pub(crate) struct Preferences {
    pub live: Values,
    applied: Values,
    slot: Option<SaveSlot>,
    revision: u64,
}
impl Preferences {
    pub(crate) fn open(isolated: bool, min: f32, max: f32) -> Self {
        if !isolated {
            match SaveSlot::user("Foreplay", "gds-settings")
                .map_err(|e| e.to_string())
                .and_then(|slot| Self::load(Some(slot), min, max))
            {
                Ok(good) => return good,
                Err(e) => {
                    eprintln!("Could not open local settings, changes will last this session. {e}")
                }
            }
        }
        Self::load(None, min, max).expect("no persistent storage")
    }
    fn load(slot: Option<SaveSlot>, min: f32, max: f32) -> Result<Self, String> {
        let versions = if let Some(s) = &slot {
            s.candidates().map_err(|e| e.to_string())?
        } else {
            Vec::new()
        };
        let revision = versions.first().map_or(0, |v| v.revision);
        let mut live = if versions.is_empty() {
            Values::default()
        } else {
            versions
                .iter()
                .find_map(|v| {
                    if v.payload.len() > 65536 {
                        return None;
                    }
                    serde_json::from_slice::<Values>(&v.payload)
                        .ok()
                        .filter(|p| p.keys.len() <= 15)
                })
                .ok_or("No compatible settings")?
        };
        live.options.validate(min, max);
        Ok(Self {
            applied: live.clone(),
            live,
            slot,
            revision,
        })
    }
    pub(crate) fn is_default_unpersisted(&self) -> bool {
        self.revision == 0
    }
    pub(crate) fn persist(&mut self) -> Result<(), String> {
        if self.applied == self.live {
            return Ok(());
        }
        if let Some(s) = &self.slot {
            let bytes = serde_json::to_vec(&self.live).map_err(|e| e.to_string())?;
            self.revision = s
                .publish(self.revision, &bytes)
                .map_err(|e| format!("Could not save preferences. {e}"))?;
        }
        self.applied = self.live.clone();
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_preferences_survive_restart_protect_concurrent_editor_and_fall_back() {
        let dir = std::env::temp_dir().join(format!(
            "foreplay-gds-prefs-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let slot = || SaveSlot::in_directory(&dir, "prefs").unwrap();
        let load = || Preferences::load(Some(slot()), 1., 5.).unwrap();
        let mut a = load();
        let mut b = load();
        a.persist().unwrap();
        assert!(slot().candidates().unwrap().is_empty());
        a.live.options.shadows = false;
        a.live.keys.insert("W".into(), "P".into());
        a.persist().unwrap();
        assert_eq!(load().live, a.live);
        b.live.options.walk = true;
        assert!(b.persist().is_err());
        slot().publish(1, b"unreadable").unwrap();
        let mut repaired = load();
        assert_eq!(repaired.live, a.live);
        repaired.live.options.shadows = true;
        repaired.persist().unwrap();
        assert_eq!(repaired.revision, 3);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
