// SPDX-License-Identifier: MPL-2.0
//! Mirrors Get Game Version (BP_GameInstance_Base.uasset) and
//! Get_Version_Text (WBP_GameVersion.uasset). The game instance is the
//! authority for the displayed version, including with the online subclass.
use super::{Path, bounded};
use serde::Deserialize;

const PREFIX: char = '/';
const DELIMITER: char = ' ';

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: u8,
    property_sha256: String,
    game_version: f64,
    stage: String,
    digits: usize,
    panels: [[f32; 4]; 2],
    prefix: char,
    delimiter: char,
}

#[derive(Debug)]
pub struct Version {
    pub number: String,
    pub stage: String,
    /// Startup, menu. Offsets from bottom right followed by panel size in
    /// authored canvas units. Golden folds the version into its own credits.
    pub panels: [[f32; 4]; 2],
}

// Mirrors Conv_DoubleToString (KismetStringLibrary.cpp) before the graph's
// split and substring operation. Keep at least one fractional digit and
// truncate the resulting string. Rounding to two places changes 1.239 to 1.24.
fn precision(value: f64, digits: usize) -> String {
    let cleaned = format!("{value:.6}");
    let (whole, frac) = cleaned.split_once('.').expect("finite version");
    let len = frac.trim_end_matches('0').len().max(1).min(digits);
    format!("{whole}.{}", &frac[..len])
}

pub(super) fn mount(root: &Path, properties: &str) -> Result<Option<Version>, String> {
    let path = root.join("identity.json");
    if !path.try_exists().map_err(|e| e.to_string())? {
        return Ok(None);
    }
    let data: Manifest =
        serde_json::from_slice(&bounded(&path, 1024)?).map_err(|e| e.to_string())?;
    if data.schema != 1
        || data.property_sha256 != properties
        || data.prefix != PREFIX
        || data.delimiter != DELIMITER
        || !data.game_version.is_finite()
        || !(0.0..10000.).contains(&data.game_version)
        || data.stage.chars().count() > 16
        || data
            .stage
            .chars()
            .any(|c| !c.is_ascii_alphanumeric() && c != ' ')
        || data.digits != 2
        || data.panels != [[0., 0., 150., 40.], [-5., -4., 150., 40.]]
    {
        return Err("Incompatible game version or console grammar".into());
    }
    Ok(Some(Version {
        number: precision(data.game_version, data.digits),
        stage: data.stage,
        panels: data.panels,
    }))
}

impl super::Project {
    pub fn game_version(&self) -> Option<&Version> {
        self.version.as_ref()
    }
}

/// Mirrors Split command on delimiter (BFL_Console_Command_Manager.uasset).
/// Registered names belong to the application. Preserve spaces and Unicode
/// after the first delimiter. Never dispatch an arbitrary engine command.
pub fn split_command(line: &str) -> Option<(&str, Option<&str>)> {
    let tail = line.strip_prefix(PREFIX)?;
    Some(match tail.split_once(DELIMITER) {
        Some((k, v)) => (k, Some(v)),
        None => (tail, None),
    })
}

/// Mirrors Try Complete Base Command (WBP_Chat_Panel.uasset).
pub fn suggestions<'a>(
    input: &'a str,
    allowed: &'a [&'a str],
) -> impl Iterator<Item = &'a str> + 'a {
    let prefix = input
        .strip_prefix(PREFIX)
        .filter(|s| !s.contains(DELIMITER));
    allowed.iter().copied().filter(move |candidate| {
        prefix.is_some()
            && candidate
                .get(..input.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(input))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_prefix_and_propose_only_registered_commands() {
        assert!(split_command("hey/there").is_none());
        assert_eq!(
            split_command("/w Hello  世界 /x"),
            Some(("w", Some("Hello  世界 /x")))
        );
        assert_eq!(split_command("/mute"), Some(("mute", None)));
        assert_eq!(split_command("/"), Some(("", None)));
        let allowed = ["/wave", "/whisper ", "/mute"];
        assert_eq!(
            suggestions("/W", &allowed).collect::<Vec<_>>(),
            ["/wave", "/whisper "]
        );
        for input in ["", "mute", "/w ", "/x", "/å", " /w"] {
            assert_eq!(suggestions(input, &allowed).count(), 0);
        }
    }
    #[test]
    fn version_preserves_precision_then_truncates() {
        assert_eq!(precision(5.0, 2), "5.0");
        assert_eq!(precision(4.23999, 2), "4.23");
        assert_eq!(precision(4.099, 2), "4.09");
        assert_eq!(precision(4.0, 2), "4.0");
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn mounted_version_comes_from_the_active_instance() -> Result<(), String> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = super::super::Project::mount(&path)?;
        let v = p.game_version().ok_or("Missing identity")?;
        assert_eq!(v.number, "5.0");
        assert!(v.stage.is_empty());
        assert!(mount(&path, "stale").is_err());
        Ok(())
    }
}
