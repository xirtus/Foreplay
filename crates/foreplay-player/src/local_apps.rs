// SPDX-License-Identifier: MPL-2.0
//! Signed desktop launcher settings. Only local developer bundles opt in.
//! References stay outside the application, and no environment is mutated.
use std::path::{Path, PathBuf};

#[derive(Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Mounts {
    archive: Option<PathBuf>,
    #[serde(default)]
    wayfarer: bool,
    traffic: Option<PathBuf>,
    models: Option<PathBuf>,
    fernbank_overrides: Option<PathBuf>,
}

fn parse(bytes: &[u8]) -> Result<Mounts, String> {
    let m: Mounts = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if [&m.archive, &m.traffic, &m.models, &m.fernbank_overrides]
        .into_iter()
        .flatten()
        .any(|v| !v.is_absolute())
    {
        return Err("Bundle mount paths must be absolute".to_owned());
    }
    if m.wayfarer && m.archive.is_none() {
        return Err("Wayfarer requires a mounted project".into());
    }
    Ok(m)
}

fn bundle(name: &str) -> Result<Option<Mounts>, String> {
    let path = std::env::current_exe().map_err(|e| e.to_string())?;
    if path.file_stem() != Some(std::ffi::OsStr::new(name)) {
        return Ok(None);
    }
    let Some(contents) = path.parent().and_then(Path::parent) else {
        return Ok(None);
    };
    if contents.file_name() != Some(std::ffi::OsStr::new("Contents")) {
        return Ok(None);
    }
    let file = contents.join("Resources/Foreplay.json");
    let meta = file
        .symlink_metadata()
        .map_err(|e| format!("{} ({e})", file.display()))?;
    if !meta.is_file() || meta.len() > 32768 {
        return Err("Invalid local Foreplay bundle settings".into());
    }
    parse(&std::fs::read(file).map_err(|e| e.to_string())?).map(Some)
}

pub(crate) fn traffic() -> Option<PathBuf> {
    std::env::var_os("FOREPLAY_TRAFFIC_MODELS")
        .map(PathBuf::from)
        .or_else(|| bundle("coastal-trials").ok().flatten()?.traffic)
}
pub(crate) fn models() -> Option<PathBuf> {
    std::env::var_os("FOREPLAY_TRIAL_MODELS")
        .map(PathBuf::from)
        .or_else(|| bundle("coastal-trials").ok().flatten()?.models)
}

fn apply_launch_args(
    args: &mut Vec<String>,
    is_fernbank: bool,
    mounts: Mounts,
) -> Result<(), String> {
    if mounts.wayfarer && !args.iter().any(|a| a == "--wayfarer") {
        args.push("--wayfarer".into());
    }
    if !args.iter().any(|a| a == "--hyper" || a == "--fernbank") {
        args.push(if is_fernbank { "--fernbank" } else { "--hyper" }.into());
    }
    if is_fernbank
        && !args.iter().any(|a| a == "--fernbank-overrides")
        && std::env::var_os("FOREPLAY_FERNBANK_OVERRIDES").is_none()
        && let Some(overrides) = mounts.fernbank_overrides
    {
        args.push("--fernbank-overrides".into());
        args.push(
            overrides
                .into_os_string()
                .into_string()
                .map_err(|_| "Invalid overrides path")?,
        );
    }
    if !args.iter().any(|a| a == "--mount")
        && std::env::var_os("FOREPLAY_HYPER_ARCHIVE").is_none()
    {
        let archive = mounts
            .archive
            .ok_or("Missing project archive in app settings")?;
        args.push("--mount".into());
        args.push(
            archive
                .into_os_string()
                .into_string()
                .map_err(|_| "Invalid mount path")?,
        );
    }
    Ok(())
}

pub(crate) fn launch(args: &mut Vec<String>) -> Result<(), String> {
    let project = match bundle("fernbank")? {
        Some(settings) => Some((true, settings)),
        None => bundle("hyper-foreplay")?.map(|settings| (false, settings)),
    };
    if let Some((is_fernbank, mounts)) = project {
        apply_launch_args(args, is_fernbank, mounts)?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn never_resolve_local_project_paths_against_finder() {
        assert!(parse(br#"{"archive":"../../temp"}"#).is_err());
        assert!(parse(br#"{"traffic":"."}"#).is_err());
        assert!(parse(br#"{"fernbank_overrides":"relative/overrides"}"#).is_err());
        assert!(parse(br#"{"unrecognized":null}"#).is_err());
        let here = std::env::current_dir().unwrap();
        assert!(parse(br#"{"wayfarer":true}"#).is_err());
        assert!(
            parse(
                &serde_json::to_vec(&serde_json::json!({"archive":here,"wayfarer":true})).unwrap()
            )
            .unwrap()
            .wayfarer
        );
        let config = serde_json::json!({"models":here,"fernbank_overrides":here});
        let parsed = parse(&serde_json::to_vec(&config).unwrap()).unwrap();
        assert_eq!(parsed.models, Some(here.clone()));
        assert_eq!(parsed.fernbank_overrides, Some(here.clone()));

        let mut fernbank_args = vec!["fernbank".to_string()];
        apply_launch_args(
            &mut fernbank_args,
            true,
            Mounts {
                archive: Some(here.clone()),
                fernbank_overrides: Some(here.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(fernbank_args.iter().any(|a| a == "--fernbank"));
        assert!(!fernbank_args.iter().any(|a| a == "--hyper"));
        assert!(fernbank_args.iter().any(|a| a == "--fernbank-overrides"));

        let mut hyper_args = vec!["hyper-foreplay".to_string()];
        apply_launch_args(
            &mut hyper_args,
            false,
            Mounts {
                archive: Some(here.clone()),
                fernbank_overrides: Some(here),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(hyper_args.iter().any(|a| a == "--hyper"));
        assert!(!hyper_args.iter().any(|a| a == "--fernbank"));
        assert!(!hyper_args.iter().any(|a| a == "--fernbank-overrides"));
    }
}
