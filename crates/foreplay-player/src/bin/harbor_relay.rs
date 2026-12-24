// SPDX-License-Identifier: MPL-2.0
//! Harbor Relay, an independently playable Foreplay team sport.
#[path = "harbor_relay/game.rs"]
mod game;
#[path = "../native_mesh.rs"]
mod geometry;
#[path = "harbor_relay/land.rs"]
mod land;
#[path = "../showcase_mesh.rs"]
mod mesh;
#[path = "../native_trial.rs"]
mod native;
#[path = "harbor_relay/paint.rs"]
mod paint;
#[path = "../native_stage.rs"]
mod stage;
use game::{Game, Kit};
use std::path::PathBuf;
const TITLE: &str = "Harbor Relay";
fn scene(d: &wgpu::Device, f: wgpu::TextureFormat) -> Option<native::Draw> {
    Some(stage::scene(d, f))
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    gameplay: PathBuf,
    #[serde(default)]
    crowded: bool,
    #[serde(default)]
    style: Option<String>,
}
fn bundle() -> Result<Option<Settings>, String> {
    let path = std::env::current_exe().map_err(|e| e.to_string())?;
    let Some(dir) = path
        .parent()
        .filter(|p| p.ends_with("Contents/MacOS"))
        .and_then(|p| p.parent())
    else {
        return Ok(None);
    };
    let path = dir.join("Resources/Foreplay.json");
    if !path.try_exists().map_err(|e| e.to_string())? {
        return Ok(None);
    }
    let meta = path.symlink_metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > 32768 {
        return Err("Invalid Harbor Relay configuration".into());
    }
    let settings: Settings =
        serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if !settings.gameplay.is_absolute() {
        return Err("Specify an absolute gameplay folder".into());
    }
    Ok(Some(settings))
}
fn main() -> Result<(), String> {
    const HELP: &str = "harbor_relay [--original | --mounted | --profile FILE] [--crowded] [--trace] [--style moan|golden] [--verify | --capture DIR | --smoke]";
    let (mut variant, mut profile, mut capture, mut verify, mut frames) =
        (None, None, None, false, None);
    let mut style = None;
    let mut crowded = false;
    let mut trace = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--original" | "--mounted" if variant.is_none() => variant = Some(arg),
            "--profile" if variant.is_none() => {
                variant = Some(arg);
                profile = Some(PathBuf::from(args.next().ok_or(HELP)?));
            }
            "--trace" => trace = true,
            "--crowded" => crowded = true,
            "--style" if style.is_none() => style = Some(args.next().ok_or(HELP)?),
            "--verify" if !verify => verify = true,
            "--capture" if capture.is_none() => {
                capture = Some(PathBuf::from(args.next().ok_or(HELP)?))
            }
            "--smoke" if frames.is_none() => frames = Some(5),
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    if [verify, capture.is_some(), frames.is_some()]
        .into_iter()
        .filter(|f| *f)
        .count()
        > 1
    {
        return Err(HELP.into());
    }
    if profile.is_none() && variant.as_deref() != Some("--original") {
        let cfg = bundle()?;
        if style.is_none() {
            style = cfg.as_ref().and_then(|c| c.style.clone());
        }
        if variant.is_some() || cfg.is_some() {
            crowded |= cfg.as_ref().is_some_and(|c| c.crowded);
            let dir = std::env::var_os("FOREPLAY_LYRA_GAMEPLAY")
                .map(PathBuf::from)
                .or_else(|| cfg.map(|s| s.gameplay))
                .unwrap_or_else(game::private_dir);
            profile = Some(dir.join("objectives.bin"));
        }
    }
    let mut kit = Kit::load(profile.as_deref(), crowded)?;
    kit.trace = trace;
    kit.golden = match style.as_deref().unwrap_or("moan") {
        "moan" => false,
        "golden" => true,
        _ => return Err(HELP.into()),
    };
    native::run(kit, verify, capture, frames)
}
