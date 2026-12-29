// SPDX-License-Identifier: MPL-2.0
//! Run the same data-only launch contract as a generated game. Opening a
//! project never executes its Rust sources, Cargo configuration or scripts.
use std::path::PathBuf;

fn project(args: &[String]) -> Result<Option<(PathBuf, Vec<String>)>, String> {
    let Some(index) = args.iter().position(|a| a == "--project") else {
        return Ok(None);
    };
    let path = args
        .get(index + 1)
        .filter(|p| !p.is_empty() && !p.starts_with("--"))
        .ok_or("Use --project Game.fpproject or --project GAME_DIRECTORY")?;
    let mut manifest = PathBuf::from(path);
    if manifest.is_dir() {
        manifest.push("Game.fpproject");
    }
    if manifest.extension().is_none_or(|ext| ext != "fpproject") {
        return Err(
            "Expected Game.fpproject. For a scene use --scene or --run-fscn-headless.".into(),
        );
    }
    if !manifest.is_file() {
        return Err(format!("No game manifest at {}", manifest.display()));
    }
    let mut rest = args.to_vec();
    rest.drain(index..=index + 1);
    if rest.iter().any(|a| a == "--project") {
        return Err("Specify one --project per player invocation".into());
    }
    Ok(Some((manifest, rest)))
}

pub(super) fn launch(args: &[String]) -> Result<bool, String> {
    let Some((path, flags)) = project(args)? else {
        return Ok(false);
    };
    #[cfg(feature = "gpl-showcase-genny")]
    {
        foreplay_showcase::launch::run_project(&path, &flags)?;
        Ok(true)
    }
    #[cfg(not(feature = "gpl-showcase-genny"))]
    {
        let _ = flags;
        Err(format!(
            "This player was built without the game runtime. From the engine checkout run cargo run --locked -p foreplay-player --features gpl-showcase-genny -- --project {:?} or open the game in Foreplay Studio.",
            path
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_game_launches_consume_the_project_switch() {
        assert!(project(&["--self-test".into()]).unwrap().is_none());
        assert!(project(&["--project".into()]).is_err());
        assert!(project(&["--project".into(), "--capture".into()]).is_err());
        assert!(project(&["--project".into(), "project.foreplay".into()]).is_err());
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../templates/kotor-bay");
        let mut args = vec![
            "--width".into(),
            "960".into(),
            "--project".into(),
            dir.to_string_lossy().into_owned(),
            "--capture".into(),
            "Review frames".into(),
        ];
        let (path, flags) = project(&args).unwrap().unwrap();
        assert_eq!(path, dir.join("Game.fpproject"));
        assert_eq!(flags, ["--width", "960", "--capture", "Review frames"]);
        args[3] = path.to_string_lossy().into_owned();
        assert_eq!(project(&args).unwrap().unwrap().0, path);
        args.push("--project".into());
        assert!(project(&args).is_err());
    }
}
