// SPDX-License-Identifier: GPL-3.0-only

use foreplay_ir::{IrScene, ProjectSettingsIr};
use foreplay_kit::{
    Catalog,
    scaffold::{DEFAULT_TEMPLATE, new_game},
};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

struct Starter {
    id: &'static str,
    name: &'static str,
    description: &'static str,
    source: &'static str,
    scene: &'static str,
}

const STARTERS: &[Starter] = &[
    Starter {
        id: "coastal-sandbox",
        name: "Coastal Sandbox",
        description: "Editable coastal scene with a headless walk, waves, sky, and audio probes. Starts without local asset mounts.",
        source: "templates/coastal-temple-island/coastal_temple_island.fscn",
        scene: include_str!("../../../templates/coastal-temple-island/coastal_temple_island.fscn"),
    },
    Starter {
        id: "combat-arena",
        name: "Combat Arena",
        description: "Editable combat fixture with hero, encounter, camera, and FeelSpec tuning.",
        source: "templates/hyper-rpg/combat_arena.fscn",
        scene: include_str!("../../../templates/hyper-rpg/combat_arena.fscn"),
    },
];

const USAGE: &str = "Usage\n  foreplay-harness template list\n  foreplay-harness template show ID\n  foreplay-harness template new NEW_DIR [ID]";

fn catalog() -> Result<Catalog, String> {
    // Studio may start in a game directory, so prefer the checkout it was
    // built from over an unrelated catalog in the launch directory.
    let cwd = std::env::current_dir().ok();
    let root = foreplay_kit::find_root(Path::new(env!("CARGO_MANIFEST_DIR")))
        .or_else(|| cwd.as_deref().and_then(foreplay_kit::find_root))
        .ok_or("Cannot find the Foreplay checkout with plugins and templates")?;
    Catalog::load(&root)
}

/// The Studio and harness game creation operation. Leave existing directories,
/// files and symlinks alone, including empty project directories.
pub fn new_sandbox(path: &Path, name: &str) -> Result<(), String> {
    let c = catalog()?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::create_dir(path).map_err(|e| {
        format!(
            "Could not create new project directory {}: {e}",
            path.display()
        )
    })?;
    if let Err(error) = new_game(&c, DEFAULT_TEMPLATE, name, path) {
        // Only remove an empty directory reserved by this invocation.
        let _ = std::fs::remove_dir(path);
        return Err(error);
    }
    Ok(())
}

fn game(path: &Path) -> Result<String, String> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("A game needs a directory name")?;
    new_sandbox(path, name)?;
    Ok(format!(
        "Created {}. Open Game.fpproject in Studio or run cargo run --release inside the game directory.",
        path.display()
    ))
}

/// Handle the harness template command, without the executable name or subcommand.
pub fn run(args: &[String]) -> Result<String, String> {
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] | ["list"] => {
            let c = catalog()?;
            let game = c
                .template(DEFAULT_TEMPLATE)
                .ok_or("Missing default game template")?;
            let scenes = STARTERS.iter().map(|s| format!("{}  {}", s.id, s.name));
            Ok(
                std::iter::once(format!("{}  {} (default game)", game.id, game.name))
                    .chain(scenes)
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        }
        ["show", DEFAULT_TEMPLATE] => {
            let c = catalog()?;
            let game = c
                .template(DEFAULT_TEMPLATE)
                .ok_or("Missing default game template")?;
            Ok(format!(
                "{}\n{}\nLevel {} at {}\nStarter and runtime guide docs/FOREPLAY_GAME_STARTER.md",
                game.name, game.summary, game.level, game.spawn
            ))
        }
        ["show", id] => {
            let starter = starter(id)?;
            Ok(format!(
                "{}\n{}\nSource {}\nStarter and runtime guide docs/FOREPLAY_GAME_STARTER.md",
                starter.name, starter.description, starter.source
            ))
        }
        ["new", path] | ["new", path, DEFAULT_TEMPLATE] => game(Path::new(path)),
        ["new", path, id] => scaffold(Path::new(path), starter(id)?),
        ["--help"] | ["help"] => Ok(USAGE.to_owned()),
        _ => Err(USAGE.to_owned()),
    }
}

fn starter(id: &str) -> Result<&'static Starter, String> {
    STARTERS
        .iter()
        .find(|starter| starter.id == id)
        .ok_or_else(|| format!("Unknown template '{id}'. Run 'foreplay-harness template list'."))
}

fn scaffold(path: &Path, starter: &Starter) -> Result<String, String> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| {
            !name.is_empty()
                && name.trim() == *name
                && !name
                    .chars()
                    .any(|c| c.is_control() || matches!(c, '"' | '\\'))
        })
        .ok_or(
            "Give the project a directory name without quotes, backslashes or control characters",
        )?;

    let mut scene = IrScene::from_fscn_str(starter.scene)
        .map_err(|error| format!("Invalid built-in {} scene: {error:?}", starter.id))?;
    scene.name = name.to_owned();
    let mut settings = ProjectSettingsIr::default_project(name);
    settings.physics_ticks_per_second = 120;

    // Reserve the final directory before writing so concurrent runs cannot
    // replace an existing project or follow a destination symlink.
    std::fs::create_dir(path).map_err(|error| {
        format!(
            "Could not create new project directory {}: {error}",
            path.display()
        )
    })?;
    let guide = format!(
        "# {name}\n\nStarted from the {} template. {}\n\n\
         Open `project.foreplay` in Foreplay Studio to edit its main scene. The engine checkout supplies the editor and player.\n\n\
         Run the following from the engine checkout with an absolute path to this project.\n\n\
         ```sh\n\
         cargo run --locked -p foreplay-editor -- --gui /absolute/project/project.foreplay\n\
         cargo run --locked -p foreplay-player -- --run-fscn-headless /absolute/project/project.foreplay 240\n\
         ```\n\n\
         For native input, gameplay, and rendering examples, see `docs/FOREPLAY_GAME_STARTER.md` in Foreplay.\n",
        starter.name, starter.description,
    );
    let files = [
        ("main.fscn", scene.to_fscn_string()),
        ("project.foreplay", settings.to_toml_string()),
        ("README.md", guide),
        (
            "AGENTS.md",
            "# Foreplay game project\n\n\
             ## Read before coding\n\n\
             1. Declare **GAME** mode for this project. Engine changes need an explicit **ENGINE R&D** switch in the engine checkout; Game Mode must not edit engine crates or upgrade pins.\n\
             2. In the engine checkout, read `AGENTS.md` and `docs/ai/README.md` before selecting code. Open the subsystem guide for the feature you are touching and name the existing state owner.\n\
             3. Use `foreplay-ir` / `EditorCommand` for scene edits and the engine's existing gameplay, water, character, weather, physics and save systems. Do not add a second simulation loop or primitive stand-in for a solved system.\n\
             4. Use Foreplay Studio and the native Foreplay player for this project. Read `docs/FOREPLAY_GAME_STARTER.md` for the runnable starter commands. Before claiming completion, run the relevant guide's verification command and report what actually passed.\n".into(),
        ),
    ];
    let mut created = Vec::new();
    for (file, data) in files {
        let destination = path.join(file);
        let result = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&destination)
            .and_then(|mut output| {
                created.push(destination.clone());
                output.write_all(data.as_bytes())
            });
        if let Err(error) = result {
            // Only the files reserved by this invocation are eligible for cleanup.
            for file in created {
                let _ = std::fs::remove_file(file);
            }
            let _ = std::fs::remove_dir(path);
            return Err(format!(
                "Could not write {}: {error}",
                destination.display()
            ));
        }
    }
    Ok(format!(
        "Created {} in {}\nOpen project.foreplay in Foreplay Studio. See README.md for the replay command.",
        starter.name,
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_named_sandbox_use_real_game_files() {
        let tmp = std::env::temp_dir().join(format!(
            "fp-game-paths-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for cmd in ["default", "explicit", "editor"] {
            let path = tmp.join(cmd).join("My Game");
            if cmd == "editor" {
                new_sandbox(&path, "My Game").unwrap();
            } else {
                let mut args = vec!["new".to_owned(), path.to_str().unwrap().to_owned()];
                if cmd == "explicit" {
                    args.push(DEFAULT_TEMPLATE.to_owned());
                }
                run(&args).unwrap();
            }
            let manifest = path.join("Game.fpproject");
            let bytes = std::fs::read(&manifest).unwrap();
            let project: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(project["launch"]["level"], "trail-island");
            assert_eq!(project["name"], "My Game");
            assert!(path.join("src/main.rs").is_file());
            assert!(new_sandbox(&path, "Other").is_err());
            assert_eq!(std::fs::read(&manifest).unwrap(), bytes);
        }
        let empty = tmp.join("empty");
        std::fs::create_dir(&empty).unwrap();
        assert!(new_sandbox(&empty, "Untouched").is_err());
        assert_eq!(std::fs::read_dir(empty).unwrap().count(), 0);
        for scene in STARTERS {
            let path = tmp.join(scene.id);
            scaffold(&path, scene).unwrap();
            assert!(path.join("main.fscn").is_file());
            assert!(path.join("project.foreplay").is_file());
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }
}
