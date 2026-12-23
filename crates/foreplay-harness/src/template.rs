// SPDX-License-Identifier: GPL-3.0-only

use foreplay_ir::{IrScene, ProjectSettingsIr};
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
        id: "sandbox",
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

pub(crate) fn run(args: &[String]) -> Result<String, String> {
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] | ["list"] => Ok(STARTERS
            .iter()
            .map(|starter| format!("{}  {}", starter.id, starter.name))
            .collect::<Vec<_>>()
            .join("\n")),
        ["show", id] => {
            let starter = starter(id)?;
            Ok(format!(
                "{}\n{}\nSource {}\nStarter and runtime guide docs/FOREPLAY_GAME_STARTER.md",
                starter.name, starter.description, starter.source
            ))
        }
        ["new", path] => scaffold(Path::new(path), starter("sandbox")?),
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
