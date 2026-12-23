// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::{env, path::Path, process::ExitCode};

use super_persona::humanoit_handoff::{
    ExportPose, checkout_recipe, inspect, publish, save_project, save_recipe, verify,
};

const USAGE: &str = "persona-humanoit inspect <project.humanoit> <paired.glb> [--neutral-export]
persona-humanoit publish <project.humanoit> <paired.glb> <new-folder> [--neutral-export]
persona-humanoit verify <folder>
persona-humanoit save-project <folder> <new-project.humanoit>
persona-humanoit recipe-checkout <folder> <new-edit.json>
persona-humanoit recipe-save <folder> <edit.json> <new-project.humanoit>
";

fn run(mut args: Vec<String>) -> Result<serde_json::Value, String> {
    let neutral = args
        .last()
        .is_some_and(|option| option == "--neutral-export");
    if neutral {
        args.pop();
    }
    let pose = if neutral {
        ExportPose::NeutralExport
    } else {
        ExportPose::PreserveExportedPose
    };
    let result = match args.as_slice() {
        [action, project, glb] if action == "inspect" => {
            inspect(Path::new(project), Path::new(glb), pose)
        }
        [action, project, glb, folder] if action == "publish" => {
            publish(Path::new(project), Path::new(glb), Path::new(folder), pose)
        }
        [action, folder] if action == "verify" && !neutral => verify(Path::new(folder)),
        [action, folder, output] if action == "save-project" && !neutral => {
            let export = save_project(Path::new(folder), Path::new(output))
                .map_err(|error| error.to_string())?;
            return serde_json::to_value(export).map_err(|error| error.to_string());
        }
        [action, folder, edit] if action == "recipe-checkout" && !neutral => {
            let snapshot = checkout_recipe(Path::new(folder), Path::new(edit))
                .map_err(|error| error.to_string())?;
            return serde_json::to_value(snapshot).map_err(|error| error.to_string());
        }
        [action, folder, edit, output] if action == "recipe-save" && !neutral => {
            let snapshot = save_recipe(Path::new(folder), Path::new(edit), Path::new(output))
                .map_err(|error| error.to_string())?;
            return serde_json::to_value(snapshot).map_err(|error| error.to_string());
        }
        _ => return Err(USAGE.into()),
    };
    serde_json::to_value(result.map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args
        .first()
        .is_some_and(|argument| matches!(argument.as_str(), "--help" | "-h"))
    {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(args) {
        Ok(report) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).expect("report serializes")
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("persona-humanoit: {error}");
            ExitCode::FAILURE
        }
    }
}
