// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Minimal Super Persona project CLI.
//!
//! ```text
//! super-persona inspect <package.mhpkg> [--look <look.json>] [--json]
//! super-persona write-project <package.mhpkg> --out <directory> [--look <look.json>]
//! super-persona open-project <project.json> [--json]
//! super-persona program-show <project.json> [--json]
//! super-persona program-set-title <project.json> <expected-revision> <title>
//! super-persona program-replace-look <project.json> <expected-revision> <look.json>
//! super-persona program-set-body-controls <project.json> <expected-revision> '<controls-json>'
//! super-persona program-set-body-control <project.json> <expected-revision> <control-id> <value>
//! super-persona program-reset-body-controls <project.json> <expected-revision>
//! super-persona program-clear-body-controls <project.json> <expected-revision>
//! super-persona program-publish-body-controls-to-character-document <project.json> <expected-revision>
//! super-persona program-set-character-controls <project.json> <expected-revision> '<controls-json>'
//! super-persona program-clear-character-document <project.json> <expected-revision>
//! super-persona program-attach-character <project.json> <expected-revision> <document.persona.json>
//! super-persona program-set-humanoit-macro <project.json> <expected-revision> '<macro-json>'
//! super-persona program-reset-humanoit-macro <project.json> <expected-revision>
//! super-persona program-clear-humanoit-macro <project.json> <expected-revision>
//! super-persona program-publish-humanoit-macro-to-character-document <project.json> <expected-revision>
//! super-persona program-set-character-face-pose <project.json> <expected-revision> <pose>
//! super-persona program-clear-character-face-pose <project.json> <expected-revision>
//! super-persona program-set-character-rights-ledger <project.json> <expected-revision> '<ledger-json>'
//! super-persona program-clear-character-rights-ledger <project.json> <expected-revision>
//! super-persona program-set-character-authored-groom <project.json> <expected-revision> '<groom-json>'
//! super-persona program-clear-character-authored-groom <project.json> <expected-revision>
//! super-persona program-set-character-garment <project.json> <expected-revision> '<garment-json>'
//! super-persona program-clear-character-garment <project.json> <expected-revision> <garment-id>
//! super-persona program-set-character-animation-clip <project.json> <expected-revision> '<clip-json>'
//! super-persona program-clear-character-animation-clip <project.json> <expected-revision> <clip-name>
//! super-persona program-set-identity-sculpt <project.json> <expected-revision> '<sculpt-json>'
//! super-persona program-begin-provider-job-submission <project.json> <expected-revision> '<ledger-json>' <job-id> '<exact-request-json>'
//! super-persona program-undo <project.json> <expected-revision>
//! super-persona evaluate-humanoit-macro <document.persona.json> [--rig <rig.npz>] [--lod1 <lod1.npz>] [--obj <out.obj>] [--uv-split-obj <out.obj>] [--expect-vertex-sha256 <hex>]
//! ```
//!
//! All mutating subcommands accept `[--json] [--actor <name>] [--request-id <id>]`
//! except `program-undo`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use foreplay_persona::MhrStaticModel;
use super_persona::mhr_static_report::{
    evaluate_document_macro, write_lod1_obj, write_uv_split_obj,
};
use super_persona::program_cli::{is_program_command, run_program_cli_args};
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance, SuperPersonaProject,
};

const USAGE: &str = "\
usage:
  super-persona inspect <package.mhpkg> [--look <look.json>] [--json]
  super-persona write-project <package.mhpkg> --out <directory> [--look <look.json>]
  super-persona open-project <project.json> [--json]
  super-persona create-character <document.persona.json> <source.glb> <origin> <label>
  super-persona show-character <document.persona.json>
  super-persona publish-controls <document.persona.json> <expected-revision> '<controls-json>'
  super-persona program-show <project.json> [--json]
  super-persona program-set-title <project.json> <expected-revision> <title> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-replace-look <project.json> <expected-revision> <look.json> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-body-controls <project.json> <expected-revision> '<controls-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-body-control <project.json> <expected-revision> <control-id> <value> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-reset-body-controls <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-clear-body-controls <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-publish-body-controls-to-character-document <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-character-controls <project.json> <expected-revision> '<controls-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-clear-character-document <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-attach-character <project.json> <expected-revision> <document.persona.json> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-humanoit-macro <project.json> <expected-revision> '<macro-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-reset-humanoit-macro <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-clear-humanoit-macro <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-publish-humanoit-macro-to-character-document <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-character-face-pose <project.json> <expected-revision> <pose> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-clear-character-face-pose <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-character-rights-ledger <project.json> <expected-revision> '<ledger-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-clear-character-rights-ledger <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-character-authored-groom <project.json> <expected-revision> '<groom-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-clear-character-authored-groom <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-character-garment <project.json> <expected-revision> '<garment-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-clear-character-garment <project.json> <expected-revision> <garment-id> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-character-animation-clip <project.json> <expected-revision> '<clip-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-clear-character-animation-clip <project.json> <expected-revision> <clip-name> [--json] [--actor <name>] [--request-id <id>]
  super-persona program-set-identity-sculpt <project.json> <expected-revision> '<sculpt-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-begin-provider-job-submission <project.json> <expected-revision> '<ledger-json>' <job-id> '<exact-request-json>' [--json] [--actor <name>] [--request-id <id>]
  super-persona program-undo <project.json> <expected-revision> [--json]
  super-persona evaluate-humanoit-macro <document.persona.json> [--rig <rig.npz>] [--lod1 <lod1.npz>] [--obj <out.obj>] [--uv-split-obj <out.obj>] [--expect-vertex-sha256 <hex>] [--expect-quantized-sha256 <hex>]
";

struct InspectOptions {
    package: PathBuf,
    look: Option<PathBuf>,
    json: bool,
}

struct WriteOptions {
    package: PathBuf,
    look: Option<PathBuf>,
    out: PathBuf,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(command) = args.first() else {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    if command == "--help" || command == "-h" || command == "help" {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = match command.as_str() {
        "inspect" => run_inspect(&args[1..]),
        "write-project" => run_write_project(&args[1..]),
        "open-project" => run_open_project(&args[1..]),
        "create-character" | "show-character" | "publish-controls" => run_character(&args),
        "evaluate-humanoit-macro" => run_evaluate_humanoit_macro(&args[1..]),
        other if is_program_command(other) => run_program(&args),
        other => {
            eprintln!("unknown subcommand '{other}'\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("super-persona: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_evaluate_humanoit_macro(args: &[String]) -> Result<(), String> {
    let mut document: Option<PathBuf> = None;
    let mut rig: Option<PathBuf> = None;
    let mut lod1: Option<PathBuf> = None;
    let mut obj: Option<PathBuf> = None;
    let mut uv_obj: Option<PathBuf> = None;
    let mut expect_sha: Option<String> = None;
    let mut expect_quantized: Option<String> = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--rig" => {
                index += 1;
                rig = Some(PathBuf::from(
                    args.get(index).ok_or("--rig needs a rig.npz path")?,
                ));
            }
            "--lod1" => {
                index += 1;
                lod1 = Some(PathBuf::from(
                    args.get(index).ok_or("--lod1 needs a lod1.npz path")?,
                ));
            }
            "--obj" => {
                index += 1;
                obj = Some(PathBuf::from(
                    args.get(index).ok_or("--obj needs an output path")?,
                ));
            }
            "--uv-split-obj" => {
                index += 1;
                uv_obj = Some(PathBuf::from(
                    args.get(index)
                        .ok_or("--uv-split-obj needs an output path")?,
                ));
            }
            "--expect-vertex-sha256" => {
                index += 1;
                expect_sha = Some(
                    args.get(index)
                        .ok_or("--expect-vertex-sha256 needs a hex digest")?
                        .to_ascii_lowercase(),
                );
            }
            "--expect-quantized-sha256" => {
                index += 1;
                expect_quantized = Some(
                    args.get(index)
                        .ok_or("--expect-quantized-sha256 needs a hex digest")?
                        .to_ascii_lowercase(),
                );
            }
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option '{other}' for evaluate-humanoit-macro"
                ));
            }
            path => {
                if document.is_some() {
                    return Err("evaluate-humanoit-macro takes one document path".into());
                }
                document = Some(PathBuf::from(path));
            }
        }
        index += 1;
    }

    let document_path = document.ok_or(
        "usage: super-persona evaluate-humanoit-macro <document.persona.json> [--rig <rig.npz>] [--lod1 <lod1.npz>]",
    )?;
    let rig = rig
        .or_else(|| env::var_os("FOREPLAY_MHR_RIG_NPZ").map(PathBuf::from))
        .ok_or("missing --rig <rig.npz> (or FOREPLAY_MHR_RIG_NPZ)")?;
    let lod1 = lod1
        .or_else(|| env::var_os("FOREPLAY_MHR_LOD1_NPZ").map(PathBuf::from))
        .ok_or("missing --lod1 <lod1.npz> (or FOREPLAY_MHR_LOD1_NPZ)")?;

    let document =
        CharacterDocument::open(Path::new(&document_path)).map_err(|error| error.to_string())?;
    let model = MhrStaticModel::load(&rig, &lod1)?;
    let report = evaluate_document_macro(&document, &model)?
        .ok_or("document has no humanoit_macro state to evaluate")?;
    if let Some(expected) = &expect_sha {
        if &report.vertex_sha256 != expected {
            return Err(format!(
                "vertex digest mismatch: CLI {} expected {}",
                report.vertex_sha256, expected
            ));
        }
    }
    if let Some(expected) = &expect_quantized {
        if &report.vertex_quantized_sha256 != expected {
            return Err(format!(
                "quantized digest mismatch: CLI {} expected {}",
                report.vertex_quantized_sha256, expected
            ));
        }
    }
    if obj.is_some() || uv_obj.is_some() {
        let evaluation = document
            .evaluate_humanoit_macro(&model)
            .map_err(|error| error.to_string())?
            .ok_or("document has no humanoit_macro state to evaluate")?;
        if let Some(path) = &obj {
            write_lod1_obj(&model, &evaluation, path)?;
            eprintln!("wrote LOD1 OBJ {}", path.display());
        }
        if let Some(path) = &uv_obj {
            write_uv_split_obj(&model, &evaluation, path)?;
            eprintln!("wrote UV-split OBJ {}", path.display());
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(())
}

fn run_program(args: &[String]) -> Result<(), String> {
    let text = run_program_cli_args(args)?;
    print!("{text}");
    Ok(())
}

fn run_character(args: &[String]) -> Result<(), String> {
    use std::path::Path;
    let document = match args {
        [command, path, source, origin, label] if command == "create-character" => {
            let origin =
                match origin.as_str() {
                    "local" => CharacterSourceOrigin::Local,
                    "humanoit" => CharacterSourceOrigin::Humanoit,
                    // `reference-character` is the product-facing name. The persisted
                    // serialized origin token remains `metahuman` for compatibility
                    // with existing character documents.
                    "reference-character" | "metahuman" => CharacterSourceOrigin::MetaHuman,
                    "tripo" => CharacterSourceOrigin::Tripo,
                    "meshy" => CharacterSourceOrigin::Meshy,
                    "persona" => CharacterSourceOrigin::Persona,
                    "other" => CharacterSourceOrigin::Other,
                    _ => return Err(
                        "origin must be local, humanoit, reference-character, tripo, meshy, persona or other"
                            .into(),
                    ),
                };
            CharacterDocument::create(
                Path::new(path),
                Path::new(source),
                CharacterSourceProvenance {
                    origin,
                    label: label.clone(),
                },
            )
        }
        [command, path] if command == "show-character" => CharacterDocument::open(Path::new(path)),
        [command, path, revision, values] if command == "publish-controls" => {
            let expected = revision
                .parse()
                .map_err(|_| "expected revision must be an unsigned integer")?;
            let controls = serde_json::from_str(values)
                .map_err(|error| format!("invalid control JSON: {error}"))?;
            CharacterDocument::publish_controls(Path::new(path), expected, controls)
        }
        _ => return Err(USAGE.into()),
    }
    .map_err(|error| error.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&document).map_err(|error| error.to_string())?
    );
    Ok(())
}

fn parse_inspect(args: &[String]) -> Result<InspectOptions, String> {
    let mut package: Option<PathBuf> = None;
    let mut look: Option<PathBuf> = None;
    let mut json = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--look" => {
                index += 1;
                let Some(value) = args.get(index) else {
                    return Err("--look needs a look.json path".to_string());
                };
                look = Some(PathBuf::from(value));
            }
            "--json" => json = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}' for inspect"));
            }
            other => {
                if package.is_some() {
                    return Err(format!("unexpected positional argument '{other}'"));
                }
                package = Some(PathBuf::from(other));
            }
        }
        index += 1;
    }
    Ok(InspectOptions {
        package: package.ok_or_else(|| "inspect needs a <package.mhpkg> path".to_string())?,
        look,
        json,
    })
}

fn parse_write(args: &[String]) -> Result<WriteOptions, String> {
    let mut package: Option<PathBuf> = None;
    let mut look: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--look" => {
                index += 1;
                let Some(value) = args.get(index) else {
                    return Err("--look needs a look.json path".to_string());
                };
                look = Some(PathBuf::from(value));
            }
            "--out" => {
                index += 1;
                let Some(value) = args.get(index) else {
                    return Err("--out needs an output directory".to_string());
                };
                out = Some(PathBuf::from(value));
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}' for write-project"));
            }
            other => {
                if package.is_some() {
                    return Err(format!("unexpected positional argument '{other}'"));
                }
                package = Some(PathBuf::from(other));
            }
        }
        index += 1;
    }
    Ok(WriteOptions {
        package: package.ok_or_else(|| "write-project needs a <package.mhpkg> path".to_string())?,
        look,
        out: out.ok_or_else(|| "write-project needs --out <directory>".to_string())?,
    })
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    let options = parse_inspect(args)?;
    let project = SuperPersonaProject::from_package_path(&options.package, options.look.as_deref())
        .map_err(|error| error.to_string())?;
    if options.json {
        let json = project
            .to_json_pretty()
            .map_err(|error| error.to_string())?;
        println!("{json}");
    } else {
        print!("{}", project.render_summary());
    }
    Ok(())
}

fn run_open_project(args: &[String]) -> Result<(), String> {
    let mut path: Option<PathBuf> = None;
    let mut json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}' for open-project"));
            }
            other => {
                if path.is_some() {
                    return Err(format!("unexpected positional argument '{other}'"));
                }
                path = Some(PathBuf::from(other));
            }
        }
    }
    let path = path.ok_or_else(|| "open-project needs a <project.json> path".to_string())?;
    let project = SuperPersonaProject::from_json_path(&path).map_err(|error| error.to_string())?;
    if json {
        println!(
            "{}",
            project
                .to_json_pretty()
                .map_err(|error| error.to_string())?
        );
    } else {
        println!(
            "canonical_digest: {}",
            project
                .canonical_digest()
                .map_err(|error| error.to_string())?
        );
        print!("{}", project.render_summary());
    }
    Ok(())
}

fn run_write_project(args: &[String]) -> Result<(), String> {
    let options = parse_write(args)?;
    let project = SuperPersonaProject::from_package_path(&options.package, options.look.as_deref())
        .map_err(|error| error.to_string())?;
    let written = project
        .write_project_file(&options.out)
        .map_err(|error| error.to_string())?;
    let byte_len = std::fs::metadata(&written)
        .map_err(|error| error.to_string())?
        .len();
    println!("wrote {} ({byte_len} bytes)", written.display());
    Ok(())
}
