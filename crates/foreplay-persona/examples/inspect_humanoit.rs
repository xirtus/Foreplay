use std::{env, fs::File, io, path::PathBuf};

use foreplay_persona::humanoit_project::HumanoitProject;
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    if paths.is_empty() {
        return Err(io::Error::other("usage: inspect_humanoit <project.humanoit>...").into());
    }
    for path in paths {
        let project = HumanoitProject::read(File::open(&path)?)?;
        let attachments: Vec<_> = project
            .attachments
            .iter()
            .map(|(slot, asset)| {
                json!({
                    "slot": slot, "name": asset.name, "sha256": asset.id,
                    "format": asset.kind, "bytes": asset.bytes().len(),
                })
            })
            .collect();
        let summary = json!({
            "file": path,
            "name": project.document.get("name"),
            "engine": project.document.get("engine"),
            "preset": project.document.get("preset"),
            "version": project.document.get("version"),
            "attachments": attachments,
            "has_wardrobe": project.wardrobe.is_some(),
            "has_face_library": project.faces.is_some(),
            "has_lip_library": project.lips.is_some(),
            "has_thumbnail": project.thumbnail.is_some(),
        });
        println!("{}", serde_json::to_string_pretty(&summary)?);
    }
    Ok(())
}
