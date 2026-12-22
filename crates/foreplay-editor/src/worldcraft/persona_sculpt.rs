//! Return a topology-locked Polymour edit to a selected sandbox character.

use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};

use foreplay_ir::NodeId;
use foreplay_polyamour::persona_bridge::{PersonaSculpt, SculptProposal};

use crate::ForeplayEditorApp;

use super::persona_sandbox::{active_scene_file, apply_sculpt_copy};

#[derive(Debug, Default)]
pub(super) struct SculptReturn {
    proposal_path: String,
    output_path: String,
    result: Option<Result<usize, String>>,
}

fn read_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(max_bytes + 1).read_to_end(&mut bytes))
        .map_err(|error| error.to_string())?;
    if bytes.len() as u64 > max_bytes {
        return Err(format!(
            "{} exceeds the sculpt import size budget.",
            path.display()
        ));
    }
    Ok(bytes)
}

pub(super) fn bring_back(
    app: &mut ForeplayEditorApp,
    id: NodeId,
    proposal_path: &Path,
    output_path: &Path,
) -> Result<usize, String> {
    if !output_path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
    {
        return Err("Choose a new .glb output file.".into());
    }
    let node = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&id)
        .ok_or("Select a character first.")?;
    let source = app.persona_sandbox.resolve(node, active_scene_file(app))?;
    let proposal: SculptProposal =
        serde_json::from_slice(&read_file(proposal_path, 32 * 1024 * 1024)?)
            .map_err(|error| format!("Read sculpt proposal: {error}"))?;
    let bytes = read_file(&source.path, 256 * 1024 * 1024)?;
    let revision = source.revision.unwrap_or(0);
    let sculpt = PersonaSculpt::open(
        &bytes,
        proposal.origin.mesh,
        proposal.origin.primitive,
        revision,
    )
    .map_err(|error| error.to_string())?;
    let updated = sculpt
        .apply(&bytes, revision, &proposal)
        .map_err(|error| error.to_string())?;
    let mut file =
        File::create_new(output_path).map_err(|error| format!("Create sculpt copy: {error}"))?;
    let result = file.write_all(&updated).and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = result {
        let _ = std::fs::remove_file(output_path);
        return Err(format!("Write sculpt copy: {error}"));
    }
    apply_sculpt_copy(app, id, output_path)?;
    Ok(proposal.offsets.len())
}

pub(super) fn draw(app: &mut ForeplayEditorApp, ui: &mut egui::Ui, selected: NodeId) {
    egui::CollapsingHeader::new("Polymour sculpt").show(ui, |ui| {
        let sculpt = &mut app.persona_sandbox.live.sculpt_return;
        ui.add(
            egui::TextEdit::singleline(&mut sculpt.proposal_path)
                .hint_text("Polymour proposal JSON path"),
        );
        ui.add(
            egui::TextEdit::singleline(&mut sculpt.output_path).hint_text("New character GLB path"),
        );
        if ui.button("Apply sculpt copy").clicked() {
            let proposal = sculpt.proposal_path.trim().to_owned();
            let output = sculpt.output_path.trim().to_owned();
            app.persona_sandbox.live.sculpt_return.result = Some(bring_back(
                app,
                selected,
                Path::new(&proposal),
                Path::new(&output),
            ));
        }
        if let Some(result) = &app.persona_sandbox.live.sculpt_return.result {
            match result {
                Ok(count) => {
                    ui.label(format!("Applied {count} vertex offsets."));
                }
                Err(error) => {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
            }
        }
    });
}
