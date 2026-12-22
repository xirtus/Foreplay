//! Named Persona controls shared by the sandbox, OSC and MCP.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use foreplay_platform::local_control::LocalControl;
use serde_json::json;

use super::persona_clip::ClipReview;
use super::persona_sandbox::{PersonSource, active_scene_file};
use super::persona_sculpt::SculptReturn;
use super::persona_take::{self, LoadedTake};
use crate::{
    ForeplayEditorApp,
    persona_live_protocol::{
        COMMAND_PORT, Command, Controls, FILE_REPLY_TIMEOUT, OSC_PORT, Reply, osc_packet,
    },
    persona_studio::SceneControl,
};

const OVERRIDES: &str = "persona_live_controls";

#[derive(Debug, Clone, PartialEq, Eq)]
struct Selection {
    scene: usize,
    id: NodeId,
    path: PathBuf,
    document_revision: Option<u64>,
}

#[derive(Debug)]
pub(crate) struct PersonaLive {
    endpoint: Option<LocalControl>,
    enable_requested: bool,
    osc_port: u16,
    mcp_port: u16,
    selection: Option<Selection>,
    session: u64,
    token: u64,
    pub revision: u64,
    preview: Option<Controls>,
    committed: Controls,
    discard_queued: bool,
    pub open: bool,
    error: Option<String>,
    control_filter: String,
    take_path: String,
    take: Option<LoadedTake>,
    take_loop: bool,
    take_frame: usize,
    take_started: Option<f64>,
    pub(super) clip_review: Option<ClipReview>,
    pub(super) sculpt_return: SculptReturn,
}

impl Default for PersonaLive {
    fn default() -> Self {
        Self {
            endpoint: None,
            enable_requested: false,
            selection: None,
            osc_port: OSC_PORT,
            mcp_port: COMMAND_PORT,
            session: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
                ^ (u64::from(std::process::id()) << 32),
            token: 0,
            revision: 0,
            preview: None,
            committed: Controls::new(),
            discard_queued: false,
            open: true,
            error: None,
            control_filter: String::new(),
            take_path: String::new(),
            take: None,
            take_loop: false,
            take_frame: 0,
            take_started: None,
            clip_review: None,
            sculpt_return: SculptReturn::default(),
        }
    }
}

impl PersonaLive {
    pub fn set_ports(&mut self, osc_port: u16, mcp_port: u16) {
        if self.endpoint.is_none() {
            self.osc_port = osc_port;
            self.mcp_port = mcp_port;
        }
    }

    pub fn request_enable(&mut self) {
        self.enable_requested = true;
    }

    fn enable(&mut self, ctx: &egui::Context) {
        self.enable_requested = false;
        if self.endpoint.is_none() {
            let ctx = ctx.clone();
            match LocalControl::bind_waking_with_reply_timeout(
                self.osc_port,
                self.mcp_port,
                FILE_REPLY_TIMEOUT,
                move || ctx.request_repaint(),
            ) {
                Ok(endpoint) => {
                    self.endpoint = Some(endpoint);
                    self.error = None;
                }
                Err(error) => self.error = Some(format!("Could not enable live controls: {error}")),
            }
        }
    }

    fn token(&self) -> String {
        format!("{:016x}{:016x}", self.session, self.token)
    }

    pub(super) fn for_node(&self, scene: usize, node: &IrNode, source: &PersonSource) -> Controls {
        if self.selection.as_ref().is_some_and(|s| {
            s.scene == scene
                && s.id == node.id
                && s.path == source.path
                && s.document_revision == source.revision
        }) && let Some(preview) = &self.preview
        {
            return preview.clone();
        }
        values_with_document(node, source)
    }
}

fn committed(node: &IrNode) -> Controls {
    if let Some(IrValue::Map(map)) = node.properties.get(OVERRIDES) {
        return map
            .iter()
            .filter_map(|(key, value)| {
                let IrValue::F64(value) = value else {
                    return None;
                };
                let value = *value as f32;
                value.is_finite().then(|| (key.clone(), value))
            })
            .collect();
    }
    Controls::new()
}

pub(super) fn values_with_document(node: &IrNode, source: &PersonSource) -> Controls {
    let mut values = source.defaults.clone();
    values.extend(committed(node));
    values
}

pub(super) fn override_property() -> &'static str {
    OVERRIDES
}

fn selection(app: &ForeplayEditorApp) -> Option<(Selection, Controls)> {
    if app.play_in_editor_running {
        return None;
    }
    let id = app.selected_node?;
    let node = app.session.tree.active_scene.nodes.get(&id)?;
    let source = app
        .persona_sandbox
        .resolve(node, active_scene_file(app))
        .ok()?;
    Some((
        Selection {
            scene: app.active_scene_index,
            id,
            path: source.path.clone(),
            document_revision: source.revision,
        },
        values_with_document(node, &source),
    ))
}

fn refresh(app: &mut ForeplayEditorApp) -> bool {
    let selected = selection(app);
    let live = &mut app.persona_sandbox.live;
    let changed_selection = live.selection.as_ref() != selected.as_ref().map(|(target, _)| target);
    let changed_commit = selected
        .as_ref()
        .is_some_and(|(_, stored)| stored != &live.committed);
    if changed_selection || changed_commit {
        let (selection, stored) = selected.unzip();
        live.selection = selection;
        live.committed = stored.unwrap_or_default();
        live.preview = None;
        live.revision = live.revision.wrapping_add(1);
        if changed_selection {
            live.token = live.token.wrapping_add(1);
            live.discard_queued = true;
            live.take = None;
            live.take_loop = false;
            live.take_started = None;
            live.take_frame = 0;
            live.sculpt_return = SculptReturn::default();
        }
    }
    changed_selection
}

fn specs(
    app: &ForeplayEditorApp,
    target: &Selection,
) -> Result<BTreeMap<String, SceneControl>, String> {
    let mut specs = app.persona_sandbox.controls(&target.path)?;
    for (name, label) in [("body/height", "Height"), ("body/waist", "Waist")] {
        specs.insert(
            name.into(),
            SceneControl {
                label: label.into(),
                default: 0.0,
                min: -1.0,
                max: 1.0,
            },
        );
    }
    Ok(specs)
}

fn inspect(app: &ForeplayEditorApp) -> Reply {
    let live = &app.persona_sandbox.live;
    let target = live
        .selection
        .as_ref()
        .ok_or("Select a Persona person in the sandbox")?;
    let node = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&target.id)
        .ok_or("The person was removed")?;
    let values = live.preview.as_ref().unwrap_or(&live.committed);
    let (source_skins, source_clips) = app.persona_sandbox.source_rig(&target.path)?;
    let osc_port = live
        .endpoint
        .as_ref()
        .and_then(|endpoint| endpoint.ports().ok())
        .map_or(live.osc_port, |ports| ports.0);
    let controls = specs(app, target)?.into_iter().map(|(key, spec)| json!({
        "name":key, "label":spec.label, "min":spec.min, "max":spec.max, "default":spec.default,
        "value":values.get(&key).copied().unwrap_or(spec.default),
        "osc":format!("/persona/{}/{key}", live.token()),
    })).collect::<Vec<_>>();
    let control_take = live.take.as_ref().map(|take| {
        json!({
            "name":take.name, "fps":take.controls.fps,
            "first_frame":take.controls.first_frame,
            "frame":take.controls.first_frame + live.take_frame as i32,
            "last_frame":take.controls.first_frame + (take.controls.samples.len() - 1) as i32,
            "playing":live.take_started.is_some(),
        })
    });
    let preview_pose = if app
        .persona_sandbox
        .clip_preview_frame(node, target.scene)
        .is_some()
    {
        "clip"
    } else {
        "rest"
    };
    Ok(json!({
        "target":live.token(), "node":node.name, "revision":live.revision,
        "has_preview":live.preview.is_some(), "osc_port":osc_port, "controls":controls,
        "control_take":control_take,
        "source":{"skins":source_skins,"clips":source_clips,"preview_pose":preview_pose},
    }))
}

fn change_values(app: &mut ForeplayEditorApp, updates: &Controls) -> Result<(), String> {
    let live = &app.persona_sandbox.live;
    let target = live
        .selection
        .as_ref()
        .ok_or("Select a Persona person in the sandbox")?;
    let specs = specs(app, target)?;
    let current = live.preview.as_ref().unwrap_or(&live.committed);
    let mut next = current.clone();
    for (key, value) in updates {
        let spec = specs
            .get(key)
            .ok_or_else(|| format!("Character has no control {key}"))?;
        if !value.is_finite() {
            return Err(format!("Control {key} needs a finite number"));
        }
        next.insert(key.clone(), value.clamp(spec.min, spec.max));
    }
    const PRESET: &str = "body/preset/";
    if updates.keys().any(|key| key.starts_with(PRESET)) {
        let total = |edited| {
            specs
                .iter()
                .filter(|(key, _)| key.starts_with(PRESET) && updates.contains_key(*key) == edited)
                .map(|(key, spec)| next.get(key).copied().unwrap_or(spec.default).max(0.0))
                .sum::<f32>()
        };
        let edited = total(true);
        let other = total(false);
        let other_budget = (1.0 - edited).max(0.0);
        if edited > 1.0 || other > other_budget {
            for (key, spec) in specs.iter().filter(|(key, _)| key.starts_with(PRESET)) {
                let value = next.get(key).copied().unwrap_or(spec.default);
                let scale = if updates.contains_key(key) {
                    1.0 / edited.max(1.0)
                } else if other > other_budget {
                    other_budget / other
                } else {
                    1.0
                };
                next.insert(key.clone(), value * scale);
            }
        }
    }
    let node = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&target.id)
        .ok_or("The person was removed")?;
    let source = app.persona_sandbox.resolve(node, active_scene_file(app))?;
    next.retain(|key, value| {
        specs.get(key).is_some_and(|spec| {
            source.defaults.contains_key(key) || (*value - spec.default).abs() > 1e-6
        })
    });
    if next != *current {
        let live = &mut app.persona_sandbox.live;
        live.preview = (next != live.committed).then_some(next);
        live.revision = live.revision.wrapping_add(1);
    }
    Ok(())
}

fn authorize<'a>(
    app: &'a ForeplayEditorApp,
    target: &str,
    revision: u64,
) -> Result<&'a Selection, String> {
    let live = &app.persona_sandbox.live;
    live.selection
        .as_ref()
        .filter(|_| target == live.token() && revision == live.revision)
        .ok_or_else(|| "The selection or its controls changed. Run persona_inspect again.".into())
}

fn commit(app: &mut ForeplayEditorApp) -> Result<(), String> {
    let live = &app.persona_sandbox.live;
    let id = live
        .selection
        .as_ref()
        .ok_or("Select a Persona person in the sandbox")?
        .id;
    let Some(values) = live.preview.as_ref() else {
        return Ok(());
    };
    let node = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&id)
        .ok_or("The person was removed")?;
    let source = app.persona_sandbox.resolve(node, active_scene_file(app))?;
    let old = node.properties.get(OVERRIDES).cloned();
    let overrides: BTreeMap<_, _> = values
        .iter()
        .filter(|(key, value)| source.defaults.get(*key) != Some(*value))
        .map(|(key, value)| (key.clone(), IrValue::F64(f64::from(*value))))
        .collect();
    let new = (!overrides.is_empty()).then_some(IrValue::Map(overrides));
    app.execute_command(EditorCommand::SetProperty {
        node_id: id,
        key: OVERRIDES.into(),
        old_value: old,
        new_value: new,
    });
    refresh(app);
    Ok(())
}

fn reset(app: &mut ForeplayEditorApp) {
    let live = &mut app.persona_sandbox.live;
    if live.preview.take().is_some() {
        live.revision = live.revision.wrapping_add(1);
    }
}

fn undo_commit(app: &mut ForeplayEditorApp) -> Result<(), String> {
    let live = &app.persona_sandbox.live;
    if live.preview.is_some() {
        return Err("Apply or discard your preview before undoing a committed edit.".into());
    }
    let id = live
        .selection
        .as_ref()
        .ok_or("Select a Persona person in the sandbox")?
        .id;
    if !matches!(app.session.next_editor_undo(), Some(EditorCommand::SetProperty { node_id, key, .. })
        if *node_id == id && key == OVERRIDES)
    {
        return Err(
            "The latest undo entry is not a control edit for the selected character.".into(),
        );
    }
    let revision = live.revision;
    app.undo();
    refresh(app);
    if app.persona_sandbox.live.revision == revision {
        return Err("The committed Persona edit could not be undone.".into());
    }
    Ok(())
}

fn absolute_path(path: &str) -> Result<&Path, String> {
    let path = Path::new(path);
    if !path.is_absolute() {
        return Err("Choose an absolute local path.".into());
    }
    Ok(path)
}

fn run(app: &mut ForeplayEditorApp, ctx: &egui::Context, command: Command) -> Reply {
    match command {
        Command::ListLibrary => {
            app.persona_sandbox.refresh_library();
            let characters = app
                .persona_sandbox
                .library()
                .iter()
                .map(|entry| json!({"character_id":entry.id, "name":entry.name}))
                .collect::<Vec<_>>();
            return Ok(json!({"characters":characters}));
        }
        Command::PreparePerson { character_id } => {
            let ready = super::persona_sandbox::prepare_library_person(app, &character_id, ctx)?;
            return Ok(json!({"ready":ready, "scene":app.active_scene_index}));
        }
        Command::AddPerson {
            character_id,
            scene,
        } => {
            if scene != app.active_scene_index {
                return Err("The active scene changed while loading the character.".into());
            }
            super::persona_sandbox::place_library_person(app, &character_id, ctx)?;
            refresh(app);
        }
        Command::Inspect => {}
        Command::CheckCharacterFiles => {
            let checked = super::persona_sandbox::recheck_active_character_files(app, ctx);
            refresh(app);
            return checked.map(|count| json!({"checked_characters":count}));
        }
        Command::ExportScene {
            target,
            revision,
            path,
        } => {
            authorize(app, &target, revision)?;
            if app.persona_sandbox.live.preview.is_some() {
                return Err("Apply or discard your preview before exporting the scene.".into());
            }
            let scene = super::persona_sandbox::export_portable_scene(app, absolute_path(&path)?)?;
            return Ok(json!({"scene":scene, "project":scene.with_file_name("Persona.foreplay")}));
        }
        Command::OpenScene { path } => {
            let path = absolute_path(&path)?;
            let checked = super::persona_sandbox::open_scene_copy(app, path)?;
            refresh(app);
            return Ok(json!({"opened":path, "checked_characters":checked}));
        }
        Command::OpenControlTake {
            target,
            revision,
            path,
        } => {
            let selected = authorize(app, &target, revision)?.clone();
            let take = LoadedTake::open(absolute_path(&path)?)?;
            load_take(app, &selected, take)?;
        }
        Command::SeekControlTake {
            target,
            revision,
            frame,
        } => {
            authorize(app, &target, revision)?;
            let first = app
                .persona_sandbox
                .live
                .take
                .as_ref()
                .ok_or("Open a control take first.")?
                .controls
                .first_frame;
            let index = frame
                .checked_sub(first)
                .and_then(|delta| usize::try_from(delta).ok())
                .ok_or("No Houdini sample at that frame.")?;
            preview_take_frame(app, index)?;
            let live = &mut app.persona_sandbox.live;
            if live.take_started.take().is_some() {
                live.revision = live.revision.wrapping_add(1);
            }
        }
        Command::RecordControlTakeFrame { target, revision } => {
            let selected = authorize(app, &target, revision)?.clone();
            record_take_frame(app, &selected)?;
        }
        Command::Set {
            target,
            revision,
            controls,
        } => {
            authorize(app, &target, revision)?;
            if controls.is_empty() || controls.len() > 64 {
                return Err("Send between 1 and 64 named controls".into());
            }
            change_values(app, &controls)?;
        }
        Command::Commit { target, revision } => {
            authorize(app, &target, revision)?;
            commit(app)?;
        }
        Command::UndoCommit { target, revision } => {
            authorize(app, &target, revision)?;
            undo_commit(app)?;
        }
        Command::Reset { target, revision } => {
            authorize(app, &target, revision)?;
            reset(app);
        }
    }
    inspect(app)
}

pub(crate) fn pump(app: &mut ForeplayEditorApp, ctx: &egui::Context) {
    super::persona_sandbox::pump_loading(app, ctx);
    if app.persona_sandbox.live.enable_requested {
        app.persona_sandbox.live.enable(ctx);
    }
    refresh(app);
    advance_take(app, ctx);
    if let Err(error) = ClipReview::pump(app, ctx) {
        app.persona_sandbox.live.error = Some(error);
    }
    let Some(endpoint) = app.persona_sandbox.live.endpoint.as_ref() else {
        return;
    };
    let datagrams = endpoint.take_datagrams();
    let discard = std::mem::take(&mut app.persona_sandbox.live.discard_queued);
    let live = &app.persona_sandbox.live;
    if !discard
        && !datagrams.is_empty()
        && let Some(target) = &live.selection
    {
        let token = live.token();
        if let Ok(supported) = specs(app, target) {
            let mut updates = Controls::new();
            for packet in datagrams {
                for (address, weight) in osc_packet(&packet) {
                    let Some((target, key)) = address
                        .strip_prefix("/persona/")
                        .and_then(|address| address.split_once('/'))
                    else {
                        continue;
                    };
                    if (target == "active" || target == token) && supported.contains_key(key) {
                        updates.insert(key.to_owned(), weight);
                    }
                }
            }
            if !updates.is_empty() {
                let _ = change_values(app, &updates);
            }
        }
    }
    for _ in 0..16 {
        let request = app
            .persona_sandbox
            .live
            .endpoint
            .as_ref()
            .and_then(LocalControl::command);
        let Some(request) = request else { break };
        let response = serde_json::from_slice::<Command>(&request.bytes)
            .map_err(|error| error.to_string())
            .and_then(|command| run(app, ctx, command));
        if let Ok(bytes) = serde_json::to_vec(&response) {
            let _ = request.reply.try_send(bytes);
        }
    }
}

fn preview_take_frame(app: &mut ForeplayEditorApp, frame: usize) -> Result<(), String> {
    let live = &app.persona_sandbox.live;
    let controls = live
        .take
        .as_ref()
        .and_then(|take| take.controls.samples.get(frame))
        .ok_or("No Houdini sample at that frame.")?
        .clone();
    change_values(app, &controls)?;
    let live = &mut app.persona_sandbox.live;
    if live.take_frame != frame {
        live.take_frame = frame;
        live.revision = live.revision.wrapping_add(1);
    }
    Ok(())
}

fn advance_take(app: &mut ForeplayEditorApp, ctx: &egui::Context) {
    let live = &app.persona_sandbox.live;
    let (Some(start), Some(take)) = (live.take_started, live.take.as_ref()) else {
        return;
    };
    let frame = take
        .controls
        .frame_at(ctx.input(|input| input.time) - start);
    let end = frame == take.controls.samples.len() - 1;
    let result = if frame == live.take_frame {
        Ok(())
    } else {
        preview_take_frame(app, frame)
    };
    if end || result.is_err() {
        app.persona_sandbox.live.take_started = None;
        app.persona_sandbox.live.error = result.err();
    } else {
        ctx.request_repaint_after(Duration::from_millis(16));
    }
}

fn load_take(
    app: &mut ForeplayEditorApp,
    target: &Selection,
    take: LoadedTake,
) -> Result<(), String> {
    let available = specs(app, target)?;
    if let Some(key) = take.controls.samples[0]
        .keys()
        .find(|key| !available.contains_key(*key))
    {
        return Err(format!("The selected character has no control {key}."));
    }
    let live = &mut app.persona_sandbox.live;
    live.take = Some(take);
    live.take_started = None;
    live.revision = live.revision.wrapping_add(1);
    preview_take_frame(app, 0)
}

fn record_take_frame(app: &mut ForeplayEditorApp, target: &Selection) -> Result<(), String> {
    let scene = active_scene_file(app)
        .filter(|path| path.is_file())
        .ok_or("Save and open the scene before recording a control take frame.")?;
    let live = &app.persona_sandbox.live;
    if live.take_started.is_some() {
        return Err("Pause playback before recording a frame.".into());
    }
    let take = live.take.as_ref().ok_or("Open a control take first.")?;
    let frame = live.take_frame;
    let controls = specs(app, target)?;
    let preview = live.preview.as_ref().unwrap_or(&live.committed);
    let values = take.controls.samples[frame]
        .keys()
        .map(|key| {
            let spec = controls
                .get(key)
                .ok_or_else(|| format!("Character has no control {key}"))?;
            Ok((
                key.clone(),
                preview.get(key).copied().unwrap_or(spec.default),
            ))
        })
        .collect::<Result<Controls, String>>()?;
    let revised = take.with_sample(frame, values)?;
    let (path, digest) = revised.pin(scene)?;
    persona_take::attach(app, target.id, Some((path, digest, live.take_loop)))?;
    let live = &mut app.persona_sandbox.live;
    live.take = Some(revised);
    live.revision = live.revision.wrapping_add(1);
    Ok(())
}

fn draw_take(app: &mut ForeplayEditorApp, ui: &mut egui::Ui, target: &Selection) {
    egui::CollapsingHeader::new("Houdini control take").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut app.persona_sandbox.live.take_path)
                    .hint_text("Control take JSON path"),
            );
            if ui.button("Open take").clicked() {
                let path = PathBuf::from(app.persona_sandbox.live.take_path.trim());
                let result = LoadedTake::open(&path).and_then(|take| load_take(app, target, take));
                app.persona_sandbox.live.error = result.err();
            }
        });
        let Some(node) = app.session.tree.active_scene.nodes.get(&target.id) else {
            return;
        };
        let attached = persona_take::scene_take(node)
            .ok()
            .flatten()
            .map(|(path, digest)| (path.to_owned(), digest.to_owned()));
        let attached_loop =
            node.properties.get(persona_take::TAKE_LOOP) == Some(&IrValue::Bool(true));
        if let Some((relative, digest)) = attached {
            ui.horizontal(|ui| {
                if ui.button("Preview attached take").clicked() {
                    let result = active_scene_file(app)
                        .ok_or_else(|| {
                            "Open the saved scene to preview its attached take.".to_owned()
                        })
                        .and_then(|scene| LoadedTake::open_attached(scene, &relative, &digest))
                        .and_then(|take| load_take(app, target, take));
                    if result.is_ok() {
                        app.persona_sandbox.live.take_loop = attached_loop;
                    }
                    app.persona_sandbox.live.error = result.err();
                }
                if ui.button("Remove Player take").clicked() {
                    app.persona_sandbox.live.error =
                        persona_take::attach(app, target.id, None).err();
                }
            });
        }
        let live = &mut app.persona_sandbox.live;
        let Some(loaded) = &live.take else { return };
        ui.label(&loaded.name);
        let take = &loaded.controls;
        let last = take.samples.len() - 1;
        let first = take.first_frame;
        let fps = take.fps;
        let mut frame = live.take_frame;
        let mut frame_number = first + frame as i32;
        if ui
            .add(egui::Slider::new(&mut frame_number, first..=first + last as i32).text("Frame"))
            .changed()
        {
            live.take_started = None;
            frame = (frame_number - first) as usize;
        }
        let playing = live.take_started.is_some();
        if ui
            .button(if playing { "Pause take" } else { "Play take" })
            .clicked()
        {
            if playing {
                live.take_started = None;
            } else {
                if frame == last {
                    frame = 0;
                }
                live.take_started = Some(ui.input(|input| input.time) - frame as f64 / fps);
                ui.ctx().request_repaint();
            }
        }
        if frame != app.persona_sandbox.live.take_frame {
            app.persona_sandbox.live.error = preview_take_frame(app, frame).err();
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.persona_sandbox.live.take_loop, "Loop in Player");
            if ui.button("Attach to Player").clicked() {
                let result = active_scene_file(app)
                    .filter(|path| path.is_file())
                    .ok_or_else(|| {
                        "Save and open the scene before attaching a control take.".to_owned()
                    })
                    .and_then(|scene| {
                        app.persona_sandbox
                            .live
                            .take
                            .as_ref()
                            .ok_or_else(|| "Open a control take first.".to_owned())?
                            .pin(scene)
                    })
                    .and_then(|(path, digest)| {
                        let repeat = app.persona_sandbox.live.take_loop;
                        persona_take::attach(app, target.id, Some((path, digest, repeat)))
                    });
                app.persona_sandbox.live.error = result.err();
            }
        });
        let paused = app.persona_sandbox.live.take_started.is_none();
        if ui
            .add_enabled(paused, egui::Button::new("Record current frame"))
            .on_hover_text(
                "Save the current face and body values for this frame in the scene's Player take.",
            )
            .clicked()
        {
            app.persona_sandbox.live.error = record_take_frame(app, target).err();
        }
    });
}

fn draw_player_clip(app: &mut ForeplayEditorApp, ui: &mut egui::Ui, target: &Selection) {
    let Ok(clips) = app.persona_sandbox.source_clips(&target.path) else {
        return;
    };
    if clips.is_empty() {
        return;
    }
    let Some(node) = app.session.tree.active_scene.nodes.get(&target.id) else {
        return;
    };
    let old_value = node.properties.get("persona_clip").cloned();
    let current = match &old_value {
        Some(IrValue::String(name)) => Some(name.clone()),
        _ => None,
    };
    let mut selected = current.clone();
    ui.label("Animation clip");
    egui::ComboBox::from_id_salt("persona_player_clip")
        .selected_text(current.as_deref().unwrap_or("Rest pose"))
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut selected, None, "Rest pose");
            for name in clips {
                ui.selectable_value(&mut selected, Some(name.clone()), name);
            }
        })
        .response
        .on_hover_text("Animation played by the portable Foreplay scene.");
    if selected != current {
        app.execute_command(EditorCommand::SetProperty {
            node_id: target.id,
            key: "persona_clip".into(),
            old_value,
            new_value: selected.clone().map(IrValue::String),
        });
    }
    ui.horizontal(|ui| {
        let live = &mut app.persona_sandbox.live;
        if let Some(review) = &mut live.clip_review {
            review.draw(ui);
            if ui.button("Stop preview").clicked() {
                live.clip_review = None;
                app.viewport_history_revision = app.viewport_history_revision.wrapping_add(1);
            }
        } else if selected.is_some()
            && ui.button("Preview clip").clicked()
            && let Some(node) = app.session.tree.active_scene.nodes.get(&target.id)
        {
            match ClipReview::start(app, node, ui.ctx()) {
                Ok(review) => {
                    app.persona_sandbox.live.clip_review = Some(review);
                    app.persona_sandbox.live.error = None;
                }
                Err(error) => app.persona_sandbox.live.error = Some(error),
            }
        }
    });
}

pub(super) fn draw(app: &mut ForeplayEditorApp, ctx: &egui::Context) {
    let Some(target) = app.persona_sandbox.live.selection.clone() else {
        return;
    };
    if !app.persona_sandbox.live.open {
        return;
    }
    let mut open = true;
    egui::Window::new("Persona Live")
        .id(egui::Id::new("sandbox_persona_live"))
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, 58.0))
        .default_width(310.0)
        .default_height(435.0)
        .vscroll(true)
        .open(&mut open)
        .show(ctx, |ui| {
            if let Some(node) = app.session.tree.active_scene.nodes.get(&target.id) {
                ui.strong(&node.name);
            }
            if app.persona_sandbox.live.endpoint.is_some() {
                ui.horizontal(|ui| {
                    let live = &app.persona_sandbox.live;
                    ui.label(format!("OSC {} · MCP {}", live.osc_port, live.mcp_port));
                    if ui.button("Disconnect").clicked() {
                        app.persona_sandbox.live.endpoint = None;
                    }
                });
            } else if ui.button("Enable OSC and MCP").clicked() {
                app.persona_sandbox.live.enable(ctx);
            }
            draw_player_clip(app, ui, &target);
            if let Some(error) = &app.persona_sandbox.live.error {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
            ui.horizontal(|ui| {
                let preview = app.persona_sandbox.live.preview.is_some();
                if ui
                    .add_enabled(preview, egui::Button::new("Apply changes"))
                    .clicked()
                {
                    app.persona_sandbox.live.take_started = None;
                    app.persona_sandbox.live.error = commit(app).err();
                }
                if ui
                    .add_enabled(preview, egui::Button::new("Discard preview"))
                    .clicked()
                {
                    app.persona_sandbox.live.take_started = None;
                    reset(app);
                    ctx.request_repaint();
                }
            });
            ui.add(
                egui::TextEdit::singleline(&mut app.persona_sandbox.live.control_filter)
                    .hint_text("Find a face or body control")
                    .desired_width(f32::INFINITY),
            );
            let query = app
                .persona_sandbox
                .live
                .control_filter
                .trim()
                .to_lowercase();
            let specs = match specs(app, &target) {
                Ok(specs) => specs,
                Err(error) => {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                    return;
                }
            };
            if let Ok((0, _)) = app.persona_sandbox.source_rig(&target.path) {
                ui.label("Shape study · no source skeleton");
            }
            let values = app
                .persona_sandbox
                .live
                .preview
                .as_ref()
                .unwrap_or(&app.persona_sandbox.live.committed);
            let mut updates = Controls::new();
            let mut matches = 0;
            for (section, prefix) in [("Face", "face/"), ("Body", "body/")] {
                let filtered: Vec<_> = specs
                    .iter()
                    .filter(|(key, spec)| {
                        key.starts_with(prefix)
                            && (query.is_empty()
                                || key.contains(&query)
                                || spec.label.to_lowercase().contains(&query))
                    })
                    .collect();
                matches += filtered.len();
                if !query.is_empty() && filtered.is_empty() {
                    continue;
                }
                egui::CollapsingHeader::new(section)
                    .default_open(true)
                    .open((!query.is_empty()).then_some(true))
                    .show(ui, |ui| {
                        if prefix == "face/" && filtered.is_empty() {
                            ui.label("This character has no authored face morphs.");
                        }
                        for (key, spec) in filtered {
                            let mut value = values.get(key).copied().unwrap_or(spec.default);
                            if ui
                                .push_id(key, |ui| {
                                    ui.add(
                                        egui::Slider::new(&mut value, spec.min..=spec.max)
                                            .text(&spec.label),
                                    )
                                })
                                .inner
                                .changed()
                            {
                                updates.insert(key.clone(), value);
                            }
                        }
                    });
            }
            if matches == 0 {
                ui.label("No matching controls.");
            }
            if !updates.is_empty() {
                app.persona_sandbox.live.error = change_values(app, &updates).err();
                ctx.request_repaint();
            }
            draw_take(app, ui, &target);
            super::persona_sculpt::draw(app, ui, target.id);
        });
    app.persona_sandbox.live.open = open;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persona_live_protocol::tests::packet;
    use bevy_math::{Mat4, Vec3};
    use std::{borrow::Cow, net::UdpSocket, path::Path, sync::mpsc};

    fn write_person(path: &Path) {
        let json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"weights":[0],"extras":{"targetNames":["Face - Jaw"]},"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}]}]}],"buffers":[{"byteLength":72}],"bufferViews":[{"buffer":0,"byteLength":72}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,2,0]},{"bufferView":0,"byteOffset":36,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0.4,0,0]}]}"#;
        let data = [
            0.0_f32, 0., 0., 1., 0., 0., 0., 2., 0., 0., 0., 0., 0., 0., 0., 0.4, 0., 0.,
        ];
        let glb = gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Borrowed(json),
            bin: Some(Cow::Owned(
                data.into_iter().flat_map(f32::to_le_bytes).collect(),
            )),
        };
        std::fs::write(path, glb.to_vec().unwrap()).unwrap();
    }

    fn exchange(app: &mut ForeplayEditorApp, ctx: &egui::Context, command: Command) -> Reply {
        let (_, port) = app
            .persona_sandbox
            .live
            .endpoint
            .as_ref()
            .unwrap()
            .ports()
            .unwrap();
        let (tx, rx) = mpsc::channel();
        let data = serde_json::to_vec(&command).unwrap();
        let client = std::thread::spawn(move || {
            let data =
                foreplay_platform::local_control::request_local_control(port, &data).unwrap();
            tx.send(serde_json::from_slice::<Reply>(&data).unwrap())
                .unwrap();
        });
        let limit = std::time::Instant::now() + Duration::from_secs(2);
        let value = loop {
            pump(app, ctx);
            if let Ok(value) = rx.try_recv() {
                break value;
            }
            assert!(std::time::Instant::now() < limit, "editor did not answer");
            std::thread::sleep(Duration::from_millis(3));
        };
        client.join().unwrap();
        value
    }

    #[test]
    fn persona_live_transports_drive_selected_geometry_and_commit_once() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("foreplay-persona-live-{stamp}"));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("Authored person.glb");
        write_person(&path);
        let mut app = ForeplayEditorApp::new("Live");
        app.set_sandbox_character_library(dir.clone());
        app.persona_sandbox.live.endpoint = Some(LocalControl::bind(0, 0).unwrap());
        let (udp, _) = app
            .persona_sandbox
            .live
            .endpoint
            .as_ref()
            .unwrap()
            .ports()
            .unwrap();
        let ctx = egui::Context::default();
        let listed = exchange(&mut app, &ctx, Command::ListLibrary).unwrap();
        let character_id = listed["characters"][0]["character_id"].as_str().unwrap();
        assert_eq!(character_id, "library/Authored person.glb");
        let scene = app.active_scene_index;
        assert!(
            exchange(
                &mut app,
                &ctx,
                Command::PreparePerson {
                    character_id: "../Authored person.glb".into()
                }
            )
            .is_err()
        );
        let prepare = || Command::PreparePerson {
            character_id: character_id.into(),
        };
        assert_eq!(exchange(&mut app, &ctx, prepare()).unwrap()["ready"], false);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while exchange(&mut app, &ctx, prepare()).unwrap()["ready"] != true {
            assert!(std::time::Instant::now() < deadline);
        }
        assert!(app.session.tree.active_scene.nodes.is_empty());
        let added = exchange(
            &mut app,
            &ctx,
            Command::AddPerson {
                character_id: character_id.into(),
                scene,
            },
        )
        .unwrap();
        assert_eq!(added["node"], "Authored person");
        let first = app.selected_node.unwrap();
        exchange(
            &mut app,
            &ctx,
            Command::AddPerson {
                character_id: character_id.into(),
                scene,
            },
        )
        .unwrap();
        let second = app.selected_node.unwrap();
        assert_ne!(first, second);
        app.selected_node = Some(first);
        let base = exchange(&mut app, &ctx, Command::Inspect).unwrap();
        let token = base["target"].as_str().unwrap().to_owned();
        let stats = |reply: &serde_json::Value, name: &str| -> f64 {
            reply["controls"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["name"] == name)
                .unwrap()["value"]
                .as_f64()
                .unwrap()
        };
        let sender = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        sender
            .send_to(&packet("/persona/active/face/jaw", 0.5), ("127.0.0.1", udp))
            .unwrap();
        let after_osc = exchange(&mut app, &ctx, Command::Inspect).unwrap();
        assert_eq!(stats(&after_osc, "face/jaw"), 0.5);
        let frame = exchange(
            &mut app,
            &ctx,
            Command::Set {
                target: token.clone(),
                revision: after_osc["revision"].as_u64().unwrap(),
                controls: Controls::from([("body/height".into(), 0.5)]),
            },
        )
        .unwrap();
        let node = &app.session.tree.active_scene.nodes[&first];
        let item =
            &app.persona_sandbox
                .draw_items(node, app.active_scene_index, None, Mat4::IDENTITY)[0];
        assert!((item.vertices[2].position[0] - (-0.15)).abs() < 1e-6);
        assert_eq!(
            item.model_matrix
                .transform_point3(Vec3::new(0.0, -0.5, 0.0))
                .y,
            -0.5
        );
        assert_eq!(
            item.model_matrix
                .transform_point3(Vec3::new(0.0, 0.5, 0.0))
                .y,
            0.625
        );
        assert_eq!(stats(&frame, "body/height"), 0.5);
        assert!(!node.properties.contains_key(OVERRIDES));
        let export = dir.join("Portable cast");
        assert!(
            exchange(
                &mut app,
                &ctx,
                Command::ExportScene {
                    target: token.clone(),
                    revision: frame["revision"].as_u64().unwrap(),
                    path: export.to_string_lossy().into_owned(),
                }
            )
            .is_err()
        );
        assert!(!export.exists());
        let count = app.command_history_count;
        let applied = exchange(
            &mut app,
            &ctx,
            Command::Commit {
                target: token.clone(),
                revision: frame["revision"].as_u64().unwrap(),
            },
        )
        .unwrap();
        assert_eq!(app.command_history_count, count + 1);
        assert_eq!(applied["has_preview"], false);
        app.selected_node = Some(second);
        let second_state = exchange(&mut app, &ctx, Command::Inspect).unwrap();
        assert_ne!(second_state["target"], token);
        assert_eq!(stats(&second_state, "face/jaw"), 0.0);
        assert!(
            exchange(
                &mut app,
                &ctx,
                Command::Set {
                    target: token,
                    revision: second_state["revision"].as_u64().unwrap(),
                    controls: Controls::from([("face/jaw".into(), 1.0)]),
                }
            )
            .is_err()
        );
        assert!(
            exchange(
                &mut app,
                &ctx,
                Command::UndoCommit {
                    target: second_state["target"].as_str().unwrap().into(),
                    revision: second_state["revision"].as_u64().unwrap(),
                }
            )
            .is_err()
        );
        app.selected_node = Some(first);
        let first_state = exchange(&mut app, &ctx, Command::Inspect).unwrap();
        let undone = exchange(
            &mut app,
            &ctx,
            Command::UndoCommit {
                target: first_state["target"].as_str().unwrap().into(),
                revision: first_state["revision"].as_u64().unwrap(),
            },
        )
        .unwrap();
        assert_eq!(stats(&undone, "face/jaw"), 0.0);
        assert_eq!(stats(&undone, "body/height"), 0.0);
        let take = dir.join("Jaw take.json");
        std::fs::write(&take, br#"{"schema":"persona.houdini.control-take/1","fps":24,"first_frame":0,"samples":[{"face/jaw":0},{"face/jaw":0.75}]}"#).unwrap();
        app.persona_sandbox.live.take = Some(LoadedTake::open(&take).unwrap());
        preview_take_frame(&mut app, 1).unwrap();
        assert_eq!(stats(&inspect(&app).unwrap(), "face/jaw"), 0.75);
        commit(&mut app).unwrap();
        assert_eq!(
            committed(&app.session.tree.active_scene.nodes[&first])["face/jaw"],
            0.75
        );
        app.selected_node = Some(second);
        refresh(&mut app);
        assert!(app.persona_sandbox.live.take.is_none());
        app.selected_node = Some(first);
        let state = exchange(&mut app, &ctx, Command::Inspect).unwrap();
        exchange(
            &mut app,
            &ctx,
            Command::ExportScene {
                target: state["target"].as_str().unwrap().into(),
                revision: state["revision"].as_u64().unwrap(),
                path: export.to_string_lossy().into_owned(),
            },
        )
        .unwrap();
        let relocated = dir.join("Moved cast");
        std::fs::rename(&export, &relocated).unwrap();
        exchange(
            &mut app,
            &ctx,
            Command::OpenScene {
                path: relocated.join("Scene.fscn").to_string_lossy().into_owned(),
            },
        )
        .unwrap();
        let checked = exchange(&mut app, &ctx, Command::CheckCharacterFiles).unwrap();
        assert_eq!(checked["checked_characters"], 2);
        assert_eq!(app.selected_node, Some(first));
        let state = exchange(&mut app, &ctx, Command::Inspect).unwrap();
        assert_eq!(stats(&state, "face/jaw"), 0.75);

        let take_bytes = br#"{"schema":"persona.houdini.control-take/1","fps":24,"first_frame":-4,"samples":[{"face/jaw":0.25,"body/waist":0.1},{"face/jaw":0.75,"body/waist":0.5}]}"#;
        std::fs::write(&take, take_bytes).unwrap();
        let token = state["target"].as_str().unwrap().to_owned();
        let opened = exchange(
            &mut app,
            &ctx,
            Command::OpenControlTake {
                target: token.clone(),
                revision: state["revision"].as_u64().unwrap(),
                path: take.to_string_lossy().into_owned(),
            },
        )
        .unwrap();
        let revision = opened["revision"].as_u64().unwrap();
        assert_eq!(opened["control_take"]["frame"], -4);
        assert_eq!(stats(&opened, "face/jaw"), 0.25);
        let seek = |frame| Command::SeekControlTake {
            target: token.clone(),
            revision,
            frame,
        };
        assert!(exchange(&mut app, &ctx, seek(0)).is_err());
        let sought = exchange(&mut app, &ctx, seek(-3)).unwrap();
        assert_eq!(sought["control_take"]["frame"], -3);
        assert_eq!(stats(&sought, "face/jaw"), 0.75);
        sender
            .send_to(
                &packet("/persona/active/face/jaw", 0.625),
                ("127.0.0.1", udp),
            )
            .unwrap();
        let adjusted = exchange(&mut app, &ctx, Command::Inspect).unwrap();
        assert_eq!(stats(&adjusted, "face/jaw"), 0.625);
        let record = |revision| Command::RecordControlTakeFrame {
            target: token.clone(),
            revision,
        };
        assert!(exchange(&mut app, &ctx, record(revision)).is_err());
        let recorded = exchange(
            &mut app,
            &ctx,
            record(adjusted["revision"].as_u64().unwrap()),
        )
        .unwrap();
        assert_eq!(recorded["control_take"]["frame"], -3);
        let node = &app.session.tree.active_scene.nodes[&first];
        let (relative, digest) = persona_take::scene_take(node).unwrap().unwrap();
        let (relative, digest) = (relative.to_owned(), digest.to_owned());
        let (published_take, _) = super_persona::ControlTake::resolve_scene_reference(
            &relocated.join("Scene.fscn"),
            &relative,
            &digest,
        )
        .unwrap();
        assert_eq!(published_take.first_frame, -4);
        assert_eq!(published_take.fps, 24.0);
        assert_eq!(published_take.samples[0]["face/jaw"], 0.25);
        assert_eq!(published_take.samples[0]["body/waist"], 0.1);
        assert_eq!(published_take.samples[1]["face/jaw"], 0.625);
        assert_eq!(published_take.samples[1]["body/waist"], 0.5);
        assert_eq!(committed(node)["face/jaw"], 0.75);
        assert_eq!(std::fs::read(&take).unwrap(), take_bytes);

        let revised = dir.join("Revised cast");
        let reset = exchange(
            &mut app,
            &ctx,
            Command::Reset {
                target: token.clone(),
                revision: recorded["revision"].as_u64().unwrap(),
            },
        )
        .unwrap();
        exchange(
            &mut app,
            &ctx,
            Command::ExportScene {
                target: token,
                revision: reset["revision"].as_u64().unwrap(),
                path: revised.to_string_lossy().into_owned(),
            },
        )
        .unwrap();
        app.undo();
        assert!(
            persona_take::scene_take(&app.session.tree.active_scene.nodes[&first])
                .unwrap()
                .is_none()
        );
        let moved = dir.join("Moved revised cast");
        std::fs::rename(&revised, &moved).unwrap();
        exchange(
            &mut app,
            &ctx,
            Command::OpenScene {
                path: moved.join("Scene.fscn").to_string_lossy().into_owned(),
            },
        )
        .unwrap();
        assert_eq!(
            persona_take::scene_take(&app.session.tree.active_scene.nodes[&first]).unwrap(),
            Some((relative.as_str(), digest.as_str()))
        );
        let (reopened, _) = super_persona::ControlTake::resolve_scene_reference(
            &moved.join("Scene.fscn"),
            &relative,
            &digest,
        )
        .unwrap();
        assert_eq!(reopened.sample_at(1.0 / 24.0, false)["face/jaw"], 0.625);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
