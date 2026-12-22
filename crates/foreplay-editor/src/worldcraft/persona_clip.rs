//! Viewport playback of the selected Persona's authored animation.

use std::{sync::mpsc, time::Duration};

use foreplay_ir::{IrNode, IrValue, NodeId};
use foreplay_player::portable_persona::{PersonaClipFrame, PersonaClipPreview};

use crate::ForeplayEditorApp;

use super::persona_sandbox::active_scene_file;

#[derive(Debug, PartialEq)]
struct Target {
    scene: usize,
    node: NodeId,
    revision: u64,
    attachments: [Option<IrValue>; 5],
}

impl Target {
    fn current(app: &ForeplayEditorApp, node: &IrNode) -> Self {
        Self {
            scene: app.active_scene_index,
            node: node.id,
            revision: app.persona_sandbox.live.revision,
            attachments: [
                "persona_clip",
                "persona_clip_loop",
                "persona_take",
                "persona_take_sha256",
                "persona_take_loop",
            ]
            .map(|key| node.properties.get(key).cloned()),
        }
    }
}

#[derive(Debug)]
enum Playback {
    Loading(mpsc::Receiver<Result<PersonaClipPreview, String>>),
    Ready {
        preview: PersonaClipPreview,
        frame: PersonaClipFrame,
        paused: bool,
        history: usize,
    },
}

#[derive(Debug)]
pub(super) struct ClipReview {
    target: Target,
    playback: Playback,
}

impl ClipReview {
    pub(super) fn start(
        app: &ForeplayEditorApp,
        node: &IrNode,
        ctx: &egui::Context,
    ) -> Result<Self, String> {
        let scene_file = active_scene_file(app);
        let source = app.persona_sandbox.resolve(node, scene_file)?;
        let target = Target::current(app, node);
        let weights = app
            .persona_sandbox
            .live
            .for_node(target.scene, node, &source);
        let mut snapshot = node.clone();
        snapshot.properties.insert(
            super::persona_live::override_property().into(),
            IrValue::Map(
                weights
                    .into_iter()
                    .map(|(key, weight)| (key, IrValue::F64(f64::from(weight))))
                    .collect(),
            ),
        );
        let scene_file = scene_file.map(std::path::Path::to_owned);
        let ctx = ctx.clone();
        let (sender, receiver) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("persona-clip-preview".into())
            .spawn(move || {
                let result =
                    PersonaClipPreview::open(scene_file.as_deref(), &source.path, &snapshot);
                let _ = sender.send(result);
                ctx.request_repaint();
            })
            .map_err(|error| format!("Start clip preview: {error}"))?;
        Ok(Self {
            target,
            playback: Playback::Loading(receiver),
        })
    }

    pub(super) fn frame(
        &self,
        scene: usize,
        node: NodeId,
        revision: u64,
    ) -> Option<&PersonaClipFrame> {
        if self.target.scene != scene
            || self.target.node != node
            || self.target.revision != revision
        {
            return None;
        }
        match &self.playback {
            Playback::Ready { frame, .. } => Some(frame),
            Playback::Loading(_) => None,
        }
    }

    pub(super) fn draw(&mut self, ui: &mut egui::Ui) {
        match &mut self.playback {
            Playback::Loading(_) => {
                ui.spinner();
            }
            Playback::Ready {
                preview, paused, ..
            } => {
                if ui
                    .button(if *paused { "Resume" } else { "Pause" })
                    .clicked()
                {
                    *paused = !*paused;
                    ui.ctx().request_repaint();
                }
                ui.label(format!("{:.2} s", preview.elapsed_seconds()));
            }
        }
    }

    pub(super) fn pump(app: &mut ForeplayEditorApp, ctx: &egui::Context) -> Result<(), String> {
        let Some(mut review) = app.persona_sandbox.live.clip_review.take() else {
            return Ok(());
        };
        let node = app
            .selected_node
            .and_then(|id| app.session.tree.active_scene.nodes.get(&id));
        let Some(node) = node.filter(|node| {
            !app.play_in_editor_running && review.target == Target::current(app, node)
        }) else {
            app.viewport_history_revision = app.viewport_history_revision.wrapping_add(1);
            return Ok(());
        };
        match review.advance(node, app.command_history_count, ctx) {
            Ok(changed) => {
                app.persona_sandbox.live.clip_review = Some(review);
                if changed {
                    app.viewport_history_revision = app.viewport_history_revision.wrapping_add(1);
                }
            }
            Err(error) => {
                app.viewport_history_revision = app.viewport_history_revision.wrapping_add(1);
                return Err(error);
            }
        }
        Ok(())
    }

    fn advance(
        &mut self,
        node: &IrNode,
        history_count: usize,
        ctx: &egui::Context,
    ) -> Result<bool, String> {
        match &mut self.playback {
            Playback::Loading(receiver) => {
                let preview = match receiver.try_recv() {
                    Ok(result) => result?,
                    Err(mpsc::TryRecvError::Empty) => return Ok(false),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        return Err("Clip preparation stopped.".into());
                    }
                };
                let frame = preview.frame(node)?;
                self.playback = Playback::Ready {
                    preview,
                    frame,
                    paused: false,
                    history: history_count,
                };
            }
            Playback::Ready {
                preview,
                frame,
                paused,
                history,
            } => {
                if *paused && *history == history_count {
                    return Ok(false);
                }
                if !*paused {
                    // Advance at most eight physics steps per preview frame, even after a window stall.
                    let dt = ctx.input(|input| input.stable_dt).min(1.0 / 15.0);
                    preview.advance_for(node, dt);
                }
                *frame = preview.frame(node)?;
                *history = history_count;
            }
        }
        ctx.request_repaint_after(Duration::from_millis(16));
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;
    use std::{path::PathBuf, time::Instant};

    #[test]
    #[ignore = "requires the local profiled MHR calibration scene"]
    fn persona_clip_review_draws_published_motion_and_discards_stale_selection() {
        let path = PathBuf::from(std::env::var_os("FOREPLAY_PERSONA_CLIP_FIXTURE").unwrap());
        let scene =
            foreplay_ir::IrScene::from_fscn_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let id = *scene.nodes.keys().next().unwrap();
        let mut app = ForeplayEditorApp::from_scene(scene, Some(path.to_str().unwrap().into()));
        app.selected_node = Some(id);
        let ctx = egui::Context::default();
        let node = app.session.tree.active_scene.nodes[&id].clone();
        let bytes = std::fs::read(&path).unwrap();
        app.persona_sandbox.live.clip_review = Some(ClipReview::start(&app, &node, &ctx).unwrap());
        let sample = |app: &ForeplayEditorApp| {
            let frame = app
                .persona_sandbox
                .clip_preview_frame(&node, app.active_scene_index)?;
            let (item, _) = &frame.meshes[0];
            Some(
                item.model_matrix
                    .transform_point3(Vec3::from_array(item.vertices[0].position)),
            )
        };
        let mut tick = 0;
        let mut pump = |app: &mut ForeplayEditorApp| {
            tick += 1;
            let mut output = ctx.run_ui(
                egui::RawInput {
                    time: Some(f64::from(tick) / 30.0),
                    predicted_dt: 1.0 / 30.0,
                    ..Default::default()
                },
                |_| {
                    ClipReview::pump(app, &ctx).unwrap();
                },
            );
            output.textures_delta.clear();
        };
        let deadline = Instant::now() + Duration::from_secs(180);
        let neutral = loop {
            pump(&mut app);
            if let Some(position) = sample(&app) {
                break position;
            }
            assert!(
                Instant::now() < deadline,
                "Persona clip did not become visible"
            );
            assert!(
                app.persona_sandbox.live.clip_review.is_some(),
                "Persona clip preparation failed"
            );
            std::thread::sleep(Duration::from_millis(5));
        };
        for _ in 0..60 {
            pump(&mut app);
        }
        assert!(sample(&app).unwrap().distance(neutral) > 0.25);
        assert_eq!(
            app.session.tree.active_scene.nodes[&id].properties,
            node.properties
        );
        assert_eq!(std::fs::read(path).unwrap(), bytes);
        app.selected_node = None;
        pump(&mut app);
        assert!(sample(&app).is_none());
    }
}
