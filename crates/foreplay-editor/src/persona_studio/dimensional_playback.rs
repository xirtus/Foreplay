//! Drive the calibrated source through Player while Studio edits the draft rig.

use std::{sync::mpsc, time::Duration};

use bevy_math::Vec3;
use foreplay_ir::{IrNode, IrValue, NodeId};
use foreplay_player::portable_persona::PersonaClipPreview;
use foreplay_render::{
    ClusteredLight3D, PerspectiveCamera3D, UnifiedRenderFrameInput, WgpuRenderDevice,
};

use super::{
    PersonaSourceAngle,
    dimensional::{CLIP, Dimensions},
    source_intake::{EditableGlb, PREVIEW_SIZE, SourcePreview},
};

struct Stage {
    shape: (Dimensions, Vec<f32>),
    node: IrNode,
    preview: PersonaClipPreview,
    renderer: WgpuRenderDevice,
}

impl Stage {
    fn open(
        shape: (Dimensions, Vec<f32>),
        bytes: &[u8],
        previous: Option<Self>,
    ) -> Result<Self, String> {
        let node = IrNode {
            id: NodeId::new(1, 1).unwrap(),
            name: "Calibrated Persona".into(),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            properties: [
                ("persona_clip".into(), IrValue::String(CLIP.into())),
                ("persona_clip_loop".into(), IrValue::Bool(false)),
            ]
            .into(),
            groups: vec!["persona".into()],
        };
        let preview = PersonaClipPreview::open_glb_bytes(bytes, &node)?;
        let renderer =
            previous.map_or_else(WgpuRenderDevice::new_or_fallback, |stage| stage.renderer);
        Ok(Self {
            shape,
            node,
            preview,
            renderer,
        })
    }

    fn render(
        &mut self,
        time: f64,
        view: PersonaSourceAngle,
        focus_head: bool,
    ) -> Result<SourcePreview, String> {
        let frame = self.preview.kinematic_frame_at(&self.node, time)?;
        // Player normalizes the source height around the origin. Keep a fixed
        // camera over the whole clip so fitting is visible without camera motion.
        let target = if focus_head {
            Vec3::new(0.0, 0.42, 0.0)
        } else {
            Vec3::ZERO
        };
        let radius = if focus_head { 0.50 } else { 1.84 };
        let direction = match view {
            PersonaSourceAngle::Front => Vec3::Z,
            PersonaSourceAngle::Profile => Vec3::X,
            PersonaSourceAngle::Studio => Vec3::new(0.31, 0.075, 0.95),
        };
        let mut camera = PerspectiveCamera3D::new(target + direction * radius, 35.0, 1.0);
        camera.look_at(target, Vec3::Y);
        let mut input = UnifiedRenderFrameInput::new(PREVIEW_SIZE, PREVIEW_SIZE, camera);
        input.config.enable_ssgi = false;
        input.config.enable_ssr = false;
        input.config.enable_volumetric_fog = false;
        input.config.enable_taa = false;
        input.lights.push(ClusteredLight3D::directional(
            [-0.25, -0.6, -1.0],
            [1.0, 0.96, 0.93],
            2.0,
            false,
        ));
        (input.draw_items, input.imported_pbr_textures) = frame.meshes.into_iter().unzip();
        let rendered = self
            .renderer
            .render_scene_unified_hdr(&input)
            .map_err(|error| error.to_string())?;
        Ok(SourcePreview {
            rgba: rendered.rgba8,
            facial_pose: None,
            groom: None,
        })
    }
}

struct Rendered {
    stage: Stage,
    preview: SourcePreview,
    time: f64,
}

#[derive(Default)]
pub(super) struct DimensionalPlayback {
    time: Option<f64>,
    playing: bool,
    staged: Option<Stage>,
    pending: Option<mpsc::Receiver<Result<Rendered, String>>>,
    shown_time: Option<f64>,
    #[cfg(test)]
    shown_shape: Option<Dimensions>,
}

impl DimensionalPlayback {
    pub(super) fn draw(&mut self, ui: &mut egui::Ui, duration: f64) -> bool {
        let mut restore_rest = false;
        ui.horizontal(|ui| {
            if self.playing {
                let dt = f64::from(ui.input(|input| input.stable_dt).min(1.0 / 15.0));
                self.time = self.time.map(|time| (time + dt).rem_euclid(duration));
                ui.ctx().request_repaint_after(Duration::from_millis(16));
            }
            let label = if self.playing {
                "Pause flex"
            } else {
                "Play flex"
            };
            if ui.button(label).clicked() {
                self.time.get_or_insert(0.0);
                self.playing = !self.playing;
            }
            if let Some(time) = &mut self.time {
                if ui
                    .add(
                        egui::Slider::new(time, 0.0..=duration)
                            .text("Flex time")
                            .suffix(" s"),
                    )
                    .changed()
                {
                    self.playing = false;
                }
                restore_rest = ui.button("Rest preview").clicked();
            }
        });
        if restore_rest {
            *self = Self::default();
        }
        restore_rest
    }

    pub(super) fn active(&self) -> bool {
        self.time.is_some()
    }

    pub(super) fn preparing(&self) -> bool {
        self.pending.is_some()
    }

    #[cfg(test)]
    pub(super) fn presented_state(&self) -> Option<(Dimensions, f64)> {
        Some((self.shown_shape?, self.shown_time?))
    }

    #[cfg(test)]
    pub(super) fn presented(
        &self,
    ) -> Option<(
        Dimensions,
        f64,
        foreplay_player::portable_persona::PersonaClipFrame,
    )> {
        let stage = self.staged.as_ref()?;
        let time = self.shown_time?;
        Some((
            stage.shape.0,
            time,
            stage.preview.kinematic_frame_at(&stage.node, time).unwrap(),
        ))
    }

    #[cfg(test)]
    pub(super) fn playing(&self) -> bool {
        self.playing
    }

    pub(super) fn poll(&mut self) -> Option<Result<SourcePreview, String>> {
        let result = match self.pending.as_ref()?.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Err("Flex preview stopped.".into()),
        };
        self.pending = None;
        Some(
            result
                .map(|result| {
                    #[cfg(test)]
                    {
                        self.shown_shape = Some(result.stage.shape.0);
                    }
                    self.staged = Some(result.stage);
                    self.shown_time = Some(result.time);
                    result.preview
                })
                .inspect_err(|_| {
                    self.playing = false;
                    self.shown_time = self.time;
                }),
        )
    }

    pub(super) fn request(
        &mut self,
        asset: &EditableGlb,
        angle: PersonaSourceAngle,
        focus_head: bool,
        dirty: bool,
        ctx: &egui::Context,
    ) -> bool {
        let Some(time) = self.time else { return false };
        if self.preparing() || (!dirty && self.shown_time == Some(time)) {
            return false;
        }
        let Some((shape, create)) = asset.dimensional_draft() else {
            return false;
        };
        let previous = self.staged.take();
        let context = ctx.clone();
        let (sender, receiver) = mpsc::sync_channel(1);
        self.pending = Some(receiver);
        std::thread::spawn(move || {
            let result = (|| {
                let mut stage = match previous {
                    Some(stage) if stage.shape == shape => stage,
                    other => Stage::open(shape, &create()?, other)?,
                };
                let preview = stage.render(time, angle, focus_head)?;
                Ok(Rendered {
                    stage,
                    preview,
                    time,
                })
            })();
            let _ = sender.send(result);
            context.request_repaint();
        });
        true
    }
}
