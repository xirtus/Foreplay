// SPDX-License-Identifier: MPL-2.0
//! The film's developed (gamma-encoded) texture and instruments share one
//! egui pass. Keep a 16:9 matte to preserve the calibrated action lens.
use super::{Mode, RideSession, View, ride};
use egui::{Align2, Color32, FontId, Pos2, Rect, TextureId, pos2, vec2};

pub(super) struct Hud {
    context: egui::Context,
    renderer: egui_wgpu::Renderer,
    scene: TextureId,
}

pub(super) struct Instruments<'a> {
    pub ride: &'a RideSession,
    pub mode: Mode,
    pub view: View,
    pub speed: f32,
    pub visible: bool,
}

impl Instruments<'_> {
    fn draw(&self, p: &egui::Painter, area: Rect) {
        let white = Color32::WHITE;
        let accent = Color32::from_rgb(196, 246, 153);
        let dark = Color32::from_rgba_unmultiplied(8, 19, 20, 211);
        let at = |x, y| area.min + vec2(x, y);
        if self.visible {
            let top = Rect::from_min_size(at(24., 24.), vec2(312., 72.));
            p.rect_filled(top, 4, dark);
            let camera = if self.view == View::Pov {
                "POV"
            } else {
                "CHASE"
            };
            p.text(
                at(40., 42.),
                Align2::LEFT_CENTER,
                "RAINSLOT RAVINE",
                FontId::proportional(14.),
                accent,
            );
            p.text(
                at(320., 42.),
                Align2::RIGHT_CENTER,
                camera,
                FontId::monospace(14.),
                white,
            );
            p.text(
                at(40., 69.),
                Align2::LEFT_CENTER,
                format!("{:04.1} km/h", self.speed * 3.6),
                FontId::monospace(21.),
                white,
            );
            p.text(
                at(320., 69.),
                Align2::RIGHT_CENTER,
                format!("{:.2} s", self.ride.elapsed()),
                FontId::monospace(21.),
                white,
            );
            p.rect_filled(
                Rect::from_min_size(
                    at(24., 93.),
                    vec2(312. * self.ride.progress().clamp(0., 1.), 3.),
                ),
                1,
                accent,
            );
            let (gate, remaining) = match ride::GATES.get(self.ride.gates) {
                Some(&(station, name)) if station + 1.1 < self.ride.station => {
                    (name, "Missed    /    R to retry".to_owned())
                }
                Some(&(station, name)) => (
                    name,
                    format!("{:.0} m", (station - self.ride.station).max(0.)),
                ),
                None => (
                    "Timber runout",
                    format!("{:.0}%", self.ride.progress() * 100.),
                ),
            };
            p.rect_filled(Rect::from_min_max(at(960., 24.), at(1256., 64.)), 4, dark);
            p.text(
                at(976., 44.),
                Align2::LEFT_CENTER,
                gate,
                FontId::proportional(16.),
                accent,
            );
            p.text(
                at(1240., 44.),
                Align2::RIGHT_CENTER,
                remaining,
                FontId::proportional(16.),
                white,
            );
            if let Some((_, stamina, _)) = self.ride.oxide_status() {
                p.rect_filled(Rect::from_min_max(at(960., 66.), at(1256., 102.)), 4, dark);
                p.text(
                    at(976., 84.),
                    Align2::LEFT_CENTER,
                    "OXIDE   /   STAMINA",
                    FontId::proportional(14.),
                    accent,
                );
                p.text(
                    at(1240., 84.),
                    Align2::RIGHT_CENTER,
                    format!("{stamina:.0}%"),
                    FontId::monospace(16.),
                    white,
                );
            }
        }
        let tip = if self.ride.finished() {
            format!(
                "Finish in {:.2} s     /     R   Ride again",
                self.ride.elapsed()
            )
        } else {
            match self.mode {
                Mode::Riding => return,
                Mode::Ready => "W   Start pedaling".into(),
                Mode::Paused => "P   Resume".into(),
            }
        };
        p.rect_filled(Rect::from_min_max(at(160., 610.), at(1120., 688.)), 5, dark);
        p.text(
            at(640., 634.),
            Align2::CENTER_CENTER,
            tip,
            FontId::proportional(22.),
            accent,
        );
        p.text(at(640., 664.), Align2::CENTER_CENTER,
            "A / D   Steer      W   Pedal      F   Front brake      S   Rear brake      Shift   Pump      Space   Hop      C   Camera      P   Pause      R   Reset      H   HUD",
            FontId::proportional(15.), white);
    }
}

impl Hud {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        scene: &wgpu::TextureView,
    ) -> Self {
        let mut renderer = egui_wgpu::Renderer::new(device, format, Default::default());
        let scene = renderer.register_native_texture(device, scene, wgpu::FilterMode::Linear);
        Self {
            context: egui::Context::default(),
            renderer,
            scene,
        }
    }

    pub fn submit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::Texture,
        mut encoder: wgpu::CommandEncoder,
        instruments: Instruments<'_>,
    ) {
        let size = vec2(target.width() as f32, target.height() as f32);
        let scale = (size.x / 1280.).min(size.y / 720.);
        let screen = Rect::from_min_size(Pos2::ZERO, size / scale);
        let scene = Rect::from_center_size(screen.center(), vec2(1280., 720.));
        let mut raw = egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        };
        raw.viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(scale);
        let output = self.context.run_ui(raw, |ui| {
            let uv = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.));
            ui.painter().image(self.scene, scene, uv, Color32::WHITE);
            instruments.draw(ui.painter(), scene);
        });
        for (id, changes) in &output.textures_delta.set {
            for change in changes {
                self.renderer.update_texture(device, queue, *id, change);
            }
        }
        let desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [target.width(), target.height()],
            pixels_per_point: output.pixels_per_point,
        };
        let jobs = self
            .context
            .tessellate(output.shapes, output.pixels_per_point);
        let extra = self
            .renderer
            .update_buffers(device, queue, &mut encoder, &jobs, &desc);
        let view = target.create_view(&Default::default());
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Threadline display"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        self.renderer
            .render(&mut pass.forget_lifetime(), &jobs, &desc);
        queue.submit(extra.into_iter().chain([encoder.finish()]));
        for id in &output.textures_delta.free {
            self.renderer.free_texture(id);
        }
    }
}
