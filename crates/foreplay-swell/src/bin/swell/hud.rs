// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Points, tricks and keys over the picture.
use crate::score::Score;
use egui::{Align2, Color32, FontId, pos2, vec2};

pub struct Hud {
    ctx: egui::Context,
    paint: egui_wgpu::Renderer,
}

/// What there is to say.
pub struct Words<'a> {
    pub score: &'a Score,
    pub now: f32,
    /// Seconds in the tube so far.
    pub tube: f32,
    pub speed: f32,
    /// Strength and breath left, 0 to 1, and whether the legs are too tired to pump.
    pub strength: f32,
    pub breath: f32,
    pub tired: bool,
    pub help: bool,
    pub watching: bool,
}

const LIME: Color32 = Color32::from_rgb(190, 255, 60);
const AQUA: Color32 = Color32::from_rgb(70, 225, 255);
const PINK: Color32 = Color32::from_rgb(255, 70, 150);

impl Hud {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self { ctx: egui::Context::default(), paint: egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default()) }
    }

    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView, size: (u32, u32), w: &Words<'_>) {
        // the same share of the picture on every screen
        let scale = (size.1 as f32 / 720.0).max(0.5);
        let all = vec2(size.0 as f32, size.1 as f32) / scale;
        let mut input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(pos2(0.0, 0.0), all)), ..Default::default() };
        input.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(scale);
        let full = self.ctx.run_ui(input, |ui| write(ui.painter(), all, w));
        for (id, set) in &full.textures_delta.set {
            for one in set {
                self.paint.update_texture(device, queue, *id, one);
            }
        }
        let jobs = self.ctx.tessellate(full.shapes, full.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: full.pixels_per_point };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let more = self.paint.update_buffers(device, queue, &mut enc, &jobs, &screen);
        {
            let mut pass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("hud"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    ..Default::default()
                })
                .forget_lifetime();
            self.paint.render(&mut pass, &jobs, &screen);
        }
        queue.submit(more.into_iter().chain([enc.finish()]));
        for id in &full.textures_delta.free {
            self.paint.free_texture(id);
        }
    }
}

fn write(p: &egui::Painter, all: egui::Vec2, w: &Words<'_>) {
    let say = |at: egui::Pos2, side: Align2, text: &str, size: f32, colour: Color32| {
        let font = FontId::proportional(size);
        let shade = Color32::from_black_alpha((f32::from(colour.a()) * 0.55) as u8);
        p.text(at + vec2(0.0, size * 0.06), side, text, font.clone(), shade);
        p.text(at, side, text, font, colour);
    };
    let edge = 28.0;
    say(pos2(all.x - edge, 20.0), Align2::RIGHT_TOP, &w.score.points.to_string(), 44.0, Color32::WHITE);
    say(pos2(all.x - edge, 70.0), Align2::RIGHT_TOP, &format!("Best {}", w.score.best), 17.0, Color32::from_white_alpha(215));
    say(pos2(edge, all.y - 24.0), Align2::LEFT_BOTTOM, &format!("{:.0} km/h", w.speed * 3.6), 24.0, Color32::WHITE);
    // strength always, breath only when it is short
    let bar = |y: f32, name: &str, left: f32, colour: Color32| {
        let (at, long) = (pos2(edge, y), 176.0);
        say(at - vec2(0.0, 4.0), Align2::LEFT_BOTTOM, name, 15.0, Color32::from_white_alpha(230));
        p.rect_filled(egui::Rect::from_min_size(at, vec2(long, 7.0)), 3.5, Color32::from_black_alpha(110));
        p.rect_filled(egui::Rect::from_min_size(at, vec2((long * left).max(7.0), 7.0)), 3.5, colour);
    };
    bar(all.y - 72.0, if w.tired { "Tired" } else { "Strength" }, w.strength, if w.tired { PINK } else { LIME });
    if w.breath < 0.995 {
        bar(all.y - 106.0, "Breath", w.breath, if w.breath < 0.3 { PINK } else { AQUA });
    }
    if w.tube > 0.3 {
        say(pos2(all.x * 0.5, all.y - 34.0), Align2::CENTER_BOTTOM, &format!("In the tube {:.1} s", w.tube), 30.0, LIME);
    }
    if let Some((name, worth, when)) = &w.score.said {
        let old = w.now - when;
        if old < 2.2 {
            let left = ((2.2 - old) / 0.6).clamp(0.0, 1.0);
            let jump = 1.0 + 0.35 * (1.0 - old / 0.14).clamp(0.0, 1.0);
            let c = if *worth == 0 { PINK } else { LIME }.gamma_multiply(left);
            say(pos2(all.x * 0.5, all.y * 0.17), Align2::CENTER_CENTER, name, 42.0 * jump, c);
            if *worth > 0 {
                let run = if w.score.run > 1 { format!("+{worth}   {} in a row", w.score.run) } else { format!("+{worth}") };
                say(pos2(all.x * 0.5, all.y * 0.17 + 38.0), Align2::CENTER_CENTER, &run, 21.0, Color32::WHITE.gamma_multiply(left));
            }
        }
    }
    if w.watching {
        say(pos2(edge, 22.0), Align2::LEFT_TOP, "Watching. Press any arrow to ride", 18.0, Color32::from_white_alpha(230));
    }
    if w.help {
        let lines = [
            ("Up / Down", "climb or drop down the face"),
            ("Right / Left", "faster, or slow down into the tube"),
            ("Shift", "crouch low"),
            ("Space", "launch off the lip"),
            ("In the air", "Up / Down spins, E grabs the board"),
            ("Under water", "Up swims to the surface"),
            ("C", "change the view"),
            ("P", "watch the pilot ride"),
            ("R, M, H", "restart, sound, this list"),
        ];
        let box_ = egui::Rect::from_min_size(pos2(edge - 12.0, 52.0), vec2(392.0, 23.0 * lines.len() as f32 + 18.0));
        p.rect_filled(box_, 10.0, Color32::from_black_alpha(120));
        let mut y = 62.0;
        for (key, what) in lines {
            say(pos2(edge, y), Align2::LEFT_TOP, key, 16.0, LIME);
            say(pos2(edge + 112.0, y), Align2::LEFT_TOP, what, 16.0, Color32::from_white_alpha(230));
            y += 23.0;
        }
    }
}
