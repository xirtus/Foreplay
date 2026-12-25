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

/// What there is to say on a dive.
#[derive(Debug)]
pub struct Below {
    pub now: f32,
    /// Radians from north, which is away from the beach.
    pub heading: f32,
    pub depth: f32,
    pub air: f32,
    pub health: f32,
    pub strength: f32,
    pub worth: u32,
    pub charts: u32,
    pub caught: u32,
    pub hint: Option<String>,
    pub said: Option<(String, f32)>,
    /// How far to the right each lies (radians), how many metres off, and what it is.
    pub marks: Vec<((f32, f32), &'static str)>,
    /// Where on the picture a shark is (-1 to 1), what it does, and all it weighs.
    pub minds: Vec<(bevy_math::Vec2, String, Vec<(String, f32, String)>)>,
    pub armed: f32,
    pub loaded: bool,
    pub sheltered: bool,
    pub sore: f32,
    pub faint: f32,
    pub help: bool,
}

pub enum Say<'a> {
    Surf(Words<'a>),
    Dive(Below),
}

const LIME: Color32 = Color32::from_rgb(190, 255, 60);
const AQUA: Color32 = Color32::from_rgb(70, 225, 255);
const PINK: Color32 = Color32::from_rgb(255, 70, 150);

impl Hud {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self { ctx: egui::Context::default(), paint: egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default()) }
    }

    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView, size: (u32, u32), w: &Say<'_>) {
        // the same share of the picture on every screen
        let scale = (size.1 as f32 / 720.0).max(0.5);
        let all = vec2(size.0 as f32, size.1 as f32) / scale;
        let mut input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(pos2(0.0, 0.0), all)), ..Default::default() };
        input.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(scale);
        let full = self.ctx.run_ui(input, |ui| match w {
            Say::Surf(w) => write(ui.painter(), all, w),
            Say::Dive(w) => below(ui.painter(), all, w),
        });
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
    let say = |at, side, text: &str, size, colour| say(p, at, side, text, size, colour);
    let edge = 28.0;
    say(pos2(all.x - edge, 20.0), Align2::RIGHT_TOP, &w.score.points.to_string(), 44.0, Color32::WHITE);
    say(pos2(all.x - edge, 70.0), Align2::RIGHT_TOP, &format!("Best {}", w.score.best), 17.0, Color32::from_white_alpha(215));
    say(pos2(edge, all.y - 24.0), Align2::LEFT_BOTTOM, &format!("{:.0} km/h", w.speed * 3.6), 24.0, Color32::WHITE);
    // strength always, breath only when it is short
    let bar = |y, name: &str, left, colour| bar(p, pos2(edge, y), name, left, colour);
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
        list(
            p,
            pos2(edge, 62.0),
            &[
                ("Up / Down", "climb or drop down the face"),
                ("Right / Left", "faster, or slow down into the tube"),
                ("Shift", "crouch low"),
                ("Space", "get up on the wave, launch off the lip"),
                ("In the air", "Up / Down spins, E grabs the board"),
                ("Under water", "Up swims to the surface"),
                ("C", "change the view"),
                ("P", "watch the pilot ride"),
                ("G", "go diving on the reef"),
                ("R, M, H", "restart, sound, this list"),
            ],
        );
    }
}

fn say(p: &egui::Painter, at: egui::Pos2, side: Align2, text: &str, size: f32, colour: Color32) -> egui::Rect {
    let font = FontId::proportional(size);
    let shade = Color32::from_black_alpha((f32::from(colour.a()) * 0.55) as u8);
    p.text(at + vec2(0.0, size * 0.06), side, text, font.clone(), shade);
    p.text(at, side, text, font, colour)
}

fn bar(p: &egui::Painter, at: egui::Pos2, name: &str, left: f32, colour: Color32) {
    let long = 176.0;
    say(p, at - vec2(0.0, 4.0), Align2::LEFT_BOTTOM, name, 15.0, Color32::from_white_alpha(230));
    p.rect_filled(egui::Rect::from_min_size(at, vec2(long, 7.0)), 3.5, Color32::from_black_alpha(110));
    p.rect_filled(egui::Rect::from_min_size(at, vec2((long * left).max(7.0), 7.0)), 3.5, colour);
}

fn list(p: &egui::Painter, at: egui::Pos2, lines: &[(&str, &str)]) {
    p.rect_filled(egui::Rect::from_min_size(at - vec2(12.0, 10.0), vec2(392.0, 23.0 * lines.len() as f32 + 18.0)), 10.0, Color32::from_black_alpha(120));
    for (k, (key, what)) in lines.iter().enumerate() {
        let y = 23.0 * k as f32;
        say(p, at + vec2(0.0, y), Align2::LEFT_TOP, key, 16.0, LIME);
        say(p, at + vec2(112.0, y), Align2::LEFT_TOP, what, 16.0, Color32::from_white_alpha(230));
    }
}

fn below(p: &egui::Painter, all: egui::Vec2, w: &Below) {
    let edge = 28.0;
    let mid = all.x * 0.5;
    let white = Color32::from_white_alpha(230);
    // blood at the rim after a bite, and the dark that closes in without air
    for (much, colour) in [(w.sore * 0.55, [255u8, 30, 60]), (w.faint.clamp(0.0, 1.0) * 0.95, [0, 4, 14])] {
        if much < 0.02 {
            continue;
        }
        let ink = |a: f32| Color32::from_rgba_unmultiplied(colour[0], colour[1], colour[2], (a * much * 255.0) as u8);
        let mut m = egui::Mesh::default();
        let n = 40u32;
        for k in 0..=n {
            let a = k as f32 / n as f32 * std::f32::consts::TAU;
            for (r, c) in [(0.36, 0.0), (0.75, 1.0)] {
                m.colored_vertex(pos2(mid + a.cos() * all.x * r, all.y * (0.5 + a.sin() * r)), ink(c));
            }
        }
        for k in 0..n {
            let i = k * 2;
            m.add_triangle(i, i + 1, i + 2);
            m.add_triangle(i + 1, i + 3, i + 2);
        }
        p.add(egui::Shape::mesh(m));
    }
    // the compass: a quarter turn to each side
    let wide = 210.0;
    let x_of = |a: f32| mid + a / std::f32::consts::FRAC_PI_2 * wide;
    p.rect_filled(egui::Rect::from_min_max(pos2(mid - wide, 38.0), pos2(mid + wide, 40.0)), 1.0, Color32::from_white_alpha(120));
    for k in 0..16 {
        let a = k as f32 * std::f32::consts::TAU / 16.0 - w.heading;
        let a = (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        if a.abs() > std::f32::consts::FRAC_PI_2 {
            continue;
        }
        let fade = (1.0 - a.abs() / 1.6).clamp(0.0, 1.0);
        if k % 4 == 0 {
            say(p, pos2(x_of(a), 33.0), Align2::CENTER_BOTTOM, ["N", "E", "S", "W"][k / 4], 17.0, Color32::WHITE.gamma_multiply(fade));
        } else {
            p.rect_filled(egui::Rect::from_center_size(pos2(x_of(a), 33.0), vec2(1.5, 7.0)), 0.0, Color32::from_white_alpha(170).gamma_multiply(fade));
        }
    }
    for ((a, far), name) in &w.marks {
        let c = match *name { "Shark" => PINK, "Chest" => Color32::from_rgb(255, 205, 60), _ => LIME };
        let x = x_of(a.clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2));
        p.circle_filled(pos2(x, 39.0), 5.5, c);
        say(p, pos2(x, 47.0), Align2::CENTER_TOP, &format!("{name} {far:.0} m"), 14.0, c);
    }
    // the numbers
    say(p, pos2(all.x - edge, 18.0), Align2::RIGHT_TOP, &format!("{:.1} m", w.depth), 40.0, Color32::WHITE);
    say(p, pos2(all.x - edge, 62.0), Align2::RIGHT_TOP, "deep", 16.0, white);
    let mut y = all.y - 24.0;
    let mut right = |text: String, size: f32, c: Color32| {
        say(p, pos2(all.x - edge, y), Align2::RIGHT_BOTTOM, &text, size, c);
        y -= size * 1.25;
    };
    right(format!("{} in treasure", w.worth), 24.0, Color32::from_rgb(255, 205, 60));
    if w.caught > 0 {
        right(format!("{} fish", w.caught), 17.0, white);
    }
    if (1..3).contains(&w.charts) {
        right(format!("Chart: {} of 3 pieces", w.charts), 17.0, white);
    }
    bar(p, pos2(edge, all.y - 34.0), "Health", w.health, if w.health < 0.35 { PINK } else { LIME });
    bar(p, pos2(edge, all.y - 70.0), "Air", w.air, if w.air < 0.2 { PINK } else { AQUA });
    if w.strength < 0.98 {
        bar(p, pos2(edge, all.y - 106.0), "Strength", w.strength, Color32::from_rgb(255, 205, 60));
    }
    // the sight
    if w.armed > 0.1 {
        let c = if w.sheltered { PINK } else if w.loaded { Color32::WHITE } else { Color32::from_white_alpha(120) }.gamma_multiply(w.armed);
        let o = pos2(mid, all.y * 0.5);
        p.circle_filled(o, 1.8, c);
        let r = 9.0 + 14.0 * (1.0 - w.armed);
        for k in 0..3 {
            let a = k as f32 * std::f32::consts::TAU / 3.0 + std::f32::consts::FRAC_PI_2;
            p.line_segment([o + vec2(a.cos(), a.sin()) * r, o + vec2(a.cos(), a.sin()) * (r + 8.0)], egui::Stroke::new(2.0, c));
        }
        if w.sheltered {
            say(p, o + vec2(0.0, 30.0), Align2::CENTER_TOP, "Protected", 15.0, PINK);
        }
    }
    if let Some(h) = &w.hint {
        let at = pos2(mid, all.y * 0.70);
        let r = say(p, at, Align2::CENTER_CENTER, h, 21.0, Color32::WHITE);
        let key = pos2(r.left() - 24.0, at.y);
        p.rect_filled(egui::Rect::from_center_size(key, vec2(27.0, 27.0)), 6.0, LIME);
        p.text(key, Align2::CENTER_CENTER, "E", FontId::proportional(18.0), Color32::from_rgb(10, 20, 30));
    }
    if let Some((text, when)) = &w.said {
        let old = w.now - when;
        if old < 3.2 {
            let left = ((3.2 - old) / 0.7).clamp(0.0, 1.0);
            say(p, pos2(mid, all.y * 0.20), Align2::CENTER_CENTER, text, 30.0, Color32::WHITE.gamma_multiply(left));
        }
    }
    // what goes on in a shark's head
    for (at, doing, why) in &w.minds {
        let o = pos2(mid * (1.0 + at.x), all.y * 0.5 * (1.0 - at.y)) - vec2(0.0, 24.0);
        let lines = why.len().min(4) as f32;
        let box_ = egui::Rect::from_min_size(o - vec2(130.0, 34.0 + 17.0 * lines), vec2(260.0, 30.0 + 17.0 * lines));
        p.rect_filled(box_, 8.0, Color32::from_black_alpha(130));
        say(p, box_.min + vec2(10.0, 5.0), Align2::LEFT_TOP, doing, 16.0, PINK);
        for (k, (task, worth, reasons)) in why.iter().take(4).enumerate() {
            let y = box_.min.y + 27.0 + 17.0 * k as f32;
            let on = task == doing;
            p.rect_filled(egui::Rect::from_min_size(pos2(box_.min.x + 10.0, y + 13.0), vec2(240.0 * worth.clamp(0.0, 1.0), 2.0)), 1.0, if on { PINK } else { AQUA });
            say(p, pos2(box_.min.x + 10.0, y), Align2::LEFT_TOP, &format!("{task} {worth:.2}"), 12.0, if on { Color32::WHITE } else { white });
            say(p, pos2(box_.max.x - 10.0, y), Align2::RIGHT_TOP, reasons, 10.0, Color32::from_white_alpha(190));
        }
    }
    if w.help {
        list(
            p,
            pos2(edge, 62.0),
            &[
                ("W A S D", "swim; the mouse says where to"),
                ("Space / Ctrl", "up / down"),
                ("Shift", "swim hard"),
                ("Z / X", "roll over"),
                ("Right mouse", "harpoon gun; left mouse shoots"),
                ("R", "reel in the line"),
                ("E", "dig, take, open"),
                ("Q", "push a shark away"),
                ("L, C", "lamp, view"),
                ("T", "what the sharks think"),
                ("G", "back to the board"),
                ("M, H", "sound, this list"),
            ],
        );
    }
}
