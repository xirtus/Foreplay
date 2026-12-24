// SPDX-License-Identifier: MPL-2.0
//! Inspect the supplied chest's skeletal animation in situ. The clock belongs
//! to this view, never to a save, a command stream or a network room.
use super::*;
use crate::hyper_draw::Lens;
use bevy_math::{Mat4, Vec3};

const END: f64 = 109. / 24.;
#[derive(Default)]
pub(super) struct Preview {
    time: f64,
    playing: bool,
    slow: bool,
    yaw: f32,
    lift: f32,
    zoom: f32,
    clean: bool,
}
impl Preview {
    pub(super) fn seconds(&self) -> f32 {
        self.time as f32
    }
    pub(super) fn step(&mut self, dt: f64) {
        if self.playing && dt.is_finite() {
            self.time =
                (self.time + dt.clamp(0., 0.1) * if self.slow { 0.25 } else { 1. }).min(END);
            self.playing = self.time < END;
        }
    }
    pub(super) fn turn(&mut self, x: f32, y: f32) {
        if x.is_finite() && y.is_finite() {
            self.yaw = (self.yaw + x * 0.008).rem_euclid(std::f32::consts::TAU);
            self.lift = (self.lift + y * 0.005).clamp(-0.32, 0.85);
        }
    }
    pub(super) fn zoom(&mut self, delta: f32) {
        if delta.is_finite() {
            self.zoom = (self.zoom + delta).clamp(-4., 7.)
        }
    }
    pub(super) fn lens(&self, pose: Mat4) -> Lens {
        let focus = Vec3::new(0., 0.33, 0.);
        let yaw = self.yaw + 0.58;
        let elevation = 0.37 + self.lift;
        let offset = Vec3::new(
            yaw.cos() * elevation.cos(),
            elevation.sin(),
            yaw.sin() * elevation.cos(),
        );
        Lens {
            eye: pose.transform_point3(focus + offset * 2.48),
            focus: pose.transform_point3(focus),
            fov: 50. - self.zoom * 3.,
            hour: 14.4,
            time: 0.,
        }
    }
    pub(super) fn input(&mut self, k: KeyCode) -> bool {
        use KeyCode::*;
        match k {
            KeyR | Escape | Backspace | Tab => return true,
            Space | Enter => {
                if self.time >= END {
                    self.time = 0.
                }
                self.playing = !self.playing;
            }
            KeyS => self.slow = !self.slow,
            ArrowLeft | ArrowRight | Home | End => {
                self.playing = false;
                self.time = match k {
                    Home => 0.,
                    End => END,
                    ArrowLeft => (self.time - 1. / 24.).max(0.),
                    _ => (self.time + 1. / 24.).min(END),
                }
            }
            KeyA => self.turn(-24., 0.),
            KeyD => self.turn(24., 0.),
            ArrowUp | NumpadAdd | Equal => self.zoom(1.),
            ArrowDown | NumpadSubtract | Minus => self.zoom(-1.),
            F1 => self.clean = !self.clean,
            _ => (),
        }
        false
    }
    pub(super) fn paint(&self, ui: &egui::Ui) {
        if self.clean {
            return;
        }
        let r = ui.max_rect();
        let panel = Rect::from_center_size(r.center_bottom() - vec2(0., 70.), vec2(860., 110.));
        let p = ui.painter();
        let gold = Color32::from_rgb(243, 192, 110);
        let slate = Color32::from_rgb(190, 206, 215);
        let font = |s| FontId::new(s, FontFamily::Name("Coast".into()));
        p.rect_filled(panel, 9., Color32::from_rgba_unmultiplied(8, 14, 22, 235));
        let left = panel.min + vec2(24., 27.);
        p.text(
            left,
            Align2::LEFT_CENTER,
            "Sealed chest",
            font(20.),
            Color32::from_rgb(255, 243, 216),
        );
        p.text(
            left + vec2(163., 0.),
            Align2::LEFT_CENTER,
            "Animation preview",
            font(16.),
            gold,
        );
        let mode = if self.playing { "Playing" } else { "Paused" };
        let speed = if self.slow { "0.25×" } else { "1×" };
        p.text(
            panel.right_top() + vec2(-24., 27.),
            Align2::RIGHT_CENTER,
            format!("{mode}     {speed}       {:.2}  /  {:.2} s", self.time, END),
            font(16.),
            slate,
        );
        let start = left + vec2(0., 25.);
        let end = start + vec2(panel.width() - 48., 0.);
        let position = start.lerp(end, (self.time / END) as f32);
        p.line_segment([start, end], egui::Stroke::new(3., Color32::from_gray(83)));
        p.line_segment([start, position], egui::Stroke::new(3., gold));
        p.circle_filled(position, 5., gold);
        p.text(start+vec2(0.,29.),Align2::LEFT_CENTER,
            "Space  Play / pause      ←  →  Step      S  Slow      Drag  Orbit      Wheel  Zoom      F1  Hide      Esc  Return",font(15.),slate);
    }
}

#[test]
fn preview_uses_private_clamped_clock() {
    use KeyCode::*;
    let mut s = Preview::default();
    s.step(0.1);
    assert_eq!(s.seconds(), 0.);
    s.input(Space);
    s.input(KeyS);
    s.step(0.08);
    assert!((s.seconds() - 0.02).abs() < 1e-6);
    s.input(ArrowRight);
    s.input(ArrowLeft);
    s.step(0.04);
    assert!((s.seconds() - 0.02).abs() < 1e-6);
    s.input(End);
    s.input(ArrowRight);
    assert_eq!(s.time, END);
    s.input(Space);
    assert_eq!(s.time, 0.);
    for _ in 0..240 {
        s.step(0.1);
    }
    assert!(!s.playing && s.time == END);
    assert!(s.input(Escape));
}
