// SPDX-License-Identifier: MPL-2.0
//! Scenic bookmarks in the mounted showcase, in Foreplay metres. Mirrors
//! the Landscape and tree anchors in Map_Showcase_GDS-C (world.json).
//! The player and the simulation stay at the point where the lens was opened.
use super::*;
use crate::hyper_draw::Lens;
use bevy_math::{Vec2, Vec3};

struct Vista {
    title: &'static str,
    eye: [f32; 3],
    aim: [f32; 3],
    field: f32,
    hour: f64,
}
pub(super) const COUNT: usize = VISTAS.len();
const VISTAS: &[Vista] = &[
    Vista {
        title: "Amber headland",
        eye: [840., 4.6, -101.],
        aim: [822., 6., -117.],
        field: 77.,
        hour: 6.62,
    },
    Vista {
        title: "West of the crossing",
        eye: [156., 3.2, -191.],
        aim: [151., 4.8, -220.],
        field: 72.,
        hour: 16.5,
    },
    Vista {
        title: "In the hollow",
        eye: [646., 15.3, -64.],
        aim: [678., 6.3, -53.],
        field: 59.,
        hour: 7.,
    },
    Vista {
        title: "The high pines",
        eye: [-3., 11., -612.],
        aim: [6., 16., -629.],
        field: 72.,
        hour: 8.,
    },
    Vista {
        title: "Rock gardens",
        eye: [456., 8.4, -60.],
        aim: [475., 14.3, -72.],
        field: 63.,
        hour: 17.,
    },
    Vista {
        title: "The windbreak",
        eye: [345., 10.1, -72.],
        aim: [325., 7., -80.],
        field: 65.,
        hour: 7.85,
    },
    Vista {
        title: "Evening ferry",
        eye: [217., 5., 240.],
        aim: [138., 4., 36.],
        field: 67.,
        hour: 17.5,
    },
    Vista {
        title: "The forest edge",
        eye: [54., 5.7, 61.],
        aim: [70., 9.1, 45.],
        field: 64.,
        hour: 7.7,
    },
    Vista {
        title: "Across the sound",
        eye: [200., 35., -174.],
        aim: [146., 4., -168.],
        field: 72.,
        hour: 16.25,
    },
    Vista {
        title: "The eastern shore",
        eye: [818., 4., -121.],
        aim: [838., 5.2, -111.],
        field: 68.,
        hour: 17.4,
    },
];
#[derive(Default)]
pub(super) struct Album {
    pub index: usize,
    pub clean: bool,
    zoom: f32,
    look: Vec2,
    hour: f64,
}
impl Album {
    pub fn advance(&mut self, step: i32) {
        self.index = (self.index as i32 + step).rem_euclid(COUNT as i32) as usize;
        self.zoom = 0.;
        self.look = Vec2::ZERO;
        self.hour = 0.;
    }
    pub fn zoom(&mut self, d: f32) {
        if d.is_finite() {
            self.zoom = (self.zoom - d * 4.).clamp(-55., 48.);
        }
    }
    pub fn turn(&mut self, dx: f32, dy: f32) {
        let offset = Vec2::new(dx, dy);
        if offset.is_finite() {
            self.look += offset.clamp_length_max(900.) * 0.003;
            self.look.x = self.look.x.rem_euclid(std::f32::consts::TAU);
            self.look.y = self.look.y.clamp(-2., 2.);
        }
    }
    pub fn light(&mut self) {
        self.hour = (self.hour + 2.).rem_euclid(24.);
    }
    pub fn shot(&self, elapsed: f32, glide: bool) -> Lens {
        let view = &VISTAS[self.index];
        let origin = Vec3::from(view.eye);
        let focus = Vec3::from(view.aim);
        let delta = focus - origin;
        let angle = delta.x.atan2(-delta.z) + self.look.x;
        let pitch = (delta.y.atan2(delta.with_y(0.).length()) - self.look.y).clamp(-1.50, 1.50);
        let forward = Vec3::new(
            angle.sin() * pitch.cos(),
            pitch.sin(),
            -angle.cos() * pitch.cos(),
        );
        let s = if glide { (elapsed * 0.086).sin() } else { 0. };
        let pan = Vec3::new(angle.cos(), 0., angle.sin()) * (1.7 * s) + Vec3::Y * (0.15 * s);
        Lens {
            eye: origin + pan,
            focus: origin + forward * delta.length(),
            fov: (view.field + self.zoom).clamp(17., 105.),
            hour: (view.hour + self.hour).rem_euclid(24.),
            time: f64::from(elapsed),
        }
    }
    pub fn title(&self) -> &'static str {
        VISTAS[self.index].title
    }
    pub fn paint(&self, ui: &egui::Ui) {
        if self.clean {
            return;
        }
        let p = ui.painter();
        let rect = ui.max_rect();
        let font = |size| FontId::new(size, FontFamily::Name("Coast".into()));
        let ink = Color32::from_rgb(255, 247, 224);
        let amber = Color32::from_rgb(244, 195, 105);
        crate::hyper_widgets::fade(
            p,
            Rect::from_min_max(rect.left_bottom() - vec2(0., 189.), rect.right_bottom()),
            false,
            221,
            0,
        );
        let at = rect.left_bottom() + vec2(52., -83.);
        p.text(
            at,
            Align2::LEFT_CENTER,
            &format!("ISLAND VIEWS     {:02}   /   {:02}", self.index + 1, COUNT),
            font(14.),
            amber,
        );
        p.text(
            at + vec2(0., 38.),
            Align2::LEFT_CENTER,
            self.title(),
            font(29.),
            ink,
        );
        p.text(rect.right_bottom()-vec2(54.,43.),Align2::RIGHT_CENTER,"Arrows   View      Drag   Look      Wheel   Zoom      F3   Light      F1   Hide      Esc   Back",font(15.),ink);
    }
}

#[test]
fn scenic_controls_are_bounded_and_reversible() {
    let mut a = Album::default();
    let l = a.shot(0., false);
    for _ in 0..COUNT {
        let lens = a.shot(0., false);
        assert!(lens.eye.is_finite() && lens.focus.is_finite());
        assert!(lens.eye.distance(lens.focus) > 1.);
        a.turn(1e6, -1e6);
        a.zoom(f32::MAX);
        a.light();
        let n = a.shot(8., true);
        assert!(n.fov >= 17. && n.hour < 24. && n.focus.is_finite());
        a.advance(-1);
    }
    let next = a.shot(0., false);
    assert_eq!(l.eye, next.eye);
    assert_eq!(l.focus, next.focus);
    assert_eq!(l.fov, next.fov);
    assert_eq!(l.hour, next.hour);
}
