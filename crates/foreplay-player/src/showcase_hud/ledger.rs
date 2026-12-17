// SPDX-License-Identifier: MPL-2.0
//! Shared compass, save notices and keyboard-opened journal. The host supplies
//! the current rows and bearing. Painting never changes RPG or input state.
use super::{AMBER, CREAM, Hud, INK, MINT, TRACK};
use egui::{Align2, Color32 as Color, FontId, Stroke};
use std::f32::consts::{FRAC_PI_4, PI};

pub(super) const ACTIONS: &str =
    "WASD Move  G Interact  E/Q Choose  F Cast  Space Pulse  Shift Guard";
pub(super) const BOOK: &str = "I Pack  J Journal  K Skills  H Chart";
pub(super) const EXTRAS: &str = "Z Sprint  C Jump  N Mount  V View  Arrows Look  X Class";

impl Hud<'_> {
    fn rule(&self, x: f32, y: f32, end: f32, ink: Color) {
        self.painter.line_segment(
            [self.point(x, y), self.point(end, y)],
            Stroke::new(self.scale, ink),
        );
    }
    fn diamond(&self, x: f32, y: f32, r: f32, ink: Color) {
        let pts = [[x - r, y], [x, y - r * 1.33], [x + r, y], [x, y + r * 1.33]]
            .map(|[a, b]| self.point(a, b));
        self.painter
            .add(egui::Shape::convex_polygon(pts.to_vec(), ink, Stroke::NONE));
    }

    pub(super) fn compass(&self, x: f32, y: f32, w: f32, heading: f32, bearing: Option<f32>) {
        let half = w * 0.5;
        let base = y + 4.;
        self.block(
            x - half - 7.,
            y - 17.,
            w + 14.,
            38.,
            9.,
            Color::from_rgba_unmultiplied(4, 18, 25, 188),
        );
        self.rule(x - half, base, x + half, Color::from_white_alpha(83));
        let fov = PI * 0.58;
        let tick = FRAC_PI_4 / 4.;
        let anchor = (heading / tick).round() as i32;
        for i in anchor - 10..=anchor + 10 {
            let dx = (i as f32 * tick - heading) * half / fov;
            if dx.abs() > half - 5. {
                continue;
            }
            self.block(
                x + dx,
                base,
                1.,
                if i % 4 == 0 { 7. } else { 3. },
                0.,
                CREAM,
            );
            if i % 4 == 0 {
                let label =
                    ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][(i / 4).rem_euclid(8) as usize];
                self.painter.text(
                    self.point(x + dx, y - 6.),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::monospace(11. * self.scale),
                    if label == "N" { AMBER } else { CREAM },
                );
            }
        }
        self.diamond(x, base + 10., 3., CREAM);
        if let Some(dir) = bearing.filter(|v| v.is_finite()) {
            // Keep a distinct directional pointer when the target is behind.
            let t = dir.sin().atan2(dir.cos()) / fov;
            let dx = t.clamp(-1., 1.) * half;
            let p = x + dx;
            if t.abs() <= 1. {
                self.diamond(p, base, 5.8, INK);
                self.diamond(p, base, 4.4, AMBER);
            } else {
                let a = -8. * t.signum();
                self.painter.add(egui::Shape::convex_polygon(
                    vec![
                        self.point(p, base),
                        self.point(p + a, base - 6.),
                        self.point(p + a, base + 6.),
                    ],
                    AMBER,
                    Stroke::NONE,
                ));
            }
        }
    }

    pub(super) fn toast(&self, x: f32, y: f32, width: f32, msg: Option<&str>) {
        let Some(msg) = msg.filter(|s| !s.is_empty()) else {
            return;
        };
        let length = (self
            .painter
            .layout_no_wrap(msg.into(), FontId::proportional(16. * self.scale), CREAM)
            .size()
            .x
            / self.scale
            + 48.)
            .min(width);
        self.block(
            x,
            y - 16.,
            length,
            32.,
            7.,
            Color::from_rgba_unmultiplied(4, 20, 29, 237),
        );
        self.diamond(x + 15., y, 4.2, MINT);
        self.line(
            x + 30.,
            y,
            length - 42.,
            msg,
            FontId::proportional(16.),
            CREAM,
        );
    }

    pub(super) fn journal(
        &self,
        w: f32,
        h: f32,
        rows: &[(String, String)],
        message: Option<&str>,
        golden: bool,
    ) {
        let Some(((title, sub), body)) = rows.split_first() else {
            return;
        };
        let gold = if golden {
            Color::from_rgb(255, 213, 139)
        } else {
            AMBER
        };
        let sheet = if golden {
            Color::from_rgb(16, 29, 39)
        } else {
            INK
        };
        let width = (w - 44.).min(756.);
        let height = (h - 42.).min(580.);
        let x = (w - width) * 0.5;
        let y = (h - height) * 0.5;
        let right = x + width;
        let end = y + height;
        self.block(0., 0., w, h, 0., Color::from_black_alpha(127));
        self.block(
            x + 3.,
            y + 9.,
            width,
            height,
            11.,
            Color::from_black_alpha(79),
        );
        self.block(x, y, width, height, 11., sheet);
        self.rule(x + 16., y, right - 16., gold);
        self.diamond(w * 0.5, y, 5., gold);
        self.line(
            x + 28.,
            y + 33.,
            width - 218.,
            title,
            FontId::proportional(28.),
            CREAM,
        );
        self.line(
            right - 170.,
            y + 32.,
            142.,
            "THE LAST BEACON",
            FontId::monospace(14.),
            gold,
        );
        self.line(
            x + 29.,
            y + 65.,
            width - 58.,
            sub,
            FontId::proportional(16.),
            MINT,
        );
        self.rule(x + 22., y + 88., right - 22., TRACK);
        let row = (height - 180.) / body.len().max(1) as f32;
        for (i, (label, value)) in body.iter().enumerate() {
            let at = y + 95. + row * (i as f32 + 0.5);
            if i % 2 == 0 {
                self.block(
                    x + 15.,
                    at - row * 0.5,
                    width - 30.,
                    row,
                    2.,
                    Color::from_white_alpha(9),
                );
            }
            self.diamond(x + 33., at, 3.15, if i == 0 { gold } else { MINT });
            let left = (width - 82.) * 0.32;
            let font = (row * 0.47).min(17.);
            self.line(
                x + 49.,
                at,
                left - 13.,
                label,
                FontId::proportional(font),
                gold,
            );
            self.line(
                x + 49. + left,
                at,
                width - left - 79.,
                value,
                FontId::proportional(font),
                CREAM,
            );
        }
        self.rule(x + 22., end - 77., right - 22., TRACK);
        self.legend(x + 29., end - 54., width - 58., BOOK);
        if let Some(text) = message {
            self.toast(x + 18., end - 23., width - 36., Some(text));
        } else {
            self.line(
                x + 29.,
                end - 23.,
                width - 58.,
                "Press the same key to close, or choose another page.",
                FontId::proportional(14.),
                MINT,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Pos2, Rect, vec2};

    #[test]
    fn all_pages_allow_seven_rows_and_a_checkpoint_notice() {
        let ctx = egui::Context::default();
        for size in [
            vec2(1280., 720.),
            vec2(640., 360.),
            vec2(390., 844.),
            vec2(1024., 492.),
        ] {
            for golden in [true, false] {
                let scale = (size.x / 620.).min(size.y / 492.).min(1.);
                let screen = Rect::from_min_size(Pos2::ZERO, size);
                let mut rows = vec![(
                    "Captain's journal".to_owned(),
                    "Lantern Reach • A quest in progress".to_owned(),
                )];
                rows.extend((1..=7).map(|i| {
                    (
                        format!("Contract {i}"),
                        format!("Return the signet and seal to the trading post, stage {i}"),
                    )
                }));
                let frame = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ui| {
                        let h = Hud {
                            painter: ui.painter(),
                            scale,
                            origin: Pos2::ZERO,
                        };
                        h.journal(
                            size.x / scale,
                            size.y / scale,
                            &rows,
                            Some("Checkpoint saved"),
                            golden,
                        );
                    },
                );
                let mut labels = vec![];
                for s in &frame.shapes {
                    if let egui::Shape::Text(t) = &s.shape {
                        let b = Rect::from_min_size(t.pos, t.galley.size());
                        assert!(screen.contains_rect(b));
                        assert!(
                            !labels.iter().any(|(_, other)| b.intersects(*other)),
                            "{size:?} {}",
                            t.galley.text()
                        );
                        labels.push((t.galley.text(), b));
                    }
                }
                for key in ["I", "J", "K", "H", "Contract 7", "Checkpoint saved"] {
                    assert!(labels.iter().any(|(text, _)| *text == key));
                }
            }
        }
    }
}
