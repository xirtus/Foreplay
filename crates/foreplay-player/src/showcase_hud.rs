// SPDX-License-Identifier: MPL-2.0
//! Keyboard-only coastal trial overlay. Draw directly on the root painter so
//! the centre stays transparent and no widgets intercept gameplay input.
pub(crate) mod golden;
mod ledger;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, vec2};
use foreplay_player::showcase::{Game, Session, api::LabView};

const CREAM: Color32 = Color32::from_rgb(255, 247, 222);
const AMBER: Color32 = Color32::from_rgb(255, 190, 86);
const MINT: Color32 = Color32::from_rgb(107, 222, 197);
const CORAL: Color32 = Color32::from_rgb(255, 139, 107);
const MUTED: Color32 = Color32::from_rgb(184, 211, 209);
const TRACK: Color32 = Color32::from_rgb(51, 84, 90);
const INK: Color32 = Color32::from_rgb(7, 33, 41);

struct Hud<'a> {
    painter: &'a Painter,
    origin: Pos2,
    scale: f32,
}

impl Hud<'_> {
    fn point(&self, x: f32, y: f32) -> Pos2 {
        self.origin + vec2(x, y) * self.scale
    }

    fn block(&self, x: f32, y: f32, w: f32, h: f32, radius: f32, color: Color32) {
        self.painter.rect_filled(
            Rect::from_min_size(self.point(x, y), vec2(w, h) * self.scale),
            radius * self.scale,
            color,
        );
    }

    fn panel(&self, x: f32, y: f32, w: f32, h: f32) {
        self.block(
            x,
            y,
            w,
            h,
            10.,
            Color32::from_rgba_unmultiplied(7, 33, 41, 234),
        );
    }

    // Fit changing telemetry without wrapping it into the controls.
    fn line(&self, x: f32, y: f32, width: f32, text: &str, mut font: FontId, color: Color32) {
        font.size *= self.scale;
        let mut galley = self
            .painter
            .layout_no_wrap(text.into(), font.clone(), color);
        let available = width * self.scale;
        if galley.size().x > available {
            font.size *= available / galley.size().x * 0.98;
            galley = self.painter.layout_no_wrap(text.into(), font, color);
        }
        self.painter.galley(
            self.point(x, y) - vec2(0., galley.size().y / 2.),
            galley,
            color,
        );
    }

    fn center(&self, x: f32, y: f32, text: &str, size: f32, color: Color32) {
        self.painter.text(
            self.point(x, y),
            Align2::CENTER_CENTER,
            text,
            FontId::proportional(size * self.scale),
            color,
        );
    }

    fn games(&self, x: f32, y: f32, width: f32, active: Game) {
        self.panel(x, y, width, 44.);
        let step = (width - 10.) / Game::ALL.len() as f32;
        for (i, g) in Game::ALL.into_iter().enumerate() {
            let left = x + 5. + step * i as f32;
            let label = match g {
                Game::Adventure => "RPG",
                Game::Driving => "Drive",
                Game::Skating => "Skate",
                Game::Flying => "Fly",
                Game::Hyper => "Beacon",
            };
            let (key, fg) = if g == active {
                self.block(left, y + 5., step, 34., 6., AMBER);
                (INK, INK)
            } else {
                (AMBER, CREAM)
            };
            self.line(
                left + step * 0.16,
                y + 22.,
                18.,
                &(i + 1).to_string(),
                FontId::monospace(15.),
                key,
            );
            self.line(
                left + step * 0.37,
                y + 22.,
                step * 0.60,
                label,
                FontId::proportional(16.),
                fg,
            );
        }
    }

    fn meter(&self, x: f32, y: f32, w: f32, (name, value): (&str, f32), color: Color32) {
        self.line(
            x,
            y,
            70.,
            &name.to_ascii_uppercase(),
            FontId::monospace(14.),
            MUTED,
        );
        let track = w - 78.;
        self.block(x + 78., y - 3.5, track, 7., 3.5, TRACK);
        let fill = track * value.clamp(0., 1.);
        if fill > 0. {
            self.block(x + 78., y - 3.5, fill, 7., 3.5, color);
        }
    }

    // Game::controls uses either pipes or double spaces between bindings.
    fn legend(&self, x: f32, y: f32, w: f32, legend: &str) {
        let bindings = legend
            .split('|')
            .flat_map(|s| s.split("  "))
            .filter_map(|s| s.trim().split_once(' '));
        let draw = |scale: f32, paint: bool| {
            let mut left = x;
            for (key, action) in bindings.clone() {
                for (text, font, color, gap) in [
                    (key, FontId::monospace(15. * scale), AMBER, 6.),
                    (action, FontId::proportional(15. * scale), CREAM, 21.),
                ] {
                    let galley = self.painter.layout_no_wrap(text.into(), font, color);
                    let size = galley.size();
                    if paint {
                        self.painter.galley(
                            self.point(left, y) - vec2(0., size.y * 0.5),
                            galley,
                            color,
                        );
                    }
                    left += (size.x + gap * scale) / self.scale;
                }
            }
            left - x - 21. * scale / self.scale
        };
        let measured = draw(self.scale, false);
        draw(self.scale * (w / measured.max(1.)).min(1.), true);
    }
}

pub fn paint(ui: &mut egui::Ui, session: &Session, view: &LabView, paused: bool) {
    let r = ui.max_rect();
    if !r.is_positive() {
        return;
    }
    // The host normally supplies a 1280-point viewport. Stack the keyboard
    // guide and selector on narrow windows before shrinking the typography.
    let stacked = r.aspect_ratio() < 1.25 && r.width() < 1080.;
    let min_size = if stacked {
        vec2(620., 600.)
    } else {
        vec2(1080., 510.)
    };
    let scale = (r.size() / min_size).min_elem().min(1.);
    let hud = Hud {
        painter: ui.painter(),
        origin: r.min,
        scale,
    };
    let w = r.width() / scale;
    let h = r.height() / scale;
    let game = session.game();
    let hyper = game == Game::Hyper;
    if let Some(rows) = session.journal().filter(|r| !r.is_empty()) {
        hud.journal(w, h, &rows, session.announcement(), false);
        return;
    }
    let margin = 20.;
    let width = w - 2. * margin;
    let title = if stacked { width } else { 590. };
    let active_color = if paused {
        AMBER
    } else if session.is_replay() {
        MINT
    } else {
        CREAM
    };
    let mode = if paused {
        "PAUSED"
    } else if session.is_replay() {
        "REPLAY"
    } else {
        "MANUAL"
    };
    let seconds = session.elapsed_ticks() / 120;
    let timer = format!("{:02}:{:02}", seconds / 60, seconds % 60);

    hud.panel(margin, margin, title, 84.);
    let left = margin + 18.;
    hud.line(
        left,
        margin + 25.,
        title - 200.,
        game.title(),
        FontId::proportional(26.),
        CREAM,
    );
    let mode_x = margin + title - 157.;
    hud.painter
        .circle_filled(hud.point(mode_x, margin + 25.), 3.8 * scale, active_color);
    hud.line(
        mode_x + 12.,
        margin + 25.,
        66.,
        mode,
        FontId::monospace(14.),
        active_color,
    );
    hud.line(
        mode_x + 88.,
        margin + 25.,
        60.,
        &timer,
        FontId::monospace(15.),
        MUTED,
    );
    hud.line(
        left,
        margin + 59.,
        title - 36.,
        &view.objective,
        FontId::proportional(17.),
        AMBER,
    );
    if stacked {
        hud.games(margin, margin + 92., width, game);
    } else {
        hud.games(w - margin - 424., margin, 424., game);
    }

    if hyper {
        let (x, y) = if stacked {
            (w - 117., 184.)
        } else {
            (w - 226., 92.)
        };
        hud.compass(
            x,
            y,
            168.,
            view.forward.x.atan2(-view.forward.z),
            session.bearing(),
        );
    }
    hud.toast(
        margin,
        if stacked { 184. } else { 128. },
        if stacked { width - 208. } else { width - 370. },
        session.announcement(),
    );
    let footer_height = if stacked { 179. } else { 119. };
    let top = h - margin - footer_height;
    let inner = width - 36.;
    hud.panel(margin, top, width, footer_height);
    let meters = if stacked { inner } else { 418. };
    let meter_x = left + inner - meters;
    let meter_y = top + if stacked { 55. } else { 24. };
    let details = if stacked { inner } else { inner - meters - 30. };
    hud.line(
        left,
        top + 24.,
        details,
        &view.status,
        FontId::monospace(16.),
        CREAM,
    );
    for (i, bar) in view.bars.iter().enumerate() {
        let step = (meters + 24.) / 2.;
        hud.meter(
            meter_x + i as f32 * step,
            meter_y,
            step - 24.,
            *bar,
            [AMBER, MINT][i],
        );
    }
    let divider = top + if stacked { 75. } else { 46. };
    hud.block(left, divider, inner, 1., 0., TRACK);
    let global = if paused {
        "P Resume  R Retry  T Replay  Esc Quit"
    } else {
        "P Pause  R Retry  T Replay  Esc Quit"
    };
    let local = if hyper {
        ledger::ACTIONS
    } else {
        game.controls()
    };
    hud.legend(
        left,
        divider + 21.,
        if stacked { inner } else { inner - 390. },
        local,
    );
    if stacked {
        hud.legend(left, divider + 51., inner, global);
        hud.legend(
            left,
            divider + 82.,
            inner,
            if hyper {
                "I Pack  J Journal  K Skills  H Chart  F5 Save  F9 Load"
            } else {
                "Tab Trials  H HUD  M Style  F5 Save  F9 Load"
            },
        );
    } else {
        hud.legend(left + inner - 358., divider + 21., 358., global);
        hud.legend(
            left,
            divider + 51.,
            inner,
            if hyper {
                "I Pack  J Journal  K Skills  H Chart  Tab Trials  F1 HUD  F5 Save  F9 Load"
            } else {
                "Tab Trials  H HUD  M Style  F5 Save  F9 Load"
            },
        );
    }

    let feedback = if view.completed {
        Some(("Trial complete", "R  Play again     T  Watch replay", MINT))
    } else if view.failed {
        Some(("Run ended", "R  Retry     T  Watch replay", CORAL))
    } else if paused {
        Some(("Paused", "P  Resume", AMBER))
    } else {
        None
    };
    if let Some((label, hint, accent)) = feedback {
        let x = w / 2.;
        let y = if view.completed || view.failed {
            (h * 0.28).max(margin + if stacked { 194. } else { 145. })
        } else {
            h * 0.47
        };
        if paused && hyper {
            hud.panel(x - 277., y - 59., 554., 151.);
            hud.legend(x - 257., y + 44., 514., ledger::EXTRAS);
            hud.legend(x - 211., y + 72., 422., "B Save  L Load  M Style  U Audio");
        } else {
            hud.panel(x - 158., y - 44., 316., 88.);
        }
        hud.center(x, y - 13., label, 25., accent);
        hud.center(x, y + 17., hint, 15., CREAM);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trials_keep_text_visible_and_play_area_clear() {
        let ctx = egui::Context::default();
        for size in [
            vec2(1280., 720.),
            vec2(1080., 510.),
            vec2(900., 720.),
            vec2(390., 844.),
        ] {
            let screen = Rect::from_min_size(Pos2::ZERO, size);
            let center = Rect::from_center_size(screen.center(), size * 0.30);
            for game in Game::ALL {
                let mut session = Session::new(game, true).unwrap();
                for expected in ["REPLAY", "MANUAL", "Paused", "Trial complete", "Run ended"] {
                    if expected == "MANUAL" {
                        session.take_control();
                    }
                    let mut view = session.view();
                    view.completed = expected == "Trial complete";
                    view.failed = expected == "Run ended";
                    let paused = expected == "Paused";
                    let out = ctx.run_ui(
                        egui::RawInput {
                            screen_rect: Some(screen),
                            ..Default::default()
                        },
                        |ui| paint(ui, &session, &view, paused),
                    );
                    let mut lines = Vec::new();
                    for shape in &out.shapes {
                        if !paused && !view.completed && !view.failed {
                            assert!(!shape.shape.visual_bounding_rect().intersects(center));
                        }
                        if let egui::Shape::Text(t) = &shape.shape {
                            let text = t.galley.text();
                            let rect = Rect::from_min_size(t.pos, t.galley.size());
                            assert!(screen.contains_rect(rect), "{text} at {rect:?} in {size:?}");
                            for (neighbor, r) in &lines {
                                assert!(
                                    !rect.intersects(*r),
                                    "{text} overlaps {neighbor} in {size:?}"
                                );
                            }
                            lines.push((text, rect));
                        }
                    }
                    for label in [
                        game.title(),
                        expected,
                        view.objective.as_str(),
                        view.status.as_str(),
                        "Esc",
                        "R",
                        "T",
                        "P",
                        "1",
                        "2",
                        "3",
                        "4",
                        "5",
                    ] {
                        assert!(
                            lines.iter().any(|(text, _)| *text == label),
                            "Missing {label}"
                        );
                    }
                }
            }
        }
    }
}
