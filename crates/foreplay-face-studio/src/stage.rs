// SPDX-License-Identifier: GPL-3.0-only
//! The person in the middle: the picture, the points on the face, and asking
//! for the next picture.

use std::time::{Duration, Instant};

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2, vec2};
use foreplay_persona::face_control::{Side, on_midline};
use foreplay_persona::face_studio::{FaceDraft, Look, Picture, PointMark, StudioWorker};
use foreplay_persona::person_draft::PersonDraft;

use crate::body::{BodyLook, BodyWorker};
use crate::knobs::{Page, words};
use crate::theme::{DIM, MINT, PALE, PINK};
use crate::{FaceStudioPanel, finest_head, frame_line};

/// How near the mouse must come to a point (screen points).
const REACH: f32 = 14.0;
/// How near to a point of another part a click opens that part.
const NEAR: f32 = 60.0;
/// Rest before the finished picture is drawn.
const STILL: Duration = Duration::from_millis(350);
/// A finished body takes seconds, so it waits longer.
const BODY_STILL: Duration = Duration::from_millis(1200);
/// Time for one picture while something moves.
const SMOOTH: Duration = Duration::from_millis(90);

/// A point being dragged.
pub(crate) struct Grab {
    point: PointMark,
    /// The draft and the picture the drag began on.
    before: PersonDraft,
    picture: Picture,
    from: Pos2,
    /// Screen points per pixel of that picture.
    k: f32,
}

impl FaceStudioPanel {
    pub(crate) fn stage(&mut self, ui: &mut Ui) {
        let (area, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        self.name("stage", area);
        ui.painter()
            .rect_filled(area, 14.0, Color32::from_rgb(10, 7, 15));
        // Whole blocks, so that resizing the window does not ask for a new
        // picture at every pixel.
        let sharp = ui.ctx().pixels_per_point().min(1.5);
        let blocks = |v: f32| ((v * sharp / 16.0).floor() * 16.0).clamp(64.0, 1100.0) as usize;
        let area = if self.page == Page::Pattern {
            // the person stands beside the table
            let (left, right) = area.split_left_right_at_fraction(0.64);
            self.table(ui, left.with_max_x(left.right() - 6.0));
            right
        } else {
            area
        };
        if self.whole_body {
            (self.body_look.width, self.body_look.height) = (
                blocks(area.width().min(area.height() * 0.8)),
                blocks(area.height()),
            );
            self.body_stage(ui, area, &response);
        } else {
            (self.look.width, self.look.height) = (
                blocks(area.width().min(area.height() * 1.15)),
                blocks(area.height()),
            );
            self.face_stage(ui, area, &response);
        }
        if self.compare {
            let p = ui.painter();
            p.text(
                area.center_top() + vec2(0.0, 22.0),
                Align2::CENTER_CENTER,
                "As they came",
                FontId::proportional(16.0),
                MINT,
            );
        }
    }

    fn waiting(ui: &Ui, area: Rect, text: &str) {
        ui.painter().text(
            area.center(),
            Align2::CENTER_CENTER,
            text,
            FontId::proportional(18.0),
            DIM,
        );
    }

    /// Shows a picture as big as it fits; returns where, and points per pixel.
    fn show(ui: &Ui, area: Rect, [w, h]: [usize; 2], texture: egui::TextureId) -> (Rect, f32) {
        let size = vec2(w as f32, h as f32);
        let k = (area.width() / size.x).min(area.height() / size.y);
        let shown = Rect::from_center_size(area.center(), size * k);
        egui::Image::from_texture((texture, shown.size()))
            .corner_radius(14.0)
            .paint_at(ui, shown);
        ui.painter()
            .rect_stroke(shown, 14.0, frame_line(), egui::StrokeKind::Inside);
        (shown, k)
    }

    fn footer(ui: &Ui, area: Rect, text: &str) {
        let p = ui.painter();
        let g = p.layout(
            text.into(),
            FontId::proportional(12.5),
            PALE,
            area.width() - 40.0,
        );
        let at = area.center_bottom() + vec2(-g.size().x * 0.5, -12.0 - g.size().y);
        p.rect_filled(
            Rect::from_min_size(at, g.size()).expand2(vec2(10.0, 5.0)),
            12.0,
            Color32::from_black_alpha(150),
        );
        p.galley(at, g, PALE);
    }

    fn body_stage(&mut self, ui: &Ui, area: Rect, response: &egui::Response) {
        let Some((p, t)) = &self.body else {
            Self::waiting(ui, area, "Drawing the body");
            return;
        };
        let dressed = p.dressed;
        let (at, _) = Self::show(ui, area, [p.width, p.height], t.id());
        if dressed < 1.0 {
            let track = Rect::from_min_size(
                at.left_top() + vec2(at.width() * 0.5 - 90.0, 46.0),
                vec2(180.0, 4.0),
            );
            let p = ui.painter();
            p.text(
                track.center_top() - vec2(0.0, 14.0),
                Align2::CENTER_CENTER,
                "Getting dressed",
                FontId::proportional(13.5),
                PALE,
            );
            p.rect_filled(track, 2.0, Color32::from_black_alpha(120));
            let done = track.with_max_x(track.left() + track.width() * dressed.max(0.02));
            p.rect_filled(done, 2.0, PINK);
        }
        if response.dragged() {
            let by = response.drag_delta();
            self.body_look.yaw = (self.body_look.yaw - by.x * 0.6).rem_euclid(360.0);
            if self.body_look.zoom > 1.05 {
                self.body_look.middle =
                    (self.body_look.middle + by.y * 0.001 / self.body_look.zoom).clamp(0.05, 0.98);
            }
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta().y);
            self.body_look.zoom = (self.body_look.zoom * (scroll * 0.002).exp()).clamp(1.0, 4.0);
            if self.body_look.zoom < 1.02 {
                self.body_look.middle = BodyLook::default().middle;
            }
        }
        Self::footer(ui, area, "Drag to turn. Scroll to come closer.");
    }

    /// The face with its points.
    fn face_stage(&mut self, ui: &mut Ui, area: Rect, response: &egui::Response) {
        let (Some(picture), Some(texture)) = (self.picture.clone(), &self.texture) else {
            Self::waiting(ui, area, "Drawing the face");
            return;
        };
        let (shown, k) = Self::show(ui, area, [picture.width, picture.height], texture.id());
        let handwork = self.page == Page::HairHand && !self.compare && self.look.hair;
        let paint = ui.painter_at(shown);
        // Points of the open part only; all of them on the pages about people.
        let page = self.page;
        let mine = |p: &PointMark| Page::of_point(p.name) == page;
        let points = self.show_points && !self.compare && !handwork && picture.points.iter().any(mine);
        let to_picture = |p: Pos2| -> [f32; 2] { ((p - shown.min) / k).into() };
        let nearest = |at: Pos2, reach: f32, own: bool| -> Option<PointMark> {
            let far = |p: &PointMark| (shown.min + Vec2::from(p.at) * k).distance(at);
            let fits = |p: &&PointMark| p.facing && mine(p) == own && far(p) < reach;
            picture
                .points
                .iter()
                .filter(fits)
                .min_by(|a, b| far(a).total_cmp(&far(b)))
                .copied()
        };
        let mouse = response.hover_pos().or(response.interact_pointer_pos());
        let still = self.grab.is_none();
        let hover = mouse
            .filter(|_| points && still)
            .and_then(|p| nearest(p, REACH, true));
        // Another part of the face, under a mouse that is on no point.
        let other = mouse
            .filter(|_| !handwork && hover.is_none() && still && !response.dragged() && !self.compare)
            .and_then(|p| {
                if nearest(p, NEAR * 0.6, true).is_some() {
                    None
                } else {
                    nearest(p, NEAR, false)
                }
            });

        if points {
            let held: Vec<(&str, Side, [f32; 3])> = self.draft.face.controls.points().collect();
            for p in picture.points.iter().filter(|p| p.facing && mine(p)) {
                let at = shown.min + Vec2::from(p.at) * k;
                let is = |q: &PointMark| q.name == p.name && (q.side == p.side || self.mirror);
                let active = self.grab.as_ref().is_some_and(|g| is(&g.point))
                    || hover.as_ref().is_some_and(is);
                let colour = match held.iter().find(|(n, s, _)| *n == p.name && *s == p.side) {
                    Some((.., [0.0, 0.0, 0.0])) => PINK,
                    Some(_) => MINT,
                    None => Color32::from_white_alpha(170),
                };
                let r = if active { 6.5 } else { 4.0 };
                paint.circle_filled(at, r, colour);
                paint.circle_stroke(at, r, Stroke::new(1.0, Color32::from_black_alpha(190)));
                if self.seen.is_some() {
                    let which = if p.side == Side::Right { " right" } else { "" };
                    self.name(
                        format!("point {}{which}", p.name),
                        Rect::from_center_size(at, Vec2::splat(8.0)),
                    );
                }
            }
        }

        let (shift, alt) = ui.input(|i| (i.modifiers.shift, i.modifiers.alt));
        let mirror = self.mirror;
        let side_of = |p: &PointMark| {
            if mirror && !on_midline(p.name) {
                Side::Both
            } else {
                p.side
            }
        };
        let tag = hover.map(|p| (p, words(p.name), MINT)).or(other.map(|p| {
            (
                p,
                format!(
                    "Click for {}",
                    Page::of_point(p.name).title().to_lowercase()
                ),
                PINK,
            )
        }));
        if let Some((p, text, colour)) = tag {
            ui.ctx().set_cursor_icon(if hover.is_some() {
                egui::CursorIcon::Grab
            } else {
                egui::CursorIcon::PointingHand
            });
            let at = if hover.is_some() {
                shown.min + Vec2::from(p.at) * k
            } else {
                mouse.unwrap_or(shown.center())
            } + vec2(14.0, -14.0);
            let g = paint.layout_no_wrap(text, FontId::proportional(14.0), colour);
            let back =
                Rect::from_min_size(at - vec2(0.0, g.size().y), g.size()).expand2(vec2(8.0, 4.0));
            paint.rect_filled(back, 8.0, Color32::from_black_alpha(210));
            paint.galley(at - vec2(0.0, g.size().y), g, colour);
        }

        // What the mouse does.
        let brushing = handwork && self.hair_by_hand(ui, response, &picture, shown, k);
        if response.drag_started()
            && points
            && let Some(from) = ui.input(|i| i.pointer.press_origin())
            && let Some(point) = nearest(from, REACH, true)
        {
            debug_assert!(picture.point_at(to_picture(from), REACH / k).is_some());
            self.grab = Some(Grab {
                point,
                before: self.draft.clone(),
                picture: picture.clone(),
                from,
                k,
            });
        }
        if response.dragged() && !brushing {
            if let (Some(g), Some(now)) = (&self.grab, response.interact_pointer_pos()) {
                let by = (now - g.from) / g.k;
                self.draft = g.before.clone();
                self.draft.face.controls.drag(
                    g.point.name,
                    side_of(&g.point),
                    g.picture.drag(&g.point, by.into(), shift),
                );
            } else {
                let by = response.drag_delta();
                // All the way round, the short way back.
                self.look.yaw = (self.look.yaw + by.x * 0.35 + 180.0).rem_euclid(360.0) - 180.0;
                self.look.pitch = (self.look.pitch + by.y * 0.25).clamp(-35.0, 35.0);
            }
        }
        if response.drag_stopped()
            && let Some(g) = self.grab.take()
        {
            self.history.record(g.before, &self.draft);
        }
        if let Some(p) = hover {
            let side = side_of(&p);
            if response.double_clicked() {
                self.edit(|d| d.face.controls.release(p.name, side));
            } else if response.clicked() && alt {
                self.edit(|d| {
                    d.face.controls.pin(p.name, side);
                });
            }
        } else if let Some(p) = other
            && response.clicked()
        {
            self.go(Page::of_point(p.name));
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta().y);
            self.look.zoom = (self.look.zoom * (scroll * 0.002).exp()).clamp(0.7, 6.0);
        }

        let mut tools = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(Rect::from_min_size(
                    area.min + vec2(12.0, 12.0),
                    vec2(area.width() - 24.0, 32.0),
                ))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        let has_points = picture.points.iter().any(mine);
        for (id, on) in [("Points", self.show_points), ("Hair", self.look.hair)] {
            if id == "Points" && !has_points {
                continue;
            }
            let r = crate::theme::chip(&mut tools, on, id);
            self.name(format!("show {id}"), r.rect);
            if r.clicked() {
                match id {
                    "Points" => self.show_points = !on,
                    _ => self.look.hair = !on,
                }
            }
        }
        let r = crate::theme::chip(&mut tools, false, "Face front");
        self.name("show front", r.rect);
        if r.clicked() {
            let l = Look {
                zoom: 0.88,
                ..Look::default()
            };
            (
                self.look.yaw,
                self.look.pitch,
                self.look.zoom,
                self.look.aim,
            ) = (l.yaw, l.pitch, l.zoom, l.aim);
        }
        let text = if handwork {
            "Work on the hair with the mouse. Drag beside it to turn the head. Scroll to come closer."
        } else if points {
            "Drag a point to move it, with Shift to pull it out. Alt-click pins it, double-click lets it go. Drag beside to turn."
        } else {
            "Click a part of the face to open it. Drag to turn. Scroll to come closer."
        };
        Self::footer(ui, area, text);
    }

    /// Asks for the pictures that are due, and takes those that are ready.
    pub(crate) fn request(&mut self, ui: &Ui) {
        let (muscles, animating) = self.evaluate_director_muscles(Instant::now());
        self.look.muscles = muscles;
        let shown = if self.compare {
            PersonDraft::of(self.draft.face.cast).unwrap_or_default()
        } else {
            self.draft.clone()
        };
        if self.whole_body {
            self.request_body(ui, shown);
        } else {
            self.request_face(ui, shown.face, self.living.is_some() || animating);
        }
        let ctx = ui.ctx();
        match self.worker.as_ref().and_then(StudioWorker::newest) {
            Some(Ok(p)) => {
                self.answered = Instant::now();
                if !p.fine {
                    // As sharp as this computer can draw while the mouse moves.
                    let step = (SMOOTH.as_secs_f32() / p.took.as_secs_f32().max(1e-3)).sqrt();
                    self.draft_size = (self.draft_size * step.clamp(0.7, 1.2)).clamp(0.55, 1.0);
                }
                let image = egui::ColorImage::from_rgb([p.width, p.height], &p.rgb);
                self.texture =
                    Some(ctx.load_texture("persona face", image, egui::TextureOptions::LINEAR));
                self.arrived = p.fine;
                self.picture = Some(p);
                ctx.request_repaint();
            }
            Some(Err(e)) => {
                self.answered = Instant::now();
                self.message = e;
            }
            None => {}
        }
        match self.body_worker.as_ref().and_then(BodyWorker::newest) {
            Some(Ok(p)) => {
                let image = egui::ColorImage::from_rgb([p.width, p.height], &p.rgb);
                let t = ctx.load_texture("persona body", image, egui::TextureOptions::LINEAR);
                self.body = Some((p, t));
                ctx.request_repaint();
            }
            Some(Err(e)) => self.message = e,
            None => {}
        }
    }

    fn request_face(&mut self, ui: &Ui, draft: FaceDraft, animating: bool) {
        let ctx = ui.ctx();
        let worker = self.worker.get_or_insert_with(|| {
            let wake = ctx.clone();
            StudioWorker::start(finest_head, move || wake.request_repaint())
        });
        let want = (
            draft,
            Look {
                fine: false,
                ..self.look.clone()
            },
        );
        let same = |a: &(FaceDraft, Look)| {
            a.0 == want.0
                && Look {
                    fine: false,
                    ..a.1.clone()
                } == want.1
        };
        // A living, speaking, or instinct-driven face is drawn as fast as the pictures come back.
        let busy = animating && self.asked.is_some() && self.answered < self.changed;
        if busy {
            ctx.request_repaint_after(Duration::from_millis(15));
        } else if !self.asked.as_ref().is_some_and(same) {
            let part = |v: usize| (v as f32 * self.draft_size) as usize;
            worker.ask(
                &want.0,
                &Look {
                    width: part(want.1.width),
                    height: part(want.1.height),
                    ..want.1.clone()
                },
            );
            self.asked = Some(want);
            self.changed = Instant::now();
            ctx.request_repaint_after(if animating {
                Duration::from_millis(33)
            } else {
                STILL
            });
        } else if animating {
            ctx.request_repaint_after(Duration::from_millis(33));
        } else if self.asked.as_ref().is_some_and(|a| !a.1.fine)
            && !ctx.input(|i| i.pointer.any_down())
        {
            let rested = self.changed.elapsed();
            if rested < STILL {
                ctx.request_repaint_after(STILL - rested);
            } else {
                let fine = Look {
                    fine: true,
                    ..want.1
                };
                worker.ask(&want.0, &fine);
                self.arrived = false;
                self.asked = Some((want.0, fine));
            }
        }
    }

    fn request_body(&mut self, ui: &Ui, draft: PersonDraft) {
        let ctx = ui.ctx();
        let worker = self.body_worker.get_or_insert_with(|| {
            let wake = ctx.clone();
            BodyWorker::start(move || wake.request_repaint())
        });
        let want = (
            draft,
            BodyLook {
                fine: false,
                ..self.body_look
            },
        );
        if !self
            .body_asked
            .as_ref()
            .is_some_and(|a| a.0 == want.0 && BodyLook { fine: false, ..a.1 } == want.1)
        {
            let quick = BodyLook {
                width: want.1.width * 6 / 10,
                height: want.1.height * 6 / 10,
                ..want.1
            };
            worker.ask(&want.0, &quick);
            self.body_asked = Some(want);
            self.body_changed = Instant::now();
            ctx.request_repaint_after(BODY_STILL);
        } else if self.body_asked.as_ref().is_some_and(|a| !a.1.fine)
            && !ctx.input(|i| i.pointer.any_down())
        {
            let rested = self.body_changed.elapsed();
            if rested < BODY_STILL {
                ctx.request_repaint_after(BODY_STILL - rested);
            } else {
                let fine = BodyLook {
                    fine: true,
                    ..want.1
                };
                worker.ask(&want.0, &fine);
                self.body_asked = Some((want.0, fine));
            }
        }
    }
}
