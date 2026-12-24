// SPDX-License-Identifier: GPL-3.0-only

//! Face Studio: a panel to shape a Persona face with the mouse.
//!
//! Drag a point to move that part of the face, Shift-drag to pull it out or push
//! it in, click it with Alt to pin it, double-click to let it go. Drag beside the
//! face to turn the head. Everything it edits is a
//! [`FaceDraft`](foreplay_persona::face_studio::FaceDraft), which saves as text.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{Color32, Key, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use foreplay_people::{Expression, FaceMuscles};
use foreplay_persona::PersonaShapeSpace;
use foreplay_persona::face_build::FaceBuild;
use foreplay_persona::face_cast::CAST_SETS;
use foreplay_persona::face_control::{ControlInfo, Group, LIMIT, Side, controls, on_midline};
use foreplay_persona::face_studio::{FaceDraft, History, Look, Picture, PointMark, StudioWorker};

const MINT: Color32 = Color32::from_rgb(80, 255, 220);
const PINK: Color32 = Color32::from_rgb(255, 80, 200);
/// How near the mouse must come to a point (screen points).
const REACH: f32 = 14.0;
/// Rest before the finished picture is drawn.
const STILL: Duration = Duration::from_millis(350);

/// Time for one picture while something moves.
const SMOOTH: Duration = Duration::from_millis(90);

/// A point being dragged.
struct Grab {
    point: PointMark,
    /// The draft and the picture the drag began on.
    before: FaceDraft,
    picture: Picture,
    from: Pos2,
    /// Screen points per pixel of that picture.
    k: f32,
}

/// The Face Studio panel. Give it a [`Ui`] every frame.
pub struct FaceStudioPanel {
    draft: FaceDraft,
    history: History,
    /// The draft when the mouse went down on a slider.
    before: Option<FaceDraft>,
    look: Look,
    expression: Expression,
    amount: f32,
    /// When the face began to blink and look around by itself.
    living: Option<Instant>,
    /// Both sides of the face move together.
    mirror: bool,
    show_points: bool,
    search: String,
    path: String,
    message: String,
    worker: Option<StudioWorker>,
    asked: Option<(FaceDraft, Look)>,
    changed: Instant,
    /// When the newest picture came back.
    answered: Instant,
    /// Size of a picture on the move, against the finished one.
    draft_size: f32,
    picture: Option<Picture>,
    texture: Option<egui::TextureHandle>,
    grab: Option<Grab>,
}

impl std::fmt::Debug for FaceStudioPanel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceStudioPanel")
            .field("draft", &self.draft)
            .finish_non_exhaustive()
    }
}

impl Default for FaceStudioPanel {
    fn default() -> Self {
        let first = CAST_SETS.iter().rev().find_map(|(_, set)| set.first());
        let draft = FaceDraft::of("Elowen").or_else(|| FaceDraft::of(first?.name));
        Self {
            draft: draft.expect("the cast has someone in it"),
            history: History::default(),
            before: None,
            look: Look::default(),
            expression: Expression::Neutral,
            amount: 1.0,
            living: None,
            mirror: true,
            show_points: true,
            search: String::new(),
            path: "my-face.face".into(),
            message: String::new(),
            worker: None,
            asked: None,
            changed: Instant::now(),
            answered: Instant::now(),
            draft_size: 0.5,
            picture: None,
            texture: None,
            grab: None,
        }
    }
}

/// The finest head there is: the file named by `FOREPLAY_PERSONA_PSSP`, or the
/// one `scripts/persona/fetch_mhr.sh lod0` makes. Without either, the game mesh.
fn finest_head() -> Option<PersonaShapeSpace> {
    let named = std::env::var_os("FOREPLAY_PERSONA_PSSP").map(PathBuf::from);
    let path = named.unwrap_or_else(|| "assets/persona/mhr_lod0_face.pssp".into());
    PersonaShapeSpace::from_bytes(&std::fs::read(path).ok()?).ok()
}

/// `brow_inner_up` as "Brow inner up".
fn words(name: &str) -> String {
    let mut c = name.chars();
    let first = c.next().map(char::to_uppercase);
    first
        .into_iter()
        .flatten()
        .chain(c)
        .map(|c| if c == '_' { ' ' } else { c })
        .collect()
}

impl FaceStudioPanel {
    /// The face as it is now.
    #[must_use]
    pub fn draft(&self) -> &FaceDraft {
        &self.draft
    }

    /// Opens a saved face and says so in the panel.
    pub fn open(&mut self, path: impl Into<String>) {
        self.path = path.into();
        let read = std::fs::read_to_string(&self.path).map_err(|e| e.to_string());
        match read.and_then(|t| FaceDraft::parse(&t)) {
            Ok(draft) => {
                self.edit(|d| *d = draft);
                self.message = format!("Opened {}", self.path);
            }
            Err(e) => self.message = format!("Could not open {}: {e}", self.path),
        }
    }

    fn save(&mut self) {
        self.message = match std::fs::write(&self.path, self.draft.to_string()) {
            Ok(()) => format!("Saved {}", self.path),
            Err(e) => format!("Could not save {}: {e}", self.path),
        };
    }

    /// One change that is one step to undo.
    fn edit(&mut self, change: impl FnOnce(&mut FaceDraft)) {
        let before = self.draft.clone();
        change(&mut self.draft);
        self.history.record(before, &self.draft);
    }

    /// Draws the panel and takes its input.
    pub fn ui(&mut self, ui: &mut Ui) {
        self.keys(ui);
        self.tools(ui);
        ui.separator();
        ui.horizontal_top(|ui| {
            let side = 390.0_f32.min(ui.available_width() * 0.45);
            let height = ui.available_height();
            let face = Vec2::new(ui.available_width() - side - 12.0, height);
            self.face(ui, face);
            ui.allocate_ui_with_layout(
                Vec2::new(side, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            self.sliders(ui);
                        });
                },
            );
        });
        // A slider drag is one step, however many frames it took.
        if !ui.input(|i| i.pointer.any_down())
            && let Some(before) = self.before.take()
        {
            self.history.record(before, &self.draft);
        }
        self.request(ui);
    }

    fn keys(&mut self, ui: &Ui) {
        if ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        let (undo, redo) = ui.input(|i| {
            let z = i.modifiers.command && i.key_pressed(Key::Z);
            let y = i.modifiers.command && i.key_pressed(Key::Y);
            (z && !i.modifiers.shift, z && i.modifiers.shift || y)
        });
        if undo {
            self.history.undo(&mut self.draft);
        }
        if redo {
            self.history.redo(&mut self.draft);
        }
    }

    fn tools(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            let mut who = self.draft.cast;
            egui::ComboBox::from_id_salt("face-studio-who")
                .selected_text(who)
                .height(420.0)
                .show_ui(ui, |ui| {
                    for (set, people) in CAST_SETS.iter().rev() {
                        ui.label(RichText::new(words(set)).small().weak());
                        for p in people.iter() {
                            ui.selectable_value(&mut who, p.name, p.name);
                        }
                    }
                });
            if who != self.draft.cast
                && let Some(next) = FaceDraft::of(who)
            {
                self.edit(|d| *d = next);
            }
            if ui
                .add_enabled(self.history.can_undo(), egui::Button::new("Undo"))
                .clicked()
            {
                self.history.undo(&mut self.draft);
            }
            if ui
                .add_enabled(self.history.can_redo(), egui::Button::new("Redo"))
                .clicked()
            {
                self.history.redo(&mut self.draft);
            }
            if ui.button("Swap sides").clicked() {
                self.edit(|d| d.controls = d.controls.mirrored());
            }
            let touched =
                !self.draft.is_untouched() || self.draft.controls.points().next().is_some();
            if ui
                .add_enabled(touched, egui::Button::new("Start over"))
                .clicked()
                && let Some(own) = FaceDraft::of(self.draft.cast)
            {
                self.edit(|d| *d = own);
            }
            ui.separator();
            ui.toggle_value(&mut self.mirror, "Both sides together");
            ui.toggle_value(&mut self.show_points, "Points");
            ui.toggle_value(&mut self.look.hair, "Hair");
            if ui.button("Face front").clicked() {
                (self.look.yaw, self.look.pitch, self.look.zoom) = (0.0, 0.0, 1.0);
            }
            ui.separator();
            ui.add(egui::TextEdit::singleline(&mut self.path).desired_width(150.0));
            if ui.button("Save").clicked() {
                self.save();
            }
            if ui.button("Open").clicked() {
                self.open(self.path.clone());
            }
            ui.label(RichText::new(&self.message).weak());
        });
        ui.horizontal_wrapped(|ui| {
            for e in Expression::ALL {
                if ui
                    .selectable_label(self.expression == e, words(e.name()))
                    .clicked()
                {
                    self.expression = e;
                }
            }
            if self.expression != Expression::Neutral {
                ui.add(egui::Slider::new(&mut self.amount, 0.0..=1.0).text("Strength"));
            }
            ui.separator();
            let mut natural = self.look.alive.is_some();
            ui.checkbox(&mut natural, "Natural at rest")
                .on_hover_text("Their own relaxed face. Off shows the plain shape.");
            let mut living = natural && self.living.is_some();
            ui.add_enabled(natural, egui::Checkbox::new(&mut living, "Blink and look around"));
            if living != self.living.is_some() {
                self.living = living.then(Instant::now);
            }
            self.look.alive = natural.then(|| self.living.map_or(0.0, |t| t.elapsed().as_secs_f32()));
        });
    }

    /// The picture with its points.
    fn face(&mut self, ui: &mut Ui, size: Vec2) {
        let (area, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let paint = ui.painter_at(area);
        paint.rect_filled(area, 6.0, Color32::from_gray(14));
        // Whole blocks, so that resizing the window does not ask for a new
        // picture at every pixel.
        let sharp = ui.ctx().pixels_per_point().min(1.5);
        let blocks = |v: f32| ((v * sharp / 16.0).floor() * 16.0).clamp(64.0, 1100.0) as usize;
        (self.look.width, self.look.height) = (blocks(area.width()), blocks(area.height()));
        let (Some(picture), Some(texture)) = (&self.picture, &self.texture) else {
            paint.text(
                area.center(),
                egui::Align2::CENTER_CENTER,
                "Drawing the face",
                egui::FontId::proportional(18.0),
                Color32::GRAY,
            );
            return;
        };
        let (w, h) = (picture.width as f32, picture.height as f32);
        let k = (area.width() / w).min(area.height() / h);
        let shown = Rect::from_center_size(area.center(), Vec2::new(w, h) * k);
        paint.image(
            texture.id(),
            shown,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        let to_picture = |p: Pos2| ((p - shown.min) / k).into();
        let mouse = response.hover_pos().or(response.interact_pointer_pos());
        let hover = mouse
            .filter(|_| self.show_points && self.grab.is_none())
            .and_then(|p| picture.point_at(to_picture(p), REACH / k))
            .copied();

        if self.show_points {
            let held: Vec<(&str, Side, [f32; 3])> = self.draft.controls.points().collect();
            for p in picture.points.iter().filter(|p| p.facing) {
                let at = shown.min + Vec2::from(p.at) * k;
                let is = |q: &PointMark| q.name == p.name && (q.side == p.side || self.mirror);
                let active = self.grab.as_ref().is_some_and(|g| is(&g.point))
                    || hover.as_ref().is_some_and(is);
                let state = held.iter().find(|(n, s, _)| *n == p.name && *s == p.side);
                let colour = match state {
                    Some((.., [0.0, 0.0, 0.0])) => PINK,
                    Some(_) => MINT,
                    None => Color32::from_white_alpha(150),
                };
                let r = if active { 6.0 } else { 3.5 };
                paint.circle_filled(at, r, colour);
                paint.circle_stroke(at, r, Stroke::new(1.0, Color32::from_black_alpha(190)));
            }
        }

        // What the mouse does.
        let (shift, alt) = ui.input(|i| (i.modifiers.shift, i.modifiers.alt));
        let side_of = |p: &PointMark| {
            if self.mirror && !on_midline(p.name) {
                Side::Both
            } else {
                p.side
            }
        };
        if let Some(p) = &hover {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
            let at = shown.min + Vec2::from(p.at) * k + Vec2::new(12.0, -12.0);
            let font = egui::FontId::proportional(15.0);
            let text = paint.layout_no_wrap(words(p.name), font, MINT);
            let back =
                Rect::from_min_size(at - Vec2::new(0.0, text.size().y), text.size()).expand(4.0);
            paint.rect_filled(back, 4.0, Color32::from_black_alpha(200));
            paint.galley(back.min + Vec2::splat(4.0), text, MINT);
        }
        let point = response
            .drag_started()
            .then(|| ui.input(|i| i.pointer.press_origin()))
            .flatten()
            .filter(|_| self.show_points)
            .and_then(|o| Some((o, *picture.point_at(to_picture(o), REACH / k)?)));
        if let Some((from, point)) = point {
            self.grab = Some(Grab {
                point,
                before: self.draft.clone(),
                picture: picture.clone(),
                from,
                k,
            });
        }
        if response.dragged() {
            if let (Some(g), Some(now)) = (&self.grab, response.interact_pointer_pos()) {
                let by = (now - g.from) / g.k;
                self.draft = g.before.clone();
                self.draft.controls.drag(
                    g.point.name,
                    side_of(&g.point),
                    g.picture.drag(&g.point, by.into(), shift),
                );
            } else {
                let by = response.drag_delta();
                self.look.yaw = (self.look.yaw + by.x * 0.35).clamp(-90.0, 90.0);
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
                self.edit(|d| d.controls.release(p.name, side));
            } else if response.clicked() && alt {
                self.edit(|d| {
                    d.controls.pin(p.name, side);
                });
            }
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta().y);
            self.look.zoom = (self.look.zoom * (scroll * 0.002).exp()).clamp(0.7, 4.0);
        }
        let hint = "Drag a point to move it. Shift: out and in. Alt-click: pin. Double-click: let go. Drag beside the face: turn. Scroll: zoom.";
        let hint = paint.layout(
            hint.into(),
            egui::FontId::proportional(13.0),
            Color32::from_gray(220),
            area.width() - 24.0,
        );
        let at = area.left_bottom() + Vec2::new(12.0, -10.0 - hint.size().y);
        paint.rect_filled(
            Rect::from_min_size(at, hint.size()).expand(5.0),
            5.0,
            Color32::from_black_alpha(170),
        );
        paint.galley(at, hint, Color32::WHITE);
    }

    fn sliders(&mut self, ui: &mut Ui) {
        ui.spacing_mut().slider_width = (ui.available_width() - 190.0).max(80.0);
        let mut draft = self.draft.clone();
        egui::CollapsingHeader::new("Hormones, age and build")
            .default_open(true)
            .show(ui, |ui| {
                let b: &mut FaceBuild = &mut draft.build;
                for (name, value, range) in [
                    ("Estrogen", &mut b.estrogen, 0.0..=1.0),
                    ("Testosterone", &mut b.testosterone, 0.0..=1.0),
                    ("Age", &mut b.age_years, 18.0..=95.0),
                    ("Body fat", &mut b.body_fat, 0.05..=0.5),
                    ("Muscle", &mut b.muscle, 0.4..=2.0),
                ] {
                    ui.add(egui::Slider::new(value, range).text(name));
                }
            });
        ui.add(
            egui::TextEdit::singleline(&mut self.search)
                .hint_text("Find a slider")
                .desired_width(f32::INFINITY),
        );
        let find = self.search.trim().to_lowercase();
        let all: Vec<ControlInfo> = controls().collect();
        for group in Group::ALL {
            let mine =
                |c: &&ControlInfo| c.group == group && words(c.name).to_lowercase().contains(&find);
            let count = all.iter().filter(mine).count();
            if count == 0 {
                continue;
            }
            let open = (!find.is_empty()).then_some(true);
            egui::CollapsingHeader::new(format!("{group:?} ({count})"))
                .id_salt(("face-studio", format!("{group:?}")))
                .open(open)
                .show(ui, |ui| {
                    for c in all.iter().filter(mine) {
                        control(ui, c, &mut draft, self.mirror);
                    }
                });
        }
        if draft != self.draft {
            if ui.input(|i| i.pointer.any_down()) {
                self.before.get_or_insert_with(|| self.draft.clone());
                self.draft = draft;
            } else {
                self.edit(|d| *d = draft);
            }
        }
    }

    /// Asks for the picture that is due, and takes the one that is ready.
    fn request(&mut self, ui: &Ui) {
        let ctx = ui.ctx();
        if self.worker.is_none() {
            let wake = ctx.clone();
            self.worker = Some(StudioWorker::start(finest_head, move || {
                wake.request_repaint()
            }));
        }
        self.look.muscles = FaceMuscles::default().lerp(&self.expression.muscles(), self.amount);
        let want = (
            self.draft.clone(),
            Look {
                fine: false,
                ..self.look.clone()
            },
        );
        let Some(worker) = &self.worker else {
            return;
        };
        let same = |a: &(FaceDraft, Look)| {
            a.0 == want.0
                && Look {
                    fine: false,
                    ..a.1.clone()
                } == want.1
        };
        // A living face is drawn as fast as the pictures come back.
        let busy = self.living.is_some() && self.asked.is_some() && self.answered < self.changed;
        if busy {
            ctx.request_repaint_after(Duration::from_millis(15));
        } else if !self.asked.as_ref().is_some_and(same) {
            let part = |v: usize| (v as f32 * self.draft_size) as usize;
            let quick = Look {
                width: part(want.1.width),
                height: part(want.1.height),
                ..want.1.clone()
            };
            worker.ask(&want.0, &quick);
            self.asked = Some(want);
            self.changed = Instant::now();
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
                self.asked = Some((want.0, fine));
            }
        }
        match worker.newest() {
            Some(Ok(p)) => {
                self.answered = Instant::now();
                if !p.fine {
                    // As sharp as this computer can draw while the mouse moves.
                    let step = (SMOOTH.as_secs_f32() / p.took.as_secs_f32().max(1e-3)).sqrt();
                    self.draft_size = (self.draft_size * step.clamp(0.7, 1.2)).clamp(0.55, 1.0);
                }
                let image = egui::ColorImage::from_rgb([p.width, p.height], &p.rgb);
                self.texture =
                    Some(ctx.load_texture("face-studio", image, egui::TextureOptions::LINEAR));
                self.picture = Some(p);
                ctx.request_repaint();
            }
            Some(Err(e)) => {
                self.answered = Instant::now();
                self.message = e;
            }
            None => {}
        }
    }
}

/// One slider, or one for each side.
fn control(ui: &mut Ui, c: &ControlInfo, draft: &mut FaceDraft, mirror: bool) {
    let [l, r] = draft.controls.get(c.name);
    let title = match c.ends {
        ["", ""] => words(c.name),
        [low, high] => format!("{}: {low} to {high}", words(c.name)),
    };
    ui.label(title);
    let slide = |ui: &mut Ui, mut v: f32, text: &str| {
        let s = egui::Slider::new(&mut v, -LIMIT..=LIMIT)
            .max_decimals(2)
            .text(text);
        let response = ui.add(s);
        if response.double_clicked() {
            return Some(0.0);
        }
        response.changed().then_some(v)
    };
    if mirror && l == r {
        if let Some(v) = slide(ui, l, "") {
            draft.controls.set(c.name, v);
        }
        return;
    }
    for (side, v, text) in [(Side::Left, l, "left"), (Side::Right, r, "right")] {
        if let Some(v) = slide(ui, v, text) {
            draft.controls.set_side(c.name, side, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_read_as_words() {
        assert_eq!(words("brow_inner_up"), "Brow inner up");
        assert_eq!(words(""), "");
    }

    #[test]
    fn a_face_saves_opens_and_undoes() {
        let file = std::env::temp_dir().join(format!("face-studio-{}.face", std::process::id()));
        let mut a = FaceStudioPanel::default();
        a.edit(|d| {
            d.controls.set("jaw_width", 0.4);
        });
        a.path = file.to_string_lossy().into_owned();
        a.save();
        let mut b = FaceStudioPanel::default();
        let own = b.draft().clone();
        b.open(a.path.clone());
        assert_eq!(b.draft(), a.draft());
        assert!(b.history.undo(&mut b.draft));
        assert_eq!(*b.draft(), own);
        b.open("no such file");
        assert!(b.message.starts_with("Could not open"));
        std::fs::remove_file(file).unwrap();
    }
}
