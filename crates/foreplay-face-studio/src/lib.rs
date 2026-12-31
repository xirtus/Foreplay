// SPDX-License-Identifier: GPL-3.0-only

//! Persona: a window to make a person.
//!
//! The person stands in the middle. Down the left are the parts of a person;
//! on the right, for the part that is open, pictures to take it from somebody
//! else and dials for every number behind it. Points on the face can be
//! dragged, pulled out and pinned; a click on another part of the face opens
//! that part. Everything it edits is a
//! [`PersonDraft`](foreplay_persona::person_draft::PersonDraft), which saves as
//! text.

mod alive;
pub mod body;
pub mod cards;
pub mod chance;
pub mod clothes;
pub mod knobs;
mod salon;
mod shelf;
mod stage;
mod table;
pub mod theme;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

use egui::{Align2, FontId, Key, Rect, RichText, Sense, Stroke, Ui, UiBuilder, pos2, vec2};
use foreplay_people::FaceMuscles;
use foreplay_people::tailored::Own;
use foreplay_persona::PersonaShapeSpace;
use foreplay_persona::face_studio::{FaceDraft, History, Look, Picture, StudioWorker};
use foreplay_persona::person_draft::PersonDraft;

use body::{BodyLook, BodyPicture, BodyWorker};
use cards::Cards;
use knobs::{Area, Knob, Page, Reading};
use theme::{DIM, Dial, MINT, NIGHT, PALE, PINK, PLUM, Turned, VIOLET};

/// The finest head there is: the file named by `FOREPLAY_PERSONA_PSSP`, or the
/// one `scripts/persona/fetch_mhr.sh lod0` makes. Without either, the game mesh.
pub(crate) fn finest_head() -> Option<PersonaShapeSpace> {
    let named = std::env::var_os("FOREPLAY_PERSONA_PSSP").map(PathBuf::from);
    let path = named.unwrap_or_else(|| "assets/persona/mhr_lod0_face.pssp".into());
    PersonaShapeSpace::from_bytes(&std::fs::read(path).ok()?).ok()
}

/// The Persona panel. Give it a [`Ui`] every frame.
pub struct FaceStudioPanel {
    draft: PersonDraft,
    history: History<PersonDraft>,
    /// The draft when the mouse went down on a dial.
    before: Option<PersonDraft>,
    /// What the dials show, for the draft it was read from.
    read: Option<(PersonDraft, Reading)>,
    page: Page,
    /// Areas that picking and shuffling leave alone.
    keep: HashSet<Area>,
    /// Both sides of the face move together.
    mirror: bool,
    /// The expression, muscle by muscle.
    muscles: FaceMuscles,
    amount: f32,
    /// When the face began to blink and look around by itself.
    living: Option<Instant>,
    alive: alive::Director,

    search: String,
    people: shelf::People,
    surprise: shelf::Surprise,
    dressing: clothes::Dressing,
    table: table::Table,
    /// Pictures of cloth.
    bolts: HashMap<String, egui::TextureHandle>,
    cards: Option<Cards>,

    look: Look,
    body_look: BodyLook,
    whole_body: bool,
    show_points: bool,
    /// The person as they came, while the button is held.
    compare: bool,
    grab: Option<stage::Grab>,
    salon: salon::Salon,
    worker: Option<StudioWorker>,
    asked: Option<(FaceDraft, Look)>,
    changed: Instant,
    /// When the newest picture came back.
    answered: Instant,
    /// Size of a picture on the move, against the finished one.
    draft_size: f32,
    picture: Option<Picture>,
    /// The finished picture that was asked for last has come.
    arrived: bool,
    texture: Option<egui::TextureHandle>,
    body_worker: Option<BodyWorker>,
    body_asked: Option<(PersonDraft, BodyLook)>,
    body_changed: Instant,
    body: Option<(BodyPicture, egui::TextureHandle)>,

    path: String,
    message: String,
    /// Where everything on screen is, by name, for tests that click.
    pub seen: Option<Vec<(String, Rect)>>,
}

impl std::fmt::Debug for FaceStudioPanel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceStudioPanel")
            .field("page", &self.page)
            .field("draft", &self.draft)
            .finish_non_exhaustive()
    }
}

impl Default for FaceStudioPanel {
    fn default() -> Self {
        let now = Instant::now();
        // Always default to the newest face set via `FaceDraft::default()`.
        Self {
            draft: PersonDraft::default(),
            history: History::default(),
            before: None,
            read: None,
            page: Page::Pick,
            keep: HashSet::new(),
            mirror: true,
            muscles: FaceMuscles::default(),
            amount: 1.0,
            living: None,
            alive: alive::Director::default(),
            search: String::new(),
            people: shelf::People::default(),
            surprise: shelf::Surprise::default(),
            dressing: clothes::Dressing::default(),
            table: table::Table::default(),
            bolts: HashMap::new(),
            cards: None,
            look: Look {
                zoom: 0.88,
                ..Look::default()
            },
            body_look: BodyLook::default(),
            whole_body: false,
            show_points: true,
            compare: false,
            grab: None,
            salon: salon::Salon::default(),
            worker: None,
            asked: None,
            changed: now,
            answered: now,
            draft_size: 0.5,
            picture: None,
            arrived: false,
            texture: None,
            body_worker: None,
            body_asked: None,
            body_changed: now,
            body: None,
            path: "my-person.persona".into(),
            message: String::new(),
            seen: None,
        }
    }
}

impl FaceStudioPanel {
    /// The person as they are now.
    #[must_use]
    pub fn draft(&self) -> &PersonDraft {
        &self.draft
    }

    /// The page that is open.
    #[must_use]
    pub fn page(&self) -> Page {
        self.page
    }

    /// The finished picture on screen: width, height, RGB. `None` while it is
    /// being drawn.
    #[must_use]
    pub fn finished(&self) -> Option<(usize, usize, &[u8])> {
        if self.whole_body {
            let (p, _) = self.body.as_ref()?;
            return (p.fine
                && p.dressed >= 1.0
                && self.body_asked.as_ref().is_some_and(|a| a.0 == self.draft))
                .then_some((p.width, p.height, &p.rgb));
        }
        let p = self.picture.as_ref()?;
        (p.fine
            && self.arrived
            && self
                .asked
                .as_ref()
                .is_some_and(|a| a.0 == self.draft.face && a.1.fine))
        .then_some((p.width, p.height, &p.rgb))
    }

    /// Every small picture on screen has been drawn.
    #[must_use]
    pub fn cards_ready(&self) -> bool {
        self.cards.as_ref().is_some_and(Cards::idle) && self.table_ready()
    }

    /// Opens a saved person, or a saved face, and says so in the panel.
    pub fn open(&mut self, path: impl Into<String>) {
        self.path = path.into();
        let read = std::fs::read_to_string(&self.path).map_err(|e| e.to_string());
        match read.and_then(|t| PersonDraft::parse(&t)) {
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

    /// Writes the picture on screen beside the person's file.
    fn photo(&mut self) {
        let path = PathBuf::from(&self.path).with_extension("png");
        self.message = match self.finished() {
            Some((w, h, rgb)) => {
                match image::save_buffer(&path, rgb, w as u32, h as u32, image::ColorType::Rgb8) {
                    Ok(()) => format!("Saved {}", path.display()),
                    Err(e) => format!("Could not save {}: {e}", path.display()),
                }
            }
            None => "The picture is still being finished".into(),
        };
    }

    /// One change that is one step to undo.
    fn edit(&mut self, change: impl FnOnce(&mut PersonDraft)) {
        let before = self.draft.clone();
        change(&mut self.draft);
        self.history.record(before, &self.draft);
    }

    /// Notes where a thing is, for tests that click.
    fn name(&mut self, id: impl Into<String>, at: Rect) {
        if let Some(seen) = &mut self.seen {
            seen.push((id.into(), at));
        }
    }

    /// Opens a page, with the camera on it.
    pub fn go(&mut self, page: Page) {
        self.page = page;
        self.search.clear();
        self.whole_body = matches!(page.area(), Area::Body | Area::Clothes);
        if matches!(page, Page::Outfits | Page::Pieces | Page::Pattern) {
            self.look_at_clothes(None);
        }
        if let Some((zoom, up)) = page.view() {
            (self.look.zoom, self.look.aim) = (zoom, [0.0, up]);
            (self.look.yaw, self.look.pitch) = if page == Page::Ears {
                (60.0, 0.0)
            } else {
                (0.0, 0.0)
            };
        }
        // Teeth can only be judged when they show.
        let teeth = matches!(page, Page::Teeth | Page::Bite | Page::TeethShade);
        let big = foreplay_people::Expression::BigSmile.muscles();
        if teeth {
            self.muscles = big;
        } else if self.muscles == big && page.area() != Area::Feelings {
            self.muscles = FaceMuscles::default();
        }
    }

    /// Draws the panel and takes its input.
    pub fn ui(&mut self, ui: &mut Ui) {
        if let Some(s) = &mut self.seen {
            s.clear();
        }
        let ctx = ui.ctx().clone();
        self.cards
            .get_or_insert_with(|| Cards::open(&ctx))
            .take(&ctx);
        if self.page != Page::Surprise
            && let Some(c) = &mut self.cards
        {
            c.enough();
        }
        self.keys(ui);
        ui.scope(|ui| {
            theme::dress(ui);
            let all = ui.available_rect_before_wrap();
            ui.painter().rect_filled(all, 0.0, NIGHT);
            let (top, rest) = all.split_top_bottom_at_y(all.top() + 52.0);
            let (rail, rest) = rest.split_left_right_at_x(rest.left() + 78.0);
            let side = 348.0_f32.min(rest.width() * 0.5);
            let (stage, panel) = rest.split_left_right_at_x(rest.right() - side);
            self.part(ui, top.shrink2(vec2(14.0, 8.0)), "persona top", |s, ui| {
                s.top(ui)
            });
            ui.painter().rect_filled(rail, 0.0, PLUM);
            self.part(
                ui,
                rail.shrink2(vec2(6.0, 8.0)),
                "persona areas",
                |s, ui| s.rail(ui),
            );
            self.part(ui, stage.shrink(6.0), "persona stage", |s, ui| s.stage(ui));
            ui.painter().rect_filled(panel, 0.0, PLUM);
            self.part(
                ui,
                panel.shrink2(vec2(14.0, 10.0)),
                "persona page",
                |s, ui| s.side(ui),
            );
            ui.allocate_rect(all, Sense::hover());
        });
        // A dial's drag is one step, however many frames it took.
        if !ui.input(|i| i.pointer.any_down())
            && let Some(before) = self.before.take()
        {
            self.history.record(before, &self.draft);
        }
        self.request(ui);
    }

    fn part(&mut self, ui: &mut Ui, at: Rect, id: &str, add: impl FnOnce(&mut Self, &mut Ui)) {
        let mut inner = ui.new_child(
            UiBuilder::new()
                .max_rect(at)
                .id_salt(id)
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        inner.set_clip_rect(at.expand(6.0).intersect(ui.clip_rect()));
        add(self, &mut inner);
    }

    fn keys(&mut self, ui: &Ui) {
        if ui.ctx().egui_wants_keyboard_input() && ui.ctx().text_edit_focused() {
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

    fn top(&mut self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            ui.label(RichText::new("Persona").size(22.0).strong().color(PINK));
            ui.add_space(10.0);
            for (id, able) in [
                ("Undo", self.history.can_undo()),
                ("Redo", self.history.can_redo()),
            ] {
                let r = ui.add_enabled(able, egui::Button::new(id));
                self.name(id, r.rect);
                if r.clicked() {
                    if id == "Undo" {
                        self.history.undo(&mut self.draft);
                    } else {
                        self.history.redo(&mut self.draft);
                    }
                }
            }
            let own = PersonDraft::of(self.draft.face.cast);
            let changed = own.as_ref().is_some_and(|o| *o != self.draft);
            let r = ui
                .add_enabled(
                    changed,
                    egui::Button::new("Compare").sense(Sense::click_and_drag()),
                )
                .on_hover_text("Hold to see them as they came");
            self.name("Compare", r.rect);
            self.compare = changed && r.is_pointer_button_down_on();
            let r = ui.add_enabled(changed, egui::Button::new("Start over"));
            self.name("Start over", r.rect);
            if r.clicked()
                && let Some(own) = own
            {
                self.edit(|d| *d = own);
            }
            ui.add_space(10.0);
            for (id, body) in [("Face", false), ("Whole body", true)] {
                let r = theme::chip(ui, self.whole_body == body, id);
                self.name(format!("view {id}"), r.rect);
                if r.clicked() {
                    self.whole_body = body;
                    if body {
                        self.look_at_clothes(None);
                    }
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                for id in ["Photo", "Open", "Save"] {
                    let r = ui.button(id);
                    self.name(id, r.rect);
                    if r.clicked() {
                        match id {
                            "Photo" => self.photo(),
                            "Open" => self.open(self.path.clone()),
                            _ => self.save(),
                        }
                    }
                }
                let r = ui.add(
                    egui::TextEdit::singleline(&mut self.path)
                        .desired_width(170.0)
                        .margin(vec2(10.0, 6.0)),
                );
                self.name("file", r.rect);
                ui.add(
                    egui::Label::new(RichText::new(&self.message).size(12.5).color(DIM)).truncate(),
                );
            });
        });
    }

    /// The parts of a person, down the left side.
    fn rail(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 4.0;
        let high = ((ui.available_height() - 32.0) / Area::ALL.len() as f32).clamp(44.0, 72.0);
        for a in Area::ALL {
            let on = self.page.area() == a && self.search.is_empty();
            let (rect, r) =
                ui.allocate_exact_size(vec2(ui.available_width(), high), Sense::click());
            let p = ui.painter();
            if on || r.hovered() || r.has_focus() {
                p.rect_filled(
                    rect,
                    12.0,
                    if on {
                        PINK.gamma_multiply(0.28)
                    } else {
                        VIOLET
                    },
                );
            }
            let colour = if on { PINK } else { PALE };
            theme::sign(
                p,
                a,
                pos2(rect.center().x, rect.top() + high * 0.38),
                high * 0.2,
                colour,
            );
            p.text(
                pos2(rect.center().x, rect.bottom() - 11.0),
                Align2::CENTER_CENTER,
                format!("{a:?}"),
                FontId::proportional(12.0),
                colour,
            );
            if self.keep.contains(&a) {
                p.circle_filled(rect.right_top() + vec2(-10.0, 10.0), 4.0, MINT);
            }
            r.widget_info(|| {
                egui::WidgetInfo::selected(
                    egui::WidgetType::SelectableLabel,
                    true,
                    on,
                    format!("{a:?}"),
                )
            });
            self.name(format!("area {a:?}"), rect);
            if r.clicked()
                && let Some(p) = a.pages().next()
            {
                self.go(p);
            }
        }
    }

    /// The right side: a search, then the open page.
    fn side(&mut self, ui: &mut Ui) {
        let r = ui.add(
            egui::TextEdit::singleline(&mut self.search)
                .hint_text("Find anything: nose, waist, jeans…")
                .desired_width(f32::INFINITY)
                .margin(vec2(12.0, 8.0)),
        );
        self.name("search", r.rect);
        if !self.search.trim().is_empty() {
            self.found(ui);
            return;
        }
        let pages: Vec<Page> = self.page.area().pages().collect();
        if pages.len() > 1 {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
                for p in pages {
                    let r = theme::chip(ui, self.page == p, p.title());
                    self.name(format!("page {}", p.title()), r.rect);
                    if r.clicked() {
                        self.go(p);
                    }
                }
            });
        }
        egui::ScrollArea::vertical()
            .id_salt(("persona page", self.page))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width() - 8.0);
                self.open_page(ui);
                ui.add_space(12.0);
            });
    }

    /// Every dial whose name or page has the words looked for.
    fn found(&mut self, ui: &mut Ui) {
        let find = self.search.trim().to_lowercase();
        let has = |k: &Knob| {
            let page = Page::of(k);
            let all = format!(
                "{} {} {:?} {}",
                k.title(),
                page.title(),
                page.area(),
                k.ends().join(" ")
            )
            .to_lowercase();
            find.split_whitespace().all(|w| all.contains(w))
        };
        let all: Vec<Knob> = knobs::every_knob().filter(has).collect();
        egui::ScrollArea::vertical()
            .id_salt("persona found")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width() - 8.0);
                let named = |p: &Own| {
                    let all = format!("{} clothes", p.name()).to_lowercase();
                    find.split_whitespace().all(|w| all.contains(w))
                };
                let some = clothes::every_piece().any(|p| named(&p));
                if some {
                    theme::heading(ui, "Clothes");
                    self.shop(ui, named);
                }
                let mut cuts = Vec::new();
                for own in self.draft.wear.pieces() {
                    for d in own.dials() {
                        let all = format!("{} {} {}", own.name(), d.title, d.ends.join(" "));
                        let all = all.to_lowercase();
                        if find.split_whitespace().all(|w| all.contains(w)) {
                            cuts.push((own.clone(), d));
                        }
                    }
                }
                for (own, d) in &cuts {
                    self.cut(ui, own, d, Some(own.name()));
                }
                if all.is_empty() && !some && cuts.is_empty() {
                    theme::hint(ui, "Nothing is called that. Try another word.");
                }
                let mut last = None;
                for k in &all {
                    let page = Page::of(k);
                    if last != Some(page) {
                        last = Some(page);
                        let r = ui.link(format!("{:?}: {}", page.area(), page.title()));
                        if r.clicked() {
                            self.go(page);
                        }
                    }
                    self.knob(ui, k);
                }
            });
    }

    /// One dial, or one for each side where the sides differ.
    fn knob(&mut self, ui: &mut Ui, k: &Knob) {
        if self.read.as_ref().is_none_or(|(d, _)| *d != self.draft) {
            self.read = Some((self.draft.clone(), Reading::of(&self.draft)));
        }
        let Some((_, read)) = &self.read else {
            return;
        };
        let [l, r] = k.get(&self.draft, read, &self.muscles);
        let moved = k.moved(&self.draft, &self.muscles);
        let title = if self.search.trim().is_empty() {
            k.short_title()
        } else {
            k.title()
        };
        let (ends, range) = (k.ends(), k.range());
        let rows: &[(Option<usize>, f32, &str)] = if k.sides() && (!self.mirror || l != r) {
            &[(Some(0), l, ", their left"), (Some(1), r, ", their right")]
        } else {
            &[(None, l, "")]
        };
        for (side, value, which) in rows {
            let d = Dial {
                title: &format!("{title}{which}"),
                ends,
                range,
                value: *value,
                said: k.say(*value),
                moved,
            };
            let id = format!("dial {}{which}", k.name());
            let (rect, turned) = ui.push_id(&id, |ui| theme::dial(ui, &d)).inner;
            self.name(id, rect);
            let Some(turned) = turned else {
                continue;
            };
            let was = self.draft.clone();
            match turned {
                Turned::To(v) => k.set(&mut self.draft, &mut self.muscles, *side, v),
                Turned::Reset => k.reset(&mut self.draft, &mut self.muscles),
            }
            if self.draft == was {
                continue;
            }
            if ui.input(|i| i.pointer.any_down()) {
                self.before.get_or_insert(was);
            } else {
                let before = self.before.take().unwrap_or(was);
                self.history.record(before, &self.draft);
            }
        }
    }

    /// Dials to show first and the rest under "More".
    fn knobs(&mut self, ui: &mut Ui, page: Page) {
        let (front, more) = page.knobs();
        for k in &front {
            self.knob(ui, k);
        }
        if more.is_empty() {
            return;
        }
        let changed = more
            .iter()
            .filter(|k| k.moved(&self.draft, &self.muscles))
            .count();
        let title = if changed > 0 {
            format!("{} more, {changed} changed", more.len())
        } else {
            format!("{} more", more.len())
        };
        let r = egui::CollapsingHeader::new(RichText::new(title).size(14.0))
            .id_salt(("persona more", page))
            .show(ui, |ui| {
                for k in &more {
                    self.knob(ui, k);
                }
            });
        self.name("more", r.header_response.rect);
    }
}

/// A thin outline for the picture.
pub(crate) fn frame_line() -> Stroke {
    Stroke::new(1.0, VIOLET)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_person_saves_opens_and_undoes() {
        let file = std::env::temp_dir().join(format!("persona-{}.persona", std::process::id()));
        let mut a = FaceStudioPanel::default();
        a.edit(|d| {
            d.face.controls.set("jaw_width", 0.4);
            d.body.set("waist", None, -1.0);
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

    #[test]
    fn opening_the_teeth_shows_them() {
        let mut p = FaceStudioPanel::default();
        p.go(Page::Teeth);
        assert!(p.muscles != FaceMuscles::default() && p.look.zoom > 2.0);
        p.go(Page::Nose);
        assert!(p.muscles == FaceMuscles::default());
        p.go(Page::Sizes);
        assert!(p.whole_body);
    }
}
