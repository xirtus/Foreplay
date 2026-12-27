// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The window: a film, a list of points to click, and one button.

use eframe::egui::{self, Color32, Key, Pos2, Rect, Sense, Stroke, Vec2, pos2, vec2};
use foreplay_rushes::Work;
use foreplay_rushes::film::Film;
use foreplay_rushes::marks::{Kind, Marks, Spot};
use foreplay_rushes::measure::Measured;
use foreplay_rushes::report;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread;

/// Pictures kept ready, and how wide they are shown at most.
const READY: usize = 90;
const WIDE: usize = 1600;
/// The longest stretch it begins with.
const LONG: usize = 180;

enum Said {
    /// What it is busy with, and how far.
    Busy(String, f32),
    /// The motion, and where the report is.
    Done(Result<Box<Measured>, String>),
    Report(Result<PathBuf, String>),
}

struct Shown {
    film: Film,
    marks: Marks,
    path: PathBuf,
    /// The picture on screen, and the point the next click is for.
    at: usize,
    spot: usize,
    cuts: Vec<usize>,
    cut: Receiver<Vec<usize>>,
    ready: BTreeMap<usize, egui::ColorImage>,
    drawn: Option<(usize, egui::TextureHandle)>,
    ask: Sender<usize>,
    got: Receiver<Result<(usize, egui::ColorImage), String>>,
    asked: Option<usize>,
    /// How much larger than to fit, and what is in the middle.
    zoom: f32,
    middle: Vec2,
    before: Vec<Marks>,
}

#[derive(Default)]
struct App {
    shown: Option<Shown>,
    work: Arc<Mutex<Work>>,
    hears: Option<Receiver<Said>>,
    busy: Option<(String, f32)>,
    all: Option<Box<Measured>>,
    /// Marks have changed since it was measured.
    stale: bool,
    wrong: Option<String>,
}

/// Opens it, on a film or on saved marks.
pub fn open(path: Option<&Path>) -> Result<(), String> {
    let mut app = App::default();
    let path = path.map(Path::to_path_buf);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1360.0, 860.0]),
        ..Default::default()
    };
    let begin = move |cc: &eframe::CreationContext<'_>| {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        if let Some(p) = &path {
            app.show(p, &cc.egui_ctx);
        }
        Ok(Box::new(app) as Box<dyn eframe::App>)
    };
    eframe::run_native("Rushes", options, Box::new(begin)).map_err(|e| e.to_string())
}

fn colour(s: &Spot) -> Color32 {
    let [r, g, b] = s.colour;
    Color32::from_rgb(r, g, b)
}

impl Shown {
    fn open(path: &Path, ctx: &egui::Context) -> Result<Self, String> {
        let saved = path.extension().is_some_and(|e| e == "json");
        let path_of = |film: &Path| film.with_extension("rushes.json");
        let (marks, path) = if saved {
            (Marks::load(path)?, path.to_path_buf())
        } else if path_of(path).exists() {
            (Marks::load(&path_of(path))?, path_of(path))
        } else {
            let film = std::path::absolute(path).map_err(|e| e.to_string())?;
            (
                Marks {
                    film,
                    to: LONG,
                    ..Marks::default()
                },
                path_of(path),
            )
        };
        let film = Film::open(&marks.film)?;
        let mut marks = marks;
        marks.to = marks.to.min(film.frames - 1);
        let (ask, asks) = channel::<usize>();
        let (give, got) = channel();
        let (reads, wake) = (film.clone(), ctx.clone());
        thread::spawn(move || {
            while let Ok(mut n) = asks.recv() {
                // Only the newest wish counts.
                while let Ok(m) = asks.try_recv() {
                    n = m;
                }
                let went = reads.each(n, (n + 24).min(reads.frames - 1), |k, p| {
                    let s = p.shrunk(WIDE);
                    let _ = give.send(Ok((
                        k,
                        egui::ColorImage::from_rgb([s.wide, s.high], &s.rgb),
                    )));
                    wake.request_repaint();
                });
                if let Err(e) = went {
                    let _ = give.send(Err(e));
                }
            }
        });
        let (tell, cut) = channel();
        let reads = film.clone();
        thread::spawn(move || tell.send(reads.cuts().unwrap_or_default()));
        let at = marks.from;
        let middle = vec2(film.wide as f32, film.high as f32) * 0.5;
        Ok(Self {
            film,
            marks,
            path,
            at,
            spot: 0,
            cuts: Vec::new(),
            cut,
            ready: BTreeMap::new(),
            drawn: None,
            ask,
            got,
            asked: None,
            zoom: 1.0,
            middle,
            before: Vec::new(),
        })
    }

    fn go(&mut self, n: usize) {
        self.at = n.min(self.film.frames - 1);
        self.spot = self.open_spot(0).unwrap_or(0);
    }

    /// The first point from `from` on that is not marked in this picture.
    fn open_spot(&self, from: usize) -> Option<usize> {
        let here = self.marks.marks.get(&self.at);
        let spots = self.marks.kind.spots();
        (from..spots.len()).find(|s| here.is_none_or(|m| !m.contains_key(spots[*s].name)))
    }

    /// Takes a change in, so that it can be taken back, and saves it.
    fn change(&mut self, how: impl FnOnce(&mut Marks)) -> Result<(), String> {
        let was = self.marks.clone();
        how(&mut self.marks);
        if was == self.marks {
            return Ok(());
        }
        self.marks.marks.retain(|_, m| !m.is_empty());
        // The stretch always holds what is marked.
        if let (Some((a, _)), Some((b, _))) = (
            self.marks.marks.first_key_value(),
            self.marks.marks.last_key_value(),
        ) {
            self.marks.from = self.marks.from.min(*a);
            self.marks.to = self.marks.to.max(*b);
        }
        self.before.push(was);
        self.marks.save(&self.path)
    }

    /// Where a mark helps most: where the last round was least sure, else in
    /// the middle of the longest stretch without one.
    fn next(&self, all: Option<&Measured>) -> Option<(usize, Option<&'static str>)> {
        if let Some(all) = all {
            let marked =
                |n: usize, s: &str| self.marks.marks.get(&n).is_some_and(|m| m.contains_key(s));
            return all
                .next
                .iter()
                .find(|(n, s)| !marked(*n, s))
                .map(|(n, s)| (*n, Some(*s)));
        }
        let mut there: Vec<usize> = self.marks.marks.keys().copied().collect();
        if there.first() != Some(&self.marks.from) {
            return Some((self.marks.from, None));
        }
        if there.last() != Some(&self.marks.to) {
            return Some((self.marks.to, None));
        }
        there.dedup();
        let wide = there.windows(2).max_by_key(|w| w[1] - w[0])?;
        (wide[1] - wide[0] > 8).then(|| (usize::midpoint(wide[0], wide[1]), None))
    }

    /// The picture on screen, once it is there.
    fn texture(&mut self, ctx: &egui::Context) -> Result<Option<egui::TextureId>, String> {
        for went in self.got.try_iter() {
            let (n, p) = went?;
            self.ready.insert(n, p);
        }
        while self.ready.len() > READY {
            // The farthest away goes.
            let (Some((a, _)), Some((b, _))) =
                (self.ready.first_key_value(), self.ready.last_key_value())
            else {
                break;
            };
            let far = if self.at.abs_diff(*a) > self.at.abs_diff(*b) {
                *a
            } else {
                *b
            };
            self.ready.remove(&far);
        }
        if !self.ready.contains_key(&self.at) {
            // Going back it helps to have those before it too.
            let from = if self.ready.contains_key(&(self.at + 1)) {
                self.at.saturating_sub(24)
            } else {
                self.at
            };
            if self.asked != Some(self.at) {
                self.asked = Some(self.at);
                let _ = self.ask.send(from);
            }
        } else if self.drawn.as_ref().is_none_or(|d| d.0 != self.at) {
            self.asked = None;
            let p = self.ready[&self.at].clone();
            self.drawn = Some((
                self.at,
                ctx.load_texture("picture", p, egui::TextureOptions::LINEAR),
            ));
        }
        Ok(self.drawn.as_ref().map(|d| d.1.id()))
    }
}

impl App {
    fn show(&mut self, path: &Path, ctx: &egui::Context) {
        match Shown::open(path, ctx) {
            Ok(s) => {
                *self = Self {
                    shown: Some(s),
                    ..Self::default()
                }
            }
            Err(e) => self.wrong = Some(e),
        }
    }

    fn change(&mut self, how: impl FnOnce(&mut Marks)) {
        if let Some(s) = &mut self.shown {
            let was = s.before.len();
            if let Err(e) = s.change(how) {
                self.wrong = Some(e);
            }
            self.stale |= s.before.len() > was;
        }
    }

    fn follow(&mut self, ctx: &egui::Context) {
        let Some(s) = &self.shown else { return };
        let (film, marks, work) = (s.film.clone(), s.marks.clone(), self.work.clone());
        self.start(ctx, move |tell| {
            let mut work = work
                .lock()
                .map_err(|_| "the last round broke off; open the film again")?;
            let went = work.go(&film, &marks, &|what, part| {
                tell(Said::Busy(what.into(), part))
            });
            tell(Said::Done(went.map(Box::new)));
            Ok(())
        });
        self.stale = false;
    }

    fn report(&mut self, ctx: &egui::Context) {
        let (Some(s), Some(all)) = (&self.shown, &self.all) else {
            return;
        };
        let (film, marks, all, folder) = (
            s.film.clone(),
            s.marks.clone(),
            all.clone(),
            s.path.with_extension(""),
        );
        self.start(ctx, move |tell| {
            tell(Said::Busy("Writing the report".into(), 1.0));
            tell(Said::Report(report::write(&film, &marks, &all, &folder)));
            Ok(())
        });
    }

    fn start(
        &mut self,
        ctx: &egui::Context,
        does: impl FnOnce(&dyn Fn(Said)) -> Result<(), &'static str> + Send + 'static,
    ) {
        let (tell, hears) = channel();
        let wake = ctx.clone();
        thread::spawn(move || {
            let say = |s: Said| {
                let _ = tell.send(s);
                wake.request_repaint();
            };
            if let Err(e) = does(&say) {
                say(Said::Done(Err(e.into())));
            }
        });
        self.hears = Some(hears);
        self.busy = Some(("Starting".into(), 0.0));
        self.wrong = None;
    }

    fn hear(&mut self) {
        let Some(hears) = &self.hears else { return };
        for said in hears.try_iter() {
            match said {
                Said::Busy(what, part) => self.busy = Some((what, part)),
                Said::Done(went) => {
                    self.busy = None;
                    match went {
                        Ok(all) => self.all = Some(all),
                        Err(e) => self.wrong = Some(e),
                    }
                }
                Said::Report(went) => {
                    self.busy = None;
                    match went {
                        Ok(path) => report::open(&path),
                        Err(e) => self.wrong = Some(e),
                    }
                }
            }
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        // Not while somebody types the animal's name.
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        // Each with what was held down with it.
        let hit = |k: Key| {
            ctx.input(|i| {
                i.events.iter().find_map(|e| match e {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } if *key == k => Some(*modifiers),
                    _ => None,
                })
            })
        };
        let pressed = |k: Key| hit(k).is_some();
        let far = |k: Key| hit(k).map(|m| if m.shift { 10 } else { 1 });
        let undo = hit(Key::Z).is_some_and(|m| m.command);
        let Some(s) = &mut self.shown else { return };
        if let Some(far) = far(Key::ArrowRight) {
            s.go(s.at + far);
        }
        if let Some(far) = far(Key::ArrowLeft) {
            s.go(s.at.saturating_sub(far));
        }
        if pressed(Key::Space) {
            s.spot = (s.spot + 1) % s.marks.kind.spots().len();
        }
        if undo && let Some(was) = s.before.pop() {
            s.marks = was;
            self.wrong = s.marks.save(&s.path).err();
            self.stale = true;
        } else if pressed(Key::Backspace) || pressed(Key::Delete) {
            let (at, name) = (s.at, s.marks.kind.spots()[s.spot].name);
            self.change(|m| {
                m.marks.entry(at).or_default().remove(name);
            });
        } else if pressed(Key::Enter) {
            self.next();
        }
    }

    fn next(&mut self) {
        if let Some(s) = &mut self.shown
            && let Some((n, spot)) = s.next(self.all.as_deref())
        {
            s.go(n);
            if let Some(k) =
                spot.and_then(|name| s.marks.kind.spots().iter().position(|p| p.name == name))
            {
                s.spot = k;
            }
        }
    }

    /// Everything that is not the picture.
    fn side(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let Some(s) = &mut self.shown else { return };
        let mut m = s.marks.clone();
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label("Animal");
            ui.add(egui::TextEdit::singleline(&mut m.animal).hint_text("brown pelican"));
        });
        ui.add_enabled_ui(m.marks.is_empty(), |ui| {
            ui.horizontal(|ui| {
                ui.radio_value(&mut m.kind, Kind::Bird, "Bird");
                ui.radio_value(&mut m.kind, Kind::Swimmer, "Swimmer");
                ui.radio_value(&mut m.kind, Kind::Head, "Feeding head");
            })
        });
        ui.horizontal(|ui| {
            let mut known = m.slower.is_some();
            ui.checkbox(&mut known, "Slowed down by");
            let mut by = m.slower.unwrap_or(1.0);
            ui.add_enabled(known, egui::DragValue::new(&mut by).range(0.1..=200.0).speed(0.1).suffix(" times"));
            m.slower = known.then_some(by);
        })
        .response
        .on_hover_text("How many times slower than life the film plays: 1 for an ordinary film. Leave it open when nobody knows.");
        ui.separator();
        ui.label("Click in the picture:");
        let here = m.marks.get(&s.at).cloned().unwrap_or_default();
        for (k, spot) in m.kind.spots().iter().enumerate() {
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
                if here.contains_key(spot.name) {
                    ui.painter().circle_filled(r.center(), 5.0, colour(spot));
                } else {
                    ui.painter()
                        .circle_stroke(r.center(), 4.5, Stroke::new(1.5, colour(spot)));
                }
                if ui
                    .selectable_label(s.spot == k, spot.name)
                    .on_hover_text(spot.hint)
                    .clicked()
                {
                    s.spot = k;
                }
            });
        }
        ui.weak(m.kind.spots()[s.spot].hint);
        if m.kind == Kind::Bird {
            ui.weak("Left and right are the bird's own.");
        } else if m.kind == Kind::Head {
            ui.weak("Side view: mark jaw tips, head center, neck base, and anchor.");
        }
        ui.weak("Space skips a point that does not show. Backspace takes a mark away.");
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("From");
            ui.add(egui::DragValue::new(&mut m.from).range(0..=m.to.saturating_sub(8)));
            if ui.button("here").clicked() {
                m.from = s.at.min(m.to.saturating_sub(8));
            }
            ui.label("to");
            ui.add(egui::DragValue::new(&mut m.to).range(m.from + 8..=s.film.frames - 1));
            if ui.button("here").clicked() {
                m.to = s.at.max(m.from + 8);
            }
        });
        let (count, next, kind) = (m.marks.len(), s.next(self.all.as_deref()), m.kind);
        self.change(move |now| *now = m);
        ui.add_enabled_ui(next.is_some(), |ui| {
            if ui
                .button("Go to the next picture to mark (Enter)")
                .clicked()
            {
                self.next();
            }
        });
        let tip = if kind == Kind::Head {
            "Mark closed jaw, widest gape, and peak pull."
        } else {
            "About seven for each beat are enough."
        };
        ui.weak(format!("Marked pictures: {count}. {tip}"));
        ui.add_space(8.0);
        if let Some((what, part)) = &self.busy {
            ui.add(egui::ProgressBar::new(*part).text(what.as_str()));
        } else {
            let big = egui::Button::new(egui::RichText::new("Follow").size(18.0))
                .min_size(vec2(ui.available_width(), 36.0));
            if ui.add_enabled(count > 1, big).clicked() {
                self.follow(&ctx);
            }
        }
        if let Some(e) = &self.wrong {
            ui.colored_label(ui.visuals().error_fg_color, e);
        }
        self.found(ui, &ctx);
    }

    /// What came out, in short.
    fn found(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(all) = &self.all else { return };
        ui.separator();
        if self.stale {
            ui.weak("Marks have changed since; press Follow again.");
        }
        if let Some(h) = &all.head {
            ui.label(format!(
                "Max gape: {:.1} px ({:.1}°)",
                h.max_gape_px, h.max_gape_deg
            ));
            ui.label(format!(
                "Pull speed: peak {:.1}, mean {:.1} px/s",
                h.max_pull_speed_px_s, h.mean_pull_speed_px_s
            ));
            ui.label(format!(
                "Valid pictures: {} / {}",
                h.valid_frames, h.total_frames
            ));
        } else if all.kind == Kind::Head {
            ui.label("Feeding head: no head motion measured");
        } else {
            ui.label(format!("One beat: {:.1} pictures", all.beat));
        }
        if let Some(w) = &all.wings {
            ui.label(format!(
                "{} whole beats, {:.0}% of each goes down",
                all.beats.len(),
                100.0 * w.down
            ));
            egui::Grid::new("joints").striped(true).show(ui, |ui| {
                for j in &w.joints {
                    let v = |v: f64| {
                        if j.unit == "°" {
                            format!("{v:.0}°")
                        } else {
                            format!("{v:.2}")
                        }
                    };
                    ui.label(j.name);
                    ui.label(format!(
                        "{} to {}",
                        v(j.line.at(j.line.peak(false))),
                        v(j.line.at(j.line.peak(true)))
                    ));
                    ui.label(format!(
                        "±{}",
                        if j.unit == "°" {
                            format!("{:.1}°", j.line.off)
                        } else {
                            v(j.line.off)
                        }
                    ));
                    ui.end_row();
                }
            });
        }
        if let Some(w) = &all.wave {
            egui::Grid::new("stations").striped(true).show(ui, |ui| {
                for s in &w.stations {
                    ui.label(s.name);
                    ui.label(format!("swings {:.3} ±{:.3}", s.swing, s.swing_off));
                    ui.label(format!("{:.2} of a beat ahead of the tail", -s.late));
                    ui.end_row();
                }
            });
        }
        if ui
            .add_enabled(self.busy.is_none(), egui::Button::new("Open the report"))
            .clicked()
        {
            self.report(ctx);
        }
    }

    /// The whole film as a line: the stretch, cuts, marks, and where it is.
    fn time(&mut self, ui: &mut egui::Ui) {
        let Some(s) = &mut self.shown else { return };
        if let Ok(cuts) = s.cut.try_recv() {
            // Untouched marks begin with the first shot only.
            if let Some(c) = cuts
                .get(1)
                .filter(|c| s.before.is_empty() && s.marks.marks.is_empty() && **c > 8)
            {
                s.marks.to = s.marks.to.min(c - 1);
            }
            s.cuts = cuts;
        }
        ui.horizontal(|ui| {
            ui.label(format!("Picture {} of {}", s.at, s.film.frames - 1));
            ui.weak("Arrow keys go one step, with Shift ten. Scroll to look closer, drag to move.");
        });
        let (r, on) =
            ui.allocate_exact_size(vec2(ui.available_width(), 34.0), Sense::click_and_drag());
        let all = (s.film.frames - 1).max(1) as f32;
        let x = |n: usize| r.left() + r.width() * n as f32 / all;
        let p = ui.painter_at(r);
        p.rect_filled(r, 4.0, ui.visuals().extreme_bg_color);
        p.rect_filled(
            Rect::from_x_y_ranges(x(s.marks.from)..=x(s.marks.to), r.y_range()),
            4.0,
            ui.visuals().selection.bg_fill.gamma_multiply(0.6),
        );
        for c in s.cuts.iter().skip(1) {
            p.vline(
                x(*c),
                r.y_range(),
                Stroke::new(1.0, Color32::from_rgb(200, 90, 80)),
            );
        }
        for n in s.marks.marks.keys() {
            p.circle_filled(
                pos2(x(*n), r.center().y),
                3.5,
                Color32::from_rgb(250, 230, 40),
            );
        }
        p.vline(x(s.at), r.y_range(), Stroke::new(2.0, Color32::WHITE));
        if let Some(q) = on.interact_pointer_pos() {
            s.go((((q.x - r.left()) / r.width()).clamp(0.0, 1.0) * all).round() as usize);
        }
    }

    fn picture(&mut self, ui: &mut egui::Ui) {
        let Some(s) = &mut self.shown else {
            ui.centered_and_justified(|ui| ui.heading("Drop a film here"));
            return;
        };
        let texture = match s.texture(ui.ctx()) {
            Ok(t) => t,
            Err(e) => {
                self.wrong = Some(e);
                None
            }
        };
        let (r, on) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let large = vec2(s.film.wide as f32, s.film.high as f32);
        let fit = (r.width() / large.x).min(r.height() / large.y);
        // Closer, about the pointer.
        if let Some(q) = on.hover_pos() {
            let by = ui.input(|i| (i.smooth_scroll_delta().y * 0.004).exp() * i.zoom_delta());
            let new = (s.zoom * by).clamp(1.0, 16.0);
            let off = (q - r.center()) / fit;
            s.middle += off / s.zoom - off / new;
            s.zoom = new;
        }
        let k = fit * s.zoom;
        s.middle -= on.drag_delta() / k;
        let half = r.size() * 0.5 / k;
        for d in 0..2 {
            s.middle[d] = if half[d] * 2.0 >= large[d] {
                large[d] * 0.5
            } else {
                s.middle[d].clamp(half[d], large[d] - half[d])
            };
        }
        let middle = s.middle;
        let to = |q: [f32; 2]| r.center() + (vec2(q[0], q[1]) - middle) * k;
        let p = ui.painter_at(r);
        if let Some(t) = texture {
            p.image(
                t,
                Rect::from_min_max(to([0.0, 0.0]), to([large.x, large.y])),
                Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        if s.drawn.as_ref().is_none_or(|d| d.0 != s.at) {
            p.text(
                r.center_top() + vec2(0.0, 12.0),
                egui::Align2::CENTER_TOP,
                format!("Loading picture {}", s.at),
                egui::FontId::proportional(16.0),
                Color32::WHITE,
            );
        } else {
            let here = s.marks.marks.get(&s.at);
            let t = s.at.checked_sub(s.marks.from);
            for (n, spot) in s.marks.kind.spots().iter().enumerate() {
                // Hollow: followed, as wide as its error. Full: marked.
                let seen = self.all.as_ref().and_then(|a| {
                    a.tracks[n]
                        .get(s.at.checked_sub(a.from)?)
                        .copied()
                        .flatten()
                });
                let mark = here.and_then(|m| m.get(spot.name));
                if let (Some(q), None, Some(_)) = (seen, mark, t) {
                    p.circle_stroke(
                        to(q.at),
                        (q.off * k).max(4.0),
                        Stroke::new(1.5, colour(spot)),
                    );
                }
                if let Some(q) = mark {
                    p.circle(to(*q), 4.5, colour(spot), Stroke::new(1.0, Color32::BLACK));
                    if n == s.spot {
                        p.circle_stroke(to(*q), 9.0, Stroke::new(1.5, Color32::WHITE));
                    }
                }
            }
            if let Some(q) = on.hover_pos() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                let spot = &s.marks.kind.spots()[s.spot];
                p.text(
                    q + vec2(14.0, -14.0),
                    egui::Align2::LEFT_BOTTOM,
                    spot.name,
                    egui::FontId::proportional(15.0),
                    colour(spot),
                );
            }
            if on.clicked()
                && let Some(q) = on.interact_pointer_pos()
            {
                let q = middle + (q - r.center()) / k;
                if q.x >= 0.0 && q.y >= 0.0 && q.x <= large.x && q.y <= large.y {
                    let (at, spot) = (s.at, s.spot);
                    let name = s.marks.kind.spots()[spot].name.to_owned();
                    self.change(|m| {
                        m.marks.entry(at).or_default().insert(name, [q.x, q.y]);
                    });
                    if let Some(s) = &mut self.shown {
                        s.spot = s.open_spot(spot).or_else(|| s.open_spot(0)).unwrap_or(spot);
                    }
                }
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.hear();
        if let Some(path) =
            ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()))
        {
            self.show(&path, &ctx);
        }
        self.keys(&ctx);
        if self.shown.is_some() {
            egui::Panel::right("side").min_size(300.0).show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.side(ui))
            });
            egui::Panel::bottom("time").show(ui, |ui| self.time(ui));
        } else if let Some(e) = &self.wrong {
            ui.colored_label(ui.visuals().error_fg_color, e);
        }
        egui::CentralPanel::default().show(ui, |ui| self.picture(ui));
    }
}
