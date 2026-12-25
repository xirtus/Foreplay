// SPDX-License-Identifier: MPL-2.0
//! The left side: everything one can pick, with pictures.

use super::{DIM, INK, Mode, PALE, PINK, PLUM, Tool, small};
use egui::{Color32, RichText, Sense};
use foreplay_bouquet::{Draw, Family, PatchId, Pick};
use std::collections::HashMap;

/// Another kind is wanted for a patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Choosing {
    /// In place of this one of the mix.
    Swap(PatchId, usize),
    /// Beside those in the mix.
    Add(PatchId),
}

/// Small pictures of the kinds, all in one.
pub(super) struct Cards {
    all: egui::TextureHandle,
    at: HashMap<String, egui::Rect>,
}

/// Pictures along a row of the sheet.
pub const ROW: usize = 12;
const SHEET: &[u8] = include_bytes!("../../assets/cards.jpg");
const NAMES: &str = include_str!("../../assets/cards.txt");

impl Cards {
    fn open(ctx: &egui::Context) -> Option<Self> {
        let img = image::load_from_memory(SHEET).ok()?.to_rgba8();
        let size = [img.width() as usize, img.height() as usize];
        let all = ctx.load_texture("florist cards", egui::ColorImage::from_rgba_unmultiplied(size, &img), egui::TextureOptions::LINEAR);
        let cell = size[0] / ROW;
        let (w, h) = (1.0 / ROW as f32, cell as f32 / size[1] as f32);
        let at = NAMES
            .lines()
            .enumerate()
            .map(|(i, n)| {
                let p = egui::pos2((i % ROW) as f32 * w, (i / ROW) as f32 * h);
                (n.to_string(), egui::Rect::from_min_size(p, egui::vec2(w, h)))
            })
            .collect();
        Some(Self { all, at })
    }
}

impl Tool {
    pub(super) fn shelf_panel(&mut self, ui: &mut egui::Ui) {
        if self.cards.is_none() {
            self.cards = Cards::open(ui.ctx());
        }
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Florist").size(22.0).strong().color(PINK));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.menu_button("Map", |ui| self.map_menu(ui));
            });
        });
        if let Some(c) = self.choosing {
            ui.horizontal(|ui| {
                let what = if matches!(c, Choosing::Swap(..)) { "Swap it for…" } else { "Mix in…" };
                ui.label(RichText::new(what).size(16.0).color(PINK));
                if ui.button("Never mind").clicked() {
                    self.choosing = None;
                }
            });
        }
        let r = ui.add(egui::TextEdit::singleline(&mut self.typed).hint_text("Find: tree, coral, castle…").desired_width(f32::INFINITY).margin(egui::vec2(10.0, 7.0)));
        self.name("search", r.rect.center());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
            if ui.selectable_label(self.family.is_none(), "All").clicked() {
                self.family = None;
            }
            for f in self.shelf.families() {
                if ui.selectable_label(self.family == Some(f), f.name()).clicked() {
                    self.family = if self.family == Some(f) { None } else { Some(f) };
                }
            }
        });
        ui.add_space(2.0);
        let shelf = self.shelf.clone();
        let found: Vec<_> = shelf.find(&self.typed).into_iter().filter(|k| self.family.is_none_or(|f| k.card().family == f)).collect();
        if found.is_empty() {
            ui.label(small("Nothing is called that. Try another word."));
        }
        const WIDE: f32 = 82.0;
        const HIGH: f32 = 108.0;
        let rows = found.len().div_ceil(3);
        egui::ScrollArea::vertical().auto_shrink([false; 2]).show_rows(ui, HIGH, rows, |ui, which| {
            for row in which {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;
                    for k in found.iter().skip(row * 3).take(3) {
                        let c = k.card();
                        let (rect, r) = ui.allocate_exact_size(egui::vec2(WIDE, HIGH), Sense::click());
                        let on = self.picked.as_ref() == Some(&c.id);
                        let p = ui.painter();
                        let back = if on { PINK.gamma_multiply(0.45) } else if r.hovered() { Color32::from_rgb(64, 48, 78) } else { PLUM };
                        p.rect_filled(rect, 10.0, back);
                        let pic = egui::Rect::from_min_size(rect.min + egui::vec2(3.0, 3.0), egui::vec2(WIDE - 6.0, WIDE - 6.0));
                        match self.cards.as_ref().and_then(|s| Some((s.all.id(), s.at.get(&c.id)?))) {
                            Some((id, uv)) => {
                                egui::Image::from_texture((id, pic.size())).uv(*uv).corner_radius(8.0).paint_at(ui, pic);
                            }
                            None if c.family == Family::Areas => {
                                let (sign, colour) = crate::stock::areas::sign(&c.id);
                                let ink: Color32 = egui::Rgba::from_rgb(colour[0], colour[1], colour[2]).into();
                                p.rect_filled(pic, 8.0, INK);
                                p.circle_filled(pic.center(), WIDE * 0.36, ink.gamma_multiply(0.45));
                                p.circle_filled(pic.center(), WIDE * 0.28, ink.gamma_multiply(0.8));
                                p.text(pic.center(), egui::Align2::CENTER_CENTER, sign, egui::FontId::proportional(28.0), PALE);
                            }
                            None => {
                                p.rect_filled(pic, 8.0, INK);
                                p.text(pic.center(), egui::Align2::CENTER_CENTER, c.name.chars().next().unwrap_or('?'), egui::FontId::proportional(30.0), DIM);
                            }
                        }
                        let mut job = egui::text::LayoutJob::simple(c.name.clone(), egui::FontId::proportional(11.0), PALE, WIDE - 6.0);
                        job.halign = egui::Align::Center;
                        job.wrap.max_rows = 2;
                        let g = ui.painter().layout_job(job);
                        let y = pic.bottom() + 1.0 + (rect.bottom() - pic.bottom() - g.size().y).max(0.0) * 0.5;
                        ui.painter().galley(egui::pos2(rect.center().x, y), g, PALE);
                        if on {
                            ui.painter().rect_stroke(rect, 10.0, egui::Stroke::new(2.0, PINK), egui::StrokeKind::Inside);
                        }
                        self.name(c.id.clone(), rect.center());
                        if r.clicked() {
                            self.pick_card(&c.id);
                        }
                    }
                });
            }
        });
    }

    /// Puts a kind on the brush, or into the mix that waits for one.
    pub fn pick_card(&mut self, id: &str) {
        let Some(kind) = self.shelf.get(id).cloned() else { return };
        // slow first growth starts now, while the person moves to the map
        let k = kind.clone();
        std::thread::spawn(move || k.warm_up());
        match self.choosing.take() {
            Some(Choosing::Swap(patch, i)) => {
                self.remember();
                let shelf = self.shelf.clone();
                if let Some(p) = self.plan.get_mut(patch)
                    && let Some(m) = p.mix.get_mut(i)
                {
                    let alone = p.name == shelf.get(&m.kind).map_or("", |k| &k.card().name);
                    m.swap(&shelf, id);
                    if alone {
                        p.name.clone_from(&kind.card().name);
                    }
                }
                return self.regrow();
            }
            Some(Choosing::Add(patch)) => {
                self.remember();
                if let Some(p) = self.plan.get_mut(patch) {
                    let mut m = Pick::new(id);
                    m.cell = Some(kind.habits(&m.settings).spacing);
                    m.edition = Some(kind.edition());
                    p.mix.push(m);
                }
                return self.regrow();
            }
            None => {}
        }
        self.picked = Some(id.into());
        self.message.clear();
        // a new kind is a new patch
        if self.chosen_patch().is_some_and(|p| !p.mix.iter().any(|m| m.kind == id)) {
            self.choose(None, None);
        }
        let h = kind.habits(&Default::default());
        self.mode = match h.draws.first() {
            Some(Draw::Line) => Mode::Line,
            Some(Draw::Spot) => Mode::Spot,
            _ => Mode::Paint,
        };
        // far enough away to see several of them
        self.look.away = self.look.away.max((h.spacing * 9.0).min(150.0));
        self.brush = (h.spacing * 1.7).clamp(1.5, 24.0);
        self.still = 0;
    }
}
