// SPDX-License-Identifier: GPL-3.0-only
//! The Clothes pages: whole outfits, single pieces, and the colour, cloth,
//! print and cut of each.

use std::sync::OnceLock;

use egui::{Rect, Sense, Ui, Vec2, pos2, vec2};
use foreplay_people::choices::{Choices, Occasion, Slot};
use foreplay_people::closet::{CLOSE, CLOSET, DYES, NEON, OUTFITS, SHOES};
use foreplay_people::tailored::{CLOTH_KINDS, CutDial, Finished, Outfit, Own, PRINTS};

use crate::FaceStudioPanel;
use crate::body::{BodyLook, swatch};
use crate::knobs::{Page, words};
use crate::theme::{Dial, Face, PINK, Turned, card, chip, dial, heading, hint, shown};

/// What is open on the Clothes pages.
#[derive(Debug, Default)]
pub(crate) struct Dressing {
    occasion: Option<Occasion>,
    rack: Rack,
    /// The piece whose colour and cut are shown.
    pub(crate) piece: Option<&'static str>,
    seed: u64,
}

/// Where a piece hangs in the shop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rack {
    #[default]
    Tops,
    Bottoms,
    Dresses,
    Jackets,
    Swim,
    Sport,
    Shoes,
}

impl Rack {
    pub const ALL: [(Self, &'static str); 7] = [
        (Self::Tops, "Tops"),
        (Self::Bottoms, "Bottoms"),
        (Self::Dresses, "Dresses"),
        (Self::Jackets, "Jackets"),
        (Self::Swim, "Swimwear"),
        (Self::Sport, "Sport and basics"),
        (Self::Shoes, "Shoes"),
    ];

    /// The rack a piece is on.
    #[must_use]
    pub fn of(own: &Own) -> Self {
        let name = own.name();
        match own.slot() {
            Slot::Top => Self::Tops,
            Slot::Bottom => Self::Bottoms,
            Slot::Whole => Self::Dresses,
            Slot::Over => Self::Jackets,
            Slot::Feet => Self::Shoes,
            Slot::UnderTop | Slot::UnderBottom => {
                let sea = [
                    "one-piece",
                    "suit",
                    "bikini",
                    "trunks",
                    "jammers",
                    "rash guard",
                ];
                if sea.iter().any(|w| name.contains(w)) {
                    Self::Swim
                } else {
                    Self::Sport
                }
            }
        }
    }

    /// How a piece on this rack is best seen: zoom, and the middle of the
    /// picture as a share of the person's height.
    #[must_use]
    pub fn view(self) -> (f32, f32) {
        match self {
            Self::Tops | Self::Jackets => (2.1, 0.70),
            Self::Bottoms => (1.7, 0.33),
            Self::Dresses => (1.25, 0.52),
            Self::Swim | Self::Sport => (1.7, 0.60),
            Self::Shoes => (4.0, 0.06),
        }
    }
}

/// Every piece there is.
pub fn every_piece() -> impl Iterator<Item = Own> {
    let sewn = CLOSET.iter().map(|g| g.name);
    let close = CLOSE.iter().map(|g| g.name);
    let shoes = SHOES.iter().map(|g| g.name);
    sewn.chain(close).chain(shoes).filter_map(Own::new)
}

/// An outfit on the shelf.
#[derive(Debug, Clone)]
pub struct Ensemble {
    pub name: String,
    pub wear: Outfit,
    /// What it suits, for her and for him.
    pub suits: Vec<(Occasion, bool)>,
}

impl Ensemble {
    /// Whom it is shown on: a man if it is only for him.
    #[must_use]
    pub fn on_a_man(&self) -> bool {
        !self.suits.is_empty() && self.suits.iter().all(|s| s.1)
    }
}

/// Every outfit: the sewn ones, then those for sport and the beach.
#[must_use]
pub fn every_outfit() -> &'static [Ensemble] {
    static ALL_OUTFITS: OnceLock<Vec<Ensemble>> = OnceLock::new();
    ALL_OUTFITS.get_or_init(|| {
        let mut all: Vec<Ensemble> = OUTFITS
            .iter()
            .filter_map(|o| {
                let suits = Occasion::ALL
                    .iter()
                    .flat_map(|(at, _)| [false, true].map(|man| (*at, man)))
                    .filter(|(at, man)| at.outfits()[usize::from(*man)].contains(&o.0))
                    .collect();
                Some(Ensemble {
                    name: o.0.to_owned(),
                    wear: Outfit::named(o.0)?,
                    suits,
                })
            })
            .collect();
        for (at, _) in Occasion::ALL {
            for man in [false, true] {
                for names in at.close()[usize::from(man)] {
                    let name = names
                        .iter()
                        .take(2)
                        .copied()
                        .collect::<Vec<_>>()
                        .join(" and ");
                    all.push(Ensemble {
                        name,
                        wear: Outfit::of(names),
                        suits: vec![(at, man)],
                    });
                }
            }
        }
        all
    })
}

/// Someone on whom a single piece is shown: a man if only men's outfits have it.
#[must_use]
pub fn shown_on_a_man(piece: &str) -> bool {
    let with: Vec<bool> = every_outfit()
        .iter()
        .filter(|o| o.wear.has(piece))
        .map(Ensemble::on_a_man)
        .collect();
    let his = [
        "trunks", "jammers", "boxer", "and tie", "loafers", "oxfords",
    ];
    (!with.is_empty() && with.iter().all(|m| *m)) || his.iter().any(|w| piece.contains(w))
}

/// How the picture of a piece or an outfit is taken.
#[must_use]
pub fn card_look(piece: Option<&Own>) -> BodyLook {
    let (zoom, middle) = piece.map_or((1.0, 0.5), |p| match Rack::of(p) {
        _ if p.name() == "overalls" => (1.3, 0.45),
        _ if p.name() == "fishnets" => (9.0, 0.27),
        Rack::Dresses => (1.3, 0.50),
        Rack::Bottoms => (1.75, 0.34),
        Rack::Shoes => (3.3, 0.08),
        Rack::Swim | Rack::Sport if p.slot() == Slot::UnderBottom => (1.75, 0.36),
        Rack::Swim | Rack::Sport => (2.0, 0.66),
        r => r.view(),
    });
    BodyLook {
        yaw: if piece.is_some_and(|p| p.slot() == Slot::Feet) {
            48.0
        } else {
            14.0
        },
        zoom,
        middle,
        fine: true,
        ..BodyLook::default()
    }
}

impl FaceStudioPanel {
    /// Looks at the whole person again, or at one piece.
    pub(crate) fn look_at_clothes(&mut self, rack: Option<Rack>) {
        let whole = BodyLook::default();
        (self.body_look.zoom, self.body_look.middle) =
            rack.map_or((whole.zoom, whole.middle), Rack::view);
    }

    pub(crate) fn outfits(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            let all = Occasion::ALL.map(|(o, name)| (Some(o), words(name)));
            for (o, title) in std::iter::once((None, "All".to_owned())).chain(all) {
                let r = chip(ui, self.dressing.occasion == o, &title);
                self.name(format!("occasion {title}"), r.rect);
                if r.clicked() {
                    self.dressing.occasion = o;
                }
            }
        });
        let man = self.draft.face.member().man;
        let at = self.dressing.occasion;
        let mut all: Vec<&Ensemble> = every_outfit()
            .iter()
            .filter(|o| at.is_none_or(|at| o.suits.iter().any(|s| s.0 == at)))
            .collect();
        // Theirs first.
        all.sort_by_key(|o| !o.suits.is_empty() && o.suits.iter().all(|s| s.1 != man));
        ui.horizontal_wrapped(|ui| {
            let id = "Surprise me";
            let r = ui
                .button(id)
                .on_hover_text("Another outfit, in colours of its own.");
            self.name("dress surprise", r.rect);
            if r.clicked() {
                self.dressing.seed += 1;
                let from: Vec<&Ensemble> = all
                    .iter()
                    .copied()
                    .filter(|o| o.suits.is_empty() || o.suits.iter().any(|s| s.1 == man))
                    .collect();
                let wear = crate::chance::clothes(&from, self.dressing.seed);
                self.edit(|d| d.wear = wear);
            }
            if let Some(at) = at {
                let r = ui
                    .button("Their own taste")
                    .on_hover_text("What they would pick for it themselves.");
                self.name("dress taste", r.rect);
                if r.clicked() {
                    let own = Choices::default().wears(self.draft.face.cast, man, at);
                    self.edit(|d| d.wear = Outfit::wearing(&own));
                }
            }
            let r = ui.add_enabled(
                !self.draft.wear.is_empty(),
                egui::Button::new("Plain sportswear"),
            );
            self.name("dress plain", r.rect);
            if r.clicked() {
                self.edit(|d| d.wear = Outfit::default());
            }
        });
        self.worn(ui);
        let names: Vec<(&str, String)> = all
            .iter()
            .map(|o| (o.name.as_str(), words(&o.name)))
            .collect();
        let now = self.draft.wear.clone();
        let same = |o: &Outfit| {
            o.pieces().len() == now.pieces().len() && o.pieces().iter().all(|p| now.has(p.name()))
        };
        let on: Vec<&str> = all
            .iter()
            .filter(|o| same(&o.wear))
            .map(|o| o.name.as_str())
            .collect();
        if let Some(name) = self.grid(ui, "outfit", &names, 4, 2.0, None, |n| on.contains(&n))
            && let Some(o) = all.iter().find(|o| o.name == name)
        {
            self.edit(|d| d.wear = o.wear.clone());
        }
    }

    /// What they have on, as chips that open the piece.
    pub(crate) fn worn(&mut self, ui: &mut Ui) {
        if self.draft.wear.is_empty() {
            hint(ui, "They wear plain sportswear.");
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            let names: Vec<_> = self.draft.wear.pieces().iter().map(Own::name).collect();
            for n in names {
                let here = matches!(self.page, Page::Tailor | Page::Pattern);
                let on = here && self.dressing.piece == Some(n);
                let r = chip(ui, on, &words(n)).on_hover_text("Its colour, cloth and cut.");
                self.name(format!("worn {n}"), r.rect);
                if r.clicked() {
                    if self.page == Page::Pattern {
                        self.dressing.piece = Some(n);
                        continue;
                    }
                    self.go(Page::Tailor);
                    self.open_piece(n);
                }
            }
        });
    }

    fn open_piece(&mut self, name: &'static str) {
        self.dressing.piece = Some(name);
        self.look_at_clothes(Own::new(name).as_ref().map(Rack::of));
    }

    pub(crate) fn pieces(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            for (rack, title) in Rack::ALL {
                let r = chip(ui, self.dressing.rack == rack, title);
                self.name(format!("rack {title}"), r.rect);
                if r.clicked() {
                    self.dressing.rack = rack;
                }
            }
        });
        self.worn(ui);
        let rack = self.dressing.rack;
        self.shop(ui, |p| Rack::of(p) == rack);
        self.tuck(ui);
    }

    /// Pieces to put on and take off.
    pub(crate) fn shop(&mut self, ui: &mut Ui, fits: impl Fn(&Own) -> bool) {
        let names: Vec<(&str, String)> = every_piece()
            .filter(fits)
            .map(|p| (p.name(), words(p.name())))
            .collect();
        let now = self.draft.wear.clone();
        let clicked = self.grid(ui, "piece", &names, 4, 4.0 / 3.0, None, |n| now.has(n));
        if let Some(own) = clicked.and_then(|n| Own::new(&n)) {
            self.edit(|d| {
                if d.wear.has(own.name()) {
                    d.wear.take_off(own.name());
                } else {
                    d.wear.put_on(own);
                }
            });
        }
    }

    fn tuck(&mut self, ui: &mut Ui) {
        if let Some(mut on) = self.draft.wear.tucked() {
            let r = ui.checkbox(&mut on, "Tucked in");
            self.name("tucked in", r.rect);
            if r.changed() {
                self.edit(|d| d.wear.tuck(on));
            }
        }
    }

    /// Colour, cloth, print and cut of one piece.
    pub(crate) fn tailor(&mut self, ui: &mut Ui) {
        self.worn(ui);
        let open = self.dressing.piece.filter(|n| self.draft.wear.has(n));
        let first = || self.draft.wear.pieces().last().map(Own::name);
        let Some(name) = open.or_else(first) else {
            hint(ui, "Put something on first, then make it their own here.");
            let r = ui.button("Outfits");
            self.name("to outfits", r.rect);
            if r.clicked() {
                self.go(Page::Outfits);
            }
            return;
        };
        self.dressing.piece = Some(name);
        let Some(own) = self
            .draft
            .wear
            .pieces()
            .iter()
            .find(|p| p.name() == name)
            .cloned()
        else {
            return;
        };
        ui.horizontal(|ui| {
            heading(ui, &words(name));
            let r = ui.add_enabled(!own.is_plain(), egui::Button::new("As it came").small());
            self.name("piece plain", r.rect);
            if r.clicked()
                && let Some(plain) = Own::new(name)
            {
                self.change(name, |p| *p = plain);
            }
            let r = ui.small_button("Take off");
            self.name("piece off", r.rect);
            if r.clicked() {
                self.edit(|d| d.wear.take_off(name));
            }
        });
        let finished = own.finished();
        self.dyes(ui, &own, 0, "Colour");
        let two = match &finished {
            Finished::Sewn(g) => own.print.is_some_and(|p| p != "plain") || patterned(g.print),
            Finished::Close(c, _) => c.band.is_some() || patterned(c.print),
            Finished::Shoes(_) => true,
        };
        if two {
            let title = match &finished {
                Finished::Shoes(_) => "Sole",
                Finished::Close(c, _) if c.band.is_some() => "Band and print",
                _ => "Print colour",
            };
            self.dyes(ui, &own, 1, title);
        }
        for d in own.dials() {
            self.cut(ui, &own, d, None);
        }
        if !matches!(finished, Finished::Shoes(_)) {
            self.cloths(ui, &own, matches!(finished, Finished::Close(..)));
            self.prints(ui, &own);
        }
        self.tuck(ui);
    }

    /// One change to a piece that is one step to undo.
    pub(crate) fn change(&mut self, name: &str, how: impl FnOnce(&mut Own)) {
        self.edit(|d| {
            if let Some(p) = d.wear.get_mut(name) {
                how(p);
            }
        });
    }

    fn dyes(&mut self, ui: &mut Ui, own: &Own, which: usize, title: &str) {
        let id = ["dye", "second dye"][which];
        ui.horizontal(|ui| {
            heading(ui, title);
            let r = chip(ui, own.dye[which].is_none(), "Its own");
            self.name(format!("{id} own"), r.rect);
            if r.clicked() {
                self.change(own.name(), |p| p.dye[which] = None);
            }
            // Any other colour.
            let [red, green, blue] = own.colours()[which];
            let mut c = egui::ecolor::Rgba::from_rgb(red, green, blue).into();
            let r = egui::color_picker::color_edit_button_srgba(
                ui,
                &mut c,
                egui::color_picker::Alpha::Opaque,
            );
            self.name(format!("{id} any"), r.rect);
            if r.changed() {
                let v = egui::ecolor::Rgba::from(c);
                let before = self.draft.clone();
                if let Some(p) = self.draft.wear.get_mut(own.name()) {
                    p.dye[which] = Some([v.r(), v.g(), v.b()]);
                }
                self.before.get_or_insert(before);
            }
        });
        const ACROSS: usize = 12;
        let gap = 4.0;
        let wide = ((ui.available_width() - gap * (ACROSS - 1) as f32) / ACROSS as f32).floor();
        let all: Vec<[f32; 3]> = DYES.into_iter().chain(NEON.map(|n| n.1)).collect();
        for (row, colours) in all.chunks(ACROSS).enumerate() {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (i, c) in colours.iter().enumerate() {
                    let (rect, r) = ui.allocate_exact_size(Vec2::splat(wide), Sense::click());
                    let p = ui.painter();
                    let on = own.dye[which] == Some(*c);
                    p.rect_filled(rect.shrink(1.0), 6.0, shown(*c, 1.0));
                    if on || r.hovered() || r.has_focus() {
                        let line = egui::Stroke::new(2.0, if on { PINK } else { crate::PALE });
                        p.rect_stroke(rect, 7.0, line, egui::StrokeKind::Inside);
                    }
                    let k = row * ACROSS + i;
                    let bright = k.checked_sub(DYES.len()).map(|k| NEON[k].0);
                    let r = r.on_hover_text(bright.unwrap_or("Click to dye it"));
                    r.widget_info(|| {
                        let name = format!("{title} {k}");
                        egui::WidgetInfo::selected(egui::WidgetType::ColorButton, true, on, name)
                    });
                    self.name(format!("{id} {k}"), r.rect);
                    if r.clicked() {
                        self.change(own.name(), |p| p.dye[which] = Some(*c));
                    }
                }
            });
        }
    }

    /// A dial of the cut; with the name of the piece if that is not clear.
    pub(crate) fn cut(&mut self, ui: &mut Ui, own: &Own, d: &CutDial, of: Option<&str>) {
        let v = own.get(d.name);
        let title = of.map_or_else(
            || d.title.to_owned(),
            |n| format!("{}: {}", words(n), d.title),
        );
        let look = Dial {
            title: &title,
            ends: d.ends,
            range: [-1.0, 1.0],
            value: v,
            said: format!("{:.0}", v * 100.0),
            moved: v != 0.0,
        };
        let salt = (own.name(), d.name);
        let (rect, turned) = ui.push_id(salt, |ui| dial(ui, &look)).inner;
        self.name(format!("cut {} {}", own.name(), d.name), rect);
        let Some(turned) = turned else {
            return;
        };
        let was = self.draft.clone();
        if let Some(p) = self.draft.wear.get_mut(own.name()) {
            p.set(d.name, if let Turned::To(v) = turned { v } else { 0.0 });
        }
        if self.draft == was {
            return;
        }
        if ui.input(|i| i.pointer.any_down()) {
            self.before.get_or_insert(was);
        } else {
            let before = self.before.take().unwrap_or(was);
            self.history.record(before, &self.draft);
        }
    }

    /// Small pieces of cloth to cut it from.
    fn cloths(&mut self, ui: &mut Ui, own: &Own, close: bool) {
        ui.horizontal(|ui| {
            heading(ui, "Cloth");
            let r = chip(ui, own.cloth.is_none(), "Its own");
            self.name("cloth own", r.rect);
            if r.clicked() {
                self.change(own.name(), |p| p.cloth = None);
            }
        });
        let tint = own.colours()[0];
        let all: Vec<_> = CLOTH_KINDS.iter().filter(|k| k.close || !close).collect();
        for row in all.chunks(4) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                let wide = ((ui.available_width() - 21.0) / 4.0).floor();
                for k in row {
                    let on = own.cloth == Some(k.name);
                    let face = self.bolt(ui, format!("cloth {}", k.name), || {
                        // White cloth, coloured on the screen: thread by thread.
                        let dye = [0.78; 3];
                        let mut p = Own::new("t-shirt")?;
                        (p.cloth, p.dye[0]) = (Some(k.name), Some(dye));
                        match p.finished() {
                            Finished::Sewn(g) => Some(swatch(&g, 0.026, 72)),
                            _ => None,
                        }
                    });
                    let size = vec2(wide, wide * 0.62 + 26.0);
                    let r = card(ui, size, on, &words(k.name), &face.tinted(tint));
                    self.name(format!("cloth {}", k.name), r.rect);
                    if r.clicked() {
                        self.change(own.name(), |p| p.cloth = Some(k.name));
                    }
                }
            });
        }
    }

    fn prints(&mut self, ui: &mut Ui, own: &Own) {
        ui.horizontal(|ui| {
            heading(ui, "Print");
            let r = chip(ui, own.print.is_none(), "Its own");
            self.name("print own", r.rect);
            if r.clicked() {
                self.change(own.name(), |p| p.print = None);
            }
        });
        let colours = own.colours();
        for row in PRINTS.chunks(4) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                let wide = ((ui.available_width() - 21.0) / 4.0).floor();
                for name in row {
                    let on = own.print == Some(name);
                    let key = format!("print {name} {colours:?}");
                    let face = self.bolt(ui, key, || {
                        let mut p = Own::new("t-shirt")?;
                        p.cloth = Some("poplin");
                        p.print = Some(name);
                        p.dye = colours.map(Some);
                        match p.finished() {
                            Finished::Sewn(g) => Some(swatch(&g, 0.24, 72)),
                            _ => None,
                        }
                    });
                    let size = vec2(wide, wide * 0.62 + 26.0);
                    let r = card(ui, size, on, &words(name), &face);
                    self.name(format!("print {name}"), r.rect);
                    if r.clicked() {
                        self.change(own.name(), |p| p.print = Some(name));
                    }
                }
            });
        }
    }

    /// A square of cloth as a picture, drawn the first time it is seen.
    fn bolt(
        &mut self,
        ui: &Ui,
        key: String,
        weave: impl FnOnce() -> Option<Vec<u8>>,
    ) -> Face<'static> {
        // Prints have a picture for every pair of colours; the oldest go.
        if self.bolts.len() > 80 {
            self.bolts.retain(|k, _| k.starts_with("cloth"));
        }
        if !self.bolts.contains_key(&key)
            && let Some(rgb) = weave()
        {
            let n = (rgb.len() / 3).isqrt();
            let image = egui::ColorImage::from_rgb([n, n], &rgb);
            let t = ui
                .ctx()
                .load_texture(&key, image, egui::TextureOptions::LINEAR);
            self.bolts.insert(key.clone(), t);
        }
        let uv = Rect::from_min_max(pos2(0.0, 0.19), pos2(1.0, 0.81));
        self.bolts
            .get(&key)
            .map_or(Face::Waiting(""), |t| Face::Picture(t.id(), uv))
    }
}

fn patterned(p: foreplay_people::closet::Print) -> bool {
    p != foreplay_people::closet::Print::Plain
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_outfit_is_cached_in_once_lock() {
        let a = every_outfit();
        let b = every_outfit();
        assert!(!a.is_empty());
        assert!(std::ptr::eq(a.as_ptr(), b.as_ptr()));
        assert_eq!(a.len(), b.len());
    }

    #[test]
    fn every_outfit_and_piece_has_a_picture_and_a_name_of_its_own() {
        let (outfits, pieces) = (every_outfit(), every_piece().collect::<Vec<_>>());
        for o in outfits {
            assert_eq!(outfits.iter().filter(|p| p.name == o.name).count(), 1);
            assert!(!o.wear.is_empty(), "{}", o.name);
        }
        fn missing<'a>(sheet: &str, wanted: &[&'a str]) -> Vec<&'a str> {
            let have: HashSet<&str> = sheet.lines().collect();
            wanted
                .iter()
                .copied()
                .filter(|n| !have.contains(n))
                .collect()
        }
        let outfit_names: Vec<&str> = outfits.iter().map(|o| o.name.as_str()).collect();
        let piece_names: Vec<&str> = pieces.iter().map(Own::name).collect();
        let missing_outfits = missing(include_str!("../assets/outfit.txt"), &outfit_names);
        assert!(
            missing_outfits.is_empty(),
            "outfit.txt is missing pictures for: {missing_outfits:?} (run cards -- DIR outfit)"
        );
        let missing_pieces = missing(include_str!("../assets/piece.txt"), &piece_names);
        assert!(
            missing_pieces.is_empty(),
            "piece.txt is missing pictures for: {missing_pieces:?} (run cards -- DIR piece)"
        );
        for (r, _) in Rack::ALL {
            assert!(pieces.iter().any(|p| Rack::of(p) == r), "{r:?} is empty");
        }
    }
}
