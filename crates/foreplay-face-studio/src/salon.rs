// SPDX-License-Identifier: GPL-3.0-only
//! Hair by hand: scissors, a brush that grows hair, a comb and dye, used on the
//! head in the picture.

use egui::{Color32, Pos2, Rect, Stroke, Ui, Vec2, vec2};
use foreplay_persona::face_studio::{HairTool, Picture};
use foreplay_persona::hair_edit::{MOST_TOUCHES, Touch, mirrored, touch};
use foreplay_persona::person_looks::HAIR_COLOURS;

use crate::FaceStudioPanel;

use crate::theme::{Face, MINT, PINK, card, chip, heading, hint, shown as colour_of};

/// What the mouse holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    Scissors,
    Grow,
    Shorten,
    Comb,
    Dye,
    /// Gives back what was changed there.
    Back,
}

impl Held {
    const ALL: [(Held, &'static str, &'static str); 6] = [
        (
            Held::Scissors,
            "Scissors",
            "Draw a line through the hair. It is cut off right there.",
        ),
        (
            Held::Grow,
            "Grow",
            "Brush over the hair to make it longer, a quarter with each stroke.",
        ),
        (
            Held::Shorten,
            "Trim",
            "Brush over the hair to make it a little shorter with each stroke.",
        ),
        (
            Held::Comb,
            "Comb",
            "Stroke the hair near the head the way it should lie.",
        ),
        (
            Held::Dye,
            "Dye",
            "Paint on the hair: whole strands, only the ends, or a stripe.",
        ),
        (
            Held::Back,
            "Undo spots",
            "Brush over a place to give back the hair it had.",
        ),
    ];
}

/// One press of the mouse, until it is let go.
struct Going {
    /// The picture it began on: hair that falls does not run from the scissors.
    picture: Picture,
    shown: Rect,
    /// Screen points per pixel of that picture.
    k: f32,
    last: Pos2,
    /// How many touches there were before.
    from: usize,
}

pub(crate) struct Salon {
    held: Held,
    /// Radius of the brush in screen points.
    size: f32,
    colour: [f32; 3],
    strong: f32,
    going: Option<Going>,
}

impl Default for Salon {
    fn default() -> Self {
        Self {
            held: Held::Scissors,
            size: 18.0,
            colour: [0.80, 0.03, 0.28],
            strong: 1.0,
            going: None,
        }
    }
}

impl FaceStudioPanel {
    pub(crate) fn salon_page(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            for (held, title, _) in Held::ALL {
                let r = chip(ui, self.salon.held == held, title);
                self.name(format!("tool {title}"), r.rect);
                if r.clicked() {
                    self.salon.held = held;
                }
            }
        });
        if let Some((.., help)) = Held::ALL.iter().find(|h| h.0 == self.salon.held) {
            hint(ui, *help);
        }
        let r = ui.add(
            egui::Slider::new(&mut self.salon.size, 6.0..=70.0)
                .show_value(false)
                .text("Size of the brush"),
        );
        self.name("brush size", r.rect);
        let r = ui.checkbox(&mut self.mirror, "Both sides together");
        self.name("both sides", r.rect);
        if self.salon.held == Held::Dye {
            self.dye_pots(ui);
        }
        let n = self.draft.face.looks.touches.len();
        if n == 0 {
            return;
        }
        ui.add_space(8.0);
        let r = ui.button("Give back all of it");
        self.name("hand all back", r.rect);
        if r.clicked() {
            self.edit(|d| d.face.looks.touches.clear());
        }
        if n >= MOST_TOUCHES {
            hint(ui, "That is as much work as one head of hair can hold.");
        }
    }

    fn dye_pots(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            heading(ui, "Dye");
            let [r, g, b] = self.salon.colour;
            let mut c = egui::ecolor::Rgba::from_rgb(r, g, b).into();
            let r = egui::color_picker::color_edit_button_srgba(
                ui,
                &mut c,
                egui::color_picker::Alpha::Opaque,
            );
            self.name("pot any", r.rect);
            if r.changed() {
                let v = egui::ecolor::Rgba::from(c);
                self.salon.colour = [v.r(), v.g(), v.b()];
            }
        });
        let wide = ((ui.available_width() - 54.0) / 10.0).floor();
        for row in HAIR_COLOURS.chunks(10) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for (name, c) in row {
                    let colour = colour_of(*c, 1.0);
                    let on = self.salon.colour == *c;
                    let r = card(ui, Vec2::splat(wide), on, "", &Face::Swatch(colour, colour))
                        .on_hover_text(*name);
                    self.name(format!("pot {name}"), r.rect);
                    if r.clicked() {
                        self.salon.colour = *c;
                    }
                }
            });
        }
        let r = ui.add(
            egui::Slider::new(&mut self.salon.strong, 0.1..=1.0)
                .show_value(false)
                .text("How strong"),
        );
        self.name("dye strong", r.rect);
    }

    /// Lets the mouse work on the hair in the picture. True while it does.
    pub(crate) fn hair_by_hand(
        &mut self,
        ui: &Ui,
        response: &egui::Response,
        picture: &Picture,
        shown: Rect,
        k: f32,
    ) -> bool {
        let size = self.salon.size;
        let Some(at) = response.interact_pointer_pos().or(response.hover_pos()) else {
            self.salon.going = None;
            return false;
        };
        let down = response.is_pointer_button_down_on();
        if !down {
            self.salon.going = None;
        }
        let began = down && ui.input(|i| i.pointer.any_pressed());
        let over = |p: Pos2| picture.hair_at(((p - shown.min) / k).into(), size / k);
        let going = self.salon.going.is_some();
        if !going && (!(began || !down) || !over(at)) {
            return false;
        }
        let ring = match self.salon.held {
            Held::Dye => colour_of(self.salon.colour, 1.0),
            Held::Back => Color32::WHITE,
            Held::Scissors => PINK,
            _ => MINT,
        };
        let paint = ui.painter_at(shown);
        paint.circle_stroke(at, size, Stroke::new(3.0, Color32::from_black_alpha(120)));
        paint.circle_stroke(at, size, Stroke::new(1.6, ring));
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        if began && !going {
            self.before.get_or_insert(self.draft.clone());
            self.salon.going = Some(Going {
                picture: picture.clone(),
                shown,
                k,
                last: at,
                from: self.draft.face.looks.touches.len(),
            });
            self.stroke(at, Vec2::ZERO);
        } else if let Some(g) = &self.salon.going {
            // The mouse may jump further than the brush is wide.
            let (from, by) = (g.last, at - g.last);
            let step = (size * 0.4).max(2.0);
            if by.length() >= step {
                let n = (by.length() / step).ceil() as usize;
                for i in 1..=n {
                    self.stroke(from + by * (i as f32 / n as f32), by);
                }
                if let Some(g) = &mut self.salon.going {
                    g.last = at;
                }
            }
        }
        down
    }

    /// The tool at one place of its way.
    fn stroke(&mut self, at: Pos2, by: Vec2) {
        let Some(g) = &self.salon.going else {
            return;
        };
        let tool = match self.salon.held {
            Held::Scissors | Held::Back => HairTool::Scissors,
            Held::Grow => HairTool::Grow(1.25),
            Held::Shorten => HairTool::Grow(0.85),
            Held::Comb => HairTool::Comb,
            Held::Dye => HairTool::Dye(self.salon.colour, self.salon.strong),
        };
        let at = ((at - g.shown.min) / g.k).into();
        let mut new = g.picture.brush(at, self.salon.size / g.k, by.into(), tool);
        // A comb that goes over the middle of the head can't go both ways.
        if self.mirror && self.salon.held != Held::Comb {
            let other: Vec<Touch> = new.iter().map(|t| mirrored(*t)).collect();
            new.extend(other);
        }
        let all = &mut self.draft.face.looks.touches;
        if self.salon.held == Held::Back {
            let near = |old: &Touch| new.iter().any(|t| t.at.distance(old.at) < t.reach);
            all.retain(|old| !near(old));
            return;
        }
        for t in new {
            touch(all, g.from, t);
        }
    }
}
