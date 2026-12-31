// SPDX-License-Identifier: GPL-3.0-only
//! What is on each page: pictures to pick from, then dials.

use egui::{Align2, Color32, FontId, Rect, Sense, Shape, Stroke, Ui, Vec2, pos2, vec2};
use foreplay_people::face_mix::FacePart;
use foreplay_people::{BODY_TYPES, Expression, FaceMuscles};
use foreplay_persona::aging::{AGE_PRESETS, AgeControls};
use foreplay_persona::face_cast::{
    CAST_SETS, CastMember, cast_member, is_caveman_pack, latest_cast_set,
};
use foreplay_persona::face_space::IrisColour;
use foreplay_persona::lid_shape::EyeShape;
use foreplay_persona::person_draft::{PersonDraft, can_mix};
use foreplay_persona::hair_edit::{Touch, Work};
use foreplay_persona::person_looks::{
    EYE_COLOURS, HAIR_COLOURS, LOOK_PRESETS, LookArea, hair_name, hair_styles,
};
use foreplay_persona::skin_shading::{chromophore_albedo, melanin_from_complexion};

use crate::FaceStudioPanel;
use crate::cards::{cell, shot};
use crate::chance;
use crate::knobs::{Area, Page, words};
use crate::theme::{
    DIM, Dial, Face, MINT, NIGHT, PALE, PINK, Turned, VIOLET, card, chip, dial, heading, hint,
    shown,
};

/// Which people are on the shelf.
#[derive(Debug, Default)]
pub(crate) struct People {
    on: Vec<Kind>,
    earlier: bool,
    /// The set to choose from, by name; the regular people if none.
    set: Option<&'static str>,
}

/// A word that says something about a person.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Women,
    Men,
    Fair,
    Medium,
    Deep,
    Young,
    Older,
    LightEyes,
    DarkEyes,
}

impl Kind {
    const ALL: [(Kind, &'static str); 9] = [
        (Kind::Women, "Women"),
        (Kind::Men, "Men"),
        (Kind::Fair, "Fair"),
        (Kind::Medium, "Medium"),
        (Kind::Deep, "Deep"),
        (Kind::Young, "Under 35"),
        (Kind::Older, "35 and up"),
        (Kind::LightEyes, "Light eyes"),
        (Kind::DarkEyes, "Dark eyes"),
    ];

    fn fits(self, c: &CastMember) -> bool {
        match self {
            Kind::Women => !c.man,
            Kind::Men => c.man,
            Kind::Fair => c.skin_tone < 0.3,
            Kind::Medium => (0.3..0.6).contains(&c.skin_tone),
            Kind::Deep => c.skin_tone >= 0.6,
            Kind::Young => c.groom.age < 35.0,
            Kind::Older => c.groom.age >= 35.0,
            Kind::LightEyes => matches!(c.iris, IrisColour::Blue | IrisColour::Green),
            Kind::DarkEyes => !Kind::LightEyes.fits(c),
        }
    }

    /// Words of one kind widen the choice, words of different kinds narrow it.
    fn about(self) -> u8 {
        match self {
            Kind::Women | Kind::Men => 0,
            Kind::Fair | Kind::Medium | Kind::Deep => 1,
            Kind::Young | Kind::Older => 2,
            Kind::LightEyes | Kind::DarkEyes => 3,
        }
    }
}

impl People {
    fn shows(&self, c: &CastMember) -> bool {
        self.on
            .iter()
            .all(|k| k.fits(c) || self.on.iter().any(|o| o.about() == k.about() && o.fits(c)))
    }
}

/// Nine people like the one there is.
#[derive(Debug)]
pub(crate) struct Surprise {
    far: f32,
    seed: u64,
    /// The person they were made from, and the nine.
    made: Option<(PersonDraft, f32, Vec<PersonDraft>)>,
}

impl Default for Surprise {
    fn default() -> Self {
        Self {
            far: 0.4,
            seed: 1,
            made: None,
        }
    }
}

/// The piece of a person's picture that shows a part of the face.
fn crop(part: FacePart) -> Rect {
    let (x, y, w, h) = match part {
        FacePart::Skull => (0.10, 0.16, 0.80, 0.44),
        FacePart::Brows => (0.20, 0.40, 0.60, 0.15),
        FacePart::Eyes => (0.20, 0.45, 0.60, 0.15),
        FacePart::Nose => (0.33, 0.50, 0.34, 0.23),
        FacePart::Cheeks => (0.20, 0.50, 0.60, 0.27),
        FacePart::Mouth => (0.30, 0.69, 0.40, 0.15),
        FacePart::Chin | FacePart::Jaw => (0.18, 0.66, 0.64, 0.30),
        FacePart::Ears => (0.08, 0.42, 0.36, 0.30),
    };
    Rect::from_min_size(pos2(x, y), vec2(w, h))
}

/// Part of a picture that is itself part of a texture.
fn within(all: Rect, part: Rect) -> Rect {
    let at = |p: egui::Pos2| all.min + p.to_vec2() * all.size();
    Rect::from_min_max(at(part.min), at(part.max))
}

impl FaceStudioPanel {
    pub(crate) fn open_page(&mut self, ui: &mut Ui) {
        let page = self.page;
        match page {
            Page::Pick => self.pick(ui),
            Page::Mix => self.mix(ui),
            Page::Surprise => self.surprise(ui),
            Page::Hair => self.haircuts(ui),
            Page::HairColour => self.hair_colours(ui),
            Page::HairHand => self.salon_page(ui),
            Page::Build => self.build(ui),
            Page::Expression => self.expressions(ui),
            Page::Alive => self.director(ui),
            Page::Teeth => self.presets(ui, LookArea::Teeth),
            Page::MakeUp => self.presets(ui, LookArea::MakeUp),
            Page::EyeColour => self.eye_colours(ui),
            Page::Age => self.ages(ui),
            Page::AgeSigns | Page::Habits => self.ages_too(ui),
            Page::Skin => self.tones(ui),
            Page::Outfits => self.outfits(ui),
            Page::Pieces => self.pieces(ui),
            Page::Tailor => self.tailor(ui),
            Page::Pattern => self.pattern(ui),
            Page::EyeShape => {
                heading(ui, "Outline");
                self.eye_outline(ui);
            }
            _ => {}
        }
        if !page.parts().is_empty() {
            self.take_from(ui, page.parts());
        }
        if !matches!(
            page,
            Page::Pick | Page::Mix | Page::Surprise | Page::Expression | Page::Alive
        ) && page.area() != Area::Clothes
        {
            let sides = page.knobs().0.iter().any(crate::knobs::Knob::sides);
            if sides && page != Page::EyeColour {
                let r = ui.checkbox(&mut self.mirror, "Both sides together");
                self.name("both sides", r.rect);
            }
            self.knobs(ui, page);
        }
        if page.area() != Area::People && page.area() != Area::Feelings {
            self.keeper(ui, page.area());
        }
    }

    /// Whether picking someone else leaves this area alone.
    fn keeper(&mut self, ui: &mut Ui, area: Area) {
        ui.add_space(6.0);
        let mut on = self.keep.contains(&area);
        let what = format!("{area:?}").to_lowercase();
        let r = ui
            .checkbox(
                &mut on,
                format!(
                    "Keep {} {what} when I pick or shuffle",
                    if matches!(area, Area::Eyes | Area::Clothes) {
                        "these"
                    } else {
                        "this"
                    }
                ),
            )
            .on_hover_text("A green dot marks what is kept.");
        self.name(format!("keep {area:?}"), r.rect);
        if on {
            self.keep.insert(area);
        } else {
            self.keep.remove(&area);
        }
    }

    /// Pictures `across` to a row. Returns the one clicked.
    pub(crate) fn grid(
        &mut self,
        ui: &mut Ui,
        kind: &str,
        names: &[(&str, String)],
        across: usize,
        shape: f32,
        part: Option<FacePart>,
        on: impl Fn(&str) -> bool,
    ) -> Option<String> {
        let gap = 7.0;
        let wide = ((ui.available_width() - gap * (across - 1) as f32) / across as f32).floor();
        let size = vec2(wide, (wide - 6.0) * shape + 26.0);
        let mut clicked = None;
        for row in names.chunks(across) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (name, title) in row {
                    let space = Rect::from_min_size(ui.cursor().min, size);
                    // Those out of sight need no picture yet.
                    let at = if ui.is_rect_visible(space) {
                        self.cards.as_mut().and_then(|c| c.get(kind, name))
                    } else {
                        None
                    };
                    let face = match at {
                        Some((id, uv)) => {
                            Face::Picture(id, part.map_or(uv, |p| within(uv, crop(p))))
                        }
                        None => Face::Waiting("drawing"),
                    };
                    let r = card(ui, size, on(name), title, &face);
                    self.name(format!("{kind} {name}"), r.rect);
                    if r.clicked() {
                        clicked = Some((*name).to_owned());
                    }
                }
            });
        }
        clicked
    }

    /// The people to choose from: the regular ones, or a set beside them.
    fn chosen(&self) -> (&'static str, &'static [CastMember]) {
        self.people
            .set
            .and_then(|name| CAST_SETS.iter().find(|s| s.0 == name).copied())
            .unwrap_or_else(latest_cast_set)
    }

    fn sets(&mut self, ui: &mut Ui) {
        let usual = latest_cast_set().0;
        let beside: Vec<&'static str> = CAST_SETS
            .iter()
            .map(|s| s.0)
            .filter(|s| *s != usual && !is_caveman_pack(s))
            .collect();
        if beside.is_empty() {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            for name in std::iter::once(usual).chain(beside) {
                let title = if name == usual {
                    "Faces".into()
                } else {
                    words(name)
                };
                let r = chip(ui, self.chosen().0 == name, &title);
                self.name(format!("set {name}"), r.rect);
                if r.clicked() {
                    self.people.set = Some(name);
                }
            }
        });
    }

    fn filters(&mut self, ui: &mut Ui) {
        self.sets(ui);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            for (k, title) in Kind::ALL {
                let on = self.people.on.contains(&k);
                let r = chip(ui, on, title);
                self.name(format!("only {title}"), r.rect);
                if r.clicked() {
                    if on {
                        self.people.on.retain(|o| *o != k);
                    } else {
                        self.people.on.push(k);
                    }
                }
            }
        });
    }

    fn pick(&mut self, ui: &mut Ui) {
        self.filters(ui);
        let mut sets = vec![self.chosen()];
        if self.people.earlier {
            sets.extend(
                CAST_SETS
                    .iter()
                    .rev()
                    .filter(|s| is_caveman_pack(s.0))
                    .copied(),
            );
        }
        let now = self.draft.face.cast;
        for (i, (set, people)) in sets.into_iter().enumerate() {
            let names: Vec<(&str, String)> = people
                .iter()
                .filter(|c| self.people.shows(c))
                .map(|c| (c.name, c.name.to_owned()))
                .collect();
            if i > 0 && !names.is_empty() {
                heading(
                    ui,
                    &if is_caveman_pack(set) {
                        format!("Caveman pack: {}", words(set))
                    } else {
                        words(set)
                    },
                );
            } else if names.is_empty() && i == 0 {
                hint(ui, "Nobody fits all of these words. Take one off.");
            }
            if let Some(who) = self.grid(ui, "person", &names, 3, 1.25, None, |n| n == now)
                && let Some(next) = PersonDraft::of(&who)
            {
                let next = chance::carried(&self.draft, &next, &self.keep);
                self.edit(|d| *d = next);
            }
        }
        let r = ui.checkbox(&mut self.people.earlier, "Earlier people too");
        self.name("earlier people", r.rect);
    }

    /// Up to five others round a pad: drag the dot towards those to be like.
    fn mix(&mut self, ui: &mut Ui) {
        if !can_mix(self.draft.face.member()) {
            hint(
                ui,
                format!(
                    "{} is from an earlier set, which cannot be mixed. Pick someone from the newest one.",
                    self.draft.face.cast
                ),
            );
            return;
        }
        hint(
            ui,
            "Drag the dot towards the people they should take after. Click pictures below to change who is on the ring.",
        );
        let wide = ui.available_width();
        let (area, r) = ui.allocate_exact_size(vec2(wide, wide * 0.92), Sense::click_and_drag());
        self.name("mix pad", area);
        let (c, ring) = (area.center(), wide * 0.33);
        let people = self.draft.face.mix.people.clone();
        let n = people.len().max(1) as f32;
        let place = |i: usize| {
            Vec2::angled((i as f32 / n) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2)
        };
        let p = ui.painter_at(area);
        for k in 1..=3 {
            p.circle_stroke(c, ring * k as f32 / 3.0, Stroke::new(1.0, VIOLET));
        }
        // Where the dot is: the shares, put back on the pad.
        let dot = people
            .iter()
            .enumerate()
            .fold(Vec2::ZERO, |a, (i, (_, w))| a + place(i) * *w);
        for (i, (_, w)) in people.iter().enumerate() {
            let at = c + place(i) * ring;
            p.line_segment(
                [c + dot * ring, at],
                Stroke::new(1.0 + 7.0 * w, PINK.gamma_multiply(0.25 + 0.6 * w)),
            );
        }
        let face = |s: &mut Self, name: &str, at: egui::Pos2, r: f32, line: Color32| {
            p.circle_filled(at, r, NIGHT);
            if let Some((id, uv)) = s.cards.as_mut().and_then(|c| c.get("person", name)) {
                let uv = within(uv, Rect::from_min_size(pos2(0.14, 0.24), vec2(0.72, 0.576)));
                let mut m = egui::Mesh::with_texture(id);
                m.vertices.push(egui::epaint::Vertex {
                    pos: at,
                    uv: uv.center(),
                    color: Color32::WHITE,
                });
                for k in 0..=40u32 {
                    let d = Vec2::angled(k as f32 / 40.0 * std::f32::consts::TAU);
                    m.vertices.push(egui::epaint::Vertex {
                        pos: at + d * r,
                        uv: uv.center() + d * uv.size() * 0.5,
                        color: Color32::WHITE,
                    });
                    if k > 0 {
                        m.add_triangle(0, k, k + 1);
                    }
                }
                p.add(Shape::mesh(m));
            }
            p.circle_stroke(at, r, Stroke::new(2.0, line));
        };
        face(self, self.draft.face.cast, c, 25.0, DIM);
        for (i, (who, w)) in people.iter().enumerate() {
            let at = c + place(i) * ring;
            face(self, who, at, 29.0, if *w > 0.05 { PINK } else { VIOLET });
            p.text(
                at + vec2(0.0, 39.0),
                Align2::CENTER_CENTER,
                format!("{who} {:.0}%", w * 100.0),
                FontId::proportional(12.0),
                PALE,
            );
        }
        p.circle_filled(c + dot * ring, 9.0, MINT);
        p.circle_stroke(c + dot * ring, 9.0, Stroke::new(2.0, NIGHT));
        if people.is_empty() {
            p.text(
                c + vec2(0.0, ring * 0.66),
                Align2::CENTER_CENTER,
                "Nobody on the ring yet",
                FontId::proportional(13.0),
                DIM,
            );
        } else if (r.dragged() || r.clicked())
            && let Some(m) = r.interact_pointer_pos()
        {
            let to = (m - c) / ring;
            let far = to.length().min(1.0);
            let near: Vec<f32> = (0..people.len())
                .map(|i| (1.6 - (to - place(i)).length()).max(0.0).powi(3))
                .collect();
            let sum: f32 = near.iter().sum::<f32>().max(1e-4);
            // One person is a straight line from here to them.
            let far = if people.len() == 1 {
                to.dot(place(0)).clamp(0.0, 1.0)
            } else {
                far
            };
            self.before.get_or_insert_with(|| self.draft.clone());
            for (p, w) in self.draft.face.mix.people.iter_mut().zip(&near) {
                p.1 = if far < 0.06 { 0.0 } else { far * w / sum };
            }
        }
        for (i, (who, w)) in people.iter().enumerate() {
            let d = Dial {
                title: who,
                ends: ["none", "all"],
                range: [0.0, 1.0],
                value: *w,
                said: format!("{:.0}%", w * 100.0),
                moved: *w > 0.0,
            };
            let (rect, turned) = ui.push_id(("mix", i), |ui| dial(ui, &d)).inner;
            self.name(format!("mix {who}"), rect);
            if let Some(t) = turned {
                let was = self.draft.clone();
                self.draft.face.mix.people[i].1 = if let Turned::To(v) = t { v } else { 0.0 };
                self.before.get_or_insert(was);
            }
        }
        self.filters(ui);
        let names: Vec<(&str, String)> = self
            .chosen()
            .1
            .iter()
            .filter(|c| self.people.shows(c) && c.name != self.draft.face.cast && can_mix(c))
            .map(|c| (c.name, c.name.to_owned()))
            .collect();
        if let Some(who) = self.grid(ui, "person", &names, 4, 1.25, None, |n| {
            people.iter().any(|p| p.0 == n)
        }) && let Some(c) = cast_member(&who)
        {
            if people.iter().any(|p| p.0 == c.name) {
                self.edit(|d| d.face.mix.people.retain(|p| p.0 != c.name));
            } else if people.len() < 5 {
                self.edit(|d| {
                    d.face
                        .mix
                        .people
                        .push((c.name, if people.is_empty() { 0.5 } else { 0.0 }))
                });
            } else {
                self.message = "Five is the most. Click one to take them off.".into();
            }
        }
    }

    fn surprise(&mut self, ui: &mut Ui) {
        hint(
            ui,
            "Nine new people like the one you have. Click one to go on from them. What you keep stays the same.",
        );
        let d = Dial {
            title: "How different",
            ends: ["a sibling", "anybody"],
            range: [0.0, 1.0],
            value: self.surprise.far,
            said: format!("{:.0}%", self.surprise.far * 100.0),
            moved: false,
        };
        let (rect, turned) = dial(ui, &d);
        self.name("dial how different", rect);
        match turned {
            Some(Turned::To(v)) => self.surprise.far = v,
            Some(Turned::Reset) => self.surprise.far = 0.4,
            None => {}
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            hint(ui, "Keep:");
            for a in [
                Area::Face,
                Area::Eyes,
                Area::Mouth,
                Area::Skin,
                Area::Hair,
                Area::Age,
            ] {
                let on = self.keep.contains(&a);
                let r = chip(ui, on, &format!("{a:?}"));
                self.name(format!("keep {a:?}"), r.rect);
                if r.clicked() && !self.keep.remove(&a) {
                    self.keep.insert(a);
                }
            }
        });
        let r = ui
            .vertical_centered_justified(|ui| {
                ui.button(egui::RichText::new("Nine new people").size(15.0))
            })
            .inner;
        self.name("nine", r.rect);
        let idle = !ui.input(|i| i.pointer.any_down());
        let stale = self
            .surprise
            .made
            .as_ref()
            .is_none_or(|(_, far, _)| (far - self.surprise.far).abs() > 1e-3);
        if r.clicked() || (stale && idle) {
            self.surprise.seed += 1;
            let from = self.surprise.seed * 9;
            let nine: Vec<PersonDraft> = (0..9)
                .map(|i| chance::like(&self.draft, from + i, self.surprise.far, &self.keep))
                .collect();
            if let Some(c) = &mut self.cards {
                c.forget("like ");
                for (i, p) in nine.iter().enumerate() {
                    c.ask(format!("like {from} {i}"), &p.face, shot("person"));
                }
            }
            self.surprise.made = Some((self.draft.clone(), self.surprise.far, nine));
        }
        let Some((_, _, nine)) = self.surprise.made.clone() else {
            return;
        };
        let from = self.surprise.seed * 9;
        let wide = ((ui.available_width() - 14.0) / 3.0).floor();
        for row in 0..3 {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                for i in row * 3..row * 3 + 3 {
                    let at = self
                        .cards
                        .as_ref()
                        .and_then(|c| c.found(&format!("like {from} {i}")));
                    let face =
                        at.map_or(Face::Waiting("drawing"), |(id, uv)| Face::Picture(id, uv));
                    let r = card(
                        ui,
                        vec2(wide, (wide - 6.0) * 1.25 + 6.0),
                        nine[i] == self.draft,
                        "",
                        &face,
                    );
                    self.name(format!("like {i}"), r.rect);
                    if r.clicked() {
                        let to = nine[i].clone();
                        self.edit(|d| *d = to);
                    }
                }
            });
        }
    }

    /// The part of the face that is open, as other people have it.
    fn take_from(&mut self, ui: &mut Ui, parts: &[FacePart]) {
        if !can_mix(self.draft.face.member()) {
            return;
        }
        let part = parts[0];
        let now = self.draft.face.mix.part(part);
        ui.horizontal(|ui| {
            heading(
                ui,
                &format!("Take {} from", self.page.title().to_lowercase()),
            );
            if now.is_some() {
                let r = ui.small_button("Their own");
                self.name("own part", r.rect);
                if r.clicked() {
                    self.edit(|d| parts.iter().for_each(|p| d.face.mix.set_part(*p, None)));
                }
            }
        });
        self.sets(ui);
        let names: Vec<&CastMember> = self
            .chosen()
            .1
            .iter()
            .filter(|c| c.name != self.draft.face.cast && can_mix(c))
            .collect();
        let area = crop(part);
        let [w, h] = cell("person");
        let shape = area.height() * h as f32 / (area.width() * w as f32);
        let high = 74.0;
        let size = vec2(high / shape.clamp(0.4, 1.3) + 6.0, high + 26.0);
        let mut taken = None;
        egui::ScrollArea::horizontal()
            .id_salt(("take", part))
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;
                    // Those of their own kind first.
                    let man = self.draft.face.member().man;
                    for c in names
                        .iter()
                        .filter(|c| c.man == man)
                        .chain(names.iter().filter(|c| c.man != man))
                    {
                        let space = Rect::from_min_size(ui.cursor().min, size);
                        let at = if ui.is_rect_visible(space) {
                            self.cards.as_mut().and_then(|k| k.get("person", c.name))
                        } else {
                            None
                        };
                        let face = at.map_or(Face::Waiting("drawing"), |(id, uv)| {
                            Face::Picture(id, within(uv, area))
                        });
                        let r = card(ui, size, now.is_some_and(|n| n.0 == c.name), c.name, &face);
                        self.name(format!("take {}", c.name), r.rect);
                        if r.clicked() {
                            taken = Some(c.name);
                        }
                    }
                });
                ui.add_space(8.0);
            });
        if let Some(who) = taken {
            let much = now.map_or(1.0, |n| n.1);
            self.edit(|d| {
                parts
                    .iter()
                    .for_each(|p| d.face.mix.set_part(*p, Some((who, much))))
            });
        }
        if let Some((who, much)) = now {
            let title = format!("How much of {who}");
            let d = Dial {
                title: &title,
                ends: ["none", "all"],
                range: [0.0, 1.0],
                value: much,
                said: format!("{:.0}%", much * 100.0),
                moved: true,
            };
            let (rect, turned) = dial(ui, &d);
            self.name("dial how much", rect);
            if let Some(t) = turned {
                let was = self.draft.clone();
                let v = if let Turned::To(v) = t {
                    v.max(0.01)
                } else {
                    1.0
                };
                parts
                    .iter()
                    .for_each(|p| self.draft.face.mix.set_part(*p, Some((who, v))));
                self.before.get_or_insert(was);
            }
        }
    }

    fn presets(&mut self, ui: &mut Ui, area: LookArea) {
        let all: Vec<_> = LOOK_PRESETS.iter().filter(|p| p.area == area).collect();
        if area == LookArea::Teeth {
            let names: Vec<(&str, String)> =
                all.iter().map(|p| (p.name, p.name.to_owned())).collect();
            let on = all
                .iter()
                .find(|p| p.is_on(&self.draft.face.looks))
                .map(|p| p.name);
            if let Some(name) = self.grid(ui, "teeth", &names, 2, 110.0 / 180.0, None, |n| {
                Some(n) == on
            }) && let Some(p) = all.iter().find(|p| p.name == name)
            {
                self.edit(|d| p.put_on(&mut d.face.looks));
            }
            let r = ui
                .button("Other crooked places")
                .on_hover_text("Which teeth stand out of line, when they are crooked.");
            self.name("other crooked", r.rect);
            if r.clicked() {
                self.edit(|d| d.face.looks.teeth_seed += 1);
            }
            return;
        }
        let names: Vec<(&str, String)> = all.iter().map(|p| (p.name, p.name.to_owned())).collect();
        let on = all
            .iter()
            .find(|p| p.is_on(&self.draft.face.looks))
            .map(|p| p.name);
        if let Some(name) = self.grid(ui, "make-up", &names, 4, 1.25, None, |n| Some(n) == on)
            && let Some(p) = all.iter().find(|p| p.name == name)
        {
            self.edit(|d| p.put_on(&mut d.face.looks));
        }
    }

    fn eye_colours(&mut self, ui: &mut Ui) {
        let own = self.draft.face.looks.eyes == [None; 2];
        ui.horizontal(|ui| {
            let r = chip(ui, own, "Their own");
            self.name("eyes own", r.rect);
            if r.clicked() {
                self.edit(|d| d.face.looks.eyes = [None; 2]);
            }
            let r = ui.checkbox(&mut self.mirror, "Both eyes the same");
            self.name("both eyes", r.rect);
            if let [Some(l), Some(r)] = self.draft.face.looks.eyes {
                hint(
                    ui,
                    if l == r {
                        l.name.to_owned()
                    } else {
                        format!("{}, {}", l.name, r.name.to_lowercase())
                    },
                );
            }
        });
        let sides: &[(usize, &str)] = if self.mirror {
            &[(2, "")]
        } else {
            &[(0, "Their left eye"), (1, "Their right eye")]
        };
        for (side, title) in sides {
            if !title.is_empty() {
                hint(ui, *title);
            }
            let wide = ((ui.available_width() - 35.0) / 6.0).floor();
            for row in EYE_COLOURS.chunks(6) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;
                    for c in row {
                        let on = self.draft.face.looks.eyes[side % 2] == Some(c);
                        let [inner, outer] = c.swatch().map(|v| shown(v.to_array(), 1.15));
                        let r = card(ui, vec2(wide, wide), on, "", &Face::Swatch(inner, outer))
                            .on_hover_text(c.name);
                        self.name(format!("eye {side} {}", c.name), r.rect);
                        if r.clicked() {
                            self.edit(|d| match side {
                                2 => d.face.looks.eyes = [Some(c); 2],
                                s => d.face.looks.eyes[*s] = Some(c),
                            });
                        }
                    }
                });
            }
        }
    }

    fn ages(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            for years in [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0] {
                let r = chip(
                    ui,
                    (self.draft.face.build.age_years - years).abs() < 0.5,
                    &format!("{years:.0}"),
                );
                self.name(format!("age {years:.0}"), r.rect);
                if r.clicked() {
                    self.edit(|d| d.face.build.age_years = years);
                }
            }
        });
        if self.draft.face.member().params().aging.is_some() {
            self.ways_to_age(ui);
        }
    }

    /// Ways to age, as chips.
    fn ways_to_age(&mut self, ui: &mut Ui) {
        heading(ui, "How they aged");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            for (name, changes) in &AGE_PRESETS {
                let way = (!changes.is_empty()).then_some(*name);
                let r = chip(ui, self.draft.face.aged == way, &words(name));
                self.name(format!("aged {name}"), r.rect);
                if r.clicked() {
                    self.edit(|d| {
                        d.face.aged = way;
                        d.face.aging = AgeControls::default();
                    });
                }
            }
        });
    }

    fn ages_too(&mut self, ui: &mut Ui) {
        if self.draft.face.member().params().aging.is_none() {
            hint(
                ui,
                "This person is from an earlier set and has plain wrinkles only. Pick someone from the newest one.",
            );
        } else {
            hint(ui, "These follow the age until you turn them.");
        }
    }

    fn tones(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            heading(ui, "Tone");
            let own = self.draft.face.looks.dial("skin_tone").is_none();
            let r = chip(ui, own, "Their own");
            self.name("tone own", r.rect);
            if r.clicked() {
                self.edit(|d| {
                    d.face.looks.set("skin_tone", None);
                });
            }
        });
        let wide = ((ui.available_width() - 42.0) / 7.0).floor();
        for row in 0..2 {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                for i in row * 7..row * 7 + 7 {
                    let tone = i as f32 / 13.0;
                    let on = self
                        .draft
                        .face
                        .looks
                        .dial("skin_tone")
                        .is_some_and(|t| (t - tone).abs() < 0.01);
                    let c = shown(
                        chromophore_albedo(melanin_from_complexion(tone), 0.05).to_array(),
                        1.0,
                    );
                    let r = card(ui, vec2(wide, wide), on, "", &Face::Swatch(c, c));
                    self.name(format!("tone {i}"), r.rect);
                    if r.clicked() {
                        self.edit(|d| {
                            d.face.looks.set("skin_tone", Some(tone));
                        });
                    }
                }
            });
        }
    }

    fn eye_outline(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            for (shape, title) in [
                (None, "Their own"),
                (Some(EyeShape::Almond), "Almond"),
                (Some(EyeShape::Level), "Level"),
                (Some(EyeShape::Round), "Round"),
            ] {
                let r = chip(ui, self.draft.face.looks.eye_shape == shape, title);
                self.name(format!("outline {title}"), r.rect);
                if r.clicked() {
                    self.edit(|d| d.face.looks.eye_shape = shape);
                }
            }
        });
    }

    fn haircuts(&mut self, ui: &mut Ui) {
        let own = self.draft.face.member().hair;
        let now = hair_name(self.draft.face.looks.hair.unwrap_or(own));
        let names: Vec<(&str, String)> = hair_styles()
            .map(|h| (hair_name(h), words(hair_name(h))))
            .collect();
        if let Some(name) = self.grid(ui, "hair", &names, 4, 1.25, None, |n| n == now) {
            let style = hair_styles().find(|h| hair_name(*h) == name);
            self.edit(|d| {
                d.face.looks.hair = style.filter(|s| *s != own);
                // A new haircut starts uncut; only the dye stays.
                let dye = |t: &Touch| matches!(t.work, Work::Dye(..));
                d.face.looks.touches.retain(dye);
            });
        }
    }

    fn hair_colours(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let r = chip(ui, self.draft.face.looks.hair_colour.is_none(), "Their own");
            self.name("hair colour own", r.rect);
            if r.clicked() {
                self.edit(|d| d.face.looks.hair_colour = None);
            }
        });
        let wide = ((ui.available_width() - 42.0) / 7.0).floor();
        for row in HAIR_COLOURS.chunks(7) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                for (name, c) in row {
                    let on = self.draft.face.looks.hair_colour == Some(*c);
                    let colour = shown(*c, 1.0);
                    let r = card(ui, vec2(wide, wide), on, "", &Face::Swatch(colour, colour))
                        .on_hover_text(*name);
                    self.name(format!("hair colour {name}"), r.rect);
                    if r.clicked() {
                        self.edit(|d| d.face.looks.hair_colour = Some(*c));
                    }
                }
            });
        }
        // Any other colour.
        let was = self
            .draft
            .face
            .looks
            .hair_colour
            .unwrap_or(self.draft.face.member().hair_colour);
        let mut c = egui::ecolor::Rgba::from_rgb(was[0], was[1], was[2]).into();
        ui.horizontal(|ui| {
            let r = egui::color_picker::color_edit_button_srgba(
                ui,
                &mut c,
                egui::color_picker::Alpha::Opaque,
            );
            self.name("hair colour any", r.rect);
            hint(ui, "Any colour");
            if r.changed() {
                let v = egui::ecolor::Rgba::from(c);
                let before = self.draft.clone();
                self.draft.face.looks.hair_colour = Some([v.r(), v.g(), v.b()]);
                self.before.get_or_insert(before);
            }
        });
    }

    fn build(&mut self, ui: &mut Ui) {
        if let Some((b, _)) = &self.body {
            let f = b.facts;
            hint(
                ui,
                format!(
                    "{:.0} cm, {:.0} kg. Chest {:.0}, waist {:.0}, hips {:.0} cm.",
                    f.height_m * 100.0,
                    f.mass_kg,
                    f.chest,
                    f.waist,
                    f.hips
                ),
            );
        }
        self.knobs(ui, Page::Build);
        ui.horizontal(|ui| {
            heading(ui, "Builds");
            let r = chip(ui, self.draft.body.build.is_none(), "Their own");
            self.name("build own", r.rect);
            if r.clicked() {
                self.edit(|d| (d.body.build, d.body.toward) = (None, None));
            }
        });
        let man = self.draft.face.member().man;
        let mut names: Vec<_> = BODY_TYPES.iter().collect();
        names.sort_by_key(|b| (b.sex > 0.5) != man);
        let names: Vec<(&str, String)> =
            names.into_iter().map(|b| (b.name, words(b.name))).collect();
        let now = self.draft.body.build;
        if let Some(name) = self.grid(ui, "build", &names, 4, 2.0, None, |n| Some(n) == now) {
            let b = BODY_TYPES.iter().find(|b| b.name == name).map(|b| b.name);
            self.edit(|d| (d.body.build, d.body.height_m, d.body.mass_kg) = (b, None, None));
        }
        // On the way to another one.
        let toward = self.draft.body.toward;
        ui.horizontal(|ui| {
            ui.label("Mix in");
            let mut to = toward.map(|t| t.0);
            let r = egui::ComboBox::from_id_salt("persona build toward")
                .selected_text(to.map_or("nobody".into(), words))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut to, None, "nobody");
                    for (n, title) in &names {
                        ui.selectable_value(&mut to, Some(*n), title);
                    }
                });
            self.name("build toward", r.response.rect);
            if to != toward.map(|t| t.0) {
                self.edit(|d| {
                    d.body.toward = to
                        .and_then(|n| BODY_TYPES.iter().find(|b| b.name == n))
                        .map(|b| (b.name, 0.5))
                });
            }
        });
        if let Some((n, much)) = self.draft.body.toward {
            let title = format!("How much {}", words(n));
            let d = Dial {
                title: &title,
                ends: ["none", "all"],
                range: [0.0, 1.0],
                value: much,
                said: format!("{:.0}%", much * 100.0),
                moved: true,
            };
            let (rect, turned) = dial(ui, &d);
            self.name("dial toward", rect);
            if let Some(t) = turned {
                let was = self.draft.clone();
                self.draft.body.toward = Some((n, if let Turned::To(v) = t { v } else { 0.5 }));
                self.before.get_or_insert(was);
            }
        }
    }

    fn expressions(&mut self, ui: &mut Ui) {
        let set = |e: Expression, much: f32| FaceMuscles::default().lerp(&e.muscles(), much);
        let on = Expression::ALL
            .into_iter()
            .find(|e| set(*e, self.amount) == self.muscles);
        let names: Vec<(&str, String)> = Expression::ALL
            .into_iter()
            .map(|e| (e.name(), words(e.name())))
            .collect();
        if let Some(name) = self.grid(ui, "feeling", &names, 4, 1.25, None, |n| {
            on.is_some_and(|e| e.name() == n)
        }) && let Some(e) = Expression::ALL.into_iter().find(|e| e.name() == name)
        {
            self.muscles = set(e, self.amount);
        }
        let d = Dial {
            title: "Strength",
            ends: ["a hint", "full"],
            range: [0.1, 1.0],
            value: self.amount,
            said: format!("{:.0}%", self.amount * 100.0),
            moved: false,
        };
        let (rect, turned) = dial(ui, &d);
        self.name("dial strength", rect);
        if let Some(t) = turned {
            self.amount = if let Turned::To(v) = t { v } else { 1.0 };
            if let Some(e) = on {
                self.muscles = set(e, self.amount);
            }
        }
        hint(
            ui,
            "“Every muscle” above has a dial for each one. An expression is for looking: it is not saved with the person.",
        );
    }
}
