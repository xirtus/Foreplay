// SPDX-License-Identifier: MPL-2.0
//! Optional Wayfarer extension for local journeys. The mounted project has
//! vocabulary but no populated class/spell definitions. The rules and art
//! here belong to the separate Foreplay example, never to the port scorecard.
use super::*;
use egui::{Color32 as Ink, Pos2, Stroke, Vec2};
use foreplay_player::hyper_play::wayfarer::WayfarerView as Info;

const PAPER: Ink = Ink::from_rgb(251, 246, 222);
const DIM: Ink = Ink::from_rgb(171, 194, 197);
const GOLD: Ink = Ink::from_rgb(253, 207, 127);
const NIGHT: Ink = Ink::from_rgb(9, 21, 30);
const COLORS: [Ink; 4] = [
    Ink::from_rgb(121, 222, 246),
    Ink::from_rgb(255, 203, 126),
    Ink::from_rgb(146, 232, 180),
    Ink::from_rgb(255, 164, 171),
];

#[derive(Default)]
pub(super) struct Book {
    paths: bool,
    pub(super) pending: Option<u8>,
}

fn font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Coast".into()))
}
fn display(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Coast Display".into()))
}
fn figures(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Coast Figures".into()))
}
fn shade(base: Ink, c: Ink, w: f32) -> Ink {
    Ink::from_rgb(
        egui::lerp(base.r() as f32..=c.r() as f32, w) as u8,
        egui::lerp(base.g() as f32..=c.g() as f32, w) as u8,
        egui::lerp(base.b() as f32..=c.b() as f32, w) as u8,
    )
}

/// Draw the seven seals in local coordinates. Size and stroke weight follow
/// the same scale as the cards and the small in-world strip.
fn seal(p: &egui::Painter, at: Pos2, size: f32, ink: Ink, symbol: usize) {
    let pos = |x, y| at + vec2(x, y) * size;
    let peso = (size * 0.064).clamp(1.4, 3.);
    let pen = Stroke::new(peso, ink);
    let path = |pts: &[[f32; 2]]| {
        p.add(egui::Shape::line(
            pts.iter().map(|[x, y]| pos(*x, *y)).collect(),
            pen,
        ));
    };
    let star = |x, y, r| {
        let u = pos(x, y);
        p.add(egui::Shape::convex_polygon(
            [vec2(0., -1.), vec2(0.65, 0.), Vec2::Y, vec2(-0.65, 0.)]
                .map(|v| u + v * r * size)
                .to_vec(),
            ink,
            Stroke::NONE,
        ));
    };
    match symbol {
        0 => {
            // wind
            for i in -1..=1 {
                let y = i as f32 * 0.38;
                let x = if i == 0 { 0.64 } else { 0.31 };
                path(&[
                    [-0.8, y],
                    [x, y],
                    [x + 0.14, y - 0.10],
                    [x + 0.12, y - 0.25],
                    [x - 0.04, y - 0.30],
                    [x - 0.13, y - 0.21],
                ]);
            }
        }
        1 => {
            path(&[
                [0., -0.91],
                [0.73, -0.53],
                [0.59, 0.35],
                [0., 0.91],
                [-0.59, 0.35],
                [-0.73, -0.53],
                [0., -0.91],
            ]);
            star(0., -0.06, 0.47);
        }
        2 => {
            path(&[
                [0., 0.84],
                [0., -0.17],
                [-0.43, -0.69],
                [-0.78, -0.75],
                [-0.67, -0.24],
                [0., 0.20],
                [0.41, -0.30],
                [0.83, -0.38],
                [0.69, 0.16],
                [0., 0.57],
            ]);
            star(0.23, -0.73, 0.18);
        }
        3 => {
            star(-0.10, 0., 0.87);
            star(0.53, -0.52, 0.29);
            star(0.59, 0.33, 0.17);
        }
        4 => {
            p.circle_stroke(pos(0., -0.25), 0.45 * size, pen);
            for i in 0..2 {
                let y = 0.32 + i as f32 * 0.31;
                path(&[
                    [-0.88, y],
                    [-0.45, y - 0.16],
                    [0., y],
                    [0.45, y - 0.16],
                    [0.88, y],
                ]);
            }
            star(0., -0.25, 0.22);
        }
        5 => {
            path(&[[-0.88, 0.54], [-0.17, -0.79], [0.55, 0.54], [-0.88, 0.54]]);
            path(&[[0., 0.54], [0.52, -0.29], [0.91, 0.54], [0.25, 0.54]]);
            star(0.55, -0.64, 0.18);
        }
        _ => {
            path(&[
                [0., -0.92],
                [0.55, 0.],
                [0., 0.92],
                [-0.55, 0.],
                [0., -0.92],
            ]);
            path(&[
                [-0.53, -0.48],
                [0.53, 0.48],
                [0.53, -0.48],
                [-0.53, 0.48],
                [-0.53, -0.48],
            ]);
            star(-0.81, 0., 0.16);
            star(0.81, 0., 0.16);
        }
    }
}

pub(super) fn badge(ui: &egui::Ui) {
    let at = ui.max_rect().left_bottom() + vec2(336., -69.);
    let p = ui.painter();
    p.circle_stroke(at, 22., Stroke::new(1.3, GOLD));
    seal(p, at, 15., GOLD, 6);
    p.text(
        at + vec2(37., -9.),
        Align2::LEFT_CENTER,
        "Wayfarer",
        display(25.),
        PAPER,
    );
    p.text(
        at + vec2(37., 16.),
        Align2::LEFT_CENTER,
        "SOLO     /     FOREPLAY",
        figures(13.),
        GOLD,
    );
}
pub(super) fn solo(ui: &egui::Ui) {
    let at = ui.max_rect().center();
    let p = ui.painter();
    p.text(
        at - vec2(0., 228.),
        Align2::CENTER_CENTER,
        "Wayfarer",
        display(46.),
        PAPER,
    );
    p.text(
        at + vec2(0., 218.),
        Align2::CENTER_CENTER,
        "Solo journey    ·    Separate save slots    ·    F10 opens your spellbook",
        font(18.),
        GOLD,
    );
}

impl Book {
    fn len(&self) -> usize {
        if self.paths { 3 } else { 4 }
    }
    fn card(&self, frame: Rect, i: usize) -> Rect {
        let stride = if self.paths { 326. } else { 274. };
        let x = (i as f32 + 0.5 - self.len() as f32 * 0.5) * stride;
        Rect::from_center_size(frame.center() + vec2(x, 23.), vec2(stride - 14., 360.))
    }
    pub(super) fn hit(&self, frame: Rect, pos: Pos2) -> Option<usize> {
        (0..self.len()).find(|&i| self.card(frame, i).contains(pos))
    }
    pub(super) fn paint(&self, ui: &egui::Ui, info: &Info<'_>, selection: usize) {
        let p = ui.painter();
        let frame = ui.max_rect();
        let at = frame.center();
        p.rect_filled(frame, 0., Ink::from_rgba_unmultiplied(4, 11, 20, 188));
        let title = if self.paths {
            "Choose your path"
        } else {
            "Spellbook"
        };
        p.text(
            at - vec2(0., 281.),
            Align2::CENTER_CENTER,
            "W A Y F A R E R",
            figures(17.),
            GOLD,
        );
        p.text(
            at - vec2(0., 235.),
            Align2::CENTER_CENTER,
            title,
            display(48.),
            PAPER,
        );
        let locked = info.spells.iter().any(|s| s.cooldown > 0);
        let lead = if self.paths {
            (if locked {
                "You can change paths once every spell has recharged."
            } else {
                "Each path gives you a lasting gift. All four spells are yours to use."
            })
            .to_owned()
        } else {
            format!(
                "{}     ·     {:.0} mana",
                info.classes[info.selected.unwrap_or(0)].name,
                info.mana
            )
        };
        p.text(
            at - vec2(0., 187.),
            Align2::CENTER_CENTER,
            lead,
            font(18.),
            PAPER,
        );
        for i in 0..self.len() {
            let selected = i == selection;
            let r = self
                .card(frame, i)
                .translate(vec2(0., if selected { -8. } else { 0. }));
            let mid = r.center_top();
            let (name, body, kind, foot, ready, ratio, symbol, c) = if self.paths {
                let s = &info.classes[i];
                let foot = if info.selected == Some(i) {
                    "Current path"
                } else if locked {
                    "Recharging"
                } else {
                    "Choose path"
                };
                (
                    s.name,
                    s.description,
                    s.passive.to_string(),
                    foot.to_owned(),
                    !locked,
                    1.,
                    4 + i,
                    COLORS[[0, 2, 1][i]],
                )
            } else {
                let s = &info.spells[i];
                let enough = info.mana >= s.cost as f32;
                let ready = s.cooldown == 0 && enough;
                let foot = if s.cooldown > 0 {
                    format!("Ready in {:.1} s", s.cooldown as f32 / 120.)
                } else if !enough {
                    "Need more mana".into()
                } else {
                    "Cast spell".into()
                };
                let meter = 1. - s.cooldown as f32 / f32::from(s.recharge.max(1));
                (
                    s.name,
                    s.description,
                    format!(
                        "{} mana    /    {:.1} s recharge",
                        s.cost,
                        s.recharge as f32 / 120.
                    ),
                    foot,
                    ready,
                    meter,
                    i,
                    COLORS[i],
                )
            };
            p.rect_filled(r.translate(vec2(0., 6.)), 10., Ink::from_black_alpha(86));
            p.rect_filled(
                r,
                10.,
                shade(NIGHT, c, if selected { 0.105 } else { 0.033 }),
            );
            p.rect_stroke(
                r,
                10.,
                Stroke::new(
                    if selected { 2. } else { 1. },
                    if selected { c } else { shade(NIGHT, c, 0.24) },
                ),
                egui::StrokeKind::Inside,
            );
            p.text(
                r.min + vec2(18., 16.),
                Align2::LEFT_TOP,
                format!("0{}", i + 1),
                figures(15.),
                c,
            );
            let center = mid + vec2(0., 78.);
            for (rad, alpha) in [(55., 0.025), (47., 0.043), (40., 0.061)] {
                p.circle_filled(center, rad, c.gamma_multiply(alpha));
            }
            p.circle_stroke(center, 48., Stroke::new(1., shade(NIGHT, c, 0.40)));
            p.circle_stroke(center, 55., Stroke::new(1., shade(NIGHT, c, 0.18)));
            seal(p, center, 32., c, symbol);
            p.text(
                mid + vec2(0., 159.),
                Align2::CENTER_CENTER,
                name,
                display(28.),
                PAPER,
            );
            p.text(
                mid + vec2(0., 193.),
                Align2::CENTER_CENTER,
                kind,
                font(15.),
                c,
            );
            let mut job =
                egui::text::LayoutJob::simple(body.into(), font(16.), DIM, r.width() - 44.);
            job.halign = egui::Align::Center;
            p.galley(mid + vec2(0., 217.), p.layout_job(job), DIM);
            let button = Rect::from_center_size(mid + vec2(0., 318.), vec2(r.width() - 44., 42.));
            let highlight = ready && selected;
            p.rect_filled(
                button,
                5.,
                if highlight { c } else { shade(NIGHT, c, 0.09) },
            );
            p.text(
                button.center(),
                Align2::CENTER_CENTER,
                foot,
                font(17.),
                if highlight {
                    NIGHT
                } else if ready {
                    c
                } else {
                    DIM
                },
            );
            if ratio < 1. {
                let start = button.left_bottom();
                p.line_segment(
                    [start, start + vec2(button.width() * ratio, 0.)],
                    Stroke::new(2., c),
                );
            }
        }
        let alter = if info.selected.is_some() {
            if self.paths {
                "Tab    Spells        "
            } else {
                "Tab    Paths        "
            }
        } else {
            ""
        };
        p.text(
            at + vec2(0., 258.),
            Align2::CENTER_CENTER,
            format!("{alter}Arrows    Choose         Enter    Confirm         Esc    Return"),
            font(17.),
            PAPER,
        );
    }
}

pub(super) fn hud(ui: &egui::Ui, info: &Info<'_>) {
    let p = ui.painter();
    let rect = Rect::from_min_size(
        ui.max_rect().left_bottom() - vec2(-24., 128.),
        vec2(282., 110.),
    );
    p.rect_filled(rect, 8., Ink::from_rgba_unmultiplied(4, 16, 24, 217));
    p.text(
        rect.min + vec2(14., 20.),
        Align2::LEFT_CENTER,
        info.selected
            .map_or("Choose a path", |i| info.classes[i].name),
        font(16.),
        PAPER,
    );
    p.text(
        rect.right_top() + vec2(-14., 20.),
        Align2::RIGHT_CENTER,
        "F10   Spells",
        font(14.),
        GOLD,
    );
    for (i, s) in info.spells.iter().enumerate() {
        let at = rect.min + vec2(42. + 66. * i as f32, 58.);
        let c = if s.cooldown == 0 && info.mana >= s.cost as f32 || s.active > 0 {
            COLORS[i]
        } else {
            DIM
        };
        if s.active > 0 {
            p.circle_filled(at, 20., c.gamma_multiply(0.26));
        }
        seal(p, at, 15., c, i);
        let label = if s.active > 0 {
            format!("{:.1} s", s.active as f32 / 120.)
        } else if s.cooldown > 0 {
            format!("{:.1} s", s.cooldown as f32 / 120.)
        } else {
            s.name.into()
        };
        p.text(
            at + vec2(0., 31.),
            Align2::CENTER_CENTER,
            label,
            font(13.),
            c,
        );
        if s.active > 0 {
            p.line_segment(
                [
                    at + vec2(-24., 44.),
                    at + vec2(
                        -24. + 48. * f32::from(s.active) / f32::from(s.duration.max(1)),
                        44.,
                    ),
                ],
                Stroke::new(2., c),
            );
        }
    }
}

impl View {
    pub(super) fn open_book(&mut self, paths: bool) {
        let Some(info) = self.game.play.wayfarer() else {
            return;
        };
        let selected = info.selected;
        let last = info.last.unwrap_or(0);
        self.book.paths = paths || selected.is_none();
        self.notice = None;
        self.switch(Page::Wayfarer);
        self.selection = if self.book.paths {
            selected.unwrap_or(0)
        } else {
            last
        };
    }
    pub(super) fn pick_rune(&mut self, i: usize) {
        if i >= self.book.len() {
            return;
        }
        let slot = if self.book.paths { 10 } else { 13 };
        self.switch(Page::Game);
        self.book.pending = Some(slot + i as u8);
    }
    pub(super) fn book_input(&mut self, k: KeyCode) -> bool {
        use KeyCode::*;
        if self.page == Page::Game
            && matches!(k, F10 | Backquote)
            && self.game.play.walking()
            && !self.game.play.narrative_open()
            && !self.gestures.active()
            && !self.game.riding()
            && self.book.pending.is_none()
        {
            self.open_book(false);
            return true;
        }
        if self.page != Page::Wayfarer {
            return false;
        }
        let n = self.book.len();
        match k {
            Escape | F10 | Backquote | Backspace => self.back(),
            Enter | Space | NumpadEnter => self.pick_rune(self.selection),
            ArrowLeft | ArrowUp | KeyW | KeyA => self.selection = (self.selection + n - 1) % n,
            ArrowRight | ArrowDown | KeyS | KeyD => self.selection = (self.selection + 1) % n,
            Tab => self.open_book(!self.book.paths),
            _ => {
                if let Some(i) = [Digit1, Digit2, Digit3, Digit4]
                    .iter()
                    .position(|&v| v == k)
                {
                    self.pick_rune(i);
                }
            }
        }
        true
    }
}

pub(super) fn gallery(
    v: &mut View,
    mut snap: impl FnMut(&mut View, &str) -> Result<(), String>,
) -> Result<(), String> {
    use KeyCode::*;
    if v.page == Page::Intro {
        v.input(Enter, true)?;
        v.input(F2, true)?;
        if v.page != Page::Walks || v.selection != 0 {
            return Err("Missing Wayfarer walks".into());
        }
        v.input(ArrowUp, true)?;
        if v.selection + 1 != walks::count(true) {
            return Err("Wayfarer shelf wrap".into());
        }
        snap(v, "wayfarer-walks")?;
        v.input(Escape, true)?;
        if v.page != Page::Home || v.selection != 0 {
            return Err("Walk shelf return".into());
        }
        snap(v, "wayfarer")?;
        v.input(Enter, true)?;
        v.input(ArrowUp, true)?;
        if v.selection != 2 {
            return Err("Online journey offered".into());
        }
        v.input(ArrowDown, true)?;
        snap(v, "journeys")?;
        v.input(Enter, true)?;
    }
    if v.page != Page::Wayfarer || !v.book.paths {
        return Err("No class picker".into());
    }
    v.input(ArrowRight, true)?;
    snap(v, "paths")?;
    let pos = v
        .book
        .card(Rect::from_min_size(Pos2::ZERO, vec2(1280., 720.)), 1)
        .center();
    v.cursor([pos.x, pos.y], [1280, 720]);
    v.click(false, true)?;
    v.click(false, false)?;
    v.simulate(1. / 120.)?;
    if v.game.play.wayfarer().and_then(|i| i.selected) != Some(1) || v.page != Page::Game {
        return Err("Path input ignored".into());
    }
    v.input(F10, true)?;
    snap(v, "spells")?;
    v.input(Digit1, true)?;
    v.simulate(1. / 120.)?;
    for _ in 0..10 {
        v.simulate(0.05)?;
    }
    snap(v, "gale")?;
    for (key, serial, label) in [
        (Digit1, 1, "cooldown"),
        (Digit2, 2, "aegis"),
        (Digit3, 3, "spring"),
    ] {
        v.input(F10, true)?;
        v.input(key, true)?;
        v.simulate(1. / 120.)?;
        for _ in 0..5 {
            v.simulate(0.05)?;
        }
        let info = v.game.play.wayfarer().ok_or("Missing spellbook")?;
        if info.serial != serial || info.mana >= 100. || info.spells[0].active == 0 {
            return Err(format!("Cast failed {label}"));
        }
        snap(v, label)?;
    }
    v.input(F10, true)?;
    snap(v, "recharge")?;
    v.input(Tab, true)?;
    snap(v, "locked")?;
    v.input(Digit3, true)?;
    v.simulate(1. / 120.)?;
    if v.game.play.wayfarer().and_then(|i| i.selected) != Some(1) {
        return Err("Changed path before recharge".into());
    }
    let digest = v.game.digest();
    if v.game.verify_replay(&v.game.export_replay()?)?.digest() != digest {
        return Err("Wayfarer replay drift".into());
    }
    v.input(F5, true)?;
    let base = SaveSlot::in_directory(
        v.slots.local.as_ref().ok_or("Local saves")?,
        &format!("gds-{}", v.game.map),
    )
    .map_err(|e| e.to_string())?;
    if !base.candidates().map_err(|e| e.to_string())?.is_empty() {
        return Err("Changed base campaign slot".into());
    }
    for _ in 0..30 {
        v.simulate(0.1)?;
    }
    v.input(F9, true)?;
    if v.game.digest() != digest {
        return Err("Lost active spells on restore".into());
    }
    snap(v, "restored")?;
    for _ in 0..130 {
        v.simulate(0.1)?;
    }
    v.input(Backquote, true)?;
    v.input(Tab, true)?;
    v.input(Digit3, true)?;
    v.simulate(1. / 120.)?;
    if v.game.play.wayfarer().and_then(|i| i.selected) != Some(2) {
        return Err("Path locked after recharge".into());
    }
    snap(v, "renewed")
}

#[test]
fn cards_keep_pointer_and_key_order() {
    for paths in [true, false] {
        let book = Book {
            paths,
            ..Default::default()
        };
        for ext in [vec2(1280., 720.), vec2(1824., 720.), vec2(1280., 1280.)] {
            let r = Rect::from_min_size(Pos2::ZERO, ext);
            for i in 0..book.len() {
                let card = book.card(r, i);
                assert!(r.contains_rect(card));
                assert_eq!(book.hit(r, card.center()), Some(i));
                assert!((i + 1..book.len()).all(|j| !card.intersects(book.card(r, j))));
            }
        }
    }
}
