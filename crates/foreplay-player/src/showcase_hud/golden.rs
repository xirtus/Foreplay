// SPDX-License-Identifier: MPL-2.0
//! High-contrast keyboard HUD. The two scrims stay on the screen edges.
//! All geometry is vector artwork at the physical swapchain scale.
use super::{Game, Hud, LabView, Session, ledger};
use egui::{
    Color32 as Color, FontData, FontDefinitions, FontFamily, FontId, Mesh, Rect, Shape, Stroke,
    vec2,
};
use std::f32::consts::PI;

const IVORY: Color = Color::from_rgb(255, 252, 242);
const GOLD: Color = Color::from_rgb(255, 211, 133);
const MINT: Color = Color::from_rgb(145, 227, 216);
const GRAY: Color = Color::from_rgb(211, 221, 229);
const INK: Color = Color::from_rgb(17, 24, 33);
const SUNSET: Color = Color::from_rgb(255, 160, 114);

fn dark(alpha: u8) -> Color {
    Color::from_rgba_unmultiplied(3, 9, 18, alpha)
}
fn white(alpha: u8) -> Color {
    Color::from_white_alpha(alpha)
}
fn body(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Coast".into()))
}
fn title(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Coast Display".into()))
}
fn mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Coast Figures".into()))
}

pub(crate) fn fonts(ctx: &egui::Context) {
    let mut f = FontDefinitions::default();
    let files: [(&str, &[u8]); 3] = [
        (
            "Coast",
            include_bytes!("../../assets/geist/Geist-Medium.ttf"),
        ),
        (
            "Coast Display",
            include_bytes!("../../assets/geist/Geist-SemiBold.ttf"),
        ),
        (
            "Coast Figures",
            include_bytes!("../../assets/geist/GeistMono-Medium.ttf"),
        ),
    ];
    for (name, data) in files {
        f.font_data
            .insert(name.into(), FontData::from_static(data).into());
        let mut keys = f.families[&FontFamily::Proportional].clone();
        keys.insert(0, name.into());
        f.families.insert(FontFamily::Name(name.into()), keys);
    }
    ctx.set_fonts(f);
}

fn index(game: Game) -> usize {
    Game::ALL.iter().position(|g| *g == game).unwrap()
}

impl Hud<'_> {
    // Corner colours in clockwise order, beginning at the upper left.
    fn fade(&self, x: f32, y: f32, w: f32, h: f32, colors: [Color; 4]) {
        let mut mesh = Mesh::default();
        for ((dx, dy), color) in [(0., 0.), (w, 0.), (w, h), (0., h)].into_iter().zip(colors) {
            mesh.colored_vertex(self.point(x + dx, y + dy), color);
        }
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(0, 2, 3);
        self.painter.add(Shape::mesh(mesh));
    }
    fn stroke(&self, a: [f32; 2], b: [f32; 2], weight: f32, color: Color) {
        self.painter.line_segment(
            [self.point(a[0], a[1]), self.point(b[0], b[1])],
            Stroke::new(weight * self.scale, color),
        );
    }
    fn gem(&self, x: f32, y: f32, r: f32, c: Color) {
        self.painter.add(Shape::convex_polygon(
            [[x - r, y], [x, y - r * 1.28], [x + r, y], [x, y + r * 1.28]]
                .map(|p| self.point(p[0], p[1]))
                .to_vec(),
            c,
            Stroke::NONE,
        ));
    }
    fn mark(&self, x: f32, y: f32, r: f32) {
        let point = |angle: f32, rad: f32| [x + r * angle.cos() * rad, y - r * angle.sin() * rad];
        for i in 0..13 {
            let a = (i as f32 + 1.) * PI / 14.;
            self.stroke(
                point(a, 0.63),
                point(a, if i % 2 == 0 { 0.94 } else { 0.82 }),
                1.55,
                GOLD,
            );
        }
        let arc = (0..25)
            .map(|i| {
                let [px, py] = point(i as f32 * PI / 24., 0.44);
                self.point(px, py)
            })
            .collect();
        self.painter
            .add(Shape::line(arc, Stroke::new(2. * self.scale, GOLD)));
        for (a, b, v) in [(-1., 1., 0.), (-0.71, 0.73, 0.23), (-0.38, 0.42, 0.46)] {
            self.stroke([x + r * a, y + r * v], [x + r * b, y + r * v], 1.75, GOLD);
        }
        self.gem(x, y + r * 0.75, r * 0.09, GOLD);
    }
    fn trial_icon(&self, x: f32, y: f32, r: f32, game: Game, c: Color) {
        let point = |dx: f32, dy: f32| [x + r * dx, y + r * dy];
        let line = |a, b| self.stroke(a, b, 1.7, c);
        let ring = |dx, dy, s: f32| {
            self.painter.circle_stroke(
                self.point(x + r * dx, y + r * dy),
                r * s * self.scale,
                Stroke::new(1.45 * self.scale, c),
            )
        };
        match game {
            Game::Adventure => {
                self.gem(x, y, r * 0.51, c);
                for side in [-1., 1.] {
                    line(point(0., 0.92), point(side * 0.84, 0.41));
                    line(point(side * 0.84, 0.41), point(side * 0.94, -0.36));
                }
            }
            Game::Driving => {
                ring(0., 0., 0.87);
                line(point(-0.79, -0.15), point(0.79, -0.15));
                line(point(0., 0.), point(0., 0.8));
                self.gem(x, y, 2.6, c);
            }
            Game::Skating => {
                line(point(-0.8, 0.), point(0.8, 0.));
                for side in [-1., 1.] {
                    line(point(side * 0.8, 0.), point(side * 1.09, -0.37));
                    ring(side * 0.56, 0.39, 0.157);
                }
            }
            Game::Flying => {
                line(point(0., -1.), point(0., 0.88));
                for side in [-1., 1.] {
                    line(point(0., -0.39), point(side * 0.97, 0.17));
                    line(point(0., 0.65), point(side * 0.43, 0.89));
                }
            }
            Game::Hyper => {
                self.gem(x, y - r * 0.56, r * 0.24, c);
                line(point(-0.51, -0.14), point(0.51, -0.14));
                for side in [-1., 1.] {
                    line(point(side * 0.27, -0.09), point(side * 0.48, 0.86));
                    line(point(side * 0.51, -0.55), point(side, -0.78));
                }
                line(point(-0.62, 0.88), point(0.62, 0.88));
            }
        }
    }
    fn key(&self, x: f32, y: f32, width: f32, text: &str, accent: bool) {
        let fg = if accent { INK } else { IVORY };
        let rect = Rect::from_center_size(
            self.point(x + width * 0.5, y),
            vec2(width, 22.) * self.scale,
        );
        self.painter
            .rect_filled(rect, 4. * self.scale, if accent { GOLD } else { white(29) });
        if !accent {
            self.painter.rect_stroke(
                rect,
                4. * self.scale,
                Stroke::new(0.85 * self.scale, white(108)),
                egui::StrokeKind::Inside,
            );
        }
        self.painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            text,
            title(12.5 * self.scale),
            fg,
        );
    }
    fn bindings(&self, x: f32, y: f32, available: f32, legend: &str) {
        let chunks = legend
            .split('|')
            .flat_map(|s| s.split("  "))
            .filter_map(|s| s.trim().split_once(' '));
        let mut lines = Vec::with_capacity(6);
        let mut extent = 0.;
        for (key, label) in chunks {
            let kw = (key.chars().count() as f32 * 8.6 + 13.).max(23.);
            let font = body(14. * self.scale);
            let tw = self
                .painter
                .layout_no_wrap(label.into(), font, IVORY)
                .size()
                .x
                / self.scale;
            let width = kw + 7. + tw;
            lines.push((key, label, kw, width));
            extent += width + 19.;
        }
        let k = (available / (extent - 19.).max(1.)).min(1.);
        let mini = Hud {
            painter: self.painter,
            scale: self.scale * k,
            origin: self.point(x, y),
        };
        let mut at = 0.;
        for (key, label, kw, width) in lines {
            mini.key(at, 0., kw, key, false);
            mini.line(at + kw + 7., 0., width - kw - 5., label, body(14.), IVORY);
            at += width + 19.;
        }
    }
    fn gauge(&self, x: f32, y: f32, w: f32, bar: (&str, f32), accent: Color) {
        let (label, value) = bar;
        let value = value.clamp(0., 1.);
        let track = w - 84.;
        self.line(x, y, 77., &label.to_uppercase(), mono(13.), IVORY);
        let start = x + 84.;
        self.block(start, y - 2.5, track, 5., 1., white(58));
        if value > 0. {
            let lower = accent.gamma_multiply(0.72);
            self.fade(
                start,
                y - 2.5,
                track * value,
                5.,
                [lower, accent, accent, lower],
            );
            self.block(start + track * value - 1.5, y - 4., 2., 8., 0., IVORY);
        }
        for k in 1..5 {
            self.block(
                start + track * k as f32 / 5.,
                y - 2.5,
                1.5,
                5.,
                0.,
                dark(167),
            );
        }
    }
    fn routes(&self, x: f32, y: f32, game: Game) {
        let mut left = x;
        for (i, (label, width)) in [
            ("RPG", 84.),
            ("Drive", 93.),
            ("Skate", 98.),
            ("Fly", 74.),
            ("Beacon", 101.),
        ]
        .into_iter()
        .enumerate()
        {
            let active = index(game) == i;
            self.key(left, y, 23., &(i + 1).to_string(), active);
            self.line(
                left + 31.,
                y,
                width - 33.,
                label,
                title(15.),
                if active { GOLD } else { IVORY },
            );
            left += width;
        }
    }
    fn status(&self, x: f32, y: f32, width: f32, s: &str) {
        let words = s.split("  ").map(str::trim).filter(|s| !s.is_empty());
        let mut full = 0.;
        let mut labels = Vec::with_capacity(7);
        for (i, label) in words.enumerate() {
            let font = if i == 0 {
                title(22. * self.scale)
            } else {
                body(17. * self.scale)
            };
            let color = if i == 0 { GOLD } else { IVORY };
            let galley = self.painter.layout_no_wrap(label.into(), font, color);
            let len = galley.size().x / self.scale;
            labels.push((label, len, color));
            full += len + 33.;
        }
        let shrink = (width / (full - 33.).max(1.)).min(1.);
        let mut at = x;
        for (i, (label, len, color)) in labels.into_iter().enumerate() {
            if i > 0 {
                self.stroke(
                    [at - 16. * shrink, y - 7.],
                    [at - 16. * shrink, y + 7.],
                    1.,
                    white(103),
                );
            }
            let font = if i == 0 {
                title(22. * shrink)
            } else {
                body(17. * shrink)
            };
            self.line(at, y, (len + 1.) * shrink, label, font, color);
            at += (len + 33.) * shrink;
        }
    }
}

fn layout(ui: &egui::Ui) -> (Hud<'_>, f32, f32) {
    let r = ui.max_rect();
    let scale = (r.width() / 650.).min(r.height() / 492.).min(1.);
    (
        Hud {
            painter: ui.painter(),
            origin: r.min,
            scale,
        },
        r.width() / scale,
        r.height() / scale,
    )
}

pub(crate) fn paint(ui: &mut egui::Ui, session: &Session, view: &LabView, paused: bool) {
    let (h, w, height) = layout(ui);
    let game = session.game();
    let hyper = game == Game::Hyper;
    if let Some(rows) = session.journal().filter(|r| !r.is_empty()) {
        h.journal(w, height, &rows, session.announcement(), true);
        return;
    }
    let narrow = w < 1035.;
    let m = if narrow { 22. } else { 38. };
    let right = w - m;
    let title_width = if narrow {
        w - 3. * m - 65. - if hyper { 202. } else { 0. }
    } else {
        if hyper { 294. } else { w - 593. }
    };
    let cap = if narrow { 175. } else { 154. };
    // Horizontally feather the sunlit centre of the top edge.
    h.fade(0., 0., w, cap, [dark(210), dark(204), dark(0), dark(0)]);
    h.fade(
        0.,
        0.,
        w * 0.57,
        cap,
        [dark(123), dark(0), dark(0), dark(52)],
    );
    h.fade(
        0.,
        cap,
        w * 0.57,
        35.,
        [dark(52), dark(0), dark(0), dark(0)],
    );
    let n = index(game);
    h.mark(m + 22., 58., 23.);
    h.line(
        m + 62.,
        30.,
        title_width,
        &format!("C O A S T A L   /   T R I A L   0{}", n + 1),
        mono(12.),
        GOLD,
    );
    h.line(m + 60., 64., title_width, game.title(), title(35.), IVORY);
    h.gem(m + 5., 108., 4.5, GOLD);
    h.line(
        m + 21.,
        108.,
        w - 2. * m - if narrow { 28. } else { 295. },
        &view.objective,
        body(17.),
        IVORY,
    );
    h.routes(
        if narrow { m } else { right - 450. },
        if narrow { 149. } else { 42. },
        game,
    );
    if hyper {
        let (x, width) = if narrow {
            (right - 96., 165.)
        } else {
            ((right - 450. + m + 357.) * 0.5, (w - 897.).clamp(93., 280.))
        };
        h.compass(
            x,
            59.,
            width,
            view.forward.x.atan2(-view.forward.z),
            session.bearing(),
        );
    }
    if !paused && !view.completed && !view.failed {
        let tight = narrow && height < 555.;
        h.toast(
            if tight { right - 148. } else { m },
            if tight {
                149.
            } else if narrow {
                185.
            } else {
                144.
            },
            if tight { 148. } else { w - 2. * m - 235. },
            session.announcement(),
        );
    }
    let ticks = session.elapsed_ticks();
    let timer = format!(
        "{:02}:{:02}.{:02}",
        ticks / 7200,
        ticks / 120 % 60,
        ticks % 120 * 100 / 120
    );
    let mode = if session.is_replay() {
        "REPLAY"
    } else {
        "MANUAL"
    };
    let footer = if narrow { 193. } else { 174. };
    h.fade(
        0.,
        height - footer - 30.,
        w,
        footer + 30.,
        [dark(0), dark(0), dark(248), dark(248)],
    );
    h.fade(
        0.,
        height - footer,
        w,
        footer,
        [dark(0), dark(0), dark(139), dark(139)],
    );
    let t = if narrow { height - 142. } else { 81. };
    let led = if session.is_replay() { GOLD } else { MINT };
    h.painter
        .circle_filled(h.point(right - 179., t), 3.3 * h.scale, led);
    h.line(right - 167., t, 62., mode, mono(13.), led);
    h.line(right - 95., t, 95., &timer, mono(18.), IVORY);
    let y = height - if narrow { 143. } else { 119. };
    let gw = if narrow { 192. } else { 270. };
    let sw = w - 2. * m - if narrow { 213. } else { gw + 46. };
    h.status(m, y, sw, &view.status);
    for (i, bar) in view.bars.iter().enumerate() {
        let x = if narrow {
            m + i as f32 * (gw + 35.)
        } else {
            right - gw
        };
        let y = if narrow {
            height - 108.
        } else {
            y - 14. + i as f32 * 28.
        };
        h.gauge(x, y, gw, *bar, [GOLD, MINT][i]);
    }
    let footer_line = height - if narrow { 87. } else { 83. };
    h.stroke([m, footer_line], [right, footer_line], 1., white(66));
    let local = if hyper {
        ledger::ACTIONS
    } else {
        game.controls()
    };
    let global = match (hyper, paused) {
        (true, true) => "Tab Trials  P Resume  F1 HUD  Esc Exit",
        (true, false) => "Tab Trials  P Pause  F1 HUD  Esc Exit",
        (false, true) => "Tab Trials  P Resume  H HUD  Esc Exit",
        (false, false) => "Tab Trials  P Pause  H HUD  Esc Exit",
    };
    if narrow {
        h.bindings(right - 178., height - 108., 178., "F5 Save  F9 Load");
        h.bindings(m, footer_line + 26., w - 2. * m, local);
        h.bindings(
            m,
            height - 24.,
            w - 2. * m,
            if hyper {
                if paused {
                    "I Pack  J Journal  K Skills  H Chart  P Resume  Tab Trials  F1 HUD  Esc Exit"
                } else {
                    "I Pack  J Journal  K Skills  H Chart  P Pause  Tab Trials  F1 HUD  Esc Exit"
                }
            } else {
                global
            },
        );
    } else {
        h.bindings(m, footer_line + 26., w - 2. * m - 390., local);
        h.bindings(right - 352., footer_line + 26., 352., global);
        h.bindings(
            m,
            height - 22.,
            w - 2. * m - 230.,
            if hyper {
                "I Pack  J Journal  K Skills  H Chart  Z Sprint  C Jump  N Mount  V View  X Class"
            } else {
                "R Retry  T Replay  M Style  U Audio"
            },
        );
        h.bindings(right - 187., height - 22., 187., "F5 Save  F9 Load");
    }
    let banner = if view.completed {
        Some(("Trial complete", GOLD))
    } else if view.failed {
        Some(("Run ended", SUNSET))
    } else if paused {
        Some(("Paused", IVORY))
    } else {
        None
    };
    if let Some((label, accent)) = banner {
        let y = if paused {
            height * 0.46
        } else {
            (height * 0.29).max(if narrow { 216. } else { 165. })
        };
        let x = w * 0.5;
        if paused {
            h.block(
                x - 285.,
                y + 47.,
                570.,
                if hyper { 76. } else { 42. },
                6.,
                dark(222),
            );
            h.bindings(
                x - 242.,
                y + 68.,
                490.,
                "F5/B Save  F9/L Load  M Style  U Audio",
            );
            if hyper {
                h.bindings(x - 265., y + 101., 530., ledger::EXTRAS);
            }
        }
        h.fade(
            x - 303.,
            y - 53.,
            303.,
            106.,
            [dark(0), dark(212), dark(212), dark(0)],
        );
        h.fade(
            x,
            y - 53.,
            303.,
            106.,
            [dark(212), dark(0), dark(0), dark(212)],
        );
        h.gem(x, y - 45., 5.5, accent);
        for sign in [-1., 1.] {
            h.stroke(
                [x + sign * 17., y - 45.],
                [x + sign * 100., y - 45.],
                1.,
                accent,
            );
        }
        h.painter.text(
            h.point(x, y - 11.),
            egui::Align2::CENTER_CENTER,
            label,
            title(31. * h.scale),
            accent,
        );
        h.bindings(x - 135., y + 24., 280., "R Retry  T Replay  Tab Trials");
    }
}

pub(crate) fn routes(ui: &mut egui::Ui, game: Game, moan: bool, taxi: bool, muted: bool) {
    let (h, w, height) = layout(ui);
    let compact = w < 950. || height < 600.;
    let m = if compact { 30. } else { 61. };
    let i = index(game);

    let desc = [
        "Recover two seeds and awaken the moonwell.",
        "Thread the gates on a rain-slick coastal road.",
        "Link a grind and a kickflip over the sea.",
        "Take off, bank through the rings and touch down.",
        "Meet the guild and rekindle the lighthouse.",
    ];
    let panel = (w * 0.62).max(602.).min(w);
    h.fade(
        0.,
        0.,
        panel,
        height,
        [dark(250), dark(0), dark(0), dark(250)],
    );
    h.fade(
        0.,
        0.,
        w,
        height * 0.24,
        [dark(113), dark(82), dark(0), dark(0)],
    );
    h.fade(
        0.,
        height * 0.70,
        w,
        height * 0.30,
        [dark(0), dark(0), dark(211), dark(211)],
    );
    let top = if compact { 38. } else { 59. };
    h.mark(m + 20., top, 21.);
    h.line(
        m + 57.,
        top,
        281.,
        "F O R E P L A Y      /      T R I A L S",
        mono(14.),
        GOLD,
    );
    h.line(
        w - m - 148.,
        top,
        148.,
        if moan {
            "M O A N   S T Y L E"
        } else {
            "G O L D E N   S T O C K"
        },
        mono(12.),
        IVORY,
    );
    let step = ((height - top - 260.) / 5.).clamp(40., 62.);
    let y = height - if compact { 81. } else { 106. };
    let k = (step / 58.).clamp(0.73, 1.);
    let start = (y - top - 5. * step - 99. * k) * 0.5 + top + 69. * k + step * 0.5;
    let left = m + 2.;
    h.line(
        m,
        start - step * 0.5 - 78. * k,
        462.,
        "Coastal Trials",
        title(52. * k),
        IVORY,
    );
    h.line(
        m + 2.,
        start - step * 0.5 - 33. * k,
        457.,
        desc[i],
        body(17. * k),
        GRAY,
    );
    let accent = if moan { MINT } else { GOLD };
    for (j, g) in Game::ALL.iter().enumerate() {
        let a = i == j;
        let ty = start + j as f32 * step;
        let lane = step - 6.;
        let span = if compact { 340. } else { 408. };
        let shade = if a {
            if moan {
                Color::from_rgb(29, 91, 92)
            } else {
                Color::from_rgb(89, 67, 37)
            }
        } else {
            dark(135)
        };
        h.fade(
            left,
            ty - lane * 0.5,
            span,
            lane,
            [shade, dark(19), dark(19), shade],
        );
        if a {
            h.block(left, ty - lane * 0.5, 3., lane, 1., accent);
            h.gem(left + span - 30., ty, 4.6, accent);
        }
        let c = if a { accent } else { GRAY };
        h.key(left + 14., ty, 24., &(j + 1).to_string(), a);
        h.trial_icon(left + 66., ty, 13. * k, *g, c);
        h.line(
            left + 96.,
            ty,
            span - 150.,
            g.title(),
            title(22. * k),
            if a { IVORY } else { GRAY },
        );
    }
    h.key(m, y, 59., "Enter", true);
    h.line(m + 71., y, 66., "Play", title(18.), IVORY);
    h.bindings(
        m + 147.,
        y,
        w - m * 2. - 147.,
        "T Watch replay  1–5 Select trial",
    );
    h.stroke([m, height - 52.], [w - m, height - 52.], 1., white(60));
    h.bindings(
        w - m - 112.,
        height - 27.,
        112.,
        if muted { "U Unmute" } else { "U Mute" },
    );
    h.bindings(
        m,
        height - 27.,
        w - 2. * m - 125.,
        if game == Game::Driving && !moan {
            if taxi {
                "Tab Back  M Moan style  V Caimán  Esc Exit"
            } else {
                "Tab Back  M Moan style  V Skylane taxi  Esc Exit"
            }
        } else if moan {
            "Tab Back  M Golden style  Esc Exit"
        } else {
            "Tab Back  M Moan style  Esc Exit"
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readable_on_deck_widescreen_and_tall_windows() {
        let ctx = egui::Context::default();
        fonts(&ctx);
        for sz in [
            vec2(1280., 720.),
            vec2(1280., 800.),
            vec2(1050., 492.),
            vec2(900., 650.),
            vec2(390., 844.),
            vec2(640., 360.),
        ] {
            let rect = Rect::from_min_size(egui::Pos2::ZERO, sz);
            for game in Game::ALL {
                let session = Session::new(game, true).unwrap();
                let mut snapshot = session.view();
                for state in ["choose", "race", "paused", "failed", "success"] {
                    snapshot.completed = state == "success";
                    snapshot.failed = state == "failed";
                    let frame = ctx.run_ui(
                        egui::RawInput {
                            screen_rect: Some(rect),
                            ..Default::default()
                        },
                        |ui| {
                            if state == "choose" {
                                routes(ui, game, false, false, false);
                            } else {
                                paint(ui, &session, &snapshot, state == "paused");
                            }
                        },
                    );
                    let mut lines = Vec::new();
                    for command in &frame.shapes {
                        let Shape::Text(t) = &command.shape else {
                            continue;
                        };
                        let text = t.galley.text();
                        let b = Rect::from_min_size(t.pos, t.galley.size());
                        assert!(
                            rect.expand(1.).contains_rect(b),
                            "{sz:?} {state} {text}: {b:?}"
                        );
                        if state == "race" {
                            let centre = Rect::from_center_size(
                                rect.center(),
                                vec2(sz.x * 0.46, sz.y * 0.26),
                            );
                            assert!(!b.intersects(centre), "{sz:?} {text} blocks centre {b:?}");
                        }
                        for (name, old) in &lines {
                            assert!(
                                !b.shrink(0.51).intersects(*old),
                                "{sz:?} {state} {text} ({b:?}) overlaps {name} ({old:?})"
                            );
                        }
                        lines.push((text, b));
                    }
                    let has = |s: &str| lines.iter().any(|(t, _)| *t == s);
                    assert!(has(game.title()) && has("Tab") && has("Esc"));
                    if state == "choose" {
                        assert!(has("Enter") && has("M") && has("T") && has("5"));
                        assert_eq!(has("V"), game == Game::Driving);
                    } else {
                        assert!(has(&snapshot.objective) && has("P") && has("H") && has("REPLAY"));
                        assert!(has("F5") && has("F9"));
                        if game == Game::Hyper {
                            assert!(has("F1") && has("J") && has("K") && has("I"));
                        }
                        if state == "paused" {
                            assert!(has("Paused") && has("Resume"));
                        }
                    }
                }
            }
        }
    }
}
