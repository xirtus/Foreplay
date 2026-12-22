// SPDX-License-Identifier: MPL-2.0
//! Menu composition over the live 3D level, with a Foreplay wordmark.
//! Hit rectangles come from the same pass.
use super::*;

pub(crate) fn fade(p: &egui::Painter, bounds: Rect, horizontal: bool, near: u8, far: u8) {
    let tint = |a| Color::from_rgba_unmultiplied(3, 10, 18, a);
    let a = tint(near);
    let b = tint(far);
    let mut mesh = egui::Mesh::default();
    let colors = if horizontal {
        [a, b, b, a]
    } else {
        [b, b, a, a]
    };
    for (point, ink) in [
        bounds.left_top(),
        bounds.right_top(),
        bounds.right_bottom(),
        bounds.left_bottom(),
    ]
    .into_iter()
    .zip(colors)
    {
        mesh.colored_vertex(point, ink);
    }
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    p.add(egui::Shape::mesh(mesh));
}
fn font(name: &str, sz: f32) -> FontId {
    FontId::new(sz, egui::FontFamily::Name(name.into()))
}
pub(super) fn wordmark(
    p: &egui::Painter,
    at: Pos2,
    alignment: Align2,
    size: f32,
    profile: foreplay_player::asset_profile::AssetProfile,
) {
    let heading = match profile {
        foreplay_player::asset_profile::AssetProfile::Fernbank => "Fernbank",
        foreplay_player::asset_profile::AssetProfile::Hyper => "Oxide",
    };
    let title = p.text(at, alignment, heading, font("Coast Display", size), LIGHT);
    let y = title.bottom() + size * 0.15;
    let from = egui::pos2(title.left(), y);
    p.line_segment(
        [from, from + vec2(title.width(), 0.)],
        egui::Stroke::new(1., GOLD.gamma_multiply(0.6)),
    );
    p.text(
        from + vec2(0., size * 0.19),
        Align2::LEFT_TOP,
        "FOREPLAY",
        font("Coast Figures", (size * 0.23).min(18.)),
        GOLD,
    );
}
impl Widgets {
    pub(crate) fn version(
        &self,
        ui: &egui::Ui,
        version: &foreplay_player::hyper::identity::Version,
        menu: bool,
        scenic: bool,
    ) {
        let c = Canvas::new(ui, &self.art);
        let [x, y, width, height] = version.panels[usize::from(menu)];
        if scenic {
            let at = c.rect.right_bottom()
                - if menu {
                    vec2(235., 49.)
                } else {
                    vec2(50., 44.)
                };
            c.painter.text(
                at,
                Align2::RIGHT_CENTER,
                format!("{}  v{}", version.stage, version.number).trim(),
                font("Coast Figures", 14.),
                LIGHT,
            );
        } else {
            // Mirrors WBP_Release_Stage_Text in WBP_Startup and WBP_MainMenu_Main.
            let content = Rect::from_min_size(
                c.rect.right_bottom() + vec2(x - width, y - height) * c.scale,
                vec2(width, height) * c.scale,
            );
            let line = format!("{}   v: {}", version.stage, version.number);
            c.line(content, line.trim(), 20., LIGHT, Align2::CENTER_CENTER);
        }
    }
    pub(crate) fn title_screen(&mut self, ui: &egui::Ui, seconds: f32) {
        self.hits.clear();
        self.tabs.clear();
        let c = Canvas::new(ui, &self.art);
        let p = c.painter;
        let at = c.rect.center();
        c.fill(c.rect, Color::from_black_alpha(47));
        fade(p, c.rect, false, 237, 0);
        wordmark(
            p,
            at - vec2(0., 32.),
            Align2::CENTER_CENTER,
            92.,
            self.profile,
        );
        let pos = c.rect.center_bottom() - vec2(0., 96.);
        let ink = GOLD.gamma_multiply(0.9 + 0.1 * (seconds * 2.7).cos());
        let text = p.text(
            pos,
            Align2::CENTER_CENTER,
            &self.spec.prompt,
            font("Coast", 17.),
            ink,
        );
        for a in [-1., 1.] {
            let tip = pos + vec2(a * (text.width() * 0.5 + 20.), 0.);
            p.line_segment(
                [tip, tip + vec2(50. * a, 0.)],
                egui::Stroke::new(1., ink.gamma_multiply(0.7)),
            );
        }
    }

    pub(crate) fn title_menu(&mut self, ui: &egui::Ui, selection: usize, place: &str) {
        self.hits.clear();
        self.tabs.clear();
        let c = Canvas::new(ui, &self.art);
        let p = c.painter;
        let rect = c.rect;
        let start = rect.left_center() + vec2(60., -250.);
        // A narrow strip behind the choices leaves the focal point free.
        fade(
            p,
            Rect::from_min_size(rect.min, vec2(736., rect.height())),
            true,
            252,
            0,
        );
        fade(
            p,
            Rect::from_min_size(rect.min, vec2(498., rect.height())),
            true,
            200,
            0,
        );
        fade(
            p,
            Rect::from_min_max(rect.left_bottom() - vec2(0., 168.), rect.right_bottom()),
            false,
            211,
            0,
        );
        wordmark(p, start, Align2::LEFT_TOP, 74., self.profile);
        for (i, button) in self.spec.buttons.iter().enumerate() {
            let selected = i == selection;
            let row =
                Rect::from_min_size(start + vec2(-13., 177. + 58. * i as f32), vec2(305., 50.));
            let at = row.left_center();
            let color = if selected { GOLD } else { LIGHT };
            if selected {
                p.rect_filled(row, 5., Color::from_rgba_unmultiplied(224, 170, 86, 42));
                p.rect_filled(
                    Rect::from_min_size(row.min, vec2(3., row.height())),
                    1.,
                    GOLD,
                );
                let tip = row.right_center() - vec2(23., 0.);
                for y in [-5., 5.] {
                    p.line_segment([tip - vec2(5., y), tip], egui::Stroke::new(1.7, GOLD));
                }
            }
            p.text(
                at + vec2(20., 0.),
                Align2::LEFT_CENTER,
                &button.label,
                font(if selected { "Coast Display" } else { "Coast" }, 22.),
                color,
            );
            self.hits.push(row);
        }
        let pos = rect.right_bottom() - vec2(50., 49.);
        p.text(
            pos - vec2(0., 27.),
            Align2::RIGHT_CENTER,
            place,
            font("Coast", 22.),
            LIGHT,
        );
        p.text(
            pos,
            Align2::RIGHT_CENTER,
            "F8     ISLAND VIEWS",
            font("Coast Figures", 14.),
            GOLD,
        );
    }
}
