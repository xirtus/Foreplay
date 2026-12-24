// SPDX-License-Identifier: MPL-2.0
//! Local survey pings. Mirrors IM_Ping's Z tap/hold, DT_RadialMenuPings and
//! AC_PC_PingSystem's screen trace, relative marker and player visibility.
use super::*;
use bevy_math::Vec2;
use egui::{Align2, Color32 as C, FontId, Rect, Stroke, vec2};
const HOLD: u32 = 24;
const LIFE: u32 = 600;
const INK: C = C::from_rgb(12, 26, 34);
const GOLD: C = C::from_rgb(255, 202, 108);
const SEA: C = C::from_rgb(94, 230, 218);
const WARM: C = C::from_rgb(251, 243, 219);
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Mark {
    pub tick: u32,
    pub point: Vec3,
    pub kind: u8,
    pub attached: bool,
}
impl Mark {
    pub fn fresh(self, tick: u32) -> bool {
        tick.checked_sub(self.tick).is_some_and(|age| age < LIFE)
    }
    fn position(self, game: &Campaign) -> Option<Vec3> {
        if !self.fresh(game.tick) {
            return None;
        }
        if self.attached {
            game.ping_focus()
        } else {
            Some(self.point)
        }
    }
}
#[derive(Default)]
pub(super) struct Survey {
    camera: Option<(Mat4, Vec3, Vec3)>,
    down: Option<u32>,
    drag: Vec2,
    local: Option<Mark>,
    miss: Option<u32>,
}
fn direction(i: usize) -> egui::Vec2 {
    let (s, c) = (i as f32 * std::f32::consts::TAU / 5.).sin_cos();
    vec2(s, -c)
}
fn sector(delta: Vec2) -> Option<usize> {
    if !delta.is_finite() || delta.length_squared() < 15. * 15. {
        return None;
    }
    let angle = delta.x.atan2(-delta.y);
    Some(((angle * 5. / std::f32::consts::TAU).round() as i32).rem_euclid(5) as usize)
}
type Visible = (Vec3, String, bool);
impl Link {
    pub(crate) fn ping_camera(&mut self, clip: Mat4, eye: Vec3, look: Vec3) {
        self.pins.camera =
            (clip.is_finite() && eye.is_finite() && look.is_finite()).then_some((clip, eye, look));
    }
    pub(crate) fn pinging(&self) -> bool {
        self.pins.down.is_some()
    }
    pub(crate) fn ping_cancel(&mut self) {
        self.pins.down = None;
        self.pins.drag = Vec2::ZERO;
    }
    pub(crate) fn ping_clear(&mut self) {
        self.pins = Survey::default();
        if let Some(r) = &mut self.room {
            r.clear_mark()
        }
    }
    pub(crate) fn ping_mouse(&mut self, delta: [f32; 2]) -> bool {
        if !self.pinging() {
            return false;
        }
        let v = Vec2::from_array(delta);
        if v.is_finite() {
            self.pins.drag = (self.pins.drag + v.clamp(Vec2::splat(-280.), Vec2::splat(280.)))
                .clamp_length_max(145.)
        }
        true
    }
    pub(crate) fn ping_key(&mut self, game: &Campaign, down: bool) {
        if down {
            if !self.pinging() && game.ping_labels().is_some() {
                self.pins.drag = Vec2::ZERO;
                self.pins.down = Some(game.tick);
            }
            return;
        }
        let Some(start) = self.pins.down.take() else {
            return;
        };
        let Some(age) = game.tick.checked_sub(start) else {
            return;
        };
        let Some((_, eye, look)) = self.pins.camera else {
            return;
        };
        let kind = if age >= HOLD {
            let Some(i) = sector(self.pins.drag) else {
                return;
            };
            (i + 1) as u8
        } else {
            0
        };
        let Some((point, attached)) = game.ping_trace(eye, look) else {
            self.pins.miss = Some(game.tick);
            return;
        };
        let mark = Mark {
            tick: game.tick,
            point,
            kind,
            attached,
        };
        self.pins.miss = None;
        self.pins.local = Some(mark);
        if let Some(r) = &mut self.room {
            r.queue_mark(mark)
        }
    }
    fn marks<'a>(&'a self, game: &'a Campaign) -> impl Iterator<Item = (Vec3, &'a str, bool, u32)> {
        let labels = game.ping_labels();
        [
            self.pins.local,
            self.room.as_ref().and_then(Room::other_mark),
        ]
        .into_iter()
        .enumerate()
        .filter_map(move |(i, mark)| {
            let m = mark?;
            let p = m.position(game)?;
            let title = match m.kind {
                0 if m.attached => "Moving marker",
                0 => "Here",
                k => labels?.get(k as usize - 1)?.as_str(),
            };
            Some((p, title, i == 1, game.tick - m.tick))
        })
    }
    pub(crate) fn chart_pings(&self, game: &Campaign) -> Vec<Visible> {
        self.marks(game)
            .map(|(p, name, peer, _)| (p, name.to_owned(), peer))
            .collect()
    }
    /// Replays the same press, pointer movement and release as live play.
    /// A walk can advance several ticks between frames, so trace the current eye.
    pub(crate) fn survey_step(
        &mut self,
        game: &Campaign,
        zoom: f32,
        name: &str,
    ) -> Result<(), String> {
        let (eye, look) = game.camera(zoom);
        self.ping_camera(self.pins.camera.map_or(Mat4::IDENTITY, |p| p.0), eye, look);
        match name {
            "signal-start" => self.ping_key(game, true),
            "signal-wheel" => {
                if !self.ping_mouse([45., 75.]) {
                    return Err("Survey wheel did not open".into());
                }
            }
            "tracking" | "moving-pack" => {
                if name == "tracking" {
                    self.ping_key(game, false)
                }
                let marks = self.chart_pings(game);
                let label = &game.ping_labels().ok_or("Survey labels missing")?[2];
                if !matches!(&marks[..],[(p,n,false)] if Some(*p)==game.ping_focus() && n==label) {
                    return Err(format!("Moving signal lost at {name}"));
                }
            }
            "mark-wall" | "wall-mark" => {
                if name == "mark-wall" {
                    self.ping_key(game, true);
                    self.ping_key(game, false)
                }
                if !matches!(&self.chart_pings(game)[..],[(_,n,false)] if n=="Here") {
                    return Err("Static marker lost".into());
                }
            }
            "expired" | "signal-end" if !self.chart_pings(game).is_empty() => {
                return Err("Signal outlived timer".into());
            }
            _ => {}
        }
        Ok(())
    }
    pub(crate) fn paint_pings(&self, ui: &egui::Ui, game: &Campaign) {
        let Some((clip, _, _)) = self.pins.camera else {
            return;
        };
        let painter = ui.painter();
        let rect = ui.max_rect();
        let center = rect.center();
        super::exhibit::paint(ui, game, clip);
        let caption = |position: Vec3, s: &str| {
            let c = clip * position.extend(1.);
            if c.w > 0.1
                && c.w < 26.
                && c.z >= 0.
                && c.z <= c.w
                && c.x.abs() < c.w
                && c.y.abs() < c.w
            {
                let xy = center + vec2(c.x, -c.y) * rect.size() * 0.5 / c.w;
                let font = FontId::new(
                    (306. / c.w).clamp(15., 38.),
                    egui::FontFamily::Name("Coast Display".into()),
                );
                let galley = painter.layout_no_wrap(s.to_owned(), font, WARM);
                let label = Rect::from_center_size(xy, galley.size() + vec2(22., 12.));
                painter.rect_filled(label, 5., INK);
                painter.galley(label.min + vec2(11., 6.), galley, WARM);
            }
        };
        if let Some((p, n)) = game.cube_label() {
            caption(p, &format!("{n} {}", if n == 1 { "cube" } else { "cubes" }));
        }
        if let Some((p, s)) = game.session_label() {
            caption(p, &s);
        }
        if let Some((p, s)) = game.instance_label() {
            caption(p, s);
        }
        let text = |p, s: &str, tint: C| {
            painter.text(p, Align2::CENTER_CENTER, s, FontId::proportional(14.), tint)
        };
        for (position, name, peer, age) in self.marks(game) {
            let n = clip * position.extend(1.);
            let ray = vec2(n.x, -n.y);
            let mut d = ray * (rect.size() * 0.5) / n.w.abs().max(0.0001);
            let bounds = vec2(
                (rect.width() * 0.5 - 118.).max(4.),
                (rect.height() * 0.5 - 130.).max(4.),
            );
            let extent = (d.x.abs() / bounds.x).max(d.y.abs() / bounds.y);
            let edge = n.w <= 0. || extent > 1.;
            if edge {
                d = if extent < 0.001 {
                    vec2(0., bounds.y)
                } else {
                    d / extent
                }
            }
            let a = center + d;
            let fade = ((LIFE - age) as f32 / 36.).min(1.);
            let tint = if peer { SEA } else { GOLD }.gamma_multiply(fade);
            let v = if edge { d.normalized() } else { vec2(0., 1.) };
            let wing = vec2(-v.y, v.x);
            painter.add(egui::Shape::convex_polygon(
                vec![
                    a,
                    a - v * 14. + wing * 6.,
                    a - v * 11.,
                    a - v * 14. - wing * 6.,
                ],
                tint,
                Stroke::new(1., INK),
            ));
            if !edge {
                painter.circle_stroke(
                    a,
                    6. + (age as f32 / 6.).sin() * 1.2,
                    Stroke::new(1.8, tint),
                );
            }
            let pos = a - vec2(0., if peer { 62. } else { 32. });
            let label = format!(
                "{}{}   ·   {:.0} m",
                if peer { "Party  /  " } else { "" },
                name,
                position.distance(game.player.position)
            );
            let galley = painter.layout_no_wrap(label, FontId::proportional(14.), tint);
            let bounds = Rect::from_center_size(pos, galley.size() + vec2(18., 10.));
            painter.rect_filled(bounds, 5., INK.gamma_multiply(fade));
            painter.galley(bounds.min + vec2(9., 5.), galley, tint);
        }
        if self
            .pins
            .miss
            .and_then(|t| game.tick.checked_sub(t))
            .is_some_and(|age| age < 125)
        {
            text(center + vec2(0., 44.), "Aim at a surface", WARM);
        }
        if self
            .pins
            .down
            .and_then(|t| game.tick.checked_sub(t))
            .is_some_and(|age| age >= HOLD)
            && let Some(labels) = game.ping_labels()
        {
            let selected = sector(self.pins.drag);
            painter.circle_filled(center, 121., C::from_rgba_unmultiplied(9, 21, 27, 210));
            painter.circle_stroke(center, 103., Stroke::new(1.2, SEA));
            for (i, label) in labels.iter().enumerate() {
                let a = center + direction(i) * 116.;
                let on = selected == Some(i);
                let tint = if on { GOLD } else { INK };
                painter.rect_filled(Rect::from_center_size(a, vec2(137., 35.)), 6., tint);
                text(a, label, if on { INK } else { WARM });
            }
            text(center - vec2(0., 8.), "Release Z", WARM);
            text(
                center + vec2(0., 10.),
                if selected.is_some() {
                    "Send ping"
                } else {
                    "Cancel"
                },
                GOLD,
            );
            let arrow = vec2(self.pins.drag.x, self.pins.drag.y);
            if selected.is_some() {
                painter.circle_filled(center + arrow.normalized() * 64., 5., GOLD);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn radial_sector_and_dead_zone() {
        for i in 0..5 {
            let d = direction(i) * 45.;
            assert_eq!(sector(Vec2::new(d.x, d.y)), Some(i));
        }
        assert_eq!(sector(Vec2::new(2., 4.)), None);
        assert_eq!(sector(Vec2::splat(f32::NAN)), None);
    }
    #[test]
    #[ignore = "needs private project"]
    fn mounted_ping_inputs() -> Result<(), String> {
        let root =
            PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let p = foreplay_player::hyper::Project::mount(&root)?;
        let mut game = Campaign::open(&root, &p, p.showcase, Some("5650"))?;
        let mut link = Link::new(TextureFormat::Rgba8Unorm, 1, &root, &root);
        let eye = game.player.position + Vec3::Y * 1.55;
        link.ping_camera(Mat4::IDENTITY, eye, game.ping_wall().unwrap());
        link.ping_key(&game, true);
        link.ping_key(&game, false);
        let fixed = link.chart_pings(&game);
        assert_eq!(fixed.len(), 1);
        assert!(fixed[0].0.distance(game.ping_wall().unwrap()) < 1.);
        link.ping_key(&game, true);
        for _ in 0..HOLD {
            game.step(Default::default())?
        }
        assert_eq!(link.chart_pings(&game), fixed);
        link.ping_camera(Mat4::IDENTITY, eye, game.ping_focus().unwrap());
        assert!(link.ping_mouse([45., 75.]));
        link.ping_key(&game, false);
        assert!(!link.pinging());
        for _ in 0..LIFE {
            let marks = link.chart_pings(&game);
            assert_eq!(marks.len(), 1);
            assert_eq!(marks[0].0, game.ping_focus().unwrap());
            assert_eq!(marks[0].1, game.ping_labels().unwrap()[2]);
            game.step(Default::default())?;
        }
        assert!(link.chart_pings(&game).is_empty());
        link.ping_key(&game, true);
        link.ping_clear();
        link.ping_key(&game, false);
        assert!(link.chart_pings(&game).is_empty());
        Ok(())
    }
}
