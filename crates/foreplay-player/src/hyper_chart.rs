// SPDX-License-Identifier: MPL-2.0
//! Authored overview texture, travel icons, selection and view controls.
//! Mirrors the map coordinate rectangle from BP_GDS_DeveloperWorldMap
//! (BP_GDS_DeveloperWorldMap.uasset) and its two scene corner actors.
mod relief;
use crate::hyper_widgets::{read, rgba};
use egui::{
    Align2, Color32 as Color, FontFamily, FontId, Pos2, Rect, Stroke, TextureHandle, Vec2, pos2,
    vec2,
};
use foreplay_player::hyper::{session::Campaign, travel::Atlas};
use std::path::Path;

const GOLD: Color = Color::from_rgb(247, 206, 128);
const WHITE: Color = Color::from_rgb(246, 244, 231);
const MUTED: Color = Color::from_rgb(160, 182, 190);
const INK: Color = Color::from_rgb(12, 22, 30);

fn label_position(point: Pos2, size: Vec2, bounds: Rect, used: &[Rect]) -> Option<Rect> {
    if size.x > bounds.width() || size.y > bounds.height() {
        return None;
    }
    let half = size * 0.5;
    for d in [15., 35., 60., 90.] {
        let x = half.x + d;
        let y = half.y + d;
        for offset in [
            vec2(0., -y),
            vec2(0., y),
            vec2(x, 0.),
            vec2(-x, 0.),
            vec2(x, -y),
            vec2(-x, -y),
            vec2(-x, y),
            vec2(x, y),
        ] {
            let center = (point + offset).clamp(bounds.min + half, bounds.max - half);
            let label = Rect::from_center_size(center, size);
            if used.iter().all(|v| !v.intersects(label)) {
                return Some(label);
            }
        }
    }
    None
}

pub(crate) struct Chart {
    map: TextureHandle,
    local: relief::Local,
    icons: Vec<TextureHandle>,
    areas: Vec<(Rect, usize)>,
    frame: Rect,
    center: Vec2,
    scale: f32,
    cursor: Option<Pos2>,
    dragging: bool,
    pub(crate) routes: bool,
}
impl Chart {
    pub(crate) fn load(archive: &Path, ctx: &egui::Context, atlas: &Atlas) -> Result<Self, String> {
        let root = archive.join("scene/travel");
        let mut budget: usize = 32 << 20;
        let mut image = |i: u32| {
            let bytes = read(&root.join(format!("{i}.fpt")), (16 << 20) + 16)?;
            budget = budget
                .checked_sub(bytes.len())
                .ok_or("World map too large")?;
            let mut opt = egui::TextureOptions::LINEAR;
            opt.mipmap_mode = Some(egui::TextureFilter::Linear);
            Ok::<_, String>(ctx.load_texture(format!("Chart {i}"), rgba(&bytes)?, opt))
        };
        let map = image(atlas.chart)?;
        let icons = atlas
            .items
            .iter()
            .map(|w| image(w.icon))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            local: relief::Local::load(archive)?,
            map,
            icons,
            areas: vec![],
            frame: Rect::NOTHING,
            center: Vec2::splat(0.5),
            scale: 1.,
            cursor: None,
            dragging: false,
            routes: false,
        })
    }
    pub(crate) fn image(&self) -> egui::TextureId {
        self.map.id()
    }
    pub(crate) fn reset(&mut self) {
        self.local.reset();
        self.center = Vec2::splat(0.5);
        self.scale = 1.;
        self.cursor = None;
        self.dragging = false;
        self.areas.clear();
    }
    pub(crate) fn nearest(game: &Campaign) -> usize {
        let Some(atlas) = &game.atlas else {
            return 0;
        };
        let d = |i: usize| {
            game.arrivals[atlas.items[i].arrival]
                .position
                .distance_squared(game.player.position)
        };
        (0..atlas.items.len())
            .min_by(|&a, &b| d(a).total_cmp(&d(b)))
            .unwrap_or(0)
    }
    fn clamp(&mut self) {
        let r = Vec2::splat(0.5 / self.scale);
        self.center = self.center.clamp(r, Vec2::ONE - r);
    }
    pub(crate) fn zoom(&mut self, delta: f32) {
        if !delta.is_finite() {
            return;
        }
        let prior = self.scale;
        self.scale = (self.scale * 1.3f32.powf(delta.clamp(-5., 5.))).clamp(1., 20.);
        if let Some(mouse) = self.cursor.filter(|m| self.frame.contains(*m)) {
            self.center += (mouse - self.frame.center()) / self.frame.width()
                * (prior.recip() - self.scale.recip());
        }
        self.clamp()
    }
    pub(crate) fn nearby(&mut self, game: &Campaign) {
        if self.scale > 10. {
            self.reset();
            return;
        }
        if let Some(atlas) = &game.atlas {
            let player = Vec2::from(atlas.uv(game.player.position));
            let (lo, hi) = game
                .play
                .discovered_places()
                .map(|s| Vec2::from(atlas.uv(s.position)))
                .chain(
                    game.play
                        .quest_markers()
                        .map(|s| Vec2::from(atlas.uv(s.position))),
                )
                .filter(|p| (*p - player).length() < 0.045)
                .fold((player, player), |(a, b), p| (a.min(p), b.max(p)));
            self.scale = (0.7 / (hi - lo).max_elem().max(0.035)).clamp(12., 20.);
            self.center = (lo + hi) * 0.5;
            self.clamp();
        }
    }
    pub(crate) fn reveal(&mut self, game: &Campaign, selection: usize) {
        if let Some(a) = &game.atlas {
            let [u, v] = a.uv(game.arrivals[a.items[selection].arrival].position);
            self.center = vec2(u, v);
            self.clamp();
        }
    }
    pub(crate) fn hover(&mut self, pos: Pos2) -> Option<usize> {
        let last = self.cursor.replace(pos);
        if self.dragging {
            if let Some(p) = last {
                self.center -= (pos - p) / (self.frame.width() * self.scale);
                self.clamp();
            }
            return None;
        }
        self.areas
            .iter()
            .rev()
            .find_map(|(r, i)| r.contains(pos).then_some(*i))
    }
    pub(crate) fn drag(&mut self, down: bool) {
        self.dragging = down && self.cursor.is_some_and(|p| self.frame.contains(p));
    }
    pub(crate) fn paint(
        &mut self,
        ui: &egui::Ui,
        game: &Campaign,
        selection: usize,
        pins: &[(bevy_math::Vec3, String, bool)],
    ) {
        let Some(atlas) = &game.atlas else {
            return;
        };
        self.areas.clear();
        let viewport = ui.max_rect();
        let p = ui.painter();
        let origin = viewport.center() - vec2(640., 360.);
        let at = |x, y| origin + vec2(x, y);
        let box_at = |x, y, w, h| Rect::from_min_size(at(x, y), vec2(w, h));
        let text = |x, y, a: Align2, s: &str, size, tint| {
            p.text(
                at(x, y),
                a,
                s,
                FontId::new(size, FontFamily::Name("Coast".into())),
                tint,
            )
        };
        let full = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.));
        p.rect_filled(viewport, 0., Color::from_rgba_unmultiplied(2, 10, 17, 206));
        p.rect_filled(box_at(28., 24., 1224., 672.), 10., INK);
        text(59., 61., Align2::LEFT_CENTER, "Island map", 30., WHITE);
        text(
            654.,
            63.,
            Align2::RIGHT_CENTER,
            "M   Close     L   Local     R   Routes     Scroll   Zoom     Drag   Pan",
            14.,
            MUTED,
        );
        let map = box_at(60., 92., 584., 584.);
        self.frame = map;
        let uv = Rect::from_center_size(self.center.to_pos2(), Vec2::splat(1. / self.scale));
        p.rect_filled(map, 4., Color::from_rgb(27, 64, 82));
        p.image(self.map.id(), map, uv, Color::WHITE);
        self.local.paint(ui, game, map, uv, self.dragging);
        let m = p.with_clip_rect(map);
        let project = |p| {
            let [u, v] = atlas.uv(p);
            map.center() + (vec2(u, v) - self.center) * self.scale * map.width()
        };
        if self.routes {
            for (points, bridge) in game.island_routes() {
                let ink = if bridge {
                    GOLD
                } else {
                    Color::from_rgb(123, 229, 210)
                };
                let path = points.iter().copied().map(project).collect::<Vec<_>>();
                if path.len() > 1 {
                    m.add(egui::Shape::line(
                        path,
                        Stroke::new(if bridge { 2.5 } else { 1.4 }, ink),
                    ));
                }
            }
        }
        let loc = project(game.player.position);
        let dot = Color::from_rgb(105, 255, 231);
        let arrow = vec2(game.player.yaw.sin(), -game.player.yaw.cos());
        let wing = vec2(-arrow.y, arrow.x);
        m.circle_stroke(loc, 14., Stroke::new(1.5, dot));
        let waypoint = &atlas.items[selection];
        let focus = project(game.arrivals[waypoint.arrival].position);
        let ray = focus - loc;
        let d = ray.length();
        if d > 28. {
            let dir = ray / d;
            for j in (15..(d as usize).saturating_sub(13)).step_by(9) {
                m.line_segment(
                    [loc + dir * j as f32, loc + dir * (j + 5) as f32],
                    Stroke::new(1.8, GOLD),
                );
            }
        }
        let gap = (506. / atlas.items.len() as f32).min(41.);
        text(682., 63., Align2::LEFT_CENTER, "Fast travel", 24., WHITE);
        text(
            1218.,
            63.,
            Align2::RIGHT_CENTER,
            &format!("{:02}    /    {:02}", selection + 1, atlas.items.len()),
            15.,
            GOLD,
        );
        for (i, w) in atlas.items.iter().enumerate() {
            let current = i == selection;
            let center = game.arrivals[w.arrival].position;
            let xy = project(center);
            let y = 94. + (i as f32 + 0.5) * gap;
            let r = box_at(675., y - gap / 2., 553., gap - 1.);
            if current {
                p.rect_filled(r, 5., Color::from_rgb(57, 54, 44));
                p.rect_filled(Rect::from_min_size(r.min, vec2(3., r.height())), 1., GOLD);
            } else {
                p.hline(
                    r.x_range(),
                    r.bottom(),
                    Stroke::new(1., Color::from_white_alpha(14)),
                );
            }
            self.areas.push((r, i));
            let color = if current { GOLD } else { WHITE };
            let image = self.icons[i].id();
            p.image(
                image,
                Rect::from_center_size(at(702., y), Vec2::splat(25.)),
                full,
                color,
            );
            text(728., y, Align2::LEFT_CENTER, &w.name, 17., color);
            text(
                1214.,
                y,
                Align2::RIGHT_CENTER,
                &format!("{:.0} m", center.distance(game.player.position)),
                14.,
                if current { GOLD } else { MUTED },
            );
            let radius = if current { 18. } else { 13. };
            if current {
                m.circle_stroke(xy, radius + 4., Stroke::new(2., GOLD));
            }
            m.circle_filled(xy, radius, if current { GOLD } else { INK });
            m.image(
                image,
                Rect::from_center_size(xy, Vec2::splat(radius * 1.45)),
                full,
                if current { INK } else { WHITE },
            );
            self.areas.push((
                Rect::from_center_size(xy, Vec2::splat(radius * 2.)).intersect(map),
                i,
            ));
        }
        if let Some(hint) = game.play.guidance(game.player.position)
            && let Some(pt) = hint.position
        {
            let marker = project(pt);
            let tint = Color::from_rgb(255, 162, 91);
            m.add(egui::Shape::convex_polygon(
                [vec2(0., -10.), vec2(8., 0.), vec2(0., 10.), vec2(-8., 0.)]
                    .map(|d| marker + d)
                    .to_vec(),
                tint,
                Stroke::new(2., INK),
            ));
            m.circle_filled(marker, 2.7, INK);
            let message = format!(
                "{}     {:.0} m",
                hint.destination,
                pt.distance(game.player.position)
            );
            m.rect_filled(box_at(113., 632., 513., 36.), 6., INK);
            text(127., 650., Align2::LEFT_CENTER, &message, 14., tint);
        }
        // Discoverable POIs share the authored overview projection. Only
        // the numbered travel markers above can teleport the player.
        let mut occupied = vec![Rect::from_center_size(loc, Vec2::splat(39.))];
        occupied.extend(self.areas.iter().map(|v| v.0));
        occupied.extend(
            game.play
                .discovered_places()
                .map(|s| Rect::from_center_size(project(s.position), Vec2::splat(22.))),
        );
        for (position, label, peer) in pins {
            let marker = project(*position);
            if !map.contains(marker) {
                continue;
            }
            let tint = if *peer {
                Color::from_rgb(94, 230, 218)
            } else {
                GOLD
            };
            m.circle_filled(marker, 8., INK);
            m.circle_stroke(marker, 8., Stroke::new(2.4, tint));
            m.circle_filled(marker, 3., tint);
            occupied.push(Rect::from_center_size(marker, Vec2::splat(23.)));
            let galley = m.layout_no_wrap(label.clone(), FontId::proportional(14.), tint);
            if let Some(r) = label_position(marker, galley.size() + vec2(18., 8.), map, &occupied) {
                occupied.push(r.expand(3.));
                m.line_segment([marker, r.center()], Stroke::new(1., tint));
                m.rect_filled(r, 4., INK);
                m.galley(r.min + vec2(9., 4.), galley, tint);
            }
        }
        let markers = game.play.quest_markers();
        occupied.extend(
            game.play
                .quest_markers()
                .map(|s| Rect::from_center_size(project(s.position), Vec2::splat(24.))),
        );
        for (position, label, quest) in game
            .field_sites()
            .map(|s| (s.position, Some(s.label), false))
            .chain(markers.map(|s| (s.position, Some(s.label), true)))
            .chain(
                game.play
                    .discovered_places()
                    .map(|s| (s.position, s.label, false)),
            )
        {
            let marker = project(position);
            if !map.contains(marker) {
                continue;
            }
            let here = self.scale > 8.;
            let tint = if quest {
                Color::from_rgb(255, 173, 103)
            } else if label.is_some() {
                Color::from_rgb(150, 232, 197)
            } else {
                GOLD
            };
            let point = if here && marker.distance(loc) < 22. {
                let tip = marker + vec2(18., -24.);
                m.line_segment([marker, tip], Stroke::new(1.6, tint));
                tip
            } else {
                marker
            };
            let r = if here { 8. } else { 5.5 };
            if quest {
                m.add(egui::Shape::convex_polygon(
                    [vec2(0., -1.35), vec2(1., 0.), vec2(0., 1.35), vec2(-1., 0.)]
                        .map(|d| point + d * r)
                        .to_vec(),
                    tint,
                    Stroke::new(2., INK),
                ));
                m.circle_filled(point, r * 0.34, INK);
            } else {
                m.circle_filled(point, r + 1.7, INK);
                m.circle_stroke(point, r, Stroke::new(1.8, tint));
                if label.is_some() {
                    m.circle_filled(point, 2.5, tint);
                } else {
                    m.text(
                        point,
                        Align2::CENTER_CENTER,
                        "?",
                        FontId::new(13., FontFamily::Name("Coast".into())),
                        tint,
                    );
                }
            }
            if here {
                let name = label.unwrap_or("Unknown");
                let galley = m.layout_no_wrap(
                    name.into(),
                    FontId::new(15., FontFamily::Name("Coast".into())),
                    WHITE,
                );
                let dim = galley.size() + vec2(22., 12.);
                let Some(r) = label_position(point, dim, map, &occupied) else {
                    continue;
                };
                occupied.push(r.expand(3.));
                if r.center().distance(point) > 34. {
                    m.line_segment([point, r.center()], Stroke::new(1.5, tint));
                }
                m.rect_filled(r, 5., INK);
                m.galley(r.min + vec2(11., 6.), galley, WHITE);
            }
        }
        let point = [
            loc + arrow * 10.,
            loc - arrow * 7. + wing * 6.,
            loc - arrow * 4.,
            loc - arrow * 7. - wing * 6.,
        ];
        m.add(egui::Shape::convex_polygon(
            point.to_vec(),
            dot,
            Stroke::new(1.2, INK),
        ));
        text(
            681.,
            630.,
            Align2::LEFT_CENTER,
            &waypoint.detail,
            15.,
            MUTED,
        );
        text(
            681.,
            662.,
            Align2::LEFT_CENTER,
            "Enter    Travel       Arrows    Select       Tab    Player starts",
            15.,
            GOLD,
        );
        text(75., 650., Align2::LEFT_CENTER, "YOU", 12., dot);
    }
}
