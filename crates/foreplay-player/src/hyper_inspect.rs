// SPDX-License-Identifier: MPL-2.0
//! Inventory model presentation. Mirrors Execute Action on
//! BP_Inventory_Action_Inspect_Item and F_Inspection_Viewing_Settings.
//! Only local static meshes are read. The CPU depth image is cached until
//! the user changes pose, so inspection does not rebuild the world renderer.
use crate::hyper_geometry::{Material, bytes, decode, picture};
use bevy_math::{Quat, Vec2, Vec3};
use egui::{Align2, Color32 as Color, FontId, Rect, TextureHandle, TextureOptions, vec2};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const SIDE: usize = 512;
const INITIAL: [f32; 3] = [-0.53, 0.31, 1.];

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Card {
    mesh: u32,
    icon: u32,
    label: String,
    body: String,
    categories: Vec<String>,
    cells: [u8; 2],
    weight: f64,
    stack: u32,
}
impl Card {
    fn valid(&self) -> bool {
        let clean = |s: &str, n| {
            !s.trim().is_empty() && s.chars().count() <= n && !s.chars().any(char::is_control)
        };
        clean(&self.label, 80)
            && clean(&self.body, 512)
            && self.icon != 0
            && self.stack > 0
            && self.mesh != 0
            && self.weight.is_finite()
            && self.weight >= 0.
            && self.categories.len() <= 12
            && self.categories.iter().all(|s| clean(s, 60))
            && self.cells.iter().all(|w| (1..=16).contains(w))
    }
}
pub(crate) struct Inspect {
    selected: Option<String>,
    cards: BTreeMap<String, Card>,
    root: PathBuf,
    index: BTreeMap<String, u32>,
    model: Option<Model>,
    pose: [f32; 3],
    image: Option<TextureHandle>,
    dirty: bool,
}

impl Inspect {
    pub(crate) fn load(archive: &Path) -> Result<Self, String> {
        let scene = archive.join("scene");
        let index: BTreeMap<String, u32> =
            serde_json::from_slice(&bytes(&scene.join("inspection.json"), 256 << 10)?)
                .map_err(|e| format!("inspection index: {e}"))?;
        if index.is_empty()
            || index.iter().any(|(id, &mesh)| {
                id.len() != 24 || !id.bytes().all(|b| b.is_ascii_hexdigit()) || mesh == 0
            })
        {
            return Err("invalid inspection mapping".into());
        }
        let path = scene.join("inspection-cards.json");
        let cards: BTreeMap<String, Card> = if path.try_exists().map_err(|e| e.to_string())? {
            let data: BTreeMap<String, Card> = serde_json::from_slice(&bytes(&path, 512 << 10)?)
                .map_err(|e| format!("Inspection cards {e}"))?;
            if data.is_empty()
                || data
                    .iter()
                    .any(|(key, c)| index.get(key) != Some(&c.mesh) || !c.valid())
            {
                return Err("Invalid inspection card".into());
            }
            data
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            selected: None,
            cards,
            root: scene.join("meshes"),
            index,
            model: None,
            pose: INITIAL,
            image: None,
            dirty: false,
        })
    }
    pub(crate) fn active(&self) -> bool {
        self.model.is_some()
    }
    pub(crate) fn close(&mut self) {
        self.selected = None;
        self.model = None;
        self.image = None;
    }
    pub(crate) fn open(&mut self, id: &str, label: &str) -> Result<bool, String> {
        self.close();
        let Some(&mesh) = self.index.get(id) else {
            return Ok(false);
        };
        self.model = Some(Model::read(&self.root, mesh, label)?);
        self.selected = Some(id.to_owned());
        self.reset();
        Ok(true)
    }
    pub(crate) fn reset(&mut self) {
        self.pose = INITIAL;
        self.dirty = true;
    }
    /// Yaw and pitch deltas in radians. One positive zoom notch brings
    /// the model 12% closer. Invalid events leave the previous pose intact.
    pub(crate) fn turn(&mut self, dx: f32, dy: f32, zoom: f32) {
        if !self.active() || !dx.is_finite() || !dy.is_finite() || !zoom.is_finite() {
            return;
        }
        let [x, y, z] = self.pose;
        self.pose = [
            (x + dx) % std::f32::consts::TAU,
            (y + dy).clamp(-1.57, 1.57),
            (z * 1.12f32.powf(zoom.clamp(-20., 20.))).clamp(0.45, 3.5),
        ];
        self.dirty |= self.pose != [x, y, z];
    }
    pub(crate) fn draw(
        &mut self,
        ui: &mut egui::Ui,
        icons: Option<&crate::hyper_widgets::Widgets>,
        golden: bool,
    ) {
        let Some(model) = self.model.as_ref() else {
            return;
        };
        if self.dirty || self.image.is_none() {
            let pixels = model.render(self.pose);
            let image = egui::ColorImage::from_rgba_unmultiplied([SIDE, SIDE], &pixels);
            if let Some(view) = &mut self.image {
                view.set(image, TextureOptions::LINEAR);
            } else {
                self.image = Some(
                    ui.ctx()
                        .load_texture("Inspect", image, TextureOptions::LINEAR),
                );
            }
            self.dirty = false;
        }
        let p = ui.painter();
        let area = ui.max_rect();
        let card = self.selected.as_ref().and_then(|key| self.cards.get(key));
        let k =
            (area.width() / if card.is_some() { 1200. } else { 1000. }).min(area.height() / 670.);
        let c = area.center() - vec2(if card.is_some() { 280. * k } else { 0. }, 0.);
        let gold = Color::from_rgb(244, 199, 127);
        let light = Color::from_rgb(236, 242, 249);
        p.rect_filled(area, 0, Color::from_rgba_unmultiplied(5, 9, 17, 246));
        if let Some(card) = card {
            card.paint(ui, icons, area.center(), k, golden);
        }
        for i in (1..=28).rev() {
            let blue = 54 - i as u8;
            p.circle_filled(
                c,
                9. * i as f32 * k,
                Color::from_rgb(blue / 2, blue * 3 / 4, blue),
            );
        }
        for r in [244., 250.] {
            p.circle_stroke(c, r * k, (k, Color::from_white_alpha(40)));
        }
        for i in 0..48 {
            let direction = egui::Vec2::angled(i as f32 * std::f32::consts::TAU / 48.) * k;
            let major = i % 6 == 0;
            p.line_segment(
                [
                    c + direction * 250.,
                    c + direction * if major { 261. } else { 254. },
                ],
                (
                    k,
                    if major {
                        gold
                    } else {
                        Color::from_white_alpha(100)
                    },
                ),
            );
        }
        let label = |dy: f32, size: f32, text: &str, color: Color| {
            p.text(
                if dy > 300. {
                    area.center() + vec2(0., dy * k)
                } else {
                    c + vec2(0., dy * k)
                },
                Align2::CENTER_CENTER,
                text,
                FontId::proportional(size * k),
                color,
            );
        };
        label(
            -316.,
            14.,
            "I N V E N T O R Y     /     I N S P E C T",
            gold,
        );
        label(-286., 26., &model.label, light);
        p.image(
            self.image.as_ref().unwrap().id(),
            Rect::from_center_size(c, vec2(474., 474.) * k),
            Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
            Color::WHITE,
        );
        label(
            281.,
            15.,
            &format!(
                "{:.0}%    /    {:.0} cm longest side",
                self.pose[2] * 100.,
                model.size
            ),
            gold,
        );
        label(
            309.,
            17.,
            "Drag or arrows   Rotate      Wheel or +/-   Zoom      Home   Reset      Esc   Back",
            light,
        );
    }
}

impl Card {
    fn paint(
        &self,
        ui: &egui::Ui,
        icons: Option<&crate::hyper_widgets::Widgets>,
        origin: egui::Pos2,
        k: f32,
        golden: bool,
    ) {
        let p = ui.painter();
        let at = |x, y| origin + vec2(x, y) * k;
        let ink = Color::from_rgb(15, 26, 37);
        let ivory = Color::from_rgb(245, 243, 232);
        let mist = Color::from_rgb(179, 202, 207);
        let amber = Color::from_rgb(246, 200, 133);
        let line = Color::from_white_alpha(38);
        let text = |x: f32, y: f32, s: &str, size: f32, color: Color| {
            let face = if size >= 23. {
                "Coast Display"
            } else if size <= 13. {
                "Coast Figures"
            } else {
                "Coast"
            };
            let font = FontId::new(size * k, egui::FontFamily::Name(face.into()));
            let galley = p.layout_no_wrap(s.into(), font, color);
            let ratio = ((534. - x) * k / galley.size().x.max(1.)).min(1.);
            let font = FontId::new(size * ratio * k, egui::FontFamily::Name(face.into()));
            p.text(at(x, y), Align2::LEFT_CENTER, s, font, color);
        };
        p.rect_filled(Rect::from_min_max(at(12., -248.), at(568., 244.)), 14., ink);
        for y in [-94., 102.] {
            p.line_segment([at(45., y), at(534., y)], (1., line));
        }
        let art = Rect::from_center_size(at(102., -169.), vec2(104., 104.) * k);
        p.rect_filled(art, 12., Color::from_rgb(31, 47, 59));
        if let Some(icon) = icons.and_then(|w| w.icon_id(self.icon)) {
            p.image(
                icon,
                art.shrink(8. * k),
                Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                Color::WHITE,
            );
        }
        let groups = self
            .categories
            .iter()
            .take(2)
            .cloned()
            .collect::<Vec<_>>()
            .join("   /   ");
        let groups = if golden {
            groups.replace("Consumeable", "Consumable")
        } else {
            groups
        };
        text(181., -191., &groups.to_uppercase(), 14., amber);
        text(181., -151., &self.label, 30., ivory);
        let body = if golden {
            self.body
                .replace(
                    "usefull itmers. Sometimes even can be consumed.",
                    "other items. Some ingredients can also be eaten.",
                )
                .replace("propably", "probably")
                .replace("simple founds", "minor wounds")
        } else {
            self.body.clone()
        };
        let mut size = 20.;
        let layout = loop {
            let font = FontId::new(size * k, egui::FontFamily::Name("Coast".into()));
            let galley = p.layout(body.clone(), font, mist, 484. * k);
            if galley.size().y <= 154. * k || size <= 12. {
                break galley;
            }
            size -= 1.;
        };
        p.with_clip_rect(Rect::from_min_max(at(50., -80.), at(537., 93.)))
            .galley(at(50., -69.), layout, mist);
        for (i, (title, num)) in [
            (
                "UNIT WEIGHT",
                format!("{:.3}", self.weight)
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_owned(),
            ),
            ("STACK LIMIT", self.stack.to_string()),
            (
                "GRID SIZE",
                format!("{} × {}", self.cells[0], self.cells[1]),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let x = 50. + i as f32 * 164.;
            text(x, 144., title, 13., mist);
            text(x, 184., &num, 25., ivory);
        }
    }
}

struct Paint {
    texture: Option<image::RgbaImage>,
    tint: Vec3,
    gloss: f32,
    mask: bool,
}

impl Paint {
    fn read(root: &Path, m: &Material) -> Result<Self, String> {
        let texture = m
            .texture
            .filter(|&t| t != 0)
            .map(|id| picture(&bytes(&root.join(format!("{id}.fpt")), (1 << 20) + 16)?))
            .transpose()?;
        let tint = Vec3::from_array(m.tint.unwrap_or(if texture.is_some() {
            [1.; 3]
        } else {
            [0.53, 0.55, 0.58]
        }));
        let gloss = (1. - m.roughness.unwrap_or(0.62)) * (0.4 + m.metallic.unwrap_or(0.));
        if !tint.is_finite() || !gloss.is_finite() {
            return Err("invalid inspection paint".into());
        }
        Ok(Self {
            texture,
            tint,
            gloss: gloss.clamp(0., 1.),
            mask: m.masked.unwrap_or(false),
        })
    }
    fn color(&self, uv: Vec2, n: Vec3) -> Option<[u8; 4]> {
        let mut base = self.tint;
        if let Some(t) = &self.texture {
            let wrap = |a: f32, dim: u32| ((a.rem_euclid(1.) * dim as f32) as u32).min(dim - 1);
            let pixel = t.get_pixel(wrap(uv.x, t.width()), wrap(uv.y, t.height())).0;
            if self.mask && pixel[3] < 84 {
                return None;
            }
            let tex = Vec3::new(pixel[0] as f32, pixel[1] as f32, pixel[2] as f32) / 255.;
            base *= tex * tex;
        }
        let n = if n.z < 0. { -n } else { n };
        let light = n.dot(Vec3::new(-0.48, 0.65, 0.58)).max(0.);
        let shine = n.dot(Vec3::new(-0.25, 0.35, 0.902)).max(0.).powi(24) * self.gloss;
        let rim = (1. - n.z).powi(3);
        let lit =
            base * (0.33 + 0.85 * light) + Vec3::new(0.1, 0.18, 0.27) * rim + Vec3::splat(shine);
        let srgb = |v: f32| (v.clamp(0., 1.).sqrt() * 255.) as u8;
        Some([srgb(lit.x), srgb(lit.y), srgb(lit.z), 255])
    }
}

#[derive(Clone, Copy)]
struct Vertex {
    p: Vec3,
    n: Vec3,
    uv: Vec2,
}
struct Model {
    label: String,
    size: f32,
    vertices: Vec<Vertex>,
    batches: Vec<(Paint, Vec<[usize; 3]>)>,
}
impl Model {
    fn read(root: &Path, mesh: u32, label: &str) -> Result<Self, String> {
        let raw = bytes(&root.join(format!("{mesh}.fpm")), 8 << 20)?;
        let source = decode(&raw)?;
        if source.sections.len() > 64
            || source.indices.len() > 4 * 3 * 100_000
            || source.vertices.len() > 32 * 300_000
        {
            return Err("inspection mesh budget".into());
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut vertices = Vec::with_capacity(source.vertices.len() / 32);
        for v in source.vertices.chunks_exact(32) {
            let f = |i: usize| f32::from_le_bytes(v[i..i + 4].try_into().unwrap());
            let p = Vec3::new(f(4), f(8), -f(0));
            min = min.min(p);
            max = max.max(p);
            vertices.push(Vertex {
                p,
                n: Vec3::new(f(16), f(20), -f(12)).normalize_or_zero(),
                uv: Vec2::new(f(24), f(28)),
            });
        }
        let size = (max - min).max_element();
        if !(0.001..=1e6).contains(&size) || min.abs().max_element() > 1e8 {
            return Err("invalid inspection bounds".into());
        }
        let center = min + (max - min) * 0.5;
        let radius = vertices
            .iter()
            .map(|v| v.p.distance(center))
            .fold(0f32, f32::max);
        for v in &mut vertices {
            v.p = (v.p - center) / radius;
        }
        let materials: BTreeMap<u32, Material> =
            serde_json::from_slice(&bytes(&root.join("materials.json"), 4 << 20)?)
                .map_err(|e| e.to_string())?;
        let mut batches = Vec::new();
        for s in source.sections {
            let paint = Paint::read(
                root,
                materials.get(&s.material).unwrap_or(&Material::default()),
            )?;
            let span = &source.indices[4 * s.range.start as usize..4 * s.range.end as usize];
            let triangles = span
                .chunks_exact(12)
                .map(|row| {
                    std::array::from_fn(|i| {
                        u32::from_le_bytes(row[4 * i..4 * i + 4].try_into().unwrap()) as usize
                    })
                })
                .collect();
            batches.push((paint, triangles));
        }
        Ok(Self {
            label: label.chars().take(64).collect(),
            size,
            vertices,
            batches,
        })
    }

    fn render(&self, [yaw, pitch, zoom]: [f32; 3]) -> Vec<u8> {
        let r = Quat::from_rotation_x(pitch) * Quat::from_rotation_y(yaw);
        let center = SIDE as f32 * 0.5;
        let projected: Vec<_> = self
            .vertices
            .iter()
            .map(|v| {
                let p = r * v.p;
                Vertex {
                    p: Vec3::new(
                        center + center * zoom * p.x,
                        center - center * zoom * p.y,
                        p.z,
                    ),
                    n: r * v.n,
                    uv: v.uv,
                }
            })
            .collect();
        let mut depth = vec![f32::NEG_INFINITY; SIDE * SIDE];
        let mut result = vec![0u8; 4 * SIDE * SIDE];
        for (paint, tris) in &self.batches {
            for &[i, j, k] in tris {
                let [a, b, c] = [projected[i], projected[j], projected[k]];
                let u = (b.p - a.p).truncate();
                let v = (c.p - a.p).truncate();
                let area = u.perp_dot(v);
                if area.abs() < 1e-5 {
                    continue;
                }
                let lo = a.p.min(b.p).min(c.p).floor().max(Vec3::ZERO);
                let hi = a.p.max(b.p).max(c.p).ceil().min(Vec3::splat(SIDE as f32));
                for y in lo.y as usize..hi.y as usize {
                    for x in lo.x as usize..hi.x as usize {
                        let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a.p.truncate();
                        let f = d.perp_dot(v) / area;
                        let g = u.perp_dot(d) / area;
                        let h = 1. - f - g;
                        if f.min(g).min(h) < -1e-5 {
                            continue;
                        }
                        let z = a.p.z * h + b.p.z * f + c.p.z * g;
                        let index = y * SIDE + x;
                        if z <= depth[index] {
                            continue;
                        }
                        let n = (a.n * h + b.n * f + c.n * g).normalize_or_zero();
                        if let Some(color) = paint.color(a.uv * h + b.uv * f + c.uv * g, n) {
                            depth[index] = z;
                            result[4 * index..4 * index + 4].copy_from_slice(&color);
                        }
                    }
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_surface_beats_later_draw_and_masked_pixel_reveals_it() {
        let paint = |tint| Paint {
            texture: None,
            tint,
            gloss: 0.,
            mask: false,
        };
        let points = [(-0.8, -0.8), (0.8, -0.8), (0., 0.8)];
        let vertices = [0.2, -0.2]
            .into_iter()
            .flat_map(|z| {
                points.map(|(x, y)| Vertex {
                    p: Vec3::new(x, y, z),
                    n: Vec3::Z,
                    uv: Vec2::ZERO,
                })
            })
            .collect();
        let mut m = Model {
            label: String::new(),
            size: 1.,
            vertices,
            batches: vec![
                (paint(Vec3::X), vec![[0, 1, 2]]),
                (paint(Vec3::Y), vec![[5, 4, 3]]),
            ],
        };
        let center = |m: &Model| {
            let pixels = m.render([0., 0., 1.]);
            let start = 4 * (SIDE / 2 + SIDE * SIDE / 2);
            [pixels[start], pixels[start + 1]]
        };
        let [r, g] = center(&m);
        assert!(r > g);
        m.batches[0].0.texture = Some(image::RgbaImage::new(1, 1));
        m.batches[0].0.mask = true;
        let [r, g] = center(&m);
        assert!(g > r);
    }

    #[test]
    #[ignore = "requires local GDS-C mesh and inspection mount"]
    fn mounted_inventory_rotation() {
        let mut view = Inspect::load(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/hyper-gamedev-suite"),
        )
        .unwrap();
        assert_eq!(view.index.len(), 186);
        let mut seen = std::collections::BTreeSet::new();
        let mut triangles = 0;
        let mut colored = 0;
        let mut turns = 0;
        let started = std::time::Instant::now();
        for (id, mesh) in view.index.clone() {
            if !seen.insert(mesh) {
                continue;
            }
            assert!(view.open(&id, "Local item").unwrap());
            assert!(view.active());
            let model = view.model.as_ref().unwrap();
            triangles += model.batches.iter().map(|(_, s)| s.len()).sum::<usize>();
            let pixels = model.render(view.pose);
            colored += usize::from(pixels.chunks_exact(4).any(|p| p[3] > 0));
            view.turn(0.78, -0.38, 0.);
            let turned = view.model.as_ref().unwrap().render(view.pose);
            turns += usize::from(pixels != turned);
            let pose = view.pose;
            view.turn(f32::NAN, 1., 1.);
            assert_eq!(view.pose, pose);
            view.turn(0., 36., 1000.);
            assert_eq!(view.pose[2], 3.5);
            view.reset();
            assert_eq!(view.pose, INITIAL);
        }
        println!(
            "{} inspected, {} visible, {} changed, {} tris in {:?}",
            seen.len(),
            colored,
            turns,
            triangles,
            started.elapsed()
        );
        assert_eq!(
            (seen.len(), colored, turns, triangles),
            (176, 176, 176, 738568)
        );
        let ctx = egui::Context::default();
        crate::showcase_hud::golden::fonts(&ctx);
        let frame = ctx.run_ui(egui::RawInput::default(), |ui| view.draw(ui, None, true));
        assert!(!frame.shapes.is_empty() && !view.dirty && view.image.is_some());
        assert!(!view.open("missing", "").unwrap());
        assert!(!view.active() && view.image.is_none());
    }
}
