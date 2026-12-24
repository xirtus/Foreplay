// SPDX-License-Identifier: MPL-2.0
//! Zoomed-in maps use the mounted landscape and a top-down orthographic
//! projection of the local FPUE5MSH sections. The supplied atlas remains
//! the overview and owns the coordinate frame at every zoom.
use super::*;
use bevy_math::{Mat4, Vec3};
use foreplay_player::hyper::ground::mesh;
use std::{collections::BTreeMap, path::PathBuf};

const N: usize = 640;
const SAMPLES: usize = N * N;
const MAX_TRIANGLES: usize = 1_500_000;

struct Tile {
    texture: TextureHandle,
    extent: Rect,
}
pub(super) struct Local {
    meshes: PathBuf,
    bounds: BTreeMap<u32, [[f32; 3]; 2]>,
    paints: BTreeMap<u32, crate::hyper_geometry::Material>,
    tile: Option<Tile>,
    failed: bool,
}
impl Local {
    pub fn load(archive: &Path) -> Result<Self, String> {
        let scene = archive.join("scene");
        let meshes = scene.join("meshes");
        let bounds = serde_json::from_slice(&read(&scene.join("mesh-bounds.json"), 16 << 20)?)
            .map_err(|e| e.to_string())?;
        let paints = serde_json::from_slice(&read(&meshes.join("materials.json"), 16 << 20)?)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            meshes,
            bounds,
            paints,
            tile: None,
            failed: false,
        })
    }

    pub fn reset(&mut self) {
        self.tile = None;
        self.failed = false;
    }
    pub fn paint(&mut self, ui: &egui::Ui, game: &Campaign, map: Rect, uv: Rect, drag: bool) {
        if uv.width() >= 0.12 || self.failed {
            return;
        }
        if !drag
            && self
                .tile
                .as_ref()
                .is_none_or(|t| !t.extent.contains_rect(uv) || t.extent.width() > 2. * uv.width())
        {
            let extent = uv.expand(uv.width() * 0.13);
            match self.make(game, extent) {
                Ok(image) => {
                    let texture =
                        ui.ctx()
                            .load_texture("Local terrain", image, egui::TextureOptions::LINEAR);
                    self.tile = Some(Tile { texture, extent });
                }
                Err(e) => {
                    eprintln!("Could not draw local terrain. Using overview. {e}");
                    self.failed = true;
                    return;
                }
            }
        }
        if let Some(t) = &self.tile {
            let clipped = uv.intersect(t.extent);
            if clipped.is_positive() {
                let rect_in = |outer: Rect, inner: Rect| {
                    let p = (clipped.min - inner.min) / inner.size();
                    Rect::from_min_size(
                        outer.min + p * outer.size(),
                        outer.size() * clipped.size() / inner.size(),
                    )
                };
                ui.painter().image(
                    t.texture.id(),
                    rect_in(map, uv),
                    rect_in(Rect::from_min_size(Pos2::ZERO, Vec2::ONE), t.extent),
                    Color::WHITE,
                );
            }
        }
    }
    fn make(&self, game: &Campaign, rect: Rect) -> Result<egui::ColorImage, String> {
        let atlas = game.atlas.as_ref().ok_or("missing atlas")?;
        let lo = Vec2::from(atlas.bounds[0]);
        let span = Vec2::from(atlas.bounds[1]) - lo;
        let origin = lo + span * rect.min.to_vec2();
        let delta = span * rect.size() / (N as f32);
        if !origin.is_finite() || !delta.is_finite() || delta.x <= 0. || delta.y <= 0. {
            return Err("bad local coordinates".into());
        }
        let water = game.water.map_or(-100., |(_, h, _)| h);
        let mut tile = Raster {
            depth: vec![water; SAMPLES],
            ink: vec![[0, 0, 0]; SAMPLES],
            budget: 24 * SAMPLES,
        };
        for i in 0..SAMPLES {
            let p = origin + (vec2((i % N) as f32, (i / N) as f32) + Vec2::splat(0.5)) * delta;
            let y = game
                .floor
                .landscape
                .as_ref()
                .and_then(|g| g.sample(p.x, p.y))
                .unwrap_or(-50.);
            let shade = if y < water - 2. {
                [35, 77, 102]
            } else if y < water {
                [51, 120, 139]
            } else if y < water + 0.6 {
                [221, 201, 147]
            } else {
                [132, 157, 100]
            };
            tile.depth[i] = y.max(water);
            tile.ink[i] = shade;
        }
        let mut groups = BTreeMap::<u32, Vec<(Mat4, &[u32])>>::new();
        let project = |p: Vec3| (vec2(p.x, p.z) - origin) / delta;
        let mut add = |id, model: Mat4, materials| {
            let Some([a, b]) = self.bounds.get(&id).copied() else {
                return;
            };
            let a = Vec3::from_array(a);
            let b = Vec3::from_array(b);
            let c = project(model.transform_point3((a + b) * 0.5));
            let r = model.x_axis.truncate().abs() * (b.x - a.x)
                + model.y_axis.truncate().abs() * (b.y - a.y)
                + model.z_axis.truncate().abs() * (b.z - a.z);
            let e = vec2(r.x, r.z) * 0.5 / delta;
            if e.max_elem() < 1.6 || (c + e).min_elem() < 0. || (c - e).max_elem() >= N as f32 {
                return;
            }
            groups.entry(id).or_default().push((model, materials))
        };
        let built = game.play.build_draws();
        for (i, p) in game.placements.iter().enumerate() {
            if game.water.is_some_and(|(k, _, _)| i == k) {
                continue;
            }
            add(p.mesh, p.matrix, p.materials.as_slice())
        }
        for (id, transform, materials) in &built {
            add(*id, *transform, materials.as_slice())
        }
        let mut budget = MAX_TRIANGLES;
        let mut file_budget = 32 << 20;
        for (id, instances) in groups {
            let path = self.meshes.join(format!("{id}.fpm"));
            let Ok(meta) = path.symlink_metadata() else {
                continue;
            };
            if !meta.is_file() || meta.len() > file_budget.min(6 << 20) {
                continue;
            }
            let bytes = read(&path, 6 << 20)?;
            file_budget -= bytes.len() as u64;
            let m = mesh::decode(&bytes)?;
            if (m.indices.len() / 12) * instances.len() > budget {
                continue;
            }
            for (tr, overrides) in instances {
                let mut faces = m.faces();
                for part in &m.sections {
                    let tint = self
                        .paints
                        .get(&part.resolve(overrides))
                        .and_then(|mat| mat.tint)
                        .unwrap_or([0.57, 0.49, 0.34]);
                    let mut color = tint.map(|v| (v.max(0.).sqrt() * 189. + 32.).min(248.) as u8);
                    if matches!(id, 7215 | 7216 | 9464) {
                        color = [57, 102, 65];
                    }
                    for facet in faces.by_ref().take(part.range.len() / 3) {
                        budget -= 1;
                        let tri = facet.map(|pt| {
                            let q = tr.transform_point3(pt);
                            (project(q), q.y)
                        });
                        tile.triangle(tri, color)?;
                    }
                }
            }
        }
        Ok(tile.finish(delta.x))
    }
}

struct Raster {
    depth: Vec<f32>,
    ink: Vec<[u8; 3]>,
    budget: usize,
}
impl Raster {
    fn triangle(
        &mut self,
        [(a, z), (b, y), (c, h)]: [(Vec2, f32); 3],
        color: [u8; 3],
    ) -> Result<(), String> {
        let u = b - a;
        let v = c - a;
        let cross = |u: Vec2, v: Vec2| u.x * v.y - u.y * v.x;
        let det = cross(u, v);
        if det.abs() < 0.035 || !det.is_finite() {
            return Ok(());
        }
        let low = a.min(b).min(c).max(Vec2::ZERO);
        let hi = a.max(b).max(c).min(Vec2::splat((N - 1) as f32));
        if (hi - low).min_elem() < 0. {
            return Ok(());
        }
        let x0 = low.x as usize;
        let x1 = hi.x as usize;
        let y0 = low.y as usize;
        let y1 = hi.y as usize;
        let Some(left) = self.budget.checked_sub((x1 - x0 + 1) * (y1 - y0 + 1)) else {
            return Err("Local raster budget exceeded".into());
        };
        self.budget = left;
        for j in y0..=y1 {
            for i in x0..=x1 {
                let w = vec2(i as f32 + 0.5, j as f32 + 0.5) - a;
                let s = cross(w, v) / det;
                let t = cross(u, w) / det;
                if s < 0. || t < 0. || s + t > 1. {
                    continue;
                }
                let pos = i + j * N;
                let z = z + (y - z) * s + (h - z) * t;
                if z >= self.depth[pos] {
                    self.depth[pos] = z;
                    self.ink[pos] = color;
                }
            }
        }
        Ok(())
    }
    fn finish(self, pixel: f32) -> egui::ColorImage {
        let mut image = egui::ColorImage::filled([N, N], INK);
        for i in 0..SAMPLES {
            let x = i % N;
            let y = i / N;
            let h = self.depth[i];
            let left = self.depth[i - usize::from(x > 0)];
            let up = self.depth[i - N * usize::from(y > 0)];
            let back = i - y.min(4) * N - x.min(4);
            let dx = (h - left) / pixel;
            let dy = (h - up) / pixel;
            let solar = 0.23 * (dx + dy).clamp(-1., 1.);
            let shadow = if self.depth[back] > h + pixel * 3. {
                0.64
            } else {
                1.
            };
            let line = if dx.abs().max(dy.abs()) > 2.5 {
                0.68
            } else if h.floor() != left.floor() || h.floor() != up.floor() {
                0.9
            } else {
                1.
            };
            let [r, g, b] =
                self.ink[i].map(|x| (x as f32 * (1. + solar) * line * shadow).min(255.) as u8);
            image.pixels[i] = Color::from_rgb(r, g, b);
        }
        image
    }
}

#[test]
fn raster_preserves_highest_surface_and_clips_to_map() {
    let mut map = Raster {
        depth: vec![-5.; SAMPLES],
        ink: vec![[0; 3]; SAMPLES],
        budget: 2000,
    };
    for y in [2., 5., -1.] {
        map.triangle(
            [
                (vec2(-2., -2.), y),
                (vec2(-2., 18.), y),
                (vec2(18., -2.), y),
            ],
            [6; 3],
        )
        .unwrap();
    }
    assert_eq!(map.depth[0], 5.);
    assert_eq!(map.depth[9 * N + 9], -5.);
    assert!(
        map.triangle(
            [
                (vec2(-2., -2.), 1.),
                (vec2(999., 18.), 1.),
                (vec2(18., 999.), 1.)
            ],
            [0; 3]
        )
        .is_err()
    );
}
