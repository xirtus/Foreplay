// SPDX-License-Identifier: MPL-2.0
//! Local surface field in world space. The red channel is the same
//! drainage function sampled by the wheels. Green captures static indirect
//! occlusion and blue tracks the shallow-water shelf for breaking surf.
use foreplay_player::showcase::{
    Game,
    api::{Item, LabView, Shape},
    terrain,
};
use wgpu::*;

const W: usize = 512;
const H: usize = 1024;

pub(crate) struct Conditions {
    tex: Texture,
    pub view: TextureView,
}

impl Conditions {
    pub(crate) fn new(device: &Device) -> Self {
        let tex = device.create_texture(&TextureDescriptor {
            label: Some("Course wetness, canopy and shelf depth"),
            size: Extent3d {
                width: W as u32,
                height: H as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        Self { tex, view }
    }
    pub(crate) fn prepare(&self, queue: &Queue, game: Game, view: &LabView) {
        let data = Layer::bake(game, view);
        queue.write_texture(
            self.tex.as_image_copy(),
            bytemuck::cast_slice(&data.pixels),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((4 * W) as u32),
                rows_per_image: None,
            },
            self.tex.size(),
        );
    }
}

struct Layer {
    bounds: [f32; 4],
    pixels: Vec<[u8; 4]>,
}
impl Layer {
    fn bake(game: Game, view: &LabView) -> Self {
        let [x0, z0, width, depth] = terrain::region(game);
        let mut layer = Self {
            bounds: [x0, z0, width, depth],
            pixels: vec![[0, 0, 0, 255]; W * H],
        };
        for item in &view.items {
            if game == Game::Driving && item.shape == Shape::Box && item.color == 0x306584 {
                layer.drainage(item);
            }
            if item.shape == Shape::Tree && game != Game::Flying {
                let x = item.position.x;
                let outward = if game == Game::Driving {
                    x.signum() * 3.
                } else {
                    0.
                };
                layer.shade(
                    x + outward,
                    item.position.z,
                    if game == Game::Driving { 4. } else { 1.75 },
                );
            }
        }
        // Rasterize only triangles which could touch water. This avoids
        // hundreds of thousands of generic CPU height queries at load time.
        terrain::emit(game, |p, _| {
            if p.iter().all(|v| v.y > -0.5) || p.iter().all(|v| v.y < -2.7) {
                return;
            }
            let [a, b, c] = p;
            let u = b - a;
            let v = c - a;
            let area = u.x * v.z - v.x * u.z;
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            layer.visit(lo.x, lo.z, hi.x, hi.z, |x, z, t| {
                let s = ((x - a.x) * v.z - (z - a.z) * v.x) / area;
                let r = ((z - a.z) * u.x - (x - a.x) * u.z) / area;
                if s >= 0. && r >= 0. && s + r <= 1. {
                    let y = a.y + s * u.y + r * v.y;
                    t[2] = (255. * (1. - (y + 1.46).abs() / 0.98).clamp(0., 1.)) as u8;
                }
            });
        });
        layer
    }
    fn visit(
        &mut self,
        x0: f32,
        z0: f32,
        x1: f32,
        z1: f32,
        mut f: impl FnMut(f32, f32, &mut [u8; 4]),
    ) {
        let [x, z, w, d] = self.bounds;
        let du = w / W as f32;
        let dv = d / H as f32;
        let sx = ((x0 - x) / du) as usize;
        let sz = ((z0 - z) / dv) as usize;
        let ex = (((x1 - x) / du).ceil() as usize).min(W);
        let ez = (((z1 - z) / dv).ceil() as usize).min(H);
        for j in sz..ez {
            for i in sx..ex {
                f(
                    x + (i as f32 + 0.5) * du,
                    z + (j as f32 + 0.5) * dv,
                    &mut self.pixels[j * W + i],
                );
            }
        }
    }
    fn drainage(&mut self, item: &Item) {
        let p = item.position;
        let size = item.size;
        let a = p - size * 0.5;
        let b = p + size * 0.5;
        self.visit(a.x, a.z, b.x, b.z, |x, z, t| {
            let a = (255. * terrain::wetness(x, z, p, size)).round() as u8;
            t[0] = t[0].max(a);
        });
    }
    fn shade(&mut self, x: f32, z: f32, r: f32) {
        self.visit(x - r, z - r, x + r, z + r, |i, j, t| {
            let s = (1. - ((x - i).powi(2) + (z - j).powi(2)) / (r * r)).max(0.);
            t[1] = t[1].max((s * s * 255.) as u8);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::showcase::Session;
    #[test]
    fn drainage_is_the_ir_grip_field_at_every_texel() {
        let game = Game::Driving;
        let view = Session::new(game, false).unwrap().view();
        let data = Layer::bake(game, &view);
        let zones = view
            .items
            .iter()
            .filter(|it| it.color == 0x306584)
            .collect::<Vec<_>>();
        assert_eq!(zones.len(), 2);
        let [x, z, w, d] = data.bounds;
        let mut wet = 0usize;
        for (i, p) in data.pixels.iter().enumerate() {
            let u = x + ((i % W) as f32 + 0.5) * (w / W as f32);
            let v = z + ((i / W) as f32 + 0.5) * (d / H as f32);
            let expected = zones
                .iter()
                .map(|zone| terrain::wetness(u, v, zone.position, zone.size))
                .fold(0.0_f32, f32::max);
            assert!((p[0] as f32 / 255. - expected).abs() <= 0.5 / 255. + 1e-6);
            wet += usize::from(p[0] > 150);
        }
        assert!(wet > 650);
        assert!(data.pixels.iter().any(|p| p[1] > 110));
        assert!(data.pixels.iter().any(|p| p[2] > 220));
    }
}
