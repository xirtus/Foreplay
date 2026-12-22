// SPDX-License-Identifier: MPL-2.0
//! Procedural twig opacity, pigment variation and vein ridges. One broadleaf
//! and one conifer branch are shared by every crown. All geometry is fixed in
//! the tree's frame, so branches have parallax and cast their own silhouettes.
use bevy_math::{Vec2, vec2};
use image::{Rgba, RgbaImage};
use wgpu::*;

const SIZE: u32 = 512;
const LEVELS: u32 = SIZE.ilog2() + 1;

struct Ink {
    image: RgbaImage,
    seed: u32,
}

impl Ink {
    fn jitter(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.seed >> 8) as f32) * (1. / 16777216.)
    }

    // Store opacity-premultiplied channels for correct filtering against
    // transparent texels. R is value, G is chlorophyll, B marks the wood.
    fn stroke(&mut self, a: Vec2, b: Vec2, width: f32, pigment: [f32; 3]) {
        let [tone, hue, bark] = pigment;
        let delta = b - a;
        let inv = delta.length_recip();
        let axis = delta * inv;
        let bound = |p: Vec2| p.clamp(Vec2::ZERO, Vec2::splat(SIZE as f32)).as_uvec2();
        let lo = bound(a.min(b) - width);
        let hi = bound(a.max(b) + width + 1.);
        for y in lo.y..hi.y {
            for x in lo.x..hi.x {
                let p = vec2(x as f32 + 0.5, y as f32 + 0.5) - a;
                let t = p.dot(axis) * inv;
                if !(0.0..=1.0).contains(&t) {
                    continue;
                }
                let rib = axis.perp_dot(p) / width;
                let edge = if bark > 0.5 {
                    1. - 0.73 * t
                } else if width < 3. {
                    1. - 0.61 * t * t
                } else {
                    (4. * t * (1. - t)).max(0.).sqrt() * (0.94 + 0.055 * (44. * t).sin())
                };
                let alpha = ((edge - rib.abs()) * width + 0.5).clamp(0., 1.);
                if alpha <= 0. {
                    continue;
                }
                let vein = if rib.abs() < 0.062 { 0.14 } else { 0. };
                let shade = (0.86 + 0.15 * t + 0.14 * rib - 0.11 * rib.abs() + vein) * tone;
                let pixel = self.image.get_pixel_mut(x, y);
                for (dst, src) in pixel.0.iter_mut().zip([shade.min(1.), hue, bark, 1.]) {
                    *dst = (*dst as f32 * (1. - alpha) + src * alpha * 255. + 0.5) as u8;
                }
            }
        }
    }

    fn meadow() -> RgbaImage {
        let mut ink = Ink {
            image: RgbaImage::new(SIZE, SIZE),
            seed: 944_674,
        };
        // Arched grass blades and seed heads. The stem and tip meet at
        // every segment. Individual shoots cross at different heights.
        for i in 0..78 {
            let phase = ink.jitter();
            let x = 90. + 330. * phase;
            let h = 130. + (0.7 + 0.3 * (1. - (phase * 2. - 1.).abs())) * 335. * ink.jitter();
            let bow = (phase - 0.5) * 95. + (ink.jitter() - 0.5) * 132.;
            let thickness = 1.7 + 5.3 * ink.jitter();
            let hue = ink.jitter();
            let mut a = vec2(x, 509.);
            for j in 1..=12 {
                let t = j as f32 / 12.;
                let b = vec2(
                    x + bow * t * t + 19. * t,
                    509. - h * (1.6 * t - 0.60 * t * t),
                );
                let tone = (0.30 + 0.56 * t) * (0.78 + hue * 0.28);
                ink.stroke(a, b, 0.75 + thickness * (1. - t), [tone, hue, 0.]);
                a = b;
            }
            if i % 10 == 0 {
                let direction = vec2(bow / h * 1.6, -1.);
                ink.stroke(a, a + direction * 36., 3., [1., 0.02, 0.]);
                for k in 0..11 {
                    let p = a + direction * (k as f32 * 3.);
                    let s = if k % 2 == 0 { -1. } else { 1. };
                    ink.stroke(p, p + vec2(7. * s, -8.), 2.8, [1.1, 0., 0.]);
                }
            }
        }
        ink.image
    }

    fn branch(pine: bool) -> RgbaImage {
        let mut ink = Ink {
            image: RgbaImage::new(SIZE, SIZE),
            seed: 74,
        };
        let spine = |t: f32| vec2(256. + 17. * (5.3 * t).sin() + 6. * t, 502. - 430. * t);
        for i in 0..16 {
            let s = i as f32 / 16.;
            ink.stroke(spine(s), spine(s + 0.0625), 5. - 3.8 * s, [0.55, 0.41, 1.]);
        }
        let count = if pine { 14 } else { 10 };
        for i in 0..count {
            let t = (i as f32 + 0.54) / count as f32;
            let a = spine(t);
            let side = if i % 2 == 0 { -1. } else { 1. };
            let reach = (1. - t * 0.84) * (0.80 + 0.27 * ink.jitter());
            let b = a + vec2(
                side * 213. * reach,
                -(0.31 + ink.jitter() * 0.37) * 203. * reach - 27.,
            );
            ink.stroke(a, b, 2.8 - 0.9 * t, [0.66, 0.37, 1.]);
            let along = (b - a).normalize();
            let across = along.perp();
            let n = if pine { 8 } else { 6 };
            for j in 0..n {
                let u = (j as f32 + 0.31) / n as f32;
                let p = a.lerp(b, u);
                let dir = if j % 2 == 0 { -1. } else { 1. };
                let v = (along * (0.5 + ink.jitter() * 0.6) + across * dir * (1. - u * 0.64))
                    .normalize();
                let c = p + v * (28. + (1. - t) * 41.) * (0.8 + 0.5 * ink.jitter());
                ink.stroke(p, c, 1.6, [0.61, 0.37, 1.]);
                let per = if pine { 15 } else { 3 };
                let value = 0.36 + 0.33 * t + 0.28 * ink.jitter();
                for k in 0..per {
                    let w = (k as f32 + 0.1 + ink.jitter() * 0.85) / per as f32;
                    let x = p.lerp(c, w);
                    let towards = if k % 2 == 0 { v.perp() } else { -v.perp() };
                    let angle = 0.38 + 0.83 * ink.jitter();
                    let len = if pine {
                        10. + 14. * ink.jitter()
                    } else {
                        21. + 20. * ink.jitter()
                    };
                    let width = if pine {
                        0.95 + 0.82 * ink.jitter()
                    } else {
                        6.2 + 5.4 * ink.jitter()
                    };
                    let y = x + len * (towards * angle.sin() + v * angle.cos());
                    let pigment = [
                        value * (0.65 + 0.45 * ink.jitter()),
                        0.23 + ink.jitter() * 0.74,
                        0.,
                    ];
                    ink.stroke(x, y, width, pigment);
                }
            }
        }
        // Leave a margin so a repeat sampler cannot borrow the tip from
        // the other edge of a branch at grazing incidence.
        for (x, y, p) in ink.image.enumerate_pixels_mut() {
            let border = x.min(y).min(SIZE - 1 - x).min(SIZE - 1 - y);
            if border < 4 {
                *p = Rgba([0; 4]);
            }
        }
        ink.image
    }
}

pub(crate) fn texture(device: &Device, queue: &Queue) -> TextureView {
    let tex = device.create_texture(&TextureDescriptor {
        label: Some("Broadleaf and needle sprays"),
        size: Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 3,
        },
        mip_level_count: LEVELS,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for layer in 0..3 {
        let mut pixels = if layer == 2 {
            Ink::meadow()
        } else {
            Ink::branch(layer == 1)
        };
        for mip in 0..LEVELS {
            let width = SIZE >> mip;
            queue.write_texture(
                TexelCopyTextureInfo {
                    mip_level: mip,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    ..tex.as_image_copy()
                },
                pixels.as_raw(),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: None,
                },
                Extent3d {
                    width,
                    height: width,
                    depth_or_array_layers: 1,
                },
            );
            if width > 1 {
                pixels = image::imageops::thumbnail(&pixels, width / 2, width / 2);
            }
        }
    }
    tex.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    })
}

#[test]
fn sprays_have_connected_stems_open_sky_and_distinct_silhouettes() {
    let mut counts = Vec::new();
    for pine in [true, false] {
        let img = Ink::branch(pine);
        assert_eq!(img, Ink::branch(pine));
        let n = img.pixels().filter(|p| p[3] > 0).count();
        eprintln!("needles={pine} ink pixels {n}");
        assert!((32000..85000).contains(&n), "{n}");
        assert!(img.pixels().any(|p| p[2] == 255));
        assert!(
            img.rows()
                .skip(120)
                .take(350)
                .all(|mut row| row.any(|p| p[3] == 255))
        );
        counts.push(n);
    }
    assert_ne!(counts[0], counts[1]);
}
