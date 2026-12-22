// SPDX-License-Identifier: MPL-2.0
//! Draw three original branch/leaf distributions once in local coordinates.
//! Premultiplied masks keep the pigment independent of alpha in the mip chain.
use super::*;
use bevy_math::vec2;

const N: u32 = 512;
const MIPS: u32 = N.ilog2() + 1;
type Pigment = [f32; 3];
struct Sheet {
    pixels: Vec<[u8; 4]>,
    sequence: u32,
}
impl Sheet {
    fn rand(&mut self) -> f32 {
        self.sequence = self.sequence.wrapping_add(1);
        fraction(self.sequence)
    }
    // Scan across the minor axis with a half-pixel rolloff. Vary pigment
    // either side of a broad leaf's ridge and taper needles toward the tip.
    fn stroke(&mut self, start: Vec2, end: Vec2, radii: [f32; 2], pigment: Pigment, leaf: bool) {
        let v = end - start;
        let length = v.length();
        if length < 0.01 {
            return;
        }
        let dir = v / length;
        let w = dir.perp();
        let radius = radii[0].max(radii[1]) + 1.;
        let min = (start.min(end) - radius)
            .floor()
            .max(Vec2::splat(3.))
            .as_uvec2();
        let max = (start.max(end) + radius)
            .ceil()
            .min(Vec2::splat((N - 3) as f32))
            .as_uvec2();
        for y in min.y..max.y {
            for x in min.x..max.x {
                let d = vec2(x as f32 + 0.5, y as f32 + 0.5) - start;
                let t = dir.dot(d) / length;
                if !(0.0..=1.0).contains(&t) {
                    continue;
                }
                let side = w.dot(d);
                let r = if leaf {
                    radii[0] * (4. * t * (1. - t)).sqrt() * (1.21 - 0.42 * t)
                } else {
                    radii[0] + (radii[1] - radii[0]) * t
                };
                let a = (r + 0.5 - side.abs()).clamp(0., 1.);
                if a == 0. {
                    continue;
                }
                let value = if leaf && side.abs() < 0.71 {
                    0.99
                } else {
                    pigment[0] * (if side > 0. { 0.94 } else { 0.76 }) + 0.098 * t
                };
                let pixel = &mut self.pixels[(y * N + x) as usize];
                for (out, c) in pixel
                    .iter_mut()
                    .zip([value.min(1.), pigment[1], pigment[2], 1.])
                {
                    *out = (c * 255. * a + (1. - a) * f32::from(*out) + 0.5) as u8;
                }
            }
        }
    }
    fn branch(&mut self, needles: bool) {
        let twig = [0.64, 0.34, 1.];
        let trunk = |t: f32| vec2(256. + t * (22. * (t * 6.).sin() + 7.), 507. - 427. * t);
        let n = if needles { 14 } else { 10 };
        for i in 0..n {
            let a = trunk(i as f32 / n as f32);
            let b = trunk((i + 1) as f32 / n as f32);
            self.stroke(
                a,
                b,
                [
                    3.3 - 2.6 * i as f32 / n as f32,
                    3.1 - 2.6 * i as f32 / n as f32,
                ],
                twig,
                false,
            );
        }
        for i in 0..n {
            let t = 0.035 + (i as f32 + 0.16 * self.rand()) / n as f32;
            let side = if i % 2 == 0 { -1. } else { 1. };
            let p = trunk(t);
            let arm = vec2(
                side * (167. - t * 125.) * (0.76 + 0.44 * self.rand()),
                -(82. + 52. * self.rand()) * (1. - t * 0.46),
            );
            let q = p + arm;
            let d = arm.normalize();
            let w = d.perp();
            self.stroke(p, q, [1.74, 0.75], twig, false);
            let count = if needles { 8 } else { 6 };
            for j in 0..count {
                let u = (j as f32 + 0.88) / count as f32;
                let a = p + arm * u;
                let v = (d * (0.39 + 0.52 * self.rand()) + w * if j % 2 == 0 { 1. } else { -1. })
                    .normalize();
                let tone = 0.56 + 0.18 * t + 0.26 * self.rand();
                let hue = 0.16 + 0.82 * self.rand();
                let end = a + v * (31. + self.rand() * 29.);
                self.stroke(a, end, [1., 0.61], twig, false);
                if needles {
                    for k in 0..17 {
                        let root = a.lerp(end, k as f32 / 17.);
                        let slope = if k % 2 == 0 { 1. } else { -1. };
                        let tip = root
                            + (v * (0.48 + 0.46 * self.rand()) + v.perp() * slope)
                                * (10. + 14. * self.rand());
                        let radius = 1. + self.rand() * 0.87;
                        self.stroke(root, tip, [radius, 0.33], [tone, hue, 0.], false);
                    }
                } else {
                    for k in 0..3 {
                        let root = a.lerp(end, 0.36 + 0.31 * k as f32);
                        let tip = root
                            + (v + v.perp() * (1. - k as f32) * 0.85) * (22. + 18. * self.rand());
                        let radius = 6.9 + 4. * self.rand();
                        self.stroke(root, tip, [radius, 0.], [tone, hue, 0.], true);
                    }
                }
            }
        }
    }
    fn patch(&mut self) {
        for i in 0..48 {
            let s = self.rand() - 0.5;
            let root = vec2(256. + s * 279., 510.);
            let h = (198. + 235. * self.rand()) * (1. - s.abs() * 0.52);
            let wind = vec2(s * 113. + 100. * (self.rand() - 0.5), 0.);
            let r = 2.1 + self.rand() * 3.25;
            let hue = 0.28 + 0.65 * self.rand();
            let mut a = root;
            for j in 1..=8 {
                let t = j as f32 / 8.;
                let b = root + wind * t * t - Vec2::Y * h * t * (1.33 - 0.33 * t);
                self.stroke(
                    a,
                    b,
                    [r * (1.13 - t), r * (1.01 - t)],
                    [0.28 + t * 0.71, hue, 0.],
                    false,
                );
                a = b;
            }
            if i % 15 == 1 {
                for k in 0..8 {
                    let q = a + (wind * 0.004 - Vec2::Y) * (k as f32 * 2.6);
                    let b = q + vec2(if k % 2 == 0 { 4. } else { -4. }, -9.);
                    self.stroke(q, b, [1.4, 0.5], [1., 0., 0.], false);
                }
            }
        }
    }
}

fn layer(id: u32) -> Vec<[u8; 4]> {
    let mut ink = Sheet {
        pixels: vec![[0; 4]; (N * N) as usize],
        sequence: 178953 + id * 7265,
    };
    if id == 2 {
        ink.patch()
    } else {
        ink.branch(id == 1)
    }
    ink.pixels
}
pub(super) fn texture(d: &Device, q: &Queue) -> TextureView {
    let tex = d.create_texture(&TextureDescriptor {
        label: Some("Canopy, conifer, meadow"),
        size: Extent3d {
            width: N,
            height: N,
            depth_or_array_layers: 3,
        },
        mip_level_count: MIPS,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for z in 0..3 {
        let mut pixels = layer(z);
        for mip in 0..MIPS {
            let n = N >> mip;
            q.write_texture(
                TexelCopyTextureInfo {
                    mip_level: mip,
                    origin: Origin3d { x: 0, y: 0, z },
                    ..tex.as_image_copy()
                },
                bytemuck::cast_slice(&pixels),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(n * 4),
                    rows_per_image: None,
                },
                Extent3d {
                    width: n,
                    height: n,
                    depth_or_array_layers: 1,
                },
            );
            let w = n as usize;
            for y in 0..w / 2 {
                for x in 0..w / 2 {
                    let k = 2 * (y * w + x);
                    pixels[y * (w / 2) + x] = std::array::from_fn(|i| {
                        (([k, k + 1, k + w, k + w + 1]
                            .into_iter()
                            .map(|j| u16::from(pixels[j][i]))
                            .sum::<u16>()
                            + 2)
                            / 4) as u8
                    });
                }
            }
            pixels.truncate((w / 2) * (w / 2));
        }
    }
    tex.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    })
}
#[test]
fn open_sky_and_finite_pigments() {
    for id in 0..3 {
        let p = layer(id);
        let n = p.iter().filter(|p| p[3] >= 100).count();
        eprintln!("spray {id}: {n}");
        assert!((17000..125000).contains(&n));
        assert!(
            p.iter()
                .all(|x| x[0] <= x[3] && x[1] <= x[3] && x[2] <= x[3])
        );
        assert_eq!(layer(id), p);
    }
}
