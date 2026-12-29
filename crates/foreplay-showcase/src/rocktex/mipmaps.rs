// SPDX-License-Identifier: GPL-3.0-only
//! Shared box filter for the island's albedo, normal and material arrays.
use image::{Rgba, RgbaImage};

/// Full mip chain of a wrapping RGBA8 image. The sRGB path averages in linear light.
pub fn mips(img: &RgbaImage, srgb: bool) -> Vec<RgbaImage> {
    mip_chain(img.clone(), srgb).collect()
}

/// Take ownership of level zero and keep at most two levels in flight.
/// Each channel has just 256 possible inputs. Evaluate the original transfer
/// function once for each byte. Keep the sample order and output rounding.
pub(crate) fn mip_chain(img: RgbaImage, srgb: bool) -> impl Iterator<Item = RgbaImage> {
    let decode: [f32; 256] = std::array::from_fn(|v| {
        let x = v as f32 / 255.0;
        if srgb { x.powf(2.2) } else { x }
    });
    std::iter::successors(Some(img), move |cur| {
        if cur.width() <= 1 {
            return None;
        }
        let encode = |sum: f32| {
            let v = sum / 4.0;
            let v = if srgb { v.max(0.0).powf(1.0 / 2.2) } else { v };
            (v * 255.0).round().clamp(0.0, 255.0) as u8
        };
        let (w, h) = ((cur.width() / 2).max(1), (cur.height() / 2).max(1));
        Some(RgbaImage::from_fn(w, h, |x, y| {
            let mut acc = [0.0f32; 4];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = cur.get_pixel(
                    (x * 2 + dx).min(cur.width() - 1),
                    (y * 2 + dy).min(cur.height() - 1),
                );
                for k in 0..3 {
                    acc[k] += decode[p[k] as usize];
                }
                acc[3] += p[3] as f32 / 255.0;
            }
            Rgba([
                encode(acc[0]),
                encode(acc[1]),
                encode(acc[2]),
                ((acc[3] / 4.0) * 255.0).round() as u8,
            ])
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_stream_matches_direct_transfer_and_rounding_for_every_byte() {
        let img = RgbaImage::from_fn(32, 32, |x, y| {
            let a = ((x / 2) + (y / 2) * 16) as u8;
            let b = a.wrapping_add(((x % 2) * 73 + (y % 2) * 41) as u8);
            Rgba([a, b, 255 - b, b])
        });
        for srgb in [false, true] {
            let mut stream = mip_chain(img.clone(), srgb);
            let mut parent = stream.next().unwrap();
            assert_eq!(parent, img);
            for next in stream {
                let w = parent.width() / 2;
                assert_eq!(next.dimensions(), (w, w));
                for (x, y, pixel) in next.enumerate_pixels() {
                    for k in 0..4 {
                        let gamma = k != 3 && srgb;
                        let mut sum = 0.0f32;
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let t = parent.get_pixel(x * 2 + dx, y * 2 + dy)[k] as f32 / 255.0;
                            sum += if gamma { t.powf(2.2) } else { t };
                        }
                        let mean = sum / 4.0;
                        let direct = if gamma { mean.powf(1.0 / 2.2) } else { mean };
                        assert_eq!(pixel[k], (direct * 255.0).round() as u8);
                    }
                }
                parent = next;
            }
            assert_eq!(parent.dimensions(), (1, 1));
        }
    }
}
