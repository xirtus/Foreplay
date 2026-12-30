// SPDX-License-Identifier: GPL-3.0-only
//! Shared box filter for the island's albedo, normal and material arrays.
use image::{Rgba, RgbaImage};
use std::sync::OnceLock;

/// Shared 8-bit sRGB / linear transfer tables with exact 4096-bin interval encoding.
/// Multiplying/dividing by 4096 (`2^12`) is exact for normal `f32`, so when both
/// bin edges round to the same `u8`, monotonicity guarantees bit-exact output.
struct MipLut {
    decode_srgb: [f32; 256],
    decode_unorm: [f32; 256],
    encode_srgb_round: [[u8; 2]; 4096],
}

impl MipLut {
    fn get() -> &'static Self {
        static LUT: OnceLock<MipLut> = OnceLock::new();
        LUT.get_or_init(|| {
            let decode_unorm: [f32; 256] = std::array::from_fn(|v| v as f32 / 255.0);
            let decode_srgb: [f32; 256] = std::array::from_fn(|v| decode_unorm[v].powf(2.2));
            let enc = |x: f32| (x.max(0.0).powf(1.0 / 2.2) * 255.0).round().clamp(0.0, 255.0) as u8;
            let encode_srgb_round: [[u8; 2]; 4096] =
                std::array::from_fn(|b| [enc(b as f32 / 4096.0), enc((b + 1) as f32 / 4096.0)]);
            Self {
                decode_srgb,
                decode_unorm,
                encode_srgb_round,
            }
        })
    }

    #[inline]
    fn encode_srgb(&self, v: f32) -> u8 {
        if (0.0..1.0).contains(&v) {
            let [lo, hi] = self.encode_srgb_round[(v * 4096.0) as usize];
            if lo == hi {
                return lo;
            }
        }
        (v.max(0.0).powf(1.0 / 2.2) * 255.0).round().clamp(0.0, 255.0) as u8
    }
}

/// Total byte size of one square/rectangular RGBA8 mip chain down to `w <= 1`.
pub(crate) fn mip_chain_bytes(w0: u32, h0: u32) -> usize {
    if w0 == 0 || h0 == 0 {
        return 0;
    }
    let mut total = 0usize;
    let (mut cw, mut ch) = (w0 as usize, h0 as usize);
    loop {
        total += cw * ch * 4;
        if cw <= 1 {
            break;
        }
        cw = (cw / 2).max(1);
        ch = (ch / 2).max(1);
    }
    total
}

/// Write mip 0 and every generated level down to `1x1` into `dst` (exact length
/// [`mip_chain_bytes`]), avoiding per-level `RgbaImage` allocations and keeping
/// exact transfer rounding.
pub(crate) fn write_mips_into(dst: &mut [u8], img: RgbaImage, srgb: bool) {
    let (w0, h0) = img.dimensions();
    if w0 == 0 || h0 == 0 {
        return;
    }
    let mut levels = Vec::with_capacity(16);
    let mut total_bytes = 0usize;
    let (mut cw, mut ch) = (w0 as usize, h0 as usize);
    loop {
        levels.push((total_bytes, cw, ch));
        total_bytes += cw * ch * 4;
        if cw <= 1 {
            break;
        }
        cw = (cw / 2).max(1);
        ch = (ch / 2).max(1);
    }
    debug_assert_eq!(dst.len(), total_bytes);
    let base_raw = img.as_raw();
    dst[..base_raw.len()].copy_from_slice(base_raw);
    drop(img);
    let lut = MipLut::get();
    let decode = if srgb { &lut.decode_srgb } else { &lut.decode_unorm };
    for lvl in 1..levels.len() {
        let (prev_off, pw, ph) = levels[lvl - 1];
        let (cur_off, nw, nh) = levels[lvl];
        let (left, right) = dst.split_at_mut(cur_off);
        let prev = &left[prev_off..prev_off + pw * ph * 4];
        let next = &mut right[..nw * nh * 4];
        let pw4 = pw * 4;
        let nw4 = nw * 4;
        let x_max = pw - 1;
        let y_max = ph - 1;
        for y in 0..nh {
            let r0 = &prev[(y * 2).min(y_max) * pw4..];
            let r1 = &prev[(y * 2 + 1).min(y_max) * pw4..];
            let dst_row = &mut next[y * nw4..(y + 1) * nw4];
            for x in 0..nw {
                let x0 = (x * 2).min(x_max) * 4;
                let x1 = (x * 2 + 1).min(x_max) * 4;
                let p00 = &r0[x0..x0 + 4];
                let p10 = &r0[x1..x1 + 4];
                let p01 = &r1[x0..x0 + 4];
                let p11 = &r1[x1..x1 + 4];
                let a0 = decode[p00[0] as usize]
                    + decode[p10[0] as usize]
                    + decode[p01[0] as usize]
                    + decode[p11[0] as usize];
                let a1 = decode[p00[1] as usize]
                    + decode[p10[1] as usize]
                    + decode[p01[1] as usize]
                    + decode[p11[1] as usize];
                let a2 = decode[p00[2] as usize]
                    + decode[p10[2] as usize]
                    + decode[p01[2] as usize]
                    + decode[p11[2] as usize];
                let a3 = lut.decode_unorm[p00[3] as usize]
                    + lut.decode_unorm[p10[3] as usize]
                    + lut.decode_unorm[p01[3] as usize]
                    + lut.decode_unorm[p11[3] as usize];
                let out_px = &mut dst_row[x * 4..x * 4 + 4];
                if srgb {
                    out_px[0] = lut.encode_srgb(a0 / 4.0);
                    out_px[1] = lut.encode_srgb(a1 / 4.0);
                    out_px[2] = lut.encode_srgb(a2 / 4.0);
                } else {
                    out_px[0] = ((a0 / 4.0) * 255.0).round().clamp(0.0, 255.0) as u8;
                    out_px[1] = ((a1 / 4.0) * 255.0).round().clamp(0.0, 255.0) as u8;
                    out_px[2] = ((a2 / 4.0) * 255.0).round().clamp(0.0, 255.0) as u8;
                }
                out_px[3] = ((a3 / 4.0) * 255.0).round() as u8;
            }
        }
    }
}

/// Append mip 0 and every generated level down to `1x1` directly into `out`.
#[cfg(test)]
pub(crate) fn append_mips_into(out: &mut Vec<u8>, img: RgbaImage, srgb: bool) {
    let extra = mip_chain_bytes(img.width(), img.height());
    let start = out.len();
    out.resize(start + extra, 0);
    write_mips_into(&mut out[start..start + extra], img, srgb);
}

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
        let lut = MipLut::get();
        for b in 0..4096usize {
            let lo = b as f32 / 4096.0;
            let hi = (b + 1) as f32 / 4096.0;
            assert!(lut.encode_srgb_round[b][0] <= lut.encode_srgb_round[b][1]);
            assert_eq!(
                lut.encode_srgb(lo),
                (lo.max(0.0).powf(1.0 / 2.2) * 255.0).round().clamp(0.0, 255.0) as u8
            );
            assert_eq!(
                lut.encode_srgb(hi),
                (hi.max(0.0).powf(1.0 / 2.2) * 255.0).round().clamp(0.0, 255.0) as u8
            );
        }
        for srgb in [false, true] {
            let mut flat = Vec::new();
            append_mips_into(&mut flat, img.clone(), srgb);
            let mut streamed = Vec::new();
            let mut stream = mip_chain(img.clone(), srgb);
            let mut parent = stream.next().unwrap();
            assert_eq!(parent, img);
            streamed.extend_from_slice(parent.as_raw());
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
                streamed.extend_from_slice(next.as_raw());
                parent = next;
            }
            assert_eq!(parent.dimensions(), (1, 1));
            assert_eq!(flat, streamed, "append_mips_into must match mip_chain bit-for-bit (srgb={srgb})");
        }
    }
}
