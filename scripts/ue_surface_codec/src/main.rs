// SPDX-License-Identifier: GPL-3.0-only
//! Offline subprocess for local UE editor bulk. No runtime linkage.
//! Mirrors the compressed-buffer envelope (Core/Private/Compression/CompressedBuffer.cpp).
use std::io::{self, Read, Write};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LIMIT: usize = 512 << 20;
fn decode(data: &[u8]) -> Result<Vec<u8>> {
    let bad = "invalid compressed buffer";
    let h = data.get(..64).ok_or(bad)?;
    let word = |i: usize| u32::from_be_bytes(h[i..i + 4].try_into().unwrap()) as usize;
    let long = |i: usize| u64::from_be_bytes(h[i..i + 8].try_into().unwrap());
    if word(0) != 0xb7756362 || long(16) > LIMIT as u64 || long(24) != data.len() as u64 {
        return Err(bad.into());
    }
    let size = long(16) as usize;
    let n = word(12);
    let mut output = Vec::with_capacity(size);
    match h[8] {
        0 if n == 1 && size == data.len() - 64 && crc32fast::hash(&h[8..]) as usize == word(4) => {
            output.extend_from_slice(&data[64..]);
        }
        3 if (10..=26).contains(&h[11]) && n == size.div_ceil(1 << h[11]) => {
            let mut at = 64 + n * 4;
            if at > data.len() || crc32fast::hash(&data[8..at]) as usize != word(4) {
                return Err(bad.into());
            }
            let mut decoder = oozextract::Extractor::new();
            for entry in data[64..at].chunks_exact(4) {
                let count = u32::from_be_bytes(entry.try_into()?) as usize;
                let block = (size - output.len()).min(1 << h[11]);
                if count == 0 || count > block || count > data.len() - at {
                    return Err(bad.into());
                }
                let source = &data[at..at + count];
                if count == block {
                    output.extend_from_slice(source);
                } else {
                    let start = output.len();
                    output.resize(start + block, 0);
                    if decoder.read_from_slice(source, &mut output[start..])? != block {
                        return Err(bad.into());
                    }
                }
                at += count;
            }
            if at != data.len() {
                return Err(bad.into());
            }
        }
        _ => return Err("unsupported compressed buffer".into()),
    }
    if output.len() != size || blake3::hash(&output).as_bytes() != &h[32..64] {
        return Err("bulk digest mismatch".into());
    }
    Ok(output)
}
fn main() -> Result<()> {
    let mut data = Vec::new();
    io::stdin()
        .take((LIMIT + 1) as u64)
        .read_to_end(&mut data)?;
    if data.len() > LIMIT {
        return Err("input exceeds cap".into());
    }
    let raw = decode(&data)?;
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let out = match &args[..] {
        [] => raw,
        [op, w, h, fmt, src]
            if matches!(
                op.as_str(),
                "tex" | "tex-linear" | "tex-full" | "screen" | "icon"
            ) =>
        {
            texture(
                raw,
                w.parse()?,
                h.parse()?,
                fmt,
                src,
                op == "tex-linear",
                match op.as_str() {
                    "tex-full" => 16384,
                    "screen" => 2048,
                    "icon" => 128,
                    _ => 512,
                },
            )?
        }
        _ => return Err("unknown arguments".into()),
    };
    io::stdout().write_all(&out)?;
    Ok(())
}

// Mirrors FImageCoreDelta::AddSplitStridedViewsForDelta and DoTransform
// (ImageCore/Private/ImageCoreDelta.cpp). Prediction resets at each strip's
// row group, whose height depends on that strip's width, including the last.
fn restore(bytes: &mut [u8], w: usize, h: usize, channels: usize) {
    let row = w * channels;
    let parts = row.div_ceil(4096);
    let step = if row <= 4096 || w * h <= 136 * 136 {
        row
    } else {
        ((row + parts / 2) / parts).next_multiple_of(64)
    };
    for x in (0..row).step_by(step) {
        let len = step.min(row - x);
        let mut cuts = (len / channels * h / 32768).max(1);
        while cuts > 512 {
            cuts /= 2;
        }
        let rows = h.div_ceil(cuts);
        for y in 1..h {
            if y % rows != 0 {
                let offset = y * row + x;
                if channels == 8 {
                    for i in (offset..offset + len).step_by(2) {
                        let word = |j| u16::from_le_bytes([bytes[j], bytes[j + 1]]);
                        let sum = word(i).wrapping_add(word(i - row));
                        bytes[i..i + 2].copy_from_slice(&sum.to_le_bytes());
                    }
                    continue;
                }
                for i in offset..offset + len {
                    bytes[i] = bytes[i].wrapping_add(bytes[i - row]);
                }
            }
        }
    }
}
fn texture(
    mut data: Vec<u8>,
    w: u32,
    h: u32,
    fmt: &str,
    src: &str,
    as_linear: bool,
    limit: u32,
) -> Result<Vec<u8>> {
    use image::{GenericImageView, RgbaImage};
    if w == 0 || h == 0 || w > 16384 || h > 16384 || w as u64 * h as u64 > 67108864 {
        return Err("texture dimensions".into());
    }
    let pixels = (w * h) as usize;
    let mut image = match src {
        "TSCF_PNG" | "TSCF_JPEG" => {
            let mut reader =
                image::ImageReader::new(io::Cursor::new(data)).with_guessed_format()?;
            let mut limits = image::Limits::default();
            limits.max_image_width = Some(w);
            limits.max_image_height = Some(h);
            limits.max_alloc = Some(LIMIT as u64);
            reader.limits(limits);
            let img = reader.decode()?;
            if img.dimensions() != (w, h) {
                return Err("image dimensions".into());
            }
            img.into_rgba8()
        }
        "TSCF_None" | "TSCF_UEDELTA" => {
            let channels = match fmt {
                "TSF_BGRA8" => 4,
                "TSF_G8" => 1,
                "TSF_RGBA16" | "TSF_RGBA16F" => 8,
                _ => return Err("pixel format".into()),
            };
            if data.len() < pixels * channels {
                return Err("short image".into());
            }
            data.truncate(pixels * channels);
            if src == "TSCF_UEDELTA" {
                restore(&mut data, w as usize, h as usize, channels);
            }
            if channels == 8 {
                for n in 0..pixels * 4 {
                    let word = u16::from_le_bytes([data[2 * n], data[2 * n + 1]]);
                    let linear = if fmt == "TSF_RGBA16F" {
                        half::f16::from_bits(word).to_f32()
                    } else {
                        word as f32 / 65535.
                    };
                    if !linear.is_finite() {
                        return Err("nonfinite sample".into());
                    }
                    let v = linear.clamp(0., 1.);
                    let encoded = if as_linear || n % 4 == 3 {
                        v
                    } else if v <= 0.0031308 {
                        v * 12.92
                    } else {
                        1.055 * v.powf(1. / 2.4) - 0.055
                    };
                    data[n] = (encoded * 255.).round() as u8;
                }
                data.truncate(pixels * 4);
            } else if channels == 1 {
                data = data.into_iter().flat_map(|v| [v, v, v, 255]).collect();
            } else {
                for pixel in data.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
            }
            RgbaImage::from_raw(w, h, data).ok_or("invalid image")?
        }
        _ => return Err("source format".into()),
    };
    let m = w.max(h);
    if m > limit {
        image = image::imageops::thumbnail(&image, (w * limit / m).max(1), (h * limit / m).max(1));
    }
    let mut out = b"FPUETEX1".to_vec();
    out.extend(image.width().to_le_bytes());
    out.extend(image.height().to_le_bytes());
    out.extend(image.as_raw());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_rows() {
        // 2049 BGRA pixels split into 688,688,673. All cuts need a
        // predictor reset, including the short rightmost strip.
        let mut bytes = vec![1; 2049 * 4 * 192];
        restore(&mut bytes, 2049, 192, 4);
        for (x, rows) in [(0, 48), (688, 48), (2048, 64)] {
            for y in 0..192 {
                assert_eq!(bytes[(y * 2049 + x) * 4], (1 + y % rows) as u8);
            }
        }
    }
    #[test]
    fn swizzle_delta_and_bounds() {
        let data = [2, 4, 255, 250, 255, 6, 1, 10].to_vec();
        let out = texture(data, 1, 2, "TSF_BGRA8", "TSCF_UEDELTA", false, 512).unwrap();
        assert_eq!(&out[16..], &[255, 4, 2, 250, 0, 10, 1, 4]);
        assert!(texture(vec![], 1, 2, "TSF_BGRA8", "TSCF_None", false, 512).is_err());
    }
    #[test]
    fn reject_changed_header_and_body() {
        let mut b = vec![0; 64];
        b[0..4].copy_from_slice(&0xb7756362u32.to_be_bytes());
        b[15] = 1;
        b[23] = 1;
        b[31] = 65;
        b[32..].copy_from_slice(blake3::hash(&[5]).as_bytes());
        let crc = crc32fast::hash(&b[8..]);
        b[4..8].copy_from_slice(&crc.to_be_bytes());
        b.push(5);
        assert_eq!(decode(&b).unwrap(), [5]);
        for i in [1, 4, 8, 16, 24, 32, 64] {
            b[i] ^= 1;
            assert!(decode(&b).is_err());
            b[i] ^= 1;
        }
    }
}
