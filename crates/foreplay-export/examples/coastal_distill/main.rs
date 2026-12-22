// SPDX-License-Identifier: GPL-3.0-only
//! Offline measured maps → M-008 shader words. See README.md for addressing.
#[path = "../../../foreplay-render/examples/coastal_gpu/codec.rs"]
mod codec;
mod compare;
mod fit;
use fit::Basis;
use foreplay_core::console_symbolic_math::ChebyshevKanMaterial as Material;
use foreplay_porthost::sha256_hex;
use image::RgbImage;
use serde_json::{Value, json};
use std::{env, fs, io::Write, path::Path};

const SIDE: usize = 1024;
const PACKET: usize = 1520;
const CHANNELS: usize = 9;
// foreplay_render::ntc PBR order. The last two lanes are measured only for ARM.
use codec::LANES;
const NAMES: [&str; CHANNELS] = ["r", "g", "b", "nx", "ny", "nz", "roughness", "ao", "metal"];
type Pixel = [f64; CHANNELS];
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn holdout(x: usize, y: usize) -> bool {
    (4..12).contains(&(x % 16)) && (4..12).contains(&(y % 16))
}

struct Maps {
    diffuse: RgbImage,
    normal: RgbImage,
    surface: RgbImage,
    arm: bool,
}

impl Maps {
    fn sample(&self, x: usize, y: usize) -> Pixel {
        let get = |m: &RgbImage| {
            m.get_pixel(x as u32, y as u32)
                .0
                .map(|c| f64::from(c) / 255.)
        };
        let [r, g, b] = get(&self.diffuse);
        let [nx, ny, nz] = get(&self.normal).map(|c| 2. * c - 1.);
        let [ao, rough, metal] = if self.arm {
            get(&self.surface)
        } else {
            [1., get(&self.surface)[0], 0.]
        };
        [r, g, b, nx, ny, nz, rough, ao, metal]
    }
}

fn load(root: &Path, manifest: &Value, name: &str) -> Result<(Maps, Vec<Value>, usize)> {
    let mut files = Vec::new();
    let mut bytes = 0;
    let mut read = |kind: &str| -> Result<RgbImage> {
        let file = format!("{name}_{kind}_1k.jpg");
        let record = manifest["files"]
            .as_array()
            .ok_or("missing files")?
            .iter()
            .find(|f| f["file"] == file)
            .ok_or("missing attribution")?;
        let data = fs::read(root.join(&file))?;
        if record["license"] != "CC0-1.0"
            || record["bytes"] != data.len()
            || record["sha256"] != sha256_hex(&data)
        {
            return Err(format!("unverified source {file}").into());
        }
        let rgb = image::load_from_memory_with_format(&data, image::ImageFormat::Jpeg)?.into_rgb8();
        if rgb.dimensions() != (SIDE as u32, SIDE as u32) {
            return Err(format!("unexpected size for {file}").into());
        }
        files.push(record.clone());
        bytes += data.len();
        Ok(rgb)
    };
    let arm = name == "rock_07";
    let maps = Maps {
        diffuse: read("diff")?,
        normal: read("nor_gl")?,
        surface: read(if arm { "arm" } else { "rough" })?,
        arm,
    };
    Ok((maps, files, bytes))
}

fn decode(packet: &[u8]) -> Result<Material> {
    if packet.len() != PACKET {
        return Err("invalid packet length".into());
    }
    let words: [u32; 380] =
        std::array::from_fn(|i| u32::from_le_bytes(packet[i * 4..i * 4 + 4].try_into().unwrap()));
    Material::from_packed_words(&words).ok_or_else(|| "invalid binary16 packet".into())
}

#[derive(Default, Clone, Copy)]
struct Window {
    a: f64,
    b: f64,
    aa: f64,
    bb: f64,
    ab: f64,
    error: f64,
}

impl Window {
    fn add(&mut self, x: f64, y: f64) {
        self.a += x;
        self.b += y;
        self.aa += x * x;
        self.bb += y * y;
        self.ab += x * y;
        self.error += (x - y).abs();
    }
    fn ssim(self) -> f64 {
        let x = self.a / 64.;
        let y = self.b / 64.;
        let cov = self.ab / 64. - x * y;
        let var = (self.aa + self.bb) / 64. - x * x - y * y;
        (2. * x * y + 0.0001) * (2. * cov + 0.0009) / ((x * x + y * y + 0.0001) * (var + 0.0009))
    }
}

#[derive(Default)]
struct Scores {
    windows: usize,
    mae: Pixel,
    ssim: Pixel,
}

impl Scores {
    fn add(&mut self, window: [Window; CHANNELS]) {
        self.windows += 1;
        for (k, w) in window.iter().enumerate() {
            self.ssim[k] += w.ssim();
            self.mae[k] += w.error / 64.;
        }
    }
    fn report(&self, n: usize) -> Value {
        let mean =
            |values: Pixel, k: usize| values[..k].iter().sum::<f64>() / (self.windows * k) as f64;
        let channels:serde_json::Map<_,_>=(0..n).map(|i|(NAMES[i].to_string(),json!({
            "ssim":self.ssim[i]/self.windows as f64,"mae":self.mae[i]/self.windows as f64
        }))).collect();
        json!({"channels":channels,"rgb_ssim":mean(self.ssim,3),"rgb_mae":mean(self.mae,3),
            "mean_ssim":mean(self.ssim,n),"mean_mae":mean(self.mae,n)})
    }
}

fn write_new(path: &Path, data: &[u8]) -> Result<()> {
    fs::File::create_new(path)?.write_all(data)?;
    Ok(())
}

fn cook(
    out: &Path,
    name: &str,
    maps: &Maps,
    source_bytes: usize,
    tile: usize,
    basis: &Basis,
) -> Result<Value> {
    let cols = SIDE / tile;
    let file = format!("{name}-{tile}.kan");
    let path = out.join(&file);
    let mut packets = Vec::new();
    let mut means = Vec::new();
    for row in 0..cols {
        for col in 0..cols {
            let (model, mean) = basis.fit(|x, y| maps.sample(col * tile + x, row * tile + y));
            means.push(mean);
            packets.extend(model.packed_words().into_iter().flat_map(u32::to_le_bytes));
        }
    }
    write_new(&path, &packets)?;
    let stored = fs::read(path)?;
    if stored != packets {
        return Err("payload readback failed".into());
    }
    let mut model = Scores::default();
    let mut baseline = Scores::default();
    for (i, packet) in stored.chunks_exact(PACKET).enumerate() {
        let kan = decode(packet)?;
        for oy in (4..tile).step_by(16) {
            for ox in (4..tile).step_by(16) {
                let mut test = [Window::default(); CHANNELS];
                let mut flat = test;
                for y in oy..oy + 8 {
                    for x in ox..ox + 8 {
                        let truth = maps.sample(i % cols * tile + x, i / cols * tile + y);
                        let prediction = kan.sample(basis.uv(x), basis.uv(y), 0., 0.);
                        for (k, lane) in LANES.iter().copied().enumerate() {
                            let v = prediction.0[lane];
                            if !v.is_finite() {
                                return Err("nonfinite runtime sample or gradient".into());
                            }
                            // Measure UNORM samples. Keep overshoot visible to both metrics.
                            let encode = |c: f64| {
                                if (8..=10).contains(&lane) {
                                    0.5 + 0.5 * c
                                } else {
                                    c
                                }
                            };
                            test[k].add(encode(truth[k]), encode(f64::from(v.x)));
                            flat[k].add(encode(truth[k]), encode(means[i][k]));
                        }
                    }
                }
                model.add(test);
                baseline.add(flat);
            }
        }
    }
    let channels = if maps.arm { 9 } else { 7 };
    let bytes = stored.len();
    let decoded = SIDE * SIDE * channels;
    let score = model.report(channels);
    let constant = baseline.report(channels);
    println!(
        "{file} {bytes} B, RGB SSIM {:.5} / {:.5}, RGB MAE {:.5} / {:.5} (fit / tile mean)",
        score["rgb_ssim"].as_f64().unwrap(),
        constant["rgb_ssim"].as_f64().unwrap(),
        score["rgb_mae"].as_f64().unwrap(),
        constant["rgb_mae"].as_f64().unwrap()
    );
    Ok(
        json!({"file":file,"sha256":sha256_hex(&stored),"bytes":bytes,"tile_texels":tile,
        "tiles_per_axis":cols,"uv_span":basis.span,"heldout_texels":model.windows*64,
        "measured_unorm8_bytes":decoded,"unorm8_to_payload":decoded as f64/bytes as f64,
        "jpeg_to_payload":source_bytes as f64/bytes as f64,"runtime":score,"tile_mean":constant}),
    )
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let out = args
        .next()
        .ok_or("usage: coastal_distill NEW_DIRECTORY [--paired]")?;
    let paired = match args.next() {
        None => false,
        Some(s) if s == "--paired" => true,
        _ => return Err("expected --paired".into()),
    };
    if args.next().is_some() {
        return Err("expected one new output directory".into());
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../templates/coastal-materials");
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("attribution.json"))?)?;
    let out = Path::new(&out);
    fs::create_dir(out)?;
    let global = Basis::new(SIDE, 1.);
    let local = Basis::new(64, 0.75);
    let mut materials = Vec::new();
    let mut comparisons = Vec::new();
    for name in [
        "rock_07",
        "bark_willow",
        "forrest_ground_01",
        "sandstone_blocks_04",
    ] {
        let (maps, files, bytes) = load(&root, &manifest, name)?;
        if paired {
            comparisons.push(compare::paired(out, name, &maps, bytes)?);
        }
        materials.push(
            json!({"name":name,"sources":files,"source_jpeg_bytes":bytes,"fits":[
                cook(out,name,&maps,bytes,SIDE,&global)?, cook(out,name,&maps,bytes,64,&local)?
            ]}),
        );
    }
    if paired {
        write_new(
            &out.join("paired.json"),
            &serde_json::to_vec_pretty(&comparisons)?,
        )?;
    }
    let report = json!({"schema":"coastal_distill/1","source_side":SIDE,"packet_bytes":PACKET,
        "layout":"row-major packets, 380 little-endian u32 each; uv=0.5+uv_span*((local_texel+0.5)/tile_texels-0.5); lod=wear=0",
        "holdout":"Within each 16x16 cell, exclude x and y both in [4,12). 8x8 uniform population SSIM, L=1, K1=.01, K2=.03.",
        "values":"Decoded JPEG UNORM8 code values. Signed GL normals encoded back to [0,1]. No output clamp. Tile means use training pixels only.",
        "materials":materials});
    write_new(
        &out.join("report.json"),
        &serde_json::to_vec_pretty(&report)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_readback_recovers_smooth_signed_channels_without_holdout_leakage() {
        let basis = Basis::new(64, 0.75);
        let signal = |x, y| {
            let phase = std::f32::consts::TAU;
            let r = 0.5 + 0.25 * (phase * basis.uv(x)).sin() as f64;
            let nx = 0.4 * (phase * basis.uv(y)).cos() as f64;
            [r, 0.1, 0.3, nx, -0.2, 0.8, 0.71, 0.91, 0.]
        };
        let visits = std::cell::Cell::new(0);
        let (model, mean) = basis.fit(|x, y| {
            assert!(!holdout(x, y));
            visits.set(visits.get() + 1);
            signal(x, y)
        });
        assert_eq!(visits.get(), 3072);
        let packed: Vec<_> = model
            .packed_words()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(packed.len(), PACKET);
        let cooked = decode(&packed).unwrap();
        assert_eq!(cooked, model);
        let mut baseline = 0.;
        for y in 0..64 {
            for x in 0..64 {
                if !holdout(x, y) {
                    continue;
                }
                let pred = cooked.sample(basis.uv(x), basis.uv(y), 0., 0.);
                let truth = signal(x, y);
                for (&lane, value) in LANES.iter().zip(truth) {
                    assert!((f64::from(pred.0[lane].x) - value).abs() < 0.002);
                }
                baseline += (truth[0] - mean[0]).abs();
            }
        }
        assert!(baseline > 100.);
    }

    #[test]
    fn rejects_partial_trailing_and_nonfinite_payloads() {
        for n in [0, PACKET - 1, PACKET + 1] {
            assert!(decode(&vec![0; n]).is_err());
        }
        let mut bad = [0; PACKET];
        bad[1] = 0x7c;
        assert!(decode(&bad).is_err());
    }

    #[test]
    fn uniform_population_ssim_matches_closed_forms() {
        let mut exact = Window::default();
        let mut inverted = Window::default();
        for i in 0..64 {
            let v = f64::from(i % 2);
            exact.add(v, v);
            inverted.add(v, 1. - v);
        }
        assert_eq!(exact.ssim(), 1.);
        assert_eq!(exact.error, 0.);
        assert!((inverted.ssim() - (-0.5 + 0.0009) / (0.5 + 0.0009)).abs() < 1e-12);
        assert_eq!(inverted.error, 64.);
    }
}
