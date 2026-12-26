// SPDX-License-Identifier: MPL-2.0
//! Measured surfaces: CC0 Poly Haven photo scans (see
//! templates/coastal-materials/attribution.json), the same set Threadline
//! uses. One 2D array, a pair of layers per surface:
//! even layer = sRGB albedo with linear roughness in alpha,
//! odd layer = OpenGL tangent-space normal; its alpha is height (1 = top)
//! for grown materials, 255 (flat) for the scans.
//!
//! Layers: 0/1 forest ground, 2/3 bark, 4/5 rock face, 6/7 leaf litter.

macro_rules! scan {
    ($asset:literal, $map:literal) => {
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../templates/coastal-materials/", $asset, "_", $map, "_1k.jpg")) as &[u8]
    };
}

const SIZE: u32 = 1024;
pub const MIPS: u32 = 11;

const SURFACES: [[&[u8]; 3]; 4] = [
    [scan!("forrest_ground_01", "diff"), scan!("forrest_ground_01", "nor_gl"), scan!("forrest_ground_01", "rough")],
    [scan!("bark_willow", "diff"), scan!("bark_willow", "nor_gl"), scan!("bark_willow", "rough")],
    [scan!("rock_face_04", "diff"), scan!("rock_face_04", "nor_gl"), scan!("rock_face_04", "rough")],
    [scan!("brown_mud_leaves_01", "diff"), scan!("brown_mud_leaves_01", "nor_gl"), scan!("brown_mud_leaves_01", "rough")],
];

fn decode(bytes: &[u8]) -> image::RgbaImage {
    let img = image::load_from_memory(bytes).expect("bundled scan decodes").to_rgba8();
    if img.dimensions() == (SIZE, SIZE) {
        img
    } else {
        image::imageops::resize(&img, SIZE, SIZE, image::imageops::FilterType::Triangle)
    }
}

/// 2x2 box mip chain. Albedo is averaged in linear light so dark crevices
/// don't wash out at distance.
fn mips(base: Vec<u8>, srgb: bool) -> Vec<Vec<u8>> {
    let to_lin = |v: u8| if srgb { (v as f32 / 255.0).powf(2.2) } else { v as f32 / 255.0 };
    let from_lin = |v: f32| if srgb { (v.max(0.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8 } else { (v * 255.0 + 0.5) as u8 };
    let mut out = vec![base];
    let mut size = SIZE;
    while size > 1 {
        let prev = out.last().unwrap();
        let half = size / 2;
        let mut next = vec![0u8; (half * half * 4) as usize];
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let px = |dx: u32, dy: u32| prev[(((y * 2 + dy) * size + x * 2 + dx) * 4 + c) as usize];
                    let lin = c < 3;
                    let s: f32 = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().map(|&(a, b)| if lin { to_lin(px(a, b)) } else { px(a, b) as f32 / 255.0 }).sum::<f32>() * 0.25;
                    next[((y * half + x) * 4 + c) as usize] = if lin { from_lin(s) } else { (s * 255.0 + 0.5) as u8 };
                }
            }
        }
        out.push(next);
        size = half;
    }
    out
}

/// Matsynth's four surfaces (same order as `flora_layers`) with height packed
/// into the normal layer's alpha, normalised per material. Also returns each
/// material's height range over its tile size (metres / metres): the real
/// relief depth in texture-uv units, so the shader can parallax by true depth
/// whatever world scale the tile is mapped at.
fn grow_with_height(n: usize, seed: u64) -> (Vec<(Vec<u8>, Vec<u8>)>, [f32; 4]) {
    use foreplay_matsynth::material::to_srgb;
    let names = ["forest_floor", "bark", "rock_face", "mud_leaves"];
    let grown: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = names.iter().map(|&nm| s.spawn(move || {
            let m = foreplay_matsynth::grow(nm, n, seed).expect("known material");
            let nor = m.normals();
            let (lo, hi) = m.height.d.iter().fold((f32::MAX, f32::MIN), |(a, b), &h| (a.min(h), b.max(h)));
            let range = (hi - lo).max(1e-6);
            let mut a = Vec::with_capacity(n * n * 4);
            let mut b = Vec::with_capacity(n * n * 4);
            for i in 0..n * n {
                let c = m.albedo[i];
                a.extend_from_slice(&[0, 1, 2].map(|k| (to_srgb(c[k]) * 255.0 + 0.5) as u8));
                a.push((m.rough.d[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                let v = nor[i];
                b.extend_from_slice(&[0, 1, 2].map(|k| ((v[k] * 0.5 + 0.5) * 255.0 + 0.5) as u8));
                b.push((((m.height.d[i] - lo) / range).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
            eprintln!("[flora] matsynth {nm}: relief {:.1} mm over a {:.2} m tile", range * 1000.0, m.size_m);
            ((a, b), range / m.size_m)
        })).collect();
        hs.into_iter().map(|h| h.join().expect("grow thread")).collect()
    });
    let mut depth = [0.0; 4];
    let layers = grown.into_iter().enumerate().map(|(i, (l, d))| {
        depth[i] = d;
        l
    }).collect();
    (layers, depth)
}

/// Relief depth per surface (ground, bark, rock, litter) in texture-uv units;
/// zero where the layer has no height (the scans) or `FLORA_RELIEF=0`.
pub type Relief = [f32; 4];

/// Decode, mip and upload the scan array. Returns the texture and the relief
/// depths for the shaders' parallax.
pub fn upload(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::Texture, Relief) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("flora scans"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 8 },
        mip_level_count: MIPS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    // FLORA_MATERIALS=mapsynth grows the same four surfaces from math (github.com/xirtus/mapsynth)
    // instead of decoding the scans: the A/B switch for the "PMS for textures" benchmark.
    let synth = std::env::var("FLORA_MATERIALS").is_ok_and(|v| v == "mapsynth" || v == "matsynth");
    let mut relief = [0.0; 4];
    let layers: Vec<(u32, Vec<Vec<u8>>)> = if synth {
        let t = std::time::Instant::now();
        let (grown, depth) = grow_with_height(SIZE as usize, 7);
        eprintln!("[flora] matsynth grew 4 surfaces in {:.1?}", t.elapsed());
        // FLORA_RELIEF=0 turns parallax off (A/B); height stays in the texture
        if std::env::var("FLORA_RELIEF").map_or(true, |v| v != "0") {
            relief = depth;
        }
        grown.into_iter().enumerate().flat_map(|(i, (a, n))| [(i as u32 * 2, mips(a, true)), (i as u32 * 2 + 1, mips(n, false))]).collect()
    } else { std::thread::scope(|s| {
        let hs: Vec<_> = SURFACES
            .iter()
            .enumerate()
            .flat_map(|(i, [diff, nor, rough])| {
                let a = s.spawn(move || {
                    let mut c = decode(diff);
                    let r = decode(rough);
                    for (p, q) in c.pixels_mut().zip(r.pixels()) {
                        p.0[3] = q.0[0];
                    }
                    (i as u32 * 2, mips(c.into_raw(), true))
                });
                let b = s.spawn(move || (i as u32 * 2 + 1, mips(decode(nor).into_raw(), false)));
                [a, b]
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    }) };
    for (layer, chain) in layers {
        for (m, data) in chain.iter().enumerate() {
            let s = (SIZE >> m).max(1);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: m as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(s * 4), rows_per_image: Some(s) },
                wgpu::Extent3d { width: s, height: s, depth_or_array_layers: 1 },
            );
        }
    }
    (tex, relief)
}
