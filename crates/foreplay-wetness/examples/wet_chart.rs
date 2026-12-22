// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wetness chart: every material at dry, damp, wet, soaked and standing water, beside a
//! CC0 scan of the real wet surface where one exists.
//!
//! Assets are CC0 Poly Haven scans and an HDRI, fetched by `examples/fetch_chart_assets.sh`
//! into a folder you pass as `--assets DIR` (never committed).
//!
//! `cargo run --release -p foreplay-wetness --example wet_chart -- --assets DIR --out chart.png [--tile 300]`

use std::path::{Path, PathBuf};

const TEX: u32 = 512;

struct Row {
    name: &'static str,
    /// Poly Haven asset, or "proc:leaf" / "proc:skin".
    asset: &'static str,
    disp_m: f32,
    gain: f32,
    dark_k: f32,
    mode: f32,
    uv_scale: f32,
    reference: Option<&'static str>,
    /// Pale dust/micro-crack layer that water clears (0 = none).
    dust: f32,
    /// Patch size (m); 0 = default.
    patch_m: f32,
}

const ROWS: [Row; 7] = [
    Row { name: "sand", asset: "dirt_floor", disp_m: 0.004, gain: 1.0, dark_k: 26.0, mode: 0.0, uv_scale: 0.5, reference: Some("damp_sand"), dust: 0.0, patch_m: 0.0 },
    Row { name: "dirt to mud", asset: "dry_ground_01", disp_m: 0.010, gain: 1.0, dark_k: 12.0, mode: 3.0, uv_scale: 0.5, reference: Some("brown_mud"), dust: 0.0, patch_m: 0.0 },
    Row { name: "rock", asset: "rock_boulder_dry", disp_m: 0.02, gain: 1.0, dark_k: 14.0, mode: 4.0, uv_scale: 0.5, reference: None, dust: 0.45, patch_m: 0.0 },
    Row { name: "bark", asset: "bark_brown_01", disp_m: 0.015, gain: 0.85, dark_k: 10.0, mode: 4.0, uv_scale: 0.5, reference: None, dust: 0.25, patch_m: 0.0 },
    Row { name: "leaf", asset: "proc:leaf", disp_m: 0.0004, gain: 0.05, dark_k: 10.0, mode: 1.0, uv_scale: 0.3, reference: None, dust: 0.0, patch_m: 0.05 },
    Row { name: "cloth (denim)", asset: "denim_fabric", disp_m: 0.001, gain: 1.15, dark_k: 20.0, mode: 2.0, uv_scale: 0.35, reference: None, dust: 0.0, patch_m: 0.0 },
    Row { name: "pavement", asset: "asphalt_02", disp_m: 0.004, gain: 0.6, dark_k: 10.0, mode: 4.0, uv_scale: 0.5, reference: None, dust: 0.35, patch_m: 0.0 },
];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Chart {
    res: [f32; 4],
    cam: [f32; 4],
    flags: [f32; 4],
    mats: [[f32; 4]; 8],
    mats2: [[f32; 4]; 8],
}

fn find(dir: &Path, asset: &str, map: &str) -> Option<PathBuf> {
    ["jpg", "png"].iter().map(|e| dir.join(format!("{asset}_{map}.{e}"))).find(|p| p.exists())
}

fn load_rgba(path: &Path) -> image::RgbaImage {
    image::open(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .resize_exact(TEX, TEX, image::imageops::FilterType::Triangle)
        .to_rgba8()
}

fn hashf(x: i32, y: i32) -> f32 {
    // integer hash (lowbias32) of a combined key
    let mut h = (x as u32).wrapping_mul(0x8da6_b343).wrapping_add((y as u32).wrapping_mul(0xd816_3841)) ^ 0x9e37_79b9;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h as f32 / u32::MAX as f32
}
fn vnoise(x: f32, y: f32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let a = hashf(xi, yi) + (hashf(xi + 1, yi) - hashf(xi, yi)) * s(fx);
    let b = hashf(xi, yi + 1) + (hashf(xi + 1, yi + 1) - hashf(xi, yi + 1)) * s(fx);
    a + (b - a) * s(fy)
}

/// Procedural materials: (albedo, data = nor.x, nor.y, rough, disp).
fn procedural(kind: &str) -> (image::RgbaImage, image::RgbaImage) {
    let mut alb = image::RgbaImage::new(TEX, TEX);
    let mut height = vec![0.0f32; (TEX * TEX) as usize];
    let mut rough = vec![0.0f32; (TEX * TEX) as usize];
    for y in 0..TEX {
        for x in 0..TEX {
            let (u, v) = (x as f32 / TEX as f32, y as f32 / TEX as f32);
            let k = (y * TEX + x) as usize;
            let (col, h, r) = if kind == "leaf" {
                // midrib along v, secondary veins at an angle, fine areoles
                let mid = (-((u - 0.5) * 70.0).powi(2)).exp();
                let warp = vnoise(u * 6.0, v * 6.0) * 0.08;
                let sec = (((v * 5.0 + (u - 0.5).abs() * 3.2 + warp) * std::f32::consts::TAU).sin() * 0.5 + 0.5).powf(40.0) * 0.6;
                // reticulate tertiary veins: ridges of a cellular noise
                let cx = u * 38.0 + vnoise(u * 9.0, v * 9.0) * 1.5;
                let cy = v * 38.0 + vnoise(u * 9.0 + 5.0, v * 9.0) * 1.5;
                let tert = (1.0 - ((vnoise(cx, cy) - 0.5).abs() * 9.0).min(1.0)) * 0.35;
                let fine = vnoise(u * 300.0, v * 300.0);
                let mott = vnoise(u * 14.0, v * 14.0);
                let vein = (mid + sec + tert).min(1.0);
                let g = 0.085 + 0.025 * mott + 0.01 * fine;
                ([0.035 + 0.03 * vein + 0.01 * mott, g + 0.05 * vein, 0.018 + 0.012 * vein], -0.5 * (mid + sec) - 0.2 * tert + 0.08 * fine, 0.42)
            } else {
                // skin: pores, fine creases, mottling
                let pores = vnoise(u * 420.0, v * 420.0);
                let pore = ((0.12 - pores).max(0.0) * 8.0).min(1.0) * 0.35;
                let crease = ((u * 40.0 + vnoise(u * 8.0, v * 8.0) * 6.0).sin().abs()).powf(0.15);
                let mott = vnoise(u * 12.0, v * 12.0);
                let base = [0.62 + 0.05 * mott, 0.42 + 0.03 * mott, 0.33 + 0.02 * mott];
                // fine diamond micro-relief (skin lines) and tiny pores, both shallow
                let l1 = ((u * 90.0 + v * 60.0 + 2.0 * vnoise(u * 10.0, v * 10.0)).sin()).abs();
                let l2 = ((u * 70.0 - v * 85.0 + 2.0 * vnoise(u * 11.0 + 3.0, v * 11.0)).sin()).abs();
                let _ = crease;
                let _ = (l1, l2);
                (base, 0.5 - 0.4 * pore + 0.3 * vnoise(u * 60.0, v * 60.0), 0.5)
            };
            alb.put_pixel(x, y, image::Rgba([(col[0].powf(1.0 / 2.2) * 255.0) as u8, (col[1].powf(1.0 / 2.2) * 255.0) as u8, (col[2].powf(1.0 / 2.2) * 255.0) as u8, 255]));
            height[k] = h;
            rough[k] = r;
        }
    }
    let (lo, hi) = height.iter().fold((f32::MAX, f32::MIN), |(a, b), &h| (a.min(h), b.max(h)));
    let mut data = image::RgbaImage::new(TEX, TEX);
    let at = |x: i32, y: i32| height[((y.rem_euclid(TEX as i32)) as u32 * TEX + x.rem_euclid(TEX as i32) as u32) as usize];
    for y in 0..TEX as i32 {
        for x in 0..TEX as i32 {
            let k_n = if kind == "leaf" { 6.0 } else { 1.5 };
            let dx = (at(x + 1, y) - at(x - 1, y)) / (hi - lo) * k_n;
            let dy = (at(x, y + 1) - at(x, y - 1)) / (hi - lo) * k_n;
            let n = [-dx, -dy, 1.0f32];
            let l = (n[0] * n[0] + n[1] * n[1] + 1.0).sqrt();
            let k = (y as u32 * TEX + x as u32) as usize;
            data.put_pixel(x as u32, y as u32, image::Rgba([
                ((n[0] / l * 0.5 + 0.5) * 255.0) as u8,
                ((n[1] / l * 0.5 + 0.5) * 255.0) as u8,
                (rough[k] * 255.0) as u8,
                ((height[k] - lo) / (hi - lo) * 255.0) as u8,
            ]));
        }
    }
    (alb, data)
}

fn scan(dir: &Path, asset: &str) -> (image::RgbaImage, image::RgbaImage) {
    let alb = load_rgba(&find(dir, asset, "diff").unwrap_or_else(|| panic!("missing {asset}_diff")));
    let nor = load_rgba(&find(dir, asset, "nor").expect("nor"));
    let rough = load_rgba(&find(dir, asset, "rough").expect("rough"));
    let disp = load_rgba(&find(dir, asset, "disp").expect("disp"));
    let mut data = image::RgbaImage::new(TEX, TEX);
    for (x, y, p) in data.enumerate_pixels_mut() {
        let n = nor.get_pixel(x, y);
        *p = image::Rgba([n[0], n[1], rough.get_pixel(x, y)[0], disp.get_pixel(x, y)[0]]);
    }
    (alb, data)
}

fn mips(img: &image::RgbaImage) -> Vec<image::RgbaImage> {
    let mut out = vec![img.clone()];
    let mut s = img.width();
    while s > 1 {
        s /= 2;
        out.push(image::imageops::resize(out.last().unwrap(), s, s, image::imageops::FilterType::Triangle));
    }
    out
}

fn f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 {
        return sign;
    }
    if e >= 31 {
        return sign | 0x7bff;
    }
    sign | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let dir = PathBuf::from(arg("--assets").expect("--assets DIR"));
    let out = PathBuf::from(arg("--out").unwrap_or_else(|| "wet_chart.png".into()));
    let tile: u32 = arg("--tile").and_then(|s| s.parse().ok()).unwrap_or(300);
    let (w, h) = (tile * 6, tile * ROWS.len() as u32);

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");

    // Layers: one per row, then the references.
    let mut albs = Vec::new();
    let mut datas = Vec::new();
    for r in &ROWS {
        let (a, d) = match r.asset.strip_prefix("proc:") {
            Some(k) => procedural(k),
            None => scan(&dir, r.asset),
        };
        albs.push(a);
        datas.push(d);
    }
    let mut ref_layer = [-1.0f32; 8];
    for (i, r) in ROWS.iter().enumerate() {
        if let Some(a) = r.reference {
            let (al, d) = scan(&dir, a);
            ref_layer[i] = albs.len() as f32;
            albs.push(al);
            datas.push(d);
        }
    }
    let levels = mips(&albs[0]).len() as u32;
    let make_array = |imgs: &[image::RgbaImage], format: wgpu::TextureFormat| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: TEX, height: TEX, depth_or_array_layers: imgs.len() as u32 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (layer, img) in imgs.iter().enumerate() {
            for (lvl, m) in mips(img).iter().enumerate() {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: lvl as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                    m.as_raw(),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * m.width()), rows_per_image: Some(m.height()) },
                    wgpu::Extent3d { width: m.width(), height: m.height(), depth_or_array_layers: 1 },
                );
            }
        }
        tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
    };
    let alb_view = make_array(&albs, wgpu::TextureFormat::Rgba8UnormSrgb);
    let data_view = make_array(&datas, wgpu::TextureFormat::Rgba8Unorm);

    // Environment: an overcast forest stream (CC0 HDRI), RGBA16F with mips.
    let hdr = image::open(dir.join("autumn_forest_03_1k.hdr")).expect("hdri").to_rgba32f();
    let (ew, eh) = hdr.dimensions();
    let mut env_levels: Vec<image::Rgba32FImage> = vec![hdr];
    while env_levels.last().unwrap().width() > 4 {
        let l = env_levels.last().unwrap();
        env_levels.push(image::imageops::resize(l, l.width() / 2, l.height() / 2, image::imageops::FilterType::Triangle));
    }
    let env_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: ew, height: eh, depth_or_array_layers: 1 },
        mip_level_count: env_levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (lvl, l) in env_levels.iter().enumerate() {
        let px: Vec<u16> = l.as_raw().iter().map(|&x| f16(x)).collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &env_tex, mip_level: lvl as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&px),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8 * l.width()), rows_per_image: Some(l.height()) },
            wgpu::Extent3d { width: l.width(), height: l.height(), depth_or_array_layers: 1 },
        );
    }
    let env_view = env_tex.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });

    let mut chart = Chart {
        res: [w as f32, h as f32, tile as f32, ROWS.len() as f32],
        cam: [0.22, 0.75, 0.6, 1.25],
        flags: [1.0, 0.0, 0.0, 0.0],
        mats: [[0.0; 4]; 8],
        mats2: [[0.0; 4]; 8],
    };
    for (i, r) in ROWS.iter().enumerate() {
        chart.mats[i] = [r.disp_m, r.gain, r.dark_k, r.mode];
        chart.mats2[i] = [r.uv_scale, ref_layer[i], r.patch_m, r.dust];
    }
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: std::mem::size_of::<Chart>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(&chart));

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("wet chart"),
        source: wgpu::ShaderSource::Wgsl(include_str!("wet_chart.wgsl").into()),
    });
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&alb_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&data_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&env_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
    });
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let row_bytes = (w * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row_bytes * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: &target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row_bytes), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let raw = slice.get_mapped_range().expect("map");
    let mut img = image::RgbaImage::new(w, h);
    for y in 0..h {
        let row = &raw[(y * row_bytes) as usize..(y * row_bytes + w * 4) as usize];
        for x in 0..w {
            let i = (x * 4) as usize;
            img.put_pixel(x, y, image::Rgba([row[i], row[i + 1], row[i + 2], 255]));
        }
    }
    img.save(&out).expect("save");
    let names: Vec<&str> = ROWS.iter().map(|r| r.name).collect();
    println!("wrote {} ({w}x{h}); rows: {}", out.display(), names.join(", "));
}
