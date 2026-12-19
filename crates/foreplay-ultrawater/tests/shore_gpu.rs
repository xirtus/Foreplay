//! Headless GPU run of the shore systems (lavapipe in the cloud): shore map
//! upload, foam/sand/strata/shingle bake with mips, rock boundaries and a few
//! CoastalMemory ticks. Any wgpu validation error panics.
//! Set `UW_PREVIEW_DIR` to also write PNG previews (shore-*.png).
use foreplay_ultrawater::gpu::{headless, mipgen::MipGenerator};
use foreplay_ultrawater::scene::island_height;
use foreplay_ultrawater::water::{bake_textures, coastal_memory, rock_field, shore_map};
use std::path::PathBuf;

fn fixture_f32(name: &str) -> Vec<f32> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shore").join(name);
    std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn fixture_u32(name: &str) -> Vec<u32> {
    fixture_f32(name).iter().map(|v| v.to_bits()).collect()
}

/// Raw bytes of one mip/layer, rows tightly packed.
fn read_raw(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, layer: u32, mip: u32) -> (u32, u32, Vec<u8>) {
    let w = (tex.width() >> mip).max(1);
    let h = (tex.height() >> mip).max(1);
    let bpp = tex.format().block_copy_size(None).unwrap();
    let row = (w * bpp).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let data = buf.slice(..).get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((w * h * bpp) as usize);
    for y in 0..h {
        out.extend_from_slice(&data[(y * row) as usize..(y * row + w * bpp) as usize]);
    }
    (w, h, out)
}

fn save(dir: &Option<PathBuf>, name: &str, w: u32, h: u32, rgba: Vec<u8>) {
    if let Some(d) = dir {
        let p = d.join(name);
        image::RgbaImage::from_raw(w, h, rgba).unwrap().save(&p).unwrap();
        eprintln!("wrote {}", p.display());
    }
}

fn u8c(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[test]
fn shore_systems_run_on_the_gpu() {
    let Ok((device, queue, info)) = headless::device() else { eprintln!("no GPU adapter, skipping"); return };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let preview = std::env::var_os("UW_PREVIEW_DIR").map(PathBuf::from);
    if let Some(d) = &preview {
        std::fs::create_dir_all(d).unwrap();
    }

    // Shore map, as main.js bakes it.
    let hero = island_height::hero_rock();
    let mut shore = shore_map::upload_shore_map(&device, &queue, shore_map::bake_island_shore_async(1800.0, 512, Some(hero)).join().unwrap());
    let (w, h, px) = headless::read_rgba16f(&device, &queue, &shore.shore_tex, 0, 0);
    assert_eq!((w, h), (512, 512));
    for k in (0..px.len()).step_by(997) {
        for c in 0..4 {
            let want = headless::f16_to_f32(shore_map::float_to_half(shore.cpu.data[k * 4 + c]));
            assert_eq!(px[k][c].to_bits(), want.to_bits(), "uploaded shore texel {k}.{c}");
        }
    }

    // Foam / sand / strata / shingle bake with mip chains.
    let mut mips = MipGenerator::new(&device, &queue);
    let tex = bake_textures::bake_water_textures(&device, &queue, &mut mips, 512);
    let (fw, fh, foam) = read_raw(&device, &queue, &tex.foam_tex, 0, 0);
    assert_eq!((fw, fh), (512, 512));
    let mean = |b: &[u8], c: usize| b.chunks_exact(4).map(|p| p[c] as f64).sum::<f64>() / (b.len() / 4) as f64 / 255.0;
    let (r, g) = (mean(&foam, 0), mean(&foam, 1));
    eprintln!("foam mean R {r:.3} G {g:.3} B {:.3} A {:.3}", mean(&foam, 2), mean(&foam, 3));
    assert!(r > 0.2 && r < 0.8 && g > 0.2 && g < 0.8, "foam lace/billow look baked");
    let (_, _, top) = read_raw(&device, &queue, &tex.foam_tex, 0, 9);
    assert_eq!(top.len(), 4);
    assert!((top[1] as f64 / 255.0 - g).abs() < 0.02, "1x1 mip {} vs mip0 mean {g}", top[1]);
    save(&preview, "shore-foam.png", fw, fh, foam.chunks_exact(4).flat_map(|p| [p[0], p[1], p[0], 255]).collect());
    for (name, t) in [("sand", &tex.sand_tex), ("strata", &tex.strata_tex), ("shingle", &tex.shingle_tex)] {
        let (w, h, b) = read_raw(&device, &queue, t, 0, 0);
        save(&preview, &format!("shore-{name}.png"), w, h, b.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2], 255]).collect());
    }

    // Rock boundaries (terrain's `shore.rockField`) from the fixture rock set.
    let positions = fixture_f32("rock.positions.f32");
    let indices = fixture_u32("rock.indices.u32");
    let models = fixture_f32("rock.models.f32");
    let raw = rock_field::bake_rock_field(&rock_field::RockFieldInput {
        base: rock_field::RockMesh { positions: &positions, indices: &indices },
        meshes: None,
        models: &models,
        spot_count: models.len() / 16 - 1,
        hero_rock: hero,
        size: 256,
    });
    let paths = rock_field::bake_wave_paths(&raw, 256, 5);
    let (_rock_tex, rock_view) = rock_field::upload_rock_boundaries(&device, &queue, &paths, 256);
    shore.rock_field = Some(rock_view);
    save(&preview, "shore-rockfield.png", 256, 256, (0..256 * 256).flat_map(|k| {
        let (s1, d1) = (paths[256 * 256 * 4 + k * 4 + 2] as f64, paths[3 * 256 * 256 * 4 + k * 4] as f64);
        [u8c(0.5 + s1 / 16.0), u8c(d1 / 3.0), u8c(paths[256 * 256 * 4 + k * 4 + 3] as f64), 255]
    }).collect());

    // Coastal memory: WaterShared with the main.js shore defaults, camera at the cove.
    let mut shared = vec![0.0f32; 2128 / 4];
    shared[144..148].copy_from_slice(&[0.0, 6.0, 170.0, 10.0]);
    shared[164..168].copy_from_slice(&[600.0, 85.0, 12.0, 2.1]);
    shared[168..172].copy_from_slice(&[0.55, 30.0, 1.0, 1.0]);
    let swell = (-15.0f32).to_radians();
    shared[172..176].copy_from_slice(&[1800.0, 9.0, -swell.cos(), -swell.sin()]);
    let shared_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-water-shared"), size: 2128, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    queue.write_buffer(&shared_buf, 0, bytemuck::cast_slice(&shared));
    let lin_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Default::default()
    });
    let mut fp = coastal_memory::cove_rocks();
    fp.extend(coastal_memory::cove_piles());
    let mut cm = coastal_memory::CoastalMemory::new(&device, &queue, &shared_buf, &shore, &lin_clamp, &island_height::island_height, &fp);
    let mut total = 0;
    for f in 0..90 {
        let t = 10.0 + f as f64 / 60.0 * 1.5;
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            total += cm.encode(&mut cp, t, None);
        }
        queue.submit([enc.finish()]);
    }
    eprintln!("coastal memory ticks: {total}");
    assert!(total >= 130, "catch-up ticks were dispatched");
    let (hw, hh, hist) = headless::read_rgba16f(&device, &queue, &shore.history_tex, 0, 0);
    assert!(hist.iter().all(|p| p.iter().all(|v| v.is_finite())), "history has NaN/inf");
    let wet = hist.iter().filter(|p| p[2] > 0.05).count();
    let white = hist.iter().filter(|p| p[0] > 0.05).count();
    eprintln!("history: {wet} wet cells, {white} whitewater cells of {}", hist.len());
    assert!(wet > 100, "swash wets the cove beach");
    save(&preview, "shore-history.png", hw, hh, hist.iter().flat_map(|p| [u8c(p[0] as f64), u8c(p[1] as f64), u8c(p[2] as f64), 255]).collect());

    // CPU maps.
    let n = shore.size();
    let d = &shore.cpu.data;
    save(&preview, "shore-map.png", n as u32, n as u32, (0..n * n).flat_map(|k| {
        let (bed, sdf) = (d[k * 4] as f64, d[k * 4 + 1] as f64);
        [u8c(0.5 + bed / 80.0), u8c(0.5 + sdf / 400.0), u8c(0.5 - sdf / 100.0), 255]
    }).collect());
    let t = &shore.cpu.travel_data;
    save(&preview, "shore-travel.png", n as u32, n as u32, (0..n * n).flat_map(|k| {
        let tau = t[k * 4] as f64;
        [u8c((tau / 8.0).rem_euclid(1.0)), u8c(0.5 + 0.5 * t[k * 4 + 1] as f64), u8c(0.5 + 0.5 * t[k * 4 + 2] as f64), 255]
    }).collect());
    save(&preview, "shore-travel-gain.png", n as u32, n as u32, (0..n * n).flat_map(|k| {
        let g = u8c(t[k * 4 + 3] as f64 / 2.5);
        [g, g, g, 255]
    }).collect());
    let s = &shore.cpu.surf_data;
    save(&preview, "shore-surf.png", n as u32, n as u32, (0..n * n).flat_map(|k| {
        let v = u8c(s[k] as f64 / 6.0);
        [v, v, v, 255]
    }).collect());
}
