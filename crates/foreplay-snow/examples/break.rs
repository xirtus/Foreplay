//! Three pieces of snow fall and break: cold powder, a slab of cold packed snow, and wet snow.
//!
//! `cargo run --release -p foreplay-snow --features app --example break -- DIR FRAMES [WIDTH HEIGHT]`
//! Writes the frames asked for (60 a second, for example `28,40,120`) of each, and what each broke into.
use bevy_math::{Mat3, Quat, Vec3, Vec4};
use foreplay_snow::render::{Frame, Light, Look, Renderer};
use foreplay_snow::{Detail, Snow, v3};
use std::error::Error;

/// Name, degrees, kg/m3, radius in metres, and thickness against width.
const DROPS: [(&str, f32, f32, f32, f32); 3] = [
    ("powder", -12.0, 90.0, 0.09, 1.0),
    ("slab", -8.0, 300.0, 0.24, 0.16),
    ("wet", 1.0, 400.0, 0.09, 1.0),
];

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = a.first().map_or("target/break", |s| s);
    let frames = a.get(1).map_or("28,40,120", |s| s).split(',');
    let frames: Vec<u32> = frames.map(str::parse).collect::<Result<_, _>>()?;
    let side = |i: usize, or| a.get(i).map_or(Ok(or), |s| s.parse::<u32>());
    let (w, h) = (side(2, 800)?, side(3, 600)?);
    std::fs::create_dir_all(dir)?;

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
        required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
        ..Default::default()
    }))?;
    let mut s = Snow::new(Detail::FINE);
    s.reset(-3.0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut r = Renderer::new(dev, queue, format, Look::FINE, &mut s);
    r.light = Light::golden();
    let t = r.dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = t.create_view(&Default::default());

    for (name, celsius, rho, size, flat) in DROPS {
        s.reset(celsius);
        // the cleared stone path, trodden hard
        let (x, z) = (-3.4, -1.5);
        for i in -8..=8 {
            for j in -8..=8 {
                s.f.apply_contact(&foreplay_ground::GroundContact {
                    flat: 0.0,
                    ..foreplay_ground::GroundContact::paw(
                        [x + i as f32 * 0.1, z + j as f32 * 0.1],
                        0.0,
                        0.12,
                        60.0,
                    )
                });
            }
        }
        let ground = s.f.surf(x, z);
        let kg = 4.18879 * size.powi(3) * flat * rho;
        let before = s.total();
        // from 1.2 m: 4.9 m/s at the ground
        s.lump(
            v3(x, ground + 1.2, z),
            v3(0.0, 0.0, 0.0),
            size,
            kg,
            1.0,
            flat,
        );
        let look_at = Vec3::new(x, ground + 0.05, z);
        let eye = look_at + Vec3::new(0.52, 0.34, 0.62);
        let back = (eye - look_at).normalize();
        let right = Vec3::Y.cross(back).normalize();
        for n in 0..=frames.iter().copied().max().unwrap_or(0) {
            s.step(1.0 / 60.0);
            if !frames.contains(&n) {
                continue;
            }
            let f = Frame {
                eye,
                turn: Quat::from_mat3(&Mat3::from_cols(right, back.cross(right), back)),
                fov: 0.75,
                time: n as f32 / 60.0,
                wet: 0.0,
                near: (look_at, 0.9),
                draws: vec![],
                splats: vec![],
                bones: vec![],
                lamps: [(Vec3::ZERO, 0.0, Vec3::ZERO); 3],
                mark: Vec4::ZERO,
                flake_wind: Vec3::ZERO,
                wake: Vec4::ZERO,
                cab: Vec4::ZERO,
                focus: (0.0, 0.0),
                hurt: 0.0,
            };
            r.render(&mut s, &f, &view, w, h);
            r.wait();
            image::RgbaImage::from_raw(w, h, r.read(&t))
                .ok_or("the picture came back incomplete")?
                .save(format!("{dir}/{name}-{n:04}.png"))?;
            let solid: f32 = s.d.l.iter().map(|l| l.kg).sum();
            let big = s.d.l.iter().map(|l| l.kg).fold(0.0, f32::max);
            println!(
                "{name} {n}: {kg:.2} kg, {} pieces hold {:.0}%, the largest {:.0}%, {} grains",
                s.d.l.len(),
                solid / kg * 100.0,
                big / kg * 100.0,
                s.d.g.len()
            );
        }
        println!(
            "{name}: missing {:.4} kg",
            before + f64::from(kg) - s.total()
        );
    }
    Ok(())
}
