// SPDX-License-Identifier: MPL-2.0
//! The island as a map seen from above: `cargo run --release -p foreplay-isla --example isla_map -- OUT.png [CELLS]`

use bevy_math::{Vec2, Vec3};
use foreplay_isla::{DISTRICTS, Isla, IslaSpec, Quarter, SIZE_M};
use foreplay_terrain::landform::PathKind;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let out = args.next().ok_or("where to?")?;
    let cells = args.next().map_or(Ok(2048), |c| c.parse())?;
    let t = std::time::Instant::now();
    let isla = Isla::grow(&IslaSpec { cells, ..Default::default() })?;
    let (low, high) = isla.map.height_field().min_max();
    println!("grown in {:.1?}: {low:.0} to {high:.0} m, {} roads, {} paths", t.elapsed(), isla.map.land.routes.len(), isla.map.land.paths.len());
    for (r, name) in isla.map.land.routes.iter().zip(&isla.road_names) {
        let steep = r.stations.iter().map(|s| s.grade.abs()).fold(0.0, f32::max);
        println!("  {}: {:.1} km, steepest {:.0} %, {} m of bridge", name, r.length_m / 1000.0, steep * 100.0, r.stations.iter().filter(|s| s.bridge).count());
    }
    let n = 1600u32;
    let field = isla.map.height_field();
    let sun = Vec3::new(-0.55, 0.62, -0.55).normalize();
    let at = |p: Vec2| -> Vec3 {
        let h = field.sample_bilinear(p);
        if h < 0.0 {
            return Vec3::new(0.03, 0.42, 0.50).lerp(Vec3::new(0.01, 0.10, 0.22), (-h / 16.0).clamp(0.0, 1.0));
        }
        let g = field.world_to_grid(p);
        let k = (g.y as usize).min(field.height as usize - 1) * field.width as usize + (g.x as usize).min(field.width as usize - 1);
        let ground = isla.map.ground.albedo[k].lerp(Vec3::new(0.035, 0.085, 0.025), isla.map.ground.trees.get_f32(g.x as u32, g.y as u32) * 0.8);
        let ground = if h < 3.5 { ground.lerp(Vec3::new(0.55, 0.47, 0.33), 1.0 - h / 3.5) } else { ground };
        ground * (0.25 + 1.5 * field.normal_at(p).dot(sun).max(0.0))
    };
    let mut img = image::RgbImage::new(n, n);
    let to = |p: Vec2| (p / SIZE_M + 0.5) * n as f32;
    let srgb = |c: Vec3| image::Rgb((c.clamp(Vec3::ZERO, Vec3::ONE).powf(1.0 / 2.2) * 255.0).to_array().map(|x| x as u8));
    for y in 0..n {
        for x in 0..n {
            let p = (Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / n as f32 - 0.5) * SIZE_M;
            let mut c = at(p);
            for d in DISTRICTS {
                let depth = d.depth(p);
                let ink = match d.quarter {
                    Quarter::NewYork => Vec3::new(0.25, 0.27, 0.36),
                    Quarter::SanFrancisco => Vec3::new(0.62, 0.36, 0.50),
                    Quarter::OldEurope => Vec3::new(0.60, 0.50, 0.32),
                    Quarter::Medina => Vec3::new(0.62, 0.24, 0.12),
                    Quarter::Mosques => Vec3::new(0.10, 0.42, 0.55),
                    Quarter::MainStreet => Vec3::new(0.55, 0.16, 0.12),
                    Quarter::Suburb => Vec3::new(0.40, 0.55, 0.25),
                    Quarter::BeachTown => Vec3::new(0.90, 0.75, 0.40),
                    Quarter::Farms => Vec3::new(0.62, 0.58, 0.16),
                };
                if depth >= 0.0 {
                    c = c.lerp(ink, if depth < 10.0 { 0.95 } else { 0.35 });
                }
            }
            img.put_pixel(x, y, srgb(c));
        }
    }
    let mut dot = |p: Vec3, wide: f32, ink: Vec3| {
        let c = to(Vec2::new(p.x, p.z));
        let r = (wide * n as f32 / SIZE_M).max(0.5);
        for y in (c.y - r) as i32..=(c.y + r) as i32 {
            for x in (c.x - r) as i32..=(c.x + r) as i32 {
                if x >= 0 && y >= 0 && x < n as i32 && y < n as i32 {
                    img.put_pixel(x as u32, y as u32, srgb(ink));
                }
            }
        }
    };
    for p in &isla.map.land.paths {
        if p.kind == PathKind::Bike {
            p.stations.iter().for_each(|s| dot(s.center, 1.0, Vec3::new(0.75, 0.42, 0.15)));
        }
    }
    for r in &isla.map.land.routes {
        let wide = r.spec.half_width_m;
        let ink = if r.spec.bmx.is_some() { Vec3::new(1.0, 0.25, 0.05) } else if wide > 6.0 { Vec3::new(1.0, 0.72, 0.05) } else if wide > 4.0 { Vec3::ONE } else { Vec3::new(0.50, 0.33, 0.18) };
        r.stations.iter().for_each(|s| dot(s.center, wide * 1.2, ink));
    }
    img.save(&out)?;
    println!("{out} after {:.1?}", t.elapsed());
    Ok(())
}
