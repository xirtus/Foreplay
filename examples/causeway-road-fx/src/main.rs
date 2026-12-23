// SPDX-License-Identifier: GPL-3.0-only

use std::{fs, path::PathBuf};

use bevy_math::Vec3;
use causeway_road_fx::{Budgets, Contact, Effects, Support, Surface};
use image::{Rgb, RgbImage};

const ROAD: Support = Support {
    id: 11,
    revision: 1,
};
const SHOULDER: Support = Support {
    id: 12,
    revision: 1,
};
const FIELD: Support = Support {
    id: 13,
    revision: 1,
};
const WIND: Vec3 = Vec3::new(0.95, 0.0, -0.42);
const DAY: f64 = 86_400.0;

fn road_center(z: f32) -> f32 {
    ((z + 7.0).clamp(0.0, 120.0) * 0.036).sin() * 2.8 + 0.035 * z
}

fn support_at(pos: Vec3) -> (Support, Surface) {
    let offset = (pos.x - road_center(pos.z)).abs();
    if offset <= 3.5 {
        (ROAD, Surface::Asphalt)
    } else if offset <= 5.2 {
        (SHOULDER, Surface::Gravel)
    } else {
        (FIELD, Surface::Dirt)
    }
}

fn build_run(depth_m: f32) -> Effects {
    let mut effects = Effects::new(Budgets::default());
    let dt = 1.0 / 120.0;
    for frame in 0..320 {
        effects.advance(f64::from(dt), 0.0);
        let t = frame as f32 * dt;
        for wheel in 0..2 {
            let z = 3.0 + 18.0 * t;
            let slip = (t * 2.4).sin().max(0.0).sqrt();
            let slide = ((t * 0.85 - 0.70).max(0.0).powf(1.55) * 6.1).min(6.1);
            let x = road_center(z) - 1.65 + slide + wheel as f32 * 1.48;
            let point = Vec3::new(x, 0.0, z + wheel as f32 * 0.11);
            let (support, surface) = support_at(point);
            let work_j = (170.0 + 520.0 * slip) * 18.0 * dt;
            effects.deposit(
                wheel,
                Some(Contact {
                    support,
                    surface,
                    position: point,
                    normal: Vec3::Y,
                    velocity_mps: Vec3::new(4.5 * t, 0.0, 18.0),
                    load_n: 4_400.0,
                    slip_work_j: work_j,
                    tire_width_m: 0.228,
                    water_depth_m: depth_m,
                    causal_dust_rate: match surface {
                        Surface::Dirt => 1.9,
                        Surface::Gravel => 1.5,
                        _ => 0.0,
                    },
                }),
                dt,
                WIND,
            );
        }
    }
    effects
}

fn hash(x: i32, z: i32) -> f32 {
    let mixed = (x as u32).wrapping_mul(0x7feb352d) ^ (z as u32).wrapping_mul(0x846ca68b);
    let mixed = (mixed ^ (mixed >> 16)).wrapping_mul(0x85ebca6b);
    ((mixed ^ (mixed >> 13)) >> 8) as f32 / 16_777_215.0
}

fn noise(x: f32, z: f32) -> f32 {
    let (px, pz) = (x.floor(), z.floor());
    let (u, v) = (x - px, z - pz);
    let (u, v) = (u * u * (3.0 - 2.0 * u), v * v * (3.0 - 2.0 * v));
    let (ix, iz) = (px as i32, pz as i32);
    let a = hash(ix, iz);
    let b = hash(ix + 1, iz);
    let c = hash(ix, iz + 1);
    let d = hash(ix + 1, iz + 1);
    (a + (b - a) * u) * (1.0 - v) + (c + (d - c) * u) * v
}

fn sky(ray: Vec3) -> Vec3 {
    let height = ray.y.max(0.0);
    let cloud = noise(ray.x * 23.0 + 12.5, height * 29.0) * 0.11;
    let zenith = Vec3::new(0.19, 0.34, 0.53);
    let horizon = Vec3::new(0.72, 0.75, 0.69);
    horizon.lerp(zenith, (height * 2.2).clamp(0.0, 1.0)) + Vec3::splat(cloud)
}

fn ground(pos: Vec3, distance: f32, surface: Surface, wet: f32) -> Vec3 {
    let offset = (pos.x - road_center(pos.z)).abs();
    let alias = (14.0 / distance).clamp(0.08, 1.0);
    let grit = (noise(pos.x * 79.0, pos.z * 79.0) - 0.5) * alias;
    let grain = (noise(pos.x * 12.1, pos.z * 12.1) - 0.5) * alias.sqrt();
    let macro_wear = noise(pos.x * 0.77, pos.z * 0.42);
    let aggregate = 1.0 + grit * 0.8 + grain * 0.36 + 0.13 * macro_wear;
    match surface {
        Surface::Asphalt => {
            let lane_line = offset < 0.058 && pos.z.rem_euclid(12.0) < 4.2;
            let edge_line = (offset - 3.13).abs() < 0.042;
            let old_patch = noise(pos.x * 1.3, pos.z * 0.35) > 0.74;
            let ash = if old_patch { 0.064 } else { 0.079 };
            let tint = if lane_line {
                Vec3::new(0.53, 0.34, 0.047)
            } else if edge_line {
                Vec3::new(0.39, 0.39, 0.37)
            } else {
                Vec3::new(ash, ash * 0.98, ash * 0.92)
            };
            tint * aggregate * (1.0 - wet * 0.42) + Vec3::splat(wet * distance.min(80.0) * 0.00045)
        }
        Surface::Gravel => {
            let stone = noise(pos.x * 31.0, pos.z * 31.0).powi(3);
            let grade = 1.0 + macro_wear * 0.30 + stone * 0.70;
            Vec3::new(0.16, 0.132, 0.10) * grade * aggregate * (1.0 - wet * 0.46)
        }
        _ => {
            let grass = (0.18 + offset * 0.037 + macro_wear * 0.32).clamp(0.0, 0.87);
            Vec3::new(0.16, 0.105, 0.065).lerp(Vec3::new(0.054, 0.085, 0.042), grass)
                * aggregate
                * (1.0 - wet * 0.37)
        }
    }
}

fn render(
    effects: &Effects,
    damp: f32,
    camera: (Vec3, Vec3),
    output: PathBuf,
) -> image::ImageResult<()> {
    const W: u32 = 1100;
    const H: u32 = 620;
    let (eye, target) = camera;
    let forward = (target - eye).normalize();
    let lateral = Vec3::Y.cross(forward).normalize();
    let up = forward.cross(lateral);
    let marks = effects.capture_marks();
    let mut dust = effects.capture_dust();
    dust.sort_by(|a, b| {
        a.center
            .distance_squared(eye)
            .total_cmp(&b.center.distance_squared(eye))
    });
    let mut image = RgbImage::new(W, H);
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        let screen_x = (2.0 * (x as f32 + 0.5) / W as f32 - 1.0) * 0.59;
        let screen_y = (1.0 - 2.0 * (y as f32 + 0.5) / H as f32) * 0.59 * H as f32 / W as f32;
        let ray = (forward + lateral * screen_x + up * screen_y).normalize();
        let distance = if ray.y < -0.0001 {
            (-eye.y / ray.y).min(140.0)
        } else {
            140.0
        };
        let pos = eye + ray * distance;
        let haze = sky(ray);
        let background = if distance < 140.0 {
            let (support, surface) = support_at(pos);
            let rubber_depth = marks
                .iter()
                .map(|mark| mark.optical_depth(support, pos))
                .sum::<f32>();
            // Let the original grain show through the bound darkening.
            let pavement = ground(pos, distance, surface, damp) * (-rubber_depth.min(1.5)).exp();
            pavement.lerp(haze, 1.0 - (-distance * 0.0024).exp())
        } else {
            haze
        };
        let mut transmission = 1.0;
        let mut inscatter = Vec3::ZERO;
        for puff in &dust {
            let opacity = 1.0 - (-puff.optical_depth(eye, pos)).exp();
            let daylight = 0.90 + 0.30 * ray.dot(Vec3::new(0.27, 0.35, 0.90)).max(0.0).powi(3);
            inscatter += puff.color * daylight * transmission * opacity;
            transmission *= 1.0 - opacity;
        }
        let color = (background * transmission + inscatter).clamp(Vec3::ZERO, Vec3::ONE);
        let display = |value: f32| (value.powf(1.0 / 2.2) * 255.0).round() as u8;
        *pixel = Rgb([display(color.x), display(color.y), display(color.z)]);
    }
    image.save(output)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: causeway-road-fx <capture-directory>")?;
    fs::create_dir_all(&output)?;
    let camera = (Vec3::new(-0.65, 2.15, 3.4), Vec3::new(2.9, 0.2, 28.2));
    let shoulder_camera = (Vec3::new(3.4, 1.47, 23.8), Vec3::new(7.4, 0.2, 44.8));
    let dry = build_run(0.0);
    let damp = build_run(0.0008);
    let flooded = build_run(0.005);
    let mut bytes = Vec::new();
    dry.save(&mut bytes)?;
    let reload = || {
        Effects::load(bytes.as_slice(), Budgets::default(), |support| {
            support == ROAD
        })
    };
    let mut week_old = reload()?;
    week_old.advance(7.0 * DAY, 0.0);
    let mut weathered = reload()?;
    weathered.advance(7.0 * DAY, 0.0);
    weathered.advance(3.0 * 3_600.0, 1.0);
    for z in [4.0, 20.0, 36.0] {
        for x in [0.0, -1.0] {
            weathered.add_traffic(ROAD, Vec3::new(x, 0.0, z), 4_000);
        }
    }
    for (name, state, wet, view) in [
        ("01-fresh-dry", &dry, 0.0, camera),
        ("02-damp-contact", &damp, 0.5, camera),
        ("03-standing-water", &flooded, 0.9, camera),
        ("04-quiet-road-seven-days", &week_old, 0.0, camera),
        ("05-rain-and-traffic", &weathered, 0.0, camera),
        ("06-dry-shoulder-volume", &dry, 0.0, shoulder_camera),
        ("07-damp-shoulder-volume", &damp, 0.5, shoulder_camera),
    ] {
        render(state, wet, view, output.join(format!("{name}.png")))?;
        println!(
            "{name}: {} rubber splats, {} dust volumes",
            state.capture_marks().len(),
            state.capture_dust().len()
        );
    }
    fs::write(output.join("mark-save.json"), &bytes)?;
    println!("round-trip payload: {} bytes", bytes.len());
    Ok(())
}
