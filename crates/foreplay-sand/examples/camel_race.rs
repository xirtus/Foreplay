// SPDX-License-Identifier: MPL-2.0
//! Grows the camels and riders of the race, and lets them run by themselves to look at.
//!
//! `cargo run --release -p foreplay-sand --features app,live --example camel_race -- pack OUT.bin`
//! `... -- play SANDWAYS.bin OUT.bin DIR SECONDS EVERY WxH [SIDE]` (SIDE turns the camera, radians)

use bevy_math::Vec3;
use foreplay_people::astride::AstrideBody;
use foreplay_people::mover::body_bones;
use foreplay_people::PoseSpec;
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::robe::puppet::{Posed, Puppet};
use foreplay_persona::robe::{Dress, under_robe};
use foreplay_polyamour::dromedary::ridden::{Ridden, SEAT, STIRRUP};
use foreplay_polyamour::dromedary::{CamelSpec, Part};
use foreplay_sand::dunes::live::mount::{Mount, Stable};
use foreplay_sand::dunes::live::race::{Race, Rein};
use foreplay_sand::dunes::live::{Mill, Pack};
use foreplay_sand::dunes::render::{NEEDS, kind};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// How high the crown of the seated rider is put, so that the clothes find neck and brow.
const CROWN: f32 = 1.70;

fn mount(seed: u32) -> Mount {
    let r = Ridden::new(&CamelSpec { racing: true, seed, cell: 0.034, ..Default::default() });
    let c = r.camel;
    let kinds = c.parts.iter().map(|p| match p {
        Part::Fur => [kind::FUR, 0.0],
        Part::Eye => [kind::PERSON, 0.0],
        Part::Woven => [kind::CLOTH, 5.0],
        Part::Rope => [kind::ROPE, 0.0],
        Part::Wood => [kind::WOOD, 0.0],
    });
    Mount { seed, size: r.size, kinds: kinds.collect(), uv: c.uv, colors: c.colors, triangles: c.triangles, chin: c.chin, hide: r.hide }
}

struct Moment {
    points: Vec<Vec3>,
    normals: Vec<Vec3>,
    neck: Vec3,
    wrists: [Vec3; 2],
}

fn rider(under: &Mount) -> Res<(Puppet, Vec3, [Vec3; 2])> {
    let person = cast_person(cast_member("Nova").ok_or("no such person")?)?;
    let mut body = AstrideBody::new(&person).ok_or("not a whole skeleton")?;
    let grips = [Vec3::new(0.085, 2.27, 0.80), Vec3::new(-0.085, 2.25, 0.79)];
    let mut colors = Vec::new();
    // `gone` runs through the stride; at a gallop the back throws them up and they fold to take it
    let mut posed = |gone: Option<f32>| -> Res<Moment> {
        let swing = |late: f32| gone.map_or(0.0, |g| ((g - late) * std::f32::consts::TAU).cos());
        let going = if gone.is_some() { 1.0 } else { 0.0 };
        let lift = Vec3::new(0.0, 0.018 * going + 0.018 * swing(0.30), 0.012 * swing(0.05));
        let hands = Vec3::new(0.0, 0.020 * swing(0.45), 0.045 * swing(0.20) + 0.05 * going);
        let perch = foreplay_motion::riding::Perch {
            seat: SEAT + lift,
            grips: grips.map(|g| g + hands),
            outward: [Vec3::new(0.80, 0.25, -0.55).normalize(), Vec3::new(-0.80, 0.25, -0.55).normalize()],
            feet: [STIRRUP, STIRRUP * Vec3::new(-1.0, 1.0, 1.0)],
            toes_down: [0.45; 2],
            crouch: 0.10 * going + 0.08 * swing(0.55),
            tuck: 0.30 * going + 0.10 * swing(0.40),
            sole: 0.012,
            ..Default::default()
        };
        let (spec, _, _) = body.pose(&perch);
        let mesh = person.mesh(&person.pose(&spec)?);
        let all = |a: &[[f32; 3]]| a.iter().map(|&p| Vec3::from(p)).collect::<Vec<_>>();
        colors = mesh.colors.iter().map(|c| [c[0], c[1], c[2]]).collect();
        let at = |b: &str| body.place(b).ok_or(format!("no {b}"));
        Ok(Moment { points: all(&mesh.positions), normals: all(&mesh.normals), neck: at("cervical_7").or_else(|_| at("cervical_5"))?, wrists: [at("carpal_proximal.L")?, at("carpal_proximal.R")?] })
    };
    let still = posed(None)?;
    let steps = 10;
    let ride = (0..steps).map(|k| posed(Some(k as f32 / steps as f32))).collect::<Res<Vec<_>>>()?;
    let crown = still.points.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    // from the camel's axes to the rider's
    let off = Vec3::new(0.0, crown - CROWN, still.neck.z);
    // what shows is told by the body that stands with its arms out
    let skin = person.pose(&PoseSpec::rest())?;
    let rest = person.mesh(&skin);
    let low = rest.positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    let tall = rest.positions.iter().map(|p| p[1]).fold(f32::MIN, f32::max) - low;
    let wrist = body_bones(&person).iter().find(|b| b.name == "carpal_proximal.L").ok_or("no wrist")?.head.x;
    println!("{tall:.2} m tall, wrists {wrist:.2} out, crown at {crown:.2}, neck at {:.2?}", still.neck);
    let hand = |p: [f32; 3]| p[0].abs() > wrist - 0.05;
    let seen: Vec<Option<(f32, [f32; 3])>> = rest.positions.iter().zip(&rest.normals).zip(&colors).map(|((p, n), c)| {
        if hand(*p) {
            // skin is skin; the cuff of whatever is worn below becomes a linen sleeve
            let sleeve = c[1] < c[0] * 0.30 || c[2] > c[0] * 0.80;
            return Some((0.0, if sleeve { [0.36, 0.27, 0.17] } else { *c }));
        }
        let q = Vec3::new(p[0], p[1] - low, p[2]);
        under_robe(q, Vec3::from(*n), *c, tall).map(|(r, c)| (r.distance(q), c))
    }).collect();
    // the camel's back and saddle, for the clothes to lie on
    let near = |p: Vec3| (-0.42..1.0).contains(&p.z) && p.y > 1.25 && p.y < crown - 0.35;
    let back: Vec<(Vec3, Vec3)> = under.hide.points.iter().zip(&under.hide.normals).map(|(p, n)| (*p / under.size, *n)).filter(|(p, _)| near(*p)).collect();
    let finish = |m: &Moment| {
        let points: Vec<Vec3> = m.points.iter().zip(&m.normals).zip(&seen).map(|((p, n), s)| *p + *n * s.map_or(0.0, |s| s.0) - off).collect();
        // the hands come out of the sleeves: to the clothes the arm ends at the wrist
        let mut shape = points.clone();
        for (q, r) in shape.iter_mut().zip(&rest.positions) {
            if hand(*r) {
                *q = m.wrists[usize::from(r[0] < 0.0)] - off + (*q + off - m.wrists[usize::from(r[0] < 0.0)]) * 0.12;
            }
        }
        let mut normals = m.normals.clone();
        shape.extend(back.iter().map(|b| b.0 - off));
        normals.extend(back.iter().map(|b| b.1));
        Posed { points, normals: m.normals.clone(), shape: Some((shape, normals)) }
    };
    let triangles: Vec<[u32; 3]> = rest.indices.chunks_exact(3).filter(|f| f.iter().all(|&i| seen[i as usize].is_some())).map(|f| [f[0], f[1], f[2]]).collect();
    let shown: Vec<[f32; 3]> = seen.iter().map(|s| s.map_or([0.0; 3], |s| s.1)).collect();
    let (ride, still) = (ride.iter().map(finish).collect::<Vec<_>>(), finish(&still));
    let p = Puppet::new(&ride, &[], &still, &triangles, &shown, &Dress { fine: 0.42, hem: 0.62, width: 0.40, ..Default::default() });
    Ok((p, off, grips.map(|g| g - off)))
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: usize| a.get(k).map(String::as_str);
    match get(0) {
        Some("pack") => {
            let mounts: Vec<Mount> = [3, 5, 8].into_iter().map(mount).collect();
            let (rider, seat, grips) = rider(&mounts[0])?;
            let s = Stable { mounts, rider, seat, grips };
            let b = s.bytes();
            println!("{} KB, {:?} points a camel, {} of the rider's skin", b.len() / 1024, s.mounts.iter().map(|m| m.uv.len()).collect::<Vec<_>>(), s.rider.skin.len());
            Stable::read(&b).ok_or("the file does not read back")?;
            std::fs::write(get(1).ok_or("where to?")?, b)?;
        }
        Some("play") => {
            let pack = Pack::read(&std::fs::read(get(1).ok_or("which dunes?")?)?).ok_or("the dunes are not whole")?;
            let stable = Stable::read(&std::fs::read(get(2).ok_or("which camels?")?)?).ok_or("the camels are not whole")?;
            let out = std::path::PathBuf::from(get(3).ok_or("where to?")?);
            std::fs::create_dir_all(&out)?;
            let (seconds, every): (f32, usize) = (get(4).unwrap_or("20").parse()?, get(5).unwrap_or("120").parse()?);
            let (w, h) = get(6).unwrap_or("960x540").split_once('x').ok_or("WxH")?;
            let (w, h): (u32, u32) = (w.parse()?, h.parse()?);
            let side: f32 = get(7).unwrap_or("0").parse()?;
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), required_features: NEEDS, ..Default::default() }))?;
            let mut mill = Mill::new(&pack.sea);
            let mut race = Race::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm, 2, &pack.ripples, stable, &mill);
            println!("gates at {:.0?}", race.gates);
            let tex = device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
            let bpr = (w * 4).next_multiple_of(256);
            let dt = 1.0 / 60.0;
            let mut spent = [0.0f32; 3];
            let from: usize = get(8).unwrap_or("0").parse()?;
            if let Some(far) = get(9) {
                race.far = far.parse()?;
            }
            for k in 0..(seconds / dt) as usize {
                let t = std::time::Instant::now();
                if k % 15 == 0 {
                    let at = race.racers[0].at();
                    mill.turn(at[0], at[1], race.pace());
                    race.arrive(&queue, &mill.dunes.sand, mill.still(), &mill.dunes.slid, &mill.looks, 0.25);
                }
                spent[0] += t.elapsed().as_secs_f32();
                let t = std::time::Instant::now();
                race.step(&queue, &Rein { alone: true, ..Default::default() }, dt);
                spent[1] += t.elapsed().as_secs_f32();
                if k % 300 == 0 {
                    println!("{:.0} s:{}", race.seconds, race.racers.iter().enumerate().map(|(i, r)| format!("  {}. gate {} {:.1} m/s gait {:.0} breath {:.1} down {:.2}", race.place(i), r.gates, r.walker.speed, r.walker.gait, r.breath, r.down)).collect::<String>());
                }
                if k % every == every - 1 && k >= from {
                    let t = std::time::Instant::now();
                    race.draw(&device, &queue, &tex.create_view(&Default::default()), (w, h), side);
                    let back = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(bpr * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                    let mut enc = device.create_command_encoder(&Default::default());
                    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
                    queue.submit([enc.finish()]);
                    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                    device.poll(wgpu::PollType::wait_indefinitely())?;
                    let px = back.slice(..).get_mapped_range()?.chunks_exact(bpr as usize).flat_map(|r| &r[..w as usize * 4]).copied().collect();
                    image::RgbaImage::from_raw(w, h, px).ok_or("size")?.save(out.join(format!("race_{k:05}.png")))?;
                    spent[2] += t.elapsed().as_secs_f32();
                } else {
                    device.poll(wgpu::PollType::Poll)?;
                    queue.submit([]);
                }
            }
            println!("spent {spent:.1?} on dunes, race, pictures; places {:?}", (0..race.racers.len()).map(|k| race.place(k)).collect::<Vec<_>>());
        }
        _ => return Err("pack OUT.bin, or play SANDWAYS.bin OUT.bin DIR SECONDS EVERY WxH".into()),
    }
    Ok(())
}
