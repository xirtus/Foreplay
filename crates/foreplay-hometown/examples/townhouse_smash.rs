// SPDX-License-Identifier: MPL-2.0
//! Brings down the brick town house of the Tessera example, every brick a piece of its own, and
//! writes where each piece is in every frame.
//!
//! `cargo run --release -p foreplay-hometown --features render,collapse --example townhouse_smash --
//!  [--out DIR] [--seconds S] [--fps N] [--every N] [--size WxH]`

use bevy_math::{Mat3, Vec3};
use foreplay_hometown::ground::Ground;
use foreplay_hometown::layout::{Brief, plan};
use foreplay_hometown::model::Usage;
use foreplay_hometown::parts::GROUND;
use foreplay_hometown::render::brickwork::{self, SHIFT, recipe::Scene};
use foreplay_hometown::render::debris::Debris;
use foreplay_hometown::render::{Daylight, Eye, Painter, State, read_back};
use foreplay_hometown::wreck::{Limb, Wreck};
use std::io::Write;
use std::path::PathBuf;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Y up to Z up.
fn down(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}
fn up(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

/// Where the ball hangs, and where it is at `t`: three swings from the street. It moves along the
/// front only while it is outside.
fn ball(t: f32) -> (Vec3, Vec3) {
    const TURN: f32 = 2.2;
    let hits = [Vec3::new(2.2, 0.0, 6.6), Vec3::new(5.4, 0.0, 4.4), Vec3::new(3.6, 0.0, 9.6)];
    // comes out of the street, is through the front wall at a third of a turn
    let turns = t / TURN + 0.12;
    let k = (turns as usize).min(hits.len() - 1);
    let phase = turns - k as f32;
    let next = hits[(k + 1).min(hits.len() - 1)];
    let along = ((phase - 0.72) / 0.28).clamp(0.0, 1.0);
    let aim = hits[k].lerp(next, along * along * (3.0 - 2.0 * along));
    // the last swing hangs still inside the street
    let y = -2.6 - 6.6 * (std::f32::consts::TAU * phase.min(1.0)).cos();
    let hook = Vec3::new(aim.x, -2.6, 26.0);
    let len = hook.z - aim.z;
    let z = hook.z - (len * len - (y - hook.y).powi(2)).sqrt();
    (hook, Vec3::new(aim.x, y, z))
}

fn main() -> Res<()> {
    let (mut out, mut seconds, mut fps, mut every, mut size) = (PathBuf::from("townhouse_smash"), 6.0f32, 24u32, 0usize, (1280u32, 960u32));
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--out" => out = v.into(),
            "--seconds" => seconds = v.parse()?,
            "--fps" => fps = v.parse()?,
            "--every" => every = v.parse()?,
            "--size" => {
                let (w, h) = v.split_once('x').ok_or("WxH")?;
                size = (w.parse()?, h.parse()?);
            }
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    std::fs::create_dir_all(&out)?;
    let b = plan(&Brief { seed: 4, ..Brief::new(Usage::Townhouse) });
    for p in b.problems() {
        println!("plan: {p}");
    }
    let mut s = Scene::default();
    let mut shell = brickwork::build(&b, &mut s)?;
    let inner = shell.inner;
    // the film counts from the corner of the brickwork
    let mut f = std::mem::take(&mut shell.frame);
    for p in &mut f.parts {
        p.center -= SHIFT;
    }
    for j in &mut f.joints {
        j.at -= SHIFT;
    }
    let adrift = f.joints.iter().filter(|j| j.b == GROUND && j.a as usize >= inner && j.at.z > 0.4).count();
    println!("{adrift} pieces hang on nothing");
    println!("{} parts inside, {} pieces outside, {} left whole, {} joints, {:.0} t", inner, shell.from.len(), shell.whole.len(), f.joints.len(), f.mass() / 1000.0);

    let ground = Ground::around(&b);
    let mut wreck = Wreck::new(f, ground, 1.0 / 120.0);
    println!("{} joints made stronger to stand", wreck.reinforced);
    let rest = wreck.parts.clone();
    let r = 0.75f32;
    let (_, at) = ball(0.0);
    wreck.add_limb(Limb { a: at, b: at + Vec3::Z * 0.02, radius: r });

    // the dust flies on the graphics card; the pictures to check with show every piece as its box
    let mut eyes = {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: Painter::limits(rest.len()).using_resolution(adapter.limits()), ..Default::default() }))?;
        let mut painter = Painter::new(&dev)?;
        painter.set_shapes(&dev, &shell.shapes)?;
        painter.set(&dev, &queue, &b, &wreck.parts, |_| State::default())?;
        let debris = Debris::new(&dev, &queue, &ground)?;
        Some((dev, queue, painter, debris))
    };
    let row = |m: [Vec3; 4]| -> [f32; 12] { [m[0].x, m[1].x, m[2].x, m[3].x, m[0].y, m[1].y, m[2].y, m[3].y, m[0].z, m[1].z, m[2].z, m[3].z] };
    let mut pieces = std::io::BufWriter::new(std::fs::File::create(out.join("pieces.bin"))?);
    let mut boxes = std::io::BufWriter::new(std::fs::File::create(out.join("inside.bin"))?);
    let mut dust = std::io::BufWriter::new(std::fs::File::create(out.join("dust.bin"))?);
    let mut part_of = vec![None; s.instances.len()];
    for (k, &i) in shell.from.iter().enumerate() {
        part_of[i] = Some(inner + k);
    }
    let mut strikes = Vec::new();
    let frames = (seconds * fps as f32) as usize;
    let mut done = 0u32;
    let clock = std::time::Instant::now();
    for n in 0..frames {
        let until = (n as f32 * 120.0 / fps as f32).round() as u32;
        while done < until {
            let (_, at) = ball((done + 1) as f32 / 120.0);
            wreck.move_limb(0, at, at + Vec3::Z * 0.02);
            wreck.step(Vec3::ZERO);
            done += 1;
            if let Some((dev, queue, _, debris)) = &mut eyes {
                debris.hear(&wreck.events, &wreck.parts);
                debris.step(dev, queue, 1.0 / 120.0);
            }
        }
        let moved = |i: usize, col: [Vec3; 4]| -> [f32; 12] {
            if wreck.gone[i] {
                return [0.0; 12];
            }
            let q = wreck.parts[i].rotation * rest[i].rotation.inverse();
            let t = wreck.parts[i].center - q * rest[i].center;
            row([up(q * col[0]), up(q * col[1]), up(q * col[2]), up(q * col[3] + t)])
        };
        for (k, i) in s.instances.iter().enumerate() {
            let col = [0, 1, 2, 3].map(|c| down(Vec3::new(i.m[0][c], i.m[1][c], i.m[2][c])));
            let m = part_of[k].map_or_else(|| row(col.map(up)), |p| moved(p, col));
            pieces.write_all(bytemuck::cast_slice(&m))?;
        }
        for (i, p) in rest[..inner].iter().enumerate() {
            let a = Mat3::from_quat(p.rotation);
            let m = moved(i, [a.x_axis * p.half.x * 2.0, a.y_axis * p.half.y * 2.0, a.z_axis * p.half.z * 2.0, p.center]);
            boxes.write_all(bytemuck::cast_slice(&m))?;
        }
        if let Some((dev, queue, _, debris)) = &eyes {
            let puffs = debris.dust(dev, queue);
            dust.write_all(&(puffs.len() as u32).to_le_bytes())?;
            for p in puffs {
                let (at, [r, g, b]) = (up(p.at), p.colour);
                dust.write_all(&p.id.to_le_bytes())?;
                dust.write_all(bytemuck::cast_slice(&[at.x, at.y, at.z, p.radius, p.density, r, g, b]))?;
            }
        }
        let (hook, at) = ball(done as f32 / 120.0);
        strikes.push([up(hook).to_array(), up(at).to_array()]);
        if n % 12 == 0 {
            println!("frame {n}: {:?}, {:.0} s", wreck.tally, clock.elapsed().as_secs_f32());
        }
        if let Some((dev, queue, painter, debris)) = &mut eyes
            && every > 0
            && n % every == 0
        {
            let changed = wreck.take_changed();
            painter.update(queue, &wreck.parts, changed, |i| State { hidden: wreck.gone[i], broken: wreck.broken[i], wear: if i < inner { wreck.wear(i) } else { 0.4 * wreck.wear(i) }, ..Default::default() })?;
            let eye = Eye { at: Vec3::new(-2.5, -19.0, 5.0), target: Vec3::new(3.7, 0.0, 6.6), fov: 50.0 };
            let t = painter.draw(dev, queue, size, 1, &eye, &Daylight::default(), &mut |enc, lit| debris.draw(dev, queue, enc, lit)).clone();
            let px = read_back(dev, queue, &t);
            let img = image::RgbaImage::from_raw(size.0, size.1, px).ok_or("size")?;
            image::DynamicImage::ImageRgba8(img).to_rgb8().save(out.join(format!("check-{n:03}.png")))?;
        }
    }
    let list: Vec<_> = rest[..inner]
        .iter()
        .map(|p| serde_json::json!({ "size": (p.half * 2.0).to_array(), "material": format!("{:?}", p.material), "kind": format!("{:?}", p.kind), "paint": if p.paint[0] < 0.0 { None } else { Some(p.paint) } }))
        .collect();
    let note = serde_json::json!({
        "frames": frames, "fps": fps, "pieces": s.instances.len(), "inside": inner,
        "layout": "for each frame, for each piece: 12 little-endian f32, rows of a 3x4 matrix, metres, Y up; all zero = shattered",
        "dust": "dust.bin, for each frame: u32 count, then per puff u32 id and 8 f32: centre x y z (Y up), radius, density 0 to 1, linear r g b",
        "inside_box": "matrices of inside.bin place a cube from -0.5 to 0.5",
        "whole": shell.whole, "ball_radius": r, "hook_and_ball": strikes, "inside_parts": list,
    });
    std::fs::write(out.join("smash.json"), serde_json::to_vec(&note)?)?;
    println!("{frames} frames in {:.0} s", clock.elapsed().as_secs_f32());
    Ok(())
}
