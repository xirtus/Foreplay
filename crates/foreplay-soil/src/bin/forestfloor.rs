// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A square metre of forest floor at knee height, every piece real geometry:
//! `forestfloor --shots DIR [--size WxH] [--samples N] [--sky N] [--only NAME]`.
use foreplay_soil::pieces::PieceRenderer;
use foreplay_soil::render::Shot;
use foreplay_soil::{Mulch, Piece, Shapes, Soil, Spoil, Window, scatter};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let mut dir = PathBuf::from("soil-shots");
    let (mut size, mut samples, mut sky) = ((1920u32, 1080u32), 2u32, 48u32);
    let mut only: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--shots" => dir = PathBuf::from(val()),
            "--size" => {
                let s = val();
                let (w, h) = s.split_once('x').expect("WxH");
                size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            "--samples" => samples = val().parse().expect("N"),
            "--sky" => sky = val().parse().expect("N"),
            "--only" => only = Some(val()),
            _ => {
                eprintln!(
                    "forestfloor [--shots DIR] [--size WxH] [--samples N] [--sky N] [--only NAME]"
                );
                std::process::exit(2);
            }
        }
    }
    std::fs::create_dir_all(&dir).expect("make shots dir");
    let want = |n: &str| only.as_deref().is_none_or(|o| n.contains(o));
    let r = PieceRenderer::new().expect("graphics");
    let t = Instant::now();
    let shapes = Shapes::grow(5);
    println!(
        "{} shapes, {} triangles at their finest, {:.1} s",
        shapes.all.len(),
        shapes
            .all
            .iter()
            .map(|p| p.lods[0].triangles())
            .sum::<usize>(),
        t.elapsed().as_secs_f32()
    );
    let base = Shot {
        width: size.0,
        height: size.1,
        samples,
        fov: 40.0,
        sun: [-0.55, 0.62, -0.50],
        sun_strength: 5.2,
        sun_colour: [1.0, 0.92, 0.80],
        sky_colour: [0.80, 0.88, 0.94],
        exposure: 1.15,
        canopy: 0.42,
        ..Default::default()
    };
    let shoot = |soil: &Soil, w: Window, extra: &[Piece], shots: &[(&str, Shot)]| {
        if !shots.iter().any(|(n, _)| want(n)) {
            return;
        }
        let t = Instant::now();
        let mut floor = scatter(soil, &shapes, w, 7);
        floor.pieces.extend_from_slice(extra);
        let l = r.load(&floor, &shapes);
        println!(
            "{} pieces, {:.1} M triangles if all drawn at their finest, {:.1} s",
            floor.pieces.len(),
            l.triangles() as f64 / 1e6,
            t.elapsed().as_secs_f32()
        );
        for (name, shot) in shots {
            if !want(name) {
                continue;
            }
            let t = Instant::now();
            let px = r.draw(&l, shot, sky);
            let img = image::RgbaImage::from_raw(shot.width, shot.height, px).expect("size");
            let path = dir.join(format!("{name}.png"));
            image::DynamicImage::ImageRgba8(img)
                .to_rgb8()
                .save(&path)
                .expect("write picture");
            println!(
                "wrote {} in {:.1} s",
                path.display(),
                t.elapsed().as_secs_f32()
            );
        }
    };

    let mut soil = Soil::forest(600, 0.01, 11, true);
    // knee height over the edge of the moss
    let (x, z) = (-0.75, 0.62);
    let y = soil.height(x, z);
    let knee = Shot {
        eye: [x + 0.12, y + 0.56, z + 0.58],
        target: [x, y + 0.02, z - 0.02],
        ..base
    };
    let close = Shot {
        eye: [x + 0.10, y + 0.20, z + 0.26],
        target: [x, y + 0.02, z],
        fov: 34.0,
        ..base
    };
    shoot(
        &soil,
        Window {
            x,
            z: z - 0.1,
            half: 1.1,
        },
        &[],
        &[("1-knee", knee), ("2-close", close)],
    );

    // the field stones that stand furthest out, with what grew and fell on them
    let mut big = soil.stones.clone();
    let out = |s: &foreplay_soil::Stone| s.y + s.r * s.flat - soil.height(s.x + s.r, s.z);
    big.sort_by(|a, b| out(b).total_cmp(&out(a)));
    for (st, name) in big.iter().zip(["8-stone", "9-stone", "10-stone"]) {
        let y = st.y + st.r * st.flat;
        let shot = Shot {
            // from the sunny side
            eye: [st.x - 0.60, y + 0.22, st.z + 0.32],
            target: [st.x, y - 0.05, st.z],
            canopy: 0.75,
            ..base
        };
        let w = Window {
            x: st.x,
            z: st.z - 0.2,
            half: 0.95,
        };
        shoot(&soil, w, &[], &[(name, shot)]);
    }

    // a bed of leaf mulch, and a wet handful pulled out of it
    if want("7-mulch") {
        let (x, z) = (0.3, 0.05);
        let y = soil.height(x, z);
        let mut m = Mulch::lay(&shapes, (x, z), 0.34, 0.13, 0.8, 3, |x, z| {
            soil.height(x, z)
        });
        m.cut(x, z + 0.04, (0.08, 0.997));
        let before = m.kg();
        let h = m.pull(x + 0.02, z - 0.05, 0.05, 40);
        println!(
            "mulch: {} leaves, {:.0} g dry; a handful of {} leaves, {:.0} g, {} torn, {:.1} N",
            m.sheets.len(),
            before * 1000.0,
            h.sheets.len(),
            h.kg() * 1000.0,
            h.torn,
            h.force
        );
        let mut p = m.pieces(&shapes);
        p.extend(h.raised(x + 0.02, z - 0.05, 0.14));
        let shot = Shot {
            eye: [x + 0.10, y + 0.36, z + 0.62],
            target: [x + 0.01, y + 0.15, z],
            fov: 35.0,
            sun: [-0.45, 0.70, 0.42],
            canopy: 0.72,
            sun_strength: 3.6,
            ..base
        };
        shoot(&soil, Window { x, z, half: 0.75 }, &p, &[("7-mulch", shot)]);
    }

    // a hole cut with a spade, the soil heaped beside it
    let (px, pz) = (0.55, -0.55);
    let rim = soil.height(px, pz);
    let mut spoil = Spoil::default();
    for s in 0..15 {
        spoil.add(&soil.dig(px - 0.35 + s as f32 * 0.05, pz, 0.13, 0.42));
    }
    let mut part = spoil;
    for q in part.kg.iter_mut() {
        *q /= 9.0;
    }
    for s in 0..9 {
        let x = px - 0.48 + s as f32 * 0.12;
        soil.spill(x, pz + 0.70 + 0.04 * ((s * 7) % 3) as f32, 0.13, &part);
    }
    let pit = Shot {
        eye: [px + 0.10, rim + 0.52, pz - 0.62],
        target: [px, rim - 0.14, pz + 0.10],
        fov: 44.0,
        sun: [-0.35, 0.80, -0.50],
        canopy: 0.62,
        ..base
    };
    let heap = Shot {
        eye: [px - 0.75, rim + 0.85, pz + 1.50],
        target: [px - 0.08, rim + 0.05, pz + 0.72],
        fov: 40.0,
        canopy: 0.55,
        ..base
    };
    let foot = soil.height(px - 0.2, pz + 0.95);
    let clods = Shot {
        eye: [px - 0.35, foot + 0.34, pz + 1.36],
        target: [px - 0.2, foot, pz + 0.98],
        fov: 34.0,
        canopy: 0.62,
        ..base
    };
    let wall = Shot {
        eye: [px + 0.05, rim + 0.16, pz - 0.26],
        target: [px, rim - 0.12, pz + 0.10],
        fov: 46.0,
        sun: [-0.35, 0.80, -0.50],
        canopy: 0.62,
        ..base
    };
    shoot(
        &soil,
        Window {
            x: px,
            z: pz + 0.4,
            half: 1.45,
        },
        &[],
        &[
            ("3-cut", pit),
            ("4-heap", heap),
            ("5-clods", clods),
            ("6-wall", wall),
        ],
    );
}
