// SPDX-License-Identifier: MPL-2.0
//! Pictures of the land plants as their sliders shape them, on Foreplay's own forest soil.
//!
//! `cargo run --release -p foreplay-flora --example land_gallery -- OUT_DIR [--size 1600x1000] ROW...`
//!
//! A row is one picture: plants side by side, joined by `+`, each a plant's name and what to
//! change on it: `oak+oak,wind=0.9+oak,season=autumn,height=9`. Besides the sliders a plant takes
//! `season=`, `material=`, `seed=`, `lod=` (0 is the finest, 3 the coarsest), and the colours `leaf=`, `flower=` and `wood=` as `0.1/0.2/0.6`.
//! `NAME:` in front of a row names its file, `NAME~0.5:` also moves closer.
mod gpu;

use bevy_math::Vec3;
use foreplay_flora::garden::{
    Dial, Finish, LandLod, LandMesh, LandPlant, Season, Sort, Style, Tissue,
};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

type Error = Box<dyn std::error::Error>;
/// A plant, its seed and how fine it is drawn.
type Asked = (Style, u64, LandLod);

#[derive(Debug)]
pub struct Scene {
    pub protos: Vec<ScatterPrototype>,
    pub things: Vec<ScatterInstance>,
    pub eye: Vec3,
    pub target: Vec3,
    /// Half the width of what is shown.
    pub reach: f32,
    pub high: f32,
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().ok_or("give a folder for the pictures")?);
    std::fs::create_dir_all(&out)?;
    let (mut size, mut rows) = ([1600_u32, 1000], Vec::new());
    while let Some(a) = args.next() {
        if a == "--size" {
            let v = args.next().ok_or("--size 1600x1000")?;
            let (w, h) = v.split_once('x').ok_or("--size 1600x1000")?;
            size = [w.parse()?, h.parse()?];
        } else {
            rows.push(a);
        }
    }
    let gpu = gpu::Gpu::new()?;
    for row in &rows {
        let (name, plants) = row.split_once(':').unwrap_or((row, row));
        let (name, near) = name.split_once('~').unwrap_or((name, "1"));
        let plants = plants
            .split('+')
            .map(parse)
            .collect::<Result<Vec<_>, _>>()?;
        let scene = scene(&plants, near.parse()?, size[0] as f32 / size[1] as f32);
        gpu.picture(&scene, size)?
            .save(out.join(format!("{name}.png")))?;
        println!("{name}");
    }
    Ok(())
}

fn parse(text: &str) -> Result<Asked, Error> {
    let mut words = text.split(',');
    let name = words.next().unwrap_or_default();
    let plant = LandPlant::from_slug(name).ok_or(format!("no plant called {name}"))?;
    let (mut style, mut seed, mut lod) = (Style::new(plant), 7, LandLod::Near);
    for w in words {
        let (key, to) = w.split_once('=').ok_or(format!("{w}: say height=8"))?;
        let colour = || -> Result<Option<[f32; 3]>, Error> {
            let c: Vec<f32> = to.split('/').map(str::parse).collect::<Result<_, _>>()?;
            Ok(Some(
                <[f32; 3]>::try_from(c).map_err(|_| "a colour is 0.1/0.2/0.6")?,
            ))
        };
        match key {
            "seed" => seed = to.parse()?,
            "lod" => {
                let found = LandLod::ALL.get(to.parse::<usize>()?);
                lod = *found.ok_or("lod is 0 to 3")?;
            }
            "leaf" => style.leaf_colour = colour()?,
            "flower" => style.flower_colour = colour()?,
            "wood" => style.wood_colour = colour()?,
            "season" => {
                let found = Season::ALL.iter().find(|s| s.1 == to);
                style.season = found.ok_or(format!("no season called {to}"))?.0;
            }
            "material" => {
                let found = Finish::ALL.iter().find(|f| f.1 == to);
                style.finish = Some(found.ok_or(format!("no material called {to}"))?.0);
            }
            _ => {
                let dial = Dial::from_key(key).ok_or(format!("no slider called {key}"))?;
                let done = style.set(dial, to.parse()?);
                done.ok_or(format!("{name} has no slider {key}"))?;
            }
        }
    }
    Ok((style, seed, lod))
}

/// The ground: never flat, and level enough to compare plants on.
fn land(x: f32, z: f32, size: f32) -> f32 {
    let (u, v) = (x / size, z / size);
    size * (0.035 * (u * 1.7 + 0.6).sin() * (v * 1.3 + 0.2).cos()
        + 0.012 * (u * 5.1 + v * 3.7).sin())
}

fn scene(plants: &[Asked], near: f32, aspect: f32) -> Scene {
    let grown: Vec<LandMesh> = plants
        .iter()
        .map(|(s, seed, lod)| s.grow(*seed, *lod))
        .collect();
    let boxes: Vec<[Vec3; 2]> = grown.iter().map(LandMesh::bounds).collect();
    let high = boxes.iter().map(|b| b[1].y).fold(0.0, f32::max).max(0.004);
    let sort = plants[0].0.plant().sort();
    let gap = boxes.iter().map(|b| b[1].x - b[0].x).fold(0.0, f32::max) * 0.06;
    let (mut protos, mut things) = (Vec::new(), Vec::new());
    // side by side, each with the room it needs
    let mut at = 0.0;
    let mut feet = Vec::new();
    for b in &boxes {
        feet.push(at - b[0].x);
        at += b[1].x - b[0].x + gap;
    }
    let wide = at - gap;
    let size = high.max(wide * 0.35);
    for (mesh, x) in grown.iter().zip(&feet) {
        let x = x - wide * 0.5;
        for wood in [true, false] {
            let lod = paint(mesh, wood);
            if !lod.indices.is_empty() {
                things.push(place(protos.len(), [x, land(x, 0.0, size), 0.0], 0.0, 1.0));
                protos.push(ScatterPrototype {
                    lods: vec![lod],
                    material: 1,
                    two_sided: !wood,
                });
            }
        }
    }
    let reach = (wide * 0.5).max(high * 0.5 * aspect);
    protos.push(ground(size, reach));
    things.push(place(protos.len() - 1, [0.0; 3], 0.0, 1.0));
    if matches!(sort, Sort::Tree | Sort::Shrub) {
        meadow(&mut protos, &mut things, size, reach);
    }
    let fov: f32 = gpu::FOV.to_radians();
    let away = (reach / aspect * 1.12).max(high * 0.61) / (fov * 0.5).tan() * near;
    // small things are looked down on, trees are not
    let up = match sort {
        Sort::Tree | Sort::Shrub => 0.02,
        Sort::Low | Sort::Litter => 0.75,
        Sort::Fern => 0.42,
        _ => 0.24,
    };
    let target = Vec3::Y * high * 0.47;
    let mut eye = target + Vec3::new(0.0, up, 1.0).normalize() * away;
    eye.y = eye.y.max(land(eye.x, eye.z, size) + 0.06 * size.min(20.0));
    Scene {
        protos,
        things,
        eye,
        target,
        reach,
        high,
    }
}

fn place(proto: usize, to: [f32; 3], yaw: f32, scale: f32) -> ScatterInstance {
    let (s, c) = yaw.sin_cos();
    ScatterInstance {
        m: [
            [c * scale, 0.0, s * scale, to[0]],
            [0.0, scale, 0.0, to[1]],
            [-s * scale, 0.0, c * scale, to[2]],
        ],
        proto: proto as u32,
        ..Default::default()
    }
}

/// The wood, or all the rest, with the colour in `uv` and `aux`.
fn paint(mesh: &LandMesh, wood: bool) -> ScatterLod {
    let is = |i: u32| (mesh.vertices[i as usize].tissue == Tissue::Wood) == wood;
    let vertices = mesh.vertices.iter().map(|v| ScatterVertex {
        pos: v.position,
        normal: v.normal,
        uv: [v.color[0], v.color[1]],
        aux: v.color[2],
    });
    let tris = mesh.indices.chunks_exact(3).filter(|t| is(t[0]));
    ScatterLod {
        vertices: vertices.collect(),
        indices: tris.flatten().copied().collect(),
        min_px: 0.0,
    }
}

fn ground(size: f32, reach: f32) -> ScatterPrototype {
    const N: usize = 400;
    let half = reach * 14.0;
    let mut l = ScatterLod::default();
    for k in 0..(N + 1) * (N + 1) {
        // finer in the middle
        let far = |i: usize| {
            let t = i as f32 / N as f32 * 2.0 - 1.0;
            t * t.abs() * half
        };
        let (x, z) = (far(k % (N + 1)), far(k / (N + 1)));
        let e = size * 0.01;
        let dx = land(x + e, z, size) - land(x - e, z, size);
        let dz = land(x, z + e, size) - land(x, z - e, size);
        let n = Vec3::new(-dx, 2.0 * e, -dz).normalize();
        l.vertices.push(ScatterVertex {
            pos: [x, land(x, z, size), z],
            normal: n.to_array(),
            uv: [0.0; 2],
            aux: 0.0,
        });
    }
    for k in 0..N * N {
        let a = (k % N + k / N * (N + 1)) as u32;
        let b = a + N as u32 + 1;
        l.indices.extend([a, b, a + 1, a + 1, b, b + 1]);
    }
    ScatterPrototype {
        lods: vec![l],
        material: 0,
        two_sided: false,
    }
}

/// Grass, ferns and flowers of our own under the trees.
fn meadow(
    protos: &mut Vec<ScatterPrototype>,
    things: &mut Vec<ScatterInstance>,
    size: f32,
    reach: f32,
) {
    let sorts = [
        (LandPlant::Bluegrass, 14, 1.6),
        (LandPlant::RedFescue, 14, 1.5),
        (LandPlant::HairGrass, 3, 1.0),
        (LandPlant::WoodFern, 1, 1.0),
        (LandPlant::OxeyeDaisy, 1, 0.8),
    ];
    let mut bag = Vec::new();
    for (k, (plant, share, scale)) in sorts.into_iter().enumerate() {
        // a piece of turf is a dozen tufts, everything else stands by itself
        let turf = if plant.sort() == Sort::Grass { 12 } else { 1 };
        let [near, far] = [(LandLod::Middle, 60.0), (LandLod::Far, 0.0)].map(|(lod, min_px)| {
            let mut all = ScatterLod {
                min_px,
                ..Default::default()
            };
            for i in 0..turf {
                let one = paint(&Style::new(plant).grow((k * 20 + i) as u64, lod), false);
                let (s, c) = (i as f32 * 2.4).sin_cos();
                let off = 0.17 * (i as f32).sqrt();
                let first = all.vertices.len() as u32;
                all.vertices.extend(one.vertices.into_iter().map(|mut v| {
                    v.pos[0] += c * off;
                    v.pos[2] += s * off;
                    v
                }));
                all.indices.extend(one.indices.iter().map(|i| i + first));
            }
            all
        });
        bag.extend(std::iter::repeat_n((protos.len(), scale), share));
        protos.push(ScatterPrototype {
            lods: vec![near, far],
            material: 1,
            two_sided: true,
        });
    }
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut dice = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / 16_777_216.0
    };
    // a wood behind it all
    let first = protos.len();
    for (k, plant) in [
        LandPlant::Oak,
        LandPlant::Spruce,
        LandPlant::Beech,
        LandPlant::Birch,
    ]
    .into_iter()
    .enumerate()
    {
        let tree = Style::new(plant).grow(k as u64 + 40, LandLod::Far);
        for wood in [true, false] {
            protos.push(ScatterPrototype {
                lods: vec![paint(&tree, wood)],
                material: 1,
                two_sided: !wood,
            });
        }
    }
    for _ in 0..420 {
        let x = (dice() - 0.5) * reach * 9.0;
        let z = -reach * (2.6 + 2.2 * dice() + 0.5 * (x / reach).sin());
        let (kind, yaw, scale) = (
            (dice() * 4.0) as usize * 2,
            dice() * std::f32::consts::TAU,
            0.6 + 0.5 * dice(),
        );
        let scale = scale * (reach / 45.0).clamp(0.12, 1.2);
        for part in 0..2 {
            things.push(place(
                first + kind + part,
                [x, land(x, z, size), z],
                yaw,
                scale,
            ));
        }
    }
    for _ in 0..60_000 {
        // thinner far away, where one covers the next
        let (t, a) = (dice(), dice() * std::f32::consts::TAU);
        let far = reach * 3.0 * t.powf(0.7);
        let (x, z) = (a.cos() * far, a.sin() * far + reach);
        let clear = (x * 0.31).sin() * (z * 0.27 + 1.0).cos() + 0.35 * (x * 1.3 + z * 0.9).sin();
        if clear > 0.35 + 0.5 * dice() {
            continue;
        }
        let (proto, scale) = bag[(dice() * bag.len() as f32) as usize];
        let scale = scale * (0.7 + 0.7 * dice());
        things.push(place(
            proto,
            [x, land(x, z, size), z],
            dice() * std::f32::consts::TAU,
            scale,
        ));
    }
}
