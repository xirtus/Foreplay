// SPDX-License-Identifier: MPL-2.0
//! Path-traced underwater pictures of reef pieces.
//!
//! `reefshot OUT.png [--size WxH] [--samples N] [--clay] [--depth M] [--eye x,y,z]
//!  [--target x,y,z] [--fov D] [--sun x,y,z] [--exposure E] THING...` where a THING is
//!  `form:sx,sy,sz:seed[:key=value,...]`: block, ledge, arch or rubble, with the keys x y z yaw
//!  scale undercut holes growth cells lod life. Or staghorn, table, brain, fan, boulder, plate,
//!  pillar, plume, tubes or barrel, where the size may be left out: `brain::3:x=1`.
//!  Cold water: cobble, granite, pile, pinnacle. `settle=3` puts corals on a reef rock.
use std::time::Instant;

use bevy_math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_quarry::noise::noise;
use foreplay_reef::{
    ColdForm, ColdSpec, Coral, CoralSpec, Form, Lod, ReefSpec, SettleSpec, Vertex, cold_rock,
    coral, reef_rock, settle,
};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vert {
    pos: [f32; 3],
    bed: f32,
    normal: [f32; 3],
    fresh: f32,
    open: f32,
    thing: u32,
    pad: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Node {
    lo: [f32; 3],
    first: u32,
    hi: [f32; 3],
    count: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Thing {
    r: [[f32; 4]; 3],
    kind: u32,
    seed: u32,
    life: f32,
    pad: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    v: [[f32; 4]; 8],
    size: [u32; 2],
    frame: u32,
    clay: u32,
}

fn bvh(v: &[Vert], tris: &mut [[u32; 4]]) -> Vec<Node> {
    let p = |i: u32| Vec3::from(v[i as usize].pos);
    let mut items: Vec<(Vec3, [u32; 4])> = tris
        .iter()
        .map(|t| ((p(t[0]) + p(t[1]) + p(t[2])) / 3.0, *t))
        .collect();
    let zero = Node {
        lo: [0.0; 3],
        first: 0,
        hi: [0.0; 3],
        count: 0,
    };
    let mut nodes = vec![zero];
    let mut work = vec![(0usize, 0usize, items.len())];
    while let Some((k, a, b)) = work.pop() {
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (mut cl, mut ch) = (lo, hi);
        for (c, t) in &items[a..b] {
            for i in &t[..3] {
                lo = lo.min(p(*i));
                hi = hi.max(p(*i));
            }
            cl = cl.min(*c);
            ch = ch.max(*c);
        }
        nodes[k] = Node {
            lo: lo.into(),
            first: a as u32,
            hi: hi.into(),
            count: (b - a) as u32,
        };
        if b - a <= 4 {
            continue;
        }
        let e = ch - cl;
        let ax = if e.x > e.y && e.x > e.z {
            0
        } else if e.y > e.z {
            1
        } else {
            2
        };
        let m = (a + b) / 2;
        items[a..b].select_nth_unstable_by(m - a, |x, y| x.0[ax].total_cmp(&y.0[ax]));
        let c = nodes.len();
        nodes.extend([zero, zero]);
        nodes[k].first = c as u32;
        nodes[k].count = 0;
        work.push((c, a, m));
        work.push((c + 1, m, b));
    }
    for (t, i) in tris.iter_mut().zip(&items) {
        *t = i.1;
    }
    nodes
}

fn v3(s: &str) -> Vec3 {
    let p: Vec<f32> = s.split(',').map(|x| x.parse().expect("number")).collect();
    Vec3::new(p[0], p[1], p[2])
}

#[allow(clippy::too_many_lines)]
fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("reefshot OUT.png ...");
    let (mut w, mut h, mut samples, mut clay) = (1280u32, 720u32, 48u32, 0u32);
    let (mut eye, mut target) = (Vec3::new(0.0, 0.55, 1.6), Vec3::new(0.0, 0.12, 0.0));
    let (mut fov, mut sun) = (32f32, Vec3::new(-0.45, 0.85, 0.35));
    let (mut depth, mut exposure) = (5.0f32, 1.0f32);
    let mut verts: Vec<Vert> = Vec::new();
    let mut tris: Vec<[u32; 4]> = Vec::new();
    let mut things = vec![Thing::default()];
    let mut grown_before = std::collections::HashMap::<(u32, u64), Vec<Lod>>::new();
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--size" => {
                let s = val();
                let (a, b) = s.split_once('x').expect("WxH");
                (w, h) = (a.parse().expect("W"), b.parse().expect("H"));
            }
            "--samples" => samples = val().parse().expect("N"),
            "--clay" => clay = 1,
            "--eye" => eye = v3(&val()),
            "--target" => target = v3(&val()),
            "--sun" => sun = v3(&val()),
            "--depth" => depth = val().parse().expect("metres"),
            "--exposure" => exposure = val().parse().expect("number"),
            "--fov" => fov = val().parse().expect("degrees"),
            _ => {
                let part: Vec<&str> = a.split(':').collect();
                let keys = part.get(3).copied().unwrap_or("");
                let key = |k: &str| {
                    keys.split(',')
                        .filter_map(|s| s.split_once('='))
                        .find(|(a, _)| *a == k)
                        .map(|(_, v)| v.parse::<f32>().expect("number"))
                };
                let t = Instant::now();
                let seed: u64 = part[2].parse().expect("seed");
                let grown = match part[0] {
                    "staghorn" => Some(Coral::Staghorn),
                    "table" => Some(Coral::Table),
                    "brain" => Some(Coral::Brain),
                    "fan" => Some(Coral::SeaFan),
                    "boulder" => Some(Coral::Boulder),
                    "plate" => Some(Coral::Plate),
                    "pillar" => Some(Coral::Pillar),
                    "plume" => Some(Coral::Plume),
                    "tubes" => Some(Coral::TubeSponge),
                    "barrel" => Some(Coral::BarrelSponge),
                    _ => None,
                };
                let mut piece = if let Some(kind) = grown {
                    let size = if part[1].is_empty() {
                        kind.usual_size()
                    } else {
                        v3(part[1])
                    };
                    let mut s = CoralSpec::new(kind, size, seed);
                    s.cells = key("cells").map_or(s.cells, |v| v as u32);
                    coral(&s).expect("grow")
                } else if let Some(form) = match part[0] {
                    "cobble" => Some(ColdForm::Boulder),
                    "granite" => Some(ColdForm::Block),
                    "pile" => Some(ColdForm::Pile),
                    "pinnacle" => Some(ColdForm::Pinnacle),
                    _ => None,
                } {
                    let mut s = ColdSpec::new(form, v3(part[1]), seed);
                    s.cells = key("cells").map_or(s.cells, |v| v as u32);
                    cold_rock(&s).expect("cook")
                } else {
                    let form = match part[0] {
                        "block" => Form::Block,
                        "ledge" => Form::Ledge,
                        "arch" => Form::Arch,
                        "rubble" => Form::Rubble,
                        o => panic!("no piece {o}"),
                    };
                    let mut s = ReefSpec::new(form, v3(part[1]), seed);
                    s.undercut = key("undercut").unwrap_or(s.undercut);
                    s.holes = key("holes").unwrap_or(s.holes);
                    s.growth = key("growth").unwrap_or(s.growth);
                    s.cells = key("cells").map_or(s.cells, |v| v as u32);
                    reef_rock(&s).expect("cook")
                };
                println!(
                    "{} {seed}: triangles {:?}, {:.0} ms",
                    part[0],
                    piece
                        .lods
                        .iter()
                        .map(|l| l.indices.len() / 3)
                        .collect::<Vec<_>>(),
                    t.elapsed().as_secs_f32() * 1000.0
                );
                let settled = key("settle").map_or(Vec::new(), |thick| {
                    let s = SettleSpec {
                        seed,
                        thick,
                        largest: key("largest").unwrap_or(0.8),
                        ..Default::default()
                    };
                    settle(&piece, &s)
                });
                let lod = key("lod")
                    .map_or(0, |v| v as usize)
                    .min(piece.lods.len() - 1);
                let mesh = piece.lods.swap_remove(lod);
                let (vs, is, kind, seed) = (mesh.vertices, mesh.indices, piece.kind, seed as u32);
                let at = Vec3::new(
                    key("x").unwrap_or(0.0),
                    key("y").unwrap_or(0.0),
                    key("z").unwrap_or(0.0),
                );
                let scale = key("scale").unwrap_or(1.0);
                let m = Mat3::from_rotation_y(key("yaw").unwrap_or(0.0).to_radians());
                let life = key("life").unwrap_or(1.0);
                let mut put =
                    |vs: &[Vertex], is: &[u32], kind, seed, m: Mat3, at: Vec3, scale: f32| {
                        let inv = m.transpose() * (1.0 / scale);
                        let o = inv * at;
                        let id = things.len() as u32;
                        let row = |i: usize| [inv.x_axis[i], inv.y_axis[i], inv.z_axis[i], -o[i]];
                        things.push(Thing {
                            r: [row(0), row(1), row(2)],
                            kind,
                            seed,
                            life,
                            pad: 0.0,
                        });
                        let base = verts.len() as u32;
                        verts.extend(vs.iter().map(|v| Vert {
                            pos: (m * Vec3::from(v.pos) * scale + at).into(),
                            bed: v.uv[0],
                            normal: (m * Vec3::from(v.normal)).into(),
                            fresh: v.uv[1],
                            open: v.aux,
                            thing: id,
                            pad: [0; 2],
                        }));
                        tris.extend(
                            is.chunks_exact(3)
                                .map(|t| [t[0] + base, t[1] + base, t[2] + base, 0]),
                        );
                    };
                put(&vs, &is, kind, seed, m, at, scale);
                for s in &settled {
                    // two colonies of each kind are enough, turned and scaled
                    let own = u64::from(s.pick % 2) + 3;
                    let l = grown_before
                        .entry((s.coral as u32, own))
                        .or_insert_with(|| {
                            let spec = CoralSpec::new(s.coral, s.coral.usual_size(), own);
                            coral(&spec).expect("grow").lods
                        });
                    let to = m * s.at * scale + at;
                    // as fine as the eye can tell; give --eye first
                    let seen = s.scale * scale / eye.distance(to);
                    let l = &l[usize::from(seen < 0.16) + usize::from(seen < 0.055)];
                    put(
                        &l.vertices,
                        &l.indices,
                        s.coral as u32,
                        s.pick % 5,
                        m * Mat3::from_quat(s.turn),
                        to,
                        s.scale * scale,
                    );
                }
                if !settled.is_empty() {
                    println!("  {} corals settled on it", settled.len());
                }
            }
        }
    }
    // the sea floor: sand in ripples, finer near the middle
    let base = verts.len() as u32;
    let n = 700u32;
    let far = |i: u32| {
        let t = i as f32 / (n - 1) as f32 * 2.0 - 1.0;
        t * 6.0 + t * t * t * t * t * 40.0
    };
    let height = |x: f32, z: f32| {
        let p = Vec3::new(x, 0.0, z);
        let bend = noise(p * 0.45) * 1.6 + noise(p * 1.7) * 0.35;
        let a = (x * 0.55 + z + bend) * 26.0;
        let crest = 1.0 - (a * 0.5).sin().abs();
        let near = 0.35 + 0.65 * noise(p * 0.8 + Vec3::splat(5.0)).abs().min(1.0);
        -0.03 + 0.030 * crest * near + 0.05 * noise(p * 0.6) + 0.004 * noise(p * 23.0)
    };
    for j in 0..n {
        for i in 0..n {
            let (x, z) = (far(i), far(j));
            let e = 0.004;
            let (dx, dz) = (
                (height(x + e, z) - height(x - e, z)) / (2.0 * e),
                (height(x, z + e) - height(x, z - e)) / (2.0 * e),
            );
            verts.push(Vert {
                pos: [x, height(x, z), z],
                bed: 0.0,
                normal: Vec3::new(-dx, 1.0, -dz).normalize().into(),
                fresh: 1.0,
                open: 1.0,
                thing: 0,
                pad: [0; 2],
            });
            if i + 1 < n && j + 1 < n {
                let k = base + i + n * j;
                tris.extend([[k, k + n, k + 1, 0], [k + 1, k + n, k + n + 1, 0]]);
            }
        }
    }
    let nodes = bvh(&verts, &mut tris);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("device");
    let fwd = (target - eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd);
    let x = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
    let mut view = View {
        v: [
            x(eye, 0.0),
            x(right, 0.0),
            x(up, 0.0),
            x(fwd, (fov.to_radians() * 0.5).tan()),
            x(sun.normalize(), 0.00015),
            [2.5, 2.35, 2.15, 0.0],
            [0.80, 0.90, 1.0, 0.0],
            [0.50, 0.44, 0.35, depth],
        ],
        size: [w, h],
        frame: 0,
        clay,
    };
    let store = |d: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: d,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let uni = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&view),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bytes = u64::from(w * h) * 16;
    let film = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let back = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let src = format!(
        "{}\n{}\n{}",
        foreplay_quarry::ROCK_LOOK_WGSL,
        foreplay_reef::REEF_LOOK_WGSL,
        include_str!("../../shaders/reefshot.wgsl")
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bufs = [
        uni.clone(),
        store(bytemuck::cast_slice(&nodes)),
        store(bytemuck::cast_slice(&verts)),
        store(bytemuck::cast_slice(&tris)),
        store(bytemuck::cast_slice(&things)),
        film.clone(),
    ];
    let entries: Vec<_> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    });
    let t = Instant::now();
    for f in 0..samples {
        view.frame = f;
        queue.write_buffer(&uni, 0, bytemuck::bytes_of(&view));
        let mut e = device.create_command_encoder(&Default::default());
        {
            let mut p = e.begin_compute_pass(&Default::default());
            p.set_pipeline(&pipe);
            p.set_bind_group(0, &bind, &[]);
            p.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        queue.submit([e.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
    let mut e = device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(&film, 0, &back, 0, bytes);
    queue.submit([e.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = back.slice(..).get_mapped_range().expect("map");
    let px: &[[f32; 4]] = bytemuck::cast_slice(&data);
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        let c = px[(x + y * w) as usize];
        image::Rgb([0, 1, 2].map(|k| {
            // a filmic shoulder, then sRGB
            // a diver's camera, balanced for the blue
            let v = c[k] / c[3] * exposure * [1.70, 0.86, 0.78][k];
            let v = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
            let v = v.clamp(0.0, 1.0);
            let s = if v < 0.003_130_8 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5) as u8
        }))
    });
    img.save(&out).expect("write");
    println!(
        "{out}: {} triangles, {samples} samples, {:.1} s",
        tris.len(),
        t.elapsed().as_secs_f32()
    );
}
