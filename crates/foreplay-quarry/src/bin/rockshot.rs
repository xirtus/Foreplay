// SPDX-License-Identifier: MPL-2.0
//! Path-traced pictures of rocks.
//!
//! `rockshot OUT.png [--size WxH] [--samples N] [--clay] [--eye x,y,z] [--target x,y,z] [--fov D]
//!  [--sun x,y,z] THING...` where a THING is
//!  `kind:sx,sy,sz:seed[:key=value,...]` (keys x z yaw buried wear chips cracks steps relief bed
//!  cells lod lichen moss) or `file.rock:x=..,z=..,yaw=..,scale=..`, a dumped mesh.
use std::time::Instant;

use bevy_math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_quarry::{Lithology, StoneSpec, Vertex, quarry};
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
    lichen: f32,
    moss: f32,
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
    let out = args.next().expect("rockshot OUT.png ...");
    let (mut w, mut h, mut samples, mut clay) = (1280u32, 720u32, 48u32, 0u32);
    let (mut eye, mut target) = (Vec3::new(0.0, 0.55, 1.6), Vec3::new(0.0, 0.12, 0.0));
    let (mut fov, mut sun) = (32f32, Vec3::new(-0.6, 0.62, 0.35));
    let mut verts: Vec<Vert> = Vec::new();
    let mut tris: Vec<[u32; 4]> = Vec::new();
    let mut things = vec![Thing::default()];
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
            "--fov" => fov = val().parse().expect("degrees"),
            _ => {
                let part: Vec<&str> = a.split(':').collect();
                let file = part[0].ends_with(".rock");
                let keys = part.get(if file { 1 } else { 3 }).copied().unwrap_or("");
                let key = |k: &str| {
                    keys.split(',')
                        .filter_map(|s| s.split_once('='))
                        .find(|(a, _)| *a == k)
                        .map(|(_, v)| v.parse::<f32>().expect("number"))
                };
                let t = Instant::now();
                let (vs, is, kind, seed): (Vec<Vertex>, Vec<u32>, u32, u32) = if file {
                    let b = std::fs::read(part[0]).expect("read rock");
                    let n =
                        |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().expect("4")) as usize;
                    let (nv, ni) = (n(0), n(4));
                    (
                        bytemuck::pod_collect_to_vec(&b[8..8 + nv * 36]),
                        bytemuck::pod_collect_to_vec(&b[8 + nv * 36..8 + nv * 36 + ni * 4]),
                        key("kind").unwrap_or(0.0) as u32,
                        1,
                    )
                } else {
                    let l = match part[0] {
                        "granite" => Lithology::Granite,
                        "sandstone" => Lithology::Sandstone,
                        "limestone" => Lithology::Limestone,
                        "basalt" => Lithology::Basalt,
                        "slate" => Lithology::Slate,
                        "gneiss" => Lithology::Gneiss,
                        o => panic!("no rock {o}"),
                    };
                    let seed: u64 = part[2].parse().expect("seed");
                    let mut s = StoneSpec::new(l, v3(part[1]), seed);
                    s.buried = key("buried").unwrap_or(s.buried);
                    s.wear = key("wear").unwrap_or(s.wear);
                    s.relief = key("relief").unwrap_or(s.relief);
                    s.bed = key("bed").unwrap_or(s.bed);
                    s.chips = key("chips").map_or(s.chips, |v| v as u32);
                    s.cracks = key("cracks").map_or(s.cracks, |v| v as u32);
                    s.steps = key("steps").map_or(s.steps, |v| v as u32);
                    s.cells = key("cells").map_or(s.cells, |v| v as u32);
                    let mut r = quarry(&s).expect("cook");
                    let lod = key("lod").map_or(0, |v| v as usize).min(r.lods.len() - 1);
                    println!(
                        "{} {} wear {:.2} chips {} cracks {} steps {}: triangles {:?}, {:.0} ms",
                        part[0],
                        seed,
                        s.wear,
                        s.chips,
                        s.cracks,
                        s.steps,
                        r.lods
                            .iter()
                            .map(|l| l.indices.len() / 3)
                            .collect::<Vec<_>>(),
                        t.elapsed().as_secs_f32() * 1e3
                    );
                    let m = r.lods.swap_remove(lod);
                    (m.vertices, m.indices, l as u32, seed as u32)
                };
                let at = Vec3::new(
                    key("x").unwrap_or(0.0),
                    key("y").unwrap_or(0.0),
                    key("z").unwrap_or(0.0),
                );
                let scale = key("scale").unwrap_or(1.0);
                let m = Mat3::from_rotation_y(key("yaw").unwrap_or(0.0).to_radians());
                let inv = m.transpose() * (1.0 / scale);
                let o = inv * at;
                let id = things.len() as u32;
                let row = |i: usize| [inv.x_axis[i], inv.y_axis[i], inv.z_axis[i], -o[i]];
                things.push(Thing {
                    r: [row(0), row(1), row(2)],
                    kind,
                    seed,
                    lichen: key("lichen").unwrap_or(0.5),
                    moss: key("moss").unwrap_or(0.0),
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
            }
        }
    }
    let base = verts.len() as u32;
    for (x, z) in [
        (-300.0, -300.0),
        (300.0, -300.0),
        (300.0, 300.0),
        (-300.0, 300.0),
    ] {
        verts.push(Vert {
            pos: [x, 0.0, z],
            bed: 0.0,
            normal: [0.0, 1.0, 0.0],
            fresh: 0.0,
            open: 1.0,
            thing: 0,
            pad: [0; 2],
        });
    }
    tris.extend([[base, base + 2, base + 1, 0], [base, base + 3, base + 2, 0]]);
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
            [2.9, 2.62, 2.2, 0.0],
            [0.62, 0.74, 0.92, 0.0],
            [0.046, 0.033, 0.023, 0.0],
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
        "{}\n{}",
        foreplay_quarry::ROCK_LOOK_WGSL,
        include_str!("../../shaders/rockshot.wgsl")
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
            let v = c[k] / c[3] * 0.72;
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
