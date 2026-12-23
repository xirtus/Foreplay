// SPDX-License-Identifier: MPL-2.0
//! A knotted rug whose pile is real: every tuft is a mesh, bare feet have pressed it down along
//! the nap, and a hand has brushed one stroke of it the other way.
//!
//! With `new` the rug is as it came from the loom.
//!
//! `cargo run --release -p foreplay-tessera-scatter --example rug -- out.png [new]`

use foreplay_tessera_scatter::{
    camera, GroundMap, GroundResponse, ScatterInstance, ScatterLight, ScatterLod, ScatterPrototype, ScatterRenderer, ScatterVertex, SunShadow,
};

/// One instance is a square of pile this wide (m), the pile this tall.
const PATCH: f32 = 0.02;
const PILE: f32 = 0.009;
/// The rug, in patches.
const RUG: [i32; 2] = [70, 50];
const SIZE: [u32; 2] = [2000, 1125];
/// Drawn this many times larger, then averaged down.
const FINE: u32 = 2;

/// `uv` is the foot of the tuft in the patch (m), `a` is -1 where the patch is turned round.
const MATERIAL: &str = r"
fn hash(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.547); }
fn scatter_material(s: ScatterSurface) -> vec4f {
    if (s.material == 0u) { return vec4f(0.045, 0.03, 0.02, 1.0); }
    let patch_at = vec2f(f32(s.seed % 1024u), f32(s.seed / 1024u)) * 0.02;
    let foot = patch_at + s.uv * s.a;
    let knot = floor(foot / 0.0022);
    // stepped diamonds in a madder field
    let cell = (fract(knot / vec2f(90.0, 90.0)) - 0.5) * 90.0;
    let d = abs(cell.x) + abs(cell.y);
    var c = vec3f(0.25, 0.035, 0.028);
    if (d < 24.0) { c = vec3f(0.50, 0.40, 0.27); }
    if (d < 20.0) { c = vec3f(0.022, 0.035, 0.075); }
    if (d < 11.0) { c = vec3f(0.36, 0.14, 0.04); }
    if (d < 5.0) { c = vec3f(0.50, 0.40, 0.27); }
    c *= 0.78 + 0.44 * hash(knot);                              // no two knots took the dye alike
    // light has a hard time between the tufts
    return vec4f(c * (0.8 + 0.3 * s.aux), mix(0.12, 1.0, s.aux * s.aux));
}";

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().unwrap_or_else(|| "rug.png".into());
    let new = args.next().is_some();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("a graphics adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");

    let mut protos = vec![backing()];
    protos.extend((0..4).map(tufts));
    let mut how = vec![GroundResponse::Surface];
    how.resize(protos.len(), GroundResponse::Pile);
    let mut things = vec![ScatterInstance { m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], ..Default::default() }];
    let corner = RUG.map(|n| n as f32 * -0.5 * PATCH);
    for k in 0..RUG[0] * RUG[1] {
        let (i, j) = (k % RUG[0], k / RUG[0]);
        let (x, z) = (corner[0] + (i as f32 + 0.5) * PATCH, corner[1] + (j as f32 + 0.5) * PATCH);
        // the nap runs along +x, and back where the hand went
        let brushed = !new && stroke(x, z) > 0.4;
        let nap = if brushed { -1.0 } else { 1.0 };
        things.push(ScatterInstance {
            m: [[nap, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, nap, z]],
            proto: 1 + ((i * 7 + j * 13 + i * j) % 4) as u32,
            seed: i as u32 + 1024 * j as u32,
            a: nap,
            sat: 0.0,
        });
    }
    let mut map = GroundMap::new([360, 260], 0.004, [-0.72, -0.52]);
    if !new {
        map.update(|k, c| {
            let (x, z) = ((k % 360) as f32 * 0.004 - 0.718, (k / 360) as f32 * 0.004 - 0.518);
            // the whole rug has been lived on a little
            c.wear = foot(x + 0.24, z + 0.12, 1.0).max(foot(x - 0.22, z - 0.03, -1.0)).max(0.6 * stroke(x, z)).max(0.1);
        });
    }

    let (cf, df) = (wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Depth32Float);
    let mut sc = ScatterRenderer::with_sun_shadows(&device, &protos, MATERIAL, cf, df, 4096).expect("renderer");
    sc.set_instances(&device, &things).expect("instances");
    sc.set_ground(&device, &queue, &map, &how).expect("ground");
    let [w, h] = SIZE.map(|n| n * FINE);
    let cam = camera::look_at([0.0, 0.62, 0.50], [0.0, 0.0, 0.035], 40f32.to_radians(), w, h, 0.02, 10.0);
    let light = ScatterLight {
        sun_dir: [-0.75, 0.62, -0.35],
        sun_color: [2.6, 2.2, 1.75],
        translucency: 0.1,
        sky_color: [0.42, 0.46, 0.54],
        ground_color: [0.16, 0.12, 0.10],
    };
    let sun = SunShadow { center: [0.0; 3], radius: 0.85, reach: 0.5, softness: 0.0012 };

    let target = |format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
            view_formats: &[],
        })
    };
    let color = target(cf, wgpu::TextureUsages::COPY_SRC);
    let (cv, dv) = (color.create_view(&Default::default()), target(df, wgpu::TextureUsages::empty()).create_view(&Default::default()));
    let row = (w * 4).next_multiple_of(256);
    let back = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    sc.encode_cull_with_sun(&queue, &mut enc, &cam, &light, &sun);
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &cv,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.045, b: 0.04, a: 1.0 }), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &dv,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        sc.draw(&mut pass);
    }
    enc.copy_texture_to_buffer(
        color.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &back,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
        },
        color.size(),
    );
    queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let bytes = back.slice(..).get_mapped_range().expect("mapped").to_vec();
    let picture = image::RgbImage::from_fn(SIZE[0], SIZE[1], |x, y| {
        let mut sum = [0u32; 3];
        for (dx, dy) in (0..FINE * FINE).map(|k| (k % FINE, k / FINE)) {
            let at = ((y * FINE + dy) * row + (x * FINE + dx) * 4) as usize;
            for (s, b) in sum.iter_mut().zip(&bytes[at..]) {
                *s += u32::from(*b);
            }
        }
        image::Rgb(sum.map(|s| (s / (FINE * FINE)) as u8))
    });
    picture.save(&out).expect("save");
    println!("rug [{}]: {} patches of pile, {out}", adapter.get_info().name, things.len() - 1);
}

/// How firmly a hand brushed the pile here (0..1).
fn stroke(x: f32, z: f32) -> f32 {
    let off = (z - 0.205 - 0.035 * (x * 8.0).sin()).abs().max((x.abs() - 0.3) * 0.7);
    ((0.055 - off) * 40.0).clamp(0.0, 1.0)
}

/// How far a bare foot at the origin, toes towards -z, presses (0..1). `side` is 1 for the left
/// foot and -1 for the right.
fn foot(x: f32, z: f32, side: f32) -> f32 {
    // (across, along, half width, half length) in metres, the big toe on the inner side
    let pads = [
        (0.0, -0.095, 0.029, 0.036),
        (-0.018, -0.03, 0.019, 0.055),
        (-0.016, 0.045, 0.026, 0.032),
        (0.016, 0.055, 0.027, 0.030),
        (0.030, 0.112, 0.0135, 0.018),
        (0.008, 0.114, 0.0085, 0.012),
        (-0.010, 0.107, 0.008, 0.011),
        (-0.026, 0.096, 0.0075, 0.010),
        (-0.039, 0.082, 0.007, 0.009),
    ];
    pads.iter().fold(0.0f32, |most, (px, pz, w, l)| {
        let d = ((x * side - px) / w).hypot((-z - pz) / l);
        most.max(((1.1 - d) * 5.0).clamp(0.0, 1.0))
    })
}

fn backing() -> ScatterPrototype {
    let [w, l] = RUG.map(|n| n as f32 * 0.5 * PATCH);
    let corner = |x: f32, z: f32| ScatterVertex { pos: [x * w, 0.0, z * l], normal: [0.0, 1.0, 0.0], ..Default::default() };
    let vertices = vec![corner(-1.0, -1.0), corner(-1.0, 1.0), corner(1.0, 1.0), corner(1.0, -1.0)];
    ScatterPrototype { lods: vec![ScatterLod { vertices, indices: vec![0, 1, 2, 0, 2, 3], min_px: 0.0 }], material: 0, two_sided: false }
}

/// A square of pile: near, every knot's tuft with its two cut yarn ends; far, one stout tuft for
/// every three knots or so, so that about the same share of the backing stays covered.
fn tufts(kind: u32) -> ScatterPrototype {
    let mut state = kind.wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    let mut dice = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / 16_777_216.0
    };
    let mut lod = |n: usize, ends: usize, sides: usize, min_px: f32| {
        let mut l = ScatterLod { min_px, ..Default::default() };
        let gap = PATCH / n as f32;
        for k in 0..n * n * ends {
            let knot = k / ends;
            let at = [knot % n, knot / n].map(|c| (c as f32 + 0.5) * gap - 0.5 * PATCH);
            let foot = at.map(|c| c + (dice() - 0.5) * gap * 0.6);
            let tip = foot.map(|c| c + (dice() - 0.5) * gap * 1.1);
            let tall = PILE * (0.88 + 0.2 * dice());
            let thick = gap * if ends > 1 { 0.36 } else { 0.62 };
            let turn = dice() * std::f32::consts::TAU;
            let first = l.vertices.len() as u32;
            // foot, belly, frayed tip
            for (h, r) in [(0.0, 0.8), (0.7, 1.05), (1.0, 0.45)] {
                for s in 0..sides {
                    let (sin, cos) = (turn + s as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                    let mid = [0, 1].map(|i| foot[i] + (tip[i] - foot[i]) * h);
                    l.vertices.push(ScatterVertex {
                        pos: [mid[0] + cos * thick * r, h * tall, mid[1] + sin * thick * r],
                        normal: if h < 1.0 { [cos * 0.95, 0.3, sin * 0.95] } else { [cos * 0.5, 0.86, sin * 0.5] },
                        uv: at,
                        aux: h,
                    });
                }
            }
            let n = sides as u32;
            for ring in 0..2 {
                for s in 0..n {
                    let (a, b) = (first + ring * n + s, first + ring * n + (s + 1) % n);
                    l.indices.extend([a, a + n, b, b, a + n, b + n]);
                }
            }
            for s in 2..n {
                l.indices.extend([first + 2 * n, first + 2 * n + s, first + 2 * n + s - 1]);
            }
        }
        l
    };
    ScatterPrototype { lods: vec![lod(9, 2, 5, 30.0), lod(5, 1, 4, 0.0)], material: 1, two_sided: false }
}
