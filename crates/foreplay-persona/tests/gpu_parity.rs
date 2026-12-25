// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The WGSL face library must validate, and on a GPU it must give the same
//! answers as the CPU reference. The GPU half skips (with a note) when no
//! adapter exists; software Vulkan (lavapipe) is enough to run it.

use bevy_math::Vec3;
use foreplay_persona::face_detail::{
    FaceLandmarks, RegionSample, SkinLook, Wrinkles, detail_normal, skin_albedo, skin_cavity,
    skin_height, skin_roughness,
};
use foreplay_persona::face_space::{EyeGlobe, IrisColour};
use foreplay_persona::gpu_shaders::PERSONA_FACE_WGSL;
use foreplay_persona::mouth::MouthMaterial;
use foreplay_persona::scalp_hair::shade_hair;
use foreplay_persona::skin_shading::{
    EyeLidDistances, SkinLight, SkinPoint, portrait_lights, shade_eye_with, shade_mouth,
    shade_skin, studio_sky,
};

const SEED: u32 = 7;
const SKIN_IN: usize = 37;
const SKIN_OUT: usize = 12;
const EYE_IN: usize = 12;
const MOUTH_IN: usize = 12;
const HAIR_IN: usize = 12;

/// Test entry points appended to the library.
const KERNELS: &str = r#"
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;

fn v3(o: u32) -> vec3<f32> { return vec3<f32>(inp[o], inp[o + 1u], inp[o + 2u]); }
fn put3(o: u32, v: vec3<f32>) { outp[o] = v.x; outp[o + 1u] = v.y; outp[o + 2u] = v.z; }

fn test_lights() -> Lights {
    var ls: Lights;
    ls.count = 3u;
    ls.l[0] = Light(normalize(vec3<f32>(-0.55, 0.55, 0.63)), 1.0, vec3<f32>(1.0, 0.97, 0.92) * 1.4, 1.0);
    ls.l[1] = Light(normalize(vec3<f32>(0.75, 0.1, 0.65)), 1.0, vec3<f32>(0.78, 0.84, 1.0) * 0.3, 1.0);
    ls.l[2] = Light(normalize(vec3<f32>(0.55, 0.45, -0.7)), 1.0, vec3<f32>(1.0, 0.9, 0.8) * 0.5, 1.0);
    return ls;
}

@compute @workgroup_size(64)
fn skin_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    let n_samples = arrayLength(&inp) / 34u;
    if (id.x >= n_samples) { return; }
    let o = id.x * 37u;
    let p = v3(o);
    let n = v3(o + 3u);
    let w1 = v3(o + 6u);
    let w2 = v3(o + 9u);
    let r = Region(inp[o + 12u], inp[o + 13u], inp[o + 14u], inp[o + 15u],
                   inp[o + 16u], inp[o + 17u], inp[o + 18u], inp[o + 19u]);
    let look = SkinLook(inp[o + 20u], inp[o + 21u], inp[o + 22u], bitcast<u32>(inp[o + 28u]),
                        inp[o + 23u], inp[o + 24u], inp[o + 25u], inp[o + 26u], inp[o + 27u],
                        inp[o + 32u], inp[o + 33u], inp[o + 34u], inp[o + 35u], inp[o + 36u]);
    let v = v3(o + 29u);
    let albedo = skin_albedo(p, r, look);
    let nd = detail_normal(n, p, w1, w2, r, look);
    var sp: SkinPoint;
    sp.n = n;
    sp.nd = nd;
    sp.albedo = albedo;
    sp.roughness = skin_roughness(r, look);
    sp.ao = 0.8;
    sp.cavity = skin_cavity(p, r, look);
    sp.thin = r.ears * 0.6 + r.nose * 0.1;
    let q = id.x * 12u;
    put3(q, albedo);
    outp[q + 3u] = skin_height(p, r, look);
    outp[q + 4u] = sp.cavity;
    outp[q + 5u] = sp.roughness;
    put3(q + 6u, nd);
    put3(q + 9u, shade_skin(sp, v, test_lights()));
}

@compute @workgroup_size(64)
fn eye_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    let n_samples = arrayLength(&inp) / 12u;
    if (id.x >= n_samples) { return; }
    let o = id.x * 12u;
    var e: Eye;
    e.centre = vec3<f32>(0.033, 1.62, 0.12);
    e.radius = 0.0119;
    e.gaze = normalize(vec3<f32>(0.05, -0.02, 1.0));
    e.iris_radius = 0.0059;
    e.pupil_radius = 0.0023;
    e.iris = bitcast<u32>(inp[o + 10u]);
    e.seed = 7u;
    e.side = 1.0;
    let lids = EyeLids(inp[o + 6u], inp[o + 7u], inp[o + 8u], inp[o + 9u]);
    put3(id.x * 3u, shade_eye(e, v3(o), v3(o + 3u), lids, test_lights()));
}

@compute @workgroup_size(64)
fn mouth_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    let n_samples = arrayLength(&inp) / 12u;
    if (id.x >= n_samples) { return; }
    let o = id.x * 12u;
    put3(id.x * 3u, shade_mouth(bitcast<u32>(inp[o + 11u]), v3(o), v3(o + 3u), v3(o + 6u),
                                inp[o + 9u], inp[o + 10u], test_lights()));
}

@compute @workgroup_size(64)
fn hair_kernel(@builtin(global_invocation_id) id: vec3<u32>) {
    let n_samples = arrayLength(&inp) / 12u;
    if (id.x >= n_samples) { return; }
    let o = id.x * 12u;
    put3(id.x * 3u, shade_hair(v3(o), v3(o + 3u), v3(o + 6u), vec3<f32>(1.0, 0.95, 0.9), 0.8, v3(o + 9u)));
}
"#;

fn source() -> String {
    format!("{PERSONA_FACE_WGSL}\n{KERNELS}")
}

#[test]
fn library_validates() {
    let module = naga::front::wgsl::parse_str(&source()).unwrap_or_else(|e| {
        panic!("WGSL parse error:\n{}", e.emit_to_string(&source()));
    });
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation error: {e:?}"));
}

// Small deterministic generator for sample points.
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    fn unit(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(self.range(-1.0, 1.0), self.range(-1.0, 1.0), self.range(-1.0, 1.0));
            if v.length_squared() > 0.05 && v.length_squared() < 1.0 {
                return v.normalize();
            }
        }
    }
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    module: wgpu::ShaderModule,
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("persona_face_parity"),
        source: wgpu::ShaderSource::Wgsl(source().into()),
    });
    eprintln!("gpu parity on {:?}", adapter.get_info().name);
    Some(Gpu { device, queue, module })
}

fn run(g: &Gpu, entry: &str, input: &[f32], out_len: usize, stride_in: usize) -> Vec<f32> {
    use wgpu::util::DeviceExt;
    let n = input.len() / stride_in;
    let inp = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = (out_len * 4) as u64;
    let outp = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pipe = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &g.module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: inp.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: outp.as_entire_binding() },
        ],
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(n.div_ceil(64) as u32, 1, 1);
    }
    enc.copy_buffer_to_buffer(&outp, 0, &read, 0, size);
    g.queue.submit([enc.finish()]);
    let slice = read.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    g.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let data = slice.get_mapped_range().expect("map");
    bytemuck::cast_slice(&data).to_vec()
}

/// Fraction of samples whose values agree within `tol` (absolute, or
/// relative to the larger value). A few samples may land on the other side
/// of a noise cell boundary from rounding; those are allowed up to `allow`.
fn agree(name: &str, cpu: &[f32], gpu: &[f32], stride: usize, tol: f32, allow: f32) {
    assert_eq!(cpu.len(), gpu.len());
    let n = cpu.len() / stride;
    let mut bad = 0;
    let mut worst = (0.0_f32, 0usize);
    for i in 0..n {
        let mut ok = true;
        for k in 0..stride {
            let (a, b) = (cpu[i * stride + k], gpu[i * stride + k]);
            let err = (a - b).abs() / a.abs().max(b.abs()).max(1.0);
            if !(err <= tol) {
                ok = false;
                if err > worst.0 || err.is_nan() {
                    worst = (err, i * stride + k);
                }
            }
        }
        if !ok {
            bad += 1;
        }
    }
    let frac = bad as f32 / n as f32;
    eprintln!("{name}: {bad}/{n} samples outside {tol} (worst {:?} cpu {} gpu {})",
        worst.0, cpu[worst.1], gpu[worst.1]);
    assert!(frac <= allow, "{name}: {bad}/{n} samples differ (allowed {allow})");
}

fn lights() -> Vec<SkinLight> {
    portrait_lights()
}

#[test]
fn gpu_matches_cpu() {
    let Some(g) = gpu() else {
        eprintln!("gpu_matches_cpu: no GPU adapter, skipped");
        return;
    };
    let mut rng = Rng(42);
    let lights = lights();

    // Skin: points over the face with random regions and looks.
    let n = 2048;
    let mut inp = Vec::with_capacity(n * SKIN_IN);
    let mut cpu = Vec::with_capacity(n * SKIN_OUT);
    let lm = FaceLandmarks::default();
    for _ in 0..n {
        let p = Vec3::new(rng.range(-6.0, 6.0), rng.range(152.0, 168.0), rng.range(9.0, 15.0));
        let nn = rng.unit();
        let w1 = nn.cross(if nn.y.abs() > 0.9 { Vec3::X } else { Vec3::Y }).normalize();
        let w2 = nn.cross(w1);
        let r = RegionSample {
            lips: (rng.f() - 0.6).max(0.0) * 2.5,
            lids: (rng.f() - 0.7).max(0.0) * 3.0,
            nose: rng.f(),
            cheeks: rng.f(),
            forehead: rng.f(),
            beard: rng.f(),
            ears: (rng.f() - 0.8).max(0.0) * 5.0,
            face: rng.range(0.0, 1.2).min(1.0),
        };
        let look = SkinLook {
            age_years: rng.range(18.0, 80.0),
            sex_spectrum: rng.f(),
            melanin: rng.f(),
            seed: SEED,
            freckles: rng.f(),
            flush: rng.f(),
            lip_colour: rng.f(),
            bare: rng.f(),
            eye_shade: rng.f(),
            uneven: rng.f(),
            wrinkles: Wrinkles {
                smile: rng.f(),
                brow_raise: rng.f(),
                frown: rng.f(),
                squint: rng.f(),
            },
            ..SkinLook::default()
        };
        let v = (nn + rng.unit() * 0.5).normalize();
        inp.extend_from_slice(&[p.x, p.y, p.z, nn.x, nn.y, nn.z, w1.x, w1.y, w1.z, w2.x, w2.y, w2.z]);
        inp.extend_from_slice(&[r.lips, r.lids, r.nose, r.cheeks, r.forehead, r.beard, r.ears, r.face]);
        inp.extend_from_slice(&[look.age_years, look.sex_spectrum, look.melanin, look.freckles]);
        inp.extend_from_slice(&[look.wrinkles.smile, look.wrinkles.brow_raise, look.wrinkles.frown, look.wrinkles.squint]);
        inp.push(f32::from_bits(SEED));
        inp.extend_from_slice(&[v.x, v.y, v.z, look.flush, look.lip_colour, look.bare, look.eye_shade, look.uneven]);
        let albedo = skin_albedo(p, &r, &look);
        let nd = detail_normal(nn, p, w1, w2, &r, &look, &lm);
        let sp = SkinPoint {
            p: Vec3::ZERO,
            n: nn,
            nd,
            albedo,
            roughness: skin_roughness(&r, &look),
            ao: 0.8,
            cavity: skin_cavity(p, &r, &look),
            thin: r.ears * 0.6 + r.nose * 0.1,
            pearl: Vec3::ZERO,
            tilt: Vec3::ZERO,
        };
        let c = shade_skin(&sp, v, &lights, studio_sky);
        cpu.extend_from_slice(&[albedo.x, albedo.y, albedo.z, skin_height(p, &r, &look, &lm), sp.cavity, sp.roughness]);
        cpu.extend_from_slice(&[nd.x, nd.y, nd.z, c.x, c.y, c.z]);
    }
    let out = run(&g, "skin_kernel", &inp, n * SKIN_OUT, SKIN_IN);
    agree("skin", &cpu, &out, SKIN_OUT, 2e-3, 0.01);

    // Eyes: points on the visible front of the globe.
    let eye = EyeGlobe {
        side: 1.0,
        centre: Vec3::new(0.033, 1.62, 0.12),
        radius: 0.0119,
        gaze: Vec3::new(0.05, -0.02, 1.0).normalize(),
        iris_radius: 0.0059,
        pupil_radius: 0.0023,
        positions: Vec::new(),
        indices: Vec::new(),
        upper_margin: Vec::new(),
        lower_margin: Vec::new(),
        look: Default::default(),
    };
    let irises = [IrisColour::Brown, IrisColour::Hazel, IrisColour::Green, IrisColour::Blue];
    let mut inp = Vec::new();
    let mut cpu = Vec::new();
    let n = 2048;
    for i in 0..n {
        let d = (eye.gaze + rng.unit() * rng.range(0.0, 0.9)).normalize();
        let p = eye.centre + d * eye.radius;
        let v = (eye.gaze + rng.unit() * 0.4).normalize();
        let lids = EyeLidDistances {
            upper: rng.range(0.0, 0.005),
            lower: rng.range(0.0, 0.003),
            inner: rng.range(0.0, 0.012),
            outer: rng.range(0.0, 0.012),
        };
        let k = i % 4;
        inp.extend_from_slice(&[p.x, p.y, p.z, v.x, v.y, v.z, lids.upper, lids.lower, lids.inner, lids.outer]);
        inp.extend_from_slice(&[f32::from_bits(k as u32), 0.0]);
        let c = shade_eye_with(&eye, p, v, &lids, &lights, studio_sky, irises[k], SEED);
        cpu.extend_from_slice(&[c.x, c.y, c.z]);
    }
    let out = run(&g, "eye_kernel", &inp, n * 3, EYE_IN);
    agree("eye", &cpu, &out, 3, 2e-3, 0.01);

    // Mouth: every material at depths from the lips to the throat.
    let mats = [MouthMaterial::Enamel, MouthMaterial::Gum, MouthMaterial::Tongue, MouthMaterial::Cavity];
    let mut inp = Vec::new();
    let mut cpu = Vec::new();
    for i in 0..n {
        let nn = rng.unit();
        let v = (nn + rng.unit() * 0.6).normalize();
        let rest = Vec3::new(rng.range(-3.0, 3.0), rng.range(153.0, 158.0), rng.range(8.0, 14.0));
        let (edge, ao) = (rng.f(), rng.f());
        let k = i % 4;
        inp.extend_from_slice(&[nn.x, nn.y, nn.z, v.x, v.y, v.z, rest.x, rest.y, rest.z, edge, ao]);
        inp.push(f32::from_bits(k as u32));
        let c = shade_mouth(mats[k], Vec3::ZERO, nn, v, rest, edge, ao, &lights, studio_sky);
        cpu.extend_from_slice(&[c.x, c.y, c.z]);
    }
    let out = run(&g, "mouth_kernel", &inp, n * 3, MOUTH_IN);
    agree("mouth", &cpu, &out, 3, 2e-3, 0.01);

    // Hair fibres.
    let mut inp = Vec::new();
    let mut cpu = Vec::new();
    for _ in 0..n {
        let (t, v, l) = (rng.unit(), rng.unit(), rng.unit());
        let c = Vec3::new(rng.range(0.01, 0.9), rng.range(0.01, 0.7), rng.range(0.01, 0.5));
        inp.extend_from_slice(&[t.x, t.y, t.z, v.x, v.y, v.z, l.x, l.y, l.z, c.x, c.y, c.z]);
        let s = shade_hair(t, v, l, Vec3::new(1.0, 0.95, 0.9), 0.8, c);
        cpu.extend_from_slice(&[s.x, s.y, s.z]);
    }
    let out = run(&g, "hair_kernel", &inp, n * 3, HAIR_IN);
    agree("hair", &cpu, &out, 3, 2e-3, 0.005);
}
