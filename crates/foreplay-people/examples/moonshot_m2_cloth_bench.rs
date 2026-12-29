// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Standalone headless `wgpu` micro-benchmark for **Moonshot M2**:
//! workgroup-resident `tinyNeDO`-style `C_hid=16` cloth optimizer + analytic `DualBone` capsules.
//!
//! Benchmarks `100` dressed torsos (`1,536` cloth verts each = `153,600` verts total,
//! `~5.92` edges/vert) running `--iters <N>` (default `2`) optimization iterations/frame
//! completely on-GPU:
//! - `NEDO0001`-sized `C_hid=16` MLP (`6,144` `f32` = `24,576` B, 4 iteration weight banks)
//!   loaded ONCE per workgroup into `var<workgroup>` shared memory (`12,288` B packed `f16x2`
//!   via core WGSL `pack2x16float` — zero `shader-f16` extension, strictly inside
//!   `wgpu::Limits::default()`).
//! - Analytic collision against `6` torso/arm/hip/ribcage capsules derived from posed `DualBone`
//!   joints (zero BVH rebuilds, zero CPU readback during the timed loop).
//! - Clearly marked `synthetic_weights_perf_probe: true`; see `nedo_v2_cloth_bench` for real
//!   trained `#1070` `NEDO0001` weights.
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --features gpu \
//!     --example moonshot_m2_cloth_bench -- [--json] [--iters <N>]

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("moonshot_m2_cloth_bench requires --features gpu");
    std::process::exit(1);
}

#[cfg(feature = "gpu")]
fn main() {
    use bytemuck::{Pod, Zeroable};
    use std::fmt::Write as _;
    use std::time::Instant;

    const WGSL_SRC: &str = include_str!("../shaders/tiny_nedo_cloth.wgsl");
    const N_PEOPLE: usize = 100;
    const COLS: usize = 32;
    const ROWS: usize = 48;
    const VERTS_PER_PERSON: usize = COLS * ROWS; // 1,536
    const TOTAL_VERTS: usize = N_PEOPLE * VERTS_PER_PERSON; // 153,600
    const BONES_PER_PERSON: usize = 10;
    const CAPS_PER_PERSON: usize = 6;
    const WEIGHT_BANKS: usize = 4;
    const WEIGHT_F32_COUNT: usize = 6144; // 4 weight banks * 1,536 f32 = 24,576 B (NEDO0001-sized)
    const WEIGHT_BYTES: usize = WEIGHT_F32_COUNT * size_of::<f32>();
    const WG_WEIGHT_BYTES: usize = 3072 * size_of::<u32>(); // 12,288 B packed f16x2
    const WG_SHARED_BYTES: usize = WG_WEIGHT_BYTES + 12 * 16 + 2 * 16; // 12,512 B <= 16,384 B
    const STABILITY_FRAME: usize = 30;
    const WARMUP_FRAMES: usize = 10;
    const TIMED_FRAMES: usize = 40;
    const BUDGET_1058_RTX3070_MS: f32 = 2.0;
    const BUDGET_M5_CLOTH_PROBE_MS: f32 = 1.5;
    const SKIN_MARGIN_M: f32 = 0.0025;
    const DT: f32 = 1.0 / 60.0;

    let mut emit_json = false;
    let mut iters_per_frame: usize = 2;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => emit_json = true,
            "--iters" => {
                let raw = args.next().unwrap_or_else(|| {
                    eprintln!("--iters requires an integer value >= 1");
                    std::process::exit(2);
                });
                let parsed: usize = raw.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --iters value: {raw}");
                    std::process::exit(2);
                });
                if parsed == 0 {
                    eprintln!("--iters must be >= 1");
                    std::process::exit(2);
                }
                iters_per_frame = parsed;
            }
            s if s.starts_with("--iters=") => {
                let raw = &s["--iters=".len()..];
                let parsed: usize = raw.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --iters value: {raw}");
                    std::process::exit(2);
                });
                if parsed == 0 {
                    eprintln!("--iters must be >= 1");
                    std::process::exit(2);
                }
                iters_per_frame = parsed;
            }
            other => {
                eprintln!("unknown flag: {other}");
                std::process::exit(2);
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct ClothUniforms {
        n_people: u32,
        n_verts: u32,
        n_bones: u32,
        n_caps: u32,
        dt: f32,
        inv_dt: f32,
        damping: f32,
        spring_relax: f32,
        gravity_x: f32,
        gravity_y: f32,
        gravity_z: f32,
        mlp_scale: f32,
        skin_margin: f32,
        max_speed: f32,
        iters: u32,
        frame_idx: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct DualBone {
        real: [f32; 4],
        dual: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct CapsuleDesc {
        local_a: [f32; 4], // xyz = endpoint A, w = radius
        local_b: [f32; 4], // xyz = endpoint B, w = unused
        meta: [u32; 4],    // x = bone_idx
    }

    const _: () = assert!(size_of::<ClothUniforms>() == 64);
    const _: () = assert!(size_of::<DualBone>() == 32);
    const _: () = assert!(size_of::<CapsuleDesc>() == 48);

    // Exact rigid affine (3x4 row-major) -> unit dual quaternion matching flesh_gpu.rs.
    let affine_to_dual = |m: &[[f32; 4]; 3]| -> DualBone {
        let (a, b, c) = (m[0][0], m[1][1], m[2][2]);
        let q = if a + b + c > 0.0 {
            [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1], 1.0 + a + b + c]
        } else if a >= b && a >= c {
            [1.0 + a - b - c, m[0][1] + m[1][0], m[0][2] + m[2][0], m[2][1] - m[1][2]]
        } else if b >= c {
            [m[0][1] + m[1][0], 1.0 + b - a - c, m[1][2] + m[2][1], m[0][2] - m[2][0]]
        } else {
            [m[0][2] + m[2][0], m[1][2] + m[2][1], 1.0 + c - a - b, m[1][0] - m[0][1]]
        };
        let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        let inv_n = n2.sqrt().recip();
        let r = [q[0] * inv_n, q[1] * inv_n, q[2] * inv_n, q[3] * inv_n];
        let [x, y, z, w] = r;
        let t = [0.5 * m[0][3], 0.5 * m[1][3], 0.5 * m[2][3]];
        DualBone {
            real: r,
            dual: [
                t[0] * w + t[1] * z - t[2] * y,
                -t[0] * z + t[1] * w + t[2] * x,
                t[0] * y - t[1] * x + t[2] * w,
                -(t[0] * x + t[1] * y + t[2] * z),
            ],
        }
    };

    let dual_apply_point = |db: DualBone, p: [f32; 3]| -> [f32; 3] {
        let r = db.real;
        let d = db.dual;
        let cross = |u: [f32; 3], v: [f32; 3]| -> [f32; 3] {
            [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ]
        };
        let crd = cross([r[0], r[1], r[2]], [d[0], d[1], d[2]]);
        let tx = 2.0 * (r[3] * d[0] - d[3] * r[0] + crd[0]);
        let ty = 2.0 * (r[3] * d[1] - d[3] * r[1] + crd[1]);
        let tz = 2.0 * (r[3] * d[2] - d[3] * r[2] + crd[2]);
        let c1 = cross([r[0], r[1], r[2]], p);
        let t1 = [2.0 * c1[0], 2.0 * c1[1], 2.0 * c1[2]];
        let c2 = cross([r[0], r[1], r[2]], t1);
        [
            p[0] + r[3] * t1[0] + c2[0] + tx,
            p[1] + r[3] * t1[1] + c2[1] + ty,
            p[2] + r[3] * t1[2] + c2[2] + tz,
        ]
    };

    let mat_rot_x_y_t = |rx: f32, ry: f32, tx: f32, ty: f32, tz: f32| -> [[f32; 4]; 3] {
        let (sx, cx) = rx.sin_cos();
        let (sy, cy) = ry.sin_cos();
        // Ry * Rx
        [
            [cy, sy * sx, sy * cx, tx],
            [0.0, cx, -sx, ty],
            [-sy, cy * sx, cy * cx, tz],
        ]
    };

    // 6 analytic body capsules derived from posed DualBone joints (meters, Y-up, +Z forward).
    let caps_desc: [CapsuleDesc; CAPS_PER_PERSON] = [
        // 0: hip / pelvis
        CapsuleDesc { local_a: [-0.095, 0.0, 0.0, 0.105], local_b: [0.095, 0.0, 0.0, 0.0], meta: [0, 0, 0, 0] },
        // 1: lower torso / waist
        CapsuleDesc { local_a: [0.0, -0.09, 0.0, 0.112], local_b: [0.0, 0.09, 0.0, 0.0], meta: [1, 0, 0, 0] },
        // 2: upper torso / chest
        CapsuleDesc { local_a: [-0.068, 0.0, 0.0, 0.112], local_b: [0.068, 0.0, 0.0, 0.0], meta: [2, 0, 0, 0] },
        // 3: left upper arm
        CapsuleDesc { local_a: [0.0, 0.0, 0.0, 0.046], local_b: [0.0, -0.24, 0.0, 0.0], meta: [3, 0, 0, 0] },
        // 4: right upper arm
        CapsuleDesc { local_a: [0.0, 0.0, 0.0, 0.046], local_b: [0.0, -0.24, 0.0, 0.0], meta: [4, 0, 0, 0] },
        // 5: ribcage bridge
        CapsuleDesc { local_a: [0.0, -0.08, 0.008, 0.108], local_b: [0.0, 0.08, 0.008, 0.0], meta: [5, 0, 0, 0] },
    ];

    let pose_people = |t_sec: f32, out: &mut [DualBone]| {
        for p in 0..N_PEOPLE {
            let phase = t_sec * 6.8 + p as f32 * 0.19;
            let s = phase.sin();
            let c = phase.cos();
            let bob = 0.008 * (phase * 2.0).sin();
            let twist = 0.035 * s;
            let pitch_torso = 0.02 + 0.015 * c;
            let base = p * BONES_PER_PERSON;

            out[base] = affine_to_dual(&mat_rot_x_y_t(0.01 * c, -0.02 * s, 0.0, 0.90 + bob, 0.0)); // pelvis
            out[base + 1] = affine_to_dual(&mat_rot_x_y_t(pitch_torso * 0.6, twist * 0.5, 0.0, 1.05 + bob, 0.0)); // waist
            out[base + 2] = affine_to_dual(&mat_rot_x_y_t(pitch_torso, twist, 0.0, 1.29 + bob, 0.0)); // chest
            out[base + 3] = affine_to_dual(&mat_rot_x_y_t(0.42 * s, twist * 0.5, 0.228, 1.38 + bob, 0.0)); // humerus_l
            out[base + 4] = affine_to_dual(&mat_rot_x_y_t(-0.42 * s, twist * 0.5, -0.228, 1.38 + bob, 0.0)); // humerus_r
            out[base + 5] = affine_to_dual(&mat_rot_x_y_t(pitch_torso * 0.85, twist * 0.75, 0.0, 1.18 + bob, 0.0)); // ribcage
            // Additional forearm/head/collar transforms completing the 10-bone DualBone packet.
            out[base + 6] = affine_to_dual(&mat_rot_x_y_t(0.42 * s - 0.6, twist * 0.5, 0.232, 1.14 + bob, 0.08 * s));
            out[base + 7] = affine_to_dual(&mat_rot_x_y_t(-0.42 * s - 0.6, twist * 0.5, -0.232, 1.14 + bob, -0.08 * s));
            out[base + 8] = affine_to_dual(&mat_rot_x_y_t(0.0, twist * 0.25, 0.0, 1.48 + bob, 0.0));
            out[base + 9] = affine_to_dual(&mat_rot_x_y_t(0.0, 0.0, 0.0, bob, 0.0));
        }
    };

    let capsule_sd = |p: [f32; 3], a: [f32; 3], b: [f32; 3], rad: f32| -> (f32, [f32; 3]) {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ab_l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let seg_t = if ab_l2 > 1e-10 {
            (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / ab_l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cx = a[0] + ab[0] * seg_t;
        let cy = a[1] + ab[1] * seg_t;
        let cz = a[2] + ab[2] * seg_t;
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let dz = p[2] - cz;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > 1e-12 {
            let dist = d2.sqrt();
            (dist - rad, [dx / dist, dy / dist, dz / dist])
        } else {
            let fl = (p[0] * p[0] + p[2] * p[2]).sqrt();
            if fl > 1e-6 {
                (-rad, [p[0] / fl, 0.0, p[2] / fl])
            } else {
                (-rad, [0.0, 0.0, 1.0])
            }
        }
    };

    let smoothstep = |x: f32| -> f32 {
        let t = x.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;

    // Build shared template cloth torso cylinder (32 cols x 48 rows = 1,536 verts).
    // rest_pos stores uniform world-rest coordinates across ALL rows (matching rest_world0) so
    // spring_edge_term uses exact rest edge lengths; row 0 is pinned to chest bone 2 (inv_mass = 0)
    // by subtracting chest_rest_y before applying the posed chest DualBone transform.
    let mut rest_pos = Vec::with_capacity(VERTS_PER_PERSON);
    let mut rest_world0 = Vec::with_capacity(VERTS_PER_PERSON);
    let chest_rest_y = 1.29f32;
    for row in 0..ROWS {
        let t = row as f32 / (ROWS - 1) as f32;
        let y = 1.445 - t * (1.445 - 0.855);
        let rx = if t < 0.22 {
            lerp(0.138, 0.194, smoothstep(t / 0.22))
        } else if t < 0.62 {
            lerp(0.194, 0.172, smoothstep((t - 0.22) / 0.40))
        } else {
            lerp(0.172, 0.224, smoothstep((t - 0.62) / 0.38))
        };
        let rz = if t < 0.22 {
            lerp(0.122, 0.148, smoothstep(t / 0.22))
        } else if t < 0.62 {
            lerp(0.148, 0.140, smoothstep((t - 0.22) / 0.40))
        } else {
            lerp(0.140, 0.150, smoothstep((t - 0.62) / 0.38))
        };
        let inv_mass = if row == 0 { 0.0 } else { 1.0 };
        for col in 0..COLS {
            let ang = col as f32 * (std::f32::consts::TAU / COLS as f32);
            let x = rx * ang.cos();
            let z = rz * ang.sin();
            rest_pos.push([x, y, z, inv_mass]);
            rest_world0.push([x, y, z]);
        }
    }

    // Seeded deterministic synthetic weights (SplitMix64) matching NEDO0001-sized C_hid=16 MLP.
    // Explicitly tagged synthetic_weights_perf_probe: true until #1070 trained weights land.
    let mut rng_state: u64 = 0x4E45_444F_0000_1058;
    let mut next_unit = || -> f32 {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };
    let mut weights = vec![0.0f32; WEIGHT_F32_COUNT];
    for it in 0..WEIGHT_BANKS {
        let base = it * 1536;
        for j in 0..1536 {
            let scale = if (1360..1412).contains(&j) {
                0.08 // gentle output head
            } else if j >= 1444 {
                0.0 // alignment pad
            } else {
                0.16 // well within IEEE-754 f16 normal range
            };
            weights[base + j] = next_unit() * scale;
        }
    }

    // Initialize DualBone poses and frame-0 cloth positions strictly outside all 6 capsules.
    let mut duals_stage = vec![DualBone::default(); N_PEOPLE * BONES_PER_PERSON];
    pose_people(0.0, &mut duals_stage);
    let mut init_pos = vec![[0.0f32; 4]; TOTAL_VERTS];
    for p in 0..N_PEOPLE {
        let b_base = p * BONES_PER_PERSON;
        let v_base = p * VERTS_PER_PERSON;
        let caps_w: Vec<([f32; 3], [f32; 3], f32)> = caps_desc
            .iter()
            .map(|cd| {
                let db = duals_stage[b_base + cd.meta[0] as usize];
                (
                    dual_apply_point(db, [cd.local_a[0], cd.local_a[1], cd.local_a[2]]),
                    dual_apply_point(db, [cd.local_b[0], cd.local_b[1], cd.local_b[2]]),
                    cd.local_a[3],
                )
            })
            .collect();
        let chest_db = duals_stage[b_base + 2];
        for vi in 0..VERTS_PER_PERSON {
            let r = rest_pos[vi];
            let mut pos = if r[3] <= 0.0 {
                dual_apply_point(chest_db, [r[0], r[1] - chest_rest_y, r[2]])
            } else {
                rest_world0[vi]
            };
            for _ in 0..3 {
                for &(a, b, rad) in &caps_w {
                    let (sd, n) = capsule_sd(pos, a, b, rad);
                    if sd < SKIN_MARGIN_M {
                        let push = SKIN_MARGIN_M - sd;
                        pos[0] += n[0] * push;
                        pos[1] += n[1] * push;
                        pos[2] += n[2] * push;
                    }
                }
            }
            init_pos[v_base + vi] = [pos[0], pos[1], pos[2], r[3]];
        }
    }

    // Headless wgpu 30.0.2 device setup strictly within wgpu::Limits::default().
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .unwrap_or_else(|e| {
        eprintln!("no GPU adapter: {e}");
        std::process::exit(1);
    });
    let info = adapter.get_info();
    let adapter_name = format!("{} ({:?})", info.name, info.backend);
    let want_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("moonshot_m2_cloth_bench"),
        required_features: if want_ts {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        },
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .unwrap_or_else(|e| {
        eprintln!("request_device failed: {e}");
        std::process::exit(1);
    });

    let make_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage,
            mapped_at_creation: false,
        })
    };
    let make_buf_init = |label: &str, usage: wgpu::BufferUsages, raw: &[u8]| -> wgpu::Buffer {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (raw.len() as u64).max(16),
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut view = buf.slice(..raw.len() as u64).get_mapped_range_mut().expect("mapped range");
            view.copy_from_slice(raw);
        }
        buf.unmap();
        buf
    };

    let ro = wgpu::BufferUsages::STORAGE;
    let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    let unif = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;

    let uniform_buf = make_buf("m2_uniforms", size_of::<ClothUniforms>() as u64, unif);
    let weights_buf = make_buf_init("m2_weights", ro, bytemuck::cast_slice(&weights));
    let duals_buf = make_buf_init("m2_duals", ro | wgpu::BufferUsages::COPY_DST, bytemuck::cast_slice(&duals_stage));
    let rest_buf = make_buf_init("m2_rest_pos", ro, bytemuck::cast_slice(&rest_pos));
    let pos_a_buf = make_buf_init("m2_pos_a", rw, bytemuck::cast_slice(&init_pos));
    let pos_b_buf = make_buf_init("m2_pos_b", rw, bytemuck::cast_slice(&init_pos));
    let zero_vel = vec![[0.0f32; 4]; TOTAL_VERTS];
    let vel_buf = make_buf_init("m2_vel", rw, bytemuck::cast_slice(&zero_vel));
    let caps_buf = make_buf_init("m2_caps_desc", ro, bytemuck::cast_slice(&caps_desc));
    let readback_bytes = (TOTAL_VERTS * size_of::<[f32; 4]>()) as u64;
    let readback_buf = make_buf(
        "m2_readback",
        readback_bytes,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("tiny_nedo_cloth_wgsl"),
        source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
    });

    let ube = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let sbe = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };

    // 1 uniform + 7 storage bindings (strictly <= 8 storage bindings per stage).
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("m2_bgl"),
        entries: &[
            ube(0),
            sbe(1, true),
            sbe(2, true),
            sbe(3, true),
            sbe(4, false),
            sbe(5, false),
            sbe(6, false),
            sbe(7, true),
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("m2_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tiny_nedo_cloth_step"),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("tiny_nedo_cloth_step"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("m2_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: weights_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: duals_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: rest_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: pos_a_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: pos_b_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: vel_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: caps_buf.as_entire_binding() },
        ],
    });

    let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let (ts_qs, ts_res, ts_rb) = if has_ts {
        (
            Some(device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("m2_ts_qs"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            })),
            Some(make_buf("m2_ts_res", 16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC)),
            Some(make_buf("m2_ts_rb", 16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ)),
        )
    } else {
        (None, None, None)
    };

    let encode_and_submit = |frame_idx: usize, duals: &[DualBone], with_ts: bool| {
        let u = ClothUniforms {
            n_people: N_PEOPLE as u32,
            n_verts: VERTS_PER_PERSON as u32,
            n_bones: BONES_PER_PERSON as u32,
            n_caps: CAPS_PER_PERSON as u32,
            dt: DT,
            inv_dt: 1.0 / DT,
            damping: 0.96,
            spring_relax: 0.85,
            gravity_x: 0.0,
            gravity_y: -9.81,
            gravity_z: 0.0,
            mlp_scale: 0.008,
            skin_margin: SKIN_MARGIN_M,
            max_speed: 4.0,
            iters: iters_per_frame as u32,
            frame_idx: frame_idx as u32,
        };
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u));
        queue.write_buffer(&duals_buf, 0, bytemuck::cast_slice(duals));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m2_step") });
        let ts_writes = if with_ts {
            ts_qs.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            })
        } else {
            None
        };
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tiny_nedo_cloth_pass"),
                timestamp_writes: ts_writes,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(N_PEOPLE as u32, 1, 1);
        }
        if with_ts
            && let (Some(qs), Some(res)) = (&ts_qs, &ts_res)
        {
            enc.resolve_query_set(qs, 0..2, res, 0);
        }
        queue.submit([enc.finish()]);
    };

    let read_last_ts_ms = || -> Option<f32> {
        let (res, rb) = (ts_res.as_ref()?, ts_rb.as_ref()?);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m2_ts_copy") });
        enc.copy_buffer_to_buffer(res, 0, rb, 0, 16);
        queue.submit([enc.finish()]);
        let slice = rb.slice(..16);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let ts: &[u64] = bytemuck::cast_slice(&data);
        let ticks = ts[1].saturating_sub(ts[0]);
        drop(data);
        rb.unmap();
        Some((ticks as f64 * f64::from(queue.get_timestamp_period()) * 1e-6) as f32)
    };

    // Pass A: Run frames 1..=30 and read back frame 30 positions for stability & safety verification.
    let mut f30_duals = Vec::new();
    for f in 1..=STABILITY_FRAME {
        pose_people(f as f32 * DT, &mut duals_stage);
        encode_and_submit(f, &duals_stage, false);
        if f == STABILITY_FRAME {
            f30_duals = duals_stage.clone();
        }
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    let mut read_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m2_readback_f30") });
    read_enc.copy_buffer_to_buffer(&pos_a_buf, 0, &readback_buf, 0, readback_bytes);
    queue.submit([read_enc.finish()]);
    let slice = readback_buf.slice(..readback_bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().expect("map channel").expect("map frame 30");
    let mapped = slice.get_mapped_range().expect("get_mapped_range");
    let f30_pos: Vec<[f32; 4]> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    readback_buf.unmap();

    // Check nan_or_inf_count, max_penetration_mm, and edge_stretch_p99 on frame 30.
    let mut nan_or_inf_count: usize = 0;
    let mut max_penetration_mm: f32 = 0.0;
    let dist3 = |a: [f32; 3], b: [f32; 3]| -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let mut rel_stretches = Vec::with_capacity(N_PEOPLE * 4544);
    let mut ratio_stretches = Vec::with_capacity(N_PEOPLE * 4544);
    let mut rest_edge_cache = Vec::with_capacity(4544);
    for row in 0..ROWS {
        for col in 0..COLS {
            let a = row * COLS + col;
            let b_h = row * COLS + ((col + 1) % COLS);
            rest_edge_cache.push((a, b_h, dist3(rest_world0[a], rest_world0[b_h])));
            if row + 1 < ROWS {
                let b_v = (row + 1) * COLS + col;
                rest_edge_cache.push((a, b_v, dist3(rest_world0[a], rest_world0[b_v])));
                let b_d = (row + 1) * COLS + ((col + 1) % COLS);
                rest_edge_cache.push((a, b_d, dist3(rest_world0[a], rest_world0[b_d])));
            }
        }
    }
    let edges_per_vert_avg = (rest_edge_cache.len() as f32 * 2.0) / VERTS_PER_PERSON as f32;
    let edges_total_checked = rest_edge_cache.len() * N_PEOPLE;

    for p in 0..N_PEOPLE {
        let b_base = p * BONES_PER_PERSON;
        let v_base = p * VERTS_PER_PERSON;
        let caps_w: Vec<([f32; 3], [f32; 3], f32)> = caps_desc
            .iter()
            .map(|cd| {
                let db = f30_duals[b_base + cd.meta[0] as usize];
                (
                    dual_apply_point(db, [cd.local_a[0], cd.local_a[1], cd.local_a[2]]),
                    dual_apply_point(db, [cd.local_b[0], cd.local_b[1], cd.local_b[2]]),
                    cd.local_a[3],
                )
            })
            .collect();
        for vi in 0..VERTS_PER_PERSON {
            let pv = f30_pos[v_base + vi];
            if !pv[0].is_finite() || !pv[1].is_finite() || !pv[2].is_finite() {
                nan_or_inf_count += 1;
                continue;
            }
            let pos = [pv[0], pv[1], pv[2]];
            for &(a, b, rad) in &caps_w {
                let (sd, _) = capsule_sd(pos, a, b, rad);
                if sd < 0.0 {
                    let pen_mm = -sd * 1000.0;
                    if pen_mm > max_penetration_mm {
                        max_penetration_mm = pen_mm;
                    }
                }
            }
        }
        for &(a, b, l0) in &rest_edge_cache {
            let pa = f30_pos[v_base + a];
            let pb = f30_pos[v_base + b];
            if pa[0].is_finite() && pa[1].is_finite() && pa[2].is_finite()
                && pb[0].is_finite() && pb[1].is_finite() && pb[2].is_finite()
                && l0 > 1e-6
            {
                let l = dist3([pa[0], pa[1], pa[2]], [pb[0], pb[1], pb[2]]);
                let ratio = l / l0;
                ratio_stretches.push(ratio);
                rel_stretches.push((ratio - 1.0).abs());
            }
        }
    }

    let pct = |v: &mut Vec<f32>, q: f32| -> f32 {
        if v.is_empty() {
            return f32::NAN;
        }
        v.sort_by(f32::total_cmp);
        let idx = ((v.len() - 1) as f32 * q).round() as usize;
        v[idx.min(v.len() - 1)]
    };
    let edge_stretch_p99 = pct(&mut rel_stretches, 0.99);
    let edge_stretch_ratio_p99 = pct(&mut ratio_stretches, 0.99);

    // Pass B: 10 warmup frames + 40 timed frames (zero position readback inside timed loop).
    for w in 0..WARMUP_FRAMES {
        let f = STABILITY_FRAME + 1 + w;
        pose_people(f as f32 * DT, &mut duals_stage);
        encode_and_submit(f, &duals_stage, false);
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    let mut ts_samples = Vec::with_capacity(TIMED_FRAMES);
    let mut disp_samples = Vec::with_capacity(TIMED_FRAMES);
    for t_idx in 0..TIMED_FRAMES {
        let f = STABILITY_FRAME + 1 + WARMUP_FRAMES + t_idx;
        pose_people(f as f32 * DT, &mut duals_stage);
        let t0 = Instant::now();
        encode_and_submit(f, &duals_stage, true);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        disp_samples.push(t0.elapsed().as_secs_f32() * 1000.0);
        if let Some(ms) = read_last_ts_ms() {
            ts_samples.push(ms);
        }
    }

    let ts_p50_val = if ts_samples.is_empty() { None } else { Some(pct(&mut ts_samples, 0.50)) };
    let ts_p99_val = if ts_samples.is_empty() { None } else { Some(pct(&mut ts_samples, 0.99)) };
    let disp_p50_val = pct(&mut disp_samples, 0.50);
    let disp_p99_val = pct(&mut disp_samples, 0.99);

    let go = ts_p50_val.is_some_and(|ms| ms.is_finite() && ms <= BUDGET_M5_CLOTH_PROBE_MS)
        && nan_or_inf_count == 0
        && max_penetration_mm.is_finite()
        && max_penetration_mm < 0.5;
    let verdict = if go { "GO" } else { "NO_GO" };

    let fmt_f32 = |x: f32, dp: usize| -> String {
        if x.is_finite() { format!("{x:.dp$}") } else { "null".to_string() }
    };
    let fmt_opt = |x: Option<f32>, dp: usize| -> String {
        x.map_or_else(|| "null".to_string(), |v| fmt_f32(v, dp))
    };

    let ts_p50_s = fmt_opt(ts_p50_val, 3);
    let ts_p99_s = fmt_opt(ts_p99_val, 3);
    let disp_p50_s = fmt_f32(disp_p50_val, 3);
    let disp_p99_s = fmt_f32(disp_p99_val, 3);
    let pen_s = fmt_f32(max_penetration_mm, 4);
    let stretch_s = fmt_f32(edge_stretch_p99, 4);
    let stretch_ratio_s = fmt_f32(edge_stretch_ratio_p99, 4);
    let delta_m5_s = fmt_opt(ts_p50_val.map(|v| BUDGET_M5_CLOTH_PROBE_MS - v), 3);
    let delta_1058_s = fmt_opt(ts_p50_val.map(|v| BUDGET_1058_RTX3070_MS - v), 3);

    let mut esc_adapter = String::with_capacity(adapter_name.len());
    for ch in adapter_name.chars() {
        match ch {
            '\\' => esc_adapter.push_str("\\\\"),
            '"' => esc_adapter.push_str("\\\""),
            '\n' => esc_adapter.push_str("\\n"),
            '\r' => esc_adapter.push_str("\\r"),
            '\t' => esc_adapter.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(esc_adapter, "\\u{:04x}", c as u32);
            }
            c => esc_adapter.push(c),
        }
    }

    if emit_json {
        println!(
            "{{\n\
  \"probe\": \"moonshot_m2_tiny_nedo_cloth\",\n\
  \"synthetic_weights_perf_probe\": true,\n\
  \"synthetic_weights_note\": \"Seeded deterministic f32 weights (NEDO0001-sized C_hid=16 MLP); #1070 trained weights pending.\",\n\
  \"adapter\": \"{esc_adapter}\",\n\
  \"n_people\": {N_PEOPLE},\n\
  \"cloth_verts_per_person\": {VERTS_PER_PERSON},\n\
  \"cloth_verts_total\": {TOTAL_VERTS},\n\
  \"edges_per_vert_avg\": {:.3},\n\
  \"edges_total_checked\": {edges_total_checked},\n\
  \"capsules_per_person\": {CAPS_PER_PERSON},\n\
  \"bones_per_person\": {BONES_PER_PERSON},\n\
  \"iters_per_frame\": {iters_per_frame},\n\
  \"weight_bytes\": {WEIGHT_BYTES},\n\
  \"weight_f32_count\": {WEIGHT_F32_COUNT},\n\
  \"workgroup_weight_bytes\": {WG_WEIGHT_BYTES},\n\
  \"workgroup_shared_bytes\": {WG_SHARED_BYTES},\n\
  \"workgroup_limit_default_bytes\": 16384,\n\
  \"storage_bindings_count\": 7,\n\
  \"warmup_frames\": {WARMUP_FRAMES},\n\
  \"timed_frames\": {TIMED_FRAMES},\n\
  \"stability_frame\": {STABILITY_FRAME},\n\
  \"ts_p50_ms\": {ts_p50_s},\n\
  \"ts_p99_ms\": {ts_p99_s},\n\
  \"dispatch_p50_ms\": {disp_p50_s},\n\
  \"dispatch_p99_ms\": {disp_p99_s},\n\
  \"nan_or_inf_count\": {nan_or_inf_count},\n\
  \"max_penetration_mm\": {pen_s},\n\
  \"max_capsule_penetration_mm\": {pen_s},\n\
  \"edge_stretch_p99\": {stretch_s},\n\
  \"edge_stretch_ratio_p99\": {stretch_ratio_s},\n\
  \"budget_1058_combined_rtx3070_ms\": {BUDGET_1058_RTX3070_MS:.1},\n\
  \"budget_m5_cloth_probe_ms\": {BUDGET_M5_CLOTH_PROBE_MS:.1},\n\
  \"budget_delta_vs_m5_ms\": {delta_m5_s},\n\
  \"budget_delta_vs_1058_ms\": {delta_1058_s},\n\
  \"verdict\": \"{verdict}\"\n\
}}",
            edges_per_vert_avg,
        );
    } else {
        println!(
            "moonshot_m2_cloth_bench | {adapter_name} | synthetic_weights_perf_probe=true\n\
             {N_PEOPLE} ppl x {VERTS_PER_PERSON} verts = {TOTAL_VERTS} cloth verts | ~{edges_per_vert_avg:.2} edges/v | {CAPS_PER_PERSON} capsules | {iters_per_frame} iters/f\n\
             weights: {WEIGHT_BYTES} B ({WEIGHT_F32_COUNT} f32) -> wg_w {WG_WEIGHT_BYTES} B packed f16x2 | total shared {WG_SHARED_BYTES} / 16384 B\n\
             timing ({TIMED_FRAMES}f, {WARMUP_FRAMES}f warmup): TS p50={ts_p50_s} ms p99={ts_p99_s} ms | disp p50={disp_p50_s} ms p99={disp_p99_s} ms\n\
             stability (f{STABILITY_FRAME}): nan_or_inf={nan_or_inf_count} | max_penetration={pen_s} mm | edge_stretch_p99={stretch_s} (ratio {stretch_ratio_s})\n\
             budget (#1058 combined {BUDGET_1058_RTX3070_MS:.1} ms RTX3070; M5 cloth probe <= {BUDGET_M5_CLOTH_PROBE_MS:.1} ms): verdict={verdict}"
        );
    }
}
