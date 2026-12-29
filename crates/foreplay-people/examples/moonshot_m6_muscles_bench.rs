// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot M6 benchmark: GPU `MovingMuscles` temporal activation filter
//! (`100` people × `192` strands = `19,200` strands, `@workgroup_size(192)`).
//!
//! Compares the GPU temporal activation kernel directly against the exact CPU
//! `MovingMuscles` equations (`RISE`, `FALL`, `EVEN`, `HARDEST`, `CUT`, `pace`,
//! `Strand::shape`) using real CPU `MuscleRig::read` (`read_at(..., None)`)
//! target efforts over 30 running frames (`read_at` equilibrium solve is the
//! next phase).
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --features gpu \
//!     --example moonshot_m6_muscles_bench -- --json

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("moonshot_m6_muscles_bench requires --features gpu");
    std::process::exit(1);
}

#[cfg(feature = "gpu")]
fn main() {
    use bevy_math::{Affine3A, Vec3};
    use bytemuck::{Pod, Zeroable};
    use foreplay_anatomy::pose::{Affine, bone_index};
    use foreplay_people::{Flesh, Flex, Load, Motion, Person, PersonRecipe};
    use std::fmt::Write as _;
    use std::time::Instant;

    const WGSL_SRC: &str = include_str!("../shaders/muscles_gpu.wgsl");
    const RISE: f32 = 0.015;
    const FALL: f32 = 0.050;
    const EVEN: f32 = 0.025;
    const HARDEST: f32 = 100.0;
    const CUT: f32 = 60.0;
    const TENDON_GIVE: f32 = 0.035;
    const ROUNDING: f32 = 0.16;
    const FASTEST: f32 = 10.0;
    const HILL: f32 = 0.25;

    const N_PEOPLE: usize = 100;
    const N_BODIES: usize = 15;
    const PARITY_FRAMES: usize = 30;
    const WARMUP_FRAMES: usize = 10;
    const BENCH_FRAMES: usize = 60;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct MuscleUniforms {
        n_people: u32,
        n_strands: u32,
        n_bodies: u32,
        use_pace: u32,
        dt: f32,
        inv_dt: f32,
        share_even: f32,
        _pad0: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct PersonMuscleCtrl {
        inv_c0: [f32; 4],
        inv_c1: [f32; 4],
        inv_c2: [f32; 4],
        flags: [u32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct BodyMassState {
        prev_at: [f32; 4],
        prev_speed: [f32; 4],
        quickens: [f32; 4],
    }

    const _: () = assert!(size_of::<MuscleUniforms>() == 32);
    const _: () = assert!(size_of::<PersonMuscleCtrl>() == 64);
    const _: () = assert!(size_of::<BodyMassState>() == 48);

    fn pct(sorted: &[f32], q: f32) -> f32 {
        if sorted.is_empty() {
            return f32::NAN;
        }
        let idx = ((sorted.len() - 1) as f32 * q).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    fn fmt_opt_f32(v: f32, dp: usize) -> String {
        if v.is_finite() {
            format!("{v:.dp$}")
        } else {
            "null".to_string()
        }
    }

    fn esc_json(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out
    }

    fn sbe(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn ube(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn make_buf_init<T: Pod>(device: &wgpu::Device, label: &str, usage: wgpu::BufferUsages, data: &[T]) -> wgpu::Buffer {
        let raw = bytemuck::cast_slice(data);
        let size = (raw.len() as u64).max(16);
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut view = buf.slice(..raw.len() as u64).get_mapped_range_mut().expect("mapped range");
            view.copy_from_slice(raw);
        }
        buf.unmap();
        buf
    }

    fn make_buf(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage,
            mapped_at_creation: false,
        })
    }

    /// Exact body mass-piece descriptors matching `crates/foreplay-people/src/muscles.rs:537-557`.
    fn body_pieces(person: &Person) -> Vec<(usize, usize, f32)> {
        let b = |n: &str| bone_index(&person.anatomy, n).expect("bone index");
        let mut out = vec![
            (b("skull"), b("skull"), 0.0),
            (b("lumbar_2"), b("thoracic_4"), 0.5),
            (b("sacrum"), b("lumbar_4"), 0.3),
        ];
        for s in ["L", "R"] {
            let bs = |n: &str| b(&format!("{n}.{s}"));
            let (shoulder, elbow, wrist, grip) = (bs("humerus"), bs("ulna"), bs("carpal_proximal"), bs("finger_proximal_3"));
            let (hip, knee, ankle, toe) = (bs("femur"), bs("tibia"), bs("talus"), bs("toe_phalanx_proximal_3"));
            out.extend([
                (shoulder, elbow, 0.44),
                (elbow, wrist, 0.43),
                (wrist, grip, 0.7),
                (hip, knee, 0.43),
                (knee, ankle, 0.43),
                (ankle, toe, 0.5),
            ]);
        }
        out
    }

    fn bone_head_world(person: &Person, mats: &[Affine], bone: usize, place: &Affine3A) -> Vec3 {
        let h = person.anatomy.bones()[bone].head;
        let m = &mats[bone];
        let local = Vec3::new(
            m[0][0] * h[0] + m[0][1] * h[1] + m[0][2] * h[2] + m[0][3],
            m[1][0] * h[0] + m[1][1] * h[1] + m[1][2] * h[2] + m[1][3],
            m[2][0] * h[0] + m[2][1] * h[1] + m[2][2] * h[2] + m[2][3],
        );
        place.transform_point3(local)
    }

    fn shape_cpu(stretch: f32, effort: f32, belly: f32) -> (f32, f32, f32) {
        let red = (1.0 + (stretch - 1.0 - TENDON_GIVE * effort) / belly.max(1e-4)).clamp(0.6, 1.5);
        (stretch, effort, red.powf(-0.7) * (1.0 + ROUNDING * effort))
    }

    #[derive(Clone)]
    struct CpuMovingFilter {
        at: Vec<Vec3>,
        speed: Option<Vec<Vec3>>,
        quickens: Vec<Vec3>,
        states: Vec<(f32, f32, f32)>,
        belly: Vec<f32>,
    }

    impl CpuMovingFilter {
        fn new(belly: Vec<f32>) -> Self {
            Self {
                at: Vec::new(),
                speed: None,
                quickens: Vec::new(),
                states: Vec::new(),
                belly,
            }
        }

        fn step(&mut self, at: &[Vec3], raw: &[[f32; 2]], dt: f32, reset_req: bool) {
            let fresh = reset_req
                || self.at.len() != at.len()
                || !(1e-5..=0.25).contains(&dt)
                || self.at[0].distance(at[0]) > CUT * dt;
            if fresh {
                if self.at.len() != at.len() || dt != 0.0 || reset_req {
                    self.speed = None;
                    self.quickens = vec![Vec3::ZERO; at.len()];
                    self.states = raw
                        .iter()
                        .zip(&self.belly)
                        .map(|(&[st, ef], &bl)| shape_cpu(st, ef, bl))
                        .collect();
                    self.at = at.to_vec();
                }
                return;
            }
            let speed: Vec<Vec3> = at.iter().zip(&self.at).map(|(a, b)| (*a - *b) / dt).collect();
            if let Some(was) = &self.speed {
                let share = 1.0 - (-dt / EVEN).exp();
                for (q, (now, prev)) in self.quickens.iter_mut().zip(speed.iter().zip(was)) {
                    *q = q.lerp((*now - *prev) / dt, share).clamp_length_max(HARDEST);
                }
            }
            self.at = at.to_vec();
            self.speed = Some(speed);
            for ((state, &[raw_st, raw_ef]), &belly) in self.states.iter_mut().zip(raw).zip(&self.belly) {
                let mut eff = raw_ef;
                if dt > 0.0 {
                    let spd = (state.0 - raw_st) / (0.5 * belly * dt * FASTEST);
                    let gives = if spd > 0.0 {
                        ((1.0 - spd) / (1.0 + spd / HILL)).max(0.25)
                    } else {
                        1.0 + 0.4 * (-spd / 0.1).min(1.0)
                    };
                    eff = (eff / gives).min(1.0);
                }
                let slow = 0.5 + 1.5 * state.1;
                let time = if eff > state.1 { RISE * slow } else { FALL / slow };
                let eff_out = state.1 + (eff - state.1) * (1.0 - (-dt / time).exp());
                *state = shape_cpu(raw_st, eff_out, belly);
            }
        }
    }

    let emit_json = std::env::args().any(|a| a == "--json");
    let dt = 1.0_f32 / 60.0;

    let heavy_woman = Person::new(&PersonRecipe::woman(0, 1.65, 98.0)).expect("heavy_woman");
    let lean_man = Person::new(&PersonRecipe::man(1, 1.80, 72.0)).expect("lean_man");
    let flesh_w = Flesh::new(&heavy_woman).expect("flesh heavy_woman");
    let flesh_m = Flesh::new(&lean_man).expect("flesh lean_man");
    let n_strands = flesh_w.muscles.rig.strands.len();
    assert_eq!(n_strands, flesh_m.muscles.rig.strands.len(), "strand count must match");
    let pieces_w = body_pieces(&heavy_woman);
    let pieces_m = body_pieces(&lean_man);
    assert_eq!(pieces_w.len(), N_BODIES);
    assert_eq!(pieces_m.len(), N_BODIES);

    // Build belly arrays for all 100 people (alternating heavy_woman / lean_man).
    let belly_w: Vec<f32> = flesh_w.muscles.rig.strands.iter().map(|s| s.belly).collect();
    let belly_m: Vec<f32> = flesh_m.muscles.rig.strands.iter().map(|s| s.belly).collect();
    let mut belly_all = Vec::with_capacity(N_PEOPLE * n_strands);
    for p in 0..N_PEOPLE {
        belly_all.extend_from_slice(if p % 2 == 0 { &belly_w } else { &belly_m });
    }

    // Precompute real CPU target (stretch, effort) from MuscleRig::read (read_at(..., None))
    // and real world mass-piece positions across 30 running frames for both subjects.
    let flex = Flex::default();
    let load = Load::default();
    let mut seq_at: [Vec<Vec<Vec3>>; 2] = [Vec::new(), Vec::new()];
    let mut seq_raw: [Vec<Vec<[f32; 2]>>; 2] = [Vec::new(), Vec::new()];
    let mut seq_place: [Vec<Affine3A>; 2] = [Vec::new(), Vec::new()];

    for (si, (person, flesh, pieces)) in [
        (&heavy_woman, &flesh_w, &pieces_w),
        (&lean_man, &flesh_m, &pieces_m),
    ]
    .into_iter()
    .enumerate()
    {
        for frame in 0..PARITY_FRAMES {
            let t = frame as f32 * dt;
            let pose = Motion::Run.pose(&person.anatomy, t);
            let mats = person.bone_matrices(&pose).expect("bone_matrices");
            let place = Affine3A::from_translation(Vec3::new(0.0, 0.0, 3.0 * t));
            let at: Vec<Vec3> = pieces
                .iter()
                .map(|&(from, to, frac)| {
                    bone_head_world(person, &mats, from, &place)
                        .lerp(bone_head_world(person, &mats, to, &place), frac)
                })
                .collect();
            let states = flesh.muscles.rig.read(person, &mats, &flex, Some(&load));
            let raw: Vec<[f32; 2]> = states.iter().map(|s| [s.stretch, s.effort]).collect();
            seq_at[si].push(at);
            seq_raw[si].push(raw);
            seq_place[si].push(place);
        }
    }

    // Create headless wgpu device within wgpu::Limits::default().
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("no GPU adapter");
    let info = adapter.get_info();
    let adapter_name = format!("{} ({:?})", info.name, info.backend);
    let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("foreplay-people-m6-muscles"),
        required_features: if has_ts {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        },
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("request_device");

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("muscles_gpu"),
        source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
    });
    let entries = [
        ube(0),
        sbe(1, true),
        sbe(2, true),
        sbe(3, false),
        sbe(4, true),
        sbe(5, true),
        sbe(6, false),
        sbe(7, false),
    ];
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("muscles_step"),
        entries: &entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("muscles_step"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("muscles_step"),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("muscles_step"),
        compilation_options: Default::default(),
        cache: None,
    });

    let uniforms = MuscleUniforms {
        n_people: N_PEOPLE as u32,
        n_strands: n_strands as u32,
        n_bodies: N_BODIES as u32,
        use_pace: 1,
        dt,
        inv_dt: 1.0 / dt,
        share_even: 1.0 - (-dt / EVEN).exp(),
        _pad0: 0.0,
    };
    let u_buf = make_buf_init(&device, "m_u", wgpu::BufferUsages::UNIFORM, &[uniforms]);
    let pctrl_buf = make_buf(
        &device,
        "m_pctrl",
        (N_PEOPLE * size_of::<PersonMuscleCtrl>()) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let body_at_buf = make_buf(
        &device,
        "m_body_at",
        (N_PEOPLE * N_BODIES * 16) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let body_state_buf = make_buf_init(
        &device,
        "m_body_state",
        wgpu::BufferUsages::STORAGE,
        &vec![BodyMassState::default(); N_PEOPLE * N_BODIES],
    );
    let belly_buf = make_buf_init(&device, "m_belly", wgpu::BufferUsages::STORAGE, &belly_all);
    let raw_buf = make_buf(
        &device,
        "m_raw",
        (N_PEOPLE * n_strands * 8) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let state_buf = make_buf_init(
        &device,
        "m_state",
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        &vec![[0.0_f32; 4]; N_PEOPLE * n_strands],
    );
    let out_quick_buf = make_buf(
        &device,
        "m_out_quick",
        (N_PEOPLE * N_BODIES * 16) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let rb_state_bytes = (2 * n_strands * 16) as u64;
    let rb_state_buf = make_buf(
        &device,
        "m_rb_state",
        rb_state_bytes,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("muscles_step"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: pctrl_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: body_at_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: body_state_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: belly_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: raw_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: state_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: out_quick_buf.as_entire_binding() },
        ],
    });

    let ts_qs = has_ts.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("m6_ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let ts_res = has_ts.then(|| {
        make_buf(
            &device,
            "m6_ts_res",
            16,
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        )
    });
    let ts_rb = has_ts.then(|| {
        make_buf(
            &device,
            "m6_ts_rb",
            16,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )
    });

    let mut pctrl_stage = vec![PersonMuscleCtrl::default(); N_PEOPLE];
    let mut at_stage = vec![[0.0_f32; 4]; N_PEOPLE * N_BODIES];
    let mut raw_stage = vec![[0.0_f32; 2]; N_PEOPLE * n_strands];

    let fill_frame = |frame: usize,
                      reset_all: bool,
                      pctrl_stage: &mut [PersonMuscleCtrl],
                      at_stage: &mut [[f32; 4]],
                      raw_stage: &mut [[f32; 2]]| {
        for p in 0..N_PEOPLE {
            let si = p % 2;
            let fi = (frame + p) % PARITY_FRAMES;
            let inv = seq_place[si][fi].inverse().matrix3;
            pctrl_stage[p] = PersonMuscleCtrl {
                inv_c0: [inv.x_axis.x, inv.x_axis.y, inv.x_axis.z, 0.0],
                inv_c1: [inv.y_axis.x, inv.y_axis.y, inv.y_axis.z, 0.0],
                inv_c2: [inv.z_axis.x, inv.z_axis.y, inv.z_axis.z, 0.0],
                flags: [u32::from(reset_all || fi == 0), 1, 0, 0],
            };
            let bb = p * N_BODIES;
            for (bi, &pos) in seq_at[si][fi].iter().enumerate() {
                at_stage[bb + bi] = [pos.x, pos.y, pos.z, 1.0];
            }
            let sb = p * n_strands;
            raw_stage[sb..sb + n_strands].copy_from_slice(&seq_raw[si][fi]);
        }
    };

    // --- 1. Parity over 30 consecutive running frames for person 0 (heavy_woman) and 1 (lean_man). ---
    let mut cpu_filters = [
        CpuMovingFilter::new(belly_w.clone()),
        CpuMovingFilter::new(belly_m.clone()),
    ];
    let mut effort_max_err = 0.0_f32;
    let mut thick_max_err = 0.0_f32;

    for frame in 0..PARITY_FRAMES {
        for p in 0..N_PEOPLE {
            let si = p % 2;
            let inv = seq_place[si][frame].inverse().matrix3;
            pctrl_stage[p] = PersonMuscleCtrl {
                inv_c0: [inv.x_axis.x, inv.x_axis.y, inv.x_axis.z, 0.0],
                inv_c1: [inv.y_axis.x, inv.y_axis.y, inv.y_axis.z, 0.0],
                inv_c2: [inv.z_axis.x, inv.z_axis.y, inv.z_axis.z, 0.0],
                flags: [u32::from(frame == 0), 1, 0, 0],
            };
            let bb = p * N_BODIES;
            for (bi, &pos) in seq_at[si][frame].iter().enumerate() {
                at_stage[bb + bi] = [pos.x, pos.y, pos.z, 1.0];
            }
            let sb = p * n_strands;
            raw_stage[sb..sb + n_strands].copy_from_slice(&seq_raw[si][frame]);
        }
        cpu_filters[0].step(&seq_at[0][frame], &seq_raw[0][frame], dt, frame == 0);
        cpu_filters[1].step(&seq_at[1][frame], &seq_raw[1][frame], dt, frame == 0);

        queue.write_buffer(&pctrl_buf, 0, bytemuck::cast_slice(&pctrl_stage));
        queue.write_buffer(&body_at_buf, 0, bytemuck::cast_slice(&at_stage));
        queue.write_buffer(&raw_buf, 0, bytemuck::cast_slice(&raw_stage));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m6_parity") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("m6_parity"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(N_PEOPLE as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&state_buf, 0, &rb_state_buf, 0, rb_state_bytes);
        queue.submit([enc.finish()]);

        let slice = rb_state_buf.slice(..rb_state_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().expect("recv").expect("map");
        let data = slice.get_mapped_range().expect("mapped range");
        let got: &[[f32; 4]] = bytemuck::cast_slice(&data);
        for si in 0..2 {
            let base = si * n_strands;
            for s in 0..n_strands {
                let g = got[base + s];
                let w = cpu_filters[si].states[s];
                effort_max_err = effort_max_err.max((g[1] - w.1).abs());
                thick_max_err = thick_max_err.max((g[2] - w.2).abs());
            }
        }
        drop(data);
        rb_state_buf.unmap();
    }

    // --- 2. Benchmark: 10 warmup + 60 timed frames with TIMESTAMP_QUERY. ---
    let mut ts_ms: Vec<f32> = Vec::with_capacity(BENCH_FRAMES);
    let mut wall_ms: Vec<f32> = Vec::with_capacity(BENCH_FRAMES);
    for step in 0..(WARMUP_FRAMES + BENCH_FRAMES) {
        fill_frame(step, step == 0, &mut pctrl_stage, &mut at_stage, &mut raw_stage);
        let t0 = Instant::now();
        queue.write_buffer(&pctrl_buf, 0, bytemuck::cast_slice(&pctrl_stage));
        queue.write_buffer(&body_at_buf, 0, bytemuck::cast_slice(&at_stage));
        queue.write_buffer(&raw_buf, 0, bytemuck::cast_slice(&raw_stage));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("m6_bench") });
        let ts_writes = ts_qs.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("m6_bench"),
                timestamp_writes: ts_writes,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(N_PEOPLE as u32, 1, 1);
        }
        if let (Some(qs), Some(res), Some(rb)) = (&ts_qs, &ts_res, &ts_rb) {
            enc.resolve_query_set(qs, 0..2, res, 0);
            enc.copy_buffer_to_buffer(res, 0, rb, 0, 16);
        }
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let gpu_ms = if let Some(rb) = &ts_rb {
            let slice = rb.slice(..16);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let ok = rx.recv().ok().and_then(Result::ok).is_some();
            let val = if ok {
                let data = slice.get_mapped_range().ok();
                let ms = data.as_ref().map(|d| {
                    let ts: &[u64] = bytemuck::cast_slice(d);
                    let dt_ticks = ts[1].saturating_sub(ts[0]);
                    (dt_ticks as f64 * f64::from(queue.get_timestamp_period()) * 1e-6) as f32
                });
                drop(data);
                rb.unmap();
                ms
            } else {
                None
            };
            val.unwrap_or(f32::NAN)
        } else {
            f32::NAN
        };
        if step >= WARMUP_FRAMES {
            wall_ms.push(elapsed_ms);
            if gpu_ms.is_finite() {
                ts_ms.push(gpu_ms);
            }
        }
    }

    ts_ms.sort_by(f32::total_cmp);
    wall_ms.sort_by(f32::total_cmp);
    let ts_p50_ms = pct(&ts_ms, 0.5);
    let ts_p99_ms = pct(&ts_ms, 0.99);
    let wall_p50_ms = pct(&wall_ms, 0.5);
    let verdict = if effort_max_err < 0.01 && ts_p50_ms.is_finite() && ts_p50_ms <= 0.10 {
        "GO"
    } else {
        "NO-GO"
    };

    if emit_json {
        println!(
            "{{\n\
  \"moonshot\": \"M6_MovingMusclesGpu\",\n\
  \"adapter\": \"{}\",\n\
  \"n_people\": {N_PEOPLE},\n\
  \"n_strands\": {n_strands},\n\
  \"total_strands\": {},\n\
  \"n_bodies\": {N_BODIES},\n\
  \"parity_frames\": {PARITY_FRAMES},\n\
  \"warmup_frames\": {WARMUP_FRAMES},\n\
  \"bench_frames\": {BENCH_FRAMES},\n\
  \"comparison_mode\": \"temporal_activation_kernel_vs_cpu_moving_muscles_equations_with_cpu_read_at_none_target_efforts\",\n\
  \"read_at_equilibrium_included\": false,\n\
  \"timestamp_query_supported\": {has_ts},\n\
  \"effort_max_err\": {},\n\
  \"thick_max_err\": {},\n\
  \"ts_p50_ms\": {},\n\
  \"ts_p99_ms\": {},\n\
  \"wall_p50_ms\": {},\n\
  \"verdict\": \"{verdict}\"\n\
}}",
            esc_json(&adapter_name),
            N_PEOPLE * n_strands,
            fmt_opt_f32(effort_max_err, 6),
            fmt_opt_f32(thick_max_err, 6),
            fmt_opt_f32(ts_p50_ms, 4),
            fmt_opt_f32(ts_p99_ms, 4),
            fmt_opt_f32(wall_p50_ms, 4),
        );
    } else {
        println!(
            "moonshot_m6_muscles_bench | {adapter_name} | {N_PEOPLE} ppl x {n_strands} strands = {} strands\n\
             mode: temporal activation kernel vs CPU MovingMuscles equations (CPU read_at target efforts)\n\
             parity ({PARITY_FRAMES} frames): effort_max_err={effort_max_err:.6}  thick_max_err={thick_max_err:.6}\n\
             timing ({BENCH_FRAMES} frames): ts_p50_ms={}  ts_p99_ms={}  wall_p50_ms={}\n\
             verdict: {verdict}",
            N_PEOPLE * n_strands,
            fmt_opt_f32(ts_p50_ms, 4),
            fmt_opt_f32(ts_p99_ms, 4),
            fmt_opt_f32(wall_p50_ms, 4),
        );
    }
}
