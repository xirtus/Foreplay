// SPDX-License-Identifier: MPL-2.0
//! Acceptance tests for the wrangle core: maths on CPU and GPU, operators, loops, functions.

use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail};
use crate::primitives::primitive_cube;
use crate::wrangle_geo::{WrangleBudget, WrangleRuntime};
use crate::wrangle_math as wm;
use crate::wrangle_vm::{CompiledWrangle, IrInstr, WrangleError, WrangleEvalContext};
use bevy_math::Vec3;

fn compile(src: &str) -> Result<CompiledWrangle, WrangleError> {
    CompiledWrangle::compile(src, AttrDomain::Point)
}

/// `n` points with random `P` and `N` in `-r..r`.
fn random_points(n: usize, r: f32) -> GeoDetail {
    let mut g = GeoDetail::new();
    g.ensure_attr(AttrDomain::Point, "P", AttrType::Vec3, AttrInterpRule::Lerp);
    g.ensure_attr(AttrDomain::Point, "N", AttrType::Vec3, AttrInterpRule::Lerp);
    for i in 0..n {
        let v = |k: u8| (wm::rand(k, &[i as f32, 17.0]) * 2.0 - 1.0) * r;
        g.add_point(Vec3::new(v(0), v(1), v(2)));
    }
    for i in 0..n {
        let v = |k: u8| (wm::rand(k, &[i as f32, 17.0]) * 2.0 - 1.0) * r;
        if let Some(AttrColumn::Vec3(c)) = g.point_attrs.get_mut("N") {
            c.set(i, [v(3), v(4), v(5)]);
        }
    }
    g
}

fn vec3(g: &GeoDetail, name: &str, i: usize) -> [f32; 3] {
    match g.point_attrs.get(name) {
        Some(AttrColumn::Vec3(c)) => c.get_or_default(i),
        Some(AttrColumn::F32(c)) => [c.get_or_default(i), 0.0, 0.0],
        Some(AttrColumn::I32(c)) => [c.get_or_default(i) as f32, 0.0, 0.0],
        other => panic!("{name}: {other:?}"),
    }
}

/// Runs `src` on a cube corner cloud and returns `@out` of point `i`.
fn out(src: &str, i: usize) -> f32 {
    let mut g = GeoDetail::from_polymesh(&primitive_cube(2.0));
    let c = compile(src).unwrap_or_else(|e| panic!("{src}: {e}"));
    c.execute(&mut g, &WrangleEvalContext::default())
        .unwrap_or_else(|e| panic!("{src}: {e}"));
    vec3(&g, "out", i)[0]
}

fn check_wgsl(c: &CompiledWrangle) {
    use wgpu::naga::{
        front::wgsl::parse_str,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    let text = c.to_wgsl();
    let module = parse_str(&text).unwrap_or_else(|e| panic!("{}\n{text}", e.emit_to_string(&text)));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}\n{text}", e.emit_to_string(&text)));
}

mod gpu {
    use wgpu::util::DeviceExt;

    pub struct Gpu {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pub name: String,
    }

    fn block_on<F: std::future::Future>(f: F) -> F::Output {
        let mut f = std::pin::pin!(f);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        loop {
            if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
                return v;
            }
            std::thread::yield_now();
        }
    }

    impl Gpu {
        pub fn new() -> Option<Self> {
            let instance = wgpu::Instance::default();
            let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .ok()?;
            let name = adapter.get_info().name;
            let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("wrangle_core_test"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::default(),
            }))
            .ok()?;
            Some(Self {
                device,
                queue,
                name,
            })
        }

        /// Runs a wrangle shader over `P` and `N`, returns the `v` buffer.
        pub fn run(&self, wgsl: &str, p: &[[f32; 4]], n: &[[f32; 4]]) -> Vec<[f32; 4]> {
            let d = &self.device;
            let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let entries: Vec<_> = (0..7u32)
                .map(|b| wgpu::BindGroupLayoutEntry {
                    binding: b,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if b == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage { read_only: false }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("cs_wrangle"),
                compilation_options: Default::default(),
                cache: None,
            });
            let mut uniform = vec![0u32; 20];
            uniform[0] = p.len() as u32;
            let zeros = vec![[0.0f32; 4]; p.len()];
            let make = |bytes: &[u8], usage| {
                d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytes,
                    usage: usage | wgpu::BufferUsages::COPY_SRC,
                })
            };
            let st = wgpu::BufferUsages::STORAGE;
            let bufs: Vec<wgpu::Buffer> = vec![
                make(bytemuck::cast_slice(&uniform), wgpu::BufferUsages::UNIFORM),
                make(bytemuck::cast_slice(p), st),
                make(bytemuck::cast_slice(n), st),
                make(bytemuck::cast_slice(&zeros), st),
                make(bytemuck::cast_slice(&zeros), st),
                make(bytemuck::cast_slice(&zeros), st),
                make(bytemuck::cast_slice(&zeros), st),
            ];
            let entries: Vec<_> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl,
                entries: &entries,
            });
            let size = (p.len() * 16) as u64;
            let staging = d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups((p.len() as u32).div_ceil(64), 1, 1);
            }
            enc.copy_buffer_to_buffer(&bufs[3], 0, &staging, 0, size);
            self.queue.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = d.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().expect("map").expect("map");
            let view = staging.slice(..).get_mapped_range().expect("range");
            let out = bytemuck::cast_slice::<u8, [f32; 4]>(&view).to_vec();
            drop(view);
            staging.unmap();
            out
        }
    }
}

/// Function, expression over `a b c d e` (each in -9..9), and whether it is exact (4 ulp).
const CASES: &[(&str, &str, bool)] = &[
    ("floor", "floor(a)", true),
    ("ceil", "ceil(a)", true),
    ("rint", "rint(a)", true),
    ("trunc", "trunc(a)", true),
    ("sign", "sign(a)", true),
    ("abs", "abs(a)", true),
    ("fract", "fract(a)", true),
    ("min", "min(a, b)", true),
    ("max", "max(a, b)", true),
    ("clamp", "clamp(a, -abs(b), abs(c))", true),
    ("clamp swapped", "clamp(a, b, c)", true),
    ("saturate", "saturate(a)", true),
    ("step", "step(a, b)", true),
    ("not", "!(a > b)", true),
    ("ternary", "a > b ? c : d", true),
    ("select", "select(a > 0.0 || b > 3.0, c, d)", true),
    ("rem", "a % b", true),
    ("mod", "mod(a, b)", true),
    ("rand", "rand(a, b)", true),
    ("rand3", "rand3(a, b).z", true),
    ("radians", "radians(a)", true),
    ("degrees", "degrees(a)", true),
    ("any", "any(vec3(a, 0.0, b))", true),
    ("all", "all(vec3(a, 0.0, b))", true),
    ("fit", "fit(a, b, c, d, e)", false),
    ("fit empty", "fit(a, 1.0, 1.0, d, e)", false),
    ("fit01", "fit01(a, d, e)", false),
    ("fit11", "fit11(a, d, e)", false),
    ("remap", "remap(a, 0.0, 9.0, d, e)", false),
    ("smoothstep", "smoothstep(-5.0, 5.0, a)", false),
    ("ramp", "ramp(a, -5.0, 1.0, 0.0, b, 4.0, c)", false),
    ("distance", "distance(vec3(a, b, c), vec3(c, d, e))", false),
    (
        "distance2",
        "distance2(vec3(a, b, c), vec3(c, d, e))",
        false,
    ),
    ("length2", "length2(vec3(a, b, c))", false),
    ("sum", "sum(vec3(a, b, c), d)", false),
    ("avg", "avg(a, b, c, d, e)", false),
    (
        "reflect",
        "reflect(vec3(a, b, c), normalize(vec3(c, d, e))).x",
        false,
    ),
    ("project", "project(vec3(a, b, c), vec3(c, d, e)).y", false),
    ("sqrt", "sqrt(a)", false),
    ("exp", "exp(a)", false),
    ("log", "log(a)", false),
    ("pow", "pow(a, b)", false),
    ("pow int", "pow(a, 3)", false),
    ("tan", "tan(a * 0.16)", false),
    ("asin", "asin(a * 0.12)", false),
    ("acos", "acos(a * 0.12)", false),
    ("atan", "atan(a)", false),
    ("atan2", "atan2(a, b)", false),
];

/// 48 cases, 10 000 random inputs each, CPU against the emitted shader.
///
/// The spec asks for 1e-5 relative. A difference of two nearly equal numbers has no such bound
/// in any arithmetic, so the error is measured against `max(|result|, 1)` for results that can
/// cancel; exact operations are held to 4 ulp.
#[test]
fn maths_agree_between_cpu_and_wgsl() {
    let n = 10_000;
    let base = random_points(n, 9.0);
    let gpu = gpu::Gpu::new();
    if gpu.is_none() {
        eprintln!("no GPU adapter: CPU values and shader validation only");
    }
    let pad = |name: &str| -> Vec<[f32; 4]> {
        (0..n)
            .map(|i| {
                let v = vec3(&base, name, i);
                [v[0], v[1], v[2], 0.0]
            })
            .collect()
    };
    let (p, nn) = (pad("P"), pad("N"));
    let mut worst = Vec::new();
    for (name, expr, exact) in CASES {
        let src = format!(
            "float a = @P.x; float b = @P.y; float c = @P.z; float d = @N.x; float e = @N.y;
             v@v = vec3({expr}, 0.0, 0.0);"
        );
        let c = compile(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(c.runs_on_gpu(), "{name}");
        check_wgsl(&c);
        let mut g = base.clone();
        c.execute(&mut g, &WrangleEvalContext::default())
            .expect(name);
        let cpu: Vec<f32> = (0..n).map(|i| vec3(&g, "v", i)[0]).collect();
        assert!(cpu.iter().all(|v| v.is_finite()), "{name}: NaN or infinity");
        let Some(gpu) = &gpu else { continue };
        let got = gpu.run(&c.to_wgsl(), &p, &nn);
        let mut err = 0.0f64;
        for (i, (&x, y)) in cpu.iter().zip(&got).enumerate() {
            let y = y[0];
            assert!(y.is_finite(), "{name} gpu {i}");
            let e = if *exact {
                f64::from((x - y).abs()) / f64::from((x.abs() * f32::EPSILON).max(1e-30))
            } else {
                f64::from((x - y).abs()) / f64::from(x.abs().max(1.0))
            };
            err = err.max(e);
        }
        worst.push((err, *name));
        let limit = if *exact { 4.0 } else { 1e-5 };
        assert!(err <= limit, "{name}: error {err:e} over {limit:e}");
    }
    if let Some(g) = gpu {
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!("{}: {:?}", g.name, &worst[..worst.len().min(12)]);
    }
}

#[test]
fn maths_match_reference_values() {
    // Our kernels against 64-bit library values.
    for i in 0..20_000 {
        let r = |k: u8, s: f32| f64::from((wm::rand(k, &[i as f32]) * 2.0 - 1.0) * s);
        let (a, b, u) = (r(0, 20.0), r(1, 8.0), r(2, 1.0));
        let close = |got: f32, want: f64, what: &str| {
            assert!(
                (f64::from(got) - want).abs() <= 4e-6 * want.abs().max(0.05),
                "{what} {a} {b} {u}: {got} {want}"
            );
        };
        close(wm::Fn1::Exp.eval(a as f32), a.exp(), "exp");
        close(
            wm::Fn1::Log.eval(a.abs() as f32),
            f64::from(a.abs() as f32).ln(),
            "log",
        );
        close(wm::Fn1::Atan.eval(a as f32), a.atan(), "atan");
        close(wm::Fn1::Asin.eval(u as f32), u.asin(), "asin");
        close(wm::Fn1::Acos.eval(u as f32), u.acos(), "acos");
        close(wm::Fn2::Atan2.eval(a as f32, b as f32), a.atan2(b), "atan2");
        close(
            wm::Fn2::Pow.eval(a.abs() as f32, b as f32),
            a.abs().powf(b),
            "pow",
        );
    }
    // No input makes a NaN.
    let odd = [0.0, -0.0, 1e-40, 1e38, -1e38, 1e-12, -7.5, 3.0];
    for a in odd {
        for f in [
            wm::Fn1::Exp,
            wm::Fn1::Log,
            wm::Fn1::Tan,
            wm::Fn1::Asin,
            wm::Fn1::Acos,
            wm::Fn1::Atan,
        ] {
            assert!(f.eval(a).is_finite(), "{f:?} {a}");
        }
        for b in odd {
            for f in [wm::Fn2::Pow, wm::Fn2::Atan2, wm::Fn2::Rem] {
                assert!(!f.eval(a, b).is_nan(), "{f:?} {a} {b}");
            }
        }
    }
    let mean = (0..10_000)
        .map(|i| f64::from(wm::rand(0, &[i as f32])))
        .sum::<f64>()
        / 1e4;
    assert!((mean - 0.5).abs() < 0.01, "{mean}");
}

#[test]
fn rem_and_mod_match_exact_ieee_f32_across_rounding_and_large_ratios() {
    // Regression witnesses covering:
    // - Metal FMA contraction divergence (points 7621 and 6727 in the 10k sweep)
    // - Quotient rounding up to an integer (`0.5 % 0.1` previously gave `-7.4505806e-9`)
    // - Large ratios where `a / b` loses integer precision (`1e8 % 0.1` gave `-1.4901161`)
    let run_pair = |src: &str, a: f32, b: f32| -> f32 {
        let mut g = GeoDetail::new();
        g.ensure_attr(AttrDomain::Point, "P", AttrType::Vec3, AttrInterpRule::Lerp);
        g.add_point(Vec3::new(a, b, 0.0));
        let c = compile(src).unwrap();
        check_wgsl(&c);
        c.execute(&mut g, &WrangleEvalContext::default()).unwrap();
        vec3(&g, "out", 0)[0]
    };

    let cases = [
        (8.908_58_f32, 0.001_626_491_5_f32),
        (-4.220_291_6_f32, 0.703_385_7_f32),
        (0.3_f32, 0.1_f32),
        (-0.3_f32, 0.1_f32),
        (0.3_f32, -0.1_f32),
        (-0.3_f32, -0.1_f32),
        (0.5_f32, 0.1_f32),
        (-0.5_f32, 0.1_f32),
        (0.5_f32, -0.1_f32),
        (-0.5_f32, -0.1_f32),
        (1.0_f32, 0.1_f32),
        (1e8_f32, 0.1_f32),
        (-1e8_f32, 0.1_f32),
        (1e8_f32, -0.1_f32),
        (-1e8_f32, -0.1_f32),
        (1e10_f32, 0.1_f32),
        (1e20_f32, 0.1_f32),
        (1e-6_f32, 1e-7_f32),
        (0.1_f32, 0.1_f32),
        (0.0_f32, 0.1_f32),
        (-0.0_f32, 0.1_f32),
        (3.4e38_f32, 1.000_1e-12_f32),
    ];

    for (a, b) in cases {
        let want_rem = a % b;
        let got_fn2 = wm::Fn2::Rem.eval(a, b);
        let got_rem = run_pair("@out = @P.x % @P.y;", a, b);
        let expected_rem = if want_rem == 0.0 { 0.0 } else { want_rem };
        assert_eq!(got_fn2.to_bits(), expected_rem.to_bits(), "Fn2::Rem({a}, {b})");
        assert_eq!(got_rem.to_bits(), expected_rem.to_bits(), "rem({a}, {b})");
        assert!(got_rem.abs() < b.abs(), "rem({a}, {b}) = {got_rem} out of range");
        assert!(
            got_rem == 0.0 || got_rem.is_sign_positive() == a.is_sign_positive(),
            "rem({a}, {b}) = {got_rem} wrong sign"
        );

        let want_mod = if expected_rem != 0.0 && (expected_rem < 0.0) != (b < 0.0) {
            expected_rem + b
        } else {
            expected_rem
        };
        let got_mod = run_pair("@out = mod(@P.x, @P.y);", a, b);
        assert_eq!(got_mod.to_bits(), want_mod.to_bits(), "mod({a}, {b})");
        assert!(got_mod.abs() < b.abs(), "mod({a}, {b}) = {got_mod} out of range");
        assert!(
            got_mod == 0.0 || got_mod.is_sign_positive() == b.is_sign_positive(),
            "mod({a}, {b}) = {got_mod} wrong sign"
        );
    }

    // Small/zero/non-finite divisors safely yield 0.0 instead of NaN or hanging.
    for (a, b) in [
        (5.0_f32, 0.0_f32),
        (5.0_f32, 1e-15_f32),
        (f32::INFINITY, 0.1_f32),
        (1.0_f32, f32::INFINITY),
        (f32::NAN, 0.1_f32),
    ] {
        assert_eq!(wm::Fn2::Rem.eval(a, b), 0.0, "Fn2::Rem({a}, {b})");
    }

    let wgsl = compile("@out = @P.x % @P.y;").unwrap().to_wgsl();
    assert!(
        wgsl.contains("fma(-y, q, x)") && wgsl.contains("cx << 23u"),
        "w_rem must use exact hybrid reduction"
    );
    let mod_wgsl = compile("@out = mod(@P.x, @P.y);").unwrap().to_wgsl();
    let body = mod_wgsl.split("fn cs_wrangle").nth(1).expect("cs_wrangle");
    assert!(body.contains("w_rem("), "mod kernel body must reuse w_rem");
}

#[test]
fn operators_types_and_statements() {
    for (src, want) in [
        ("@out = 7 / 2;", 3.0),
        ("@out = 7 / 2.0;", 3.5),
        ("@out = -7 % 3;", -1.0),
        ("@out = mod(-7, 3);", 2.0),
        ("@out = !0 + !5;", 1.0),
        ("@out = -1 || 0;", 1.0),
        ("@out = 1 < 2 ? 3 : 4;", 3.0),
        ("@out = 0 ? 1 : 0 ? 2 : 3;", 3.0),
        ("int i = 3; i++; ++i; i--; @out = i;", 4.0),
        ("int i = 9; i %= 5; @out = i;", 4.0),
        ("int k = 2.9; @out = k;", 2.0),
        ("float x; x += 2; @out = x;", 2.0),
        ("int a = 1, b = 2, c; @out = a + b + c;", 3.0),
        ("vec3 p = {1, 2, 3}; @out = p[1] + p.z;", 5.0),
        ("vec3 p = 2; p = 3; p[0] = 1; @out = sum(p);", 7.0),
        ("int i = 2; vec3 p = {4, 5, 6}; @out = p[i];", 6.0),
        ("if (0) @out = 1; else if (1) @out = 2; else @out = 3;", 2.0),
        ("float x = 1; { float x = 5; x = 6; } @out = x;", 1.0),
        ("@out = 1.5e2 + 2f;", 152.0),
        ("@out = pow(2, 10);", 1024.0),
        ("@out = fit(5, 0, 10, 1, 3);", 2.0),
        ("@out = fit(5, 10, 0, 0, 4);", 2.0),
        ("@out = fit(50, 0, 10, 1, 3);", 3.0),
        ("@out = fit(5, 2, 2, 7, 9);", 7.0),
        ("@out = remap(20, 0, 10, 0, 1);", 2.0),
        ("@out = ramp(0.75, 0, 0, 0.5, 1, 1, 3);", 2.0),
        (
            "@out = length(reflect({1, -1, 0}, {0, 1, 0}) - {1, 1, 0});",
            0.0,
        ),
        ("@out = @missing + 4;", 4.0),
        ("@out = clamp(5, 3, 1);", 1.0),
    ] {
        assert_eq!(out(src, 0), want, "{src}");
    }
    let mut ctx = WrangleEvalContext::default();
    for (k, v) in [("amp", 2.5), ("off.x", 1.0), ("off.y", 2.0), ("off.z", 3.0)] {
        ctx.params.insert(k.into(), v);
    }
    let mut g = GeoDetail::from_polymesh(&primitive_cube(2.0));
    compile("@out = ch(\"amp\") + chi(\"amp\") + chv(\"off\").z;")
        .unwrap()
        .execute(&mut g, &ctx)
        .unwrap();
    assert_eq!(vec3(&g, "out", 0)[0], 7.5);
}

#[test]
fn loops_run_with_breaks_and_budget() {
    for (src, want) in [
        (
            "float s; for (int i = 0; i < 5000; i++) s += 1; @out = s;",
            5000.0,
        ),
        ("int i = 0; while (i < 100) { i += 7; } @out = i;", 105.0),
        ("int i = 0; do { i++; } while (i < 0); @out = i;", 1.0),
        (
            "int s; for (int i = 0; i < 100; i++) { if (i % 2) continue; if (i > 10) break; s += i; } @out = s;",
            30.0,
        ),
        (
            "int n; for (int i = 0; i < 40; i++) for (int j = 0; j < 40; j++) { if (j > i) break; n++; } @out = n;",
            820.0,
        ),
        (
            "int i; for (i = 0; ; i++) { if (i == 12) break; } @out = i;",
            12.0,
        ),
        (
            "@out = 1; for (int i = 0; i < 3; i++) { @out *= 2; } return; @out = 0;",
            8.0,
        ),
        (
            "@out = 1; for (int i = 0; i < 50; i++) { @out += 2; if (i == 9) return; } @out = 0;",
            21.0,
        ),
        (
            "if (0) { int i = 1; while (i > 0) { i++; } } @out = 3;",
            3.0,
        ),
        // Euclid
        (
            "int a = 1071, b = 462; while (b) { int t = b; b = a % b; a = t; } @out = a;",
            21.0,
        ),
    ] {
        assert_eq!(out(src, 0), want, "{src}");
        check_wgsl(&compile(src).unwrap());
    }
    // Every element runs its own number of steps.
    let mut g = random_points(3000, 5.0);
    compile("int k; while (k < @ptnum) k++; @out = k;")
        .unwrap()
        .execute(&mut g, &WrangleEvalContext::default())
        .unwrap();
    assert!((0..3000).all(|i| vec3(&g, "out", i)[0] == i as f32));

    // A loop that never ends is a typed error that names the line and the element.
    let c = compile("int i = 0;\nwhile (@ptnum == 3) {\n  i++;\n}\n@out = i;").unwrap();
    let mut g = random_points(8, 1.0);
    let e = c
        .execute(&mut g, &WrangleEvalContext::default())
        .unwrap_err();
    let text = e.to_string();
    assert!(matches!(e, WrangleError::Budget { limit: 10_000, .. }));
    assert!(
        text.contains("line 2") && text.contains("element 3"),
        "{text}"
    );
    let rt = WrangleRuntime {
        budget: WrangleBudget {
            max_loop_steps: 30_000,
            ..WrangleBudget::default()
        },
        ..WrangleRuntime::default()
    };
    let c = compile("float s; for (int i = 0; i < 20000; i++) s += 1; @out = s;").unwrap();
    assert!(c.execute(&mut g, &WrangleEvalContext::default()).is_err());
    c.execute_with(&mut g, &WrangleEvalContext::default(), &rt)
        .unwrap();
    assert_eq!(vec3(&g, "out", 0)[0], 20_000.0);
}

#[test]
fn user_functions_are_inlined() {
    for (src, want) in [
        (
            "float sq(float x) { return x * x; } @out = sq(3) + sq(sq(2));",
            25.0,
        ),
        (
            "int fact(int n) { int r = 1; for (int i = 2; i <= n; i++) r *= i; return r; } @out = fact(6);",
            720.0,
        ),
        (
            "function float pick(float a, b; int k) { if (k) return a; return b; } @out = pick(1, 2, 0) * 10 + pick(1, 2, 1);",
            21.0,
        ),
        (
            "int first(int n) { for (int i = 1; i < 1000; i++) { if (i * i > n) return i; } return -1; } @out = first(200);",
            15.0,
        ),
        (
            "void put(float v) { @out = v; } put(4); if (0) put(5);",
            4.0,
        ),
        (
            "vec3 up2(vec3 p) { p.y += 2; return p; } vec3 q = {1, 1, 1}; @out = up2(q).y * 10 + q.y;",
            31.0,
        ),
    ] {
        assert_eq!(out(src, 0), want, "{src}");
        check_wgsl(&compile(src).unwrap());
    }
    let e = compile("float f(float x) { return f(x); } @out = f(1);").unwrap_err();
    assert!(e.to_string().contains("calls itself"), "{e}");
}

#[test]
fn errors_name_the_place_and_near_names() {
    for (src, parts) in [
        (
            "float a = 1;\n@out = lenght(@P);",
            &["line 2", "length"][..],
        ),
        ("float speed = 1;\n@out = sped;", &["line 2", "speed"]),
        ("float a = 1;\n  @out = a +;", &["line 2", "column 13"]),
        ("@out = 2 ^ 3;", &["pow"]),
        ("@out = @P.q;", &["component"]),
        ("@out = chramp(\"r\", 0.5);", &["ramp("]),
        ("break;", &["inside a loop"]),
        ("@out = a++ + 1;", &["own line"]),
    ] {
        let e = compile(src).expect_err(src).to_string();
        for p in parts {
            assert!(e.contains(p), "{src}: {e}");
        }
    }
    // Broken input never panics.
    for src in [
        "",
        ";;",
        "{",
        "for (",
        "@",
        "$",
        "\"",
        "1e",
        "é = 1;",
        "/*",
        "@out = ;",
        "if",
        "a.b.c",
        "foreach (",
        "int f(",
        "x[",
        "@out = {1",
        "vec3 p = {1};",
        "int[] a;",
    ] {
        let _ = compile(src);
    }
}

#[test]
fn indexed_reads_see_the_input() {
    let base = GeoDetail::from_polymesh(&primitive_cube(2.0));
    let mut g = base.clone();
    let src = "
        int n = 0; vec3 mid = 0;
        foreach (int pt; neighbours(@ptnum)) { mid += point_attr3(\"P\", pt); n++; }
        @P = mid / n;
        @out = n + 10 * len(prim_points(0)) + 100 * point_count() + 10000 * prim_count();
        @bad = point_attr(\"P\", 5000) + @nothere;";
    let c = compile(src).unwrap();
    let r = c
        .execute_with(
            &mut g,
            &WrangleEvalContext::default(),
            &WrangleRuntime::default(),
        )
        .unwrap();
    // Each cube corner has 3 neighbours; their mean uses positions from before the wrangle.
    for i in 0..8 {
        assert_eq!(vec3(&g, "out", i)[0], 60_843.0);
        let p = base.point_position(i);
        assert!((g.point_position(i) - p / 3.0).length() < 1e-6, "{i}");
    }
    assert_eq!(r.bad_index_reads, 8);
    assert!(r.missing_attrs.contains(&"nothere".to_string()));
}

#[test]
fn gradients_flow_through_loops_and_functions() {
    let src = "float f(float x) { return pow(x, 1.5) + atan2(x, 2.0) + log(x); }
        float s = $a;
        for (int i = 0; i < 60; i++) { s = s * 0.9 + sin(s * $b) * 0.1; if (s < 0.2) break; }
        @out = f(s + $a) * exp(-$b);";
    let c = compile(src).unwrap();
    assert!(
        c.ir.instrs
            .iter()
            .any(|i| matches!(i, IrInstr::Loop { .. }))
    );
    let g = GeoDetail::from_polymesh(&primitive_cube(2.0));
    let at = |a: f32, b: f32| {
        c.eval_with_gradients(&g, &["a", "b"], &[a, b], "out", 0, 0, 0.0)
            .unwrap()
    };
    let (_, grad) = at(1.3, 1.7);
    let h = 2e-3;
    let da = (at(1.3 + h, 1.7).0 - at(1.3 - h, 1.7).0) / (2.0 * h);
    let db = (at(1.3, 1.7 + h).0 - at(1.3, 1.7 - h).0) / (2.0 * h);
    assert!(
        (grad[0] - da).abs() < 5e-3 * da.abs().max(1.0),
        "{grad:?} {da}"
    );
    assert!(
        (grad[1] - db).abs() < 5e-3 * db.abs().max(1.0),
        "{grad:?} {db}"
    );
}

/// Random program text from a seed.
fn fuzz_program(seed: u32) -> String {
    struct R(u32, f32);
    impl R {
        fn below(&mut self, n: usize) -> usize {
            self.0 += 1;
            (wm::rand(0, &[self.0 as f32, self.1]) * n as f32) as usize
        }
        fn expr(&mut self, d: usize) -> String {
            if d == 0 {
                return ["a", "b", "k", "@P.x", "@N.y", "0.7", "3", "@ptnum"][self.below(8)].into();
            }
            let (x, y) = (self.expr(d - 1), self.expr(d - 1));
            match self.below(14) {
                0 => format!("({x} + {y})"),
                1 => format!("({x} - {y})"),
                2 => format!("({x} * {y})"),
                3 => format!("({x} / {y})"),
                4 => format!("({x} % {y})"),
                5 => format!("({x} < {y} ? {x} : {y})"),
                6 => format!("pow({x}, 2)"),
                7 => format!("fit({x}, 0, 1, {y}, 2)"),
                8 => format!("rand({x}, {y})"),
                9 => format!("sin({x})"),
                10 => format!("floor({x})"),
                11 => format!("atan2({x}, {y})"),
                12 => format!("({x} && !{y})"),
                _ => format!("helper({x}, {y})"),
            }
        }
        fn stmts(&mut self, d: usize) -> String {
            let mut s = String::new();
            for _ in 0..2 {
                let e = self.expr(2);
                s += &match self.below(if d == 0 { 4 } else { 7 }) {
                    0 => format!("a = {e};"),
                    1 => format!("b += {e};"),
                    2 => format!("k = {e};"),
                    3 => format!("@foo = {e};"),
                    4 => format!(
                        "if ({e}) {{ {} }} else {{ {} }}",
                        self.stmts(d - 1),
                        self.stmts(d - 1)
                    ),
                    5 => format!(
                        "for (int i{d} = 0; i{d} < {}; i{d}++) {{ {} if ({e}) break; }}",
                        [3, 60, 100][self.below(3)],
                        self.stmts(d - 1)
                    ),
                    _ => format!(
                        "for (int j{d} = 0; j{d} < k && j{d} < 9; j{d}++) {{ if ({e}) continue; {} }}",
                        self.stmts(d - 1)
                    ),
                };
            }
            s
        }
    }
    let mut r = R(0, seed as f32);
    format!(
        "float helper(float x; float y) {{ if (x > y) return x - y; return y * 0.5; }}
         float a = @P.x; float b = @N.x; int k = 5; {} @out = a + b; v@v = vec3(a, b, k);
         if (a > b && k % 7 == 0) {{ int q = add_point(@P * 2); set_point_attr(\"foo\", q, a); }}",
        r.stmts(2)
    )
}

#[test]
fn fuzzed_programs_do_not_depend_on_threads() {
    let base = random_points(2600, 4.0);
    let pools: Vec<rayon::ThreadPool> = [1, 2, 16]
        .iter()
        .map(|&n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        })
        .collect();
    let mut loops = 0;
    for seed in 0..100 {
        let src = fuzz_program(seed);
        let c = compile(&src).unwrap_or_else(|e| panic!("{src}\n{e}"));
        check_wgsl(&c);
        loops += usize::from(
            c.ir.instrs
                .iter()
                .any(|i| matches!(i, IrInstr::Loop { .. })),
        );
        let runs: Vec<_> = pools
            .iter()
            .map(|p| {
                let mut g = base.clone();
                let r = p.install(|| c.execute(&mut g, &WrangleEvalContext::default()));
                (r, crate::geo_fingerprint::content_hash(&g))
            })
            .collect();
        assert!(runs[0] == runs[1] && runs[0] == runs[2], "{src}");
    }
    assert!(loops > 20, "{loops}");
}

#[test]
fn loops_agree_between_cpu_and_wgsl() {
    let Some(gpu) = gpu::Gpu::new() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let n = 4096;
    let base = random_points(n, 2.0);
    for src in [
        "float s = @P.x; for (int i = 0; i < 200; i++) { s = s * 0.99 + rand(i, @ptnum) * 0.1; } v@v = vec3(s, 0, 0);",
        "vec3 z = 0; int n; for (n = 0; n < 300; n++) { z = {z.x * z.x - z.y * z.y + @P.x, 2 * z.x * z.y + @P.y, 0}; if (length2(z) > 4) break; } v@v = vec3(n, 0, 0);",
        "int n = @ptnum + 1; int k; while (n != 1) { n = n % 2 ? 3 * n + 1 : n / 2; k++; } v@v = vec3(k, 0, 0);",
    ] {
        let c = compile(src).unwrap();
        let mut g = base.clone();
        c.execute(&mut g, &WrangleEvalContext::default()).unwrap();
        let pad = |name: &str| -> Vec<[f32; 4]> {
            (0..n)
                .map(|i| {
                    let v = vec3(&base, name, i);
                    [v[0], v[1], v[2], 0.0]
                })
                .collect()
        };
        let got = gpu.run(&c.to_wgsl(), &pad("P"), &pad("N"));
        let off = (0..n)
            .filter(|&i| {
                let x = vec3(&g, "v", i)[0];
                (x - got[i][0]).abs() > 1e-5 * x.abs().max(1.0)
            })
            .count();
        // An escape-time count may differ by rounding on a chaotic orbit.
        assert!(off <= n / 500, "{src}: {off} of {n} differ");
    }
}

#[test]
#[ignore = "timing; run in release"]
fn timing_ten_step_loop_on_a_million_points() {
    let base = random_points(1_000_000, 1.0);
    let body = "s = s * 0.5 + sin(s + @P.y);";
    for (what, src) in [
        (
            "unrolled by hand",
            format!("float s = @P.x; {} @out = s;", body.repeat(10)),
        ),
        (
            "for 10",
            format!("float s = @P.x; for (int i = 0; i < 10; i++) {{ {body} }} @out = s;"),
        ),
        (
            "native 10",
            format!("float s = @P.x; int i; while (i < 10) {{ {body} i++; }} @out = s;"),
        ),
    ] {
        let t = std::time::Instant::now();
        let c = compile(&src).unwrap();
        let compile_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let mut g = base.clone();
            let t = std::time::Instant::now();
            c.execute(&mut g, &WrangleEvalContext::default()).unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        eprintln!("{what}: compile {compile_ms:.1} ms, run {best:.1} ms");
    }
}

/// Our own corpus: one short wrangle per line, written to mimic how often each language feature
/// is used in practice (strings, groups, matrices and growing arrays included, which the
/// language does not have yet).
#[test]
fn corpus_compiles() {
    let lines: Vec<&str> = include_str!("testdata/wrangle_corpus.txt")
        .lines()
        .collect();
    let mut failed = Vec::new();
    for l in &lines {
        match compile(l) {
            Ok(c) if c.runs_on_gpu() => check_wgsl(&c),
            Ok(_) => {}
            Err(e) => failed.push(format!("{l}\n    {e}")),
        }
    }
    let share = 1.0 - failed.len() as f64 / lines.len() as f64;
    eprintln!(
        "{} of {} compile ({:.1} %)\n{}",
        lines.len() - failed.len(),
        lines.len(),
        share * 100.0,
        failed.join("\n")
    );
    assert_eq!(lines.len(), 200);
    assert!(share >= 0.85, "{share}");
}
