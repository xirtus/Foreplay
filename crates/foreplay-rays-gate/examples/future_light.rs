// SPDX-License-Identifier: GPL-3.0-only
//! Measures light from the future and writes a table and pictures.
//!
//! `cargo run --release -p foreplay-rays-gate --example future_light -- [first_seed] [seeds] [out_dir]`
//!
//! Frame times on the GPU at hand instead, at 1920x1080 unless W and H say otherwise:
//! `cargo run --release -p foreplay-rays-gate --example future_light -- time`
//!
//! Settings come from the environment: W, H, WARMUP, REF (frames in a reference), UPSCALE, TAA,
//! CACHE (0 = no light cache), MOMENT (Cut, LightSwitch, CutAndSwitch or Walk), ONLY (methods,
//! comma separated) and TRACE (1 = print the error over time).

use foreplay_rays_gate::future_light::{
    Bench, FutureLightTest, Method, Miss, Moment, Room, SCORED_FRAMES, frame_times,
};
use foreplay_render::WgpuRenderDevice;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: u64| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (first, count) = (num(0, 1), num(1, 2));
    let out = args.get(2).cloned();
    let test = FutureLightTest {
        width: env("W", 256) as u32,
        height: env("H", 144) as u32,
        warmup: env("WARMUP", 70),
        reference_frames: env("REF", 128),
        upscale: env("UPSCALE", 0) != 0,
        antialias: env("TAA", 0) != 0,
        light_cache: env("CACHE", 1) != 0,
    };
    let rd = WgpuRenderDevice::new_or_fallback();
    if args.first().is_some_and(|a| a == "time") {
        let test = FutureLightTest {
            width: env("W", 1920) as u32,
            height: env("H", 1080) as u32,
            upscale: env("UPSCALE", 1) != 0,
            ..test
        };
        let t = frame_times(&rd, &Room::random(1), test, env("FRAMES", 120));
        println!(
            "{}x{}, ms per frame (median): today {:.2}, per-pixel history {:.2}, with early light {:.2}",
            test.width, test.height, t.today, t.per_pixel, t.with_future
        );
        return;
    }
    let mut bench = Bench::new(&rd, test);
    let future = |lead, share, miss| Method::Future { lead, share, miss };
    let methods: Vec<(&str, Method)> = vec![
        ("today", Method::Today),
        ("today+reset", Method::TodayReset),
        ("per-pixel", Method::PerPixel),
        ("future-12f-35%", future(12, 0.35, Miss::None)),
        ("future-30f-35%", future(30, 0.35, Miss::None)),
        ("future-60f-15%", future(60, 0.15, Miss::None)),
        ("pose-wrong", future(30, 0.35, Miss::Pose)),
        ("lights-wrong", future(30, 0.35, Miss::Lights)),
    ];
    let only = std::env::var("ONLY").ok();
    println!(
        "seed,moment,method,calm,{},live,early,seconds",
        SCORED_FRAMES.map(|f| format!("f{f}")).join(",")
    );
    for seed in first..first + count {
        let room = Room::random(seed);
        for moment in [
            Moment::Cut,
            Moment::LightSwitch,
            Moment::CutAndSwitch,
            Moment::Walk,
        ] {
            if std::env::var("MOMENT").is_ok_and(|m| m != format!("{moment:?}")) {
                continue;
            }
            let t0 = std::time::Instant::now();
            let refs = bench.references(&room, moment);
            eprintln!(
                "seed {seed} {moment:?} reference {:.1}s",
                t0.elapsed().as_secs_f32()
            );
            if let Some(dir) = &out {
                save(
                    dir,
                    &format!("{seed}-{moment:?}-reference"),
                    refs.first(),
                    test,
                );
            }
            for (name, method) in &methods {
                if only
                    .as_ref()
                    .is_some_and(|o| !o.split(',').any(|o| o == *name))
                {
                    continue;
                }
                let t0 = std::time::Instant::now();
                let s = bench.run(&room, moment, *method, &refs);
                let after: Vec<String> = s.after.iter().map(|v| format!("{v:.5}")).collect();
                println!(
                    "{seed},{moment:?},{name},{:.5},{},{:.3},{:.3},{:.1}",
                    s.calm,
                    after.join(","),
                    s.traced[0],
                    s.traced[1],
                    t0.elapsed().as_secs_f32()
                );
                if env("TRACE", 0) != 0 {
                    let t: Vec<String> = s
                        .trace
                        .iter()
                        .step_by(5)
                        .map(|v| format!("{:.1}", v * 1000.0))
                        .collect();
                    println!("#  every 5th frame x1000: {}", t.join(" "));
                }
                if let Some(dir) = &out {
                    save(dir, &format!("{seed}-{moment:?}-{name}"), &s.first, test);
                }
            }
        }
    }
}

fn save(dir: &str, name: &str, px: &[[f32; 3]], test: FutureLightTest) {
    std::fs::create_dir_all(dir).expect("output folder");
    let mut ppm = format!("P6\n{} {}\n255\n", test.width, test.height).into_bytes();
    for p in px {
        let c = foreplay_render::pbr_gi::agx_tonemap_srgb(*p);
        ppm.extend(c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
    }
    std::fs::write(format!("{dir}/{name}.ppm"), ppm).expect("picture");
    // Linear light, 3 little-endian f32 per pixel.
    let raw: Vec<u8> = px.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(format!("{dir}/{name}.rgb32f"), raw).expect("picture");
}
