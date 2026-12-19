//! uw2-host: the frame host and the release views.
//! - Camera parity with node (`tools/rec/host_views.mjs`): composeView, the
//!   main.js coast search, surfRockEye, waterlineState, trackPose at t = 0.
//! - A headless whole frame (MSAA 4 and 1) on lavapipe: finite, sky above the
//!   horizon, waves below; every wgpu validation error panics.
use foreplay_ultrawater::app::frame::{capture_view, Frame, Quality};
use foreplay_ultrawater::app::views::{self, Waterline};
use foreplay_ultrawater::scene::island_height::{hero_rock, island_height};

fn records() -> Vec<(String, String, Vec<f64>)> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/uw2-host/views.txt");
    std::fs::read_to_string(p)
        .unwrap()
        .lines()
        .map(|l| {
            let mut it = l.split(' ');
            let kind = it.next().unwrap().to_string();
            let rest: Vec<&str> = it.collect();
            match kind.as_str() {
                "compose" | "track" => (kind, rest[0].replace('_', " "), rest[1..].iter().map(|v| v.parse().unwrap()).collect()),
                _ => (kind, String::new(), rest.iter().map(|v| v.parse().unwrap()).collect()),
            }
        })
        .collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs().max(1.0)
}

#[test]
fn views_match_upstream() {
    let mut n = 0;
    for (kind, name, v) in records() {
        match kind.as_str() {
            "compose" => {
                let p = views::compose_view(&name, v[0], v[1]).unwrap();
                for k in 0..3 {
                    assert!(close(p.eye[k], v[2 + k]) && close(p.target[k], v[5 + k]), "{name} {v:?} -> {p:?}");
                }
            }
            "track" => {
                let p = views::track_start_pose(&name).unwrap();
                for k in 0..3 {
                    assert!(close(p.eye[k], v[1 + k]) && close(p.target[k], v[4 + k]), "{name}");
                }
            }
            "coast" => {
                let c = views::coast(v[0], &island_height);
                assert!(close(c[0], v[1]) && close(c[1], v[2]), "coast {} -> {c:?} vs {v:?}", v[0]);
            }
            "surfrock" => {
                let r = hero_rock();
                assert!(close(r.0, v[0]) && close(r.1, v[1]));
                let e = views::surf_rock_eye(r);
                for k in 0..3 {
                    assert!(close(e[k], v[2 + k]));
                }
            }
            "waterline" => {}
            _ => panic!("{kind}"),
        }
        n += 1;
    }
    // waterlineState sequence.
    let mut s = Waterline::default();
    for (_, _, v) in records().into_iter().filter(|r| r.0 == "waterline") {
        s = views::waterline_state(s, v[0], 1.0 / 60.0);
        assert_eq!(s.submerged, v[1] == 1.0);
        assert!(close(s.droplets, v[2]), "{s:?} vs {v:?}");
    }
    assert!(n >= 40);
    // Every release view resolves to a setup.
    for name in views::release_scenes() {
        let v = views::select_view(name, 1280.0, 720.0, &island_height, hero_rock()).unwrap_or_else(|| panic!("{name}"));
        assert!(v.pose.eye.iter().all(|x| x.is_finite()), "{name}");
    }
}

fn render(msaa: u32, view: &str, w: u32, h: u32, frames: u32) -> Option<Vec<u8>> {
    let Ok((device, queue, info)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return None;
    };
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let q = Quality { msaa, ..Quality::desktop() };
    let mut frame = Frame::new(&device, &queue, q, wgpu::TextureFormat::Rgba8Unorm, w, h, |_| Vec::new());
    capture_view(&mut frame, view, frames)
}

#[test]
fn open_ocean_frame_renders() {
    let (w, h) = (320, 180);
    for msaa in [4, 1] {
        let Some(px) = render(msaa, "Open ocean", w, h, 6) else { return };
        let lum = |x: u32, y: u32| {
            let p = &px[((y * w + x) * 4) as usize..][..3];
            (p[0] as f64 + p[1] as f64 + p[2] as f64) / 765.0
        };
        let sky: f64 = (0..w).map(|x| lum(x, 20)).sum::<f64>() / w as f64;
        let rows: Vec<f64> = (h * 3 / 4..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| lum(x, y)).collect();
        let mean = rows.iter().sum::<f64>() / rows.len() as f64;
        let var = rows.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / rows.len() as f64;
        eprintln!("msaa {msaa}: sky {sky:.3}, near water mean {mean:.3} sd {:.3}", var.sqrt());
        assert!(sky > 0.3, "bright sky above the horizon");
        assert!(mean > 0.05 && mean < sky, "water darker than the sky and not black");
        assert!(var.sqrt() > 0.02, "waves, not a flat colour");
    }
}
