//! uw3-int: the playable jet ski, headless. Key presses go through
//! navigation.js's logic into `JetPilot.steer`; the chase camera is
//! `trackPose` + `followOrbit`. No window: keys are simulated per frame.
use foreplay_ultrawater::app::frame::{Frame, Quality};
use foreplay_ultrawater::app::jet_ski_replay::JetSkiReplay;
use foreplay_ultrawater::scene::floaters::Floaters;
use foreplay_ultrawater::scene::island_height::island_height;
use foreplay_ultrawater::scene::navigation::{NavKey, Navigation, PilotSlot};
use foreplay_ultrawater::scene::routes::{follow_orbit, track_pose, FollowOrbit, JetPilot, OrbitControls};

fn dist_xz(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).hypot(a[2] - b[2])
}

fn ride_target(frame: &Frame) -> wgpu::TextureView {
    let (width, height) = frame.output_size();
    frame.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("ride-target"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: frame.swap_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    }).create_view(&Default::default())
}

/// CPU only: navigation -> pilot -> floaters.step -> trackPose -> followOrbit.
#[test]
fn keys_steer_the_ski_and_the_camera_follows() {
    let mut floaters = Floaters::new(Box::new(island_height));
    let i = JetPilot::spawn(&mut floaters, false);
    let start = floaters.bodies[i].pos;
    let mut nav = Navigation::new();
    let mut controls = OrbitControls::default();
    let mut events = Vec::new();
    {
        let mut slot = PilotSlot { pilot: floaters.pilot_mut(), tracking: true };
        nav.key_down(Some(NavKey::W), false, false, &mut slot, &mut events);
        nav.key_down(Some(NavKey::A), false, false, &mut slot, &mut events);
    }
    let p = floaters.pilot_body().unwrap().pilot.as_deref().unwrap();
    assert!(p.manual && p.keys == 1 | 2, "W + A reach the pilot: {:#b}", p.keys);
    let yaw0 = p.yaw;
    let dt = 1.0 / 60.0;
    for frame in 1..=240 {
        floaters.step(dt);
        let b = floaters.pilot_body().unwrap();
        let pose = track_pose("Jet ski chase", frame as f64 * dt, Some((b.pilot.as_deref().unwrap(), b)), 16.0 / 9.0).unwrap();
        assert_eq!(follow_orbit(&mut controls, pose.eye, pose.target), FollowOrbit::Applied);
        assert!(dist_xz(pose.eye, b.pos) < 16.0, "camera stays on the ski at frame {frame}");
        assert!(dist_xz(pose.target, b.pos) < 4.0, "camera looks at the ski at frame {frame}");
        assert_eq!(controls.target, pose.target);
    }
    let b = floaters.pilot_body().unwrap();
    let p = b.pilot.as_deref().unwrap();
    let moved = dist_xz(b.pos, start);
    eprintln!("ski moved {moved:.1} m, yaw {yaw0:.3} -> {:.3}, speed {:.1} m/s, throttle {:.2}", p.yaw, p.speed, p.throttle);
    assert!(moved > 30.0, "the ski runs under throttle");
    assert!(p.yaw > yaw0 + 0.3, "A turns left (yaw grows)");
    // Release: the navigation releases the driver and clears the pilot's keys.
    {
        let mut slot = PilotSlot { pilot: floaters.pilot_mut(), tracking: true };
        nav.key_up(Some(NavKey::W), false, &mut slot, &mut events);
        nav.key_up(Some(NavKey::A), false, &mut slot, &mut events);
    }
    assert_eq!(floaters.pilot_body().unwrap().pilot.as_deref().unwrap().keys, 0);
}

/// The frame host on lavapipe (open sea, tiny target): J spawns the ride,
/// W/A steer it over N rendered frames, J leaves and re-enters.
#[test]
fn frame_ride_toggle_and_chase() {
    let Ok((device, queue, _)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu: {e}")));
    let (w, h) = (160, 90);
    let mut frame = Frame::new(&device, &queue, Quality { msaa: 1, ..Quality::desktop() }, wgpu::TextureFormat::Rgba8Unorm, w, h, |_| Vec::new());
    let view = ride_target(&frame);
    assert!(frame.select_view("Open ocean", false));
    assert!(!frame.riding());
    frame.toggle_ride();
    assert_eq!(frame.view.name, "Jet ski chase");
    assert!(frame.riding(), "J starts the ride");
    frame.render_frame(0.0, &view);
    let start = frame.pilot_body().unwrap().1.pos;
    frame.key_down(NavKey::W, false);
    frame.key_down(NavKey::A, false);
    assert!(frame.riding(), "steering keeps the chase camera");
    for _ in 0..90 {
        frame.render_frame(1.0 / 60.0, &view);
        let (_, b) = frame.pilot_body().unwrap();
        assert!(dist_xz(frame.pose.eye, b.pos) < 16.0 && dist_xz(frame.pose.target, b.pos) < 4.0, "chase camera");
    }
    let (p, b) = frame.pilot_body().unwrap();
    assert!(p.manual && dist_xz(b.pos, start) > 10.0, "the ski moved under the keys");
    assert!(frame.wake.active, "the wake follows the ski");
    // Leave (Esc) and come back (J): the pilot stays in the water.
    assert!(frame.leave_ride());
    assert!(!frame.riding() && frame.pilot);
    assert_eq!(frame.floaters.pilot_body().unwrap().pilot.as_deref().unwrap().keys, 0, "leaving releases the keys");
    frame.toggle_ride();
    assert!(frame.riding());
    frame.render_frame(1.0 / 60.0, &view);
}

#[test]
fn scripted_jet_ski_replay_repeats_manual_turns_and_wet_wake() {
    let Ok((device, queue, info)) = foreplay_ultrawater::gpu::headless::device() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    eprintln!("jet-ski replay adapter: {} {:?}", info.name, info.backend);
    device.on_uncaptured_error(std::sync::Arc::new(|error| panic!("wgpu: {error}")));
    let mut frame = Frame::new(
        &device,
        &queue,
        Quality::speed(),
        wgpu::TextureFormat::Rgba8Unorm,
        160,
        90,
        |_| Vec::new(),
    );
    let target = ride_target(&frame);
    let mut run = || {
        assert!(frame.select_view("Jet ski chase", false));
        let mut replay = JetSkiReplay::begin(&frame).expect("fresh ride");
        frame.render_frame(0.0, &target);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        for _ in 0..180 {
            replay.before_step(&mut frame);
            frame.render_frame(1.0 / 60.0, &target);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            replay.after_step(&frame).expect("manual step");
        }
        let stats = replay.finish(&mut frame).expect("replay coverage");
        assert_eq!(frame.pilot_body().expect("pilot").0.keys, 0);
        assert!(frame.riding(), "the chase camera stays on the ski after input release");
        stats
    };
    let a = run();
    let b = run();
    eprintln!("scripted jet ski: {a:?}; repeated: {b:?}");
    assert_eq!(a.steps, 180);
    assert_eq!(a.start_position_m, b.start_position_m);
    assert!(dist_xz(a.end_position_m, b.end_position_m) < 1e-7);
    assert!((a.end_position_m[1] - b.end_position_m[1]).abs() < 0.005);
    assert!((a.hull_water_range_m - b.hull_water_range_m).abs() < 0.005);
    assert!(a.wet_wake_steps.abs_diff(b.wet_wake_steps) <= 1);
}
