// SPDX-License-Identifier: MPL-2.0

use super::mrsdaisy_car::{Command, View};
use super::network_tests::{
    LanFixture, captures, connected_lan_fixture_with_save, face_point, move_to, step_both,
};
use super::*;
use std::cell::Cell;

thread_local! {
    static CAPTURE_CAMERA: Cell<Option<(Vec3, Vec3, f32)>> = const { Cell::new(None) };
}

pub(super) fn capture_camera() -> Option<(Vec3, Vec3, f32)> {
    CAPTURE_CAMERA.get()
}

pub(super) fn capture_center_review(witnesses: &[(&str, View)]) {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("Timber Camp capture adapter");
    let adapter_info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Timber Camp road acceptance"),
        ..Default::default()
    }))
    .expect("Timber Camp capture device");
    let (width, height) = (1280, 720);
    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let mut view = OxideMstView::new(&device, &queue, format, width, height, true, true)
        .expect("mounted 601 and Timber Camp view");
    let old = &view.colliders[&MstMapId::MstProIsland];
    let collider = Arc::clone(old);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Timber Camp road acceptance frame"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
    eprintln!(
        "Timber Camp 601 capture: {} ({:?}), {}x{}",
        adapter_info.name, adapter_info.backend, width, height
    );
    for (label, witness) in witnesses {
        let position = Vec3::from_array(witness.position);
        let chart = mrsdaisy_road::review_road_chart(Vec2::new(position.x, position.z))
            .expect("loaded 601 witness on the survey");
        let xz = mrsdaisy_road::review_road_point(chart.x + 4.7, -1.35);
        let datum = collider
            .heightfield
            .sample_height(xz.x, xz.y)
            .expect("review camera inside the cleared corridor");
        let eye = Vec3::new(xz.x, datum + 2.6, xz.y);
        view.sim.local_car = Some(witness.clone());
        view.sim.capture_camera = Some((eye, position - Vec3::Y * 0.2, 58.0));
        view.sim.first_person = true;
        view.sim.toast = None;
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        view.renderer.render_frame(
            &device,
            &queue,
            &target_view,
            &mut view.archive,
            &mut view.sim,
            &collider,
            1.0,
            false,
            &mut view.ui_events,
        );
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(error) = pollster::block_on(guard.pop()) {
            panic!("Timber Camp {label} capture failed validation: {error}");
        }
        let filename = format!("timber-camp-601-{label}.png");
        assert!(
            super::tests::readback_and_optionally_save(
                &device, &queue, &target, width, height, &filename,
            ) > 500,
            "{filename} is blank"
        );
    }
}

fn matched_view<'a>(a: &'a OxideSim, b: &OxideSim) -> Option<&'a View> {
    let first = a.drive_view()?;
    let second = b.drive_view()?;
    if (first.tick, first.epoch) != (second.tick, second.epoch) {
        return None;
    }
    assert_eq!(
        first, second,
        "authority differs at vehicle tick {}",
        first.tick
    );
    Some(first)
}

#[test]
fn oxide_mrsdaisy_local_tire_contact_setting_reaches_the_vehicle() {
    use foreplay_gameplay::SIM_DT;

    let archive_dir = find_oxide_mst_archive_dir().expect("mounted Oxide scene");
    let mut archive = OxideArchive::load_scene_from_dir(&archive_dir).unwrap();
    let island = MstMapId::MstProIsland;
    let heightfield = archive.get_or_load_heightfield(island).unwrap();
    let map = &archive.maps[island.json_key()];
    let collider = OxideCollisionWorld::from_map(map, heightfield, &archive.fpm_cache);
    let mut sim = OxideSim::new(true, true, true).unwrap();
    sim.setup_for_map(island, map, &collider);
    let mut input = InputState::default();

    assert_eq!(sim.settings.tire_sampling, CausalFootprintSampling::Center);
    assert!(!sim.settings.waterfall_bank_wetting);
    let modes = [
        CausalFootprintSampling::Center,
        CausalFootprintSampling::Uniform,
        CausalFootprintSampling::Gaussian,
        CausalFootprintSampling::Center,
    ];
    for (index, mode) in modes.into_iter().enumerate() {
        sim.settings.tire_sampling = mode;
        sim.update_driving(SIM_DT, &mut input, &collider);
        let garage = sim.garage.as_ref().expect("local Timber Camp garage");
        assert_eq!(garage.causal_footprint_sampling(), mode);
        assert_eq!(garage.view().tick, (index + 1) as u64);
        assert_eq!(garage.bank_wetting_volume_m3(), 0.0);
    }

    sim.settings.waterfall_bank_wetting = true;
    for _ in 0..3 {
        sim.update_driving(SIM_DT, &mut input, &collider);
        assert_eq!(sim.garage.as_ref().unwrap().bank_wetting_volume_m3(), 0.0);
    }
    sim.update_driving(SIM_DT, &mut input, &collider);
    let volume = sim.garage.as_ref().unwrap().bank_wetting_volume_m3();
    assert!(volume > 0.0, "fixed 30 Hz tick deposits waterfall spray");
    sim.settings.waterfall_bank_wetting = false;
    for _ in 0..4 {
        sim.update_driving(SIM_DT, &mut input, &collider);
    }
    assert_eq!(
        sim.garage.as_ref().unwrap().bank_wetting_volume_m3(),
        volume
    );
}

#[test]
fn oxide_mrsdaisy_two_clients_drive_and_crash_on_timber_camp() {
    let LanFixture {
        device,
        queue,
        mut view,
        mut host,
        mut second,
        target,
    } = connected_lan_fixture_with_save(None);
    let collider = Arc::clone(&view.colliders[&MstMapId::MstProIsland]);
    let (garage, yaw) = mrsdaisy_road::garage_spawn(&collider).unwrap();
    let (barrier, _, barrier_yaw) = mrsdaisy_road::obstacle(&collider).unwrap();
    let first_id = second.remote_players()[0].id;
    let wing = Quat::from_rotation_y(yaw) * Vec3::X;
    view.sim.first_person = false;
    second.first_person = false;
    move_to(&mut view.sim, &collider, garage + wing * 1.85);
    move_to(&mut second, &collider, garage - wing * 1.85);
    let mut driver = InputState::default();
    let mut observer = InputState::default();
    let step = |host: &mut network::Host,
                first: &mut OxideSim,
                second: &mut OxideSim,
                a: &mut InputState,
                b: &mut InputState| {
        step_both(host, first, second, a, b, &collider);
    };
    for _ in 0..60 {
        step(
            &mut host,
            &mut view.sim,
            &mut second,
            &mut driver,
            &mut observer,
        );
        if matched_view(&view.sim, &second).is_some() {
            break;
        }
    }
    let parked = matched_view(&view.sim, &second).expect("both viewers received the parked 601");
    assert_eq!(parked.driver, None);
    assert_eq!(parked.impact, 0);
    assert_eq!(parked.detached, 0);
    driver.drive_action = Some(Command::Seat);
    for _ in 0..100 {
        step(
            &mut host,
            &mut view.sim,
            &mut second,
            &mut driver,
            &mut observer,
        );
        if matched_view(&view.sim, &second).is_some_and(|car| car.driver == Some(first_id)) {
            break;
        }
    }
    assert_eq!(
        matched_view(&view.sim, &second).unwrap().driver,
        Some(first_id)
    );

    observer.drive_action = Some(Command::Seat);
    for _ in 0..35 {
        step(
            &mut host,
            &mut view.sim,
            &mut second,
            &mut driver,
            &mut observer,
        );
        for car in [view.sim.drive_view(), second.drive_view()]
            .into_iter()
            .flatten()
        {
            assert_eq!(
                car.driver,
                Some(first_id),
                "a second traveler cannot take an occupied seat"
            );
        }
    }
    assert!(
        second
            .toast
            .as_ref()
            .is_some_and(|(text, _)| text.contains("already has a driver")),
        "spectator received seat rejection"
    );
    let export = std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some();
    eprintln!(
        "MrsDaisy 601 authored model mounted: {}",
        view.renderer.car_art.mounted()
    );
    if export {
        captures(
            &mut view,
            &device,
            &queue,
            &target,
            "mrsdaisy_01_driver_before.png",
        );
        std::mem::swap(&mut view.sim, &mut second);
        face_point(&mut view.sim, garage + Vec3::Y * 0.6, 5.8, -0.18);
        captures(
            &mut view,
            &device,
            &queue,
            &target,
            "mrsdaisy_02_spectator_before.png",
        );
        std::mem::swap(&mut view.sim, &mut second);
    }

    let watch = Quat::from_rotation_y(barrier_yaw) * Vec3::new(4.1, 0.0, -3.1);
    move_to(&mut second, &collider, barrier + watch);
    face_point(&mut second, barrier + Vec3::Y * 0.3, 4.6, -0.13);
    driver.w = true;
    let mut maximum_speed = 0.0_f32;
    let mut observed_impulse = 0.0_f32;
    let mut wreck = None;
    for _ in 0..420 {
        if let Some(car) = view.sim.drive_view() {
            maximum_speed = maximum_speed.max(car.speed_mps);
            if let Some((_, _, impulse, _)) = car.crash {
                observed_impulse = observed_impulse.max(impulse);
            }
            let p = Vec3::from_array(car.position);
            let aim = (barrier - p).with_y(0.0).normalize_or_zero();
            let forward = (Quat::from_array(car.rotation) * Vec3::Z)
                .with_y(0.0)
                .normalize_or_zero();
            let error = forward.cross(aim).y;
            if car.impact == 0 {
                driver.a = error > 0.065;
                driver.d = error < -0.065;
            } else {
                driver.a = false;
                driver.d = false;
            }
        }
        step(
            &mut host,
            &mut view.sim,
            &mut second,
            &mut driver,
            &mut observer,
        );
        let Some(car) = matched_view(&view.sim, &second) else {
            continue;
        };
        if car.impact > 0 && car.detached != 0 && !car.drops.is_empty() {
            wreck = Some(car.clone());
            break;
        }
    }
    let wreck = wreck.unwrap_or_else(|| {
        panic!(
            "driven barrier impact did not produce shared breakaway at {maximum_speed:.2} m/s. Driver {:?}. Spectator {:?}",
            view.sim.drive_view(),
            second.drive_view(),
        )
    });
    assert!(
        maximum_speed > 7.0,
        "actual acceleration reached {maximum_speed:.2} m/s"
    );
    assert_eq!(wreck.driver, Some(first_id));
    let (point, _, impulse, impact_tick) = wreck.crash.expect("replicated impact receipt");
    let distance = (Vec3::from_array(point) - barrier).with_y(0.0).length();
    assert!(
        distance < 2.0 && impulse.is_finite() && impulse > 0.0,
        "barrier contact {point:?} at {distance:.2} m, {impulse:.0} N·s"
    );
    assert!(wreck.zones.into_iter().any(|zone| zone > 0.12));
    eprintln!(
        "MrsDaisy driver and spectator matched tick {}, last crash tick {impact_tick} at {:.0} N·s, peak observed {:.0} N·s, {:.2} m/s peak, mask {:#x}, {} loose parts",
        wreck.tick,
        impulse,
        impulse.max(observed_impulse),
        maximum_speed,
        wreck.detached,
        wreck.drops.len(),
    );
    if export {
        // Let the released panel move far enough to read separately from the nose.
        driver = InputState::default();
        let mut flight = None;
        for _ in 0..60 {
            step(
                &mut host,
                &mut view.sim,
                &mut second,
                &mut driver,
                &mut observer,
            );
            if let Some(car) = matched_view(&view.sim, &second)
                && car.tick >= wreck.tick + 22
                && !car.drops.is_empty()
            {
                flight = Some(car.clone());
                break;
            }
        }
        let flight =
            flight.expect("both clients captured the same frame with an active loose bumper");
        assert_eq!(matched_view(&view.sim, &second), Some(&flight));
        let p = Vec3::from_array(flight.position);
        let f = (Quat::from_array(flight.rotation) * Vec3::Z)
            .with_y(0.0)
            .normalize_or(Vec3::Z);
        let side = Vec3::Y.cross(f);
        let loose = Vec3::from_array(flight.drops[0].position);
        let impact_focus = p.lerp(loose, 0.32) + Vec3::Y * 0.25;
        eprintln!(
            "MrsDaisy both captures at tick {}, active loose bumper {:.2} m from chassis",
            flight.tick,
            loose.distance(p)
        );
        CAPTURE_CAMERA.set(Some((
            p + f * 3.9 + side * 4.0 + Vec3::Y * 2.15,
            impact_focus,
            52.0,
        )));
        captures(
            &mut view,
            &device,
            &queue,
            &target,
            "mrsdaisy_03_driver_crash.png",
        );
        std::mem::swap(&mut view.sim, &mut second);
        view.sim.first_person = true;
        let loose_side = if (loose - p).dot(side) < 0.0 {
            -side
        } else {
            side
        };
        CAPTURE_CAMERA.set(Some((
            p + f * 0.85 + loose_side * 5.15 + Vec3::Y * 1.65,
            impact_focus,
            48.0,
        )));
        captures(
            &mut view,
            &device,
            &queue,
            &target,
            "mrsdaisy_04_spectator_crash.png",
        );
        CAPTURE_CAMERA.set(None);
        std::mem::swap(&mut view.sim, &mut second);
    }

    // A second seeded, high-energy strike checks that both peers also see
    // the authored hood, axle and corner assemblies break away. Impact and
    // part motion still come from the regular fixed-tick host solver.
    let f = Quat::from_rotation_y(barrier_yaw) * Vec3::Z;
    let staged = barrier - f * 7.0;
    host.stage_vehicle_impact(staged, barrier_yaw, 36.0);
    let previous_epoch = wreck.epoch;
    driver = InputState::default();
    let mut severe = None;
    for _ in 0..100 {
        step(
            &mut host,
            &mut view.sim,
            &mut second,
            &mut driver,
            &mut observer,
        );
        let Some(car) = matched_view(&view.sim, &second) else {
            continue;
        };
        if car.epoch == previous_epoch || car.impact == 0 {
            continue;
        }
        if car.detached & 1 != 0
            && car
                .drops
                .iter()
                .any(|p| p.assembly == Some(super::mrsdaisy_car::Assembly::FrontAxle))
            && car
                .drops
                .iter()
                .any(|p| p.assembly == Some(super::mrsdaisy_car::Assembly::Suspension(0)))
        {
            severe = Some(car.clone());
            break;
        }
    }
    let severe = severe.unwrap_or_else(|| {
        panic!(
            "missing severe co-op assembly breakaway: {:?}",
            view.sim.drive_view()
        )
    });
    eprintln!(
        "MrsDaisy both clients at heavy-impact tick {}, mask {:#x}, {} loose parts",
        severe.tick,
        severe.detached,
        severe.drops.len()
    );
    if export {
        let p = Vec3::from_array(severe.position);
        let side = Vec3::Y.cross(f);
        let focus = p + f * 1.25 + Vec3::Y * 0.58;
        CAPTURE_CAMERA.set(Some((
            p + f * 4.1 + side * 5.2 + Vec3::Y * 2.6,
            focus,
            53.0,
        )));
        captures(
            &mut view,
            &device,
            &queue,
            &target,
            "mrsdaisy_05_driver_severe_crash.png",
        );
        std::mem::swap(&mut view.sim, &mut second);
        CAPTURE_CAMERA.set(Some((
            p + f * 3.4 - side * 5.6 + Vec3::Y * 2.1,
            focus,
            54.0,
        )));
        captures(
            &mut view,
            &device,
            &queue,
            &target,
            "mrsdaisy_06_spectator_severe_crash.png",
        );
        CAPTURE_CAMERA.set(None);
        std::mem::swap(&mut view.sim, &mut second);
    }
}
