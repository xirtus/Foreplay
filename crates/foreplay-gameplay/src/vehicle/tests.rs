use super::*;
use crate::testworld::{Deck, SolidBox, TestWorld};

fn drive(
    car: &mut Vehicle,
    w: &TestWorld,
    secs: f32,
    mut f: impl FnMut(&Vehicle) -> VehicleInput,
) -> Vec<VehicleEvent> {
    let mut ev = Vec::new();
    for _ in 0..(secs * 120.0) as usize {
        let i = f(car);
        car.step_120hz(&i, w);
        ev.extend_from_slice(car.events());
    }
    ev
}

fn gas() -> VehicleInput {
    VehicleInput {
        throttle: 1.0,
        ..Default::default()
    }
}

fn new_car(w: &TestWorld, a: VehicleArchetype) -> Vehicle {
    let mut c = Vehicle::new(a, Vec3::ZERO, 0.0, w);
    c.occupied = true;
    c
}

#[test]
fn authored_trim_takes_local_damage_without_releasing_structural_parts() {
    let mut damage = Damage::default();
    let mirror = Vec3::new(1.14, 0.52, 0.76);
    let hubcap = Vec3::new(1.03, -0.39, 1.55);
    let mounts = [
        (PartKind::SideMirrorLeft, mirror),
        (
            PartKind::SideMirrorRight,
            Vec3::new(-mirror.x, mirror.y, mirror.z),
        ),
        (PartKind::HubcapFL, hubcap),
        (PartKind::HubcapFL, hubcap), // a duplicate instance cannot double the contact load
    ];

    assert!(
        damage
            .apply_trim_impact(mirror, f32::NAN, &mounts)
            .is_empty()
    );
    assert!(
        damage
            .apply_trim_impact(mirror, 3_600.0, &mounts)
            .is_empty()
    );
    assert_eq!(damage.attachment(PartKind::SideMirrorLeft), Attach::Bent);
    assert_eq!(
        damage.apply_trim_impact(mirror, 3_600.0, &mounts),
        [PartKind::SideMirrorLeft]
    );
    assert!(
        damage
            .apply_trim_impact(mirror, 4_000.0, &mounts)
            .is_empty()
    );
    assert_eq!(damage.attachment(PartKind::SideMirrorRight), Attach::Intact);
    assert_eq!(damage.attachment(PartKind::HubcapFL), Attach::Intact);
    assert!(
        damage
            .apply_trim_impact(hubcap, 4_300.0, &mounts)
            .is_empty()
    );
    assert_eq!(damage.attachment(PartKind::HubcapFL), Attach::Bent);
    assert_eq!(
        damage.apply_trim_impact(hubcap, 4_300.0, &mounts),
        [PartKind::HubcapFL]
    );
    assert_eq!(damage.wheels_attached(), 4);
    assert_eq!(damage.attachment(PartKind::DoorLeft), Attach::Intact);
}

#[test]
fn directional_impacts_buckle_and_release_each_structural_mount() {
    let spec = VehicleArchetype::VanguardMuscle.spec();
    let half = Vec3::from_array(spec.half_extents);
    for (anchor, parts) in [
        (Vec3::Z, &[PartKind::Hood, PartKind::BumperFront][..]),
        (-Vec3::Z, &[PartKind::Trunk, PartKind::BumperRear][..]),
        (Vec3::X, &[PartKind::DoorLeft][..]),
        (-Vec3::X, &[PartKind::DoorRight][..]),
        (Vec3::new(0.85, 0.0, 0.9), &[PartKind::WheelFL][..]),
        (Vec3::new(-0.85, 0.0, 0.9), &[PartKind::WheelFR][..]),
        (Vec3::new(0.85, 0.0, -0.9), &[PartKind::WheelRL][..]),
        (Vec3::new(-0.85, 0.0, -0.9), &[PartKind::WheelRR][..]),
    ] {
        let mut damage = Damage::default();
        let p = anchor * half;
        let inward = -anchor.normalize();
        assert_eq!(damage.deform(p, &spec), p);
        let impact = damage.apply_impact(p, inward, 85_000.0, &spec);
        assert!((damage.deform(p, &spec) - p).dot(inward) > 0.1);
        for part in parts {
            assert!(
                impact.detached.contains(part),
                "{part:?} stayed attached in {impact:?}"
            );
            assert!(damage.detached(*part));
        }
        assert!(
            damage
                .apply_impact(p, inward, 85_000.0, &spec)
                .detached
                .iter()
                .all(|part| !parts.contains(part))
        );
    }
}

#[test]
fn settles_on_its_suspension() {
    let w = TestWorld::flat();
    for a in VehicleArchetype::ALL {
        let mut car = new_car(&w, a);
        let y0 = car.pos.y;
        drive(&mut car, &w, 3.0, |_| VehicleInput::default());
        assert!(car.vel.length() < 0.05, "{a:?} still moving {:?}", car.vel);
        assert!(
            (car.pos.y - y0).abs() < 0.12,
            "{a:?} ride height {} vs {}",
            car.pos.y,
            y0
        );
        assert!(car.up().y > 0.999, "{a:?} level");
        let sag = car.spec.mass_kg * G * 0.25 / car.spec.suspension_stiffness;
        for wh in &car.wheels {
            assert!(
                wh.contact && (wh.compression - sag).abs() < 0.03,
                "{a:?} compression {} sag {sag}",
                wh.compression
            );
        }
    }
}

#[test]
fn accelerates_through_the_gears_and_brakes_straight() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    let ev = drive(&mut car, &w, 9.0, |_| gas());
    let v = car.forward_speed();
    assert!(v > 30.0, "speed after 9 s {v}");
    assert!(car.gear >= 3 || car.gear == 0, "gear {}", car.gear);
    assert!(
        ev.iter()
            .any(|e| matches!(e, VehicleEvent::GearShift { .. }))
    );
    // 100 -> 0 km/h-ish stop
    while car.forward_speed() > 25.0 {
        car.step_120hz(&VehicleInput::default(), &w);
    }
    let z0 = car.pos.z;
    let x0 = car.pos.x;
    drive(&mut car, &w, 5.0, |c| VehicleInput {
        brake: if c.forward_speed() > 0.3 { 1.0 } else { 0.0 },
        ..Default::default()
    });
    let dist = car.pos.z - z0;
    assert!(car.forward_speed().abs() < 0.5);
    assert!(
        dist > 18.0 && dist < 38.0,
        "braking distance from 25 m/s {dist}"
    );
    assert!((car.pos.x - x0).abs() < 0.5, "braked straight");
}

#[test]
fn steers_right_and_handbrake_drifts() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    drive(&mut car, &w, 4.0, |c| VehicleInput {
        throttle: if c.forward_speed() < 15.0 { 1.0 } else { 0.2 },
        ..Default::default()
    });
    let yaw0 = car.yaw();
    drive(&mut car, &w, 1.0, |_| VehicleInput {
        throttle: 0.3,
        steer: 1.0,
        ..Default::default()
    });
    assert!(
        car.yaw() < yaw0 - 0.3,
        "turned right (yaw decreases): {yaw0} -> {}",
        car.yaw()
    );
    assert!(car.vel.x < -1.0, "heading towards -X {:?}", car.vel);
    // handbrake turn at speed
    drive(&mut car, &w, 3.0, |c| VehicleInput {
        throttle: if c.forward_speed() < 20.0 { 1.0 } else { 0.4 },
        ..Default::default()
    });
    let mut max_slip = 0.0f32;
    let mut skid = 0.0f32;
    drive(&mut car, &w, 1.2, |c| {
        let v = c.vel;
        let f = c.forward();
        if v.length() > 3.0 {
            max_slip = max_slip.max(f.angle_between(v));
        }
        skid = skid.max(c.wheels[2].skid);
        VehicleInput {
            throttle: 0.5,
            steer: -1.0,
            handbrake: true,
            ..Default::default()
        }
    });
    assert!(max_slip > 0.25, "drift slip angle {max_slip}");
    assert!(skid > 0.3, "tyre smoke {skid}");
    assert!(car.up().y > 0.8, "stayed on its wheels");
}

#[test]
fn climbs_a_slope_and_holds_parked_on_it() {
    let w = TestWorld::with_ground(|_, z| 0.25 * z.max(0.0));
    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    drive(&mut car, &w, 8.0, |_| gas());
    assert!(
        car.pos.z > 40.0 && car.forward_speed() > 5.0,
        "{:?}",
        car.pos
    );
    let p = car.pos;
    car.occupied = false; // parked: handbrake + brake
    drive(&mut car, &w, 4.0, |_| VehicleInput::default());
    let p2 = car.pos;
    drive(&mut car, &w, 3.0, |_| VehicleInput::default());
    assert!(
        car.pos.distance(p2) < 0.1,
        "creeping {:?} -> {:?} (stopped from {p:?})",
        p2,
        car.pos
    );
}

#[test]
fn crash_at_20_mps_crushes_detaches_hood_and_shatters_windshield() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-10.0, 0.0, 30.0),
        max: Vec3::new(10.0, 6.0, 34.0),
    });
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    let ev = drive(&mut car, &w, 6.0, |c| VehicleInput {
        throttle: if c.forward_speed() < 20.0 && c.pos.z < 20.0 {
            1.0
        } else {
            0.0
        },
        ..Default::default()
    });
    let hit = ev.iter().find_map(|e| {
        if let VehicleEvent::Impact { impulse, .. } = e {
            Some(*impulse)
        } else {
            None
        }
    });
    assert!(hit.is_some(), "no impact");
    assert!(
        car.damage.detached(PartKind::Hood),
        "hood stayed on, zones {:?}",
        car.damage.zones
    );
    assert!(car.damage.detached(PartKind::BumperFront));
    assert_eq!(
        car.damage.glass[Pane::Windshield as usize],
        GlassState::Shattered
    );
    assert!(ev.iter().any(|e| matches!(
        e,
        VehicleEvent::PartDetached {
            part: PartKind::Hood,
            ..
        }
    )));
    assert!(ev.iter().any(|e| matches!(
        e,
        VehicleEvent::GlassShattered {
            pane: Pane::Windshield,
            ..
        }
    )));
    assert!(
        car.pos.z < 30.0 - car.spec.half_extents[2] + 0.3,
        "went through the wall {:?}",
        car.pos
    );
    assert!(
        car.forward_speed() < 3.0,
        "bounced off {}",
        car.forward_speed()
    );
    // the hood flew and came to rest on the ground
    let hood = car
        .debris
        .iter()
        .find(|d| d.body.part == PartKind::Hood)
        .expect("hood debris");
    assert!(
        hood.body.pos.y > -0.1 && hood.body.pos.y < 2.0,
        "hood at {:?}",
        hood.body.pos
    );
    // body mesh is deformed and finite
    let parts = car.render_parts();
    assert!(
        parts
            .iter()
            .all(|p| p.mesh.is_finite() && p.model.is_finite())
    );
    assert!(
        parts
            .iter()
            .any(|p| p.debris && p.id == PartId::Panel(PartKind::Hood))
    );
    assert!(
        !parts
            .iter()
            .any(|p| p.id == PartId::Glass(Pane::Windshield))
    );
    let fresh = mesh::build_parts(&car.spec, &Damage::default());
    let body_now = &parts.iter().find(|p| p.id == PartId::Body).unwrap().mesh;
    let body_new = &fresh.iter().find(|p| p.0 == PartId::Body).unwrap().3;
    assert!(
        body_now.bounds().1.z < body_new.bounds().1.z - 0.2,
        "nose crushed in {:?} vs {:?}, zones {:?}",
        body_now.bounds(),
        body_new.bounds(),
        car.damage.zones
    );
}

#[test]
fn released_hood_keeps_crumpled_geometry_and_its_open_pose() {
    let world = TestWorld::flat();
    let mut car = new_car(&world, VehicleArchetype::ApexGT);
    let spec = car.spec;
    let (center, _) = car.part_box(PartKind::Hood);
    let original = mesh::panel_mesh(PartKind::Hood, &spec, &car.damage, false).3;
    car.hinges[0] = Hinge {
        angle: 0.6,
        omega: 3.0,
        fatigue: 0.2,
    };

    let attached = car
        .render_parts()
        .into_iter()
        .find(|p| p.id == PartId::Panel(PartKind::Hood))
        .unwrap();
    let nose = Vec3::new(0.0, center.y, spec.half_extents[2]);
    assert!(attached.model.transform_point3(nose).y > (car.pos + car.rot * nose).y + 0.1);
    car.structural_hit(
        car.pos + car.rot * nose,
        -car.forward(),
        nose,
        Vec3::NEG_Z,
        31_000.0,
    );

    let debris = car
        .debris
        .iter()
        .find(|d| d.body.part == PartKind::Hood)
        .unwrap();
    let mesh = debris.meshes[0].3.clone();
    assert!(mesh.is_finite());
    assert!(mesh.bounds().1.z < original.bounds().1.z - 0.08);
    assert!(
        debris
            .body
            .rot
            .dot(car.rot * Quat::from_rotation_x(-0.6))
            .abs()
            > 0.999
    );
    let parts = car.render_parts();
    assert_eq!(
        parts
            .iter()
            .filter(|p| p.id == PartId::Panel(PartKind::Hood))
            .count(),
        1
    );
    assert!(
        parts
            .iter()
            .any(|p| p.id == PartId::Panel(PartKind::Hood) && p.debris)
    );
    assert!(
        !parts
            .iter()
            .any(|p| p.id == PartId::Glass(Pane::Windshield))
    );

    car.structural_hit(
        car.pos + car.rot * nose,
        -car.forward(),
        nose,
        Vec3::NEG_Z,
        24_000.0,
    );
    let hoods: Vec<_> = car
        .debris
        .iter()
        .filter(|d| d.body.part == PartKind::Hood)
        .collect();
    assert_eq!(hoods.len(), 1);
    assert!(Arc::ptr_eq(&hoods[0].meshes[0].3, &mesh));
}

#[test]
fn released_wheel_starts_at_live_hub_and_stops_supporting_the_car() {
    let world = TestWorld::flat();
    let mut car = new_car(&world, VehicleArchetype::ApexGT);
    let hub = car.wheels[0].hub + Vec3::Y * 0.18;
    car.wheels[0].hub = hub;
    car.wheels[0].steer = 0.4;
    car.wheels[0].spin = 1.2;
    car.wheels[0].omega = 37.0;
    car.wheels[0].contact = true;
    car.wheels[0].load = 3000.0;
    car.damage.parts[PartKind::WheelFL.index()] = Attach::Detached;
    let n = car.rot * Vec3::X;
    car.spawn_debris(PartKind::WheelFL, n, 30_000.0);

    let debris = &car.debris[0].body;
    let steer = car.rot * Quat::from_rotation_y(-0.4);
    let wheel_rot = steer * Quat::from_rotation_x(1.2);
    assert_eq!(debris.pos, hub);
    assert!(debris.rot.dot(wheel_rot).abs() > 0.999);
    assert!(debris.ang.dot(steer * Vec3::X) > 29.0);
    assert!(!car.wheels[0].attached && !car.wheels[0].contact);
    assert_eq!(car.wheels[0].load, 0.0);
    let parts = car.render_parts();
    assert_eq!(
        parts
            .iter()
            .filter(|p| p.id == PartId::Tyre(0) && p.debris)
            .count(),
        1
    );
    assert!(!parts.iter().any(|p| p.id == PartId::Tyre(0) && !p.debris));
}

#[test]
fn a_released_bumper_contacts_the_parent_chassis_instead_of_crossing_the_hood() {
    let half = Vec3::new(0.8, 0.38, 1.7);
    let mut bumper = damage::Debris::new(
        PartKind::BumperFront,
        Vec3::new(0.1, 0.05, 1.73),
        Quat::IDENTITY,
        Vec3::NEG_Z * 6.0,
        Vec3::new(0.65, 0.1, 0.09),
        0,
    );
    bumper.contact_chassis(Vec3::ZERO, Quat::IDENTITY, half, Vec3::ZERO);
    assert!(bumper.pos.z > 1.79, "{:?}", bumper.pos);
    assert!(bumper.vel.z > 0.0);
}

#[test]
fn t_bone_at_20_mps_tears_off_a_door_and_breaks_side_glass() {
    let w = TestWorld::flat();
    let mut victim = Vehicle::new(
        VehicleArchetype::ApexGT,
        Vec3::new(0.0, 0.0, 30.0),
        std::f32::consts::FRAC_PI_2,
        &w,
    );
    let mut bullet = new_car(&w, VehicleArchetype::VanguardMuscle);
    let mut ev_v = Vec::new();
    for _ in 0..(6.0 * 120.0) as usize {
        let sp = bullet.forward_speed();
        bullet.step_120hz(
            &VehicleInput {
                throttle: if sp < 20.0 && bullet.pos.z < 22.0 {
                    1.0
                } else {
                    0.0
                },
                ..Default::default()
            },
            &w,
        );
        victim.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut bullet, &mut victim);
        ev_v.extend_from_slice(victim.events());
    }
    // victim faces +X: its right side (-X local... facing +X, right is -Z) took the hit
    let door =
        victim.damage.detached(PartKind::DoorRight) || victim.damage.detached(PartKind::DoorLeft);
    assert!(door, "no door came off: zones {:?}", victim.damage.zones);
    assert!(
        victim.damage.glass[Pane::Right as usize] != GlassState::Intact
            || victim.damage.glass[Pane::Left as usize] != GlassState::Intact
    );
    assert!(
        victim.vel.length() > 0.0 || victim.pos.z > 30.5,
        "victim shoved"
    );
    assert!(
        bullet.damage.zones[1] > 0.2,
        "bullet front crushed {:?}",
        bullet.damage.zones
    );
}

#[test]
fn drives_across_a_bridge_over_a_river() {
    // a 6 m deep river channel crossed by a deck at y = 0
    let mut w = TestWorld::with_ground(|_, z| if (20.0..40.0).contains(&z) { -6.0 } else { 0.0 });
    w.decks.push(Deck {
        min: Vec2::new(-4.0, 18.0),
        max: Vec2::new(4.0, 42.0),
        y: 0.0,
    });
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    let mut min_y = f32::MAX;
    drive(&mut car, &w, 8.0, |c| {
        if (20.0..40.0).contains(&c.pos.z) {
            min_y = min_y.min(c.pos.y);
        }
        VehicleInput {
            throttle: if c.forward_speed() < 12.0 { 1.0 } else { 0.0 },
            steer: (c.pos.x * 0.5).clamp(-1.0, 1.0),
            ..Default::default()
        }
    });
    assert!(car.pos.z > 60.0, "crossed {:?}", car.pos);
    assert!(min_y > 0.3, "stayed on the deck (min y {min_y})");
}

#[test]
fn vehicle_is_deterministic() {
    let go = || {
        let w = TestWorld::with_ground(|x, z| 0.3 * (x * 0.05).sin() + 0.2 * (z * 0.07).cos());
        let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
        drive(&mut car, &w, 6.0, |c| VehicleInput {
            throttle: 1.0,
            steer: (c.time * 0.8).sin(),
            handbrake: c.time > 4.0,
            ..Default::default()
        });
        car.digest()
    };
    assert_eq!(go(), go());
}

// ---- surface response, contact patch, water, damage coupling (xtricky port)

fn slope_world(field: fn(f32, f32) -> crate::FieldState) -> TestWorld {
    let mut w = TestWorld::with_ground(|_, z| 0.48 * z);
    w.field = Some(field);
    w
}

fn parked_drift(w: &TestWorld) -> f32 {
    let mut car = Vehicle::new(
        VehicleArchetype::Outlander4x4,
        Vec3::new(0.0, 0.0, 10.0),
        0.0,
        w,
    );
    car.rot = bevy_math::Quat::from_rotation_x(-0.48f32.atan());
    car.occupied = false;
    drive(&mut car, w, 3.0, |_| VehicleInput::default());
    let p = car.pos;
    drive(&mut car, w, 3.0, |_| VehicleInput::default());
    car.pos.distance(p)
}

#[test]
fn dry_rock_holds_a_steep_slope_and_saturated_rock_slides() {
    let dry = parked_drift(&slope_world(|_, _| {
        crate::FieldState::of(crate::Material::Rock)
    }));
    let wet = parked_drift(&slope_world(|_, _| {
        crate::FieldState::of(crate::Material::Rock).wet(1.0)
    }));
    assert!(dry < 0.05, "dry rock creep {dry}");
    assert!(wet > 3.0, "saturated rock slide {wet}");
}

#[test]
fn stationary_car_carries_its_weight_on_multi_point_patches() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    drive(&mut car, &w, 2.0, |_| VehicleInput::default());
    for wh in &car.wheels {
        assert!(wh.contacts >= 3, "support points {}", wh.contacts);
    }
    let total: f32 = car.wheels.iter().map(|w| w.load).sum();
    assert!(
        (total / (car.spec.mass_kg * G) - 1.0).abs() < 0.05,
        "load {total}"
    );
}

#[test]
fn mud_costs_speed_and_sinks_the_tyres() {
    let run = |field: fn(f32, f32) -> crate::FieldState| {
        let mut w = TestWorld::flat();
        w.field = Some(field);
        let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
        drive(&mut car, &w, 6.0, |_| gas());
        (car.forward_speed(), car.wheels[2].sink)
    };
    let (v_soil, _) = run(|_, _| crate::FieldState::of(crate::Material::Soil));
    let (v_mud, sink) = run(|_, _| crate::FieldState {
        soft_depth: 0.3,
        ..crate::FieldState::of(crate::Material::Mud).wet(0.85)
    });
    assert!(v_mud < v_soil * 0.85, "mud {v_mud} vs soil {v_soil}");
    assert!(v_mud > 1.0, "still moves in mud {v_mud}");
    assert!(sink > 0.05, "tyre sink {sink}");
}

#[test]
fn ford_slows_the_car_current_pushes_it_downstream_and_it_exits() {
    use crate::testworld::Pool;
    // a 0.5 m deep ford between z 20..32 flowing towards +x at 1.5 m/s
    let mut w = TestWorld::with_ground(|_, z| if (20.0..32.0).contains(&z) { -0.5 } else { 0.0 });
    w.pools.push(Pool {
        min: Vec2::new(-50.0, 20.0),
        max: Vec2::new(50.0, 32.0),
        level: 0.0,
        flow: Vec2::new(1.5, 0.0),
    });
    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    let mut v_in = 0.0f32;
    let mut min_v = f32::MAX;
    let mut x_exit = None;
    drive(&mut car, &w, 14.0, |c| {
        if c.pos.z < 18.0 {
            v_in = c.forward_speed();
        } else if c.pos.z < 30.0 {
            min_v = min_v.min(c.forward_speed());
        }
        if c.pos.z > 34.0 && x_exit.is_none() {
            x_exit = Some(c.pos.x);
        }
        VehicleInput {
            throttle: if c.forward_speed() < 6.0 { 0.7 } else { 0.0 },
            ..Default::default()
        }
    });
    assert!(
        car.pos.z > 37.0,
        "exited the ford {:?} {:?}",
        car.pos,
        car.crawl
    );
    assert!(min_v < v_in * 0.9, "water slowed it: {v_in} -> {min_v}");
    // measured where it leaves the water: the exit kerb may yaw the car a
    // little and the 40 m run-out afterwards says nothing about the current
    assert!(
        x_exit.is_some_and(|x| x > 0.2),
        "pushed downstream {x_exit:?} {:?}",
        car.pos
    );
}

#[test]
fn crushed_front_left_corner_loses_travel_and_pulls_left() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    let p = car.spec.half_extents;
    car.damage.apply_impact(
        Vec3::new(p[0] * 0.9, 0.0, p[2]),
        Vec3::new(-0.5, 0.0, -1.0),
        30_000.0,
        &car.spec,
    );
    let pen = car.damage.penalties();
    assert!(
        pen.travel_scale[0] < 0.95 && pen.travel_scale[3] > 0.99,
        "{pen:?}"
    );
    assert!(pen.steer_bias < -0.01, "{pen:?}");
    assert_eq!(Damage::default().penalties().travel_scale, [1.0; 4]);
}

#[test]
fn climbs_a_rock_step_at_crawl_throttle() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, -1.0, 8.0),
        max: Vec3::new(5.0, 0.22, 30.0),
    });
    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    drive(&mut car, &w, 10.0, |c| VehicleInput {
        throttle: if c.forward_speed() < 1.5 { 0.6 } else { 0.0 },
        ..Default::default()
    });
    assert!(
        car.pos.z > 12.0 && car.wheels.iter().all(|w| w.contact_point.y > 0.15),
        "on the step {:?}",
        car.pos
    );
    assert!(car.up().y > 0.9);
}

// ---- engine fire, explosion, hinges, bullets

#[test]
fn burning_engine_explodes_into_a_wreck() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    car.engine_health = 140.0;
    let ev = drive(&mut car, &w, 8.0, |_| VehicleInput::default());
    assert!(car.wrecked && car.engine_health == 0.0);
    assert!(
        ev.iter()
            .any(|e| matches!(e, VehicleEvent::Exploded { .. }))
    );
    assert!(car.damage.detached(PartKind::Hood) && car.damage.detached(PartKind::DoorLeft));
    assert!(car.debris.len() >= 6);
    // a wreck does not drive
    let p = car.pos;
    drive(&mut car, &w, 4.0, |_| gas());
    assert!(car.pos.distance(p) < 2.0 && car.vel.length() < 0.5);
}

#[test]
fn bullets_into_the_engine_bay_set_it_smoking_then_burning() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    let nose = car.pos + car.forward() * (car.spec.half_extents[2] - 0.2);
    for _ in 0..12 {
        car.bullet_hit(nose, -car.forward(), 25.0);
    }
    assert!(car.smoke_level() > 0.0 && !car.burning);
    for _ in 0..12 {
        car.bullet_hit(nose, -car.forward(), 25.0);
    }
    drive(&mut car, &w, 0.1, |_| VehicleInput::default());
    assert!(car.burning, "health {}", car.engine_health);
}

#[test]
fn a_bullet_in_a_tyre_lets_the_air_out() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    let full = car.tyres[0].pressure_bar();
    let out = car.rot * Vec3::X;
    let tread = car.wheels[0].hub + car.forward() * (car.spec.wheel_radius_m - 0.03) + out * 0.05;
    car.bullet_hit(tread, -out, 25.0);
    assert_eq!(car.engine_health, new_car(&w, VehicleArchetype::ApexGT).engine_health);
    drive(&mut car, &w, 10.0, |_| VehicleInput::default());
    let half = car.tyres[0].pressure_bar();
    assert!(half < full - 0.5 && half > 0.6, "{full} then {half}");
    drive(&mut car, &w, 30.0, |_| VehicleInput::default());
    assert!(car.tyres[0].pressure_bar() < 0.1 && car.tyres[1].pressure_bar() > full - 0.1);
    assert!(car.wheels[0].hub.y < car.wheels[1].hub.y - 0.03, "it stands on its sidewall");
}

#[test]
fn a_kerb_taken_with_one_side_ruins_that_side_and_the_car_then_pulls() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(0.0, -1.0, 15.0), max: Vec3::new(8.0, 0.15, 60.0) });
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    car.vel = car.forward() * 17.0;
    let mut struck = 0;
    for _ in 0..240 {
        car.step_120hz(&VehicleInput::default(), &w);
        struck += car.events().iter().filter(|e| matches!(e, VehicleEvent::RimStrike { .. })).count();
    }
    let c = &car.corners;
    assert!(struck == 2 && c[0].bent_m > 0.005 && c[2].bent_m > 0.005, "{struck} {c:?}");
    assert!(car.tyres[0].burst && !car.tyres[1].burst && c[1].toe == 0.0 && c[0].toe < -0.005, "{c:?}");
}

#[test]
fn bent_door_swings_open_under_braking() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    car.damage.parts[PartKind::DoorLeft.index()] = Attach::Bent;
    drive(&mut car, &w, 4.0, |_| gas());
    let mut max_a = 0.0f32;
    drive(&mut car, &w, 2.0, |c| {
        max_a = max_a.max(c.hinge(PartKind::DoorLeft).map_or(0.0, |h| h.angle));
        VehicleInput {
            brake: 1.0,
            ..Default::default()
        }
    });
    assert!(max_a > 0.3, "door swing {max_a}");
}

#[test]
fn blast_throws_and_crushes_a_nearby_car() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    let z0 = car.damage.zones;
    car.blast(car.pos + Vec3::new(3.0, -0.3, 0.0), 1.0);
    assert!(car.vel.y > 2.0 && car.vel.x < -2.0, "{:?}", car.vel);
    assert!(car.damage.zones != z0 && car.engine_health < 900.0);
}

#[test]
fn tire_feedback_heats_only_when_tread_slips() {
    use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};

    let world = TestWorld::flat();
    let mut car = new_car(&world, VehicleArchetype::ApexGT);
    let palette = ResponsePalette::curated_default();
    let origin = FieldCellCoord { x: 0, y: 0, z: 0 };
    let sample = |car: &Vehicle| {
        let mut field = WorldField::new(1.0);
        field.set_cell(
            origin,
            WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -1.5),
        );
        car.apply_wheels_to_world_field(&mut field, &palette, SIM_DT)[0]
    };

    car.wheels[0].contact = true;
    car.wheels[0].contact_point = Vec3::new(0.3, 0.0, 0.3);
    car.wheels[0].load = 3000.0;
    car.vel = Vec3::Z * 12.0;
    car.wheels[0].omega = 12.0 / car.spec.wheel_radius_m;
    let rolling = sample(&car);
    assert!(rolling.applied && rolling.compaction_delta > 0.0);
    assert!(
        rolling.heat_delta_c < 1e-4,
        "freely rolling tread heated the snow: {rolling:?}"
    );

    car.vel.z = -12.0;
    car.wheels[0].omega = -car.wheels[0].omega;
    assert!(
        sample(&car).heat_delta_c < 1e-4,
        "reverse rolling generated heat"
    );

    car.wheels[0].omega = 0.0;
    let locked = sample(&car);
    assert!(locked.heat_delta_c > 1e-3 && locked.melted_liquid_delta > 0.0);
    assert!(locked.rut_delta_m > rolling.rut_delta_m);

    car.wheels[0].omega = -12.0 / car.spec.wheel_radius_m;
    car.vel.x = 4.0;
    assert!(
        sample(&car).heat_delta_c > 1e-3,
        "lateral tire scrub lost its heat"
    );
}

#[test]
fn causal_tire_heat_uses_solved_work_and_drops_unloaded_samples() {
    use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};

    let world = TestWorld::flat();
    let mut car = new_car(&world, VehicleArchetype::ApexGT);
    let mut field = WorldField::new(1.0);
    let palette = ResponsePalette::curated_default();
    let card = ResponseCardId::Granite;
    let mut dry = WorldFieldCell32::with_card(card, 18.0);
    dry.set_moisture(0.0);
    for x in -4..=4 {
        for z in -4..=4 {
            field.set_cell(FieldCellCoord { x, y: 0, z }, dry);
        }
    }
    let heat_capacity =
        (palette.get(card.as_u16()).gpu.thermo_hydro[0].max(500.0) * 0.9).clamp(600.0, 4200.0);

    // Start with moving tread and lateral scrub, then brake the rear wheels.
    let input = VehicleInput {
        handbrake: true,
        ..Default::default()
    };
    drive(&mut car, &world, 1.0, |_| VehicleInput::default());
    car.vel = Vec3::new(4.0, 0.0, 12.0);
    car.ang = Vec3::ZERO;
    for wheel in &mut car.wheels {
        wheel.omega = car.vel.z / car.spec.wheel_radius_m;
    }
    let feedback = car.step_120hz_causal(&input, &world, &mut field, &palette);
    let samples = *car.wheel_contact_telemetry();
    for (sample, feedback) in samples.into_iter().zip(feedback) {
        let sample = sample.expect("loaded tire");
        assert!(sample.tread_slip_velocity_mps.x > 3.0);
        assert!(sample.tire_force_n.x < 0.0);
        let work = (-sample.tire_force_n.dot(sample.tread_slip_velocity_mps) * SIM_DT).max(0.0);
        assert!(work > 1.0);
        assert!((sample.slip_work_j - work).abs() < 1e-5);
        assert!(feedback.applied);
        assert!(
            (feedback.heat_delta_c - work / heat_capacity).abs() < 2e-6,
            "{sample:?}: {feedback:?}"
        );
    }

    car.damage.parts[PartKind::WheelFL.index()] = Attach::Detached;
    let feedback = car.step_120hz_causal(&input, &world, &mut field, &palette);
    assert!(car.wheel_contact_telemetry()[0].is_none() && !feedback[0].applied);
    car.pos.y += 15.0;
    let feedback = car.step_120hz_causal(&input, &world, &mut field, &palette);
    assert!(car.wheel_contact_telemetry().iter().all(Option::is_none));
    assert!(feedback.iter().all(|patch| !patch.applied));
}

#[test]
fn causal_footprint_feedback_partitions_work_and_changes_the_next_contact() {
    use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};

    let world = TestWorld::flat();
    let palette = ResponsePalette::curated_default();
    let mut staged = new_car(&world, VehicleArchetype::ApexGT);
    drive(&mut staged, &world, 1.0, |_| VehicleInput::default());
    staged.vel = Vec3::new(4.0, 0.0, 14.0);
    staged.ang = Vec3::ZERO;
    for wheel in &mut staged.wheels {
        wheel.omega = staged.vel.z / staged.spec.wheel_radius_m;
    }
    let input = VehicleInput {
        handbrake: true,
        ..Default::default()
    };
    let run = |sampling, field: &mut WorldField| {
        let mut car = staged.clone();
        car.set_causal_footprint_sampling(sampling);
        let feedback = car.step_120hz_causal(&input, &world, field, &palette);
        (feedback, car)
    };
    let seed = |size, width: i32, cell| {
        let mut field = WorldField::new(size);
        for x in -width..=width {
            for z in -width..=width {
                field.set_cell(FieldCellCoord { x, y: 0, z }, cell);
            }
        }
        field
    };
    let card = ResponseCardId::Granite;
    let mut dry = WorldFieldCell32::with_card(card, 0.0);
    dry.set_moisture(0.0);
    let heat_capacity =
        (palette.get(card.as_u16()).gpu.thermo_hydro[0].max(500.0) * 0.9).clamp(600.0, 4200.0);

    let mut coarse_center = seed(5.0, 2, dry);
    let mut coarse_gaussian = coarse_center.clone();
    let mut coarse_uniform = coarse_center.clone();
    let (center_feedback, _) = run(CausalFootprintSampling::Center, &mut coarse_center);
    let (gaussian_feedback, _) = run(CausalFootprintSampling::Gaussian, &mut coarse_gaussian);
    let (uniform_feedback, _) = run(CausalFootprintSampling::Uniform, &mut coarse_uniform);
    // Several probes within one voxel must incur exactly one application per wheel.
    assert_eq!(center_feedback, gaussian_feedback);
    assert_eq!(center_feedback, uniform_feedback);
    assert_eq!(coarse_center, coarse_gaussian);
    assert_eq!(coarse_center, coarse_uniform);

    let mut field = seed(0.1, 22, dry);
    let mut replay = field.clone();
    let (feedback, car) = run(CausalFootprintSampling::Gaussian, &mut field);
    assert_eq!(
        feedback,
        run(CausalFootprintSampling::Gaussian, &mut replay).0
    );
    assert_eq!(field.digest_fnv1a(), replay.digest_fnv1a());
    for (sample, feedback) in car.wheel_contact_telemetry().iter().zip(feedback) {
        let sample = sample.expect("loaded tire");
        assert!((feedback.heat_delta_c - sample.slip_work_j / heat_capacity).abs() < 2e-6);
        for sign in [-1.0, 1.0] {
            let point = sample.contact_point + Vec3::X * (sign * car.spec.wheel_width_m * 0.4);
            let shoulder = field.get_cell(field.world_to_cell(point)).unwrap();
            assert!(shoulder.temperature_c() > 0.0, "heat missing at {point:?}");
        }
    }
    let solved_work_j: f32 = car
        .wheel_contact_telemetry()
        .iter()
        .flatten()
        .map(|sample| sample.slip_work_j)
        .sum();
    let stored_heat_j = field
        .chunks
        .values()
        .flat_map(|chunk| &chunk.cells)
        .map(|cell| cell.temperature_c())
        .sum::<f32>()
        * heat_capacity;
    assert!((stored_heat_j - solved_work_j).abs() < 0.002 * solved_work_j);

    let mut snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -0.5);
    snow.set_moisture(0.8);
    let mut field = seed(0.1, 22, snow);
    let (pass_one_feedback, before) = run(CausalFootprintSampling::Gaussian, &mut field);
    let (_, after) = run(CausalFootprintSampling::Gaussian, &mut field);
    let first = before.wheels[2].causal_response.unwrap();
    let second = after.wheels[2].causal_response.unwrap();
    assert!(pass_one_feedback[2].melted_liquid_delta > 0.0);
    assert!(second.temperature_c > first.temperature_c);
    assert!(second.liquid_fraction > first.liquid_fraction);
    assert_ne!(first.mu_static, second.mu_static);
}

#[test]
fn causal_footprint_blends_tire_shoulders_in_vehicle_space() {
    use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};

    let world = TestWorld::flat();
    let palette = ResponsePalette::curated_default();
    for (speed, yaw) in [
        (8.0, 0.0),
        (8.0, std::f32::consts::FRAC_PI_2),
        (18.0, 0.0),
        (18.0, std::f32::consts::FRAC_PI_2),
    ] {
        let mut car = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, yaw, &world);
        car.occupied = true;
        drive(&mut car, &world, 1.0, |_| VehicleInput::default());
        let mut field = WorldField::new(0.1);
        let hub = car.pos + car.rot * car.wheels[0].hub_rest;
        let center = field.cell_center(field.world_to_cell(hub));
        car.pos += Vec3::new(center.x - hub.x, 0.0, center.z - hub.z);
        let forward = car.forward();
        let side = Vec3::new(-forward.z, 0.0, forward.x);
        car.vel = forward * speed;
        for wheel in &mut car.wheels {
            wheel.omega = speed / car.spec.wheel_radius_m;
        }
        let dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0);
        let mut wet = dry;
        wet.set_moisture(0.9);
        wet.set_liquid_fraction(0.9);
        wet.set_water_depth_m(0.09);
        let center_cell = field.world_to_cell(Vec3::new(center.x, 0.0, center.z));
        for x in center_cell.x - 3..=center_cell.x + 3 {
            for z in center_cell.z - 3..=center_cell.z + 3 {
                let coord = FieldCellCoord { x, y: 0, z };
                let shoulder = (field.cell_center(coord) - center).dot(side) > 0.05;
                field.set_cell(coord, if shoulder { wet } else { dry });
            }
        }

        let run = |sampling, mut field: WorldField| {
            let mut car = car.clone();
            car.set_causal_footprint_sampling(sampling);
            let brake = VehicleInput {
                brake: 1.0,
                ..Default::default()
            };
            car.step_120hz_causal(&brake, &world, &mut field, &palette);
            let wheel = car.wheels[0];
            let contact = car.wheel_contact_telemetry()[0].expect("loaded front tire");
            (wheel, -contact.tire_force_n.dot(forward))
        };
        let (center_wheel, center_force) = run(CausalFootprintSampling::Center, field.clone());
        let (uniform_wheel, uniform_force) = run(CausalFootprintSampling::Uniform, field.clone());
        let (gaussian_wheel, gaussian_force) =
            run(CausalFootprintSampling::Gaussian, field.clone());
        assert_eq!(center_wheel.contact_point, uniform_wheel.contact_point);
        assert_eq!(center_wheel.contact_point, gaussian_wheel.contact_point);
        assert_eq!(center_wheel.contacts, uniform_wheel.contacts);
        assert_eq!(center_wheel.contacts, gaussian_wheel.contacts);
        assert_eq!(center_wheel.water, 0.0);
        assert!(uniform_wheel.water > gaussian_wheel.water && gaussian_wheel.water > 0.0);
        assert!(center_force > gaussian_force && gaussian_force > uniform_force);

        let mut sparse = WorldField::new(0.1);
        sparse.set_cell(center_cell, dry);
        let center_fallback = run(CausalFootprintSampling::Center, sparse.clone());
        assert_eq!(
            center_fallback,
            run(CausalFootprintSampling::Uniform, sparse.clone())
        );
        assert_eq!(
            center_fallback,
            run(CausalFootprintSampling::Gaussian, sparse)
        );
    }
}

#[test]
fn fast_causal_footprint_excludes_wet_terrain_below_the_deck_edge() {
    use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};

    let mut world = TestWorld::flat();
    world.decks.push(Deck {
        min: Vec2::splat(-10.0),
        max: Vec2::new(1.0, 10.0),
        y: 1.45,
    });
    let mut car = new_car(&world, VehicleArchetype::ApexGT);
    drive(&mut car, &world, 1.0, |_| VehicleInput::default());
    let hub = car.pos + car.rot * car.wheels[0].hub_rest;
    car.pos.x += 0.95 - hub.x;
    car.vel = Vec3::Z * 18.0;
    for wheel in &mut car.wheels {
        wheel.omega = 18.0 / car.spec.wheel_radius_m;
    }

    let palette = ResponsePalette::curated_default();
    let dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0);
    let mut wet = dry;
    wet.set_moisture(0.9);
    wet.set_liquid_fraction(0.9);
    wet.set_water_depth_m(0.20);
    let mut field = WorldField::new(0.1);
    let deck_y = field.world_to_cell(Vec3::Y * 1.45).y;
    for x in -15..=15 {
        for z in -20..=20 {
            field.set_cell(FieldCellCoord { x, y: deck_y, z }, dry);
            field.set_cell(FieldCellCoord { x, y: 0, z }, wet);
        }
    }
    let run = |sampling| {
        let mut car = car.clone();
        let mut field = field.clone();
        car.set_causal_footprint_sampling(sampling);
        let brake = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };
        car.step_120hz_causal(&brake, &world, &mut field, &palette);
        for x in -15..=15 {
            for z in -20..=20 {
                assert_eq!(field.get_cell(FieldCellCoord { x, y: 0, z }), Some(&wet));
            }
        }
        (car.wheels[0], car.wheel_contact_telemetry()[0].unwrap())
    };
    let baseline = run(CausalFootprintSampling::Center);
    let (wheel, _) = baseline;
    assert!(wheel.contact_point.x < 1.0 && wheel.contact_point.y > 1.4);
    assert!(wheel.contact_point.x + car.spec.wheel_width_m * 0.4 > 1.0);
    assert_eq!(wheel.water, 0.0);
    assert_eq!(run(CausalFootprintSampling::Uniform), baseline);
    assert_eq!(run(CausalFootprintSampling::Gaussian), baseline);
}

#[test]
fn causal_split_grip_braking_mirrors_contact_and_yaw() {
    use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};

    #[derive(Debug)]
    struct BrakingRun {
        first_mu: [f32; 4],
        first_hydro: [f32; 4],
        first_force: [f32; 4],
        first_heat: [f32; 4],
        yaw: f32,
        stop_distance: Option<f32>,
    }

    let run = |has_film: fn(i32) -> bool, measure_stop: bool| {
        let world = TestWorld::flat();
        let mut car = new_car(&world, VehicleArchetype::ApexGT);
        drive(&mut car, &world, 1.0, |_| VehicleInput::default());
        let start_speed = 25.0;
        car.vel = Vec3::Z * start_speed;
        car.ang = Vec3::ZERO;
        for wheel in &mut car.wheels {
            wheel.omega = start_speed / car.spec.wheel_radius_m;
        }

        let mut field = WorldField::new(1.0);
        let palette = ResponsePalette::curated_default();
        let mut dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0);
        dry.set_moisture(0.0);
        let mut wet = dry;
        wet.set_moisture(0.8);
        wet.set_liquid_fraction(0.8);
        wet.set_water_depth_m(0.05);
        for x in -14..14 {
            for z in -4..80 {
                field.set_cell(
                    FieldCellCoord { x, y: 0, z },
                    if has_film(x) { wet } else { dry },
                );
            }
        }
        let brake = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };
        let start = car.pos;
        let first_feedback = car.step_120hz_causal(&brake, &world, &mut field, &palette);
        let first_mu = car.wheels.map(|wheel| wheel.response.mu_static_long);
        let first_hydro = car.wheels.map(|wheel| {
            wheel
                .causal_response
                .expect("seeded road cell")
                .hydroplaning_factor
        });
        let first_force = car
            .wheel_contact_telemetry()
            .map(|contact| -contact.expect("loaded tire").tire_force_n.z);
        let first_heat = first_feedback.map(|patch| {
            assert!(patch.applied);
            patch.heat_delta_c
        });
        for _ in 1..24 {
            car.step_120hz_causal(&brake, &world, &mut field, &palette);
        }
        let yaw = car.yaw();
        let stop_distance = if measure_stop {
            // Stop measuring above the automatic reverse threshold.
            // 12 s window: wet tyres stay slick on the film (grime.tyre_wet), so the wet stop runs past 6 s
            for _ in 24..1440 {
                if car.vel.length() < 0.85 {
                    break;
                }
                car.step_120hz_causal(&brake, &world, &mut field, &palette);
            }
            (car.vel.length() < 0.85).then_some(car.pos.z - start.z)
        } else {
            None
        };
        BrakingRun {
            first_mu,
            first_hydro,
            first_force,
            first_heat,
            yaw,
            stop_distance,
        }
    };

    // +X is left in this rig. The film edge runs between the wheel tracks.
    let left_wet = run(|x| x >= 0, false);
    let right_wet = run(|x| x < 0, false);
    assert!(
        left_wet.yaw < 0.0 && right_wet.yaw > 0.0,
        "{left_wet:?} vs {right_wet:?}"
    );
    assert!(
        (left_wet.yaw + right_wet.yaw).abs() < 0.005,
        "{left_wet:?} vs {right_wet:?}"
    );
    for axle in [0, 2] {
        for (run, wet, dry) in [(&left_wet, axle, axle + 1), (&right_wet, axle + 1, axle)] {
            assert!(run.first_hydro[wet] > run.first_hydro[dry] + 0.25);
            assert!(run.first_mu[wet] + 0.1 < run.first_mu[dry]);
            assert!(run.first_force[wet] > 0.0 && run.first_force[wet] < run.first_force[dry]);
            assert!(run.first_heat[wet] > 0.0 && run.first_heat[wet] < run.first_heat[dry]);
        }
        assert!((left_wet.first_force[axle] - right_wet.first_force[axle + 1]).abs() < 1.0);
        assert!((left_wet.first_heat[axle] - right_wet.first_heat[axle + 1]).abs() < 1e-4);
    }
    let dry = run(|_| false, true);
    let full_film = run(|_| true, true);
    assert!(dry.yaw.abs() < 0.005 && full_film.yaw.abs() < 0.005);
    assert!(full_film.first_force[0] < dry.first_force[0]);
    let dry_distance = dry.stop_distance.expect("dry stop");
    let wet_distance = full_film.stop_distance.expect("full-film stop");
    // Net deceleration includes a separate water drag term, so tire grip alone cannot predict this distance.
    eprintln!(
        "split brake yaw (left/right film): {:+.4}/{:+.4} rad; full-lane stopping distance (dry/film): {dry_distance:.2}/{wet_distance:.2} m",
        left_wet.yaw, right_wet.yaw
    );
    assert!(
        wet_distance > dry_distance + 1.0,
        "standing film cut stopping distance"
    );
}

#[test]
fn vehicle_drives_on_world_field_carves_ruts_and_melts_frost() {
    use foreplay_core::causal_field::{
        FieldCellCoord, ResponseCardId, ResponsePalette, WorldField, WorldFieldCell32,
    };

    let w = TestWorld::flat();
    let palette = ResponsePalette::curated_default();
    let mut field = WorldField::new(1.0);

    // Strip along +Z:
    // z in -2..12: dry basalt (Granite)
    // z in 12..26: rain-wetted mud (MuddyLoam)
    // z in 26..44: frost/snow crust (PowderSnow @ -1.5 C)
    for x in -3..=3 {
        for z in -2..12 {
            field.set_cell(
                FieldCellCoord { x, y: 0, z },
                WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0),
            );
        }
        for z in 12..26 {
            field.set_cell(
                FieldCellCoord { x, y: 0, z },
                WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 14.0),
            );
        }
        for z in 26..44 {
            field.set_cell(
                FieldCellCoord { x, y: 0, z },
                WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -1.5),
            );
        }
    }

    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    let mut basalt_eval = None;
    let mut mud_eval = None;
    let mut basalt_speed = 0.0_f32;
    let mut mud_speed = f32::MAX;

    for _ in 0..(5.5 * 120.0) as usize {
        let inp = if car.pos.z > 28.0 && car.pos.z < 34.0 {
            // Wheelspin / handbrake slip across the frost zone to test friction melt
            VehicleInput {
                throttle: 1.0,
                handbrake: true,
                ..Default::default()
            }
        } else {
            gas()
        };
        car.step_120hz_causal(&inp, &w, &mut field, &palette);
        if car.pos.z < 10.0 {
            basalt_speed = basalt_speed.max(car.forward_speed());
            if basalt_eval.is_none() {
                basalt_eval = car.evaluate_wheel_causal(2, &field, &palette);
            }
        } else if (14.0..24.0).contains(&car.pos.z) {
            mud_speed = mud_speed.min(car.forward_speed());
            if mud_eval.is_none() {
                mud_eval = car.evaluate_wheel_causal(2, &field, &palette);
            }
        }
    }

    let b = basalt_eval.expect("basalt CausalSurfaceEvaluation");
    let m = mud_eval.expect("mud CausalSurfaceEvaluation");
    assert!(b.constitutive_weights[0] > 0.7);
    assert!(m.constitutive_weights[2] > b.constitutive_weights[2]);
    assert!(
        mud_speed < basalt_speed * 0.92,
        "basalt {basalt_speed} -> mud {mud_speed}"
    );

    // Verify mud cells along the track received real rutting & compaction
    let max_mud_rut = (13..25)
        .flat_map(|z| {
            [-1, 0, 1]
                .into_iter()
                .map(move |x| FieldCellCoord { x, y: 0, z })
        })
        .filter_map(|c| field.get_cell(c))
        .map(WorldFieldCell32::rut_depth_m)
        .fold(0.0_f32, f32::max);
    assert!(
        max_mud_rut > 0.02,
        "expected vehicle ruts in mud, got {max_mud_rut}"
    );

    // Verify frost/snow cells along the track warmed up & melted into liquid_fraction
    let max_snow_liq = (27..40)
        .flat_map(|z| {
            [-1, 0, 1]
                .into_iter()
                .map(move |x| FieldCellCoord { x, y: 0, z })
        })
        .filter_map(|c| field.get_cell(c))
        .map(WorldFieldCell32::liquid_fraction)
        .fold(0.0_f32, f32::max);
    let max_snow_temp = (27..40)
        .flat_map(|z| {
            [-1, 0, 1]
                .into_iter()
                .map(move |x| FieldCellCoord { x, y: 0, z })
        })
        .filter_map(|c| field.get_cell(c))
        .map(WorldFieldCell32::temperature_c)
        .fold(-50.0_f32, f32::max);
    assert!(
        max_snow_temp > -1.4,
        "expected friction heat on frost, got {max_snow_temp}"
    );
    assert!(
        max_snow_liq > 0.025,
        "expected friction melt into liquid_fraction, got {max_snow_liq}"
    );
}

// ---- crawler drivetrain

#[test]
fn low_range_governor_creeps_down_a_steep_slope() {
    let mut w = TestWorld::with_ground(|_, z| -0.35 * z);
    w.field = Some(|_, _| crate::FieldState::of(crate::Material::Rock));
    let mut car = Vehicle::new(VehicleArchetype::Outlander4x4, Vec3::ZERO, 0.0, &w);
    car.rot = bevy_math::Quat::from_rotation_x(0.35f32.atan());
    car.occupied = true;
    car.crawl.toggle_low();
    let mut top = 0.0f32;
    drive(&mut car, &w, 8.0, |c| {
        top = top.max(c.vel.length());
        VehicleInput {
            throttle: 0.15,
            ..Default::default()
        }
    });
    assert!(car.pos.z > 3.0, "crept down {:?}", car.pos);
    assert!(top < 1.6, "governor held the descent: {top}");
}

#[test]
fn locker_climbs_where_an_open_axle_spins_a_lifted_wheel() {
    // left wheels on slick wet rock, right wheels on dry rock: the open
    // axles only push as hard as the slick side allows
    let run = |lock: bool| {
        let mut w = TestWorld::with_ground(|_, z| 0.30 * z.max(0.0));
        w.field = Some(|x, _| {
            if x > 0.0 {
                crate::FieldState::of(crate::Material::Ice)
            } else {
                crate::FieldState::of(crate::Material::Rock)
            }
        });
        let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
        car.crawl.auto = false;
        car.crawl.low_range = lock;
        // the driver keeps it straight: the side that grips pulls the car round
        drive(&mut car, &w, 10.0, |c| VehicleInput {
            throttle: 0.8,
            steer: (2.0 * c.yaw() + 0.5 * c.pos.x).clamp(-1.0, 1.0),
            ..Default::default()
        });
        car.pos.z
    };
    let open = run(false);
    let locked = run(true);
    assert!(locked > open + 2.0, "locked {locked} vs open {open}");
}

#[test]
fn winch_drags_a_car_towards_its_anchor() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-0.3, -1.0, 18.0),
        max: Vec3::new(0.3, 4.0, 18.6),
    });
    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    drive(&mut car, &w, 1.0, |_| VehicleInput::default());
    assert!(car.toggle_winch(&w));
    let z0 = car.pos.z;
    drive(&mut car, &w, 12.0, |_| VehicleInput::default());
    assert!(car.pos.z > z0 + 1.5, "winched {z0} -> {}", car.pos.z);
}

#[test]
fn mud_coats_the_body() {
    let mut w = TestWorld::flat();
    w.field = Some(|_, _| crate::FieldState {
        soft_depth: 0.2,
        ..crate::FieldState::of(crate::Material::Mud).wet(0.9)
    });
    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    drive(&mut car, &w, 10.0, |_| gas());
    assert!(car.grime.mud > 0.2, "mud {}", car.grime.mud);
}

/// Peak vertical body acceleration and pitch rate while rolling up a step of
/// height `h` at `v` m/s (rear axle crossing included).
fn step_jolt(a: VehicleArchetype, h: f32, v: f32) -> (f32, f32, Vehicle) {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox {
        min: Vec3::new(-5.0, -1.0, 8.0),
        max: Vec3::new(5.0, h, 40.0),
    });
    let mut car = new_car(&w, a);
    drive(&mut car, &w, 1.0, |_| VehicleInput::default());
    let (mut acc, mut pitch) = (0.0f32, 0.0f32);
    let mut vy = car.vel.y;
    for _ in 0..(12.0 * 120.0) as usize {
        let sp = car.forward_speed();
        let i = VehicleInput {
            throttle: if sp < v { 0.8 } else { 0.0 },
            brake: if sp > v + 0.5 { 0.3 } else { 0.0 },
            ..Default::default()
        };
        car.step_120hz(&i, &w);
        if car.pos.z > 4.0 && car.pos.z < 16.0 {
            acc = acc.max(((car.vel.y - vy) * 120.0).abs());
            pitch = pitch.max(car.ang.x.abs());
        }
        vy = car.vel.y;
        if car.pos.z > 18.0 {
            break;
        }
    }
    (acc, pitch, car)
}

#[test]
fn rolls_over_a_step_up_to_the_wheel_radius_without_a_kick() {
    // before the edge-continuous contact + digressive damper + progressive
    // bump stop this peaked at 45-62 m/s2 (a 5-6 g kick on each axle)
    for a in VehicleArchetype::ALL {
        let r = new_car(&TestWorld::flat(), a).spec.wheel_radius_m;
        for (h, v) in [(0.9 * r, 1.5), (0.6 * r, 3.0)] {
            let (acc, pitch, car) = step_jolt(a, h, v);
            eprintln!(
                "{a:?} r={r} h={h:.2} v={v}: peak vert acc {acc:.1} m/s2, pitch rate {pitch:.2} rad/s, z {:.1}",
                car.pos.z
            );
            assert!(
                acc < 25.0,
                "{a:?} kicked over a {h:.2} m step: {acc:.1} m/s2"
            );
            assert!(car.up().y > 0.9);
        }
    }
    // the 0.4 m rock step on the crawler, both axles over it
    for v in [1.5, 3.0, 5.0] {
        let (acc, pitch, car) = step_jolt(VehicleArchetype::Outlander4x4, 0.4, v);
        eprintln!("Outlander 0.4 m at {v}: {acc:.1} m/s2 pitch {pitch:.2}");
        assert!(
            car.pos.z > 15.0 && acc < 25.0,
            "0.4 m step at {v} m/s: {acc:.1} m/s2, z {:.1}",
            car.pos.z
        );
    }
}

#[test]
fn a_burnout_smokes_heats_the_driven_tyres_and_in_the_end_bursts_one() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    let both = |_: &Vehicle| VehicleInput {
        throttle: 1.0,
        brake: 0.6,
        ..Default::default()
    };
    drive(&mut car, &w, 5.0, both);
    let turning = |c: &Vehicle, i: usize| c.wheels[i].omega * c.spec.wheel_radius_m;
    assert!(car.vel.length() < 1.0, "the front holds it: {:?}", car.vel);
    assert!(turning(&car, 2) > 10.0 && turning(&car, 0).abs() < 1.0);
    let (rear, front) = (&car.tyres[2], &car.tyres[0]);
    assert!(rear.smoke > 0.8 && front.smoke < 0.05);
    assert!(rear.tread_c > 100.0 && front.tread_c < 40.0, "{}", rear.tread_c);
    // greasy when it drives off, back again once it has cooled
    let size = car.tyre_size();
    let hot = rear.grip(&size, 1.0, 5.0, 0.0);
    assert!(hot < 0.95, "{hot}");
    let mut away = car.clone();
    drive(&mut away, &w, 40.0, |c| VehicleInput {
        throttle: if c.vel.length() < 15.0 { 0.3 } else { 0.0 },
        ..Default::default()
    });
    assert!(away.tyres[2].grip(&size, 1.0, 5.0, 0.0) > 0.98);
    assert_eq!(away.tyres[2].smoke.round(), 0.0);
    // nobody lifts
    car.tyres[2].tread_m = [0.0004; tyre::SECTORS];
    let ev = drive(&mut car, &w, 90.0, both);
    assert!(ev.iter().any(|e| matches!(e, VehicleEvent::TyreBurst { wheel: 2, .. })));
    assert!(car.tyres[2].pressure_bar() == 0.0);
    drive(&mut car, &w, 2.0, |_| VehicleInput::default());
    let up = car.up();
    assert!(car.rot.inverse().mul_vec3(Vec3::Y).length() > 0.99 && up.y < 0.9999, "it sits on the rim: {up:?}");
}

#[test]
fn locked_wheels_stop_later_and_grind_flat_spots_that_shake_the_car() {
    let w = TestWorld::flat();
    let stop = |abs: bool| {
        let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
        car.abs = abs;
        drive(&mut car, &w, 6.0, |_| gas());
        while car.vel.length() > 27.0 {
            car.step_120hz(&VehicleInput::default(), &w);
        }
        let z = car.pos.z;
        drive(&mut car, &w, 6.0, |c| VehicleInput {
            brake: if c.forward_speed() > 0.3 { 1.0 } else { 0.0 },
            ..Default::default()
        });
        (car.pos.z - z, car)
    };
    let ((with, a), (without, b)) = (stop(true), stop(false));
    assert!(with < without - 2.0, "{with} m, locked {without} m");
    let worst = |c: &Vehicle| c.tyres.iter().map(Tyre::flat_spot).fold(0.0, f32::max);
    assert!(worst(&a) < 0.0002, "{}", worst(&a));
    assert!((0.0003..0.003).contains(&worst(&b)), "{}", worst(&b));
    // and from then on it thumps along
    let shake = |mut c: Vehicle| {
        drive(&mut c, &w, 4.0, |c| VehicleInput {
            throttle: if c.vel.length() < 12.0 { 0.3 } else { 0.05 },
            ..Default::default()
        });
        let mut sum = 0.0;
        for _ in 0..240 {
            let v = c.vel.y;
            c.step_120hz(&VehicleInput { throttle: 0.05, ..Default::default() }, &w);
            sum += (c.vel.y - v).abs() * 120.0 / 240.0;
        }
        sum
    };
    let (smooth, rough) = (shake(a), shake(b));
    assert!(rough > 4.0 * smooth && rough > 0.03, "{smooth} {rough} m/s2");
}

#[test]
fn too_much_gas_in_a_bend_swings_the_tail_out() {
    let w = TestWorld::flat();
    let slide = |throttle: f32| {
        let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
        drive(&mut car, &w, 6.0, |c| VehicleInput {
            throttle: if c.forward_speed() < 10.0 { 0.8 } else { 0.1 },
            ..Default::default()
        });
        drive(&mut car, &w, 1.0, |_| VehicleInput { throttle: 0.1, steer: 0.6, ..Default::default() });
        drive(&mut car, &w, 1.2, |_| VehicleInput { throttle, steer: 0.6, ..Default::default() });
        car.forward().angle_between(car.vel).to_degrees()
    };
    let (gentle, floored) = (slide(0.1), slide(1.0));
    assert!(gentle < 8.0 && floored > gentle + 10.0, "{gentle} {floored}");
}

#[test]
fn ramp_10deg_ground_below_query_count() {
    use std::cell::Cell;

    struct CountingWorld<'a> {
        inner: &'a TestWorld,
        ground_calls: Cell<usize>,
    }
    impl WorldQuery for CountingWorld<'_> {
        fn height(&self, x: f32, z: f32) -> f32 {
            self.inner.height(x, z)
        }
        fn normal(&self, x: f32, z: f32) -> Vec3 {
            self.inner.normal(x, z)
        }
        fn blocked(&self, p: Vec3, r: f32) -> bool {
            self.inner.blocked(p, r)
        }
        fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
            self.inner.push_out(p, r)
        }
        fn surface(&self, x: f32, z: f32) -> Surface {
            self.inner.surface(x, z)
        }
        fn water(&self, x: f32, z: f32, t: f32) -> Option<crate::WaterSample> {
            self.inner.water(x, z, t)
        }
        fn ground_below(&self, p: Vec3) -> f32 {
            self.ground_calls.set(self.ground_calls.get() + 1);
            self.inner.ground_below(p)
        }
    }

    let w = TestWorld::with_ground(|_, z| z * 10.0_f32.to_radians().tan());
    for arch in [VehicleArchetype::Outlander4x4, VehicleArchetype::VanguardMuscle] {
        let mut car = new_car(&w, arch);
        drive(&mut car, &w, 0.5, |_| VehicleInput {
            throttle: 0.35,
            ..Default::default()
        });
        let spy = CountingWorld {
            inner: &w,
            ground_calls: Cell::new(0),
        };
        let ticks = 10;
        for _ in 0..ticks {
            car.step_120hz(
                &VehicleInput {
                    throttle: 0.35,
                    ..Default::default()
                },
                &spy,
            );
        }
        let per_tick = spy.ground_calls.get() as f64 / ticks as f64;
        let hubs: [f32; 4] = std::array::from_fn(|i| car.wheels[i].hub.y);
        eprintln!("[BENCH vehicle::ramp10] {arch:?}: ground_below/tick={per_tick:.1}, hubs={hubs:?}");
        match arch {
            VehicleArchetype::Outlander4x4 => {
                // Baseline before linearity guard was 625.0 ground_below/tick (>= 5x drop).
                assert!(per_tick <= 125.0, "expected >= 5x drop from 625.0, got {per_tick:.1}");
                let expected = [0.7378379_f32, 0.7378379, 0.23051757, 0.23051757];
                for (got, exp) in hubs.iter().zip(expected) {
                    assert!((got - exp).abs() < 1e-4, "wheel height drifted: got {got}, expected {exp}");
                }
            }
            VehicleArchetype::VanguardMuscle => {
                // Baseline before linearity guard was 449.0 ground_below/tick.
                assert!(per_tick <= 115.0, "expected >= 3.9x drop from 449.0, got {per_tick:.1}");
                let expected = [0.64650357_f32, 0.64650357, 0.12524173, 0.12524173];
                for (got, exp) in hubs.iter().zip(expected) {
                    assert!((got - exp).abs() < 1e-4, "wheel height drifted: got {got}, expected {exp}");
                }
            }
            VehicleArchetype::ApexGT => {}
        }
    }
}

#[test]
fn nan_vehicle_input_keeps_pose_intact_and_nan_rot_recovers() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    car.pos = Vec3::new(12.0, car.pos.y, 18.0);
    drive(&mut car, &w, 0.5, |_| VehicleInput::default());
    let pos0 = car.pos;
    let rot0 = car.rot;

    let bad = VehicleInput {
        throttle: f32::NAN,
        brake: f32::INFINITY,
        steer: f32::NEG_INFINITY,
        handbrake: false,
        boost: true,
    };
    for _ in 0..30 {
        car.step_120hz(&bad, &w);
    }
    assert!(car.pos.is_finite() && car.rot.is_finite() && car.vel.is_finite() && car.ang.is_finite());
    assert!(
        (car.pos - pos0).length() < 0.1,
        "NaN input must not teleport or corrupt pose: {pos0:?} -> {:?}",
        car.pos
    );
    assert!(car.rot.dot(rot0).abs() > 0.99, "orientation drifted: {:?}", car.rot);

    // Direct NaN quaternion corruption must be caught by !self.rot.is_finite() recovery.
    car.rot = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0);
    car.step_120hz(&VehicleInput::default(), &w);
    assert!(car.rot.is_finite() && car.pos.is_finite() && car.vel.is_finite() && car.ang.is_finite());
}

#[test]
fn two_step_stair_inside_single_interval_still_bisects() {
    use std::cell::Cell;

    struct StairWorld {
        z0: f32,
        span: f32,
        ground_calls: Cell<usize>,
    }
    impl WorldQuery for StairWorld {
        fn height(&self, _x: f32, z: f32) -> f32 {
            // Two equal 0.075 m steps inside [z0, z0 + span] so midpoint hits 0.075 == 0.5*(0 + 0.15).
            if z < self.z0 + 0.25 * self.span {
                0.0
            } else if z < self.z0 + 0.75 * self.span {
                0.075
            } else {
                0.15
            }
        }
        fn blocked(&self, _p: Vec3, _r: f32) -> bool {
            false
        }
        fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
            Vec2::ZERO
        }
        fn surface(&self, _x: f32, _z: f32) -> Surface {
            Surface::Asphalt
        }
        fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<crate::WaterSample> {
            None
        }
        fn ground_below(&self, p: Vec3) -> f32 {
            self.ground_calls.set(self.ground_calls.get() + 1);
            self.height(p.x, p.z)
        }
    }

    let flat = TestWorld::flat();
    let mut car = new_car(&flat, VehicleArchetype::VanguardMuscle);
    drive(&mut car, &flat, 0.25, |_| VehicleInput::default());
    // Place the 2-step stair squarely across front wheels' [u = 0.0, u = 0.4] interval.
    let r = car.spec.wheel_radius_m;
    let z0 = car.wheels[0].hub.z;
    let stair = StairWorld {
        z0,
        span: 0.4 * r,
        ground_calls: Cell::new(0),
    };
    car.step_120hz(&VehicleInput::default(), &stair);
    // Without bisection (base 84 wheel + 14 hull + 1 cam = 99, plus at most 2*3*1 midpoint = 105),
    // the 2 front wheels x 3 rows must trigger 6-step bisection (>= 125 ground_below calls).
    let calls = stair.ground_calls.get();
    assert!(
        calls >= 125,
        "2-step stair inside a single [u0, u] interval must trigger bisection, got only {calls} ground_below calls"
    );
}
