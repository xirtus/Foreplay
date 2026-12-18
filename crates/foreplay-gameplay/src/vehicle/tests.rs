use super::*;
use crate::testworld::{Deck, SolidBox, TestWorld};

fn drive(car: &mut Vehicle, w: &TestWorld, secs: f32, mut f: impl FnMut(&Vehicle) -> VehicleInput) -> Vec<VehicleEvent> {
    let mut ev = Vec::new();
    for _ in 0..(secs * 120.0) as usize {
        let i = f(car);
        car.step_120hz(&i, w);
        ev.extend_from_slice(car.events());
    }
    ev
}

fn gas() -> VehicleInput {
    VehicleInput { throttle: 1.0, ..Default::default() }
}

fn new_car(w: &TestWorld, a: VehicleArchetype) -> Vehicle {
    let mut c = Vehicle::new(a, Vec3::ZERO, 0.0, w);
    c.occupied = true;
    c
}

#[test]
fn settles_on_its_suspension() {
    let w = TestWorld::flat();
    for a in VehicleArchetype::ALL {
        let mut car = new_car(&w, a);
        let y0 = car.pos.y;
        drive(&mut car, &w, 3.0, |_| VehicleInput::default());
        assert!(car.vel.length() < 0.05, "{a:?} still moving {:?}", car.vel);
        assert!((car.pos.y - y0).abs() < 0.12, "{a:?} ride height {} vs {}", car.pos.y, y0);
        assert!(car.up().y > 0.999, "{a:?} level");
        let sag = car.spec.mass_kg * G * 0.25 / car.spec.suspension_stiffness;
        for wh in &car.wheels {
            assert!(wh.contact && (wh.compression - sag).abs() < 0.03, "{a:?} compression {} sag {sag}", wh.compression);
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
    assert!(ev.iter().any(|e| matches!(e, VehicleEvent::GearShift { .. })));
    // 100 -> 0 km/h-ish stop
    while car.forward_speed() > 25.0 {
        car.step_120hz(&VehicleInput::default(), &w);
    }
    let z0 = car.pos.z;
    let x0 = car.pos.x;
    drive(&mut car, &w, 5.0, |c| VehicleInput { brake: if c.forward_speed() > 0.3 { 1.0 } else { 0.0 }, ..Default::default() });
    let dist = car.pos.z - z0;
    assert!(car.forward_speed().abs() < 0.5);
    assert!(dist > 18.0 && dist < 38.0, "braking distance from 25 m/s {dist}");
    assert!((car.pos.x - x0).abs() < 0.5, "braked straight");
}

#[test]
fn steers_right_and_handbrake_drifts() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    drive(&mut car, &w, 4.0, |c| VehicleInput { throttle: if c.forward_speed() < 15.0 { 1.0 } else { 0.2 }, ..Default::default() });
    let yaw0 = car.yaw();
    drive(&mut car, &w, 1.0, |_| VehicleInput { throttle: 0.3, steer: 1.0, ..Default::default() });
    assert!(car.yaw() < yaw0 - 0.3, "turned right (yaw decreases): {yaw0} -> {}", car.yaw());
    assert!(car.vel.x < -1.0, "heading towards -X {:?}", car.vel);
    // handbrake turn at speed
    drive(&mut car, &w, 3.0, |c| VehicleInput { throttle: if c.forward_speed() < 20.0 { 1.0 } else { 0.4 }, ..Default::default() });
    let mut max_slip = 0.0f32;
    let mut skid = 0.0f32;
    drive(&mut car, &w, 1.2, |c| {
        let v = c.vel;
        let f = c.forward();
        if v.length() > 3.0 {
            max_slip = max_slip.max(f.angle_between(v));
        }
        skid = skid.max(c.wheels[2].skid);
        VehicleInput { throttle: 0.5, steer: -1.0, handbrake: true, ..Default::default() }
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
    assert!(car.pos.z > 40.0 && car.forward_speed() > 5.0, "{:?}", car.pos);
    let p = car.pos;
    car.occupied = false; // parked: handbrake + brake
    drive(&mut car, &w, 4.0, |_| VehicleInput::default());
    let p2 = car.pos;
    drive(&mut car, &w, 3.0, |_| VehicleInput::default());
    assert!(car.pos.distance(p2) < 0.1, "creeping {:?} -> {:?} (stopped from {p:?})", p2, car.pos);
}

#[test]
fn crash_at_20_mps_crushes_detaches_hood_and_shatters_windshield() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-10.0, 0.0, 30.0), max: Vec3::new(10.0, 6.0, 34.0) });
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    let ev = drive(&mut car, &w, 6.0, |c| VehicleInput { throttle: if c.forward_speed() < 20.0 && c.pos.z < 20.0 { 1.0 } else { 0.0 }, ..Default::default() });
    let hit = ev.iter().find_map(|e| if let VehicleEvent::Impact { impulse, .. } = e { Some(*impulse) } else { None });
    assert!(hit.is_some(), "no impact");
    assert!(car.damage.detached(PartKind::Hood), "hood stayed on, zones {:?}", car.damage.zones);
    assert!(car.damage.detached(PartKind::BumperFront));
    assert_eq!(car.damage.glass[Pane::Windshield as usize], GlassState::Shattered);
    assert!(ev.iter().any(|e| matches!(e, VehicleEvent::PartDetached { part: PartKind::Hood, .. })));
    assert!(ev.iter().any(|e| matches!(e, VehicleEvent::GlassShattered { pane: Pane::Windshield, .. })));
    assert!(car.pos.z < 30.0 - car.spec.half_extents[2] + 0.3, "went through the wall {:?}", car.pos);
    assert!(car.forward_speed() < 3.0, "bounced off {}", car.forward_speed());
    // the hood flew and came to rest on the ground
    let hood = car.debris.iter().find(|d| d.body.part == PartKind::Hood).expect("hood debris");
    assert!(hood.body.pos.y > -0.1 && hood.body.pos.y < 2.0, "hood at {:?}", hood.body.pos);
    // body mesh is deformed and finite
    let parts = car.render_parts();
    assert!(parts.iter().all(|p| p.mesh.is_finite() && p.model.is_finite()));
    assert!(parts.iter().any(|p| p.debris && p.id == PartId::Panel(PartKind::Hood)));
    assert!(!parts.iter().any(|p| p.id == PartId::Glass(Pane::Windshield)));
    let fresh = mesh::build_parts(&car.spec, &Damage::default());
    let body_now = &parts.iter().find(|p| p.id == PartId::Body).unwrap().mesh;
    let body_new = &fresh.iter().find(|p| p.0 == PartId::Body).unwrap().3;
    assert!(body_now.bounds().1.z < body_new.bounds().1.z - 0.2, "nose crushed in {:?} vs {:?}, zones {:?}", body_now.bounds(), body_new.bounds(), car.damage.zones);
}

#[test]
fn t_bone_at_20_mps_tears_off_a_door_and_breaks_side_glass() {
    let w = TestWorld::flat();
    let mut victim = Vehicle::new(VehicleArchetype::ApexGT, Vec3::new(0.0, 0.0, 30.0), std::f32::consts::FRAC_PI_2, &w);
    let mut bullet = new_car(&w, VehicleArchetype::VanguardMuscle);
    let mut ev_v = Vec::new();
    for _ in 0..(6.0 * 120.0) as usize {
        let sp = bullet.forward_speed();
        bullet.step_120hz(&VehicleInput { throttle: if sp < 20.0 && bullet.pos.z < 22.0 { 1.0 } else { 0.0 }, ..Default::default() }, &w);
        victim.step_120hz(&VehicleInput::default(), &w);
        collide_cars(&mut bullet, &mut victim);
        ev_v.extend_from_slice(victim.events());
    }
    // victim faces +X: its right side (-X local... facing +X, right is -Z) took the hit
    let door = victim.damage.detached(PartKind::DoorRight) || victim.damage.detached(PartKind::DoorLeft);
    assert!(door, "no door came off: zones {:?}", victim.damage.zones);
    assert!(victim.damage.glass[Pane::Right as usize] != GlassState::Intact || victim.damage.glass[Pane::Left as usize] != GlassState::Intact);
    assert!(victim.vel.length() > 0.0 || victim.pos.z > 30.5, "victim shoved");
    assert!(bullet.damage.zones[1] > 0.2, "bullet front crushed {:?}", bullet.damage.zones);
}

#[test]
fn drives_across_a_bridge_over_a_river() {
    // a 6 m deep river channel crossed by a deck at y = 0
    let mut w = TestWorld::with_ground(|_, z| if (20.0..40.0).contains(&z) { -6.0 } else { 0.0 });
    w.decks.push(Deck { min: Vec2::new(-4.0, 18.0), max: Vec2::new(4.0, 42.0), y: 0.0 });
    let mut car = new_car(&w, VehicleArchetype::ApexGT);
    let mut min_y = f32::MAX;
    drive(&mut car, &w, 8.0, |c| {
        if (20.0..40.0).contains(&c.pos.z) {
            min_y = min_y.min(c.pos.y);
        }
        VehicleInput { throttle: if c.forward_speed() < 12.0 { 1.0 } else { 0.0 }, steer: (c.pos.x * 0.5).clamp(-1.0, 1.0), ..Default::default() }
    });
    assert!(car.pos.z > 60.0, "crossed {:?}", car.pos);
    assert!(min_y > 0.3, "stayed on the deck (min y {min_y})");
}

#[test]
fn vehicle_is_deterministic() {
    let go = || {
        let w = TestWorld::with_ground(|x, z| 0.3 * (x * 0.05).sin() + 0.2 * (z * 0.07).cos());
        let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
        drive(&mut car, &w, 6.0, |c| VehicleInput { throttle: 1.0, steer: (c.time * 0.8).sin(), handbrake: c.time > 4.0, ..Default::default() });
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
    let mut car = Vehicle::new(VehicleArchetype::Outlander4x4, Vec3::new(0.0, 0.0, 10.0), 0.0, w);
    car.rot = bevy_math::Quat::from_rotation_x(-0.48f32.atan());
    car.occupied = false;
    drive(&mut car, w, 3.0, |_| VehicleInput::default());
    let p = car.pos;
    drive(&mut car, w, 3.0, |_| VehicleInput::default());
    car.pos.distance(p)
}

#[test]
fn dry_rock_holds_a_steep_slope_and_saturated_rock_slides() {
    let dry = parked_drift(&slope_world(|_, _| crate::FieldState::of(crate::Material::Rock)));
    let wet = parked_drift(&slope_world(|_, _| crate::FieldState::of(crate::Material::Rock).wet(1.0)));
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
    assert!((total / (car.spec.mass_kg * G) - 1.0).abs() < 0.05, "load {total}");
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
    let (v_mud, sink) = run(|_, _| crate::FieldState { soft_depth: 0.3, ..crate::FieldState::of(crate::Material::Mud).wet(0.85) });
    assert!(v_mud < v_soil * 0.85, "mud {v_mud} vs soil {v_soil}");
    assert!(v_mud > 1.0, "still moves in mud {v_mud}");
    assert!(sink > 0.05, "tyre sink {sink}");
}

#[test]
fn ford_slows_the_car_current_pushes_it_downstream_and_it_exits() {
    use crate::testworld::Pool;
    // a 0.5 m deep ford between z 20..32 flowing towards +x at 1.5 m/s
    let mut w = TestWorld::with_ground(|_, z| if (20.0..32.0).contains(&z) { -0.5 } else { 0.0 });
    w.pools.push(Pool { min: Vec2::new(-50.0, 20.0), max: Vec2::new(50.0, 32.0), level: 0.0, flow: Vec2::new(1.5, 0.0) });
    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    let mut v_in = 0.0f32;
    let mut min_v = f32::MAX;
    drive(&mut car, &w, 14.0, |c| {
        if c.pos.z < 18.0 {
            v_in = c.forward_speed();
        } else if c.pos.z < 30.0 {
            min_v = min_v.min(c.forward_speed());
        }
        VehicleInput { throttle: if c.forward_speed() < 6.0 { 0.7 } else { 0.0 }, ..Default::default() }
    });
    assert!(car.pos.z > 40.0, "exited the ford {:?}", car.pos);
    assert!(min_v < v_in * 0.9, "water slowed it: {v_in} -> {min_v}");
    assert!(car.pos.x > 0.3, "pushed downstream {:?}", car.pos);
}

#[test]
fn crushed_front_left_corner_loses_travel_and_pulls_left() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    let p = car.spec.half_extents;
    car.damage.apply_impact(Vec3::new(p[0] * 0.9, 0.0, p[2]), Vec3::new(-0.5, 0.0, -1.0), 30_000.0, &car.spec);
    let pen = car.damage.penalties();
    assert!(pen.travel_scale[0] < 0.95 && pen.travel_scale[3] > 0.99, "{pen:?}");
    assert!(pen.steer_bias < -0.01, "{pen:?}");
    assert_eq!(Damage::default().penalties().travel_scale, [1.0; 4]);
}

#[test]
fn climbs_a_rock_step_at_crawl_throttle() {
    let mut w = TestWorld::flat();
    w.boxes.push(SolidBox { min: Vec3::new(-5.0, -1.0, 8.0), max: Vec3::new(5.0, 0.22, 30.0) });
    let mut car = new_car(&w, VehicleArchetype::Outlander4x4);
    drive(&mut car, &w, 10.0, |c| VehicleInput { throttle: if c.forward_speed() < 1.5 { 0.6 } else { 0.0 }, ..Default::default() });
    assert!(car.pos.z > 12.0 && car.wheels.iter().all(|w| w.contact_point.y > 0.15), "on the step {:?}", car.pos);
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
    assert!(ev.iter().any(|e| matches!(e, VehicleEvent::Exploded { .. })));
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
fn bent_door_swings_open_under_braking() {
    let w = TestWorld::flat();
    let mut car = new_car(&w, VehicleArchetype::VanguardMuscle);
    car.damage.parts[PartKind::DoorLeft.index()] = Attach::Bent;
    drive(&mut car, &w, 4.0, |_| gas());
    let mut max_a = 0.0f32;
    drive(&mut car, &w, 2.0, |c| {
        max_a = max_a.max(c.hinge(PartKind::DoorLeft).map_or(0.0, |h| h.angle));
        VehicleInput { brake: 1.0, ..Default::default() }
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
fn vehicle_drives_on_world_field_carves_ruts_and_melts_frost() {
    use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, ResponsePalette, WorldField, WorldFieldCell32};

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
            VehicleInput { throttle: 1.0, handbrake: true, ..Default::default() }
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
    assert!(mud_speed < basalt_speed * 0.92, "basalt {basalt_speed} -> mud {mud_speed}");

    // Verify mud cells along the track received real rutting & compaction
    let max_mud_rut = (13..25)
        .flat_map(|z| [-1, 0, 1].into_iter().map(move |x| FieldCellCoord { x, y: 0, z }))
        .filter_map(|c| field.get_cell(c))
        .map(WorldFieldCell32::rut_depth_m)
        .fold(0.0_f32, f32::max);
    assert!(max_mud_rut > 0.02, "expected vehicle ruts in mud, got {max_mud_rut}");

    // Verify frost/snow cells along the track warmed up & melted into liquid_fraction
    let max_snow_liq = (27..40)
        .flat_map(|z| [-1, 0, 1].into_iter().map(move |x| FieldCellCoord { x, y: 0, z }))
        .filter_map(|c| field.get_cell(c))
        .map(WorldFieldCell32::liquid_fraction)
        .fold(0.0_f32, f32::max);
    let max_snow_temp = (27..40)
        .flat_map(|z| [-1, 0, 1].into_iter().map(move |x| FieldCellCoord { x, y: 0, z }))
        .filter_map(|c| field.get_cell(c))
        .map(WorldFieldCell32::temperature_c)
        .fold(-50.0_f32, f32::max);
    assert!(max_snow_temp > -1.4, "expected friction heat on frost, got {max_snow_temp}");
    assert!(max_snow_liq > 0.025, "expected friction melt into liquid_fraction, got {max_snow_liq}");
}
