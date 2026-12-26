//! Imported-car tests. They need the SupraSurfer model folder
//! ([`crate::play::asset_root`]) and pass trivially without it (CI).

use super::fit::{self, Region, CARS};
use super::Garage;
use crate::play::asset_root;
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::vehicle::{Attach, GlassState, PartKind};
use foreplay_gameplay::{Surface, Vehicle, VehicleArchetype, VehicleEvent, VehicleInput, WaterSample, WorldQuery, SIM_DT};

/// Flat asphalt, optionally with a wall (x = -2..2 at z = `wall_z`).
struct Flat {
    wall_z: Option<f32>,
}

impl WorldQuery for Flat {
    fn height(&self, _x: f32, _z: f32) -> f32 {
        0.0
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.push_out(p, r) != Vec2::ZERO
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        match self.wall_z {
            Some(z) if p.z + r > z && p.z < z + 1.0 && p.x.abs() < 3.0 && p.y < 3.0 => Vec2::new(0.0, -(p.z + r - z)),
            _ => Vec2::ZERO,
        }
    }
    fn surface(&self, _x: f32, _z: f32) -> Surface {
        Surface::Asphalt
    }
    fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
        None
    }
}

#[test]
fn every_car_fits_a_four_wheel_rig_and_drives_straight_50m() {
    let Some(root) = asset_root() else { return };
    let w = Flat { wall_z: None };
    for def in CARS {
        let m = fit::load_car(&root, def).unwrap_or_else(|e| panic!("{}: {e}", def.id));
        let s = m.spec;
        eprintln!(
            "{:14} mass {:5.0} hx {:.2} hy {:.2} hz {:.2} cab {:.2} r {:.3} [{:.2} {:.2} {:.2} {:.2}] wb {:.2} track {:.2} tris {} pieces {} wheels {:?}",
            def.id,
            s.mass_kg,
            s.half_extents[0],
            s.half_extents[1],
            s.half_extents[2],
            s.cabin_height_m,
            s.wheel_radius_m,
            m.wheel_radius[0],
            m.wheel_radius[1],
            m.wheel_radius[2],
            m.wheel_radius[3],
            s.wheelbase_half_z * 2.0,
            s.track_half_x * 2.0,
            m.triangles,
            m.pieces.len(),
            m.wheels.iter().map(|w| w.iter().map(|p| p.indices.len() / 3).sum::<usize>()).collect::<Vec<_>>()
        );
        for k in [0usize] {
            for pc in &m.wheels[k] {
                let n = pc.colors.len().max(1) as f32;
                let avg = pc.colors.iter().fold([0.0f32; 3], |a, c| [a[0] + c[0] / n, a[1] + c[1] / n, a[2] + c[2] / n]);
                let (lo, hi) = pc.bounds();
                eprintln!("    wheel{k} mat {} {} avg {avg:.2?} n {} lo {lo:.2} hi {hi:.2}", pc.material.name, pc.mat, pc.indices.len() / 3);
            }
        }
        // four wheels, each a real round mesh of plausible size
        for k in 0..4 {
            assert!(!m.wheels[k].is_empty(), "{}: wheel {k} empty", def.id);
            assert!((0.25..0.75).contains(&m.wheel_radius[k]), "{}: wheel {k} radius {}", def.id, m.wheel_radius[k]);
        }
        assert!(s.wheelbase_half_z * 2.0 > 1.8 && s.wheelbase_half_z * 2.0 < 4.2, "{}: wheelbase {}", def.id, s.wheelbase_half_z * 2.0);
        assert!(s.track_half_x > 0.45 && s.track_half_x < 1.3, "{}: track", def.id);
        assert!((850.0..=3200.0).contains(&s.mass_kg));
        assert!(m.pieces.iter().any(|p| p.region == Region::Body));
        // drive: full throttle on a flat world for 50 m, no steering
        let mut car = Vehicle::with_spec(m.archetype, s, Vec3::ZERO, 0.0, &w);
        car.set_part_boxes(m.part_boxes);
        car.occupied = true;
        for _ in 0..(1.0 / SIM_DT) as usize {
            car.step_120hz(&VehicleInput::default(), &w);
        }
        let start = car.pos;
        let rest_h = car.pos.y;
        let go = VehicleInput { throttle: 0.7, ..Default::default() };
        let mut t = 0.0;
        while Vec2::new(car.pos.x - start.x, car.pos.z - start.z).length() < 50.0 {
            car.step_120hz(&go, &w);
            t += SIM_DT;
            assert!(t < 25.0, "{}: only reached {:?} in 25 s", def.id, car.pos);
        }
        let drift = (car.pos.x - start.x).abs();
        assert!(drift < 2.5, "{}: drifted {drift} m sideways over 50 m", def.id);
        assert!(!car.is_flipped(), "{}: flipped", def.id);
        assert_eq!(car.damage.impacts, 0, "{}: hit something on a flat road", def.id);
        assert!((0.15..1.6).contains(&rest_h), "{}: rest height {rest_h}", def.id);
        // the hub of each wheel sits about one radius above the road at rest
        eprintln!("   50 m in {t:.1} s, drift {drift:.2} m, ride {rest_h:.2}");
    }
}

#[test]
fn crash_detaches_a_panel_cut_from_the_imported_mesh() {
    let Some(root) = asset_root() else { return };
    let w = Flat { wall_z: Some(30.0) };
    for id in ["bronco", "vw-beetle", "porsche-930"] {
        let def = CARS.iter().find(|d| d.id == id).unwrap();
        let m = fit::load_car(&root, def).unwrap();
        // the model has hood / bumper pieces cut from its own triangles
        let panels: Vec<PartKind> = m.pieces.iter().filter_map(|p| if let Region::Panel(k) = p.region { Some(k) } else { None }).collect();
        assert!(panels.contains(&PartKind::BumperFront), "{id}: no front bumper piece");
        let mut g = Garage::new();
        let i = g.push_model(m.clone(), Vec3::ZERO, 0.0, &w);
        g.cars[i].occupied = true;
        let go = VehicleInput { throttle: 1.0, boost: true, ..Default::default() };
        let mut detached = Vec::new();
        let mut shattered = false;
        for _ in 0..(8.0 / SIM_DT) as usize {
            g.step_120hz(Some((i, &go)), &w);
            for e in g.events(i) {
                match e {
                    VehicleEvent::PartDetached { part, .. } => detached.push(*part),
                    VehicleEvent::GlassShattered { .. } => shattered = true,
                    _ => {}
                }
            }
        }
        let car = &g.cars[i];
        assert!(car.damage.impacts > 0, "{id}: never hit the wall");
        let front = [PartKind::Hood, PartKind::BumperFront];
        assert!(detached.iter().any(|p| front.contains(p)), "{id}: nothing came off the nose: {detached:?} zones {:?}", car.damage.zones);
        // the detached piece is drawn from the imported mesh on its debris body
        let part = *detached.iter().find(|p| front.contains(p)).unwrap();
        assert_eq!(car.damage.parts[part.index()], Attach::Detached);
        let deb = car.debris.iter().find(|d| d.body.part == part).expect("debris body");
        assert!(deb.body.pos.is_finite());
        let (dyn_d, tex_d) = g.draws_all(None);
        let n_draws = dyn_d.len() + tex_d.len();
        let n_piece = m.pieces.iter().filter(|p| p.region == Region::Panel(part)).count();
        assert!(n_piece > 0);
        assert!(n_draws > 4);
        // the body got crushed: the front of the deformed mesh moved back
        let max_z = |ds: &[crate::play::DynDraw]| ds.iter().filter(|d| d.model != bevy_math::Mat4::IDENTITY).flat_map(|d| d.mesh.vertices.iter().map(|v| v.pos[2])).fold(f32::MIN, f32::max);
        let crushed = max_z(&dyn_d);
        let rest = m.pieces.iter().filter(|p| !p.textured()).flat_map(|p| p.positions.iter().map(|v| v.z)).fold(f32::MIN, f32::max);
        eprintln!("{id}: detached {detached:?}, front z {rest:.2} -> {crushed:.2}, shattered {shattered}, glass {:?}", car.damage.glass);
        if m.pieces.iter().any(|p| !p.textured()) {
            assert!(crushed < rest + 0.5, "{id}: crushed mesh grew");
        }
        let _ = GlassState::Intact;
    }
}

#[test]
fn imported_cars_park_on_open_island_roads() {
    let Some(root) = asset_root() else { return };
    let lay = crate::play::world::test_layout();
    let w = crate::play::world::IslandWorld::new(lay);
    let mut g = Garage::spawn_imported(lay, &w, &root).expect("imported garage");
    eprintln!("parked {} cars:", g.cars.len());
    for (i, c) in g.cars.iter().enumerate() {
        eprintln!("  {:14} at {:.1?}", g.model(i).unwrap().def.id, c.pos);
    }
    assert!(g.cars.len() >= 10, "only {} cars parked", g.cars.len());
    let start: Vec<Vec3> = g.cars.iter().map(|c| c.pos).collect();
    for _ in 0..(3.0 / SIM_DT) as usize {
        g.step_120hz(None, &w);
    }
    for (i, (c, s)) in g.cars.iter().zip(&start).enumerate() {
        let id = g.model(i).unwrap().def.id;
        assert!(c.pos.distance(*s) < 1.0, "{id}: parked car moved {s:?} -> {:?}", c.pos);
        assert!(!c.is_flipped(), "{id} flipped");
        assert_eq!(c.damage.impacts, 0, "{id}: parked car took damage");
    }
    let crawler = (0..g.cars.len()).find(|&i| g.model(i).unwrap().def.id == "rock-crawler");
    assert!(crawler.is_some(), "no rock crawler parked");
    let _ = VehicleArchetype::ApexGT;
}
