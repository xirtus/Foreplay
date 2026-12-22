// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::{Build, Crack, Layer, Net, Road};
use std::collections::BTreeMap;
use std::sync::OnceLock;

fn mud(shrink: f32) -> crate::Broken {
    Net { from: [0.0, 0.0], size: [1.0, 1.0], pitch: 0.02, reach: 0.05, seed: 3, steps: 6, shortest: 6 }
        .fracture(|_, _| Layer { shrink: [shrink; 2], strength: 0.5 })
}
fn country() -> &'static Road {
    static R: OnceLock<Road> = OnceLock::new();
    R.get_or_init(|| Road::new(Build::country(4)))
}
fn dirt() -> &'static Road {
    static R: OnceLock<Road> = OnceLock::new();
    R.get_or_init(|| Road::new(Build::dirt(4)))
}

#[test]
fn a_layer_that_barely_shrinks_does_not_crack() {
    let b = mud(0.2);
    assert!(b.cracks.is_empty());
    assert_eq!(b.pieces.len(), 1);
}

#[test]
fn drying_mud_breaks_into_closed_plates_and_the_same_way_every_time() {
    let b = mud(1.6);
    let plates = b.pieces.iter().filter(|p| p[2] > 0.002).count();
    assert!(plates > 10, "{plates} plates");
    let area: f32 = b.pieces.iter().map(|p| p[2]).sum();
    assert!((area - 1.0).abs() < 0.1, "plates cover {area} m2 of 1");
    assert_eq!(b.cracks, mud(1.6).cracks);
}

#[test]
fn a_crack_runs_instead_of_leaving_ticks() {
    // pulled along z only: cracks must cross the strip from side to side
    let b = Net { from: [0.0, 0.0], size: [2.0, 6.0], pitch: 0.06, reach: 0.8, seed: 5, steps: 8, shortest: 6 }
        .fracture(|_, _| Layer { shrink: [0.0, 1.0], strength: 0.6 });
    let mut span: BTreeMap<u32, [f32; 2]> = BTreeMap::new();
    for c in &b.cracks {
        let s = span.entry(c.line).or_insert([f32::MAX, f32::MIN]);
        *s = [s[0].min(c.a[0]), s[1].max(c.a[0])];
    }
    let across = span.values().filter(|s| s[1] - s[0] > 1.7).count();
    assert!(across >= 2, "{across} cracks run right across");
}

#[test]
fn cold_cracks_cross_an_old_road_and_wheels_break_its_tracks() {
    let r = country();
    let length = |c: &Crack| ((c.b[0] - c.a[0]).powi(2) + (c.b[1] - c.a[1]).powi(2)).sqrt();
    let near = |x0: f32, x1: f32| r.cracks.iter().filter(|(c, _)| c.a[0].abs() > x0 && c.a[0].abs() < x1).map(|(c, _)| length(c)).sum::<f32>() / (x1 - x0);
    // outer wheel track against the strip between the tracks
    assert!(near(2.3, 2.6) > 3.0 * near(1.5, 1.8), "{} {}", near(2.3, 2.6), near(1.5, 1.8));
    let widest = r.cracks.iter().map(|(c, _)| c.open[0]).fold(0.0, f32::max);
    assert!(widest > 0.003 && widest < 0.03, "widest crack {widest} m");
}

#[test]
fn rain_stands_in_low_places_and_makes_them_slippery() {
    let mut wet = dirt().clone();
    wet.rain(0.05);
    let deep = wet.cells.iter().filter(|c| c.water > 0.005).count();
    assert!(deep > 500 && deep < wet.cells.len() / 4, "{deep} cells under water");
    let mut wet = country().clone();
    wet.rain(0.012);
    let (x, z) = (1.6, 12.0);
    let (a, b) = (country().contact(x, z, 25.0), wet.contact(x, z, 25.0));
    assert!(b.grip < a.grip && b.grip > 0.05, "dry {} wet {}", a.grip, b.grip);
    assert!(dirt().contact(0.5, z, 25.0).grip < a.grip);
}

#[test]
fn the_shader_is_valid_and_agrees_on_sizes() {
    let src = [
        foreplay_wetness::WET_LOOK_WGSL,
        foreplay_soil::PIECE_LOOK_WGSL,
        crate::ROAD_STONE_WGSL,
        crate::ROAD_SURFACE_WGSL,
        crate::ROAD_LIGHT_WGSL,
    ]
    .join("\n");
    let module = match naga::front::wgsl::parse_str(&src) {
        Ok(m) => m,
        Err(e) => panic!("{}", e.emit_to_string(&src)),
    };
    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
    if let Err(e) = v.validate(&module) {
        panic!("{}", e.emit_to_string(&src));
    }
}

/// Stones and earth are only ever moved.
#[cfg(feature = "iguazu")]
#[test]
fn a_spinning_wheel_moves_stones_and_earth_but_makes_none() {
    use crate::wheel::{Spray, Wheel};
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        assert!(std::env::var_os("IGUAZU_REQUIRE_GPU").is_none(), "no graphics adapter");
        eprintln!("no adapter: skipping GPU check");
        return;
    };
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    let mut road = dirt().clone();
    let height = |r: &Road| r.cells.iter().map(|c| f64::from(c.h)).sum::<f64>() * 1e-4;
    let (before, had) = (height(&road), road.loose.len());
    let mut spray = Spray::new(&dev, &queue, &road, 4096).expect("spray");
    let mut wheel = Wheel { x: -0.78, z: 4.0, radius: 0.33, half: 0.11, speed: 4.5, slip: 1.5 };
    for _ in 0..90 {
        spray.step(&dev, &queue, &mut road, &mut wheel, 1.0 / 120.0).expect("step");
    }
    let (air, gone) = spray.away();
    let dug = spray.dug();
    assert!(air > 50 && spray.freed() > 300, "{air} in the air, {} freed", spray.freed());
    assert_eq!(had + spray.freed(), road.loose.len() + air + gone);
    assert!((dug.rut - dug.stones - dug.dust).abs() < 1e-12);
    assert!((before - height(&road) - dug.rut).abs() < 0.02 * dug.rut, "rut {} against {}", before - height(&road), dug.rut);
}
