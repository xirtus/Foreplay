// SPDX-License-Identifier: MPL-2.0
//! Inspect the same masks the editor and game cook, without a GPU.
use foreplay_core::causal_field::WorldField;
use foreplay_terrain::{
    LivingWeatheringConfig, MaskField,
    contact_trail::ContactTrail,
    landform::succession::SuccessionStep,
    landform::{MapConfig, MapPlace},
};
use std::fmt::Write;

fn main() {
    let mut atlas = String::new();
    for place in MapPlace::ALL {
        let mut map = MapConfig {
            cells: 192,
            size_m: 480.,
            seed: 7,
            ..MapConfig::new(place)
        }
        .grow()
        .unwrap();
        let mut history = map.succession();
        let field = WorldField::new(0.5);
        let trail = ContactTrail::new(Default::default()).unwrap();
        write!(atlas, "'{place:?}':[").unwrap();
        for phase in 0..3 {
            let mut report = Default::default();
            if phase != 0 {
                // The terrain sculpting defaults represent prolonged erosion.
                // A single illustrative storm needs much lower erodibility.
                let mut weather = LivingWeatheringConfig {
                    cut_erodibility: 0.025,
                    shoulder_erodibility: 0.0075,
                    ..Default::default()
                };
                if phase == 2 {
                    weather.iterations = 0;
                }
                let event = SuccessionStep {
                    days: if phase == 1 { 1.0 } else { 90.0 },
                    seed: 44,
                    weather,
                };
                report = map
                    .advance_succession(&mut history, &field, &trail, 1, &event)
                    .unwrap();
                assert!(report.eroded_m3.is_finite() && report.grass_delta_m2.is_finite());
                if phase == 2 {
                    assert_eq!(report.eroded_m3, 0.0);
                }
            }
            write!(
                atlas,
                "{{erosion:{:.2},grass:{:.2},masks:{{",
                report.eroded_m3, report.grass_delta_m2
            )
            .unwrap();
            let a = &map.land;
            let c = &a.land;
            let g = &map.ground;

            let mut write_mask = |name: &str, mask: &MaskField, scale: f32| {
                write!(atlas, "'{name}':'").unwrap();
                for z in 0..mask.height {
                    for x in 0..mask.width {
                        let v = mask.get_f32(x, z);
                        assert!(v.is_finite());
                        write!(atlas, "{:02x}", (v * scale * 255.).round() as u8).unwrap();
                    }
                }
                atlas.push_str("',");
            };
            write_mask("Bed hardness", &c.hardness, 1.);
            write_mask("Channel", &c.channel, 1.);
            write_mask("Scree · 0–1 m", &c.scree_m, 1.);
            write_mask("Soil · 0–2 m", &c.soil_m, 0.5);
            write_mask("Moisture", &g.moisture, 1.);
            write_mask("Sunlight", &g.sunlight, 1.);
            write_mask("Nutrients", &g.nutrients, 1.);
            write_mask("Trees", &g.trees, 1.);
            write_mask("Grass", &g.grass, 1.);
            write_mask("Debris", &g.debris, 1.);
            write_mask("Roads", &a.footprint, 1.);
            write_mask("Trails", &a.trodden, 1.);
            write_mask("Surface aging", &g.weathering, 1.);
            write_mask("Snow", &g.snow, 1.);
            atlas.push_str("}},");
        }
        atlas.push_str("],");
    }
    std::fs::write(
        std::env::args_os().nth(1).expect("output html path"),
        include_str!("ecology_atlas.html")
            .replace(
                "/*GLASS*/",
                include_str!("../../../scripts/sexos-glass.css"),
            )
            .replace("/*LAND*/", &atlas),
    )
    .unwrap();
}
