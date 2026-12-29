// SPDX-License-Identifier: MPL-2.0
//! Write a self-contained replay of the actual 120 Hz snow walker.
//! cargo run -p foreplay-motion --example snow_gait -- snow.html
use bevy_math::Vec3;
use foreplay_motion::{
    duo::Build,
    own::Style,
    snowball::{Playing, Thrower},
    wade::Wish,
};
use std::fmt::Write;

fn main() {
    let path = std::env::args_os()
        .nth(1)
        .expect("supply an output HTML file");
    let snow = |_: f32, _: f32, load: f32| 0.32 - 0.22 * (load * 1.6).min(1.0).sqrt();
    let mut tracks = String::from("[");
    let mut parents = Vec::new();
    for (index, style) in [Style::relaxed(), Style::confident(), Style::tired()]
        .into_iter()
        .enumerate()
    {
        let mut person = Thrower::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 7);
        person.legs.style = style;
        let mut now = Playing::default();
        let sk = &person.build().sk;
        assert_eq!(sk.find(&["Head"]), Some(6));
        parents = sk
            .parents
            .iter()
            .map(|p| p.map_or(-1, |j| j as i32))
            .collect();
        if index != 0 {
            tracks.push(',');
        }
        tracks.push('[');
        for i in 0..1440 {
            if i == 1080 {
                person.struck(
                    Vec3::NEG_Z * 8.0,
                    Vec3::new(0.1, 1.4, person.legs.place().0.z),
                );
            }
            let wish = Wish {
                effort: 8.0,
                velocity: if i < 960 { Vec3::Z * 1.2 } else { Vec3::ZERO },
                look: (420..660).contains(&i).then_some(Vec3::new(2.2, 1.55, 8.0)),
                ..Default::default()
            };
            person.step(1.0 / 120.0, &wish, &snow, &mut now);
            if i % 2 == 0 {
                let w = &now.wading;
                let mut row = vec![w.exertion, w.breath, w.treads[0].load, w.treads[1].load];
                for p in &w.body.pos {
                    row.extend(p.to_array());
                }
                row.push(w.flinch);
                let forward = w.body.rot[6] * Vec3::Z;
                row.extend([
                    forward.x.atan2(forward.z).to_degrees(),
                    w.eye_turn[0].to_degrees(),
                ]);
                assert!(row.iter().all(|v| v.is_finite()));
                if i != 0 {
                    tracks.push(',');
                }
                write!(tracks, "{row:.5?}").unwrap();
            }
        }
        tracks.push(']');
    }
    tracks.push(']');
    let page = include_str!("snow_gait.html")
        .replace(
            "/*GLASS*/",
            include_str!("../../../scripts/sexos-glass.css"),
        )
        .replace("PARENTS", &format!("{parents:?}"))
        .replace("TRACKS", &tracks);
    std::fs::write(path, page).unwrap();
}
