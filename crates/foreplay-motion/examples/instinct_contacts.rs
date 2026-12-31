// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Compare planned positions against learned advice on the same skeleton.
//! Run with one local FPINST01 file. No training clips or renderer needed.
use foreplay_motion::{
    comfort::Body,
    instinct::{Instinct, TIPS},
    own,
    skeleton::Globals,
    swim,
};
fn main() {
    let path = std::env::args_os()
        .nth(1)
        .expect("supply a local FPINST01 file");
    let net = Instinct::from_bytes(&std::fs::read(path).expect("read weights"))
        .expect("invalid FPINST01");
    println!("move frames max_hand_mm max_foot_mm max_head_mm feet_over_2mm");
    let sk = own::skeleton();
    let body = Body::human(&sk);
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let check = |name: &str, frames: Vec<Globals>| {
        let mut max = [0f32; 3];
        let mut count = 0;
        for plan in &frames {
            let mut g = plan.clone();
            net.advise(&sk, &body, 0.5, &mut g);
            for (i, j) in tips.into_iter().enumerate() {
                let off = g.pos[j].distance(plan.pos[j]) * 1000.;
                assert!(off.is_finite());
                max[i / 2] = max[i / 2].max(off);
                if i == 2 || i == 3 {
                    count += usize::from(off > 2.);
                }
            }
        }
        println!(
            "{name} {} {:.3} {:.3} {:.3} {count}",
            frames.len(),
            max[0],
            max[1],
            max[2]
        );
        assert!(max.into_iter().all(|v| v < 12.1));
    };
    let s = own::Style::default();
    for (name, c) in [
        ("walk", own::walk(&s)),
        ("run", own::run(&s, 3.7)),
        ("turn", own::turn(&s, 2.4, 1.8, 0.4)),
        ("stop", own::strafe_burst(&s, 90., 1.6, 0.1)),
        ("back", own::strafe(&s, 180., 1.5)),
    ] {
        check(
            name,
            c.rot
                .iter()
                .zip(c.root)
                .map(|(r, p)| {
                    let mut g = Globals::default();
                    sk.fk(p, r, &mut g);
                    g
                })
                .collect(),
        );
    }
    let swimmer = swim::Swimmer::default();
    assert_eq!(swimmer.sk.names, sk.names);
    for stroke in swim::ALL {
        check(
            &format!("{stroke:?}"),
            (0..60)
                .map(|i| {
                    let mut m = swim::Moment::default();
                    swimmer.at(stroke, i as f32 / 60., 0., &mut m);
                    let mut g = Globals::default();
                    sk.fk(m.root, &m.rot, &mut g);
                    g
                })
                .collect(),
        );
    }
}
