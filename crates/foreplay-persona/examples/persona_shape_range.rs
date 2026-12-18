// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Writes a range of bodies from the learned shape space as OBJ files, with
//! their tape measurements, to show how far the body machine reaches.
//!
//! `cargo run --release -p foreplay-persona --example persona_shape_range -- FILE.pssp OUT_DIR`
//!
//! Render them with `persona_obj_lineup OUT.ppm OUT_DIR/*.obj`.

use std::io::Write as _;

use foreplay_persona::{BodyRecipe, PersonaShapeSpace, ShapeTargets};

#[allow(clippy::too_many_arguments)]
fn recipe(
    h: f32,
    kg: f32,
    sex: f32,
    fat: f32,
    age: f32,
    tapes: [Option<f32>; 6],
    breast_add_l: f32,
    reg: f32,
) -> BodyRecipe {
    let mut t = ShapeTargets::new(h, kg, sex);
    t.body_fat = fat;
    [t.chest_cm, t.underbust_cm, t.waist_cm, t.hips_cm, t.upper_arm_cm, t.thigh_cm] = tapes;
    let mut r = BodyRecipe::new(t, age);
    r.breast_add_l = breast_add_l;
    r.regularize = reg;
    r
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let space = PersonaShapeSpace::from_bytes(&std::fs::read(&args[1]).expect("read pssp"))
        .expect("valid pssp");
    let dir = std::path::Path::new(&args[2]);
    std::fs::create_dir_all(dir).expect("out dir");
    let n = None;
    let s = Some;
    // name, recipe. Tapes: chest, underbust, waist, hips, upper arm, thigh.
    let range: Vec<(&str, BodyRecipe)> = vec![
        ("01_f_underweight", recipe(165.0, 40.0, 0.02, 0.12, 22.0, [s(76.0), n, s(57.0), s(80.0), n, n], 0.0, 0.45)),
        ("02_f_petite", recipe(152.0, 46.0, 0.02, 0.24, 24.0, [s(80.0), n, s(60.0), s(86.0), n, n], 0.0, 0.6)),
        ("03_f_athletic", recipe(170.0, 62.0, 0.02, 0.18, 26.0, [s(88.0), n, s(66.0), s(94.0), s(28.0), s(54.0)], 0.0, 0.4)),
        ("04_f_fitness_muscular", recipe(168.0, 70.0, 0.02, 0.14, 28.0, [s(94.0), n, s(68.0), s(98.0), s(33.0), s(60.0)], 0.0, 0.3)),
        ("05_f_hourglass", recipe(168.0, 66.0, 0.02, 0.28, 30.0, [n, s(74.0), s(66.0), s(104.0), n, n], 0.30, 0.4)),
        ("06_f_very_large_bust", recipe(168.0, 74.0, 0.02, 0.30, 30.0, [n, s(78.0), s(74.0), s(102.0), n, n], 1.6, 0.4)),
        ("07_f_obese", recipe(165.0, 135.0, 0.02, 0.50, 40.0, [s(138.0), n, s(126.0), s(150.0), n, n], 0.0, 0.3)),
        ("08_f_older_70", recipe(162.0, 68.0, 0.02, 0.38, 72.0, [s(100.0), n, s(90.0), s(104.0), n, n], 0.0, 0.6)),
        ("09_m_underweight", recipe(178.0, 50.0, 0.98, 0.08, 24.0, [s(80.0), n, s(64.0), s(80.0), s(21.0), s(40.0)], 0.0, 0.25)),
        ("10_m_athletic", recipe(180.0, 78.0, 0.98, 0.12, 27.0, [s(102.0), n, s(78.0), s(95.0), s(34.0), s(56.0)], 0.0, 0.5)),
        ("11_m_bodybuilder", recipe(180.0, 105.0, 0.98, 0.08, 30.0, [s(126.0), n, s(80.0), s(99.0), s(46.0), s(66.0)], 0.0, 0.25)),
        ("12_m_obese", recipe(178.0, 160.0, 0.98, 0.45, 45.0, [s(150.0), n, s(150.0), s(140.0), n, n], 0.0, 0.3)),
        ("13_m_older_80", recipe(174.0, 74.0, 0.98, 0.30, 82.0, [s(100.0), n, s(98.0), s(100.0), s(27.0), n], 0.0, 0.6)),
    ];
    let mut report = std::fs::File::create(dir.join("measurements.txt")).expect("report");
    for (name, r) in &range {
        let v = space.make_body(r);
        let m = space.measure(&v);
        writeln!(
            report,
            "{name}: age {:.0}, {:.1} cm, {:.0} kg (vol {:.1} L), chest {:.1}, underbust {:.1}, waist {:.1}, hips {:.1}, arm {:.1}, thigh {:.1}",
            r.age_years,
            m.height_cm,
            m.volume_l * r.targets.density(),
            m.volume_l,
            m.chest_cm,
            m.underbust_cm,
            m.waist_cm,
            m.hips_cm,
            m.upper_arm_cm,
            m.thigh_cm
        )
        .expect("write");
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(dir.join(format!("{name}.obj"))).expect("obj"),
        );
        for p in &v {
            writeln!(f, "v {:.5} {:.5} {:.5}", p.x, p.y, p.z).expect("write");
        }
        for t in &space.faces {
            writeln!(f, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1).expect("write");
        }
    }
    println!("{}", std::fs::read_to_string(dir.join("measurements.txt")).expect("read"));
}
