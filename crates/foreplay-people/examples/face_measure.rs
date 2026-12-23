//! Report the facial landmarks and proportions of generated people, using
//! the same midsagittal landmarks as `scripts/people/measure_reference_faces.py`.
//!
//! ```text
//! cargo run --release -p foreplay-people --example face_measure
//! cargo run --release -p foreplay-people --example face_measure -- features
//! ```
//!
//! "features" also prints what each ScanFeature slider at +2 SD does to the
//! measured face. Everything is read from the neutral rest skin.

use foreplay_people::{FaceLandmark, FaceMeasure, Person, PersonRecipe, ScanFaces, ScanFeature};

fn mean_scanned_person(sex: f32) -> Person {
    let recipe = PersonRecipe {
        seed: 1,
        sex,
        face_variety: 0.0,
        sculpted_head: 0.0,
        head_size: 0.0,
        scan_face: 1.0,
        ..PersonRecipe::woman(1, 1.70, 62.0)
    };
    let face = ScanFaces::builtin().average(sex, [1.0; 4]);
    Person::with_scan_face(&recipe, &face).unwrap()
}

fn print_measure(name: &str, m: &FaceMeasure) {
    println!("== {name}");
    println!("landmark (mm relative to nasion: up, forward)");
    for l in FaceLandmark::ALL {
        let p = m.point(l);
        let d = [p[0], p[1], p[2]];
        println!(
            "  {:17} {:+7.1} {:+7.1}",
            l.name(),
            (d[1] - m.point(FaceLandmark::Nasion)[1]) * 1000.0,
            (d[2] - m.point(FaceLandmark::Nasion)[2]) * 1000.0
        );
    }
    println!("metric (mm or degrees)");
    for (k, v) in [
        ("facial_height", m.facial_height_mm()),
        ("upper_face_height", m.upper_face_height_mm()),
        ("lower_face_height", m.lower_face_height_mm()),
        ("middle_third", m.middle_third_mm()),
        ("upper/lower", m.upper_face_to_lower_ratio()),
        ("nasal_length", m.nasal_length_mm()),
        ("nose_tip_projection", m.nose_tip_projection_mm()),
        ("brow_ridge", m.brow_ridge_mm()),
        ("chin_projection", m.chin_projection_mm()),
        ("nasofrontal_deg", m.nasofrontal_angle_deg()),
        ("nasolabial_deg", m.nasolabial_angle_deg()),
        ("facial_convexity_deg", m.facial_convexity_deg()),
        ("mentolabial_deg", m.mentolabial_angle_deg()),
        ("face_width", m.face_width_m * 1000.0),
        ("jaw_width", m.jaw_width_m * 1000.0),
        ("alar_base_width", m.alar_base_width_m * 1000.0),
        ("nose_width", m.nose_width_m * 1000.0),
        ("nasal_bridge_width", m.nasal_bridge_width_m * 1000.0),
        (
            "nasal_bridge_projection",
            m.nasal_bridge_projection_m * 1000.0,
        ),
    ] {
        println!("  {k:24} {v:8.2}");
    }
}

fn main() {
    let female = mean_scanned_person(0.0);
    let male = mean_scanned_person(1.0);
    let fm = FaceMeasure::of_person(&female).expect("female midface");
    let mm = FaceMeasure::of_person(&male).expect("male midface");
    print_measure("mean scanned woman (sex 0, variety 0)", &fm);
    print_measure("mean scanned man (sex 1, variety 0)", &mm);

    if std::env::args().nth(1).as_deref() == Some("features") {
        let faces = ScanFaces::builtin();
        let mean = faces.average(0.0, [1.0; 4]);
        let base = Person::with_scan_face(
            &PersonRecipe {
                sex: 0.0,
                face_variety: 0.0,
                sculpted_head: 0.0,
                head_size: 0.0,
                scan_face: 1.0,
                ..PersonRecipe::woman(1, 1.70, 62.0)
            },
            &mean,
        )
        .unwrap();
        let bm = FaceMeasure::of_person(&base).unwrap();
        println!("\n== ScanFeature +2 SD on the mean scanned woman: measured change (mm / deg)");
        println!(
            "feature              facialH upF   loF   nasalL tipProj browR chinP faceW  jawW   noseW  bridgeW brProj nasolab"
        );
        for f in ScanFeature::ALL {
            let mut c = mean.clone();
            faces.shape(&mut c, &[(f, 2.0)]);
            let p = Person::with_scan_face(
                &PersonRecipe {
                    sex: 0.0,
                    face_variety: 0.0,
                    sculpted_head: 0.0,
                    head_size: 0.0,
                    scan_face: 1.0,
                    ..PersonRecipe::woman(1, 1.70, 62.0)
                },
                &c,
            )
            .unwrap();
            let m = FaceMeasure::of_person(&p).unwrap();
            let d = |x: f32, y: f32| x - y;
            println!(
                "{:17} {:7.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1}",
                format!("{f:?}"),
                d(m.facial_height_mm(), bm.facial_height_mm()),
                d(m.upper_face_height_mm(), bm.upper_face_height_mm()),
                d(m.lower_face_height_mm(), bm.lower_face_height_mm()),
                d(m.nasal_length_mm(), bm.nasal_length_mm()),
                d(m.nose_tip_projection_mm(), bm.nose_tip_projection_mm()),
                d(m.brow_ridge_mm(), bm.brow_ridge_mm()),
                d(m.chin_projection_mm(), bm.chin_projection_mm()),
                d(m.face_width_m * 1000.0, bm.face_width_m * 1000.0),
                d(m.jaw_width_m * 1000.0, bm.jaw_width_m * 1000.0),
                d(m.nose_width_m * 1000.0, bm.nose_width_m * 1000.0),
                d(
                    m.nasal_bridge_width_m * 1000.0,
                    bm.nasal_bridge_width_m * 1000.0
                ),
                d(
                    m.nasal_bridge_projection_m * 1000.0,
                    bm.nasal_bridge_projection_m * 1000.0
                ),
                d(m.nasolabial_angle_deg(), bm.nasolabial_angle_deg()),
            );
        }
    }
}
