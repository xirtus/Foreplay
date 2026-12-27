use bevy_math::Vec3;
use foreplay_fauna::{Body, Innards, Tissue, dolphin, salmon, swim::Swimmer, whale};

fn bounds(body: &Body) -> (Vec3, Vec3) {
    let mut min = Vec3::MAX;
    let mut max = Vec3::MIN;
    for v in &body.vertices {
        min = min.min(v.pos);
        max = max.max(v.pos);
    }
    (min, max)
}

fn check_mesh_and_organs(innards: &Innards, expected: &[(&str, Tissue)], swimmer: &Swimmer, label: &str) {
    assert!(!innards.organs.is_empty(), "{label}: organs must be non-empty");
    assert_eq!(
        innards.body.rest.len(),
        swimmer.rest.len(),
        "{label}: rest bone count mismatch"
    );

    let vcount = innards.body.vertices.len() as u32;
    for v in &innards.body.vertices {
        assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite(), "{label}: non-finite vertex");
        let wsum: f32 = v.weights.iter().sum();
        assert!((wsum - 1.0).abs() < 1e-3, "{label}: weights sum to {wsum}");
        assert!(
            v.bones.iter().all(|&b| usize::from(b) < innards.body.rest.len()),
            "{label}: bone index out of range"
        );
    }

    for organ in &innards.organs {
        assert!(
            organ.indices.start < organ.indices.end,
            "{label}: organ '{}' has empty index range {:?}",
            organ.name,
            organ.indices
        );
        assert!(
            organ.indices.end <= innards.body.indices.len(),
            "{label}: organ '{}' index range {:?} exceeds body.indices len {}",
            organ.name,
            organ.indices,
            innards.body.indices.len()
        );
        assert_eq!(
            (organ.indices.end - organ.indices.start) % 3,
            0,
            "{label}: organ '{}' index count not a multiple of 3",
            organ.name
        );
        for &idx in &innards.body.indices[organ.indices.clone()] {
            assert!(idx < vcount, "{label}: organ '{}' vertex index {idx} >= {vcount}", organ.name);
        }
    }

    for &(name, tissue) in expected {
        let found = innards.organs.iter().find(|o| o.name == name);
        let organ = found.unwrap_or_else(|| panic!("{label}: missing expected organ '{name}'"));
        assert_eq!(organ.tissue, tissue, "{label}: organ '{name}' has unexpected tissue");
    }
}

fn check_swim_deformation(
    innards: &Innards,
    swimmer_a: &Swimmer,
    swimmer_b: &Swimmer,
    posterior_organ: &str,
    label: &str,
) {
    let posed_a = innards.body.posed(&swimmer_a.pose());
    let posed_b = innards.body.posed(&swimmer_b.pose());
    assert_eq!(posed_a.len(), innards.body.vertices.len());
    assert_eq!(posed_b.len(), innards.body.vertices.len());

    for (p, n, g) in posed_a.iter().chain(posed_b.iter()) {
        assert!(p.is_finite() && n.is_finite() && g.is_finite(), "{label}: non-finite posed vertex");
    }

    let organ = innards
        .organs
        .iter()
        .find(|o| o.name == posterior_organ)
        .unwrap_or_else(|| panic!("{label}: missing posterior organ '{posterior_organ}'"));
    let mut max_delta = 0.0f32;
    for &idx in &innards.body.indices[organ.indices.clone()] {
        let i = idx as usize;
        let local_a = posed_a[i].0 - swimmer_a.at;
        let local_b = posed_b[i].0 - swimmer_b.at;
        max_delta = max_delta.max(local_a.distance(local_b));
    }
    assert!(
        max_delta > 1e-3,
        "{label}: posterior organ '{posterior_organ}' barely deformed ({max_delta} m)"
    );
}

fn check_strictly_inside(innards: &Innards, outer: &Body, label: &str) {
    let (omin, omax) = bounds(outer);
    let (imin, imax) = bounds(&innards.body);
    assert!(
        imin.x > omin.x && imax.x < omax.x,
        "{label}: organ X bounds [{}, {}] escape skin [{}, {}]",
        imin.x,
        imax.x,
        omin.x,
        omax.x
    );
    assert!(
        imin.y > omin.y && imax.y < omax.y,
        "{label}: organ Y bounds [{}, {}] escape skin [{}, {}]",
        imin.y,
        imax.y,
        omin.y,
        omax.y
    );
    assert!(
        imin.z > omin.z && imax.z < omax.z,
        "{label}: organ Z bounds [{}, {}] escape skin [{}, {}]",
        imin.z,
        imax.z,
        omin.z,
        omax.z
    );
}

const CETACEAN_ORGANS: &[(&str, Tissue)] = &[
    ("heart", Tissue::Heart),
    ("left lung", Tissue::Lung),
    ("right lung", Tissue::Lung),
    ("liver", Tissue::Liver),
    ("forestomach", Tissue::Stomach),
    ("main stomach", Tissue::Stomach),
    ("pyloric stomach", Tissue::Stomach),
    ("gut", Tissue::Gut),
    ("spleen", Tissue::Spleen),
    ("left kidney", Tissue::Kidney),
    ("right kidney", Tissue::Kidney),
    ("brain", Tissue::Brain),
    ("airway", Tissue::Airway),
];

fn swimming_pair(mut a: Swimmer, _b: Swimmer) -> (Swimmer, Swimmer) {
    let target = Vec3::new(0.0, 0.0, 900.0);
    for _ in 0..90 {
        a.step(1.0 / 60.0, target, true);
    }
    let mut b = a.clone();
    for _ in 0..30 {
        b.step(1.0 / 60.0, target, true);
    }
    (a, b)
}

fn check_strictly_inside_dolphin_hull(innards: &Innards, plan: &dolphin::Plan, label: &str) {
    let long_m = plan.long * 0.001;
    let j0 = dolphin::JOINTS[0];
    for v in &innards.body.vertices {
        let p = v.pos / long_m;
        let x = j0 - p.z;
        let y = p.y;
        let z = p.x.abs();
        let (mut lo, mut hi) = (0.0f32, 1.0f32);
        for _ in 0..12 {
            let mid = 0.5 * (lo + hi);
            if plan.hull(x, mid).y < y {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let low = plan.hull(x, 0.0).y;
        let top = plan.hull(x, 1.0).y;
        let hz = plan.hull(x, 0.5 * (lo + hi)).z;
        assert!(
            x > 0.0 && x < 1.0 && y > low && y < top && z < hz,
            "{label}: vertex ({x:.4}, {y:.4}, {z:.4}) outside hull y=[{low:.4}, {top:.4}], hz={hz:.4}"
        );
    }
}

#[test]
fn salmon_innards_valid_inside_and_deforms() {
    let innards = salmon::innards(0.01);
    let (s0, s1) = swimming_pair(
        salmon::swimmer(Vec3::ZERO, 0.0, 0.0),
        salmon::swimmer(Vec3::ZERO, 0.0, 0.5),
    );
    let expected = &[
        ("heart", Tissue::Heart),
        ("gills", Tissue::Gill),
        ("liver", Tissue::Liver),
        ("stomach", Tissue::Stomach),
        ("gut", Tissue::Gut),
        ("swim bladder", Tissue::Air),
        ("kidney", Tissue::Kidney),
        ("brain", Tissue::Brain),
    ];
    check_mesh_and_organs(&innards, expected, &s0, "salmon");
    check_strictly_inside(&innards, &salmon::grow(), "salmon");
    check_swim_deformation(&innards, &s0, &s1, "gut", "salmon");
    check_swim_deformation(&innards, &s0, &s1, "kidney", "salmon");
}

#[test]
fn dolphin_bottlenose_innards_valid_inside_and_deforms() {
    let plan = &dolphin::BOTTLENOSE;
    let innards = plan.innards(0.03);
    let (s0, s1) = swimming_pair(
        plan.swimmer(Vec3::ZERO, 0.0, 0.0),
        plan.swimmer(Vec3::ZERO, 0.0, 0.5),
    );
    check_mesh_and_organs(&innards, CETACEAN_ORGANS, &s0, "bottlenose");
    check_strictly_inside(&innards, &plan.grow(), "bottlenose");
    check_strictly_inside_dolphin_hull(&innards, plan, "bottlenose");
    check_swim_deformation(&innards, &s0, &s1, "gut", "bottlenose");
    check_swim_deformation(&innards, &s0, &s1, "left kidney", "bottlenose");
}

#[test]
fn dolphin_all_other_plans_valid_and_deform() {
    for (label, plan) in [
        ("orca_bull", &dolphin::ORCA_BULL),
        ("orca_cow", &dolphin::ORCA_COW),
        ("beluga", &dolphin::BELUGA),
        ("sperm_bull", &dolphin::SPERM_BULL),
    ] {
        let innards = plan.innards(0.06);
        let (s0, s1) = swimming_pair(
            plan.swimmer(Vec3::ZERO, 0.0, 0.0),
            plan.swimmer(Vec3::ZERO, 0.0, 0.5),
        );
        check_mesh_and_organs(&innards, CETACEAN_ORGANS, &s0, label);
        check_strictly_inside_dolphin_hull(&innards, plan, label);
        check_swim_deformation(&innards, &s0, &s1, "gut", label);
    }
}

#[test]
fn whale_blue_adult_and_calf_innards_valid_inside_and_deform() {
    for (label, calf, cell) in [("blue_adult", false, 0.25), ("blue_calf", true, 0.10)] {
        let innards = whale::innards(calf, cell);
        let (s0, s1) = swimming_pair(
            whale::BLUE.swimmer(calf, Vec3::ZERO, 0.0, 0.0),
            whale::BLUE.swimmer(calf, Vec3::ZERO, 0.0, 0.5),
        );
        check_mesh_and_organs(&innards, CETACEAN_ORGANS, &s0, label);
        check_strictly_inside(&innards, &whale::BLUE.grow(calf), label);
        check_swim_deformation(&innards, &s0, &s1, "gut", label);
        check_swim_deformation(&innards, &s0, &s1, "left kidney", label);
    }
}
