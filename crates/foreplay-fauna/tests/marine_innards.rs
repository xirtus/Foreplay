use bevy_math::{Quat, Vec3};
use foreplay_fauna::{Body, Innards, Tissue, dolphin, salmon, swim::Swimmer, whale};
use std::collections::BTreeSet;
use std::fmt::Write as _;

// Mirrors private constants in crates/foreplay-fauna/src/salmon.rs.
const SALMON_LONG_M: f32 = 0.520;
const SALMON_J0: f32 = 0.40;
const SALMON_X_MAX: f32 = 1.023;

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

fn check_strictly_inside_salmon_hull(innards: &Innards, label: &str) {
    let mut min_y_margin_m = f32::MAX;
    let mut min_z_margin_m = f32::MAX;
    for v in &innards.body.vertices {
        // salmon::grow() puts vertices at set(flank(x, a, side).0) * 0.001, where
        // set(q) = vec3(q.z, q.y, JOINTS[0] - q.x) * LONG.
        let x = SALMON_J0 - v.pos.z / SALMON_LONG_M;
        let vy = v.pos.y;
        let vz = v.pos.x.abs();
        assert!(
            x > 0.0 && x < SALMON_X_MAX,
            "{label}: vertex x={x:.4} ({:.4} m) outside longitudinal skin [0, {SALMON_X_MAX}]",
            x * SALMON_LONG_M
        );
        let low_m = salmon::flank(x, 0.0, 1.0).0.y * SALMON_LONG_M;
        let top_m = salmon::flank(x, 1.0, 1.0).0.y * SALMON_LONG_M;
        let (mut lo, mut hi) = (0.0f32, 1.0f32);
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if salmon::flank(x, mid, 1.0).0.y * SALMON_LONG_M < vy {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let hz_m = salmon::flank(x, 0.5 * (lo + hi), 1.0).0.z * SALMON_LONG_M;
        min_y_margin_m = min_y_margin_m.min(vy - low_m).min(top_m - vy);
        min_z_margin_m = min_z_margin_m.min(hz_m - vz);
        assert!(
            vy > low_m && vy < top_m && vz < hz_m,
            "{label}: vertex x={x:.4} ({:.4} m) pos_m=({:.4}, {:.4}, {:.4}) outside salmon::flank y=[{low_m:.4}, {top_m:.4}] m, hz={hz_m:.4} m",
            x * SALMON_LONG_M,
            v.pos.x,
            v.pos.y,
            v.pos.z
        );
    }
    assert!(min_y_margin_m > 0.0 && min_z_margin_m > 0.0);
}

fn check_strictly_inside_dolphin_hull(innards: &Innards, plan: &dolphin::Plan, label: &str) {
    let long_m = plan.long * 0.001;
    let j0 = dolphin::JOINTS[0];
    for v in &innards.body.vertices {
        let p = v.pos / long_m;
        let x = j0 - p.z;
        let y = p.y;
        let (mut lo, mut hi) = (0.0f32, 1.0f32);
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if plan.hull(x, mid).y < y {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let low_m = plan.hull(x, 0.0).y * long_m;
        let top_m = plan.hull(x, 1.0).y * long_m;
        let hz_m = plan.hull(x, 0.5 * (lo + hi)).z * long_m;
        let vy = v.pos.y;
        let vz = v.pos.x.abs();
        assert!(
            x > 0.0 && x < 1.0 && vy > low_m && vy < top_m && vz < hz_m,
            "{label}: vertex x={x:.4} ({:.4} m) y={vy:.4} m z={vz:.4} m outside hull y=[{low_m:.4}, {top_m:.4}] m, hz={hz_m:.4} m",
            x * long_m
        );
    }
}

fn unyoung_x(qx: f32) -> f32 {
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if whale::young(Vec3::new(mid, 0.0, 0.0)).x < qx {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn check_strictly_inside_whale_hull(innards: &Innards, plan: &whale::Rorqual, calf: bool, label: &str) {
    let long_m = plan.long[usize::from(calf)] * 0.001;
    let j0 = whale::JOINTS[0];
    let warp = |p: Vec3| if calf { whale::young(p) } else { p };
    let mut min_y_margin_m = f32::MAX;
    let mut min_z_margin_m = f32::MAX;
    for v in &innards.body.vertices {
        let qx = j0 - v.pos.z / long_m;
        let px = if calf { unyoung_x(qx) } else { qx };
        if calf {
            let round_trip = whale::young(Vec3::new(px, 0.0, 0.0)).x;
            assert!(
                (round_trip - qx).abs() < 1e-4,
                "{label}: failed to invert whale::young at qx={qx:.5} (got {round_trip:.5})"
            );
        }
        assert!(
            px > 0.0 && px < 1.0,
            "{label}: vertex px={px:.4} (qx={qx:.4}, {:.4} m) outside whale hull [0, 1]",
            qx * long_m
        );
        let vy = v.pos.y;
        let vz = v.pos.x.abs();
        let low_m = warp(plan.hull(px, 0.0)).y * long_m;
        let top_m = warp(plan.hull(px, 1.0)).y * long_m;
        let (mut lo, mut hi) = (0.0f32, 1.0f32);
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if warp(plan.hull(px, mid)).y * long_m < vy {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let hz_m = warp(plan.hull(px, 0.5 * (lo + hi))).z * long_m;
        min_y_margin_m = min_y_margin_m.min(vy - low_m).min(top_m - vy);
        min_z_margin_m = min_z_margin_m.min(hz_m - vz);
        assert!(
            vy > low_m && vy < top_m && vz < hz_m,
            "{label}: vertex px={px:.4} ({:.4} m) pos_m=({:.4}, {:.4}, {:.4}) outside whale::BLUE.hull y=[{low_m:.4}, {top_m:.4}] m, hz={hz_m:.4} m",
            px * long_m,
            v.pos.x,
            v.pos.y,
            v.pos.z
        );
    }
    assert!(min_y_margin_m > 0.0 && min_z_margin_m > 0.0);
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
    check_strictly_inside_salmon_hull(&innards, "salmon");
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
        check_strictly_inside_whale_hull(&innards, &whale::BLUE, calf, label);
        check_swim_deformation(&innards, &s0, &s1, "gut", label);
        check_swim_deformation(&innards, &s0, &s1, "left kidney", label);
    }
}

fn side_local(p: Vec3, swimmer: &Swimmer) -> Vec3 {
    Quat::from_rotation_y(-swimmer.yaw) * (p - swimmer.at)
}

fn side_xy(local: Vec3) -> [f32; 2] {
    // Side view matching biological plan space: snout left (-z), tail right (+z), up (+y).
    [-local.z, local.y]
}

fn convex_hull_2d(mut pts: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    if pts.len() <= 2 {
        return pts;
    }
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
    if pts.len() <= 2 {
        return pts;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn sampled_silhouette_xy(pts: &[[f32; 2]], bins: usize) -> Vec<[f32; 2]> {
    let mut min_x = f32::MAX;
    let mut max_x = f32::MIN;
    for &[x, _] in pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
    }
    let span = (max_x - min_x).max(1e-6);
    let mut top = vec![(f32::NEG_INFINITY, 0.0f32, false); bins];
    let mut low = vec![(f32::INFINITY, 0.0f32, false); bins];
    for &[x, y] in pts {
        let b = (((x - min_x) / span) * bins as f32).floor() as isize;
        let b = b.clamp(0, bins as isize - 1) as usize;
        if y > top[b].0 {
            top[b] = (y, x, true);
        }
        if y < low[b].0 {
            low[b] = (y, x, true);
        }
    }
    let mut poly = Vec::with_capacity(bins * 2);
    for (y, x, ok) in top {
        if ok {
            poly.push([x, y]);
        }
    }
    for (y, x, ok) in low.into_iter().rev() {
        if ok {
            poly.push([x, y]);
        }
    }
    poly
}

fn subsample_points(pts: &[[f32; 2]], max_n: usize) -> Vec<[f32; 2]> {
    if pts.len() <= max_n {
        return pts.to_vec();
    }
    (0..max_n)
        .map(|i| {
            let idx = (i * (pts.len() - 1)) / (max_n - 1);
            pts[idx]
        })
        .collect()
}

fn json_escape(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_pts_xy(pts: &[[f32; 2]], out: &mut String) {
    out.push('[');
    for (i, &[x, y]) in pts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{x:.5},{y:.5}]");
    }
    out.push(']');
}

fn write_pose_snapshot(
    label: &str,
    outer_pts_local: &[Vec3],
    innards: &Innards,
    innards_pts_local: &[Vec3],
    out: &mut String,
) {
    let outer_xy: Vec<[f32; 2]> = outer_pts_local.iter().copied().map(side_xy).collect();
    let silhouette = sampled_silhouette_xy(&outer_xy, 96);
    let mut min_x = f32::MAX;
    let mut max_x = f32::MIN;
    let mut min_y = f32::MAX;
    let mut max_y = f32::MIN;
    let mut min_lat = f32::MAX;
    let mut max_lat = f32::MIN;
    for &p in outer_pts_local {
        let [x, y] = side_xy(p);
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        min_lat = min_lat.min(p.x);
        max_lat = max_lat.max(p.x);
    }

    // Also provide a top-view silhouette (x = -local.z, y = local.x) so lateral swimmers show their wave.
    let outer_xz: Vec<[f32; 2]> = outer_pts_local.iter().map(|p| [-p.z, p.x]).collect();
    let top_silhouette = sampled_silhouette_xy(&outer_xz, 96);

    out.push('{');
    out.push_str("\"pose\":");
    json_escape(label, out);
    let _ = write!(
        out,
        ",\"bounds_m\":{{\"min_x\":{min_x:.5},\"max_x\":{max_x:.5},\"min_y\":{min_y:.5},\"max_y\":{max_y:.5},\"min_lat\":{min_lat:.5},\"max_lat\":{max_lat:.5}}}",
    );
    out.push_str(",\"silhouette_xy\":");
    write_pts_xy(&silhouette, out);
    out.push_str(",\"top_silhouette_xz\":");
    write_pts_xy(&top_silhouette, out);
    out.push_str(",\"organs\":[");
    for (oi, organ) in innards.organs.iter().enumerate() {
        if oi > 0 {
            out.push(',');
        }
        let mut uniq = BTreeSet::new();
        for &idx in &innards.body.indices[organ.indices.clone()] {
            uniq.insert(idx as usize);
        }
        let pts_xy: Vec<[f32; 2]> = uniq.iter().map(|&i| side_xy(innards_pts_local[i])).collect();
        let n = pts_xy.len().max(1) as f32;
        let cx: f32 = pts_xy.iter().map(|p| p[0]).sum::<f32>() / n;
        let cy: f32 = pts_xy.iter().map(|p| p[1]).sum::<f32>() / n;
        let sampled = subsample_points(&pts_xy, 96);
        let hull = convex_hull_2d(pts_xy);
        out.push('{');
        out.push_str("\"name\":");
        json_escape(organ.name, out);
        out.push_str(",\"tissue\":");
        json_escape(&format!("{:?}", organ.tissue), out);
        let _ = write!(
            out,
            ",\"litres\":{:.5},\"centroid_x\":{cx:.5},\"centroid_y\":{cy:.5}",
            organ.litres
        );
        out.push_str(",\"points_xy\":");
        write_pts_xy(&sampled, out);
        out.push_str(",\"hull_xy\":");
        write_pts_xy(&hull, out);
        out.push('}');
    }
    out.push_str("]}");
}

fn write_species_dump(
    id: &str,
    outer: &Body,
    innards: &Innards,
    rest_swimmer: &Swimmer,
    mid_swimmer: &Swimmer,
    out: &mut String,
) {
    let rest_outer: Vec<Vec3> = outer.vertices.iter().map(|v| v.pos).collect();
    let rest_inner: Vec<Vec3> = innards.body.vertices.iter().map(|v| v.pos).collect();

    let mid_pose = mid_swimmer.pose();
    let mid_outer: Vec<Vec3> = outer
        .posed(&mid_pose)
        .into_iter()
        .map(|(p, _, _)| side_local(p, mid_swimmer))
        .collect();
    let mid_inner: Vec<Vec3> = innards
        .body
        .posed(&mid_pose)
        .into_iter()
        .map(|(p, _, _)| side_local(p, mid_swimmer))
        .collect();

    // Measure max vertex displacement (in swimmer-local metres) between rest and mid-swim.
    let mut max_disp_m = 0.0f32;
    for (&r, &m) in rest_inner.iter().zip(mid_inner.iter()) {
        max_disp_m = max_disp_m.max(r.distance(m));
    }

    out.push('{');
    out.push_str("\"id\":");
    json_escape(id, out);
    let _ = write!(
        out,
        ",\"outer_vertices\":{},\"inner_vertices\":{},\"organ_count\":{},\"rest_yaw\":{:.5},\"mid_yaw\":{:.5},\"mid_tilt\":{:.5},\"max_organ_disp_m\":{max_disp_m:.5}",
        outer.vertices.len(),
        innards.body.vertices.len(),
        innards.organs.len(),
        rest_swimmer.yaw,
        mid_swimmer.yaw,
        mid_swimmer.tilt,
    );
    out.push_str(",\"poses\":[");
    write_pose_snapshot("rest", &rest_outer, innards, &rest_inner, out);
    out.push(',');
    write_pose_snapshot("mid_swim", &mid_outer, innards, &mid_inner, out);
    out.push_str("]}");
}

#[test]
fn dump_telemetry_if_requested() {
    if std::env::var_os("AMOK_DUMP").is_none() {
        return;
    }

    let mut out = String::with_capacity(512 * 1024);
    out.push_str("{\"axes\":\"side view in swimmer-local metres: x = -local.z (snout left, tail right), y = local.y (up); top_silhouette_xz uses x = -local.z, y = local.x (left)\",\"species\":[");

    let s_rest = salmon::swimmer(Vec3::ZERO, 0.0, 0.0);
    let (s_mid, _) = swimming_pair(s_rest.clone(), salmon::swimmer(Vec3::ZERO, 0.0, 0.5));
    write_species_dump("salmon", &salmon::grow(), &salmon::innards(0.01), &s_rest, &s_mid, &mut out);

    out.push(',');
    let d_plan = &dolphin::BOTTLENOSE;
    let d_rest = d_plan.swimmer(Vec3::ZERO, 0.0, 0.0);
    let (d_mid, _) = swimming_pair(d_rest.clone(), d_plan.swimmer(Vec3::ZERO, 0.0, 0.5));
    write_species_dump(
        "dolphin_bottlenose",
        &d_plan.grow(),
        &d_plan.innards(0.03),
        &d_rest,
        &d_mid,
        &mut out,
    );

    for (id, calf, cell) in [("blue_adult", false, 0.25), ("blue_calf", true, 0.10)] {
        out.push(',');
        let w_rest = whale::BLUE.swimmer(calf, Vec3::ZERO, 0.0, 0.0);
        let (w_mid, _) = swimming_pair(w_rest.clone(), whale::BLUE.swimmer(calf, Vec3::ZERO, 0.0, 0.5));
        write_species_dump(
            id,
            &whale::BLUE.grow(calf),
            &whale::innards(calf, cell),
            &w_rest,
            &w_mid,
            &mut out,
        );
    }

    out.push_str("]}\n");
    std::fs::write("/tmp/amok-rn-s4-innards.json", out.as_bytes())
        .expect("write /tmp/amok-rn-s4-innards.json");
}
