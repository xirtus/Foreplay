// SPDX-License-Identifier: MPL-2.0
//! A reproducible cloth compression and release against one tetrahedral cage.

use std::time::Instant;

use super::{BarycentricContact, SurfaceSample, Vec3};

const DT_S: f32 = 1.0 / 240.0;
const STEP_COUNT: usize = 600;
const CLEARANCE_M: f32 = 0.002;
const EDGE_CAPTURE_M: f32 = 0.000_1;
const INITIAL_X_M: f32 = 0.128;
const CAGE: [Vec3; 4] = [
    Vec3::new(0.120, -0.065, -0.055),
    Vec3::new(0.120, 0.075, -0.055),
    Vec3::new(0.120, -0.005, 0.095),
    Vec3::new(0.068, 0.0, 0.0),
];
const CLOTH: [Vec3; 4] = [
    Vec3::new(INITIAL_X_M, -0.026, -0.026),
    Vec3::new(INITIAL_X_M, 0.026, -0.026),
    Vec3::new(INITIAL_X_M, 0.026, 0.026),
    Vec3::new(INITIAL_X_M, -0.026, 0.026),
];
const CAGE_INV_MASS: [f32; 4] = [3.5, 4.0, 4.5, 0.0];
const CLOTH_INV_MASS: [f32; 4] = [0.0, 18.0, 22.0, 0.0];
const CAGE_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)];
const CLOTH_EDGES: [(usize, usize); 5] = [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)];
const TRIANGLES: [[usize; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
// Three material points on the outer cage face. Their rest projections land
// in each panel interior and on the diagonal shared by both panels.
const TISSUE_PROBES: [[f32; 4]; 3] = [
    [0.359_523_8, 0.207_142_86, 0.433_333_34, 0.0],
    [0.292_857_14, 0.407_142_85, 0.30, 0.0],
    [0.326_190_47, 0.307_142_85, 0.366_666_67, 0.0],
];

#[derive(Clone, Copy, Debug)]
struct TriangleHit {
    id: usize,
    barycentric: [f32; 3],
    normal: Vec3,
    gap_m: f32,
    distance_squared: f32,
}

fn nearest_hit(surface: &[Vec3; 4], skin: Vec3) -> Option<TriangleHit> {
    triangle_hits(surface, skin).min_by(|a, b| {
        a.distance_squared
            .total_cmp(&b.distance_squared)
            .then(a.id.cmp(&b.id))
    })
}

fn triangle_hits(surface: &[Vec3; 4], skin: Vec3) -> impl Iterator<Item = TriangleHit> + '_ {
    TRIANGLES
        .iter()
        .enumerate()
        .filter_map(move |(id, triangle)| {
            let [a, b, c] = triangle.map(|i| surface[i]);
            let normal = (b - a).cross(c - a).try_normalize()?;
            let gap_m = (a - skin).dot(normal);
            let projected = skin + normal * gap_m;
            let (closest, barycentric) = closest_point([a, b, c], projected)?;
            let lateral_squared = closest.distance_squared(projected);
            (lateral_squared <= EDGE_CAPTURE_M * EDGE_CAPTURE_M).then_some(TriangleHit {
                id,
                barycentric,
                normal,
                gap_m,
                distance_squared: gap_m * gap_m + lateral_squared,
            })
        })
}

fn closest_point(triangle: [Vec3; 3], point: Vec3) -> Option<(Vec3, [f32; 3])> {
    let [a, b, c] = triangle;
    let ab = b - a;
    let ac = c - a;
    let p = point - a;
    let ab2 = ab.length_squared();
    let ac2 = ac.length_squared();
    let ab_ac = ab.dot(ac);
    let ab_p = ab.dot(p);
    let ac_p = ac.dot(p);
    let determinant = ab2 * ac2 - ab_ac * ab_ac;
    if determinant <= 0.0 {
        return None;
    }
    let v = (ac2 * ab_p - ab_ac * ac_p) / determinant;
    let w = (ab2 * ac_p - ab_ac * ab_p) / determinant;
    let u = 1.0 - v - w;
    if u >= 0.0 && v >= 0.0 && w >= 0.0 {
        return Some((point, [u, v, w]));
    }

    [(0, 1), (1, 2), (2, 0)]
        .into_iter()
        .map(|(from, to)| {
            let edge = triangle[to] - triangle[from];
            let t = ((point - triangle[from]).dot(edge) / edge.length_squared()).clamp(0.0, 1.0);
            let mut barycentric = [0.0; 3];
            barycentric[from] = 1.0 - t;
            barycentric[to] = t;
            (triangle[from] + edge * t, barycentric)
        })
        .min_by(|(a, _), (b, _)| {
            a.distance_squared(point)
                .total_cmp(&b.distance_squared(point))
        })
}

struct ActivePair {
    cloth_triangle: usize,
    cloth_weights: [f32; 3],
    tissue_weights: [f32; 4],
    solver: BarycentricContact,
}

impl ActivePair {
    fn new(tissue_weights: [f32; 4], hit: TriangleHit) -> Self {
        Self {
            cloth_triangle: hit.id,
            cloth_weights: hit.barycentric,
            tissue_weights,
            solver: BarycentricContact {
                outward: hit.normal,
                clearance_m: CLEARANCE_M,
                compliance_m_per_n: 2.0e-8,
                multiplier: 0.0,
            },
        }
    }

    fn project(&mut self, cage: &mut [Vec3; 4], cloth: &mut [Vec3; 4]) {
        let triangle = TRIANGLES[self.cloth_triangle];
        let mut tissue = tissue_sample(*cage, self.tissue_weights);
        let mut garment = SurfaceSample {
            positions: triangle.map(|index| cloth[index]),
            inverse_mass: triangle.map(|index| CLOTH_INV_MASS[index]),
            barycentric: self.cloth_weights,
        };
        self.solver.project(&mut tissue, &mut garment, DT_S);
        *cage = tissue.positions;
        for (index, position) in triangle.into_iter().zip(garment.positions) {
            cloth[index] = position;
        }
    }
}

fn tissue_sample(positions: [Vec3; 4], barycentric: [f32; 4]) -> SurfaceSample<4> {
    SurfaceSample {
        positions,
        inverse_mass: CAGE_INV_MASS,
        barycentric,
    }
}

fn predict(
    positions: &mut [Vec3; 4],
    velocities: &[Vec3; 4],
    targets: [Vec3; 4],
    inverse_mass: [f32; 4],
    rate: f32,
) {
    for index in 0..4 {
        if inverse_mass[index] == 0.0 {
            positions[index] = targets[index];
        } else {
            let velocity = velocities[index];
            let acceleration = rate * rate * (targets[index] - positions[index]) - rate * velocity;
            positions[index] += (velocity + DT_S * acceleration) * DT_S;
        }
    }
}

fn restore_edges(
    positions: &mut [Vec3; 4],
    rest: &[Vec3; 4],
    inverse_mass: [f32; 4],
    edges: &[(usize, usize)],
    blend: f32,
) {
    for &(i, j) in edges {
        let mass_sum = inverse_mass[i] + inverse_mass[j];
        let offset = positions[j] - positions[i];
        let distance = offset.length();
        if mass_sum > 0.0 && distance > 1e-8 {
            let delta =
                offset * ((distance - rest[i].distance(rest[j])) * blend / (distance * mass_sum));
            positions[i] += delta * inverse_mass[i];
            positions[j] -= delta * inverse_mass[j];
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Initial,
    Compress,
    Dwell,
    Release,
    Separated,
}

fn driver(tick: usize) -> (f32, Phase) {
    let (depth, phase) = match tick {
        0..60 => (0.0, Phase::Initial),
        60..180 => ((tick - 60) as f32 / 120.0, Phase::Compress),
        180..300 => (1.0, Phase::Dwell),
        300..420 => (1.0 - (tick - 300) as f32 / 120.0, Phase::Release),
        _ => (0.0, Phase::Separated),
    };
    let eased = depth * depth * (3.0 - 2.0 * depth);
    (INITIAL_X_M - 0.020 * eased, phase)
}

struct Patch {
    cage: [Vec3; 4],
    cage_velocities: [Vec3; 4],
    cloth: [Vec3; 4],
    cloth_velocities: [Vec3; 4],
}

impl Patch {
    fn new() -> Self {
        Self {
            cage: CAGE,
            cage_velocities: [Vec3::ZERO; 4],
            cloth: CLOTH,
            cloth_velocities: [Vec3::ZERO; 4],
        }
    }

    fn step(&mut self, cloth_target_x: f32, contact_enabled: bool) -> [Option<ActivePair>; 3] {
        let old_cage = self.cage;
        let old_cloth = self.cloth;
        let cloth_targets = CLOTH.map(|point| Vec3::new(cloth_target_x, point.y, point.z));
        predict(
            &mut self.cage,
            &self.cage_velocities,
            CAGE,
            CAGE_INV_MASS,
            18.0,
        );
        predict(
            &mut self.cloth,
            &self.cloth_velocities,
            cloth_targets,
            CLOTH_INV_MASS,
            30.0,
        );

        let mut pairs = TISSUE_PROBES.map(|tissue_weights| {
            if !contact_enabled {
                return None;
            }
            let skin = tissue_sample(self.cage, tissue_weights).point();
            nearest_hit(&self.cloth, skin)
                .filter(|hit| (-0.030..=CLEARANCE_M + 0.002).contains(&hit.gap_m))
                .map(|hit| ActivePair::new(tissue_weights, hit))
        });
        for _ in 0..8 {
            restore_edges(&mut self.cage, &CAGE, CAGE_INV_MASS, &CAGE_EDGES, 0.03);
            restore_edges(&mut self.cloth, &CLOTH, CLOTH_INV_MASS, &CLOTH_EDGES, 0.45);
            for pair in pairs.iter_mut().flatten() {
                pair.project(&mut self.cage, &mut self.cloth);
            }
        }
        self.cage_velocities = std::array::from_fn(|i| (self.cage[i] - old_cage[i]) / DT_S);
        self.cloth_velocities = std::array::from_fn(|i| (self.cloth[i] - old_cloth[i]) / DT_S);
        pairs
    }

    fn minimum_gap(&self) -> f32 {
        TISSUE_PROBES
            .map(|weights| {
                let skin = tissue_sample(self.cage, weights).point();
                triangle_hits(&self.cloth, skin)
                    .map(|hit| hit.gap_m)
                    .min_by(f32::total_cmp)
                    .expect("probe under cloth patch")
            })
            .into_iter()
            .fold(f32::INFINITY, f32::min)
    }
}

fn signed_volume(p: [Vec3; 4]) -> f32 {
    (p[1] - p[0]).cross(p[2] - p[0]).dot(p[3] - p[0]) / 6.0
}

#[test]
fn secondary_motion_contact_patch_discovers_midpoint_seam_and_outer_edge() {
    let face = TRIANGLES[0].map(|index| CLOTH[index]);
    let centroid = (face[0] + face[1] + face[2]) / 3.0 - Vec3::X * 0.008;
    let hit = nearest_hit(&CLOTH, centroid).unwrap();
    assert_eq!(hit.id, 0);
    assert!(
        hit.barycentric
            .iter()
            .all(|&weight| (weight - 1.0 / 3.0).abs() < 1e-6)
    );
    let seam = CLOTH[0].midpoint(CLOTH[2]) - Vec3::X * 0.008;
    let hit = nearest_hit(&CLOTH, seam).unwrap();
    assert_eq!(hit.id, 0);
    assert_eq!(hit.barycentric, [0.5, 0.0, 0.5]);
    let outer = CLOTH[0].midpoint(CLOTH[1]) - Vec3::X * 0.008;
    let hit = nearest_hit(&CLOTH, outer - Vec3::Z * (EDGE_CAPTURE_M / 2.0)).unwrap();
    assert_eq!(hit.id, 0);
    assert_eq!(hit.barycentric, [0.5, 0.5, 0.0]);
    assert!(nearest_hit(&CLOTH, outer - Vec3::Z * (2.0 * EDGE_CAPTURE_M)).is_none());
}

#[test]
fn secondary_motion_contact_patch_compresses_dwells_and_releases_without_adhesion() {
    let mut coupled = Patch::new();
    let mut control = Patch::new();
    let initial_gap = coupled.minimum_gap();
    let mut minimum_gap = f32::INFINITY;
    let mut dwell_gap = f32::INFINITY;
    let mut control_gap = f32::INFINITY;
    let mut peak_tissue_inward = 0.0_f32;
    let mut peak_garment_lift = 0.0_f32;
    let mut minimum_volume_ratio = f32::INFINITY;
    let mut impulses = [0_usize; 2];
    let mut costs = [0_u128; STEP_COUNT];
    for (tick, cost) in costs.iter_mut().enumerate() {
        let (target, phase) = driver(tick);
        let start = Instant::now();
        let pairs = coupled.step(target, true);
        *cost = start.elapsed().as_nanos();
        control.step(target, false);
        let gap = coupled.minimum_gap();
        minimum_volume_ratio =
            minimum_volume_ratio.min(signed_volume(coupled.cage) / signed_volume(CAGE));
        assert!(TRIANGLES.into_iter().all(|triangle| {
            let [a, b, c] = triangle.map(|vertex| coupled.cloth[vertex]);
            (b - a).cross(c - a).x > 0.0
        }));
        minimum_gap = minimum_gap.min(gap);
        control_gap = control_gap.min(control.minimum_gap());
        if phase == Phase::Dwell {
            dwell_gap = dwell_gap.min(gap);
            let tissue = tissue_sample(coupled.cage, TISSUE_PROBES[2]).point();
            peak_tissue_inward = peak_tissue_inward.max(CAGE[0].x - tissue.x);
            peak_garment_lift = peak_garment_lift.max(coupled.cloth[1].x - control.cloth[1].x);
        }
        for pair in pairs.into_iter().flatten() {
            let pressed = pair.solver.multiplier > 0.0;
            if phase == Phase::Initial || (phase == Phase::Separated && tick >= 450) {
                assert!(!pressed, "unilateral contact grabbed separated material");
            }
            impulses[pair.cloth_triangle] += usize::from(pressed);
        }
    }
    let final_gap = coupled.minimum_gap();
    costs.sort_unstable();
    eprintln!(
        "cloth patch 600 steps at 240 Hz: initial {:.6} mm, min {:.6} mm, dwell {:.6} mm, final {:.6} mm, uncoupled min {:.6} mm; peak tissue in {:.4} mm, garment lift {:.4} mm; minimum volume ratio {minimum_volume_ratio:.5}; face contacts {impulses:?}; step p50 {:.2} us, p95 {:.2} us",
        initial_gap * 1_000.0,
        minimum_gap * 1_000.0,
        dwell_gap * 1_000.0,
        final_gap * 1_000.0,
        control_gap * 1_000.0,
        peak_tissue_inward * 1_000.0,
        peak_garment_lift * 1_000.0,
        costs[STEP_COUNT / 2 - 1] as f64 / 1_000.0,
        costs[STEP_COUNT * 95 / 100 - 1] as f64 / 1_000.0,
    );
    assert!((initial_gap - 0.008).abs() < 2e-7);
    assert!(minimum_gap >= 0.00195 && dwell_gap <= 0.0021);
    assert!(control_gap < -0.009);
    assert!(peak_tissue_inward > 0.001 && peak_garment_lift > 0.001);
    assert!(minimum_volume_ratio > 0.85);
    assert!(impulses.iter().all(|&count| count > 100));
    assert!((final_gap - initial_gap).abs() < 0.0002);
}
