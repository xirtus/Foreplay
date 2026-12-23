//! Hair-on-head contact solve for every authored curve (G5-4).
//!
//! DeepSeek's round-80 receipt corrected a 1,000-strand sample only: control
//! points closer than 0.25 mm to (or behind) the nearest head triangle were
//! pushed out along its normal to +0.25 mm, and every root was snapped onto
//! the surface. The rest of the 68,005 curves kept poking into the scalp.
//!
//! This runs the same rule once at the rest pose for all curves, against the
//! head mesh, and keeps the offsets per source curve so every LOD tier gets
//! them by the same curve sampling `AuthoredGroom::strands_at_pose` uses.
//! Off switch: `FOREPLAY_PERSONA_HAIR_CONTACT=0`.

use foreplay_persona::HairStrand;
use foreplay_persona::garment_contact::GarmentContactSurface;
use std::collections::HashSet;

use bevy_math::{IVec3, Vec3};

use super::hair_fill::root_frame;

/// Same margin as the round-80 receipt.
pub(super) const MARGIN_M: f32 = 0.000_25;

pub(super) fn enabled() -> bool {
    std::env::var("FOREPLAY_PERSONA_HAIR_CONTACT").as_deref() != Ok("0")
}

/// The head surface, with a coarse map of the space near it: most hair hangs
/// free, and skipping those points makes the solve many times faster.
pub(super) struct Skin {
    surface: GarmentContactSurface,
    near: HashSet<IVec3>,
}

/// Points further than this from every head vertex are left alone. The
/// deepest strand in DeepSeek's probe was 7.7 mm under the skin.
const NEAR_M: f32 = 0.012;

impl Skin {
    pub(super) fn new(positions: &[Vec3], faces: &[[u32; 3]]) -> Option<Self> {
        let surface = GarmentContactSurface::try_new(positions, faces).ok()?;
        let mut near = HashSet::new();
        for &position in positions {
            let cell = near_cell(position);
            for z in -1..=1 {
                for y in -1..=1 {
                    for x in -1..=1 {
                        near.insert(cell + IVec3::new(x, y, z));
                    }
                }
            }
        }
        Some(Self { surface, near })
    }
}

/// `items.iter().map(f)` on every core, in order.
pub(super) fn parallel_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    let chunk = items.len().div_ceil(threads).max(1);
    let f = &f;
    std::thread::scope(|scope| {
        let workers: Vec<_> = items
            .chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().map(f).collect::<Vec<R>>()))
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("hair worker"))
            .collect()
    })
}

fn near_cell(point: Vec3) -> IVec3 {
    (point / NEAR_M).floor().as_ivec3()
}

/// Offsets of one source curve, in its root frame (they turn with the head).
#[derive(Clone, Debug, Default)]
pub(super) struct CurveContact {
    pub(super) root: Vec3,
    /// (control point index, offset)
    pub(super) points: Vec<(u32, Vec3)>,
}

#[derive(Debug, Default)]
pub(super) struct HairContact {
    curves: Vec<CurveContact>,
    pub(super) pushed_points: usize,
}

impl HairContact {
    /// Solve every strand of `rest` (curve order) against the head.
    pub(super) fn solve(rest: &[HairStrand], skin: &Skin) -> Self {
        let solve = |strand: &HairStrand| {
            let to_local = root_frame(strand).transpose();
            let mut contact = solve_strand(skin, strand);
            contact.root = to_local * contact.root;
            for (_, offset) in &mut contact.points {
                *offset = to_local * *offset;
            }
            contact
        };
        let curves = parallel_map(rest, solve);
        let pushed_points = curves.iter().map(|curve| curve.points.len()).sum();
        Self {
            curves,
            pushed_points,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.curves.is_empty()
    }

    /// Apply to strands sampled from `curve_count` curves the way
    /// `strands_at_pose` samples them (rendered i = curve i*n/rendered).
    /// Returns (points moved, roots moved).
    pub(super) fn apply(&self, strands: &mut [HairStrand], curve_count: usize) -> (usize, usize) {
        let rendered = strands.len();
        if rendered == 0 || self.curves.len() != curve_count {
            return (0, 0);
        }
        let (mut points, mut roots) = (0, 0);
        for (index, strand) in strands.iter_mut().enumerate() {
            let curve = (index as u64 * curve_count as u64 / rendered as u64) as usize;
            let Some(contact) = self.curves.get(curve) else {
                continue;
            };
            let frame = root_frame(strand);
            if contact.root != Vec3::ZERO {
                strand.root_pos += frame * contact.root;
                roots += 1;
            }
            for &(point, offset) in &contact.points {
                if let Some(target) = strand.control_points.get_mut(point as usize) {
                    *target += frame * offset;
                    points += 1;
                }
            }
        }
        (points, roots)
    }
}

fn signed_distance(surface: &GarmentContactSurface, point: Vec3) -> Option<(f32, Vec3)> {
    let closest = surface.closest_point_within(point, f64::from(NEAR_M))?;
    let distance = closest.distance_m as f32;
    let signed = if (point - closest.point).dot(closest.normal) < 0.0 {
        -distance
    } else {
        distance
    };
    Some((signed, closest.normal))
}

/// Move one strand out of the head and its root onto the skin.
pub(super) fn settle(skin: &Skin, strand: &mut HairStrand) {
    let contact = solve_strand(skin, strand);
    strand.root_pos += contact.root;
    for (index, offset) in contact.points {
        strand.control_points[index as usize] += offset;
    }
}

fn solve_strand(skin: &Skin, strand: &HairStrand) -> CurveContact {
    let root = skin
        .surface
        .closest_point_within(strand.root_pos, f64::from(NEAR_M))
        .map(|closest| closest.point - strand.root_pos)
        .unwrap_or(Vec3::ZERO);
    let mut points = Vec::new();
    for (index, &point) in strand.control_points.iter().enumerate() {
        if !skin.near.contains(&near_cell(point)) {
            continue;
        }
        let Some((signed, normal)) = signed_distance(&skin.surface, point) else {
            continue;
        };
        if signed < MARGIN_M {
            points.push((index as u32, normal * (MARGIN_M - signed)));
        }
    }
    CurveContact { root, points }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        // A 2 cm square at y = 0 facing +Y.
        let p = vec![
            Vec3::new(-0.01, 0.0, -0.01),
            Vec3::new(0.01, 0.0, -0.01),
            Vec3::new(0.01, 0.0, 0.01),
            Vec3::new(-0.01, 0.0, 0.01),
        ];
        (p, vec![[0, 2, 1], [0, 3, 2]])
    }

    fn strand(points: &[Vec3]) -> HairStrand {
        HairStrand {
            root_pos: Vec3::new(0.0, 0.0003, 0.0),
            root_normal: Vec3::Y,
            control_points: points.to_vec(),
            widths: vec![0.00005; points.len()],
            ..Default::default()
        }
    }

    #[test]
    fn points_inside_or_too_close_end_on_the_margin_and_roots_on_the_surface() {
        let (positions, faces) = quad();
        let rest = vec![strand(&[
            Vec3::new(0.0, 0.0003, 0.0),
            Vec3::new(0.001, -0.002, 0.0),
            Vec3::new(0.002, 0.0001, 0.0),
            Vec3::new(0.003, 0.004, 0.0),
        ])];
        let contact = HairContact::solve(&rest, &Skin::new(&positions, &faces).unwrap());
        let mut out = rest.clone();
        let (points, roots) = contact.apply(&mut out, 1);
        assert_eq!((points, roots), (2, 1));
        assert!(out[0].root_pos.y.abs() < 1e-7);
        assert!((out[0].control_points[1].y - MARGIN_M).abs() < 1e-6);
        assert!((out[0].control_points[2].y - MARGIN_M).abs() < 1e-6);
        assert_eq!(out[0].control_points[0], rest[0].control_points[0]);
        assert_eq!(out[0].control_points[3], rest[0].control_points[3]);
    }

    #[test]
    fn lower_tiers_take_the_offsets_of_the_curves_they_keep() {
        let (positions, faces) = quad();
        let inside = |x: f32| strand(&[Vec3::new(x, -0.001, 0.0)]);
        let outside = |x: f32| strand(&[Vec3::new(x, 0.003, 0.0)]);
        let rest = vec![inside(0.0), outside(0.001), inside(0.002), outside(0.003)];
        let contact = HairContact::solve(&rest, &Skin::new(&positions, &faces).unwrap());
        // Half budget keeps curves 0 and 2, both inside.
        let mut half = vec![rest[0].clone(), rest[2].clone()];
        assert_eq!(contact.apply(&mut half, 4).0, 2);
        assert!(half.iter().all(|s| (s.control_points[0].y - MARGIN_M).abs() < 1e-6));
    }

    /// The solve must reproduce DeepSeek's round-80 numbers on the strands
    /// that receipt sampled, then clear every other curve too.
    #[test]
    fn matches_the_round80_receipt_on_tina_and_clears_every_curve() {
        use foreplay_persona::authored_groom::{AUTHORED_GROOM_ALL_CURVES, AuthoredGroom};
        use foreplay_persona::contact_correction::ContactCorrectionReceipt;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-tina-g1-runtime");
        let (glb, binding, curves) =
            (dir.join("Character.glb"), dir.join("groom/Roots.pgbind"), dir.join("groom/Curves.pgdraw"));
        if ![&glb, &binding, &curves].iter().all(|path| path.is_file()) {
            foreplay_persona::fixtures::skip_or_fail("skipping Tina hair contact: files absent");
            return;
        }
        let bytes = std::fs::read(&glb).unwrap();
        let asset = foreplay_assets::glb::load_glb_or_gltf_bytes(&bytes).unwrap();
        let head = asset.meshes.iter().find(|mesh| mesh.name.as_deref() == Some("Head")).unwrap();
        let head = &head.primitives[0];
        let positions: Vec<Vec3> = head.positions.iter().map(|&p| Vec3::from_array(p)).collect();
        let faces: Vec<[u32; 3]> =
            head.indices.as_ref().unwrap().chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let groom = AuthoredGroom::from_bytes(
            &bytes,
            &std::fs::read(binding).unwrap(),
            &std::fs::read(curves).unwrap(),
        )
        .unwrap();
        let skin = Skin::new(&positions, &faces).unwrap();
        let receipt = ContactCorrectionReceipt::from_json_str(
            &std::fs::read_to_string(
                root.join("docs/persona/research/g5-4-contact-correction-receipt-round80.json"),
            )
            .unwrap(),
        )
        .unwrap();

        let before = groom.strands_at_pose(&positions, receipt.root_offsets.len()).unwrap();
        let (mut ours, mut theirs) = (before.clone(), before.clone());
        ours.iter_mut().for_each(|strand| settle(&skin, strand));
        receipt.apply_to_strands(&mut theirs).unwrap();
        let mut worst_root = 0.0_f32;
        for (a, b) in ours.iter().zip(&theirs) {
            worst_root = worst_root.max(a.root_pos.distance(b.root_pos));
        }
        let moved = |set: &[HairStrand]| {
            let mut out = std::collections::BTreeSet::new();
            for (i, (new, old)) in set.iter().zip(&before).enumerate() {
                for (j, (a, b)) in new.control_points.iter().zip(&old.control_points).enumerate() {
                    if a != b {
                        out.insert((i, j));
                    }
                }
            }
            out
        };
        let (our_set, their_set) = (moved(&ours), moved(&theirs));
        let shared: Vec<_> = our_set.intersection(&their_set).collect();
        let far = shared
            .iter()
            .filter(|&&&(i, j)| {
                ours[i].control_points[j].distance(theirs[i].control_points[j]) > 0.000_01
            })
            .count();
        eprintln!(
            "receipt points {} ours {} shared {} differing >0.01 mm {far}, worst root {:.5} mm",
            their_set.len(), our_set.len(), shared.len(), worst_root * 1000.0
        );

        let mut all = groom.strands_at_pose(&positions, AUTHORED_GROOM_ALL_CURVES).unwrap();
        let deep = |strands: &[HairStrand]| {
            parallel_map(strands, |strand| {
                strand
                    .control_points
                    .iter()
                    .filter_map(|&point| signed_distance(&skin.surface, point))
                    .filter(|&(signed, _)| signed < -0.000_5)
                    .count()
            })
            .into_iter()
            .sum::<usize>()
        };
        let deep_before = deep(&all);
        let contact = HairContact::solve(&all, &skin);
        let count = all.len();
        contact.apply(&mut all, count);
        let deep_after = deep(&all);
        eprintln!("all curves: deeper than 0.5 mm {deep_before} -> {deep_after}, pushed {}", contact.pushed_points);
        assert!(worst_root < 0.000_01);
        assert_eq!(far, 0);
        assert!(shared.len() * 10 >= their_set.len() * 9);
        assert!(deep_before > 1000 && deep_after * 100 < deep_before);
    }
}
