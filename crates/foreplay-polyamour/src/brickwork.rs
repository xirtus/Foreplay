// SPDX-License-Identifier: MPL-2.0
//! Brick walls as a bricklayer leaves them (`foreplay-polyamour::brickwork`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`lay`] is the one call for a brick wall in any building crate. It lays real bricks in a real
//! bond through [`lay_wall`], then takes away the machine: soft, chipped edges, faces that are not
//! quite flat, every brick pushed, tipped and turned a little, courses that wander off the level,
//! a wall that swells and dips, and rough mortar sunk behind the faces, so that every joint throws
//! a shadow. The wander is one field over the whole building, so courses still meet at corners and
//! from storey to storey.
//!
//! Bricks and mortar panels are closed solids of clay and mortar. For the surface use Matsynth's
//! brick with [`PieceInstance::rand`](crate::building_pieces::PieceInstance) for the colour.

use crate::building_openings::WallFrame;
use crate::building_pieces::{
    PieceError, PieceMesh, PieceSet, PieceVertex, WallCover, WallCoverSpec, WallEnd, lay_wall,
};
use bevy_math::{DMat3, DVec2, DVec3};

/// How the wall was built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hand {
    /// 0 is a machine-made wall, 1 a street front of the 1890s, 2 a farm building.
    pub amount: f64,
    /// Where the wall frame's own zero stands in the building, Z up, and how it is turned. Walls
    /// of one building given in building space leave both at zero.
    pub origin: DVec3,
    pub yaw: f64,
    /// The same for all walls of one building.
    pub seed: u64,
}

impl Hand {
    #[must_use]
    pub const fn new(amount: f64, seed: u64) -> Self {
        Self {
            amount,
            origin: DVec3::ZERO,
            yaw: 0.0,
            seed,
        }
    }

    /// How far the wall is out of true at a place in the building: up, and outwards. Metres.
    #[must_use]
    pub fn wander(&self, p: DVec3) -> DVec2 {
        let q = |scale: DVec3, s: u64| {
            0.68 * smooth(p / scale, self.seed ^ s)
                + 0.32 * smooth(p / scale * 2.3, self.seed ^ s ^ 77)
        };
        DVec2::new(
            q(DVec3::new(1.9, 1.9, 1.3), 11) * 0.0075,
            q(DVec3::new(1.5, 1.5, 1.1), 23) * 0.0095,
        ) * self.amount
    }

    fn place(&self, p: DVec3) -> DVec3 {
        self.origin + DMat3::from_rotation_z(self.yaw) * p
    }
}

/// A wall of bricks and the mortar that holds them.
#[derive(Clone, Debug, Default)]
pub struct Brickwork {
    /// The bricks. `backing` holds all mortar in one mesh, for those who need no pieces of it.
    pub bricks: PieceSet,
    /// The same mortar in closed panels of about a metre.
    pub mortar: Vec<PieceMesh>,
}

fn lattice(x: i64, y: i64, z: i64, seed: u64) -> f64 {
    let mut h = seed
        ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (z as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// Smooth noise between -1 and 1.
fn smooth(p: DVec3, seed: u64) -> f64 {
    let i = p.floor();
    let f = p - i;
    let f = f * f * f * (f * (f * 6.0 - DVec3::splat(15.0)) + DVec3::splat(10.0));
    let mut sum = 0.0;
    for k in 0..8i64 {
        let o = [k & 1, k >> 1 & 1, k >> 2];
        let w = (0..3)
            .map(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] })
            .product::<f64>();
        sum += w * lattice(
            i.x as i64 + o[0],
            i.y as i64 + o[1],
            i.z as i64 + o[2],
            seed,
        );
    }
    sum
}

/// Lays a brick wall by hand. The first five arguments are those of [`lay_wall`]; how uneven the
/// single bricks are is set by `hand`, not by the spec's `wobble`. The spec's `recess` is where a
/// neat joint would lie; by hand it is raked deeper. `back` is how far behind the wall's face the
/// mortar ends.
///
/// # Errors
/// Those of [`lay_wall`].
pub fn lay(
    frame: &WallFrame,
    outline: &[DVec2],
    openings: &[Vec<DVec2>],
    spec: &WallCoverSpec,
    hand: &Hand,
    back: f64,
    seed: u64,
) -> Result<Brickwork, PieceError> {
    let mut spec = spec.clone();
    spec.wobble = 1.0 + 1.5 * hand.amount.clamp(0.0, 3.0);
    let mut bricks = lay_wall(frame, outline, openings, &spec, seed)?;
    let along = frame.along.normalize_or_zero();
    let out = -frame.inward.normalize_or_zero().extend(0.0);
    let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
    for p in outline {
        (lo, hi) = (lo.min(*p), hi.max(*p));
    }
    // corners are built up first with a plumb line, and are true
    let plumb = |u: f64| {
        let near = |e: WallEnd, d: f64| {
            if matches!(e, WallEnd::Corner { .. }) {
                let t = (d / 0.55).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            } else {
                1.0
            }
        };
        near(spec.ends[0], u - lo.x) * near(spec.ends[1], hi.x - u)
    };
    let shift = |p: DVec3| {
        let u = (p.truncate() - frame.origin).dot(along);
        let w = hand.wander(hand.place(p));
        DVec2::new(w.x, w.y * plumb(u))
    };
    for i in &mut bricks.instances {
        let at = DVec3::from([0, 1, 2].map(|k| f64::from(i.m[k][3])));
        let s = shift(at);
        // lies along the course as it rises and falls
        let e = 0.08;
        let step = along.extend(0.0) * e;
        let d = (shift(at + step) - shift(at - step)) / (2.0 * e);
        let axis = along.extend(0.0);
        let turn = DMat3::from_axis_angle(out.cross(axis).normalize_or(DVec3::Z), -d.y)
            * DMat3::from_axis_angle(-axis.cross(DVec3::Z).normalize_or(out), -d.x);
        let old =
            DMat3::from_cols_array_2d(&[0, 1, 2].map(|c| [0, 1, 2].map(|r| f64::from(i.m[r][c]))));
        let new = turn * old;
        let to = at + DVec3::Z * s.x + out * s.y;
        for r in 0..3 {
            i.m[r] = [
                new.x_axis[r] as f32,
                new.y_axis[r] as f32,
                new.z_axis[r] as f32,
                to[r] as f32,
            ];
        }
    }
    let (recess, joint) = match spec.cover {
        WallCover::Brick { recess, joint, .. } => (recess, joint),
        WallCover::LapSiding { .. } => {
            return Ok(Brickwork {
                bricks,
                mortar: Vec::new(),
            });
        }
    };
    let mortar = if hand.amount > 0.0 {
        let deep = recess + (0.0045 * hand.amount).min(joint);
        beds(frame, outline, openings, hand, [deep, back], &|p| {
            shift(p).y
        })
    } else {
        beds(frame, outline, openings, hand, [recess, back], &|_| 0.0)
    };
    let mut all = PieceMesh::default();
    for m in &mortar {
        let first = all.vertices.len() as u32;
        all.vertices.extend_from_slice(&m.vertices);
        all.indices.extend(m.indices.iter().map(|i| first + i));
    }
    bricks.backing = all;
    Ok(Brickwork { bricks, mortar })
}

/// Mortar panels round the openings, rough in front and flat behind. `deep` is the depth of the
/// face and of the back behind the face of the wall.
fn beds(
    frame: &WallFrame,
    outline: &[DVec2],
    openings: &[Vec<DVec2>],
    hand: &Hand,
    deep: [f64; 2],
    swell: &dyn Fn(DVec3) -> f64,
) -> Vec<PieceMesh> {
    let span = |p: &[DVec2]| {
        p.iter()
            .fold((DVec2::MAX, DVec2::MIN), |a, q| (a.0.min(*q), a.1.max(*q)))
    };
    let (lo, hi) = span(outline);
    // a gable is filled in steps that follow its slope
    let boxy = {
        let a: f64 = (0..outline.len())
            .map(|i| outline[i].perp_dot(outline[(i + 1) % outline.len()]))
            .sum::<f64>()
            * 0.5;
        a > (hi.x - lo.x) * (hi.y - lo.y) * 0.999
    };
    let holes: Vec<(DVec2, DVec2)> = openings
        .iter()
        .filter(|o| o.len() > 2)
        .map(|o| span(o))
        .collect();
    let mut xs = vec![lo.x, hi.x];
    xs.extend(
        holes
            .iter()
            .flat_map(|h| [h.0.x, h.1.x])
            .filter(|x| *x > lo.x && *x < hi.x),
    );
    if !boxy {
        xs.extend(outline.iter().map(|p| p.x));
    }
    xs.sort_by(f64::total_cmp);
    let most = if boxy { 1.1 } else { 0.12 };
    let xs: Vec<f64> = xs
        .windows(2)
        .flat_map(|w| {
            let n = ((w[1] - w[0]) / most).ceil().max(1.0);
            (0..n as usize).map(move |k| w[0] + (w[1] - w[0]) * k as f64 / n)
        })
        .chain([hi.x])
        .collect();
    // lowest and highest of the wall over a place along it
    let reach = |x: f64| {
        let mut r = (f64::MAX, f64::MIN);
        for i in 0..outline.len() {
            let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
            if (a.x - x) * (b.x - x) < 0.0 {
                let y = a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x);
                r = (r.0.min(y), r.1.max(y));
            }
        }
        r
    };
    let mut out = Vec::new();
    for c in xs.windows(2).filter(|c| c[1] - c[0] > 1e-3) {
        let mid = (c[0] + c[1]) * 0.5;
        let mut bands = vec![if boxy {
            (lo.y, hi.y)
        } else {
            let (a, b) = (reach(c[0] + 1e-4), reach(c[1] - 1e-4));
            (a.0.max(b.0), a.1.min(b.1))
        }];
        for (a, b) in holes.iter().filter(|h| mid > h.0.x && mid < h.1.x) {
            bands = bands
                .into_iter()
                .flat_map(|(p, q)| [(p, q.min(a.y)), (p.max(b.y), q)])
                .filter(|(p, q)| q - p > 1e-3)
                .collect();
        }
        for (a, b) in bands.into_iter().filter(|(a, b)| b - a > 1e-3) {
            let n = ((b - a) / 1.1).ceil().max(1.0) as usize;
            for k in 0..n {
                let z = [k, k + 1].map(|k| a + (b - a) * k as f64 / n as f64);
                out.push(bed(frame, [c[0], c[1]], z, hand, deep, swell));
            }
        }
    }
    out
}

/// One closed panel of mortar.
fn bed(
    frame: &WallFrame,
    x: [f64; 2],
    z: [f64; 2],
    hand: &Hand,
    deep: [f64; 2],
    swell: &dyn Fn(DVec3) -> f64,
) -> PieceMesh {
    let cell = if hand.amount > 0.0 { 0.034 } else { 9.0 };
    let n = [x, z].map(|r| ((r[1] - r[0]) / cell).ceil().max(1.0) as usize);
    let face = |i: usize, j: usize| {
        let (u, v) = (
            x[0] + (x[1] - x[0]) * i as f64 / n[0] as f64,
            z[0] + (z[1] - z[0]) * j as f64 / n[1] as f64,
        );
        let p = frame.at(u, v, 0.0);
        let q = hand.place(p);
        // the trowel leaves it proud here and hollow there
        let rough =
            smooth(q / 0.041, hand.seed ^ 5) * 0.0021 + smooth(q / 0.19, hand.seed ^ 6) * 0.0016;
        let d = deep[0] - swell(p) + rough * hand.amount.min(1.5);
        frame.at(u, v, d.clamp(0.0025, (deep[1] - 0.004).max(0.003)))
    };
    let mut m = PieceMesh::default();
    let mut put = |m: &mut PieceMesh, p: DVec3, n: DVec3| {
        m.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.normalize_or(DVec3::Z).as_vec3().to_array(),
            uv: [
                (p.truncate() - frame.origin).dot(frame.along) as f32,
                p.z as f32,
            ],
            edge: 0.0,
        });
        m.vertices.len() as u32 - 1
    };
    for j in 0..=n[1] {
        for i in 0..=n[0] {
            let across = face((i + 1).min(n[0]), j) - face(i.saturating_sub(1), j);
            let up = face(i, (j + 1).min(n[1])) - face(i, j.saturating_sub(1));
            put(&mut m, face(i, j), across.cross(up));
        }
    }
    let w = n[0] as u32 + 1;
    for j in 0..n[1] as u32 {
        for i in 0..n[0] as u32 {
            let a = j * w + i;
            m.indices.extend([a, a + 1, a + w + 1, a, a + w + 1, a + w]);
        }
    }
    // rim, counter-clockwise seen from outside, and the back
    let rim: Vec<(usize, usize)> = (0..n[0])
        .map(|i| (i, 0))
        .chain((0..n[1]).map(|j| (n[0], j)))
        .chain((0..n[0]).map(|i| (n[0] - i, n[1])))
        .chain((0..n[1]).map(|j| (0, n[1] - j)))
        .collect();
    let behind = |(i, j): (usize, usize)| {
        frame.at(
            x[0] + (x[1] - x[0]) * i as f64 / n[0] as f64,
            z[0] + (z[1] - z[0]) * j as f64 / n[1] as f64,
            deep[1],
        )
    };
    let inward = frame.inward.extend(0.0);
    for k in 0..rim.len() {
        let (a, b) = (rim[k], rim[(k + 1) % rim.len()]);
        let (pa, pb, qa, qb) = (face(a.0, a.1), face(b.0, b.1), behind(a), behind(b));
        let nor = (qb - qa).cross(-inward);
        let v = [pa, qa, qb, pb].map(|p| put(&mut m, p, nor));
        m.indices.extend([v[0], v[1], v[2], v[0], v[2], v[3]]);
    }
    let c = put(
        &mut m,
        frame.at((x[0] + x[1]) * 0.5, (z[0] + z[1]) * 0.5, deep[1]),
        inward,
    );
    let ring: Vec<u32> = rim
        .iter()
        .map(|r| put(&mut m, behind(*r), inward))
        .collect();
    for k in 0..ring.len() {
        m.indices.extend([c, ring[(k + 1) % ring.len()], ring[k]]);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_pieces::BrickBond;
    use std::collections::HashMap;

    fn frame() -> WallFrame {
        WallFrame {
            origin: DVec2::new(2.0, 1.0),
            along: DVec2::X,
            inward: DVec2::Y,
        }
    }

    fn rect(a: DVec2, b: DVec2) -> Vec<DVec2> {
        vec![a, DVec2::new(b.x, a.y), b, DVec2::new(a.x, b.y)]
    }

    fn wall(amount: f64) -> Brickwork {
        let hole = rect(DVec2::new(1.0, 0.8), DVec2::new(2.0, 2.2));
        lay(
            &frame(),
            &rect(DVec2::ZERO, DVec2::new(4.0, 3.0)),
            &[hole],
            &WallCoverSpec::brick(BrickBond::Flemish),
            &Hand::new(amount, 7),
            0.09,
            3,
        )
        .unwrap()
    }

    #[test]
    fn mortar_is_closed_and_faces_outwards() {
        for m in wall(1.0).mortar {
            let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
            let at = |i: u32| {
                m.vertices[i as usize]
                    .pos
                    .map(|v| (f64::from(v) * 1e5).round() as i64)
            };
            let mut volume = 0.0;
            for t in m.indices.chunks_exact(3) {
                let p =
                    [0, 1, 2].map(|k| DVec3::from(m.vertices[t[k] as usize].pos.map(f64::from)));
                volume += p[0].dot(p[1].cross(p[2])) / 6.0;
                for k in 0..3 {
                    *edges.entry((at(t[k]), at(t[(k + 1) % 3]))).or_default() += 1;
                }
            }
            assert!(volume > 0.0, "{volume}");
            for ((a, b), n) in &edges {
                assert_eq!(edges.get(&(*b, *a)), Some(n));
            }
        }
    }

    #[test]
    fn every_brick_is_closed() {
        for m in wall(1.0)
            .bricks
            .shapes
            .iter()
            .flat_map(|s| &s.lods)
            .map(|l| &l.mesh)
        {
            let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
            let at = |i: u32| {
                m.vertices[i as usize]
                    .pos
                    .map(|v| (f64::from(v) * 1e6).round() as i64)
            };
            for t in m.indices.chunks_exact(3) {
                for k in 0..3 {
                    *edges.entry((at(t[k]), at(t[(k + 1) % 3]))).or_default() += 1;
                }
            }
            for ((a, b), n) in &edges {
                assert!(
                    a == b || edges.get(&(*b, *a)) == Some(n),
                    "{:#?}",
                    m.vertices.iter().map(|v| v.pos).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn bricks_shift_but_keep_their_joints() {
        let (a, b) = (wall(0.0), wall(1.0));
        assert_eq!(a.bricks.instances.len(), b.bricks.instances.len());
        let at = |s: &Brickwork, i: usize| {
            DVec3::from([0, 1, 2].map(|k| f64::from(s.bricks.instances[i].m[k][3])))
        };
        let d: Vec<DVec3> = (0..a.bricks.instances.len())
            .map(|i| at(&b, i) - at(&a, i))
            .collect();
        let rms = (d.iter().map(|d| d.length_squared()).sum::<f64>() / d.len() as f64).sqrt();
        assert!(rms > 0.002 && rms < 0.012, "{rms}");
        assert!(d.iter().all(|d| d.length() < 0.03));
        // the course above never sinks into the one below
        for i in 0..d.len() {
            for j in 0..d.len() {
                let (p, q) = (at(&a, i), at(&a, j));
                if (p.x - q.x).abs() < 0.1 && (q.z - p.z - 0.075).abs() < 1e-3 {
                    assert!((d[j].z - d[i].z).abs() < 0.005);
                }
            }
        }
    }
}
