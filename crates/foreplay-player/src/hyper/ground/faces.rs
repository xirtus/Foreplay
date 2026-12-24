// SPDX-License-Identifier: MPL-2.0
//! Mirrors CTF_UseComplexAsSimple (BodySetupEnums.h). The coarse hull of
//! SM_GDS_MapTravel_ValleyRelief closes the entire valley. For this mode,
//! index actual mounted triangles in world metres once at level creation.
//! Column queries share the simulation's capsule and sight-line path.
use super::*;
use bevy_math::{Vec2, Vec3Swizzles};

const STEP: f32 = 1.5;
const CONTACT: f32 = 0.05;
const MAX_FACES: usize = 250_000;
const MAX_REFERENCES: usize = 2_000_000;
fn bucket(p: Vec2) -> (i32, i32) {
    ((p.x / STEP).floor() as i32, (p.y / STEP).floor() as i32)
}

#[derive(Debug)]
enum Face {
    Incline {
        a: Vec3,
        u: Vec3,
        v: Vec3,
        inv: f32,
        slope: f32,
    },
    Side {
        origin: Vec2,
        along: Vec2,
        projected: [Vec2; 3],
    },
}
impl Face {
    fn new([a, b, c]: [Vec3; 3], orientation: f32) -> Option<Self> {
        let u = b - a;
        let v = c - a;
        let normal = u.cross(v).try_normalize()?;
        if normal.y.abs() > 0.0001 {
            return Some(Self::Incline {
                a,
                u,
                v,
                inv: u.xz().perp_dot(v.xz()).recip(),
                slope: normal.y * orientation,
            });
        }
        // A nearly edge-on face has no stable projection on XZ. Intersect
        // its actual vertical cross-section, preserving triangular doorways.
        let edge = [u.xz(), v.xz(), (b - c).xz()]
            .into_iter()
            .max_by(|u, v| u.length_squared().total_cmp(&v.length_squared()))?;
        let along = edge.try_normalize()?;
        let origin = a.xz();
        let projected = [a, b, c].map(|p| Vec2::new((p.xz() - origin).dot(along), p.y));
        Some(Self::Side {
            origin,
            along,
            projected,
        })
    }

    fn cut(&self, p: Vec2) -> Option<(f32, f32, f32)> {
        match *self {
            Self::Incline {
                a,
                u,
                v,
                inv,
                slope,
            } => {
                let w = p - a.xz();
                let q = w.perp_dot(v.xz()) * inv;
                let r = u.xz().perp_dot(w) * inv;
                if q < -1e-5 || r < -1e-5 || q + r > 1.00001 {
                    return None;
                }
                let y = a.y + u.y * q + v.y * r;
                Some((y - 0.015, y, slope))
            }
            Self::Side {
                origin,
                along,
                projected: t,
            } => {
                let delta = p - origin;
                if along.perp_dot(delta).abs() > CONTACT {
                    return None;
                }
                let s = along.dot(delta);
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    if (b.x - a.x).abs() < 1e-6 {
                        continue;
                    }
                    let f = (s - a.x) / (b.x - a.x);
                    if (-1e-5..=1.00001).contains(&f) {
                        let y = a.y + (b.y - a.y) * f;
                        lo = lo.min(y);
                        hi = hi.max(y);
                    }
                }
                (lo <= hi).then_some((lo, hi, 0.))
            }
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Grid {
    faces: Vec<Face>,
    cells: BTreeMap<(i32, i32), Vec<u32>>,
    refs: usize,
}
impl Grid {
    pub(super) fn len(&self) -> usize {
        self.faces.len()
    }

    pub(super) fn add(&mut self, model: Mat4, bytes: &[u8]) -> Result<(), String> {
        let mesh = mesh::decode(bytes)?;
        let det = model.determinant();
        if !det.is_finite() || det == 0. || self.faces.len() + mesh.indices.len() / 12 > MAX_FACES {
            return Err("Invalid or excessive mesh collision".into());
        }
        let before = self.faces.len();
        for tri in mesh.faces() {
            // The basis change from the source's left-handed world reflects
            // winding. Instance reflection must reverse that correction.
            self.push(tri.map(|p| model.transform_point3(p)), -det.signum())?;
        }
        if before == self.faces.len() {
            return Err("No valid contact faces".into());
        }
        Ok(())
    }

    fn push(&mut self, tri: [Vec3; 3], orientation: f32) -> Result<(), String> {
        if !tri
            .iter()
            .all(|p| p.is_finite() && p.abs().max_element() < 1e6)
        {
            return Err("Invalid contact point".into());
        }
        let Some(f) = Face::new(tri, orientation) else {
            return Ok(());
        };
        let [a, b, c] = tri.map(|p| p.xz());
        let first = bucket(a.min(b).min(c) - Vec2::splat(CONTACT));
        let last = bucket(a.max(b).max(c) + Vec2::splat(CONTACT));
        let cells = i64::from(last.0 - first.0 + 1) * i64::from(last.1 - first.1 + 1);
        if cells > 8192 || self.refs + cells as usize > MAX_REFERENCES {
            return Err("Excessive triangle area".into());
        }
        self.refs += cells as usize;
        let idx = self.faces.len() as u32;
        self.faces.push(f);
        for ix in first.0..=last.0 {
            for iz in first.1..=last.1 {
                self.cells.entry((ix, iz)).or_default().push(idx);
            }
        }
        Ok(())
    }

    pub(super) fn column(&self, x: f32, z: f32) -> impl Iterator<Item = (f32, f32, f32)> + '_ {
        let p = Vec2::new(x, z);
        self.cells
            .get(&bucket(p))
            .into_iter()
            .flatten()
            .filter_map(move |&i| self.faces[i as usize].cut(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slope_opening_and_vertical_side() {
        let mut g = Grid::default();
        g.push([Vec3::ZERO, vec3(0., 0., 4.), vec3(4., 1., 0.)], 1.)
            .unwrap();
        let (lo, hi, slope) = g.column(2., 0.5).next().unwrap();
        assert!((hi - 0.5).abs() < 1e-5 && lo < hi && slope > 0.96);
        assert!(g.column(2.1, 2.).next().is_none());
        g.push(
            [vec3(-4., 0., 1.), vec3(-4., 3., 1.), vec3(-1., 0., 1.)],
            1.,
        )
        .unwrap();
        let (lo, hi, _) = g.column(-2., 1.01).next().unwrap();
        assert!((hi - 1.).abs() < 1e-5 && lo.abs() < 1e-5);
        assert!(g.column(-2., 1.1).next().is_none());
        for m in [f32::NAN, 1e10, 1e5] {
            assert!(g.push([Vec3::ZERO, Vec3::X * m, Vec3::Z * m], 1.).is_err())
        }
    }
}
