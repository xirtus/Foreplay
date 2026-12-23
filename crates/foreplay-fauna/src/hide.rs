//! Any mesh hung on an animal's bones, for skins that were grown elsewhere.

use crate::plan::Bone;
use bevy_math::{Mat3, Quat, Vec3};

/// Points and normals of a standing animal, each tied to up to four bones.
#[derive(Clone, Debug, Default)]
pub struct Hide {
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub bones: Vec<([u8; 4], [f32; 4])>,
}

impl Hide {
    /// Hands every point and normal to `put` as they are in a pose of
    /// [`crate::Walker::pose`]; `rest` are the bones it stands on.
    pub fn posed(
        &self,
        rest: &[Bone],
        pose: &[(Quat, Vec3)],
        mut put: impl FnMut(usize, Vec3, Vec3),
    ) {
        let turns: Vec<_> = pose
            .iter()
            .zip(rest)
            .map(|((q, s), b)| (Mat3::from_quat(*q), *s - *q * b.head))
            .collect();
        for (i, (ids, much)) in self.bones.iter().enumerate() {
            let (mut p, mut n) = (Vec3::ZERO, Vec3::ZERO);
            for (b, w) in ids.iter().zip(much) {
                if *w > 0.0 {
                    let (m, s) = &turns[*b as usize];
                    p += (*m * self.points[i] + *s) * *w;
                    n += *m * self.normals[i] * *w;
                }
            }
            put(i, p, n.normalize_or(Vec3::Y));
        }
    }
}
