// SPDX-License-Identifier: MPL-2.0
//! Joints, and the pose that turns them.

use bevy_math::{Affine3A, Quat, Vec3};

/// One joint: where it lies in the body at rest and which joint carries it.
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub at: Vec3,
}

/// Joints, each after its parent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skeleton {
    pub joints: Vec<Joint>,
}

impl Skeleton {
    /// Adds a joint and gives back its number.
    ///
    /// # Panics
    /// If `parent` is not a joint yet.
    pub fn add(&mut self, name: &str, parent: Option<usize>, at: Vec3) -> usize {
        assert!(parent.is_none_or(|p| p < self.joints.len()), "{name}: the parent comes first");
        self.joints.push(Joint { name: name.into(), parent, at });
        self.joints.len() - 1
    }

    #[must_use]
    pub fn find(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }
}

/// Turns of every joint against its rest, in the axes of the body at rest, and where the root is.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub at: Vec3,
    pub turn: Vec<Quat>,
}

impl Pose {
    #[must_use]
    pub fn rest(s: &Skeleton) -> Self {
        Self { at: Vec3::ZERO, turn: vec![Quat::IDENTITY; s.joints.len()] }
    }

    /// For every joint the move that carries flesh from rest to this pose.
    #[must_use]
    pub fn moves(&self, s: &Skeleton) -> Vec<Affine3A> {
        let mut out: Vec<Affine3A> = Vec::with_capacity(s.joints.len());
        for (j, q) in s.joints.iter().zip(&self.turn) {
            let own = Affine3A::from_translation(j.at) * Affine3A::from_quat(*q) * Affine3A::from_translation(-j.at);
            let up = j.parent.map_or(Affine3A::from_translation(self.at), |p| out[p]);
            out.push(up * own);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turned_joint_carries_its_children() {
        let mut s = Skeleton::default();
        let a = s.add("a", None, Vec3::ZERO);
        let b = s.add("b", Some(a), Vec3::X);
        s.add("c", Some(b), Vec3::X * 2.0);
        let mut p = Pose::rest(&s);
        p.turn[b] = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let m = p.moves(&s);
        assert!((m[2].transform_point3(Vec3::X * 2.0) - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-5);
        assert!((m[1].transform_point3(Vec3::X) - Vec3::X).length() < 1e-5);
    }
}
