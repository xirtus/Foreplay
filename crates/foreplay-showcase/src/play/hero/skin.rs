//! CPU linear-blend skinning of a [`CharacterMesh`] into an island [`Mesh`].

use super::build::CharacterMesh;
use super::rig::{Globals, Skeleton, NJ};
use crate::mesh::Mesh;
use bevy_math::{Mat3, Mat4, Vec3};

/// A built character: bind skeleton + skinned bind mesh.
#[derive(Clone, Debug)]
pub struct Character {
    pub sk: Skeleton,
    pub mesh: CharacterMesh,
}

impl Character {
    /// Skin into `out` (reusing its allocation). Positions in character space.
    pub fn skin_into(&self, g: &Globals, out: &mut Mesh) {
        let mats = g.skin_mats(&self.sk);
        let rots: [Mat3; NJ] = std::array::from_fn(|j| Mat3::from_quat(g.rot[j]));
        let src = &self.mesh;
        if out.vertices.len() != src.verts.len() {
            out.vertices = src.verts.clone();
            out.indices = src.idx.clone();
        }
        skin_slice(&mats, &rots, &src.verts, &src.infl, &mut out.vertices);
    }

    pub fn skin(&self, g: &Globals) -> Mesh {
        let mut m = Mesh::new();
        self.skin_into(g, &mut m);
        m
    }

    pub fn triangle_count(&self) -> usize {
        self.mesh.idx.len() / 3
    }
}

fn skin_slice(mats: &[Mat4; NJ], rots: &[Mat3; NJ], src: &[crate::mesh::Vertex], infl: &[super::rig::Influence], dst: &mut [crate::mesh::Vertex]) {
    let n = src.len();
    let threads = if n > 40_000 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 4) } else { 1 };
    let chunk = n.div_ceil(threads).max(1);
    let work = |src: &[crate::mesh::Vertex], infl: &[super::rig::Influence], dst: &mut [crate::mesh::Vertex]| {
        for ((s, i), d) in src.iter().zip(infl).zip(dst.iter_mut()) {
            let p = Vec3::from(s.pos);
            let nn = Vec3::from(s.normal);
            let mut op = Vec3::ZERO;
            let mut on = Vec3::ZERO;
            for k in 0..4 {
                let w = i.w[k];
                if w <= 0.0 {
                    continue;
                }
                let j = i.j[k] as usize;
                op += mats[j].transform_point3(p) * w;
                on += rots[j] * nn * w;
            }
            d.pos = op.to_array();
            d.normal = on.normalize_or_zero().to_array();
        }
    };
    if threads == 1 {
        work(src, infl, dst);
        return;
    }
    std::thread::scope(|sc| {
        for ((s, i), d) in src.chunks(chunk).zip(infl.chunks(chunk)).zip(dst.chunks_mut(chunk)) {
            sc.spawn(move || work(s, i, d));
        }
    });
}
