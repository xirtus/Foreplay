//! First-person forearms use the original Graphene skin and weighted meshes.

use crate::mesh::Mesh;
use crate::play::TexturedDraw;
use crate::play::hero::model::ModelBody;
use crate::play::models::skel::Bone;
use std::sync::Arc;

#[derive(Default)]
pub(super) struct ArmDraws {
    sections: Option<Vec<Section>>,
}

struct Section {
    part: usize,
    source_vertices: Vec<usize>,
    indices: Vec<u32>,
}

impl ArmDraws {
    pub fn draw(&mut self, body: &ModelBody, out: &mut Vec<TexturedDraw>) {
        let sections = self.sections.get_or_insert_with(|| extract(body));
        for section in sections {
            let source = &body.draws[section.part];
            let mesh = Mesh {
                vertices: section
                    .source_vertices
                    .iter()
                    .map(|i| source.mesh.vertices[*i])
                    .collect(),
                indices: section.indices.clone(),
            };
            let mut draw = source.clone();
            draw.mesh = Arc::new(mesh);
            out.push(draw);
        }
    }
}

fn extract(body: &ModelBody) -> Vec<Section> {
    let skeleton = body.inst.skel();
    let mut arms = vec![false; skeleton.joints.len()];
    for (i, joint) in skeleton.joints.iter().enumerate() {
        // Include the lower sleeves, wrists, hands and all finger descendants
        // in the exact donor. The near camera never sees the torso or head.
        let forearm = matches!(
            skeleton.bone_of[i],
            Some(Bone::LForeArm | Bone::RForeArm | Bone::LHand | Bone::RHand)
        );
        arms[i] = forearm || joint.parent.is_some_and(|p| arms[p]);
    }
    let mut sections = Vec::new();
    for (part, source) in body.inst.asset.model.parts.iter().enumerate() {
        if source.weights.is_empty() {
            continue;
        }
        let selected: Vec<_> = source
            .weights
            .iter()
            .map(|w| {
                w.j.iter()
                    .zip(w.w)
                    .filter_map(|(&j, weight)| {
                        arms.get(j as usize)
                            .copied()
                            .unwrap_or(false)
                            .then_some(weight)
                    })
                    .sum::<f32>()
                    >= 0.40
            })
            .collect();
        let mut remap = vec![u32::MAX; source.mesh.vertices.len()];
        let mut section = Section {
            part,
            source_vertices: Vec::new(),
            indices: Vec::new(),
        };
        for triangle in source.mesh.indices.chunks_exact(3) {
            if !triangle.iter().all(|&idx| selected[idx as usize]) {
                continue;
            }
            for &idx in triangle {
                let dst = &mut remap[idx as usize];
                if *dst == u32::MAX {
                    *dst = section.source_vertices.len() as u32;
                    section.source_vertices.push(idx as usize);
                }
                section.indices.push(*dst);
            }
        }
        if !section.indices.is_empty() {
            sections.push(section);
        }
    }
    sections
}
