// SPDX-License-Identifier: MPL-2.0
//! Mirrors GroupSources (HyperInstancePlanner.cpp) on mounted IR.
//! Only visual clusters are shared. No logical actors, references,
//! collision bodies, or commands are merged by this adapter.
use super::{BTreeMap, BTreeSet, IrValue, NodeId, Placement, World};
use foreplay_core::scene_residency::planner::{self, Instance, Limits, Plan};

fn key(id: NodeId) -> u64 {
    (u64::from(id.generation.get()) << 32) | u64::from(id.index)
}

impl World {
    pub fn batching(
        &self,
        rows: &[Placement],
        available: impl Fn(usize) -> bool,
    ) -> Result<Plan, String> {
        let scene = &self.scene;
        let connected: BTreeSet<_> = scene
            .connections
            .iter()
            .flat_map(|c| [c.to_node, c.from_node])
            .collect();
        let mut descriptors = BTreeMap::new();
        let mut sources = Vec::with_capacity(rows.len());
        let mut last = None;
        for (slot, p) in rows.iter().enumerate() {
            let restricted = match last {
                Some((owner, blocked)) if owner == p.owner => blocked,
                _ => {
                    let n = scene.nodes.get(&p.owner).ok_or("Orphan actor")?;
                    let blocked = !matches!(n.class_name.as_str(), "StaticMeshActor" | "Actor")
                        || !matches!(n.properties.get("tags"),Some(IrValue::Array(a)) if a.is_empty())
                        || n.properties.contains_key("item_id")
                        || connected.contains(&p.owner)
                        || !matches!(n.properties.get("hidden"), Some(IrValue::Bool(false)));
                    last = Some((p.owner, blocked));
                    blocked
                }
            };
            let next = descriptors.len() as u32;
            // All source vertices are double-sided. Reflection is explicit
            // in each row's normal matrix, including mixed instanced meshes.
            let descriptor = *descriptors
                .entry((p.mesh, p.materials.as_slice(), p.collision))
                .or_insert(next);
            let xyz = p.matrix.w_axis.as_dvec4();
            sources.push(Instance {
                actor: key(p.owner),
                component: key(p.node),
                descriptor,
                tags: 0,
                location_cm: [-xyz.z * 100., xyz.x * 100., xyz.y * 100.],
                protected: restricted
                    || connected.contains(&p.node)
                    || p.mesh >= 2_000_000
                    || !available(slot),
            });
        }
        planner::plan(&sources, Limits::default()).map_err(String::from)
    }
}
