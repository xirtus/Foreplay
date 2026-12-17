// SPDX-License-Identifier: MPL-2.0
//! Inventory Item inherited from BP_Pickup_Base descendants. The sidecar
//! resolves the class and component chain including DA_Respawn_Moderate.
use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Resources {
    property_sha256: String,
    resources: [Resource; 9],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Resource {
    level: i64,
    export: i64,
    kind: String,
    item: String,
    seconds: f32,
    radius_cm: f32,
}

impl Cycle {
    pub(in crate::hyper_play) fn gather(
        &mut self,
        root: &Path,
        scene: &IrScene,
        objects: &mut Vec<Object>,
        book: &Workshop,
        bindings: &Bindings,
        properties: &str,
    ) -> Result<(), String> {
        match root.join("gathering.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.to_string()),
            Ok(m) if !m.is_file() || m.len() > 16384 => {
                return Err("Invalid resource overlay".into());
            }
            _ => (),
        }
        let raw = read(root, "gathering.json")?;
        let file: Resources = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if file.property_sha256 != properties {
            return Err("Stale resource overlay".into());
        }
        let mut rows = BTreeMap::new();
        for spec in &file.resources {
            // Bind only the reviewed plant and loose material defaults.
            // All three classes are optional and byte-for-byte local.
            let (label, seconds, radius) = match (spec.level, spec.export, spec.kind.as_str()) {
                (1708, 92, "BP_Pickup_Child_FlowersAndPlants_Mushrooms_C") => {
                    ("Mushroom", 120., 1000.)
                }
                (8875, 71..=72, "BP_Pickup_Ore_Stone_C") => ("Stone", 0., 0.),
                (8875, 73..=78, "BP_Pickup_Stick_C") => ("Stick", 0., 0.),
                _ => return Err("Unrecognized resource actor".into()),
            };
            if !book.items.contains_key(&spec.item)
                || bindings
                    .labels
                    .get(&spec.item)
                    .is_none_or(|name| name != label)
                || (spec.seconds, spec.radius_cm) != (seconds, radius)
                || rows.insert((spec.level, spec.export), spec).is_some()
            {
                return Err("Invalid resource class defaults".into());
            }
        }
        let mut seen = BTreeSet::new();
        for (node, n) in &scene.nodes {
            let (Some(IrValue::I64(level)), Some(IrValue::I64(export))) = (
                n.properties.get("package_id"),
                n.properties.get("export_id"),
            ) else {
                continue;
            };
            let Some(spec) = rows.get(&(*level, *export)) else {
                continue;
            };
            let Some(IrValue::Vec3(xyz)) = n.properties.get("position") else {
                return Err("Missing resource location".into());
            };
            let pos = Vec3::from_array(*xyz);
            if n.class_name != spec.kind
                || !pos.is_finite()
                || !seen.insert((*level, *export))
                || n.properties.get("hidden") != Some(&IrValue::Bool(false))
                || n.properties.contains_key("item_id")
                || objects.iter().any(|o| o.node == *node)
            {
                return Err("Resource actor mismatch".into());
            }
            if spec.seconds > 0. {
                if self.sources.is_empty() {
                    self.source = social::mix(0xcbf29ce484222325, raw.as_bytes());
                }
                self.sources.push(Source {
                    node: *node,
                    object: objects.len(),
                    origin: pos,
                    ticks: (spec.seconds * 120.).round() as u16,
                    radius: spec.radius_cm as i32,
                });
            }
            self.gathered.insert(*node);
            objects.push(Object {
                node: *node,
                pos,
                kind: Kind::Pickup(spec.item.clone(), 1),
            });
        }
        Ok(())
    }

    /// Generated stations and chests keep their original slots, even on
    /// old saves loaded with the optional resource overlay now available.
    pub(in crate::hyper_play) fn tail(&self, len: usize) -> usize {
        len - self.gathered.len()
    }
    pub(in crate::hyper_play) fn removed(&mut self, at: usize) {
        for src in &mut self.sources {
            if src.object > at {
                src.object -= 1;
            }
        }
    }
    pub(in crate::hyper_play) fn inserted(&mut self, at: usize) {
        for src in &mut self.sources {
            if src.object >= at {
                src.object += 1;
            }
        }
    }
}
impl PlayState {
    /// Bound inherited resource actors, including spent ones.
    pub fn gathering_nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.cycle.gathered.iter().copied()
    }
}
