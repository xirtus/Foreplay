// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_Overlap_Trigger_Quest's tag lookup, attach and remove events.
//! These demonstration waypoints are independent of persistent discoveries.
use super::*;

#[derive(Debug, Clone, Copy)]
pub struct QuestMarker<'a> {
    pub position: Vec3,
    pub label: &'a str,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    radius: f32,
    entries: BTreeMap<i64, Pair>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    add: i64,
    remove: i64,
    label: String,
}
#[derive(Debug)]
struct Target {
    position: Vec3,
    label: String,
    areas: [(Vec3, f32); 2],
}
#[derive(Debug, Clone, Copy, serde::Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    inside: u8,
    visible: u8,
}
#[derive(Debug, Default)]
pub(super) struct Markers {
    source: u64,
    targets: Vec<Target>,
    pub(super) state: Option<Journal>,
}

impl Markers {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        match root.join("quest-markers.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "quest-markers.json")?;
        let file: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if file.property_sha256 != properties || !file.entries.keys().copied().eq([602, 604]) {
            return Err("Quest marker source".into());
        }
        let mut triggers = BTreeMap::new();
        let mut destinations = BTreeMap::new();
        for node in scene.nodes.values() {
            let p = &node.properties;
            if p.get("package_id") != Some(&IrValue::I64(5534))
                || p.get("hidden") == Some(&IrValue::Bool(true))
            {
                continue;
            }
            let Some(&IrValue::I64(i)) = p.get("export_id") else {
                continue;
            };
            if (188..=191).contains(&i) {
                if node.class_name != "BP_Overlap_Trigger_Quest_C"
                    || triggers
                        .insert(i, social::sphere(p, 0., file.radius)?)
                        .is_some()
                {
                    return Err("Invalid quest trigger".into());
                }
            } else if file.entries.contains_key(&i) {
                let Some(&IrValue::Vec3(pos)) = p.get("position") else {
                    return Err("Marker location".into());
                };
                if node.class_name != "StaticMeshActor"
                    || destinations.insert(i, Vec3::from_array(pos)).is_some()
                {
                    return Err("Marker actor".into());
                }
            }
        }
        if triggers.is_empty() && destinations.is_empty() {
            return Ok(Self::default());
        }
        let mut out = Self {
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            ..Self::default()
        };
        for (id, row) in file.entries {
            let position = destinations
                .remove(&id)
                .ok_or("Marker destination missing")?;
            if row.label.trim().is_empty() || row.label.len() > 128 || !position.is_finite() {
                return Err("Marker value".into());
            }
            let areas = [
                triggers.remove(&row.add).ok_or("Missing attach trigger")?,
                triggers
                    .remove(&row.remove)
                    .ok_or("Missing detach trigger")?,
            ];
            out.targets.push(Target {
                position,
                label: row.label,
                areas,
            });
        }
        Ok(out)
    }
    pub(super) fn step(&mut self, feet: Vec3) -> Option<String> {
        let mut msg = None;
        let mut j = self.state.unwrap_or(Journal {
            source: self.source,
            ..Default::default()
        });
        for (i, t) in self.targets.iter().enumerate() {
            for (op, (center, r)) in t.areas.iter().enumerate() {
                let bit = 1u8 << (i * 2 + op);
                if !social::overlaps(feet, *center, *r) {
                    j.inside &= !bit;
                    continue;
                }
                if j.inside & bit == 0 {
                    j.inside |= bit;
                    let was = j.visible;
                    if op == 0 {
                        j.visible |= 1 << i;
                    } else {
                        j.visible &= !(1 << i);
                    }
                    if was != j.visible {
                        msg = Some(format!(
                            "{} {}",
                            if op == 0 { "Marked" } else { "Cleared" },
                            t.label
                        ));
                    }
                }
            }
        }
        self.state = (j.inside != 0 || j.visible != 0).then_some(j);
        msg
    }
    pub(super) fn restore(&mut self, s: Option<Journal>) -> Result<(), String> {
        if let Some(j) = s
            && (j.source != self.source
                || self.targets.is_empty()
                || j.visible >= 4
                || j.inside >= 16
                || j.visible == 0 && j.inside == 0
                || (0..2).any(|i| {
                    let area = (j.inside >> (i * 2)) & 3;
                    area == 3
                        || area == 1 && j.visible & (1 << i) == 0
                        || area == 2 && j.visible & (1 << i) != 0
                }))
        {
            return Err("Invalid quest marker journal".into());
        }
        self.state = s;
        Ok(())
    }
    pub(super) fn digest(&self, h: u64) -> u64 {
        self.state.map_or(h, |j| {
            social::mix(
                social::mix(h, &j.source.to_le_bytes()),
                &[j.visible, j.inside],
            )
        })
    }
}
impl PlayState {
    pub fn quest_markers(&self) -> impl Iterator<Item = QuestMarker<'_>> {
        self.markers
            .targets
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                (self.markers.state?.visible & (1 << i) != 0).then_some(QuestMarker {
                    position: t.position,
                    label: &t.label,
                })
            })
    }
}
