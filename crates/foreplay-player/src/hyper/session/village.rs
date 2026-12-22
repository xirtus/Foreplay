// SPDX-License-Identifier: MPL-2.0
//! Mirrors the paired EnableControl / FinishRequest transitions of
//! BP_Example_LevelInstanceControl and ready-state placement of
//! LI_Level_Instance_Manager. Both variants stay resident. No asset lookup
//! or geometry rebuild occurs when a pad changes state.
use super::*;
use crate::hyper::{Frame, basis, bounded, fingerprint, num, read_matrix};
use crate::hyper_play::social;
use std::collections::BTreeMap;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Contract {
    schema: u8,
    property_sha256: String,
    anchors: [[f32; 3]; 4],
    text: String,
}

#[derive(Debug)]
pub(super) struct Manager {
    pub(super) parts: BTreeMap<usize, bool>,
    controls: [(Vec3, f32); 4],
    label: (Vec3, String),
    origin: Vec3,
    revision: u64,
    // bit 0 = damaged village, bit 1 = independently loaded label
    mask: u8,
}

impl Manager {
    pub(super) fn attach(
        root: &Path,
        p: &Project,
        world: &mut World,
    ) -> Result<Option<Self>, String> {
        let path = root.join("village.json");
        let owner = world.scene.nodes.values().find(|n| {
            n.class_name == "LevelInstance"
                && n.properties.get("package_id") == Some(&IrValue::I64(1907))
                && n.properties.get("export_id") == Some(&IrValue::I64(103))
        });
        let Some(owner) = owner else { return Ok(None) };
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let raw = bounded(&path, 4096)?;
        let config: Contract = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if config.schema != 1
            || config.property_sha256 != p.data.property_sha256
            || config.text.is_empty()
            || config.text.len() > 256
        {
            return Err("Invalid instance controls".into());
        }
        let source = read_matrix(
            owner
                .properties
                .get("world_cm")
                .ok_or("Missing instance position")?,
        )?;
        let (s, q, pos) = source.to_scale_rotation_translation();
        let mut controls = [(Vec3::ZERO, 0.); 4];
        let mut anchors = [Vec3::ZERO; 4];
        for (slot, anchor) in config.anchors.into_iter().enumerate() {
            let n = world
                .scene
                .nodes
                .values()
                .find(|n| {
                    n.class_name == "BP_Example_LevelInstanceControl_C"
                        && n.properties.get("package_id") == Some(&IrValue::I64(1907))
                        && n.properties.get("export_id") == Some(&IrValue::I64(slot as i64 + 33))
                })
                .ok_or("Missing level control")?;
            controls[slot] = social::sphere(&n.properties, 110., 100.)?;
            let transform = read_matrix(
                n.properties
                    .get("world_cm")
                    .ok_or("Missing control position")?,
            )?;
            anchors[slot] = (basis() * transform).transform_point3(Vec3::from_array(anchor));
            if !anchors[slot].is_finite() || anchors[slot].distance(controls[slot].0) > 25. {
                return Err("Invalid load anchor".into());
            }
        }
        let at = (basis() * source).transform_point3(Vec3::ZERO);
        if anchors[0].distance(anchors[2]) > 0.02
            || anchors[1].distance(at) > 0.02
            || anchors[3].distance(at) > 0.02
        {
            return Err("Inconsistent instance anchors".into());
        }
        // Append after the original scene to preserve every existing NodeId.
        let parent = owner.id;
        p.expand(
            world,
            1903,
            Frame { p: pos, q, s },
            Some(parent),
            &mut vec![],
        )?;
        Ok(Some(Self {
            parts: BTreeMap::new(),
            controls,
            label: (anchors[2], config.text),
            origin: at,
            revision: fingerprint(0, &raw),
            mask: 0,
        }))
    }
    pub(super) fn bind(&mut self, w: &World, all: &[Placement]) -> Result<(), String> {
        for (index, p) in all.iter().enumerate() {
            if let level @ (1903 | 1904) = num(&w.scene.nodes[&p.owner], "package_id")? {
                self.parts.insert(index, level == 1903);
            }
        }
        if self.parts.len() != 32 || self.parts.values().filter(|v| **v).count() != 16 {
            return Err("Unexpected village topology".into());
        }
        Ok(())
    }
    fn touch(&mut self, feet: Vec3) {
        for (i, (center, radius)) in self.controls.iter().copied().enumerate() {
            if social::overlaps(feet, center, radius) {
                let flag = if i % 2 == 0 { 2 } else { 1 };
                if i >= 2 {
                    self.mask |= flag;
                } else {
                    self.mask &= !flag;
                }
                return;
            }
        }
    }
}
impl Campaign {
    pub fn village_parts(&self) -> impl Iterator<Item = (usize, bool)> + '_ {
        self.village.iter().flat_map(|v| {
            v.parts
                .iter()
                .map(move |(&id, &damaged)| (id, damaged == (v.mask & 1 != 0)))
        })
    }
    pub fn instance_label(&self) -> Option<(Vec3, &str)> {
        let v = self.village.as_ref()?;
        (v.mask & 2 != 0).then_some((v.label.0, &v.label.1))
    }
    pub(crate) fn village_focus(&self, text: bool) -> Option<Vec3> {
        let v = self.village.as_ref()?;
        Some(if text {
            v.label.0
        } else {
            v.origin + Vec3::Y * 1.75
        })
    }
    pub(crate) fn village_pad(&self, export: u32) -> Option<Vec3> {
        self.village
            .as_ref()?
            .controls
            .get(export.checked_sub(33)? as usize)
            .map(|x| x.0)
    }
    pub(super) fn update_village(&mut self) {
        if self.tick >= self.village_from
            && self.last_command.buttons & (GUEST | MIRROR_CIRCUIT | (u32::MAX << PLATE_SHIFT)) == 0
            && let Some(v) = &mut self.village
        {
            v.touch(self.player.position);
            self.floor.select_instance(v.mask & 1 != 0);
        }
    }
    pub(super) fn village_snapshot(&self) -> Option<(u64, u8)> {
        self.village.as_ref().map(|v| (v.revision, v.mask))
    }
    pub(super) fn restore_village(&mut self, state: Option<(u64, u8)>) -> Result<(), String> {
        if let Some((revision, mask)) = state {
            let v = self.village.as_mut().ok_or("Missing village contract")?;
            if revision != v.revision || mask > 3 {
                return Err("Incompatible village state".into());
            }
            v.mask = mask;
            self.floor.select_instance(mask & 1 != 0);
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_village_collision_and_revision() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &project, project.showcase, Some("1907"));
    let mut c = open()?;
    let (revision, _) = c.village_snapshot().unwrap();
    assert!(c.restore_village(Some((revision ^ 1, 1))).is_err());
    assert!(c.restore_village(Some((revision, 4))).is_err());
    let origin = c.village.as_ref().unwrap().origin;
    let sample = |c: &Campaign| {
        let mut heights = vec![];
        for x in -45..45 {
            for z in -45..45 {
                heights.push(
                    c.floor
                        .floor(
                            origin.x + x as f32 * 0.25,
                            origin.z + z as f32 * 0.25,
                            origin.y + 15.,
                        )
                        .to_bits(),
                );
            }
        }
        heights
    };
    let mut stop = 0;
    let before = sample(&c);
    let mut after = None;
    let tape = crate::hyper_play::navigation::village_tour(&mut c, |c, label| {
        if label == "ruins" {
            stop = c.tick;
            after = Some(sample(c));
        }
    })?;
    let changed = before
        .iter()
        .zip(after.unwrap())
        .filter(|(a, b)| **a != *b)
        .count();
    println!("{changed} changed village columns");
    assert!(changed > 0);
    assert_eq!(before, sample(&c));
    let mut old = open()?;
    old.village_from = u32::MAX;
    for &command in &tape[..stop as usize] {
        old.step(command)?;
    }
    assert_eq!(old.village_snapshot(), Some((revision, 0)));
    let mut snap: Snapshot = serde_json::from_slice(&old.export_replay()?).unwrap();
    snap.village_v1 = None;
    let mut migrated = old.verify_replay(&serde_json::to_vec(&snap).unwrap())?;
    assert_eq!(migrated.village_from, stop);
    migrated.step(Command::default())?;
    assert_eq!(migrated.village_snapshot(), Some((revision, 1)));
    assert_eq!(
        migrated.verify_replay(&migrated.export_replay()?)?.digest(),
        migrated.digest()
    );
    Ok(())
}
