// SPDX-License-Identifier: MPL-2.0
//! BP_ChangeColor_Box::Interact advances the saved index through the placed
//! palette. Use a reproducible per-actor seed instead of a process RNG.
use super::*;
use crate::hyper::{bounded, fingerprint, num};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    property_sha256: String,
    ids: Vec<(u32, u32)>,
    colors: [[f32; 3]; 3],
}
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    revision: u64,
    changes: BTreeMap<u16, u8>,
}
#[derive(Debug)]
struct Tile {
    index: u16,
    placement: usize,
    position: Vec3,
}
#[derive(Debug)]
pub(super) struct Paint {
    colors: [[f32; 3]; 3],
    tiles: Vec<Tile>,
    grid: BTreeMap<(i32, i32), Vec<usize>>,
    journal: Journal,
}

fn cell(p: Vec3) -> (i32, i32) {
    ((p.x / 3.).floor() as i32, (p.z / 3.).floor() as i32)
}
impl Paint {
    pub(super) fn load(
        dir: &Path,
        project: &Project,
        key: u32,
        w: &World,
        parts: &[Placement],
    ) -> Result<Option<Self>, String> {
        let path = dir.join("paint.json");
        if !(key == project.showcase || matches!(key, 8872 | 8873 | 8875))
            || !path.try_exists().map_err(|e| e.to_string())?
        {
            return Ok(None);
        }
        let raw = bounded(&path, 64 << 10)?;
        let data: File = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        let ids: BTreeMap<_, _> = data
            .ids
            .iter()
            .copied()
            .enumerate()
            .map(|(i, k)| (k, i as u16))
            .collect();
        if data.property_sha256 != project.data.property_sha256
            || ids.len() != 3586
            || ids.len() != data.ids.len()
            || data
                .colors
                .iter()
                .flatten()
                .any(|v| !(0.0..=1.).contains(v))
        {
            return Err("Invalid color box contract".into());
        }
        let mut v = Self {
            colors: data.colors,
            tiles: vec![],
            grid: BTreeMap::new(),
            journal: Journal {
                revision: fingerprint(0, &raw),
                changes: BTreeMap::new(),
            },
        };
        let mut seen = BTreeSet::new();
        for (i, p) in parts.iter().enumerate() {
            let actor = &w.scene.nodes[&p.owner];
            if actor.class_name != "BP_ChangeColor_Box_C" {
                continue;
            }
            let handle = (num(actor, "package_id")?, num(actor, "export_id")?);
            let index = *ids.get(&handle).ok_or("Unexpected display id")?;
            if p.mesh != 1_000_001 || !seen.insert(index) {
                return Err("Unexpected box placement".into());
            }
            let position = p.matrix.w_axis.truncate();
            v.grid
                .entry(cell(position))
                .or_default()
                .push(v.tiles.len());
            v.tiles.push(Tile {
                index,
                placement: i,
                position,
            });
        }
        if v.tiles.len() != if key == 8873 { 3580 } else { 3 } {
            return Err("Incomplete color set".into());
        }
        Ok(Some(v))
    }
    fn initial(&self, index: u16) -> u8 {
        (fingerprint(self.journal.revision, &index.to_le_bytes()) % 3) as u8
    }
    fn current(&self, index: u16) -> u8 {
        self.journal
            .changes
            .get(&index)
            .copied()
            .unwrap_or_else(|| self.initial(index))
    }
    fn target(&self, feet: Vec3, forward: Vec3) -> Option<&Tile> {
        let (x, z) = cell(feet);
        let mut best = None;
        let mut nearest = 2.5 * 2.5;
        for i in x - 1..=x + 1 {
            for j in z - 1..=z + 1 {
                let Some(list) = self.grid.get(&(i, j)) else {
                    continue;
                };
                for &k in list {
                    let tile = &self.tiles[k];
                    let d = tile.position - feet - Vec3::Y * 0.85;
                    let distance = d.length_squared();
                    if distance < nearest && d.with_y(0.).normalize_or_zero().dot(forward) > 0.52 {
                        nearest = distance;
                        best = Some(tile);
                    }
                }
            }
        }
        best
    }
}
impl Campaign {
    pub fn color_boxes(&self) -> impl Iterator<Item = (usize, [f32; 3])> + '_ {
        self.paint.iter().flat_map(|v| {
            v.tiles
                .iter()
                .map(move |tile| (tile.placement, v.colors[v.current(tile.index) as usize]))
        })
    }
    fn selected_box(&self) -> Option<&Tile> {
        let v = self.paint.as_ref()?;
        if self.last_command.buttons & (GUEST | MIRROR_CIRCUIT | (u32::MAX << PLATE_SHIFT)) != 0
            || !self.play.can_paint()
            || self.transfer_target().is_some()
        {
            return None;
        }
        v.target(self.player.position, self.player.forward())
    }
    pub fn color_target(&self) -> Option<usize> {
        Some(self.selected_box()?.placement)
    }
    pub(super) fn advance_color(&mut self, c: Command) -> bool {
        if self.tick < self.paint_from
            || c.buttons & INTERACT == 0
            || c.buttons & (GUEST | MIRROR_CIRCUIT | (u32::MAX << PLATE_SHIFT)) != 0
        {
            return false;
        }
        let Some(index) = self.selected_box().map(|b| b.index) else {
            return false;
        };
        if self.last_command.buttons & INTERACT == 0
            && let Some(v) = &mut self.paint
        {
            let next = (v.current(index) + 1) % 3;
            if next == v.initial(index) {
                v.journal.changes.remove(&index);
            } else {
                v.journal.changes.insert(index, next);
            }
        }
        true
    }
    pub(super) fn paint_revision(&self) -> Option<u64> {
        self.paint.as_ref().map(|v| v.journal.revision)
    }
    pub(super) fn paint_snapshot(&self) -> Option<Journal> {
        self.paint
            .as_ref()
            .filter(|v| !v.journal.changes.is_empty())
            .map(|v| v.journal.clone())
    }
    pub(super) fn paint_digest(&self, h: u64) -> u64 {
        self.paint
            .as_ref()
            .filter(|v| !v.journal.changes.is_empty())
            .map_or(h, |v| {
                v.journal
                    .changes
                    .iter()
                    .fold(h ^ v.journal.revision, |acc, (&i, &n)| {
                        let [a, b] = i.to_le_bytes();
                        fingerprint(acc, &[a, b, n])
                    })
            })
    }
    pub(super) fn restore_paint(&mut self, j: Option<Journal>) -> Result<(), String> {
        if let Some(s) = j {
            let v = self.paint.as_mut().ok_or("Missing color set")?;
            if s.revision != v.journal.revision
                || s.changes.is_empty()
                || s.changes
                    .iter()
                    .any(|(&i, &n)| i >= 3586 || n >= 3 || v.initial(i) == n)
            {
                return Err("Invalid color changes".into());
            }
            v.journal = s;
        }
        Ok(())
    }
    pub(super) fn copy_paint(&mut self, from: &Campaign) -> Result<(), String> {
        if self.paint_revision() != from.paint_revision() {
            return Err("Incompatible map colors".into());
        }
        if let (Some(v), Some(other)) = (&mut self.paint, &from.paint) {
            v.journal = other.journal.clone();
        }
        Ok(())
    }
}
