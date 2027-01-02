// SPDX-License-Identifier: MPL-2.0
//! Local modular clothing. Mirrors the leader-pose convention of
//! USkinnedMeshComponent::SetLeaderPoseComponent (SkinnedMeshComponent.h).
//! The cooker checks the shared bind hierarchy and verifies byte-identical
//! vertex streams for each finish before producing this section map.
use super::*;
use std::{collections::BTreeMap, path::PathBuf};

#[derive(serde::Deserialize)]
struct Section {
    slot: usize,
    materials: [u32; 3],
}
#[derive(serde::Deserialize)]
struct Profile {
    profile: u8,
    variants: Vec<Section>,
}

pub(super) struct Wardrobe {
    catalog: BTreeMap<String, [u8; 3]>,
    profile: Profile,
    format: TextureFormat,
    samples: u32,
    archive: PathBuf,
    root: PathBuf,
    alternate: Option<Box<HyperActor>>,
}
impl Wardrobe {
    pub fn load(
        mount: &Path,
        root: &Path,
        base: &str,
        format: TextureFormat,
        samples: u32,
        parts: &[(u32, Range<u32>)],
        body_sections: usize,
    ) -> Result<Option<Self>, String> {
        if !matches!(base, "outfit0" | "outfit1") {
            return Ok(None);
        }
        let profile: Profile = serde_json::from_slice(&read(mount, &format!("{base}.json"))?)
            .map_err(|e| e.to_string())?;
        let catalog =
            serde_json::from_slice::<BTreeMap<String, [u8; 3]>>(&read(mount, "wardrobe.json")?)
                .map_err(|e| e.to_string())?;
        let mut seen = [false; 30];
        for (key, &[model, slot, finish]) in &catalog {
            if key.len() != 24
                || !key.bytes().all(|v| v.is_ascii_hexdigit())
                || model > 1
                || slot > 4
                || finish > 2
            {
                return Err("Invalid wardrobe item".into());
            }
            let i = (model * 15 + slot * 3 + finish) as usize;
            if std::mem::replace(&mut seen[i], true) {
                return Err("Duplicate wardrobe finish".into());
            }
        }
        if seen.contains(&false)
            || base != format!("outfit{}", profile.profile)
            || profile.variants.len() != body_sections
            || body_sections > parts.len()
            || (0..5).any(|slot| !profile.variants.iter().any(|s| s.slot == slot))
            || profile
                .variants
                .iter()
                .zip(parts)
                .any(|(s, p)| s.slot >= 5 || s.materials[0] != p.0 || s.materials.contains(&0))
        {
            return Err("Invalid wardrobe section map".into());
        }
        Ok(Some(Self {
            archive: mount.parent().ok_or("No wardrobe archive")?.to_owned(),
            root: root.into(),
            format,
            samples,
            profile,
            catalog,
            alternate: None,
        }))
    }
    pub(super) fn body_sections(&self) -> impl Iterator<Item = usize> + '_ {
        self.profile
            .variants
            .iter()
            .enumerate()
            .filter_map(|(i, s)| matches!(s.slot, 0 | 1 | 2 | 4).then_some(i))
    }
    pub fn materials(&self) -> impl Iterator<Item = u32> + '_ {
        self.profile.variants.iter().flat_map(|s| s.materials)
    }
    fn selection(&self, equipped: &BTreeMap<u32, String>) -> [usize; 5] {
        let mut selected = [0; 5];
        for item in equipped.values() {
            if let Some(&[profile, slot, tone]) = self.catalog.get(item)
                && profile == self.profile.profile
            {
                selected[slot as usize] = tone as usize;
            }
        }
        selected
    }
}
impl HyperActor {
    pub(crate) fn set_body(&mut self, secondary: bool) {
        self.secondary = secondary && self.wardrobe.is_some()
    }
    pub(crate) fn is_secondary(&self) -> bool {
        self.secondary
    }
    pub(crate) fn body_name(&self) -> &'static str {
        if self.secondary { "Quinn" } else { "Manny" }
    }
    /// Read the current inventory, including hotbar actions and restored
    /// loadouts. A profile mismatch keeps the neutral material for that slot.
    /// The second body loads once, upon request. Subsequent switches only
    /// exchange cached GPU resources and reset pose discontinuity tracking.
    pub(crate) fn outfit(
        &mut self,
        device: &Device,
        queue: &Queue,
        equipped: &BTreeMap<u32, String>,
    ) -> Result<(), String> {
        self.swap_requested(device, queue)?;
        let Some(w) = &self.wardrobe else {
            return Ok(());
        };
        let selection = w.selection(equipped);
        self.apply_finish(selection);
        Ok(())
    }
    pub(crate) fn look(&self) -> u16 {
        let Some(w) = &self.wardrobe else { return 0 };
        let mut slots = [0; 5];
        for ((id, _), section) in self.parts.iter().zip(&w.profile.variants) {
            slots[section.slot] = section.materials.iter().position(|x| x == id).unwrap_or(0);
        }
        encode_look(w.profile.profile != 0, slots)
    }
    pub(crate) fn remote_look(
        &mut self,
        device: &Device,
        queue: &Queue,
        look: u16,
    ) -> Result<(), String> {
        let (secondary, selection) = decode_look(look).ok_or("Invalid remote clothing selector")?;
        self.set_body(secondary);
        self.swap_requested(device, queue)?;
        self.apply_finish(selection);
        Ok(())
    }
    fn swap_requested(&mut self, device: &Device, queue: &Queue) -> Result<(), String> {
        let Some(active) = &mut self.wardrobe else {
            return Ok(());
        };
        if self.secondary != (active.profile.profile == 1) {
            let requested = self.secondary;
            let mut changed = match active.alternate.take() {
                Some(cached) => cached,
                None => Box::new(Self::body(
                    device,
                    queue,
                    active.format,
                    active.samples,
                    &active.archive,
                    &active.root,
                    if requested { "outfit1" } else { "outfit0" },
                )?),
            };
            if let Err(err) = foreplay_player::instinct_rig::transfer_instinct_slot(
                &mut self.rig.instinct,
                &mut changed.rig.instinct,
                &changed.rig.clips[0].joint_names,
            ) {
                active.alternate = Some(changed);
                return Err(err);
            }
            changed.sun = self.sun;
            std::mem::swap(changed.as_mut(), self);
            self.wardrobe
                .as_mut()
                .ok_or("missing alternate body")?
                .alternate = Some(changed);
            self.secondary = requested;
            self.rig.last = None;
            self.ready = false;
        }
        Ok(())
    }
    fn apply_finish(&mut self, selection: [usize; 5]) {
        let Some(w) = &self.wardrobe else { return };
        for ((id, _), section) in self.parts.iter_mut().zip(&w.profile.variants) {
            *id = section.materials[selection[section.slot]];
        }
    }
}
// Five ternary material selectors and one fixed profile bit. Never receive
// paths, asset IDs, URLs or indices into arbitrary peer-defined geometry.
fn encode_look(secondary: bool, slots: [usize; 5]) -> u16 {
    slots
        .into_iter()
        .fold(u16::from(secondary), |a, tone| a * 3 + tone as u16)
}
fn decode_look(mut look: u16) -> Option<(bool, [usize; 5])> {
    if look >= 486 {
        return None;
    }
    let mut slots = [0; 5];
    for slot in slots.iter_mut().rev() {
        *slot = (look % 3) as usize;
        look /= 3
    }
    Some((look == 1, slots))
}
#[test]
fn only_catalogued_profile_and_finish_combinations() {
    for code in 0..=u16::MAX {
        if code < 486 {
            let (body, tones) = decode_look(code).unwrap();
            assert!(tones.iter().all(|&v| v < 3));
            assert_eq!(code, encode_look(body, tones));
        } else {
            assert!(decode_look(code).is_none())
        }
    }
}

#[cfg(test)]
#[path = "hyper_wardrobe_test.rs"]
mod tests;
