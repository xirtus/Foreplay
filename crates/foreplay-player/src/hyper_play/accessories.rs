// SPDX-License-Identifier: MPL-2.0
//! Rigid equipment and inventory modifiers derived from F_Item persistent
//! grants, F_Equipment slots and the source SK_Mannequin socket records.
use super::*;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Accessory {
    pub group: u8,
    pub model: FieldTool,
    slots: usize,
    pub(super) weight: f64,
}

pub(super) type Accessories = BTreeMap<String, Accessory>;
const PACK: u8 = 6;

pub(super) fn load(archive: &Path, w: &Workshop, p: &Play) -> Result<Accessories, String> {
    if !archive
        .join("accessories.json")
        .try_exists()
        .map_err(|e| e.to_string())?
    {
        return Ok(Accessories::new());
    }
    let gear: Accessories =
        serde_json::from_str(&read(archive, "accessories.json")?).map_err(|e| e.to_string())?;
    let mut groups = [0; 9];
    let mut grants = BTreeSet::new();
    for (id, a) in &gear {
        if !matches!(a.group, 3 | 6 | 7 | 8)
            || !w.items.get(id).is_some_and(|i| i.equipment)
            || !p.items.get(id).is_some_and(|i| i.equip)
            || a.model.skeletal.is_some()
            || !a.model.valid_accessory()
            || (a.group != PACK && (a.slots != 0 || a.weight != 0.))
        {
            return Err("Invalid accessory link or grant".into());
        }
        groups[usize::from(a.group)] += 1;
        if a.group == PACK
            && (!matches!((a.slots, a.weight), (0, 100.) | (10, 0.)) || !grants.insert(a.slots))
        {
            return Err("Invalid pack grant".into());
        }
    }
    if groups != [0, 0, 0, 1, 0, 0, 2, 2, 2] {
        return Err("Incomplete accessory groups".into());
    }
    Ok(gear)
}

impl PlayState {
    /// Whether this accessory occupies the jetpack mount, plus the display model.
    pub fn worn_accessories(&self) -> impl Iterator<Item = (bool, &FieldTool)> {
        self.hero
            .equipped()
            .values()
            .filter_map(|id| self.accessories.get(id))
            .map(|a| (a.group == PACK, &a.model))
    }
    pub(super) fn pack_bonus(&self, worn: &BTreeMap<u32, String>) -> (usize, f64) {
        worn.values()
            .filter_map(|id| self.accessories.get(id))
            .find(|a| a.group == PACK)
            .map_or((0, 0.), |a| (a.slots, a.weight))
    }

    /// Change the limits on a candidate before accepting returned gear.
    /// Even a valid swap must leave the complete resulting bag inside its limits.
    pub(super) fn change_outfit(
        &self,
        slots: &BTreeMap<u32, BTreeSet<String>>,
        desired: &BTreeMap<u32, String>,
    ) -> Result<Hero, String> {
        if self.pack.packed() && !self.pack.worn(desired) {
            return Err("Empty the backpack before removing it".into());
        }
        let mut candidate = self.hero.clone();
        let old = self.pack_bonus(candidate.equipped());
        let next = self.pack_bonus(desired);
        candidate.bag.max_slots = candidate
            .bag
            .max_slots
            .checked_sub(old.0)
            .and_then(|n| n.checked_add(next.0))
            .ok_or("Inconsistent pack size")?;
        candidate.bag.max_weight += next.1 - old.1;
        candidate.outfit(&self.book, &self.play, slots, desired)?;
        if candidate.bag.slots.len() > candidate.bag.max_slots
            || candidate.bag.current_weight(&self.book.catalog) > candidate.bag.max_weight + 1e-6
        {
            return Err("Unload the pack first".into());
        }
        Ok(candidate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper::Project;

    #[test]
    #[ignore = "requires local Hyper showcase and accessories"]
    fn all_accessory_grants_are_atomic_and_recomputed_on_restore() -> Result<(), String> {
        let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let project = Project::mount(&archive)?;
        let world = project.instantiate(project.resolve("LI_Vendors")?)?;
        let open = || PlayState::load(&archive, &world.scene);
        let mut s = open()?;
        assert_eq!(s.field_tool_meshes().len(), 10);
        assert_eq!(s.wearables.len() + s.accessories.len(), 37);
        let id = |name: &str| {
            s.bindings
                .labels
                .iter()
                .find(|(_, label)| label.as_str() == name)
                .unwrap()
                .0
                .clone()
        };
        let logs = id("Wooden_Log");
        let hat = id("Cowboy_Hat");
        let weight = id("Backpack");
        let extra = id("BackpackExtraSlots");
        let base = (s.hero.bag.max_slots, s.hero.bag.max_weight);
        let give = |s: &mut PlayState, k: &str, n: u32| {
            s.hero
                .bag
                .add_item(k, n, &s.book.catalog)
                .map_err(|e| e.to_string())
        };
        for k in s.accessories.keys().cloned().collect::<Vec<_>>() {
            give(&mut s, &k, 1)?;
            s.use_item(&k, false)?;
            assert!(s.hero.equipped().values().any(|v| v == &k));
        }
        assert_eq!(s.worn_accessories().count(), 4);
        s = snapshot::roundtrip(&s, "LI_Vendors");
        let mut bad = s.snapshot();
        // Tamper with capacity after serialization. The loadout must determine the bounds.
        let mut json = serde_json::to_value(&bad).unwrap();
        json["hero"]["bag"]["max_slots"] = 999.into();
        bad = serde_json::from_value(json).unwrap();
        assert!(open()?.restore(bad).is_err());

        let mut s = open()?;
        give(&mut s, &extra, 1)?;
        s.use_item(&extra, false)?;
        assert_eq!(s.hero.bag.max_slots, base.0 + 10);
        give(&mut s, &hat, base.0 as u32)?;
        let before = s.hero.clone();
        assert!(s.use_item(&extra, false).is_err());
        assert_eq!(before, s.hero);
        s.hero.bag.remove_item(&hat, 1).unwrap();
        s.use_item(&extra, false)?;
        assert_eq!(s.hero.bag.max_slots, base.0);
        assert_eq!(s.hero.bag.count(&extra), 1);

        let mut s = open()?;
        give(&mut s, &weight, 1)?;
        give(&mut s, &extra, 1)?;
        s.use_item(&weight, false)?;
        assert_eq!(s.hero.bag.max_weight, base.1 + 100.);
        give(&mut s, &logs, 70)?;
        let before = s.hero.clone();
        assert!(s.use_item(&weight, false).is_err());
        assert!(s.use_item(&extra, false).is_err());
        assert_eq!(before, s.hero);
        s.hero.bag.remove_item(&logs, 10).unwrap();
        s.use_item(&extra, false)?;
        assert_eq!(s.hero.bag.count(&weight), 1);
        assert_eq!(s.hero.bag.max_weight, base.1);
        assert_eq!(s.hero.bag.max_slots, base.0 + 10);
        s = snapshot::roundtrip(&s, "LI_Vendors");
        assert_eq!(s.hero.bag.count(&logs), 60);
        Ok(())
    }
}
