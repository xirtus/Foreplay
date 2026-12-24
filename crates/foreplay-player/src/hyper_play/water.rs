// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_Interact_Location_Water::Interact. The split row pins on
//! nodes 55 and 56 override the generic Empty struct defaults. DirtyWell
//! enables IsDirtyWater and suppresses the bottle branch.
use super::*;

pub(super) fn well(class: &str) -> Option<Kind> {
    match class {
        "BP_Interact_Location_Water_C" => Some(Kind::Well(false)),
        "BP_Interact_Location_Water_DirtyWell_C" => Some(Kind::Well(true)),
        _ => None,
    }
}

impl PlayState {
    pub(super) fn bottle(&self, filled: bool) -> Result<String, String> {
        let row = if filled {
            "Water_Bottle"
        } else {
            "Empty_Bottle"
        };
        self.bindings
            .labels
            .iter()
            .find_map(|(k, label)| (label == row).then(|| k.clone()))
            .ok_or_else(|| format!("missing {row} binding"))
    }
    pub(super) fn drink_at_well(&mut self, dirty: bool) -> Result<(), String> {
        if dirty {
            let sick = self.survival.drink(true);
            self.message(if sick {
                "Untreated water / sick"
            } else {
                "Untreated water / no refill"
            });
            return Ok(());
        }
        let empty = self.bottle(false)?;
        let n = self.hero.bag.count(&empty);
        if n > 0 {
            let full = self.bottle(true)?;
            let mut bag = self.hero.bag.clone();
            bag.remove_item(&empty, n).map_err(|e| e.to_string())?;
            bag.add_item(&full, n, &self.book.catalog)
                .map_err(|e| e.to_string())?;
            let before = self.hero.clone();
            self.hero.bag = bag;
            if let Err(e) = self.item_event(Task::Collect, &full, n) {
                self.hero = before;
                return Err(e);
            }
        }
        self.survival.drink(false);
        self.message(if n == 0 {
            "Drank clean water".into()
        } else {
            format!("Clean water / filled {n}")
        });
        Ok(())
    }
}

#[test]
#[ignore = "requires the mounted Hyper wells"]
fn wells_keep_bottles_and_repeat_illness_across_reload() {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir).unwrap();
    let world = p.instantiate(p.resolve("LI_Crafting").unwrap()).unwrap();
    let open = || PlayState::load(&dir, &world.scene).unwrap();
    let mut s = open();
    let empty = s.bottle(false).unwrap();
    let full = s.bottle(true).unwrap();
    let mut sources = [None, None];
    for (i, o) in s.objects.iter().enumerate() {
        if let Kind::Well(dirty) = o.kind {
            sources[usize::from(dirty)] = Some(i);
        }
    }
    let [clean, dirty] = sources.map(Option::unwrap);
    // Use the placed stacks. Exercise the conversion independently of
    // navigation, which is verified by the continuous workshop tape.
    let drops = s
        .objects
        .iter()
        .enumerate()
        .filter_map(|(i, o)| matches!(&o.kind,Kind::Pickup(id,_)if *id==empty).then_some(i))
        .collect::<Vec<_>>();
    for i in drops {
        s.interact(i).unwrap();
    }
    assert_eq!(s.hero.bag.count(&empty), 2);
    for _ in 0..3500 {
        s.step(Vec3::splat(1000.), PlayInput::default());
    }
    assert!(s.survival.meter("Hydration").unwrap().0 < 100.);
    s.interact(dirty).unwrap();
    assert_eq!(s.survival.meter("Hydration"), Some((100., 100.)));
    assert_eq!(s.hero.bag.count(&empty), 2);
    let mut restored = open();
    restored.restore(s.snapshot()).unwrap();
    for _ in 0..12 {
        s.interact(dirty).unwrap();
        restored.interact(dirty).unwrap();
        assert_eq!(s.digest(), restored.digest());
    }
    assert!(s.movement_scale() < 1.);
    assert_eq!(s.action_view().sick, Some(0));
    let mut after = open();
    after.restore(s.snapshot()).unwrap();
    assert_eq!(after.action_view().sick, Some(0));
    assert!(after.action_view().reach.is_none());
    s.interact(clean).unwrap();
    assert_eq!((s.hero.bag.count(&empty), s.hero.bag.count(&full)), (0, 2));
    s.interact(clean).unwrap();
    assert_eq!(s.hero.bag.count(&full), 2);
    s.use_item(&full, false).unwrap();
    assert_eq!((s.hero.bag.count(&empty), s.hero.bag.count(&full)), (1, 1));
}
