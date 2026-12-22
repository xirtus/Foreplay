// SPDX-License-Identifier: MPL-2.0
//! Mirrors BPI_ClassSelection_GameInstance Get/Set Selected Class and
//! Get/Set Class Attributes. Package 503 has no default definition. Only
//! explicit selection opts in to these original rules; no spells in base.
use super::super::{Menu, PlayInput, PlayState, Survival, social};
use super::{Class, ClassInfo, Effect, RULES, Rules};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

struct Catalog {
    classes: [Class; 3],
    key: u64,
}
fn catalog() -> &'static Catalog {
    static BOOK: OnceLock<Catalog> = OnceLock::new();
    BOOK.get_or_init(|| {
        let rules: Rules = serde_json::from_slice(RULES).expect("bundled class catalog");
        assert!(
            rules.version == 1
                && rules.classes.iter().all(|c| {
                    !c.name.is_empty()
                        && !c.passive.is_empty()
                        && c.strength > 0.
                        && match c.effect {
                            Effect::Ward => c.strength < 1.,
                            Effect::Health | Effect::Stamina => c.strength <= 10.,
                            _ => false,
                        }
                })
        );
        Catalog {
            classes: rules.classes,
            key: social::mix(0xcbf29ce484222325, RULES),
        }
    })
}
fn info(c: &Class) -> ClassInfo<'_> {
    ClassInfo {
        name: &c.name,
        passive: &c.passive,
        description: &c.description,
    }
}
#[derive(Clone, Copy, Debug)]
pub struct ClassPanel {
    pub cursor: usize,
    pub selected: Option<usize>,
    pub classes: [ClassInfo<'static>; 3],
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::hyper_play) struct Selection {
    key: u64,
    index: u8,
    pulse: u8,
}
impl Selection {
    pub(in crate::hyper_play) fn valid(&self, s: &PlayState) -> bool {
        self.key == catalog().key && self.index < 3 && self.pulse < 120 && available(s)
    }
    fn role(&self) -> &'static Class {
        &catalog().classes[usize::from(self.index)]
    }
    pub(in crate::hyper_play) fn tick(&mut self, s: &mut Survival) {
        self.pulse = (self.pulse + 1) % 120;
        if self.pulse == 0 && s.can_channel("Health") {
            let c = self.role();
            match c.effect {
                Effect::Health => s.channel("Health", c.strength),
                Effect::Stamina => s.channel("Stamina", c.strength),
                _ => {}
            }
        }
    }
    pub(in crate::hyper_play) fn exposure(&self) -> f64 {
        let c = self.role();
        if c.effect == Effect::Ward {
            1. - c.strength
        } else {
            1.
        }
    }
    pub(in crate::hyper_play) fn digest(&self, h: u64) -> u64 {
        social::mix(
            social::mix(h, &self.key.to_le_bytes()),
            &[self.index, self.pulse],
        )
    }
}
pub(in crate::hyper_play) fn available(s: &PlayState) -> bool {
    s.wayfarer.is_none()
        && ["Health", "Stamina"]
            .iter()
            .all(|k| s.survival.meter(k).is_some())
}
impl PlayState {
    pub fn class_selection(&self) -> Option<ClassInfo<'_>> {
        if let Some(w) = &self.wayfarer {
            return w.role().map(info);
        }
        self.base_class.as_ref().map(|s| info(s.role()))
    }
    pub fn class_panel(&self) -> Option<ClassPanel> {
        (self.menu == Menu::Classes).then(|| ClassPanel {
            cursor: self.cursor,
            selected: self.base_class.map(|s| usize::from(s.index)),
            classes: catalog().classes.each_ref().map(info),
        })
    }
    pub(in crate::hyper_play) fn class_rows(&self) -> Vec<(String, String)> {
        let v = self.class_panel().unwrap();
        let mut rows = vec![("Local classes".into(), "Passive only".into())];
        for (i, c) in v.classes.iter().enumerate() {
            rows.push((
                format!(
                    "{}{} {}",
                    if v.cursor == i { ">" } else { " " },
                    i + 1,
                    c.name
                ),
                format!(
                    "{}{}",
                    if v.selected == Some(i) {
                        "Active · "
                    } else {
                        ""
                    },
                    c.passive
                ),
            ));
        }
        rows.push(("Effect".into(), v.classes[v.cursor].description.into()));
        rows
    }
    pub(in crate::hyper_play) fn class_input(&mut self, i: PlayInput) -> bool {
        if self.menu != Menu::Classes {
            if i.profile
                && i.single
                && matches!(self.menu, Menu::Walk | Menu::Profile(_))
                && available(self)
            {
                self.menu(Menu::Classes);
                self.cursor = self.base_class.map_or(0, |s| usize::from(s.index));
                return true;
            }
            return false;
        }
        if i.profile {
            self.menu(Menu::Walk);
            return true;
        }
        if let Some(n @ 1..=3) = i.selected {
            self.cursor = (n - 1) as usize;
        } else if i.previous != i.next {
            self.cursor = (self.cursor + if i.next { 1 } else { 2 }) % 3;
        }
        if i.alternate && i.single {
            self.base_class = None;
            self.message("Class cleared");
        } else if i.confirm || i.use_object {
            if !self.survival.can_channel("Health") {
                self.message("Recover first");
                return true;
            }
            if self
                .base_class
                .is_none_or(|s| s.index as usize != self.cursor)
            {
                self.base_class = Some(Selection {
                    key: catalog().key,
                    index: self.cursor as u8,
                    pulse: 0,
                });
            }
            self.message(format!(
                "Local class · {}",
                catalog().classes[self.cursor].name
            ));
        }
        true
    }
}

#[test]
#[ignore = "mounted Hyper"]
fn original_class_passive_and_discontinuities() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let w = p.instantiate(p.resolve("LI_Vendors")?)?;
    let fresh = || PlayState::load(&dir, &w.scene);
    let mut s = fresh()?;
    let idle = PlayInput::default();
    let feet = bevy_math::Vec3::splat(9000.);
    assert!(
        s.class_selection().is_none()
            && serde_json::to_value(s.snapshot())
                .unwrap()
                .get("base_class")
                .is_none()
    );
    s.step(
        feet,
        PlayInput {
            profile: true,
            single: true,
            ..idle
        },
    );
    assert_eq!(s.class_panel().unwrap().selected, None);
    for (n, meter, gain) in [(1, "Health", 1.5), (2, "Stamina", 6.)] {
        s.step(
            feet,
            PlayInput {
                selected: Some(n),
                confirm: true,
                ..idle
            },
        );
        assert_eq!(s.class_panel().unwrap().selected, Some((n - 1) as usize));
        for _ in 0..119 {
            s.step(feet, idle);
        }
        s.survival.channel(meter, -25.);
        let saved = serde_json::to_value(s.snapshot()).unwrap();
        let mut restored = fresh()?;
        restored.restore(serde_json::from_value(saved.clone()).unwrap())?;
        let mut control = fresh()?;
        control.restore(serde_json::from_value(saved).unwrap())?;
        control.base_class = None;
        for g in [&mut s, &mut restored, &mut control] {
            g.step(feet, idle);
        }
        assert_eq!(s.digest(), restored.digest());
        assert!(
            (s.survival.meter(meter).unwrap().0 - control.survival.meter(meter).unwrap().0 - gain)
                .abs()
                < 1e-6
        );
    }
    s.step(
        feet,
        PlayInput {
            selected: Some(3),
            confirm: true,
            ..idle
        },
    );
    let old = s.survival.meter("Health").unwrap().0;
    s.survival
        .tick(None, -10., s.base_class.unwrap().exposure());
    assert!((old - s.survival.meter("Health").unwrap().0 - 7.).abs() < 0.1);
    s.step(feet, PlayInput { back: true, ..idle });
    let mut target = fresh()?;
    target.restore(target.crossing_snapshot(&s)?)?;
    assert_eq!(
        target.class_selection().unwrap().name,
        s.class_selection().unwrap().name
    );
    for (k, v) in [("index", 3), ("pulse", 120), ("key", 0)] {
        let mut bad = serde_json::to_value(s.snapshot()).unwrap();
        bad["base_class"][k] = v.into();
        assert!(
            fresh()?
                .restore(serde_json::from_value(bad).unwrap())
                .is_err()
        );
    }
    s.step(
        feet,
        PlayInput {
            profile: true,
            single: true,
            ..idle
        },
    );
    s.step(
        feet,
        PlayInput {
            alternate: true,
            single: true,
            ..idle
        },
    );
    assert!(s.class_selection().is_none());
    Ok(())
}
