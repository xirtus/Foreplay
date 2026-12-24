// SPDX-License-Identifier: MPL-2.0
//! IM_Interaction::IA_Cycle_Forward / IA_Cycle_Backward.
//! The mounted AC_CH_Interact_Base has a 300 cm interaction distance.
//! Foreplay orders candidates in scene order and uses the nearest until
//! the player requests an explicit selection. Overlap events stay independent.
use super::*;

#[derive(Debug, Default)]
pub(super) struct Focus {
    pub(super) choices: Vec<usize>,
    pub(super) manual: bool,
}

impl PlayState {
    /// One-based selection and total. Mouse zoom is available when absent.
    pub fn focus_cycle(&self) -> Option<(usize, usize)> {
        if !self.walking() || self.focus.choices.len() < 2 {
            return None;
        }
        let index = self.near?;
        let at = self.focus.choices.binary_search(&index).ok()?;
        Some((at + 1, self.focus.choices.len()))
    }
    pub(super) fn cycle_focus(&mut self, old: Option<usize>, input: PlayInput) {
        // The loopback guest protocol intentionally checks the nearest
        // contact again at the host. Do not present an unavailable choice.
        if input.guest {
            self.focus.manual = false;
            self.focus.choices.clear();
            return;
        }
        let choices = &self.focus.choices;
        if self.focus.manual {
            if let Some(kept) = old.filter(|i| choices.binary_search(i).is_ok()) {
                self.near = Some(kept);
            } else {
                self.focus.manual = false
            }
        }
        if !self.walking() || input.previous == input.next || choices.len() < 2 {
            return;
        }
        let Some(at) = self.near.and_then(|idx| choices.binary_search(&idx).ok()) else {
            return;
        };
        let n = choices.len();
        let i = if input.next {
            (at + 1) % n
        } else {
            (at + n - 1) % n
        };
        self.near = Some(choices[i]);
        self.focus.manual = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires mounted Hyper"]
    fn overlap_focus_persists_only_while_reachable() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let project = crate::hyper::Project::mount(&path).unwrap();
        let world = project
            .instantiate(project.resolve("LI_Crafting").unwrap())
            .unwrap();
        let mut s = PlayState::load(&path, &world.scene).unwrap();
        let p = s
            .objects
            .iter()
            .find(|a| {
                matches!(a.kind, Kind::Pickup(..))
                    && s.objects
                        .iter()
                        .filter(|b| {
                            matches!(b.kind, Kind::Pickup(..)) && a.pos.distance_squared(b.pos) < 9.
                        })
                        .count()
                        > 1
            })
            .expect("adjacent pickups")
            .pos;
        let idle = PlayInput::default();
        let next = PlayInput { next: true, ..idle };
        let previous = PlayInput {
            previous: true,
            ..idle
        };
        s.step(p, idle);
        let (first, n) = s.focus_cycle().unwrap();
        let original = s.near.unwrap();
        s.step(p, next);
        let selected = s.near.unwrap();
        assert_ne!(original, selected);
        assert_eq!(s.focus_cycle(), Some((first % n + 1, n)));
        s.step(p, previous);
        assert_eq!(s.near, Some(original));
        for _ in 0..n {
            s.step(p, previous)
        }
        assert_eq!(s.near, Some(original));
        s.step(p, next);
        s = snapshot::roundtrip(&s, "LI_Crafting");
        s.step(p, idle);
        assert_eq!(s.near, Some(selected));
        s.step(
            p,
            PlayInput {
                inventory: true,
                ..idle
            },
        );
        assert_eq!(s.focus_cycle(), None);
        s.step(p, next);
        assert_eq!(s.near, Some(selected));
        s.step(p, PlayInput { back: true, ..idle });
        s.step(
            p,
            PlayInput {
                guest: true,
                ..next
            },
        );
        assert_eq!(s.near, Some(original));
        assert_eq!(s.focus_cycle(), None);
        s.step(p, next);
        s.step(p + Vec3::Y * 12., idle);
        s.step(p, idle);
        assert_eq!(s.near, Some(original));
        for _ in 1..n {
            s.step(p, next);
            if matches!(s.objects[s.near.unwrap()].kind, Kind::Pickup(..)) {
                break;
            }
        }
        let chosen = s.objects[s.near.unwrap()].node;
        assert_ne!(chosen, s.objects[original].node);
        s.step(
            p,
            PlayInput {
                use_object: true,
                ..idle
            },
        );
        assert!(s.taken(chosen));
        assert!(!s.taken(s.objects[original].node));
        s.step(p, idle);
        assert_eq!(s.near, Some(original));
    }
}
