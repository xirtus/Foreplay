// SPDX-License-Identifier: MPL-2.0
//! Render inputs in 120 Hz campaign ticks. One-shot reaches never modify
//! inventory or expire from render time. Active work and effects read their
//! own checkpointed clocks without a second timer.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ActionView {
    /// (elapsed ticks, target position, select a hand by side).
    pub reach: Option<(u8, Vec3, bool)>,
    /// (ticks elapsed, ticks until completion).
    pub work: Option<(u32, u32)>,
    /// Elapsed ticks of the corresponding active F_State_Effects rows.
    /// Sickness and poisoning share the same authored montage.
    pub sick: Option<u64>,
    pub hungry: Option<u64>,
    pub fire: Option<u64>,
    pub drunk: Option<u64>,
}

impl PlayState {
    pub(crate) fn reset_action(&mut self) {
        self.reach = None;
    }
    pub(super) fn advance_action(&mut self) {
        if let Some((age, _, _)) = &mut self.reach {
            *age += 1;
            if *age >= 60 {
                self.reset_action()
            }
        }
    }
    pub(super) fn action_success(&mut self, i: usize) {
        let obj = &self.objects[i];
        let pickup = match obj.kind {
            Kind::Pickup(..) => true,
            Kind::Fixture(i) => self
                .fixtures()
                .nth(i)
                .is_some_and(|f| f.role == FixtureRole::Control),
            Kind::Well(_) | Kind::Chest | Kind::Bench(_) => false,
            _ => return,
        };
        self.reach = Some((0, obj.pos, pickup));
    }
    pub(crate) fn crafting_node(&self) -> Option<NodeId> {
        let index = match self.menu {
            Menu::Craft(Some(i)) => i,
            Menu::Queue(_) => self.work.as_ref()?.bench?,
            _ => return None,
        };
        Some(self.objects.get(index)?.node)
    }

    pub fn action_view(&self) -> ActionView {
        let work = self
            .work
            .as_ref()
            .filter(|w| w.held.is_empty() && !self.unlit(w.bench))
            .map(|w| {
                let total = (self.book.recipes[&w.recipe].seconds * 120. * f64::from(w.batches))
                    .ceil() as u32;
                (total.saturating_sub(w.ticks), w.ticks)
            });
        ActionView {
            reach: self.reach,
            work,
            sick: ["State Effect.Sick", "State Effect.Poisoned"]
                .into_iter()
                .filter_map(|tag| self.survival.effect_ticks(tag))
                .min(),
            hungry: self.survival.effect_ticks("State Effect.Hungry"),
            fire: self.survival.effect_ticks("State Effect.On Fire"),
            drunk: self.survival.effect_ticks("State Effect.Drunk"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "mounted Hyper interaction clocks"]
    fn successful_reach_survives_dropped_frames_but_not_reloads() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let project = crate::hyper::Project::mount(&path).unwrap();
        let world = project
            .instantiate(project.resolve("LI_Crafting").unwrap())
            .unwrap();
        let mut s = PlayState::load(&path, &world.scene).unwrap();
        let i = s
            .objects
            .iter()
            .position(|o| matches!(o.kind, Kind::Pickup(..)))
            .unwrap();
        let pos = s.objects[i].pos;
        s.interact(i).unwrap();
        assert_eq!(s.action_view().reach, Some((0, pos, true)));
        assert!(
            snapshot::roundtrip(&s, "LI_Crafting")
                .action_view()
                .reach
                .is_none()
        );
        for _ in 0..59 {
            s.step(pos, PlayInput::default())
        }
        assert_eq!(s.action_view().reach, Some((59, pos, true)));
        s.step(pos, PlayInput::default());
        assert!(s.action_view().reach.is_none());
        assert!(s.interact(i).is_err());
        assert!(s.action_view().reach.is_none());
    }
}
