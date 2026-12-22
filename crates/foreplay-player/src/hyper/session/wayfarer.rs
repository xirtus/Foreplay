// SPDX-License-Identifier: MPL-2.0
//! Local-only rule variant. Base replays retain their original inventory domain.
use super::*;

impl Campaign {
    /// Call on a fresh campaign before loading, recording or playing any tick.
    pub fn enable_wayfarer(&mut self, project: &Project) -> Result<(), String> {
        if self.tick != 0
            || !self.network.is_empty()
            || self.play.wayfarer_enabled()
            || !self.source.starts_with(&project.data.property_sha256)
        {
            return Err("Wayfarer requires a fresh local campaign and matching project".into());
        }
        let tags = project.tags().ok_or("Missing Wayfarer tag mapper")?;
        let bytes = super::super::bounded(&self.dir.join("wayfarer.json"), 8192)?;
        let gates = self.seed_gates()?;
        let wheel = starwheel::Rules::load(&self.dir, &project.data.property_sha256)?;
        let mark = self
            .play
            .start_wayfarer(tags, &project.data.property_sha256, &bytes)?;
        self.gates = gates;
        self.wheel_rules = wheel;
        self.steed = self.seed_steed();
        self.source.push_str(&format!("-wayfarer-{mark:016x}"));
        Ok(())
    }
    pub(super) fn reapply_variant(&self, game: &mut Self, project: &Project) -> Result<(), String> {
        if self.play.wayfarer_enabled() {
            game.enable_wayfarer(project)?;
        }
        Ok(())
    }
    pub(super) fn network_allowed(&self) -> Result<(), String> {
        if self.visiting() {
            Err("Finish the transfer before joining a room".into())
        } else if self.play.wayfarer_enabled() {
            Err("Wayfarer is single-player only".into())
        } else {
            Ok(())
        }
    }
    pub(super) fn valid_variant(&self, c: Command) -> bool {
        if self.play.wayfarer_enabled() {
            c.buttons & (GUEST | MIRROR_CIRCUIT) == 0 && c.buttons >> PLATE_SHIFT == 0
        } else {
            c.slot <= 9 || c.slot == 17
        }
    }
}
