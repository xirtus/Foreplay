// SPDX-License-Identifier: MPL-2.0
//! Wayfarer-only stewardship sites north of the LI_Vendors arrival.
//! Project back to terrain heights. No authored landscape is edited.
use super::*;

impl Campaign {
    pub fn field_sites(&self) -> impl Iterator<Item = FieldSite> + '_ {
        let origin = self
            .play
            .wayfarer_enabled()
            .then(|| {
                self.arrivals
                    .iter()
                    .find(|v| v.level == 1873)
                    .map(|v| v.position)
            })
            .flatten();
        [
            (FieldKind::Garden, 10., -60.),
            (FieldKind::Willow, 3., -61.),
            (FieldKind::Shore, 18., -85.),
        ]
        .into_iter()
        .filter_map(move |(k, x, z)| {
            let pos = origin? + Vec3::new(x, 0., z);
            let y = self.floor.landscape.as_ref()?.sample(pos.x, pos.z)?;
            if self.water_surface_at(pos).is_some_and(|level| level >= y) {
                return None;
            }
            self.play.field_site(pos.with_y(y), k)
        })
    }
    fn field_nearest(&self) -> Option<(FieldSite, f32)> {
        self.field_sites()
            .map(|s| (s, s.position.distance(self.player.position)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
    pub fn field_hint(&self) -> Option<FieldHint> {
        if !self.play.walking() {
            return None;
        }
        let (site, d) = self.field_nearest()?;
        (d <= 15.)
            .then(|| self.play.field_hint_at(site, d))
            .flatten()
    }
    pub(super) fn field_tick(&mut self, using: bool, free: bool) {
        if !self.play.wayfarer_enabled() {
            return;
        }
        let allowed = free
            && self.play.walking()
            && self.player.mode == Mode::Grounded
            && self.play.respawn_seconds().is_none();
        self.play.work_field(self.field_nearest(), using, allowed)
    }
}
