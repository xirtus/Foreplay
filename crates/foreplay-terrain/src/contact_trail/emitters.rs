// SPDX-License-Identifier: MPL-2.0
//! Per-foot contact gating for locomotion clients.

use super::{
    ContactKind, ContactStamp, ContactTrail, GranularSnowContact, StampReceipt, TrailError,
    TrailMaterial,
};

#[derive(Clone, Copy, Debug)]
pub struct BootContact {
    pub support_id: u64,
    pub center_xz_m: [f32; 2],
    pub forward_xz: [f32; 2],
    pub half_length_m: f32,
    pub half_width_m: f32,
    pub load_n: f32,
    pub material: TrailMaterial,
    pub wetness: f32,
}

/// Give each boot its own tracker. Clients report `None` when that boot lifts.
/// The existing print deepens only as its measured load increases.
#[derive(Debug, Default)]
pub struct BootPrintTracker {
    planted: Option<BootContact>,
    retained_cut_m: f32,
}

impl BootPrintTracker {
    pub fn update(
        &mut self,
        trail: &mut ContactTrail,
        contact: Option<BootContact>,
    ) -> Result<Option<StampReceipt>, TrailError> {
        self.update_with_cut(trail, contact, None)
    }

    /// Supply the depth retained by the substrate after a boot unloads.
    pub fn update_with_cut(
        &mut self,
        trail: &mut ContactTrail,
        contact: Option<BootContact>,
        retained_cut_m: Option<f32>,
    ) -> Result<Option<StampReceipt>, TrailError> {
        self.update_profile(trail, contact, retained_cut_m, None)
    }

    /// Plant a boot with the regional snow response as its retained profile.
    /// Continued loading submits only the additional cut.
    pub fn update_granular_snow(
        &mut self,
        trail: &mut ContactTrail,
        contact: Option<BootContact>,
        profile: GranularSnowContact,
    ) -> Result<Option<StampReceipt>, TrailError> {
        self.update_profile(trail, contact, Some(profile.cut_depth_m), Some(profile))
    }

    fn update_profile(
        &mut self,
        trail: &mut ContactTrail,
        contact: Option<BootContact>,
        retained_cut_m: Option<f32>,
        granular: Option<GranularSnowContact>,
    ) -> Result<Option<StampReceipt>, TrailError> {
        let Some(contact) = contact else {
            self.planted = None;
            self.retained_cut_m = 0.0;
            return Ok(None);
        };
        if retained_cut_m.is_some_and(|depth| !depth.is_finite() || depth < 0.0) {
            return Err(TrailError::InvalidStamp);
        }
        if let Some(profile) = granular {
            profile.validate()?;
        }
        let prior = self
            .planted
            .filter(|boot| boot.support_id == contact.support_id);
        let added_load = contact.load_n - prior.map_or(0.0, |boot| boot.load_n);
        if added_load < 10.0 {
            return Ok(None);
        }
        let boot = prior.unwrap_or(contact);
        let stamp = ContactStamp {
            support_id: boot.support_id,
            start_xz_m: boot.center_xz_m,
            end_xz_m: boot.center_xz_m,
            direction_xz: boot.forward_xz,
            half_length_m: boot.half_length_m,
            half_width_m: boot.half_width_m,
            load_n: added_load,
            slip_work_j: 0.0,
            kind: ContactKind::Boot,
            material: boot.material,
            wetness: boot.wetness,
        };
        let receipt = if let Some(retained_cut_m) = retained_cut_m {
            let prior_cut_m = prior.map_or(0.0, |_| self.retained_cut_m);
            let added_cut_m = (retained_cut_m - prior_cut_m).max(0.0);
            let receipt = match granular {
                Some(mut profile) => {
                    profile.cut_depth_m = added_cut_m;
                    trail.apply_granular_snow_stamp(stamp, profile)?
                }
                None => trail.apply_stamp_with_cut(stamp, added_cut_m)?,
            };
            self.retained_cut_m = prior_cut_m.max(retained_cut_m);
            receipt
        } else {
            trail.apply_stamp(stamp)?
        };
        self.planted = Some(BootContact {
            load_n: contact.load_n,
            ..boot
        });
        Ok(Some(receipt))
    }
}
