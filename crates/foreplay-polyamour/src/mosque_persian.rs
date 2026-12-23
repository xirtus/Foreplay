// SPDX-License-Identifier: MPL-2.0
//! The Shah Mosque in Isfahan; not written yet.
use crate::building_model::BuildingModel;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShahMosqueSpec {}

pub fn shah_mosque(_s: &ShahMosqueSpec) -> Result<BuildingModel, String> {
    Err("not written yet".into())
}
