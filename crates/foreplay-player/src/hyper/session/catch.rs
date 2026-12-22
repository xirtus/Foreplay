// SPDX-License-Identifier: MPL-2.0
//! Mirrors Jump / Traverse and GetTraversalCheckInputs in AC_CH_Extended_Mover.
//! The host traces a candidate through Ground, then verifies a swept ascent
//! with actual level colliders before consuming the ordinary climb budget.
use super::*;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Probe {
    version: u8,
    reach: f32,
    radius: f32,
    half: f32,
    lift: f32,
    #[serde(skip)]
    pub(super) signature: u64,
    #[serde(skip)]
    pub(super) from: u32,
}
impl Probe {
    pub(super) fn load(dir: &Path) -> Result<Option<Self>, String> {
        let file = dir.join("motion/catch.json");
        if !file.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let raw = crate::hyper::bounded(&file, 1024)?;
        let mut probe: Self = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if probe.version != 1
            || !(0.05..=1.25).contains(&probe.reach)
            || !(0.05..=0.5).contains(&probe.radius)
            || !(probe.radius..=1.25).contains(&probe.half)
            || !(0.01..=1.).contains(&probe.lift)
        {
            return Err("Invalid airborne trace".into());
        }
        probe.signature = crate::hyper::fingerprint(0xcbf29ce484222325, &raw);
        Ok(Some(probe))
    }
}
impl Campaign {
    /// LIFT carries held Space through the existing remapped input channel.
    /// Jump edges can also request a grab mid-fall. A released jump cannot.
    pub(super) fn catch_landing(&self, heading: Vec3) -> Option<Vec3> {
        let trace = self.catch.as_ref()?;
        let p = &self.player;
        if self.tick < trace.from
            || self.last_command.buttons & (JUMP | LIFT) == 0
            || self.jet
            || p.mode != Mode::Airborne
            || p.velocity.y >= 0.
            || p.mounted
            || self.ride.is_some()
            || self.last_command.buttons & CROUCH != 0
        {
            return None;
        }
        let cfg = self.motion?;
        let q = self
            .floor
            .ledge(p.position, heading, cfg.width, cfg.depth, cfg.lateral)?;
        let edge = (q - p.position).with_y(0.).length() - cfg.depth;
        // The in-air probe extends upward over its travel. Its capsule
        // establishes a reachable lip. Ground::ledge validates the landing.
        let rise = q.y - p.position.y;
        if edge > trace.reach + trace.radius
            || rise > 2. * trace.half + trace.lift * (edge / trace.reach).clamp(0., 1.)
        {
            return None;
        }
        Some(q)
    }
}
