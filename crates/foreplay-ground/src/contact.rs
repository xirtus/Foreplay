// SPDX-License-Identifier: MPL-2.0
//! One contact event for a foot, a paw or a tyre pressing the ground.
//!
//! Simulations that own a ground store (`GroundMap`, soil, snow, sand) can take the same
//! [`GroundContact`] instead of keeping separate argument lists for each caller.

use crate::{GroundMap, Tile};

/// What pressed the ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContactKind {
    /// A person's boot or bare foot (sole outline: narrower arch, heel and ball bear harder).
    Foot,
    /// An animal's paw (compact rounded pad print).
    Paw,
    /// A vehicle tyre (rectangular patch aligned along `heading`).
    Tyre,
}

/// One foot, paw or tyre pressing the ground, in metres, radians and kilopascals.
///
/// `half` is `[along, across]` in the contact's local frame, where `heading = 0` points along `+x`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundContact {
    pub kind: ContactKind,
    /// World centre `[x, z]` in metres.
    pub at: [f32; 2],
    /// Direction the contact points in radians from `+x` towards `+z`.
    pub heading: f32,
    /// Half-length along `heading` and half-width across it `[along, across]` in metres.
    pub half: [f32; 2],
    /// Mean ground pressure in kilopascals (~80 kPa for a walking adult, ~220 kPa for a car tyre).
    pub kpa: f32,
    /// Bottom flatness in `0..=1` (0 = soft rounded print, 1 = crisp flat stamp).
    pub flat: f32,
    /// Horizontal slip velocity `[vx, vz]` in m/s (braking, turning, skidding).
    pub slip: [f32; 2],
}

impl GroundContact {
    /// A walking or running footfall centred at `at`.
    #[must_use]
    pub const fn foot(at: [f32; 2], heading: f32, half: [f32; 2], kpa: f32) -> Self {
        Self { kind: ContactKind::Foot, at, heading, half, kpa, flat: 0.35, slip: [0.0, 0.0] }
    }

    /// An animal paw print of `radius` metres centred at `at`.
    #[must_use]
    pub const fn paw(at: [f32; 2], heading: f32, radius: f32, kpa: f32) -> Self {
        Self { kind: ContactKind::Paw, at, heading, half: [radius, radius], kpa, flat: 0.15, slip: [0.0, 0.0] }
    }

    /// A tyre contact patch centred at `at`.
    #[must_use]
    pub const fn tyre(at: [f32; 2], heading: f32, half: [f32; 2], kpa: f32) -> Self {
        Self { kind: ContactKind::Tyre, at, heading, half, kpa, flat: 0.85, slip: [0.0, 0.0] }
    }

    /// Attaches horizontal slip velocity `[vx, vz]` in m/s.
    #[must_use]
    pub const fn with_slip(mut self, slip: [f32; 2]) -> Self {
        self.slip = slip;
        self
    }

    /// Radius in metres that encloses the contact patch for any `heading`. Returns `0.0` when
    /// `half` is non-positive or non-finite.
    #[must_use]
    pub fn reach(&self) -> f32 {
        let [ax, az] = self.half;
        if !(ax.is_finite()
            && az.is_finite()
            && ax > 0.0
            && az > 0.0
            && self.kpa.is_finite()
            && self.kpa > 0.0
            && self.at[0].is_finite()
            && self.at[1].is_finite()
            && self.heading.is_finite())
        {
            return 0.0;
        }
        let r = match self.kind {
            ContactKind::Tyre => ax.hypot(az),
            ContactKind::Foot | ContactKind::Paw => ax.max(az),
        };
        if r.is_finite() { r } else { 0.0 }
    }

    /// Normalized pressure weight in `0..=1` at world `(x, z)`. Returns 0 outside the patch or
    /// when inputs are non-finite or size/pressure is non-positive.
    #[must_use]
    pub fn weight_at(&self, x: f32, z: f32) -> f32 {
        if !(self.reach() > 0.0 && x.is_finite() && z.is_finite()) {
            return 0.0;
        }
        let (s, c) = self.heading.sin_cos();
        let inner = if self.flat.is_finite() { self.flat.clamp(0.0, 0.95) } else { 0.0 };
        self.weight_at_unit(x, z, s, c, inner)
    }

    fn weight_at_unit(&self, x: f32, z: f32, s: f32, c: f32, inner: f32) -> f32 {
        let [ax, az] = self.half;
        let (dx, dz) = (x - self.at[0], z - self.at[1]);
        let (u, v) = ((dx * c + dz * s) / ax, (-dx * s + dz * c) / az);
        match self.kind {
            ContactKind::Foot => {
                // Sole outline: narrower heel, pinched arch, broader ball, rounded toe.
                let width = 0.70 + 0.30 * smooth(-0.35, 0.30, u) - 0.12 * (-((u + 0.05) / 0.22).powi(2)).exp();
                let e = u * u + (v / width).powi(2);
                if !(e < 1.0) {
                    return 0.0;
                }
                let rim = smooth(1.0, inner, e);
                let bear = 0.78 + 0.22 * ((-((u + 0.62) / 0.25).powi(2)).exp() + (-((u - 0.42) / 0.28).powi(2)).exp());
                (rim * bear).clamp(0.0, 1.0)
            }
            ContactKind::Paw => {
                let e = u * u + v * v;
                if !(e < 1.0) { 0.0 } else { smooth(1.0, inner, e) }
            }
            ContactKind::Tyre => {
                let m = u.abs().max(v.abs());
                if !(m < 1.0) { 0.0 } else { smooth(1.0, inner, m) }
            }
        }
    }
}

fn smooth(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn slip_speed(slip: [f32; 2]) -> f32 {
    if slip[0].is_finite() && slip[1].is_finite() {
        let v = slip[0].hypot(slip[1]);
        if v.is_finite() { v } else { 0.0 }
    } else {
        0.0
    }
}

impl GroundMap {
    /// Stamps a [`GroundContact`] into the cells it covers using [`GroundMap::update_in`].
    ///
    /// `depth` is the deepest depression in metres at full weight (`<= 0` leaves height unchanged)
    /// and `wear` is the wear amount in `0..=1`. Horizontal slip increases depression and wear.
    /// Returns the touched cell block.
    pub fn press(&mut self, contact: &GroundContact, depth: f32, wear: f32) -> Tile {
        let reach = contact.reach();
        if !(reach > 0.0) {
            return Tile { at: [0, 0], size: [0, 0] };
        }
        let depth = if depth.is_finite() { depth.max(0.0) } else { 0.0 };
        let wear = if wear.is_finite() { wear.clamp(0.0, 1.0) } else { 0.0 };
        if depth == 0.0 && wear == 0.0 {
            return Tile { at: [0, 0], size: [0, 0] };
        }
        let speed = slip_speed(contact.slip);
        let skid = speed / (speed + 2.0);
        let depth_eff = depth * (1.0 + 0.5 * skid);
        let wear_eff = (wear * (1.0 + 0.75 * skid)).clamp(0.0, 1.0);
        let (s, c) = contact.heading.sin_cos();
        let inner = if contact.flat.is_finite() { contact.flat.clamp(0.0, 0.95) } else { 0.0 };
        let area = self.around(contact.at[0], contact.at[1], reach);
        let (n0, [ox, oz], cell) = (self.n[0], self.corner, self.cell);
        self.update_in(area, |k, c_state| {
            let cx = ox + ((k % n0) as f32 + 0.5) * cell;
            let cz = oz + ((k / n0) as f32 + 0.5) * cell;
            if !(cx.is_finite() && cz.is_finite()) {
                return;
            }
            let w = contact.weight_at_unit(cx, cz, s, c, inner);
            if w > 0.0 {
                if depth_eff > 0.0 {
                    c_state.height = c_state.height.min(-depth_eff * w);
                }
                if wear_eff > 0.0 {
                    let mark = wear_eff * w;
                    c_state.wear = c_state.wear.max(mark);
                    c_state.growth = c_state.growth.min(-mark);
                }
            }
        });
        area
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn foot_paw_and_tyre_stamp_only_their_local_tiles() {
        let mut map = GroundMap::new([200, 200], 0.02, [-2.0, -2.0]);
        let mut seen = map.version();

        let foot = GroundContact::foot([-1.0, -1.0], 0.0, [0.14, 0.055], 85.0);
        let paw = GroundContact::paw([0.0, 0.0], 0.3, 0.06, 40.0);
        let tyre = GroundContact::tyre([1.0, 1.0], FRAC_PI_2 * 0.5, [0.14, 0.10], 220.0).with_slip([1.5, 0.0]);

        for c in [&foot, &paw, &tyre] {
            map.press(c, 0.02, 0.8);
        }

        let tiles = map.changed_since(&mut seen);
        assert_eq!(tiles.len(), 3, "three distant contacts touch three tiles");
        for c in [&foot, &paw, &tyre] {
            let hit = map.at(c.at[0], c.at[1]);
            assert!(hit.height < -0.015, "{:?} should depress centre: {hit:?}", c.kind);
            assert!(hit.wear > 0.6, "{:?} should wear centre: {hit:?}", c.kind);
            assert!(hit.growth < -0.6, "{:?} should flatten cover: {hit:?}", c.kind);
        }
        assert_eq!(map.at(-1.0, 1.0).height, 0.0, "untouched corner stays flat");
    }

    #[test]
    fn tyre_respects_heading_and_repeated_press_is_idempotent() {
        let mut map = GroundMap::new([100, 100], 0.02, [-1.0, -1.0]);
        let tyre = GroundContact::tyre([0.0, 0.0], FRAC_PI_2, [0.20, 0.06], 220.0);
        map.press(&tyre, 0.03, 0.9);
        assert!(map.at(0.0, 0.15).height < -0.01, "long axis rotated to +z");
        assert_eq!(map.at(0.15, 0.0).height, 0.0, "narrow axis stays clear along +x");

        let before = map.version();
        map.press(&tyre, 0.03, 0.9);
        assert_eq!(map.version(), before, "same contact twice does not dig deeper or dirty tiles");
    }

    #[test]
    fn zero_load_or_size_is_a_noop() {
        let mut map = GroundMap::new([32, 32], 0.05, [0.0, 0.0]);
        let mut seen = map.version();
        let dry = GroundContact::paw([0.5, 0.5], 0.0, 0.1, 0.0);
        let tiny = GroundContact::foot([0.5, 0.5], 0.0, [0.0, 0.05], 80.0);
        assert_eq!(map.press(&dry, 0.02, 1.0).size, [0, 0]);
        assert_eq!(map.press(&tiny, 0.02, 1.0).size, [0, 0]);
        assert!(map.changed_since(&mut seen).is_empty());
    }

    #[test]
    fn non_finite_and_negative_inputs_are_noops() {
        let mut map = GroundMap::new([32, 32], 0.05, [0.0, 0.0]);
        let mut seen = map.version();
        let bad = [
            GroundContact::paw([0.5, 0.5], 0.0, 0.1, f32::NAN),
            GroundContact::paw([0.5, 0.5], 0.0, 0.1, f32::INFINITY),
            GroundContact::paw([0.5, 0.5], 0.0, 0.1, -50.0),
            GroundContact::foot([0.5, 0.5], 0.0, [f32::NAN, 0.05], 80.0),
            GroundContact::foot([0.5, 0.5], 0.0, [-0.14, 0.05], 80.0),
            GroundContact::tyre([0.5, 0.5], 0.0, [f32::MAX, f32::MAX], 220.0),
            GroundContact::tyre([f32::INFINITY, 0.5], 0.0, [0.1, 0.1], 220.0),
            GroundContact::paw([0.5, 0.5], f32::NAN, 0.1, 40.0),
        ];
        for c in &bad {
            assert_eq!(c.reach(), 0.0, "bad reach for {c:?}");
            assert_eq!(c.weight_at(0.5, 0.5), 0.0, "bad weight for {c:?}");
            assert_eq!(map.press(c, 0.02, 0.8).size, [0, 0], "bad press for {c:?}");
        }
        let ok = GroundContact::paw([0.5, 0.5], 0.0, 0.1, 40.0);
        assert_eq!(ok.weight_at(f32::NAN, 0.5), 0.0);
        assert_eq!(map.press(&ok, f32::NAN, f32::NAN).size, [0, 0]);
        assert_eq!(map.press(&ok, -0.02, -0.5).size, [0, 0]);
        assert!(map.changed_since(&mut seen).is_empty());

        let nan_flat = GroundContact { flat: f32::NAN, ..ok };
        let w = nan_flat.weight_at(0.5, 0.5);
        assert!(w.is_finite() && w > 0.0, "NaN flat falls back cleanly: {w}");
    }

    #[test]
    fn slip_increases_depth_and_wear_and_ignores_non_finite_slip() {
        let new = || GroundMap::new([100, 100], 0.02, [-1.0, -1.0]);
        let base_contact = GroundContact::tyre([0.0, 0.0], 0.0, [0.16, 0.09], 220.0);
        let slip_contact = base_contact.with_slip([1.5, 0.0]);

        let (mut m_base, mut m_slip) = (new(), new());
        m_base.press(&base_contact, 0.02, 0.5);
        m_slip.press(&slip_contact, 0.02, 0.5);

        let c_base = m_base.at(0.0, 0.0);
        let c_slip = m_slip.at(0.0, 0.0);
        assert!(c_slip.height < c_base.height, "slip should dig deeper: {c_slip:?} vs {c_base:?}");
        assert!(c_slip.wear > c_base.wear, "slip should increase wear: {c_slip:?} vs {c_base:?}");
        assert!(c_slip.growth < c_base.growth, "slip should flatten cover more: {c_slip:?} vs {c_base:?}");

        for bad_slip in [
            [f32::NAN, 0.0],
            [0.0, f32::INFINITY],
            [f32::NEG_INFINITY, 1.0],
            [f32::MAX, f32::MAX],
        ] {
            let mut m_bad = new();
            m_bad.press(&base_contact.with_slip(bad_slip), 0.02, 0.5);
            assert_eq!(m_bad.cells(), m_base.cells(), "non-finite slip {bad_slip:?} acts as zero slip");
        }
    }
}
