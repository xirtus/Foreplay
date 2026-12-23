// SPDX-License-Identifier: MPL-2.0
//! Shared presentation geometry for the native and Rays House waterfall views.

use bevy_math::{Vec2, Vec3};

use foreplay_terrain::shore_contact::ShoreContactConfig;
use foreplay_terrain::shore_pulse::{
    SHORE_PULSE_FILM_EQUIVALENT_M, SHORE_PULSE_FOAM_YIELD_KG_PER_M3, SHORE_PULSE_MAX_FOAM_MASS_KG,
    SHORE_PULSE_MAX_WETTING_FLUX, SHORE_PULSE_TICK_SECONDS, ShorePulse, ShorePulseProvenance,
};

use super::types::{PLUNGE_POOL_POS, WATERFALL_LIP_POS};

/// Non-zero source-id base for the three authored waterfall sheets.
pub(super) const WATERFALL_PULSE_SOURCE_BASE: u64 = 0x5746_5055_4C53_4500;
/// Largest measured discharge this helper will convert into pulses (m³/s).
pub(super) const WATERFALL_PULSE_MAX_DISCHARGE_M3S: f32 = 60.0;
/// Share of each pulse's volume budget offered to the film layer.
pub(super) const WATERFALL_PULSE_FILM_VOLUME_SHARE: f32 = 0.5;
/// Dry foam mass derived per cubic metre of measured discharge (kg/m³).
pub(super) const WATERFALL_PULSE_FOAM_KG_PER_M3: f32 = 1.5;

pub(super) const CASCADES: [Cascade; 3] = [
    Cascade {
        x: -12.5,
        half_width: 3.55,
        runout: 2.50,
    },
    Cascade {
        x: 0.0,
        half_width: 5.25,
        runout: 3.125,
    },
    Cascade {
        x: 12.5,
        half_width: 3.15,
        runout: 2.375,
    },
];

#[derive(Clone, Copy)]
pub(super) struct Cascade {
    x: f32,
    pub(super) half_width: f32,
    runout: f32,
}

pub(super) struct RibbonVertex {
    pub(super) position: Vec3,
    pub(super) normal: Vec3,
    pub(super) uv: Vec2,
    pub(super) foam: f32,
}

impl Cascade {
    pub(super) fn impact(self) -> Vec3 {
        Vec3::new(self.x, PLUNGE_POOL_POS.y, -20.0 - self.runout)
    }

    pub(super) fn append_ribbon<V>(
        self,
        vertices: &mut Vec<V>,
        indices: &mut Vec<u32>,
        vertex: impl Fn(RibbonVertex) -> V,
    ) {
        self.append_ribbon_with_columns(6, vertices, indices, vertex);
    }

    pub(super) fn append_ribbon_with_columns<V>(
        self,
        columns: u32,
        vertices: &mut Vec<V>,
        indices: &mut Vec<u32>,
        vertex: impl Fn(RibbonVertex) -> V,
    ) {
        const DOWN: u32 = 24;
        let first = vertices.len() as u32;
        for row in 0..=DOWN {
            let fall = row as f32 / DOWN as f32;
            for column in 0..=columns {
                let across = column as f32 / columns as f32;
                let position = self.position(across, fall);
                let tangent_u = self.position(across + 0.001, fall) - position;
                let tangent_v = self.position(across, (fall + 0.001).min(1.0))
                    - self.position(across, (fall - 0.001).max(0.0));
                vertices.push(vertex(RibbonVertex {
                    position,
                    normal: tangent_u.cross(tangent_v).normalize_or(-Vec3::Z),
                    uv: Vec2::new(across, fall),
                    foam: 0.48 + 0.18 * (1.0 - fall).powi(6) + 0.34 * fall.powi(3),
                }));
            }
        }
        for row in 0..DOWN {
            for column in 0..columns {
                let upper_left = first + row * (columns + 1) + column;
                let lower_left = upper_left + columns + 1;
                indices.extend_from_slice(&[
                    upper_left,
                    upper_left + 1,
                    lower_left,
                    upper_left + 1,
                    lower_left + 1,
                    lower_left,
                ]);
            }
        }
    }

    fn position(self, across: f32, fall: f32) -> Vec3 {
        let lip = WATERFALL_LIP_POS;
        let foot = self.impact() - Vec3::Y * 0.4;
        let edge = across * 2.0 - 1.0;
        let neck = 1.0 - 0.18 * (4.0 * fall * (1.0 - fall));
        let width = self.half_width * (neck + 0.17 * fall.powi(3));
        let drop = fall * (0.72 * fall + 0.28);
        let bow = 0.82 * edge * edge * (fall * (1.0 - fall) * 4.0);
        Vec3::new(
            self.x + width * edge,
            lip.y + (foot.y - lip.y) * drop,
            lip.z + (foot.z - lip.z) * fall.powf(0.62) + bow,
        )
    }
}

/// Shared shoreline-support transform used to map waterfall impact points to
/// linear cell indices. It mirrors the contact field's centre-based addressing:
/// a world position maps to the nearest cell centre, and positions outside the
/// grid are rejected rather than clamped onto a border cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ShorePulseGrid {
    origin_xz: [f32; 2],
    cell_size_m: f32,
    width: u32,
    height: u32,
}

impl ShorePulseGrid {
    /// Build a transform from the shared contact config's origin, cell size
    /// and dimensions. Invalid/non-finite values return `None`.
    pub(super) fn new(
        origin_xz: [f32; 2],
        cell_size_m: f32,
        width: usize,
        height: usize,
    ) -> Option<Self> {
        if !origin_xz[0].is_finite()
            || !origin_xz[1].is_finite()
            || !cell_size_m.is_finite()
            || cell_size_m <= 0.0
        {
            return None;
        }
        let width = u32::try_from(width).ok()?;
        let height = u32::try_from(height).ok()?;
        if width == 0 || height == 0 || width.checked_mul(height).is_none() {
            return None;
        }
        Some(Self {
            origin_xz,
            cell_size_m,
            width,
            height,
        })
    }

    /// Borrow the transform from the shared contact config so pulses always
    /// address the same support the shoreline contact field owns.
    pub(super) fn from_config(config: &ShoreContactConfig) -> Option<Self> {
        Self::new(
            config.origin_m,
            config.cell_size_m,
            config.width,
            config.height,
        )
    }

    /// Nearest cell index for a world-space x/z point, or `None` when the
    /// point falls outside this support.
    pub(super) fn cell_for_world(&self, x: f32, z: f32) -> Option<u32> {
        if !x.is_finite() || !z.is_finite() {
            return None;
        }
        // `ShoreContactField::sample_world` subtracts half a cell before its
        // bilinear lookup, so cell centres sit at (column, row) here.
        let column = ((x - self.origin_xz[0]) / self.cell_size_m - 0.5).round();
        let row = ((z - self.origin_xz[1]) / self.cell_size_m - 0.5).round();
        if !column.is_finite()
            || !row.is_finite()
            || !(0.0..self.width as f32).contains(&column)
            || !(0.0..self.height as f32).contains(&row)
        {
            return None;
        }
        Some(row as u32 * self.width + column as u32)
    }

    fn cell_area_m2(&self) -> f32 {
        self.cell_size_m * self.cell_size_m
    }
}

/// Build one measured pulse slice per authored cascade at a fixed tick.
///
/// `discharge_m3s` is the caller-measured discharge at the waterfall impact
/// boundary. This helper is a consumer of that measurement, not a fluid or
/// discharge authority: zero, negative or non-finite discharge emits no
/// pulses; positive discharge is clamped to
/// [`WATERFALL_PULSE_MAX_DISCHARGE_M3S`]; volume is split across cascades by
/// authored half-width. `fps` is the fixed simulation/contact tick rate in Hz
/// at which pulses are emitted (not a variable render frame rate). Each
/// cascade's existing [`Cascade::impact`] world position is mapped through
/// `grid`; impacts outside it are skipped rather than clamped. `revision` is
/// the emission tick and `valid_until_tick` is a short, finite window.
///
/// # Live root integration
///
/// This file does not wire the landscape renderer yet. To do so at the root:
///
/// 1. At the measured waterfall impact tick, call
///    `waterfall::wetting_pulses(tick, measured_discharge_m3s, fixed_tick_hz,
///    &grid)` where `grid = ShorePulseGrid::from_config(shore.contact.config())`.
///    The Surf Cove field already spans the three authored impacts; do not
///    allocate another field or wet map.
/// 2. For each pulse call
///    `foreplay_terrain::shore_pulse::accept_into(&mut shore.contact,
///    &mut shore.foam_residue, &pulse, tick)` (or
///    `ShorePulseJournal::apply` for replay/save idempotence) and keep the
///    receipt beside the waterfall's source ledger.
/// 3. Do not call the helper when there is no measured flow: zero discharge
///    returns an empty vec and adds no phantom wetness. The existing contact
///    `step` drying law then recedes film before pore.
pub(super) fn wetting_pulses(
    tick: u32,
    discharge_m3s: f32,
    fps: u32,
    grid: &ShorePulseGrid,
) -> Vec<ShorePulse> {
    if fps == 0 || !discharge_m3s.is_finite() || discharge_m3s <= 0.0 {
        return Vec::new();
    }
    // At 60 Hz this is a four-tick (~66 ms) delivery window; at 30 Hz two.
    let validity_ticks = (fps / 15).max(2);
    let Some(valid_until_tick) = tick.checked_add(validity_ticks) else {
        return Vec::new();
    };
    let discharge_m3s = discharge_m3s.min(WATERFALL_PULSE_MAX_DISCHARGE_M3S);
    let dt = 1.0 / fps as f32;
    let total_width: f32 = CASCADES.iter().map(|cascade| cascade.half_width).sum();
    let area_m2 = grid.cell_area_m2();
    if !area_m2.is_finite() || area_m2 <= 0.0 || total_width <= 0.0 {
        return Vec::new();
    }

    let mut pulses = Vec::with_capacity(CASCADES.len());
    for (index, cascade) in CASCADES.iter().enumerate() {
        let impact = cascade.impact();
        let Some(target_cell) = grid.cell_for_world(impact.x, impact.z) else {
            continue;
        };
        let share = cascade.half_width / total_width;
        let volume_m3 = f64::from(discharge_m3s * dt * share);
        if !volume_m3.is_finite() || volume_m3 <= 0.0 {
            continue;
        }
        // Offer half the volume slice to film; accept_into caps this by the
        // volume ledger and the receiver's headroom. wetting_flux is the
        // equivalent film rate over the nominal pulse exposure.
        let film_volume_budget_m3 = volume_m3 as f32 * WATERFALL_PULSE_FILM_VOLUME_SHARE;
        let film_request =
            (film_volume_budget_m3 / (area_m2 * SHORE_PULSE_FILM_EQUIVALENT_M)).clamp(0.0, 1.0);
        let wetting_flux =
            (film_request / SHORE_PULSE_TICK_SECONDS).min(SHORE_PULSE_MAX_WETTING_FLUX);
        let foam_mass = (volume_m3 as f32 * WATERFALL_PULSE_FOAM_KG_PER_M3)
            .min(SHORE_PULSE_MAX_FOAM_MASS_KG)
            .min(volume_m3 as f32 * SHORE_PULSE_FOAM_YIELD_KG_PER_M3);
        pulses.push(ShorePulse {
            source_id: WATERFALL_PULSE_SOURCE_BASE + index as u64,
            revision: tick,
            target_cell,
            volume_m3,
            wetting_flux,
            foam_mass,
            valid_until_tick,
            provenance: ShorePulseProvenance::WaterfallImpact {
                cascade: index as u8,
            },
        });
    }
    pulses
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    use foreplay_terrain::shore_contact::{ShoreContactField, ShoreFoamConfig, ShoreFoamField};
    use foreplay_terrain::shore_pulse::accept_into;

    fn default_grid() -> ShorePulseGrid {
        ShorePulseGrid::from_config(&ShoreContactConfig::default()).unwrap()
    }

    #[test]
    fn cascade_ribbons_leave_gaps_and_reach_the_pool() {
        for fall in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for neighbors in CASCADES.windows(2) {
                let right_edge = neighbors[0].position(1.0, fall).x;
                let left_edge = neighbors[1].position(0.0, fall).x;
                assert!(left_edge - right_edge > 1.5);
            }
        }
        for cascade in CASCADES {
            let lip = cascade.position(0.5, 0.0);
            let foot = cascade.position(0.5, 1.0);
            assert_eq!(lip.y, WATERFALL_LIP_POS.y);
            assert!((foot - cascade.impact()).distance(-0.4 * Vec3::Y) < 1.0e-5);
            assert!((foot.x - PLUNGE_POOL_POS.x).hypot(foot.z - PLUNGE_POOL_POS.z) < 21.0);

            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            cascade.append_ribbon(&mut vertices, &mut indices, |vertex| vertex);
            assert!(
                indices
                    .iter()
                    .all(|&index| (index as usize) < vertices.len())
            );
            assert!(
                vertices
                    .iter()
                    .all(|vertex| { vertex.position.is_finite() && vertex.normal.is_normalized() })
            );
        }
    }

    #[test]
    fn zero_or_invalid_discharge_emits_no_pulses() {
        let grid = default_grid();
        for discharge in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                wetting_pulses(100, discharge, 60, &grid).is_empty(),
                "discharge {discharge}"
            );
        }
        assert!(wetting_pulses(100, 1.0, 0, &grid).is_empty());
        assert!(wetting_pulses(u32::MAX, 1.0, 60, &grid).is_empty());
        assert!(ShorePulseGrid::new([-24.0, -24.0], 0.0, 120, 80).is_none());
        assert!(ShorePulseGrid::new([-24.0, -24.0], 0.4, 0, 80).is_none());
        assert!(ShorePulseGrid::new([f32::NAN, -24.0], 0.4, 120, 80).is_none());
        // A grid that does not cover the authored impacts gets no phantom
        // pulses either.
        let elsewhere = ShorePulseGrid::new([100.0, 100.0], 0.4, 120, 80).unwrap();
        assert!(wetting_pulses(100, 1.0, 60, &elsewhere).is_empty());
    }

    #[test]
    fn three_cascade_impacts_emit_finite_typed_pulses() {
        let grid = default_grid();
        let pulses = wetting_pulses(100, 0.9, 60, &grid);
        assert_eq!(pulses.len(), 3);
        assert_eq!(pulses, wetting_pulses(100, 0.9, 60, &grid));

        let mut targets = BTreeSet::new();
        for (index, pulse) in pulses.iter().enumerate() {
            assert_ne!(pulse.source_id, 0);
            assert_eq!(pulse.source_id, WATERFALL_PULSE_SOURCE_BASE + index as u64);
            assert_eq!(pulse.revision, 100);
            assert!(pulse.valid_until_tick > 100);
            assert!(pulse.volume_m3.is_finite() && pulse.volume_m3 > 0.0);
            assert!(pulse.wetting_flux.is_finite() && pulse.wetting_flux > 0.0);
            assert!(pulse.wetting_flux <= SHORE_PULSE_MAX_WETTING_FLUX);
            assert!(pulse.foam_mass.is_finite() && pulse.foam_mass > 0.0);
            assert!(pulse.foam_mass <= SHORE_PULSE_MAX_FOAM_MASS_KG);
            assert!((pulse.target_cell as usize) < grid.width as usize * grid.height as usize);
            assert!(targets.insert(pulse.target_cell));
            assert!(matches!(
                pulse.provenance,
                ShorePulseProvenance::WaterfallImpact { cascade } if cascade as usize == index
            ));
            let impact = CASCADES[index].impact();
            assert_eq!(
                grid.cell_for_world(impact.x, impact.z),
                Some(pulse.target_cell)
            );
        }
        // The per-emission volume sum equals the measured discharge slice.
        let total: f64 = pulses.iter().map(|pulse| pulse.volume_m3).sum();
        let expected = 0.9_f64 / 60.0;
        assert!((total - expected).abs() < 1.0e-7, "{total} vs {expected}");
    }

    #[test]
    fn maximum_rate_is_clamped_without_changing_the_result() {
        let grid = default_grid();
        let clamped = wetting_pulses(100, WATERFALL_PULSE_MAX_DISCHARGE_M3S, 60, &grid);
        let wild = wetting_pulses(100, 1.0e30, 60, &grid);
        assert_eq!(clamped.len(), 3);
        assert_eq!(clamped, wild);
        let total: f64 = clamped.iter().map(|pulse| pulse.volume_m3).sum();
        let expected = f64::from(WATERFALL_PULSE_MAX_DISCHARGE_M3S) / 60.0;
        assert!((total - expected).abs() < 1.0e-5, "{total} vs {expected}");

        // A measured discharge below the cap is not silently promoted.
        let low = wetting_pulses(100, 0.03, 60, &grid);
        let low_total: f64 = low.iter().map(|pulse| pulse.volume_m3).sum();
        assert!(low_total < total);
        assert!(low_total > 0.0);
    }

    #[test]
    fn generated_pulses_share_the_shoreline_contact_and_foam_fields() {
        let config = ShoreContactConfig::default();
        let grid = ShorePulseGrid::from_config(&config).unwrap();
        let cells = config.width * config.height;
        let mut contact = ShoreContactField::new(config, &vec![0.0; cells]).unwrap();
        let mut foam =
            ShoreFoamField::new(config.width, config.height, ShoreFoamConfig::default()).unwrap();
        let pulses = wetting_pulses(100, 0.9, 60, &grid);
        assert_eq!(pulses.len(), 3);

        for pulse in &pulses {
            let receipt = accept_into(&mut contact, &mut foam, pulse, 100);
            assert!(receipt.accepted, "{receipt:?}");
            assert!(receipt.film_added > 0.0);
            assert!(receipt.pore_added > 0.0);
            assert!(receipt.foam_added > 0.0);
            assert!(receipt.volume_closed(), "{receipt:?}");
        }
        let targets: BTreeSet<usize> = pulses
            .iter()
            .map(|pulse| pulse.target_cell as usize)
            .collect();
        assert_eq!(targets.len(), 3);
        for index in 0..cells {
            if targets.contains(&index) {
                assert!(contact.film()[index] > 0.0, "film at {index}");
                assert!(contact.pore()[index] > 0.0, "pore at {index}");
                assert!(foam.density()[index] > 0.0, "foam at {index}");
            } else {
                assert_eq!(contact.film()[index], 0.0, "film at {index}");
                assert_eq!(contact.pore()[index], 0.0, "pore at {index}");
                assert_eq!(foam.density()[index], 0.0, "foam at {index}");
            }
        }
        assert_eq!(contact.tick(), 100);
        assert_eq!(contact.revision(), pulses.len() as u32);
        assert_eq!(foam.revision(), pulses.len() as u32);

        // Zero discharge: no pulses and a dry shared field.
        let mut dry_contact = ShoreContactField::new(config, &vec![0.0; cells]).unwrap();
        let mut dry_foam =
            ShoreFoamField::new(config.width, config.height, ShoreFoamConfig::default()).unwrap();
        for pulse in wetting_pulses(100, 0.0, 60, &grid) {
            let _ = accept_into(&mut dry_contact, &mut dry_foam, &pulse, 100);
        }
        assert!(dry_contact.film().iter().all(|&value| value == 0.0));
        assert!(dry_contact.pore().iter().all(|&value| value == 0.0));
        assert!(dry_foam.density().iter().all(|&value| value == 0.0));
    }
}
