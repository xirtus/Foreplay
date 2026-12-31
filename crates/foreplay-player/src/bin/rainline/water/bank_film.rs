// SPDX-License-Identifier: MPL-2.0

use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    GaussianWaterDeposit, ResponseCardId, WorldField, WorldFieldCell32,
};
use neptune::{GpuLipSegment, ShallowWaterGrid};

const EXPOSURE_SECS: f64 = 4.0;
pub(crate) const SIDE: u32 = 32;
pub(crate) const CELL_M: f32 = 0.5;
const MIN_CELL: [i32; 2] = [-20, -54];
pub(crate) const ORIGIN_XZ: [f32; 2] = [MIN_CELL[0] as f32 * CELL_M, MIN_CELL[1] as f32 * CELL_M];
const SPRAY_FRACTION: f64 = 0.001;
const MAX_FILM_M: f32 = 0.003;
const OPTIC_FILM_M: f32 = 0.0007;

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FilmReceipt {
    pub(crate) sheet_m3: f64,
    pub(crate) spray_m3: f64,
    pub(crate) retained_m3: f64,
    pub(crate) outlet_m3: f64,
    pub(crate) wet_cells: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BankFilm {
    pub(crate) texels: Vec<[f32; 2]>,
    pub(crate) receipt: FilmReceipt,
}

impl BankFilm {
    pub(crate) fn dry() -> Self {
        Self {
            texels: vec![[0.0; 2]; (SIDE * SIDE) as usize],
            receipt: FilmReceipt::default(),
        }
    }

    pub(super) fn cook(grid: &ShallowWaterGrid, lips: &[GpuLipSegment]) -> Self {
        let mut film = Self::dry();
        if lips.is_empty() {
            return film;
        }
        let mut field = WorldField::new(CELL_M);
        let mut receivers = Vec::new();
        // Leave a dry texel around the domain. A receiver is identified by
        // its world cell and the height of the same terrain the player sees.
        for z in 1..SIDE - 1 {
            for x in 1..SIDE - 1 {
                let xz = Vec2::from_array(ORIGIN_XZ)
                    + (Vec2::new(x as f32, z as f32) + Vec2::splat(0.5)) * CELL_M;
                let Some([gx, gz]) = super::water_cell(grid, xz) else {
                    continue;
                };
                let (gx, gz) = (gx as usize, gz as usize);
                let i = gz * grid.width + gx;
                let height = crate::rainline::road::ground_height(xz.x, xz.y);
                if grid.is_cell_solid(gx, gz)
                    || grid.water_depth[i] > super::MIN_WET
                    || grid.effective_bed_height(gx, gz) - height > 0.25
                {
                    continue;
                }
                let cell = field.world_to_cell(Vec3::new(xz.x, height, xz.y));
                field.set_cell(
                    cell,
                    WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0),
                );
                receivers.push((cell, (z * SIDE + x) as usize, height));
            }
        }
        let cells: Vec<_> = receivers.iter().map(|&(cell, _, _)| cell).collect();

        // Same open-boundary spray transfer as Oxide WaterfallWetting.
        // The exposure is reconstructed from the current authored surface
        // and lip set. It is independent of rendering and checkpoint format.
        for lip in lips {
            let flux_m2_s = f64::from(lip.pos_q[3]);
            let width_m = lip.outward_meta[2];
            let sheet_m3 = flux_m2_s * f64::from(width_m) * EXPOSURE_SECS;
            if !sheet_m3.is_finite() || flux_m2_s <= 0.0 || width_m <= 0.0 {
                continue;
            }
            let spray_m3 = sheet_m3 * SPRAY_FRACTION;
            let [vx, _, vz, _] = lip.vel_tau;
            let impact = super::impact(lip);
            let speed = super::impact_velocity(lip).length();
            let deposit = GaussianWaterDeposit {
                center: impact + Vec3::Y * 0.23,
                sigma_m: Vec3::new(
                    (width_m * 0.55).max(0.82),
                    0.66,
                    (speed * 0.18).clamp(1.2, 2.1),
                ),
                yaw_rad: vx.atan2(vz),
                volume_m3: spray_m3,
                max_depth_m: MAX_FILM_M,
            };
            film.receipt.sheet_m3 += sheet_m3;
            film.receipt.spray_m3 += spray_m3;
            if let Some(result) = field.deposit_gaussian_water(deposit, &cells) {
                film.receipt.retained_m3 += result.deposited_m3;
                film.receipt.outlet_m3 += result.remaining_m3;
            } else {
                film.receipt.outlet_m3 += spray_m3;
            }
        }

        for (cell, texel, height) in receivers {
            let depth = field
                .get_cell(cell)
                .map_or(0.0, WorldFieldCell32::water_depth_m);
            if depth > 0.0 {
                film.texels[texel] = [(depth / OPTIC_FILM_M).clamp(0.0, 1.0).sqrt(), height];
                film.receipt.wet_cells += 1;
            }
        }
        film
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rainline::{ground, live_cave::LiveCave, road::LiveDitch, water::Creek};

    #[test]
    fn rainline_bank_film_balances_the_neptune_spray_and_reconstructs_on_reopen() {
        let rocks = ground::river_obstacles().unwrap();
        let ditch = LiveDitch::build().unwrap();
        let cave = LiveCave::build().unwrap();
        let baseline = || {
            let mut creek = Creek::build(&rocks).unwrap();
            creek.apply_initial_ditch(&ditch).unwrap();
            creek.apply_initial_cave(&cave).unwrap();
            creek
        };
        let mut creek = baseline();
        for _ in 0..5 {
            creek.step();
        }
        let (_, lips) = creek.render().unwrap();
        let state = serde_json::to_vec(&creek.checkpoint()).unwrap();
        let film = creek.bank_film(&lips);
        let receipt = &film.receipt;
        assert!(
            receipt.wet_cells >= 12 && receipt.retained_m3 > 0.000_1,
            "{receipt:?}"
        );
        assert!((receipt.spray_m3 - receipt.retained_m3 - receipt.outlet_m3).abs() < 1e-12);
        assert!((receipt.spray_m3 - receipt.sheet_m3 * SPRAY_FRACTION).abs() < 1e-12);
        assert_eq!(state, serde_json::to_vec(&creek.checkpoint()).unwrap());

        for (index, [amount, height]) in film.texels.iter().copied().enumerate() {
            let x = index as u32 % SIDE;
            let z = index as u32 / SIDE;
            if x == 0 || z == 0 || x == SIDE - 1 || z == SIDE - 1 {
                assert_eq!(amount, 0.0);
            }
            if amount > 0.0 {
                let xz = Vec2::from_array(ORIGIN_XZ)
                    + (Vec2::new(x as f32, z as f32) + Vec2::splat(0.5)) * CELL_M;
                assert_eq!(height, crate::rainline::road::ground_height(xz.x, xz.y));
                let [gx, gz] = super::super::water_cell(&creek.grid, xz).unwrap();
                assert!(!creek.grid.is_cell_solid(gx as usize, gz as usize));
                assert!(creek.depth_at(xz).unwrap() <= super::super::MIN_WET);
            }
        }

        let checkpoint = serde_json::from_slice(&state).unwrap();
        let reopened = baseline()
            .restored(checkpoint, 0, &rocks[0], &ditch, &ditch, &cave)
            .unwrap();
        let (_, reopened_lips) = reopened.render().unwrap();
        assert_eq!(film, reopened.bank_film(&reopened_lips));
        println!("Rainline bank film {receipt:?}");
    }
}
