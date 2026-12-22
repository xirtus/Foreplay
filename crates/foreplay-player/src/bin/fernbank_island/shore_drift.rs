// SPDX-License-Identifier: MPL-2.0
//! Material coordinates for the Surf Cove foam lace.
//!
//! Port of the drift idea in Zicore/swash (MIT, (c) the Swash authors; see
//! `docs/design/neptune-swash-shoreline-review/SWASH-LICENSE.txt`): the water
//! carries two displacement fields with it. Each restarts from zero every
//! [`DRIFT_PERIOD_S`], half a period apart, and only while the other one is
//! the one on screen. The foam pattern looked up at `x - displacement` then
//! moves exactly with the water and is never smeared for long.
//!
//! Purely visual. It reads the band and nothing here is read by a solver,
//! a checkpoint hash or gameplay.

use super::shore_band::ShoreBand;

pub(super) const DRIFT_PERIOD_S: f32 = 1.8;
/// Below this depth foam lies on the sand and stays where it is, metres.
const AFLOAT_M: f32 = 0.006;
const MAX_SPEED: f32 = 4.0;
/// A pattern drawn out beyond this ratio starts to slip over the water.
const RELAX_FROM: f32 = 1.2;
const RELAX_PASSES: usize = 3;

#[derive(Clone, Debug)]
pub(super) struct ShoreDrift {
    pub width: usize,
    pub height: usize,
    /// Centre of cell (0, 0), band-local metres.
    origin: [f32; 2],
    cell: f32,
    /// `[ax, az, bx, bz]` displacement of both phases, metres.
    cells: Vec<[f32; 4]>,
    ticks: u32,
}

impl ShoreDrift {
    pub fn new(band: &ShoreBand) -> Self {
        let rect = band.rect_xz();
        let cell = band.cell_size();
        Self {
            width: band.width(),
            height: band.height(),
            origin: [rect[0] + 0.5 * cell, rect[1] + 0.5 * cell],
            cell,
            cells: vec![[0.0; 4]; band.width() * band.height()],
            ticks: 0,
        }
    }

    pub fn cells(&self) -> &[[f32; 4]] {
        &self.cells
    }

    pub fn origin(&self) -> [f32; 2] {
        self.origin
    }

    pub fn cell_size(&self) -> f32 {
        self.cell
    }

    fn period_ticks(dt: f32) -> u32 {
        // Even, so that both resets fall exactly on a tick.
        ((DRIFT_PERIOD_S / dt / 2.0).round() as u32).max(1) * 2
    }

    /// Weight of phase B, 1 where A restarts and 0 where B restarts.
    pub fn weight_b(&self, dt: f32) -> f32 {
        let period = Self::period_ticks(dt);
        let phase = (self.ticks % period) as f32 / period as f32;
        (2.0 * phase - 1.0).abs()
    }

    pub fn step(&mut self, band: &ShoreBand, dt: f32) {
        let grid = band.grid();
        let (w, h) = (self.width, self.height);
        self.step_with(dt, |x, z| {
            let at = z * w + x;
            let depth = grid.water_depth[at];
            if depth.is_nan() || depth < AFLOAT_M || grid.is_cell_solid(x, z) {
                return [0.0; 2];
            }
            // Faces hold the flux, the drift needs it at the centre.
            let qx = 0.5 * (grid.flux_x[at] + if x > 0 { grid.flux_x[at - 1] } else { 0.0 });
            let qz = 0.5 * (grid.flux_z[at] + if z > 0 { grid.flux_z[at - w] } else { 0.0 });
            let inverse = 1.0 / depth.max(0.02);
            [qx * inverse, qz * inverse]
        });
        debug_assert_eq!(self.cells.len(), w * h);
    }

    fn step_with(&mut self, dt: f32, velocity: impl Fn(usize, usize) -> [f32; 2]) {
        let (w, h) = (self.width, self.height);
        let old = std::mem::take(&mut self.cells);
        let mut next = Vec::with_capacity(w * h);
        for z in 0..h {
            for x in 0..w {
                let v = velocity(x, z).map(|v| {
                    if v.is_finite() {
                        v.clamp(-MAX_SPEED, MAX_SPEED)
                    } else {
                        0.0
                    }
                });
                let step = [v[0] * dt, v[1] * dt];
                let from = sample(
                    &old,
                    w,
                    h,
                    x as f32 - step[0] / self.cell,
                    z as f32 - step[1] / self.cell,
                );
                next.push([
                    from[0] + step[0],
                    from[1] + step[1],
                    from[2] + step[0],
                    from[3] + step[1],
                ]);
            }
        }
        // Where the flow has drawn a pattern out, let it slip towards the
        // mean around it instead of tearing into threads.
        let mut relaxed = next.clone();
        for _ in 0..RELAX_PASSES {
            next.copy_from_slice(&relaxed);
            for z in 0..h {
                for x in 0..w {
                    let at = z * w + x;
                    let (l, r) = (z * w + x.saturating_sub(1), z * w + (x + 1).min(w - 1));
                    let (u, d) = (z.saturating_sub(1) * w + x, (z + 1).min(h - 1) * w + x);
                    for phase in [0, 2] {
                        let span = 0.5 / self.cell;
                        let jac = [
                            1.0 - (next[r][phase] - next[l][phase]) * span,
                            -(next[r][phase + 1] - next[l][phase + 1]) * span,
                            -(next[d][phase] - next[u][phase]) * span,
                            1.0 - (next[d][phase + 1] - next[u][phase + 1]) * span,
                        ];
                        let slip = ((stretch(jac) - RELAX_FROM) * 1.2).clamp(0.0, 1.0);
                        for axis in phase..phase + 2 {
                            let mean = 0.25
                                * (next[l][axis] + next[r][axis] + next[u][axis] + next[d][axis]);
                            relaxed[at][axis] += (mean - next[at][axis]) * slip;
                        }
                    }
                }
            }
        }
        self.ticks = self.ticks.wrapping_add(1);
        let period = Self::period_ticks(dt);
        let restart = match self.ticks % period {
            0 => Some(0),
            at if at == period / 2 => Some(2),
            _ => None,
        };
        if let Some(phase) = restart {
            for cell in &mut relaxed {
                cell[phase] = 0.0;
                cell[phase + 1] = 0.0;
            }
        }
        self.cells = relaxed;
    }
}

/// Longest over shortest axis of a 2x2 map, capped at 20.
fn stretch(m: [f32; 4]) -> f32 {
    let det = m[0] * m[3] - m[1] * m[2];
    let sum = m.iter().map(|v| v * v).sum::<f32>();
    let root = (sum * sum - 4.0 * det * det).max(0.0).sqrt();
    let big = (0.5 * (sum + root)).max(1e-6).sqrt();
    let small = (0.5 * (sum - root)).max(0.0).sqrt();
    big / small.max(0.05 * big)
}

fn sample(field: &[[f32; 4]], w: usize, h: usize, x: f32, z: f32) -> [f32; 4] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let z = z.clamp(0.0, (h - 1) as f32);
    let (x0, z0) = (x as usize, z as usize);
    let (x1, z1) = ((x0 + 1).min(w - 1), (z0 + 1).min(h - 1));
    let (tx, tz) = (x - x0 as f32, z - z0 as f32);
    let corners = [
        (field[z0 * w + x0], (1.0 - tx) * (1.0 - tz)),
        (field[z0 * w + x1], tx * (1.0 - tz)),
        (field[z1 * w + x0], (1.0 - tx) * tz),
        (field[z1 * w + x1], tx * tz),
    ];
    std::array::from_fn(|k| corners.iter().map(|(v, weight)| v[k] * weight).sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn field() -> ShoreDrift {
        ShoreDrift {
            width: 40,
            height: 40,
            origin: [0.0; 2],
            cell: 0.15,
            cells: vec![[0.0; 4]; 1600],
            ticks: 0,
        }
    }

    #[test]
    fn a_uniform_current_carries_the_pattern_at_its_own_speed() {
        let mut drift = field();
        for _ in 0..30 {
            drift.step_with(DT, |_, _| [0.4, -0.8]);
        }
        for cell in drift.cells() {
            assert!((cell[0] - 0.2).abs() < 1e-3 && (cell[1] + 0.4).abs() < 1e-3);
        }
    }

    #[test]
    fn each_phase_restarts_only_while_the_other_is_shown() {
        let mut drift = field();
        let mut restarts = [0, 0];
        for _ in 0..600 {
            drift.step_with(DT, |_, _| [1.0, 0.0]);
            for (phase, hidden) in [(0, 1.0), (2, 0.0)] {
                if drift.cells()[820][phase] == 0.0 {
                    restarts[phase / 2] += 1;
                    assert_eq!(drift.weight_b(DT), hidden);
                }
            }
        }
        assert!(restarts[0] >= 4 && restarts[1] >= 4, "{restarts:?}");
    }

    #[test]
    fn a_strong_shear_does_not_tear_the_pattern_into_threads() {
        let mut drift = field();
        let mut worst = 0.0_f32;
        for _ in 0..300 {
            // 1.5 m/s of difference across 0.6 m.
            drift.step_with(DT, |_, z| {
                [((z as f32 - 18.0) / 4.0).clamp(0.0, 1.0) * 1.5, 0.0]
            });
            for z in 1..39 {
                let (u, d) = (
                    drift.cells()[(z - 1) * 40 + 20],
                    drift.cells()[(z + 1) * 40 + 20],
                );
                let shear = -(d[0] - u[0]) / 0.3;
                worst = worst.max(stretch([1.0, 0.0, shear, 1.0]));
            }
            assert!(drift.cells().iter().flatten().all(|v| v.is_finite()));
        }
        assert!(worst < 8.0, "worst stretch {worst}");
    }
}
