// SPDX-License-Identifier: GPL-3.0-only
//! The authored island's analytic inputs are independent of map seed,
//! towns, roads and downstream earthworks. Keep them together for the
//! successive forest passes, then release them before building the scene.

use super::{Grid, Layout, base_height, coast_s};
use crate::cave::file::hash;
use crate::noise::{fbm, smoothstep};
use bevy_math::Vec2;
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Field {
    height: f32,
    pub(crate) coast: f32,
    grove: f32,
}

const NAME: &str = "island-relief-";

fn revision(grid: &Grid<f32>) -> u64 {
    let mut key = hash(1, include_bytes!("fields.rs"));
    key = hash(key, include_bytes!("../layout.rs"));
    key = hash(key, include_bytes!("../noise.rs"));
    key = hash(key, std::env::consts::ARCH.as_bytes());
    key = hash(key, std::env::consts::OS.as_bytes());
    hash(
        key,
        bytemuck::cast_slice(&[
            grid.nx as u64,
            grid.nz as u64,
            u64::from(grid.cell.to_bits()),
        ]),
    )
}

fn compute(grid: &Grid<f32>, dir: Option<&Path>) -> Vec<Field> {
    let count = grid.data.len();
    let key = revision(grid);
    if let Some(dir) = dir
        && let Some(fields) =
            crate::cooked::load_pod::<Field>(dir, NAME, key, count * size_of::<Field>())
        && fields.len() == count
    {
        return fields;
    }
    let fields = crate::workers::list(count, |k| {
        let w = grid.world(k % grid.nx, k / grid.nx);
        let coast = coast_s(w.x, w.y);
        Field {
            height: base_height(w.x, w.y, coast),
            coast,
            // The original painter never touches this channel offshore.
            grove: if coast < 0.02 {
                0.
            } else {
                fbm(w * 0.01, 4, 211) * 0.5 + 0.5
            },
        }
    });
    if let Some(dir) = dir
        && let Err(e) = crate::cooked::store(dir, NAME, key, bytemuck::cast_slice(&fields))
    {
        eprintln!("[island] skipping relief cache: {e}");
    }
    fields
}

impl Layout {
    pub(super) fn analytic_terrain(&mut self) -> Vec<Field> {
        let dir = crate::cave::file::folder().filter(|_| !cfg!(test));
        let fields = compute(&self.height, dir.as_deref());
        for (height, field) in self.height.data.iter_mut().zip(&fields) {
            *height = field.height;
        }
        fields
    }

    /// Re-evaluate the dependence on current ground, clearing and ecology
    /// after each edit. The constants come from the original grid sample.
    pub(crate) fn paint_forest(&mut self, fields: &[Field]) {
        let lake = Vec2::new(self.lake_center.x, self.lake_center.z);
        let grid = &self.height;
        let ecology = &self.ecology;
        let clear = &self.clear.data;
        assert_eq!(fields.len(), self.masks.data.len());
        crate::workers::fill(&mut self.masks.data, |k, mask| {
            let Field {
                coast, grove: n, ..
            } = fields[k];
            if coast < 0.02 {
                return;
            }
            let w = grid.world(k % grid.nx, k / grid.nx);
            let plateau = smoothstep(25., 40., grid.data[k]);
            let near_lake = 1. - smoothstep(60., 110., w.distance(lake));
            let f = (plateau * smoothstep(0.35, 0.6, n)
                + (1. - plateau) * smoothstep(0.55, 0.75, n))
                * (1. - near_lake * 0.6);
            let f = f * smoothstep(0.03, 0.1, coast);
            mask[3] = super::blend_density(ecology.get(k), 0, f.clamp(0., 1.)) * (1. - clear[k]);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_keep_exact_coast_and_biome_after_earthworks() {
        // Full authored extent, exercising sea, the beach and the interior.
        let mut lay = Layout::blank();
        let mut fields = vec![Field::default(); lay.height.data.len()];
        lay.ecology = vec![[173, 0, 0, 114]; fields.len()];
        for k in (0..fields.len()).step_by(353) {
            let w = lay.height.world(k % lay.height.nx, k / lay.height.nx);
            let s = coast_s(w.x, w.y);
            fields[k] = Field {
                height: base_height(w.x, w.y, s),
                coast: s,
                grove: fbm(w * 0.01, 4, 211) * 0.5 + 0.5,
            };
            lay.masks.data[k] = [0.1, 0.2, 0.3, 0.4];
            lay.height.data[k] = fields[k].height + 11.;
            lay.clear.data[k] = 0.3;
        }
        lay.paint_forest(&fields);
        for k in (0..fields.len()).step_by(353) {
            let w = lay.masks.world(k % lay.masks.nx, k / lay.masks.nx);
            let s = coast_s(w.x, w.y);
            let expected = if s < 0.02 {
                0.4
            } else {
                let n = fbm(w * 0.01, 4, 211) * 0.5 + 0.5;
                let plateau = smoothstep(25., 40., lay.height.data[k]);
                let near_lake = 1.
                    - smoothstep(
                        60.,
                        110.,
                        w.distance(Vec2::new(lay.lake_center.x, lay.lake_center.z)),
                    );
                let f = (plateau * smoothstep(0.35, 0.6, n)
                    + (1. - plateau) * smoothstep(0.55, 0.75, n))
                    * (1. - near_lake * 0.6);
                let f = f * smoothstep(0.03, 0.1, s);
                lay.site_density(w, 0, f.clamp(0., 1.)) * (1. - lay.clear.data[k])
            };
            assert_eq!(lay.masks.data[k], [0.1, 0.2, 0.3, expected]);
        }
    }

    #[test]
    fn fields_round_trip_at_exact_spacing() {
        let dir = std::env::temp_dir().join(format!("fp-relief-test-{}", std::process::id()));
        let grid = Grid::with_spacing(17, 19, 67.);
        let cold = compute(&grid, Some(&dir));
        let warm = compute(&grid, Some(&dir));
        let bytes = |s: &[Field]| bytemuck::cast_slice::<_, u8>(s).to_vec();
        assert_eq!(bytes(&cold), bytes(&warm));
        assert_ne!(revision(&grid), revision(&Grid::with_spacing(17, 19, 68.)));
        assert_ne!(revision(&grid), revision(&Grid::with_spacing(19, 17, 67.)));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
