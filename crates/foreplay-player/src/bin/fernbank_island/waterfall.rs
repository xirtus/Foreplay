// SPDX-License-Identifier: MPL-2.0
//! Shared presentation geometry for the native and Rays House waterfall views.

use bevy_math::{Vec2, Vec3};

use super::types::{PLUNGE_POOL_POS, WATERFALL_LIP_POS};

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
