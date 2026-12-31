// SPDX-License-Identifier: MPL-2.0
//! Seeded ferns and sedges on the outer shoulders of the native cave portals.

use super::{
    FERN, Mesh, Plant, Rng, SEED, add_fern, add_sedges, grow, river_surface, terrain_height,
};
use crate::rainline::live_cave::LiveCave;
use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_flora::grow::TreeModel;
use std::{
    f32::consts::TAU,
    sync::{Arc, LazyLock},
};

const PITCH_M: f32 = 0.46;
const HABITAT_M: f32 = 2.85;
const SUPPORT_PRECISION: f32 = 2048.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Species {
    Fern,
    Sedge,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavePlantState {
    pub id: usize,
    pub root: Vec3,
    kind: Option<Species>,
    normal: Vec3,
}

/// Cave cover with stable candidate IDs shared by all placements of the editable outlet.
pub struct CaveCover {
    states: Vec<CavePlantState>,
    patches: Vec<Option<Arc<Mesh>>>,
    mesh: Mesh,
}

impl CaveCover {
    pub fn build(cave: &LiveCave) -> Self {
        let [low, high] = cave.overlay_bounds();
        let columns = ((high.x - low.x) / PITCH_M).floor() as usize;
        let rows = ((high.y - low.y) / PITCH_M).floor() as usize;
        let states: Vec<_> = (0..rows * columns)
            .map(|id| {
                let mut random = Rng::new(seed(id));
                let xz = low
                    + Vec2::new((id % columns) as f32 + 0.5, (id / columns) as f32 + 0.5) * PITCH_M
                    + Vec2::new(random.range(-0.135, 0.135), random.range(-0.135, 0.135));
                resolve(id, xz, cave)
            })
            .collect();
        let patches = states.iter().map(bake).collect();
        Self::assembled(states, patches)
    }

    /// Regrow only the seeded cells reached by an original or updated portal footprint.
    pub fn edited(&self, old: &LiveCave, new: &LiveCave) -> Self {
        let mut states = self.states.clone();
        let mut patches = self.patches.clone();
        for id in self.affected_plant_ids(old, new) {
            let state = resolve(id, states[id].root.xz(), new);
            if state != states[id] {
                states[id] = state;
                patches[id] = bake(&state);
            }
        }
        Self::assembled(states, patches)
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub fn states(&self) -> &[CavePlantState] {
        &self.states
    }

    pub fn affected_plant_ids(&self, old: &LiveCave, new: &LiveCave) -> Vec<usize> {
        self.states
            .iter()
            .filter(|state| {
                affected(
                    state.root.xz(),
                    old.route(),
                    new.route(),
                    new.half_width_m(),
                )
            })
            .map(|state| state.id)
            .collect()
    }

    pub fn changed_plants(&self, other: &Self) -> usize {
        self.states
            .iter()
            .zip(&other.states)
            .filter(|(old, new)| old != new)
            .count()
    }

    fn assembled(states: Vec<CavePlantState>, patches: Vec<Option<Arc<Mesh>>>) -> Self {
        let mut mesh = Mesh::default();
        for patch in patches.iter().flatten() {
            let offset = mesh.vertices.len() as u32;
            mesh.vertices.extend_from_slice(&patch.vertices);
            mesh.indices
                .extend(patch.indices.iter().map(|&index| index + offset));
        }
        Self {
            states,
            patches,
            mesh,
        }
    }
}

fn seed(id: usize) -> u64 {
    SEED ^ 0x3a2f_f8dc_c897_57ea ^ id as u64
}

fn segment_distance_squared(xz: Vec2, a: Vec2, b: Vec2) -> f32 {
    let span = b - a;
    let t = ((xz - a).dot(span) / span.length_squared().max(1e-9)).clamp(0.0, 1.0);
    xz.distance_squared(a + t * span)
}

fn in_approach(xz: Vec2, route: &[Vec3], half_width_m: f32) -> bool {
    let margin_squared = (half_width_m + 0.41).powi(2);
    if route
        .windows(2)
        .any(|pair| segment_distance_squared(xz, pair[0].xz(), pair[1].xz()) < margin_squared)
    {
        return true;
    }
    let last = route.len() - 1;
    [(0, 1), (last, last - 1)]
        .into_iter()
        .any(|(mouth, inner)| {
            let end = route[mouth].xz();
            let outer = end + (end - route[inner].xz()).normalize_or_zero() * HABITAT_M;
            segment_distance_squared(xz, end, outer) < margin_squared
        })
}

fn affected(xz: Vec2, old: &[Vec3], new: &[Vec3], half_width_m: f32) -> bool {
    // End-segment direction controls the outside approach as well as the cut.
    let last = new.len() - 1;
    let habitat = HABITAT_M.max(half_width_m + 0.96);
    for (end, inner) in [(0, 1), (last, last - 1)] {
        if (old[end] != new[end] || old[inner] != new[inner])
            && [old[end], new[end]]
                .into_iter()
                .any(|mouth| xz.distance_squared(mouth.xz()) < habitat.powi(2))
        {
            return true;
        }
    }
    old.windows(2).zip(new.windows(2)).any(|(a, b)| {
        a != b
            && [a, b].into_iter().any(|pair| {
                segment_distance_squared(xz, pair[0].xz(), pair[1].xz())
                    < (half_width_m + 0.96).powi(2)
            })
    })
}

fn resolve(id: usize, xz: Vec2, cave: &LiveCave) -> CavePlantState {
    let mut state = CavePlantState {
        id,
        root: Vec3::new(xz.x, 0.0, xz.y),
        kind: None,
        normal: Vec3::Y,
    };
    let mut random = Rng::new(seed(id) ^ 0xac12_89f3);
    if !cave.contains_point(xz)
        || !cave.passages().iter().any(|passage| {
            let route = &passage.route;
            let radius = HABITAT_M.max(passage.half_width_m + 0.96);
            [route[0], route[route.len() - 1]]
                .into_iter()
                .any(|mouth| xz.distance_squared(mouth.xz()) < radius.powi(2))
        })
        || cave
            .passages()
            .iter()
            .any(|passage| in_approach(xz, &passage.route, passage.half_width_m))
        || random.below(5) == 0
    {
        return state;
    }
    let Some(support) = cave.top_support(xz) else {
        return state;
    };
    // Roots go on the outer terrain shoulders, above any excavated floor or overhang.
    let height_above_water = support.position.y - river_surface(xz.y);
    if support.normal.y < 0.42
        || support.position.y < terrain_height(xz.x, xz.y) - 0.28
        || height_above_water < -0.12
    {
        return state;
    }
    // Triangle subdivisions can change during an edit. Keep the same placement
    // when two ray hits differ only by a sub-millimetre rounding error.
    state.root.y = (support.position.y * SUPPORT_PRECISION).round() / SUPPORT_PRECISION - 0.02;
    state.normal = (support.normal * SUPPORT_PRECISION).round() / SUPPORT_PRECISION;
    state.kind = Some(if height_above_water < 0.42 || random.below(4) == 0 {
        Species::Sedge
    } else {
        Species::Fern
    });
    state
}

fn bake(state: &CavePlantState) -> Option<Arc<Mesh>> {
    static FERNS: LazyLock<[TreeModel; 3]> =
        LazyLock::new(|| [21, 47, 97].map(|offset| grow(&FERN, SEED + offset)));
    let species = state.kind?;
    let mut mesh = Mesh::default();
    let mut random = Rng::new(seed(state.id) ^ 0x75d9_0289);
    let upright = Vec3::Y.lerp(state.normal, 0.34).normalize_or(Vec3::Y);
    match species {
        Species::Fern => {
            let size = random.range(0.54, 0.92);
            let plant = Plant {
                root: state.root,
                frame: Quat::from_rotation_arc(Vec3::Y, upright)
                    * Quat::from_rotation_y(random.range(0.0, TAU)),
                scale: Vec3::splat(size),
                color: random.range(0.85, 1.10),
            };
            add_fern(&mut mesh, &FERNS[random.below(FERNS.len())], plant, false);
        }
        Species::Sedge => {
            let count = 5 + random.below(6);
            add_sedges(
                &mut mesh,
                state.root,
                random.range(0.26, 0.46),
                count,
                &mut random,
            );
        }
    }
    Some(Arc::new(mesh))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_same_cover(actual: &CaveCover, expected: &CaveCover) {
        assert_eq!(actual.states(), expected.states());
        assert_eq!(actual.mesh().indices, expected.mesh().indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&actual.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&expected.mesh().vertices),
        );
    }

    #[test]
    fn cave_portal_flora_recooks_exactly_and_reuses_the_unedited_inlet() {
        let original = LiveCave::build().unwrap();
        let moved = original
            .edited_to(original.portal().xz() + LiveCave::EDIT_OFFSET_XZ)
            .unwrap();
        let initial = CaveCover::build(&original);
        let affected = initial.affected_plant_ids(&original, &moved);
        let updated = initial.edited(&original, &moved);
        let fresh = CaveCover::build(&moved);
        assert_same_cover(&updated, &fresh);
        assert_same_cover(&updated.edited(&moved, &original), &initial);
        assert!(initial.changed_plants(&updated) > 0);
        assert_ne!(
            bytemuck::cast_slice::<_, u8>(&initial.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&updated.mesh().vertices),
        );

        let inlet = original.route()[0].xz();
        let outlet = original.portal().xz();
        for portal in [inlet, outlet] {
            assert!(
                initial.states().iter().any(|state| {
                    state.kind.is_some() && state.root.xz().distance(portal) < HABITAT_M
                }),
                "portal {portal:?} has no seeded habitat"
            );
        }
        let mut reused_inlet = false;
        for (before, after) in initial.states().iter().zip(updated.states()) {
            if !affected.contains(&before.id) {
                assert_eq!(before, after);
                if let Some(patch) = &initial.patches[before.id] {
                    assert!(Arc::ptr_eq(
                        patch,
                        updated.patches[before.id].as_ref().unwrap()
                    ));
                    reused_inlet |= before.root.xz().distance(inlet) < HABITAT_M;
                }
            }
            if after.kind.is_some() {
                assert!(!in_approach(
                    after.root.xz(),
                    moved.route(),
                    moved.half_width_m()
                ));
                let hit = moved.top_support(after.root.xz()).unwrap();
                assert!((after.root.y + 0.02 - hit.position.y).abs() <= 0.51 / SUPPORT_PRECISION);
            }
        }
        assert!(reused_inlet);
        initial.mesh().validate().unwrap();
        updated.mesh().validate().unwrap();
    }
}
