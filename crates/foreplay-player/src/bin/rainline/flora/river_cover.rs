// SPDX-License-Identifier: MPL-2.0

use super::{Mesh, Rng, SEED, add_sedges, river_surface, terrain_height};
use crate::rainline::ground::RiverBoulder;
use crate::rainline::road::LiveDitch;
use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::rainline_bank::RainlineBankPin;
use std::sync::Arc;

const COLUMNS: usize = 12;
const ROWS: usize = 11;
const PITCH_M: f32 = 0.46;
const INFLUENCE_M: f32 = 0.52;
const DITCH_COLUMNS: usize = 22;
const DITCH_ROWS: usize = 9;
const DITCH_PITCH_M: f32 = 0.37;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RiverPlantState {
    pub id: usize,
    pub root: Vec3,
    pub blades: usize,
    size: f32,
    lean: Vec2,
}

/// Seeded sedge placements and cached geometry for the editable reach.
pub struct RiverCover {
    states: Vec<RiverPlantState>,
    patches: Vec<Option<Arc<Mesh>>>,
    mesh: Mesh,
}

impl RiverCover {
    pub fn build(boulder: &RiverBoulder) -> Self {
        let origin = RiverBoulder::original_xz() - Vec2::new(1.40, 2.30);
        Self::seeded(origin, COLUMNS, ROWS, PITCH_M, |id, xz| {
            resolve(
                id,
                Vec3::new(xz.x, terrain_height(xz.x, xz.y), xz.y),
                boulder,
            )
        })
    }

    fn seeded(
        origin: Vec2,
        columns: usize,
        rows: usize,
        pitch: f32,
        resolve_at: impl Fn(usize, Vec2) -> RiverPlantState,
    ) -> Self {
        let states: Vec<_> = (0..rows * columns)
            .map(|id| resolve_at(id, seeded_xz(origin, columns, pitch, id)))
            .collect();
        let patches = states.iter().map(bake).collect();
        Self::assembled(states, patches)
    }

    /// Reuse the cached plant geometry unless a root inside the old or new
    /// footprint resolves to a different placement.
    pub fn edited(&self, old: &RiverBoulder, new: &RiverBoulder) -> Self {
        self.recook(self.affected_plant_ids(old, new), |state| {
            resolve(state.id, state.root, new)
        })
    }

    fn recook(
        &self,
        affected: Vec<usize>,
        resolve_at: impl Fn(&RiverPlantState) -> RiverPlantState,
    ) -> Self {
        let mut states = self.states.clone();
        let mut patches = self.patches.clone();
        for id in affected {
            let state = resolve_at(&states[id]);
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

    pub fn states(&self) -> &[RiverPlantState] {
        &self.states
    }

    pub fn affected_plant_ids(&self, old: &RiverBoulder, new: &RiverBoulder) -> Vec<usize> {
        let old = old.bounds_xz();
        let new = new.bounds_xz();
        self.states()
            .iter()
            .filter_map(|state| {
                let xz = state.root.xz();
                (gap(xz, old) < INFLUENCE_M || gap(xz, new) < INFLUENCE_M).then_some(state.id)
            })
            .collect()
    }

    pub fn changed_plants(&self, other: &Self) -> usize {
        self.states()
            .iter()
            .zip(other.states())
            .filter(|(a, b)| a != b)
            .count()
    }

    fn assembled(states: Vec<RiverPlantState>, patches: Vec<Option<Arc<Mesh>>>) -> Self {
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

/// The editable west abutment's seeded sedges. The main forest stays resident.
pub struct DitchCover(RiverCover);

impl DitchCover {
    pub fn build(ditch: &LiveDitch) -> Self {
        Self(RiverCover::seeded(
            ditch_cover_origin(),
            DITCH_COLUMNS,
            DITCH_ROWS,
            DITCH_PITCH_M,
            |id, xz| resolve_ditch(id, xz, ditch),
        ))
    }

    pub fn edited(&self, old: &LiveDitch, new: &LiveDitch) -> Self {
        Self(self.0.recook(self.affected_plant_ids(old, new), |state| {
            let xz = seeded_xz(ditch_cover_origin(), DITCH_COLUMNS, DITCH_PITCH_M, state.id);
            resolve_ditch(state.id, xz, new)
        }))
    }

    pub fn affected_plant_ids(&self, old: &LiveDitch, new: &LiveDitch) -> Vec<usize> {
        self.states()
            .iter()
            .filter_map(|state| {
                let root = seeded_xz(ditch_cover_origin(), DITCH_COLUMNS, DITCH_PITCH_M, state.id);
                [old, new]
                    .into_iter()
                    .any(|ditch| {
                        ditch_pin(ditch, state.id).is_some()
                            || ditch.cut_depth_m(root) > 0.0
                            || ditch.channel_distance(root) < 1.0
                    })
                    .then_some(state.id)
            })
            .collect()
    }

    pub fn states(&self) -> &[RiverPlantState] {
        self.0.states()
    }

    pub fn changed_plants(&self, other: &Self) -> usize {
        self.0.changed_plants(&other.0)
    }

    pub fn mesh(&self) -> &Mesh {
        self.0.mesh()
    }
}

fn ditch_cover_origin() -> Vec2 {
    LiveDitch::patch_bounds()[0] + Vec2::new(0.15, 0.47)
}

fn ditch_pin(ditch: &LiveDitch, id: usize) -> Option<&RainlineBankPin> {
    ditch
        .bank_recipe()
        .pins
        .iter()
        .flatten()
        .find(|pin| usize::from(pin.slot) == id)
}

fn seeded_xz(origin: Vec2, columns: usize, pitch: f32, id: usize) -> Vec2 {
    let mut random = Rng::new(plant_seed(id));
    origin
        + Vec2::new((id % columns) as f32, (id / columns) as f32) * pitch
        + Vec2::new(random.range(-0.13, 0.13), random.range(-0.13, 0.13))
}

fn resolve_ditch(id: usize, xz: Vec2, ditch: &LiveDitch) -> RiverPlantState {
    let pin = ditch_pin(ditch, id);
    let xz = pin.map_or(xz, |pin| Vec2::from_array(pin.root_xz_m));
    let height = ditch
        .height_at(xz)
        .unwrap_or_else(|| crate::rainline::road::ground_height(xz.x, xz.y));
    let gap_m = ditch.channel_distance(xz);
    let root = Vec3::new(xz.x, height, xz.y);
    let mut state = RiverPlantState {
        id,
        root,
        blades: 0,
        size: 0.0,
        lean: Vec2::ZERO,
    };
    let bank_height = height - river_surface(xz.y);
    // Keep the drainage thalweg open, and favor damp banks over deep water or the raised road.
    if pin.is_some() || ((0.27..1.0).contains(&gap_m) && (-0.18..1.65).contains(&bank_height)) {
        let mut random = Rng::new(plant_seed(id) ^ 0x71d8_992a);
        let gap_m = pin.map_or(gap_m, |_| 0.55);
        state.blades = 5 + random.below(8);
        state.size = random.range(0.28, 0.52) * (1.0 - 0.25 * gap_m);
        state.lean = Vec2::new(0.0, 0.13 * (1.0 - gap_m));
    }
    state
}

fn plant_seed(id: usize) -> u64 {
    SEED ^ 0xe2ac_2234_fca9_78cc ^ id as u64
}

fn gap(xz: Vec2, [low, high]: [Vec2; 2]) -> f32 {
    (low - xz).max(xz - high).max(Vec2::ZERO).length()
}

fn resolve(id: usize, root: Vec3, boulder: &RiverBoulder) -> RiverPlantState {
    let mut state = RiverPlantState {
        id,
        root,
        blades: 0,
        size: 0.0,
        lean: Vec2::ZERO,
    };
    // Keep sedges on damp margins and permit emergent shoots in shallow water.
    // A root beneath a rock surface has no space to emerge.
    let bank_height = root.y - river_surface(root.z);
    if !(-0.43..=0.92).contains(&bank_height)
        || boulder
            .support_below(root + Vec3::Y * 3.0)
            .is_some_and(|(crest, _)| crest > root.y + 0.02)
    {
        return state;
    }

    let margin = (1.0 - gap(root.xz(), boulder.bounds_xz()) / INFLUENCE_M).max(0.0);
    let mut random = Rng::new(plant_seed(id));
    state.blades = 7 + random.below(7);
    state.size = random.range(0.53, 0.81) * (1.0 - 0.20 * margin);
    if margin > 0.0 {
        state.lean = (root - boulder.position()).xz().normalize_or_zero() * (0.32 * margin);
    }
    state
}

fn bake(state: &RiverPlantState) -> Option<Arc<Mesh>> {
    if state.blades == 0 {
        return None;
    }
    let mut mesh = Mesh::default();
    add_sedges(
        &mut mesh,
        state.root,
        state.size,
        state.blades,
        &mut Rng::new(plant_seed(state.id)),
    );
    let axis = Vec3::new(state.lean.x, 1.0, state.lean.y).normalize();
    let frame = Quat::from_rotation_arc(Vec3::Y, axis);
    for vertex in &mut mesh.vertices {
        let relative = Vec3::from_array(vertex.position) - state.root;
        vertex.position = (state.root + frame * relative).to_array();
        vertex.normal = (frame * Vec3::from_array(vertex.normal)).to_array();
    }
    Some(Arc::new(mesh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rainline::ground::river_obstacles;
    use foreplay_ir::rainline_bank::{RainlineBankRecipe, RainlineBankSculpt};

    #[test]
    fn saved_bank_pin_holds_its_slot_and_root_through_retarget_and_fresh_cook() {
        let original = LiveDitch::build().unwrap();
        let initial = DitchCover::build(&original);
        let receiver = LiveDitch::original_xz() + LiveDitch::EDIT_OFFSET_XZ;
        let center = Vec2::new(-2.0, 24.3);
        let mut recipe = RainlineBankRecipe {
            sculpt: Some(RainlineBankSculpt {
                center_xz_m: center.to_array(),
                radius_m: 0.65,
                depth_m: 0.28,
            }),
            ..Default::default()
        };
        let bank = original.with_bank_recipe(recipe.clone()).unwrap();
        let moved_bank = bank.edited_to(receiver).unwrap();
        let source = initial
            .states()
            .iter()
            .find(|state| state.blades > 0)
            .unwrap();
        let root = (0..=12)
            .flat_map(|i| {
                (0..=12).map(move |j| {
                    center + Vec2::new(i as f32 * 0.10 - 0.60, j as f32 * 0.10 - 0.60)
                })
            })
            .find(|&xz| {
                bank.allows_pin(xz)
                    && moved_bank.allows_pin(xz)
                    && xz.distance(source.root.xz()) > 0.20
            })
            .expect("bank patch has a shared visible pin location");
        recipe.pins[0] = Some(RainlineBankPin {
            slot: source.id as u16,
            root_xz_m: root.to_array(),
        });
        let edited = original.with_bank_recipe(recipe.clone()).unwrap();
        let placed = initial.edited(&original, &edited);
        let moved = edited.edited_to(receiver).unwrap();
        let updated = placed.edited(&edited, &moved);
        let reopened = original.recooked(receiver, recipe).unwrap();
        let fresh = DitchCover::build(&reopened);
        assert_eq!(updated.states(), fresh.states());
        let pinned = &fresh.states()[source.id];
        assert_eq!(pinned.id, source.id);
        assert_eq!(pinned.root.xz(), root);
        assert_eq!(pinned.root.y, reopened.height_at(root).unwrap());
        assert!(pinned.blades > 0);
        assert_eq!(updated.mesh().indices, fresh.mesh().indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&updated.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&fresh.mesh().vertices)
        );
        assert_eq!(updated.edited(&moved, &original).states(), initial.states());
    }

    #[test]
    fn ditch_plant_patch_matches_a_full_cook_in_both_directions() {
        let original = LiveDitch::build().unwrap();
        for destination in [
            LiveDitch::original_xz() + LiveDitch::EDIT_OFFSET_XZ,
            Vec2::new(0.70, 23.30),
        ] {
            let moved = original.edited_to(destination).unwrap();
            let initial = DitchCover::build(&original);
            let updated = initial.edited(&original, &moved);
            let fresh = DitchCover::build(&moved);
            assert_eq!(updated.states(), fresh.states());
            assert_eq!(updated.mesh().indices, fresh.mesh().indices);
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&updated.mesh().vertices),
                bytemuck::cast_slice::<_, u8>(&fresh.mesh().vertices)
            );
            assert_eq!(updated.edited(&moved, &original).states(), initial.states());
        }
    }

    #[test]
    fn boulder_edit_changes_rendered_cover_and_reuses_plants_outside_both_footprints() {
        let [mesh, _] = river_obstacles().unwrap();
        let original = RiverBoulder::new(mesh).unwrap();
        let moved = original
            .translated_to(RiverBoulder::original_xz() + RiverBoulder::EDIT_OFFSET_XZ)
            .unwrap();
        let initial = RiverCover::build(&original);
        let updated = initial.edited(&original, &moved);
        let fresh = RiverCover::build(&moved);
        let affected = initial.affected_plant_ids(&original, &moved);

        assert!(initial.changed_plants(&updated) > 0);
        assert_eq!(updated.states(), fresh.states());
        assert_ne!(
            bytemuck::cast_slice::<_, u8>(&initial.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&updated.mesh().vertices),
        );
        assert_eq!(updated.mesh().indices, fresh.mesh().indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&updated.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&fresh.mesh().vertices),
        );

        let mut reused_visible_plant = false;
        for (a, b) in initial.states().iter().zip(updated.states()) {
            if !affected.contains(&a.id) {
                assert_eq!(a, b);
                if let Some(patch) = &initial.patches[a.id] {
                    assert!(Arc::ptr_eq(patch, updated.patches[a.id].as_ref().unwrap()));
                    reused_visible_plant = true;
                }
            }
        }
        assert!(reused_visible_plant);
        let restored = updated.edited(&moved, &original);
        assert_eq!(restored.states(), initial.states());
        initial.mesh().validate().unwrap();
        updated.mesh().validate().unwrap();
    }
}
