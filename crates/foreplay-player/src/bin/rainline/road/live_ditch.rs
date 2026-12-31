// SPDX-License-Identifier: MPL-2.0

use std::sync::Arc;

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::rainline_bank::RainlineBankRecipe;

use super::{
    ABUTMENT_TRANSITION, CROSSING_Z, EDGE, HALF_SPAN, Mesh, Road, Support, Vertex,
    WEST_OUTFALL_NAME, WEST_OUTFALL_XZ, ground_support, river_x, road, smooth, support_with_ground,
};
use crate::rainline::ground::surface_vertex;

const PATCH_MIN: Vec2 = Vec2::new(-6.5, 22.0);
const PATCH_MAX: Vec2 = Vec2::new(1.5, 25.0);
const SHEET_PITCH: f32 = 0.5;
const COARSE_COLUMNS: usize = 17;
const COARSE_ROWS: usize = 7;
const PITCH: f32 = 0.125;
const COLUMNS: usize = 65;
const ROWS: usize = 25;
const HALF_DITCH_WIDTH_M: f32 = 0.63;
const CENTERLINE_SEGMENTS: usize = 20;
const PROTECTED_ROAD_DISTANCE_M: f32 = EDGE + 0.20;
const ROAD_SUPPORT_BLEND_M: f32 = 0.075;
const TRIANGLE_DIAGONAL_M: f32 = PITCH * std::f32::consts::SQRT_2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DitchOutlet {
    pub id: &'static str,
    pub inlet_xz: Vec2,
    pub receiver_xz: Vec2,
}

/// Local replacement of the west-abutment terrain inside the live scene.
/// The Causeway deck, road alignment and existing runoff source keep their IDs.
pub struct LiveDitch {
    outlet: DitchOutlet,
    bank_recipe: RainlineBankRecipe,
    centerline: [Vec2; CENTERLINE_SEGMENTS + 1],
    base: Arc<[Vertex]>,
    mesh: Mesh,
    depths: Vec<f32>,
    influence_bounds: [Vec2; 2],
}

impl LiveDitch {
    pub const EDIT_OFFSET_XZ: Vec2 = Vec2::new(0.0, 0.84);

    pub fn original_xz() -> Vec2 {
        WEST_OUTFALL_XZ
    }

    pub(super) fn original_outlet() -> DitchOutlet {
        DitchOutlet {
            id: WEST_OUTFALL_NAME,
            inlet_xz: Vec2::new(
                river_x(CROSSING_Z) - HALF_SPAN - ABUTMENT_TRANSITION - 0.75,
                CROSSING_Z + 1.75,
            ),
            receiver_xz: Self::original_xz(),
        }
    }

    pub const fn patch_bounds() -> [Vec2; 2] {
        [PATCH_MIN, PATCH_MAX]
    }

    pub fn build() -> Result<Self, String> {
        let base = (0..COARSE_ROWS)
            .flat_map(|z| {
                (0..COARSE_COLUMNS).map(move |x| {
                    let point = grid_point(x, z, SHEET_PITCH);
                    surface_vertex(point.x, point.y)
                })
            })
            .collect();
        Self::cook(base, Self::original_outlet(), RainlineBankRecipe::default())
    }

    /// Change only the receiver, in absolute world metres, within the creek
    /// margin south of the deck. A rejected edit leaves the current patch intact.
    pub fn edited_to(&self, receiver_xz: Vec2) -> Result<Self, String> {
        self.recooked(receiver_xz, self.bank_recipe.clone())
    }

    pub fn recooked(&self, receiver_xz: Vec2, recipe: RainlineBankRecipe) -> Result<Self, String> {
        if !receiver_xz.is_finite()
            || !(-0.42..=0.70).contains(&receiver_xz.x)
            || !(WEST_OUTFALL_XZ.y..=23.30).contains(&receiver_xz.y)
        {
            return Err("Rainline ditch outlet is outside the editable west bank".into());
        }
        Self::cook(
            Arc::clone(&self.base),
            DitchOutlet {
                receiver_xz,
                ..self.outlet
            },
            recipe,
        )
    }

    pub fn with_bank_recipe(&self, recipe: RainlineBankRecipe) -> Result<Self, String> {
        Self::cook(Arc::clone(&self.base), self.outlet, recipe)
    }

    pub fn bank_recipe(&self) -> &RainlineBankRecipe {
        &self.bank_recipe
    }

    pub fn allows_pin(&self, xz: Vec2) -> bool {
        let Some(height) = self.height_at(xz) else {
            return false;
        };
        let Ok(road) = road() else { return false };
        xz.is_finite()
            && patch_edge_distance(xz) > PITCH + 0.10
            && road_distance(road, xz) > PROTECTED_ROAD_DISTANCE_M + ROAD_SUPPORT_BLEND_M
            && self.channel_distance(xz) >= 0.25
            && (-0.18..1.65).contains(&(height - crate::rainline::river_surface(xz.y)))
    }

    pub fn outlet(&self) -> DitchOutlet {
        self.outlet
    }

    pub(crate) fn centerline(&self) -> &[Vec2] {
        &self.centerline
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Includes the cells interpolating edited vertices. The surrounding
    /// replacement-mesh rectangle is fixed even when the ditch moves.
    pub fn influence_bounds(&self) -> [Vec2; 2] {
        self.influence_bounds
    }

    pub fn channel_distance(&self, xz: Vec2) -> f32 {
        nearest(&self.centerline, xz).0
    }

    pub fn cut_depth_m(&self, xz: Vec2) -> f32 {
        grid_sample(xz, PITCH, COLUMNS, ROWS).map_or(0.0, |(indices, weights)| {
            indices
                .into_iter()
                .zip(weights)
                .map(|(index, weight)| self.depths[index] * weight)
                .sum()
        })
    }

    /// Samples the same piecewise linear triangles drawn by the renderer.
    pub fn height_at(&self, xz: Vec2) -> Option<f32> {
        let (indices, weights) = grid_sample(xz, PITCH, COLUMNS, ROWS)?;
        Some(
            indices
                .into_iter()
                .zip(weights)
                .map(|(index, weight)| self.mesh.vertices[index].position[1] * weight)
                .sum(),
        )
    }

    /// The patch owns off-road support on both sides of the ditch contour.
    /// Blend its uncut margins into the original grade at the road and patch
    /// perimeter. Causeway still resolves independent bed and deck hits.
    pub fn support_below(&self, point: Vec3) -> Option<Support> {
        if !point.is_finite() {
            return None;
        }
        let road = road().ok()?;
        let xz = point.xz();
        let mut ground = ground_support(road, xz);
        if let Some(patch_height) = self.height_at(xz) {
            let far_from_edge = smooth(patch_edge_distance(xz) / PITCH);
            let off_road = smooth(
                (road_distance(road, xz) - PROTECTED_ROAD_DISTANCE_M) / ROAD_SUPPORT_BLEND_M,
            );
            let weight = far_from_edge * off_road;
            ground.height_m = patch_height * weight + ground.height_m * (1.0 - weight);
        }
        support_with_ground(road, point, ground)
    }

    fn cook(
        base: Arc<[Vertex]>,
        outlet: DitchOutlet,
        bank_recipe: RainlineBankRecipe,
    ) -> Result<Self, String> {
        bank_recipe.validate()?;
        let road = road()?;
        let centerline = centerline(outlet);
        let start = centerline[0];
        let start_y = base_at(&base, start).position[1] - 0.19;
        let end_y = base_at(&base, outlet.receiver_xz).position[1];
        if end_y >= start_y {
            return Err("Rainline ditch outlet is uphill of its inlet".into());
        }
        let mut depths = Vec::with_capacity(COLUMNS * ROWS);
        let mut mesh = Mesh::default();
        let mut low = Vec2::splat(f32::INFINITY);
        let mut high = Vec2::splat(f32::NEG_INFINITY);
        let mut largest_sculpt = 0.0_f32;
        for z in 0..ROWS {
            for x in 0..COLUMNS {
                let xz = grid_point(x, z, PITCH);
                let mut vertex = base_at(&base, xz);
                let (distance, progress) = nearest(&centerline, xz);
                let across = 1.0 - smooth((distance - 0.14) / (HALF_DITCH_WIDTH_M - 0.14));
                let at_inlet = smooth(progress / 0.11);
                let boundary = smooth((patch_edge_distance(xz) - PITCH) / 0.25);
                // Every triangle touching a cut vertex must stay beyond the
                // support blend, including its two uncut vertices.
                let cut_clearance = road_distance(road, xz)
                    - PROTECTED_ROAD_DISTANCE_M
                    - ROAD_SUPPORT_BLEND_M
                    - TRIANGLE_DIAGONAL_M;
                let off_road = smooth(cut_clearance / 0.32);
                let floor_y = start_y + progress * (end_y - start_y);
                let drainage = (vertex.position[1] - floor_y).clamp(0.0, 0.71)
                    * across
                    * at_inlet
                    * boundary
                    * off_road;
                let sculpt = bank_recipe.sculpt.as_ref().map_or(0.0, |stroke| {
                    let center = Vec2::from_array(stroke.center_xz_m);
                    let brush = 1.0 - smooth(xz.distance(center) / stroke.radius_m);
                    // Keep the receiver throat on its existing shelf. The moved
                    // bed still honors the same deck and footprint masks.
                    let outlet_clearance = smooth((xz.distance(outlet.receiver_xz) - 0.30) / 0.20);
                    stroke.depth_m * brush * boundary * off_road * outlet_clearance
                });
                largest_sculpt = largest_sculpt.max(sculpt);
                let incision = drainage + sculpt;
                if incision > 0.0 {
                    low = low.min(xz);
                    high = high.max(xz);
                }
                vertex.position[1] -= incision;
                vertex.color = Vec3::from_array(vertex.color)
                    .lerp(Vec3::new(0.094, 0.081, 0.065), smooth(incision / 0.34))
                    .to_array();
                mesh.vertices.push(vertex);
                depths.push(incision);
            }
        }
        for z in 1..ROWS - 1 {
            for x in 1..COLUMNS - 1 {
                let i = z * COLUMNS + x;
                let dx = (depths[i + 1] - depths[i - 1]) / (2.0 * PITCH);
                let dz = (depths[i + COLUMNS] - depths[i - COLUMNS]) / (2.0 * PITCH);
                let n = Vec3::from_array(mesh.vertices[i].normal);
                mesh.vertices[i].normal = (n + Vec3::new(dx, 0.0, dz) * n.y)
                    .normalize_or(Vec3::Y)
                    .to_array();
            }
        }
        for z in 0..ROWS - 1 {
            for x in 0..COLUMNS - 1 {
                let a = (z * COLUMNS + x) as u32;
                let b = a + COLUMNS as u32;
                mesh.indices
                    .extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
            }
        }
        mesh.validate()?;
        if !low.is_finite() || !high.is_finite() {
            return Err("Rainline ditch did not intersect the editable bank".into());
        }
        if bank_recipe.sculpt.is_some() && largest_sculpt < 0.001 {
            return Err(
                "bank sculpt touches only protected road, receiver or patch margins".into(),
            );
        }
        let ditch = Self {
            outlet,
            bank_recipe,
            centerline,
            base,
            mesh,
            depths,
            influence_bounds: [(low - PITCH).max(PATCH_MIN), (high + PITCH).min(PATCH_MAX)],
        };
        for pin in ditch.bank_recipe.pins.iter().flatten() {
            if !ditch.allows_pin(Vec2::from_array(pin.root_xz_m)) {
                return Err(format!(
                    "bank plant slot {} cannot attach outside a damp, clear bank margin",
                    pin.slot
                ));
            }
        }
        Ok(ditch)
    }
}

fn grid_point(x: usize, z: usize, pitch: f32) -> Vec2 {
    PATCH_MIN + pitch * Vec2::new(x as f32, z as f32)
}

fn patch_edge_distance(xz: Vec2) -> f32 {
    (xz - PATCH_MIN).min(PATCH_MAX - xz).min_element()
}

fn grid_sample(
    xz: Vec2,
    pitch: f32,
    columns: usize,
    rows: usize,
) -> Option<([usize; 3], [f32; 3])> {
    if !xz.is_finite() || !xz.cmpge(PATCH_MIN).all() || !xz.cmple(PATCH_MAX).all() {
        return None;
    }
    let local = (xz - PATCH_MIN) / pitch;
    let x = (local.x as usize).min(columns - 2);
    let z = (local.y as usize).min(rows - 2);
    let u = local.x - x as f32;
    let v = local.y - z as f32;
    let a = z * columns + x;
    let b = a + columns;
    Some(if u + v <= 1.0 {
        ([a, b, a + 1], [1.0 - u - v, v, u])
    } else {
        ([b, b + 1, a + 1], [1.0 - u, u + v - 1.0, 1.0 - v])
    })
}

fn base_at(base: &[Vertex], xz: Vec2) -> Vertex {
    let (indices, weights) =
        grid_sample(xz, SHEET_PITCH, COARSE_COLUMNS, COARSE_ROWS).expect("point in ditch patch");
    let mut height = 0.0;
    let mut normal = Vec3::ZERO;
    let mut color = Vec3::ZERO;
    for (index, weight) in indices.into_iter().zip(weights) {
        let vertex = base[index];
        height += vertex.position[1] * weight;
        normal += Vec3::from_array(vertex.normal) * weight;
        color += Vec3::from_array(vertex.color) * weight;
    }
    Vertex::new(
        Vec3::new(xz.x, height, xz.y),
        normal.normalize_or(Vec3::Y),
        color.to_array(),
        0,
    )
}

fn centerline(outlet: DitchOutlet) -> [Vec2; CENTERLINE_SEGMENTS + 1] {
    let start = outlet.inlet_xz + Vec2::new(0.28, 0.90);
    let end = outlet.receiver_xz;
    let a = start.lerp(end, 0.32) + Vec2::Y * 1.14;
    let b = start.lerp(end, 0.70) + Vec2::Y * 0.67;
    std::array::from_fn(|i| {
        let t = i as f32 / CENTERLINE_SEGMENTS as f32;
        let p = start.lerp(a, t);
        let q = a.lerp(b, t);
        let r = b.lerp(end, t);
        p.lerp(q, t).lerp(q.lerp(r, t), t)
    })
}

fn nearest(line: &[Vec2; CENTERLINE_SEGMENTS + 1], point: Vec2) -> (f32, f32) {
    let mut best = (f32::INFINITY, 0.0);
    for (i, pair) in line.windows(2).enumerate() {
        let direction = pair[1] - pair[0];
        let t = ((point - pair[0]).dot(direction) / direction.length_squared()).clamp(0.0, 1.0);
        let distance = point.distance_squared(pair[0] + t * direction);
        if distance < best.0 {
            best = (distance, (i as f32 + t) / CENTERLINE_SEGMENTS as f32);
        }
    }
    (best.0.sqrt(), best.1)
}

fn road_distance(road: &Road, point: Vec2) -> f32 {
    let center = river_x(CROSSING_Z);
    let bridge_and_approaches = Vec2::new(
        point.x.clamp(
            center - HALF_SPAN - ABUTMENT_TRANSITION,
            center + HALF_SPAN + ABUTMENT_TRANSITION,
        ),
        CROSSING_Z,
    );
    let road_distance = road
        .west
        .centerline
        .closest_sample(point)
        .map_or(f32::INFINITY, |sample| sample.signed_dist.abs());
    point.distance(bridge_and_approaches).min(road_distance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rainline::road::{RoadSupportLayer, route, support_below};
    use foreplay_ir::rainline_bank::RainlineBankSculpt;

    #[test]
    fn bank_sculpt_changes_contact_but_preserves_deck_and_rebuilds_deterministically() {
        let base = LiveDitch::build().unwrap();
        let center = Vec2::new(-2.0, 24.3);
        let recipe = RainlineBankRecipe {
            sculpt: Some(RainlineBankSculpt {
                center_xz_m: center.to_array(),
                radius_m: 0.65,
                depth_m: 0.28,
            }),
            ..Default::default()
        };
        let edited = base.with_bank_recipe(recipe.clone()).unwrap();
        let probe = center.extend(8.0).xzy();
        let surface = edited.height_at(center).unwrap();
        assert!(base.height_at(center).unwrap() - surface > 0.15);
        assert!((edited.support_below(probe).unwrap().height_m - surface).abs() < 1e-5);
        for position in route().unwrap() {
            let ray = Vec3::new(position.x, 8.0, position.z);
            assert_eq!(base.support_below(ray), edited.support_below(ray));
        }
        let destination = LiveDitch::original_xz() + LiveDitch::EDIT_OFFSET_XZ;
        let moved = edited.edited_to(destination).unwrap();
        let rebuilt = LiveDitch::build()
            .unwrap()
            .recooked(destination, recipe.clone())
            .unwrap();
        assert_eq!(moved.bank_recipe(), &recipe);
        assert_eq!(moved.mesh().indices, rebuilt.mesh().indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&moved.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&rebuilt.mesh().vertices),
        );
    }

    #[test]
    fn relocated_ditch_updates_exact_visual_contact_and_retains_the_outlet_id() {
        let original = LiveDitch::build().unwrap();
        let original_xz = LiveDitch::original_xz();
        let moved_xz = original_xz + LiveDitch::EDIT_OFFSET_XZ;
        let moved = original.edited_to(moved_xz).unwrap();
        assert_eq!(moved.outlet().id, original.outlet().id);
        assert_eq!(moved.outlet().inlet_xz, original.outlet().inlet_xz);
        assert_eq!(moved.outlet().receiver_xz, moved_xz);
        assert!(moved.channel_distance(moved_xz) < 1e-5);
        assert!(original.channel_distance(moved_xz) > 0.5);
        assert!(moved.edited_to(Vec2::splat(f32::NAN)).is_err());
        assert!(moved.edited_to(moved_xz + Vec2::Y * 2.0).is_err());

        let [low, high] = moved.influence_bounds();
        let mut changed_contacts = 0;
        for tri in moved.mesh().indices.chunks_exact(3) {
            let point = tri
                .iter()
                .map(|&i| Vec3::from_array(moved.mesh().vertices[i as usize].position))
                .sum::<Vec3>()
                / 3.0;
            if moved.cut_depth_m(point.xz()) <= 0.08 {
                continue;
            }
            assert!(point.xz().cmpge(low).all() && point.xz().cmple(high).all());
            let support = moved.support_below(point + Vec3::Y).unwrap();
            assert_eq!(support.layer, RoadSupportLayer::Bed);
            assert!((support.height_m - point.y).abs() < 1e-5);
            assert!(moved.support_below(point - Vec3::Y * 0.01).is_none());
            if (original.height_at(point.xz()).unwrap() - support.height_m).abs() > 0.035 {
                changed_contacts += 1;
            }
        }
        assert!(changed_contacts > 20, "{changed_contacts} changed contacts");

        let restored = moved.edited_to(original_xz).unwrap();
        assert_eq!(restored.mesh().indices, original.mesh().indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&restored.mesh().vertices),
            bytemuck::cast_slice::<_, u8>(&original.mesh().vertices),
        );
    }

    #[test]
    fn off_road_support_is_continuous_across_the_zero_depth_contour() {
        let ditch = LiveDitch::build()
            .unwrap()
            .edited_to(LiveDitch::original_xz() + LiveDitch::EDIT_OFFSET_XZ)
            .unwrap();
        let contact = |point: Vec2| {
            ditch
                .support_below(Vec3::new(point.x, 8.0, point.y))
                .unwrap()
                .height_m
        };
        let mut distinct_contacts = 0;
        for row in 1..ROWS - 1 {
            for column in 0..COLUMNS {
                let i = row * COLUMNS + column;
                if ditch.depths[i] != 0.0
                    || ditch.depths[i - COLUMNS] <= 0.01
                    || ditch.depths[i + COLUMNS] != 0.0
                {
                    continue;
                }
                let contour = grid_point(column, row, PITCH);
                let mesh_height = ditch.height_at(contour).unwrap();
                if (crate::rainline::road::ground_height(contour.x, contour.y) - mesh_height).abs() <= 0.001 {
                    continue;
                }
                let step = Vec2::Y * 0.0001;
                assert!((contact(contour) - mesh_height).abs() < 1e-5);
                assert!((contact(contour - step) - contact(contour + step)).abs() < 0.001);
                distinct_contacts += 1;
            }
        }
        assert!(
            distinct_contacts > 0,
            "test needs a distinct off-road contour"
        );
    }

    #[test]
    fn route_wheel_tracks_deck_and_terrain_patch_seams_remain_continuous() {
        let ditch = LiveDitch::build()
            .unwrap()
            .edited_to(LiveDitch::original_xz() + LiveDitch::EDIT_OFFSET_XZ)
            .unwrap();
        let route = route().unwrap();
        for pair in route.windows(2) {
            let tangent = (pair[1] - pair[0]).xz().normalize_or(Vec2::X);
            let across = Vec2::new(-tangent.y, tangent.x);
            for offset in [-2.0, -1.1, 0.0, 1.1, 2.0] {
                let wheel = pair[0].xz() + across * offset;
                let probe = Vec3::new(wheel.x, pair[0].y + 1.0, wheel.y);
                assert_eq!(ditch.support_below(probe), support_below(probe));
                assert_eq!(ditch.cut_depth_m(wheel), 0.0);
            }
        }
        let center = river_x(CROSSING_Z);
        let deck = Vec3::new(
            center - 4.0,
            road().unwrap().deck_y + 1.0,
            CROSSING_Z + 2.12,
        );
        let creek = deck.with_y(road().unwrap().deck_y - 0.1);
        assert_eq!(
            ditch.support_below(deck).unwrap().layer,
            RoadSupportLayer::Deck
        );
        assert_eq!(ditch.support_below(deck), support_below(deck));
        let under = ditch.support_below(creek).unwrap();
        assert_eq!(Some(under), support_below(creek));
        assert_eq!(under.layer, RoadSupportLayer::Bed);
        assert_eq!(under.height_m, crate::rainline::road::ground_height(creek.x, creek.z));
        assert!(
            ditch
                .support_below(creek.with_y(under.height_m - 0.002))
                .is_none()
        );

        let [low, high] = LiveDitch::patch_bounds();
        for x in 0..COARSE_COLUMNS {
            for z in [low.y, high.y] {
                let x = low.x + x as f32 * SHEET_PITCH;
                let edge = Vec2::new(x, z);
                assert_eq!(
                    ditch.height_at(edge),
                    Some(surface_vertex(x, z).position[1])
                );
                assert_eq!(ditch.cut_depth_m(edge), 0.0);
            }
        }
        for z in 0..COARSE_ROWS {
            for x in [low.x, high.x] {
                let z = low.y + z as f32 * SHEET_PITCH;
                let edge = Vec2::new(x, z);
                assert_eq!(
                    ditch.height_at(edge),
                    Some(surface_vertex(x, z).position[1])
                );
                assert_eq!(ditch.cut_depth_m(edge), 0.0);
            }
        }
    }
}
