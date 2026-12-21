// SPDX-License-Identifier: MPL-2.0

//! Adapt Foreplay's saved terrain and road schema to the Causeway route planner.

use super::cook_bound_road;
use bevy_math::Vec2;
use causeway::schema as causeway_schema;
use foreplay_ir::road::{BmxTrailProfile, RoadEdgeStyle, RoadMaterial, RoadSpec, RoadTerrain};

pub(super) fn causeway_profile(profile: BmxTrailProfile) -> causeway::bmx::BmxTrailProfile {
    causeway::bmx::BmxTrailProfile {
        spacing_m: profile.spacing_m,
        roller_height_m: profile.roller_height_m,
        dip_depth_m: profile.dip_depth_m,
        berm_height_m: profile.berm_height_m,
    }
}

/// Suggest a singletrack between two pins. The protected grid vertices usually
/// come from a baked stream or road mask. Scene insertion stays with the caller.
pub fn suggest_bmx_route(
    terrain: &RoadTerrain,
    start: Vec2,
    goal: Vec2,
    protected: &[[u32; 2]],
    seed: u64,
    profile: BmxTrailProfile,
) -> Result<RoadSpec, String> {
    terrain.validate()?;
    let source = causeway_schema::RoadTerrain {
        width: terrain.width,
        height: terrain.height,
        origin_xz_m: terrain.origin_xz_m,
        cell_size_m: terrain.cell_size_m,
        heights_m: terrain.heights_m.clone(),
    };
    let candidate = causeway::roads::authored::suggest_bmx_route(
        &source,
        start,
        goal,
        protected,
        seed,
        causeway_profile(profile),
    )?;
    let spec = RoadSpec {
        points_m: candidate.points_m,
        material: RoadMaterial::Dirt,
        edges: [RoadEdgeStyle::SoftVerge, RoadEdgeStyle::AngledDitch],
        half_width_m: candidate.half_width_m,
        shoulder_m: candidate.shoulder_m,
        apron_m: candidate.apron_m,
        seed,
        bmx: Some(profile),
    };
    // Check the host's native grade as well as the standalone planner's fit.
    let cooked = cook_bound_road(terrain, &spec).map_err(|error| error.to_string())?;
    let protected: std::collections::BTreeSet<_> = protected.iter().copied().collect();
    if cooked.patches.iter().any(|patch| {
        let [x, z] = patch.cell;
        [[x, z], [x + 1, z], [x, z + 1], [x + 1, z + 1]]
            .iter()
            .any(|corner| protected.contains(corner))
    }) {
        return Err("Foreplay BMX apron overlaps protected drainage or terrain".into());
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_route_passes_cook_and_refuses_a_protected_swale() {
        let size = 37;
        let terrain = RoadTerrain {
            width: size,
            height: size,
            origin_xz_m: [-18.0; 2],
            cell_size_m: 1.0,
            heights_m: (0..size * size)
                .map(|i| {
                    let x = (i % size) as f32 - 18.0;
                    let z = (i / size) as f32 - 18.0;
                    0.025 * x + 0.035 * z - 0.12 * (-(z / 1.5).powi(2)).exp()
                })
                .collect(),
        };
        let start = Vec2::new(-12.0, -2.0);
        let goal = Vec2::new(12.0, -2.0);
        let profile = BmxTrailProfile::default();
        let control = suggest_bmx_route(&terrain, start, goal, &[[7, 28]], 52, profile).unwrap();
        assert_eq!(control.bmx, Some(profile));
        assert_eq!(control.points_m[0][0], start.x);
        assert_eq!(control.points_m.last().unwrap()[0], goal.x);
        let protected: Vec<_> = (0..size).map(|z| [18, z]).collect();
        assert!(suggest_bmx_route(&terrain, start, goal, &protected, 52, profile).is_err());
    }
}
