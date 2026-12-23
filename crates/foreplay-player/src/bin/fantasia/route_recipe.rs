// SPDX-License-Identifier: MPL-2.0
//! Versioned scene recipe for the native Boughward pilot.

use super::traversal::{Course, RouteGeometry};
use bevy_math::Vec3;
use foreplay_ir::{IrScene, IrValue};

const CLASS: &str = "BoughwardRoute3D";
const PROPERTIES: &[&str] = &[
    "version",
    "position",
    "branch_radius_m",
    "windway_radius_m",
    "windway_runout_m",
    "vine_radius_m",
    "vine_span_m",
];

/// The route node's position is the baked route origin. Every other dimension
/// changes the connected route, including downstream house/deck anchors.
pub(super) fn from_scene(scene: &IrScene) -> Result<Course, String> {
    let mut recipes = scene.nodes.values().filter(|node| node.class_name == CLASS);
    let Some(node) = recipes.next() else {
        return Ok(Course::boughward());
    };
    if recipes.next().is_some() {
        return Err(format!("Fantasia scenes support only one {CLASS} node"));
    }
    if let Some(key) = node
        .properties
        .keys()
        .find(|key| !PROPERTIES.contains(&key.as_str()))
    {
        return Err(format!("Unknown route property {CLASS}.{key}"));
    }
    if let Some(version) = node.properties.get("version")
        && !matches!(version, IrValue::I64(1))
    {
        return Err(format!("{CLASS}.version must be the integer 1"));
    }
    let defaults = RouteGeometry::default();
    let origin = match node.properties.get("position") {
        None => defaults.origin,
        Some(IrValue::Vec3(coords)) => Vec3::from_array(*coords),
        Some(_) => return Err(format!("{CLASS}.position must be a Vec3")),
    };
    if !origin.is_finite() || origin.abs().max_element() > 64.0 {
        return Err(format!(
            "{CLASS}.position components must be between -64 and 64 m"
        ));
    }
    let metres = |key: &str, default, min, max| {
        let value = match node.properties.get(key) {
            None => return Ok(default),
            Some(IrValue::F64(n)) => *n,
            Some(IrValue::I64(n)) => *n as f64,
            Some(_) => return Err(format!("{CLASS}.{key} must be a number in metres")),
        };
        if !(min..=max).contains(&value) {
            return Err(format!("{CLASS}.{key} must be between {min} and {max} m"));
        }
        Ok(value as f32)
    };
    Ok(Course::from_geometry(RouteGeometry {
        origin,
        branch_radius: metres("branch_radius_m", defaults.branch_radius, 1.35, 1.95)?,
        windway_radius: metres("windway_radius_m", defaults.windway_radius, 2.8, 4.6)?,
        windway_runout: metres("windway_runout_m", defaults.windway_runout, 7.5, 11.5)?,
        vine_radius: metres("vine_radius_m", defaults.vine_radius, 0.15, 0.34)?,
        vine_span: metres("vine_span_m", defaults.vine_span, 24.0, 32.0)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{environment, traversal::route_replay};
    use foreplay_ir::EditorCommand;

    fn scene(properties: &str) -> IrScene {
        IrScene::from_fscn_str(&format!(
            "[foreplay_scene name=\"Boughward\" format=1]\n\n\
             [node id=\"1:1\" name=\"Route\" type=\"BoughwardRoute3D\"]\n{properties}"
        ))
        .unwrap()
    }

    #[test]
    fn existing_scenes_and_explicit_defaults_keep_the_same_route() {
        let implicit = from_scene(&IrScene::default()).unwrap();
        let explicit = from_scene(&scene(
            "version = 1\nposition = Vec3(0, 0, 0)\nbranch_radius_m = 1.6\n\
             windway_radius_m = 3.6\nwindway_runout_m = 9\nvine_radius_m = 0.22\nvine_span_m = 27\n",
        ))
        .unwrap();
        assert_eq!(implicit.branch_start, explicit.branch_start);
        assert_eq!(implicit.branch_end, explicit.branch_end);
        assert_eq!(implicit.windway.center, explicit.windway.center);
        assert_eq!(implicit.rail.points(), explicit.rail.points());
        assert_eq!(
            route_replay(&implicit).unwrap().feet,
            route_replay(&explicit).unwrap().feet
        );
    }

    #[test]
    fn translated_route_shifts_visible_vertices_and_matching_collision() {
        let mut base = Course::boughward();
        let mut shifted = from_scene(&scene("position = Vec3(10, 8, -9)\n")).unwrap();
        let offset = Vec3::new(10.0, 8.0, -9.0);
        assert_eq!(shifted.houses[0].center - base.houses[0].center, offset);
        assert_eq!(shifted.windway.center - base.windway.center, offset);
        let original_mesh = environment::build(&mut base);
        let shifted_mesh = environment::build(&mut shifted);
        assert_eq!(original_mesh.len(), shifted_mesh.len());
        assert!(original_mesh.iter().zip(&shifted_mesh).all(|(a, b)| {
            Vec3::from_array(b.position).distance(Vec3::from_array(a.position) + offset) < 0.001
        }));
        assert_eq!(base.solids.len(), shifted.solids.len());
        assert!(base.solids.iter().zip(&shifted.solids).all(|(a, b)| {
            b.min.distance(a.min + offset) < 0.001 && b.max.distance(a.max + offset) < 0.001
        }));
        let reached = route_replay(&shifted).unwrap();
        assert!(reached.progress.reached_house);
        assert_eq!(reached.feet.y, shifted.houses[1].center.y);
    }

    #[test]
    fn edited_runout_and_vine_remain_joined_to_the_landing() {
        let mut edited = scene(
            "branch_radius_m = 1.85\nwindway_radius_m = 4.3\nwindway_runout_m = 11\n\
             vine_radius_m = 0.30\nvine_span_m = 27\n",
        );
        let change = EditorCommand::SetProperty {
            node_id: *edited.nodes.keys().next().unwrap(),
            key: "vine_span_m".into(),
            old_value: Some(IrValue::I64(27)),
            new_value: Some(IrValue::I64(31)),
        };
        change.apply(&mut edited).unwrap();
        let reopened = IrScene::from_fscn_str(&edited.to_fscn_string()).unwrap();
        let mut route = from_scene(&reopened).unwrap();
        assert!((route.branch_start.y + route.branch_radius - 18.0).abs() < 0.001);
        assert_eq!(route.windway.center.z, 36.0);
        assert_eq!(route.windway.radius, 4.3);
        assert_eq!(route.rail.radius, 0.30);
        assert_eq!(route.rail.points()[0].z, 46.0);
        assert_eq!(route.rail.points().last().unwrap().z, 77.0);
        assert_eq!(route.houses[1].center.z, 86.0);
        assert_eq!(route.platforms[1].max.z, 81.0);
        environment::build(&mut route);
        assert!(route_replay(&route).unwrap().progress.reached_house);
        change.inverse().apply(&mut edited).unwrap();
        assert_eq!(from_scene(&edited).unwrap().houses[1].center.z, 82.0);
    }

    #[test]
    fn malformed_dimensions_versions_and_duplicate_routes_fail_clearly() {
        for (settings, expected) in [
            ("vine_span_m = 2\n", "vine_span_m"),
            ("windway_runout_m = \"far\"\n", "windway_runout_m"),
            ("position = Vec3(80, 0, 0)\n", "position"),
            ("version = 2\n", "version"),
            ("vine_spam_m = 27\n", "Unknown route property"),
            (
                "[node id=\"2:1\" name=\"Second\" type=\"BoughwardRoute3D\"]\n",
                "only one",
            ),
        ] {
            assert!(from_scene(&scene(settings)).unwrap_err().contains(expected));
        }
    }
}
