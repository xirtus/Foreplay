// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round 77 — bounded G5-4 rest-pose hair/cloth vs body surface proximity proxy.
//! This is a geometry proxy (nearest-triangle normal sign), not a watertight
//! intersection proof and not a posed measurement.

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use bevy_math::Vec3;
    use foreplay_assets::glb::load_glb_or_gltf_bytes;
    use foreplay_persona::authored_groom::AuthoredGroom;
    use foreplay_persona::garment_contact::GarmentContactSurface;

    fn triangles(indices: &Option<Vec<u32>>, vertex_count: usize) -> Vec<[u32; 3]> {
        match indices {
            Some(indices) => indices.chunks_exact(3).map(|tri| [tri[0], tri[1], tri[2]]).collect(),
            None => (0..vertex_count / 3)
                .map(|i| [(i * 3) as u32, (i * 3 + 1) as u32, (i * 3 + 2) as u32])
                .collect(),
        }
    }

    #[test]
    fn mc_tina_rest_pose_hair_and_cloth_surface_proximity_proxy() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-g6-1-matrix-round49");
        let glb_path = dir.join("Character.glb");
        let binding_path = dir.join("groom/Roots.pgbind");
        let curves_path = dir.join("groom/Curves.pgdraw");
        if !glb_path.is_file() || !binding_path.is_file() || !curves_path.is_file() {
            eprintln!("skipping round77 hair/cloth proximity probe: source/groom copies are absent");
            return;
        }
        let bytes = fs::read(&glb_path).unwrap();
        let binding = fs::read(&binding_path).unwrap();
        let curves = fs::read(&curves_path).unwrap();
        let asset = load_glb_or_gltf_bytes(&bytes).unwrap();
        assert_eq!(asset.meshes.len(), 4);

        let head = asset
            .meshes
            .iter()
            .find(|mesh| mesh.name.as_deref() == Some("Head"))
            .unwrap();
        let head_prim = &head.primitives[0];
        let head_positions: Vec<Vec3> = head_prim
            .positions
            .iter()
            .map(|point| Vec3::from_array(*point))
            .collect();
        assert_eq!(head_positions.len(), 24_408);
        let head_triangles = triangles(&head_prim.indices, head_positions.len());

        let body = asset
            .meshes
            .iter()
            .find(|mesh| mesh.name.as_deref() == Some("body_lod0_mesh"))
            .unwrap();
        let body_prim = &body.primitives[0];
        let body_positions: Vec<Vec3> = body_prim
            .positions
            .iter()
            .map(|point| Vec3::from_array(*point))
            .collect();
        let body_triangles = triangles(&body_prim.indices, body_positions.len());

        let head_count = head_positions.len() as u32;
        let mut surface_positions = head_positions.clone();
        surface_positions.extend_from_slice(&body_positions);
        let mut surface_triangles = head_triangles;
        surface_triangles.extend(body_triangles.iter().map(|[a, b, c]| {
            [a + head_count, b + head_count, c + head_count]
        }));
        let surface = GarmentContactSurface::try_new(&surface_positions, &surface_triangles).unwrap();

        eprintln!("G5_4_PROXIMITY surface built: {} tris", surface_triangles.len());
        let groom = AuthoredGroom::from_bytes(&bytes, &binding, &curves).unwrap();
        assert_eq!(groom.curve_count(), 68_005);
        let strands = groom.strands_at_pose(&head_positions, 100).unwrap();
        assert_eq!(strands.len(), 100);

        let mut root_max_mm = 0.0_f64;
        let mut points = 0_usize;
        let mut behind = 0_usize;
        let mut deep_0p5 = 0_usize;
        let mut worst_mm = f64::INFINITY;
        let mut normal_flip = 0_usize;
        for strand in &strands {
            let root_closest = surface.closest_point(strand.root_pos).unwrap();
            root_max_mm = root_max_mm.max(root_closest.distance_m * 1000.0);
            for point in &strand.control_points {
                let closest = surface.closest_point(*point).unwrap();
                let signed = if (*point - closest.point).dot(closest.normal) < 0.0 {
                    -closest.distance_m
                } else {
                    closest.distance_m
                };
                if signed < 0.0 {
                    behind += 1;
                }
                if signed < -0.0005 {
                    deep_0p5 += 1;
                }
                worst_mm = worst_mm.min(signed * 1000.0);
                points += 1;
            }
            // root_normal should point along outward surface normal at the anchor
            if strand.root_normal.dot(root_closest.normal) < 0.0 {
                normal_flip += 1;
            }
        }

        // cloth meshes: all vertices against the same head+body surface
        let cloth_meshes: Vec<_> = asset
            .meshes
            .iter()
            .filter(|mesh| mesh.name.as_deref().is_some_and(|name| name.starts_with("Tina")))
            .collect();
        assert_eq!(cloth_meshes.len(), 2);
        let mut cloth_vertices = 0_usize;
        let mut cloth_deep = 0_usize;
        let mut cloth_worst_mm = f64::INFINITY;
        for mesh in &cloth_meshes {
            for primitive in &mesh.primitives {
                for point in &primitive.positions {
                    let point = Vec3::from_array(*point);
                    let closest = surface.closest_point(point).unwrap();
                    let signed = if (point - closest.point).dot(closest.normal) < 0.0 {
                        -closest.distance_m
                    } else {
                        closest.distance_m
                    };
                    cloth_vertices += 1;
                    if signed < -0.0005 {
                        cloth_deep += 1;
                    }
                    cloth_worst_mm = cloth_worst_mm.min(signed * 1000.0);
                }
            }
        }

        eprintln!(
            "G5_4_PROXIMITY points={} behind={} deep0p5={} worst_mm={:.4} root_max_mm={:.4} root_normal_flip={} cloth_vertices={} cloth_deep0p5={} cloth_worst_mm={:.4}",
            points, behind, deep_0p5, worst_mm, root_max_mm, normal_flip, cloth_vertices, cloth_deep, cloth_worst_mm
        );
    }
}
