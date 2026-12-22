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

    use bevy_math::{Mat4, Quat, Vec3};
    use foreplay_assets::glb::{GlbTrackValues, LoadedGlbAsset, load_glb_or_gltf_bytes};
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
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping round77 hair/cloth proximity probe: source/groom copies are absent"));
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
        for primitive in head.primitives.iter().skip(1) {
            let base = surface_positions.len() as u32;
            surface_positions.extend(primitive.positions.iter().map(|p| Vec3::from_array(*p)));
            surface_triangles.extend(
                triangles(&primitive.indices, primitive.positions.len()).iter().map(|[a, b, c]| {
                    [a + base, b + base, c + base]
                }),
            );
        }
        let surface = GarmentContactSurface::try_new(&surface_positions, &surface_triangles).unwrap();

        eprintln!("G5_4_PROXIMITY surface built: {} tris", surface_triangles.len());
        let groom = AuthoredGroom::from_bytes(&bytes, &binding, &curves).unwrap();
        assert_eq!(groom.curve_count(), 68_005);
        let strands = groom.strands_at_pose(&head_positions, 1_000).unwrap();
        assert_eq!(strands.len(), 1_000);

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

    fn signed_side_mm(surface: &GarmentContactSurface, point: Vec3) -> (f64, Vec3) {
        let closest = surface.closest_point(point).unwrap();
        let signed = if (point - closest.point).dot(closest.normal) < 0.0 {
            -closest.distance_m
        } else {
            closest.distance_m
        };
        (signed * 1000.0, closest.normal)
    }

    #[test]
    fn mc_tina_rest_pose_contact_correction_fit_passes_same_contract() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-g6-1-matrix-round49");
        let glb_path = dir.join("Character.glb");
        let binding_path = dir.join("groom/Roots.pgbind");
        let curves_path = dir.join("groom/Curves.pgdraw");
        if !glb_path.is_file() || !binding_path.is_file() || !curves_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping round78 contact-correction probe: source/groom copies are absent"));
            return;
        }
        let bytes = fs::read(&glb_path).unwrap();
        let binding = fs::read(&binding_path).unwrap();
        let curves = fs::read(&curves_path).unwrap();
        let asset = load_glb_or_gltf_bytes(&bytes).unwrap();

        let head = asset.meshes.iter().find(|mesh| mesh.name.as_deref() == Some("Head")).unwrap();
        let head_prim = &head.primitives[0];
        let head_positions: Vec<Vec3> = head_prim.positions.iter().map(|p| Vec3::from_array(*p)).collect();
        let head_triangles = triangles(&head_prim.indices, head_positions.len());
        let body = asset.meshes.iter().find(|mesh| mesh.name.as_deref() == Some("body_lod0_mesh")).unwrap();
        let body_prim = &body.primitives[0];
        let body_positions: Vec<Vec3> = body_prim.positions.iter().map(|p| Vec3::from_array(*p)).collect();
        let body_triangles = triangles(&body_prim.indices, body_positions.len());
        let head_count = head_positions.len() as u32;
        let mut surface_positions = head_positions.clone();
        surface_positions.extend_from_slice(&body_positions);
        let mut surface_triangles = head_triangles;
        surface_triangles.extend(body_triangles.iter().map(|[a, b, c]| [a + head_count, b + head_count, c + head_count]));
        for primitive in head.primitives.iter().skip(1) {
            let base = surface_positions.len() as u32;
            surface_positions.extend(primitive.positions.iter().map(|p| Vec3::from_array(*p)));
            surface_triangles.extend(
                triangles(&primitive.indices, primitive.positions.len()).iter().map(|[a, b, c]| {
                    [a + base, b + base, c + base]
                }),
            );
        }
        let surface = GarmentContactSurface::try_new(&surface_positions, &surface_triangles).unwrap();

        let groom = AuthoredGroom::from_bytes(&bytes, &binding, &curves).unwrap();
        let strands = groom.strands_at_pose(&head_positions, 1_000).unwrap();
        let margin_mm = 0.25_f64;
        let margin_m = margin_mm / 1000.0;

        // --- corrected hair: roots snap to nearest surface; low control points
        // are pushed outward along the nearest triangle normal to +margin.
        let mut new_roots: Vec<Vec3> = Vec::with_capacity(strands.len());
        let mut new_points: Vec<Vec<Vec3>> = Vec::with_capacity(strands.len());
        let mut hair_pushed = 0_usize;
        let mut hair_max_push_mm = 0.0_f64;
        for strand in &strands {
            let rc = surface.closest_point(strand.root_pos).unwrap();
            new_roots.push(rc.point); // nearest-surface root snap
            let mut pts = Vec::with_capacity(strand.control_points.len());
            for point in &strand.control_points {
                let (signed_mm, normal) = signed_side_mm(&surface, *point);
                if signed_mm < margin_mm {
                    let push_mm = margin_mm - signed_mm;
                    hair_max_push_mm = hair_max_push_mm.max(push_mm);
                    hair_pushed += 1;
                    pts.push(*point + normal * (push_mm as f32 / 1000.0));
                } else {
                    pts.push(*point);
                }
            }
            new_points.push(pts);
        }
        let mut hair_worst = f64::INFINITY;
        let mut hair_deep = 0_usize;
        for pts in &new_points {
            for p in pts {
                let (s_mm, _) = signed_side_mm(&surface, *p);
                hair_worst = hair_worst.min(s_mm);
                if s_mm < -0.5 {
                    hair_deep += 1;
                }
            }
        }
        let root_max_after: f64 = new_roots.iter().map(|r| surface.closest_point(*r).unwrap().distance_m * 1000.0).fold(0.0_f64, f64::max);

        // --- corrected cloth vertices: push below-margin vertices outward to +margin.
        let cloth_meshes: Vec<_> = asset.meshes.iter().filter(|m| m.name.as_deref().is_some_and(|n| n.starts_with("Tina"))).collect();
        let mut cloth_total = 0_usize;
        let mut cloth_pushed = 0_usize;
        let mut cloth_max_push_mm = 0.0_f64;
        let mut cloth_corrected: Vec<Vec3> = Vec::new();
        let mut cloth_original: Vec<Vec3> = Vec::new();
        for mesh in &cloth_meshes {
            for primitive in &mesh.primitives {
                for p in &primitive.positions {
                    let point = Vec3::from_array(*p);
                    cloth_original.push(point);
                    let (signed_mm, normal) = signed_side_mm(&surface, point);
                    cloth_total += 1;
                    if signed_mm < margin_mm {
                        let push_mm = margin_mm - signed_mm;
                        cloth_max_push_mm = cloth_max_push_mm.max(push_mm);
                        cloth_pushed += 1;
                        cloth_corrected.push(point + normal * (push_mm as f32 / 1000.0));
                    } else {
                        cloth_corrected.push(point);
                    }
                }
            }
        }
        let mut cloth_worst_after = f64::INFINITY;
        let mut cloth_deep_after = 0_usize;
        for p in &cloth_corrected {
            let (s_mm, _) = signed_side_mm(&surface, *p);
            cloth_worst_after = cloth_worst_after.min(s_mm);
            if s_mm < -0.5 {
                cloth_deep_after += 1;
            }
        }

        assert!(hair_worst > -1.0 && hair_deep == 0, "hair worst {} deep {}", hair_worst, hair_deep);
        assert!(root_max_after <= 0.05, "root max after {}", root_max_after);
        assert!(cloth_deep_after == 0, "cloth deep after {}", cloth_deep_after);
        assert!(cloth_worst_after > -1.0, "cloth worst after {}", cloth_worst_after);
        eprintln!(
            "G5_4_CORRECTION margin_mm={} hair_pushed={} hair_max_push_mm={:.4} hair_worst_after_mm={:.4} hair_deep_after={} root_max_after_mm={:.4} cloth_total={} cloth_pushed={} cloth_max_push_mm={:.4} cloth_worst_after_mm={:.4} cloth_deep_after={}",
            margin_mm, hair_pushed, hair_max_push_mm, hair_worst, hair_deep, root_max_after, cloth_total, cloth_pushed, cloth_max_push_mm, cloth_worst_after, cloth_deep_after
        );

        // Persisted correction receipt: per-point offsets, then reload it.
        let hair_offsets: Vec<serde_json::Value> = strands
            .iter()
            .enumerate()
            .flat_map(|(si, strand)| {
                let pts = &new_points[si];
                strand.control_points.iter().enumerate().filter_map(move |(pi, p)| {
                    let delta = pts[pi] - *p;
                    (delta.length_squared() > 0.0).then(|| {
                        serde_json::json!({"strand": si, "point": pi, "offset_m": [delta.x, delta.y, delta.z]})
                    })
                })
            })
            .collect();
        let root_offsets: Vec<serde_json::Value> = strands
            .iter()
            .enumerate()
            .map(|(si, strand)| {
                let delta = new_roots[si] - strand.root_pos;
                serde_json::json!({"strand": si, "offset_m": [delta.x, delta.y, delta.z]})
            })
            .collect();
        let cloth_offsets: Vec<serde_json::Value> = cloth_original
            .iter()
            .zip(&cloth_corrected)
            .enumerate()
            .filter_map(|(i, (a, b))| {
                let delta = *b - *a;
                (delta.length_squared() > 0.0).then(|| serde_json::json!({"vertex": i, "offset_m": [delta.x, delta.y, delta.z]}))
            })
            .collect();
        let receipt = serde_json::json!({
            "schema": "foreplay.persona.g5-4-contact-correction-receipt/1",
            "round": 80,
            "margin_mm": margin_mm,
            "hair_offsets": hair_offsets,
            "root_offsets": root_offsets,
            "cloth_offsets": cloth_offsets,
            "note": "rest-pose normal-sign proxy correction; in-memory geometry only, authored assets unchanged"
        });
        let receipt_path = root.join("docs/persona/research/g5-4-contact-correction-receipt-round80.json");
        fs::write(&receipt_path, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
        let reloaded: serde_json::Value = serde_json::from_slice(&fs::read(&receipt_path).unwrap()).unwrap();
        assert_eq!(reloaded["hair_offsets"].as_array().unwrap().len(), hair_pushed);
        assert_eq!(reloaded["cloth_offsets"].as_array().unwrap().len(), cloth_pushed);
        assert_eq!(reloaded["root_offsets"].as_array().unwrap().len(), strands.len());
        eprintln!("G5_4_RECEIPT {}", receipt_path.display());

        // consumed through the production hook: reload -> parse -> apply -> measure
        let parsed = foreplay_persona::contact_correction::ContactCorrectionReceipt::from_json_str(&fs::read_to_string(&receipt_path).unwrap()).unwrap();
        let mut applied_strands = strands.clone();
        parsed.apply_to_strands(&mut applied_strands).unwrap();
        let mut applied_cloth: Vec<[f32; 3]> = cloth_original.iter().map(|p| p.to_array()).collect();
        parsed.apply_to_cloth_positions(&mut applied_cloth).unwrap();
        let mut apply_worst = f64::INFINITY;
        let mut apply_deep = 0_usize;
        for strand in &applied_strands {
            for p in &strand.control_points {
                let (s, _) = signed_side_mm(&surface, *p);
                apply_worst = apply_worst.min(s);
                if s < -0.5 { apply_deep += 1; }
            }
        }
        let mut cloth_worst_applied = f64::INFINITY;
        let mut cloth_deep_applied = 0_usize;
        for p in &applied_cloth {
            let (s, _) = signed_side_mm(&surface, Vec3::from_array(*p));
            cloth_worst_applied = cloth_worst_applied.min(s);
            if s < -0.5 { cloth_deep_applied += 1; }
        }
        assert_eq!(apply_deep, 0);
        assert_eq!(cloth_deep_applied, 0);
        assert!((apply_worst - hair_worst).abs() < 0.02, "receipt apply worst {} vs {}", apply_worst, hair_worst);
        assert!(apply_worst > -1.0 && cloth_worst_applied > -1.0);
        eprintln!("G5_4_RECEIPT_APPLIED hair_worst_mm={:.4} hair_deep={} cloth_worst_mm={:.4} cloth_deep={}", apply_worst, apply_deep, cloth_worst_applied, cloth_deep_applied);
    }


    fn skinned_positions(
        asset: &LoadedGlbAsset,
        node_index: usize,
        primitive_index: usize,
        worlds: &[Mat4],
    ) -> Vec<Vec3> {
        let node = &asset.nodes[node_index];
        let mesh = &asset.meshes[node.mesh_index.unwrap()];
        let primitive = &mesh.primitives[primitive_index];
        let skin = &asset.skins[node.skin_index.unwrap()];
        let binds = skin.inverse_bind_mat4s();
        let palette: Vec<Mat4> = skin
            .joints
            .iter()
            .zip(binds)
            .map(|(&joint, bind)| worlds[joint] * bind)
            .collect();
        assert_eq!(primitive.joints_0.len(), primitive.positions.len());
        assert_eq!(primitive.weights_0.len(), primitive.positions.len());
        primitive
            .positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let p = Vec3::from_array(*p);
                let mut out = Vec3::ZERO;
                let mut total = 0.0_f32;
                for k in 0..4 {
                    let w = primitive.weights_0[i][k];
                    if w > 0.0 {
                        let joint = primitive.joints_0[i][k] as usize;
                        out += palette[joint].transform_point3(p) * w;
                        total += w;
                    }
                }
                if total > 0.0 { out / total } else { p }
            })
            .collect()
    }

    fn turn_worlds(asset: &LoadedGlbAsset, frame: u16) -> Vec<Mat4> {
        let world = asset.compute_node_world_matrices();
        let head = asset
            .nodes
            .iter()
            .find(|node| node.name.as_deref().is_some_and(|name| name.eq_ignore_ascii_case("head")))
            .unwrap()
            .index;
        let pivot = world[head].transform_point3(Vec3::ZERO);
        let t = std::f32::consts::TAU * f32::from(frame) / 36.0;
        let turn = Quat::from_rotation_y(0.56 * t.sin() + 0.07 * (2.0 * t).sin())
            * Quat::from_rotation_z(0.06 * t.sin());
        let delta = Mat4::from_rotation_translation(turn, pivot - turn * pivot);
        let mut posed = world;
        let mut pending = vec![head];
        while let Some(node) = pending.pop() {
            posed[node] = delta * posed[node];
            pending.extend(asset.nodes[node].children.iter().copied());
        }
        posed
    }

    fn neck_clip_worlds(asset: &LoadedGlbAsset) -> Vec<Mat4> {
        let clip = asset
            .animations
            .iter()
            .find(|clip| clip.name == "Persona neck check")
            .unwrap();
        let mut nodes = asset.nodes.clone();
        for track in &clip.tracks {
            let GlbTrackValues::Rotations(values) = &track.values else { continue };
            let index = track
                .timestamps
                .iter()
                .position(|time| (*time - 0.6).abs() < 1e-5)
                .unwrap_or(1);
            nodes[track.target_node].rotation = values[index];
        }
        let posed = LoadedGlbAsset {
            nodes,
            default_scene: None,
            scenes: Vec::new(),
            meshes: Vec::new(),
            materials: Vec::new(),
            skins: Vec::new(),
            animations: Vec::new(),
        };
        posed.compute_node_world_matrices()
    }

    #[test]
    fn mc_tina_posed_contact_correction_pose9_and_neck() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-g6-1-matrix-round49");
        let glb_path = dir.join("Character.glb");
        let binding_path = dir.join("groom/Roots.pgbind");
        let curves_path = dir.join("groom/Curves.pgdraw");
        if !glb_path.is_file() || !binding_path.is_file() || !curves_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping round79 posed contact probe: source/groom copies are absent"));
            return;
        }
        let bytes = fs::read(&glb_path).unwrap();
        let binding = fs::read(&binding_path).unwrap();
        let curves = fs::read(&curves_path).unwrap();
        let asset = load_glb_or_gltf_bytes(&bytes).unwrap();
        let groom = AuthoredGroom::from_bytes(&bytes, &binding, &curves).unwrap();
        let head_node = asset.nodes.iter().position(|node| node.name.as_deref() == Some("Head")).unwrap();
        let body_node = asset.nodes.iter().position(|node| node.name.as_deref() == Some("body_lod0_mesh")).unwrap();
        let rest_world = asset.compute_node_world_matrices();
        let cl: Vec<(usize, usize, Vec3)> = Vec::new();

        for (name, worlds) in [
            ("pose9", turn_worlds(&asset, 9)),
            ("neck", neck_clip_worlds(&asset)),
        ] {
            let head = skinned_positions(&asset, head_node, 0, &worlds);
            let body = skinned_positions(&asset, body_node, 0, &worlds);
            let head_tris = triangles(
                &asset.meshes[asset.nodes[head_node].mesh_index.unwrap()].primitives[0].indices,
                head.len(),
            );
            let body_tris = triangles(
                &asset.meshes[asset.nodes[body_node].mesh_index.unwrap()].primitives[0].indices,
                body.len(),
            );
            let mut sp = head.clone();
            sp.extend_from_slice(&body);
            let hc = head.len() as u32;
            let mut st = head_tris;
            st.extend(body_tris.iter().map(|[a, b, c]| [a + hc, b + hc, c + hc]));
            let head_mesh = &asset.meshes[asset.nodes[head_node].mesh_index.unwrap()];
            for (pi, primitive) in head_mesh.primitives.iter().enumerate().skip(1) {
                let pts = skinned_positions(&asset, head_node, pi, &worlds);
                let base = sp.len() as u32;
                sp.extend_from_slice(&pts);
                st.extend(triangles(&primitive.indices, primitive.positions.len()).iter().map(|[a, b, c]| {
                    [a + base, b + base, c + base]
                }));
            }
            let surface = GarmentContactSurface::try_new(&sp, &st).unwrap();
            let strands = groom.strands_at_pose(&head, 1_000).unwrap();
            let mut root_max = 0.0_f64;
            let mut points = 0_usize;
            let mut behind = 0_usize;
            let mut deep = 0_usize;
            let mut worst = f64::INFINITY;
            for strand in &strands {
                root_max = root_max.max(surface.closest_point(strand.root_pos).unwrap().distance_m * 1000.0);
                for p in &strand.control_points {
                    let (s, _) = signed_side_mm(&surface, *p);
                    points += 1;
                    if s < 0.0 { behind += 1; }
                    if s < -0.5 { deep += 1; }
                    worst = worst.min(s);
                }
            }
            // apply same fit: roots to nearest surface; points below margin pushed out
            let margin_mm = 0.25_f64;
            let mut pushed = 0_usize;
            let mut max_push = 0.0_f64;
            let mut worst_after = f64::INFINITY;
            let mut deep_after = 0_usize;
            let mut root_after = 0.0_f64;
            for strand in &strands {
                root_after = root_after.max(surface.closest_point(surface.closest_point(strand.root_pos).unwrap().point).unwrap().distance_m * 1000.0);
                for p in &strand.control_points {
                    let (s_mm, normal) = signed_side_mm(&surface, *p);
                    let corrected = if s_mm < margin_mm {
                        let push_mm = margin_mm - s_mm;
                        pushed += 1;
                        max_push = max_push.max(push_mm);
                        *p + normal * (push_mm as f32 / 1000.0)
                    } else { *p };
                    let (sa, _) = signed_side_mm(&surface, corrected);
                    worst_after = worst_after.min(sa);
                    if sa < -0.5 { deep_after += 1; }
                }
            }
            // cloth: use skinned cloth vertices through their mesh skin (top/shorts nodes on body skin)
            let mut cloth_total = 0_usize;
            let mut cloth_deep = 0_usize;
            let mut cloth_worst = f64::INFINITY;
            let mut cloth_deep_after = 0_usize;
            let mut cloth_worst_after = f64::INFINITY;
            for mesh_index in [2usize, 3] {
                let node = asset.nodes.iter().position(|n| n.mesh_index == Some(mesh_index)).unwrap();
                let positions = skinned_positions(&asset, node, 0, &worlds);
                for p in &positions {
                    let (s, normal) = signed_side_mm(&surface, *p);
                    cloth_total += 1;
                    if s < -0.5 { cloth_deep += 1; }
                    cloth_worst = cloth_worst.min(s);
                    let corrected = if s < margin_mm { *p + normal * ((margin_mm - s) as f32 / 1000.0) } else { *p };
                    let (sa, _) = signed_side_mm(&surface, corrected);
                    if sa < -0.5 { cloth_deep_after += 1; }
                    cloth_worst_after = cloth_worst_after.min(sa);
                }
            }
            eprintln!(
                "G5_4_POSED {} points={} behind={} deep0p5={} worst_mm={:.4} root_max_mm={:.4} cloth_total={} cloth_deep0p5={} cloth_worst_mm={:.4} | after pushed={} max_push_mm={:.4} worst={:.4} deep={} root={:.4} cloth_deep={} cloth_worst={:.4}",
                name, points, behind, deep, worst, root_max, cloth_total, cloth_deep, cloth_worst,
                pushed, max_push, worst_after, deep_after, root_after, cloth_deep_after, cloth_worst_after
            );
        }
        let _ = (rest_world, cl);
    }


    #[test]
    fn mc_tina_contact_lod_tiers_rest_pose9_neck() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-g6-1-matrix-round49");
        let glb_path = dir.join("Character.glb");
        let binding_path = dir.join("groom/Roots.pgbind");
        let curves_path = dir.join("groom/Curves.pgdraw");
        if !glb_path.is_file() || !binding_path.is_file() || !curves_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping round81 LOD contact probe: source/groom copies are absent"));
            return;
        }
        let bytes = fs::read(&glb_path).unwrap();
        let binding = fs::read(&binding_path).unwrap();
        let curves = fs::read(&curves_path).unwrap();
        let asset = load_glb_or_gltf_bytes(&bytes).unwrap();
        let groom = AuthoredGroom::from_bytes(&bytes, &binding, &curves).unwrap();
        let head_node = asset.nodes.iter().position(|node| node.name.as_deref() == Some("Head")).unwrap();
        let body_node = asset.nodes.iter().position(|node| node.name.as_deref() == Some("body_lod0_mesh")).unwrap();
        let world_zero = asset.compute_node_world_matrices();
        let poses: [(&str, Vec<Mat4>); 3] = [
            ("rest", world_zero),
            ("pose9", turn_worlds(&asset, 9)),
            ("neck", neck_clip_worlds(&asset)),
        ];
        for (pose_name, worlds) in &poses {
            let head = skinned_positions(&asset, head_node, 0, worlds);
            let body = skinned_positions(&asset, body_node, 0, worlds);
            let head_mesh = &asset.meshes[asset.nodes[head_node].mesh_index.unwrap()];
            let head_tris = triangles(&head_mesh.primitives[0].indices, head.len());
            let body_tris = triangles(
                &asset.meshes[asset.nodes[body_node].mesh_index.unwrap()].primitives[0].indices,
                body.len(),
            );
            let mut sp = head.clone();
            sp.extend_from_slice(&body);
            let hc = head.len() as u32;
            let mut st = head_tris;
            st.extend(body_tris.iter().map(|[a, b, c]| [a + hc, b + hc, c + hc]));
            for (pi, primitive) in head_mesh.primitives.iter().enumerate().skip(1) {
                let pts = skinned_positions(&asset, head_node, pi, worlds);
                let base = sp.len() as u32;
                sp.extend_from_slice(&pts);
                st.extend(triangles(&primitive.indices, primitive.positions.len()).iter().map(|[a, b, c]| {
                    [a + base, b + base, c + base]
                }));
            }
            let surface = GarmentContactSurface::try_new(&sp, &st).unwrap();
            let mut cloth_positions: Vec<Vec3> = Vec::new();
            for mesh_index in [2usize, 3] {
                let node = asset.nodes.iter().position(|n| n.mesh_index == Some(mesh_index)).unwrap();
                cloth_positions.extend(skinned_positions(&asset, node, 0, worlds));
            }
            for (tier, n) in [("hero", 1000usize), ("near", 500), ("crowd", 250), ("impostor", 0)] {
                let strands = groom.strands_at_pose(&head, n).unwrap();
                let mut points = 0_usize;
                let mut deep = 0_usize;
                let mut worst = f64::INFINITY;
                let mut root_max = 0.0_f64;
                let margin = 0.25_f64;
                let mut pushed = 0_usize;
                let mut worst_after = f64::INFINITY;
                let mut deep_after = 0_usize;
                for strand in &strands {
                    root_max = root_max.max(surface.closest_point(strand.root_pos).unwrap().distance_m * 1000.0);
                    for p in &strand.control_points {
                        points += 1;
                        let (s, _) = signed_side_mm(&surface, *p);
                        if s < -0.5 { deep += 1; }
                        worst = worst.min(s);
                        let corrected = if s < margin { pushed += 1; *p + signed_side_mm(&surface, *p).1 * ((margin - s) as f32 / 1000.0) } else { *p };
                        let (sa, _) = signed_side_mm(&surface, corrected);
                        if sa < -0.5 { deep_after += 1; }
                        worst_after = worst_after.min(sa);
                    }
                }
                let mut cloth_deep = 0_usize;
                let mut cloth_worst = f64::INFINITY;
                for p in &cloth_positions {
                    let (s, _) = signed_side_mm(&surface, *p);
                    if s < -0.5 { cloth_deep += 1; }
                    cloth_worst = cloth_worst.min(s);
                }
                eprintln!(
                    "G5_4_LOD pose={} tier={} n={} points={} deep={} worst={:.4} root_max={:.4} cloth_deep={} cloth_worst={:.4} | after pushed={} deep={} worst={:.4}",
                    pose_name, tier, n, points, deep, worst, root_max, cloth_deep, cloth_worst, pushed, deep_after, worst_after
                );
            }
        }
    }


    fn named_clip_worlds(asset: &LoadedGlbAsset, clip_name: &str) -> Vec<Mat4> {
        let clip = asset.animations.iter().find(|clip| clip.name == clip_name).unwrap();
        let mut nodes = asset.nodes.clone();
        for track in &clip.tracks {
            let GlbTrackValues::Rotations(values) = &track.values else { continue };
            let index = track
                .timestamps
                .iter()
                .position(|time| (*time - 0.6).abs() < 1e-5)
                .unwrap_or(1);
            nodes[track.target_node].rotation = values[index];
        }
        let posed = LoadedGlbAsset {
            nodes,
            default_scene: None,
            scenes: Vec::new(),
            meshes: Vec::new(),
            materials: Vec::new(),
            skins: Vec::new(),
            animations: Vec::new(),
        };
        posed.compute_node_world_matrices()
    }

    #[test]
    fn mc_tina_contact_actual_lod_budgets_rest_pose9_neck_forearm() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-g6-1-matrix-round49");
        let glb_path = dir.join("Character.glb");
        let binding_path = dir.join("groom/Roots.pgbind");
        let curves_path = dir.join("groom/Curves.pgdraw");
        if !glb_path.is_file() || !binding_path.is_file() || !curves_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping round84 actual-budget contact probe: source/groom copies are absent"));
            return;
        }
        let bytes = fs::read(&glb_path).unwrap();
        let binding = fs::read(&binding_path).unwrap();
        let curves = fs::read(&curves_path).unwrap();
        let asset = load_glb_or_gltf_bytes(&bytes).unwrap();
        let groom = AuthoredGroom::from_bytes(&bytes, &binding, &curves).unwrap();
        let head_node = asset.nodes.iter().position(|node| node.name.as_deref() == Some("Head")).unwrap();
        let body_node = asset.nodes.iter().position(|node| node.name.as_deref() == Some("body_lod0_mesh")).unwrap();
        let poses: Vec<(&str, Vec<Mat4>)> = vec![
            ("rest", asset.compute_node_world_matrices()),
            ("pose9", turn_worlds(&asset, 9)),
            ("neck", neck_clip_worlds(&asset)),
            ("forearm", named_clip_worlds(&asset, "Persona forearm check")),
        ];
        for (pose_name, worlds) in &poses {
            let head = skinned_positions(&asset, head_node, 0, worlds);
            let head_mesh = &asset.meshes[asset.nodes[head_node].mesh_index.unwrap()];
            let body = skinned_positions(&asset, body_node, 0, worlds);
            let head_tris = triangles(&head_mesh.primitives[0].indices, head.len());
            let body_tris = triangles(
                &asset.meshes[asset.nodes[body_node].mesh_index.unwrap()].primitives[0].indices,
                body.len(),
            );
            let mut sp = head.clone();
            sp.extend_from_slice(&body);
            let hc = head.len() as u32;
            let mut st = head_tris;
            st.extend(body_tris.iter().map(|[a, b, c]| [a + hc, b + hc, c + hc]));
            for (pi, primitive) in head_mesh.primitives.iter().enumerate().skip(1) {
                let pts = skinned_positions(&asset, head_node, pi, worlds);
                let base = sp.len() as u32;
                sp.extend_from_slice(&pts);
                st.extend(triangles(&primitive.indices, primitive.positions.len()).iter().map(|[a, b, c]| {
                    [a + base, b + base, c + base]
                }));
            }
            let surface = GarmentContactSurface::try_new(&sp, &st).unwrap();
            for (tier, budget) in [("hero", 68_005usize), ("near", 34_002), ("crowd", 17_001), ("impostor", 0)] {
                let strands = groom.strands_at_pose(&head, budget).unwrap();
                assert_eq!(strands.len(), budget.min(groom.curve_count()));
                let step = (strands.len().div_ceil(1000)).max(1);
                let measured: Vec<_> = strands.iter().step_by(step).collect();
                let mut points = 0_usize;
                let mut deep = 0_usize;
                let mut worst = f64::INFINITY;
                let mut root_max = 0.0_f64;
                let margin = 0.25_f64;
                let mut pushed = 0_usize;
                let mut worst_after = f64::INFINITY;
                let mut deep_after = 0_usize;
                for strand in &measured {
                    root_max = root_max.max(surface.closest_point(strand.root_pos).unwrap().distance_m * 1000.0);
                    for p in &strand.control_points {
                        points += 1;
                        let (s, _) = signed_side_mm(&surface, *p);
                        if s < -0.5 { deep += 1; }
                        worst = worst.min(s);
                        let (_, normal) = signed_side_mm(&surface, *p);
                        let corrected = if s < margin {
                            pushed += 1;
                            *p + normal * ((margin - s) as f32 / 1000.0)
                        } else { *p };
                        let (sa, _) = signed_side_mm(&surface, corrected);
                        if sa < -0.5 { deep_after += 1; }
                        worst_after = worst_after.min(sa);
                    }
                }
                eprintln!(
                    "G5_4_ACTUAL_BUDGET pose={} tier={} budget={} rendered={} measured_strands={} step={} points={} deep={} worst={:.4} root_max={:.4} | after pushed={} deep={} worst={:.4}",
                    pose_name, tier, budget, strands.len(), measured.len(), step, points, deep, worst, root_max, pushed, deep_after, worst_after
                );
            }
        }
    }


    #[test]
    fn mc_tina_hair_cloth_pair_proximity_rest_hero_sample() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-g6-1-matrix-round49");
        let glb_path = dir.join("Character.glb");
        let binding_path = dir.join("groom/Roots.pgbind");
        let curves_path = dir.join("groom/Curves.pgdraw");
        if !glb_path.is_file() || !binding_path.is_file() || !curves_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping round84 hair-cloth pair proxy: source/groom copies are absent"));
            return;
        }
        let bytes = fs::read(&glb_path).unwrap();
        let binding = fs::read(&binding_path).unwrap();
        let curves = fs::read(&curves_path).unwrap();
        let asset = load_glb_or_gltf_bytes(&bytes).unwrap();
        let groom = AuthoredGroom::from_bytes(&bytes, &binding, &curves).unwrap();
        let head = asset.meshes.iter().find(|mesh| mesh.name.as_deref() == Some("Head")).unwrap();
        let head_positions: Vec<Vec3> = head.primitives[0].positions.iter().map(|p| Vec3::from_array(*p)).collect();
        let mut cloth_positions = Vec::new();
        let mut cloth_triangles = Vec::new();
        for mesh in asset.meshes.iter().filter(|mesh| mesh.name.as_deref().is_some_and(|name| name.starts_with("Tina"))) {
            for primitive in &mesh.primitives {
                let base = cloth_positions.len() as u32;
                cloth_positions.extend(primitive.positions.iter().map(|p| Vec3::from_array(*p)));
                cloth_triangles.extend(triangles(&primitive.indices, primitive.positions.len()).iter().map(|[a, b, c]| [a + base, b + base, c + base]));
            }
        }
        let cloth = GarmentContactSurface::try_new(&cloth_positions, &cloth_triangles).unwrap();
        let strands = groom.strands_at_pose(&head_positions, 1000).unwrap();
        let mut points = 0_usize;
        let mut within_0p5 = 0_usize;
        let mut within_0p1 = 0_usize;
        let mut signed_deep = 0_usize;
        let mut min_mm = f64::INFINITY;
        for strand in &strands {
            for p in &strand.control_points {
                let closest = cloth.closest_point(*p).unwrap();
                let d_mm = closest.distance_m * 1000.0;
                points += 1;
                min_mm = min_mm.min(d_mm);
                if d_mm < 0.5 { within_0p5 += 1; }
                if d_mm < 0.1 { within_0p1 += 1; }
                if (*p - closest.point).dot(closest.normal) < 0.0 && d_mm > 0.0 { signed_deep += 1; }
            }
        }
        eprintln!("G5_4_HAIR_CLOTH_PAIR points={} within_0.5mm={} within_0.1mm={} nearest_mm={:.4} backside_of_cloth_normal={} cloth_tris={}", points, within_0p5, within_0p1, min_mm, signed_deep, cloth_triangles.len());
    }

}
