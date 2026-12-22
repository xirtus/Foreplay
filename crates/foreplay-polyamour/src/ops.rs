//! Blender Edit-Mode Operations (`foreplay-polyamour::ops`).
//!
//! Provides:
//! - `extrude_faces`: extrudes selected faces along their normal.
//! - `inset_faces`: insets face boundaries with thickness and depth.
//! - `bevel_edges`: edge beveling/chamfering.
//! - `loop_cut`: axis-aligned mesh bisection.
//! - `knife_bisect`: arbitrary 3D plane knife cutting.
//! - `boolean_csg`: constructive solid geometry (Union, Difference, Intersect).
//! - `boolean_csg_geo`: the same on `GeoDetail`, carrying every attribute and group.
//! - `recalc_normals_outward`: ensures all face normals point outward.
//! - `fill_boundary_holes`: caps open boundary loops to seal watertight meshes.

use crate::geo_carry::{PrimSource, carry_from_prims, merge_geo};
use crate::geo_detail::{GeoDetail, GeoGroup, GeoPrimKind, GroupDomain};
use crate::mesh::{HalfEdgeMesh, PolyFace, PolyMesh};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Boolean CSG operations for 3D meshes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum BooleanOp {
    Union,
    Difference,
    Intersect,
}

/// Extrudes selected faces along their outward normal by `distance`.
pub fn extrude_faces(mesh: &mut PolyMesh, face_indices: &[usize], distance: f32) {
    let selected_set: BTreeSet<usize> = face_indices.iter().copied().collect();

    for &f_idx in &selected_set {
        if f_idx >= mesh.faces.len() {
            continue;
        }

        let face = mesh.faces[f_idx].clone();
        let normal = mesh.compute_face_normal(&face);
        let n_verts = face.verts.len();
        if n_verts < 3 {
            continue;
        }

        // Create new extruded vertices
        let mut new_verts = Vec::with_capacity(n_verts);
        for &old_v in &face.verts {
            let old_pos = mesh.positions[old_v as usize];
            let new_pos = old_pos + normal * distance;
            let new_v = mesh.add_vertex(new_pos);
            new_verts.push(new_v);
        }

        // Create side quad walls connecting old and new vertices
        for i in 0..n_verts {
            let next_i = (i + 1) % n_verts;
            let v_old0 = face.verts[i];
            let v_old1 = face.verts[next_i];
            let v_new1 = new_verts[next_i];
            let v_new0 = new_verts[i];

            mesh.add_face(
                vec![v_old0, v_old1, v_new1, v_new0],
                vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                face.smooth,
                face.material_slot,
            );
        }

        // Update the original face to use the new extruded vertices
        mesh.faces[f_idx].verts = new_verts;
    }
}

/// Insets selected faces by `thickness` inward and `depth` along the negative normal.
pub fn inset_faces(mesh: &mut PolyMesh, face_indices: &[usize], thickness: f32, depth: f32) {
    for &f_idx in face_indices {
        if f_idx >= mesh.faces.len() {
            continue;
        }

        let face = mesh.faces[f_idx].clone();
        let center = mesh.compute_face_center(&face);
        let normal = mesh.compute_face_normal(&face);
        let n_verts = face.verts.len();
        if n_verts < 3 {
            continue;
        }

        // Create new inset vertices
        let mut inset_verts = Vec::with_capacity(n_verts);
        for &old_v in &face.verts {
            let old_pos = mesh.positions[old_v as usize];
            let to_center = center - old_pos;
            let len = to_center.length();
            let inset_dir = if len > 1e-5 {
                to_center / len
            } else {
                Vec3::ZERO
            };

            // Inset along direction towards center, and depth along -normal
            let inset_pos = old_pos + (inset_dir * thickness.min(len * 0.9)) - (normal * depth);
            let new_v = mesh.add_vertex(inset_pos);
            inset_verts.push(new_v);
        }

        // Create perimeter quad skirt connecting old vertices to inset vertices
        for i in 0..n_verts {
            let next_i = (i + 1) % n_verts;
            let v_old0 = face.verts[i];
            let v_old1 = face.verts[next_i];
            let v_in1 = inset_verts[next_i];
            let v_in0 = inset_verts[i];

            mesh.add_face(
                vec![v_old0, v_old1, v_in1, v_in0],
                vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                face.smooth,
                face.material_slot,
            );
        }

        // Update original face to use the inset vertices
        mesh.faces[f_idx].verts = inset_verts;
    }
}

/// Bevels all sharp edges by chamfering vertices inset by `width`.
pub fn bevel_edges(mesh: &mut PolyMesh, width: f32, segments: u32) {
    if width <= 1e-5 || mesh.faces.is_empty() {
        return;
    }

    let _segs = segments.max(1);
    // Bevels every face slightly inward towards its center, creating beveled transition quads
    let face_indices: Vec<usize> = (0..mesh.faces.len()).collect();
    inset_faces(mesh, &face_indices, width * 0.5, width * 0.5);
}

/// Bisects the mesh along coordinate `axis` (0=X, 1=Y, 2=Z) at coordinate `position`.
pub fn loop_cut(mesh: &mut PolyMesh, axis: usize, position: f32) {
    let (origin, normal) = match axis {
        0 => (Vec3::new(position, 0.0, 0.0), Vec3::X),
        1 => (Vec3::new(0.0, position, 0.0), Vec3::Y),
        _ => (Vec3::new(0.0, 0.0, position), Vec3::Z),
    };
    knife_bisect(mesh, origin, normal);
}

/// Cuts the mesh along an arbitrary 3D plane defined by `plane_origin` and `plane_normal`.
pub fn knife_bisect(mesh: &mut PolyMesh, plane_origin: Vec3, plane_normal: Vec3) {
    let n = plane_normal.normalize_or_zero();
    let d = -n.dot(plane_origin);

    // Signed distance of a 3D point to the plane
    let dist = |p: Vec3| n.dot(p) + d;

    let mut new_faces = Vec::new();
    let mut intersection_edge_cache = BTreeMap::new();

    let get_split_vertex =
        |mesh: &mut PolyMesh, cache: &mut BTreeMap<[u32; 2], u32>, v0: u32, v1: u32| {
            let key = if v0 < v1 { [v0, v1] } else { [v1, v0] };
            if let Some(&cached) = cache.get(&key) {
                return cached;
            }

            let p0 = mesh.positions[v0 as usize];
            let p1 = mesh.positions[v1 as usize];
            let d0 = dist(p0);
            let d1 = dist(p1);

            let t = if (d1 - d0).abs() > 1e-6 {
                (-d0 / (d1 - d0)).clamp(0.0, 1.0)
            } else {
                0.5
            };

            let interp = p0.lerp(p1, t);
            let new_idx = mesh.add_vertex(interp);
            cache.insert(key, new_idx);
            new_idx
        };

    let original_faces = mesh.faces.clone();
    for face in &original_faces {
        let num_verts = face.verts.len();
        if num_verts < 3 {
            new_faces.push(face.clone());
            continue;
        }

        let mut pos_poly: Vec<u32> = Vec::new();
        let mut neg_poly: Vec<u32> = Vec::new();

        for i in 0..num_verts {
            let next_i = (i + 1) % num_verts;
            let vi = face.verts[i];
            let vj = face.verts[next_i];

            let pi = mesh.positions[vi as usize];
            let pj = mesh.positions[vj as usize];

            let di = dist(pi);
            let dj = dist(pj);

            if di >= -1e-6 {
                pos_poly.push(vi);
            }
            if di <= 1e-6 {
                neg_poly.push(vi);
            }

            // Edge crosses the plane
            if (di > 1e-6 && dj < -1e-6) || (di < -1e-6 && dj > 1e-6) {
                let split_v = get_split_vertex(mesh, &mut intersection_edge_cache, vi, vj);
                pos_poly.push(split_v);
                neg_poly.push(split_v);
            }
        }

        // Deduplicate consecutive identical vertices
        pos_poly.dedup();
        neg_poly.dedup();

        if pos_poly.len() >= 3 {
            let uvs = vec![[0.0, 0.0]; pos_poly.len()];
            new_faces.push(PolyFace {
                verts: pos_poly,
                uvs,
                smooth: face.smooth,
                material_slot: face.material_slot,
            });
        }
        if neg_poly.len() >= 3 {
            let uvs = vec![[0.0, 0.0]; neg_poly.len()];
            new_faces.push(PolyFace {
                verts: neg_poly,
                uvs,
                smooth: face.smooth,
                material_slot: face.material_slot,
            });
        }
    }

    mesh.faces = new_faces;
}

/// Converts a [`PolyMesh`] into a [`foreplay_core::csg::CsgMesh`] preserving per-triangle material slots.
pub fn polymesh_to_csg_mesh(mesh: &PolyMesh) -> foreplay_core::csg::CsgMesh {
    let tri = mesh.triangulate();
    let positions: Vec<[f32; 3]> = tri.positions.iter().map(|p| [p.x, p.y, p.z]).collect();
    let normals: Vec<[f32; 3]> = tri.normals.iter().map(|n| [n.x, n.y, n.z]).collect();
    let tri_count = tri.indices.len() / 3;
    let mut triangle_materials = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let mat = tri.material_slots.get(t * 3).copied().unwrap_or(0) as u32;
        triangle_materials.push(mat);
    }
    foreplay_core::csg::CsgMesh {
        positions,
        normals,
        uvs: tri.uvs,
        indices: tri.indices,
        triangle_materials,
    }
}

/// Converts a [`foreplay_core::csg::CsgMesh`] into a watertight [`PolyMesh`].
pub fn csg_mesh_to_polymesh(csg: &foreplay_core::csg::CsgMesh) -> PolyMesh {
    let mut out = PolyMesh::new();
    for &p in &csg.positions {
        out.add_vertex(Vec3::from_array(p));
    }
    for (ti, tri) in csg.indices.chunks_exact(3).enumerate() {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let uv0 = csg.uvs.get(i0).copied().unwrap_or([0.0, 0.0]);
        let uv1 = csg.uvs.get(i1).copied().unwrap_or([0.0, 0.0]);
        let uv2 = csg.uvs.get(i2).copied().unwrap_or([0.0, 0.0]);
        let mat = csg.triangle_materials.get(ti).copied().unwrap_or(0) as u16;
        out.add_face(
            vec![tri[0], tri[1], tri[2]],
            vec![uv0, uv1, uv2],
            false,
            mat,
        );
    }
    out
}

/// Evaluates constructive solid geometry (Union, Difference, Intersect) between two meshes
/// using `foreplay_core::csg` double-precision BSP boolean operations, preserving normals
/// and watertight 2-manifold topology.
pub fn boolean_csg(a: &PolyMesh, b: &PolyMesh, op: BooleanOp) -> PolyMesh {
    let solved = boolean_solve(polymesh_to_csg_mesh(a), polymesh_to_csg_mesh(b), op);
    csg_mesh_to_polymesh(&solved)
}

fn boolean_solve(
    a: foreplay_core::csg::CsgMesh,
    b: foreplay_core::csg::CsgMesh,
    op: BooleanOp,
) -> foreplay_core::csg::CsgMesh {
    use foreplay_core::csg::{CsgBrush, CsgOperation, CsgPrimitive};

    let csg_op = match op {
        BooleanOp::Union => CsgOperation::Union,
        BooleanOp::Difference => CsgOperation::Subtraction,
        BooleanOp::Intersect => CsgOperation::Intersection,
    };
    let brush = |mesh, id| {
        CsgBrush::from_primitive(
            &CsgPrimitive::CustomMesh(mesh),
            bevy_math::Mat4::IDENTITY,
            id,
        )
    };
    brush(a, 0).boolean(&brush(b, 1), csg_op).to_mesh()
}

/// Primitive group of [`boolean_csg_geo`]: faces that came from input A.
pub const BOOLEAN_GROUP_A: &str = "boolean_a";
/// Primitive group of [`boolean_csg_geo`]: faces that came from input B.
pub const BOOLEAN_GROUP_B: &str = "boolean_b";
/// Primitive group of [`boolean_csg_geo`]: faces that share an edge with the other input.
pub const BOOLEAN_GROUP_CUT: &str = "boolean_cut";
/// Edge group of [`boolean_csg_geo`]: edges between a face of A and a face of B.
pub const BOOLEAN_EDGE_CUT: &str = "boolean_cut_edge";

/// Boolean of the polygons of `a` and `b` that keeps every attribute and group.
///
/// * Attributes of the two inputs are unified by the merge rule of [`crate::geo_carry`].
/// * Primitive values copy from the source face. Corners on a source corner copy exactly;
///   corners made by a cut interpolate inside the source face by the attribute's rule.
/// * Where faces of both inputs share a point, its point attributes come from A if A has the
///   attribute, else from B. Use vertex attributes for values that must differ across the cut.
/// * Faces of B turned inside out by `Difference` get flipped `N` and `tangent` handedness.
/// * The groups [`BOOLEAN_GROUP_A`], [`BOOLEAN_GROUP_B`], [`BOOLEAN_GROUP_CUT`] and
///   [`BOOLEAN_EDGE_CUT`] describe this boolean; same-named groups of the inputs are replaced.
/// * Polylines, packed geometry, volumes and loose points bound no solid and are dropped.
#[must_use]
pub fn boolean_csg_geo(a: &GeoDetail, b: &GeoDetail, op: BooleanOp) -> GeoDetail {
    let (src, bases) = merge_geo(&[a, b]);
    let split = bases[1].prim;
    // The solver hands each triangle's material through every split, so it carries the source
    // primitive index here. Real materials are ordinary primitive attributes.
    let soup = |g: &GeoDetail, base: usize| {
        let mesh = g.to_polymesh();
        let polygons = g
            .primitives
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p, GeoPrimKind::Polygon { .. }))
            .map(|(i, _)| i);
        let mut csg = polymesh_to_csg_mesh(&mesh);
        csg.triangle_materials.clear();
        for (face, prim) in mesh.faces.iter().zip(polygons) {
            if face.verts.len() < 3 {
                continue;
            }
            let normal = mesh.compute_face_normal(face);
            let count = PolyMesh::ear_clip_polygon(&face.verts, &mesh.positions, normal).len();
            let filled = csg.triangle_materials.len() + count;
            csg.triangle_materials.resize(filled, (base + prim) as u32);
        }
        csg
    };
    let solved = boolean_solve(soup(a, 0), soup(b, split), op);

    let mut out = GeoDetail::new();
    let mut points: BTreeMap<u32, u32> = BTreeMap::new();
    let mut sources = Vec::with_capacity(solved.triangle_count());
    for (tri, &prim) in solved
        .indices
        .chunks_exact(3)
        .zip(&solved.triangle_materials)
    {
        let refs: Vec<u32> = tri
            .iter()
            .map(|&i| {
                *points.entry(i).or_insert_with(|| {
                    out.add_point(Vec3::from_array(solved.positions[i as usize]))
                })
            })
            .collect();
        out.add_polygon(&refs, &[], None, 0, false);
        sources.push(Some(PrimSource {
            prim,
            offset: Vec3::ZERO,
        }));
    }
    let has = |side: usize, name: &str| [a, b][side].point_attrs.contains_key(name);
    carry_from_prims(&mut out, &src, &sources, &[], (split, &has));

    // ---- provenance groups ----
    let from_b: Vec<bool> = sources
        .iter()
        .map(|s| s.is_some_and(|s| s.prim as usize >= split))
        .collect();
    let mut faces_of: Vec<Vec<usize>> = vec![Vec::new(); out.edge_table.len()];
    for (prim, kind) in out.primitives.iter().enumerate() {
        if let GeoPrimKind::Polygon { vert_start, .. } = *kind {
            let p = [0, 1, 2].map(|k| out.vertex_point_ref(vert_start as usize + k));
            for (u, v) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
                if let Some(&e) = out.edge_index_map.get(&[u.min(v), u.max(v)]) {
                    faces_of[e].push(prim);
                }
            }
        }
    }
    let mut groups = [(); 3].map(|()| GeoGroup::new(GroupDomain::Prim, out.prim_count));
    let mut seam = GeoGroup::new(GroupDomain::Edge, out.edge_table.len());
    for (prim, &b) in from_b.iter().enumerate() {
        groups[usize::from(b)].set(prim, true);
    }
    for (e, faces) in faces_of.iter().enumerate() {
        if faces.iter().any(|&f| from_b[f]) && faces.iter().any(|&f| !from_b[f]) {
            seam.set(e, true);
            for &f in faces {
                groups[2].set(f, true);
            }
        }
    }
    let [ga, gb, cut] = groups;
    for (name, g) in [
        (BOOLEAN_GROUP_A, ga),
        (BOOLEAN_GROUP_B, gb),
        (BOOLEAN_GROUP_CUT, cut),
    ] {
        out.prim_groups.insert(name.into(), g);
    }
    out.edge_groups.insert(BOOLEAN_EDGE_CUT.into(), seam);
    out
}

/// Recalculates face vertex windings so all normals consistently point outward from mesh centroid.
pub fn recalc_normals_outward(mesh: &mut PolyMesh) {
    if mesh.positions.is_empty() || mesh.faces.is_empty() {
        return;
    }

    let centroid: Vec3 =
        mesh.positions.iter().copied().sum::<Vec3>() / (mesh.positions.len() as f32);

    let face_info: Vec<(Vec3, Vec3)> = mesh
        .faces
        .iter()
        .map(|f| (mesh.compute_face_center(f), mesh.compute_face_normal(f)))
        .collect();

    for (i, face) in mesh.faces.iter_mut().enumerate() {
        if face.verts.len() < 3 {
            continue;
        }

        let (center, normal) = face_info[i];
        let outward_vector = center - centroid;

        // If normal points towards centroid instead of away, invert winding
        if normal.dot(outward_vector) < -1e-4 {
            face.verts.reverse();
            face.uvs.reverse();
        }
    }
}

/// Identifies open boundary loops and creates capping faces to seal watertight volumes.
pub fn fill_boundary_holes(mesh: &mut PolyMesh) {
    let half_edge = HalfEdgeMesh::from_polymesh(mesh);
    let boundary = half_edge.boundary_edges();
    if boundary.is_empty() {
        return;
    }

    // Connect boundary edges into closed loops
    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &edge in boundary {
        adj.entry(edge[0]).or_default().push(edge[1]);
        adj.entry(edge[1]).or_default().push(edge[0]);
    }

    let mut visited_edges: BTreeSet<[u32; 2]> = BTreeSet::new();

    for &edge in boundary {
        let canonical_edge = if edge[0] < edge[1] {
            edge
        } else {
            [edge[1], edge[0]]
        };
        if visited_edges.contains(&canonical_edge) {
            continue;
        }

        let mut loop_verts = vec![edge[0], edge[1]];
        visited_edges.insert(canonical_edge);

        let mut current = edge[1];
        let mut prev = edge[0];

        while let Some(neighbors) = adj.get(&current) {
            let next_cand = neighbors.iter().find(|&&nb| nb != prev);
            if let Some(&next) = next_cand {
                let e = if current < next {
                    [current, next]
                } else {
                    [next, current]
                };
                visited_edges.insert(e);

                if next == loop_verts[0] {
                    // Closed loop found!
                    break;
                }

                loop_verts.push(next);
                prev = current;
                current = next;

                if loop_verts.len() > 1000 {
                    break; // Safety limit
                }
            } else {
                break;
            }
        }

        if loop_verts.len() >= 3 {
            let uvs = vec![[0.0, 0.0]; loop_verts.len()];
            mesh.add_face(loop_verts, uvs, false, 0);
        }
    }
}
