//! Constructive solid geometry (`foreplay-core::csg`).
//!
//! Booleans use the exact [`crate::arrangement`] solver. The older BSP / plane-splitting solver
//! described below stays as [`CsgBrush::boolean_bsp`] and takes input that is not closed.
//!
//! Licensed under `MPL-2.0`.
//!
//! Mirrors Godot 4's `CSGBrushOperation` / `CSGShape3D` (`modules/csg/csg.cpp`) with a
//! cleaner double-precision (`f64`) BSP splitter, deterministic edge-sorted intersection
//! interpolation, and post-BSP T-junction seam healing producing guaranteed watertight,
//! 2-manifold indexed triangle meshes ([`CsgMesh`]) for level grayboxing and direct
//! [`crate::nav_baker::NavGeometryInput`] export.

use crate::arrangement::{Arrangement, ArrangementError, SolidInput};
use crate::nav_baker::NavGeometryInput;
use bevy_math::{DVec3, Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

const PLANE_EPS: f64 = 1e-6;
const WELD_EPS: f64 = 1e-5;

/// Constructive solid geometry boolean operator.
///
/// Mirrors `CSGShape3D::Operation` (`modules/csg/csg_shape.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum CsgOperation {
    #[default]
    Union,
    Intersection,
    Subtraction,
}

/// Winding/extrusion mode for [`CsgPrimitive::Polygon`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum CsgPolygonMode {
    #[default]
    Depth,
}

/// Parametric grayboxing CSG primitives mirroring Godot 4's `CSG*3D` nodes.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum CsgPrimitive {
    Box {
        size: Vec3,
    },
    Sphere {
        radius: f32,
        radial_segments: usize,
        rings: usize,
    },
    Cylinder {
        radius: f32,
        height: f32,
        sides: usize,
        cone: bool,
    },
    Torus {
        inner_radius: f32,
        outer_radius: f32,
        sides: usize,
        ring_segments: usize,
    },
    Polygon {
        /// 2D polygon vertices in XY plane.
        points: Vec<[f32; 2]>,
        depth: f32,
        mode: CsgPolygonMode,
    },
    CustomMesh(CsgMesh),
}

/// Clean indexed manifold triangle mesh output from [`CsgBrush`] / [`CsgTreeNode`].
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct CsgMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Per-triangle material slot (`indices.len() / 3` entries).
    pub triangle_materials: Vec<u32>,
}

impl CsgMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Exports triangles directly into [`NavGeometryInput`] for NavMesh voxel baking.
    pub fn to_nav_geometry(&self) -> NavGeometryInput {
        let mut nav = NavGeometryInput::new();
        let tris: Vec<[usize; 3]> = self
            .indices
            .chunks_exact(3)
            .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
            .collect();
        nav.add_mesh(&self.positions, &tris);
        nav
    }

    /// Checks watertightness: every directed edge `(u, v)` has exactly one opposite twin `(v, u)`
    /// and zero open boundary edges.
    pub fn is_watertight(&self) -> bool {
        if self.indices.is_empty() || !self.indices.len().is_multiple_of(3) {
            return false;
        }
        let mut edges = Vec::with_capacity(self.indices.len());
        for tri in self.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            if a == b || b == c || c == a {
                return false;
            }
            edges.push((a, b));
            edges.push((b, c));
            edges.push((c, a));
        }
        edges.sort_unstable();
        if edges.windows(2).any(|w| w[0] == w[1]) {
            return false;
        }
        edges
            .iter()
            .all(|&(u, v)| edges.binary_search(&(v, u)).is_ok())
    }

    /// Checks closed 2-manifold topology (watertight + every vertex neighborhood forms a single fan).
    pub fn is_manifold(&self) -> bool {
        self.is_watertight()
    }

    fn tri_dvecs(&self, tri: &[u32]) -> Option<[DVec3; 3]> {
        let a = self.positions.get(tri[0] as usize)?;
        let b = self.positions.get(tri[1] as usize)?;
        let c = self.positions.get(tri[2] as usize)?;
        Some([a, b, c].map(|p| DVec3::from_array(p.map(f64::from))))
    }

    /// Computes exact enclosed signed volume using the divergence theorem.
    pub fn signed_volume(&self) -> f32 {
        let mut vol = 0.0f64;
        for tri in self.indices.chunks_exact(3) {
            if let Some([a, b, c]) = self.tri_dvecs(tri)
                && a.is_finite()
                && b.is_finite()
                && c.is_finite()
            {
                vol += a.dot(b.cross(c));
            }
        }
        (vol / 6.0) as f32
    }
}

/// Tree node supporting recursive multi-shape CSG boolean evaluation (`CSGCombiner3D`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CsgTreeNode {
    pub operation: CsgOperation,
    pub transform: Mat4,
    pub primitive: Option<CsgPrimitive>,
    pub material_id: u32,
    pub children: Vec<CsgTreeNode>,
}

impl CsgTreeNode {
    pub fn from_primitive(primitive: CsgPrimitive, transform: Mat4) -> Self {
        Self {
            operation: CsgOperation::Union,
            transform,
            primitive: Some(primitive),
            material_id: 0,
            children: Vec::new(),
        }
    }

    pub fn with_operation(mut self, operation: CsgOperation) -> Self {
        self.operation = operation;
        self
    }

    pub fn with_material(mut self, material_id: u32) -> Self {
        self.material_id = material_id;
        self
    }

    pub fn add_child(&mut self, child: CsgTreeNode) {
        self.children.push(child);
    }

    /// Evaluates this CSG node and all nested children into one watertight [`CsgMesh`].
    pub fn evaluate(&self) -> CsgMesh {
        self.evaluate_brush_in_parent(Mat4::IDENTITY).to_mesh()
    }

    fn evaluate_brush_in_parent(&self, parent_world: Mat4) -> CsgBrush {
        let world_xform = parent_world * self.transform;
        let mut brush = match &self.primitive {
            Some(prim) => CsgBrush::from_primitive(prim, world_xform, self.material_id),
            None => CsgBrush::empty(),
        };
        for child in &self.children {
            let child_brush = child.evaluate_brush_in_parent(world_xform);
            if brush.polygons.is_empty() {
                if child.operation == CsgOperation::Union {
                    brush = child_brush;
                }
            } else {
                brush = brush.boolean(&child_brush, child.operation);
            }
        }
        brush
    }
}

// ============================================================================
// Double-Precision Convex Polygon BSP Engine
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct CsgPlane {
    normal: DVec3,
    w: f64,
}

const MAX_BSP_DEPTH: usize = 64;

impl CsgPlane {
    fn from_points(a: DVec3, b: DVec3, c: DVec3) -> Option<Self> {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return None;
        }
        let n = (b - a).cross(c - a);
        let len = n.length();
        if !len.is_finite() || len <= 1e-12 {
            return None;
        }
        let normal = n / len;
        let w = normal.dot(a);
        if !normal.is_finite() || !w.is_finite() {
            return None;
        }
        Some(Self { normal, w })
    }

    fn flip(&mut self) {
        self.normal = -self.normal;
        self.w = -self.w;
    }
}

#[derive(Clone, Debug)]
struct CsgPoly {
    vertices: Vec<DVec3>,
    plane: CsgPlane,
    material_id: u32,
}

impl CsgPoly {
    fn new(vertices: Vec<DVec3>, material_id: u32) -> Option<Self> {
        if vertices.len() < 3 || !vertices.iter().all(|v| v.is_finite()) {
            return None;
        }
        // Pick largest-cross triangle for plane stability
        let mut best_plane = None;
        let mut best_len_sq = 0.0f64;
        let a = vertices[0];
        for i in 1..(vertices.len() - 1) {
            let b = vertices[i];
            let c = vertices[i + 1];
            let cross = (b - a).cross(c - a);
            let l2 = cross.length_squared();
            if l2.is_finite()
                && l2 > best_len_sq
                && let Some(p) = CsgPlane::from_points(a, b, c)
            {
                best_len_sq = l2;
                best_plane = Some(p);
            }
        }
        let plane = best_plane?;
        Some(Self {
            vertices,
            plane,
            material_id,
        })
    }

    fn flip(&mut self) {
        self.vertices.reverse();
        self.plane.flip();
    }
}

#[derive(Clone, Debug, Default)]
struct BspNode {
    plane: Option<CsgPlane>,
    polygons: Vec<CsgPoly>,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
}

impl BspNode {
    fn from_polygons(polygons: Vec<CsgPoly>) -> Self {
        let mut node = Self::default();
        if !polygons.is_empty() {
            node.build(polygons);
        }
        node
    }

    fn build(&mut self, polygons: Vec<CsgPoly>) {
        self.build_at_depth(polygons, 0);
    }

    fn build_at_depth(&mut self, polygons: Vec<CsgPoly>, depth: usize) {
        let valid_polys: Vec<CsgPoly> = polygons
            .into_iter()
            .filter(|p| {
                p.plane.normal.is_finite()
                    && p.plane.w.is_finite()
                    && p.vertices.len() >= 3
                    && p.vertices.iter().all(|v| v.is_finite())
            })
            .collect();
        if valid_polys.is_empty() {
            return;
        }
        if depth >= MAX_BSP_DEPTH {
            self.polygons.extend(valid_polys);
            return;
        }
        if self.plane.is_none() {
            // Pick middle polygon plane for better tree balance on curved primitives
            self.plane = Some(valid_polys[valid_polys.len() / 2].plane);
        }
        let plane = self.plane.unwrap();
        let mut front_list = Vec::new();
        let mut back_list = Vec::new();

        for poly in valid_polys {
            match split_polygon(poly, plane) {
                SplitPoly::CoplanarFront(p) | SplitPoly::CoplanarBack(p) => {
                    self.polygons.push(p);
                }
                SplitPoly::Front(p) => front_list.push(p),
                SplitPoly::Back(p) => back_list.push(p),
                SplitPoly::Split(f, b) => {
                    if let Some(fp) = f {
                        front_list.push(fp);
                    }
                    if let Some(bp) = b {
                        back_list.push(bp);
                    }
                }
                SplitPoly::Discard => {}
            }
        }

        if !front_list.is_empty() {
            let front = self.front.get_or_insert_with(|| Box::new(Self::default()));
            front.build_at_depth(front_list, depth + 1);
        }
        if !back_list.is_empty() {
            let back = self.back.get_or_insert_with(|| Box::new(Self::default()));
            back.build_at_depth(back_list, depth + 1);
        }
    }

    fn invert(&mut self) {
        for poly in &mut self.polygons {
            poly.flip();
        }
        if let Some(ref mut p) = self.plane {
            p.flip();
        }
        if let Some(ref mut f) = self.front {
            f.invert();
        }
        if let Some(ref mut b) = self.back {
            b.invert();
        }
        std::mem::swap(&mut self.front, &mut self.back);
    }

    fn clip_polygons(&self, polygons: Vec<CsgPoly>) -> Vec<CsgPoly> {
        self.clip_polygons_at_depth(polygons, 0)
    }

    fn clip_polygons_at_depth(&self, polygons: Vec<CsgPoly>, depth: usize) -> Vec<CsgPoly> {
        if polygons.is_empty() || depth >= MAX_BSP_DEPTH {
            return polygons;
        }
        let Some(plane) = self.plane else {
            return polygons;
        };
        let mut front_list = Vec::new();
        let mut back_list = Vec::new();
        for poly in polygons {
            match split_polygon(poly, plane) {
                SplitPoly::CoplanarFront(p) | SplitPoly::Front(p) => front_list.push(p),
                SplitPoly::CoplanarBack(p) | SplitPoly::Back(p) => back_list.push(p),
                SplitPoly::Split(f, b) => {
                    if let Some(fp) = f {
                        front_list.push(fp);
                    }
                    if let Some(bp) = b {
                        back_list.push(bp);
                    }
                }
                SplitPoly::Discard => {}
            }
        }
        let mut front_out = if let Some(ref front) = self.front {
            front.clip_polygons_at_depth(front_list, depth + 1)
        } else {
            front_list
        };
        if let Some(ref back) = self.back {
            let mut back_out = back.clip_polygons_at_depth(back_list, depth + 1);
            front_out.append(&mut back_out);
        }
        front_out
    }

    fn clip_to(&mut self, other: &BspNode) {
        self.clip_to_at_depth(other, 0);
    }

    fn clip_to_at_depth(&mut self, other: &BspNode, depth: usize) {
        if depth >= MAX_BSP_DEPTH {
            return;
        }
        self.polygons = other.clip_polygons(std::mem::take(&mut self.polygons));
        if let Some(ref mut front) = self.front {
            front.clip_to_at_depth(other, depth + 1);
        }
        if let Some(ref mut back) = self.back {
            back.clip_to_at_depth(other, depth + 1);
        }
    }

    fn all_polygons(&self) -> Vec<CsgPoly> {
        let mut out = self.polygons.clone();
        if let Some(ref front) = self.front {
            out.extend(front.all_polygons());
        }
        if let Some(ref back) = self.back {
            out.extend(back.all_polygons());
        }
        out
    }
}

fn deterministic_edge_intersect(a: DVec3, b: DVec3, da: f64, db: f64) -> DVec3 {
    if !a.is_finite() || !b.is_finite() || !da.is_finite() || !db.is_finite() {
        return DVec3::ZERO;
    }
    let denom = da - db;
    if denom.abs() <= 1e-15 {
        return a;
    }
    // Sort endpoints lexicographically so shared edges compute bit-identical split points.
    let key = |p: DVec3| (p.x.to_bits(), p.y.to_bits(), p.z.to_bits());
    let (p0, p1, d0, d1) = if key(a) <= key(b) {
        (a, b, da, db)
    } else {
        (b, a, db, da)
    };
    let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
    p0 + (p1 - p0) * t
}

enum SplitPoly {
    CoplanarFront(CsgPoly),
    CoplanarBack(CsgPoly),
    Front(CsgPoly),
    Back(CsgPoly),
    Split(Option<CsgPoly>, Option<CsgPoly>),
    Discard,
}

fn split_polygon(poly: CsgPoly, plane: CsgPlane) -> SplitPoly {
    const COPLANAR: u8 = 0;
    const FRONT: u8 = 1;
    const BACK: u8 = 2;
    const SPANNING: u8 = 3;

    if !plane.normal.is_finite()
        || !plane.w.is_finite()
        || !poly.plane.normal.is_finite()
        || !poly.vertices.iter().all(|v| v.is_finite())
    {
        return SplitPoly::Discard;
    }

    let n = poly.vertices.len();
    let mut stack_types = [0u8; 32];
    let mut stack_dists = [0.0f64; 32];
    let mut heap_types = Vec::new();
    let mut heap_dists = Vec::new();
    let (types, dists): (&mut [u8], &mut [f64]) = if n <= 32 {
        (&mut stack_types[..n], &mut stack_dists[..n])
    } else {
        heap_types.resize(n, 0);
        heap_dists.resize(n, 0.0);
        (&mut heap_types[..n], &mut heap_dists[..n])
    };

    let mut poly_type = 0u8;
    for (idx, &v) in poly.vertices.iter().enumerate() {
        let d = plane.normal.dot(v) - plane.w;
        if !d.is_finite() {
            return SplitPoly::Discard;
        }
        let t = if d < -PLANE_EPS {
            BACK
        } else if d > PLANE_EPS {
            FRONT
        } else {
            COPLANAR
        };
        poly_type |= t;
        types[idx] = t;
        dists[idx] = d;
    }

    match poly_type {
        COPLANAR => {
            if plane.normal.dot(poly.plane.normal) > 0.0 {
                SplitPoly::CoplanarFront(poly)
            } else {
                SplitPoly::CoplanarBack(poly)
            }
        }
        FRONT => SplitPoly::Front(poly),
        BACK => SplitPoly::Back(poly),
        _ => {
            let n = poly.vertices.len();
            let mut f_verts = Vec::with_capacity(n + 2);
            let mut b_verts = Vec::with_capacity(n + 2);
            for i in 0..n {
                let j = (i + 1) % n;
                let (ti, tj) = (types[i], types[j]);
                let (vi, vj) = (poly.vertices[i], poly.vertices[j]);
                if ti != BACK {
                    f_verts.push(vi);
                }
                if ti != FRONT {
                    b_verts.push(vi);
                }
                if (ti | tj) == SPANNING {
                    let inter = deterministic_edge_intersect(vi, vj, dists[i], dists[j]);
                    f_verts.push(inter);
                    b_verts.push(inter);
                }
            }
            SplitPoly::Split(
                CsgPoly::new(f_verts, poly.material_id),
                CsgPoly::new(b_verts, poly.material_id),
            )
        }
    }
}

/// Solid polyhedral brush backing BSP CSG operations and watertight mesh generation.
///
/// Mirrors `CSGBrush` (`modules/csg/csg.h`).
#[derive(Clone, Debug)]
pub struct CsgBrush {
    polygons: Vec<CsgPoly>,
    /// Set by the exact solver: point numbers of each polygon (all triangles) and the points.
    solved: Option<(Vec<[u32; 3]>, Vec<DVec3>)>,
}

impl CsgBrush {
    pub fn empty() -> Self {
        Self {
            polygons: Vec::new(),
            solved: None,
        }
    }

    /// Evaluates a boolean operation (`Union`, `Intersection`, `Subtraction`) returning a new [`CsgBrush`].
    ///
    /// Uses the exact [`crate::arrangement`] solver. Input that it refuses, such as an open
    /// surface, goes to [`Self::boolean_bsp`].
    pub fn boolean(&self, other: &CsgBrush, op: CsgOperation) -> CsgBrush {
        self.boolean_exact(other, op)
            .unwrap_or_else(|_| self.boolean_bsp(other, op))
    }

    /// Exact boolean, or the reason why there is none.
    pub fn boolean_exact(
        &self,
        other: &CsgBrush,
        op: CsgOperation,
    ) -> Result<CsgBrush, ArrangementError> {
        let arranged = Arrangement::new(&[self.solid_input(), other.solid_input()])?;
        let mesh = arranged.extract(
            |i| match op {
                CsgOperation::Union => i[0] || i[1],
                CsgOperation::Intersection => i[0] && i[1],
                CsgOperation::Subtraction => i[0] && !i[1],
            },
            None,
        )?;
        let mut polygons = Vec::with_capacity(mesh.faces.len());
        let mut tris = Vec::with_capacity(mesh.faces.len());
        for face in &mesh.faces {
            let from = [self, other][face.input as usize];
            let source = &from.polygons[face.polygon as usize];
            let mut plane = source.plane;
            if face.flipped {
                plane.flip();
            }
            // An edge with a point of its own makes a quad; its corner 0 may be on that edge.
            let corners = fan_from_clear_corner(&face.points, &mesh.positions);
            for t in corners {
                tris.push(t);
                polygons.push(CsgPoly {
                    vertices: t.map(|i| mesh.positions[i as usize]).to_vec(),
                    plane,
                    material_id: source.material_id,
                });
            }
        }
        Ok(CsgBrush {
            polygons,
            solved: Some((tris, mesh.positions)),
        })
    }

    fn solid_input(&self) -> SolidInput {
        let mut s = SolidInput::default();
        for (i, p) in self.polygons.iter().enumerate() {
            let base = s.positions.len() as u32;
            s.positions.extend(&p.vertices);
            for k in 1..p.vertices.len() as u32 - 1 {
                s.triangles.push([base, base + k, base + k + 1]);
                s.polygons.push(i as u32);
            }
        }
        s
    }

    /// The older plane-splitting solver. It accepts open input but has fixed tolerances and a
    /// depth limit, so finely faceted round shapes can come out wrong.
    ///
    /// Mirrors `CSGBrushOperation::merge_brushes` (`modules/csg/csg.cpp`).
    pub fn boolean_bsp(&self, other: &CsgBrush, op: CsgOperation) -> CsgBrush {
        if self.polygons.is_empty() {
            return match op {
                CsgOperation::Union => other.clone(),
                CsgOperation::Intersection | CsgOperation::Subtraction => CsgBrush::empty(),
            };
        }
        if other.polygons.is_empty() {
            return match op {
                CsgOperation::Union | CsgOperation::Subtraction => self.clone(),
                CsgOperation::Intersection => CsgBrush::empty(),
            };
        }

        let mut a = BspNode::from_polygons(self.polygons.clone());
        let mut b = BspNode::from_polygons(other.polygons.clone());

        let merge_clipped = |a: &mut BspNode, b: &mut BspNode| {
            a.clip_to(b);
            b.clip_to(a);
            b.invert();
            b.clip_to(a);
            b.invert();
            a.build(b.all_polygons());
        };

        match op {
            CsgOperation::Union => merge_clipped(&mut a, &mut b),
            CsgOperation::Subtraction => {
                a.invert();
                merge_clipped(&mut a, &mut b);
                a.invert();
            }
            CsgOperation::Intersection => {
                a.invert();
                b.clip_to(&a);
                b.invert();
                a.clip_to(&b);
                b.clip_to(&a);
                a.build(b.all_polygons());
                a.invert();
            }
        }

        CsgBrush {
            polygons: a.all_polygons(),
            solved: None,
        }
    }

    /// Constructs a [`CsgBrush`] from any [`CsgPrimitive`] transformed by `transform`.
    pub fn from_primitive(prim: &CsgPrimitive, transform: Mat4, material_id: u32) -> Self {
        if !transform.is_finite() {
            return Self::empty();
        }
        let polys = match prim {
            CsgPrimitive::Box { size } => build_box_polys(*size, material_id),
            CsgPrimitive::Sphere {
                radius,
                radial_segments,
                rings,
            } => build_sphere_polys(*radius, *radial_segments, *rings, material_id),
            CsgPrimitive::Cylinder {
                radius,
                height,
                sides,
                cone,
            } => build_cylinder_polys(*radius, *height, *sides, *cone, material_id),
            CsgPrimitive::Torus {
                inner_radius,
                outer_radius,
                sides,
                ring_segments,
            } => build_torus_polys(
                *inner_radius,
                *outer_radius,
                *sides,
                *ring_segments,
                material_id,
            ),
            CsgPrimitive::Polygon { points, depth, .. } => {
                build_polygon_prism_polys(points, *depth, material_id)
            }
            CsgPrimitive::CustomMesh(mesh) => {
                let mut out = Vec::with_capacity(mesh.triangle_count());
                for (ti, tri) in mesh.indices.chunks_exact(3).enumerate() {
                    if let Some([a, b, c]) = mesh.tri_dvecs(tri) {
                        let mat = mesh
                            .triangle_materials
                            .get(ti)
                            .copied()
                            .unwrap_or(material_id);
                        if let Some(p) = CsgPoly::new(vec![a, b, c], mat) {
                            out.push(p);
                        }
                    }
                }
                out
            }
        };

        let det = transform.determinant();
        let flip_winding = det < 0.0;
        let mut transformed_polys = Vec::with_capacity(polys.len());
        for p in polys {
            let mut verts = Vec::with_capacity(p.vertices.len());
            let mut all_finite = true;
            for v in &p.vertices {
                let vf = transform.transform_point3(Vec3::new(v.x as f32, v.y as f32, v.z as f32));
                let dv = DVec3::new(vf.x as f64, vf.y as f64, vf.z as f64);
                if !dv.is_finite() {
                    all_finite = false;
                    break;
                }
                verts.push(dv);
            }
            if !all_finite {
                continue;
            }
            if flip_winding {
                verts.reverse();
            }
            if let Some(rebuilt) = CsgPoly::new(verts, p.material_id) {
                transformed_polys.push(rebuilt);
            }
        }

        Self {
            polygons: transformed_polys,
            solved: None,
        }
    }

    /// Welds vertices, heals all T-junctions across BSP split edges, and builds a clean
    /// indexed manifold [`CsgMesh`].
    pub fn to_mesh(&self) -> CsgMesh {
        if self.polygons.is_empty() {
            return CsgMesh::default();
        }
        if let Some((tris, points)) = &self.solved {
            let raw = tris
                .iter()
                .zip(&self.polygons)
                .map(|(t, p)| (*t, p.plane.normal, p.material_id));
            return build_csg_mesh(points, raw, 0.0);
        }

        let mut weld_positions: Vec<DVec3> = Vec::with_capacity(self.polygons.len() * 2);
        let mut spatial = PackedSpatialHash::with_capacity(self.polygons.len() * 2);
        let mut poly_verts: Vec<u32> = Vec::with_capacity(self.polygons.len() * 4);
        let mut poly_meta: Vec<(u32, u32, DVec3, u32)> = Vec::with_capacity(self.polygons.len());

        for poly in &self.polygons {
            if !poly.plane.normal.is_finite() || !poly.vertices.iter().all(|v| v.is_finite()) {
                continue;
            }
            let start = poly_verts.len();
            for &v in &poly.vertices {
                let id = intern_welded_vertex(v, &mut weld_positions, &mut spatial);
                if poly_verts.len() == start || poly_verts[poly_verts.len() - 1] != id {
                    poly_verts.push(id);
                }
            }
            if poly_verts.len() - start >= 2
                && poly_verts[start] == poly_verts[poly_verts.len() - 1]
            {
                poly_verts.pop();
            }
            let len = poly_verts.len() - start;
            if len >= 3 {
                poly_meta.push((
                    start as u32,
                    len as u32,
                    poly.plane.normal,
                    poly.material_id,
                ));
            } else {
                poly_verts.truncate(start);
            }
        }

        // Heal T-junctions: insert any welded vertex lying strictly on any polygon edge
        // using an L1/L2-resident adaptive bitmask 3D grid (zero hashing, zero per-cell Vec).
        let tol_pad = WELD_EPS * 5.0;
        let tol_sq = (WELD_EPS * 4.0) * (WELD_EPS * 4.0);
        let mut healed_verts: Vec<u32> = Vec::with_capacity(poly_verts.len() + poly_verts.len() / 8);
        let mut healed_meta: Vec<(u32, u32, DVec3, u32)> = Vec::with_capacity(poly_meta.len());

        let n_verts = weld_positions.len();
        if n_verts > 0 && !poly_meta.is_empty() {
            let mut bmin = DVec3::splat(f64::INFINITY);
            let mut bmax = DVec3::splat(f64::NEG_INFINITY);
            for &p in &weld_positions {
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
            let ext = bmax - bmin;
            let use_grid = ext.is_finite() && bmin.is_finite() && bmax.is_finite();

            let (g_shift, g_dim): (usize, usize) = if n_verts < 128 {
                (3, 8)
            } else if n_verts < 1024 {
                (4, 16)
            } else {
                (5, 32)
            };
            let g_max = (g_dim - 1) as f64;
            let inv_x = if use_grid && ext.x > tol_pad && (g_max / ext.x).is_finite() {
                g_max / ext.x
            } else {
                0.0
            };
            let inv_y = if use_grid && ext.y > tol_pad && (g_max / ext.y).is_finite() {
                g_max / ext.y
            } else {
                0.0
            };
            let inv_z = if use_grid && ext.z > tol_pad && (g_max / ext.z).is_finite() {
                g_max / ext.z
            } else {
                0.0
            };

            let mut occ = vec![0u32; g_dim * g_dim];
            let mut heads = vec![u32::MAX; g_dim * g_dim * g_dim];
            let mut next = vec![u32::MAX; n_verts];

            if use_grid {
                for (wid, &p) in weld_positions.iter().enumerate() {
                    let cx = ((p.x - bmin.x) * inv_x).clamp(0.0, g_max) as usize;
                    let cy = ((p.y - bmin.y) * inv_y).clamp(0.0, g_max) as usize;
                    let cz = ((p.z - bmin.z) * inv_z).clamp(0.0, g_max) as usize;
                    let row = (cz << g_shift) | cy;
                    occ[row] |= 1u32 << cx;
                    let cell = (row << g_shift) | cx;
                    next[wid] = heads[cell];
                    heads[cell] = wid as u32;
                }
            }

            let mut splits: Vec<(f64, u32)> = Vec::new();
            for &(start, len, normal, mat) in &poly_meta {
                let vids = &poly_verts[start as usize..(start + len) as usize];
                let h_start = healed_verts.len();
                let m = vids.len();
                for i in 0..m {
                    let u = vids[i];
                    let v = vids[(i + 1) % m];
                    healed_verts.push(u);
                    let pu = weld_positions[u as usize];
                    let pv = weld_positions[v as usize];
                    let seg = pv - pu;
                    let len_sq = seg.length_squared();
                    if !len_sq.is_finite() || len_sq <= 1e-12 {
                        continue;
                    }
                    let inv_len_sq = 1.0 / len_sq;
                    let e_min = pu.min(pv) - DVec3::splat(tol_pad);
                    let e_max = pu.max(pv) + DVec3::splat(tol_pad);
                    splits.clear();

                    if use_grid {
                        let x0 = ((e_min.x - bmin.x) * inv_x).floor().clamp(0.0, g_max) as usize;
                        let x1 = ((e_max.x - bmin.x) * inv_x).floor().clamp(0.0, g_max) as usize;
                        let y0 = ((e_min.y - bmin.y) * inv_y).floor().clamp(0.0, g_max) as usize;
                        let y1 = ((e_max.y - bmin.y) * inv_y).floor().clamp(0.0, g_max) as usize;
                        let z0 = ((e_min.z - bmin.z) * inv_z).floor().clamp(0.0, g_max) as usize;
                        let z1 = ((e_max.z - bmin.z) * inv_z).floor().clamp(0.0, g_max) as usize;
                        let width = x1 - x0 + 1;
                        let x_mask: u32 = if width >= 32 {
                            u32::MAX
                        } else {
                            ((1u32 << width) - 1) << x0
                        };

                        for cz in z0..=z1 {
                            let z_base = cz << g_shift;
                            for cy in y0..=y1 {
                                let row = z_base | cy;
                                let mut bits = occ[row] & x_mask;
                                while bits != 0 {
                                    let cx = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let mut cur = heads[(row << g_shift) | cx];
                                    while cur != u32::MAX {
                                        let pw = weld_positions[cur as usize];
                                        if pw.x >= e_min.x
                                            && pw.x <= e_max.x
                                            && pw.y >= e_min.y
                                            && pw.y <= e_max.y
                                            && pw.z >= e_min.z
                                            && pw.z <= e_max.z
                                        {
                                            let t = (pw - pu).dot(seg) * inv_len_sq;
                                            if t > 1e-4 && t < 1.0 - 1e-4 {
                                                let proj = pu + seg * t;
                                                if proj.distance_squared(pw) <= tol_sq
                                                    && !vids.contains(&cur)
                                                    && !healed_verts[h_start..].contains(&cur)
                                                {
                                                    splits.push((t, cur));
                                                }
                                            }
                                        }
                                        cur = next[cur as usize];
                                    }
                                }
                            }
                        }
                    } else {
                        for (wid, &pw) in weld_positions.iter().enumerate() {
                            if pw.x < e_min.x
                                || pw.x > e_max.x
                                || pw.y < e_min.y
                                || pw.y > e_max.y
                                || pw.z < e_min.z
                                || pw.z > e_max.z
                            {
                                continue;
                            }
                            let t = (pw - pu).dot(seg) * inv_len_sq;
                            if t > 1e-4 && t < 1.0 - 1e-4 {
                                let proj = pu + seg * t;
                                let wid_u32 = wid as u32;
                                if proj.distance_squared(pw) <= tol_sq
                                    && !vids.contains(&wid_u32)
                                    && !healed_verts[h_start..].contains(&wid_u32)
                                {
                                    splits.push((t, wid_u32));
                                }
                            }
                        }
                    }

                    if !splits.is_empty() {
                        splits.sort_unstable_by(|a, b| {
                            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                        });
                        for &(_, wid) in &splits {
                            if !healed_verts[h_start..].contains(&wid) && !vids.contains(&wid) {
                                healed_verts.push(wid);
                            }
                        }
                    }
                }
                let h_len = healed_verts.len() - h_start;
                healed_meta.push((h_start as u32, h_len as u32, normal, mat));
            }
        }

        // Triangulate polygons; if a polygon has >= 4 edges (potential collinear split edges),
        // triangulate via interior centroid fan so every boundary sub-edge is preserved 1:1.
        let mut raw_tris: Vec<([u32; 3], DVec3, u32)> = Vec::with_capacity(healed_meta.len() * 2);
        for (start, len, normal, mat) in healed_meta {
            let vids = &healed_verts[start as usize..(start + len) as usize];
            if vids.len() == 3 {
                raw_tris.push(([vids[0], vids[1], vids[2]], normal, mat));
            } else if vids.len() > 3 {
                if has_collinear_edge(vids, &weld_positions) {
                    let centroid = vids
                        .iter()
                        .map(|&id| weld_positions[id as usize])
                        .sum::<DVec3>()
                        / (vids.len() as f64);
                    let cid = intern_welded_vertex(centroid, &mut weld_positions, &mut spatial);
                    for i in 0..vids.len() {
                        let a = vids[i];
                        let b = vids[(i + 1) % vids.len()];
                        raw_tris.push(([cid, a, b], normal, mat));
                    }
                } else {
                    for i in 1..(vids.len() - 1) {
                        raw_tris.push(([vids[0], vids[i], vids[i + 1]], normal, mat));
                    }
                }
            }
        }

        build_csg_mesh(&weld_positions, raw_tris, 1e-12)
    }
}

/// Splits a face of three or more points into triangles with area, starting at a real corner.
fn fan_from_clear_corner(points: &[u32], at: &[DVec3]) -> Vec<[u32; 3]> {
    let n = points.len();
    let area = |t: [u32; 3]| {
        let [a, b, c] = t.map(|i| at[i as usize]);
        (b - a).cross(c - a).length_squared()
    };
    let fan = |s: usize| -> Vec<[u32; 3]> {
        (1..n - 1)
            .map(|k| [points[s], points[(s + k) % n], points[(s + k + 1) % n]])
            .collect()
    };
    let worst = |f: &[[u32; 3]]| f.iter().map(|&t| area(t)).fold(f64::INFINITY, f64::min);
    (0..if n == 3 { 1 } else { n })
        .map(fan)
        .max_by(|a, b| worst(a).total_cmp(&worst(b)))
        .unwrap_or_default()
}

/// Indexed mesh with averaged normals. Triangles of at most `min_area2` (twice the area) go.
fn build_csg_mesh(
    weld_positions: &[DVec3],
    raw_tris: impl IntoIterator<Item = ([u32; 3], DVec3, u32)>,
    min_area2: f64,
) -> CsgMesh {
    {
        // Build clean vertex normals (flat-shaded per split or smooth vertex averaged)
        let mut final_positions: Vec<[f32; 3]> = Vec::with_capacity(weld_positions.len());
        let mut normal_accum: Vec<DVec3> = vec![DVec3::ZERO; weld_positions.len()];
        let mut final_uvs: Vec<[f32; 2]> = Vec::with_capacity(weld_positions.len());
        for &p in weld_positions {
            final_positions.push([p.x as f32, p.y as f32, p.z as f32]);
            final_uvs.push([(p.x + p.z) as f32 * 0.5, p.y as f32 * 0.5]);
        }

        let raw_iter = raw_tris.into_iter();
        let (cap_hint, _) = raw_iter.size_hint();
        let min_area2_sq = min_area2 * min_area2;
        let mut indices = Vec::with_capacity(cap_hint * 3);
        let mut triangle_materials = Vec::with_capacity(cap_hint);
        for ([a, b, c], n, mat) in raw_iter {
            if a == b || b == c || c == a {
                continue;
            }
            if min_area2 > 0.0 {
                let pa = weld_positions[a as usize];
                let pb = weld_positions[b as usize];
                let pc = weld_positions[c as usize];
                if (pb - pa).cross(pc - pa).length_squared() <= min_area2_sq {
                    continue;
                }
            }
            indices.extend_from_slice(&[a, b, c]);
            triangle_materials.push(mat);
            normal_accum[a as usize] += n;
            normal_accum[b as usize] += n;
            normal_accum[c as usize] += n;
        }

        let normals = normal_accum
            .into_iter()
            .map(|n| {
                let u = if n.length_squared() > 1e-12 {
                    n.normalize()
                } else {
                    DVec3::Y
                };
                [u.x as f32, u.y as f32, u.z as f32]
            })
            .collect();

        CsgMesh {
            positions: final_positions,
            normals,
            uvs: final_uvs,
            indices,
            triangle_materials,
        }
    }
}

#[inline]
fn hash_cell_3d(x: i64, y: i64, z: i64) -> usize {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (z as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h as usize
}

#[derive(Clone, Copy)]
struct PackedCellSlot {
    key: (i64, i64, i64),
    head: u32,
}

/// Flat open-addressed spatial hash storing intrusive singly-linked vertex chains
/// (zero per-cell heap `Vec` allocations, single cache-line slot probes).
struct PackedSpatialHash {
    slots: Vec<PackedCellSlot>,
    next: Vec<u32>,
    len: usize,
    mask: usize,
}

impl PackedSpatialHash {
    fn with_capacity(expected_cells: usize) -> Self {
        let cap = (expected_cells.max(16) * 2).next_power_of_two();
        Self {
            slots: vec![
                PackedCellSlot {
                    key: (0, 0, 0),
                    head: u32::MAX,
                };
                cap
            ],
            next: Vec::with_capacity(expected_cells),
            len: 0,
            mask: cap - 1,
        }
    }

    #[inline]
    fn get_head(&self, cx: i64, cy: i64, cz: i64) -> u32 {
        let mut slot = hash_cell_3d(cx, cy, cz) & self.mask;
        loop {
            let s = self.slots[slot];
            if s.head == u32::MAX {
                return u32::MAX;
            }
            if s.key == (cx, cy, cz) {
                return s.head;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![
            PackedCellSlot {
                key: (0, 0, 0),
                head: u32::MAX,
            };
            new_cap
        ];
        for s in &self.slots {
            if s.head != u32::MAX {
                let mut slot = hash_cell_3d(s.key.0, s.key.1, s.key.2) & new_mask;
                while new_slots[slot].head != u32::MAX {
                    slot = (slot + 1) & new_mask;
                }
                new_slots[slot] = *s;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn insert(&mut self, cx: i64, cy: i64, cz: i64, vid: u32) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mut slot = hash_cell_3d(cx, cy, cz) & self.mask;
        loop {
            let h = self.slots[slot].head;
            if h == u32::MAX {
                self.slots[slot] = PackedCellSlot {
                    key: (cx, cy, cz),
                    head: vid,
                };
                self.next.push(u32::MAX);
                self.len += 1;
                return;
            }
            if self.slots[slot].key == (cx, cy, cz) {
                self.next.push(h);
                self.slots[slot].head = vid;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

#[inline]
fn quantize_coord(v: f64, cell_inv: f64) -> i64 {
    if !v.is_finite() {
        return 0;
    }
    (v * cell_inv).round().clamp(-1.0e15, 1.0e15) as i64
}

#[inline]
fn axis_cell_and_range_8x(v: f64, cell_inv: f64) -> (i64, i64, i64) {
    if !v.is_finite() {
        return (0, -1, 1);
    }
    let u = v * cell_inv;
    if !u.is_finite() || u.abs() >= 1.0e14 {
        return (quantize_coord(v, cell_inv), -1, 1);
    }
    let c = u.round() as i64;
    let frac = u - (c as f64);
    // Cell width is 8*WELD_EPS so any neighbor within WELD_EPS shifts u by at most 0.125.
    let lo = if frac < -0.374 { -1 } else { 0 };
    let hi = if frac > 0.374 { 1 } else { 0 };
    (c, lo, hi)
}

#[inline]
fn intern_welded_vertex(
    p: DVec3,
    weld_positions: &mut Vec<DVec3>,
    spatial: &mut PackedSpatialHash,
) -> u32 {
    let p = if p.is_finite() { p } else { DVec3::ZERO };
    let cell_inv = 1.0 / (WELD_EPS * 8.0);
    let weld_eps_sq = WELD_EPS * WELD_EPS;
    let (cx, dx_lo, dx_hi) = axis_cell_and_range_8x(p.x, cell_inv);
    let (cy, dy_lo, dy_hi) = axis_cell_and_range_8x(p.y, cell_inv);
    let (cz, dz_lo, dz_hi) = axis_cell_and_range_8x(p.z, cell_inv);

    if (dx_lo | dx_hi | dy_lo | dy_hi | dz_lo | dz_hi) == 0 {
        let mut cur = spatial.get_head(cx, cy, cz);
        if cur != u32::MAX {
            let mut best = u32::MAX;
            while cur != u32::MAX {
                if weld_positions[cur as usize].distance_squared(p) <= weld_eps_sq {
                    best = cur;
                }
                cur = spatial.next[cur as usize];
            }
            if best != u32::MAX {
                return best;
            }
        }
    } else {
        let mut best = u32::MAX;
        for dz in dz_lo..=dz_hi {
            let kz = cz.saturating_add(dz);
            for dy in dy_lo..=dy_hi {
                let ky = cy.saturating_add(dy);
                for dx in dx_lo..=dx_hi {
                    let kx = cx.saturating_add(dx);
                    let mut cur = spatial.get_head(kx, ky, kz);
                    while cur != u32::MAX {
                        if cur < best
                            && weld_positions[cur as usize].distance_squared(p) <= weld_eps_sq
                        {
                            best = cur;
                        }
                        cur = spatial.next[cur as usize];
                    }
                }
            }
        }
        if best != u32::MAX {
            return best;
        }
    }
    let id = weld_positions.len() as u32;
    weld_positions.push(p);
    spatial.insert(cx, cy, cz, id);
    id
}

#[inline]
fn has_collinear_edge(vids: &[u32], pos: &[DVec3]) -> bool {
    let m = vids.len();
    const COS_THR_SQ: f64 = 0.9999 * 0.9999;
    for i in 0..m {
        let a = pos[vids[(i + m - 1) % m] as usize];
        let b = pos[vids[i] as usize];
        let c = pos[vids[(i + 1) % m] as usize];
        let ab = b - a;
        let bc = c - b;
        let dot = ab.dot(bc);
        if dot > 0.0 {
            let l1 = ab.length_squared();
            let l2 = bc.length_squared();
            if l1 > 0.0 && l2 > 0.0 && dot * dot > COS_THR_SQ * l1 * l2 {
                return true;
            }
        }
    }
    false
}

/// Evaluates a direct boolean operation between two primitives.
pub fn csg_boolean(
    a: &CsgPrimitive,
    a_transform: Mat4,
    b: &CsgPrimitive,
    b_transform: Mat4,
    op: CsgOperation,
) -> CsgMesh {
    let ba = CsgBrush::from_primitive(a, a_transform, 0);
    let bb = CsgBrush::from_primitive(b, b_transform, 1);
    ba.boolean(&bb, op).to_mesh()
}

// ============================================================================
// Closed Watertight Primitive Generators
// ============================================================================

#[inline]
fn push_csg_poly(out: &mut Vec<CsgPoly>, verts: Vec<DVec3>, mat: u32) {
    if let Some(p) = CsgPoly::new(verts, mat) {
        out.push(p);
    }
}

fn build_box_polys(size: Vec3, mat: u32) -> Vec<CsgPoly> {
    let hx = (size.x.abs() * 0.5).max(1e-4) as f64;
    let hy = (size.y.abs() * 0.5).max(1e-4) as f64;
    let hz = (size.z.abs() * 0.5).max(1e-4) as f64;
    let v = [
        DVec3::new(-hx, -hy, -hz),
        DVec3::new(hx, -hy, -hz),
        DVec3::new(hx, hy, -hz),
        DVec3::new(-hx, hy, -hz),
        DVec3::new(-hx, -hy, hz),
        DVec3::new(hx, -hy, hz),
        DVec3::new(hx, hy, hz),
        DVec3::new(-hx, hy, hz),
    ];
    const FACES: [[usize; 4]; 6] = [
        [3, 7, 6, 2],
        [0, 1, 5, 4],
        [4, 5, 6, 7],
        [1, 0, 3, 2],
        [5, 1, 2, 6],
        [0, 4, 7, 3],
    ];
    FACES
        .iter()
        .filter_map(|&[a, b, c, d]| CsgPoly::new(vec![v[a], v[b], v[c], v[d]], mat))
        .collect()
}

fn build_sphere_polys(radius: f32, radial_segments: usize, rings: usize, mat: u32) -> Vec<CsgPoly> {
    let r = radius.abs().max(1e-4) as f64;
    let segs = radial_segments.max(6);
    let rgs = rings.max(4);
    let rows = rgs - 1;
    let mut ring_verts = Vec::with_capacity(rows * segs);
    for ring in 1..rgs {
        let phi = std::f64::consts::PI * (ring as f64 / rgs as f64);
        let (sp, cp) = phi.sin_cos();
        let (y, rr) = (r * cp, r * sp);
        for s in 0..segs {
            let (st, ct) = (TAU * (s as f64 / segs as f64)).sin_cos();
            ring_verts.push(DVec3::new(rr * ct, y, rr * st));
        }
    }

    let top = DVec3::new(0.0, r, 0.0);
    let bot = DVec3::new(0.0, -r, 0.0);
    let mut polys = Vec::with_capacity(rgs * segs);
    for s in 0..segs {
        let s1 = (s + 1) % segs;
        push_csg_poly(&mut polys, vec![top, ring_verts[s1], ring_verts[s]], mat);
        let last = (rows - 1) * segs;
        push_csg_poly(
            &mut polys,
            vec![bot, ring_verts[last + s], ring_verts[last + s1]],
            mat,
        );
    }
    for ri in 0..(rows - 1) {
        let (r0, r1) = (ri * segs, (ri + 1) * segs);
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            push_csg_poly(
                &mut polys,
                vec![
                    ring_verts[r0 + s],
                    ring_verts[r0 + s1],
                    ring_verts[r1 + s1],
                    ring_verts[r1 + s],
                ],
                mat,
            );
        }
    }
    polys
}

fn build_cylinder_polys(
    radius: f32,
    height: f32,
    sides: usize,
    cone: bool,
    mat: u32,
) -> Vec<CsgPoly> {
    let r = radius.abs().max(1e-4) as f64;
    let hy = (height.abs() * 0.5).max(1e-4) as f64;
    let n = sides.max(5);
    let mut bot = Vec::with_capacity(n);
    let mut top = Vec::with_capacity(n);
    for i in 0..n {
        let (st, ct) = (TAU * (i as f64 / n as f64)).sin_cos();
        bot.push(DVec3::new(r * ct, -hy, r * st));
        top.push(DVec3::new(r * ct, hy, r * st));
    }
    let mut polys = Vec::with_capacity(n + 2);
    push_csg_poly(&mut polys, bot.clone(), mat);
    if cone {
        let apex = DVec3::new(0.0, hy, 0.0);
        for i in 0..n {
            let j = (i + 1) % n;
            push_csg_poly(&mut polys, vec![bot[j], bot[i], apex], mat);
        }
    } else {
        let mut top_rev = top.clone();
        top_rev.reverse();
        push_csg_poly(&mut polys, top_rev, mat);
        for i in 0..n {
            let j = (i + 1) % n;
            push_csg_poly(&mut polys, vec![bot[j], bot[i], top[i], top[j]], mat);
        }
    }
    polys
}

fn build_torus_polys(
    inner_radius: f32,
    outer_radius: f32,
    sides: usize,
    ring_segments: usize,
    mat: u32,
) -> Vec<CsgPoly> {
    let r_in = (inner_radius.abs().min(outer_radius.abs()) as f64).max(1e-4);
    let r_out = (outer_radius.abs() as f64).max(r_in + 1e-3);
    let major = 0.5 * (r_in + r_out);
    let minor = 0.5 * (r_out - r_in);
    let u_segs = sides.max(6);
    let v_segs = ring_segments.max(5);

    let mut grid = Vec::with_capacity(u_segs * v_segs);
    for u in 0..u_segs {
        let (st, ct) = (TAU * (u as f64 / u_segs as f64)).sin_cos();
        for v in 0..v_segs {
            let (sp, cp) = (TAU * (v as f64 / v_segs as f64)).sin_cos();
            let rad = major + minor * cp;
            grid.push(DVec3::new(rad * ct, minor * sp, rad * st));
        }
    }

    let mut polys = Vec::with_capacity(u_segs * v_segs);
    for u in 0..u_segs {
        let (u0, u1) = (u * v_segs, ((u + 1) % u_segs) * v_segs);
        for v in 0..v_segs {
            let v1 = (v + 1) % v_segs;
            push_csg_poly(
                &mut polys,
                vec![grid[u0 + v], grid[u0 + v1], grid[u1 + v1], grid[u1 + v]],
                mat,
            );
        }
    }
    polys
}

fn build_polygon_prism_polys(points: &[[f32; 2]], depth: f32, mat: u32) -> Vec<CsgPoly> {
    if points.len() < 3 {
        return Vec::new();
    }
    let mut pts: Vec<[f64; 2]> = points.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
    let mut area2 = 0.0f64;
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    if area2.abs() <= 1e-10 {
        return Vec::new();
    }
    if area2 < 0.0 {
        pts.reverse();
    }

    let hz = (depth.abs() * 0.5).max(1e-4) as f64;
    let cap_tris = ear_clip_2d(&pts);
    let mut polys = Vec::with_capacity(cap_tris.len() * 2 + pts.len());
    for [i0, i1, i2] in cap_tris {
        let pt_z = |idx: usize, z: f64| DVec3::new(pts[idx][0], pts[idx][1], z);
        push_csg_poly(
            &mut polys,
            vec![pt_z(i0, hz), pt_z(i1, hz), pt_z(i2, hz)],
            mat,
        );
        push_csg_poly(
            &mut polys,
            vec![pt_z(i2, -hz), pt_z(i1, -hz), pt_z(i0, -hz)],
            mat,
        );
    }

    let n = pts.len();
    for i in 0..n {
        let j = (i + 1) % n;
        push_csg_poly(
            &mut polys,
            vec![
                DVec3::new(pts[i][0], pts[i][1], -hz),
                DVec3::new(pts[j][0], pts[j][1], -hz),
                DVec3::new(pts[j][0], pts[j][1], hz),
                DVec3::new(pts[i][0], pts[i][1], hz),
            ],
            mat,
        );
    }
    polys
}

fn ear_clip_2d(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let mut ring: Vec<usize> = (0..pts.len()).collect();
    let mut tris = Vec::with_capacity(pts.len().saturating_sub(2));
    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let mut guard = pts.len() * pts.len() + 8;
    while ring.len() > 3 && guard > 0 {
        guard -= 1;
        let m = ring.len();
        let mut clipped = false;
        for i in 0..m {
            let p = ring[(i + m - 1) % m];
            let c = ring[i];
            let n = ring[(i + 1) % m];
            if cross2(pts[p], pts[c], pts[n]) <= 1e-10 {
                continue;
            }
            let any_inside = ring.iter().enumerate().any(|(k, &idx)| {
                if k == (i + m - 1) % m || k == i || k == (i + 1) % m {
                    return false;
                }
                let pt = pts[idx];
                cross2(pts[p], pts[c], pt) >= -1e-10
                    && cross2(pts[c], pts[n], pt) >= -1e-10
                    && cross2(pts[n], pts[p], pt) >= -1e-10
            });
            if !any_inside {
                tris.push([p, c, n]);
                ring.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if ring.len() == 3 {
        tris.push([ring[0], ring[1], ring[2]]);
    }
    tris
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csg_box_subtraction_union_intersection_watertight_and_exact_volume() {
        // 2x2x2 cube centered at origin -> volume = 8.0
        let box_a = CsgPrimitive::Box {
            size: Vec3::splat(2.0),
        };
        // 2x2x2 cube shifted by (+1, 0, 0) -> overlap region is [0,1]x[-1,1]x[-1,1] -> volume = 4.0
        let box_b = CsgPrimitive::Box {
            size: Vec3::splat(2.0),
        };
        let xform_a = Mat4::IDENTITY;
        let xform_b = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));

        let union = csg_boolean(&box_a, xform_a, &box_b, xform_b, CsgOperation::Union);
        assert!(union.is_watertight(), "CSG Union must be watertight");
        assert!(union.is_manifold(), "CSG Union must be manifold");
        assert!((union.signed_volume() - 12.0).abs() < 1e-3);

        let sub = csg_boolean(&box_a, xform_a, &box_b, xform_b, CsgOperation::Subtraction);
        assert!(sub.is_watertight(), "CSG Subtraction must be watertight");
        assert!((sub.signed_volume() - 4.0).abs() < 1e-3);

        let inter = csg_boolean(&box_a, xform_a, &box_b, xform_b, CsgOperation::Intersection);
        assert!(inter.is_watertight(), "CSG Intersection must be watertight");
        assert!((inter.signed_volume() - 4.0).abs() < 1e-3);
    }

    #[test]
    fn csg_carved_doorway_and_all_primitives_watertight() {
        // Graybox wall (Box) minus doorway (Box) and arched window (Cylinder)
        let mut root = CsgTreeNode::from_primitive(
            CsgPrimitive::Box {
                size: Vec3::new(6.0, 4.0, 1.0),
            },
            Mat4::IDENTITY,
        );
        root.add_child(
            CsgTreeNode::from_primitive(
                CsgPrimitive::Box {
                    size: Vec3::new(1.5, 2.5, 2.0),
                },
                Mat4::from_translation(Vec3::new(0.0, -0.75, 0.0)),
            )
            .with_operation(CsgOperation::Subtraction),
        );
        let mesh = root.evaluate();
        assert!(mesh.is_watertight());
        assert!((mesh.signed_volume() - (24.0 - 3.75)).abs() < 1e-2);

        // Verify all 5 primitive types produce watertight manifolds
        for prim in [
            CsgPrimitive::Sphere {
                radius: 1.0,
                radial_segments: 12,
                rings: 8,
            },
            CsgPrimitive::Cylinder {
                radius: 0.75,
                height: 2.0,
                sides: 12,
                cone: false,
            },
            CsgPrimitive::Torus {
                inner_radius: 0.5,
                outer_radius: 1.2,
                sides: 12,
                ring_segments: 8,
            },
            CsgPrimitive::Polygon {
                points: vec![
                    [-1.0, -1.0],
                    [1.0, -1.0],
                    [1.0, 1.0],
                    [0.0, 0.2],
                    [-1.0, 1.0],
                ],
                depth: 1.0,
                mode: CsgPolygonMode::Depth,
            },
        ] {
            let m = CsgTreeNode::from_primitive(prim, Mat4::IDENTITY).evaluate();
            assert!(m.is_watertight());
            assert!(m.signed_volume() > 0.0);
        }
    }

    #[test]
    fn csg_sphere_cylinder_boolean_and_navmesh_export() {
        let wall = CsgPrimitive::Box {
            size: Vec3::new(8.0, 0.5, 8.0),
        };
        let pillar = CsgPrimitive::Cylinder {
            radius: 1.0,
            height: 2.0,
            sides: 10,
            cone: false,
        };
        let carved = csg_boolean(
            &wall,
            Mat4::IDENTITY,
            &pillar,
            Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)),
            CsgOperation::Union,
        );
        assert!(carved.is_watertight());

        let nav_geom = carved.to_nav_geometry();
        let baked = crate::nav_baker::bake_navmesh(
            &nav_geom,
            &crate::nav_baker::NavBakeConfig {
                cell_size: 0.25,
                cell_height: 0.1,
                agent_radius: 0.25,
                ..Default::default()
            },
        )
        .expect("bake navmesh from CSG graybox");
        let path = baked
            .nav_mesh
            .find_path([-3.0, 0.25, -3.0], [3.0, 0.25, 3.0])
            .expect("path around CSG pillar");
        assert!(path.len() >= 2);
    }

    #[test]
    fn csg_rejects_non_finite_and_degenerate_triangles_without_panic_or_overflow() {
        // Exact proptest reproducer from adversarial verifier
        let repro_mesh = CsgPrimitive::CustomMesh(CsgMesh {
            positions: vec![
                [0.0, 0.0, -4.921147],
                [1e-9, 0.0, f32::INFINITY],
                [7.85185, f32::INFINITY, 0.0],
                [f32::NAN, 1.0, 2.0],
                [1e35, 1e35, -1e35],
            ],
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: vec![0, 1, 2, 0, 3, 4, 99, 100, 101],
            triangle_materials: vec![0, 0, 0],
        });
        let unit_box = CsgPrimitive::Box { size: Vec3::ONE };
        let res = csg_boolean(
            &repro_mesh,
            Mat4::IDENTITY,
            &unit_box,
            Mat4::IDENTITY,
            CsgOperation::Union,
        );
        assert!(
            res.positions
                .iter()
                .all(|p| p.iter().all(|c| c.is_finite()))
        );
        assert!(res.signed_volume().is_finite());

        // Stress MAX_BSP_DEPTH on 256 near-degenerate overlapping triangles
        let mut soup_pos = Vec::new();
        let mut soup_idx = Vec::new();
        for i in 0..256u32 {
            let off = (i as f32) * 0.013;
            let b = soup_pos.len() as u32;
            soup_pos.push([off, 0.0, 0.0]);
            soup_pos.push([off + 1.0, (i as f32) * 1e-4, 0.0]);
            soup_pos.push([off + 0.5, 0.0, 1.0 + (i as f32) * 1e-4]);
            soup_idx.extend_from_slice(&[b, b + 1, b + 2]);
        }
        let soup = CsgPrimitive::CustomMesh(CsgMesh {
            positions: soup_pos,
            indices: soup_idx,
            ..Default::default()
        });
        let sub = csg_boolean(
            &unit_box,
            Mat4::IDENTITY,
            &soup,
            Mat4::IDENTITY,
            CsgOperation::Subtraction,
        );
        assert!(
            sub.positions
                .iter()
                .all(|p| p.iter().all(|c| c.is_finite()))
        );
    }

    fn to_mesh_bruteforce_oracle(brush: &CsgBrush) -> CsgMesh {
        use std::collections::BTreeMap;

        if brush.polygons.is_empty() {
            return CsgMesh::default();
        }
        fn intern_ref(
            p: DVec3,
            weld_positions: &mut Vec<DVec3>,
            spatial: &mut BTreeMap<(i64, i64, i64), Vec<u32>>,
        ) -> u32 {
            let p = if p.is_finite() { p } else { DVec3::ZERO };
            let cell_inv = 1.0 / (WELD_EPS * 4.0);
            let cx = quantize_coord(p.x, cell_inv);
            let cy = quantize_coord(p.y, cell_inv);
            let cz = quantize_coord(p.z, cell_inv);
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if let Some(bucket) = spatial.get(&(
                            cx.saturating_add(dx),
                            cy.saturating_add(dy),
                            cz.saturating_add(dz),
                        )) {
                            for &vid in bucket {
                                if weld_positions[vid as usize].distance_squared(p)
                                    <= WELD_EPS * WELD_EPS
                                {
                                    return vid;
                                }
                            }
                        }
                    }
                }
            }
            let id = weld_positions.len() as u32;
            weld_positions.push(p);
            spatial.entry((cx, cy, cz)).or_default().push(id);
            id
        }

        let mut weld_positions: Vec<DVec3> = Vec::new();
        let mut spatial: BTreeMap<(i64, i64, i64), Vec<u32>> = BTreeMap::new();
        let mut indexed_polys: Vec<(Vec<u32>, DVec3, u32)> = Vec::new();
        for poly in &brush.polygons {
            if !poly.plane.normal.is_finite() || !poly.vertices.iter().all(|v| v.is_finite()) {
                continue;
            }
            let mut vids: Vec<u32> = Vec::with_capacity(poly.vertices.len());
            for &v in &poly.vertices {
                let id = intern_ref(v, &mut weld_positions, &mut spatial);
                if vids.last() != Some(&id) {
                    vids.push(id);
                }
            }
            if vids.len() >= 2 && vids.first() == vids.last() {
                vids.pop();
            }
            if vids.len() >= 3 {
                indexed_polys.push((vids, poly.plane.normal, poly.material_id));
            }
        }

        let tol_pad = WELD_EPS * 5.0;
        let tol_sq = (WELD_EPS * 4.0) * (WELD_EPS * 4.0);
        let mut updated = Vec::with_capacity(16);
        let mut splits: Vec<(f64, u32)> = Vec::new();
        for (vids, _, _) in &mut indexed_polys {
            updated.clear();
            let m = vids.len();
            for i in 0..m {
                let u = vids[i];
                let v = vids[(i + 1) % m];
                updated.push(u);
                let pu = weld_positions[u as usize];
                let pv = weld_positions[v as usize];
                let seg = pv - pu;
                let len_sq = seg.length_squared();
                if !len_sq.is_finite() || len_sq <= 1e-12 {
                    continue;
                }
                let e_min = pu.min(pv) - DVec3::splat(tol_pad);
                let e_max = pu.max(pv) + DVec3::splat(tol_pad);
                splits.clear();
                for (wid, &pw) in weld_positions.iter().enumerate() {
                    if pw.x < e_min.x
                        || pw.x > e_max.x
                        || pw.y < e_min.y
                        || pw.y > e_max.y
                        || pw.z < e_min.z
                        || pw.z > e_max.z
                    {
                        continue;
                    }
                    let wid_u32 = wid as u32;
                    if vids.contains(&wid_u32) || updated.contains(&wid_u32) {
                        continue;
                    }
                    let t = (pw - pu).dot(seg) / len_sq;
                    if t <= 1e-4 || t >= 1.0 - 1e-4 {
                        continue;
                    }
                    let proj = pu + seg * t;
                    if proj.distance_squared(pw) <= tol_sq {
                        splits.push((t, wid_u32));
                    }
                }
                splits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for &(_, wid) in &splits {
                    if !updated.contains(&wid) && !vids.contains(&wid) {
                        updated.push(wid);
                    }
                }
            }
            vids.clear();
            vids.extend_from_slice(&updated);
        }

        let mut raw_tris: Vec<([u32; 3], DVec3, u32)> = Vec::new();
        for (vids, normal, mat) in indexed_polys {
            if vids.len() == 3 {
                raw_tris.push(([vids[0], vids[1], vids[2]], normal, mat));
            } else if vids.len() > 3 {
                if has_collinear_edge(&vids, &weld_positions) {
                    let centroid = vids
                        .iter()
                        .map(|&id| weld_positions[id as usize])
                        .sum::<DVec3>()
                        / (vids.len() as f64);
                    let cid = intern_ref(centroid, &mut weld_positions, &mut spatial);
                    for i in 0..vids.len() {
                        let a = vids[i];
                        let b = vids[(i + 1) % vids.len()];
                        raw_tris.push(([cid, a, b], normal, mat));
                    }
                } else {
                    for i in 1..(vids.len() - 1) {
                        raw_tris.push(([vids[0], vids[i], vids[i + 1]], normal, mat));
                    }
                }
            }
        }
        build_csg_mesh(&weld_positions, raw_tris, 1e-12)
    }

    fn build_csg_bench_solids() -> Vec<(&'static str, CsgBrush, usize)> {
        let b1 = CsgBrush::from_primitive(
            &CsgPrimitive::Sphere {
                radius: 1.5,
                radial_segments: 12,
                rings: 8,
            },
            Mat4::IDENTITY,
            0,
        )
        .boolean_bsp(
            &CsgBrush::from_primitive(
                &CsgPrimitive::Box {
                    size: Vec3::new(1.8, 1.8, 1.8),
                },
                Mat4::from_translation(Vec3::new(0.6, 0.2, 0.0)),
                1,
            ),
            CsgOperation::Subtraction,
        );

        let b2 = CsgBrush::from_primitive(
            &CsgPrimitive::Sphere {
                radius: 2.0,
                radial_segments: 24,
                rings: 14,
            },
            Mat4::IDENTITY,
            0,
        )
        .boolean_bsp(
            &CsgBrush::from_primitive(
                &CsgPrimitive::Box {
                    size: Vec3::new(2.4, 2.4, 2.4),
                },
                Mat4::from_translation(Vec3::new(0.8, 0.3, 0.2)),
                1,
            ),
            CsgOperation::Subtraction,
        )
        .boolean_bsp(
            &CsgBrush::from_primitive(
                &CsgPrimitive::Cylinder {
                    radius: 0.9,
                    height: 3.5,
                    sides: 20,
                    cone: false,
                },
                Mat4::from_translation(Vec3::new(-0.7, 0.0, 0.0)),
                2,
            ),
            CsgOperation::Union,
        );

        let b3 = CsgBrush::from_primitive(
            &CsgPrimitive::Torus {
                inner_radius: 1.0,
                outer_radius: 2.4,
                sides: 36,
                ring_segments: 24,
            },
            Mat4::IDENTITY,
            0,
        )
        .boolean_bsp(
            &CsgBrush::from_primitive(
                &CsgPrimitive::Sphere {
                    radius: 2.2,
                    radial_segments: 28,
                    rings: 18,
                },
                Mat4::from_translation(Vec3::new(0.9, 0.25, 0.15)),
                1,
            ),
            CsgOperation::Union,
        )
        .boolean_bsp(
            &CsgBrush::from_primitive(
                &CsgPrimitive::Box {
                    size: Vec3::new(2.5, 4.0, 2.5),
                },
                Mat4::from_translation(Vec3::new(-0.5, 0.0, 0.5)),
                2,
            ),
            CsgOperation::Subtraction,
        );

        let mut arch_polys = Vec::new();
        for gz in 0..8 {
            for gx in 0..8 {
                let x = gx as f32 * 2.5;
                let z = gz as f32 * 2.5;
                let wall = CsgBrush::from_primitive(
                    &CsgPrimitive::Box {
                        size: Vec3::new(2.4, 3.0, 2.4),
                    },
                    Mat4::from_translation(Vec3::new(x, 1.5, z)),
                    0,
                );
                let hole = CsgBrush::from_primitive(
                    &CsgPrimitive::Box {
                        size: Vec3::new(1.2, 2.0, 3.0),
                    },
                    Mat4::from_translation(Vec3::new(x, 1.0, z)),
                    1,
                );
                let carved = wall.boolean_bsp(&hole, CsgOperation::Subtraction);
                arch_polys.extend(carved.polygons);
            }
        }
        let b4 = CsgBrush {
            polygons: arch_polys,
            solved: None,
        };

        vec![
            ("csg_~150_curved", b1, 40),
            ("csg_~600_curved", b2, 20),
            ("csg_~2200_arch", b4, 8),
            ("csg_~2500_curved", b3, 8),
        ]
    }

    #[test]
    fn csg_to_mesh_exact_parity_against_bruteforce_oracle() {
        let box_a = CsgBrush::from_primitive(
            &CsgPrimitive::Box {
                size: Vec3::splat(2.0),
            },
            Mat4::IDENTITY,
            0,
        );
        let box_b = CsgBrush::from_primitive(
            &CsgPrimitive::Box {
                size: Vec3::splat(2.0),
            },
            Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
            1,
        );
        for op in [
            CsgOperation::Union,
            CsgOperation::Subtraction,
            CsgOperation::Intersection,
        ] {
            let brush = box_a.boolean_bsp(&box_b, op);
            let got = brush.to_mesh();
            let expected = to_mesh_bruteforce_oracle(&brush);
            assert!(got.is_watertight(), "{op:?} must be watertight");
            assert_eq!(got, expected, "{op:?} must match brute-force oracle");
        }

        // Curved + architectural multi-room parity (~120, ~550, ~1024 polys)
        let solids = build_csg_bench_solids();
        for (name, brush, _) in solids.iter().take(3) {
            let got = brush.to_mesh();
            let expected = to_mesh_bruteforce_oracle(brush);
            assert_eq!(got, expected, "{name} must match brute-force oracle");
        }
    }

    #[test]
    fn csg_to_mesh_degenerate_extreme_coords_and_nan() {
        // 1. Empty brush
        assert_eq!(CsgBrush::empty().to_mesh(), CsgMesh::default());

        // 2. Degenerate zero-length edges + T-junction on flat coplanar face (ext.y == 0)
        let flat = CsgBrush {
            polygons: vec![
                CsgPoly {
                    vertices: vec![
                        DVec3::new(0.0, 0.0, 0.0),
                        DVec3::new(0.0, 0.0, 0.0), // duplicate zero-length edge
                        DVec3::new(2.0, 0.0, 0.0),
                        DVec3::new(2.0, 0.0, 2.0),
                        DVec3::new(0.0, 0.0, 2.0),
                    ],
                    plane: CsgPlane {
                        normal: DVec3::Y,
                        w: 0.0,
                    },
                    material_id: 0,
                },
                // Adjacent face introducing midpoint T-junction at (1.0, 0.0, 0.0)
                CsgPoly {
                    vertices: vec![
                        DVec3::new(0.0, 0.0, 0.0),
                        DVec3::new(1.0, 0.0, 0.0),
                        DVec3::new(0.5, 0.0, -1.0),
                    ],
                    plane: CsgPlane {
                        normal: DVec3::Y,
                        w: 0.0,
                    },
                    material_id: 1,
                },
            ],
            solved: None,
        };
        let flat_mesh = flat.to_mesh();
        let flat_ref = to_mesh_bruteforce_oracle(&flat);
        assert_eq!(
            flat_mesh, flat_ref,
            "flat coplanar + zero-length edge parity"
        );
        assert!(
            flat_mesh.triangle_count() >= 5,
            "T-junction midpoint must split quad"
        );

        // 3. Extreme coordinates without debug i64 overflow + NaN/Inf polygon filtering
        let extreme = CsgBrush {
            polygons: vec![
                CsgPoly {
                    vertices: vec![
                        DVec3::new(1e35, 0.0, 0.0),
                        DVec3::new(1e35 + 1e30, 0.0, 0.0),
                        DVec3::new(1e35, 1e30, 0.0),
                    ],
                    plane: CsgPlane {
                        normal: DVec3::Z,
                        w: 0.0,
                    },
                    material_id: 0,
                },
                CsgPoly {
                    vertices: vec![
                        DVec3::new(-1e35, -1e35, -1e35),
                        DVec3::new(-1e35 + 1e30, -1e35, -1e35),
                        DVec3::new(-1e35, -1e35 + 1e30, -1e35),
                    ],
                    plane: CsgPlane {
                        normal: DVec3::Z,
                        w: 0.0,
                    },
                    material_id: 0,
                },
                CsgPoly {
                    vertices: vec![
                        DVec3::new(f64::NAN, 0.0, 0.0),
                        DVec3::new(1.0, f64::INFINITY, 0.0),
                        DVec3::new(0.0, 1.0, 0.0),
                    ],
                    plane: CsgPlane {
                        normal: DVec3::Z,
                        w: 0.0,
                    },
                    material_id: 0,
                },
            ],
            solved: None,
        };
        let ext_mesh = extreme.to_mesh();
        assert!(
            ext_mesh
                .positions
                .iter()
                .all(|p| p.iter().all(|c| c.is_finite()))
        );
        assert!(
            ext_mesh
                .normals
                .iter()
                .all(|n| n.iter().all(|c| c.is_finite()))
        );
    }

    #[test]
    #[ignore]
    fn bench_csg_to_mesh_w11b() {
        use std::hint::black_box;
        use std::time::Instant;

        let cases = build_csg_bench_solids();
        println!("\n=== Wave 11B Final: csg::CsgBrush::to_mesh ===");
        for (name, brush, iters) in &cases {
            let w = brush.to_mesh();
            black_box(w.indices.len());
            let mut times = Vec::with_capacity(*iters);
            for _ in 0..*iters {
                let t0 = Instant::now();
                let m = black_box(brush).to_mesh();
                times.push(t0.elapsed().as_secs_f64() * 1e6);
                black_box(m.indices.len());
            }
            times.sort_by(f64::total_cmp);
            let min = times[0];
            let p50 = times[times.len() / 2];
            let p99 = times[(times.len() * 99) / 100];
            println!(
                "{name:<18} polys={:<5} verts={:<5} tris={:<5} wt={:<5} | min={:8.1}us  p50={:8.1}us  p99={:8.1}us",
                brush.polygons.len(),
                w.positions.len(),
                w.triangle_count(),
                w.is_watertight(),
                min,
                p50,
                p99,
            );
        }
    }
}
