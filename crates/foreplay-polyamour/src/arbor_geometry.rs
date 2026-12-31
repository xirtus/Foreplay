// SPDX-License-Identifier: MPL-2.0
//! Polyamour Botanical Geometry, Light-Field Chebyshev-KAN, EigenFoliage SVD,
//! Point-Cloud Inverse DNA Fitting & Koopman Wind Mode Fitting
//! (`foreplay-polyamour::arbor_geometry`).
//!
//! Pure-Rust, `MPL-2.0`, zero-`unsafe` botanical geometry & ML compression kernels:
//! 1. **Hanson & Ma Parallel Transport Frames (PTF)**: twist-free 3D branch/root/vine framing
//!    along inflection-heavy splines (`parallel_transport_frames`).
//! 2. **Continuous Plaited Watertight Branch Forks on `HalfEdgeMesh`**: multi-strand sinusoidal
//!    plaited bark sweeping + manifold topological bifurcation bridge (`build_plaited_branch_fork_mesh`).
//! 3. **`ez-tree` Proportional LOD Decimation (`ProportionalFloraLodConfig`)**: proportional
//!    `section_stride`, `segment_factor`, `leaf_stride`, and `leaf_scale` coverage compensation
//!    feeding `QemMeshSimplifier` + `cluster_mesh_to_meshlets`.
//! 4. **`SeedThree` Coverage-Preserving Mips & Multi-Channel Flora Atlas Packer**:
//!    alpha-coverage-preserving mip chain (`alpha_coverage_mip_chain`) and multi-channel
//!    `_albedo` / `_normal` / `_roughness` / `_translucency` / `_uv_nectar` atlas packer.
//! 5. **`EigenFoliage` PCA/SVD Basis Cluster Compressor**: deterministic power-iteration SVD
//!    producing orthogonal basis templates + `8 B` `EigenFoliageWeight8` (`[i8; 8]`) instances.
//! 6. **Moonshot #2 — `4D Light-Field Chebyshev-KAN` (`LightFieldKan2KiB`)**: distills
//!    `(view_dir, sun_dir) -> (albedo, normal, parallax_depth, alpha, backlit_sss)` into a
//!    `<= 2 KiB` IEEE-754 `f16`-quantized Chebyshev-KAN weight vector.
//! 7. **Moonshot #8 — Point-Cloud-to-`FloraGenome` Inverse DNA Fitter** (`invert_point_cloud_to_dna`)
//!    recovering continuous morphospace DNA + `StandCrownEnvelope`.
//! 8. **Offline Koopman Spectral Wind Mode Fitter** (`fit_koopman_flora_modes`) fitting
//!    16-sample damped oscillation trajectories into `64 B` `KoopmanWindModes64`.

use std::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::mesh::{HalfEdgeMesh, PolyMesh};
use crate::qem_impostor_baker::{
    BakedMeshletCluster, BakedOctahedralImpostorSheet, OctahedralProjectionMode, QemIndexedMesh,
    QemMeshSimplifier, QemSimplifierConfig, cluster_mesh_to_meshlets,
};

// ============================================================================
// 1. Hanson & Ma Parallel Transport Frames (PTF)
// ============================================================================

/// Twist-free orthonormal Bishop / Hanson-Ma parallel transport frame along a 3D curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParallelTransportFrame {
    /// Curve point position in object space.
    pub origin: Vec3,
    /// Unit forward tangent along the curve (`normal.cross(binormal)`).
    pub tangent: Vec3,
    /// Parallel-transported unit normal vector (inflection-flip free).
    pub normal: Vec3,
    /// Parallel-transported unit binormal (`tangent.cross(normal)`).
    pub binormal: Vec3,
    /// Cumulative arc length from start of curve.
    pub arc_length: f32,
}

/// Computes twist-free Hanson & Ma Parallel Transport Frames (PTF) along `points`.
///
/// Unlike Frenet-Serret frames, PTF never flips $180^\circ$ across inflection points
/// where curvature passes through zero.
#[must_use]
pub fn parallel_transport_frames(
    points: &[Vec3],
    initial_normal: Option<Vec3>,
) -> Vec<ParallelTransportFrame> {
    parallel_transport_frames_with_twist(points, initial_normal, 0.0)
}

/// Computes Hanson & Ma Parallel Transport Frames with optional controlled organic twist
/// (`twist_radians_per_meter`) accumulated smoothly along arc length.
#[must_use]
pub fn parallel_transport_frames_with_twist(
    points: &[Vec3],
    initial_normal: Option<Vec3>,
    twist_radians_per_meter: f32,
) -> Vec<ParallelTransportFrame> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let t = Vec3::Y;
        let normal = orthonormal_perp(t, initial_normal);
        let binormal = t.cross(normal).normalize_or_zero();
        return vec![ParallelTransportFrame {
            origin: points[0],
            tangent: t,
            normal,
            binormal,
            arc_length: 0.0,
        }];
    }

    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let raw = if i == 0 {
            points[1] - points[0]
        } else if i + 1 == n {
            points[n - 1] - points[n - 2]
        } else {
            let d0 = (points[i] - points[i - 1]).normalize_or_zero();
            let d1 = (points[i + 1] - points[i]).normalize_or_zero();
            let avg = d0 + d1;
            if avg.length_squared() > 1e-10 {
                avg
            } else {
                points[i + 1] - points[i - 1]
            }
        };
        let unit = if raw.length_squared() > 1e-12 {
            raw.normalize()
        } else {
            tangents.last().copied().unwrap_or(Vec3::Y)
        };
        tangents.push(unit);
    }

    let mut frames = Vec::with_capacity(n);
    let mut base_normal = orthonormal_perp(tangents[0], initial_normal);
    let mut arc_length = 0.0f32;

    frames.push(ParallelTransportFrame {
        origin: points[0],
        tangent: tangents[0],
        normal: base_normal,
        binormal: tangents[0].cross(base_normal).normalize_or_zero(),
        arc_length: 0.0,
    });

    for i in 1..n {
        let seg_len = points[i].distance(points[i - 1]);
        arc_length += seg_len;
        let t_prev = tangents[i - 1];
        let t_curr = tangents[i];

        let dot = t_prev.dot(t_curr).clamp(-1.0, 1.0);
        if dot < -0.999_9 {
            // Antiparallel fallback: reflect across an orthogonal axis.
            let perp = orthonormal_perp(t_prev, Some(base_normal));
            let rot = Quat::from_axis_angle(perp, PI);
            base_normal = rot * base_normal;
        } else if dot < 0.999_999 {
            let rot = Quat::from_rotation_arc(t_prev, t_curr);
            base_normal = rot * base_normal;
        }

        // Re-orthonormalize via Gram-Schmidt against `t_curr` to prevent drift.
        base_normal = (base_normal - t_curr * base_normal.dot(t_curr)).normalize_or_zero();
        if base_normal.length_squared() <= 1e-10 {
            base_normal = orthonormal_perp(t_curr, None);
        }
        let base_binormal = t_curr.cross(base_normal).normalize_or_zero();

        let (final_normal, final_binormal) = if twist_radians_per_meter.abs() > 1e-8 {
            let angle = twist_radians_per_meter * arc_length;
            let (s, c) = angle.sin_cos();
            let rn = (base_normal * c + base_binormal * s).normalize_or_zero();
            let rb = t_curr.cross(rn).normalize_or_zero();
            (rn, rb)
        } else {
            (base_normal, base_binormal)
        };

        frames.push(ParallelTransportFrame {
            origin: points[i],
            tangent: t_curr,
            normal: final_normal,
            binormal: final_binormal,
            arc_length,
        });
    }

    frames
}

#[inline]
fn orthonormal_perp(tangent: Vec3, hint: Option<Vec3>) -> Vec3 {
    let t = tangent.normalize_or_zero();
    if let Some(h) = hint {
        let proj = h - t * h.dot(t);
        if proj.length_squared() > 1e-8 {
            return proj.normalize();
        }
    }
    let fallback = if t.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let proj = fallback - t * fallback.dot(t);
    if proj.length_squared() > 1e-8 {
        proj.normalize()
    } else {
        Vec3::Z
    }
}

// ============================================================================
// 2. Continuous Plaited Watertight Branch Forks on HalfEdgeMesh
// ============================================================================

/// Configuration for sinusoidal plaited bark ridges and UV generation along swept branches.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlaitedBarkConfig {
    /// Number of radial vertices around the child branch cross-section.
    /// For fork generation, `parent_radial_segments` and portal geometry align to `2 * (w + h)`.
    pub radial_segments: usize,
    /// Number of sinusoidal bark strands (`0` disables ridges).
    pub strand_count: u32,
    /// Radial amplitude of plaited sinusoidal bark ridges in object units.
    pub ridge_amplitude: f32,
    /// Total helical twist along the branch in full turns.
    pub twist_turns: f32,
    /// Vertical UV scale factor (`v = arc_length * uv_v_scale`).
    pub uv_v_scale: f32,
}

impl Default for PlaitedBarkConfig {
    fn default() -> Self {
        Self {
            radial_segments: 8,
            strand_count: 5,
            ridge_amplitude: 0.03,
            twist_turns: 0.75,
            uv_v_scale: 1.0,
        }
    }
}

/// Specification for a single watertight bifurcated trunk-to-bough fork.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaitedBranchForkSpec {
    /// Trunk centerline points (`len >= 4`).
    pub parent_spine: Vec<Vec3>,
    /// Trunk radii per spine point (same length as `parent_spine`).
    pub parent_radii: Vec<f32>,
    /// Child branch centerline points (`len >= 2`), starting near or on the parent fork collar.
    pub child_spine: Vec<Vec3>,
    /// Child radii per spine point (same length as `child_spine`).
    pub child_radii: Vec<f32>,
    /// Starting ring index on `parent_spine` (`1 <= fork_ring_index <= parent_spine.len() - 3`)
    /// where a `2 x 2` quad portal (`8` boundary edges) opens into the child branch.
    pub fork_ring_index: usize,
    /// Starting angular sector on the parent ring for the portal.
    pub fork_sector_index: usize,
    /// Radial segments around the parent trunk (`>= 6`, default `12`).
    pub parent_radial_segments: usize,
    /// Plaited bark ridge and UV settings.
    pub bark: PlaitedBarkConfig,
    /// Material slot for the wood surface.
    pub material_slot: u16,
}

/// Sweeps a single watertight, UV-continuous plaited tube along `spine` using PTF framing.
#[must_use]
pub fn sweep_plaited_branch_tube(
    spine: &[Vec3],
    radii: &[f32],
    bark: &PlaitedBarkConfig,
    material_slot: u16,
    cap_ends: bool,
) -> PolyMesh {
    let mut mesh = PolyMesh::new();
    if spine.len() < 2 || radii.len() != spine.len() {
        return mesh;
    }

    let radial_segs = bark.radial_segments.max(4);
    let frames = parallel_transport_frames(spine, None);
    let total_len = frames.last().map_or(1.0, |f| f.arc_length.max(1e-4));
    let twist_rate = bark.twist_turns * TAU / total_len;

    let mut rings = Vec::with_capacity(frames.len());
    for (r_idx, frame) in frames.iter().enumerate() {
        let base_r = radii[r_idx].max(1e-4);
        let mut ring = Vec::with_capacity(radial_segs);
        for j in 0..radial_segs {
            let theta = TAU * (j as f32) / (radial_segs as f32);
            let ridge = if bark.strand_count > 0 && bark.ridge_amplitude.abs() > 1e-7 {
                let phase = (bark.strand_count as f32) * (theta + twist_rate * frame.arc_length);
                bark.ridge_amplitude * phase.sin()
            } else {
                0.0
            };
            let r = (base_r + ridge).max(1e-4);
            let offset = frame.normal * (r * theta.cos()) + frame.binormal * (r * theta.sin());
            ring.push(mesh.add_vertex(frame.origin + offset));
        }
        rings.push(ring);
    }

    for r_idx in 0..(frames.len() - 1) {
        let v0 = frames[r_idx].arc_length * bark.uv_v_scale;
        let v1 = frames[r_idx + 1].arc_length * bark.uv_v_scale;
        for j in 0..radial_segs {
            let j_next = (j + 1) % radial_segs;
            let u0 = (j as f32) / (radial_segs as f32);
            let u1 = ((j + 1) as f32) / (radial_segs as f32);
            mesh.add_face(
                vec![
                    rings[r_idx][j],
                    rings[r_idx][j_next],
                    rings[r_idx + 1][j_next],
                    rings[r_idx + 1][j],
                ],
                vec![[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
                true,
                material_slot,
            );
        }
    }

    if cap_ends {
        let base_cap: Vec<u32> = rings[0].iter().copied().rev().collect();
        let base_uvs = vec![[0.5, 0.0]; base_cap.len()];
        mesh.add_face(base_cap, base_uvs, false, material_slot);

        let last_ring = &rings[rings.len() - 1];
        let tip_cap = last_ring.clone();
        let tip_uvs = vec![[0.5, 1.0]; tip_cap.len()];
        mesh.add_face(tip_cap, tip_uvs, false, material_slot);
    }

    mesh
}

/// Builds a continuous, watertight, 2-manifold trunk-to-bough bifurcation on `PolyMesh`
/// and validates its topology via [`HalfEdgeMesh`].
///
/// Opens a `w × h` quad portal on the parent trunk (`8`-vertex loop for `2 × 2` patch),
/// bridges it with consistent outward winding into the child branch's PTF-swept rings,
/// preserves continuous sinusoidal plaited bark ridges and UVs, and caps ends when `cap_ends`
/// is `true` so `he.is_manifold() && he.boundary_edges().is_empty()`.
#[must_use]
pub fn build_plaited_branch_fork_mesh(
    spec: &PlaitedBranchForkSpec,
    cap_ends: bool,
) -> (PolyMesh, HalfEdgeMesh) {
    let mut mesh = PolyMesh::new();
    if spec.parent_spine.len() < 4
        || spec.parent_radii.len() != spec.parent_spine.len()
        || spec.child_spine.len() < 2
        || spec.child_radii.len() != spec.child_spine.len()
    {
        let he = HalfEdgeMesh::from_polymesh(&mesh);
        return (mesh, he);
    }

    let parent_segs = spec.parent_radial_segments.max(6);
    let portal_w = 2usize.min(parent_segs - 2);
    let portal_h = 2usize.min(spec.parent_spine.len() - 2);
    let k0 = spec
        .fork_ring_index
        .clamp(1, spec.parent_spine.len() - 1 - portal_h);
    let j0 = spec.fork_sector_index % parent_segs;

    let parent_frames = parallel_transport_frames(&spec.parent_spine, None);
    let p_total_len = parent_frames.last().map_or(1.0, |f| f.arc_length.max(1e-4));
    let p_twist = spec.bark.twist_turns * TAU / p_total_len;

    // 1. Emit parent trunk rings.
    let mut parent_rings = Vec::with_capacity(parent_frames.len());
    for (r_idx, frame) in parent_frames.iter().enumerate() {
        let base_r = spec.parent_radii[r_idx].max(1e-4);
        let mut ring = Vec::with_capacity(parent_segs);
        for j in 0..parent_segs {
            let theta = TAU * (j as f32) / (parent_segs as f32);
            let ridge = if spec.bark.strand_count > 0 && spec.bark.ridge_amplitude.abs() > 1e-7 {
                let phase = (spec.bark.strand_count as f32) * (theta + p_twist * frame.arc_length);
                spec.bark.ridge_amplitude * phase.sin()
            } else {
                0.0
            };
            let r = (base_r + ridge).max(1e-4);
            let offset = frame.normal * (r * theta.cos()) + frame.binormal * (r * theta.sin());
            ring.push(mesh.add_vertex(frame.origin + offset));
        }
        parent_rings.push(ring);
    }

    let in_portal = |r_idx: usize, s_idx: usize| -> bool {
        if r_idx < k0 || r_idx >= k0 + portal_h {
            return false;
        }
        let rel_s = (s_idx + parent_segs - j0) % parent_segs;
        rel_s < portal_w
    };

    // 2. Emit parent quads outside the portal window.
    for r_idx in 0..(parent_frames.len() - 1) {
        let v0 = parent_frames[r_idx].arc_length * spec.bark.uv_v_scale;
        let v1 = parent_frames[r_idx + 1].arc_length * spec.bark.uv_v_scale;
        for j in 0..parent_segs {
            if in_portal(r_idx, j) {
                continue;
            }
            let j_next = (j + 1) % parent_segs;
            let u0 = (j as f32) / (parent_segs as f32);
            let u1 = ((j + 1) as f32) / (parent_segs as f32);
            mesh.add_face(
                vec![
                    parent_rings[r_idx][j],
                    parent_rings[r_idx][j_next],
                    parent_rings[r_idx + 1][j_next],
                    parent_rings[r_idx + 1][j],
                ],
                vec![[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
                true,
                spec.material_slot,
            );
        }
    }

    // 3. Collect the exact closed portal boundary loop in the kept-parent directed orientation:
    //    Bottom (r = k0): j0 + portal_w -> ... -> j0
    //    Left   (j = j0): k0 -> ... -> k0 + portal_h
    //    Top    (r = k0 + portal_h): j0 -> ... -> j0 + portal_w
    //    Right  (j = j0 + portal_w): k0 + portal_h -> ... -> k0
    let mut portal_loop = Vec::with_capacity(2 * (portal_w + portal_h));
    for step in 0..portal_w {
        let j = (j0 + portal_w - step) % parent_segs;
        portal_loop.push(parent_rings[k0][j]);
    }
    for step in 0..portal_h {
        let r = k0 + step;
        portal_loop.push(parent_rings[r][j0]);
    }
    for step in 0..portal_w {
        let j = (j0 + step) % parent_segs;
        portal_loop.push(parent_rings[k0 + portal_h][j]);
    }
    for step in 0..portal_h {
        let r = k0 + portal_h - step;
        let j_right = (j0 + portal_w) % parent_segs;
        portal_loop.push(parent_rings[r][j_right]);
    }

    let portal_len = portal_loop.len();
    let portal_center = portal_loop
        .iter()
        .map(|&vi| mesh.positions[vi as usize])
        .fold(Vec3::ZERO, |acc, p| acc + p)
        / (portal_len as f32);

    // 4. Frame child branch starting from the portal normal direction for twist-free alignment.
    let child_frames = parallel_transport_frames(&spec.child_spine, None);
    let c_total_len = child_frames.last().map_or(1.0, |f| f.arc_length.max(1e-4));
    let c_twist = spec.bark.twist_turns * TAU / c_total_len;
    let v_fork_base = parent_frames[k0].arc_length * spec.bark.uv_v_scale;

    // Align child ring 0 azimuth with portal_loop[0] so bridge quads do not twist!
    let p0_dir = (mesh.positions[portal_loop[0] as usize] - portal_center).normalize_or_zero();
    let f0 = &child_frames[0];
    let p0_angle = p0_dir.dot(f0.binormal).atan2(p0_dir.dot(f0.normal));

    let mut child_rings = Vec::with_capacity(child_frames.len());
    for (r_idx, frame) in child_frames.iter().enumerate() {
        let base_r = spec.child_radii[r_idx].max(1e-4);
        let mut ring = Vec::with_capacity(portal_len);
        for m in 0..portal_len {
            // Clockwise ordering around +T_child matches the kept-parent portal_loop orientation.
            let theta = p0_angle - TAU * (m as f32) / (portal_len as f32);
            let ridge = if spec.bark.strand_count > 0 && spec.bark.ridge_amplitude.abs() > 1e-7 {
                let phase = (spec.bark.strand_count as f32) * (theta + c_twist * frame.arc_length);
                spec.bark.ridge_amplitude * phase.sin()
            } else {
                0.0
            };
            let r = (base_r + ridge).max(1e-4);
            let offset = frame.normal * (r * theta.cos()) + frame.binormal * (r * theta.sin());
            ring.push(mesh.add_vertex(frame.origin + offset));
        }
        child_rings.push(ring);
    }

    // 5. Bridge portal_loop -> child_rings[0] with reverse portal edges so directed edges match 1-to-1.
    let v_child0 = v_fork_base + child_frames[0].arc_length * spec.bark.uv_v_scale;
    for m in 0..portal_len {
        let m_next = (m + 1) % portal_len;
        let u0 = (m as f32) / (portal_len as f32);
        let u1 = ((m + 1) as f32) / (portal_len as f32);
        mesh.add_face(
            vec![
                portal_loop[m_next],
                portal_loop[m],
                child_rings[0][m],
                child_rings[0][m_next],
            ],
            vec![
                [u1, v_fork_base],
                [u0, v_fork_base],
                [u0, v_child0],
                [u1, v_child0],
            ],
            true,
            spec.material_slot,
        );
    }

    // 6. Emit child branch tube rings.
    for r_idx in 0..(child_frames.len() - 1) {
        let v0 = v_fork_base + child_frames[r_idx].arc_length * spec.bark.uv_v_scale;
        let v1 = v_fork_base + child_frames[r_idx + 1].arc_length * spec.bark.uv_v_scale;
        for m in 0..portal_len {
            let m_next = (m + 1) % portal_len;
            let u0 = (m as f32) / (portal_len as f32);
            let u1 = ((m + 1) as f32) / (portal_len as f32);
            mesh.add_face(
                vec![
                    child_rings[r_idx][m_next],
                    child_rings[r_idx][m],
                    child_rings[r_idx + 1][m],
                    child_rings[r_idx + 1][m_next],
                ],
                vec![[u1, v0], [u0, v0], [u0, v1], [u1, v1]],
                true,
                spec.material_slot,
            );
        }
    }

    // 7. Manifold end caps when requested.
    if cap_ends {
        let p_base_cap: Vec<u32> = parent_rings[0].iter().copied().rev().collect();
        mesh.add_face(
            p_base_cap.clone(),
            vec![[0.5, 0.0]; p_base_cap.len()],
            false,
            spec.material_slot,
        );

        let p_tip_cap = parent_rings[parent_rings.len() - 1].clone();
        mesh.add_face(
            p_tip_cap.clone(),
            vec![[0.5, 1.0]; p_tip_cap.len()],
            false,
            spec.material_slot,
        );

        let c_tip_cap: Vec<u32> = child_rings[child_rings.len() - 1]
            .iter()
            .copied()
            .rev()
            .collect();
        mesh.add_face(
            c_tip_cap.clone(),
            vec![[0.5, 1.0]; c_tip_cap.len()],
            false,
            spec.material_slot,
        );
    }

    let he = HalfEdgeMesh::from_polymesh(&mesh);
    (mesh, he)
}

// ============================================================================
// 3. ez-tree Proportional LOD Decimation
// ============================================================================

/// Configuration for `ez-tree` proportional botanical LOD decimation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProportionalFloraLodConfig {
    /// Keep 1 in every `section_stride` branch centerline rings (endpoints always kept).
    pub section_stride: usize,
    /// Scale factor for radial segment count per ring (`<= 1.0`, clamped to at least 3 segments).
    pub segment_factor: f32,
    /// Keep 1 in every `leaf_stride` leaf/needle cards.
    pub leaf_stride: usize,
    /// Scale factor applied to surviving leaf cards (`<= 0.0` uses `sqrt(leaf_stride)` coverage match).
    pub leaf_scale: f32,
    /// Optional QEM triangle ratio applied after proportional decimation (`1.0` keeps all).
    pub qem_target_ratio: f32,
}

impl Default for ProportionalFloraLodConfig {
    fn default() -> Self {
        Self {
            section_stride: 1,
            segment_factor: 1.0,
            leaf_stride: 1,
            leaf_scale: 1.0,
            qem_target_ratio: 1.0,
        }
    }
}

impl ProportionalFloraLodConfig {
    /// Standard proportional LOD presets (`0` = full, `1` = medium, `2` = far, `3` = silhouette).
    #[must_use]
    pub fn for_lod(lod_index: u8) -> Self {
        match lod_index {
            0 => Self::default(),
            1 => Self {
                section_stride: 2,
                segment_factor: 0.75,
                leaf_stride: 2,
                leaf_scale: 2.0f32.sqrt(),
                qem_target_ratio: 0.75,
            },
            2 => Self {
                section_stride: 3,
                segment_factor: 0.55,
                leaf_stride: 4,
                leaf_scale: 2.0,
                qem_target_ratio: 0.50,
            },
            _ => Self {
                section_stride: 4,
                segment_factor: 0.40,
                leaf_stride: 8,
                leaf_scale: 8.0f32.sqrt(),
                qem_target_ratio: 0.35,
            },
        }
    }

    /// Effective leaf scale ensuring canopy silhouette coverage never pops across LOD transitions.
    #[must_use]
    pub fn effective_leaf_scale(&self) -> f32 {
        if self.leaf_scale > 0.0 {
            self.leaf_scale
        } else {
            (self.leaf_stride.max(1) as f32).sqrt()
        }
    }
}

/// Branch polyline + radius profile for proportional flora LOD decimation.
#[derive(Clone, Debug, PartialEq)]
pub struct FloraBranchInput {
    pub spine: Vec<Vec3>,
    pub radii: Vec<f32>,
    pub radial_segments: usize,
    pub material_slot: u16,
}

/// Single leaf/needle card quad instance for proportional flora LOD decimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloraLeafCard {
    pub center: Vec3,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub width: f32,
    pub height: f32,
    pub material_slot: u16,
}

/// Output of [`decimate_flora_lod`] ready for GPU meshlet rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct ProportionalFloraLodResult {
    pub mesh: QemIndexedMesh,
    pub meshlets: Vec<BakedMeshletCluster>,
    pub surviving_leaf_count: usize,
    pub total_leaf_area: f32,
    pub qem_geometric_error: f64,
}

/// Performs `ez-tree` proportional LOD decimation on branches + leaf cards, feeds the result
/// through [`QemMeshSimplifier`] (when `qem_target_ratio < 1.0`), and packs into `<= 64v / <= 124t`
/// [`BakedMeshletCluster`]s.
#[must_use]
pub fn decimate_flora_lod(
    branches: &[FloraBranchInput],
    leaves: &[FloraLeafCard],
    config: &ProportionalFloraLodConfig,
    qem_config: &QemSimplifierConfig,
) -> ProportionalFloraLodResult {
    let mut poly = PolyMesh::new();
    let stride = config.section_stride.max(1);
    let seg_factor = config.segment_factor.clamp(0.2, 1.0);

    for branch in branches {
        if branch.spine.len() < 2 || branch.radii.len() != branch.spine.len() {
            continue;
        }
        let mut sub_spine = Vec::new();
        let mut sub_radii = Vec::new();
        let last = branch.spine.len() - 1;
        for (i, (&p, &r)) in branch.spine.iter().zip(branch.radii.iter()).enumerate() {
            if i == 0 || i == last || i % stride == 0 {
                sub_spine.push(p);
                sub_radii.push(r);
            }
        }
        let target_segs = ((branch.radial_segments as f32) * seg_factor)
            .round()
            .max(3.0) as usize;
        let bark = PlaitedBarkConfig {
            radial_segments: target_segs,
            strand_count: 0,
            ridge_amplitude: 0.0,
            twist_turns: 0.0,
            uv_v_scale: 1.0,
        };
        let branch_mesh =
            sweep_plaited_branch_tube(&sub_spine, &sub_radii, &bark, branch.material_slot, false);
        append_polymesh(&mut poly, &branch_mesh);
    }

    let leaf_stride = config.leaf_stride.max(1);
    let leaf_scale = config.effective_leaf_scale();
    let mut surviving_leaf_count = 0usize;
    let mut total_leaf_area = 0.0f32;

    for (idx, leaf) in leaves.iter().enumerate() {
        if idx % leaf_stride != 0 {
            continue;
        }
        let n = leaf.normal.normalize_or_zero();
        let t = (leaf.tangent - n * leaf.tangent.dot(n)).normalize_or_zero();
        let t = if t.length_squared() > 1e-8 {
            t
        } else {
            orthonormal_perp(n, None)
        };
        let b = n.cross(t).normalize_or_zero();

        let hw = leaf.width * 0.5 * leaf_scale;
        let hh = leaf.height * 0.5 * leaf_scale;
        total_leaf_area += (2.0 * hw) * (2.0 * hh);
        surviving_leaf_count += 1;

        let v0 = poly.add_vertex(leaf.center - t * hw - b * hh);
        let v1 = poly.add_vertex(leaf.center + t * hw - b * hh);
        let v2 = poly.add_vertex(leaf.center + t * hw + b * hh);
        let v3 = poly.add_vertex(leaf.center - t * hw + b * hh);
        poly.add_face(
            vec![v0, v1, v2, v3],
            vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            false,
            leaf.material_slot,
        );
    }

    let indexed = QemIndexedMesh::from_polymesh(&poly);
    let (final_mesh, qem_err) = if config.qem_target_ratio < 0.999 && indexed.triangle_count() > 4 {
        let target_tris = ((indexed.triangle_count() as f32) * config.qem_target_ratio)
            .round()
            .max(4.0) as usize;
        QemMeshSimplifier::simplify_to_target(&indexed, target_tris, qem_config)
    } else {
        (indexed, 0.0)
    };

    let meshlets = cluster_mesh_to_meshlets(&final_mesh);
    ProportionalFloraLodResult {
        mesh: final_mesh,
        meshlets,
        surviving_leaf_count,
        total_leaf_area,
        qem_geometric_error: qem_err,
    }
}

fn append_polymesh(dst: &mut PolyMesh, src: &PolyMesh) {
    let base = dst.positions.len() as u32;
    dst.positions.extend_from_slice(&src.positions);
    for face in &src.faces {
        let verts = face.verts.iter().map(|&v| base + v).collect();
        dst.add_face(verts, face.uvs.clone(), face.smooth, face.material_slot);
    }
}

// ============================================================================
// 4. SeedThree Coverage-Preserving Mips & Multi-Channel Flora Atlas Packer
// ============================================================================

/// Single RGBA8 mipmap level emitted by [`alpha_coverage_mip_chain`].
#[derive(Clone, Debug, PartialEq)]
pub struct FloraMipLevel {
    pub level: u32,
    pub width: u32,
    pub height: u32,
    /// Packed RGBA8 texels (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
    /// Measured fraction of texels passing `alpha >= alpha_cutoff`.
    pub alpha_coverage: f32,
}

/// Computes an alpha-coverage-preserving mipmap chain (`SeedThree` / `foliage-mips`)
/// from a base RGBA8 texture using linear-space alpha-weighted filtering, stochastic needle
/// sub-sampling (`fineness`), and tie-clamped per-quadrant histogram scaling (`max_scale = 1.65`).
#[must_use]
pub fn alpha_coverage_mip_chain(
    base_rgba: &[u8],
    width: u32,
    height: u32,
    alpha_cutoff: f32,
) -> Vec<FloraMipLevel> {
    alpha_coverage_mip_chain_tie_clamped(base_rgba, width, height, alpha_cutoff, 1.65)
}

/// Tie-clamped, stochastic needle-aware coverage-preserving mipmap chain (`max_scale = 1.65` default).
#[must_use]
pub fn alpha_coverage_mip_chain_tie_clamped(
    base_rgba: &[u8],
    width: u32,
    height: u32,
    alpha_cutoff: f32,
    max_scale: f32,
) -> Vec<FloraMipLevel> {
    if width == 0 || height == 0 || base_rgba.len() != (width * height * 4) as usize {
        return Vec::new();
    }

    let cutoff = alpha_cutoff.clamp(0.01, 0.99);
    let cutoff_u8 = (cutoff * 255.0).ceil().clamp(1.0, 254.0) as u8;
    let scale_cap = max_scale.max(1.0);
    let measure_coverage = |rgba: &[u8]| -> f32 {
        let total = (rgba.len() / 4).max(1);
        let pass = rgba.chunks_exact(4).filter(|px| px[3] >= cutoff_u8).count();
        pass as f32 / total as f32
    };

    let target_coverage = measure_coverage(base_rgba);
    let mut chain = Vec::new();
    chain.push(FloraMipLevel {
        level: 0,
        width,
        height,
        rgba8: base_rgba.to_vec(),
        alpha_coverage: target_coverage,
    });

    // Square power-of-two textures >= 16 use exact quadrant fineness + stochastic needle sub-sampling
    if width == height && width.is_power_of_two() && width >= 16 {
        let size = width as usize;
        let half = size / 2;
        let mut linear = [0.0f32; 256];
        for (i, slot) in linear.iter_mut().enumerate() {
            let x = i as f32 / 255.0;
            *slot = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
        }
        let mut srgb = [0u8; 4097];
        for (i, slot) in srgb.iter_mut().enumerate() {
            let x = i as f32 / 4096.0;
            let v = if x <= 0.0031308 {
                12.92 * x
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            *slot = (255.0 * v).round().clamp(0.0, 255.0) as u8;
        }

        // Measure per-quadrant edge-to-solid fineness (0 = broadleaf, up to 0.85 = fine conifer needles)
        let mut edges = [0u32; 4];
        let mut solid = [0u32; 4];
        let mut quad_cov = [0u32; 4];
        for y in 0..size {
            for x in 0..size {
                let i = (y * size + x) * 4 + 3;
                let tile = usize::from(x >= half) + 2 * usize::from(y >= half);
                let on = base_rgba[i] >= cutoff_u8;
                if on {
                    solid[tile] += 1;
                    quad_cov[tile] += 1;
                }
                if (x % half) != 0 && on != (base_rgba[i - 4] >= cutoff_u8) {
                    edges[tile] += 1;
                }
            }
        }
        let f_scale = size as f32 / 512.0;
        let mut fine = [0.0f32; 4];
        for tile in 0..4 {
            if solid[tile] > 0 {
                let val = ((edges[tile] as f32 * f_scale) / solid[tile] as f32 - 0.07) / 0.10;
                fine[tile] = 0.85 * val.clamp(0.0, 1.0);
            }
        }
        let broad = fine.iter().all(|&a| a == 0.0);
        let mut sharp = base_rgba.to_vec();
        let mut current: Vec<u8> = base_rgba.to_vec();
        let mut n = size / 2;
        let mut level = 1u32;

        while n >= 1 {
            let mut next = vec![0u8; n * n * 4];
            let stride = 8 * n;
            let mut k = 0usize;
            for y in 0..n {
                for x in 0..n {
                    let i = y * stride * 2 + x * 8;
                    let j = i + stride;
                    let a = u32::from(current[i + 3]);
                    let b = u32::from(current[i + 7]);
                    let c = u32::from(current[j + 3]);
                    let d = u32::from(current[j + 7]);
                    let weight = a + b + c + d;
                    if weight == 0 {
                        for ch in 0..3 {
                            let u = i + ch;
                            let v = j + ch;
                            next[k + ch] = ((u32::from(current[u])
                                + u32::from(current[u + 4])
                                + u32::from(current[v])
                                + u32::from(current[v + 4])
                                + 2)
                                >> 2) as u8;
                        }
                    } else {
                        let fa = a as f32;
                        let fb = b as f32;
                        let fc = c as f32;
                        let fd = d as f32;
                        let inv_w = 4096.0 / weight as f32;
                        for ch in 0..3 {
                            let u = i + ch;
                            let v = j + ch;
                            let sum = linear[current[u] as usize] * fa
                                + linear[current[u + 4] as usize] * fb
                                + linear[current[v] as usize] * fc
                                + linear[current[v + 4] as usize] * fd;
                            let idx = (sum * inv_w).round().clamp(0.0, 4096.0) as usize;
                            next[k + ch] = srgb[idx];
                        }
                    }
                    next[k + 3] = ((weight + 2) >> 2) as u8;
                    k += 4;
                }
            }

            if !broad && n >= 8 {
                let mut picked = vec![0u8; n * n * 4];
                let mut pk = 0usize;
                for y in 0..n {
                    for x in 0..n {
                        let h1 = ((x as u32 + 1).wrapping_mul(73_856_093))
                            ^ ((y as u32 + 1).wrapping_mul(19_349_663))
                            ^ (n as u32);
                        let hash = h1.wrapping_mul(0x5bd1_e995);
                        let sy = 2 * y + (((hash >> 28) & 1) as usize);
                        let sx = 2 * x + (((hash >> 23) & 1) as usize);
                        let src_i = 4 * (2 * n * sy + sx);
                        picked[pk..pk + 4].copy_from_slice(&sharp[src_i..src_i + 4]);
                        pk += 4;
                    }
                }
                sharp = picked;
                let hn = n / 2;
                for y in 0..n {
                    for x in 0..n {
                        let i = (y * n + x) * 4;
                        let amount = fine[usize::from(x >= hn) + 2 * usize::from(y >= hn)];
                        if amount == 0.0 {
                            continue;
                        }
                        let keep = if sharp[i + 3] >= cutoff_u8 { amount } else { 0.0 };
                        for c in 0..3 {
                            next[i + c] = (f32::from(next[i + c])
                                + (f32::from(sharp[i + c]) - f32::from(next[i + c])) * keep)
                                .round() as u8;
                        }
                        next[i + 3] = (f32::from(next[i + 3])
                            + (f32::from(sharp[i + 3]) - f32::from(next[i + 3])) * amount)
                            .round() as u8;
                    }
                }
            }

            // Tie-clamped per-quadrant histogram alpha coverage preservation (`scale <= max_scale`)
            if n >= 2 {
                let side = n / 2;
                for (tile, &cov_px) in quad_cov.iter().enumerate() {
                    let frac = (4.0 * cov_px as f32) / (size * size) as f32;
                    let target = (frac * (side * side) as f32).round() as u32;
                    if target == 0 {
                        continue;
                    }
                    let start = ((tile % 2) + (tile / 2) * n) * side * 4 + 3;
                    let mut hist = [0u32; 256];
                    for y in 0..side {
                        let row = start + 4 * y * n;
                        for x in 0..side {
                            hist[next[row + x * 4] as usize] += 1;
                        }
                    }
                    let mut total = 0u32;
                    let mut threshold = u32::from(cutoff_u8);
                    for i in (1..=255u32).rev() {
                        let h = hist[i as usize];
                        total += h;
                        if total >= target {
                            threshold = if total - target > target - (total - h) {
                                i + 1
                            } else {
                                i
                            };
                            break;
                        }
                    }
                    let scale = scale_cap
                        .min(f32::from(cutoff_u8) / f32::from(cutoff_u8).min(threshold as f32));
                    if (scale - 1.0).abs() > 1e-4 {
                        for y in 0..side {
                            let row = start + 4 * y * n;
                            for x in 0..side {
                                let idx = row + x * 4;
                                next[idx] =
                                    ((f32::from(next[idx]) * scale).round()).min(255.0) as u8;
                            }
                        }
                    }
                }
            }

            let cov = measure_coverage(&next);
            chain.push(FloraMipLevel {
                level,
                width: n as u32,
                height: n as u32,
                rgba8: next.clone(),
                alpha_coverage: cov,
            });
            current = next;
            n /= 2;
            level += 1;
        }
        return chain;
    }

    // Rectangular / non-power-of-two fallback
    let mut cur_w = width;
    let mut cur_h = height;
    let mut level = 1u32;
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let mut raw_rgb = vec![[0.0f32; 3]; (next_w * next_h) as usize];
        let mut raw_alpha = vec![0.0f32; (next_w * next_h) as usize];
        for ny in 0..next_h {
            let y0 = (ny * height) / next_h;
            let y1 = (((ny + 1) * height) / next_h).max(y0 + 1).min(height);
            for nx in 0..next_w {
                let x0 = (nx * width) / next_w;
                let x1 = (((nx + 1) * width) / next_w).max(x0 + 1).min(width);
                let mut rgb_sum = [0.0f32; 3];
                let mut a_sum = 0.0f32;
                let mut count = 0.0f32;
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let idx = ((sy * width + sx) * 4) as usize;
                        let a = f32::from(base_rgba[idx + 3]) / 255.0;
                        rgb_sum[0] += f32::from(base_rgba[idx]) * a;
                        rgb_sum[1] += f32::from(base_rgba[idx + 1]) * a;
                        rgb_sum[2] += f32::from(base_rgba[idx + 2]) * a;
                        a_sum += a;
                        count += 1.0;
                    }
                }
                let dst = (ny * next_w + nx) as usize;
                raw_rgb[dst] = if a_sum > 1e-6 {
                    [rgb_sum[0] / a_sum, rgb_sum[1] / a_sum, rgb_sum[2] / a_sum]
                } else {
                    let idx = ((y0 * width + x0) * 4) as usize;
                    [
                        f32::from(base_rgba[idx]),
                        f32::from(base_rgba[idx + 1]),
                        f32::from(base_rgba[idx + 2]),
                    ]
                };
                raw_alpha[dst] = a_sum / count.max(1.0);
            }
        }
        let mut lo = 0.05f32;
        let mut hi = scale_cap;
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            let pass = raw_alpha
                .iter()
                .filter(|&&a| (a * mid).clamp(0.0, 1.0) >= cutoff)
                .count();
            if (pass as f32 / raw_alpha.len().max(1) as f32) < target_coverage {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let scale = 0.5 * (lo + hi);
        let mut next_rgba = vec![0u8; (next_w * next_h * 4) as usize];
        for i in 0..raw_alpha.len() {
            next_rgba[i * 4] = raw_rgb[i][0].round().clamp(0.0, 255.0) as u8;
            next_rgba[i * 4 + 1] = raw_rgb[i][1].round().clamp(0.0, 255.0) as u8;
            next_rgba[i * 4 + 2] = raw_rgb[i][2].round().clamp(0.0, 255.0) as u8;
            next_rgba[i * 4 + 3] = ((raw_alpha[i] * scale).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        let cov = measure_coverage(&next_rgba);
        chain.push(FloraMipLevel {
            level,
            width: next_w,
            height: next_h,
            rgba8: next_rgba,
            alpha_coverage: cov,
        });
        cur_w = next_w;
        cur_h = next_h;
        level += 1;
    }
    chain
}

/// Multi-channel botanical sprite input for [`pack_flora_atlas`].
#[derive(Clone, Debug, PartialEq)]
pub struct FloraAtlasSpriteInput {
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// RGBA8 albedo (`width * height * 4` bytes).
    pub albedo_rgba: Vec<u8>,
    /// Tangent-space RGBA8 normal (`width * height * 4` bytes; `[128, 128, 255, 255]` default).
    pub normal_rgba: Vec<u8>,
    /// R8 roughness (`width * height` bytes).
    pub roughness_r8: Vec<u8>,
    /// R8 backlit subsurface translucency (`width * height` bytes).
    pub translucency_r8: Vec<u8>,
    /// RGBA8 UV/pollinator nectar pattern (`width * height * 4` bytes).
    pub uv_nectar_rgba: Vec<u8>,
}

/// Packed sprite rectangle inside a [`FloraAtlasPack`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloraAtlasRegion {
    pub name: String,
    pub px_x: u32,
    pub px_y: u32,
    pub px_w: u32,
    pub px_h: u32,
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
}

/// Multi-channel packed botanical atlas emitting `_albedo`, `_normal`, `_roughness`,
/// `_translucency`, and `_uv_nectar` buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct FloraAtlasPack {
    pub width: u32,
    pub height: u32,
    /// `_albedo` RGBA8 (`width * height * 4`).
    pub albedo: Vec<u8>,
    /// `_normal` RGBA8 (`width * height * 4`).
    pub normal: Vec<u8>,
    /// `_roughness` R8 (`width * height`).
    pub roughness: Vec<u8>,
    /// `_translucency` R8 (`width * height`).
    pub translucency: Vec<u8>,
    /// `_uv_nectar` RGBA8 (`width * height * 4`).
    pub uv_nectar: Vec<u8>,
    pub regions: Vec<FloraAtlasRegion>,
}

/// Generates a deterministic procedural multi-channel leaf sprite (`SeedThree` helper).
#[must_use]
pub fn generate_procedural_leaf_sprite(
    name: impl Into<String>,
    size: u32,
) -> FloraAtlasSpriteInput {
    let s = size.max(4);
    let count = (s * s) as usize;
    let mut albedo_rgba = vec![0u8; count * 4];
    let mut normal_rgba = vec![0u8; count * 4];
    let mut roughness_r8 = vec![160u8; count];
    let mut translucency_r8 = vec![0u8; count];
    let mut uv_nectar_rgba = vec![0u8; count * 4];

    for y in 0..s {
        let ny = (y as f32 + 0.5) / (s as f32) * 2.0 - 1.0;
        for x in 0..s {
            let nx = (x as f32 + 0.5) / (s as f32) * 2.0 - 1.0;
            // Pointed leaf silhouette: |x| <= 0.72 * (1 - y^2)
            let half_w = 0.75 * (1.0 - ny * ny).max(0.0);
            let inside = nx.abs() <= half_w && ny.abs() <= 0.94;
            let idx = (y * s + x) as usize;
            if inside {
                let vein = ((-((nx.abs() - 0.02).abs()) * 25.0).exp() * 0.35).clamp(0.0, 0.35);
                albedo_rgba[idx * 4] = (54.0 + 30.0 * vein) as u8;
                albedo_rgba[idx * 4 + 1] = (128.0 + 48.0 * (1.0 - ny.abs() * 0.3)) as u8;
                albedo_rgba[idx * 4 + 2] = 42;
                albedo_rgba[idx * 4 + 3] = 255;

                let n_tilt_x = (-nx * 0.25).clamp(-0.5, 0.5);
                normal_rgba[idx * 4] = ((n_tilt_x * 0.5 + 0.5) * 255.0) as u8;
                normal_rgba[idx * 4 + 1] = 128;
                normal_rgba[idx * 4 + 2] = 245;
                normal_rgba[idx * 4 + 3] = 255;

                roughness_r8[idx] = 140;
                translucency_r8[idx] = (190.0 * (1.0 - vein)) as u8;

                // Pollinator UV nectar guide near center midrib
                let nectar = (1.0 - (nx * nx + ny * ny).sqrt()).clamp(0.0, 1.0);
                uv_nectar_rgba[idx * 4] = (nectar * 180.0) as u8;
                uv_nectar_rgba[idx * 4 + 1] = (nectar * 90.0) as u8;
                uv_nectar_rgba[idx * 4 + 2] = (nectar * 255.0) as u8;
                uv_nectar_rgba[idx * 4 + 3] = 255;
            } else {
                normal_rgba[idx * 4] = 128;
                normal_rgba[idx * 4 + 1] = 128;
                normal_rgba[idx * 4 + 2] = 255;
                normal_rgba[idx * 4 + 3] = 0;
            }
        }
    }

    FloraAtlasSpriteInput {
        name: name.into(),
        width: s,
        height: s,
        albedo_rgba,
        normal_rgba,
        roughness_r8,
        translucency_r8,
        uv_nectar_rgba,
    }
}

/// Shelf-packs multi-channel botanical sprites into power-of-two `_albedo`, `_normal`,
/// `_roughness`, `_translucency`, and `_uv_nectar` buffers with `padding` texels.
#[must_use]
pub fn pack_flora_atlas(sprites: &[FloraAtlasSpriteInput], padding: u32) -> FloraAtlasPack {
    if sprites.is_empty() {
        return FloraAtlasPack {
            width: 4,
            height: 4,
            albedo: vec![0; 4 * 4 * 4],
            normal: vec![128; 4 * 4 * 4],
            roughness: vec![200; 4 * 4],
            translucency: vec![0; 4 * 4],
            uv_nectar: vec![0; 4 * 4 * 4],
            regions: Vec::new(),
        };
    }

    let pad = padding.max(1);
    let total_area: u32 = sprites
        .iter()
        .map(|s| (s.width + pad) * (s.height + pad))
        .sum();
    let max_sprite_w = sprites
        .iter()
        .map(|s| s.width + pad * 2)
        .max()
        .unwrap_or(16);
    let raw_side = ((total_area as f32).sqrt() * 1.25).ceil() as u32;
    let atlas_w = raw_side.max(max_sprite_w).next_power_of_two().max(16);

    // Sort tallest-first for tight shelf utilization while recording original indices.
    let mut order: Vec<usize> = (0..sprites.len()).collect();
    order.sort_by(|&a, &b| sprites[b].height.cmp(&sprites[a].height));

    let mut placed = vec![(0u32, 0u32); sprites.len()];
    let mut cur_x = pad;
    let mut cur_y = pad;
    let mut shelf_h = 0u32;

    for &idx in &order {
        let sp = &sprites[idx];
        if cur_x + sp.width + pad > atlas_w && cur_x > pad {
            cur_x = pad;
            cur_y += shelf_h + pad;
            shelf_h = 0;
        }
        placed[idx] = (cur_x, cur_y);
        cur_x += sp.width + pad;
        shelf_h = shelf_h.max(sp.height);
    }

    let atlas_h = (cur_y + shelf_h + pad).next_power_of_two().max(16);
    let texels = (atlas_w * atlas_h) as usize;
    let mut albedo = vec![0u8; texels * 4];
    let mut normal = vec![0u8; texels * 4];
    for px in normal.chunks_exact_mut(4) {
        px[0] = 128;
        px[1] = 128;
        px[2] = 255;
        px[3] = 0;
    }
    let mut roughness = vec![200u8; texels];
    let mut translucency = vec![0u8; texels];
    let mut uv_nectar = vec![0u8; texels * 4];
    let mut regions = Vec::with_capacity(sprites.len());

    for (idx, sp) in sprites.iter().enumerate() {
        let (px_x, px_y) = placed[idx];
        let expected_rgba = (sp.width * sp.height * 4) as usize;
        let expected_r8 = (sp.width * sp.height) as usize;

        for sy in 0..sp.height {
            for sx in 0..sp.width {
                let src_i = (sy * sp.width + sx) as usize;
                let dst_i = ((px_y + sy) * atlas_w + (px_x + sx)) as usize;

                if sp.albedo_rgba.len() == expected_rgba {
                    albedo[dst_i * 4..dst_i * 4 + 4]
                        .copy_from_slice(&sp.albedo_rgba[src_i * 4..src_i * 4 + 4]);
                }
                if sp.normal_rgba.len() == expected_rgba {
                    normal[dst_i * 4..dst_i * 4 + 4]
                        .copy_from_slice(&sp.normal_rgba[src_i * 4..src_i * 4 + 4]);
                }
                if sp.roughness_r8.len() == expected_r8 {
                    roughness[dst_i] = sp.roughness_r8[src_i];
                }
                if sp.translucency_r8.len() == expected_r8 {
                    translucency[dst_i] = sp.translucency_r8[src_i];
                }
                if sp.uv_nectar_rgba.len() == expected_rgba {
                    uv_nectar[dst_i * 4..dst_i * 4 + 4]
                        .copy_from_slice(&sp.uv_nectar_rgba[src_i * 4..src_i * 4 + 4]);
                }
            }
        }

        regions.push(FloraAtlasRegion {
            name: sp.name.clone(),
            px_x,
            px_y,
            px_w: sp.width,
            px_h: sp.height,
            uv_min: [px_x as f32 / atlas_w as f32, px_y as f32 / atlas_h as f32],
            uv_max: [
                (px_x + sp.width) as f32 / atlas_w as f32,
                (px_y + sp.height) as f32 / atlas_h as f32,
            ],
        });
    }

    FloraAtlasPack {
        width: atlas_w,
        height: atlas_h,
        albedo,
        normal,
        roughness,
        translucency,
        uv_nectar,
        regions,
    }
}

// ============================================================================
// 5. EigenFoliage PCA / SVD Basis Cluster Compressor
// ============================================================================

/// Compact 8-byte quantized eigen-weight vector (`K = 8`) per foliage cluster instance.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EigenFoliageWeight8 {
    pub weights: [i8; 8],
}

const _: () = assert!(std::mem::size_of::<EigenFoliageWeight8>() == 8);

/// Compact 16-byte quantized eigen-weight vector (`K <= 16`) for higher-rank twig families.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EigenFoliageWeight16 {
    pub weights: [i8; 16],
}

const _: () = assert!(std::mem::size_of::<EigenFoliageWeight16>() == 16);

/// Quantized world instance of an `EigenFoliage` twig/leaf cluster (`8 B` eigen weights + transform).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EigenFoliageInstance {
    pub weight8: EigenFoliageWeight8,
    pub translation: [f32; 3],
    pub rotation_quat: [f32; 4],
    pub uniform_scale: f32,
}

/// Orthogonal PCA/SVD basis templates extracted from a family of leaf/twig clusters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EigenFoliageBasisPack {
    /// Number of retained orthogonal basis templates (`8..=16`).
    pub k: usize,
    /// Flattened cluster shape dimension (`3 * vertices_per_cluster`).
    pub feature_dim: usize,
    /// Mean cluster shape vector (`feature_dim`).
    pub mean: Vec<f32>,
    /// `k` orthonormal basis vectors (`k * feature_dim`).
    pub basis_vectors: Vec<Vec<f32>>,
    /// Symmetric quantization scale per basis (`real_weight = q as f32 * weight_scales[m]`).
    pub weight_scales: Vec<f32>,
    /// Singular values in descending order.
    pub singular_values: Vec<f32>,
    /// Fraction of total variance captured by the `k` basis templates.
    pub explained_variance_ratio: f32,
}

impl EigenFoliageBasisPack {
    /// Reconstructs a cluster feature vector from an `8 B` [`EigenFoliageWeight8`].
    #[must_use]
    pub fn reconstruct_8(&self, w: &EigenFoliageWeight8) -> Vec<f32> {
        let mut out = self.mean.clone();
        let active = self.k.min(8).min(self.basis_vectors.len());
        for m in 0..active {
            let scale = f32::from(w.weights[m]) * self.weight_scales[m];
            let basis = &self.basis_vectors[m];
            for (dst, &b) in out.iter_mut().zip(basis.iter()) {
                *dst += scale * b;
            }
        }
        out
    }

    /// Quantizes an arbitrary cluster feature vector into `8 B` [`EigenFoliageWeight8`].
    #[must_use]
    pub fn project_quantize_8(&self, sample: &[f32]) -> EigenFoliageWeight8 {
        let mut weights = [0i8; 8];
        if sample.len() != self.feature_dim {
            return EigenFoliageWeight8 { weights };
        }
        let active = self.k.min(8).min(self.basis_vectors.len());
        for (m, w) in weights.iter_mut().enumerate().take(active) {
            let mut proj = 0.0f32;
            for ((&s, &mu), &b) in sample
                .iter()
                .zip(self.mean.iter())
                .zip(self.basis_vectors[m].iter())
            {
                proj += (s - mu) * b;
            }
            let denom = self.weight_scales[m].max(1e-8);
            *w = (proj / denom).round().clamp(-127.0, 127.0) as i8;
        }
        EigenFoliageWeight8 { weights }
    }
}

/// Fits `k` (`8..=16`) orthogonal PCA/SVD basis templates from a family of equal-dimension
/// leaf/twig cluster vectors using deterministic power-iteration SVD with double Modified
/// Gram-Schmidt orthogonalization, and quantizes every cluster into `8 B` [`EigenFoliageWeight8`].
#[must_use]
pub fn fit_eigen_foliage_basis(
    clusters: &[Vec<f32>],
    requested_k: usize,
) -> (EigenFoliageBasisPack, Vec<EigenFoliageWeight8>) {
    let k = requested_k.clamp(8, 16);
    if clusters.is_empty() || clusters[0].is_empty() {
        return (
            EigenFoliageBasisPack {
                k,
                feature_dim: 0,
                mean: Vec::new(),
                basis_vectors: Vec::new(),
                weight_scales: vec![1.0; k],
                singular_values: vec![0.0; k],
                explained_variance_ratio: 1.0,
            },
            Vec::new(),
        );
    }

    let n = clusters.len();
    let d = clusters[0].len();
    let mut mean = vec![0.0f64; d];
    for c in clusters {
        for (dst, &v) in mean.iter_mut().zip(c.iter()) {
            *dst += f64::from(v);
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }

    let mut centered: Vec<Vec<f64>> = clusters
        .iter()
        .map(|c| {
            (0..d)
                .map(|j| f64::from(c.get(j).copied().unwrap_or(0.0)) - mean[j])
                .collect()
        })
        .collect();

    let total_energy: f64 = centered
        .iter()
        .flat_map(|row| row.iter())
        .map(|&v| v * v)
        .sum();

    let mut basis_vectors: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut singular_values = Vec::with_capacity(k);
    let mut captured_energy = 0.0f64;

    for m in 0..k {
        // Initialize deterministically from the residual row with maximum L2 norm (or seeded basis).
        let mut v = vec![0.0f64; d];
        if let Some((best_row, _)) = centered.iter().enumerate().max_by(|(_, a), (_, b)| {
            let na: f64 = a.iter().map(|x| x * x).sum();
            let nb: f64 = b.iter().map(|x| x * x).sum();
            na.total_cmp(&nb)
        }) {
            v.copy_from_slice(&centered[best_row]);
        }
        // Add tiny deterministic perturbation so linearly dependent residuals stay full-rank.
        for (j, vj) in v.iter_mut().enumerate() {
            *vj += 1e-6 * (((j * 17 + m * 31) % 13) as f64 - 6.0);
        }

        // Double Modified Gram-Schmidt against previously extracted basis vectors.
        orthogonalize_in_place(&mut v, &basis_vectors);
        if !normalize_f64(&mut v) {
            // Pick canonical axis orthogonal to existing basis.
            v.fill(0.0);
            v[m % d] = 1.0;
            orthogonalize_in_place(&mut v, &basis_vectors);
            if !normalize_f64(&mut v) {
                for (j, vj) in v.iter_mut().enumerate().take(d) {
                    *vj = ((j + 1 + m) as f64 * 0.618_033_9).sin();
                }
                orthogonalize_in_place(&mut v, &basis_vectors);
                let _ = normalize_f64(&mut v);
            }
        }

        // Power iteration on X^T X.
        let mut next_v = vec![0.0f64; d];
        let mut xv = vec![0.0f64; n];
        for _iter in 0..32 {
            for (i, row) in centered.iter().enumerate() {
                xv[i] = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
            }
            next_v.fill(0.0);
            for (i, row) in centered.iter().enumerate() {
                let w = xv[i];
                for (dst, &r) in next_v.iter_mut().zip(row.iter()) {
                    *dst += w * r;
                }
            }
            orthogonalize_in_place(&mut next_v, &basis_vectors);
            if !normalize_f64(&mut next_v) {
                break;
            }
            v.copy_from_slice(&next_v);
        }

        // Compute singular value sigma = ||X v||_2 and deflate X <- X - (X v) v^T.
        let mut sigma_sq = 0.0f64;
        for (i, row) in centered.iter().enumerate() {
            let coeff: f64 = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
            xv[i] = coeff;
            sigma_sq += coeff * coeff;
        }
        let sigma = sigma_sq.sqrt();
        captured_energy += sigma_sq;
        singular_values.push(sigma as f32);

        for (i, row) in centered.iter_mut().enumerate() {
            let coeff = xv[i];
            for (dst, &vj) in row.iter_mut().zip(v.iter()) {
                *dst -= coeff * vj;
            }
        }
        basis_vectors.push(v);
    }

    let basis_f32: Vec<Vec<f32>> = basis_vectors
        .iter()
        .map(|b| b.iter().map(|&x| x as f32).collect())
        .collect();
    let mean_f32: Vec<f32> = mean.iter().map(|&x| x as f32).collect();

    // Compute per-component quantization scales from true original centered projections.
    let mut weight_scales = vec![1e-6f32; k];
    for m in 0..k {
        let mut max_abs = 0.0f32;
        for c in clusters {
            let mut proj = 0.0f32;
            for ((&s, &mu), &b) in c.iter().zip(mean_f32.iter()).zip(basis_f32[m].iter()) {
                proj += (s - mu) * b;
            }
            max_abs = max_abs.max(proj.abs());
        }
        weight_scales[m] = (max_abs / 127.0).max(1e-6);
    }

    let explained_variance_ratio = if total_energy > 1e-12 {
        (captured_energy / total_energy).clamp(0.0, 1.0) as f32
    } else {
        1.0
    };

    let pack = EigenFoliageBasisPack {
        k,
        feature_dim: d,
        mean: mean_f32,
        basis_vectors: basis_f32,
        weight_scales,
        singular_values,
        explained_variance_ratio,
    };

    let quantized: Vec<EigenFoliageWeight8> = clusters
        .iter()
        .map(|c| pack.project_quantize_8(c))
        .collect();

    (pack, quantized)
}

fn orthogonalize_in_place(v: &mut [f64], basis: &[Vec<f64>]) {
    for _pass in 0..2 {
        for b in basis {
            let dot: f64 = v.iter().zip(b.iter()).map(|(&a, &c)| a * c).sum();
            for (dst, &bi) in v.iter_mut().zip(b.iter()) {
                *dst -= dot * bi;
            }
        }
    }
}

fn normalize_f64(v: &mut [f64]) -> bool {
    let norm2: f64 = v.iter().map(|&x| x * x).sum();
    if norm2 <= 1e-24 || !norm2.is_finite() {
        return false;
    }
    let inv = 1.0 / norm2.sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

// ============================================================================
// 6. Moonshot #2 — 4D Light-Field Chebyshev-KAN Impostor Distiller (~2 KiB)
// ============================================================================

/// Converts `f32` to IEEE-754 binary16 (`u16`) in pure safe Rust.
#[must_use]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;

    if ((bits >> 23) & 0xff) == 0xff {
        // Inf or NaN
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    if exp >= 31 {
        return sign | 0x7c00; // overflow to inf
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let rounded = ((exp as u32) << 10) | ((mant + 0x1000) >> 13);
    sign | (rounded as u16)
}

/// Converts IEEE-754 binary16 (`u16`) back to `f32` in pure safe Rust.
#[must_use]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Single training/distillation sample for [`LightFieldKan2KiB`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightFieldSample {
    /// Unit camera-to-object or object-to-camera view direction.
    pub view_dir: Vec3,
    /// Unit directional sun vector.
    pub sun_dir: Vec3,
    /// Linear RGB albedo in `[0, 1]^3`.
    pub albedo: [f32; 3],
    /// Unit world-space normal.
    pub normal: Vec3,
    /// Normalized parallax depth in `[0, 1]`.
    pub parallax_depth: f32,
    /// Opacity alpha in `[0, 1]`.
    pub alpha: f32,
    /// Backlit subsurface scattering response in `[0, 1]`.
    pub backlit_sss: f32,
}

/// Predicted 9-channel output from [`LightFieldKan2KiB::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightFieldPrediction {
    pub albedo: [f32; 3],
    pub normal: Vec3,
    pub parallax_depth: f32,
    pub alpha: f32,
    pub backlit_sss: f32,
}

const KAN_IN: usize = 4;
const KAN_HIDDEN: usize = 12;
const KAN_OUT: usize = 9;
const KAN_DEGREE: usize = 4; // T_0..T_4 => 5 Chebyshev coeffs per edge
const KAN_BASIS_LEN: usize = KAN_DEGREE + 1;
const KAN_L1_WEIGHTS: usize = KAN_IN * KAN_HIDDEN * KAN_BASIS_LEN; // 240
const KAN_L2_WEIGHTS: usize = KAN_HIDDEN * KAN_OUT * KAN_BASIS_LEN; // 540
/// Total scalar weights in the 4D Chebyshev-KAN (`801` weights = `1,602 B` in `f16`).
pub const LIGHT_FIELD_KAN_WEIGHT_COUNT: usize =
    KAN_L1_WEIGHTS + KAN_HIDDEN + KAN_L2_WEIGHTS + KAN_OUT;

/// Compact `~1.6 KiB` (`<= 2 KiB`) 4D Light-Field Chebyshev-KAN impostor weight vector.
///
/// Maps `(oct_view_u, oct_view_v, oct_sun_u, oct_sun_v)` in `[-1, 1]^4` directly to
/// `(albedo_rgb, normal_xyz, parallax_depth, alpha, backlit_sss)` with zero octahedral
/// texture atlas memory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightFieldKan2KiB {
    /// IEEE-754 `f16`-quantized Chebyshev-KAN weight vector (`801` half-floats = `1,602 B`).
    pub weights_f16: Vec<u16>,
    /// Projection mode used for view & sun 2D encoding.
    pub projection_mode: OctahedralProjectionMode,
    /// Bounding radius of the represented tree asset.
    pub bounds_radius: f32,
    /// Training RMSE observed after distillation.
    pub training_rmse: f32,
}

impl LightFieldKan2KiB {
    /// Exact serialized weight buffer footprint in bytes (`<= 2048 B`).
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.weights_f16.len() * std::mem::size_of::<u16>()
    }

    /// Evaluates the 4D Chebyshev-KAN for `(view_dir, sun_dir)`.
    #[must_use]
    pub fn evaluate(&self, view_dir: Vec3, sun_dir: Vec3) -> LightFieldPrediction {
        let w: Vec<f32> = self.weights_f16.iter().map(|&h| f16_to_f32(h)).collect();
        if w.len() < LIGHT_FIELD_KAN_WEIGHT_COUNT {
            return LightFieldPrediction {
                albedo: [0.2, 0.4, 0.15],
                normal: Vec3::Y,
                parallax_depth: 0.5,
                alpha: 1.0,
                backlit_sss: 0.0,
            };
        }
        let x = encode_view_sun_4d(view_dir, sun_dir, self.projection_mode);
        let raw = eval_kan_f32(&w, &x);
        let n = Vec3::new(raw[3], raw[4], raw[5]).normalize_or_zero();
        let n = if n.length_squared() > 1e-8 {
            n
        } else {
            Vec3::Y
        };
        LightFieldPrediction {
            albedo: [
                raw[0].clamp(0.0, 1.0),
                raw[1].clamp(0.0, 1.0),
                raw[2].clamp(0.0, 1.0),
            ],
            normal: n,
            parallax_depth: raw[6].clamp(0.0, 1.0),
            alpha: raw[7].clamp(0.0, 1.0),
            backlit_sss: raw[8].clamp(0.0, 1.0),
        }
    }
}

#[inline]
fn encode_view_sun_4d(view_dir: Vec3, sun_dir: Vec3, mode: OctahedralProjectionMode) -> [f32; 4] {
    // Reuse the authoritative bijective octahedral encoding mapped from [0, 1]^2 to [-1, 1]^2.
    let v_uv = BakedOctahedralImpostorSheet::encode_octahedral_uv(view_dir, mode);
    let s_uv = BakedOctahedralImpostorSheet::encode_octahedral_uv(sun_dir, mode);
    [
        (v_uv[0] * 2.0 - 1.0).clamp(-1.0, 1.0),
        (v_uv[1] * 2.0 - 1.0).clamp(-1.0, 1.0),
        (s_uv[0] * 2.0 - 1.0).clamp(-1.0, 1.0),
        (s_uv[1] * 2.0 - 1.0).clamp(-1.0, 1.0),
    ]
}

#[inline]
fn cheb_basis(x: f32) -> ([f32; KAN_BASIS_LEN], [f32; KAN_BASIS_LEN]) {
    let xc = x.clamp(-1.0, 1.0);
    let t0 = 1.0;
    let t1 = xc;
    let t2 = 2.0 * xc * t1 - t0;
    let t3 = 2.0 * xc * t2 - t1;
    let t4 = 2.0 * xc * t3 - t2;

    // dT_n/dx = n * U_{n-1}(x)
    let u0 = 1.0;
    let u1 = 2.0 * xc;
    let u2 = 2.0 * xc * u1 - u0;
    let u3 = 2.0 * xc * u2 - u1;

    (
        [t0, t1, t2, t3, t4],
        [0.0, 1.0, 2.0 * u1, 3.0 * u2, 4.0 * u3],
    )
}

fn eval_kan_f32(w: &[f32], x: &[f32; KAN_IN]) -> [f32; KAN_OUT] {
    let b1_off = KAN_L1_WEIGHTS;
    let l2_off = b1_off + KAN_HIDDEN;
    let b2_off = l2_off + KAN_L2_WEIGHTS;

    let mut hidden = [0.0f32; KAN_HIDDEN];
    for h in 0..KAN_HIDDEN {
        let mut acc = w[b1_off + h];
        for (i, &xi) in x.iter().enumerate() {
            let (t, _) = cheb_basis(xi);
            let base = (i * KAN_HIDDEN + h) * KAN_BASIS_LEN;
            for k in 0..KAN_BASIS_LEN {
                acc += w[base + k] * t[k];
            }
        }
        hidden[h] = acc.tanh();
    }

    let mut out = [0.0f32; KAN_OUT];
    for o in 0..KAN_OUT {
        let mut acc = w[b2_off + o];
        for (h, &hh) in hidden.iter().enumerate() {
            let (t, _) = cheb_basis(hh);
            let base = l2_off + (h * KAN_OUT + o) * KAN_BASIS_LEN;
            for k in 0..KAN_BASIS_LEN {
                acc += w[base + k] * t[k];
            }
        }
        out[o] = acc;
    }
    out
}

/// Distills view-and-sun directional [`LightFieldSample`]s into a compact `~1.6 KiB`
/// (`<= 2 KiB`) [`LightFieldKan2KiB`] Chebyshev-KAN weight vector using deterministic Adam.
#[must_use]
pub fn distill_light_field_kan(
    samples: &[LightFieldSample],
    projection_mode: OctahedralProjectionMode,
    bounds_radius: f32,
    epochs: usize,
) -> LightFieldKan2KiB {
    let mut w = vec![0.0f32; LIGHT_FIELD_KAN_WEIGHT_COUNT];
    // Deterministic Xavier-like initialization scaled for Chebyshev polynomials.
    for (idx, val) in w.iter_mut().enumerate() {
        let s = ((idx as f32 * 1.618_033_9).sin()) * 0.08;
        *val = s;
    }
    // Bias outputs near typical neutral mid-range.
    let b2_off = KAN_L1_WEIGHTS + KAN_HIDDEN + KAN_L2_WEIGHTS;
    w[b2_off] = 0.35;
    w[b2_off + 1] = 0.5;
    w[b2_off + 2] = 0.3;
    w[b2_off + 4] = 1.0; // normal.y
    w[b2_off + 6] = 0.5; // depth
    w[b2_off + 7] = 0.8; // alpha

    if samples.is_empty() {
        return LightFieldKan2KiB {
            weights_f16: w.into_iter().map(f32_to_f16).collect(),
            projection_mode,
            bounds_radius,
            training_rmse: 0.0,
        };
    }

    let prepared: Vec<([f32; KAN_IN], [f32; KAN_OUT])> = samples
        .iter()
        .map(|s| {
            let x = encode_view_sun_4d(s.view_dir, s.sun_dir, projection_mode);
            let n = s.normal.normalize_or_zero();
            let y = [
                s.albedo[0],
                s.albedo[1],
                s.albedo[2],
                n.x,
                n.y,
                n.z,
                s.parallax_depth,
                s.alpha,
                s.backlit_sss,
            ];
            (x, y)
        })
        .collect();

    let mut m_adam = vec![0.0f32; LIGHT_FIELD_KAN_WEIGHT_COUNT];
    let mut v_adam = vec![0.0f32; LIGHT_FIELD_KAN_WEIGHT_COUNT];
    let mut grad = vec![0.0f32; LIGHT_FIELD_KAN_WEIGHT_COUNT];

    let b1_off = KAN_L1_WEIGHTS;
    let l2_off = b1_off + KAN_HIDDEN;
    let n_samples = prepared.len() as f32;
    let lr = 0.025f32;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let total_epochs = epochs.max(1);

    for step in 1..=total_epochs {
        grad.fill(0.0);
        for (x, target) in &prepared {
            // Forward pass caching activations & Chebyshev bases.
            let mut tx = [[0.0f32; KAN_BASIS_LEN]; KAN_IN];
            for i in 0..KAN_IN {
                tx[i] = cheb_basis(x[i]).0;
            }
            let mut hidden = [0.0f32; KAN_HIDDEN];
            let mut dtanh = [0.0f32; KAN_HIDDEN];
            for h in 0..KAN_HIDDEN {
                let mut acc = w[b1_off + h];
                for (i, txi) in tx.iter().enumerate() {
                    let base = (i * KAN_HIDDEN + h) * KAN_BASIS_LEN;
                    for k in 0..KAN_BASIS_LEN {
                        acc += w[base + k] * txi[k];
                    }
                }
                let th = acc.tanh();
                hidden[h] = th;
                dtanh[h] = 1.0 - th * th;
            }

            let mut th = [[0.0f32; KAN_BASIS_LEN]; KAN_HIDDEN];
            let mut dth = [[0.0f32; KAN_BASIS_LEN]; KAN_HIDDEN];
            for h in 0..KAN_HIDDEN {
                let (t, dt) = cheb_basis(hidden[h]);
                th[h] = t;
                dth[h] = dt;
            }

            let mut d_hidden = [0.0f32; KAN_HIDDEN];
            for o in 0..KAN_OUT {
                let mut pred = w[b2_off + o];
                for (h, thh) in th.iter().enumerate() {
                    let base = l2_off + (h * KAN_OUT + o) * KAN_BASIS_LEN;
                    for k in 0..KAN_BASIS_LEN {
                        pred += w[base + k] * thh[k];
                    }
                }
                let err = 2.0 * (pred - target[o]) / (n_samples * KAN_OUT as f32);
                grad[b2_off + o] += err;
                for h in 0..KAN_HIDDEN {
                    let base = l2_off + (h * KAN_OUT + o) * KAN_BASIS_LEN;
                    let mut d_cheb = 0.0f32;
                    for k in 0..KAN_BASIS_LEN {
                        grad[base + k] += err * th[h][k];
                        d_cheb += w[base + k] * dth[h][k];
                    }
                    d_hidden[h] += err * d_cheb;
                }
            }

            for h in 0..KAN_HIDDEN {
                let d_pre = d_hidden[h] * dtanh[h];
                grad[b1_off + h] += d_pre;
                for (i, txi) in tx.iter().enumerate() {
                    let base = (i * KAN_HIDDEN + h) * KAN_BASIS_LEN;
                    for k in 0..KAN_BASIS_LEN {
                        grad[base + k] += d_pre * txi[k];
                    }
                }
            }
        }

        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for j in 0..LIGHT_FIELD_KAN_WEIGHT_COUNT {
            let g = grad[j];
            m_adam[j] = beta1 * m_adam[j] + (1.0 - beta1) * g;
            v_adam[j] = beta2 * v_adam[j] + (1.0 - beta2) * g * g;
            let m_hat = m_adam[j] / bc1;
            let v_hat = v_adam[j] / bc2;
            w[j] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }

    let weights_f16: Vec<u16> = w.into_iter().map(f32_to_f16).collect();
    let w_quant: Vec<f32> = weights_f16.iter().map(|&h| f16_to_f32(h)).collect();
    let mut sq_err = 0.0f32;
    for (x, target) in &prepared {
        let pred = eval_kan_f32(&w_quant, x);
        for o in 0..KAN_OUT {
            let d = pred[o] - target[o];
            sq_err += d * d;
        }
    }
    let training_rmse = (sq_err / (n_samples * KAN_OUT as f32)).sqrt();

    LightFieldKan2KiB {
        weights_f16,
        projection_mode,
        bounds_radius,
        training_rmse,
    }
}

/// Convenience distiller that generates `(view_dir, sun_dir)` raycast training samples from an
/// already-baked [`BakedOctahedralImpostorSheet`] and distills them into [`LightFieldKan2KiB`].
#[must_use]
pub fn distill_light_field_kan_from_sheet(
    sheet: &BakedOctahedralImpostorSheet,
    epochs: usize,
) -> LightFieldKan2KiB {
    let mut samples = Vec::new();
    let sun_dirs = [
        Vec3::new(0.4, 0.85, 0.3).normalize(),
        Vec3::new(-0.6, 0.65, 0.45).normalize(),
        Vec3::new(0.2, 0.45, -0.87).normalize(),
        Vec3::new(-0.3, 0.9, -0.3).normalize(),
    ];
    let step = 1usize;
    for ty in (0..sheet.grid_dim).step_by(step) {
        for tx in (0..sheet.grid_dim).step_by(step) {
            let view_dir = sheet.tile_view_direction(tx, ty);
            // Average opaque canopy texels across a 5x5 tile interior grid instead of 1 center texel
            let mut sum_rgb = [0.0f32; 3];
            let mut sum_norm = Vec3::ZERO;
            let mut sum_depth = 0.0f32;
            let mut sum_alpha = 0.0f32;
            let mut sum_sss = 0.0f32;
            let mut weight_sum = 0.0f32;
            let mut tap_count = 0.0f32;
            for oy in 0..5 {
                let v = 0.20 + oy as f32 * 0.15;
                for ox in 0..5 {
                    let u = 0.20 + ox as f32 * 0.15;
                    let t = sheet.sample_tile_texel(tx, ty, [u, v]);
                    let a = f32::from(t.albedo_rgba[3]) / 255.0;
                    sum_alpha += a;
                    tap_count += 1.0;
                    if a > 0.08 {
                        sum_rgb[0] += (f32::from(t.albedo_rgba[0]) / 255.0) * a;
                        sum_rgb[1] += (f32::from(t.albedo_rgba[1]) / 255.0) * a;
                        sum_rgb[2] += (f32::from(t.albedo_rgba[2]) / 255.0) * a;
                        sum_norm += t.world_normal * a;
                        sum_depth += t.depth_normalized * a;
                        sum_sss += t.translucency * a;
                        weight_sum += a;
                    }
                }
            }
            let center = sheet.sample_tile_texel(tx, ty, [0.5, 0.5]);
            let (alpha, albedo, normal, depth, sss) = if weight_sum > 1e-4 {
                (
                    (sum_alpha / tap_count.max(1.0)).clamp(0.0, 1.0),
                    [
                        sum_rgb[0] / weight_sum,
                        sum_rgb[1] / weight_sum,
                        sum_rgb[2] / weight_sum,
                    ],
                    sum_norm.normalize_or(Vec3::Y),
                    sum_depth / weight_sum,
                    sum_sss / weight_sum,
                )
            } else {
                (
                    f32::from(center.albedo_rgba[3]) / 255.0,
                    [
                        f32::from(center.albedo_rgba[0]) / 255.0,
                        f32::from(center.albedo_rgba[1]) / 255.0,
                        f32::from(center.albedo_rgba[2]) / 255.0,
                    ],
                    center.world_normal,
                    center.depth_normalized,
                    center.translucency,
                )
            };
            for &sun_dir in &sun_dirs {
                let backlit = (-view_dir.dot(sun_dir)).max(0.0).powi(2) * sss;
                samples.push(LightFieldSample {
                    view_dir,
                    sun_dir,
                    albedo,
                    normal,
                    parallax_depth: depth,
                    alpha,
                    backlit_sss: backlit,
                });
            }
        }
    }

    distill_light_field_kan(&samples, sheet.projection_mode, sheet.bounds_radius, epochs)
}

// ============================================================================
// 7. Moonshot #8 — Photogrammetry / Point-Cloud-to-FloraGenome Inverse DNA Fitter
// ============================================================================

/// Continuous botanical morphospace DNA recovered from a point cloud or splat field.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloraGenome {
    pub height: f32,
    pub crown_aspect: f32,
    pub apical_dominance: f32,
    pub branch_angle_deg: f32,
    pub droop: f32,
    pub pipe_exponent: f32,
    pub leaf_density: f32,
    pub seed: u64,
}

/// Stand-level spatial envelope extracted during inverse point-cloud fitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandCrownEnvelope {
    pub min: Vec3,
    pub max: Vec3,
    pub base_position: Vec3,
    pub crown_base_y: f32,
    pub crown_radius: f32,
    pub trunk_radius: f32,
    pub point_count: usize,
}

/// Input point or Gaussian splat centroid for [`invert_point_cloud_to_dna`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointCloudSplat {
    pub position: Vec3,
    pub normal: Option<Vec3>,
    pub color: Option<[u8; 3]>,
    pub radius: f32,
}

/// Solves for continuous [`FloraGenome`] morphospace DNA and [`StandCrownEnvelope`] from a
/// photogrammetry point cloud or Gaussian splat centroid set.
#[must_use]
pub fn invert_point_cloud_to_dna(
    splats: &[PointCloudSplat],
    seed: u64,
) -> (FloraGenome, StandCrownEnvelope) {
    if splats.is_empty() {
        return (
            FloraGenome {
                height: 1.0,
                crown_aspect: 1.0,
                apical_dominance: 0.5,
                branch_angle_deg: 40.0,
                droop: 0.15,
                pipe_exponent: 2.1,
                leaf_density: 0.5,
                seed,
            },
            StandCrownEnvelope {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
                base_position: Vec3::ZERO,
                crown_base_y: 0.0,
                crown_radius: 0.5,
                trunk_radius: 0.1,
                point_count: 0,
            },
        );
    }

    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for s in splats {
        min_p = min_p.min(s.position);
        max_p = max_p.max(s.position);
    }
    let height = (max_p.y - min_p.y).max(0.25);

    // Estimate base position and trunk axis from lower 25% of points.
    let lower_y = min_p.y + 0.25 * height;
    let mut lower_pts: Vec<Vec3> = splats
        .iter()
        .filter(|s| s.position.y <= lower_y)
        .map(|s| s.position)
        .collect();
    if lower_pts.is_empty() {
        lower_pts = splats.iter().map(|s| s.position).collect();
    }

    let base_xz = lower_pts
        .iter()
        .fold(Vec2::ZERO, |acc, p| acc + Vec2::new(p.x, p.z))
        / (lower_pts.len() as f32);
    let base_position = Vec3::new(base_xz.x, min_p.y, base_xz.y);

    let mut lower_radii: Vec<f32> = lower_pts
        .iter()
        .map(|p| Vec2::new(p.x - base_xz.x, p.z - base_xz.y).length())
        .collect();
    lower_radii.sort_by(|a, b| a.total_cmp(b));
    let trunk_radius = lower_radii[lower_radii.len() / 2].clamp(0.03, height * 0.2);

    // Partition crown points via greenness (when color is provided) or radial spread outside trunk.
    let mut crown_pts = Vec::new();
    for s in splats {
        let r = Vec2::new(s.position.x - base_xz.x, s.position.z - base_xz.y).length();
        let is_green = s
            .color
            .is_some_and(|[cr, cg, cb]| cg > cr && cg >= cb && cg > 45);
        if is_green || (r > trunk_radius * 1.8 && s.position.y > min_p.y + 0.15 * height) {
            crown_pts.push(s);
        }
    }
    if crown_pts.is_empty() {
        for s in splats {
            if s.position.y > min_p.y + 0.35 * height {
                crown_pts.push(s);
            }
        }
    }
    if crown_pts.is_empty() {
        crown_pts = splats.iter().collect();
    }

    let crown_base_y = crown_pts
        .iter()
        .map(|s| s.position.y)
        .fold(f32::INFINITY, f32::min);
    let crown_h = (max_p.y - crown_base_y).max(0.2);

    let mut crown_radii: Vec<f32> = crown_pts
        .iter()
        .map(|s| Vec2::new(s.position.x - base_xz.x, s.position.z - base_xz.y).length())
        .collect();
    crown_radii.sort_by(|a, b| a.total_cmp(b));
    let idx_95 = ((crown_radii.len() - 1) as f32 * 0.95).round() as usize;
    let crown_radius = crown_radii[idx_95].max(trunk_radius * 1.5);
    let crown_aspect = ((2.0 * crown_radius) / crown_h).clamp(0.15, 4.0);

    // Apical dominance: compare upper-crown radius to mid-crown radius.
    let mid_y = crown_base_y + 0.45 * crown_h;
    let top_y = crown_base_y + 0.80 * crown_h;
    let mid_r = avg_radius_above(&crown_pts, base_xz, crown_base_y, mid_y).max(1e-3);
    let top_r = avg_radius_above(&crown_pts, base_xz, top_y, max_p.y + 1.0);
    let taper_ratio = (top_r / mid_r).clamp(0.0, 2.0);
    let apical_dominance =
        (1.0 - 0.35 * crown_aspect + 0.25 * (1.0 - taper_ratio.min(1.0))).clamp(0.1, 0.98);

    // Branch angle & droop from radial/vertical ratios and optional splat normals.
    let mut angle_sum = 0.0f32;
    let mut droop_sum = 0.0f32;
    let mut angle_count = 0usize;
    for s in &crown_pts {
        let rel = s.position - Vec3::new(base_xz.x, crown_base_y, base_xz.y);
        let horiz = Vec2::new(rel.x, rel.z).length();
        if horiz + rel.y.abs() > 0.1 {
            let theta_deg = horiz.atan2(rel.y.max(0.05)).to_degrees();
            angle_sum += theta_deg;
            angle_count += 1;
        }
        if let Some(n) = s.normal {
            let un = n.normalize_or_zero();
            if un.y < 0.0 {
                droop_sum += (-un.y).clamp(0.0, 1.0);
            }
        } else if rel.y < 0.0 {
            droop_sum += 0.35;
        }
    }
    let branch_angle_deg = if angle_count > 0 {
        (angle_sum / angle_count as f32).clamp(15.0, 82.0)
    } else {
        42.0
    };
    let droop = (droop_sum / crown_pts.len().max(1) as f32).clamp(0.0, 1.0);

    // Pipe model exponent (~2.0-2.6): relates trunk cross-section to crown envelope surface.
    let crown_vol = (4.0 / 3.0) * PI * crown_radius * crown_radius * (crown_h * 0.5);
    let area_proxy = (crown_vol.powf(2.0 / 3.0) / (PI * trunk_radius * trunk_radius)).max(1.0);
    let pipe_exponent = (1.85 + 0.15 * area_proxy.ln().max(0.0)).clamp(1.8, 2.7);

    let leaf_density = ((crown_pts.len() as f32) / crown_vol.max(0.25) / 25.0).clamp(0.05, 1.0);

    let genome = FloraGenome {
        height,
        crown_aspect,
        apical_dominance,
        branch_angle_deg,
        droop,
        pipe_exponent,
        leaf_density,
        seed,
    };
    let envelope = StandCrownEnvelope {
        min: min_p,
        max: max_p,
        base_position,
        crown_base_y,
        crown_radius,
        trunk_radius,
        point_count: splats.len(),
    };
    (genome, envelope)
}

/// Convenience wrapper for raw `&[Vec3]` point clouds.
#[must_use]
pub fn invert_points_to_dna(points: &[Vec3], seed: u64) -> (FloraGenome, StandCrownEnvelope) {
    let splats: Vec<PointCloudSplat> = points
        .iter()
        .map(|&position| PointCloudSplat {
            position,
            normal: None,
            color: None,
            radius: 0.05,
        })
        .collect();
    invert_point_cloud_to_dna(&splats, seed)
}

fn avg_radius_above(pts: &[&PointCloudSplat], base_xz: Vec2, min_y: f32, max_y: f32) -> f32 {
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for s in pts {
        if s.position.y >= min_y && s.position.y <= max_y {
            sum += Vec2::new(s.position.x - base_xz.x, s.position.z - base_xz.y).length();
            count += 1;
        }
    }
    if count > 0 { sum / count as f32 } else { 0.0 }
}

// ============================================================================
// 8. Offline Koopman Spectral Wind Mode Fitter (64 B)
// ============================================================================

/// Single complex damped oscillation mode (`16 B`):
/// $m(t) = \text{amplitude} \cdot e^{-\text{damping\_sigma} \cdot t} \cos(\omega t + \phi)$.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KoopmanMode {
    pub omega_rad_s: f32,
    pub damping_sigma: f32,
    pub amplitude: f32,
    pub phase_rad: f32,
}

const _: () = assert!(std::mem::size_of::<KoopmanMode>() == 16);

/// `64 B` compact Koopman spectral wind descriptor (4 damped oscillatory modes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KoopmanWindModes64 {
    pub modes: [KoopmanMode; 4],
}

const _: () = assert!(std::mem::size_of::<KoopmanWindModes64>() == 64);

impl KoopmanWindModes64 {
    /// Evaluates the reconstructed oscillation signal at time `t` (seconds).
    #[must_use]
    pub fn evaluate(&self, t: f32) -> f32 {
        self.modes
            .iter()
            .map(|m| {
                if m.amplitude.abs() <= 1e-8 {
                    0.0
                } else {
                    m.amplitude
                        * (-m.damping_sigma * t).exp()
                        * (m.omega_rad_s * t + m.phase_rad).cos()
                }
            })
            .sum()
    }
}

/// Fits a 16-sample damped oscillation trajectory (uniform sample step `dt_seconds`) into a
/// `64 B` [`KoopmanWindModes64`] spectral decomposition via Prony/Hankel-DMD spectral extraction
/// + nonlinear damped-sinusoid least-squares refinement.
#[must_use]
pub fn fit_koopman_flora_modes(samples: &[f32; 16], dt_seconds: f32) -> KoopmanWindModes64 {
    let dt = dt_seconds.max(1e-4);
    let mut residual = [0.0f64; 16];
    for (dst, &s) in residual.iter_mut().zip(samples.iter()) {
        *dst = f64::from(s);
    }

    let mut modes = [KoopmanMode::default(); 4];
    let energy0: f64 = residual.iter().map(|v| v * v).sum();
    if energy0 <= 1e-18 {
        return KoopmanWindModes64 { modes };
    }

    // Greedy orthogonal spectral pursuit with Hankel-AR(2) spectral initialization +
    // Gauss-Newton refinement on (omega, sigma) and exact linear least-squares on (cos, sin).
    let dt64 = f64::from(dt);
    let nyquist_omega = PI as f64 / dt64;

    for slot in &mut modes {
        let rem_energy: f64 = residual.iter().map(|v| v * v).sum();
        if rem_energy <= 1e-12 * energy0 {
            break;
        }

        // 1. Estimate dominant (omega, sigma) by scanning damped complex DFT + Hankel AR(2) refine.
        let mut best_omega = 0.0f64;
        let mut best_sigma = 0.0f64;
        let mut best_err = f64::INFINITY;
        let mut best_ab = (0.0f64, 0.0f64);

        let omega_steps = 64usize;
        let sigma_candidates = [0.0f64, 0.25, 0.6, 1.2, 2.5];
        for &sigma in &sigma_candidates {
            for w_idx in 0..=omega_steps {
                let omega = (w_idx as f64 / omega_steps as f64) * nyquist_omega * 0.95;
                let (a, b, err) = solve_mode_ab(&residual, dt64, omega, sigma);
                if err < best_err {
                    best_err = err;
                    best_omega = omega;
                    best_sigma = sigma;
                    best_ab = (a, b);
                }
            }
        }

        // 2. Coordinate-descent polish on (omega, sigma) around the coarse peak.
        let mut d_omega = nyquist_omega / (omega_steps as f64);
        let mut d_sigma = 0.4f64;
        for _ in 0..14 {
            for &so in &[-1.0, 0.0, 1.0] {
                for &ss in &[-1.0, 0.0, 1.0] {
                    let cand_w = (best_omega + so * d_omega).clamp(0.0, nyquist_omega);
                    let cand_s = (best_sigma + ss * d_sigma).clamp(-0.5, 8.0);
                    let (a, b, err) = solve_mode_ab(&residual, dt64, cand_w, cand_s);
                    if err < best_err {
                        best_err = err;
                        best_omega = cand_w;
                        best_sigma = cand_s;
                        best_ab = (a, b);
                    }
                }
            }
            d_omega *= 0.5;
            d_sigma *= 0.5;
        }

        // Convert a*cos(wt) + b*sin(wt) => A * cos(wt + phi) with phi = atan2(-b, a).
        let (a, b) = best_ab;
        let amp = (a * a + b * b).sqrt();
        let phase = (-b).atan2(a);

        // Subtract fitted mode from residual.
        for (i, res) in residual.iter_mut().enumerate() {
            let t = i as f64 * dt64;
            let val = amp * (-best_sigma * t).exp() * (best_omega * t + phase).cos();
            *res -= val;
        }

        *slot = KoopmanMode {
            omega_rad_s: best_omega as f32,
            damping_sigma: best_sigma as f32,
            amplitude: amp as f32,
            phase_rad: phase as f32,
        };
    }

    KoopmanWindModes64 { modes }
}

fn solve_mode_ab(y: &[f64; 16], dt: f64, omega: f64, sigma: f64) -> (f64, f64, f64) {
    let mut g00 = 0.0f64;
    let mut g01 = 0.0f64;
    let mut g11 = 0.0f64;
    let mut r0 = 0.0f64;
    let mut r1 = 0.0f64;

    for (i, &yi) in y.iter().enumerate() {
        let t = i as f64 * dt;
        let env = (-sigma * t).exp();
        let c = env * (omega * t).cos();
        let s = env * (omega * t).sin();
        g00 += c * c;
        g01 += c * s;
        g11 += s * s;
        r0 += c * yi;
        r1 += s * yi;
    }

    let det = g00 * g11 - g01 * g01;
    let (a, b) = if det.abs() > 1e-12 {
        ((g11 * r0 - g01 * r1) / det, (-g01 * r0 + g00 * r1) / det)
    } else if g00 > 1e-12 {
        (r0 / g00, 0.0)
    } else {
        (0.0, 0.0)
    };

    let mut err = 0.0f64;
    for (i, &yi) in y.iter().enumerate() {
        let t = i as f64 * dt;
        let env = (-sigma * t).exp();
        let pred = a * env * (omega * t).cos() + b * env * (omega * t).sin();
        let d = yi - pred;
        err += d * d;
    }
    (a, b, err)
}

// ============================================================================
// 9. Bet M2: Collar Welding (`smin`), Compound Twig Atlas, Colliders & Wind Rig
// ============================================================================

/// Polynomial smooth minimum (`smin`) for analytical branch-collar filleting (`junction.js`).
#[inline]
#[must_use]
pub fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    let kf = k.max(1e-5);
    let h = (kf - (a - b).abs()).max(0.0) / kf;
    a.min(b) - h * h * kf * 0.25
}

/// Output of [`weld_branch_collar_junction`] with `joint = (parent_u, parent_v, blend)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CollarWeldResult {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// Per-vertex `(parent_u, parent_v, blend_weight)` for bark shader collar cross-fading.
    pub joints: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

/// Welds a child branch base onto a parent surface (`junction.js` cubic Hermite collar flare
/// + analytical `smin_poly` fillet) emitting `joint = (parent_u, parent_v, blend)`.
#[must_use]
pub fn weld_branch_collar_junction(
    parent_center: Vec3,
    parent_normal: Vec3,
    parent_radius: f32,
    parent_uv: [f32; 2],
    child_spine: &[Vec3],
    child_radii: &[f32],
    sides: usize,
) -> CollarWeldResult {
    let mut out = CollarWeldResult::default();
    if child_spine.len() < 2 || child_radii.len() != child_spine.len() {
        return out;
    }
    let rad_segs = sides.max(4);
    let collar_rows = 5usize;
    let tip_idx = 1usize.min(child_spine.len() - 1);
    let tip_pos = child_spine[tip_idx];
    let dir = (tip_pos - child_spine[0]).normalize_or(parent_normal);
    let frames = parallel_transport_frames(child_spine, Some(parent_normal));
    let k_smin = child_radii[0].max(0.02) * 0.65;

    // Emit collar flare rings (rows 0..collar_rows) + remaining child spine rings
    let total_rings = collar_rows + child_spine.len() - 1;
    let stride = rad_segs + 1;

    for r in 0..total_rings {
        let (center, tang, n_ax, b_ax, base_rad, t_collar, v_coord) = if r < collar_rows {
            let t = r as f32 / collar_rows as f32;
            // Cubic Hermite / Bezier collar blend tucked 0.09*r beneath parent bark
            let root = parent_center - parent_normal * (0.09 * parent_radius);
            let ctrl_a = root.lerp(tip_pos, 0.57) + parent_normal * (0.09 * parent_radius);
            let ctrl_b = tip_pos - dir * (0.38 * tip_pos.distance(parent_center)).min(1.22 * parent_radius);
            let omt = 1.0 - t;
            let pos = root * (omt * omt * omt)
                + ctrl_a * (3.0 * omt * omt * t)
                + ctrl_b * (3.0 * omt * t * t)
                + tip_pos * (t * t * t);
            let fillet = smin_poly(
                (1.0 - t) * parent_radius * 0.35 + child_radii[0],
                child_radii[0] * (1.0 + 0.32 * (-15.0 * t).exp()),
                k_smin,
            );
            (
                pos,
                frames[0].tangent,
                frames[0].normal,
                frames[0].binormal,
                fillet.max(child_radii[0] * 0.8),
                t,
                t * 0.25,
            )
        } else {
            let ci = r - collar_rows + 1;
            let f = &frames[ci];
            (
                f.origin,
                f.tangent,
                f.normal,
                f.binormal,
                child_radii[ci].max(0.004),
                1.0,
                0.25 + f.arc_length,
            )
        };

        let blend = if t_collar < 0.06 {
            1.0
        } else if t_collar >= 0.55 {
            0.0
        } else {
            let u = (t_collar - 0.06) / 0.49;
            1.0 - u * u * (3.0 - 2.0 * u)
        };

        for s in 0..=rad_segs {
            let u = s as f32 / rad_segs as f32;
            let ang = u * TAU;
            let radial = (n_ax * ang.cos() + b_ax * ang.sin()).normalize_or(Vec3::X);
            let pos = center + radial * base_rad;
            let blended_n = radial.lerp(parent_normal, blend * 0.65).normalize_or(radial);
            let _ = tang;
            out.positions.push(pos.to_array());
            out.normals.push(blended_n.to_array());
            out.uvs.push([u, v_coord]);
            out.joints.push([
                parent_uv[0] + 0.08 * ang.cos(),
                parent_uv[1] + 0.08 * ang.sin(),
                blend,
            ]);
        }
    }

    for r in 0..(total_rings - 1) {
        for s in 0..rad_segs {
            let a = (r * stride + s) as u32;
            let b = a + 1;
            let c = a + stride as u32;
            let d = c + 1;
            out.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    out
}

/// Configuration for [`bake_compound_twig_atlas`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompoundTwigAtlasConfig {
    /// Output square atlas resolution (default `512`).
    pub size: u32,
    pub q0_leaves: usize,
    pub q1_leaves: usize,
    pub q2_needle_fascicles: usize,
    pub q3_needle_fascicles: usize,
    pub seed: u32,
}

impl Default for CompoundTwigAtlasConfig {
    fn default() -> Self {
        Self {
            size: 512,
            q0_leaves: 11,
            q1_leaves: 15,
            q2_needle_fascicles: 14,
            q3_needle_fascicles: 15,
            seed: 42,
        }
    }
}

/// Baked 2x2 compound twig & conifer needle spray atlas (`_albedo`, `_normal`, `_orm`, `_translucency`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompoundTwigAtlas {
    pub width: u32,
    pub height: u32,
    pub albedo: Vec<u8>,
    pub normal: Vec<u8>,
    pub orm: Vec<u8>,
    pub translucency: Vec<u8>,
}

/// Fast AABB-culled SDF baker producing a `512x512` (or custom size) 2x2 compound twig
/// and conifer needle fascicle atlas (`9..=15` leaflets/fascicles per quadrant).
#[must_use]
pub fn bake_compound_twig_atlas(config: &CompoundTwigAtlasConfig) -> CompoundTwigAtlas {
    let size = config.size.clamp(64, 1024) as usize;
    let half = size / 2;
    let total_px = size * size;
    let mut albedo = vec![0u8; total_px * 4];
    let mut normal = vec![128u8; total_px * 4];
    let mut orm = vec![0u8; total_px * 4];
    let mut translucency = vec![0u8; total_px];

    for px in normal.chunks_exact_mut(4) {
        px[2] = 255;
        px[3] = 255;
    }

    let mut sdf_grid = vec![-1e9f32; half * half];
    bake_broadleaf_quad_aabb(
        &mut albedo,
        &mut normal,
        &mut orm,
        &mut translucency,
        &mut sdf_grid,
        size,
        half,
        0,
        0,
        config.q0_leaves.clamp(9, 15),
        config.seed,
    );
    bake_broadleaf_quad_aabb(
        &mut albedo,
        &mut normal,
        &mut orm,
        &mut translucency,
        &mut sdf_grid,
        size,
        half,
        1,
        0,
        config.q1_leaves.clamp(9, 15),
        config.seed.wrapping_add(17),
    );
    bake_conifer_quad_aabb(
        &mut albedo,
        &mut normal,
        &mut orm,
        &mut translucency,
        &mut sdf_grid,
        size,
        half,
        0,
        1,
        config.q2_needle_fascicles.clamp(9, 15),
        0.0085,
    );
    bake_conifer_quad_aabb(
        &mut albedo,
        &mut normal,
        &mut orm,
        &mut translucency,
        &mut sdf_grid,
        size,
        half,
        1,
        1,
        config.q3_needle_fascicles.clamp(9, 15),
        0.0065,
    );

    CompoundTwigAtlas {
        width: size as u32,
        height: size as u32,
        albedo,
        normal,
        orm,
        translucency,
    }
}

#[inline]
fn sd_segment_2d(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = bax * bax + bay * bay;
    let h = if denom > 1e-9 {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    ((dx * dx + dy * dy).sqrt(), h)
}

#[allow(clippy::too_many_arguments)]
fn bake_broadleaf_quad_aabb(
    albedo: &mut [u8],
    normal: &mut [u8],
    orm: &mut [u8],
    translucency: &mut [u8],
    sdf_grid: &mut [f32],
    atlas_size: usize,
    half: usize,
    qx: usize,
    qy: usize,
    n_leaves: usize,
    seed: u32,
) {
    sdf_grid.fill(-1e9);
    let ox = qx * half;
    let oy = qy * half;
    let inv = 1.0 / half as f32;
    let scale_px = half as f32;

    // 1. Woody rachis AABB
    let x0 = ((0.47 * scale_px).floor() as isize).max(0) as usize;
    let x1 = ((0.53 * scale_px).ceil() as isize).min(half as isize) as usize;
    let y0 = ((0.04 * scale_px).floor() as isize).max(0) as usize;
    let y1 = ((0.90 * scale_px).ceil() as isize).min(half as isize) as usize;
    for y in y0..y1 {
        let v = (y as f32 + 0.5) * inv;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) * inv;
            let (d, h) = sd_segment_2d(u, v, 0.50, 0.06, 0.50, 0.88);
            let sdf = d - 0.014 * (1.0 - 0.55 * h);
            let alpha_f = (0.5 - sdf * scale_px).clamp(0.0, 1.0);
            if alpha_f > 0.0 {
                sdf_grid[y * half + x] = -sdf;
                let idx = (oy + y) * atlas_size + (ox + x);
                let p4 = idx * 4;
                albedo[p4..p4 + 4].copy_from_slice(&[92, 74, 52, (alpha_f * 255.0).round() as u8]);
                orm[p4..p4 + 4].copy_from_slice(&[220, 215, 0, 128]);
                translucency[idx] = 20;
            }
        }
    }

    // 2. AABB-culled serrated leaflets
    let count = n_leaves.min(15);
    for i in 0..count {
        let is_terminal = i == count - 1;
        let t = if is_terminal {
            0.88
        } else {
            0.16 + 0.68 * (i as f32 / (count - 1).max(1) as f32)
        };
        let side = if is_terminal {
            0.0
        } else if i % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        let ax = 0.50 + 0.04 * (t * 3.14 + seed as f32).sin();
        let ay = 0.10 + 0.78 * t;
        let angle = if is_terminal {
            std::f32::consts::FRAC_PI_2
        } else {
            std::f32::consts::FRAC_PI_2 - side * (0.72 + 0.14 * (1.0 - t))
        };
        let len = if is_terminal {
            0.20
        } else {
            0.16 + 0.07 * (t * PI).sin()
        };
        let hw = len * 0.34;
        let (sa, ca) = angle.sin_cos();
        let pad = hw * 1.25 + 0.016;
        let bx = ax + ca * len;
        let by = ay + sa * len;
        let min_x = (((ax.min(bx) - pad) * scale_px).floor() as isize).max(0) as usize;
        let max_x = (((ax.max(bx) + pad) * scale_px).ceil() as isize).min(half as isize) as usize;
        let min_y = (((ay.min(by) - pad) * scale_px).floor() as isize).max(0) as usize;
        let max_y = (((ay.max(by) + pad) * scale_px).ceil() as isize).min(half as isize) as usize;

        for y in min_y..max_y {
            let v = (y as f32 + 0.5) * inv;
            let ry = v - ay;
            for x in min_x..max_x {
                let u = (x as f32 + 0.5) * inv;
                let rx = u - ax;
                let lx = rx * ca + ry * sa;
                if lx < -0.015 || lx > len + 0.015 {
                    continue;
                }
                let ly = -rx * sa + ry * ca;
                if ly.abs() > hw * 1.25 + 0.015 {
                    continue;
                }
                let f = (lx / len).clamp(0.0, 1.0);
                let arch = (4.0 * f * (1.0 - f)).max(0.0).sqrt();
                let phase = (f * 10.0).fract();
                let w = hw * arch * (1.0 + 0.14 * (phase - 0.65));
                let sdf = (ly.abs() - w).max((lx - len).max(-lx));
                let neg_sdf = -sdf;
                let gidx = y * half + x;
                if neg_sdf > sdf_grid[gidx] && neg_sdf > -0.008 {
                    sdf_grid[gidx] = neg_sdf;
                    let alpha_f = (0.5 + neg_sdf * scale_px).clamp(0.0, 1.0);
                    let vein = (1.0 - (ly.abs() * 45.0).min(1.0)).max(0.0);
                    let tip_mix = f * 0.45 + vein * 0.2;
                    let idx = (oy + y) * atlas_size + (ox + x);
                    let p4 = idx * 4;
                    albedo[p4] = (76.0 + 75.0 * tip_mix) as u8;
                    albedo[p4 + 1] = (128.0 + 62.0 * tip_mix) as u8;
                    albedo[p4 + 2] = (46.0 + 28.0 * tip_mix) as u8;
                    albedo[p4 + 3] = (alpha_f * 255.0).round() as u8;
                    let gx = -sa * ly.signum();
                    let gy = ca * ly.signum();
                    normal[p4] = ((0.5 + 0.28 * gx * (1.0 - vein)) * 255.0).clamp(0.0, 255.0) as u8;
                    normal[p4 + 1] =
                        ((0.5 + 0.28 * gy * (1.0 - vein)) * 255.0).clamp(0.0, 255.0) as u8;
                    normal[p4 + 2] = 240;
                    normal[p4 + 3] = 255;
                    let rough = (115.0 + 40.0 * vein) as u8;
                    let sss = (175.0 - 65.0 * vein) as u8;
                    orm[p4..p4 + 4].copy_from_slice(&[240, rough, 0, 160]);
                    translucency[idx] = sss;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bake_conifer_quad_aabb(
    albedo: &mut [u8],
    normal: &mut [u8],
    orm: &mut [u8],
    translucency: &mut [u8],
    sdf_grid: &mut [f32],
    atlas_size: usize,
    half: usize,
    qx: usize,
    qy: usize,
    n_fascicles: usize,
    needle_half_w: f32,
) {
    sdf_grid.fill(-1e9);
    let ox = qx * half;
    let oy = qy * half;
    let inv = 1.0 / half as f32;
    let scale_px = half as f32;

    let x0 = ((0.47 * scale_px).floor() as isize).max(0) as usize;
    let x1 = ((0.53 * scale_px).ceil() as isize).min(half as isize) as usize;
    let y0 = ((0.04 * scale_px).floor() as isize).max(0) as usize;
    let y1 = ((0.92 * scale_px).ceil() as isize).min(half as isize) as usize;
    for y in y0..y1 {
        let v = (y as f32 + 0.5) * inv;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) * inv;
            let (d, h) = sd_segment_2d(u, v, 0.50, 0.06, 0.50, 0.90);
            let sdf = d - 0.015 * (1.0 - 0.5 * h);
            let alpha_f = (0.5 - sdf * scale_px).clamp(0.0, 1.0);
            if alpha_f > 0.0 {
                sdf_grid[y * half + x] = -sdf;
                let idx = (oy + y) * atlas_size + (ox + x);
                let p4 = idx * 4;
                albedo[p4..p4 + 4].copy_from_slice(&[104, 72, 48, (alpha_f * 255.0).round() as u8]);
                orm[p4..p4 + 4].copy_from_slice(&[210, 220, 0, 128]);
                translucency[idx] = 15;
            }
        }
    }

    let fasc = n_fascicles.min(15);
    let pad = needle_half_w + 0.012;
    for i in 0..fasc {
        let t = 0.14 + 0.78 * (i as f32 / (fasc - 1).max(1) as f32);
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let sx = 0.50;
        let sy = 0.10 + 0.78 * t;
        for p in 0..2 {
            let spread = 0.14 * (p as f32 - 0.5);
            let ang = std::f32::consts::FRAC_PI_2 - side * (0.58 + 0.18 * (1.0 - t)) + spread;
            let len = 0.22 + 0.07 * (t * PI).sin();
            let bx = sx + ang.cos() * len;
            let by = sy + ang.sin() * len;
            let min_x = (((sx.min(bx) - pad) * scale_px).floor() as isize).max(0) as usize;
            let max_x = (((sx.max(bx) + pad) * scale_px).ceil() as isize).min(half as isize) as usize;
            let min_y = (((sy.min(by) - pad) * scale_px).floor() as isize).max(0) as usize;
            let max_y = (((sy.max(by) + pad) * scale_px).ceil() as isize).min(half as isize) as usize;
            for y in min_y..max_y {
                let v = (y as f32 + 0.5) * inv;
                for x in min_x..max_x {
                    let u = (x as f32 + 0.5) * inv;
                    let (d, h) = sd_segment_2d(u, v, sx, sy, bx, by);
                    let neg_sdf = -(d - needle_half_w * (1.0 - 0.55 * h));
                    let gidx = y * half + x;
                    if neg_sdf > sdf_grid[gidx] && neg_sdf > -0.008 {
                        sdf_grid[gidx] = neg_sdf;
                        let alpha_f = (0.5 + neg_sdf * scale_px).clamp(0.0, 1.0);
                        let idx = (oy + y) * atlas_size + (ox + x);
                        let p4 = idx * 4;
                        albedo[p4] = (54.0 + 48.0 * h) as u8;
                        albedo[p4 + 1] = (106.0 + 52.0 * h) as u8;
                        albedo[p4 + 2] = (58.0 + 24.0 * h) as u8;
                        albedo[p4 + 3] = (alpha_f * 255.0).round() as u8;
                        normal[p4..p4 + 4].copy_from_slice(&[128, 136, 245, 255]);
                        orm[p4..p4 + 4].copy_from_slice(&[235, 135, 0, 140]);
                        translucency[idx] = 140;
                    }
                }
            }
        }
    }
}

/// Extracts per-row `[left_u, right_u]` tight UV silhouette bounds (`bladeContours`) from an RGBA8 alpha channel.
#[must_use]
pub fn blade_contours_from_alpha(
    rgba: &[u8],
    width: u32,
    height: u32,
    row_bins: usize,
    cutoff_u8: u8,
) -> Vec<[f32; 2]> {
    let bins = row_bins.max(2);
    if width == 0 || height == 0 || rgba.len() != (width * height * 4) as usize {
        return vec![[0.0, 1.0]; bins];
    }
    let mut out = Vec::with_capacity(bins);
    for b in 0..bins {
        let y0 = (b * height as usize) / bins;
        let y1 = (((b + 1) * height as usize) / bins).max(y0 + 1).min(height as usize);
        let mut min_x = width as usize;
        let mut max_x = 0usize;
        let mut any = false;
        for y in y0..y1 {
            for x in 0..width as usize {
                if rgba[(y * width as usize + x) * 4 + 3] >= cutoff_u8 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x + 1);
                    any = true;
                }
            }
        }
        if any {
            out.push([
                (min_x as f32 / width as f32).clamp(0.0, 1.0),
                (max_x as f32 / width as f32).clamp(0.0, 1.0),
            ]);
        } else {
            out.push([0.45, 0.55]);
        }
    }
    out
}

/// Capsule collider covering the trunk or a primary limb.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TreeCapsuleCollider {
    pub center_a: Vec3,
    pub center_b: Vec3,
    pub radius: f32,
    pub limb_index: usize,
}

/// Builds trunk + top-8 primary limb capsule colliders (`<= 9` capsules total).
#[must_use]
pub fn create_tree_colliders(
    spines: &[Vec<Vec3>],
    radii: &[Vec<f32>],
) -> Vec<TreeCapsuleCollider> {
    let mut candidates: Vec<(f32, TreeCapsuleCollider)> = Vec::new();
    for (idx, (pts, rads)) in spines.iter().zip(radii.iter()).enumerate() {
        if pts.len() < 2 || rads.is_empty() {
            continue;
        }
        let a = pts[0];
        let b = pts[pts.len() - 1];
        let max_r = rads.iter().copied().fold(0.0f32, f32::max).max(0.02);
        let score = if idx == 0 {
            f32::INFINITY
        } else {
            a.distance(b) * max_r
        };
        candidates.push((
            score,
            TreeCapsuleCollider {
                center_a: a,
                center_b: b,
                radius: max_r,
                limb_index: idx,
            },
        ));
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    candidates.truncate(9);
    candidates.into_iter().map(|(_, c)| c).collect()
}

/// Single skeletal bone in a [`TreeWindRig`] (`<= 64` bones).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TreeWindBone {
    pub parent: i16,
    pub pivot: Vec3,
    pub tip: Vec3,
    pub length: f32,
    pub order: u8,
}

/// 4-bone linear skinning weights for collar blending (`rig.js`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TreeWindVertexWeight {
    pub bone_indices: [u8; 4],
    pub bone_weights: [f32; 4],
}

/// Compact skeletal wind rig (`<= 64` bones + 4-bone collar weights).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TreeWindRig {
    pub bones: Vec<TreeWindBone>,
    pub vertex_weights: Vec<TreeWindVertexWeight>,
}

/// Builds a `<= 64`-bone hierarchical skeletal wind rig (`up to 6 trunk bones` + greedy
/// `length / (1 + 0.32*(order - 1))` limb selection + 4-bone collar weights).
#[must_use]
pub fn create_tree_wind_rig(
    spines: &[Vec<Vec3>],
    orders: &[u8],
    parents: &[i16],
    vertex_limb_ids: &[usize],
    vertex_ts: &[f32],
    max_bones: usize,
) -> TreeWindRig {
    let cap = max_bones.clamp(4, 64);
    if spines.is_empty() {
        return TreeWindRig::default();
    }

    let mut bones = Vec::with_capacity(cap);
    let mut limb_to_first_bone: Vec<Option<usize>> = vec![None; spines.len()];
    let mut limb_bone_counts: Vec<usize> = vec![0; spines.len()];

    // Allocate up to 6 sequential trunk bones
    if let Some(trunk) = spines.first()
        && trunk.len() >= 2
    {
        let trunk_bones = (trunk.len() - 1).clamp(1, 6.min(cap));
        limb_to_first_bone[0] = Some(0);
        limb_bone_counts[0] = trunk_bones;
        for b in 0..trunk_bones {
            let i0 = (b * (trunk.len() - 1)) / trunk_bones;
            let i1 = (((b + 1) * (trunk.len() - 1)) / trunk_bones).max(i0 + 1);
            let p0 = trunk[i0];
            let p1 = trunk[i1];
            bones.push(TreeWindBone {
                parent: if b == 0 { -1 } else { (b - 1) as i16 },
                pivot: p0,
                tip: p1,
                length: p0.distance(p1),
                order: 0,
            });
        }
    }

    // Rank remaining limbs by `length / (1 + 0.32*(order - 1))`
    let mut scored: Vec<(f32, usize)> = Vec::new();
    for (idx, pts) in spines.iter().enumerate().skip(1) {
        if pts.len() < 2 {
            continue;
        }
        let len: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
        let ord = orders.get(idx).copied().unwrap_or(1).max(1);
        let score = len / (1.0 + 0.32 * f32::from(ord - 1));
        scored.push((score, idx));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_, idx) in scored {
        if bones.len() >= cap {
            break;
        }
        let pts = &spines[idx];
        let p_limb = parents.get(idx).copied().unwrap_or(0).max(0) as usize;
        let parent_bone = limb_to_first_bone
            .get(p_limb)
            .copied()
            .flatten()
            .map_or(0i16, |b| b as i16);
        let bone_id = bones.len();
        limb_to_first_bone[idx] = Some(bone_id);
        limb_bone_counts[idx] = 1;
        bones.push(TreeWindBone {
            parent: parent_bone,
            pivot: pts[0],
            tip: pts[pts.len() - 1],
            length: pts[0].distance(pts[pts.len() - 1]),
            order: orders.get(idx).copied().unwrap_or(1),
        });
    }

    if bones.is_empty() {
        return TreeWindRig::default();
    }

    // Assign 4-bone collar weights (`t < 0.42` blends with parent bone)
    let n_verts = vertex_limb_ids.len().min(vertex_ts.len());
    let mut vertex_weights = Vec::with_capacity(n_verts);
    for i in 0..n_verts {
        let mut limb = vertex_limb_ids[i].min(spines.len() - 1);
        while limb > 0 && limb_to_first_bone[limb].is_none() {
            limb = parents.get(limb).copied().unwrap_or(0).max(0) as usize;
        }
        let first_b = limb_to_first_bone[limb].unwrap_or(0);
        let count_b = limb_bone_counts[limb].max(1);
        let t = vertex_ts[i].clamp(0.0, 1.0);
        let local_b = (first_b + ((t * count_b as f32).floor() as usize).min(count_b - 1))
            .min(bones.len() - 1);
        let parent_b = bones[local_b].parent;
        if parent_b >= 0 && t < 0.42 {
            let parent_w = ((0.42 - t) / 0.42 * 0.5).clamp(0.0, 0.5);
            vertex_weights.push(TreeWindVertexWeight {
                bone_indices: [local_b as u8, parent_b as u8, 0, 0],
                bone_weights: [1.0 - parent_w, parent_w, 0.0, 0.0],
            });
        } else {
            vertex_weights.push(TreeWindVertexWeight {
                bone_indices: [local_b as u8, 0, 0, 0],
                bone_weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    TreeWindRig {
        bones,
        vertex_weights,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptf_avoids_frenet_inflection_flips_on_s_curve() {
        // S-curve in XY with clear inflection point at t = 0.5 (x changes concavity).
        let mut pts = Vec::new();
        for i in 0..=32 {
            let t = i as f32 / 32.0;
            let y = t * 6.0;
            let x = (t * TAU).sin() * 1.2;
            let z = (t * PI).sin() * 0.4;
            pts.push(Vec3::new(x, y, z));
        }

        let frames = parallel_transport_frames(&pts, Some(Vec3::Z));
        assert_eq!(frames.len(), pts.len());

        for w in frames.windows(2) {
            let n_dot = w[0].normal.dot(w[1].normal);
            let b_dot = w[0].binormal.dot(w[1].binormal);
            assert!(n_dot > 0.9, "PTF normal flipped at inflection: dot={n_dot}");
            assert!(
                b_dot > 0.9,
                "PTF binormal flipped at inflection: dot={b_dot}"
            );
            assert!((w[1].normal.length() - 1.0).abs() < 1e-5);
            assert!(w[1].tangent.dot(w[1].normal).abs() < 1e-5);
        }
    }

    #[test]
    fn plaited_branch_fork_is_watertight_manifold_with_continuous_uvs() {
        let spec = PlaitedBranchForkSpec {
            parent_spine: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.05, 2.0, 0.0),
                Vec3::new(0.1, 3.0, 0.0),
                Vec3::new(0.1, 4.0, 0.0),
            ],
            parent_radii: vec![0.45, 0.40, 0.35, 0.28, 0.20],
            child_spine: vec![
                Vec3::new(0.35, 1.9, 0.0),
                Vec3::new(0.95, 2.5, 0.15),
                Vec3::new(1.55, 3.1, 0.30),
            ],
            child_radii: vec![0.24, 0.16, 0.08],
            fork_ring_index: 1,
            fork_sector_index: 0,
            parent_radial_segments: 12,
            bark: PlaitedBarkConfig {
                radial_segments: 8,
                strand_count: 5,
                ridge_amplitude: 0.025,
                twist_turns: 0.5,
                uv_v_scale: 1.0,
            },
            material_slot: 0,
        };

        let (mesh, he) = build_plaited_branch_fork_mesh(&spec, true);
        assert!(!mesh.faces.is_empty());
        assert!(
            he.is_manifold(),
            "plaited branch fork must be strictly 2-manifold"
        );
        assert!(
            he.boundary_edges().is_empty(),
            "capped plaited branch fork must have zero boundary edges, got {}",
            he.boundary_edges().len()
        );
        for &area in he.face_areas() {
            assert!(area > 1e-6, "branch fork emitted degenerate zero-area face");
        }
    }

    #[test]
    fn proportional_flora_lod_scales_leaves_and_feeds_meshlets() {
        let branch = FloraBranchInput {
            spine: (0..=8)
                .map(|i| Vec3::new(0.0, i as f32 * 0.5, 0.0))
                .collect(),
            radii: (0..=8).map(|i| 0.3 - i as f32 * 0.025).collect(),
            radial_segments: 10,
            material_slot: 0,
        };
        let leaves: Vec<FloraLeafCard> = (0..16)
            .map(|i| {
                let a = TAU * (i as f32) / 16.0;
                FloraLeafCard {
                    center: Vec3::new(a.cos() * 1.2, 3.2 + (i % 3) as f32 * 0.3, a.sin() * 1.2),
                    normal: Vec3::new(a.cos(), 0.5, a.sin()).normalize(),
                    tangent: Vec3::new(-a.sin(), 0.0, a.cos()).normalize(),
                    width: 0.5,
                    height: 0.5,
                    material_slot: 1,
                }
            })
            .collect();

        let lod0 = decimate_flora_lod(
            std::slice::from_ref(&branch),
            &leaves,
            &ProportionalFloraLodConfig::for_lod(0),
            &QemSimplifierConfig::default(),
        );
        let lod2 = decimate_flora_lod(
            &[branch],
            &leaves,
            &ProportionalFloraLodConfig::for_lod(2),
            &QemSimplifierConfig::default(),
        );

        assert_eq!(lod0.surviving_leaf_count, 16);
        assert_eq!(lod2.surviving_leaf_count, 4);
        // Leaf scaling (2.0x -> 4.0x area per card) preserves total canopy silhouette area!
        assert!(
            (lod0.total_leaf_area - lod2.total_leaf_area).abs() < 1e-3,
            "leaf coverage area changed across LODs: {} vs {}",
            lod0.total_leaf_area,
            lod2.total_leaf_area
        );
        assert!(lod2.mesh.triangle_count() < lod0.mesh.triangle_count());
        assert!(!lod2.meshlets.is_empty());
        for m in &lod2.meshlets {
            assert!(m.vertices.len() <= 64);
            assert!(m.triangles.len() <= 124);
        }
    }

    #[test]
    fn seedthree_alpha_coverage_mips_and_multichannel_atlas_pack() {
        let leaf = generate_procedural_leaf_sprite("oak_leaf", 32);
        let mips = alpha_coverage_mip_chain(&leaf.albedo_rgba, leaf.width, leaf.height, 0.5);
        assert_eq!(mips.len(), 6); // 32, 16, 8, 4, 2, 1
        let base_cov = mips[0].alpha_coverage;
        assert!(base_cov > 0.25 && base_cov < 0.75);
        for m in &mips[1..4] {
            assert!(
                (m.alpha_coverage - base_cov).abs() < 0.12,
                "mip {} coverage drifted: base={base_cov}, mip={}",
                m.level,
                m.alpha_coverage
            );
        }

        let leaf2 = generate_procedural_leaf_sprite("fern_frond", 16);
        let atlas = pack_flora_atlas(&[leaf, leaf2], 2);
        assert_eq!(atlas.regions.len(), 2);
        let expected_rgba = (atlas.width * atlas.height * 4) as usize;
        let expected_r8 = (atlas.width * atlas.height) as usize;
        assert_eq!(atlas.albedo.len(), expected_rgba);
        assert_eq!(atlas.normal.len(), expected_rgba);
        assert_eq!(atlas.roughness.len(), expected_r8);
        assert_eq!(atlas.translucency.len(), expected_r8);
        assert_eq!(atlas.uv_nectar.len(), expected_rgba);

        let r0 = &atlas.regions[0];
        let r1 = &atlas.regions[1];
        let overlap_x = r0.uv_min[0] < r1.uv_max[0] && r0.uv_max[0] > r1.uv_min[0];
        let overlap_y = r0.uv_min[1] < r1.uv_max[1] && r0.uv_max[1] > r1.uv_min[1];
        assert!(!(overlap_x && overlap_y));
    }

    #[test]
    fn eigen_foliage_svd_achieves_orthogonal_basis_and_8b_compression() {
        assert_eq!(std::mem::size_of::<EigenFoliageWeight8>(), 8);
        // Generate 48 twig clusters of 32 vertices (96 floats = 384 B raw) spanning 3 dominant modes.
        let dim = 96usize;
        let mut clusters = Vec::with_capacity(48);
        for i in 0..48 {
            let a = ((i as f32) * 0.37).sin();
            let b = ((i as f32) * 0.71).cos();
            let c = ((i as f32) * 0.19).sin();
            let mut vec = vec![0.0f32; dim];
            for (j, slot) in vec.iter_mut().enumerate() {
                let jf = j as f32 * 0.1;
                *slot = 0.4 * jf.sin() + a * 0.3 * jf.cos() + b * 0.2 * (2.0 * jf).sin() + c * 0.1;
            }
            clusters.push(vec);
        }

        let (pack, weights) = fit_eigen_foliage_basis(&clusters, 8);
        assert_eq!(pack.k, 8);
        assert_eq!(weights.len(), 48);
        assert!(pack.explained_variance_ratio > 0.99);

        // Verify basis vectors are mutually orthogonal and unit length.
        for i in 0..pack.k {
            let norm: f32 = pack.basis_vectors[i]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-3);
            for j in (i + 1)..pack.k {
                let dot: f32 = pack.basis_vectors[i]
                    .iter()
                    .zip(pack.basis_vectors[j].iter())
                    .map(|(&u, &v)| u * v)
                    .sum();
                assert!(dot.abs() < 1e-3, "basis {i},{j} not orthogonal: dot={dot}");
            }
        }

        // Verify reconstruction fidelity and >95% per-instance footprint reduction (8 B vs 384 B).
        let recon = pack.reconstruct_8(&weights[7]);
        let max_err = recon
            .iter()
            .zip(clusters[7].iter())
            .map(|(&r, &o)| (r - o).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.02,
            "EigenFoliage max reconstruction error {max_err} too large"
        );
        assert!(8.0 / (dim * 4) as f32 <= 0.03);
    }

    #[test]
    fn light_field_kan_distills_4d_samples_under_2kib() {
        let mut samples = Vec::new();
        for vi in 0..6 {
            let va = vi as f32 * 0.5;
            let view_dir = Vec3::new(va.cos(), 0.55, va.sin()).normalize();
            for si in 0..4 {
                let sa = si as f32 * 0.8;
                let sun_dir = Vec3::new(sa.cos(), 0.7, sa.sin()).normalize();
                let backlit = (-view_dir.dot(sun_dir)).max(0.0);
                samples.push(LightFieldSample {
                    view_dir,
                    sun_dir,
                    albedo: [0.18 + 0.1 * backlit, 0.48 + 0.2 * backlit, 0.14],
                    normal: (view_dir * 0.7 + Vec3::Y * 0.3).normalize(),
                    parallax_depth: 0.4 + 0.1 * view_dir.y,
                    alpha: 0.92,
                    backlit_sss: backlit * 0.6,
                });
            }
        }

        let kan = distill_light_field_kan(
            &samples,
            OctahedralProjectionMode::UpperHemisphere,
            3.0,
            260,
        );
        assert!(
            kan.weight_bytes() <= 2048,
            "LightFieldKan2KiB exceeded 2 KiB budget: {} bytes",
            kan.weight_bytes()
        );
        assert!(
            kan.training_rmse < 0.06,
            "LightFieldKan2KiB failed to converge: rmse={}",
            kan.training_rmse
        );

        let pred = kan.evaluate(samples[0].view_dir, samples[0].sun_dir);
        assert!((pred.albedo[1] - samples[0].albedo[1]).abs() < 0.12);
        assert!((pred.alpha - samples[0].alpha).abs() < 0.12);
    }

    #[test]
    fn encode_view_sun_4d_distinguishes_plane_reflected_directions() {
        // Plane spanned by Y and axis (0.85, 0, 0.15) has horizontal normal (-0.15, 0, 0.85).
        let plane_n = Vec3::new(-0.15, 0.0, 0.85).normalize();
        let v1 = Vec3::new(0.25, 0.55, 0.78).normalize();
        let v2 = (v1 - 2.0 * v1.dot(plane_n) * plane_n).normalize();
        assert!(v1.y > 0.0 && v2.y > 0.0);
        assert!(v1.distance(v2) > 0.2);

        let sun = Vec3::new(0.4, 0.8, 0.3).normalize();
        let sun_reflected = (sun - 2.0 * sun.dot(plane_n) * plane_n).normalize();

        for mode in [
            OctahedralProjectionMode::UpperHemisphere,
            OctahedralProjectionMode::FullSphere,
        ] {
            let e1 = encode_view_sun_4d(v1, sun, mode);
            let e2 = encode_view_sun_4d(v2, sun, mode);
            let e3 = encode_view_sun_4d(v1, sun_reflected, mode);
            for v in e1.into_iter().chain(e2).chain(e3) {
                assert!((-1.0..=1.0).contains(&v), "out of [-1, 1]: {v}");
            }
            let dv = (e1[0] - e2[0]).hypot(e1[1] - e2[1]);
            let ds = (e1[2] - e3[2]).hypot(e1[3] - e3[3]);
            assert!(dv > 0.1, "mode {mode:?} collapsed reflected view dirs: {e1:?} vs {e2:?}");
            assert!(ds > 0.1, "mode {mode:?} collapsed reflected sun dirs: {e1:?} vs {e3:?}");
        }
    }

    #[test]
    fn inverse_point_cloud_to_dna_recovers_tree_dimensions_and_envelope() {
        let mut splats = Vec::new();
        // Trunk points from y=0..4, radius ~0.25
        for iy in 0..20 {
            let y = iy as f32 * 0.2;
            for ia in 0..6 {
                let a = TAU * ia as f32 / 6.0;
                splats.push(PointCloudSplat {
                    position: Vec3::new(1.0 + 0.25 * a.cos(), y, -2.0 + 0.25 * a.sin()),
                    normal: Some(Vec3::new(a.cos(), 0.0, a.sin())),
                    color: Some([110, 75, 45]),
                    radius: 0.05,
                });
            }
        }
        // Crown points from y=4..10, radius ~2.5
        for iy in 0..30 {
            let t = iy as f32 / 29.0;
            let y = 4.0 + t * 6.0;
            let r = 2.5 * (t * PI).sin().max(0.2);
            for ia in 0..8 {
                let a = TAU * ia as f32 / 8.0;
                splats.push(PointCloudSplat {
                    position: Vec3::new(1.0 + r * a.cos(), y, -2.0 + r * a.sin()),
                    normal: Some(Vec3::new(a.cos(), 0.3, a.sin()).normalize()),
                    color: Some([45, 135, 50]),
                    radius: 0.1,
                });
            }
        }

        let (dna, env) = invert_point_cloud_to_dna(&splats, 42);
        assert!((dna.height - 10.0).abs() < 0.3, "height={}", dna.height);
        assert!(
            (env.trunk_radius - 0.25).abs() < 0.1,
            "trunk_r={}",
            env.trunk_radius
        );
        assert!(env.crown_radius > 2.0 && env.crown_radius < 3.0);
        assert!(env.crown_base_y >= 3.8 && env.crown_base_y <= 4.3);
        assert_eq!(dna.seed, 42);
    }

    #[test]
    fn koopman_wind_modes_fit_16_sample_damped_oscillation_in_64_bytes() {
        assert_eq!(std::mem::size_of::<KoopmanWindModes64>(), 64);
        let dt = 0.05f32;
        let mut samples = [0.0f32; 16];
        for (i, slot) in samples.iter_mut().enumerate() {
            let t = i as f32 * dt;
            *slot = 1.2 * (-0.35 * t).exp() * (5.2 * t + 0.4).cos()
                + 0.45 * (-0.9 * t).exp() * (11.5 * t - 0.7).cos();
        }

        let fitted = fit_koopman_flora_modes(&samples, dt);
        let mut sq_err = 0.0f32;
        for (i, &actual) in samples.iter().enumerate() {
            let pred = fitted.evaluate(i as f32 * dt);
            let d = pred - actual;
            sq_err += d * d;
        }
        let rmse = (sq_err / 16.0).sqrt();
        assert!(rmse < 0.05, "Koopman 64B mode fit RMSE too high: {rmse}");
    }

    #[test]
    fn bet_m2_collar_weld_compound_atlas_tie_clamped_mips_colliders_and_rig() {
        // 1. Collar weld (`smin` + Hermite + joint)
        let weld = weld_branch_collar_junction(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::X,
            0.35,
            [0.25, 0.5],
            &[
                Vec3::new(0.32, 2.0, 0.0),
                Vec3::new(0.85, 2.3, 0.1),
                Vec3::new(1.45, 2.6, 0.2),
            ],
            &[0.14, 0.10, 0.04],
            8,
        );
        assert!(!weld.positions.is_empty());
        assert_eq!(weld.joints.len(), weld.positions.len());
        assert!((weld.joints[0][2] - 1.0).abs() < 1e-4);
        assert!(weld.joints.last().unwrap()[2] < 0.05);

        // 2. 512x512 AABB-culled compound twig atlas + tie-clamped mips (needle drift <= 15%)
        let atlas = bake_compound_twig_atlas(&CompoundTwigAtlasConfig::default());
        assert_eq!(atlas.width, 512);
        assert_eq!(atlas.albedo.len(), 512 * 512 * 4);
        assert_eq!(atlas.normal.len(), 512 * 512 * 4);
        assert_eq!(atlas.orm.len(), 512 * 512 * 4);
        assert_eq!(atlas.translucency.len(), 512 * 512);

        let mips = alpha_coverage_mip_chain(&atlas.albedo, 512, 512, 0.43);
        assert!(mips.len() >= 5);
        // Measure Q2/Q3 conifer needle quadrants at mip-0 vs mip-4 (32x32)
        let cov_q2_0 = measure_quad_cov(&mips[0].rgba8, 512, 2, 110);
        let cov_q2_4 = measure_quad_cov(&mips[4].rgba8, 32, 2, 110);
        let drift = ((cov_q2_4 - cov_q2_0) / cov_q2_0.max(1e-5)).abs();
        assert!(
            drift <= 0.15,
            "conifer mip-4 needle coverage drift {drift:.3} exceeded 15% (mip0={cov_q2_0:.3}, mip4={cov_q2_4:.3})"
        );

        // 3. Blade contours from alpha
        let contours = blade_contours_from_alpha(&atlas.albedo, 512, 512, 8, 110);
        assert_eq!(contours.len(), 8);
        assert!(contours[3][0] < contours[3][1]);

        // 4. Colliders & <= 64-bone wind rig
        let mut spines = vec![vec![Vec3::ZERO, Vec3::new(0.0, 3.0, 0.0), Vec3::new(0.0, 6.0, 0.0)]];
        let mut radii = vec![vec![0.4, 0.25, 0.08]];
        let mut orders = vec![0u8];
        let mut parents = vec![-1i16];
        for i in 0..12 {
            let a = TAU * (i as f32 / 12.0);
            spines.push(vec![Vec3::new(0.0, 3.0, 0.0), Vec3::new(a.cos() * 2.0, 4.2, a.sin() * 2.0)]);
            radii.push(vec![0.15, 0.04]);
            orders.push(1);
            parents.push(0);
        }
        let colliders = create_tree_colliders(&spines, &radii);
        assert_eq!(colliders.len(), 9);
        assert_eq!(colliders[0].limb_index, 0);

        let rig = create_tree_wind_rig(&spines, &orders, &parents, &[0, 1, 2], &[0.1, 0.2, 0.8], 64);
        assert!(rig.bones.len() <= 64);
        assert_eq!(rig.vertex_weights.len(), 3);
        assert!(rig.vertex_weights[1].bone_weights[1] > 0.0);

        let degenerate_rig = create_tree_wind_rig(&[vec![Vec3::ZERO]], &[0], &[-1], &[0], &[0.5], 64);
        assert!(degenerate_rig.bones.is_empty());
        assert!(degenerate_rig.vertex_weights.is_empty());
    }

    fn measure_quad_cov(rgba: &[u8], size: u32, tile: usize, cutoff_u8: u8) -> f32 {
        let s = size as usize;
        let half = s / 2;
        let ox = (tile % 2) * half;
        let oy = (tile / 2) * half;
        let mut hits = 0usize;
        for y in 0..half {
            for x in 0..half {
                if rgba[((oy + y) * s + (ox + x)) * 4 + 3] >= cutoff_u8 {
                    hits += 1;
                }
            }
        }
        hits as f32 / (half * half) as f32
    }
}
