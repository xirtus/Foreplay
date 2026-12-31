// SPDX-License-Identifier: MPL-2.0

//! First live-cloth slice (Round 13, S1/S2): a small deterministic XPBD
//! simulator over the stored `CA_tt101` Chaos simulation topology.
//!
//! This is an **offline, explicit-toggle** module. It is not called by the
//! Player, the renderer or any runtime update loop.
//!
//! What is here:
//! - the manifest/data loader for the stored sim topology (`sim_indices_3d`,
//!   `sim_positions_3d`, `render_positions`) and its exact 3D weld map
//!   (`sim_vertex_3d_lookup` is the 2D→3D map; the render→sim map is the
//!   nearest-sim-vertex map recorded in the G0 research probes);
//! - structural distance constraints for the 10,132 unique 3D edges and
//!   opposite-vertex bend distance constraints for the 9,836 interior edges;
//! - substepped XPBD with optional gravity, velocity damping, contact
//!   projection through [`GarmentContactSurface::signed_closest`] (the shared
//!   `garment_contact` kernel) and a simple tangential friction response;
//! - mapping back to the 5,184 render vertices.
//!
//! What is not here:
//! - no self-collision, no seam stitch springs from the 2D patterns (the
//!   stored 3D state is already welded), no layered garments, no render
//!   integration, no Player wiring, no fabric calibration.
//! - the G1 render mesh has small per-vertex seam splits (mean 0.59 mm, max
//!   4.81 mm) that are not representable on the welded sim mesh. The
//!   simulator therefore stores a fixed rest-space `seam_residual` per render
//!   vertex and adds it back when producing the render positions, so the
//!   rest state reproduces the accepted G1 render exactly. The welded-only
//!   render output is also available and is deliberately not the gate's
//!   reference.

use std::collections::BTreeMap;
use std::path::Path;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::garment_contact::{GarmentContactError, GarmentContactSurface};

/// Errors from the offline cloth simulator.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ClothSimError {
    /// The manifest/data file could not be read or parsed.
    #[error("cloth sim input: {0}")]
    Input(String),
    /// A topology or array invariant failed.
    #[error("cloth sim topology: {0}")]
    Topology(String),
    /// The contact kernel rejected a query.
    #[error(transparent)]
    Contact(#[from] GarmentContactError),
}

/// The stored `CA_tt101` simulation topology plus the rest-space data needed
/// to simulate and map back to the 5,184 render vertices.
#[derive(Debug, Clone)]
pub struct ClothSimTopology {
    /// Simulated vertex rest positions in metres (3,474).
    pub sim_rest_positions: Vec<Vec3>,
    /// Stored sim faces (`sim_indices_3d`), 6,656 triangles.
    pub triangles: Vec<[u32; 3]>,
    /// Unique sim edges (10,132), sorted deterministically by endpoint pair.
    pub edges: Vec<[u32; 2]>,
    /// Rest length for [`Self::edges`], metres.
    pub edge_rest_lengths: Vec<f32>,
    /// Opposite-vertex pairs for each interior edge (9,836 bend constraints).
    pub bend_pairs: Vec<[u32; 2]>,
    /// Rest distance for [`Self::bend_pairs`], metres.
    pub bend_rest_lengths: Vec<f32>,
    /// For each of the 5,184 render vertices: the sim vertex it follows.
    pub render_to_sim: Vec<u32>,
    /// `render_rest - sim_rest[render_to_sim]` per render vertex (metres).
    pub seam_residuals: Vec<Vec3>,
    /// Boundary edge count (296 for the top).
    pub boundary_edge_count: usize,
    /// Interior edge count (9,836 for the top).
    pub interior_edge_count: usize,
}

fn read_scalar(block: &serde_json::Value, key: &str) -> Result<u64, ClothSimError> {
    block
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| ClothSimError::Input(format!("block field '{key}' is missing or not u64")))
}

fn block_slice<'a>(
    data: &'a [u8],
    blocks: &serde_json::Value,
    name: &str,
    expected_kind: &str,
    expected_count: Option<usize>,
) -> Result<&'a [u8], ClothSimError> {
    let block = blocks
        .get(name)
        .ok_or_else(|| ClothSimError::Input(format!("block '{name}' not in manifest")))?;
    let kind = block
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| ClothSimError::Input(format!("block '{name}' has no kind")))?;
    if kind != expected_kind {
        return Err(ClothSimError::Input(format!(
            "block '{name}' kind is '{kind}', expected '{expected_kind}'"
        )));
    }
    let offset = read_scalar(block, "offset")? as usize;
    let size = read_scalar(block, "byte_size")? as usize;
    let count = read_scalar(block, "count")? as usize;
    if let Some(expected) = expected_count
        && count != expected
    {
        return Err(ClothSimError::Input(format!(
            "block '{name}' count {count}, expected {expected}"
        )));
    }
    let end = offset
        .checked_add(size)
        .ok_or_else(|| ClothSimError::Input(format!("block '{name}' range overflow")))?;
    if end > data.len() {
        return Err(ClothSimError::Input(format!(
            "block '{name}' ends at {end} beyond data length {}",
            data.len()
        )));
    }
    Ok(&data[offset..end])
}

fn read_vec3_block(
    data: &[u8],
    blocks: &serde_json::Value,
    name: &str,
) -> Result<Vec<Vec3>, ClothSimError> {
    let slice = block_slice(data, blocks, name, "f32x3", None)?;
    if slice.len() % 12 != 0 {
        return Err(ClothSimError::Input(format!(
            "block '{name}' is not a multiple of 12 bytes"
        )));
    }
    let mut out = Vec::with_capacity(slice.len() / 12);
    for chunk in slice.chunks_exact(12) {
        out.push(Vec3::new(
            f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
            f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
            f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
        ));
    }
    Ok(out)
}

fn read_tri_block(
    data: &[u8],
    blocks: &serde_json::Value,
    name: &str,
) -> Result<Vec<[u32; 3]>, ClothSimError> {
    let slice = block_slice(data, blocks, name, "i32x3", None)?;
    if slice.len() % 12 != 0 {
        return Err(ClothSimError::Input(format!(
            "block '{name}' is not a multiple of 12 bytes"
        )));
    }
    let mut out = Vec::with_capacity(slice.len() / 12);
    for chunk in slice.chunks_exact(12) {
        let a = i32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let b = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let c = i32::from_le_bytes(chunk[8..12].try_into().unwrap());
        if a < 0 || b < 0 || c < 0 {
            return Err(ClothSimError::Topology(format!(
                "negative sim index in '{name}'"
            )));
        }
        out.push([a as u32, b as u32, c as u32]);
    }
    Ok(out)
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}

impl ClothSimTopology {
    /// Build a topology from explicit arrays (used by unit tests and by the
    /// manifest loader). Constraints and rest lengths are derived from the
    /// supplied rest positions.
    pub fn from_parts(
        sim_rest_positions: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
        render_to_sim: Vec<u32>,
        seam_residuals: Vec<Vec3>,
    ) -> Result<Self, ClothSimError> {
        Self::from_parts_mode(
            sim_rest_positions,
            triangles,
            render_to_sim,
            seam_residuals,
            false,
        )
    }

    /// Like [`Self::from_parts`], but admits the 16 non-manifold 3D edges in
    /// CA_ARCJ_SHORTS: those edges remain stretch constraints and only their
    /// bend candidate is skipped. The top loader stays strict.
    pub fn from_parts_lenient(
        sim_rest_positions: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
        render_to_sim: Vec<u32>,
        seam_residuals: Vec<Vec3>,
    ) -> Result<Self, ClothSimError> {
        Self::from_parts_mode(
            sim_rest_positions,
            triangles,
            render_to_sim,
            seam_residuals,
            true,
        )
    }

    fn from_parts_mode(
        sim_rest_positions: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
        render_to_sim: Vec<u32>,
        seam_residuals: Vec<Vec3>,
        allow_nonmanifold: bool,
    ) -> Result<Self, ClothSimError> {
        let n = sim_rest_positions.len();
        if n == 0 || triangles.is_empty() {
            return Err(ClothSimError::Topology(
                "empty sim positions or triangles".to_owned(),
            ));
        }
        for (ti, tri) in triangles.iter().enumerate() {
            for &v in tri {
                if v as usize >= n {
                    return Err(ClothSimError::Topology(format!(
                        "triangle {ti} references sim vertex {v} out of range {n}"
                    )));
                }
            }
        }
        let mut edge_tris: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        for (ti, tri) in triangles.iter().enumerate() {
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                return Err(ClothSimError::Topology(format!(
                    "degenerate index triangle {ti}"
                )));
            }
            for k in 0..3 {
                let key = edge_key(tri[k], tri[(k + 1) % 3]);
                edge_tris.entry(key).or_default().push(ti);
            }
        }
        let mut edges = Vec::new();
        let mut bends = Vec::new();
        let mut boundary = 0_usize;
        let mut interior = 0_usize;
        for (key, tris) in &edge_tris {
            edges.push([key.0, key.1]);
            if tris.len() == 1 {
                boundary += 1;
                continue;
            }
            if tris.len() > 2 {
                if !allow_nonmanifold {
                    return Err(ClothSimError::Topology(format!(
                        "non-manifold sim edge {key:?} shared by {} triangles",
                        tris.len()
                    )));
                }
                interior += 1;
                continue; // stretch only; no unique opposite-vertex bend candidate
            }
            interior += 1;
            let opposite = |ti: usize| -> u32 {
                triangles[ti]
                    .iter()
                    .copied()
                    .find(|&v| v != key.0 && v != key.1)
                    .unwrap()
            };
            let c = opposite(tris[0]);
            let d = opposite(tris[1]);
            if c != d {
                let (lo, hi) = edge_key(c, d);
                bends.push([lo, hi]);
            }
        }
        let edge_rest_lengths = edges
            .iter()
            .map(|[a, b]| {
                (sim_rest_positions[*a as usize] - sim_rest_positions[*b as usize]).length()
            })
            .collect::<Vec<_>>();
        let bend_rest_lengths = bends
            .iter()
            .map(|[a, b]| {
                (sim_rest_positions[*a as usize] - sim_rest_positions[*b as usize]).length()
            })
            .collect::<Vec<_>>();
        if render_to_sim.len() != seam_residuals.len() {
            return Err(ClothSimError::Topology(format!(
                "render_to_sim ({}), seam_residuals ({}) length mismatch",
                render_to_sim.len(),
                seam_residuals.len()
            )));
        }
        if render_to_sim.iter().any(|&s| s as usize >= n) {
            return Err(ClothSimError::Topology(
                "render_to_sim references a sim vertex out of range".to_owned(),
            ));
        }
        Ok(Self {
            sim_rest_positions,
            triangles,
            edges,
            edge_rest_lengths,
            bend_pairs: bends,
            bend_rest_lengths,
            render_to_sim,
            seam_residuals,
            boundary_edge_count: boundary,
            interior_edge_count: interior,
        })
    }

    /// Load the stored `CA_tt101` sim topology from the manifest and data
    /// binary and derive rest lengths from the accepted G1 render rest.
    ///
    /// `render_rest` must be the 5,184 render-vertex rest positions in metres
    /// (the G1 derivative GLB top POSITION accessor). The render→sim map is
    /// the exact nearest-sim-vertex map: the Chaos render vertex ordering
    /// equals the GLB top ordering (UVs are byte-identical per index), and
    /// the stored `sim_positions_3d` are the weld representative.
    pub fn load_tina_top_from_manifest(
        manifest_path: &Path,
        data_path: &Path,
        render_rest: &[Vec3],
    ) -> Result<Self, ClothSimError> {
        Self::load_asset_from_manifest(manifest_path, data_path, render_rest, "CA_tt101", false)
    }

    /// Load the stored CA_ARCJ_SHORTS sim topology with the same nearest-map
    /// rule. Its 16 non-manifold edges remain stretch edges and are skipped for
    /// bends (`from_parts_lenient`). The 6,032 captured shorts render vertices
    /// map to 5,459 sim vertices with no seam residual (the raw shorts are the
    /// authored rest).
    pub fn load_tina_shorts_from_manifest(
        manifest_path: &Path,
        data_path: &Path,
        render_rest: &[Vec3],
    ) -> Result<Self, ClothSimError> {
        Self::load_asset_from_manifest(
            manifest_path,
            data_path,
            render_rest,
            "CA_ARCJ_SHORTS",
            true,
        )
    }

    fn load_asset_from_manifest(
        manifest_path: &Path,
        data_path: &Path,
        render_rest: &[Vec3],
        asset_name: &str,
        allow_nonmanifold: bool,
    ) -> Result<Self, ClothSimError> {
        let manifest_text = std::fs::read_to_string(manifest_path)
            .map_err(|e| ClothSimError::Input(format!("read manifest: {e}")))?;
        let manifest: serde_json::Value = serde_json::from_str(&manifest_text)
            .map_err(|e| ClothSimError::Input(format!("parse manifest: {e}")))?;
        let data = std::fs::read(data_path)
            .map_err(|e| ClothSimError::Input(format!("read cloth data: {e}")))?;
        let collections = manifest
            .get("collections")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| ClothSimError::Input("manifest has no collections".to_owned()))?;
        let collection = collections
            .iter()
            .find(|c| {
                c.get("asset_name").and_then(serde_json::Value::as_str) == Some(asset_name)
                    && c.get("lod_index").and_then(serde_json::Value::as_u64) == Some(0)
            })
            .ok_or_else(|| ClothSimError::Input(format!("no {asset_name} LOD0 collection")))?;
        let blocks = collection
            .get("blocks")
            .ok_or_else(|| ClothSimError::Input("collection has no blocks".to_owned()))?;

        let sim_indices = read_tri_block(&data, blocks, "sim_indices_3d")?;
        let render_positions_cm = read_vec3_block(&data, blocks, "render_positions")?;
        let sim_positions_cm = read_vec3_block(&data, blocks, "sim_positions_3d")?;
        let lookup = {
            let slice = block_slice(&data, blocks, "sim_vertex_3d_lookup", "i32", None)?;
            if slice.len() % 4 != 0 {
                return Err(ClothSimError::Input(
                    "sim_vertex_3d_lookup is not a multiple of 4 bytes".to_owned(),
                ));
            }
            let mut out = Vec::with_capacity(slice.len() / 4);
            for chunk in slice.chunks_exact(4) {
                let v = i32::from_le_bytes(chunk.try_into().unwrap());
                if v < 0 {
                    return Err(ClothSimError::Topology(
                        "negative sim_vertex_3d_lookup".to_owned(),
                    ));
                }
                out.push(v as u32);
            }
            out
        };
        if render_rest.len() != render_positions_cm.len() {
            return Err(ClothSimError::Topology(format!(
                "render_rest {} != stored render_positions {}",
                render_rest.len(),
                render_positions_cm.len()
            )));
        }
        if lookup.iter().any(|&v| v as usize >= sim_positions_cm.len()) {
            return Err(ClothSimError::Topology(
                "sim_vertex_3d_lookup out of range".to_owned(),
            ));
        }

        // Exact nearest-sim-vertex map for the stored render positions.
        let mut render_to_sim = vec![0_u32; render_positions_cm.len()];
        let mut nearest_error_cm = 0.0_f64;
        let mut used = vec![false; sim_positions_cm.len()];
        for (ri, rp) in render_positions_cm.iter().enumerate() {
            let mut best = usize::MAX;
            let mut best_d2 = f64::INFINITY;
            for (si, sp) in sim_positions_cm.iter().enumerate() {
                let d = *rp - *sp;
                let d2 =
                    d.x as f64 * d.x as f64 + d.y as f64 * d.y as f64 + d.z as f64 * d.z as f64;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = si;
                }
            }
            render_to_sim[ri] = best as u32;
            used[best] = true;
            nearest_error_cm = nearest_error_cm.max(best_d2.sqrt());
        }
        if used.iter().any(|&u| !u) {
            return Err(ClothSimError::Topology(
                "render→sim nearest map does not cover every sim vertex".to_owned(),
            ));
        }
        if nearest_error_cm > 1e-3 {
            return Err(ClothSimError::Topology(format!(
                "render→sim nearest error {nearest_error_cm} cm exceeds 1e-3 cm"
            )));
        }

        // Weld-group mean rest position (metres).
        let sim_count = sim_positions_cm.len();
        let mut sums = vec![Vec3::ZERO; sim_count];
        let mut counts = vec![0_u32; sim_count];
        for (ri, &s) in render_to_sim.iter().enumerate() {
            sums[s as usize] += render_rest[ri];
            counts[s as usize] += 1;
        }
        let sim_rest_positions: Vec<Vec3> = sums
            .iter()
            .zip(&counts)
            .map(|(sum, &count)| *sum / count as f32)
            .collect();
        let seam_residuals: Vec<Vec3> = (0..render_rest.len())
            .map(|i| render_rest[i] - sim_rest_positions[render_to_sim[i] as usize])
            .collect();

        if allow_nonmanifold {
            Self::from_parts_lenient(
                sim_rest_positions,
                sim_indices,
                render_to_sim,
                seam_residuals,
            )
        } else {
            Self::from_parts(
                sim_rest_positions,
                sim_indices,
                render_to_sim,
                seam_residuals,
            )
        }
    }

    /// Map simulated sim positions back to all 5,184 render vertices, adding
    /// the fixed rest-space seam residual so the rest state reproduces the
    /// accepted G1 render exactly.
    pub fn render_positions(&self, sim_positions: &[Vec3]) -> Vec<Vec3> {
        self.render_to_sim
            .iter()
            .enumerate()
            .map(|(i, &s)| sim_positions[s as usize] + self.seam_residuals[i])
            .collect()
    }

    /// Map simulated sim positions to render vertices without the seam
    /// residual (welded output; seams collapse).
    pub fn welded_render_positions(&self, sim_positions: &[Vec3]) -> Vec<Vec3> {
        self.render_to_sim
            .iter()
            .map(|&s| sim_positions[s as usize])
            .collect()
    }

    /// Current stretch ratios for all edge constraints.
    pub fn edge_stretch_ratios(&self, sim_positions: &[Vec3]) -> Vec<f32> {
        self.edges
            .iter()
            .zip(&self.edge_rest_lengths)
            .map(|([a, b], &rest)| {
                let len = (sim_positions[*a as usize] - sim_positions[*b as usize]).length();
                if rest > 0.0 { len / rest } else { 1.0 }
            })
            .collect()
    }

    /// Current stretch ratios for all bend constraints.
    pub fn bend_stretch_ratios(&self, sim_positions: &[Vec3]) -> Vec<f32> {
        self.bend_pairs
            .iter()
            .zip(&self.bend_rest_lengths)
            .map(|([a, b], &rest)| {
                let len = (sim_positions[*a as usize] - sim_positions[*b as usize]).length();
                if rest > 0.0 { len / rest } else { 1.0 }
            })
            .collect()
    }
}

/// Explicit configuration for the offline cloth slice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClothSimConfig {
    /// Frame time in seconds. The capture frame rate is 120 Hz.
    pub dt_s: f32,
    /// XPBD substeps per frame.
    pub substeps: u32,
    /// Constraint/contact iterations per substep.
    pub iterations_per_substep: u32,
    /// World-space gravitational acceleration (m/s²).
    pub gravity_mps2: [f32; 3],
    /// XPBD compliance for structural edge constraints (m/N). Zero = stiff.
    pub stretch_compliance_m_per_n: f32,
    /// XPBD compliance for opposite-vertex bend constraints (m/N).
    pub bend_compliance_m_per_n: f32,
    /// Contact target clearance in metres (the G1 target is 0.001 m).
    pub clearance_m: f32,
    /// Tangential friction fraction applied to a contact response (0..1).
    pub friction: f32,
    /// Velocity damping per frame (0 = none).
    pub damping: f32,
    /// Per-vertex speed clamp after each substep (m/s).
    pub max_speed_mps: f32,
    /// Optional PBD triangle-area stiffness (0 = off, default; 1 = project to
    /// rest area every iteration). A bounded solver addition for shoulder
    /// compression; it is not enabled by default.
    pub area_stiffness: f32,
    /// Number of triangle-area sweeps per constraint iteration (>= 1).
    pub area_iterations: u32,
    /// Optional lower area guard as a fraction of rest area. 0 = off, which
    /// keeps the Round-19 behaviour (project every triangle toward rest area).
    /// E.g. 0.82 only lifts triangles below 82% of rest area back to 82%,
    /// leaving normal deformation (and an already-passing clip) untouched.
    pub area_guard_min: f32,
    /// Optional lower edge strain limit as a fraction of rest length
    /// (0 = off, default). After each constraint iteration, edges shorter
    /// than this are pushed apart to the limit.
    pub strain_limit_min_ratio: f32,
    /// Optional upper edge strain limit (0 = off, default).
    pub strain_limit_max_ratio: f32,
    /// Number of strain-limit sweeps per constraint iteration (>= 1).
    pub strain_limit_iterations: u32,
    /// Optional extra contact-polish passes per frame over the render mesh's
    /// triangle centroids and edge midpoints (0 = none).
    pub sample_polish_iterations: u32,
    /// Clearance target for the sample polish (metres). This is deliberately
    /// lower than the main clearance — it only lifts samples that would fail
    /// the 0.20 mm gate rather than dragging every centroid outward.
    pub sample_polish_clearance_m: f32,
    /// Optional passes that check all 5,184 *rendered* vertices after the
    /// substeps and fix residual seam-offset penetration (0 = off).
    pub render_vertex_polish_iterations: u32,
    /// Clearance target for the render-vertex polish (metres).
    pub render_vertex_polish_clearance_m: f32,
}

impl Default for ClothSimConfig {
    fn default() -> Self {
        Self {
            dt_s: 1.0 / 120.0,
            substeps: 4,
            iterations_per_substep: 1,
            gravity_mps2: [0.0, -9.81, 0.0],
            stretch_compliance_m_per_n: 0.0,
            bend_compliance_m_per_n: 2.0e-6,
            clearance_m: 0.0007,
            friction: 0.30,
            damping: 0.01,
            max_speed_mps: 3.0,
            area_stiffness: 0.0,
            area_iterations: 1,
            area_guard_min: 0.0,
            strain_limit_min_ratio: 0.0,
            strain_limit_max_ratio: 0.0,
            strain_limit_iterations: 1,
            sample_polish_iterations: 0,
            sample_polish_clearance_m: 0.00025,
            render_vertex_polish_iterations: 0,
            render_vertex_polish_clearance_m: 0.00025,
        }
    }
}

/// Per-frame statistics returned by [`ClothSimulator::step`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct ClothSimStepReport {
    /// Number of vertex contact projections applied over the substeps.
    pub contact_responses: usize,
    /// Number of those with a non-zero tangential friction adjustment.
    pub friction_responses: usize,
    /// Number of edge strain-limit projections applied.
    pub strain_limit_responses: usize,
    /// Most negative signed clearance seen before a projection (mm).
    pub max_penetration_mm: f32,
    /// Maximum vertex speed after the frame (m/s).
    pub max_speed_mps: f32,
}

/// Cached contact plane hoisted across inner constraint iterations.
#[derive(Debug, Clone, Copy)]
struct HoistedContactPlane {
    origin: Vec3,
    normal: Vec3,
}

/// Reusable scratch buffers for [`ClothSimulator`] to avoid per-substep and
/// per-iteration heap allocations.
#[derive(Debug, Clone, Default)]
struct ClothSimScratch {
    prev_positions: Vec<Vec3>,
    rest_areas: Vec<f32>,
    area_delta: Vec<Vec3>,
    contact_planes: Vec<Option<HoistedContactPlane>>,
    contact_probe_positions: Vec<Vec3>,
    render_buf: Vec<Vec3>,
    render_delta: Vec<Vec3>,
    sim_delta: Vec<Vec3>,
    sim_count: Vec<u32>,
}

/// Deterministic offline XPBD simulator state.
#[derive(Debug, Clone)]
pub struct ClothSimulator {
    /// Topology and rest-space seam detail.
    pub topology: ClothSimTopology,
    /// Explicit configuration.
    pub config: ClothSimConfig,
    /// Current sim positions (3,474).
    pub positions: Vec<Vec3>,
    /// Current sim velocities (3,474).
    pub velocities: Vec<Vec3>,
    /// Number of frames simulated.
    pub frame_index: u64,
    scratch: ClothSimScratch,
}

impl ClothSimulator {
    /// Create a simulator at the topology's rest state.
    ///
    /// # Errors
    /// Returns [`ClothSimError::Topology`] when the config is invalid.
    pub fn new(topology: ClothSimTopology, config: ClothSimConfig) -> Result<Self, ClothSimError> {
        if !(config.dt_s > 0.0 && config.dt_s.is_finite()) {
            return Err(ClothSimError::Topology("dt_s must be positive".to_owned()));
        }
        if config.substeps == 0 || config.iterations_per_substep == 0 {
            return Err(ClothSimError::Topology(
                "substeps and iterations_per_substep must be at least one".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&config.friction)
            || !(0.0..=1.0).contains(&config.damping)
            || config.stretch_compliance_m_per_n < 0.0
            || config.bend_compliance_m_per_n < 0.0
            || config.clearance_m < 0.0
            || config.max_speed_mps <= 0.0
            || !(0.0..=1.0).contains(&config.area_stiffness)
            || config.area_iterations == 0
            || !(0.0..=1.0).contains(&config.area_guard_min)
            || config.strain_limit_min_ratio < 0.0
            || config.strain_limit_max_ratio < 0.0
            || config.strain_limit_iterations == 0
            || (config.strain_limit_max_ratio > 0.0
                && config.strain_limit_min_ratio > config.strain_limit_max_ratio)
        {
            return Err(ClothSimError::Topology(
                "invalid cloth sim config value".to_owned(),
            ));
        }
        let n = topology.sim_rest_positions.len();
        let rest_areas = topology
            .triangles
            .iter()
            .map(|&[a, b, c]| {
                let pa = topology.sim_rest_positions[a as usize];
                let pb = topology.sim_rest_positions[b as usize];
                let pc = topology.sim_rest_positions[c as usize];
                0.5 * (pb - pa).cross(pc - pa).length()
            })
            .collect();
        let scratch = ClothSimScratch {
            prev_positions: Vec::with_capacity(n),
            rest_areas,
            area_delta: Vec::with_capacity(n),
            contact_planes: Vec::with_capacity(n),
            contact_probe_positions: Vec::with_capacity(n),
            render_buf: Vec::with_capacity(topology.render_to_sim.len()),
            render_delta: Vec::with_capacity(topology.render_to_sim.len()),
            sim_delta: Vec::with_capacity(n),
            sim_count: Vec::with_capacity(n),
        };
        Ok(Self {
            positions: topology.sim_rest_positions.clone(),
            velocities: vec![Vec3::ZERO; n],
            topology,
            config,
            frame_index: 0,
            scratch,
        })
    }

    fn fill_render_positions_into(topology: &ClothSimTopology, positions: &[Vec3], out: &mut Vec<Vec3>) {
        out.clear();
        out.reserve(topology.render_to_sim.len());
        for (i, &s) in topology.render_to_sim.iter().enumerate() {
            out.push(positions[s as usize] + topology.seam_residuals[i]);
        }
    }

    /// Run one frame of substeps against one collider state.
    ///
    /// `distance` is the unwelded head+body distance surface and `classifier`
    /// the welded head+body sign surface — the same pair the audit's
    /// `measure_garment_contact` is given. Contact projection uses bounded
    /// near-first queries ([`GarmentContactSurface::signed_closest_within`])
    /// with O(1) body-AABB rejection and hoisted contact planes across inner
    /// iterations, then removes a `friction` fraction of each contact's
    /// tangential displacement since the start of that substep.
    ///
    /// # Errors
    /// Propagates contact-kernel errors and rejects a non-finite query state.
    pub fn step(
        &mut self,
        distance: &GarmentContactSurface,
        classifier: &GarmentContactSurface,
    ) -> Result<ClothSimStepReport, ClothSimError> {
        let n = self.positions.len();
        let substeps = self.config.substeps as usize;
        let dh = self.config.dt_s / substeps as f32;
        let gravity = Vec3::from_array(self.config.gravity_mps2);
        let alpha_stretch = self.config.stretch_compliance_m_per_n / (dh * dh);
        let alpha_bend = self.config.bend_compliance_m_per_n / (dh * dh);
        let clearance = self.config.clearance_m as f64;
        let friction = self.config.friction;
        let area_stiffness = self.config.area_stiffness;
        let area_iterations = self.config.area_iterations as usize;
        let area_guard_min = self.config.area_guard_min;
        let strain_limit_min = self.config.strain_limit_min_ratio;
        let strain_limit_max = self.config.strain_limit_max_ratio;
        let strain_limit_iterations = self.config.strain_limit_iterations as usize;
        let iterations_per_substep = self.config.iterations_per_substep as usize;
        let mut report = ClothSimStepReport::default();

        if area_stiffness > 0.0 && self.scratch.rest_areas.len() != self.topology.triangles.len() {
            self.scratch.rest_areas.clear();
            self.scratch
                .rest_areas
                .extend(self.topology.triangles.iter().map(|&[a, b, c]| {
                    let pa = self.topology.sim_rest_positions[a as usize];
                    let pb = self.topology.sim_rest_positions[b as usize];
                    let pc = self.topology.sim_rest_positions[c as usize];
                    0.5 * (pb - pa).cross(pc - pa).length()
                }));
        }

        // Expand detection margin when hoisting contact planes across multiple inner iterations.
        let hoist_margin = if iterations_per_substep > 1 {
            (self.config.max_speed_mps * dh).clamp(0.001, 0.01) as f64
        } else {
            0.0
        };
        let hoist_detect_radius = clearance + hoist_margin;
        let hoist_safe_disp_sq = (hoist_margin as f32) * (hoist_margin as f32);

        for _ in 0..substeps {
            self.scratch.prev_positions.clear();
            self.scratch
                .prev_positions
                .extend_from_slice(&self.positions);
            for i in 0..n {
                self.velocities[i] += gravity * dh;
                self.positions[i] += self.velocities[i] * dh;
            }

            if iterations_per_substep > 1 {
                self.scratch.contact_planes.clear();
                self.scratch.contact_planes.resize(n, None);
                self.scratch.contact_probe_positions.clear();
                self.scratch
                    .contact_probe_positions
                    .extend_from_slice(&self.positions);
                for (i, &point) in self.positions.iter().enumerate() {
                    if !point.is_finite() {
                        return Err(ClothSimError::Topology(format!(
                            "non-finite position at sim vertex {i}"
                        )));
                    }
                    if let Some(signed) =
                        distance.signed_closest_within(classifier, point, hoist_detect_radius)?
                    {
                        let mut dir = point - signed.closest.point;
                        if signed.inside {
                            dir = -dir;
                        }
                        let mut len = dir.length();
                        if len <= 1e-12 {
                            dir = signed.closest.normal;
                            if signed.inside {
                                dir = -dir;
                            }
                            len = dir.length();
                        }
                        if len > 1e-12 && len.is_finite() {
                            self.scratch.contact_planes[i] = Some(HoistedContactPlane {
                                origin: signed.closest.point,
                                normal: dir / len,
                            });
                        }
                    }
                }
            }

            for iteration in 0..iterations_per_substep {
                let is_final_iter = iteration + 1 == iterations_per_substep;
                // Structural distance constraints, in deterministic edge order.
                for (ci, [a, b]) in self.topology.edges.iter().enumerate() {
                    let (a, b) = (*a as usize, *b as usize);
                    let delta = self.positions[a] - self.positions[b];
                    let len = delta.length();
                    if len <= 1e-12 {
                        continue;
                    }
                    let c = (len - self.topology.edge_rest_lengths[ci]) as f64;
                    if alpha_stretch == 0.0 {
                        let correction = len - self.topology.edge_rest_lengths[ci];
                        let nrm = delta / len;
                        self.positions[a] -= nrm * (0.5 * correction);
                        self.positions[b] += nrm * (0.5 * correction);
                    } else {
                        let corr = c / (2.0 + alpha_stretch as f64);
                        let nrm = delta / len;
                        self.positions[a] -= nrm * (corr as f32);
                        self.positions[b] += nrm * (corr as f32);
                    }
                }
                for (ci, [a, b]) in self.topology.bend_pairs.iter().enumerate() {
                    let (a, b) = (*a as usize, *b as usize);
                    let delta = self.positions[a] - self.positions[b];
                    let len = delta.length();
                    if len <= 1e-12 {
                        continue;
                    }
                    let c = (len - self.topology.bend_rest_lengths[ci]) as f64;
                    let corr = c / (2.0 + alpha_bend as f64);
                    let nrm = delta / len;
                    self.positions[a] -= nrm * (corr as f32);
                    self.positions[b] += nrm * (corr as f32);
                }
                if area_stiffness > 0.0 {
                    for _ in 0..area_iterations {
                        if self.scratch.area_delta.len() != n {
                            self.scratch.area_delta.clear();
                            self.scratch.area_delta.resize(n, Vec3::ZERO);
                        } else {
                            self.scratch.area_delta.fill(Vec3::ZERO);
                        }
                        for (ti, &[ia, ib, ic]) in self.topology.triangles.iter().enumerate() {
                            let (a, b, c) = (ia as usize, ib as usize, ic as usize);
                            let pa = self.positions[a];
                            let pb = self.positions[b];
                            let pc = self.positions[c];
                            let n = (pb - pa).cross(pc - pa);
                            let area = 0.5 * n.length();
                            let rest = self.scratch.rest_areas[ti];
                            if area <= 1e-12 || rest <= 1e-12 {
                                continue;
                            }
                            let target = if area_guard_min > 0.0 {
                                rest * area_guard_min
                            } else {
                                rest
                            };
                            if area_guard_min > 0.0 && area >= target {
                                continue;
                            }
                            let nhat = n / n.length();
                            let ga = 0.5 * (pb - pc).cross(nhat);
                            let gb = 0.5 * (pc - pa).cross(nhat);
                            let gc = 0.5 * (pa - pb).cross(nhat);
                            let sum =
                                ga.length_squared() + gb.length_squared() + gc.length_squared();
                            if sum <= 1e-18 {
                                continue;
                            }
                            let scale = area_stiffness * (area - target) / sum;
                            let da = -ga * scale;
                            let db = -gb * scale;
                            let dc = -gc * scale;
                            // Accumulate rather than apply in triangle order so the
                            // Jacobi area step does not depend on triangle order.
                            self.scratch.area_delta[a] += da;
                            self.scratch.area_delta[b] += db;
                            self.scratch.area_delta[c] += dc;
                        }
                        // Apply after the loop so every triangle sees the same state.
                        for (p, &d) in self.positions.iter_mut().zip(&self.scratch.area_delta) {
                            *p += d;
                        }
                    }
                }

                // Triangle-mesh contact through the shared garment_contact kernel.
                #[allow(clippy::needless_range_loop)]
                for i in 0..n {
                    let point = self.positions[i];
                    if !point.is_finite() {
                        return Err(ClothSimError::Topology(format!(
                            "non-finite position at sim vertex {i}"
                        )));
                    }
                    let (nrm, signed_m) = if iterations_per_substep > 1 {
                        let moved_too_far = (point - self.scratch.contact_probe_positions[i])
                            .length_squared()
                            > hoist_safe_disp_sq;
                        if let Some(plane) = self.scratch.contact_planes[i]
                            && !moved_too_far
                            && !is_final_iter
                        {
                            let sm = (point - plane.origin).dot(plane.normal) as f64;
                            if sm >= clearance {
                                continue;
                            }
                            (plane.normal, sm)
                        } else if self.scratch.contact_planes[i].is_none() && !moved_too_far {
                            continue;
                        } else {
                            let query_radius = if is_final_iter {
                                clearance
                            } else {
                                hoist_detect_radius
                            };
                            let Some(signed) =
                                distance.signed_closest_within(classifier, point, query_radius)?
                            else {
                                if !is_final_iter {
                                    self.scratch.contact_planes[i] = None;
                                    self.scratch.contact_probe_positions[i] = point;
                                }
                                continue;
                            };
                            let sm = if signed.inside {
                                -signed.closest.distance_m
                            } else {
                                signed.closest.distance_m
                            };
                            let mut dir = point - signed.closest.point;
                            if signed.inside {
                                dir = -dir;
                            }
                            let mut len = dir.length();
                            if len <= 1e-12 {
                                dir = signed.closest.normal;
                                if signed.inside {
                                    dir = -dir;
                                }
                                len = dir.length();
                            }
                            if len <= 1e-12 || !len.is_finite() {
                                continue;
                            }
                            let nrm = dir / len;
                            self.scratch.contact_planes[i] = Some(HoistedContactPlane {
                                origin: signed.closest.point,
                                normal: nrm,
                            });
                            self.scratch.contact_probe_positions[i] = point;
                            if sm >= clearance {
                                continue;
                            }
                            (nrm, sm)
                        }
                    } else {
                        let Some(signed) =
                            distance.signed_closest_within(classifier, point, clearance)?
                        else {
                            continue;
                        };
                        let sm = if signed.inside {
                            -signed.closest.distance_m
                        } else {
                            signed.closest.distance_m
                        };
                        if sm >= clearance {
                            continue;
                        }
                        let mut dir = point - signed.closest.point;
                        if signed.inside {
                            dir = -dir;
                        }
                        let mut len = dir.length();
                        if len <= 1e-12 {
                            dir = signed.closest.normal;
                            if signed.inside {
                                dir = -dir;
                            }
                            len = dir.length();
                        }
                        if len <= 1e-12 || !len.is_finite() {
                            continue;
                        }
                        (dir / len, sm)
                    };
                    let correction = (clearance - signed_m) as f32;
                    if signed_m < 0.0 {
                        report.max_penetration_mm =
                            report.max_penetration_mm.max((-signed_m * 1000.0) as f32);
                    }
                    self.positions[i] += nrm * correction;
                    report.contact_responses += 1;

                    if friction > 0.0 {
                        let delta = self.positions[i] - self.scratch.prev_positions[i];
                        let tangential = delta - nrm * delta.dot(nrm);
                        if tangential.length_squared() > 1e-18 {
                            self.positions[i] -= tangential * friction;
                            report.friction_responses += 1;
                        }
                    }
                }
                // Two-sided edge strain limiting (optional, off by default),
                // after contacts so the final iteration positions respect the
                // bounds. Each sweep is Gauss-Seidel in deterministic edge order.
                if strain_limit_min > 0.0 || strain_limit_max > 0.0 {
                    for _ in 0..strain_limit_iterations {
                        for (ci, [a, b]) in self.topology.edges.iter().enumerate() {
                            let (a, b) = (*a as usize, *b as usize);
                            let delta = self.positions[a] - self.positions[b];
                            let len = delta.length();
                            if len <= 1e-12 {
                                continue;
                            }
                            let rest = self.topology.edge_rest_lengths[ci];
                            let min_len = if strain_limit_min > 0.0 {
                                rest * strain_limit_min
                            } else {
                                0.0
                            };
                            let max_len = if strain_limit_max > 0.0 {
                                rest * strain_limit_max
                            } else {
                                f32::INFINITY
                            };
                            if len >= min_len && len <= max_len {
                                continue;
                            }
                            let target = len.clamp(min_len, max_len);
                            let correction = len - target;
                            let nrm = delta / len;
                            self.positions[a] -= nrm * (0.5 * correction);
                            self.positions[b] += nrm * (0.5 * correction);
                            report.strain_limit_responses += 1;
                        }
                    }
                }
            }

            // Recover velocity from the constrained displacement.
            for (i, &previous) in self.scratch.prev_positions.iter().enumerate() {
                let mut v = (self.positions[i] - previous) / dh;
                let speed = v.length();
                if speed > self.config.max_speed_mps {
                    v *= self.config.max_speed_mps / speed;
                }
                self.velocities[i] = v;
                report.max_speed_mps = report.max_speed_mps.max(v.length());
            }
        }

        // Per-frame velocity damping (small).
        let keep = 1.0 - self.config.damping;
        for velocity in &mut self.velocities {
            *velocity *= keep;
        }
        self.frame_index += 1;
        Ok(report)
    }

    /// Optional render-sample contact polish: after the substeps, check the
    /// render mesh's triangle centroids and three edge midpoints (the same
    /// 31,808-sample set as the audit) via the shared contact kernel, and
    /// distribute any residual violation to the defining render vertices
    /// (converted back to sim-vertex pushes). This catches sub-vertex
    /// penetration that a vertex-only contact loop cannot see.
    ///
    /// Returns the number of violating sample positions corrected over all
    /// passes. A no-op when `config.sample_polish_iterations == 0`.
    ///
    /// # Errors
    /// Propagates contact-kernel errors.
    pub fn polish_render_contact_samples(
        &mut self,
        render_triangles: &[[u32; 3]],
        distance: &GarmentContactSurface,
        classifier: &GarmentContactSurface,
    ) -> Result<usize, ClothSimError> {
        let iterations = self.config.sample_polish_iterations as usize;
        if iterations == 0 {
            return Ok(0);
        }
        let clearance = self.config.sample_polish_clearance_m as f64;
        let n = self.positions.len();
        let mut total = 0_usize;
        for _ in 0..iterations {
            Self::fill_render_positions_into(
                &self.topology,
                &self.positions,
                &mut self.scratch.render_buf,
            );
            let rlen = self.scratch.render_buf.len();
            if self.scratch.render_delta.len() != rlen {
                self.scratch.render_delta.clear();
                self.scratch.render_delta.resize(rlen, Vec3::ZERO);
            } else {
                self.scratch.render_delta.fill(Vec3::ZERO);
            }
            let mut hits = 0_usize;
            let mut consider = |point: Vec3,
                                indices: &[usize],
                                weights: &[f32],
                                delta: &mut [Vec3]|
             -> Result<(), ClothSimError> {
                let Some(signed) =
                    distance.signed_closest_within(classifier, point, clearance)?
                else {
                    return Ok(());
                };
                let signed_m = if signed.inside {
                    -signed.closest.distance_m
                } else {
                    signed.closest.distance_m
                };
                if signed_m >= clearance {
                    return Ok(());
                }
                let mut dir = point - signed.closest.point;
                if signed.inside {
                    dir = -dir;
                }
                let mut len = dir.length();
                if len <= 1e-12 {
                    dir = signed.closest.normal;
                    if signed.inside {
                        dir = -dir;
                    }
                    len = dir.length();
                }
                if len <= 1e-12 || !len.is_finite() {
                    return Ok(());
                }
                let deficit = (clearance - signed_m) as f32;
                let weight_sq: f32 = weights.iter().map(|w| w * w).sum();
                let scale = deficit / weight_sq;
                let nrm = dir / len;
                for (k, &v) in indices.iter().enumerate() {
                    delta[v] += nrm * (weights[k] * scale);
                }
                hits += 1;
                Ok(())
            };
            let render = &self.scratch.render_buf;
            let delta = &mut self.scratch.render_delta;
            for tri in render_triangles {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let pa = render[a];
                let pb = render[b];
                let pc = render[c];
                let weights3 = [1.0_f32 / 3.0; 3];
                consider((pa + pb + pc) / 3.0, &[a, b, c], &weights3, delta)?;
                let weights2 = [0.5_f32; 2];
                consider((pa + pb) * 0.5, &[a, b], &weights2, delta)?;
                consider((pb + pc) * 0.5, &[b, c], &weights2, delta)?;
                consider((pc + pa) * 0.5, &[c, a], &weights2, delta)?;
            }
            if hits == 0 {
                break;
            }
            if self.scratch.sim_delta.len() != n {
                self.scratch.sim_delta.clear();
                self.scratch.sim_delta.resize(n, Vec3::ZERO);
            } else {
                self.scratch.sim_delta.fill(Vec3::ZERO);
            }
            if self.scratch.sim_count.len() != n {
                self.scratch.sim_count.clear();
                self.scratch.sim_count.resize(n, 0);
            } else {
                self.scratch.sim_count.fill(0);
            }
            for (i, d) in self.scratch.render_delta.iter().enumerate() {
                let s = self.topology.render_to_sim[i] as usize;
                self.scratch.sim_delta[s] += *d;
                self.scratch.sim_count[s] += 1;
            }
            for s in 0..n {
                if self.scratch.sim_count[s] > 0 {
                    self.positions[s] +=
                        self.scratch.sim_delta[s] / self.scratch.sim_count[s] as f32;
                }
            }
            total += hits;
        }
        Ok(total)
    }

    /// Render-vertex seam-contact polish.
    ///
    /// The main contact loop works on welded sim vertices. The fixed G1
    /// seam residual can make one duplicate *rendered* vertex sit inside the
    /// body even though its sim vertex is at target clearance (Round 14
    /// diagnosis: exactly one such vertex in each of the 16 failing frames).
    /// This optional pass checks every rendered vertex with the shared
    /// contact kernel and nudges its sim vertex outward by the deficit.
    /// When several render duplicates share a sim vertex the largest proposed
    /// push wins; the next pass re-measures the rendered mesh.
    ///
    /// Returns the number of violating rendered vertices handled.
    ///
    /// # Errors
    /// Propagates contact-kernel errors.
    pub fn polish_render_vertex_contacts(
        &mut self,
        distance: &GarmentContactSurface,
        classifier: &GarmentContactSurface,
    ) -> Result<usize, ClothSimError> {
        let iterations = self.config.render_vertex_polish_iterations as usize;
        if iterations == 0 {
            return Ok(0);
        }
        let target = self.config.render_vertex_polish_clearance_m as f64;
        let n = self.positions.len();
        let mut total = 0_usize;
        for _ in 0..iterations {
            Self::fill_render_positions_into(
                &self.topology,
                &self.positions,
                &mut self.scratch.render_buf,
            );
            if self.scratch.sim_delta.len() != n {
                self.scratch.sim_delta.clear();
                self.scratch.sim_delta.resize(n, Vec3::ZERO);
            } else {
                self.scratch.sim_delta.fill(Vec3::ZERO);
            }
            let mut hits = 0_usize;
            for (i, &point) in self.scratch.render_buf.iter().enumerate() {
                let Some(signed) = distance.signed_closest_within(classifier, point, target)? else {
                    continue;
                };
                let signed_m = if signed.inside {
                    -signed.closest.distance_m
                } else {
                    signed.closest.distance_m
                };
                if signed_m >= target {
                    continue;
                }
                let mut dir = point - signed.closest.point;
                if signed.inside {
                    dir = -dir;
                }
                let mut len = dir.length();
                if len <= 1e-12 {
                    dir = signed.closest.normal;
                    if signed.inside {
                        dir = -dir;
                    }
                    len = dir.length();
                }
                if len <= 1e-12 || !len.is_finite() {
                    continue;
                }
                let push = dir / len * ((target - signed_m) as f32);
                let s = self.topology.render_to_sim[i] as usize;
                if push.length_squared() > self.scratch.sim_delta[s].length_squared() {
                    self.scratch.sim_delta[s] = push;
                }
                hits += 1;
            }
            if hits == 0 {
                break;
            }
            for (s, delta) in self.scratch.sim_delta.iter().enumerate() {
                if delta.length_squared() > 0.0 {
                    self.positions[s] += *delta;
                }
            }
            total += hits;
        }
        Ok(total)
    }

    /// Current render-vertex positions (seam residual retained).
    pub fn render_positions(&self) -> Vec<Vec3> {
        self.topology.render_positions(&self.positions)
    }

    /// Current max edge stretch ratio (1.0 at rest).
    pub fn max_edge_stretch(&self) -> f32 {
        self.topology
            .edge_stretch_ratios(&self.positions)
            .into_iter()
            .fold(1.0_f32, f32::max)
    }

    /// Current max bend stretch ratio (1.0 at rest).
    pub fn max_bend_stretch(&self) -> f32 {
        self.topology
            .bend_stretch_ratios(&self.positions)
            .into_iter()
            .fold(1.0_f32, f32::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad() -> ClothSimTopology {
        // Four vertices, two triangles, 1 m square in the XY plane.
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
        ];
        let triangles = vec![[0, 1, 2], [1, 3, 2]];
        let render_to_sim = vec![0, 1, 2, 3];
        let residuals = vec![Vec3::ZERO; 4];
        ClothSimTopology::from_parts(positions, triangles, render_to_sim, residuals).unwrap()
    }

    fn empty_config() -> ClothSimConfig {
        ClothSimConfig {
            gravity_mps2: [0.0, 0.0, 0.0],
            clearance_m: 0.0,
            friction: 0.0,
            damping: 0.0,
            ..ClothSimConfig::default()
        }
    }

    #[test]
    fn topology_edges_and_bends_are_derived_from_triangles() {
        let topo = quad();
        assert_eq!(topo.edges.len(), 5);
        assert_eq!(topo.boundary_edge_count, 4);
        assert_eq!(topo.interior_edge_count, 1);
        assert_eq!(topo.bend_pairs.len(), 1);
        // Interior edge is 1-2; opposite vertices are 0 and 3.
        assert_eq!(topo.bend_pairs[0], [0, 3]);
    }

    #[test]
    fn rest_state_is_stationary_without_force_or_contact() {
        let topo = quad();
        let surface = GarmentContactSurface::new(
            &[
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(1.0, 0.0, 5.0),
                Vec3::new(0.0, 1.0, 5.0),
            ],
            &[[0, 1, 2]],
        );
        let mut sim = ClothSimulator::new(topo.clone(), empty_config()).unwrap();
        let report = sim.step(&surface, &surface).unwrap();
        assert_eq!(report.contact_responses, 0);
        for (a, b) in sim.positions.iter().zip(&topo.sim_rest_positions) {
            assert!((*a - *b).length() < 1e-6);
        }
        assert_eq!(sim.frame_index, 1);
    }

    #[test]
    fn area_stiffness_restores_compressed_quad_area() {
        let topo = quad();
        let surface = GarmentContactSurface::new(
            &[
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(1.0, 0.0, 5.0),
                Vec3::new(0.0, 1.0, 5.0),
            ],
            &[[0, 1, 2]],
        );
        let config = ClothSimConfig {
            area_stiffness: 1.0,
            ..empty_config()
        };
        let mut sim = ClothSimulator::new(topo.clone(), config).unwrap();
        // Shear one corner inward: both triangles drop from 0.5 to 0.3 m².
        sim.positions[2] = Vec3::new(0.4, 0.6, 0.0);
        let area = |p: &[Vec3], t: &[u32; 3]| {
            0.5 * (p[t[1] as usize] - p[t[0] as usize])
                .cross(p[t[2] as usize] - p[t[0] as usize])
                .length()
        };
        assert!(area(&sim.positions, &[0, 1, 2]) < 0.31);
        sim.step(&surface, &surface).unwrap();
        for t in &topo.triangles {
            let a = area(&sim.positions, t);
            assert!((a - 0.5).abs() < 1e-3, "area after projection was {a}");
        }
    }

    #[test]
    fn strain_limit_clamps_compressed_quad_edges() {
        let topo = quad();
        let surface = GarmentContactSurface::new(
            &[
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(1.0, 0.0, 5.0),
                Vec3::new(0.0, 1.0, 5.0),
            ],
            &[[0, 1, 2]],
        );
        let config = ClothSimConfig {
            strain_limit_min_ratio: 0.95,
            strain_limit_max_ratio: 1.1,
            ..empty_config()
        };
        let mut sim = ClothSimulator::new(topo.clone(), config).unwrap();
        // Compress one corner: edges 0-2 and 2-3 drop to 0.721, below the limit.
        sim.positions[2] = Vec3::new(0.4, 0.6, 0.0);
        sim.step(&surface, &surface).unwrap();
        for (e, rest) in topo.edges.iter().zip(&topo.edge_rest_lengths) {
            let ratio =
                (sim.positions[e[0] as usize] - sim.positions[e[1] as usize]).length() / rest;
            assert!(
                (0.949..=1.101).contains(&ratio),
                "edge {e:?} ratio after strain limit was {ratio}"
            );
        }
    }

    #[test]
    fn gravity_stretches_a_free_quad_but_constraints_hold() {
        let topo = quad();
        let surface = GarmentContactSurface::new(
            &[
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(1.0, 0.0, 5.0),
                Vec3::new(0.0, 1.0, 5.0),
            ],
            &[[0, 1, 2]],
        );
        let config = ClothSimConfig {
            gravity_mps2: [0.0, -9.81, 0.0],
            ..empty_config()
        };
        let mut sim = ClothSimulator::new(topo, config).unwrap();
        for _ in 0..10 {
            sim.step(&surface, &surface).unwrap();
        }
        assert!(sim.positions[0].y < -0.001);
        assert!(sim.max_edge_stretch() <= 1.01);
    }

    #[test]
    fn contact_projection_pushes_a_sheet_out_of_a_closed_box() {
        // The same 0.4 m square and 1 m box as the G1 solver unit test.
        let h = 0.5_f32;
        let box_positions = vec![
            Vec3::new(-h, -h, -h),
            Vec3::new(h, -h, -h),
            Vec3::new(h, h, -h),
            Vec3::new(-h, h, -h),
            Vec3::new(-h, -h, h),
            Vec3::new(h, -h, h),
            Vec3::new(h, h, h),
            Vec3::new(-h, h, h),
        ];
        let box_triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let surface = GarmentContactSurface::new(&box_positions, &box_triangles);
        let rest = vec![
            Vec3::new(-0.2, 0.2, -0.2),
            Vec3::new(0.2, 0.2, -0.2),
            Vec3::new(0.2, 0.2, 0.2),
            Vec3::new(-0.2, 0.2, 0.2),
        ];
        let topo = ClothSimTopology::from_parts(
            rest,
            vec![[0, 1, 2], [0, 2, 3]],
            vec![0, 1, 2, 3],
            vec![Vec3::ZERO; 4],
        )
        .unwrap();
        let config = ClothSimConfig {
            clearance_m: 0.005,
            ..empty_config()
        };
        let mut sim = ClothSimulator::new(topo, config).unwrap();
        let report = sim.step(&surface, &surface).unwrap();
        assert!(report.contact_responses > 0);
        for p in &sim.positions {
            // Points started inside the box and must end on a surface at the
            // configured clearance (the nearest exit may be the top or a side).
            let s = surface.signed_closest(&surface, *p).unwrap();
            let signed = if s.inside {
                -s.closest.distance_m
            } else {
                s.closest.distance_m
            };
            assert!(
                signed >= 0.0049,
                "point still inside or too close: {p:?} signed {signed}"
            );
        }
    }

    #[test]
    fn substeps_and_seam_residual_are_deterministic() {
        let topo = quad();
        let surface = GarmentContactSurface::new(
            &[
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(1.0, 0.0, 5.0),
                Vec3::new(0.0, 1.0, 5.0),
            ],
            &[[0, 1, 2]],
        );
        let mut sim = ClothSimulator::new(topo.clone(), ClothSimConfig::default()).unwrap();
        let before = sim.render_positions();
        sim.step(&surface, &surface).unwrap();
        let after = sim.render_positions();
        // The zero seam residual makes render == sim exactly.
        assert_eq!(before, topo.sim_rest_positions);
        assert_eq!(after.len(), 4);
    }

    #[test]
    fn cloth_sim_step_parity_reuses_scratch_and_reports_perf() {
        use std::hint::black_box;
        use std::time::Instant;

        // Closed 32x48 torso-scale sphere (2,976 tris) + 32x32 draping cloth sheet (1,024 verts).
        let (rings, sectors, radius) = (32_usize, 48_usize, 0.20_f32);
        let mut body_pos = Vec::with_capacity((rings - 1) * sectors + 2);
        body_pos.push(Vec3::new(0.0, radius, 0.0));
        for r in 1..rings {
            let theta = std::f32::consts::PI * r as f32 / rings as f32;
            for s in 0..sectors {
                let phi = 2.0 * std::f32::consts::PI * s as f32 / sectors as f32;
                body_pos.push(Vec3::new(
                    radius * theta.sin() * phi.cos(),
                    radius * theta.cos(),
                    radius * theta.sin() * phi.sin(),
                ));
            }
        }
        let south = body_pos.len() as u32;
        body_pos.push(Vec3::new(0.0, -radius, 0.0));
        let mut body_tris = Vec::new();
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            body_tris.push([0, (1 + next) as u32, (1 + s) as u32]);
        }
        for r in 0..(rings - 2) {
            let r0 = 1 + r * sectors;
            let r1 = 1 + (r + 1) * sectors;
            for s in 0..sectors {
                let next = (s + 1) % sectors;
                body_tris.push([(r0 + s) as u32, (r0 + next) as u32, (r1 + next) as u32]);
                body_tris.push([(r0 + s) as u32, (r1 + next) as u32, (r1 + s) as u32]);
            }
        }
        let last_row = 1 + (rings - 2) * sectors;
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            body_tris.push([south, (last_row + s) as u32, (last_row + next) as u32]);
        }
        let surface = GarmentContactSurface::new(&body_pos, &body_tris);

        // 32 x 32 cloth sheet hovering just above the sphere with center dipping into contact.
        let grid = 32_usize;
        let mut cloth_pos = Vec::with_capacity(grid * grid);
        let mut cloth_tris = Vec::with_capacity((grid - 1) * (grid - 1) * 2);
        for iy in 0..grid {
            for ix in 0..grid {
                let x = (ix as f32 / (grid - 1) as f32 - 0.5) * 0.45;
                let z = (iy as f32 / (grid - 1) as f32 - 0.5) * 0.45;
                cloth_pos.push(Vec3::new(x, radius - 0.002, z));
            }
        }
        for iy in 0..(grid - 1) {
            for ix in 0..(grid - 1) {
                let v = (iy * grid + ix) as u32;
                cloth_tris.push([v, v + 1, v + grid as u32]);
                cloth_tris.push([v + 1, v + grid as u32 + 1, v + grid as u32]);
            }
        }
        let topo = ClothSimTopology::from_parts(
            cloth_pos,
            cloth_tris,
            (0..(grid * grid) as u32).collect(),
            vec![Vec3::ZERO; grid * grid],
        )
        .unwrap();

        let cfg = ClothSimConfig {
            substeps: 4,
            iterations_per_substep: 1,
            clearance_m: 0.001,
            ..ClothSimConfig::default()
        };
        let mut sim = ClothSimulator::new(topo.clone(), cfg.clone()).unwrap();
        let report = sim.step(&surface, &surface).unwrap();
        assert!(report.contact_responses > 0);
        // Verify zero scratch reallocation on second step.
        let prev_ptr = sim.scratch.prev_positions.as_ptr();
        sim.step(&surface, &surface).unwrap();
        assert_eq!(sim.scratch.prev_positions.as_ptr(), prev_ptr);

        // Verify parity of 1-iteration step vs brute-force signed_closest contact loop.
        let mut sim_opt = ClothSimulator::new(topo.clone(), cfg.clone()).unwrap();
        let mut sim_ref = ClothSimulator::new(topo.clone(), cfg.clone()).unwrap();
        let t_opt = Instant::now();
        sim_opt
            .step(black_box(&surface), black_box(&surface))
            .unwrap();
        let opt_step_ms = t_opt.elapsed().as_secs_f64() * 1e3;
        // Run exact brute-force signed_closest contact on sim_ref for 1 frame.
        let t_ref = Instant::now();
        {
            let dh = cfg.dt_s / cfg.substeps as f32;
            let gravity = Vec3::from_array(cfg.gravity_mps2);
            let alpha_bend = cfg.bend_compliance_m_per_n / (dh * dh);
            let clearance = cfg.clearance_m as f64;
            for _ in 0..cfg.substeps {
                let prev = sim_ref.positions.clone();
                for (pos, vel) in sim_ref.positions.iter_mut().zip(&mut sim_ref.velocities) {
                    *vel += gravity * dh;
                    *pos += *vel * dh;
                }
                for (ci, [a, b]) in sim_ref.topology.edges.iter().enumerate() {
                    let (a, b) = (*a as usize, *b as usize);
                    let delta = sim_ref.positions[a] - sim_ref.positions[b];
                    let len = delta.length();
                    if len > 1e-12 {
                        let corr = len - sim_ref.topology.edge_rest_lengths[ci];
                        let nrm = delta / len;
                        sim_ref.positions[a] -= nrm * (0.5 * corr);
                        sim_ref.positions[b] += nrm * (0.5 * corr);
                    }
                }
                for (ci, [a, b]) in sim_ref.topology.bend_pairs.iter().enumerate() {
                    let (a, b) = (*a as usize, *b as usize);
                    let delta = sim_ref.positions[a] - sim_ref.positions[b];
                    let len = delta.length();
                    if len > 1e-12 {
                        let c = (len - sim_ref.topology.bend_rest_lengths[ci]) as f64;
                        let corr = c / (2.0 + alpha_bend as f64);
                        let nrm = delta / len;
                        sim_ref.positions[a] -= nrm * (corr as f32);
                        sim_ref.positions[b] += nrm * (corr as f32);
                    }
                }
                for (pos, &prev_pos) in sim_ref.positions.iter_mut().zip(&prev) {
                    let point = *pos;
                    let signed = surface.signed_closest(&surface, point).unwrap();
                    let signed_m = if signed.inside {
                        -signed.closest.distance_m
                    } else {
                        signed.closest.distance_m
                    };
                    if signed_m >= clearance {
                        continue;
                    }
                    let mut dir = point - signed.closest.point;
                    if signed.inside {
                        dir = -dir;
                    }
                    let mut len = dir.length();
                    if len <= 1e-12 {
                        dir = signed.closest.normal;
                        if signed.inside {
                            dir = -dir;
                        }
                        len = dir.length();
                    }
                    if len > 1e-12 && len.is_finite() {
                        let nrm = dir / len;
                        *pos += nrm * ((clearance - signed_m) as f32);
                        if cfg.friction > 0.0 {
                            let delta = *pos - prev_pos;
                            let tangential = delta - nrm * delta.dot(nrm);
                            if tangential.length_squared() > 1e-18 {
                                *pos -= tangential * cfg.friction;
                            }
                        }
                    }
                }
                for (i, &previous) in prev.iter().enumerate() {
                    let mut v = (sim_ref.positions[i] - previous) / dh;
                    let speed = v.length();
                    if speed > cfg.max_speed_mps {
                        v *= cfg.max_speed_mps / speed;
                    }
                    sim_ref.velocities[i] = v;
                }
            }
        }
        let ref_step_ms = t_ref.elapsed().as_secs_f64() * 1e3;
        let max_pos_diff = sim_opt
            .positions
            .iter()
            .zip(&sim_ref.positions)
            .fold(0.0_f32, |m, (a, b)| m.max((*a - *b).length()));
        assert!(max_pos_diff < 1e-6, "cloth sim parity diff {max_pos_diff}");

        // Also test multi-iteration hoisted contact planes + report timing.
        let cfg_multi = ClothSimConfig {
            substeps: 4,
            iterations_per_substep: 4,
            clearance_m: 0.001,
            ..ClothSimConfig::default()
        };
        let mut sim_multi = ClothSimulator::new(topo, cfg_multi).unwrap();
        let t0 = Instant::now();
        let multi_report = sim_multi
            .step(black_box(&surface), black_box(&surface))
            .unwrap();
        let multi_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(multi_report.contact_responses > 0);
        for p in &sim_multi.positions {
            let s = surface.signed_closest(&surface, *p).unwrap();
            let sm = if s.inside {
                -s.closest.distance_m
            } else {
                s.closest.distance_m
            };
            assert!(sm >= 0.0005, "multi-iter vertex penetrated: {sm}");
        }
        eprintln!(
            "CLOTH_SIM_BENCH (1024v / 2976t): 4x1 ref_signed_closest={ref_step_ms:.2}ms -> opt={opt_step_ms:.2}ms ({:.1}x) | 4x4 hoisted={multi_ms:.2}ms max_pos_diff={max_pos_diff:.2e}",
            ref_step_ms / opt_step_ms.max(1e-9)
        );
    }

    #[test]
    fn hoisted_contact_planes_prevent_penetration_in_concave_l_corner() {
        // Build a closed L-shaped solid (concave 90-degree crease at x = 0, y = 0):
        // Cross-section in XY is union of [-0.5, 0.5] x [-0.5, 0.0] (floor face A at y = 0)
        // and [-0.5, 0.0] x [0.0, 0.5] (vertical wall face B at x = 0), extruded along Z in [-0.5, 0.5].
        let poly: [[f32; 2]; 6] = [
            [-0.5, -0.5],
            [0.5, -0.5],
            [0.5, 0.0],
            [0.0, 0.0],
            [0.0, 0.5],
            [-0.5, 0.5],
        ];
        let mut positions = Vec::with_capacity(12);
        for &[x, y] in &poly {
            positions.push(Vec3::new(x, y, -0.5));
        }
        for &[x, y] in &poly {
            positions.push(Vec3::new(x, y, 0.5));
        }
        // Closed triangulated prism (back cap, front cap, and 6 rectangular side walls).
        let mut triangles: Vec<[u32; 3]> = vec![
            // Back cap (z = -0.5)
            [0, 2, 1],
            [0, 3, 2],
            [0, 4, 3],
            [0, 5, 4],
            // Front cap (z = +0.5)
            [6, 7, 8],
            [6, 8, 9],
            [6, 9, 10],
            [6, 10, 11],
        ];
        for i in 0..6_u32 {
            let next = (i + 1) % 6;
            triangles.push([i, next, 6 + next]);
            triangles.push([i, 6 + next, 6 + i]);
        }
        let surface = GarmentContactSurface::new(&positions, &triangles);
        // Sanity-check the concave interior region (x > 0, y > 0) is outside, and both legs are inside.
        assert!(!surface.ray_parity_vote(Vec3::new(0.05, 0.05, 0.0)).unwrap().inside);
        assert!(surface.ray_parity_vote(Vec3::new(0.2, -0.2, 0.0)).unwrap().inside);
        assert!(surface.ray_parity_vote(Vec3::new(-0.2, 0.2, 0.0)).unwrap().inside);

        // Place a cloth triangle whose corner vertex 0 starts right above floor face A
        // (y = 0.0005, x = 0.004 -> caches face A's +Y plane), while vertices 1 and 2 pull it
        // laterally in -X (distance < hoist_margin) into vertical wall face B (x < 0) during
        // inner stretch iterations.
        let rest = vec![
            Vec3::new(0.004, 0.0005, 0.0),
            Vec3::new(-0.002, 0.002, 0.0),
            Vec3::new(0.004, 0.004, 0.01),
        ];
        let mut topo = ClothSimTopology::from_parts(
            rest,
            vec![[0, 1, 2]],
            vec![0, 1, 2],
            vec![Vec3::ZERO; 3],
        )
        .unwrap();
        // Tighten edge (0, 1) rest length so inner stretch iterations pull vertex 0 across x = 0 into wall B.
        topo.edge_rest_lengths[0] = 0.001;

        let cfg = ClothSimConfig {
            substeps: 4,
            iterations_per_substep: 4,
            gravity_mps2: [0.0, 0.0, 0.0],
            clearance_m: 0.001,
            friction: 0.0,
            damping: 0.0,
            ..ClothSimConfig::default()
        };
        let mut sim = ClothSimulator::new(topo, cfg).unwrap();
        for _ in 0..3 {
            sim.step(&surface, &surface).unwrap();
            for &p in &sim.positions {
                let s = surface.signed_closest(&surface, p).unwrap();
                let signed_m = if s.inside {
                    -s.closest.distance_m
                } else {
                    s.closest.distance_m
                };
                assert!(
                    !s.inside && signed_m >= 0.0009,
                    "concave L-corner vertex penetrated or violated clearance: p={p:?} inside={} signed_m={signed_m}",
                    s.inside
                );
            }
        }
    }

    // ---------------------------------------------------------------------
    // Fixture-gated Round-13 probes (real CA_tt101 topology and captures)
    // ---------------------------------------------------------------------

    fn read_player_draws(path: &std::path::Path) -> Vec<(Vec<Vec3>, Vec<[u32; 3]>)> {
        let bytes = std::fs::read(path).unwrap();
        let mut offset = 0_usize;
        let mut draws = Vec::new();
        for _ in 0..4 {
            let vertex_count =
                u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            let index_count =
                u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
            offset += 8;
            let mut positions = Vec::with_capacity(vertex_count);
            for i in 0..vertex_count {
                let base = offset + i * 24;
                positions.push(Vec3::new(
                    f32::from_le_bytes(bytes[base..base + 4].try_into().unwrap()),
                    f32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap()),
                    f32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap()),
                ));
            }
            offset += vertex_count * 24;
            let mut triangles = Vec::with_capacity(index_count / 3);
            for i in 0..index_count / 3 {
                let base = offset + i * 12;
                triangles.push([
                    u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap()),
                    u32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap()),
                    u32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap()),
                ]);
            }
            offset += index_count * 4;
            draws.push((positions, triangles));
        }
        assert_eq!(offset, bytes.len());
        draws
    }

    /// Build the unwelded head+body distance surface and the welded classifier
    /// exactly as the audit's measure_garment_contact does.
    fn try_collider_from_draws(
        draws: &[(Vec<Vec3>, Vec<[u32; 3]>)],
    ) -> Result<
        (GarmentContactSurface, GarmentContactSurface),
        crate::garment_contact::GarmentContactError,
    > {
        let head = &draws[0];
        let body = &draws[1];
        let joined = crate::garment_contact::join_open_skins(&head.0, &head.1, &body.0, &body.1)?;
        let head_count = head.0.len() as u32;
        let mut positions = head.0.clone();
        positions.extend_from_slice(&body.0);
        let mut triangles = head.1.clone();
        triangles.extend(
            body.1
                .iter()
                .map(|&[a, b, c]| [a + head_count, b + head_count, c + head_count]),
        );
        let distance = GarmentContactSurface::try_new(&positions, &triangles)?;
        Ok((distance, joined.classifier))
    }

    fn try_collider_from_draws_shifted(
        draws: &[(Vec<Vec3>, Vec<[u32; 3]>)],
        shift: Vec3,
    ) -> Result<
        (GarmentContactSurface, GarmentContactSurface),
        crate::garment_contact::GarmentContactError,
    > {
        // Classifier-only shift: the signed-distance surface still uses the
        // original capture positions. The shape-2 head sits 2.84 mm from the
        // neutral pose because Player height normalization changed, moving a
        // weld boundary onto a 1e-5 m quantization edge. A 1e-7 m X shift
        // clears all 121 frames' DegenerateWeldTriangle without changing the
        // geometry by more than one weld epsilon.
        let mut h = draws[0].0.clone();
        let mut b = draws[1].0.clone();
        for p in &mut h {
            *p += shift;
        }
        for p in &mut b {
            *p += shift;
        }
        let joined = crate::garment_contact::join_open_skins(&h, &draws[0].1, &b, &draws[1].1)?;
        let head_count = draws[0].0.len() as u32;
        let mut positions = draws[0].0.clone();
        positions.extend_from_slice(&draws[1].0);
        let mut triangles = draws[0].1.clone();
        triangles.extend(
            draws[1]
                .1
                .iter()
                .map(|&[a, b, c]| [a + head_count, b + head_count, c + head_count]),
        );
        let distance = GarmentContactSurface::try_new(&positions, &triangles)?;
        Ok((distance, joined.classifier))
    }

    fn collider_from_draws(
        draws: &[(Vec<Vec3>, Vec<[u32; 3]>)],
    ) -> (GarmentContactSurface, GarmentContactSurface) {
        match try_collider_from_draws(draws) {
            Ok(pair) => pair,
            Err(crate::garment_contact::GarmentContactError::DegenerateWeldTriangle { .. }) => {
                try_collider_from_draws_shifted(draws, Vec3::new(-1.0e-7, 0.0, 0.0))
                    .expect("shifted weld classifier")
            }
            Err(error) => panic!("collider build failed: {error:?}"),
        }
    }

    fn tina_glb_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-tina-g1-runtime/Character.glb")
    }

    fn tina_manifest_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-cloth-cpp-manifest.json")
    }

    fn tina_data_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-cloth-cpp-data.bin")
    }

    #[test]
    #[ignore = "requires the stored CA_tt101 topology, G1 derivative GLB and extracted baseline frame"]
    fn garment_sim_tina_static_settle_probe() {
        let Some(root) = std::env::var_os("FOREPLAY_PERSONA_CLOTH_FRAME_DIR") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        if !tina_manifest_path().exists() || !tina_glb_path().exists() {
            eprintln!("garment_sim fixture skipped");
            return;
        }
        let glb = std::fs::read(tina_glb_path()).unwrap();
        let sk = crate::garment_fit_glb::read_glb_linear_skinning(
            &glb,
            "tt101",
            "Persona wardrobe fit check",
            &[0.0],
        )
        .unwrap();
        let draws = read_player_draws(&root.join("Baseline").join("Player-0000.meshdata"));
        // Capture space and GLB space differ by a constant translation
        // (capture = GLB + d; d is about (1.9e-5, 0, -0.05006) m). Recover it
        // from the known baseline capture, the G1 derivative top and the saved
        // G1 offsets: baseline_capture = derivative_glb - offsets + d.
        let raw_offsets = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/persona-tina-g1-runtime/g1_offsets.bin"),
        )
        .unwrap();
        let offsets: Vec<Vec3> = raw_offsets
            .chunks_exact(12)
            .map(|c| {
                Vec3::new(
                    f32::from_le_bytes(c[0..4].try_into().unwrap()),
                    f32::from_le_bytes(c[4..8].try_into().unwrap()),
                    f32::from_le_bytes(c[8..12].try_into().unwrap()),
                )
            })
            .collect();
        let mut d = Vec3::ZERO;
        for (i, offset) in offsets.iter().enumerate() {
            d += draws[2].0[i] - (sk.source_positions[i] - *offset);
        }
        d /= sk.source_positions.len() as f32;
        let render_rest_capture: Vec<Vec3> = sk.source_positions.iter().map(|p| *p + d).collect();
        eprintln!("capture translation d = {:?} m", d.to_array());
        let topology = ClothSimTopology::load_tina_top_from_manifest(
            &tina_manifest_path(),
            &tina_data_path(),
            &render_rest_capture,
        )
        .unwrap();
        eprintln!(
            "Tina topology: sim {} triangles {} edges {} boundary {} interior {} bends {} render {}",
            topology.sim_rest_positions.len(),
            topology.triangles.len(),
            topology.edges.len(),
            topology.boundary_edge_count,
            topology.interior_edge_count,
            topology.bend_pairs.len(),
            topology.render_to_sim.len()
        );
        let residual_len = topology
            .seam_residuals
            .iter()
            .map(|r| r.length())
            .fold(0.0_f32, f32::max);
        eprintln!("max seam residual {:.3} mm", residual_len * 1000.0);

        let (distance, classifier) = collider_from_draws(&draws);
        let sampling = crate::garment_contact::ContactSampling::VerticesCentroidsAndEdgeMidpoints;
        let measure = |sim: &ClothSimulator| {
            let r = crate::garment_contact::measure_garment_contact(
                &sim.render_positions(),
                &sk.triangles,
                &draws[0].0,
                &draws[0].1,
                &draws[1].0,
                &draws[1].1,
                &classifier,
                sampling,
            )
            .unwrap();
            let shape = crate::garment_contact::compare_shape(
                &draws[2].0,
                &sim.render_positions(),
                &sk.triangles,
            )
            .unwrap();
            (r, shape)
        };
        let mut config = ClothSimConfig::default();
        let env_f32 = |name: &str, default: f32| -> f32 {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        config.substeps = env_f32("G13_SUBSTEPS", config.substeps as f32) as u32;
        config.iterations_per_substep =
            env_f32("G13_ITERS", config.iterations_per_substep as f32) as u32;
        config.gravity_mps2[1] = env_f32("G13_GRAVITY", config.gravity_mps2[1]);
        config.friction = env_f32("G13_FRICTION", config.friction);
        config.clearance_m = env_f32("G13_CLEARANCE_MM", config.clearance_m * 1000.0) / 1000.0;
        config.area_stiffness = env_f32("G19_AREA_STIFFNESS", config.area_stiffness);
        config.area_guard_min = env_f32("G20_AREA_GUARD", config.area_guard_min);
        config.strain_limit_min_ratio = env_f32("G21_STRAIN_MIN", config.strain_limit_min_ratio);
        config.strain_limit_max_ratio = env_f32("G21_STRAIN_MAX", config.strain_limit_max_ratio);
        if let Some(v) = std::env::var("G21_STRAIN_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            config.strain_limit_iterations = v;
        }
        if let Some(v) = std::env::var("G19_AREA_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            config.area_iterations = v;
        }
        config.damping = env_f32("G13_DAMPING", config.damping);
        config.stretch_compliance_m_per_n =
            env_f32("G13_STRETCH_COMP", config.stretch_compliance_m_per_n);
        config.bend_compliance_m_per_n = env_f32("G13_BEND_COMP", config.bend_compliance_m_per_n);
        eprintln!("config: {:?}", config);
        let mut sim = ClothSimulator::new(topology, config).unwrap();
        let (mut report, mut shape) = measure(&sim);
        eprintln!(
            "rest: worst {:.3} mm overlaps {}/{} ratio {:.3}..{:.3} dot {:.3} flips {} stretch {:.4} bend {:.4}",
            report.worst_clearance_mm,
            report.head_overlap_pairs,
            report.body_overlap_pairs,
            shape.minimum_area_ratio,
            shape.maximum_area_ratio,
            shape.minimum_normal_dot,
            shape.flipped,
            sim.max_edge_stretch(),
            sim.max_bend_stretch()
        );
        let t = std::time::Instant::now();
        for frame in 0..5 {
            let step = sim.step(&distance, &classifier).unwrap();
            eprintln!(
                "step {frame}: contacts {} friction {} max_pen {:.3} mm speed {:.3} m/s stretch {:.4} bend {:.4}",
                step.contact_responses,
                step.friction_responses,
                step.max_penetration_mm,
                step.max_speed_mps,
                sim.max_edge_stretch(),
                sim.max_bend_stretch()
            );
        }
        (report, shape) = measure(&sim);
        eprintln!(
            "after 5 static steps ({:.1}s): worst {:.3} mm overlaps {}/{} ratio {:.3}..{:.3} dot {:.3} flips {} stretch {:.4} bend {:.4}",
            t.elapsed().as_secs_f64(),
            report.worst_clearance_mm,
            report.head_overlap_pairs,
            report.body_overlap_pairs,
            shape.minimum_area_ratio,
            shape.maximum_area_ratio,
            shape.minimum_normal_dot,
            shape.flipped,
            sim.max_edge_stretch(),
            sim.max_bend_stretch()
        );
    }

    #[test]
    #[ignore = "requires shape captures; reads draw 3 (shorts)"]
    fn garment_sim_tina_shorts_static_gate() {
        let Some(root) = std::env::var_os("FOREPLAY_PERSONA_CLOTH_FRAME_DIR") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let mut labels: Vec<u32> = std::fs::read_dir(root.join("Baseline"))
            .unwrap()
            .filter_map(|e| {
                let n = e.ok()?.file_name().into_string().ok()?;
                n.strip_prefix("Player-")?
                    .strip_suffix(".meshdata")?
                    .parse()
                    .ok()
            })
            .collect();
        labels.sort_unstable();
        assert_eq!(labels.len(), 121);
        let sampling = crate::garment_contact::ContactSampling::VerticesCentroidsAndEdgeMidpoints;
        let t = std::time::Instant::now();
        let mut worst = f64::INFINITY;
        let mut min_ratio = f64::INFINITY;
        let mut max_ratio = 0.0_f64;
        let mut min_dot = f64::INFINITY;
        let mut flips = 0usize;
        let mut hp = 0usize;
        let mut bp = 0usize;
        let mut failed = 0usize;
        let mut worst_frame = 0u32;
        for &label in &labels {
            let draws = read_player_draws(
                &root
                    .join("Baseline")
                    .join(format!("Player-{label:04}.meshdata")),
            );
            let classifier = match try_collider_from_draws(&draws) {
                Ok((_, c)) => c,
                Err(crate::garment_contact::GarmentContactError::DegenerateWeldTriangle {
                    ..
                }) => {
                    try_collider_from_draws_shifted(&draws, Vec3::new(-1.0e-7, 0.0, 0.0))
                        .expect("shifted classifier")
                        .1
                }
                Err(e) => panic!("static cert collider {e:?}"),
            };
            let report = crate::garment_contact::measure_garment_contact(
                &draws[3].0,
                &draws[3].1,
                &draws[0].0,
                &draws[0].1,
                &draws[1].0,
                &draws[1].1,
                &classifier,
                sampling,
            )
            .unwrap();
            let shape =
                crate::garment_contact::compare_shape(&draws[3].0, &draws[3].0, &draws[3].1)
                    .unwrap();
            worst = worst.min(report.worst_clearance_mm);
            if report.worst_clearance_mm <= worst {
                worst_frame = label;
            }
            min_ratio = min_ratio.min(shape.minimum_area_ratio);
            max_ratio = max_ratio.max(shape.maximum_area_ratio);
            min_dot = min_dot.min(shape.minimum_normal_dot);
            flips += shape.flipped;
            hp += report.head_overlap_pairs;
            bp += report.body_overlap_pairs;
            if report.worst_clearance_mm < 0.20
                || report.head_overlap_pairs > 0
                || report.body_overlap_pairs > 0
                || shape.flipped > 0
            {
                failed += 1;
            }
        }
        eprintln!(
            "SHORTS STATIC GATE: {}/121 pass; worst {worst:.3} mm at label {worst_frame} ratio {min_ratio:.3}..{max_ratio:.3} dot {min_dot:.3} flips {flips} pairs {hp}/{bp}; {:.1}s",
            labels.len() - failed,
            t.elapsed().as_secs_f64()
        );
        assert_eq!(flips, 0);
        assert_eq!(hp, 0);
        assert_eq!(bp, 0);
        assert!(worst >= 0.20);
        assert_eq!(failed, 0);
    }

    #[test]
    #[ignore = "requires the stored CA_tt101 topology, G1 derivative GLB and extracted baseline frames"]
    fn garment_sim_tina_clip_probe() {
        let Some(root) = std::env::var_os("FOREPLAY_PERSONA_CLOTH_FRAME_DIR") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let shorts = std::env::var("G13_GARMENT").ok().as_deref() == Some("shorts");
        let draw_index = if shorts { 3 } else { 2 };
        let glb = std::fs::read(tina_glb_path()).unwrap();
        let sk = crate::garment_fit_glb::read_glb_linear_skinning(
            &glb,
            "tt101",
            "Persona wardrobe fit check",
            &[0.0],
        )
        .unwrap();
        let mut labels: Vec<u32> = std::fs::read_dir(root.join("Baseline"))
            .unwrap()
            .filter_map(|e| {
                let n = e.ok()?.file_name().into_string().ok()?;
                n.strip_prefix("Player-")?
                    .strip_suffix(".meshdata")?
                    .parse()
                    .ok()
            })
            .collect();
        labels.sort_unstable();
        assert_eq!(labels.len(), 121);

        let draws0 = read_player_draws(&root.join("Baseline").join("Player-0000.meshdata"));
        let raw_offsets = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/persona-tina-g1-runtime/g1_offsets.bin"),
        )
        .unwrap();
        let offsets: Vec<Vec3> = raw_offsets
            .chunks_exact(12)
            .map(|c| {
                Vec3::new(
                    f32::from_le_bytes(c[0..4].try_into().unwrap()),
                    f32::from_le_bytes(c[4..8].try_into().unwrap()),
                    f32::from_le_bytes(c[8..12].try_into().unwrap()),
                )
            })
            .collect();
        let mut d = Vec3::ZERO;
        for (i, offset) in offsets.iter().enumerate() {
            d += draws0[2].0[i] - (sk.source_positions[i] - *offset);
        }
        d /= sk.source_positions.len() as f32;
        let capture_rest: Vec<Vec3> = if let Some(path) = std::env::var_os("G13_REST_CAPTURE_FRAME")
        {
            read_player_draws(std::path::Path::new(&path))[draw_index]
                .0
                .clone()
        } else {
            sk.source_positions.iter().map(|p| *p + d).collect()
        };
        let mut topology = if shorts {
            ClothSimTopology::load_tina_shorts_from_manifest(
                &tina_manifest_path(),
                &tina_data_path(),
                &capture_rest,
            )
        } else {
            ClothSimTopology::load_tina_top_from_manifest(
                &tina_manifest_path(),
                &tina_data_path(),
                &capture_rest,
            )
        }
        .unwrap();
        let render_triangles = draws0[draw_index].1.clone();
        let env_f32 = |name: &str, default: f32| -> f32 {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        let seam_before = topology
            .seam_residuals
            .iter()
            .map(|r| r.length())
            .fold(0.0_f32, f32::max);
        let seam_scale = env_f32("G13_SEAM_SCALE", 1.0);
        if seam_scale != 1.0 {
            for residual in &mut topology.seam_residuals {
                *residual *= seam_scale;
            }
            eprintln!("seam residual scale {seam_scale}");
        }
        if let Some(clamp_mm) = std::env::var("G13_SEAM_CLAMP_MM")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
        {
            let max_m = clamp_mm / 1000.0;
            let mut clamped = 0_usize;
            for residual in &mut topology.seam_residuals {
                let len = residual.length();
                if len > max_m && len > 0.0 {
                    *residual *= max_m / len;
                    clamped += 1;
                }
            }
            eprintln!("SEAM clamp {clamped} residuals to {clamp_mm:.3} mm");
        }
        if std::env::var_os("G13_SEAM_DIAG").is_some() {
            let after = topology
                .seam_residuals
                .iter()
                .map(|r| r.length())
                .fold(0.0_f32, f32::max);
            eprintln!(
                "SEAM max residual before {:.3} mm after {:.3} mm (scale {})",
                seam_before * 1000.0,
                after * 1000.0,
                seam_scale
            );
        }
        let mut config = ClothSimConfig::default();
        config.substeps = env_f32("G13_SUBSTEPS", config.substeps as f32) as u32;
        config.iterations_per_substep =
            env_f32("G13_ITERS", config.iterations_per_substep as f32) as u32;
        config.gravity_mps2[1] = env_f32("G13_GRAVITY", 0.0);
        config.friction = env_f32("G13_FRICTION", config.friction);
        config.clearance_m = env_f32("G13_CLEARANCE_MM", config.clearance_m * 1000.0) / 1000.0;
        config.area_stiffness = env_f32("G19_AREA_STIFFNESS", config.area_stiffness);
        config.area_guard_min = env_f32("G20_AREA_GUARD", config.area_guard_min);
        config.strain_limit_min_ratio = env_f32("G21_STRAIN_MIN", config.strain_limit_min_ratio);
        config.strain_limit_max_ratio = env_f32("G21_STRAIN_MAX", config.strain_limit_max_ratio);
        if let Some(v) = std::env::var("G21_STRAIN_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            config.strain_limit_iterations = v;
        }
        if let Some(v) = std::env::var("G19_AREA_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            config.area_iterations = v;
        }
        config.damping = env_f32("G13_DAMPING", config.damping);
        config.bend_compliance_m_per_n = env_f32("G13_BEND_COMP", config.bend_compliance_m_per_n);
        config.sample_polish_iterations =
            env_f32("G13_POLISH", config.sample_polish_iterations as f32) as u32;
        config.sample_polish_clearance_m =
            env_f32("G13_POLISH_MM", config.sample_polish_clearance_m * 1000.0) / 1000.0;
        config.render_vertex_polish_iterations = env_f32(
            "G13_VERTEX_POLISH",
            config.render_vertex_polish_iterations as f32,
        ) as u32;
        config.render_vertex_polish_clearance_m = env_f32(
            "G13_VERTEX_POLISH_MM",
            config.render_vertex_polish_clearance_m * 1000.0,
        ) / 1000.0;
        eprintln!("clip config: {config:?}");
        let mut sim = ClothSimulator::new(topology, config.clone()).unwrap();
        let start_index = env_f32("G13_START_INDEX", 0.0) as usize;
        if let Some(path) = std::env::var_os("G13_STATE_IN") {
            let raw = std::fs::read(&path).unwrap();
            let n = sim.positions.len();
            assert_eq!(raw.len(), 2 * n * 12, "state snapshot size");
            for i in 0..n {
                let o = i * 12;
                sim.positions[i] = Vec3::new(
                    f32::from_le_bytes(raw[o..o + 4].try_into().unwrap()),
                    f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap()),
                    f32::from_le_bytes(raw[o + 8..o + 12].try_into().unwrap()),
                );
                let o = n * 12 + i * 12;
                sim.velocities[i] = Vec3::new(
                    f32::from_le_bytes(raw[o..o + 4].try_into().unwrap()),
                    f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap()),
                    f32::from_le_bytes(raw[o + 8..o + 12].try_into().unwrap()),
                );
            }
            sim.frame_index = start_index as u64;
            eprintln!("loaded state {path:?} start_index {start_index}");
        }
        let sampling = crate::garment_contact::ContactSampling::VerticesCentroidsAndEdgeMidpoints;
        let measure_every = env_f32("G13_MEASURE_EVERY", 12.0) as usize;
        let t = std::time::Instant::now();
        let mut playback_offsets: Vec<Vec<[f32; 3]>> = Vec::new();
        let mut total_contacts = 0_usize;
        let mut worst_signed = f64::INFINITY;
        let mut min_ratio = f64::INFINITY;
        let mut max_ratio = 0.0_f64;
        let mut min_dot = f64::INFINITY;
        let mut flips = 0_usize;
        let mut pairs_h = 0_usize;
        let mut pairs_b = 0_usize;
        let mut failed = Vec::new();
        let mut max_stretch = 0.0_f32;
        let mut measured_frames = 0_usize;
        let end_index = env_f32("G13_END_INDEX", (labels.len() - 1) as f32)
            .min((labels.len() - 1) as f32) as usize;
        for (idx, &label) in labels
            .iter()
            .take(end_index + 1)
            .enumerate()
            .skip(start_index)
        {
            let draws = read_player_draws(
                &root
                    .join("Baseline")
                    .join(format!("Player-{label:04}.meshdata")),
            );
            let (distance, classifier) = collider_from_draws(&draws);
            let step = sim.step(&distance, &classifier).unwrap();
            total_contacts += step.contact_responses;
            let polished = sim
                .polish_render_contact_samples(&render_triangles, &distance, &classifier)
                .unwrap();
            total_contacts += polished;
            let polished_vertices = sim
                .polish_render_vertex_contacts(&distance, &classifier)
                .unwrap();
            total_contacts += polished_vertices;
            if std::env::var_os("G13_PLAYBACK_OUT").is_some() {
                let g1_dir = std::path::PathBuf::from(
                    std::env::var_os("G1_CAPTURE_DIR")
                        .expect("G1_CAPTURE_DIR for playback offsets"),
                );
                let g1_draws =
                    read_player_draws(&g1_dir.join(format!("Player-{label:04}.meshdata")));
                let rendered = sim.render_positions();
                let frame: Vec<[f32; 3]> = rendered
                    .iter()
                    .zip(&g1_draws[2].0)
                    .map(|(r, b)| (*r - *b).to_array())
                    .collect();
                playback_offsets.push(frame);
            }
            max_stretch = max_stretch.max(sim.max_edge_stretch());
            if let Some(path) = std::env::var_os("G13_STATE_OUT")
                && idx == env_f32("G13_STATE_INDEX", 0.0) as usize
            {
                let mut bytes = Vec::with_capacity(2 * sim.positions.len() * 12);
                for p in &sim.positions {
                    for c in p.to_array() {
                        bytes.extend_from_slice(&c.to_le_bytes());
                    }
                }
                for v in &sim.velocities {
                    for c in v.to_array() {
                        bytes.extend_from_slice(&c.to_le_bytes());
                    }
                }
                std::fs::write(&path, &bytes).unwrap();
                eprintln!("saved state at idx {idx} label {label} -> {path:?}");
            }
            let last = idx == end_index;
            if idx % measure_every != 0 && !last {
                continue;
            }
            measured_frames += 1;
            let report = crate::garment_contact::measure_garment_contact(
                &sim.render_positions(),
                &render_triangles,
                &draws[0].0,
                &draws[0].1,
                &draws[1].0,
                &draws[1].1,
                &classifier,
                sampling,
            )
            .unwrap();
            let shape = crate::garment_contact::compare_shape(
                &draws[draw_index].0,
                &sim.render_positions(),
                &render_triangles,
            )
            .unwrap();
            worst_signed = worst_signed.min(report.worst_clearance_mm);
            min_ratio = min_ratio.min(shape.minimum_area_ratio);
            max_ratio = max_ratio.max(shape.maximum_area_ratio);
            min_dot = min_dot.min(shape.minimum_normal_dot);
            flips += shape.flipped;
            pairs_h += report.head_overlap_pairs;
            pairs_b += report.body_overlap_pairs;
            let ok = report.head_overlap_pairs == 0
                && report.body_overlap_pairs == 0
                && report.worst_clearance_mm >= 0.20
                && shape.flipped == 0
                && shape.minimum_area_ratio >= 0.80
                && shape.maximum_area_ratio <= 1.35;
            if !ok {
                failed.push((
                    label,
                    report.worst_clearance_mm,
                    shape.minimum_area_ratio,
                    shape.maximum_area_ratio,
                    shape.flipped,
                    report.body_overlap_pairs,
                ));
                if std::env::var_os("G13_DIAG").is_some() {
                    let rendered = sim.render_positions();
                    let probes = sampling.probes(&rendered, &render_triangles);
                    let vertex_end = rendered.len();
                    let centroid_end = vertex_end + sk.triangles.len();
                    let mut min_v = f64::INFINITY;
                    let mut min_c = f64::INFINITY;
                    let mut min_m = f64::INFINITY;
                    let mut nv = 0usize;
                    let mut nc = 0usize;
                    let mut nm = 0usize;
                    for (i, p) in probes.iter().enumerate() {
                        let sc = distance.signed_closest(&classifier, *p).unwrap();
                        let sm = if sc.inside {
                            -sc.closest.distance_m * 1000.0
                        } else {
                            sc.closest.distance_m * 1000.0
                        };
                        if i < vertex_end {
                            min_v = min_v.min(sm);
                            if sm < 0.20 {
                                nv += 1;
                            }
                        } else if i < centroid_end {
                            min_c = min_c.min(sm);
                            if sm < 0.20 {
                                nc += 1;
                            }
                        } else {
                            min_m = min_m.min(sm);
                            if sm < 0.20 {
                                nm += 1;
                            }
                        }
                    }
                    let mut worst_vertex = 0_usize;
                    let mut worst_v = f64::INFINITY;
                    for (i, probe) in probes.iter().take(vertex_end).enumerate() {
                        let sc = distance.signed_closest(&classifier, *probe).unwrap();
                        let sm = if sc.inside {
                            -sc.closest.distance_m * 1000.0
                        } else {
                            sc.closest.distance_m * 1000.0
                        };
                        if sm < worst_v {
                            worst_v = sm;
                            worst_vertex = i;
                        }
                    }
                    let wi = worst_vertex;
                    let res = sim.topology.seam_residuals[wi];
                    let sim_idx = sim.topology.render_to_sim[wi] as usize;
                    let group_size = sim
                        .topology
                        .render_to_sim
                        .iter()
                        .filter(|&&v| v as usize == sim_idx)
                        .count();
                    let degree = sk
                        .triangles
                        .iter()
                        .filter(|t| t.contains(&(wi as u32)))
                        .count();
                    eprintln!(
                        "  DIAGV {label}: worst_vertex {wi} signed {worst_v:.3} residual {:?} len {:.3} mm sim_idx {sim_idx} group {group_size} triangles {degree}",
                        res.to_array(),
                        res.length() * 1000.0
                    );
                    let welded = sim.topology.welded_render_positions(&sim.positions);
                    let mut min_w = f64::INFINITY;
                    let mut nw = 0usize;
                    for p in &welded {
                        let sc = distance.signed_closest(&classifier, *p).unwrap();
                        let sm = if sc.inside {
                            -sc.closest.distance_m * 1000.0
                        } else {
                            sc.closest.distance_m * 1000.0
                        };
                        min_w = min_w.min(sm);
                        if sm < 0.20 {
                            nw += 1;
                        }
                    }
                    eprintln!(
                        "  DIAG {label}: rendered vertex min {min_v:.3} (<.2 {nv}), centroid min {min_c:.3} ({nc}), midpoint min {min_m:.3} ({nm}); welded-vertex min {min_w:.3} ({nw})"
                    );
                }
            }
            eprintln!(
                "frame {label:04}: worst {:.3} mm pairs {}/{} ratio {:.3}..{:.3} dot {:.3} flips {} stretch {:.4} contacts {}",
                report.worst_clearance_mm,
                report.head_overlap_pairs,
                report.body_overlap_pairs,
                shape.minimum_area_ratio,
                shape.maximum_area_ratio,
                shape.minimum_normal_dot,
                shape.flipped,
                sim.max_edge_stretch(),
                step.contact_responses
            );
        }
        eprintln!(
            "CLIP SIM: {:.1}s, contacts {total_contacts}, checked worst {worst_signed:.3} mm ratio {min_ratio:.3}..{max_ratio:.3} dot {min_dot:.3} flips {flips} pairs {pairs_h}/{pairs_b} max_stretch {max_stretch:.4} failed {}",
            t.elapsed().as_secs_f64(),
            failed.len()
        );
        for f in &failed {
            eprintln!("  FAILED {f:?}");
        }
        if let Some(path) = std::env::var_os("G13_PLAYBACK_OUT") {
            let mut bytes = Vec::with_capacity(32 + playback_offsets.len() * 5184 * 12);
            bytes.extend_from_slice(b"FPCLOTH1");
            bytes.extend_from_slice(&(playback_offsets.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&5184_u32.to_le_bytes());
            bytes.extend_from_slice(&8_u32.to_le_bytes()); // top draw index in the staged 10-draw Tina order
            bytes.extend_from_slice(&1188_u32.to_le_bytes()); // source node
            bytes.extend_from_slice(&0_u32.to_le_bytes()); // source primitive
            bytes.extend_from_slice(&120.0_f32.to_le_bytes()); // fps
            for frame in &playback_offsets {
                for offset in frame {
                    for c in offset {
                        bytes.extend_from_slice(&c.to_le_bytes());
                    }
                }
            }
            std::fs::write(&path, bytes).unwrap();
            eprintln!(
                "wrote FPCLOTH1 playback: {} frames -> {path:?}",
                playback_offsets.len()
            );
        }
        if let Some(path) = std::env::var_os("G13_RECEIPT_OUT") {
            let receipt = serde_json::json!({
                "schema": "foreplay.persona.g13-cloth-sim-receipt/1",
                "scenario": "Tina top: G1 rest -> 121-frame wardrobe-fit clip, baseline body/head colliders, gravity off (contact-only live cloth)",
                "simulated": true,
                "auto_capture_frames": labels.len(),
                "measured_frames": measured_frames,
                "failed_frames": failed.len(),
                "worst_signed_clearance_mm": worst_signed,
                "minimum_area_ratio": min_ratio,
                "maximum_area_ratio": max_ratio,
                "minimum_normal_dot": min_dot,
                "flipped_triangles": flips,
                "head_overlap_pairs_total": pairs_h,
                "body_overlap_pairs_total": pairs_b,
                "max_edge_stretch_ratio": max_stretch,
                "contact_responses_total": total_contacts,
                "seconds": t.elapsed().as_secs_f64(),
                "config": config,
                "failed_labels": failed.iter().map(|f| f.0).collect::<Vec<_>>(),
            });
            std::fs::write(path, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
        }
    }

    /// Round 15: full 31,808-sample gate measured on the frames captured from
    /// the opt-in Player `persona_cloth_playback` scene (the source Player path
    /// is the foreplay-player sidecar, not this simulator).
    #[test]
    #[ignore = "requires the baseline capture and the Player playback capture directories"]
    fn garment_sim_player_playback_capture_gate() {
        let Some(root) = std::env::var_os("FOREPLAY_PERSONA_CLOTH_FRAME_DIR") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let Some(cap) = std::env::var_os("G15_PLAYBACK_CAPTURE_DIR") else {
            eprintln!("G15 playback capture gate skipped: G15_PLAYBACK_CAPTURE_DIR is not set");
            return;
        };
        let cap = std::path::PathBuf::from(cap);
        let mut labels: Vec<u32> = std::fs::read_dir(root.join("Baseline"))
            .unwrap()
            .filter_map(|e| {
                let n = e.ok()?.file_name().into_string().ok()?;
                n.strip_prefix("Player-")?
                    .strip_suffix(".meshdata")?
                    .parse()
                    .ok()
            })
            .collect();
        labels.sort_unstable();
        assert_eq!(labels.len(), 121);
        let sampling = crate::garment_contact::ContactSampling::VerticesCentroidsAndEdgeMidpoints;
        let t = std::time::Instant::now();
        let mut worst = f64::INFINITY;
        let mut min_ratio = f64::INFINITY;
        let mut max_ratio = 0.0_f64;
        let mut min_dot = f64::INFINITY;
        let mut flips = 0_usize;
        let mut head_pairs = 0_usize;
        let mut body_pairs = 0_usize;
        let mut top_changed = 0_usize;
        let mut non_top_same = 0_usize;
        let mut failed = Vec::new();
        for &label in &labels {
            let base = read_player_draws(
                &root
                    .join("Baseline")
                    .join(format!("Player-{label:04}.meshdata")),
            );
            let cand = read_player_draws(&cap.join(format!("Player-{label:04}.meshdata")));
            assert_eq!(cand[2].1, base[2].1, "top topology differs at {label}");
            for j in [0_usize, 1, 3] {
                assert_eq!(cand[j].0.len(), base[j].0.len());
                if cand[j].0 == base[j].0 && cand[j].1 == base[j].1 {
                    non_top_same += 1;
                }
            }
            if cand[2].0 != base[2].0 {
                top_changed += 1;
            }
            let classifier = match try_collider_from_draws(&base) {
                Ok((_, classifier)) => classifier,
                Err(crate::garment_contact::GarmentContactError::DegenerateWeldTriangle {
                    ..
                }) => {
                    let (_, classifier) =
                        try_collider_from_draws_shifted(&base, Vec3::new(-1.0e-7, 0.0, 0.0))
                            .expect("shifted weld classifier");
                    classifier
                }
                Err(error) => {
                    eprintln!("G15 GATE label {label}: classifier build failed: {error:?}");
                    failed.push((label, f64::NAN, 0.0, 0.0, 0, 0));
                    continue;
                }
            };
            let report = crate::garment_contact::measure_garment_contact(
                &cand[2].0,
                &cand[2].1,
                &base[0].0,
                &base[0].1,
                &base[1].0,
                &base[1].1,
                &classifier,
                sampling,
            )
            .unwrap();
            let shape =
                crate::garment_contact::compare_shape(&base[2].0, &cand[2].0, &cand[2].1).unwrap();
            worst = worst.min(report.worst_clearance_mm);
            min_ratio = min_ratio.min(shape.minimum_area_ratio);
            max_ratio = max_ratio.max(shape.maximum_area_ratio);
            min_dot = min_dot.min(shape.minimum_normal_dot);
            flips += shape.flipped;
            head_pairs += report.head_overlap_pairs;
            body_pairs += report.body_overlap_pairs;
            let ok = report.head_overlap_pairs == 0
                && report.body_overlap_pairs == 0
                && report.worst_clearance_mm >= 0.20
                && shape.flipped == 0
                && shape.minimum_area_ratio >= 0.80
                && shape.maximum_area_ratio <= 1.35;
            if !ok {
                failed.push((
                    label,
                    report.worst_clearance_mm,
                    shape.minimum_area_ratio,
                    shape.maximum_area_ratio,
                    shape.flipped,
                    report.body_overlap_pairs,
                ));
            }
        }
        eprintln!(
            "G15 PLAYBACK CAPTURE GATE: {}/121 pass; worst {worst:.3} mm ratio {min_ratio:.3}..{max_ratio:.3} dot {min_dot:.3} flips {flips} pairs {head_pairs}/{body_pairs}; top changed {top_changed}/121; non-top same {non_top_same}/363; {:.1}s",
            labels.len() - failed.len(),
            t.elapsed().as_secs_f64()
        );
        for f in &failed {
            eprintln!("  FAILED {f:?}");
        }
        assert!(failed.is_empty(), "playback capture gate failed");
        assert_eq!(flips, 0);
        assert_eq!(head_pairs, 0);
        assert_eq!(body_pairs, 0);
        assert_eq!(top_changed, 121);
        assert_eq!(non_top_same, 363);
        assert!(worst >= 0.20 && min_ratio >= 0.80 && max_ratio <= 1.35);
        if let Some(path) = std::env::var_os("G15_PLAYBACK_GATE_RECEIPT_OUT") {
            let receipt = serde_json::json!({
                "schema": "foreplay.persona.g15-player-cloth-playback-gate/1",
                "frames": labels.len(), "failed_frames": failed.len(),
                "worst_signed_clearance_mm": worst, "minimum_area_ratio": min_ratio, "maximum_area_ratio": max_ratio,
                "minimum_normal_dot": min_dot, "flipped": flips, "head_overlap_pairs": head_pairs, "body_overlap_pairs": body_pairs,
                "top_changed_frames": top_changed, "non_top_same": non_top_same, "seconds": t.elapsed().as_secs_f64()
            });
            std::fs::write(path, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
        }
    }
}
