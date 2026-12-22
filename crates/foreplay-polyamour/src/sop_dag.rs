// SPDX-License-Identifier: MPL-2.0
//! Procedural SOP DAG, 256-Bit Merkle Cache, Lazy Field Fusion, 16 SOP Nodes & `.fhda` Assets
//! (`foreplay-polyamour::sop_dag`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Attribution: Node-graph DAG, lazy field fusion, and `.fhda` schema patterns adapt
//! MIT/Apache-2.0 ideas from `Graphite` (generation-indexed DAG), `Blackjack` (procedural
//! geometry operators), `Stream` (paged CoW caching), and `Manifold` (watertight CSG/fracture).

use crate::geo_carry::{PrimSource, carry_detail, carry_from_prims, import_column, merge_geo};
use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoGroup, GeoPrimKind,
    GeoVdbAttachment, GroupDomain, PackedGeoKind, PackedGeoPayload,
};
use crate::geo_fingerprint::{GeoHashMemo, resident_bytes};
use crate::mesh::PolyFace;
use crate::ops::{BooleanOp, boolean_csg_geo};
use crate::primitives::{
    primitive_cone, primitive_cube, primitive_cylinder, primitive_grid, primitive_ico_sphere,
    primitive_plane, primitive_torus, primitive_uv_sphere,
};
use crate::qem_impostor_baker::QemQuadric;
use crate::rock_authoring::{assemble_rock_geometry, cook_rock_geometry};
use crate::semantic_tags::{TAG_FRACTURE_SEAM, TAG_SHARP_CREASE, TAG_UV_SEAM};
pub use crate::sop_topology_ops::{ConnectivityBy, PathCost};
use crate::sop_topology_ops::{apply_connectivity, shortest_path_geometry};
use crate::sop_trace::{CookOutcome, CookTrace, TraceClock};
use crate::sparse_sdf::{VdbCombineOp, convert_vdb, vdb_advect, vdb_combine, vdb_from_polygons};
use crate::wrangle_vm::{CompiledWrangle, WrangleEvalContext};
use bevy_math::{EulerRot, Mat4, Quat, Vec2, Vec3};
use foreplay_core::rock_forge::{
    FracturedRockPiece, RockArchetype, RockForgeConfig, RockForgeGenerator,
};
use foreplay_ir::rock_recipe::RockRecipe;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::num::NonZeroU32;
use std::sync::Arc;
use thiserror::Error;

/// Current `.fhda` asset serialization format version.
pub const FHDA_FORMAT_VERSION: u32 = 1;

/// Errors returned by SOP DAG construction, cooking, or `.fhda` serialization.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum SopError {
    #[error("SOP node {0:?} not found or stale generation")]
    NodeNotFound(SopNodeId),
    #[error("connecting {from:?} -> {to:?} would create a DAG cycle")]
    CycleDetected { from: SopNodeId, to: SopNodeId },
    #[error("missing required input port {port} on node {node:?}")]
    MissingInput { node: SopNodeId, port: usize },
    #[error("wrangle error on node {node:?}: {msg}")]
    Wrangle { node: SopNodeId, msg: String },
    #[error("rock_forge error: {0}")]
    RockForge(String),
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("invalid .fhda asset: {0}")]
    InvalidFhdaAsset(String),
    #[error("no display node configured in SOP DAG")]
    NoDisplayNode,
    #[error("modelling error on node {node:?}: {msg}")]
    Modeling { node: SopNodeId, msg: String },
}

/// Generational node handle preventing dangling references and stale edits.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct SopNodeId {
    pub index: u32,
    pub generation: NonZeroU32,
}

impl SopNodeId {
    pub const fn new(index: u32, generation: u32) -> Option<Self> {
        match NonZeroU32::new(generation) {
            Some(g) => Some(Self {
                index,
                generation: g,
            }),
            None => None,
        }
    }
}

/// Directed pin wire between two SOP nodes (`from_node:from_port -> to_node:to_port`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct SopPinEdge {
    pub from_node: SopNodeId,
    pub from_port: usize,
    pub to_node: SopNodeId,
    pub to_port: usize,
}

/// Per-node evaluation and viewport visibility flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SopNodeFlags {
    pub display: bool,
    pub template: bool,
    pub bypass: bool,
    pub lock: bool,
}

/// 256-bit deterministic Merkle hash (`4 × u64`) for `O(1)` SOP DAG caching.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct MerkleHash(pub [u64; 4]);

impl MerkleHash {
    pub const ZERO: Self = Self([0; 4]);

    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut s = [
            0xcbf29ce484222325u64,
            0x9e3779b97f4a7c15u64,
            0xbf58476d1ce4e5b9u64,
            0x94d049bb133111ebu64,
        ];
        for (i, &b) in bytes.iter().enumerate() {
            let lane = i & 3;
            s[lane] ^= (b as u64).wrapping_add((i as u64).wrapping_mul(0x517cc1b727220a95));
            s[lane] = s[lane].wrapping_mul(0x100000001b3).rotate_left(13);
            s[(lane + 1) & 3] ^= s[lane].rotate_right(7);
        }
        for round in 0..4 {
            s[round] ^= s[(round + 1) & 3].rotate_left(17);
            s[round] = s[round].wrapping_mul(0xbf58476d1ce4e5b9);
        }
        Self(s)
    }

    pub fn combine(&self, other: &Self) -> Self {
        let mut buf = [0u8; 64];
        for (i, &w) in self.0.iter().chain(other.0.iter()).enumerate() {
            buf[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        Self::from_bytes(&buf)
    }
}

/// Default [`SopCache`] byte limit (1 GiB).
pub const SOP_CACHE_DEFAULT_BYTE_LIMIT: usize = 1 << 30;

#[derive(Clone, Debug)]
struct SopCacheEntry {
    geo: Arc<GeoDetail>,
    bytes: usize,
    last_used: u64,
}

/// Cook cache keyed by 256-bit [`MerkleHash`], bounded in bytes with least-recently-used
/// eviction.
///
/// Sizes count data shared between entries in full, so real memory use stays at or below
/// [`Self::bytes`]. During one cook, results made or used by that cook are not evicted (each node
/// still runs once), so the limit can be exceeded until the cook returns.
///
/// The cache also remembers the content hash of input geometries by `Arc`, holding a `Weak` to
/// each. `Arc::get_mut` on a geometry that has been cooked therefore returns `None`; edit it
/// with `Arc::make_mut`, which the cache sees as a new geometry.
#[derive(Clone, Debug)]
pub struct SopCache {
    entries: BTreeMap<MerkleHash, SopCacheEntry>,
    /// Entries by last use, oldest first.
    by_age: BTreeMap<u64, MerkleHash>,
    clock: u64,
    bytes: usize,
    byte_limit: usize,
    /// While cooking: entries used at or after this time are kept.
    cook_start: Option<u64>,
    geo_hashes: GeoHashMemo,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Bevels cooked last, newest first, by cook key of their input: when only the width
    /// changes, the next cook starts from here.
    bevels: Vec<(MerkleHash, crate::bevel::BevelMemo)>,
    /// Bevels that were cooked from an entry of `bevels`.
    pub bevel_reuses: u64,
}

impl Default for SopCache {
    fn default() -> Self {
        Self::with_byte_limit(SOP_CACHE_DEFAULT_BYTE_LIMIT)
    }
}

impl SopCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_byte_limit(byte_limit: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            by_age: BTreeMap::new(),
            clock: 0,
            bytes: 0,
            byte_limit,
            cook_start: None,
            geo_hashes: GeoHashMemo::default(),
            hits: 0,
            misses: 0,
            evictions: 0,
            bevels: Vec::new(),
            bevel_reuses: 0,
        }
    }

    pub fn set_byte_limit(&mut self, byte_limit: usize) {
        self.byte_limit = byte_limit;
        self.enforce_limit();
    }

    pub fn byte_limit(&self) -> usize {
        self.byte_limit
    }

    /// Size of the stored results, counting shared data once per entry.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether a result is cached, without counting as a use for eviction.
    pub fn contains(&self, hash: &MerkleHash) -> bool {
        self.entries.contains_key(hash)
    }

    /// Content hash of `geo`, remembered while it lives.
    pub(crate) fn geo_hash(&mut self, geo: &Arc<GeoDetail>) -> MerkleHash {
        self.geo_hashes.hash(geo)
    }

    /// Uses `hash` for `geo`. It must identify the contents among all this cache sees.
    pub(crate) fn remember_hash(&mut self, geo: &Arc<GeoDetail>, hash: MerkleHash) {
        self.geo_hashes.remember(geo, hash);
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&mut self, hash: &MerkleHash) -> Option<Arc<GeoDetail>> {
        let Some(entry) = self.entries.get_mut(hash) else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        self.by_age.remove(&entry.last_used);
        self.clock += 1;
        entry.last_used = self.clock;
        self.by_age.insert(self.clock, *hash);
        Some(Arc::clone(&entry.geo))
    }

    /// Stores `geo`. A result larger than the whole limit is not kept past the current cook.
    pub fn insert(&mut self, hash: MerkleHash, geo: Arc<GeoDetail>) {
        self.remove(&hash);
        self.clock += 1;
        let bytes = resident_bytes(&geo);
        self.bytes += bytes;
        self.by_age.insert(self.clock, hash);
        self.entries.insert(
            hash,
            SopCacheEntry {
                geo,
                bytes,
                last_used: self.clock,
            },
        );
        self.enforce_limit();
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.by_age.clear();
        self.bytes = 0;
        self.geo_hashes.clear();
        self.bevels.clear();
    }

    fn remove(&mut self, hash: &MerkleHash) {
        if let Some(old) = self.entries.remove(hash) {
            self.by_age.remove(&old.last_used);
            self.bytes -= old.bytes;
        }
    }

    fn enforce_limit(&mut self) {
        while self.bytes > self.byte_limit {
            let Some((&age, &hash)) = self.by_age.first_key_value() else {
                break;
            };
            if self.cook_start.is_some_and(|start| age >= start) {
                break;
            }
            self.remove(&hash);
            self.evictions += 1;
        }
    }

    /// Same result as [`crate::bevel::bevel`]; `input` is the cook key of `src`.
    fn bevel(
        &mut self,
        input: MerkleHash,
        src: &GeoDetail,
        params: &crate::bevel::BevelParams,
    ) -> Result<(GeoDetail, crate::topo_delta::TopoDelta), crate::bevel::BevelError> {
        /// Two bevel nodes may be dragged in turn; more would only hold memory.
        const KEEP: usize = 2;
        let known = self
            .bevels
            .iter()
            .position(|(k, m)| *k == input && m.fits(params));
        let mut memo = match known {
            Some(i) => {
                self.bevel_reuses += 1;
                self.bevels.remove(i).1
            }
            None => crate::bevel::BevelMemo::new(src, params)?,
        };
        let out = memo.cook(src, params);
        if out
            .as_ref()
            .is_ok_and(|o| resident_bytes(&o.0) <= self.byte_limit / 4)
        {
            self.bevels.insert(0, (input, memo));
            self.bevels.truncate(KEEP);
        }
        out.map(|o| (o.0, o.1))
    }

    fn begin_cook(&mut self) {
        self.cook_start = Some(self.clock + 1);
    }

    fn end_cook(&mut self) {
        self.cook_start = None;
        self.enforce_limit();
    }
}

/// Supported primitive topologies for [`SopOp::PrimitiveGen`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SopPrimitiveKind {
    Cube,
    Sphere,
    IcoSphere,
    Grid,
    Cylinder,
    Cone,
    Torus,
    Plane,
    Line,
}

/// Copy mode for [`SopOp::CopyToPoints`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CopyToPointsMode {
    Realized,
    Packed(PackedGeoKind),
}

/// Built-in procedural SOP node operations (16 operators, zero stubs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SopOp {
    /// External geometry injection (e.g. `.fhda` input port).
    InputPort { port_index: usize },
    /// 1. Primitive geometry generator.
    PrimitiveGen {
        kind: SopPrimitiveKind,
        size: [f32; 3],
        segments: u32,
        rings: u32,
    },
    /// 2. Multi-input geometry merge.
    Merge,
    /// 3. Affine TRS transform (updates `@P`, transforms `@N` by inverse-transpose).
    Transform {
        translate: [f32; 3],
        rotate_deg: [f32; 3],
        scale: [f32; 3],
    },
    /// 4. Exact solid boolean ([`crate::ops::boolean_csg_geo`]).
    BooleanCsg { op: BooleanOp },
    /// 5. Stratified/Poisson surface scatter with optional viability mask attribute.
    Scatter {
        count: usize,
        min_radius: f32,
        seed: u64,
        viability_attr: Option<String>,
        min_viability: f32,
    },
    /// 6. Copy input 0 geometry onto input 1 template points (`Packed` or `Realized`).
    CopyToPoints {
        mode: CopyToPointsMode,
        align_to_normal: bool,
    },
    /// 7. Converts polygon geometry into a sparse VDB narrow-band SDF primitive.
    VdbFromPolygons {
        voxel_size: f32,
        half_band_voxels: f32,
        name: String,
    },
    /// 8. Sparse VDB boolean combine (`Union`, `Intersect`, `Subtract`).
    VdbCombine { op: VdbCombineOp },
    /// 9. Divergence-free curl-noise VDB advection preserving sharp strata/fracture edges.
    VdbAdvect {
        curl_scale: f32,
        freq: f32,
        dt: f32,
        sharp_preserve: f32,
    },
    /// 10. Surface Nets conversion from VDB back to polygon [`GeoDetail`] with attribute transfer.
    ConvertVdb { transfer_attrs: bool },
    /// 11. 3D clipped Voronoi shatter assigning `@fracture_piece_id` and interior cap material.
    VoronoiFracture {
        cell_count: usize,
        seed: u64,
        interior_material_id: u32,
        explode_offset: f32,
    },
    /// 12. Bridges `foreplay_core::rock_forge::RockForgeGenerator` emitting full geological attributes.
    RockForgeSop {
        archetype: RockArchetype,
        radius_m: f32,
        height_m: f32,
        subdivisions: u8,
        seed: u64,
        fractured: bool,
    },
    /// Cook a versioned RockForge recipe with authored formation, wear, and finish.
    RockRecipeSop { recipe: RockRecipe },
    /// 13. Executes VEX-inspired `WrangleVM` expression on `domain`.
    AttrWrangle { domain: AttrDomain, code: String },
    /// 14. Attribute transfer from input 1 onto input 0: inverse distance on points, closest
    /// surface on the other classes.
    AttrTransfer {
        domain: AttrDomain,
        attrs: Vec<String>,
        radius: f32,
        max_samples: usize,
    },
    /// 15. Hoppe attribute-aware quadric simplification preserving creases & mineral borders.
    PolyReduceAttr {
        target_ratio: f32,
        attr_weight: f32,
        crease_lock_weight: f32,
    },
    /// 16. UVs in one call: seams, flatten and layout (`uv_chain::auto_uv`). `scale` and
    /// `padding` only act in `AutoUvMode::PerFaceCells`; the chart mode takes texels instead.
    AutoUv {
        scale: f32,
        padding: f32,
        #[serde(default)]
        mode: crate::uv_chain::AutoUvMode,
    },
    /// Connected-piece classes (`I32` on points or prims, numbered by lowest element index)
    /// plus a `<class_attr>_count` detail; `use_uv_islands` splits prims along UV seams.
    Connectivity {
        class_attr: String,
        by: ConnectivityBy,
        use_uv_islands: bool,
    },
    /// Lowest-cost edge path between two input points, output as a polyline whose points carry
    /// `source_point` and `path_cost`; `path_status` detail is non-zero when no path exists.
    FindShortestPath {
        start_point: u32,
        end_point: u32,
        cost: PathCost,
    },
    /// T01. Edge / corner bevel with chamfer or round profiles (`sop_modeling::poly_bevel`).
    PolyBevel(crate::sop_modeling::PolyBevelParams),
    /// T02. Face extrusion with inset, twist, taper and divisions (`sop_modeling::poly_extrude`).
    PolyExtrude(crate::sop_modeling::PolyExtrudeParams),
    /// T11. Bridges two open boundary loops (`sop_modeling::poly_bridge`).
    PolyBridge(crate::sop_modeling::PolyBridgeParams),
    /// T11. Caps open boundary loops (`sop_modeling::poly_fill`).
    PolyFill(crate::sop_modeling::PolyFillParams),
    /// T17. Catmull-Clark / bilinear subdivision with semi-sharp creases (`sop_modeling::subdivide`).
    Subdivide(crate::sop_modeling::SubdivideParams),
    /// Isotropic / adaptive / quad-dominant remesh with feature preservation and
    /// attribute + group transfer (see [`crate::remesh`]).
    Remesh { spec: crate::remesh::RemeshSpec },
    /// Sparse SDF morphology (offset / dilate / erode / open / close / smooth / resample) on
    /// every VDB primitive of input 0 (see [`crate::sdf_morph`]).
    SdfMorph {
        spec: crate::sdf_morph::SdfMorphSpec,
    },
    /// Error-bounded adaptive SDF → polygon conversion of the first VDB of input 0
    /// (see [`crate::vdb_mesh`]).
    ConvertVdbAdaptive {
        policy: crate::vdb_mesh::MeshingPolicy,
    },
    /// RBD material fracture asset ([`crate::fracture_asset::FractureSet`]): material-shaped
    /// Voronoi shatter with stable piece ids, interior material/UVs and mass ledger.
    /// Outputs the far (baked) level; `fracture_piece_id` indexes the sorted piece list.
    /// With `recipe.levels` or `recipe.clusters` also `fracture_parent_id` and `cluster_id`.
    RbdMaterialFracture {
        recipe: Box<crate::fracture_asset::FractureRecipe>,
    },
    /// T10. Arc-length / curvature-adaptive curve resampling (`section_loom::resample`).
    Resample(crate::section_loom::ResampleParams),
    /// T10. Sweep sections along spine curves with rotation-minimising frames
    /// (`section_loom::sweep`); input 1 supplies profiles for `SectionShape::Input`.
    Sweep(crate::section_loom::SweepParams),
    /// T10. Skin a surface through ordered curves (`section_loom::loft`).
    Loft(crate::section_loom::LoftParams),
    /// T11. Edge-loop insertion across a quad ring (`sop_cut::loop_cut`).
    LoopCut(crate::sop_cut::LoopCutParams),
    /// T11. Plane knife with side groups (`sop_cut::knife`).
    Knife(crate::sop_cut::KnifeParams),
    /// T28. Curves walked over a surface along a field (`surface_walk::surface_walk`);
    /// input 1 optionally supplies seed points.
    SurfaceWalk(crate::surface_walk::SurfaceWalkParams),
    /// T31. Time-indexed curve keys sampled at a time (`curve_animate::curve_animate`).
    CurveAnimate(crate::curve_animate::CurveAnimateParams),
    /// T23. Weighted blend of input 0 (base) toward inputs 1.. (targets) on validated point
    /// correspondence (point numbers or an id attribute); see [`crate::sop_blend`].
    BlendShapes(crate::sop_blend::BlendShapesParams),
    /// T23. Blend along the sequence of inputs 0..N at a fractional position; integer
    /// positions reproduce an input exactly (see [`crate::sop_blend`]).
    SequenceBlend(crate::sop_blend::SequenceBlendParams),
    /// Closed mesh to convex hull parts within a concavity limit
    /// ([`crate::convex_decompose::convex_decompose_geo`]); `hull_id` per primitive.
    ConvexDecompose(crate::convex_decompose::DecomposeParams),
    /// Edge bevel with quad corner grids, collision stops and hardened normals ([`crate::bevel`]).
    Bevel(crate::bevel::BevelParams),
    /// Face or open-edge extrude with a safe or merging inset, and roofs ([`crate::extrude`]).
    Extrude(crate::extrude::ExtrudeParams),
    /// Finds UV seams and writes them as an edge group (`uv_chain::auto_seam`).
    AutoSeam(crate::uv_chain::AutoSeamNode),
    /// Flattens the charts between the seams into `uv0`, in metres (`uv_chain::uv_flatten`).
    UvFlatten(crate::uv_chain::UvFlattenNode),
    /// Packs the charts of `uv0` onto texture maps (`uv_chain::uv_layout`).
    UvLayout(crate::uv_chain::UvLayoutNode),
    /// Corner normals with a cusp angle, weights and hard edges (`sop_normals::corner_normals`).
    CornerNormals(crate::sop_normals::CornerNormalsParams),
    /// Combines an attribute into another element class (`sop_attr_ops::promote`).
    AttrPromote(crate::sop_attr_ops::PromoteParams),
    /// Transfers attributes and groups of every class from the closest surface of input 1
    /// (`sop_attr_ops::surface_transfer`).
    SurfaceTransfer(crate::sop_attr_ops::SurfaceTransferParams),
    /// Converts, borders, grows or shrinks a group (`sop_attr_ops::convert_group`).
    GroupConvert(crate::sop_attr_ops::GroupConvertParams),
    /// Welds close points (`sop_cleanup::fuse`).
    Fuse(crate::sop_cleanup::FuseParams),
    /// Removes defects and orients faces (`sop_cleanup::clean`).
    Clean(crate::sop_cleanup::CleanParams),
    /// Area, volume, centroid and border length (`sop_cleanup::measure`).
    Measure(crate::sop_cleanup::MeasureParams),
    /// Fits and aligns to a box or to input 1 (`sop_match_size::fit_align`).
    FitAlign(crate::sop_match_size::FitAlignParams),
    /// Undoes a fit (`sop_match_size::restore_fit`).
    RestoreFit(crate::sop_match_size::RestoreFitParams),
    /// Copies variants of input 0 to the points of input 1 with full instance attributes
    /// (`sop_instance_copy::instance_copy`).
    InstanceCopy(crate::sop_instance_copy::InstanceCopyParams),
    /// Size-aware scatter with relaxation and orientation; input 1 supplies obstacles
    /// (`scatter::scatter_align`).
    ScatterAlign(crate::scatter::ScatterAlignParams),
    /// Runs a sub-graph per piece, per element or a number of times, with feedback, per-piece
    /// caching and stable merge order (see [`crate::sop_foreach`]).
    ForEach(Box<crate::sop_foreach::ForEachParams>),
    /// Footprint polygons to whole buildings: walls with cut openings, floors, trims and roof
    /// ([`crate::building_shell`]).
    BuildingShell(Box<crate::building_shell::BuildingShellParams>),
    /// Exact solid boolean with shatter, contact graph and a choice of solver
    /// ([`crate::solid_boolean`]).
    SolidBoolean(crate::solid_boolean::SolidBooleanParams),
}

/// Node record inside [`SopDag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SopNode {
    pub id: SopNodeId,
    pub name: String,
    pub op: SopOp,
    pub flags: SopNodeFlags,
    #[serde(with = "crate::geo_detail::serde_arc::opt")]
    pub locked_geo: Option<Arc<GeoDetail>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SopSlot {
    generation: NonZeroU32,
    node: Option<SopNode>,
}

/// Telemetry returned by [`SopDag::cook_node_with_report`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookReport {
    pub cooked_nodes: usize,
    pub cache_hits: usize,
    pub fused_chains: usize,
    pub fused_nodes: usize,
    pub output_hash: Option<MerkleHash>,
    /// Per-node events, present only when the cook was started with tracing
    /// ([`SopDag::cook_node_with_trace`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<CookTrace>,
    /// Topology deltas of the nodes that actually cooked in this call (cache hits and locked
    /// nodes report nothing), in cook order. Only operators whose manifest sets
    /// `emits_topo_delta` contribute; every other node implies the identity delta.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub topo_deltas: Vec<(SopNodeId, crate::topo_delta::TopoDelta)>,
    /// What each `ForEach` node that cooked in this call did, per iteration.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loops: Vec<(SopNodeId, crate::sop_foreach::LoopReport)>,
}

/// Generation-indexed acyclic procedural geometry graph.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SopDag {
    slots: Vec<SopSlot>,
    edges: Vec<SopPinEdge>,
    display_node: Option<SopNodeId>,
    template_node: Option<SopNodeId>,
}

fn hash_serialized(value: &impl Serialize) -> Result<MerkleHash, SopError> {
    let bytes =
        serde_json::to_vec(value).map_err(|err| SopError::Serialization(err.to_string()))?;
    Ok(MerkleHash::from_bytes(&bytes))
}

/// Hash of a node's own settings. JSON writes NaN and both infinities as `null`, so settings
/// containing a `null` also hash their debug text, which tells them apart.
fn hash_node_settings(node: &SopNode) -> Result<MerkleHash, SopError> {
    let settings = (&node.op, node.flags.bypass, node.flags.lock);
    let bytes =
        serde_json::to_vec(&settings).map_err(|err| SopError::Serialization(err.to_string()))?;
    let hash = MerkleHash::from_bytes(&bytes);
    Ok(if bytes.windows(4).any(|w| w == b"null") {
        hash.combine(&MerkleHash::from_bytes(format!("{settings:?}").as_bytes()))
    } else {
        hash
    })
}

fn hash_wrangle_context(ctx: &WrangleEvalContext) -> Result<MerkleHash, SopError> {
    let params: Vec<_> = ctx
        .params
        .iter()
        .map(|(name, value)| (name, value.to_bits()))
        .collect();
    hash_serialized(&(ctx.time.to_bits(), ctx.seed, params))
}

impl SopDag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn node_count(&self) -> usize {
        self.slots.iter().filter(|s| s.node.is_some()).count()
    }

    pub fn edges(&self) -> &[SopPinEdge] {
        &self.edges
    }

    pub fn display_node(&self) -> Option<SopNodeId> {
        self.display_node
    }

    pub fn add_node(&mut self, name: impl Into<String>, op: SopOp) -> SopNodeId {
        let name = name.into();
        if let Some((idx, slot)) = self
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.node.is_none())
        {
            let id = SopNodeId {
                index: idx as u32,
                generation: slot.generation,
            };
            let is_first = self.display_node.is_none();
            slot.node = Some(SopNode {
                id,
                name,
                op,
                flags: SopNodeFlags {
                    display: is_first,
                    ..Default::default()
                },
                locked_geo: None,
            });
            if is_first {
                self.display_node = Some(id);
            }
            return id;
        }

        let idx = self.slots.len() as u32;
        let gen_nz = NonZeroU32::new(1).expect("1 is nonzero");
        let id = SopNodeId {
            index: idx,
            generation: gen_nz,
        };
        let is_first = self.display_node.is_none();
        self.slots.push(SopSlot {
            generation: gen_nz,
            node: Some(SopNode {
                id,
                name,
                op,
                flags: SopNodeFlags {
                    display: is_first,
                    ..Default::default()
                },
                locked_geo: None,
            }),
        });
        if is_first {
            self.display_node = Some(id);
        }
        id
    }

    pub fn get_node(&self, id: SopNodeId) -> Option<&SopNode> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.node.as_ref()
    }

    pub fn get_node_mut(&mut self, id: SopNodeId) -> Option<&mut SopNode> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.node.as_mut()
    }

    pub fn remove_node(&mut self, id: SopNodeId) -> Result<(), SopError> {
        let slot = self
            .slots
            .get_mut(id.index as usize)
            .ok_or(SopError::NodeNotFound(id))?;
        if slot.generation != id.generation || slot.node.is_none() {
            return Err(SopError::NodeNotFound(id));
        }
        slot.node = None;
        let next_gen = slot.generation.get().saturating_add(1).max(1);
        slot.generation = NonZeroU32::new(next_gen).expect("nonzero");
        self.edges.retain(|e| e.from_node != id && e.to_node != id);
        if self.display_node == Some(id) {
            self.display_node = None;
        }
        if self.template_node == Some(id) {
            self.template_node = None;
        }
        Ok(())
    }

    pub fn set_display_node(&mut self, id: SopNodeId) -> Result<(), SopError> {
        if self.get_node(id).is_none() {
            return Err(SopError::NodeNotFound(id));
        }
        for slot in &mut self.slots {
            if let Some(ref mut n) = slot.node {
                n.flags.display = n.id == id;
            }
        }
        self.display_node = Some(id);
        Ok(())
    }

    pub fn set_bypass(&mut self, id: SopNodeId, bypass: bool) -> Result<(), SopError> {
        let n = self.get_node_mut(id).ok_or(SopError::NodeNotFound(id))?;
        n.flags.bypass = bypass;
        Ok(())
    }

    pub fn set_lock(
        &mut self,
        id: SopNodeId,
        lock: bool,
        snapshot: Option<Arc<GeoDetail>>,
    ) -> Result<(), SopError> {
        let n = self.get_node_mut(id).ok_or(SopError::NodeNotFound(id))?;
        n.flags.lock = lock;
        if lock && snapshot.is_some() {
            n.locked_geo = snapshot;
        } else if !lock {
            n.locked_geo = None;
        }
        Ok(())
    }

    /// Connects `from_node:from_port -> to_node:to_port`, enforcing zero reference cycles.
    pub fn connect(
        &mut self,
        from_node: SopNodeId,
        from_port: usize,
        to_node: SopNodeId,
        to_port: usize,
    ) -> Result<(), SopError> {
        if self.get_node(from_node).is_none() {
            return Err(SopError::NodeNotFound(from_node));
        }
        if self.get_node(to_node).is_none() {
            return Err(SopError::NodeNotFound(to_node));
        }
        if from_node == to_node || self.is_reachable(to_node, from_node) {
            return Err(SopError::CycleDetected {
                from: from_node,
                to: to_node,
            });
        }
        // Replace existing wire into `(to_node, to_port)` unless `Merge` (multi-wire on port 0)
        let is_merge = matches!(self.get_node(to_node).map(|n| &n.op), Some(SopOp::Merge));
        if !is_merge {
            self.edges
                .retain(|e| !(e.to_node == to_node && e.to_port == to_port));
        }
        self.edges.push(SopPinEdge {
            from_node,
            from_port,
            to_node,
            to_port,
        });
        Ok(())
    }

    fn is_reachable(&self, start: SopNodeId, target: SopNodeId) -> bool {
        let mut stack = vec![start];
        let mut visited = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if cur == target {
                return true;
            }
            if !visited.insert(cur) {
                continue;
            }
            for e in &self.edges {
                if e.from_node == cur {
                    stack.push(e.to_node);
                }
            }
        }
        false
    }

    /// Wires into `node` as `(input index, source)`, sorted by index.
    ///
    /// The index is the port number for operators with fixed ports; wires beyond the last port
    /// are ignored. `Merge` and `SequenceBlend` take a list, so theirs is the position in port
    /// (then wire) order. `BlendShapes` pairs target `i` with weight `i - 1`, so an unwired
    /// target below a wired one reads the base (no change) instead of shifting the weights.
    fn bound_inputs(&self, node: SopNodeId) -> Vec<(usize, SopNodeId)> {
        let mut wires: Vec<(usize, SopNodeId)> = self
            .edges
            .iter()
            .filter(|e| e.to_node == node)
            .map(|e| (e.to_port, e.from_node))
            .collect();
        wires.sort_by_key(|w| w.0);
        let Some(n) = self.get_node(node) else {
            return wires;
        };
        match (n.op.max_inputs(), &n.op) {
            // A bypassed node passes port 0 on, whatever its operator accepts.
            (Some(max), _) => wires.retain(|w| n.flags.bypass || w.0 < max),
            (None, SopOp::BlendShapes(p)) => {
                if let Some(&(0, base)) = wires.first() {
                    let mut full: Vec<SopNodeId> = Vec::with_capacity(wires.len());
                    for &(port, from) in &wires {
                        // Targets past the last weight weigh 0; their gaps do not matter.
                        while full.len() < port.min(p.weights.len() + 1) {
                            full.push(base);
                        }
                        full.push(from);
                    }
                    wires = full.into_iter().enumerate().collect();
                }
            }
            (None, SopOp::SequenceBlend(_)) if wires.first().is_some_and(|w| w.0 > 0) => {}
            (None, _) => {
                for (i, w) in wires.iter_mut().enumerate() {
                    w.0 = i;
                }
            }
        }
        wires
    }

    /// Sources feeding `node`, in input order (see [`Self::bound_inputs`]).
    pub(crate) fn upstream_inputs(&self, node: SopNodeId) -> Vec<SopNodeId> {
        self.bound_inputs(node).into_iter().map(|w| w.1).collect()
    }

    /// Fails if any node needed for `node` lacks a required input, sources first.
    ///
    /// Runs before the cache is read: cache keys do not include port numbers, so a wire moved
    /// to the wrong port would otherwise be answered with the old result.
    fn check_wiring(
        &self,
        node: SopNodeId,
        visited: &mut BTreeSet<SopNodeId>,
    ) -> Result<(), SopError> {
        if !visited.insert(node) {
            return Ok(());
        }
        let n = self.get_node(node).ok_or(SopError::NodeNotFound(node))?;
        if n.flags.lock && n.locked_geo.is_some() {
            return Ok(());
        }
        let bound = self.bound_inputs(node);
        for &(_, up) in &bound {
            self.check_wiring(up, visited)?;
        }
        let required = n.op.required_inputs();
        let required = match n.flags.bypass {
            false => required,
            // An unwired bypassed node is empty, but input 1 never stands in for input 0.
            true => required.min(usize::from(!bound.is_empty())),
        };
        match (0..required).find(|port| !bound.iter().any(|w| w.0 == *port)) {
            Some(port) => Err(SopError::MissingInput { node, port }),
            None => Ok(()),
        }
    }

    fn downstream_count(&self, node: SopNodeId) -> usize {
        self.edges.iter().filter(|e| e.from_node == node).count()
    }

    /// Computes the node hash for the given inputs at the default wrangle context.
    pub fn node_merkle_hash(
        &self,
        node: SopNodeId,
        external_inputs: &[Arc<GeoDetail>],
    ) -> Result<MerkleHash, SopError> {
        self.node_merkle_hash_with_ctx(node, external_inputs, &WrangleEvalContext::default())
    }

    /// Computes the node hash (its cache key) for the given inputs and wrangle context.
    pub fn node_merkle_hash_with_ctx(
        &self,
        node: SopNodeId,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
    ) -> Result<MerkleHash, SopError> {
        self.collect_cook_hashes(
            node,
            external_inputs,
            hash_wrangle_context(ctx)?,
            &mut GeoHashMemo::default(),
            &mut BTreeMap::new(),
        )
    }

    /// Same key as [`Self::node_merkle_hash_with_ctx`], reusing the input hashes `cache` knows.
    pub(crate) fn node_cache_key(
        &self,
        node: SopNodeId,
        cache: &mut SopCache,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
    ) -> Result<MerkleHash, SopError> {
        self.collect_cook_hashes(
            node,
            external_inputs,
            hash_wrangle_context(ctx)?,
            &mut cache.geo_hashes,
            &mut BTreeMap::new(),
        )
    }

    fn collect_cook_hashes(
        &self,
        id: SopNodeId,
        external_inputs: &[Arc<GeoDetail>],
        wrangle_context: MerkleHash,
        geo_hashes: &mut GeoHashMemo,
        hashes: &mut BTreeMap<SopNodeId, MerkleHash>,
    ) -> Result<MerkleHash, SopError> {
        if let Some(&hash) = hashes.get(&id) {
            return Ok(hash);
        }

        let node = self.get_node(id).ok_or(SopError::NodeNotFound(id))?;
        let mut hash = hash_node_settings(node)?;
        if let Some(locked) = node.locked_geo.as_ref().filter(|_| node.flags.lock) {
            hash = hash.combine(&geo_hashes.hash(locked));
        } else {
            if !node.flags.bypass {
                match &node.op {
                    SopOp::InputPort { port_index } => {
                        if let Some(source) = external_inputs.get(*port_index) {
                            hash = hash.combine(&geo_hashes.hash(source));
                        }
                    }
                    SopOp::AttrWrangle { .. } => hash = hash.combine(&wrangle_context),
                    SopOp::ForEach(p) if p.uses_wrangle() => {
                        hash = hash.combine(&wrangle_context);
                    }
                    _ => {}
                }
            }
            // The port is part of the key: the same wire on another port is another cook.
            let mut wires: Vec<_> = self.edges.iter().filter(|e| e.to_node == id).collect();
            wires.sort_by_key(|e| e.to_port);
            for wire in wires {
                let input_hash = self.collect_cook_hashes(
                    wire.from_node,
                    external_inputs,
                    wrangle_context,
                    geo_hashes,
                    hashes,
                )?;
                let port = MerkleHash([wire.to_port as u64, wire.from_port as u64, 0, 0]);
                hash = hash.combine(&port).combine(&input_hash);
            }
        }

        hashes.insert(id, hash);
        Ok(hash)
    }

    /// Cooks the `display_node` (with caching & lazy field fusion) and returns the final geometry.
    pub fn cook(
        &self,
        cache: &mut SopCache,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
    ) -> Result<Arc<GeoDetail>, SopError> {
        let target = self.display_node.ok_or(SopError::NoDisplayNode)?;
        let (geo, _) = self.cook_node_with_report(target, cache, external_inputs, ctx)?;
        Ok(geo)
    }

    /// Cooks `target` returning both the geometry and [`CookReport`] telemetry.
    pub fn cook_node_with_report(
        &self,
        target: SopNodeId,
        cache: &mut SopCache,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
    ) -> Result<(Arc<GeoDetail>, CookReport), SopError> {
        let mut report = CookReport::default();
        let geo = self.cook_node_into_report(target, cache, external_inputs, ctx, &mut report)?;
        Ok((geo, report))
    }

    /// Cooks `target` accumulating into `report` (tracing is on when `report.trace` is `Some`).
    pub(crate) fn cook_node_into_report(
        &self,
        target: SopNodeId,
        cache: &mut SopCache,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
        report: &mut CookReport,
    ) -> Result<Arc<GeoDetail>, SopError> {
        self.check_wiring(target, &mut BTreeSet::new())?;
        let mut hashes = BTreeMap::new();
        let output_hash = self.collect_cook_hashes(
            target,
            external_inputs,
            hash_wrangle_context(ctx)?,
            &mut cache.geo_hashes,
            &mut hashes,
        )?;
        cache.begin_cook();
        let geo = self.eval_node(target, cache, external_inputs, ctx, &hashes, report);
        cache.end_cook();
        let geo = geo?;
        report.output_hash = Some(output_hash);
        Ok(geo)
    }

    /// Evaluates one node; when tracing, wraps [`Self::eval_node_inner`] in a trace frame.
    fn eval_node(
        &self,
        node_id: SopNodeId,
        cache: &mut SopCache,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
        hashes: &BTreeMap<SopNodeId, MerkleHash>,
        report: &mut CookReport,
    ) -> Result<Arc<GeoDetail>, SopError> {
        let Some(trace) = report.trace.as_mut() else {
            return self.eval_node_inner(node_id, cache, external_inputs, ctx, hashes, report);
        };
        trace.begin();
        let clock = TraceClock::now();
        let result = self.eval_node_inner(node_id, cache, external_inputs, ctx, hashes, report);
        let elapsed = clock.elapsed_ns();
        if let Some(trace) = report.trace.as_mut() {
            match (&result, self.get_node(node_id)) {
                (Ok(geo), Some(node)) => trace.end(
                    node_id,
                    &node.name,
                    node.op.kind_name(),
                    hashes.get(&node_id).copied().unwrap_or(MerkleHash([0; 4])),
                    elapsed,
                    geo,
                ),
                _ => trace.abort(),
            }
        }
        result
    }

    fn eval_node_inner(
        &self,
        node_id: SopNodeId,
        cache: &mut SopCache,
        external_inputs: &[Arc<GeoDetail>],
        ctx: &WrangleEvalContext,
        hashes: &BTreeMap<SopNodeId, MerkleHash>,
        report: &mut CookReport,
    ) -> Result<Arc<GeoDetail>, SopError> {
        let node = self
            .get_node(node_id)
            .ok_or(SopError::NodeNotFound(node_id))?;

        if node.flags.lock
            && let Some(ref locked) = node.locked_geo
        {
            report.cache_hits += 1;
            trace_mark(report, CookOutcome::Locked);
            return Ok(Arc::clone(locked));
        }

        let hash = hashes[&node_id];
        if let Some(cached) = cache.get(&hash) {
            report.cache_hits += 1;
            trace_mark(report, CookOutcome::CacheHit);
            return Ok(cached);
        }

        // Lazy field fusion check: collapse sequential pure element-wise wrangle/transform chain
        if let Some((base_node_opt, steps, domain)) = self.detect_fusible_chain(node_id)
            && steps.len() >= 2
        {
            let chain_len = steps.len();
            let mut geo = if let Some(base_id) = base_node_opt {
                (*self.eval_node(base_id, cache, external_inputs, ctx, hashes, report)?).clone()
            } else {
                GeoDetail::new()
            };
            run_fused_steps(&mut geo, &steps, domain, ctx)
                .map_err(|msg| SopError::Wrangle { node: node_id, msg })?;
            report.fused_chains += 1;
            report.fused_nodes += chain_len;
            report.cooked_nodes += 1;
            trace_mark(report, CookOutcome::Fused { chain_len });
            let arc = Arc::new(geo);
            cache.insert(hash, Arc::clone(&arc));
            return Ok(arc);
        }

        let mut inputs = CookInputs::default();
        for (port, up) in self.bound_inputs(node_id) {
            let geo = self.eval_node(up, cache, external_inputs, ctx, hashes, report)?;
            inputs.bind(port, geo);
        }

        if node.flags.bypass {
            let out = inputs
                .first()
                .cloned()
                .unwrap_or_else(|| Arc::new(GeoDetail::new()));
            trace_mark(report, CookOutcome::Bypassed);
            cache.insert(hash, Arc::clone(&out));
            return Ok(out);
        }

        let mut topo_delta = None;
        let mut result = if let SopOp::ForEach(p) = &node.op {
            // Loops keep their iterations in the same cache as the nodes.
            let (geo, done) =
                crate::sop_foreach::cook_foreach(node_id, p, &inputs.slots, ctx, cache)?;
            report.loops.push((node_id, done));
            geo
        } else if let (SopOp::Bevel(p), Some(src), Some(up)) =
            (&node.op, inputs.first(), self.first_input(node_id))
        {
            let (geo, delta) =
                cache
                    .bevel(hashes[&up], src, p)
                    .map_err(|e| SopError::Modeling {
                        node: node_id,
                        msg: format!("Bevel: {e}"),
                    })?;
            topo_delta = Some(delta);
            geo
        } else {
            eval_sop_op(
                node_id,
                &node.op,
                &inputs,
                external_inputs,
                ctx,
                &mut topo_delta,
            )?
        };
        // Whole-geometry data follows input 0 through operators that rebuild the elements.
        if let Some(first) = inputs.first() {
            carry_detail(&mut result, first);
        }
        let result = Arc::new(result);
        if let Some(delta) = topo_delta {
            report.topo_deltas.push((node_id, delta));
        }
        report.cooked_nodes += 1;
        trace_mark(report, CookOutcome::Cooked);
        cache.insert(hash, Arc::clone(&result));
        Ok(result)
    }

    /// Node whose output [`CookInputs::first`] holds.
    fn first_input(&self, node: SopNodeId) -> Option<SopNodeId> {
        let wires = self.bound_inputs(node);
        wires.iter().rev().find(|w| w.0 == 0).map(|w| w.1)
    }

    /// Detects a maximal linear chain ending at `tail_id` consisting solely of pure element-wise
    /// `AttrWrangle` (on matching `AttrDomain`) and unrotated `Transform` nodes (which act on the
    /// `Point` domain). Returns the node feeding the chain and the steps in cook order.
    fn detect_fusible_chain(
        &self,
        tail_id: SopNodeId,
    ) -> Option<(Option<SopNodeId>, Vec<FusedStep<'_>>, AttrDomain)> {
        let mut steps: Vec<FusedStep<'_>> = Vec::new();
        let mut cur_id = tail_id;
        let mut target_domain: Option<AttrDomain> = None;

        loop {
            let node = self.get_node(cur_id)?;
            if node.flags.bypass || node.flags.lock {
                break;
            }
            if cur_id != tail_id && self.downstream_count(cur_id) > 1 {
                break;
            }
            let (dom, step) = match &node.op {
                SopOp::AttrWrangle { domain, code } => {
                    let compiled = CompiledWrangle::compile(code, *domain).ok()?;
                    if !compiled.ir.is_pure_elementwise {
                        break;
                    }
                    (*domain, FusedStep::Wrangle(code))
                }
                SopOp::Transform {
                    translate,
                    rotate_deg,
                    scale,
                } if *rotate_deg == [0.0, 0.0, 0.0] => (
                    AttrDomain::Point,
                    FusedStep::Transform {
                        translate: *translate,
                        scale: *scale,
                    },
                ),
                _ => break,
            };
            if let Some(td) = target_domain {
                if td != dom {
                    break;
                }
            } else {
                target_domain = Some(dom);
            }
            steps.push(step);
            match self.upstream_inputs(cur_id).first() {
                Some(&up) => cur_id = up,
                None => {
                    steps.reverse();
                    return Some((None, steps, target_domain?));
                }
            }
        }

        // `cur_id` is the first node that did not join: the input of the chain.
        if steps.len() < 2 {
            return None;
        }
        steps.reverse();
        Some((Some(cur_id), steps, target_domain?))
    }
}

/// One node of a fused element-wise chain, holding its exact parameters.
enum FusedStep<'a> {
    Wrangle(&'a str),
    Transform {
        translate: [f32; 3],
        scale: [f32; 3],
    },
}

/// Runs a fused chain in place on one geometry: neighbouring wrangles compile to one program,
/// transforms run the same kernel as an unfused node (so results match bit for bit, normals
/// included).
fn run_fused_steps(
    geo: &mut GeoDetail,
    steps: &[FusedStep<'_>],
    domain: AttrDomain,
    ctx: &WrangleEvalContext,
) -> Result<(), String> {
    let mut i = 0;
    while i < steps.len() {
        let sources: Vec<&str> = steps[i..]
            .iter()
            .map_while(|s| match s {
                FusedStep::Wrangle(code) => Some(*code),
                FusedStep::Transform { .. } => None,
            })
            .collect();
        if let FusedStep::Transform { translate, scale } = &steps[i] {
            eval_transform(geo, *translate, [0.0; 3], *scale);
            i += 1;
        } else {
            CompiledWrangle::compile_fused(&sources, domain)
                .and_then(|c| c.execute(geo, ctx))
                .map_err(|e| e.to_string())?;
            i += sources.len();
        }
    }
    Ok(())
}

/// Cooked inputs of one node, addressed by port (see [`SopDag::bound_inputs`]).
#[derive(Default)]
struct CookInputs {
    slots: Vec<Option<Arc<GeoDetail>>>,
}

impl CookInputs {
    fn bind(&mut self, port: usize, geo: Arc<GeoDetail>) {
        if self.slots.len() <= port {
            self.slots.resize(port + 1, None);
        }
        self.slots[port] = Some(geo);
    }

    fn get(&self, port: usize) -> Option<&Arc<GeoDetail>> {
        self.slots.get(port)?.as_ref()
    }

    fn first(&self) -> Option<&Arc<GeoDetail>> {
        self.get(0)
    }

    fn iter(&self) -> impl Iterator<Item = &GeoDetail> {
        self.slots.iter().flatten().map(Arc::as_ref)
    }
}

fn trace_mark(report: &mut CookReport, outcome: CookOutcome) {
    if let Some(trace) = report.trace.as_mut() {
        trace.mark(outcome);
    }
}

// ============================================================================
// SOP Operator Execution (16 Full Operators)
// ============================================================================

fn eval_sop_op(
    node_id: SopNodeId,
    op: &SopOp,
    inputs: &CookInputs,
    external_inputs: &[Arc<GeoDetail>],
    ctx: &WrangleEvalContext,
    topo_delta: &mut Option<crate::topo_delta::TopoDelta>,
) -> Result<GeoDetail, SopError> {
    match op {
        SopOp::InputPort { port_index } => Ok(external_inputs
            .get(*port_index)
            .map(|a| (**a).clone())
            .unwrap_or_default()),
        SopOp::PrimitiveGen {
            kind,
            size,
            segments,
            rings,
        } => Ok(eval_primitive_gen(*kind, *size, *segments, *rings)),
        SopOp::Merge => Ok(eval_merge(&inputs.iter().collect::<Vec<_>>())),
        SopOp::Transform {
            translate,
            rotate_deg,
            scale,
        } => {
            let mut geo = inputs
                .first()
                .ok_or(SopError::MissingInput {
                    node: node_id,
                    port: 0,
                })?
                .as_ref()
                .clone();
            eval_transform(&mut geo, *translate, *rotate_deg, *scale);
            Ok(geo)
        }
        SopOp::BooleanCsg { op } => {
            let a = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let b = inputs.get(1).ok_or(SopError::MissingInput {
                node: node_id,
                port: 1,
            })?;
            boolean_csg_geo(a, b, *op).map_err(|e| SopError::Modeling {
                node: node_id,
                msg: format!("BooleanCsg: {e}"),
            })
        }
        SopOp::Scatter {
            count,
            min_radius,
            seed,
            viability_attr,
            min_viability,
        } => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            Ok(eval_scatter(
                src,
                *count,
                *min_radius,
                *seed,
                viability_attr.as_deref(),
                *min_viability,
            ))
        }
        SopOp::CopyToPoints {
            mode,
            align_to_normal,
        } => {
            let proto = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let pts = inputs.get(1).ok_or(SopError::MissingInput {
                node: node_id,
                port: 1,
            })?;
            Ok(eval_copy_to_points(proto, pts, *mode, *align_to_normal))
        }
        SopOp::VdbFromPolygons {
            voxel_size,
            half_band_voxels,
            name,
        } => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let tree = vdb_from_polygons(src, *voxel_size, *half_band_voxels);
            let mut out = GeoDetail::new();
            let att = Arc::new(GeoVdbAttachment {
                name: name.clone(),
                voxel_size: tree.voxel_size,
                narrow_band_half_width: tree.narrow_band_half_width,
                brick_count: tree.leaf_bricks.len(),
                tree,
            });
            out.add_vdb_primitive(att);
            Ok(out)
        }
        SopOp::VdbCombine { op } => {
            let a = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let b = inputs.get(1).ok_or(SopError::MissingInput {
                node: node_id,
                port: 1,
            })?;
            let va = a.vdb_volumes.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let vb = b.vdb_volumes.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 1,
            })?;
            let tree = vdb_combine(&va.tree, &vb.tree, *op);
            let mut out = GeoDetail::new();
            out.add_vdb_primitive(Arc::new(GeoVdbAttachment {
                name: va.name.clone(),
                voxel_size: tree.voxel_size,
                narrow_band_half_width: tree.narrow_band_half_width,
                brick_count: tree.leaf_bricks.len(),
                tree,
            }));
            Ok(out)
        }
        SopOp::VdbAdvect {
            curl_scale,
            freq,
            dt,
            sharp_preserve,
        } => {
            let a = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let mut out = (**a).clone();
            for vol_arc in &mut out.vdb_volumes {
                let vol = Arc::make_mut(vol_arc);
                vdb_advect(&mut vol.tree, *curl_scale, *freq, *dt, *sharp_preserve);
                vol.brick_count = vol.tree.leaf_bricks.len();
            }
            Ok(out)
        }
        SopOp::ConvertVdb { transfer_attrs } => {
            let a = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let ref_geo = if *transfer_attrs {
                inputs.get(1).map(|g| g.as_ref())
            } else {
                None
            };
            if let Some(vol) = a.vdb_volumes.first() {
                let mut out = convert_vdb(&vol.tree, ref_geo);
                // Text attributes were copied as ids of the reference's interner.
                if let Some(r) = ref_geo {
                    out.interner = r.interner.clone();
                }
                Ok(out)
            } else {
                Ok((**a).clone())
            }
        }
        SopOp::VoronoiFracture {
            cell_count,
            seed,
            interior_material_id,
            explode_offset,
        } => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let custom_sites = inputs.get(1).map(|g| g.as_ref());
            Ok(eval_voronoi_fracture(
                src,
                custom_sites,
                *cell_count,
                *seed,
                *interior_material_id,
                *explode_offset,
            ))
        }
        SopOp::RockForgeSop {
            archetype,
            radius_m,
            height_m,
            subdivisions,
            seed,
            fractured,
        } => eval_rock_forge_sop(
            *archetype,
            *radius_m,
            *height_m,
            *subdivisions,
            *seed,
            *fractured,
        ),
        SopOp::RockRecipeSop { recipe } => {
            cook_rock_geometry(recipe).map_err(|error| SopError::RockForge(error.to_string()))
        }
        SopOp::AttrWrangle { domain, code } => {
            let mut geo = inputs
                .first()
                .ok_or(SopError::MissingInput {
                    node: node_id,
                    port: 0,
                })?
                .as_ref()
                .clone();
            let compiled =
                CompiledWrangle::compile(code, *domain).map_err(|e| SopError::Wrangle {
                    node: node_id,
                    msg: e.to_string(),
                })?;
            compiled
                .execute(&mut geo, ctx)
                .map_err(|e| SopError::Wrangle {
                    node: node_id,
                    msg: e.to_string(),
                })?;
            Ok(geo)
        }
        SopOp::AttrTransfer {
            domain,
            attrs,
            radius,
            max_samples,
        } => {
            let mut dst = inputs
                .first()
                .ok_or(SopError::MissingInput {
                    node: node_id,
                    port: 0,
                })?
                .as_ref()
                .clone();
            let src = inputs.get(1).ok_or(SopError::MissingInput {
                node: node_id,
                port: 1,
            })?;
            crate::sop_attr_ops::attr_transfer(
                &mut dst,
                src,
                *domain,
                attrs,
                *radius,
                *max_samples,
            )
            .map_err(|e| SopError::Modeling {
                node: node_id,
                msg: format!("AttrTransfer: {e}"),
            })?;
            Ok(dst)
        }
        SopOp::PolyReduceAttr {
            target_ratio,
            attr_weight,
            crease_lock_weight,
        } => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            Ok(eval_poly_reduce_attr(
                src,
                *target_ratio,
                *attr_weight,
                *crease_lock_weight,
            ))
        }
        SopOp::AutoSeam(_) | SopOp::UvFlatten(_) | SopOp::UvLayout(_) => {
            use crate::uv_chain as uv;
            let mut geo = inputs
                .first()
                .ok_or(SopError::MissingInput {
                    node: node_id,
                    port: 0,
                })?
                .as_ref()
                .clone();
            match op {
                SopOp::AutoSeam(p) => uv::auto_seam(&mut geo, p),
                SopOp::UvFlatten(p) => uv::uv_flatten(&mut geo, p),
                SopOp::UvLayout(p) => uv::uv_layout(&mut geo, p),
                _ => unreachable!(),
            }
            .map_err(|e| SopError::Modeling {
                node: node_id,
                msg: e.to_string(),
            })?;
            Ok(geo)
        }
        SopOp::AutoUv {
            scale,
            padding,
            mode,
        } => {
            let mut geo = inputs
                .first()
                .ok_or(SopError::MissingInput {
                    node: node_id,
                    port: 0,
                })?
                .as_ref()
                .clone();
            match mode {
                crate::uv_chain::AutoUvMode::Charts(p) => {
                    crate::uv_chain::auto_uv(&mut geo, p).map_err(|e| SopError::Modeling {
                        node: node_id,
                        msg: e.to_string(),
                    })?;
                }
                crate::uv_chain::AutoUvMode::PerFaceCells => {
                    eval_auto_uv(&mut geo, *scale, *padding);
                }
            }
            Ok(geo)
        }
        SopOp::Connectivity {
            class_attr,
            by,
            use_uv_islands,
        } => {
            let mut geo = inputs
                .first()
                .ok_or(SopError::MissingInput {
                    node: node_id,
                    port: 0,
                })?
                .as_ref()
                .clone();
            apply_connectivity(&mut geo, class_attr, *by, *use_uv_islands);
            Ok(geo)
        }
        SopOp::FindShortestPath {
            start_point,
            end_point,
            cost,
        } => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            Ok(shortest_path_geometry(src, *start_point, *end_point, cost))
        }
        SopOp::PolyBevel(_)
        | SopOp::PolyExtrude(_)
        | SopOp::PolyBridge(_)
        | SopOp::PolyFill(_)
        | SopOp::Subdivide(_) => {
            use crate::sop_modeling as m;
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let result = match op {
                SopOp::PolyBevel(p) => m::poly_bevel(src, p),
                SopOp::PolyExtrude(p) => m::poly_extrude(src, p),
                SopOp::PolyBridge(p) => m::poly_bridge(src, p),
                SopOp::PolyFill(p) => m::poly_fill(src, p),
                SopOp::Subdivide(p) => m::subdivide(src, p),
                _ => unreachable!(),
            };
            let (geo, delta) = result.map_err(|msg| SopError::Modeling { node: node_id, msg })?;
            *topo_delta = Some(delta);
            Ok(geo)
        }
        SopOp::Remesh { spec } => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            Ok(crate::remesh::remesh_geo(src, spec).0)
        }
        SopOp::SdfMorph { spec } => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let mut out = (**src).clone();
            for vol_arc in &mut out.vdb_volumes {
                let vol = Arc::make_mut(vol_arc);
                let (tree, _report) = crate::sdf_morph::apply_sdf_op(&vol.tree, spec);
                vol.voxel_size = tree.voxel_size;
                vol.narrow_band_half_width = tree.narrow_band_half_width;
                vol.brick_count = tree.leaf_bricks.len();
                vol.tree = tree;
            }
            Ok(out)
        }
        SopOp::ConvertVdbAdaptive { policy } => {
            let a = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            match a.vdb_volumes.first() {
                Some(vol) => Ok(crate::vdb_mesh::convert_vdb_adaptive(&vol.tree, policy).0),
                None => Ok((**a).clone()),
            }
        }
        SopOp::RbdMaterialFracture { recipe } => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            if recipe.levels.is_empty() && recipe.clusters.is_none() {
                return Ok(crate::fracture_asset::FractureSet::build(src, recipe).far_baked());
            }
            crate::fracture_levels::FractureTree::build(src, recipe)
                .map(|tree| tree.baked())
                .map_err(|e| SopError::Modeling {
                    node: node_id,
                    msg: format!("RbdMaterialFracture: {e}"),
                })
        }
        SopOp::Resample(_)
        | SopOp::Sweep(_)
        | SopOp::Loft(_)
        | SopOp::SurfaceWalk(_)
        | SopOp::CurveAnimate(_) => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let second = inputs.get(1).map(|g| g.as_ref());
            let err = |msg: String| SopError::Modeling { node: node_id, msg };
            match op {
                SopOp::Resample(p) => Ok(crate::section_loom::resample(src, p)),
                SopOp::Sweep(p) => crate::section_loom::sweep(src, second, p).map_err(err),
                SopOp::Loft(p) => crate::section_loom::loft(src, p).map_err(err),
                SopOp::SurfaceWalk(p) => Ok(crate::surface_walk::surface_walk(src, second, p)),
                SopOp::CurveAnimate(p) => crate::curve_animate::curve_animate(src, p).map_err(err),
                _ => unreachable!(),
            }
        }
        SopOp::LoopCut(_) | SopOp::Knife(_) => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let result = match op {
                SopOp::LoopCut(p) => crate::sop_cut::loop_cut(src, p),
                SopOp::Knife(p) => crate::sop_cut::knife(src, p),
                _ => unreachable!(),
            };
            let (geo, delta) = result.map_err(|msg| SopError::Modeling { node: node_id, msg })?;
            *topo_delta = Some(delta);
            Ok(geo)
        }
        SopOp::BlendShapes(params) => {
            let base = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let targets: Vec<&GeoDetail> = inputs.iter().skip(1).collect();
            crate::sop_blend::blend_shapes(base, &targets, params).map_err(|msg| {
                SopError::Modeling {
                    node: node_id,
                    msg: format!("BlendShapes: {msg}"),
                }
            })
        }
        SopOp::SequenceBlend(params) => {
            if inputs.first().is_none() {
                return Err(SopError::MissingInput {
                    node: node_id,
                    port: 0,
                });
            }
            let seq: Vec<&GeoDetail> = inputs.iter().collect();
            crate::sop_blend::sequence_blend(&seq, params).map_err(|msg| SopError::Modeling {
                node: node_id,
                msg: format!("SequenceBlend: {msg}"),
            })
        }
        SopOp::ConvexDecompose(params) => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            crate::convex_decompose::convex_decompose_geo(src, params)
                .map(|(geo, _)| geo)
                .map_err(|e| SopError::Modeling {
                    node: node_id,
                    msg: format!("ConvexDecompose: {e}"),
                })
        }
        SopOp::Bevel(_) | SopOp::Extrude(_) => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let err = |msg| SopError::Modeling { node: node_id, msg };
            let (geo, delta) = match op {
                SopOp::Bevel(p) => crate::bevel::bevel(src, p)
                    .map(|r| (r.0, r.1))
                    .map_err(|e| err(format!("Bevel: {e}")))?,
                SopOp::Extrude(p) => crate::extrude::extrude(src, p)
                    .map(|r| (r.0, r.1))
                    .map_err(|e| err(format!("Extrude: {e}")))?,
                _ => unreachable!(),
            };
            *topo_delta = Some(delta);
            Ok(geo)
        }
        SopOp::CornerNormals(_)
        | SopOp::AttrPromote(_)
        | SopOp::SurfaceTransfer(_)
        | SopOp::GroupConvert(_)
        | SopOp::Fuse(_)
        | SopOp::Clean(_)
        | SopOp::Measure(_)
        | SopOp::FitAlign(_)
        | SopOp::RestoreFit(_)
        | SopOp::InstanceCopy(_)
        | SopOp::ScatterAlign(_) => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            let second = inputs.get(1).map(|g| g.as_ref());
            let (geo, delta) =
                crate::sop_layout_ops::cook(op, src, second).map_err(|e| SopError::Modeling {
                    node: node_id,
                    msg: format!("{}: {e}", op.kind_name()),
                })?;
            *topo_delta = delta;
            Ok(geo)
        }
        SopOp::SolidBoolean(p) => {
            let port = |port: usize| {
                let node = node_id;
                inputs
                    .get(port)
                    .ok_or(SopError::MissingInput { node, port })
            };
            crate::solid_boolean::solid_boolean(port(0)?, port(1)?, p).map_err(|e| {
                SopError::Modeling {
                    node: node_id,
                    msg: format!("SolidBoolean: {e}"),
                }
            })
        }
        SopOp::BuildingShell(p) => {
            let src = inputs.first().ok_or(SopError::MissingInput {
                node: node_id,
                port: 0,
            })?;
            crate::building_shell::building_shell(src, p).map_err(|e| SopError::Modeling {
                node: node_id,
                msg: format!("BuildingShell: {e}"),
            })
        }
        SopOp::ForEach(p) => {
            let mut cache = SopCache::new();
            crate::sop_foreach::cook_foreach(node_id, p, &inputs.slots, ctx, &mut cache)
                .map(|done| done.0)
        }
    }
}

fn eval_primitive_gen(
    kind: SopPrimitiveKind,
    size: [f32; 3],
    segments: u32,
    rings: u32,
) -> GeoDetail {
    let segs = segments.max(3);
    let rgs = rings.max(2);
    if kind == SopPrimitiveKind::Line {
        let mut geo = GeoDetail::new();
        let n = segs.max(2);
        let mut pts = Vec::with_capacity(n as usize);
        for i in 0..n {
            let t = i as f32 / (n - 1) as f32;
            pts.push(geo.add_point(Vec3::new(0.0, t * size[1], 0.0)));
        }
        geo.add_polyline(&pts);
        return geo;
    }
    let mut mesh = match kind {
        SopPrimitiveKind::Cube => primitive_cube(1.0),
        SopPrimitiveKind::Sphere => primitive_uv_sphere(0.5, segs, rgs),
        SopPrimitiveKind::IcoSphere => primitive_ico_sphere(0.5, rgs.min(4)),
        SopPrimitiveKind::Grid => primitive_grid(1.0, 1.0, segs, rgs),
        SopPrimitiveKind::Cylinder => primitive_cylinder(0.5, 1.0, segs),
        SopPrimitiveKind::Cone => primitive_cone(0.5, 1.0, segs),
        SopPrimitiveKind::Torus => primitive_torus(0.5, 0.2, segs, rgs),
        SopPrimitiveKind::Plane => primitive_plane(1.0),
        SopPrimitiveKind::Line => unreachable!(),
    };
    let s = Vec3::from_array(size);
    for p in &mut mesh.positions {
        *p *= s;
    }
    GeoDetail::from_polymesh(&mesh)
}

fn eval_merge(inputs: &[&GeoDetail]) -> GeoDetail {
    merge_geo(inputs).0
}

fn eval_transform(geo: &mut GeoDetail, translate: [f32; 3], rotate_deg: [f32; 3], scale: [f32; 3]) {
    let rot = Quat::from_euler(
        EulerRot::YXZ,
        rotate_deg[1].to_radians(),
        rotate_deg[0].to_radians(),
        rotate_deg[2].to_radians(),
    );
    let mat = Mat4::from_scale_rotation_translation(
        Vec3::from_array(scale),
        rot,
        Vec3::from_array(translate),
    );
    let normal_mat = mat.inverse().transpose();

    for pt in 0..geo.point_count {
        let p = geo.point_position(pt);
        geo.set_point_position(pt, mat.transform_point3(p));
    }
    if let Some(AttrColumn::Vec3(n_col)) = geo.vertex_attrs.get_mut("N") {
        for v in 0..n_col.len() {
            let n = Vec3::from_array(n_col.get_or_default(v));
            let tn = normal_mat.transform_vector3(n).normalize_or(Vec3::Y);
            n_col.set(v, tn.to_array());
        }
    }
}

fn eval_scatter(
    src: &GeoDetail,
    count: usize,
    min_radius: f32,
    seed: u64,
    viability_attr: Option<&str>,
    min_viability: f32,
) -> GeoDetail {
    let mut out = GeoDetail::new();
    out.ensure_attr(
        AttrDomain::Point,
        "N",
        AttrType::Vec3,
        AttrInterpRule::RecomputeNormal,
    );
    out.ensure_attr(
        AttrDomain::Point,
        "pscale",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    out.ensure_attr(
        AttrDomain::Point,
        "orient",
        AttrType::Quat,
        AttrInterpRule::Lerp,
    );

    let mut tris: Vec<([Vec3; 3], Vec3, f32, [usize; 3])> = Vec::new();
    let mut total_area = 0.0f32;
    for prim in &src.primitives {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
        {
            let n = vert_count as usize;
            if n < 3 {
                continue;
            }
            let pt0 = src.vertex_point_ref(vert_start as usize) as usize;
            let p0 = src.point_position(pt0);
            for k in 1..(n - 1) {
                let pt1 = src.vertex_point_ref(vert_start as usize + k) as usize;
                let pt2 = src.vertex_point_ref(vert_start as usize + k + 1) as usize;
                let p1 = src.point_position(pt1);
                let p2 = src.point_position(pt2);
                if let Some(attr_name) = viability_attr
                    && let Some(AttrColumn::F32(vc)) = src.point_attrs.get(attr_name)
                {
                    let avg_v =
                        (vc.get_or_default(pt0) + vc.get_or_default(pt1) + vc.get_or_default(pt2))
                            / 3.0;
                    if avg_v < min_viability {
                        continue;
                    }
                }
                let cross = (p1 - p0).cross(p2 - p0);
                let area = 0.5 * cross.length();
                if area > 1e-6 {
                    total_area += area;
                    let refs = [pt0, pt1, pt2];
                    tris.push(([p0, p1, p2], cross.normalize_or(Vec3::Y), total_area, refs));
                }
            }
        }
    }
    if tris.is_empty() || count == 0 {
        return out;
    }

    let mut rng = seed ^ 0x9e3779b97f4a7c15;
    let mut next_f32 = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 40) as f32) / 16_777_216.0
    };

    let min_r2 = min_radius.max(0.0) * min_radius.max(0.0);
    let mut placed = 0;
    let mut grid =
        (min_r2 > 0.0).then(|| crate::scatter::ReachGrid::new(min_r2, count, total_area));
    let mut samples: Vec<([usize; 3], [f32; 3])> = Vec::with_capacity(count);
    let max_attempts = count.saturating_mul(16).max(64);

    for _ in 0..max_attempts {
        if placed >= count {
            break;
        }
        let target = next_f32() * total_area;
        let idx = tris.partition_point(|t| t.2 < target).min(tris.len() - 1);
        let (tri, normal, _, refs) = tris[idx];
        let mut r1 = next_f32().sqrt();
        let r2 = next_f32();
        if r1 > 1.0 {
            r1 = 1.0;
        }
        let b0 = 1.0 - r1;
        let b1 = r1 * (1.0 - r2);
        let b2 = r1 * r2;
        let pos = tri[0] * b0 + tri[1] * b1 + tri[2] * b2;

        if grid.as_ref().is_some_and(|g| g.any_within(pos)) {
            continue;
        }
        if let Some(g) = &mut grid {
            g.push(pos);
        }
        placed += 1;
        samples.push((refs, [b0, b1, b2]));
        let pt_idx = out.add_point(pos) as usize;
        let orient = Quat::from_rotation_arc(Vec3::Y, normal);
        if let Some(AttrColumn::Vec3(c)) = out.point_attrs.get_mut("N") {
            c.set(pt_idx, normal.to_array());
        }
        if let Some(AttrColumn::F32(c)) = out.point_attrs.get_mut("pscale") {
            c.set(pt_idx, 0.8 + next_f32() * 0.4);
        }
        if let Some(AttrColumn::Quat(c)) = out.point_attrs.get_mut("orient") {
            c.set(pt_idx, orient.to_array());
        }
    }

    // Surface point attributes and groups, sampled where each point landed. The placement
    // attributes authored above are not inherited.
    out.interner = src.interner.clone();
    for (name, col) in &src.point_attrs {
        if out.point_attrs.contains_key(name) {
            continue;
        }
        let rule = src.get_attr_interp_rule(AttrDomain::Point, name);
        out.ensure_attr(AttrDomain::Point, name, col.kind(), rule);
        if let Some(dst) = out.point_attrs.get_mut(name) {
            for (i, &(refs, w)) in samples.iter().enumerate() {
                if let Some(v) = col.interpolate_barycentric(refs, w, rule, &src.interner) {
                    dst.set_value(i, v);
                }
            }
        }
    }
    for (name, grp) in &src.point_groups {
        for (i, (refs, w)) in samples.iter().enumerate() {
            let k = (0..3).fold(0, |k, j| if w[j] > w[k] { j } else { k });
            out.set_group_member(GroupDomain::Point, name, i, grp.contains(refs[k]));
        }
    }
    out
}

fn eval_copy_to_points(
    proto: &GeoDetail,
    pts: &GeoDetail,
    mode: CopyToPointsMode,
    align_to_normal: bool,
) -> GeoDetail {
    let n_col = pts.point_attrs.get("N");
    let orient_col = pts.point_attrs.get("orient");
    let pscale_col = pts.point_attrs.get("pscale");

    match mode {
        CopyToPointsMode::Packed(kind) => {
            let mut out = GeoDetail::new();
            let shared_proto = Arc::new(proto.clone());
            for i in 0..pts.point_count {
                let pos = pts.point_position(i);
                let orient = match orient_col {
                    Some(AttrColumn::Quat(c)) | Some(AttrColumn::Vec4(c)) => {
                        Quat::from_array(c.get_or_default(i)).normalize()
                    }
                    _ if align_to_normal => {
                        let n = match n_col {
                            Some(AttrColumn::Vec3(c)) => {
                                Vec3::from_array(c.get_or_default(i)).normalize_or(Vec3::Y)
                            }
                            _ => Vec3::Y,
                        };
                        Quat::from_rotation_arc(Vec3::Y, n)
                    }
                    _ => Quat::IDENTITY,
                };
                let sc = match pscale_col {
                    Some(AttrColumn::F32(c)) => c.get_or_default(i),
                    _ => 1.0,
                };
                out.add_packed_primitive(PackedGeoPayload {
                    kind,
                    label: format!("instance_{i}"),
                    disk_path: None,
                    fragment_id: i as i32,
                    position: pos.to_array(),
                    orient: orient.to_array(),
                    scale: [sc, sc, sc],
                    geo: Some(Arc::clone(&shared_proto)),
                });
            }
            // Output point `i` is template point `i`; the prototype keeps its data inside.
            for (name, col) in pts.point_attrs.iter().filter(|(n, _)| *n != "P") {
                let copy = import_column(col, &pts.interner, &mut out.interner);
                let rule = pts.get_attr_interp_rule(AttrDomain::Point, name);
                out.set_attr_interp_rule(AttrDomain::Point, name, rule);
                out.point_attrs.insert(name.clone(), copy);
            }
            out.point_groups = pts.point_groups.clone();
            carry_detail(&mut out, pts);
            out
        }
        CopyToPointsMode::Realized => {
            let mut copies = Vec::with_capacity(pts.point_count);
            for i in 0..pts.point_count {
                let pos = pts.point_position(i);
                let orient = match orient_col {
                    Some(AttrColumn::Quat(c)) | Some(AttrColumn::Vec4(c)) => {
                        Quat::from_array(c.get_or_default(i)).normalize()
                    }
                    _ if align_to_normal => {
                        let n = match n_col {
                            Some(AttrColumn::Vec3(c)) => {
                                Vec3::from_array(c.get_or_default(i)).normalize_or(Vec3::Y)
                            }
                            _ => Vec3::Y,
                        };
                        Quat::from_rotation_arc(Vec3::Y, n)
                    }
                    _ => Quat::IDENTITY,
                };
                let sc = match pscale_col {
                    Some(AttrColumn::F32(c)) => c.get_or_default(i),
                    _ => 1.0,
                };
                let mat = Mat4::from_scale_rotation_translation(Vec3::splat(sc), orient, pos);
                let norm_mat = mat.inverse().transpose();
                let mut copy = proto.clone();
                for pt in 0..copy.point_count {
                    let lp = copy.point_position(pt);
                    copy.set_point_position(pt, mat.transform_point3(lp));
                }
                if let Some(AttrColumn::Vec3(nc)) = copy.vertex_attrs.get_mut("N") {
                    for v in 0..nc.len() {
                        let ln = Vec3::from_array(nc.get_or_default(v));
                        nc.set(
                            v,
                            norm_mat
                                .transform_vector3(ln)
                                .normalize_or(Vec3::Y)
                                .to_array(),
                        );
                    }
                }
                // The copy inherits its template point, except what placed it. Prototype
                // attributes of the same name win.
                for (name, col) in &pts.point_attrs {
                    if matches!(name.as_str(), "P" | "N" | "orient" | "pscale")
                        || copy.point_attrs.contains_key(name)
                    {
                        continue;
                    }
                    let col = import_column(col, &pts.interner, &mut copy.interner);
                    let rule = pts.get_attr_interp_rule(AttrDomain::Point, name);
                    copy.ensure_attr(AttrDomain::Point, name, col.kind(), rule);
                    if let Some(dst) = copy.point_attrs.get_mut(name) {
                        for pt in 0..copy.point_count {
                            dst.copy_from(pt, &col, i);
                        }
                    }
                }
                for (name, _) in pts.point_groups.iter().filter(|(_, g)| g.contains(i)) {
                    for pt in 0..copy.point_count {
                        copy.set_group_member(GroupDomain::Point, name, pt, true);
                    }
                }
                copies.push(copy);
            }
            let mut out = eval_merge(&copies.iter().collect::<Vec<_>>());
            carry_detail(&mut out, pts);
            out
        }
    }
}

#[derive(Clone)]
struct ClipPoly {
    verts: Vec<Vec3>,
    material_id: u32,
    /// Source primitive; `None` for interior caps.
    prim: Option<u32>,
}

pub(crate) fn eval_voronoi_fracture(
    src: &GeoDetail,
    custom_sites: Option<&GeoDetail>,
    cell_count: usize,
    seed: u64,
    interior_material_id: u32,
    explode_offset: f32,
) -> GeoDetail {
    let mut out = GeoDetail::new();
    let (bmin, bmax) = src.bounding_box();
    let center = (bmin + bmax) * 0.5;
    let extent = (bmax - bmin).max(Vec3::splat(1e-3));

    // Collect sites either from custom input points or deterministic RNG inside bounds
    let sites: Vec<Vec3> = if let Some(site_geo) = custom_sites
        && site_geo.point_count > 0
    {
        (0..site_geo.point_count)
            .map(|i| site_geo.point_position(i))
            .collect()
    } else {
        let n = cell_count.max(1);
        let mut rng = seed ^ 0x517cc1b727220a95;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) / 16_777_216.0
        };
        (0..n)
            .map(|_| bmin + Vec3::new(next_f(), next_f(), next_f()) * extent)
            .collect()
    };

    let mat_col = src.prim_attrs.get("material_id");
    let mut base_polys = Vec::new();
    for (p_idx, prim) in src.primitives.iter().enumerate() {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
        {
            if vert_count < 3 {
                continue;
            }
            let verts: Vec<Vec3> = (0..vert_count as usize)
                .map(|i| src.point_position(src.vertex_point_ref(vert_start as usize + i) as usize))
                .collect();
            let mat = match mat_col {
                Some(AttrColumn::U32(c)) => c.get_or_default(p_idx),
                _ => 0,
            };
            base_polys.push(ClipPoly {
                verts,
                material_id: mat,
                prim: Some(p_idx as u32),
            });
        }
    }

    let mut sources = Vec::new();
    for (si, &site_i) in sites.iter().enumerate() {
        let mut shard_polys = base_polys.clone();
        for (sj, &site_j) in sites.iter().enumerate() {
            if si == sj {
                continue;
            }
            let dir = site_j - site_i;
            let len = dir.length();
            if len <= 1e-6 {
                continue;
            }
            let plane_n = dir / len;
            let plane_origin = (site_i + site_j) * 0.5;
            let mut next_polys = Vec::with_capacity(shard_polys.len() + 2);
            let mut cut_segments: Vec<[Vec3; 2]> = Vec::new();

            for poly in shard_polys {
                let (clipped, seg) = clip_poly_halfspace(&poly, plane_origin, plane_n);
                if let Some(cp) = clipped {
                    next_polys.push(cp);
                }
                if let Some(s) = seg {
                    cut_segments.push(s);
                }
            }

            if cut_segments.len() >= 3 {
                for cap in build_planar_cap_polys(&cut_segments, plane_n, interior_material_id) {
                    next_polys.push(cap);
                }
            }
            shard_polys = next_polys;
            if shard_polys.is_empty() {
                break;
            }
        }

        if shard_polys.is_empty() {
            continue;
        }
        let explode = (site_i - center).normalize_or_zero() * explode_offset;
        // Weld shard vertices locally so each shard is a clean connected piece
        let mut shard_pt_map: Vec<(Vec3, u32)> = Vec::new();

        for poly in shard_polys {
            let mut pt_ids: Vec<u32> = poly
                .verts
                .iter()
                .map(|&v| intern_shard_pt(&mut out, &mut shard_pt_map, v + explode))
                .collect();
            pt_ids.dedup();
            if pt_ids.len() > 1 && pt_ids.first() == pt_ids.last() {
                pt_ids.pop();
            }
            if pt_ids.len() < 3 {
                continue;
            }
            let uvs = vec![[0.0, 0.0]; pt_ids.len()];
            let p_idx = out.add_polygon(&pt_ids, &uvs, None, poly.material_id, false);
            if let Some(AttrColumn::I32(fc)) = out.prim_attrs.get_mut("fracture_piece_id") {
                fc.set(p_idx, si as i32);
            }
            sources.push(poly.prim.map(|prim| PrimSource {
                prim,
                offset: explode,
            }));
        }
    }

    // Surface shards keep the data of the face they were cut from; interior caps are new.
    carry_from_prims(
        &mut out,
        src,
        &sources,
        &["fracture_piece_id"],
        (usize::MAX, &|_, _| true),
    );
    out
}

fn intern_shard_pt(out: &mut GeoDetail, map: &mut Vec<(Vec3, u32)>, wp: Vec3) -> u32 {
    for &(ep, idx) in map.iter() {
        if ep.distance_squared(wp) < 1e-8 {
            return idx;
        }
    }
    let idx = out.add_point(wp);
    map.push((wp, idx));
    idx
}

fn clip_poly_halfspace(
    poly: &ClipPoly,
    plane_origin: Vec3,
    plane_n: Vec3,
) -> (Option<ClipPoly>, Option<[Vec3; 2]>) {
    let n = poly.verts.len();
    if n < 3 {
        return (None, None);
    }
    let d: Vec<f32> = poly
        .verts
        .iter()
        .map(|&v| (v - plane_origin).dot(plane_n))
        .collect();
    let eps = 1e-5f32;
    let mut out = Vec::with_capacity(n + 1);
    let mut cross_pts = Vec::with_capacity(2);

    for i in 0..n {
        let j = (i + 1) % n;
        let vi = poly.verts[i];
        let vj = poly.verts[j];
        let di = d[i];
        let dj = d[j];
        let in_i = di <= eps;
        let in_j = dj <= eps;
        if in_i {
            out.push(vi);
        }
        if (di > eps && dj < -eps) || (di < -eps && dj > eps) {
            let t = (di / (di - dj)).clamp(0.0, 1.0);
            let inter = vi.lerp(vj, t);
            out.push(inter);
            cross_pts.push(inter);
        } else if in_i && in_j && di.abs() <= eps && dj.abs() <= eps {
            // Coplanar edge already lies on cut plane
        }
    }

    out.dedup_by(|a, b| a.distance_squared(*b) < 1e-10);
    if out.len() > 1 && out.first().unwrap().distance_squared(*out.last().unwrap()) < 1e-10 {
        out.pop();
    }
    let clipped = if out.len() >= 3 {
        Some(ClipPoly {
            verts: out,
            material_id: poly.material_id,
            prim: poly.prim,
        })
    } else {
        None
    };
    let seg = if cross_pts.len() >= 2 && cross_pts[0].distance_squared(cross_pts[1]) > 1e-10 {
        Some([cross_pts[0], cross_pts[1]])
    } else {
        None
    };
    (clipped, seg)
}

fn build_planar_cap_polys(
    segments: &[[Vec3; 2]],
    outward_n: Vec3,
    material_id: u32,
) -> Vec<ClipPoly> {
    if segments.len() < 3 {
        return Vec::new();
    }
    // Weld segment endpoints to chain boundary loop(s)
    let mut pts: Vec<Vec3> = Vec::new();
    let mut intern = |p: Vec3| -> usize {
        for (i, &ep) in pts.iter().enumerate() {
            if ep.distance_squared(p) < 1e-7 {
                return i;
            }
        }
        pts.push(p);
        pts.len() - 1
    };

    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &[a, b] in segments {
        let ia = intern(a);
        let ib = intern(b);
        if ia != ib {
            adj.entry(ia).or_default().push(ib);
            adj.entry(ib).or_default().push(ia);
        }
    }

    let mut visited = BTreeSet::new();
    let mut caps = Vec::new();
    let start_keys: Vec<usize> = adj.keys().copied().collect();
    for start in start_keys {
        if visited.contains(&start) {
            continue;
        }
        let mut loop_ids = vec![start];
        visited.insert(start);
        let mut cur = start;
        let mut prev = usize::MAX;
        loop {
            let next_opt = adj.get(&cur).and_then(|nbrs| {
                nbrs.iter()
                    .copied()
                    .find(|&nb| nb != prev && !visited.contains(&nb))
            });
            if let Some(next) = next_opt {
                visited.insert(next);
                loop_ids.push(next);
                prev = cur;
                cur = next;
            } else {
                break;
            }
        }
        if loop_ids.len() >= 3 {
            let mut verts: Vec<Vec3> = loop_ids.into_iter().map(|i| pts[i]).collect();
            // Ensure winding matches outward_n
            let c = verts.iter().copied().sum::<Vec3>() / (verts.len() as f32);
            let mut winding_n = Vec3::ZERO;
            for i in 0..verts.len() {
                let a = verts[i] - c;
                let b = verts[(i + 1) % verts.len()] - c;
                winding_n += a.cross(b);
            }
            if winding_n.dot(outward_n) < 0.0 {
                verts.reverse();
            }
            caps.push(ClipPoly {
                verts,
                material_id,
                prim: None,
            });
        }
    }
    caps
}

fn eval_rock_forge_sop(
    archetype: RockArchetype,
    radius_m: f32,
    height_m: f32,
    subdivisions: u8,
    seed: u64,
    fractured: bool,
) -> Result<GeoDetail, SopError> {
    let mut cfg = RockForgeConfig::preset(archetype, radius_m, height_m, seed);
    cfg.subdivisions = subdivisions.clamp(4, 32);
    let pieces = if fractured {
        RockForgeGenerator::fracture_voronoi_pieces(&cfg)
            .map_err(|error| SopError::RockForge(error.to_string()))?
    } else {
        vec![FracturedRockPiece {
            cell_index: 0,
            world_offset: Vec3::ZERO,
            mesh: RockForgeGenerator::build(&cfg)
                .map_err(|error| SopError::RockForge(error.to_string()))?,
        }]
    };
    Ok(assemble_rock_geometry(&pieces))
}

/// Hoppe attribute-aware quadric edge-collapse simplification preserving creases and borders.
fn eval_poly_reduce_attr(
    src: &GeoDetail,
    target_ratio: f32,
    attr_weight: f32,
    crease_lock_weight: f32,
) -> GeoDetail {
    let ratio = target_ratio.clamp(0.05, 1.0);
    let tri_mesh = src.to_triangulated_mesh();
    let orig_poly = src.to_polymesh();
    let tris = orig_poly.triangulate();
    let _ = tri_mesh;

    // Work on indexed PolyMesh vertices so quadric collapses preserve connectivity
    let mut positions = orig_poly.positions.clone();
    let mut tri_faces: Vec<[usize; 3]> = Vec::new();
    // Source primitive and vertices of each triangle.
    let mut tri_src: Vec<(usize, [usize; 3])> = Vec::new();
    let polygons = src
        .primitives
        .iter()
        .enumerate()
        .filter_map(|(i, p)| match *p {
            GeoPrimKind::Polygon { vert_start, .. } => Some((i, vert_start as usize)),
            _ => None,
        });
    for (face, (prim, start)) in orig_poly.faces.iter().zip(polygons) {
        let n = face.verts.len();
        if n < 3 {
            continue;
        }
        for k in 1..(n - 1) {
            tri_faces.push([
                face.verts[0] as usize,
                face.verts[k] as usize,
                face.verts[k + 1] as usize,
            ]);
            tri_src.push((prim, [start, start + k, start + k + 1]));
        }
    }
    let _ = tris;

    if tri_faces.len() <= 4 || ratio >= 0.999 {
        return src.clone();
    }

    let n_verts = positions.len();
    let mut quadrics = vec![QemQuadric::zero(); n_verts];

    // Collect mineral/moisture per point for attribute-gradient boundary penalty
    let mineral_col = src.point_attrs.get("mineral");
    let moisture_col = src.point_attrs.get("moisture");

    for (ti, &[a, b, c]) in tri_faces.iter().enumerate() {
        let q = QemQuadric::from_triangle(positions[a], positions[b], positions[c], true);
        quadrics[a].add_assign(&q);
        quadrics[b].add_assign(&q);
        quadrics[c].add_assign(&q);

        // Hoppe attribute-gradient penalty along edges with sharp mineral/moisture/material jump
        let _ = ti;
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            let mut attr_diff = 0.0f64;
            if let Some(AttrColumn::F32(mc)) = mineral_col {
                attr_diff += (mc.get_or_default(u) - mc.get_or_default(v)).abs() as f64;
            }
            if let Some(AttrColumn::F32(wc)) = moisture_col {
                attr_diff += (wc.get_or_default(u) - wc.get_or_default(v)).abs() as f64;
            }
            if attr_diff > 0.05 {
                let edge_dir = (positions[v] - positions[u]).normalize_or(Vec3::X);
                let penalty = QemQuadric::from_plane(
                    edge_dir.x as f64,
                    edge_dir.y as f64,
                    edge_dir.z as f64,
                    -edge_dir.dot(positions[u]) as f64,
                    attr_diff * (attr_weight as f64),
                );
                quadrics[u].add_assign(&penalty);
                quadrics[v].add_assign(&penalty);
            }
        }
    }

    // Lock semantic crease / UV seam / fracture seam edges
    let mut locked_edges: BTreeSet<[usize; 2]> = BTreeSet::new();
    for tag in [TAG_SHARP_CREASE, TAG_UV_SEAM, TAG_FRACTURE_SEAM] {
        if let Some(grp) = src.edge_groups.get(tag) {
            for e_idx in grp.iter_set_bits() {
                if let Some(&e) = src.edge_table.get(e_idx) {
                    let key = if e[0] < e[1] {
                        [e[0] as usize, e[1] as usize]
                    } else {
                        [e[1] as usize, e[0] as usize]
                    };
                    locked_edges.insert(key);
                }
            }
        }
    }
    for &[u, v] in &locked_edges {
        if u < n_verts && v < n_verts {
            let n = (positions[v] - positions[u]).normalize_or(Vec3::X);
            let p_q = QemQuadric::from_plane(
                n.x as f64,
                n.y as f64,
                n.z as f64,
                -n.dot(positions[u]) as f64,
                crease_lock_weight.max(1.0) as f64,
            );
            quadrics[u].add_assign(&p_q);
            quadrics[v].add_assign(&p_q);
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    struct CollapseCand {
        err: f64,
        u: usize,
        v: usize,
        target: [f32; 3],
    }
    impl Eq for CollapseCand {}
    impl Ord for CollapseCand {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other.err.total_cmp(&self.err)
        }
    }
    impl PartialOrd for CollapseCand {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut heap = BinaryHeap::new();
    let mut seen_edges = BTreeSet::new();
    for &[a, b, c] in &tri_faces {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            let key = if u < v { [u, v] } else { [v, u] };
            if seen_edges.insert(key) {
                let sum_q = quadrics[key[0]].add(&quadrics[key[1]]);
                let (t_pos, err) = sum_q.optimal_position(positions[key[0]], positions[key[1]]);
                heap.push(CollapseCand {
                    err,
                    u: key[0],
                    v: key[1],
                    target: t_pos.to_array(),
                });
            }
        }
    }

    let target_tris = ((tri_faces.len() as f32) * ratio).round().max(4.0) as usize;
    let mut alive_tri = vec![true; tri_faces.len()];
    let mut active_tris = tri_faces.len();
    let mut uf: Vec<usize> = (0..n_verts).collect();
    let find_rep = |uf: &mut Vec<usize>, mut x: usize| -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    };

    while active_tris > target_tris {
        let Some(cand) = heap.pop() else {
            break;
        };
        let ru = find_rep(&mut uf, cand.u);
        let rv = find_rep(&mut uf, cand.v);
        if ru == rv {
            continue;
        }
        positions[ru] = Vec3::from_array(cand.target);
        let q_rv = quadrics[rv];
        quadrics[ru].add_assign(&q_rv);
        uf[rv] = ru;

        for (ti, tri) in tri_faces.iter_mut().enumerate() {
            if !alive_tri[ti] {
                continue;
            }
            for vref in tri.iter_mut() {
                if *vref == rv {
                    *vref = ru;
                }
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                alive_tri[ti] = false;
                active_tris = active_tris.saturating_sub(1);
            }
        }
    }

    // Compact surviving triangles. Collapses move corners but every face, corner and point still
    // has the source element it started as.
    let mut out = GeoDetail::new();
    out.interner = src.interner.clone();
    let mut remap: BTreeMap<usize, u32> = BTreeMap::new();
    let mut prim_src = Vec::new();
    let mut vert_src = Vec::new();
    for (ti, &tri) in tri_faces.iter().enumerate() {
        if !alive_tri[ti] {
            continue;
        }
        let reps = tri.map(|v| find_rep(&mut uf, v));
        if reps[0] == reps[1] || reps[1] == reps[2] || reps[2] == reps[0] {
            continue;
        }
        let refs = reps.map(|v| {
            *remap
                .entry(v)
                .or_insert_with(|| out.add_point(positions[v]))
        });
        out.add_polygon(&refs, &[], None, 0, false);
        prim_src.push(tri_src[ti].0);
        vert_src.extend(tri_src[ti].1);
    }
    // Point values are resampled at the moved positions, the rest is copied. Face normals are
    // new because the faces moved.
    crate::sop_attr_ops::transfer_points(&mut out, src, &[], 1.0, 3);
    for (domain, from) in [
        (AttrDomain::Vertex, &vert_src),
        (AttrDomain::Primitive, &prim_src),
    ] {
        for (name, col) in src.domain_attrs(domain) {
            if matches!(name.as_str(), "point_ref" | "N" | "tangent" | "smooth") {
                continue;
            }
            let mut dst = AttrColumn::new_default(col.kind(), from.len());
            for (i, &si) in from.iter().enumerate() {
                dst.copy_from(i, col, si);
            }
            out.set_attr_interp_rule(domain, name, src.get_attr_interp_rule(domain, name));
            out.domain_attrs_mut(domain).insert(name.clone(), dst);
        }
    }
    for (name, grp) in &src.prim_groups {
        let mut g = GeoGroup::new(GroupDomain::Prim, out.prim_count);
        for (i, &p) in prim_src.iter().enumerate() {
            g.set(i, grp.contains(p));
        }
        out.prim_groups.insert(name.clone(), g);
    }
    // A point or edge that absorbed a group member belongs to the group.
    let point_of: Vec<Option<u32>> = (0..n_verts)
        .map(|v| remap.get(&find_rep(&mut uf, v)).copied())
        .collect();
    for (name, grp) in &src.point_groups {
        let mut g = GeoGroup::new(GroupDomain::Point, out.point_count);
        for p in grp.iter_set_bits() {
            if let Some(Some(o)) = point_of.get(p) {
                g.set(*o as usize, true);
            }
        }
        out.point_groups.insert(name.clone(), g);
    }
    out.rebuild_edge_table();
    for (name, grp) in &src.edge_groups {
        let mut g = GeoGroup::new(GroupDomain::Edge, out.edge_table.len());
        for e in grp.iter_set_bits().filter_map(|i| src.edge_table.get(i)) {
            if let [Some(a), Some(b)] = e.map(|p| point_of.get(p as usize).copied().flatten())
                && let Some(&i) = out.edge_index_map.get(&[a.min(b), a.max(b)])
            {
                g.set(i, true);
            }
        }
        out.edge_groups.insert(name.clone(), g);
    }
    out
}

/// `AutoUvMode::PerFaceCells`: every polygon in its own cell.
fn eval_auto_uv(geo: &mut GeoDetail, scale: f32, padding: f32) {
    let prim_count = geo.prim_count;
    if prim_count == 0 {
        return;
    }
    let cols = (prim_count as f32).sqrt().ceil().max(1.0) as usize;
    let cell_size = 1.0 / cols as f32;
    let pad = padding.clamp(0.0, 0.2) * cell_size;
    let inner = (cell_size - 2.0 * pad).max(1e-4);

    geo.ensure_attr(
        AttrDomain::Vertex,
        "uv0",
        AttrType::Vec2,
        AttrInterpRule::Lerp,
    );
    geo.ensure_attr(
        AttrDomain::Vertex,
        "uv1",
        AttrType::Vec2,
        AttrInterpRule::Lerp,
    );

    let mut corner_uvs: Vec<(usize, [f32; 2])> = Vec::new();
    for (p_idx, prim) in geo.primitives.iter().enumerate() {
        let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
        else {
            continue;
        };
        if vert_count < 3 {
            continue;
        }
        let pts: Vec<Vec3> = (0..vert_count as usize)
            .map(|i| geo.point_position(geo.vertex_point_ref(vert_start as usize + i) as usize))
            .collect();
        let face_n = geo.compute_polygon_normal(
            &(0..vert_count as usize)
                .map(|i| geo.vertex_point_ref(vert_start as usize + i))
                .collect::<Vec<_>>(),
        );
        let ax = face_n.abs();
        let raw_2d: Vec<Vec2> = pts
            .iter()
            .map(|&p| {
                let p = p * scale.max(1e-4);
                if ax.x >= ax.y && ax.x >= ax.z {
                    Vec2::new(p.z, p.y)
                } else if ax.y >= ax.x && ax.y >= ax.z {
                    Vec2::new(p.x, p.z)
                } else {
                    Vec2::new(p.x, p.y)
                }
            })
            .collect();

        let mut uv_min = Vec2::splat(f32::INFINITY);
        let mut uv_max = Vec2::splat(f32::NEG_INFINITY);
        for &uv in &raw_2d {
            uv_min = uv_min.min(uv);
            uv_max = uv_max.max(uv);
        }
        let span = (uv_max - uv_min).max(Vec2::splat(1e-5));
        let col = p_idx % cols;
        let row = p_idx / cols;
        let origin = Vec2::new(col as f32 * cell_size + pad, row as f32 * cell_size + pad);

        for (i, &ruv) in raw_2d.iter().enumerate() {
            let norm = (ruv - uv_min) / span;
            let packed = origin + norm * inner;
            corner_uvs.push((vert_start as usize + i, packed.to_array()));
        }
    }

    if let Some(AttrColumn::Vec2(c0)) = geo.vertex_attrs.get_mut("uv0") {
        for &(vi, uv) in &corner_uvs {
            c0.set(vi, uv);
        }
    }
    if let Some(AttrColumn::Vec2(c1)) = geo.vertex_attrs.get_mut("uv1") {
        for &(vi, uv) in &corner_uvs {
            c1.set(vi, uv);
        }
    }
    let _ = PolyFace::new(Vec::new());
}

// ============================================================================
// `.fhda` Versioned Serializable Digital Asset (`FhdaAsset`)
// ============================================================================

/// Typed input port metadata for a [`FhdaAsset`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FhdaInputPort {
    pub name: String,
    pub label: String,
    pub required: bool,
}

/// Parameter value types compatible with `Proc3D` / LLM procedural authoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FhdaParamType {
    Float,
    Int,
    Bool,
    String,
    Vec3,
}

/// Concrete parameter override value for [`FhdaAsset::cook`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FhdaParamValue {
    Float(f32),
    Int(i32),
    Bool(bool),
    String(String),
    Vec3([f32; 3]),
}

impl FhdaParamValue {
    fn is_valid_for(&self, kind: FhdaParamType) -> bool {
        match (self, kind) {
            (Self::Float(value), FhdaParamType::Float) => value.is_finite(),
            (Self::Vec3(values), FhdaParamType::Vec3) => values.iter().all(|v| v.is_finite()),
            (Self::Int(_), FhdaParamType::Int)
            | (Self::Bool(_), FhdaParamType::Bool)
            | (Self::String(_), FhdaParamType::String) => true,
            _ => false,
        }
    }
}

/// `Proc3D`-compatible parameter schema with range bounds, step, and LLM semantic hint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FhdaParamDef {
    pub key: String,
    pub label: String,
    pub kind: FhdaParamType,
    pub default: FhdaParamValue,
    pub min: f32,
    pub max: f32,
    pub step: f32,
    pub semantic_hint: String,
    pub target_node: SopNodeId,
    pub target_field: String,
}

/// Foreplay Houdini-class Digital Asset (`.fhda`) encapsulating a versioned [`SopDag`],
/// typed input ports, and `Proc3D`-compatible [`FhdaParamDef`] parameter schemas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FhdaAsset {
    pub format_version: u32,
    pub name: String,
    pub author: String,
    pub description: String,
    pub inputs: Vec<FhdaInputPort>,
    pub params: Vec<FhdaParamDef>,
    pub dag: SopDag,
}

impl FhdaAsset {
    pub fn new(name: impl Into<String>, dag: SopDag) -> Self {
        Self {
            format_version: FHDA_FORMAT_VERSION,
            name: name.into(),
            author: "Foreplay".into(),
            description: String::new(),
            inputs: Vec::new(),
            params: Vec::new(),
            dag,
        }
    }

    pub fn to_json(&self) -> Result<String, SopError> {
        self.validate_schema()?;
        serde_json::to_string_pretty(self).map_err(|e| SopError::Serialization(e.to_string()))
    }

    pub fn from_json(json: &str) -> Result<Self, SopError> {
        let asset: Self =
            serde_json::from_str(json).map_err(|e| SopError::Serialization(e.to_string()))?;
        asset.validate_schema()?;
        Ok(asset)
    }

    fn validate_schema(&self) -> Result<(), SopError> {
        if self.format_version != FHDA_FORMAT_VERSION {
            return Err(SopError::InvalidFhdaAsset(format!(
                "unsupported format version {} (supported: {FHDA_FORMAT_VERSION})",
                self.format_version
            )));
        }

        let mut names = BTreeSet::new();
        for port in &self.inputs {
            if port.name.trim().is_empty() || !names.insert(port.name.as_str()) {
                return Err(SopError::InvalidFhdaAsset(format!(
                    "empty or duplicate input port name '{}'",
                    port.name
                )));
            }
        }
        // Version 1 also permits graph-only assets with implicit positional ports.
        if !self.inputs.is_empty() {
            for node in self.dag.slots.iter().filter_map(|slot| slot.node.as_ref()) {
                if let SopOp::InputPort { port_index } = node.op
                    && port_index >= self.inputs.len()
                {
                    return Err(SopError::InvalidFhdaAsset(format!(
                        "node '{}' references undeclared input port {port_index}",
                        node.name
                    )));
                }
            }
        }

        names.clear();
        for param in &self.params {
            if param.key.trim().is_empty() || !names.insert(param.key.as_str()) {
                return Err(SopError::InvalidFhdaAsset(format!(
                    "empty or duplicate promoted parameter key '{}'",
                    param.key
                )));
            }
            if !param.default.is_valid_for(param.kind) {
                return Err(SopError::InvalidFhdaAsset(format!(
                    "parameter '{}' needs a finite {:?} default",
                    param.key, param.kind
                )));
            }
            if !param.min.is_finite()
                || !param.max.is_finite()
                || param.min > param.max
                || !param.step.is_finite()
                || param.step < 0.0
            {
                return Err(SopError::InvalidFhdaAsset(format!(
                    "parameter '{}' has invalid range or step",
                    param.key
                )));
            }
            let mut node = self
                .dag
                .get_node(param.target_node)
                .cloned()
                .ok_or(SopError::NodeNotFound(param.target_node))?;
            if !apply_param_to_sop_node(&mut node, &param.target_field, param.default.clone()) {
                return Err(SopError::InvalidFhdaAsset(format!(
                    "parameter '{}' cannot bind {:?} to field '{}' on node '{}'",
                    param.key, param.kind, param.target_field, node.name
                )));
            }
        }
        Ok(())
    }

    /// Cooks the `.fhda` asset with input geometries and parameter overrides, returning the
    /// resulting [`GeoDetail`] and [`CookReport`].
    pub fn cook(
        &self,
        inputs: &[Arc<GeoDetail>],
        overrides: &BTreeMap<String, FhdaParamValue>,
        cache: &mut SopCache,
    ) -> Result<(Arc<GeoDetail>, CookReport), SopError> {
        self.validate_schema()?;
        if let Some((index, port)) = self
            .inputs
            .iter()
            .enumerate()
            .skip(inputs.len())
            .find(|(_, port)| port.required)
        {
            return Err(SopError::InvalidFhdaAsset(format!(
                "missing required input '{}' at position {index}",
                port.name
            )));
        }
        let mut dag = self.dag.clone();
        let mut ctx = WrangleEvalContext::default();

        for pdef in &self.params {
            let val = overrides.get(&pdef.key).unwrap_or(&pdef.default);
            if !val.is_valid_for(pdef.kind) {
                return Err(SopError::InvalidFhdaAsset(format!(
                    "parameter '{}' needs a finite {:?} override",
                    pdef.key, pdef.kind
                )));
            }
            let val = match val {
                FhdaParamValue::Float(value) => {
                    FhdaParamValue::Float(value.clamp(pdef.min, pdef.max))
                }
                _ => val.clone(),
            };
            let channel = match &val {
                FhdaParamValue::Float(v) => Some(*v),
                FhdaParamValue::Int(v) => Some(*v as f32),
                FhdaParamValue::Vec3(v) => Some(v[0]),
                FhdaParamValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
                FhdaParamValue::String(_) => None,
            };
            if let Some(channel) = channel {
                ctx.params.insert(pdef.key.clone(), channel);
            }
            let node = dag
                .get_node_mut(pdef.target_node)
                .ok_or(SopError::NodeNotFound(pdef.target_node))?;
            apply_param_to_sop_node(node, &pdef.target_field, val);
        }

        let target = dag.display_node().ok_or(SopError::NoDisplayNode)?;
        dag.cook_node_with_report(target, cache, inputs, &ctx)
    }
}

fn apply_param_to_sop_node(node: &mut SopNode, field: &str, val: FhdaParamValue) -> bool {
    match (&mut node.op, field, val) {
        (SopOp::Transform { translate, .. }, "translate", FhdaParamValue::Vec3(v)) => {
            *translate = v;
        }
        (SopOp::Transform { scale, .. }, "scale", FhdaParamValue::Vec3(v)) => {
            *scale = v;
        }
        (SopOp::Transform { rotate_deg, .. }, "rotate_deg", FhdaParamValue::Vec3(v)) => {
            *rotate_deg = v;
        }
        (SopOp::VoronoiFracture { cell_count, .. }, "cell_count", FhdaParamValue::Int(n)) => {
            *cell_count = n.max(1) as usize;
        }
        (
            SopOp::VoronoiFracture { explode_offset, .. },
            "explode_offset",
            FhdaParamValue::Float(v),
        ) => {
            *explode_offset = v;
        }
        (SopOp::Scatter { count, .. }, "count", FhdaParamValue::Int(n)) => {
            *count = n.max(0) as usize;
        }
        (SopOp::RockForgeSop { radius_m, .. }, "radius_m", FhdaParamValue::Float(r)) => {
            *radius_m = r;
        }
        (SopOp::RockForgeSop { height_m, .. }, "height_m", FhdaParamValue::Float(h)) => {
            *height_m = h;
        }
        (SopOp::RockRecipeSop { recipe }, "diameter_m", FhdaParamValue::Float(value)) => {
            recipe.diameter_m = value;
        }
        (SopOp::RockRecipeSop { recipe }, "height_m", FhdaParamValue::Float(value)) => {
            recipe.height_m = value;
        }
        (SopOp::RockRecipeSop { recipe }, "bedding_dip_deg", FhdaParamValue::Float(value)) => {
            recipe.bedding_dip_deg = value;
        }
        (SopOp::RockRecipeSop { recipe }, "bedding_strike_deg", FhdaParamValue::Float(value)) => {
            recipe.bedding_strike_deg = value;
        }
        (SopOp::RockRecipeSop { recipe }, "roundness", FhdaParamValue::Float(value)) => {
            recipe.roundness = Some(value);
        }
        (SopOp::AttrWrangle { code, .. }, "code", FhdaParamValue::String(s)) => {
            *code = s;
        }
        // These values are read through $name, so there is no operator field to set.
        (
            SopOp::AttrWrangle { .. },
            "params",
            FhdaParamValue::Float(_)
            | FhdaParamValue::Int(_)
            | FhdaParamValue::Bool(_)
            | FhdaParamValue::Vec3(_),
        ) => {}
        (SopOp::PolyReduceAttr { target_ratio, .. }, "target_ratio", FhdaParamValue::Float(r)) => {
            *target_ratio = r;
        }
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::AttrValue;

    fn fhda_channel_asset() -> FhdaAsset {
        let mut dag = SopDag::new();
        let source = dag.add_node("source", SopOp::InputPort { port_index: 0 });
        let wrangle = dag.add_node(
            "raise",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.y = @P.y + $raise;".into(),
            },
        );
        dag.connect(source, 0, wrangle, 0).unwrap();
        dag.set_display_node(wrangle).unwrap();
        let mut asset = FhdaAsset::new("Lift", dag);
        asset.inputs.push(FhdaInputPort {
            name: "source".into(),
            label: "Source mesh".into(),
            required: true,
        });
        asset.params.push(FhdaParamDef {
            key: "raise".into(),
            label: "Raise".into(),
            kind: FhdaParamType::Float,
            default: FhdaParamValue::Float(1.0),
            min: 0.0,
            max: 3.0,
            step: 0.1,
            semantic_hint: "Vertical offset in metres".into(),
            target_node: wrangle,
            target_field: "params".into(),
        });
        asset
    }

    #[test]
    fn fhda_rejects_invalid_version_and_exposed_schema_on_load() {
        let asset = fhda_channel_asset();
        let valid = serde_json::to_value(&asset).unwrap();
        let cases = [
            (
                "/format_version",
                serde_json::json!(2),
                "unsupported format version",
            ),
            (
                "/params/0/target_field",
                serde_json::json!("typo"),
                "cannot bind",
            ),
            (
                "/params/0/default",
                serde_json::json!({"Int": 2}),
                "finite Float default",
            ),
            ("/params/0/max", serde_json::json!(-3.0), "invalid range"),
            ("/params/0/key", serde_json::json!("  "), "parameter key"),
            ("/inputs/0/name", serde_json::json!(""), "input port name"),
            (
                "/dag/slots/0/node/op/InputPort/port_index",
                serde_json::json!(1),
                "undeclared input port",
            ),
        ];
        for (pointer, invalid, message) in cases {
            let mut document = valid.clone();
            *document.pointer_mut(pointer).unwrap() = invalid;
            let error = FhdaAsset::from_json(&document.to_string()).unwrap_err();
            assert!(error.to_string().contains(message), "{pointer}: {error}");
        }

        let mut duplicate = asset.clone();
        duplicate.params.push(asset.params[0].clone());
        assert!(duplicate.to_json().is_err());
        let mut stale = asset;
        stale.dag.remove_node(stale.params[0].target_node).unwrap();
        assert!(matches!(stale.to_json(), Err(SopError::NodeNotFound(_))));
    }

    #[test]
    fn fhda_load_and_cook_preserve_legacy_ports_and_channel_clamping() {
        let asset = fhda_channel_asset();
        let mut loaded = FhdaAsset::from_json(&asset.to_json().unwrap()).unwrap();
        let mut cache = SopCache::new();
        assert!(
            loaded
                .cook(&[], &BTreeMap::new(), &mut cache)
                .unwrap_err()
                .to_string()
                .contains("missing required input 'source'")
        );

        let mut geometry = GeoDetail::new();
        geometry.add_point(Vec3::new(1.0, 2.0, 3.0));
        let inputs = [Arc::new(geometry)];
        let (default, _) = loaded.cook(&inputs, &BTreeMap::new(), &mut cache).unwrap();
        assert_eq!(default.point_position(0), Vec3::new(1.0, 3.0, 3.0));
        let override_value = BTreeMap::from([("raise".into(), FhdaParamValue::Float(99.0))]);
        let (clamped, _) = loaded.cook(&inputs, &override_value, &mut cache).unwrap();
        assert_eq!(clamped.point_position(0), Vec3::new(1.0, 5.0, 3.0));
        let invalid = BTreeMap::from([("raise".into(), FhdaParamValue::Float(f32::NAN))]);
        assert!(loaded.cook(&inputs, &invalid, &mut cache).is_err());

        loaded.inputs[0].required = false;
        assert_eq!(
            loaded
                .cook(&[], &BTreeMap::new(), &mut cache)
                .unwrap()
                .0
                .point_count,
            0
        );
        loaded.inputs.clear();
        let legacy = FhdaAsset::from_json(&loaded.to_json().unwrap()).unwrap();
        let (implicit, _) = legacy.cook(&inputs, &BTreeMap::new(), &mut cache).unwrap();
        assert_eq!(implicit.point_position(0), default.point_position(0));
    }
    #[test]
    fn sop_dag_cycle_detection_merkle_cache_and_lazy_fusion() {
        let mut dag = SopDag::new();
        let n_cube = dag.add_node(
            "cube",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Cube,
                size: [2.0, 2.0, 2.0],
                segments: 4,
                rings: 4,
            },
        );
        let n_w1 = dag.add_node(
            "w1",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.y = @P.y + 1.0;".into(),
            },
        );
        let n_w2 = dag.add_node(
            "w2",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.y = @P.y * 2.0; @moisture = clamp(@P.y * 0.25, 0.0, 1.0);".into(),
            },
        );

        dag.connect(n_cube, 0, n_w1, 0).unwrap();
        dag.connect(n_w1, 0, n_w2, 0).unwrap();
        dag.set_display_node(n_w2).unwrap();

        // Cycle prevention
        assert!(matches!(
            dag.connect(n_w2, 0, n_cube, 0),
            Err(SopError::CycleDetected { .. })
        ));

        let mut cache = SopCache::new();
        let ctx = WrangleEvalContext::default();
        let (geo, report) = dag
            .cook_node_with_report(n_w2, &mut cache, &[], &ctx)
            .unwrap();
        assert_eq!(report.fused_chains, 1);
        assert_eq!(report.fused_nodes, 2);
        // Cube top (+1.0) -> (+1 + 1) * 2 = +4.0
        assert!((geo.point_position(2).y - 4.0).abs() < 1e-5);

        // Second cook hits 256-bit Merkle cache
        let (_geo2, report2) = dag
            .cook_node_with_report(n_w2, &mut cache, &[], &ctx)
            .unwrap();
        assert_eq!(report2.cooked_nodes, 0);
        assert!(report2.cache_hits >= 1);
    }

    #[test]
    fn cook_cache_tracks_wrangle_parameters_and_time() {
        let mut dag = SopDag::new();
        let cube = dag.add_node(
            "cube",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Cube,
                size: [2.0; 3],
                segments: 4,
                rings: 4,
            },
        );
        let wrangle = dag.add_node(
            "offset",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.y = @P.y + $offset + @Time;".into(),
            },
        );
        dag.connect(cube, 0, wrangle, 0).unwrap();
        let output = dag.add_node("output", SopOp::Merge);
        dag.connect(wrangle, 0, output, 0).unwrap();

        let mut cache = SopCache::new();
        let mut ctx = WrangleEvalContext::default();
        let (initial, initial_report) = dag
            .cook_node_with_report(output, &mut cache, &[], &ctx)
            .unwrap();

        ctx.params.insert("offset".into(), 2.0);
        let (tuned, tuned_report) = dag
            .cook_node_with_report(output, &mut cache, &[], &ctx)
            .unwrap();
        assert_eq!(tuned.point_position(0).y, initial.point_position(0).y + 2.0);
        assert_ne!(tuned_report.output_hash, initial_report.output_hash);
        assert_eq!(tuned_report.cache_hits, 1, "reuse the upstream primitive");

        ctx.time = 3.0;
        let (timed, timed_report) = dag
            .cook_node_with_report(output, &mut cache, &[], &ctx)
            .unwrap();
        assert_eq!(timed.point_position(0).y, tuned.point_position(0).y + 3.0);
        assert_ne!(timed_report.output_hash, tuned_report.output_hash);
        let (repeated, repeat_report) = dag
            .cook_node_with_report(output, &mut cache, &[], &ctx)
            .unwrap();
        assert!(Arc::ptr_eq(&repeated, &timed));
        assert_eq!(repeat_report.cooked_nodes, 0);
    }

    #[test]
    fn cook_cache_tracks_input_and_locked_geometry_content() {
        let mut dag = SopDag::new();
        let input = dag.add_node("input", SopOp::InputPort { port_index: 0 });
        let output = dag.add_node("output", SopOp::Merge);
        dag.connect(input, 0, output, 0).unwrap();

        let mut original = GeoDetail::new();
        original.add_point(Vec3::ZERO);
        original.add_point(Vec3::X);
        original.add_point(Vec3::X * 2.0);
        original.ensure_attr(
            AttrDomain::Point,
            "wetness",
            AttrType::F32,
            AttrInterpRule::Lerp,
        );
        let original = Arc::new(original);
        let mut edited = Arc::clone(&original);
        Arc::make_mut(&mut edited).set_point_position(1, Vec3::Y);
        let mut painted = Arc::clone(&edited);
        Arc::make_mut(&mut painted)
            .point_attrs
            .get_mut("wetness")
            .unwrap()
            .set_value(1, AttrValue::F32(0.5));
        let mut cache = SopCache::new();
        let ctx = WrangleEvalContext::default();

        for locked in [false, true] {
            let mut cook = |source: &Arc<GeoDetail>| {
                let external_inputs = if locked {
                    dag.set_lock(input, true, Some(Arc::clone(source))).unwrap();
                    &[]
                } else {
                    std::slice::from_ref(source)
                };
                dag.cook_node_with_report(output, &mut cache, external_inputs, &ctx)
                    .unwrap()
            };
            let (before, before_report) = cook(&original);
            let (after, after_report) = cook(&edited);
            assert_eq!(before.point_position(1), Vec3::X);
            assert_eq!(after.point_position(1), Vec3::Y);
            assert_ne!(before_report.output_hash, after_report.output_hash);
            let (painted_geo, painted_report) = cook(&painted);
            assert_eq!(painted_geo.point_position(1), Vec3::Y);
            assert_eq!(
                painted_geo.point_attrs["wetness"].get_value(1, &painted_geo.interner),
                Some(AttrValue::F32(0.5))
            );
            assert_ne!(after_report.output_hash, painted_report.output_hash);
        }
    }

    #[test]
    fn sop_voronoi_fracture_rock_forge_poly_reduce_and_fhda_roundtrip() {
        let mut dag = SopDag::new();
        let n_rock = dag.add_node(
            "rock",
            SopOp::RockForgeSop {
                archetype: RockArchetype::ColumnarBasalt,
                radius_m: 1.5,
                height_m: 2.0,
                subdivisions: 6,
                seed: 42,
                fractured: false,
            },
        );
        let n_frac = dag.add_node(
            "shatter",
            SopOp::VoronoiFracture {
                cell_count: 5,
                seed: 99,
                interior_material_id: 7,
                explode_offset: 0.2,
            },
        );
        let n_uv = dag.add_node(
            "uv",
            SopOp::AutoUv {
                scale: 1.0,
                padding: 0.05,
                mode: Default::default(),
            },
        );
        dag.connect(n_rock, 0, n_frac, 0).unwrap();
        dag.connect(n_frac, 0, n_uv, 0).unwrap();
        dag.set_display_node(n_uv).unwrap();

        let mut asset = FhdaAsset::new("BasaltShatterRock", dag);
        asset.params.push(FhdaParamDef {
            key: "cell_count".into(),
            label: "Voronoi Shards".into(),
            kind: FhdaParamType::Int,
            default: FhdaParamValue::Int(5),
            min: 2.0,
            max: 32.0,
            step: 1.0,
            semantic_hint: "Number of tectonic fracture shards".into(),
            target_node: n_frac,
            target_field: "cell_count".into(),
        });

        let json = asset.to_json().expect("serialize .fhda");
        let loaded = FhdaAsset::from_json(&json).expect("deserialize .fhda");

        let mut cache = SopCache::new();
        let mut overrides = BTreeMap::new();
        overrides.insert("cell_count".into(), FhdaParamValue::Int(4));
        let (geo, _) = loaded.cook(&[], &overrides, &mut cache).expect("cook fhda");
        assert!(geo.prim_count > 10);
        assert!(geo.prim_attrs.contains_key("fracture_piece_id"));

        // Also verify PolyReduceAttr + Scatter + CopyToPoints + VDB pipeline
        let mut pipe = SopDag::new();
        let cube = pipe.add_node(
            "cube",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Cube,
                size: [2.0, 2.0, 2.0],
                segments: 2,
                rings: 2,
            },
        );
        let vdb = pipe.add_node(
            "to_vdb",
            SopOp::VdbFromPolygons {
                voxel_size: 0.25,
                half_band_voxels: 3.0,
                name: "surface".into(),
            },
        );
        let conv = pipe.add_node(
            "conv",
            SopOp::ConvertVdb {
                transfer_attrs: false,
            },
        );
        let red = pipe.add_node(
            "reduce",
            SopOp::PolyReduceAttr {
                target_ratio: 0.5,
                attr_weight: 2.0,
                crease_lock_weight: 10.0,
            },
        );
        pipe.connect(cube, 0, vdb, 0).unwrap();
        pipe.connect(vdb, 0, conv, 0).unwrap();
        pipe.connect(conv, 0, red, 0).unwrap();
        pipe.set_display_node(red).unwrap();
        let reduced = pipe
            .cook(&mut cache, &[], &WrangleEvalContext::default())
            .unwrap();
        assert!(reduced.prim_count >= 4);
    }

    #[test]
    fn sop_all_operators_merge_csg_scatter_copy_vdb_combine_transfer_bypass_lock() {
        let mut dag = SopDag::new();
        let box_a = dag.add_node(
            "box_a",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Cube,
                size: [2.0, 2.0, 2.0],
                segments: 2,
                rings: 2,
            },
        );
        let box_b = dag.add_node(
            "box_b",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Cube,
                size: [2.0, 2.0, 2.0],
                segments: 2,
                rings: 2,
            },
        );
        let xform_b = dag.add_node(
            "xform_b",
            SopOp::Transform {
                translate: [1.0, 0.0, 0.0],
                rotate_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
        );
        let csg = dag.add_node(
            "csg_diff",
            SopOp::BooleanCsg {
                op: BooleanOp::Difference,
            },
        );
        let scatter = dag.add_node(
            "scatter",
            SopOp::Scatter {
                count: 6,
                min_radius: 0.1,
                seed: 7,
                viability_attr: None,
                min_viability: 0.0,
            },
        );
        let proto = dag.add_node(
            "proto",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Sphere,
                size: [0.3, 0.3, 0.3],
                segments: 6,
                rings: 4,
            },
        );
        let copy_packed = dag.add_node(
            "copy_packed",
            SopOp::CopyToPoints {
                mode: CopyToPointsMode::Packed(PackedGeoKind::Geometry),
                align_to_normal: true,
            },
        );
        let copy_real = dag.add_node(
            "copy_real",
            SopOp::CopyToPoints {
                mode: CopyToPointsMode::Realized,
                align_to_normal: true,
            },
        );
        let vdb_a = dag.add_node(
            "vdb_a",
            SopOp::VdbFromPolygons {
                voxel_size: 0.25,
                half_band_voxels: 3.0,
                name: "a".into(),
            },
        );
        let vdb_b = dag.add_node(
            "vdb_b",
            SopOp::VdbFromPolygons {
                voxel_size: 0.25,
                half_band_voxels: 3.0,
                name: "b".into(),
            },
        );
        let vdb_sub = dag.add_node(
            "vdb_sub",
            SopOp::VdbCombine {
                op: VdbCombineOp::Subtract,
            },
        );
        let vdb_adv = dag.add_node(
            "vdb_adv",
            SopOp::VdbAdvect {
                curl_scale: 0.15,
                freq: 1.0,
                dt: 0.05,
                sharp_preserve: 0.5,
            },
        );
        let vdb_conv = dag.add_node(
            "vdb_conv",
            SopOp::ConvertVdb {
                transfer_attrs: true,
            },
        );
        let transfer = dag.add_node(
            "xfer",
            SopOp::AttrTransfer {
                domain: AttrDomain::Point,
                attrs: vec!["moisture".into()],
                radius: 2.0,
                max_samples: 3,
            },
        );
        let wrangle_spatial = dag.add_node(
            "spatial_w",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@moisture = clamp(xyzdist(@P) + nearpoints(@P, 1.5) * 0.01, 0.0, 1.0);"
                    .into(),
            },
        );
        let merge = dag.add_node("merge", SopOp::Merge);

        dag.connect(box_b, 0, xform_b, 0).unwrap();
        dag.connect(box_a, 0, csg, 0).unwrap();
        dag.connect(xform_b, 0, csg, 1).unwrap();
        dag.connect(csg, 0, scatter, 0).unwrap();
        dag.connect(proto, 0, copy_packed, 0).unwrap();
        dag.connect(scatter, 0, copy_packed, 1).unwrap();
        dag.connect(proto, 0, copy_real, 0).unwrap();
        dag.connect(scatter, 0, copy_real, 1).unwrap();

        dag.connect(box_a, 0, vdb_a, 0).unwrap();
        dag.connect(xform_b, 0, vdb_b, 0).unwrap();
        dag.connect(vdb_a, 0, vdb_sub, 0).unwrap();
        dag.connect(vdb_b, 0, vdb_sub, 1).unwrap();
        dag.connect(vdb_sub, 0, vdb_adv, 0).unwrap();
        dag.connect(vdb_adv, 0, vdb_conv, 0).unwrap();
        dag.connect(box_a, 0, vdb_conv, 1).unwrap();

        dag.connect(box_a, 0, wrangle_spatial, 0).unwrap();
        dag.connect(vdb_conv, 0, transfer, 0).unwrap();
        dag.connect(wrangle_spatial, 0, transfer, 1).unwrap();

        dag.connect(copy_packed, 0, merge, 0).unwrap();
        dag.connect(copy_real, 0, merge, 0).unwrap();
        dag.connect(transfer, 0, merge, 0).unwrap();
        dag.set_display_node(merge).unwrap();

        let mut cache = SopCache::new();
        let ctx = WrangleEvalContext::default();
        let merged = dag.cook(&mut cache, &[], &ctx).unwrap();
        assert!(!merged.packed_payloads.is_empty());
        assert!(merged.prim_count > 10);

        // Verify bypass and lock flags
        dag.set_bypass(xform_b, true).unwrap();
        let bypassed = dag
            .cook_node_with_report(xform_b, &mut cache, &[], &ctx)
            .unwrap()
            .0;
        assert!((bypassed.point_position(0).x - (-1.0)).abs() < 1e-5);

        let lock_geo = Arc::new(GeoDetail::from_polymesh(&primitive_cube(4.0)));
        dag.set_lock(xform_b, true, Some(lock_geo)).unwrap();
        let locked_out = dag
            .cook_node_with_report(xform_b, &mut cache, &[], &ctx)
            .unwrap()
            .0;
        assert!((locked_out.point_position(0).x - (-2.0)).abs() < 1e-5);
    }

    fn point_geo(p: Vec3) -> GeoDetail {
        let mut geo = GeoDetail::new();
        geo.add_point(p);
        geo
    }

    /// `input 0 -> transform(+x) -> output`, returning the DAG and the three nodes.
    fn shift_dag(x: f32) -> (SopDag, [SopNodeId; 3]) {
        let mut dag = SopDag::new();
        let input = dag.add_node("in", SopOp::InputPort { port_index: 0 });
        let shift = dag.add_node(
            "shift",
            SopOp::Transform {
                translate: [x, 0.0, 0.0],
                rotate_deg: [0.0, 90.0, 0.0],
                scale: [1.0; 3],
            },
        );
        let out = dag.add_node("out", SopOp::Merge);
        dag.connect(input, 0, shift, 0).unwrap();
        dag.connect(shift, 0, out, 0).unwrap();
        (dag, [input, shift, out])
    }

    #[test]
    fn cook_cache_is_never_stale_for_edited_dropped_or_locked_inputs() {
        let (mut dag, [input, _, out]) = shift_dag(1.0);
        let ctx = WrangleEvalContext::default();
        let mut cache = SopCache::new();
        let check = |dag: &SopDag, cache: &mut SopCache, ext: &[Arc<GeoDetail>]| {
            let (got, report) = dag.cook_node_with_report(out, cache, ext, &ctx).unwrap();
            let (cold, _) = dag
                .cook_node_with_report(out, &mut SopCache::new(), ext, &ctx)
                .unwrap();
            assert_eq!(got, cold);
            assert_eq!(
                report.output_hash,
                Some(dag.node_merkle_hash(out, ext).unwrap())
            );
            report.cooked_nodes
        };

        // Edited through the same `Arc` variable between cooks.
        let mut ext = [Arc::new(point_geo(Vec3::ZERO))];
        for i in 0..20 {
            if let Some(geo) = Arc::get_mut(&mut ext[0]) {
                geo.set_point_position(0, Vec3::Y * i as f32);
            } else {
                Arc::make_mut(&mut ext[0]).set_point_position(0, Vec3::Y * i as f32);
            }
            assert!(check(&dag, &mut cache, &ext) > 0);
            assert_eq!(check(&dag, &mut cache, &ext), 0);
        }
        // Dropped and reallocated, where the allocator likes to reuse addresses.
        drop(ext);
        for i in 0..500 {
            let ext = [Arc::new(point_geo(Vec3::Z * (i + 1) as f32))];
            assert!(check(&dag, &mut cache, &ext) > 0);
        }
        // Equal content in another allocation still hits.
        let twin = [Arc::new(point_geo(Vec3::Z))];
        assert_eq!(check(&dag, &mut cache, &twin), 0);
        // Missing and empty inputs, and swapped order.
        check(&dag, &mut cache, &[]);
        check(&dag, &mut cache, &[Arc::new(GeoDetail::new())]);

        // Locked snapshots: replaced, edited in place, unlocked.
        for i in 0..20 {
            let snapshot = Arc::new(point_geo(Vec3::X * (100 + i) as f32));
            dag.set_lock(input, true, Some(snapshot)).unwrap();
            assert!(check(&dag, &mut cache, &twin) > 0);
            let locked = dag.get_node_mut(input).unwrap().locked_geo.as_mut();
            Arc::make_mut(locked.unwrap()).set_point_position(0, Vec3::X * (200 + i) as f32);
            assert!(check(&dag, &mut cache, &twin) > 0);
            assert_eq!(check(&dag, &mut cache, &twin), 0);
        }
        dag.set_lock(input, false, None).unwrap();
        check(&dag, &mut cache, &twin);
    }

    #[test]
    fn cook_key_covers_ports_and_non_finite_settings() {
        let mut dag = SopDag::new();
        let input = dag.add_node("in", SopOp::InputPort { port_index: 0 });
        let copy = dag.add_node(
            "copy",
            SopOp::CopyToPoints {
                mode: CopyToPointsMode::Realized,
                align_to_normal: false,
            },
        );
        let ext = [Arc::new(point_geo(Vec3::X))];
        let mut other = dag.clone();
        dag.connect(input, 0, copy, 0).unwrap();
        other.connect(input, 0, copy, 1).unwrap();
        assert_ne!(
            dag.node_merkle_hash(copy, &ext).unwrap(),
            other.node_merkle_hash(copy, &ext).unwrap()
        );

        let keys: BTreeSet<_> = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0]
            .into_iter()
            .map(|x| {
                let (dag, [_, _, out]) = shift_dag(x);
                dag.node_merkle_hash(out, &ext).unwrap()
            })
            .collect();
        assert_eq!(keys.len(), 5);
    }

    #[test]
    fn cook_cache_stays_under_its_limit_and_evicted_results_recook_identically() {
        let ext = [Arc::new(GeoDetail::from_polymesh(&primitive_uv_sphere(
            1.0, 16, 8,
        )))];
        let ctx = WrangleEvalContext::default();
        let limit = 40 * resident_bytes(&ext[0]);
        let mut cache = SopCache::with_byte_limit(limit);
        let cook = |cache: &mut SopCache, i: usize| {
            let (dag, [_, _, out]) = shift_dag(i as f32);
            dag.cook_node_with_report(out, cache, &ext, &ctx).unwrap()
        };
        let first: Vec<_> = (0..10).map(|i| cook(&mut cache, i).0).collect();
        for i in 0..1000 {
            cook(&mut cache, i);
            assert!(cache.bytes() <= limit);
            assert_eq!(cache.len(), cache.by_age.len());
        }
        assert!(cache.evictions > 900);
        assert_eq!(cook(&mut cache, 999).1.cooked_nodes, 0, "newest is kept");
        for (i, before) in first.iter().enumerate() {
            let (again, report) = cook(&mut cache, i);
            assert!(report.cooked_nodes > 0, "oldest was evicted");
            assert_eq!(&again, before);
        }
        let sum: usize = cache.entries.values().map(|e| e.bytes).sum();
        assert_eq!(cache.bytes(), sum);

        // Recently used beats recently made.
        cache.clear();
        assert_eq!((cache.len(), cache.bytes()), (0, 0));
        let one = resident_bytes(&ext[0]);
        cache.set_byte_limit(2 * one);
        let keys = [1u64, 2, 3].map(|k| MerkleHash([k; 4]));
        cache.insert(keys[0], Arc::clone(&ext[0]));
        cache.insert(keys[1], Arc::clone(&ext[0]));
        assert!(cache.get(&keys[0]).is_some());
        cache.insert(keys[2], Arc::clone(&ext[0]));
        assert!(cache.get(&keys[1]).is_none());
        assert!(cache.get(&keys[0]).is_some() && cache.get(&keys[2]).is_some());

        // Even with no room at all a cook runs every node once, and keeps nothing.
        let mut none = SopCache::with_byte_limit(0);
        let mut dag = SopDag::new();
        let mut last = dag.add_node("in", SopOp::InputPort { port_index: 0 });
        for _ in 0..8 {
            let merge = dag.add_node("double", SopOp::Merge);
            dag.connect(last, 0, merge, 0).unwrap();
            dag.connect(last, 0, merge, 0).unwrap();
            last = merge;
        }
        let point = [Arc::new(point_geo(Vec3::X))];
        let (geo, report) = dag
            .cook_node_with_report(last, &mut none, &point, &ctx)
            .unwrap();
        assert_eq!((geo.point_count, report.cooked_nodes), (256, 9));
        assert!(none.is_empty());
    }

    /// `cargo test -p foreplay-polyamour --release --lib cook_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn cook_bench_unchanged_200k() {
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let sphere = GeoDetail::from_polymesh(&primitive_uv_sphere(1.0, 448, 224));
        let ext = [Arc::new(sphere)];
        let mut dag = SopDag::new();
        let input = dag.add_node("in", SopOp::InputPort { port_index: 0 });
        let xf = dag.add_node(
            "xf",
            SopOp::Transform {
                translate: [0.0, 1.0, 0.0],
                rotate_deg: [0.0, 30.0, 0.0],
                scale: [1.0; 3],
            },
        );
        dag.connect(input, 0, xf, 0).unwrap();
        let ctx = WrangleEvalContext::default();
        let mut cache = SopCache::new();
        let t = std::time::Instant::now();
        dag.cook_node_with_report(xf, &mut cache, &ext, &ctx)
            .unwrap();
        println!("cold cook 199,808 tris: {:.3} ms", ms(t));
        for label in ["warm cook, same Arc", "warm cook, repeat"] {
            let t = std::time::Instant::now();
            let (_, r) = dag
                .cook_node_with_report(xf, &mut cache, &ext, &ctx)
                .unwrap();
            println!("{label}: {:.4} ms (cooked {})", ms(t), r.cooked_nodes);
        }
        let copy = [Arc::new((*ext[0]).clone())];
        let t = std::time::Instant::now();
        let (_, r) = dag
            .cook_node_with_report(xf, &mut cache, &copy, &ctx)
            .unwrap();
        println!(
            "warm cook, equal copy: {:.3} ms (cooked {})",
            ms(t),
            r.cooked_nodes
        );
    }
}
