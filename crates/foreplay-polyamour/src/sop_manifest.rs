// SPDX-License-Identifier: MPL-2.0
//! Operator contract / manifest (`foreplay-polyamour::sop_manifest`).
//!
//! Every [`SopOp`] describes itself with a [`SopOpManifest`]: its ports, which element domains
//! and attributes it reads and writes, what it does to topology, how far it looks around each
//! element (halo), which inputs feed its cache key, how attributes are carried when elements are
//! created, whether a GPU path matches the CPU result, and a rough cost class.
//!
//! The manifest is the single place the rest of the system asks "what does this node do?":
//!
//! * the cook trace and node-info report use it to say which node last wrote an attribute,
//! * piece-local recook and compiled cook regions use `halo` + `topology` to decide what may be
//!   recooked independently,
//! * editor UIs use the port list to validate wiring,
//! * new topology operators declare `emits_topo_delta` and return a
//!   [`crate::topo_delta::TopoDelta`].
//!
//! `writes` lists values the operator *authors*. Pure copies (merge, copy-to-points prototype
//! attributes) are not writes, so provenance points at the node that produced the value.
//!
//! `cache_key_params` is not hand-written: the DAG hashes the full serialised operator, so the
//! list is derived from the serialised field names and cannot drift from the real cache key.
//!
//! Adding a `SopOp` variant fails to compile until it has a manifest arm here; add its kind
//! name to [`SOP_OP_KINDS`] as well (the coverage test checks both directions).
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{AttrDomain, GroupDomain};
use crate::sop_dag::{CopyToPointsMode, SopOp};
use crate::sop_topology_ops::{ConnectivityBy, PathCost};
use crate::wrangle_vm::CompiledWrangle;
use serde::{Deserialize, Serialize};

/// Kind names of every [`SopOp`] variant, in declaration order.
pub const SOP_OP_KINDS: &[&str] = &[
    "InputPort",
    "PrimitiveGen",
    "Merge",
    "Transform",
    "BooleanCsg",
    "Scatter",
    "CopyToPoints",
    "VdbFromPolygons",
    "VdbCombine",
    "VdbAdvect",
    "ConvertVdb",
    "VoronoiFracture",
    "RockForgeSop",
    "RockRecipeSop",
    "AttrWrangle",
    "AttrTransfer",
    "PolyReduceAttr",
    "AutoUv",
    "Connectivity",
    "FindShortestPath",
    "PolyBevel",
    "PolyExtrude",
    "PolyBridge",
    "PolyFill",
    "Subdivide",
    "Remesh",
    "SdfMorph",
    "ConvertVdbAdaptive",
    "RbdMaterialFracture",
    "Resample",
    "Sweep",
    "Loft",
    "LoopCut",
    "Knife",
    "SurfaceWalk",
    "CurveAnimate",
    "BlendShapes",
    "SequenceBlend",
    "ConvexDecompose",
    "Bevel",
    "Extrude",
    "AutoSeam",
    "UvFlatten",
    "UvLayout",
    "CornerNormals",
    "AttrPromote",
    "SurfaceTransfer",
    "GroupConvert",
    "Fuse",
    "Clean",
    "Measure",
    "FitAlign",
    "RestoreFit",
    "InstanceCopy",
    "ScatterAlign",
    "ForEach",
    "BuildingShell",
    "SolidBoolean",
];

/// One input or output port.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortSpec {
    pub name: String,
    /// The cook fails with `MissingInput` if a required input is not wired.
    pub required: bool,
    /// The port accepts any number of wires (only `Merge` today).
    pub multi: bool,
}

impl PortSpec {
    fn req(name: &str) -> Self {
        Self {
            name: name.into(),
            required: true,
            multi: false,
        }
    }
    fn opt(name: &str) -> Self {
        Self {
            name: name.into(),
            required: false,
            multi: false,
        }
    }
}

/// Which attribute(s) of a domain an operator touches.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AttrName {
    /// A fixed attribute name.
    Named(String),
    /// Any/all attributes of the domain (e.g. merge, copy, wrangle code not analysed).
    Any,
}

/// A read or write of an attribute on one domain.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AttrAccess {
    pub domain: AttrDomain,
    pub name: AttrName,
}

impl AttrAccess {
    fn named(domain: AttrDomain, name: &str) -> Self {
        Self {
            domain,
            name: AttrName::Named(name.into()),
        }
    }
    fn any(domain: AttrDomain) -> Self {
        Self {
            domain,
            name: AttrName::Any,
        }
    }
}

/// What the operator does to element topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopologyEffect {
    /// Element counts and connectivity pass through unchanged (attributes may change).
    None,
    /// Appends elements; existing elements keep their indices.
    Adds,
    /// Deletes elements; survivors may be renumbered.
    Removes,
    /// Rebuilds connectivity from the input (simplify, boolean, fracture, VDB round-trip).
    Rewires,
    /// Ignores input topology and produces fresh geometry (generators, external inputs).
    Generates,
}

/// How far from an element the operator reads to compute that element.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Halo {
    /// Each element depends only on itself (element-wise; trivially piece-local).
    None,
    /// Element plus its immediate topological neighbours.
    OneRing,
    /// Everything within a world-space radius (metres).
    Radius(f32),
    /// The whole connected piece the element belongs to.
    Component,
    /// The whole input (global solve, ordering, packing).
    Global,
}

/// What the cache key depends on besides the operator's own parameters and upstream hashes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheKeyInput {
    /// The wrangle evaluation context (time, seed, `$params`).
    WrangleContext,
    /// Geometry supplied by the host at cook time on this external port.
    ExternalInput(usize),
}

/// How attributes are carried when elements are created, merged or rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InterpPolicy {
    /// Attributes pass through untouched (topology unchanged).
    PassThrough,
    /// Each attribute follows its `AttrInterpRule` from `GeoDetail::attr_interp_rules`.
    PerAttrRule,
    /// Created elements copy attributes from a single source element.
    CopySource,
    /// Only the canonical schema survives; other attributes are dropped.
    CanonicalOnly,
    /// Generator: attributes are written fresh; nothing is inherited.
    Fresh,
}

/// A kind of custom data that reaches the output (see [`SopOpManifest::carries`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CarriedData {
    Attrs(AttrDomain),
    Groups(GroupDomain),
}

/// Whether a GPU implementation exists and matches the CPU result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuParity {
    /// CPU only.
    CpuOnly,
    /// A GPU path exists and is bit-compatible within the documented tolerance.
    Matched,
    /// The operator lowers into a fused element-wise kernel that can run on either side.
    Fusible,
}

/// Rough asymptotic cost in the number of input elements `n` (or voxels for volumes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CostClass {
    Constant,
    Linear,
    NLogN,
    Superlinear,
    /// Proportional to active voxels / bricks.
    Volumetric,
}

/// The operator contract every [`SopOp`] returns from [`SopOp::manifest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SopOpManifest {
    pub kind: String,
    pub inputs: Vec<PortSpec>,
    pub outputs: Vec<PortSpec>,
    pub reads: Vec<AttrAccess>,
    pub writes: Vec<AttrAccess>,
    pub topology: TopologyEffect,
    /// True when the operator reports a non-identity [`crate::topo_delta::TopoDelta`] for its
    /// cook. Operators with `topology == None` imply the identity delta.
    pub emits_topo_delta: bool,
    pub halo: Halo,
    /// Serialised parameter names hashed into the cache key (derived, never hand-written).
    pub cache_key_params: Vec<String>,
    pub cache_key_extra: Vec<CacheKeyInput>,
    pub interp: InterpPolicy,
    /// Custom attributes and groups that survive, per input port. Whatever is not listed for an
    /// input is dropped by the operator. A test cooks every operator against this list.
    #[serde(default)]
    pub carries: Vec<Vec<CarriedData>>,
    pub gpu: GpuParity,
    pub cost: CostClass,
}

impl SopOpManifest {
    /// Custom data of input `port` that survives (extra ports of a list input follow the last).
    pub fn carries_from(&self, port: usize) -> &[CarriedData] {
        self.carries
            .get(port)
            .or(self.carries.last())
            .map_or(&[], Vec::as_slice)
    }

    /// Domains the operator reads from (deduplicated, sorted).
    pub fn domains_read(&self) -> Vec<AttrDomain> {
        let mut d: Vec<_> = self.reads.iter().map(|a| a.domain).collect();
        d.sort();
        d.dedup();
        d
    }

    /// Domains the operator writes to (deduplicated, sorted).
    pub fn domains_written(&self) -> Vec<AttrDomain> {
        let mut d: Vec<_> = self.writes.iter().map(|a| a.domain).collect();
        d.sort();
        d.dedup();
        d
    }

    /// True if the operator writes `name` on `domain` (explicitly or via a wildcard).
    pub fn writes_attr(&self, domain: AttrDomain, name: &str) -> bool {
        self.writes.iter().any(|w| {
            w.domain == domain
                && match &w.name {
                    AttrName::Any => true,
                    AttrName::Named(n) => n == name,
                }
        })
    }

    /// True if the result for an element can be computed from that element's piece alone.
    pub fn is_piece_local(&self) -> bool {
        matches!(
            self.halo,
            Halo::None | Halo::OneRing | Halo::Component | Halo::Radius(_)
        ) && !matches!(self.topology, TopologyEffect::Generates)
    }
}

use AttrDomain::{Detail, Point, Primitive as Prim, Vertex};

fn n(domain: AttrDomain, name: &str) -> AttrAccess {
    AttrAccess::named(domain, name)
}

/// Canonical schema written by operators that build a fresh `GeoDetail` (every column
/// `GeoDetail::new` creates, even those left at their defaults).
fn canonical_mesh_writes() -> Vec<AttrAccess> {
    vec![
        n(Point, "P"),
        n(Vertex, "point_ref"),
        n(Vertex, "uv0"),
        n(Vertex, "uv1"),
        n(Vertex, "N"),
        n(Vertex, "tangent"),
        n(Prim, "material_id"),
        n(Prim, "hole_flag"),
        n(Prim, "smooth"),
        n(Prim, "fracture_piece_id"),
        n(Detail, "seed"),
    ]
}

fn with_canonical(extra: &[AttrAccess]) -> Vec<AttrAccess> {
    let mut v = canonical_mesh_writes();
    v.extend_from_slice(extra);
    v
}

/// Reads shared by the `sop_modeling` kernels: positions, connectivity, the `smooth` flag for
/// normal recompute, and every point / vertex / primitive attribute as an interpolation source
/// for created elements.
fn modeling_reads(extra: &[AttrAccess]) -> Vec<AttrAccess> {
    let mut v = vec![
        n(Point, "P"),
        n(Vertex, "point_ref"),
        n(Prim, "smooth"),
        AttrAccess::any(Point),
        AttrAccess::any(Vertex),
        AttrAccess::any(Prim),
    ];
    v.extend_from_slice(extra);
    v
}

/// Curves rebuilt from curves: points, primitives and their groups, but no corner data.
fn curve_carry() -> Vec<CarriedData> {
    vec![
        CarriedData::Attrs(Point),
        CarriedData::Attrs(Prim),
        CarriedData::Attrs(Detail),
        CarriedData::Groups(GroupDomain::Point),
        CarriedData::Groups(GroupDomain::Prim),
    ]
}

/// Every kind of custom data a geometry can hold.
pub(crate) fn carry_everything() -> Vec<CarriedData> {
    use CarriedData::{Attrs, Groups};
    vec![
        Attrs(Point),
        Attrs(Vertex),
        Attrs(Prim),
        Attrs(Detail),
        Groups(GroupDomain::Point),
        Groups(GroupDomain::Edge),
        Groups(GroupDomain::Prim),
    ]
}

fn all_domains() -> Vec<AttrAccess> {
    vec![
        AttrAccess::any(Point),
        AttrAccess::any(Vertex),
        AttrAccess::any(Prim),
        AttrAccess::any(Detail),
    ]
}

/// Field names of the serialised operator payload (these are exactly what the cache hashes).
fn serialized_param_names(op: &SopOp) -> Vec<String> {
    let Ok(value) = serde_json::to_value(op) else {
        return Vec::new();
    };
    // Externally tagged: `"Merge"` (unit) or `{ "Kind": { field: .. } }`.
    let mut names = match value {
        serde_json::Value::Object(map) => map
            .into_iter()
            .next()
            .map(|(_, inner)| match inner {
                serde_json::Value::Object(fields) => fields.keys().cloned().collect(),
                serde_json::Value::Null => Vec::new(),
                _ => vec!["value".to_string()],
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    names.sort();
    names
}

/// Chart id and the numbers every UV node leaves behind.
fn uv_chart_writes() -> Vec<AttrAccess> {
    let mut w = vec![AttrAccess::named(
        AttrDomain::Primitive,
        crate::uv_chain::CHART_ATTR,
    )];
    w.extend(
        crate::uv_chain::REPORT_ATTRS
            .iter()
            .map(|a| AttrAccess::named(AttrDomain::Detail, a)),
    );
    w
}

impl SopOp {
    /// Stable kind name of this operator (one of [`SOP_OP_KINDS`]).
    pub fn kind_name(&self) -> &'static str {
        match self {
            SopOp::InputPort { .. } => "InputPort",
            SopOp::PrimitiveGen { .. } => "PrimitiveGen",
            SopOp::Merge => "Merge",
            SopOp::Transform { .. } => "Transform",
            SopOp::BooleanCsg { .. } => "BooleanCsg",
            SopOp::Scatter { .. } => "Scatter",
            SopOp::CopyToPoints { .. } => "CopyToPoints",
            SopOp::VdbFromPolygons { .. } => "VdbFromPolygons",
            SopOp::VdbCombine { .. } => "VdbCombine",
            SopOp::VdbAdvect { .. } => "VdbAdvect",
            SopOp::ConvertVdb { .. } => "ConvertVdb",
            SopOp::VoronoiFracture { .. } => "VoronoiFracture",
            SopOp::RockForgeSop { .. } => "RockForgeSop",
            SopOp::RockRecipeSop { .. } => "RockRecipeSop",
            SopOp::AttrWrangle { .. } => "AttrWrangle",
            SopOp::AttrTransfer { .. } => "AttrTransfer",
            SopOp::PolyReduceAttr { .. } => "PolyReduceAttr",
            SopOp::AutoUv { .. } => "AutoUv",
            SopOp::Connectivity { .. } => "Connectivity",
            SopOp::FindShortestPath { .. } => "FindShortestPath",
            SopOp::PolyBevel(_) => "PolyBevel",
            SopOp::PolyExtrude(_) => "PolyExtrude",
            SopOp::PolyBridge(_) => "PolyBridge",
            SopOp::PolyFill(_) => "PolyFill",
            SopOp::Subdivide(_) => "Subdivide",
            SopOp::Remesh { .. } => "Remesh",
            SopOp::SdfMorph { .. } => "SdfMorph",
            SopOp::ConvertVdbAdaptive { .. } => "ConvertVdbAdaptive",
            SopOp::RbdMaterialFracture { .. } => "RbdMaterialFracture",
            SopOp::Resample(_) => "Resample",
            SopOp::Sweep(_) => "Sweep",
            SopOp::Loft(_) => "Loft",
            SopOp::LoopCut(_) => "LoopCut",
            SopOp::Knife(_) => "Knife",
            SopOp::SurfaceWalk(_) => "SurfaceWalk",
            SopOp::CurveAnimate(_) => "CurveAnimate",
            SopOp::BlendShapes(_) => "BlendShapes",
            SopOp::SequenceBlend(_) => "SequenceBlend",
            SopOp::ConvexDecompose(_) => "ConvexDecompose",
            SopOp::Bevel(_) => "Bevel",
            SopOp::Extrude(_) => "Extrude",
            SopOp::AutoSeam(_) => "AutoSeam",
            SopOp::UvFlatten(_) => "UvFlatten",
            SopOp::UvLayout(_) => "UvLayout",
            SopOp::CornerNormals(_) => "CornerNormals",
            SopOp::AttrPromote(_) => "AttrPromote",
            SopOp::SurfaceTransfer(_) => "SurfaceTransfer",
            SopOp::GroupConvert(_) => "GroupConvert",
            SopOp::Fuse(_) => "Fuse",
            SopOp::Clean(_) => "Clean",
            SopOp::Measure(_) => "Measure",
            SopOp::FitAlign(_) => "FitAlign",
            SopOp::RestoreFit(_) => "RestoreFit",
            SopOp::InstanceCopy(_) => "InstanceCopy",
            SopOp::ScatterAlign(_) => "ScatterAlign",
            SopOp::ForEach(_) => "ForEach",
            SopOp::BuildingShell(_) => "BuildingShell",
            SopOp::SolidBoolean(_) => "SolidBoolean",
        }
    }

    /// Number of leading input ports that must be wired (equals the manifest's required ports;
    /// cheap enough to ask on every cook).
    pub fn required_inputs(&self) -> usize {
        match self {
            SopOp::InputPort { .. }
            | SopOp::PrimitiveGen { .. }
            | SopOp::Merge
            | SopOp::RockForgeSop { .. }
            | SopOp::RockRecipeSop { .. } => 0,
            SopOp::BooleanCsg { .. }
            | SopOp::SolidBoolean(_)
            | SopOp::CopyToPoints { .. }
            | SopOp::VdbCombine { .. }
            | SopOp::SurfaceTransfer(_)
            | SopOp::InstanceCopy(_)
            | SopOp::AttrTransfer { .. } => 2,
            _ => 1,
        }
    }

    /// Number of input ports, or `None` if the operator takes any number of wires.
    pub fn max_inputs(&self) -> Option<usize> {
        match self {
            SopOp::Merge | SopOp::BlendShapes(_) | SopOp::SequenceBlend(_) => None,
            SopOp::ConvertVdb {
                transfer_attrs: true,
            }
            | SopOp::VoronoiFracture { .. }
            | SopOp::Sweep(_)
            | SopOp::FitAlign(_)
            | SopOp::ScatterAlign(_)
            | SopOp::SurfaceWalk(_) => Some(2),
            SopOp::ForEach(_) => Some(crate::sop_foreach::FOREACH_INPUTS),
            _ => Some(self.required_inputs()),
        }
    }

    /// Custom data that survives, per input port ([`SopOpManifest::carries`]).
    fn carries(&self) -> Vec<Vec<CarriedData>> {
        use CarriedData::{Attrs, Groups};
        let all = || {
            vec![
                Attrs(Point),
                Attrs(Vertex),
                Attrs(Prim),
                Attrs(Detail),
                Groups(GroupDomain::Point),
                Groups(GroupDomain::Edge),
                Groups(GroupDomain::Prim),
            ]
        };
        // New points that sit on, or were picked from, the input's points.
        let points = || vec![Attrs(Point), Attrs(Detail), Groups(GroupDomain::Point)];
        let detail = || vec![Attrs(Detail)];
        match self {
            SopOp::InputPort { .. }
            | SopOp::PrimitiveGen { .. }
            | SopOp::RockForgeSop { .. }
            | SopOp::RockRecipeSop { .. } => vec![],
            SopOp::SolidBoolean(p)
                if p.op == crate::solid_boolean::SolidBooleanOp::ShatterContacts =>
            {
                vec![vec![], vec![]]
            }
            SopOp::Merge | SopOp::BooleanCsg { .. } | SopOp::SolidBoolean(_) => {
                vec![all(), all()]
            }
            SopOp::Transform { .. }
            | SopOp::VdbAdvect { .. }
            | SopOp::AttrWrangle { .. }
            | SopOp::PolyReduceAttr { .. }
            | SopOp::AutoUv { .. }
            | SopOp::AutoSeam(_)
            | SopOp::UvFlatten(_)
            | SopOp::UvLayout(_)
            | SopOp::Connectivity { .. }
            | SopOp::PolyBevel(_)
            | SopOp::PolyExtrude(_)
            | SopOp::PolyBridge(_)
            | SopOp::PolyFill(_)
            | SopOp::Subdivide(_)
            | SopOp::Remesh { .. }
            | SopOp::SdfMorph { .. }
            | SopOp::LoopCut(_)
            | SopOp::Knife(_)
            | SopOp::Bevel(_)
            | SopOp::Extrude(_) => vec![all()],
            // Input 1 only supplies the listed attributes, sites or blend values.
            SopOp::AttrTransfer { .. }
            | SopOp::VoronoiFracture { .. }
            | SopOp::BlendShapes(_)
            | SopOp::SequenceBlend(_) => vec![all(), vec![]],
            SopOp::Scatter { .. } | SopOp::FindShortestPath { .. } => vec![points()],
            SopOp::CopyToPoints { mode, .. } => match mode {
                CopyToPointsMode::Realized => vec![all(), points()],
                // The prototype keeps its own data inside the packed payload.
                CopyToPointsMode::Packed(_) => vec![detail(), points()],
            },
            SopOp::Resample(_) => vec![curve_carry()],
            SopOp::Sweep(_) => vec![curve_carry(), vec![]],
            // Volumes hold distances only, so the surface data ends here.
            SopOp::VdbFromPolygons { .. } | SopOp::ConvertVdbAdaptive { .. } => vec![detail()],
            SopOp::VdbCombine { .. } => vec![detail(), vec![]],
            SopOp::ConvertVdb { transfer_attrs } => {
                let mut v = vec![detail()];
                if *transfer_attrs {
                    v.push(vec![Attrs(Point)]);
                }
                v
            }
            SopOp::RbdMaterialFracture { .. } | SopOp::Loft(_) | SopOp::CurveAnimate(_) => {
                vec![detail()]
            }
            SopOp::SurfaceWalk(_) => vec![detail(), vec![]],
            // Hull faces are new surface; ids and detail data are what still has meaning.
            SopOp::ConvexDecompose(_) => vec![detail()],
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
            | SopOp::ScatterAlign(_) => crate::sop_layout_ops::carries(self),
            SopOp::ForEach(p) => p.carries(),
            SopOp::BuildingShell(_) => {
                vec![vec![Attrs(Prim), Attrs(Detail), Groups(GroupDomain::Prim)]]
            }
        }
    }

    /// The operator contract for this node (see the module docs).
    pub fn manifest(&self) -> SopOpManifest {
        use CostClass as C;
        use GpuParity as G;
        use InterpPolicy as I;
        use TopologyEffect as T;

        let geo_in = || vec![PortSpec::req("geometry")];
        let mut extra = Vec::new();
        // (inputs, reads, writes, topology, delta, halo, interp, gpu, cost)
        let (inputs, reads, writes, topology, emits_topo_delta, halo, interp, gpu, cost) =
            match self {
                SopOp::InputPort { port_index } => {
                    extra.push(CacheKeyInput::ExternalInput(*port_index));
                    (
                        vec![],
                        vec![],
                        all_domains(),
                        T::Generates,
                        false,
                        Halo::None,
                        I::PassThrough,
                        G::Matched,
                        C::Linear,
                    )
                }
                SopOp::PrimitiveGen { .. } => (
                    vec![],
                    vec![],
                    canonical_mesh_writes(),
                    T::Generates,
                    false,
                    Halo::None,
                    I::Fresh,
                    G::CpuOnly,
                    C::Linear,
                ),
                SopOp::Merge => (
                    vec![PortSpec {
                        name: "geometry".into(),
                        required: false,
                        multi: true,
                    }],
                    all_domains(),
                    // Merge only copies values; it authors none, so writers stay upstream.
                    vec![],
                    T::Adds,
                    false,
                    Halo::None,
                    I::CopySource,
                    G::CpuOnly,
                    C::Linear,
                ),
                SopOp::Transform { .. } => (
                    geo_in(),
                    vec![n(Point, "P"), n(Vertex, "N")],
                    vec![n(Point, "P"), n(Vertex, "N")],
                    T::None,
                    false,
                    Halo::None,
                    I::PassThrough,
                    G::Fusible,
                    C::Linear,
                ),
                SopOp::BooleanCsg { .. } => (
                    vec![PortSpec::req("a"), PortSpec::req("b")],
                    all_domains(),
                    // Cut points and faces are authored; the rest is carried from the inputs.
                    vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        n(Vertex, "N"),
                        n(Vertex, "tangent"),
                    ],
                    T::Rewires,
                    false,
                    Halo::Global,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::Superlinear,
                ),
                SopOp::SolidBoolean(_) => (
                    vec![PortSpec::req("a"), PortSpec::req("b")],
                    all_domains(),
                    // Cut points and faces are authored; the rest is carried from the inputs.
                    vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        n(Vertex, "N"),
                        n(Vertex, "tangent"),
                        n(Prim, crate::solid_boolean::PIECE_ATTR),
                        n(Prim, "area"),
                        n(Prim, "rest_length"),
                    ],
                    T::Rewires,
                    false,
                    Halo::Global,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::Superlinear,
                ),
                SopOp::Scatter { viability_attr, .. } => {
                    let mut reads = vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        AttrAccess::any(Point),
                    ];
                    if let Some(v) = viability_attr {
                        reads.push(n(Point, v));
                    }
                    (
                        geo_in(),
                        reads,
                        with_canonical(&[n(Point, "N"), n(Point, "pscale"), n(Point, "orient")]),
                        T::Generates,
                        false,
                        Halo::Global,
                        I::PerAttrRule,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::CopyToPoints { .. } => (
                    vec![PortSpec::req("prototype"), PortSpec::req("points")],
                    vec![
                        AttrAccess::any(Point),
                        AttrAccess::any(Vertex),
                        AttrAccess::any(Prim),
                        n(Point, "N"),
                        n(Point, "orient"),
                        n(Point, "pscale"),
                    ],
                    // Copies carry prototype values; only placement is authored here.
                    vec![n(Point, "P"), n(Vertex, "N"), n(Prim, "fracture_piece_id")],
                    T::Generates,
                    false,
                    Halo::None,
                    I::CopySource,
                    G::CpuOnly,
                    C::Linear,
                ),
                SopOp::VdbFromPolygons { .. } => (
                    geo_in(),
                    vec![n(Point, "P"), n(Vertex, "point_ref")],
                    with_canonical(&[AttrAccess::any(Prim)]),
                    T::Rewires,
                    false,
                    Halo::Radius(0.0),
                    I::CanonicalOnly,
                    G::CpuOnly,
                    C::Volumetric,
                ),
                SopOp::VdbCombine { .. } => (
                    vec![PortSpec::req("a"), PortSpec::req("b")],
                    vec![AttrAccess::any(Prim)],
                    with_canonical(&[AttrAccess::any(Prim)]),
                    T::Rewires,
                    false,
                    Halo::None,
                    I::CanonicalOnly,
                    G::CpuOnly,
                    C::Volumetric,
                ),
                SopOp::VdbAdvect { .. } => (
                    geo_in(),
                    vec![AttrAccess::any(Prim)],
                    vec![AttrAccess::any(Prim)],
                    T::None,
                    false,
                    Halo::OneRing,
                    I::PassThrough,
                    G::CpuOnly,
                    C::Volumetric,
                ),
                SopOp::ConvertVdb { transfer_attrs } => {
                    let mut inputs = geo_in();
                    let mut reads = vec![AttrAccess::any(Prim)];
                    if *transfer_attrs {
                        inputs.push(PortSpec::opt("attribute_reference"));
                        reads.push(AttrAccess::any(Point));
                    }
                    (
                        inputs,
                        reads,
                        with_canonical(&[AttrAccess::any(Point)]),
                        T::Rewires,
                        false,
                        Halo::OneRing,
                        I::PerAttrRule,
                        G::CpuOnly,
                        C::Volumetric,
                    )
                }
                SopOp::VoronoiFracture { .. } => (
                    vec![PortSpec::req("geometry"), PortSpec::opt("sites")],
                    modeling_reads(&[]),
                    canonical_mesh_writes(),
                    T::Rewires,
                    false,
                    Halo::Global,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::Superlinear,
                ),
                SopOp::RockForgeSop { .. } | SopOp::RockRecipeSop { .. } => {
                    let mut writes = canonical_mesh_writes();
                    for a in ["mineral", "moisture", "strata", "erosion", "deposition"] {
                        writes.push(n(Point, a));
                    }
                    writes.push(n(Point, "crevice_ao"));
                    writes.push(n(Prim, "fracture_age"));
                    (
                        vec![],
                        vec![],
                        writes,
                        T::Generates,
                        false,
                        Halo::None,
                        I::Fresh,
                        G::CpuOnly,
                        C::Superlinear,
                    )
                }
                SopOp::AttrWrangle { domain, code } => {
                    extra.push(CacheKeyInput::WrangleContext);
                    // Read/write sets come from the compiled IR; fall back to wildcards when the
                    // code does not compile (the cook will report the error).
                    let (reads, writes, halo, gpu, topo, delta, interp) =
                        match CompiledWrangle::compile(code, *domain) {
                            Ok(c) => {
                                // Writer set: element-wise stores, `set_*_attr` targets on other
                                // domains, and the topology ops the program can perform.
                                let ws = c.writer_set();
                                let halo = if ws.spatial { Halo::Global } else { Halo::None };
                                let gpu = if c.ir.is_pure_elementwise {
                                    G::Fusible
                                } else {
                                    G::CpuOnly
                                };
                                let topo = if ws.removes_points || ws.removes_prims {
                                    T::Removes
                                } else if ws.adds_points || ws.adds_prims {
                                    T::Adds
                                } else {
                                    T::None
                                };
                                let interp = if ws.adds_points || ws.adds_prims {
                                    I::Fresh
                                } else {
                                    I::PassThrough
                                };
                                (
                                    ws.reads.iter().map(|(d, x)| n(*d, x)).collect(),
                                    ws.writes.iter().map(|(d, x)| n(*d, x)).collect(),
                                    halo,
                                    gpu,
                                    topo,
                                    ws.changes_topology(),
                                    interp,
                                )
                            }
                            Err(_) => (
                                vec![AttrAccess::any(*domain)],
                                vec![AttrAccess::any(*domain)],
                                Halo::Global,
                                G::CpuOnly,
                                T::None,
                                false,
                                I::PassThrough,
                            ),
                        };
                    (
                        geo_in(),
                        reads,
                        writes,
                        topo,
                        delta,
                        halo,
                        interp,
                        gpu,
                        C::Linear,
                    )
                }
                SopOp::AttrTransfer {
                    domain,
                    attrs,
                    radius,
                    ..
                } => {
                    let names: Vec<AttrAccess> = if attrs.is_empty() {
                        vec![AttrAccess::any(*domain)]
                    } else {
                        attrs.iter().map(|a| n(*domain, a)).collect()
                    };
                    let mut reads = names.clone();
                    reads.push(n(Point, "P"));
                    (
                        vec![PortSpec::req("destination"), PortSpec::req("source")],
                        reads,
                        names,
                        T::None,
                        false,
                        Halo::Radius(*radius),
                        I::PassThrough,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::PolyReduceAttr { .. } => (
                    geo_in(),
                    vec![
                        n(Point, "P"),
                        n(Point, "mineral"),
                        n(Point, "moisture"),
                        n(Vertex, "uv0"),
                        n(Prim, "material_id"),
                        AttrAccess::any(Point),
                        AttrAccess::any(Vertex),
                        AttrAccess::any(Prim),
                    ],
                    canonical_mesh_writes(),
                    T::Removes,
                    false,
                    Halo::OneRing,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::NLogN,
                ),
                SopOp::AutoUv { mode, .. } => {
                    let mut writes = vec![n(Vertex, "uv0"), n(Vertex, "uv1")];
                    if matches!(mode, crate::uv_chain::AutoUvMode::Charts(_)) {
                        writes.extend(uv_chart_writes());
                    }
                    (
                        geo_in(),
                        vec![n(Point, "P"), n(Vertex, "point_ref")],
                        writes,
                        T::None,
                        false,
                        Halo::Global,
                        I::PassThrough,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::AutoSeam(p) => {
                    let mut reads = vec![n(Point, "P"), n(Vertex, "point_ref")];
                    reads.extend(p.visibility_attr.iter().map(|a| n(Point, a)));
                    (
                        geo_in(),
                        reads,
                        uv_chart_writes(),
                        T::None,
                        false,
                        Halo::Global,
                        I::PassThrough,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::UvFlatten(_) => {
                    let mut writes = vec![n(Vertex, "uv0")];
                    writes.extend(uv_chart_writes());
                    (
                        geo_in(),
                        vec![n(Point, "P"), n(Vertex, "point_ref")],
                        writes,
                        T::None,
                        false,
                        Halo::Global,
                        I::PassThrough,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::UvLayout(_) => {
                    let mut writes = vec![n(Vertex, "uv0"), n(Vertex, "uv1")];
                    writes.extend(uv_chart_writes());
                    (
                        geo_in(),
                        vec![
                            n(Point, "P"),
                            n(Vertex, "point_ref"),
                            n(Vertex, "uv0"),
                            n(Prim, crate::uv_chain::CHART_ATTR),
                        ],
                        writes,
                        T::None,
                        false,
                        Halo::Global,
                        I::PassThrough,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::Connectivity {
                    class_attr,
                    by,
                    use_uv_islands,
                } => {
                    let mut reads = vec![n(Vertex, "point_ref")];
                    if *use_uv_islands && *by == ConnectivityBy::Prims {
                        reads.push(n(Vertex, "uv0"));
                    }
                    let domain = match by {
                        ConnectivityBy::Points => Point,
                        ConnectivityBy::Prims => Prim,
                    };
                    (
                        geo_in(),
                        reads,
                        vec![
                            n(domain, class_attr),
                            n(Detail, &format!("{class_attr}_count")),
                        ],
                        T::None,
                        false,
                        Halo::Component,
                        I::PassThrough,
                        G::CpuOnly,
                        C::Linear,
                    )
                }
                SopOp::FindShortestPath { cost, .. } => {
                    let mut reads = vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        AttrAccess::any(Point),
                    ];
                    if let PathCost::PointAttr { name, .. } = cost {
                        reads.push(n(Point, name));
                    }
                    (
                        geo_in(),
                        reads,
                        with_canonical(&[
                            n(Point, "source_point"),
                            n(Point, "path_cost"),
                            n(Detail, "path_cost"),
                            n(Detail, "path_status"),
                        ]),
                        T::Generates,
                        false,
                        Halo::Global,
                        I::CopySource,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                // Modelling kernels (`sop_modeling`): stable ids for surviving elements, created
                // elements blend their parents per `AttrInterpRule` (blended values are not
                // declared writes, so provenance stays with the authoring node), vertex `N` is
                // recomputed on touched primitives, and each cook reports a `TopoDelta`.
                // Group outputs (`bevel_edge`, `extrude_side`, `fill_cap`, ...) are groups, not
                // attributes, and are not listed.
                SopOp::PolyBevel(p) => {
                    let extra: Vec<AttrAccess> =
                        p.distance_scale_attr.iter().map(|a| n(Point, a)).collect();
                    (
                        geo_in(),
                        modeling_reads(&extra),
                        vec![n(Point, "P"), n(Vertex, "N")],
                        T::Rewires,
                        true,
                        Halo::OneRing,
                        I::PerAttrRule,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::PolyExtrude(p) => (
                    geo_in(),
                    modeling_reads(&[]),
                    // Side walls get authored `[0, 1]` strip UVs.
                    vec![n(Point, "P"), n(Vertex, "N"), n(Vertex, "uv0")],
                    // Fronts move onto new rings; interior region points are dropped.
                    T::Rewires,
                    true,
                    match p.mode {
                        crate::sop_modeling::ExtrudeMode::Individual => Halo::OneRing,
                        crate::sop_modeling::ExtrudeMode::Connected => Halo::Component,
                    },
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::NLogN,
                ),
                SopOp::PolyBridge(_) => (
                    geo_in(),
                    modeling_reads(&[]),
                    vec![n(Point, "P"), n(Vertex, "N")],
                    T::Adds,
                    true,
                    // The two loops may lie on different pieces.
                    Halo::Global,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::NLogN,
                ),
                SopOp::PolyFill(_) => (
                    geo_in(),
                    modeling_reads(&[]),
                    vec![n(Point, "P"), n(Vertex, "N")],
                    T::Adds,
                    true,
                    Halo::Component,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::NLogN,
                ),
                SopOp::Subdivide(p) => (
                    geo_in(),
                    modeling_reads(&[n(Vertex, &p.crease_attr)]),
                    vec![n(Point, "P"), n(Vertex, "N"), n(Vertex, &p.crease_attr)],
                    T::Rewires,
                    true,
                    // One ring per level; deeper stacks are bounded by the piece.
                    if p.levels <= 1 {
                        Halo::OneRing
                    } else {
                        Halo::Component
                    },
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::NLogN,
                ),
                // Fresh surface; every point / vertex / primitive attribute is resampled from
                // the closest input point (barycentric, per `AttrInterpRule`). Polylines,
                // packed and VDB primitives are dropped (listed in `RemeshReport::unclaimed`).
                SopOp::Remesh { .. } => (
                    geo_in(),
                    vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        AttrAccess::any(Point),
                        AttrAccess::any(Vertex),
                        AttrAccess::any(Prim),
                    ],
                    with_canonical(&[
                        AttrAccess::any(Point),
                        AttrAccess::any(Vertex),
                        AttrAccess::any(Prim),
                    ]),
                    T::Rewires,
                    false,
                    // BVH projection onto the whole input (and an optional mirror plane).
                    Halo::Global,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::NLogN,
                ),
                // Rewrites the SDF of every VDB primitive in place; element counts unchanged.
                SopOp::SdfMorph { .. } => (
                    geo_in(),
                    vec![AttrAccess::any(Prim)],
                    vec![AttrAccess::any(Prim)],
                    T::None,
                    false,
                    // Distances are re-derived from the zero set of the whole tree.
                    Halo::Global,
                    I::PassThrough,
                    G::CpuOnly,
                    C::Volumetric,
                ),
                SopOp::ConvertVdbAdaptive { policy } => (
                    geo_in(),
                    vec![AttrAccess::any(Prim)],
                    canonical_mesh_writes(),
                    T::Rewires,
                    false,
                    // Dual cells only, unless the adaptive pass remeshes the whole surface.
                    if policy.adaptivity > 0.0 {
                        Halo::Global
                    } else {
                        Halo::OneRing
                    },
                    I::CanonicalOnly,
                    G::CpuOnly,
                    C::Volumetric,
                ),
                // Fresh baked far level: positions, planar interior `uv0`, source or interior
                // `material_id` and the sorted piece index in `fracture_piece_id`.
                SopOp::RbdMaterialFracture { .. } => (
                    geo_in(),
                    vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        n(Prim, "material_id"),
                    ],
                    with_canonical(&[n(Prim, "fracture_parent_id"), n(Prim, "cluster_id")]),
                    T::Rewires,
                    false,
                    Halo::Global,
                    I::CanonicalOnly,
                    G::CpuOnly,
                    C::Superlinear,
                ),
                // SectionLoom (T10). Fresh curves / surfaces; spine point attributes are
                // interpolated by arc length (blended values, not declared writes).
                SopOp::Resample(_) => (
                    geo_in(),
                    vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        AttrAccess::any(Point),
                        AttrAccess::any(Prim),
                    ],
                    with_canonical(&[
                        n(Point, "curveu"),
                        n(Point, "curve_dist"),
                        n(Point, "curve_tangent"),
                        n(Point, "curve_id"),
                    ]),
                    T::Generates,
                    false,
                    Halo::Component,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::Linear,
                ),
                SopOp::Sweep(p) => {
                    let mut reads = vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        AttrAccess::any(Point),
                        AttrAccess::any(Prim),
                    ];
                    if let crate::section_loom::UpVector::PointAttr(a) = &p.up {
                        reads.push(n(Point, a));
                    }
                    (
                        vec![PortSpec::req("spine"), PortSpec::opt("profiles")],
                        reads,
                        with_canonical(&[
                            n(Point, "curveu"),
                            n(Point, "sweep_row"),
                            n(Point, "sweep_col"),
                            n(Point, "curve_id"),
                            n(Vertex, "uv0"),
                        ]),
                        T::Generates,
                        false,
                        Halo::Component,
                        I::PerAttrRule,
                        G::CpuOnly,
                        C::Linear,
                    )
                }
                SopOp::Loft(_) => (
                    geo_in(),
                    vec![n(Point, "P"), n(Vertex, "point_ref")],
                    with_canonical(&[
                        n(Point, "loft_row"),
                        n(Point, "loft_v"),
                        n(Point, "curveu"),
                        n(Vertex, "uv0"),
                    ]),
                    T::Generates,
                    false,
                    // Curves are matched against their neighbours.
                    Halo::Global,
                    I::CanonicalOnly,
                    G::CpuOnly,
                    C::Linear,
                ),
                // Cut kernels share the modelling builder (stable ids, TopoDelta).
                SopOp::LoopCut(_) => (
                    geo_in(),
                    modeling_reads(&[]),
                    vec![n(Point, "P"), n(Vertex, "N")],
                    T::Rewires,
                    true,
                    // The ring can run around a whole component.
                    Halo::Component,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::NLogN,
                ),
                SopOp::Knife(_) => (
                    geo_in(),
                    modeling_reads(&[]),
                    vec![n(Point, "P"), n(Vertex, "N")],
                    T::Rewires,
                    true,
                    Halo::OneRing,
                    I::PerAttrRule,
                    G::CpuOnly,
                    C::NLogN,
                ),
                SopOp::SurfaceWalk(p) => {
                    let mut reads = vec![n(Point, "P"), n(Vertex, "point_ref")];
                    if let crate::surface_walk::WalkField::PointAttr(a) = &p.field {
                        reads.push(n(Point, a));
                    }
                    (
                        vec![PortSpec::req("surface"), PortSpec::opt("seeds")],
                        reads,
                        vec![
                            n(Point, "P"),
                            n(Point, "walk_tangent"),
                            n(Point, "walk_normal"),
                            n(Point, "walk_side"),
                            n(Point, "walk_dist"),
                            n(Point, "curveu"),
                            n(Point, "walk_id"),
                            n(Point, "walk_prim"),
                            n(Prim, "walk_id"),
                            n(Prim, "walk_status"),
                        ],
                        T::Generates,
                        false,
                        Halo::Global,
                        I::CanonicalOnly,
                        G::CpuOnly,
                        C::Superlinear,
                    )
                }
                SopOp::CurveAnimate(_) => (
                    geo_in(),
                    vec![n(Point, "P"), n(Vertex, "point_ref")],
                    vec![n(Point, "P"), n(Point, "curveu"), n(Point, "anim_velocity")],
                    T::Generates,
                    false,
                    Halo::Global,
                    I::CanonicalOnly,
                    G::CpuOnly,
                    C::Linear,
                ),
                // Point-wise affine blend on matched points; topology untouched. Normals are
                // rebuilt from the one-ring when the rule is `Recompute`.
                SopOp::BlendShapes(p) => {
                    let mut reads = vec![n(Point, "P"), n(Vertex, "point_ref")];
                    let mut writes = vec![n(Point, "P"), n(Detail, "blend_delta_bytes")];
                    if let crate::sop_blend::PointMatch::IdAttr(id) = &p.matching {
                        reads.push(n(Point, id));
                    }
                    if let Some(m) = &p.mask_attr {
                        reads.push(n(Point, m));
                    }
                    for a in &p.attrs {
                        reads.push(n(Point, a));
                        writes.push(n(Point, a));
                    }
                    if p.normals == crate::sop_blend::NormalRule::Recompute {
                        writes.push(n(Vertex, "N"));
                    }
                    (
                        vec![
                            PortSpec::req("base"),
                            PortSpec {
                                name: "targets".into(),
                                required: false,
                                multi: true,
                            },
                        ],
                        reads,
                        writes,
                        T::None,
                        false,
                        if p.normals == crate::sop_blend::NormalRule::Recompute {
                            Halo::OneRing
                        } else {
                            Halo::None
                        },
                        I::PassThrough,
                        G::CpuOnly,
                        C::Linear,
                    )
                }
                SopOp::ConvexDecompose(_) => (
                    geo_in(),
                    vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        n(Prim, "fracture_piece_id"),
                    ],
                    with_canonical(&[n(Prim, "hull_id"), n(Prim, "hull_concave")]),
                    T::Rewires,
                    false,
                    Halo::Global,
                    I::CanonicalOnly,
                    G::CpuOnly,
                    C::Superlinear,
                ),
                SopOp::Bevel(p) => {
                    let extra: Vec<AttrAccess> =
                        p.width_attr.iter().map(|a| n(Point, a)).collect();
                    (
                        geo_in(),
                        modeling_reads(&extra),
                        vec![
                            n(Point, "P"),
                            n(Vertex, "N"),
                            n(Detail, "bevel_safe_width"),
                            n(Detail, "bevel_skipped"),
                        ],
                        T::Rewires,
                        true,
                        // The default width and the stop rules look at the whole object.
                        Halo::Global,
                        I::PerAttrRule,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::Extrude(p) => {
                    let extra: Vec<AttrAccess> = [
                        &p.distance_attr,
                        &p.inset_attr,
                        &p.twist_attr,
                        &p.scale_attr,
                    ]
                    .into_iter()
                    .flatten()
                    .map(|a| n(Prim, a))
                    .collect();
                    (
                        geo_in(),
                        modeling_reads(&extra),
                        vec![
                            n(Point, "P"),
                            n(Vertex, "N"),
                            n(Vertex, "uv0"),
                            n(Detail, "extrude_safe_inset"),
                            n(Detail, "extrude_skipped"),
                        ],
                        T::Rewires,
                        true,
                        Halo::Global,
                        I::PerAttrRule,
                        G::CpuOnly,
                        C::NLogN,
                    )
                }
                SopOp::SequenceBlend(p) => {
                    let mut reads = vec![n(Point, "P"), n(Vertex, "point_ref")];
                    let mut writes = vec![n(Point, "P"), n(Detail, "blend_delta_bytes")];
                    if let crate::sop_blend::PointMatch::IdAttr(id) = &p.matching {
                        reads.push(n(Point, id));
                    }
                    for a in &p.attrs {
                        reads.push(n(Point, a));
                        writes.push(n(Point, a));
                    }
                    if p.normals == crate::sop_blend::NormalRule::Recompute {
                        writes.push(n(Vertex, "N"));
                    }
                    (
                        vec![
                            PortSpec::req("sequence"),
                            PortSpec {
                                name: "more".into(),
                                required: false,
                                multi: true,
                            },
                        ],
                        reads,
                        writes,
                        T::None,
                        false,
                        if p.normals == crate::sop_blend::NormalRule::Recompute {
                            Halo::OneRing
                        } else {
                            Halo::None
                        },
                        I::PassThrough,
                        G::CpuOnly,
                        C::Linear,
                    )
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
                | SopOp::ScatterAlign(_) => crate::sop_layout_ops::manifest_parts(self),
                SopOp::BuildingShell(p) => {
                    let mut reads = vec![
                        n(Point, "P"),
                        n(Vertex, "point_ref"),
                        AttrAccess::any(Prim),
                    ];
                    if p.read_attributes {
                        reads.extend([n(Prim, "style"), n(Prim, "storeys")]);
                    }
                    (
                        geo_in(),
                        reads,
                        with_canonical(&[
                            n(Prim, "part"),
                            n(Prim, "wall_id"),
                            n(Prim, "storey"),
                            n(Prim, "opening_id"),
                            n(Prim, "building_id"),
                            n(Detail, crate::sop_kit::REPORT_ATTR),
                        ]),
                        T::Generates,
                        false,
                        // Courtyards are found among all polygons.
                        Halo::Global,
                        I::PerAttrRule,
                        G::CpuOnly,
                        C::Linear,
                    )
                }
                SopOp::ForEach(p) => {
                    if p.uses_wrangle() {
                        extra.push(CacheKeyInput::WrangleContext);
                    }
                    let mut inputs = geo_in();
                    inputs.extend((1..crate::sop_foreach::FOREACH_INPUTS).map(|i| PortSpec {
                        name: format!("constant_{i}"),
                        required: false,
                        multi: false,
                    }));
                    // The body may do anything; its own nodes have their own manifests.
                    (
                        inputs,
                        all_domains(),
                        all_domains(),
                        T::Rewires,
                        false,
                        Halo::Global,
                        I::PerAttrRule,
                        G::CpuOnly,
                        C::Superlinear,
                    )
                }
            };

        SopOpManifest {
            kind: self.kind_name().to_string(),
            inputs,
            outputs: vec![PortSpec::req("geometry")],
            reads,
            writes,
            topology,
            emits_topo_delta,
            halo,
            cache_key_params: serialized_param_names(self),
            cache_key_extra: extra,
            interp,
            carries: self.carries(),
            gpu,
            cost,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::fracture_asset::{FractureMaterial, FractureRecipe};
    use crate::geo_detail::PackedGeoKind;
    use crate::ops::BooleanOp;
    use crate::remesh::RemeshSpec;
    use crate::sdf_morph::{SdfMorphSpec, SdfOp};
    use crate::sop_dag::{SopDag, SopError, SopPrimitiveKind};
    use crate::sop_modeling::{
        PolyBevelParams, PolyBridgeParams, PolyExtrudeParams, PolyFillParams, SubdivideParams,
    };
    use crate::sparse_sdf::VdbCombineOp;
    use crate::vdb_mesh::MeshingPolicy;
    use crate::wrangle_vm::WrangleEvalContext;
    use foreplay_core::rock_forge::RockArchetype;
    use foreplay_ir::rock_recipe::RockRecipe;

    /// One sample per variant, in declaration order.
    pub(crate) fn sample_ops() -> Vec<SopOp> {
        vec![
            SopOp::InputPort { port_index: 0 },
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Grid,
                size: [1.0; 3],
                segments: 3,
                rings: 3,
            },
            SopOp::Merge,
            SopOp::Transform {
                translate: [1.0, 0.0, 0.0],
                rotate_deg: [0.0; 3],
                scale: [1.0; 3],
            },
            SopOp::BooleanCsg {
                op: BooleanOp::Union,
            },
            SopOp::Scatter {
                count: 4,
                min_radius: 0.1,
                seed: 1,
                viability_attr: Some("moisture".into()),
                min_viability: 0.2,
            },
            SopOp::CopyToPoints {
                mode: CopyToPointsMode::Packed(PackedGeoKind::Geometry),
                align_to_normal: true,
            },
            SopOp::VdbFromPolygons {
                voxel_size: 0.1,
                half_band_voxels: 3.0,
                name: "sdf".into(),
            },
            SopOp::VdbCombine {
                op: VdbCombineOp::Union,
            },
            SopOp::VdbAdvect {
                curl_scale: 1.0,
                freq: 1.0,
                dt: 0.1,
                sharp_preserve: 0.5,
            },
            SopOp::ConvertVdb {
                transfer_attrs: true,
            },
            SopOp::VoronoiFracture {
                cell_count: 4,
                seed: 2,
                interior_material_id: 9,
                explode_offset: 0.0,
            },
            SopOp::RockForgeSop {
                archetype: RockArchetype::BlockyGranite,
                radius_m: 1.0,
                height_m: 1.0,
                subdivisions: 1,
                seed: 3,
                fractured: false,
            },
            SopOp::RockRecipeSop {
                recipe: RockRecipe::default(),
            },
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.y = @P.y + @lift;".into(),
            },
            SopOp::AttrTransfer {
                domain: AttrDomain::Point,
                attrs: vec!["moisture".into()],
                radius: 0.5,
                max_samples: 4,
            },
            SopOp::PolyReduceAttr {
                target_ratio: 0.5,
                attr_weight: 1.0,
                crease_lock_weight: 1.0,
            },
            SopOp::AutoUv {
                scale: 1.0,
                padding: 0.01,
                mode: Default::default(),
            },
            SopOp::Connectivity {
                class_attr: "class".into(),
                by: ConnectivityBy::Prims,
                use_uv_islands: true,
            },
            SopOp::FindShortestPath {
                start_point: 0,
                end_point: 1,
                cost: PathCost::PointAttr {
                    name: "cost".into(),
                    length_weight: 1.0,
                },
            },
            SopOp::PolyBevel(PolyBevelParams {
                distance_scale_attr: Some("pscale".into()),
                ..Default::default()
            }),
            SopOp::PolyExtrude(PolyExtrudeParams::default()),
            SopOp::PolyBridge(PolyBridgeParams::default()),
            SopOp::PolyFill(PolyFillParams::default()),
            SopOp::Subdivide(SubdivideParams {
                levels: 2,
                ..Default::default()
            }),
            SopOp::Remesh {
                spec: RemeshSpec::default(),
            },
            SopOp::SdfMorph {
                spec: SdfMorphSpec::new(SdfOp::Offset { distance_m: 0.05 }),
            },
            SopOp::ConvertVdbAdaptive {
                policy: MeshingPolicy::default(),
            },
            SopOp::RbdMaterialFracture {
                recipe: Box::new(FractureRecipe::new(1, FractureMaterial::concrete(), 7)),
            },
            SopOp::Resample(crate::section_loom::ResampleParams::default()),
            SopOp::Sweep(crate::section_loom::SweepParams {
                up: crate::section_loom::UpVector::PointAttr("up".into()),
                ..Default::default()
            }),
            SopOp::Loft(crate::section_loom::LoftParams::default()),
            SopOp::LoopCut(crate::sop_cut::LoopCutParams::default()),
            SopOp::Knife(crate::sop_cut::KnifeParams::default()),
            SopOp::SurfaceWalk(crate::surface_walk::SurfaceWalkParams {
                field: crate::surface_walk::WalkField::PointAttr("flow".into()),
                ..Default::default()
            }),
            SopOp::CurveAnimate(crate::curve_animate::CurveAnimateParams::default()),
            SopOp::BlendShapes(crate::sop_blend::BlendShapesParams {
                weights: vec![0.5],
                mask_attr: Some("mask".into()),
                ..Default::default()
            }),
            SopOp::SequenceBlend(crate::sop_blend::SequenceBlendParams {
                blend: 0.5,
                ..Default::default()
            }),
            SopOp::ConvexDecompose(crate::convex_decompose::DecomposeParams::default()),
            SopOp::Bevel(crate::bevel::BevelParams {
                width_attr: Some("pscale".into()),
                ..Default::default()
            }),
            SopOp::Extrude(crate::extrude::ExtrudeParams::default()),
            SopOp::AutoSeam(crate::uv_chain::AutoSeamNode::default()),
            SopOp::UvFlatten(crate::uv_chain::UvFlattenNode::default()),
            SopOp::UvLayout(crate::uv_chain::UvLayoutNode::default()),
            SopOp::CornerNormals(crate::sop_normals::CornerNormalsParams::default()),
            SopOp::AttrPromote(crate::sop_attr_ops::PromoteParams {
                attr: "mask".into(),
                ..Default::default()
            }),
            SopOp::SurfaceTransfer(crate::sop_attr_ops::SurfaceTransferParams {
                point_attrs: vec!["moisture".into()],
                ..Default::default()
            }),
            SopOp::GroupConvert(crate::sop_attr_ops::GroupConvertParams::default()),
            SopOp::Fuse(crate::sop_cleanup::FuseParams::default()),
            SopOp::Clean(crate::sop_cleanup::CleanParams::default()),
            SopOp::Measure(crate::sop_cleanup::MeasureParams::default()),
            SopOp::FitAlign(crate::sop_match_size::FitAlignParams::default()),
            SopOp::RestoreFit(crate::sop_match_size::RestoreFitParams::default()),
            SopOp::InstanceCopy(crate::sop_instance_copy::InstanceCopyParams::default()),
            SopOp::ScatterAlign(crate::scatter::ScatterAlignParams {
                amount: crate::scatter::ScatterAmount::Count(20),
                ..Default::default()
            }),
            SopOp::ForEach(Box::new(crate::sop_foreach::ForEachParams::pieces(
                {
                    let mut body = SopDag::new();
                    body.add_node("piece", SopOp::InputPort { port_index: 0 });
                    body
                },
                AttrDomain::Primitive,
                "fracture_piece_id",
            ))),
            SopOp::BuildingShell(Box::default()),
            SopOp::SolidBoolean(crate::solid_boolean::SolidBooleanParams::default()),
        ]
    }

    #[test]
    fn manifest_covers_every_sop_op_and_matches_cook_contract() {
        let samples = sample_ops();
        let kinds: Vec<&str> = samples.iter().map(SopOp::kind_name).collect();
        assert_eq!(
            kinds, SOP_OP_KINDS,
            "sample list must cover every variant in order"
        );

        for op in &samples {
            let m = op.manifest();
            assert_eq!(m.kind, op.kind_name());
            assert_eq!(m.outputs.len(), 1, "{}", m.kind);
            assert!(
                !m.writes.is_empty() || m.kind == "Merge",
                "{} declares no writes",
                m.kind
            );
            // The cheap port counts used while cooking agree with the port list.
            let required = m.inputs.iter().take_while(|p| p.required).count();
            assert_eq!(op.required_inputs(), required, "{}", m.kind);
            assert!(m.inputs[required..].iter().all(|p| !p.required));
            let any = m.inputs.iter().any(|p| p.multi);
            assert_eq!(
                op.max_inputs(),
                (!any).then_some(m.inputs.len()),
                "{}",
                m.kind
            );
            // The cache-key parameter list is exactly the serialised field set.
            let json = serde_json::to_value(op).unwrap();
            let expected = match json {
                serde_json::Value::Object(map) => match map.into_iter().next().unwrap().1 {
                    serde_json::Value::Object(f) => f.len(),
                    _ => 0,
                },
                _ => 0,
            };
            assert_eq!(m.cache_key_params.len(), expected, "{}", m.kind);
            // Manifests are serialisable for MCP / editor consumers.
            let back: SopOpManifest =
                serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
            assert_eq!(back, m);

            // Required ports are real: cooking the node unwired fails with MissingInput.
            if m.inputs.iter().any(|p| p.required) {
                let mut dag = SopDag::new();
                let id = dag.add_node("probe", op.clone());
                let err = dag
                    .cook(
                        &mut crate::sop_dag::SopCache::new(),
                        &[],
                        &WrangleEvalContext::default(),
                    )
                    .unwrap_err();
                assert!(
                    matches!(err, SopError::MissingInput { node, port: 0 } if node == id),
                    "{}: {err:?}",
                    m.kind
                );
            }
        }

        // Wrangle read/write sets come from the compiled program, not a wildcard.
        let w = samples[14].manifest();
        assert!(w.writes_attr(AttrDomain::Point, "P"));
        assert!(!w.writes_attr(AttrDomain::Point, "lift"));
        assert!(
            w.reads
                .contains(&AttrAccess::named(AttrDomain::Point, "lift"))
        );
        assert_eq!(w.cache_key_extra, vec![CacheKeyInput::WrangleContext]);
        assert_eq!(w.gpu, GpuParity::Fusible);
        // Path cost attribute and connectivity class are declared.
        assert!(
            samples[19]
                .manifest()
                .reads
                .contains(&AttrAccess::named(AttrDomain::Point, "cost"))
        );
        let c = samples[18].manifest();
        assert!(c.writes_attr(AttrDomain::Primitive, "class"));
        assert!(c.writes_attr(AttrDomain::Detail, "class_count"));
        assert!(
            c.reads
                .contains(&AttrAccess::named(AttrDomain::Vertex, "uv0"))
        );
        assert!(c.is_piece_local());
        // Modelling kernels declare their topology delta and the optional scale attribute.
        for (i, kind) in SOP_OP_KINDS.iter().enumerate() {
            let m = samples[i].manifest();
            let modelling = matches!(
                *kind,
                "PolyBevel"
                    | "PolyExtrude"
                    | "PolyBridge"
                    | "PolyFill"
                    | "Subdivide"
                    | "LoopCut"
                    | "Knife"
                    | "Bevel"
                    | "Extrude"
                    | "Fuse"
                    | "Clean"
            );
            assert_eq!(m.emits_topo_delta, modelling, "{kind}");
        }
        let bevel = samples[20].manifest();
        assert!(
            bevel
                .reads
                .contains(&AttrAccess::named(AttrDomain::Point, "pscale"))
        );
        assert!(
            samples[24]
                .manifest()
                .writes_attr(AttrDomain::Vertex, "creaseweight")
        );
        assert_eq!(samples[26].manifest().topology, TopologyEffect::None);
    }
}
