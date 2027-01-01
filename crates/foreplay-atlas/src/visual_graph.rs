//! Visual Graph evaluation, typed procedural/COP/Wrangle/Causal pins, `SopDag` / `PolyCopGraph`
//! round-tripping, and compilation to 3JSE Atlas semantic meaning graphs.

use crate::SemanticEdge;
use crate::cop_bridge::{
    CopCable, CopCableKind, CopNodeId, CopNodeKind, PolyCopCache, PolyCopGpu, PolyCopGraph,
    extract_live_cop_nodes,
};
use bevy_math::Vec2;
use foreplay_core::causal_field::PhysTalkCommand;
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_polyamour::geo_detail::{AttrDomain, GeoDetail};
use foreplay_polyamour::sop_dag::{
    CookReport, SopCache, SopDag, SopNode, SopNodeFlags, SopNodeId, SopOp, SopPinEdge,
};
use foreplay_polyamour::wrangle_vm::{CompiledWrangle, WrangleEvalContext, WrangleIr};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use thiserror::Error;

/// Math operators supported by visual scripting nodes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MathOperator {
    Add,
    Subtract,
    Multiply,
    Divide,
    Min,
    Max,
    Clamp,
}

/// Simulation stage of a `NiagaraModuleNode` compiled to `VectorVM` bytecode.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum NiagaraModuleStage {
    Spawn,
    Update,
    LbmForce,
    CurlTurbulence,
    RenderMeshlet,
}

impl NiagaraModuleStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Spawn => "Spawn",
            Self::Update => "Update",
            Self::LbmForce => "LbmForce",
            Self::CurlTurbulence => "CurlTurbulence",
            Self::RenderMeshlet => "RenderMeshlet",
        }
    }

    pub fn stage_order(self) -> u8 {
        match self {
            Self::Spawn => 0,
            Self::Update => 1,
            Self::LbmForce => 2,
            Self::CurlTurbulence => 3,
            Self::RenderMeshlet => 4,
        }
    }
}

/// Deterministic `VectorVM` opcode emitted by `NiagaraModuleNode` compilation.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum VectorVmOpcode {
    SpawnBurst { count: u32, seed: u64 },
    AdvectVelocity { dt_scale: f32 },
    SampleLbmWind { wind_gain: f32, grid_cell_m: f32 },
    ApplyCurlTurbulence { frequency: f32, amplitude: f32 },
    SubmitMeshletDraw { lod_bias: f32 },
}

/// Single register-addressed `VectorVM` bytecode instruction.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct VectorVmInstruction {
    pub opcode: VectorVmOpcode,
    pub dst_reg: u8,
    pub src_reg: u8,
}

/// Compiled `VectorVM` bytecode buffer for a `NiagaraModuleNode`.
#[derive(Clone, PartialEq, Debug)]
pub struct VectorVmBytecode {
    pub source_node_id: u32,
    pub emitter_node: NodeId,
    pub module_name: String,
    pub stage: NiagaraModuleStage,
    pub register_count: u8,
    pub instructions: Vec<VectorVmInstruction>,
}

impl VectorVmBytecode {
    /// Encodes deterministic little-endian bytecode bytes for GPU/VectorVM upload.
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16 + self.instructions.len() * 16);
        bytes.extend_from_slice(b"VVM1");
        bytes.push(self.stage.stage_order());
        bytes.push(self.register_count);
        bytes.extend_from_slice(&(self.instructions.len() as u16).to_le_bytes());
        for inst in &self.instructions {
            bytes.push(inst.dst_reg);
            bytes.push(inst.src_reg);
            match inst.opcode {
                VectorVmOpcode::SpawnBurst { count, seed } => {
                    bytes.push(0x01);
                    bytes.extend_from_slice(&count.to_le_bytes());
                    bytes.extend_from_slice(&seed.to_le_bytes());
                }
                VectorVmOpcode::AdvectVelocity { dt_scale } => {
                    bytes.push(0x02);
                    bytes.extend_from_slice(&dt_scale.to_le_bytes());
                }
                VectorVmOpcode::SampleLbmWind {
                    wind_gain,
                    grid_cell_m,
                } => {
                    bytes.push(0x03);
                    bytes.extend_from_slice(&wind_gain.to_le_bytes());
                    bytes.extend_from_slice(&grid_cell_m.to_le_bytes());
                }
                VectorVmOpcode::ApplyCurlTurbulence {
                    frequency,
                    amplitude,
                } => {
                    bytes.push(0x04);
                    bytes.extend_from_slice(&frequency.to_le_bytes());
                    bytes.extend_from_slice(&amplitude.to_le_bytes());
                }
                VectorVmOpcode::SubmitMeshletDraw { lod_bias } => {
                    bytes.push(0x05);
                    bytes.extend_from_slice(&lod_bias.to_le_bytes());
                }
            }
        }
        bytes
    }

    /// Deterministic 64-bit FNV-1a digest of the encoded `VectorVM` bytecode.
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in self.encode_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

/// Output of compiling Niagara module nodes in a `VisualGraph`.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct NiagaraCompilationOutput {
    pub bytecodes: Vec<VectorVmBytecode>,
    pub semantic_edges: Vec<SemanticEdge>,
}

/// Ecological reactive event handled by `ArborReactiveTrigger`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ArborReactiveEvent {
    WindGust,
    BranchSnap,
    FireSpread,
    PollinatorSwarm,
}

impl ArborReactiveEvent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WindGust => "WindGust",
            Self::BranchSnap => "BranchSnap",
            Self::FireSpread => "FireSpread",
            Self::PollinatorSwarm => "PollinatorSwarm",
        }
    }

    pub fn default_signal_name(self) -> &'static str {
        match self {
            Self::WindGust => "arbor_wind_gust",
            Self::BranchSnap => "arbor_branch_snap",
            Self::FireSpread => "arbor_fire_spread",
            Self::PollinatorSwarm => "arbor_pollinator_swarm",
        }
    }

    pub fn default_feel_key(self) -> &'static str {
        match self {
            Self::WindGust => "arbor.wind_gust_strength",
            Self::BranchSnap => "arbor.branch_snap_impulse",
            Self::FireSpread => "arbor.fire_spread_rate",
            Self::PollinatorSwarm => "arbor.pollinator_density",
        }
    }
}

/// Visual Graph node kinds matching godot visual script and feel graph paradigms.
#[derive(Clone, PartialEq, Debug)]
pub enum VisualGraphNodeKind {
    OnReady,
    OnProcess,
    OnSignal {
        signal_name: String,
    },
    Branch,
    Sequence,
    MathOp {
        op: MathOperator,
    },
    GetProperty {
        node_id: NodeId,
        property: String,
    },
    SetProperty {
        node_id: NodeId,
        property: String,
    },
    EmitSignal {
        from_node: NodeId,
        signal_name: String,
    },
    TuneFeel {
        key: String,
    },
    NiagaraModuleNode {
        emitter_node: NodeId,
        stage: NiagaraModuleStage,
        module_name: String,
    },
    ArborReactiveTrigger {
        arbor_node: NodeId,
        event: ArborReactiveEvent,
        signal_name: String,
        feel_key: String,
        feel_value: f64,
    },
    /// Procedural SOP node bridged directly from/to `foreplay_polyamour::sop_dag::SopDag`.
    SopNode {
        scene_node: Option<NodeId>,
        sop_id: Option<SopNodeId>,
        op: SopOp,
        flags: SopNodeFlags,
    },
    /// Deterministic VEX-inspired `WrangleVM` node (`EGraph` `M-003` + `naga` WGSL).
    WrangleVmNode {
        scene_node: Option<NodeId>,
        domain: AttrDomain,
        code: String,
    },
    /// Copernicus-class `PolyCopGpu` texture/mask/heightfield node with typed `CopCable` pins.
    CopNode {
        scene_node: Option<NodeId>,
        cop_id: Option<CopNodeId>,
        kind: CopNodeKind,
    },
    /// External `GeoDetail` injection port (`InputPort`) for SOP subgraphs.
    GeoDetailInput {
        scene_node: Option<NodeId>,
        port_index: usize,
        geo: Arc<GeoDetail>,
    },
    /// Bounded `PhysTalkCommand` causal intervention over `WorldField`.
    CausalFieldIntervention {
        target_node: Option<NodeId>,
        command: PhysTalkCommand,
    },
}

/// Pin direction on a [`VisualGraphNode`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum VisualPinDirection {
    Input,
    Output,
}

/// Static pin data type enforcing typed wiring across gameplay, SOP, WrangleVM, COP, and Causal nodes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum VisualPinType {
    Exec,
    IrValue,
    GeoDetail,
    CopCable(CopCableKind),
    WrangleIr,
    WorldField,
}

impl VisualPinType {
    /// Returns whether an output pin of `self` can legally drive an input pin of `target`.
    #[must_use]
    pub fn is_compatible_with(self, target: Self) -> bool {
        if self == target {
            return true;
        }
        match (self, target) {
            (Self::WrangleIr, Self::GeoDetail) => true,
            (Self::CopCable(out_k), Self::CopCable(in_k)) => {
                out_k == in_k
                    || in_k == CopCableKind::Rgba
                    || (out_k == CopCableKind::Mono && in_k == CopCableKind::Rgb)
            }
            _ => false,
        }
    }
}

/// Typed pin descriptor exposed by [`VisualGraph::node_pins`].
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct VisualPinDescriptor {
    pub name: String,
    pub direction: VisualPinDirection,
    pub pin_type: VisualPinType,
}

/// Errors produced when validating typed procedural/COP/Wrangle pins or converting graphs.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum VisualGraphBridgeError {
    #[error("visual graph node {0} not found")]
    NodeNotFound(u32),
    #[error("unknown pin '{pin}' on visual graph node {node_id}")]
    UnknownPin { node_id: u32, pin: String },
    #[error(
        "pin type mismatch on {from_node}:{from_pin} ({from_type:?}) -> {to_node}:{to_pin} ({to_type:?})"
    )]
    TypeMismatch {
        from_node: u32,
        from_pin: String,
        from_type: VisualPinType,
        to_node: u32,
        to_pin: String,
        to_type: VisualPinType,
    },
    #[error("cycle detected in procedural/COP visual graph between nodes {from_node} -> {to_node}")]
    CycleDetected { from_node: u32, to_node: u32 },
    #[error("SOP DAG bridge error: {0}")]
    SopError(String),
    #[error("PolyCopGraph bridge error: {0}")]
    CopError(String),
    #[error("WrangleVM error: {0}")]
    WrangleError(String),
}

/// Result of converting a [`VisualGraph`] into a [`SopDag`].
#[derive(Clone, Debug, PartialEq)]
pub struct SopDagConversionResult {
    pub dag: SopDag,
    pub visual_to_sop: BTreeMap<u32, SopNodeId>,
    pub sop_edges: Vec<SopPinEdge>,
}

/// Result of converting a [`VisualGraph`] into a [`PolyCopGraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct CopGraphConversionResult {
    pub graph: PolyCopGraph,
    pub visual_to_cop: BTreeMap<u32, CopNodeId>,
    pub terminal_node: Option<CopNodeId>,
}

/// A node within a visual scripting / feel graph.
#[derive(Clone, PartialEq, Debug)]
pub struct VisualGraphNode {
    pub id: u32,
    pub kind: VisualGraphNodeKind,
    pub position: [f32; 2],
    pub properties: BTreeMap<String, IrValue>,
}

impl VisualGraphNode {
    pub fn new(id: u32, kind: VisualGraphNodeKind, position: [f32; 2]) -> Self {
        Self {
            id,
            kind,
            position,
            properties: BTreeMap::new(),
        }
    }

    pub fn with_property(mut self, name: impl Into<String>, value: IrValue) -> Self {
        self.properties.insert(name.into(), value);
        self
    }
}

/// Directed connection between an output pin and an input pin.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VisualGraphConnection {
    pub from_node: u32,
    pub from_pin: String,
    pub to_node: u32,
    pub to_pin: String,
}

impl VisualGraphConnection {
    pub fn new(
        from_node: u32,
        from_pin: impl Into<String>,
        to_node: u32,
        to_pin: impl Into<String>,
    ) -> Self {
        Self {
            from_node,
            from_pin: from_pin.into(),
            to_node,
            to_pin: to_pin.into(),
        }
    }
}

/// Visual scripting and feel flow graph.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct VisualGraph {
    pub id: String,
    pub name: String,
    pub nodes: BTreeMap<u32, VisualGraphNode>,
    pub connections: Vec<VisualGraphConnection>,
}

/// Trigger event for executing a visual graph.
#[derive(Clone, PartialEq, Debug)]
pub enum VisualGraphTrigger {
    OnReady,
    OnProcess {
        delta: f64,
    },
    OnSignal {
        signal_name: String,
    },
    OnArborReactive {
        event: ArborReactiveEvent,
        intensity: f64,
    },
    OnSopCook {
        external_inputs: Vec<Arc<GeoDetail>>,
        wrangle_ctx: WrangleEvalContext,
    },
    OnCopEvaluate {
        width: u32,
        height: u32,
    },
}

/// Report detailing effects produced during a visual graph execution tick.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct VisualGraphExecutionReport {
    pub executed_nodes: Vec<u32>,
    pub mutated_properties: Vec<(NodeId, String, IrValue)>,
    pub emitted_signals: Vec<(NodeId, String)>,
    pub tuned_feel: Vec<(String, f64)>,
    pub cooked_geo_nodes: BTreeMap<u32, Arc<GeoDetail>>,
    pub evaluated_cop_cables: BTreeMap<u32, Arc<CopCable>>,
    pub wrangle_compilations: Vec<(u32, WrangleIr)>,
    pub sop_cook_report: Option<CookReport>,
}

impl VisualGraph {
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            nodes: BTreeMap::new(),
            connections: Vec::new(),
        }
    }

    pub fn add_node(&mut self, node: VisualGraphNode) -> u32 {
        let id = node.id;
        self.nodes.insert(id, node);
        id
    }

    pub fn connect(
        &mut self,
        from_node: u32,
        from_pin: impl Into<String>,
        to_node: u32,
        to_pin: impl Into<String>,
    ) {
        self.connections.push(VisualGraphConnection::new(
            from_node, from_pin, to_node, to_pin,
        ));
    }

    pub fn disconnect(
        &mut self,
        from_node: u32,
        from_pin: &str,
        to_node: u32,
        to_pin: &str,
    ) -> bool {
        let len_before = self.connections.len();
        self.connections.retain(|c| {
            !(c.from_node == from_node
                && c.from_pin == from_pin
                && c.to_node == to_node
                && c.to_pin == to_pin)
        });
        self.connections.len() < len_before
    }

    /// Returns the typed input/output pin descriptors for `node_id`.
    pub fn node_pins(&self, node_id: u32) -> Vec<VisualPinDescriptor> {
        let Some(node) = self.nodes.get(&node_id) else {
            return Vec::new();
        };
        node_pins_for_kind(&node.kind)
    }

    /// Validates that every connection references valid nodes/pins, satisfies typed pin
    /// compatibility (`GeoDetail`, `CopCableKind`, `WrangleIr`, `WorldField`, `Exec`, `IrValue`),
    /// and introduces zero cycles across procedural/COP dataflow edges.
    pub fn validate_typed_connections(&self) -> Result<(), VisualGraphBridgeError> {
        for conn in &self.connections {
            let from_node = self
                .nodes
                .get(&conn.from_node)
                .ok_or(VisualGraphBridgeError::NodeNotFound(conn.from_node))?;
            let to_node = self
                .nodes
                .get(&conn.to_node)
                .ok_or(VisualGraphBridgeError::NodeNotFound(conn.to_node))?;

            let from_pins = node_pins_for_kind(&from_node.kind);
            let to_pins = node_pins_for_kind(&to_node.kind);

            let from_desc = from_pins
                .iter()
                .find(|p| p.direction == VisualPinDirection::Output && p.name == conn.from_pin)
                .ok_or_else(|| VisualGraphBridgeError::UnknownPin {
                    node_id: conn.from_node,
                    pin: conn.from_pin.clone(),
                })?;

            let to_desc = to_pins
                .iter()
                .find(|p| p.direction == VisualPinDirection::Input && p.name == conn.to_pin)
                .ok_or_else(|| VisualGraphBridgeError::UnknownPin {
                    node_id: conn.to_node,
                    pin: conn.to_pin.clone(),
                })?;

            if !from_desc.pin_type.is_compatible_with(to_desc.pin_type) {
                return Err(VisualGraphBridgeError::TypeMismatch {
                    from_node: conn.from_node,
                    from_pin: conn.from_pin.clone(),
                    from_type: from_desc.pin_type,
                    to_node: conn.to_node,
                    to_pin: conn.to_pin.clone(),
                    to_type: to_desc.pin_type,
                });
            }
        }

        // Enforce acyclicity on procedural/COP/Wrangle subgraphs.
        let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for conn in &self.connections {
            let is_dag_node = self.nodes.get(&conn.from_node).is_some_and(|n| {
                matches!(
                    n.kind,
                    VisualGraphNodeKind::SopNode { .. }
                        | VisualGraphNodeKind::WrangleVmNode { .. }
                        | VisualGraphNodeKind::CopNode { .. }
                        | VisualGraphNodeKind::GeoDetailInput { .. }
                )
            }) && self.nodes.get(&conn.to_node).is_some_and(|n| {
                matches!(
                    n.kind,
                    VisualGraphNodeKind::SopNode { .. }
                        | VisualGraphNodeKind::WrangleVmNode { .. }
                        | VisualGraphNodeKind::CopNode { .. }
                        | VisualGraphNodeKind::GeoDetailInput { .. }
                )
            });
            if is_dag_node {
                adj.entry(conn.from_node).or_default().push(conn.to_node);
            }
        }

        let mut color: BTreeMap<u32, u8> = BTreeMap::new();
        for &start in adj.keys() {
            if color.get(&start).copied().unwrap_or(0) != 0 {
                continue;
            }
            if let Some((u, v)) = detect_cycle_dfs(start, &adj, &mut color) {
                return Err(VisualGraphBridgeError::CycleDetected {
                    from_node: u,
                    to_node: v,
                });
            }
        }
        Ok(())
    }

    /// Converts a [`SopDag`] (including all live `SopNode`s, `SopPinEdge`s, and flags)
    /// into a [`VisualGraph`] with typed `GeoDetail` pins.
    pub fn from_sop_dag(
        id: impl Into<String>,
        name: impl Into<String>,
        dag: &SopDag,
        scene_node: Option<NodeId>,
    ) -> Self {
        #[derive(Deserialize)]
        struct SopSlotMirror {
            node: Option<SopNode>,
        }
        #[derive(Deserialize)]
        struct SopDagMirror {
            slots: Vec<SopSlotMirror>,
        }

        let mut vg = Self::new(id, name);
        let live_nodes: Vec<SopNode> = serde_json::to_value(dag)
            .ok()
            .and_then(|v| serde_json::from_value::<SopDagMirror>(v).ok())
            .map(|m| m.slots.into_iter().filter_map(|s| s.node).collect())
            .unwrap_or_default();

        let mut sop_to_visual: BTreeMap<SopNodeId, u32> = BTreeMap::new();
        for (idx, snode) in live_nodes.iter().enumerate() {
            let vid = (idx as u32) + 1;
            sop_to_visual.insert(snode.id, vid);
            let mut vnode = VisualGraphNode::new(
                vid,
                VisualGraphNodeKind::SopNode {
                    scene_node,
                    sop_id: Some(snode.id),
                    op: snode.op.clone(),
                    flags: snode.flags,
                },
                [(idx as f32) * 220.0, 0.0],
            );
            vnode
                .properties
                .insert("sop_name".into(), IrValue::String(snode.name.clone()));
            vg.add_node(vnode);
        }

        for edge in dag.edges() {
            if let (Some(&from_vid), Some(&to_vid)) = (
                sop_to_visual.get(&edge.from_node),
                sop_to_visual.get(&edge.to_node),
            ) {
                vg.connect(
                    from_vid,
                    format!("geo_out_{}", edge.from_port),
                    to_vid,
                    format!("geo_in_{}", edge.to_port),
                );
            }
        }

        vg
    }

    /// Reconstructs a [`SopDag`] from `SopNode`, `WrangleVmNode`, and `GeoDetailInput` nodes
    /// and their typed `GeoDetail` / `WrangleIr` connections.
    pub fn to_sop_dag(&self) -> Result<SopDagConversionResult, VisualGraphBridgeError> {
        self.validate_typed_connections()?;
        let mut dag = SopDag::new();
        let mut visual_to_sop = BTreeMap::new();
        let mut sop_flags_map: BTreeMap<SopNodeId, SopNodeFlags> = BTreeMap::new();
        let mut display_candidate: Option<SopNodeId> = None;

        for (&vid, vnode) in &self.nodes {
            let sop_name = match vnode.properties.get("sop_name") {
                Some(IrValue::String(s)) if !s.is_empty() => s.clone(),
                _ => format!("node_{vid}"),
            };
            match &vnode.kind {
                VisualGraphNodeKind::SopNode { op, flags, .. } => {
                    let sid = dag.add_node(sop_name, op.clone());
                    visual_to_sop.insert(vid, sid);
                    sop_flags_map.insert(sid, *flags);
                    if flags.display {
                        display_candidate = Some(sid);
                    }
                }
                VisualGraphNodeKind::WrangleVmNode { domain, code, .. } => {
                    let _ = CompiledWrangle::compile(code, *domain)
                        .map_err(|e| VisualGraphBridgeError::WrangleError(e.to_string()))?;
                    let sid = dag.add_node(
                        sop_name,
                        SopOp::AttrWrangle {
                            domain: *domain,
                            code: code.clone(),
                        },
                    );
                    visual_to_sop.insert(vid, sid);
                    sop_flags_map.insert(sid, SopNodeFlags::default());
                }
                VisualGraphNodeKind::GeoDetailInput { port_index, .. } => {
                    let sid = dag.add_node(
                        sop_name,
                        SopOp::InputPort {
                            port_index: *port_index,
                        },
                    );
                    visual_to_sop.insert(vid, sid);
                    sop_flags_map.insert(sid, SopNodeFlags::default());
                }
                _ => {}
            }
        }

        let mut sop_edges = Vec::new();
        for conn in &self.connections {
            let (Some(&from_sid), Some(&to_sid)) = (
                visual_to_sop.get(&conn.from_node),
                visual_to_sop.get(&conn.to_node),
            ) else {
                continue;
            };
            let Some(from_port) = parse_pin_port(&conn.from_pin, "geo_out_") else {
                continue;
            };
            let to_port = parse_pin_port(&conn.to_pin, "geo_in_").unwrap_or(0);
            dag.connect(from_sid, from_port, to_sid, to_port)
                .map_err(|e| VisualGraphBridgeError::SopError(e.to_string()))?;
            sop_edges.push(SopPinEdge {
                from_node: from_sid,
                from_port,
                to_node: to_sid,
                to_port,
            });
        }

        for (sid, flags) in sop_flags_map {
            dag.set_bypass(sid, flags.bypass)
                .map_err(|e| VisualGraphBridgeError::SopError(e.to_string()))?;
            if let Some(snode) = dag.get_node_mut(sid) {
                snode.flags.template = flags.template;
                snode.flags.lock = flags.lock;
            }
        }
        if let Some(disp) = display_candidate {
            dag.set_display_node(disp)
                .map_err(|e| VisualGraphBridgeError::SopError(e.to_string()))?;
        }

        Ok(SopDagConversionResult {
            dag,
            visual_to_sop,
            sop_edges,
        })
    }

    /// Converts a [`PolyCopGraph`] into a [`VisualGraph`] with typed `CopCableKind` pins.
    pub fn from_poly_cop_graph(
        id: impl Into<String>,
        name: impl Into<String>,
        cop_graph: &PolyCopGraph,
        scene_node: Option<NodeId>,
    ) -> Self {
        let mut vg = Self::new(id, name);
        let live_nodes = extract_live_cop_nodes(cop_graph);

        let mut cop_to_visual: BTreeMap<CopNodeId, u32> = BTreeMap::new();
        for (idx, cnode) in live_nodes.iter().enumerate() {
            let vid = (idx as u32) + 1;
            cop_to_visual.insert(cnode.id, vid);
            let mut vnode = VisualGraphNode::new(
                vid,
                VisualGraphNodeKind::CopNode {
                    scene_node,
                    cop_id: Some(cnode.id),
                    kind: cnode.kind.clone(),
                },
                [(idx as f32) * 220.0, 140.0],
            );
            vnode
                .properties
                .insert("cop_name".into(), IrValue::String(cnode.name.clone()));
            vg.add_node(vnode);
        }

        for cnode in &live_nodes {
            let Some(&to_vid) = cop_to_visual.get(&cnode.id) else {
                continue;
            };
            for (port, inp_opt) in cnode.inputs.iter().enumerate() {
                if let Some(from_cid) = inp_opt
                    && let Some(&from_vid) = cop_to_visual.get(from_cid)
                {
                    vg.connect(from_vid, "cop_out_0", to_vid, format!("cop_in_{port}"));
                }
            }
        }

        vg
    }

    /// Reconstructs a [`PolyCopGraph`] from `CopNode`s and `cop_out_0 -> cop_in_*` connections.
    pub fn to_poly_cop_graph(
        &self,
        width: u32,
        height: u32,
    ) -> Result<CopGraphConversionResult, VisualGraphBridgeError> {
        self.validate_typed_connections()?;
        let mut graph = PolyCopGraph::new(width.max(1), height.max(1), Vec2::ZERO, 1.0);
        let mut visual_to_cop = BTreeMap::new();
        let mut terminal_node = None;

        for (&vid, vnode) in &self.nodes {
            if let VisualGraphNodeKind::CopNode { kind, .. } = &vnode.kind {
                let cname = match vnode.properties.get("cop_name") {
                    Some(IrValue::String(s)) if !s.is_empty() => s.clone(),
                    _ => format!("cop_{vid}"),
                };
                let cid = graph
                    .add_node(cname, kind.clone())
                    .map_err(|e| VisualGraphBridgeError::CopError(e.to_string()))?;
                visual_to_cop.insert(vid, cid);
                if matches!(kind, CopNodeKind::Output)
                    || terminal_node.is_none()
                    || self.connections.iter().all(|c| c.from_node != vid)
                {
                    terminal_node = Some(cid);
                }
            }
        }

        for conn in &self.connections {
            let (Some(&from_cid), Some(&to_cid)) = (
                visual_to_cop.get(&conn.from_node),
                visual_to_cop.get(&conn.to_node),
            ) else {
                continue;
            };
            if conn.from_pin.starts_with("cop_out")
                && let Some(port) = parse_pin_port(&conn.to_pin, "cop_in_")
            {
                graph
                    .connect(from_cid, to_cid, port)
                    .map_err(|e| VisualGraphBridgeError::CopError(e.to_string()))?;
            }
        }

        Ok(CopGraphConversionResult {
            graph,
            visual_to_cop,
            terminal_node,
        })
    }

    /// Compiles semantic dependency and flow edges between scene nodes referenced in this graph.
    pub fn compile_to_semantic_edges(&self) -> Vec<SemanticEdge> {
        let mut edges = Vec::new();
        let mut seen = BTreeSet::new();

        // Adjacency for connections in the visual graph
        let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for conn in &self.connections {
            adj.entry(conn.from_node).or_default().push(conn.to_node);
        }

        // For each node that associates with a source NodeId
        for (&start_id, start_node) in &self.nodes {
            let (source_node_id, source_desc) = match &start_node.kind {
                VisualGraphNodeKind::GetProperty { node_id, property } => {
                    (*node_id, format!("get:{}", property))
                }
                VisualGraphNodeKind::EmitSignal {
                    from_node,
                    signal_name,
                } => (*from_node, format!("signal:{}", signal_name)),
                VisualGraphNodeKind::NiagaraModuleNode {
                    emitter_node,
                    stage,
                    module_name,
                } => (
                    *emitter_node,
                    format!("niagara:{}:{}", stage.as_str(), module_name),
                ),
                VisualGraphNodeKind::ArborReactiveTrigger {
                    arbor_node,
                    event,
                    signal_name,
                    feel_key,
                    ..
                } => {
                    let intrinsic_rel = format!(
                        "arbor_event:{} -> signal:{} + feel:{}",
                        event.as_str(),
                        signal_name,
                        feel_key
                    );
                    let key = (*arbor_node, *arbor_node, intrinsic_rel.clone());
                    if seen.insert(key) {
                        edges.push(SemanticEdge {
                            from: *arbor_node,
                            to: *arbor_node,
                            relation: intrinsic_rel,
                        });
                    }
                    (*arbor_node, format!("arbor_event:{}", event.as_str()))
                }
                VisualGraphNodeKind::SopNode {
                    scene_node: Some(sn),
                    op,
                    ..
                } => (*sn, format!("sop:{}", sop_op_label(op))),
                VisualGraphNodeKind::WrangleVmNode {
                    scene_node: Some(sn),
                    domain,
                    ..
                } => (*sn, format!("wrangle:{domain:?}")),
                VisualGraphNodeKind::CopNode {
                    scene_node: Some(sn),
                    kind,
                    ..
                } => (*sn, format!("cop:{:?}", kind.output_kind())),
                VisualGraphNodeKind::GeoDetailInput {
                    scene_node: Some(sn),
                    port_index,
                    ..
                } => (*sn, format!("geo_input:{port_index}")),
                VisualGraphNodeKind::CausalFieldIntervention {
                    target_node: Some(sn),
                    command,
                } => {
                    let rel = format!("phystalk:{}", phystalk_verb_label(command));
                    let key = (*sn, *sn, rel.clone());
                    if seen.insert(key) {
                        edges.push(SemanticEdge {
                            from: *sn,
                            to: *sn,
                            relation: rel.clone(),
                        });
                    }
                    (*sn, rel)
                }
                _ => continue,
            };

            // Reachability traversal in the visual graph
            let mut visited = BTreeSet::new();
            let mut queue = VecDeque::new();
            queue.push_back(start_id);
            visited.insert(start_id);

            while let Some(curr) = queue.pop_front() {
                if curr != start_id
                    && let Some(target_node) = self.nodes.get(&curr)
                {
                    let target_info = match &target_node.kind {
                        VisualGraphNodeKind::SetProperty { node_id, property } => {
                            Some((*node_id, format!("set:{}", property)))
                        }
                        VisualGraphNodeKind::EmitSignal {
                            from_node,
                            signal_name,
                        } => Some((*from_node, format!("signal:{}", signal_name))),
                        VisualGraphNodeKind::NiagaraModuleNode {
                            emitter_node,
                            stage,
                            module_name,
                        } => Some((
                            *emitter_node,
                            format!("niagara:{}:{}", stage.as_str(), module_name),
                        )),
                        VisualGraphNodeKind::ArborReactiveTrigger {
                            arbor_node, event, ..
                        } => Some((*arbor_node, format!("arbor_event:{}", event.as_str()))),
                        VisualGraphNodeKind::SopNode {
                            scene_node: Some(sn),
                            op,
                            ..
                        } => Some((*sn, format!("sop:{}", sop_op_label(op)))),
                        VisualGraphNodeKind::WrangleVmNode {
                            scene_node: Some(sn),
                            domain,
                            ..
                        } => Some((*sn, format!("wrangle:{domain:?}"))),
                        VisualGraphNodeKind::CopNode {
                            scene_node: Some(sn),
                            kind,
                            ..
                        } => Some((*sn, format!("cop:{:?}", kind.output_kind()))),
                        VisualGraphNodeKind::CausalFieldIntervention {
                            target_node: Some(sn),
                            command,
                        } => Some((*sn, format!("phystalk:{}", phystalk_verb_label(command)))),
                        _ => None,
                    };

                    if let Some((target_node_id, target_desc)) = target_info {
                        let rel = format!("{} -> {}", source_desc, target_desc);
                        let key = (source_node_id, target_node_id, rel.clone());
                        if seen.insert(key) {
                            edges.push(SemanticEdge {
                                from: source_node_id,
                                to: target_node_id,
                                relation: rel,
                            });
                        }
                    }
                }

                if let Some(neighbors) = adj.get(&curr) {
                    for &next in neighbors {
                        if visited.insert(next) {
                            queue.push_back(next);
                        }
                    }
                }
            }
        }

        edges
    }

    /// Compiles all `NiagaraModuleNode`s in deterministic stage order into `VectorVM` bytecode
    /// alongside their `SemanticEdge`s.
    pub fn compile_niagara_vector_vm(&self) -> NiagaraCompilationOutput {
        let mut module_nodes: Vec<(&VisualGraphNode, NodeId, NiagaraModuleStage, &str)> = self
            .nodes
            .values()
            .filter_map(|node| match &node.kind {
                VisualGraphNodeKind::NiagaraModuleNode {
                    emitter_node,
                    stage,
                    module_name,
                } => Some((node, *emitter_node, *stage, module_name.as_str())),
                _ => None,
            })
            .collect();

        module_nodes.sort_by(|a, b| {
            a.2.stage_order()
                .cmp(&b.2.stage_order())
                .then_with(|| a.0.id.cmp(&b.0.id))
        });

        let bytecodes = module_nodes
            .into_iter()
            .map(|(node, emitter_node, stage, module_name)| {
                compile_single_niagara_module(node, emitter_node, stage, module_name)
            })
            .collect();

        let semantic_edges = self.compile_to_semantic_edges();
        NiagaraCompilationOutput {
            bytecodes,
            semantic_edges,
        }
    }

    /// Evaluates the visual graph against an `IrScene` under the specified trigger.
    pub fn evaluate(
        &self,
        trigger: &VisualGraphTrigger,
        scene: &mut IrScene,
    ) -> VisualGraphExecutionReport {
        let mut report = VisualGraphExecutionReport::default();

        if let VisualGraphTrigger::OnSopCook {
            external_inputs,
            wrangle_ctx,
        } = trigger
        {
            let mut merged_inputs: Vec<Arc<GeoDetail>> = external_inputs.clone();
            for node in self.nodes.values() {
                if let VisualGraphNodeKind::GeoDetailInput {
                    port_index, geo, ..
                } = &node.kind
                {
                    if merged_inputs.len() <= *port_index {
                        merged_inputs.resize(*port_index + 1, Arc::new(GeoDetail::new()));
                    }
                    merged_inputs[*port_index] = Arc::clone(geo);
                }
            }
            if let Ok(conv) = self.to_sop_dag() {
                let mut cache = SopCache::new();
                for (&vid, &sid) in &conv.visual_to_sop {
                    if let Some(VisualGraphNode {
                        kind: VisualGraphNodeKind::WrangleVmNode { domain, code, .. },
                        ..
                    }) = self.nodes.get(&vid)
                        && let Ok(compiled) = CompiledWrangle::compile(code, *domain)
                    {
                        report.wrangle_compilations.push((vid, compiled.ir));
                    }
                    if let Ok((geo, cook_rep)) =
                        conv.dag
                            .cook_node_with_report(sid, &mut cache, &merged_inputs, wrangle_ctx)
                    {
                        report.executed_nodes.push(vid);
                        report.cooked_geo_nodes.insert(vid, geo);
                        if conv.dag.display_node() == Some(sid) || report.sop_cook_report.is_none()
                        {
                            report.sop_cook_report = Some(cook_rep);
                        }
                    }
                }
            }
            return report;
        }

        if let VisualGraphTrigger::OnCopEvaluate { width, height } = trigger {
            if let Ok(conv) = self.to_poly_cop_graph(*width, *height)
                && let Ok(mut gpu) = PolyCopGpu::new_offline(*width, *height)
            {
                let mut cache = PolyCopCache::new();
                for (&vid, &cid) in &conv.visual_to_cop {
                    if let Ok(eval_rep) = gpu.evaluate(&conv.graph, cid, &mut cache) {
                        report.executed_nodes.push(vid);
                        report.evaluated_cop_cables.insert(vid, eval_rep.output);
                    }
                }
            }
            return report;
        }

        let mut pin_values: BTreeMap<(u32, String), IrValue> = BTreeMap::new();
        let mut flow_queue: VecDeque<u32> = VecDeque::new();

        // 1. Identify entry points matching trigger
        for (&id, node) in &self.nodes {
            match (trigger, &node.kind) {
                (VisualGraphTrigger::OnReady, VisualGraphNodeKind::OnReady) => {
                    flow_queue.push_back(id);
                    pin_values.insert((id, "exec".into()), IrValue::Bool(true));
                    pin_values.insert((id, "out".into()), IrValue::Bool(true));
                }
                (VisualGraphTrigger::OnProcess { delta }, VisualGraphNodeKind::OnProcess) => {
                    flow_queue.push_back(id);
                    pin_values.insert((id, "delta".into()), IrValue::F64(*delta));
                    pin_values.insert((id, "exec".into()), IrValue::Bool(true));
                    pin_values.insert((id, "out".into()), IrValue::Bool(true));
                }
                (
                    VisualGraphTrigger::OnSignal { signal_name },
                    VisualGraphNodeKind::OnSignal {
                        signal_name: expected,
                    },
                ) if signal_name == expected => {
                    flow_queue.push_back(id);
                    pin_values.insert((id, "exec".into()), IrValue::Bool(true));
                    pin_values.insert((id, "out".into()), IrValue::Bool(true));
                }
                (
                    VisualGraphTrigger::OnArborReactive { event, intensity },
                    VisualGraphNodeKind::ArborReactiveTrigger {
                        event: expected, ..
                    },
                ) if event == expected => {
                    flow_queue.push_back(id);
                    pin_values.insert((id, "intensity".into()), IrValue::F64(*intensity));
                    pin_values.insert((id, "exec".into()), IrValue::Bool(true));
                    pin_values.insert((id, "out".into()), IrValue::Bool(true));
                }
                _ => {}
            }
        }

        let mut steps = 0;
        let max_steps = 1000;

        while let Some(curr_id) = flow_queue.pop_front() {
            if steps >= max_steps {
                break;
            }
            steps += 1;

            let Some(node) = self.nodes.get(&curr_id) else {
                continue;
            };
            report.executed_nodes.push(curr_id);

            match &node.kind {
                VisualGraphNodeKind::OnReady
                | VisualGraphNodeKind::OnProcess
                | VisualGraphNodeKind::OnSignal { .. } => {
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "out", &mut flow_queue);
                }
                VisualGraphNodeKind::GetProperty { node_id, property } => {
                    let val = scene
                        .nodes
                        .get(node_id)
                        .and_then(|n| n.properties.get(property))
                        .cloned()
                        .unwrap_or(IrValue::Nil);
                    pin_values.insert((curr_id, "value".into()), val.clone());
                    pin_values.insert((curr_id, "out".into()), val);
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                }
                VisualGraphNodeKind::SetProperty { node_id, property } => {
                    let val = self
                        .resolve_input(curr_id, "value", &mut pin_values, scene)
                        .or_else(|| self.resolve_input(curr_id, "in", &mut pin_values, scene))
                        .or_else(|| node.properties.get("value").cloned())
                        .unwrap_or(IrValue::Nil);

                    if let Some(target) = scene.nodes.get_mut(node_id) {
                        target.properties.insert(property.clone(), val.clone());
                    }
                    report
                        .mutated_properties
                        .push((*node_id, property.clone(), val));

                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "out", &mut flow_queue);
                }
                VisualGraphNodeKind::EmitSignal {
                    from_node,
                    signal_name,
                } => {
                    report
                        .emitted_signals
                        .push((*from_node, signal_name.clone()));
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "out", &mut flow_queue);
                }
                VisualGraphNodeKind::TuneFeel { key } => {
                    let val = self
                        .resolve_input(curr_id, "value", &mut pin_values, scene)
                        .or_else(|| node.properties.get("value").cloned());

                    if let Some(IrValue::F64(num)) = val {
                        scene.feel_overrides.insert(key.clone(), num);
                        report.tuned_feel.push((key.clone(), num));
                    }
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "out", &mut flow_queue);
                }
                VisualGraphNodeKind::Branch => {
                    let cond = self
                        .resolve_input(curr_id, "condition", &mut pin_values, scene)
                        .or_else(|| node.properties.get("condition").cloned())
                        .unwrap_or(IrValue::Bool(false));

                    let branch_pin = if is_truthy(&cond) { "true" } else { "false" };
                    self.forward_flow(curr_id, branch_pin, &mut flow_queue);
                }
                VisualGraphNodeKind::Sequence => {
                    // Forward across sequential output pins: "0", "1", "2"... or pins starting with "out_"
                    let mut seq_conns: Vec<&VisualGraphConnection> = self
                        .connections
                        .iter()
                        .filter(|c| c.from_node == curr_id)
                        .collect();
                    seq_conns.sort_by_key(|c| c.from_pin.clone());
                    for conn in seq_conns {
                        flow_queue.push_back(conn.to_node);
                    }
                }
                VisualGraphNodeKind::MathOp { op } => {
                    let a = self
                        .resolve_input(curr_id, "a", &mut pin_values, scene)
                        .or_else(|| node.properties.get("a").cloned());
                    let b = self
                        .resolve_input(curr_id, "b", &mut pin_values, scene)
                        .or_else(|| node.properties.get("b").cloned());
                    let c = self
                        .resolve_input(curr_id, "c", &mut pin_values, scene)
                        .or_else(|| node.properties.get("c").cloned());

                    if let Some(res) = evaluate_math_op(*op, a.as_ref(), b.as_ref(), c.as_ref()) {
                        pin_values.insert((curr_id, "result".into()), res.clone());
                        pin_values.insert((curr_id, "out".into()), res);
                    }
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                }
                VisualGraphNodeKind::NiagaraModuleNode {
                    emitter_node,
                    stage,
                    module_name,
                } => {
                    let bytecode =
                        compile_single_niagara_module(node, *emitter_node, *stage, module_name);
                    let digest = bytecode.digest();
                    pin_values.insert(
                        (curr_id, "bytecode_hash".into()),
                        IrValue::I64(digest as i64),
                    );
                    pin_values.insert(
                        (curr_id, "stage".into()),
                        IrValue::String(stage.as_str().into()),
                    );
                    if let Some(target) = scene.nodes.get_mut(emitter_node) {
                        target.properties.insert(
                            "vector_vm_bytecode_hash".into(),
                            IrValue::I64(digest as i64),
                        );
                        target.properties.insert(
                            "niagara_stage".into(),
                            IrValue::String(stage.as_str().into()),
                        );
                    }
                    report.mutated_properties.push((
                        *emitter_node,
                        "vector_vm_bytecode_hash".into(),
                        IrValue::I64(digest as i64),
                    ));
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "out", &mut flow_queue);
                }
                VisualGraphNodeKind::ArborReactiveTrigger {
                    arbor_node,
                    event,
                    signal_name,
                    feel_key,
                    feel_value,
                } => {
                    let intensity = match pin_values.get(&(curr_id, "intensity".into())) {
                        Some(IrValue::F64(scale)) if scale.is_finite() => *scale,
                        _ => 1.0,
                    };
                    let resolved_signal = if signal_name.is_empty() {
                        event.default_signal_name().to_string()
                    } else {
                        signal_name.clone()
                    };
                    let resolved_key = if feel_key.is_empty() {
                        event.default_feel_key().to_string()
                    } else {
                        feel_key.clone()
                    };
                    let resolved_val = feel_value * intensity;

                    report
                        .emitted_signals
                        .push((*arbor_node, resolved_signal.clone()));
                    scene
                        .feel_overrides
                        .insert(resolved_key.clone(), resolved_val);
                    report.tuned_feel.push((resolved_key, resolved_val));
                    pin_values.insert((curr_id, "signal".into()), IrValue::String(resolved_signal));
                    pin_values.insert((curr_id, "value".into()), IrValue::F64(resolved_val));
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "out", &mut flow_queue);
                }
                VisualGraphNodeKind::SopNode { op, .. } => {
                    pin_values.insert(
                        (curr_id, "sop_op".into()),
                        IrValue::String(sop_op_label(op).into()),
                    );
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "geo_out_0", &mut flow_queue);
                }
                VisualGraphNodeKind::WrangleVmNode { domain, code, .. } => {
                    if let Ok(compiled) = CompiledWrangle::compile(code, *domain) {
                        pin_values.insert(
                            (curr_id, "egraph_unions".into()),
                            IrValue::I64(compiled.ir.egraph_unions as i64),
                        );
                        report.wrangle_compilations.push((curr_id, compiled.ir));
                    }
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "geo_out_0", &mut flow_queue);
                }
                VisualGraphNodeKind::CopNode { kind, .. } => {
                    pin_values.insert(
                        (curr_id, "cop_kind".into()),
                        IrValue::String(format!("{:?}", kind.output_kind())),
                    );
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "cop_out_0", &mut flow_queue);
                }
                VisualGraphNodeKind::GeoDetailInput { geo, .. } => {
                    report.cooked_geo_nodes.insert(curr_id, Arc::clone(geo));
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "geo_out_0", &mut flow_queue);
                }
                VisualGraphNodeKind::CausalFieldIntervention {
                    target_node,
                    command,
                } => {
                    let verb = phystalk_verb_label(command);
                    if let Some(tid) = target_node
                        && let Some(target) = scene.nodes.get_mut(tid)
                    {
                        target
                            .properties
                            .insert("last_phystalk_verb".into(), IrValue::String(verb.into()));
                        report.mutated_properties.push((
                            *tid,
                            "last_phystalk_verb".into(),
                            IrValue::String(verb.into()),
                        ));
                    }
                    self.forward_flow(curr_id, "exec", &mut flow_queue);
                    self.forward_flow(curr_id, "field_out", &mut flow_queue);
                }
            }
        }

        report
    }

    fn forward_flow(&self, from_node: u32, from_pin: &str, flow_queue: &mut VecDeque<u32>) {
        for conn in &self.connections {
            if conn.from_node == from_node && conn.from_pin == from_pin {
                flow_queue.push_back(conn.to_node);
            }
        }
    }

    fn resolve_input(
        &self,
        node_id: u32,
        pin: &str,
        pin_values: &mut BTreeMap<(u32, String), IrValue>,
        scene: &IrScene,
    ) -> Option<IrValue> {
        let mut visiting = BTreeSet::new();
        self.resolve_input_inner(node_id, pin, pin_values, scene, &mut visiting, 0)
    }

    fn resolve_input_inner(
        &self,
        node_id: u32,
        pin: &str,
        pin_values: &mut BTreeMap<(u32, String), IrValue>,
        scene: &IrScene,
        visiting: &mut BTreeSet<u32>,
        depth: usize,
    ) -> Option<IrValue> {
        const MAX_RESOLVE_DEPTH: usize = 128;
        if depth >= MAX_RESOLVE_DEPTH {
            return None;
        }
        let conn = self
            .connections
            .iter()
            .find(|c| c.to_node == node_id && c.to_pin == pin)?;

        if let Some(val) = pin_values.get(&(conn.from_node, conn.from_pin.clone())) {
            return Some(val.clone());
        }

        // Guard against cycles in data-producer subgraphs (e.g. MathOp cycles).
        if !visiting.insert(conn.from_node) {
            return None;
        }

        // If the source node is a data producer that hasn't evaluated yet, evaluate it
        let Some(src_node) = self.nodes.get(&conn.from_node) else {
            visiting.remove(&conn.from_node);
            return None;
        };
        let out = match &src_node.kind {
            VisualGraphNodeKind::GetProperty {
                node_id: prop_node,
                property,
            } => {
                let val = scene
                    .nodes
                    .get(prop_node)
                    .and_then(|n| n.properties.get(property))
                    .cloned()
                    .unwrap_or(IrValue::Nil);
                pin_values.insert((conn.from_node, conn.from_pin.clone()), val.clone());
                Some(val)
            }
            VisualGraphNodeKind::MathOp { op } => {
                let a = self
                    .resolve_input_inner(
                        conn.from_node,
                        "a",
                        pin_values,
                        scene,
                        visiting,
                        depth + 1,
                    )
                    .or_else(|| src_node.properties.get("a").cloned());
                let b = self
                    .resolve_input_inner(
                        conn.from_node,
                        "b",
                        pin_values,
                        scene,
                        visiting,
                        depth + 1,
                    )
                    .or_else(|| src_node.properties.get("b").cloned());
                let c = self
                    .resolve_input_inner(
                        conn.from_node,
                        "c",
                        pin_values,
                        scene,
                        visiting,
                        depth + 1,
                    )
                    .or_else(|| src_node.properties.get("c").cloned());

                let res = evaluate_math_op(*op, a.as_ref(), b.as_ref(), c.as_ref())?;
                pin_values.insert((conn.from_node, conn.from_pin.clone()), res.clone());
                Some(res)
            }
            _ => None,
        };
        visiting.remove(&conn.from_node);
        out
    }
}

fn is_truthy(val: &IrValue) -> bool {
    match val {
        IrValue::Bool(b) => *b,
        IrValue::F64(f) => *f != 0.0 && !f.is_nan(),
        IrValue::String(s) => !s.is_empty(),
        IrValue::Array(a) => !a.is_empty(),
        IrValue::Map(m) => !m.is_empty(),
        IrValue::Nil => false,
        _ => true,
    }
}

fn evaluate_math_op(
    op: MathOperator,
    a: Option<&IrValue>,
    b: Option<&IrValue>,
    c: Option<&IrValue>,
) -> Option<IrValue> {
    match (a, b) {
        (Some(IrValue::F64(va)), Some(IrValue::F64(vb))) => {
            let res = match op {
                MathOperator::Add => va + vb,
                MathOperator::Subtract => va - vb,
                MathOperator::Multiply => va * vb,
                MathOperator::Divide => {
                    if vb.abs() > 1e-9 {
                        va / vb
                    } else {
                        0.0
                    }
                }
                MathOperator::Min => va.min(*vb),
                MathOperator::Max => va.max(*vb),
                MathOperator::Clamp => {
                    let vc = if let Some(IrValue::F64(v)) = c {
                        *v
                    } else {
                        1.0
                    };
                    va.clamp(*vb, vc)
                }
            };
            Some(IrValue::F64(res))
        }
        (Some(IrValue::Vec3(va)), Some(IrValue::Vec3(vb))) => {
            let res = match op {
                MathOperator::Add => [va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]],
                MathOperator::Subtract => [va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]],
                MathOperator::Multiply => [va[0] * vb[0], va[1] * vb[1], va[2] * vb[2]],
                MathOperator::Divide => [
                    if vb[0].abs() > 1e-9 {
                        va[0] / vb[0]
                    } else {
                        0.0
                    },
                    if vb[1].abs() > 1e-9 {
                        va[1] / vb[1]
                    } else {
                        0.0
                    },
                    if vb[2].abs() > 1e-9 {
                        va[2] / vb[2]
                    } else {
                        0.0
                    },
                ],
                MathOperator::Min => [va[0].min(vb[0]), va[1].min(vb[1]), va[2].min(vb[2])],
                MathOperator::Max => [va[0].max(vb[0]), va[1].max(vb[1]), va[2].max(vb[2])],
                MathOperator::Clamp => {
                    let vc = if let Some(IrValue::Vec3(v)) = c {
                        *v
                    } else {
                        [1.0, 1.0, 1.0]
                    };
                    [
                        va[0].clamp(vb[0], vc[0]),
                        va[1].clamp(vb[1], vc[1]),
                        va[2].clamp(vb[2], vc[2]),
                    ]
                }
            };
            Some(IrValue::Vec3(res))
        }
        (Some(IrValue::Vec3(va)), Some(IrValue::F64(vb))) => {
            let s = *vb as f32;
            let res = match op {
                MathOperator::Add => [va[0] + s, va[1] + s, va[2] + s],
                MathOperator::Subtract => [va[0] - s, va[1] - s, va[2] - s],
                MathOperator::Multiply => [va[0] * s, va[1] * s, va[2] * s],
                MathOperator::Divide => {
                    if s.abs() > 1e-6 {
                        [va[0] / s, va[1] / s, va[2] / s]
                    } else {
                        *va
                    }
                }
                _ => *va,
            };
            Some(IrValue::Vec3(res))
        }
        (Some(val), None) => Some(val.clone()),
        _ => None,
    }
}

fn prop_f32(node: &VisualGraphNode, key: &str, default: f32) -> f32 {
    match node.properties.get(key) {
        Some(IrValue::F64(v)) => *v as f32,
        Some(IrValue::I64(v)) => *v as f32,
        _ => default,
    }
}

fn prop_u64(node: &VisualGraphNode, key: &str, default: u64) -> u64 {
    match node.properties.get(key) {
        Some(IrValue::I64(v)) if *v >= 0 => *v as u64,
        Some(IrValue::F64(v)) if *v >= 0.0 => *v as u64,
        _ => default,
    }
}

fn compile_single_niagara_module(
    node: &VisualGraphNode,
    emitter_node: NodeId,
    stage: NiagaraModuleStage,
    module_name: &str,
) -> VectorVmBytecode {
    let instructions = match stage {
        NiagaraModuleStage::Spawn => vec![VectorVmInstruction {
            opcode: VectorVmOpcode::SpawnBurst {
                count: prop_u64(node, "count", 256) as u32,
                seed: prop_u64(node, "seed", u64::from(node.id)),
            },
            dst_reg: 0,
            src_reg: 0,
        }],
        NiagaraModuleStage::Update => vec![VectorVmInstruction {
            opcode: VectorVmOpcode::AdvectVelocity {
                dt_scale: prop_f32(node, "dt_scale", 1.0),
            },
            dst_reg: 1,
            src_reg: 0,
        }],
        NiagaraModuleStage::LbmForce => vec![VectorVmInstruction {
            opcode: VectorVmOpcode::SampleLbmWind {
                wind_gain: prop_f32(node, "wind_gain", 1.25),
                grid_cell_m: prop_f32(node, "grid_cell_m", 0.5),
            },
            dst_reg: 2,
            src_reg: 1,
        }],
        NiagaraModuleStage::CurlTurbulence => vec![VectorVmInstruction {
            opcode: VectorVmOpcode::ApplyCurlTurbulence {
                frequency: prop_f32(node, "frequency", 0.75),
                amplitude: prop_f32(node, "amplitude", 0.45),
            },
            dst_reg: 3,
            src_reg: 2,
        }],
        NiagaraModuleStage::RenderMeshlet => vec![VectorVmInstruction {
            opcode: VectorVmOpcode::SubmitMeshletDraw {
                lod_bias: prop_f32(node, "lod_bias", 0.0),
            },
            dst_reg: 4,
            src_reg: 3,
        }],
    };

    VectorVmBytecode {
        source_node_id: node.id,
        emitter_node,
        module_name: module_name.to_string(),
        stage,
        register_count: 5,
        instructions,
    }
}

fn pin_desc(
    name: impl Into<String>,
    direction: VisualPinDirection,
    pin_type: VisualPinType,
) -> VisualPinDescriptor {
    VisualPinDescriptor {
        name: name.into(),
        direction,
        pin_type,
    }
}

fn node_pins_for_kind(kind: &VisualGraphNodeKind) -> Vec<VisualPinDescriptor> {
    use VisualPinDirection::{Input, Output};
    use VisualPinType::*;

    match kind {
        VisualGraphNodeKind::OnReady
        | VisualGraphNodeKind::OnProcess
        | VisualGraphNodeKind::OnSignal { .. } => vec![
            pin_desc("exec", Output, Exec),
            pin_desc("out", Output, Exec),
            pin_desc("delta", Output, IrValue),
        ],
        VisualGraphNodeKind::Branch => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("condition", Input, IrValue),
            pin_desc("true", Output, Exec),
            pin_desc("false", Output, Exec),
        ],
        VisualGraphNodeKind::Sequence => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("0", Output, Exec),
            pin_desc("1", Output, Exec),
            pin_desc("2", Output, Exec),
            pin_desc("3", Output, Exec),
        ],
        VisualGraphNodeKind::MathOp { .. } => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("a", Input, IrValue),
            pin_desc("b", Input, IrValue),
            pin_desc("c", Input, IrValue),
            pin_desc("exec", Output, Exec),
            pin_desc("result", Output, IrValue),
            pin_desc("out", Output, IrValue),
        ],
        VisualGraphNodeKind::GetProperty { .. } => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("exec", Output, Exec),
            pin_desc("value", Output, IrValue),
            pin_desc("out", Output, IrValue),
        ],
        VisualGraphNodeKind::SetProperty { .. } | VisualGraphNodeKind::TuneFeel { .. } => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("in", Input, IrValue),
            pin_desc("value", Input, IrValue),
            pin_desc("exec", Output, Exec),
            pin_desc("out", Output, Exec),
        ],
        VisualGraphNodeKind::EmitSignal { .. } => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("exec", Output, Exec),
            pin_desc("out", Output, Exec),
        ],
        VisualGraphNodeKind::NiagaraModuleNode { .. } => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("exec", Output, Exec),
            pin_desc("out", Output, Exec),
            pin_desc("bytecode_hash", Output, IrValue),
            pin_desc("stage", Output, IrValue),
        ],
        VisualGraphNodeKind::ArborReactiveTrigger { .. } => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("intensity", Input, IrValue),
            pin_desc("exec", Output, Exec),
            pin_desc("out", Output, Exec),
            pin_desc("signal", Output, IrValue),
            pin_desc("value", Output, IrValue),
        ],
        VisualGraphNodeKind::SopNode { op, .. } => {
            let mut pins = vec![
                pin_desc("exec", Input, Exec),
                pin_desc("exec", Output, Exec),
                pin_desc("geo_out_0", Output, GeoDetail),
            ];
            match op {
                SopOp::InputPort { .. }
                | SopOp::PrimitiveGen { .. }
                | SopOp::RockForgeSop { .. }
                | SopOp::RockRecipeSop { .. } => {}
                SopOp::Merge => {
                    for idx in 0..4 {
                        pins.push(pin_desc(format!("geo_in_{idx}"), Input, GeoDetail));
                    }
                }
                SopOp::BooleanCsg { .. }
                | SopOp::SolidBoolean(_)
                | SopOp::CopyToPoints { .. }
                | SopOp::VdbCombine { .. }
                | SopOp::SurfaceTransfer(_)
                | SopOp::InstanceCopy(_)
                | SopOp::FitAlign(_)
                | SopOp::ScatterAlign(_)
                | SopOp::AttrTransfer { .. } => {
                    pins.push(pin_desc("geo_in_0", Input, GeoDetail));
                    pins.push(pin_desc("geo_in_1", Input, GeoDetail));
                }
                SopOp::AttrWrangle { .. } => {
                    pins.push(pin_desc("geo_in_0", Input, GeoDetail));
                    pins.push(pin_desc("wrangle_in", Input, WrangleIr));
                }
                _ => {
                    pins.push(pin_desc("geo_in_0", Input, GeoDetail));
                }
            }
            pins
        }
        VisualGraphNodeKind::WrangleVmNode { .. } => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("geo_in_0", Input, GeoDetail),
            pin_desc("exec", Output, Exec),
            pin_desc("geo_out_0", Output, GeoDetail),
            pin_desc("wrangle_ir", Output, WrangleIr),
        ],
        VisualGraphNodeKind::CopNode { kind, .. } => {
            let mut pins = vec![
                pin_desc("exec", Input, Exec),
                pin_desc("exec", Output, Exec),
                pin_desc("cop_out_0", Output, CopCable(kind.output_kind())),
            ];
            for port in 0..kind.max_inputs() {
                let expected = match (kind, port) {
                    (CopNodeKind::HeightToNormal(_), 0) => CopCableKind::Mono,
                    (CopNodeKind::SlopeBlur(_), 1) => CopCableKind::Mono,
                    _ => CopCableKind::Rgba,
                };
                pins.push(pin_desc(
                    format!("cop_in_{port}"),
                    Input,
                    CopCable(expected),
                ));
            }
            pins
        }
        VisualGraphNodeKind::GeoDetailInput { .. } => vec![
            pin_desc("exec", Output, Exec),
            pin_desc("geo_out_0", Output, GeoDetail),
        ],
        VisualGraphNodeKind::CausalFieldIntervention { .. } => vec![
            pin_desc("exec", Input, Exec),
            pin_desc("field_in", Input, WorldField),
            pin_desc("exec", Output, Exec),
            pin_desc("field_out", Output, WorldField),
        ],
    }
}

fn detect_cycle_dfs(
    start: u32,
    adj: &BTreeMap<u32, Vec<u32>>,
    color: &mut BTreeMap<u32, u8>,
) -> Option<(u32, u32)> {
    // Iterative 3-color DFS avoids stack overflow on deep graphs.
    color.insert(start, 1);
    let mut stack: Vec<(u32, usize)> = vec![(start, 0)];
    while let Some((node, next_idx)) = stack.last_mut() {
        let cur_node = *node;
        if let Some(nbrs) = adj.get(&cur_node)
            && *next_idx < nbrs.len()
        {
            let next = nbrs[*next_idx];
            *next_idx += 1;
            match color.get(&next).copied().unwrap_or(0) {
                1 => return Some((cur_node, next)),
                0 => {
                    color.insert(next, 1);
                    stack.push((next, 0));
                }
                _ => {}
            }
        } else {
            color.insert(cur_node, 2);
            stack.pop();
        }
    }
    None
}

fn parse_pin_port(pin: &str, prefix: &str) -> Option<usize> {
    pin.strip_prefix(prefix)?.parse::<usize>().ok()
}

fn sop_op_label(op: &SopOp) -> &'static str {
    match op {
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
        SopOp::PolyBevel(_) => "PolyBevel",
        SopOp::PolyExtrude(_) => "PolyExtrude",
        SopOp::PolyBridge(_) => "PolyBridge",
        SopOp::PolyFill(_) => "PolyFill",
        SopOp::Subdivide(_) => "Subdivide",
        SopOp::RbdMaterialFracture { .. } => "RbdMaterialFracture",
        SopOp::BlendShapes(_) => "BlendShapes",
        SopOp::SequenceBlend(_) => "SequenceBlend",
        SopOp::ConvexDecompose(_) => "ConvexDecompose",
        SopOp::Bevel(_) => "Bevel",
        SopOp::Extrude(_) => "Extrude",
        SopOp::ForEach(_) => "ForEach",
        SopOp::BuildingShell(_) => "BuildingShell",
        SopOp::SolidBoolean(_) => "SolidBoolean",
        SopOp::Connectivity { .. } => "Connectivity",
        SopOp::FindShortestPath { .. } => "FindShortestPath",
        SopOp::Remesh { .. } => "Remesh",
        SopOp::SdfMorph { .. } => "SdfMorph",
        SopOp::ConvertVdbAdaptive { .. } => "ConvertVdbAdaptive",
        SopOp::Resample(_) => "Resample",
        SopOp::Sweep(_) => "Sweep",
        SopOp::Loft(_) => "Loft",
        SopOp::LoopCut(_) => "LoopCut",
        SopOp::Knife(_) => "Knife",
        SopOp::SurfaceWalk(_) => "SurfaceWalk",
        SopOp::CurveAnimate(_) => "CurveAnimate",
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
    }
}

fn phystalk_verb_label(cmd: &PhysTalkCommand) -> &'static str {
    match cmd {
        PhysTalkCommand::InjectHeat { .. } => "InjectHeat",
        PhysTalkCommand::InjectMoisture { .. } => "InjectMoisture",
        PhysTalkCommand::ApplyImpulse { .. } => "ApplyImpulse",
        PhysTalkCommand::PaintResponseCard { .. } => "PaintResponseCard",
        PhysTalkCommand::IgniteStimulus { .. } => "IgniteStimulus",
        PhysTalkCommand::CarveTrench { .. } => "CarveTrench",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrNode;

    #[test]
    fn niagara_module_nodes_compile_to_vector_vm_bytecode_and_semantic_edges() {
        let emitter = NodeId::new(10, 1).unwrap();
        let canopy = NodeId::new(11, 1).unwrap();
        let mut graph = VisualGraph::new("vg_niagara_arbor", "LeafTurbulence");

        graph.add_node(
            VisualGraphNode::new(
                1,
                VisualGraphNodeKind::NiagaraModuleNode {
                    emitter_node: emitter,
                    stage: NiagaraModuleStage::Spawn,
                    module_name: "LeafBurst".into(),
                },
                [0.0, 0.0],
            )
            .with_property("count", IrValue::I64(512)),
        );
        graph.add_node(VisualGraphNode::new(
            2,
            VisualGraphNodeKind::NiagaraModuleNode {
                emitter_node: emitter,
                stage: NiagaraModuleStage::LbmForce,
                module_name: "CanopyLbmWind".into(),
            },
            [120.0, 0.0],
        ));
        graph.add_node(VisualGraphNode::new(
            3,
            VisualGraphNodeKind::NiagaraModuleNode {
                emitter_node: emitter,
                stage: NiagaraModuleStage::CurlTurbulence,
                module_name: "EddyCurl".into(),
            },
            [240.0, 0.0],
        ));
        graph.add_node(VisualGraphNode::new(
            4,
            VisualGraphNodeKind::NiagaraModuleNode {
                emitter_node: emitter,
                stage: NiagaraModuleStage::RenderMeshlet,
                module_name: "LeafMeshlets".into(),
            },
            [360.0, 0.0],
        ));
        graph.add_node(VisualGraphNode::new(
            5,
            VisualGraphNodeKind::SetProperty {
                node_id: canopy,
                property: "foliage_wind_active".into(),
            },
            [480.0, 0.0],
        ));

        graph.connect(1, "exec", 2, "exec");
        graph.connect(2, "exec", 3, "exec");
        graph.connect(3, "exec", 4, "exec");
        graph.connect(4, "exec", 5, "exec");

        let compiled = graph.compile_niagara_vector_vm();
        assert_eq!(compiled.bytecodes.len(), 4);
        assert_eq!(compiled.bytecodes[0].stage, NiagaraModuleStage::Spawn);
        assert_eq!(compiled.bytecodes[1].stage, NiagaraModuleStage::LbmForce);
        assert_eq!(
            compiled.bytecodes[2].stage,
            NiagaraModuleStage::CurlTurbulence
        );
        assert_eq!(
            compiled.bytecodes[3].stage,
            NiagaraModuleStage::RenderMeshlet
        );
        for bc in &compiled.bytecodes {
            let bytes = bc.encode_bytes();
            assert!(bytes.starts_with(b"VVM1"));
            assert_ne!(bc.digest(), 0);
        }
        assert!(compiled.semantic_edges.iter().any(|e| e.from == emitter
            && e.to == canopy
            && e.relation.contains("foliage_wind_active")));
    }

    #[test]
    fn arbor_reactive_trigger_emits_signal_and_tunes_feel() {
        let mut scene = IrScene::new("ArborReactive");
        let pine = NodeId::new(20, 1).unwrap();
        scene.nodes.insert(
            pine,
            IrNode {
                id: pine,
                name: "PineStand".into(),
                class_name: "ArborStandNode".into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec!["arbor".into()],
            },
        );

        let mut graph = VisualGraph::new("vg_arbor_react", "ReactiveCanopy");
        graph.add_node(VisualGraphNode::new(
            1,
            VisualGraphNodeKind::ArborReactiveTrigger {
                arbor_node: pine,
                event: ArborReactiveEvent::WindGust,
                signal_name: "canopy_gust".into(),
                feel_key: "arbor.gust_sway".into(),
                feel_value: 0.75,
            },
            [0.0, 0.0],
        ));
        graph.add_node(VisualGraphNode::new(
            2,
            VisualGraphNodeKind::ArborReactiveTrigger {
                arbor_node: pine,
                event: ArborReactiveEvent::BranchSnap,
                signal_name: "branch_snapped".into(),
                feel_key: "arbor.snap_trauma".into(),
                feel_value: 0.5,
            },
            [0.0, 120.0],
        ));

        let edges = graph.compile_to_semantic_edges();
        assert!(edges.iter().any(|e| e.from == pine
            && e.relation.contains("WindGust")
            && e.relation.contains("canopy_gust")));

        let report = graph.evaluate(
            &VisualGraphTrigger::OnArborReactive {
                event: ArborReactiveEvent::WindGust,
                intensity: 2.0,
            },
            &mut scene,
        );
        assert_eq!(report.emitted_signals, vec![(pine, "canopy_gust".into())]);
        assert_eq!(report.tuned_feel, vec![("arbor.gust_sway".into(), 1.5)]);
        assert_eq!(scene.feel_overrides.get("arbor.gust_sway"), Some(&1.5));
    }

    #[test]
    fn sop_dag_roundtrips_through_visual_graph_with_typed_pins_and_merkle_parity() {
        use foreplay_polyamour::sop_dag::SopPrimitiveKind;

        let mut dag = SopDag::new();
        let n_cube = dag.add_node(
            "base_cube",
            SopOp::PrimitiveGen {
                kind: SopPrimitiveKind::Cube,
                size: [2.0, 2.0, 2.0],
                segments: 2,
                rings: 2,
            },
        );
        let n_wrangle = dag.add_node(
            "lift_top",
            SopOp::AttrWrangle {
                domain: AttrDomain::Point,
                code: "@P.y = @P.y + 2.5; @moisture = 0.65;".into(),
            },
        );
        let n_uv = dag.add_node(
            "auto_uv",
            SopOp::AutoUv {
                scale: 1.0,
                padding: 0.05,
                mode: Default::default(),
            },
        );
        dag.connect(n_cube, 0, n_wrangle, 0).unwrap();
        dag.connect(n_wrangle, 0, n_uv, 0).unwrap();
        dag.set_display_node(n_uv).unwrap();

        let owner = NodeId::new(7, 1).unwrap();
        let vg = VisualGraph::from_sop_dag("vg_sop_rt", "RockPipeline", &dag, Some(owner));
        assert_eq!(vg.nodes.len(), 3);
        assert_eq!(vg.connections.len(), 2);
        vg.validate_typed_connections().unwrap();

        let conv = vg.to_sop_dag().unwrap();
        assert_eq!(conv.dag.node_count(), 3);
        assert_eq!(conv.sop_edges.len(), 2);

        let mut cache_orig = SopCache::new();
        let mut cache_rt = SopCache::new();
        let ctx = WrangleEvalContext::default();
        let (geo_orig, rep_orig) = dag
            .cook_node_with_report(n_uv, &mut cache_orig, &[], &ctx)
            .unwrap();
        let (geo_rt, rep_rt) = conv
            .dag
            .cook_node_with_report(conv.dag.display_node().unwrap(), &mut cache_rt, &[], &ctx)
            .unwrap();

        assert_eq!(geo_orig.point_count, geo_rt.point_count);
        assert_eq!(geo_orig.prim_count, geo_rt.prim_count);
        assert_eq!(rep_orig.output_hash, rep_rt.output_hash);

        let mut scene = IrScene::new("SopEvalScene");
        let eval_rep = vg.evaluate(
            &VisualGraphTrigger::OnSopCook {
                external_inputs: vec![],
                wrangle_ctx: ctx,
            },
            &mut scene,
        );
        assert_eq!(eval_rep.cooked_geo_nodes.len(), 3);
        assert!(eval_rep.sop_cook_report.is_some());
    }

    #[test]
    fn visual_graph_typed_cop_and_wrangle_pins_reject_mismatch_and_cycles() {
        use crate::cop_bridge::{SlopeBlurConfig, WorleyCellConfig};

        let owner = NodeId::new(8, 1).unwrap();
        let mut vg = VisualGraph::new("vg_typed_cop", "CopAndWrangle");
        vg.add_node(VisualGraphNode::new(
            1,
            VisualGraphNodeKind::CopNode {
                scene_node: Some(owner),
                cop_id: None,
                kind: CopNodeKind::WorleyCell(WorleyCellConfig::default()),
            },
            [0.0, 0.0],
        ));
        vg.add_node(VisualGraphNode::new(
            2,
            VisualGraphNodeKind::CopNode {
                scene_node: Some(owner),
                cop_id: None,
                kind: CopNodeKind::SlopeBlur(SlopeBlurConfig::default()),
            },
            [200.0, 0.0],
        ));
        vg.add_node(VisualGraphNode::new(
            3,
            VisualGraphNodeKind::WrangleVmNode {
                scene_node: Some(owner),
                domain: AttrDomain::Point,
                code: "@P.y = @P.y + 0.5;".into(),
            },
            [400.0, 0.0],
        ));

        // Valid Mono -> Rgba/Mono pins on SlopeBlur
        vg.connect(1, "cop_out_0", 2, "cop_in_0");
        vg.connect(1, "cop_out_0", 2, "cop_in_1");
        vg.validate_typed_connections().unwrap();

        let cop_conv = vg.to_poly_cop_graph(32, 32).unwrap();
        assert_eq!(cop_conv.visual_to_cop.len(), 2);

        let mut scene = IrScene::new("CopEvalScene");
        let cop_report = vg.evaluate(
            &VisualGraphTrigger::OnCopEvaluate {
                width: 16,
                height: 16,
            },
            &mut scene,
        );
        assert_eq!(cop_report.evaluated_cop_cables.len(), 2);

        // Invalid: CopCable(Mono) -> GeoDetail input pin must be rejected!
        vg.connect(1, "cop_out_0", 3, "geo_in_0");
        assert!(matches!(
            vg.validate_typed_connections(),
            Err(VisualGraphBridgeError::TypeMismatch { .. })
        ));

        // Remove mismatched wire and test cycle rejection on Wrangle -> Wrangle
        vg.disconnect(1, "cop_out_0", 3, "geo_in_0");
        vg.add_node(VisualGraphNode::new(
            4,
            VisualGraphNodeKind::WrangleVmNode {
                scene_node: Some(owner),
                domain: AttrDomain::Point,
                code: "@moisture = 1.0;".into(),
            },
            [600.0, 0.0],
        ));
        vg.connect(3, "geo_out_0", 4, "geo_in_0");
        vg.connect(4, "geo_out_0", 3, "geo_in_0");
        assert!(matches!(
            vg.validate_typed_connections(),
            Err(VisualGraphBridgeError::CycleDetected { .. })
        ));
    }

    #[test]
    fn cyclic_math_op_and_deep_dag_do_not_stack_overflow() {
        // 1. Cyclic MathOp nodes must terminate cleanly instead of infinite recursion.
        let mut vg = VisualGraph::new("cyclic_math", "Cyclic MathOp");
        let target = NodeId::new(1, 1).unwrap();
        vg.add_node(VisualGraphNode::new(
            1,
            VisualGraphNodeKind::OnProcess,
            [0.0, 0.0],
        ));
        vg.add_node(VisualGraphNode::new(
            2,
            VisualGraphNodeKind::MathOp {
                op: MathOperator::Add,
            },
            [100.0, 0.0],
        ));
        vg.add_node(VisualGraphNode::new(
            3,
            VisualGraphNodeKind::MathOp {
                op: MathOperator::Add,
            },
            [200.0, 0.0],
        ));
        vg.add_node(VisualGraphNode::new(
            4,
            VisualGraphNodeKind::SetProperty {
                node_id: target,
                property: "x".into(),
            },
            [300.0, 0.0],
        ));
        vg.connect(1, "exec", 4, "exec");
        vg.connect(2, "result", 3, "a");
        vg.connect(3, "result", 2, "a");
        vg.connect(2, "result", 4, "value");

        let mut scene = IrScene::new("CyclicMathScene");
        let _report = vg.evaluate(&VisualGraphTrigger::OnProcess { delta: 0.016 }, &mut scene);

        // 2. Deep 4,000-node DAG must validate iteratively without stack overflow.
        let mut deep_vg = VisualGraph::new("deep_dag", "Deep DAG");
        let count = 4_000u32;
        for id in 1..=count {
            deep_vg.add_node(VisualGraphNode::new(
                id,
                VisualGraphNodeKind::WrangleVmNode {
                    scene_node: Some(target),
                    domain: AttrDomain::Point,
                    code: "@P.y = @P.y;".into(),
                },
                [id as f32, 0.0],
            ));
            if id > 1 {
                deep_vg.connect(id - 1, "geo_out_0", id, "geo_in_0");
            }
        }
        deep_vg
            .validate_typed_connections()
            .expect("deep acyclic DAG must validate without stack overflow");
    }
}
