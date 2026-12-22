// SPDX-License-Identifier: GPL-3.0-only
//! MandalaEffect `SopDag` + `PolyCopGpu` + `WrangleVM` + `.fhda` Node Network Dock (`foreplay-editor`).
//!
//! Renders Studio Obsidian & Chroma interactive node canvases for:
//! - `SopDag` (`Display` / `Template` / `Bypass` / `Lock` flags + 256-bit `MerkleHash` cache badges)
//! - `PolyCopGraph` (`CopCable` color-coded wires: `Mono`, `Rgb`, `Rgba`, `Uvw`, `GeoAttrRaster`,
//!   `HeightField`, `SdfBrickSlice`, `PbrBundle`)
//! - `WrangleVM` live editor with `EGraph` optimization diff + `wgpu::naga` WGSL status
//! - `.fhda` `Proc3D` typed parameter knobs
//!
//! CRITICAL `AGENTS.md` §1 RULE: Every scene mutation dispatches strictly through
//! `EditorCommand` / `McpBubbleTransactionBatch` via `ForeplayEditorApp::execute_command`.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::Vec2;
use egui::epaint::CubicBezierShape;
use egui::{
    Align2, Color32, ColorImage, DragValue, FontId, Pos2, Rect, RichText, ScrollArea, Sense,
    Stroke, TextureHandle, TextureOptions, Ui,
};
use foreplay_atlas::diegetic_mcp_director::{
    CopPatchAction, CopPatchNodeRef, FhdaOperationMode, GlassBoxBubbleReceipt,
    InsideOutBubbleIntent, SopPatchAction, SopPatchNodeRef, plan_inside_out_mcp_intent,
    validate_wrangle_wgsl_naga,
};
use foreplay_core::rock_forge::RockArchetype;
use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockRecipe};
use foreplay_ir::{IrValue, NodeId};
use foreplay_polyamour::geo_detail::{AttrDomain, GeoDetail, SpreadsheetSlice};
use foreplay_polyamour::sop_dag::{
    CookReport, FhdaAsset, FhdaParamDef, FhdaParamType, FhdaParamValue,
    MerkleHash as SopMerkleHash, SopCache, SopDag, SopNodeId, SopOp, SopPrimitiveKind,
};
use foreplay_polyamour::wrangle_vm::{
    CompiledWrangle, Stmt, WrangleEvalContext, WrangleIr, parse_wrangle,
};
use foreplay_terrain::field::HeightField;
use foreplay_terrain::graph::MerkleHash as CopMerkleHash;
use foreplay_terrain::poly_cop::{
    CopCable, CopCableKind, CopInputConfig, CopNodeId, CopNodeKind, CurlWarpConfig,
    HeightToNormalConfig, PbrAssembleConfig, PolyCopCache, PolyCopGpu, PolyCopGraph, SlapCompState,
    StrataRampConfig, WorleyCellConfig, WorleyMode,
};

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI,
    CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, STUDIO_OBSIDIAN_ACCENT, STUDIO_OBSIDIAN_BORDER,
    STUDIO_OBSIDIAN_CANVAS, STUDIO_OBSIDIAN_CARD, STUDIO_OBSIDIAN_PANEL,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::widgets::rotary_arc_knob_f64;

/// Active sub-view inside the MandalaEffect Node Network dock.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum MandalaSubTab {
    #[default]
    SopNetwork,
    PolyCopNetwork,
    WrangleEditor,
    FhdaKnobs,
}

impl MandalaSubTab {
    pub const ALL: [Self; 4] = [
        Self::SopNetwork,
        Self::PolyCopNetwork,
        Self::WrangleEditor,
        Self::FhdaKnobs,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SopNetwork => "🔷 SOP DAG",
            Self::PolyCopNetwork => "🎨 PolyCopGpu",
            Self::WrangleEditor => "⚙ WrangleVM & EGraph",
            Self::FhdaKnobs => "🎛 .fhda Proc3D",
        }
    }
}

/// Toggleable per-node flags in [`SopDag`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SopFlagKind {
    Display,
    Template,
    Bypass,
    Lock,
}

/// Summary of EGraph equality-saturation optimization pass on the active WrangleVM source.
#[derive(Clone, Debug, PartialEq)]
pub struct WrangleEGraphDiff {
    pub raw_stmt_count: usize,
    pub raw_ast_op_count: usize,
    pub optimized_ssa_instrs: usize,
    pub optimized_stores: usize,
    pub egraph_unions: usize,
    pub is_pure_elementwise: bool,
    pub uses_spatial_query: bool,
}

/// Preset operator templates addable directly in the SOP network canvas.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SopPresetTemplate {
    PrimitiveCube,
    TransformLift,
    RockForgeBasalt,
    VoronoiFracture,
    AttrWrangleWave,
    AutoUv,
    PolyReduceHalf,
}

impl SopPresetTemplate {
    pub const ALL: [Self; 7] = [
        Self::PrimitiveCube,
        Self::TransformLift,
        Self::RockForgeBasalt,
        Self::VoronoiFracture,
        Self::AttrWrangleWave,
        Self::AutoUv,
        Self::PolyReduceHalf,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::PrimitiveCube => "+ Cube SOP",
            Self::TransformLift => "+ Transform",
            Self::RockForgeBasalt => "+ RockForge",
            Self::VoronoiFracture => "+ Voronoi Shatter",
            Self::AttrWrangleWave => "+ AttrWrangle",
            Self::AutoUv => "+ AutoUV",
            Self::PolyReduceHalf => "+ PolyReduce 50%",
        }
    }

    pub fn build_op(self) -> (&'static str, SopOp) {
        match self {
            Self::PrimitiveCube => (
                "cube_sop",
                SopOp::PrimitiveGen {
                    kind: SopPrimitiveKind::Cube,
                    size: [2.0, 2.0, 2.0],
                    segments: 4,
                    rings: 4,
                },
            ),
            Self::TransformLift => (
                "xform_sop",
                SopOp::Transform {
                    translate: [0.0, 0.5, 0.0],
                    rotate_deg: [0.0, 15.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                },
            ),
            Self::RockForgeBasalt => (
                "rock_forge_sop",
                SopOp::RockRecipeSop {
                    recipe: RockRecipe {
                        subdivisions: 6,
                        ..RockRecipe::preset(RockFormation::ColumnarBasalt, 2.8, 2.2, 42)
                    },
                },
            ),
            Self::VoronoiFracture => (
                "voronoi_shatter",
                SopOp::VoronoiFracture {
                    cell_count: 5,
                    seed: 99,
                    interior_material_id: 2,
                    explode_offset: 0.15,
                },
            ),
            Self::AttrWrangleWave => (
                "wrangle_deform",
                SopOp::AttrWrangle {
                    domain: AttrDomain::Point,
                    code: "@P.y = @P.y + sin(@P.x * 2.0) * 0.25;\n@moisture = clamp(@P.y * 0.35 + 0.2, 0.0, 1.0);".into(),
                },
            ),
            Self::AutoUv => (
                "auto_uv",
                SopOp::AutoUv {
                    scale: 1.0,
                    padding: 0.04,
                    mode: Default::default(),
                },
            ),
            Self::PolyReduceHalf => (
                "poly_reduce",
                SopOp::PolyReduceAttr {
                    target_ratio: 0.5,
                    attr_weight: 2.0,
                    crease_lock_weight: 10.0,
                },
            ),
        }
    }
}

/// Persistent state for the MandalaEffect `SopDag` + `PolyCopGpu` + `WrangleVM` + `.fhda` dock.
#[derive(Clone)]
pub struct MandalaGraphState {
    pub active_subtab: MandalaSubTab,
    pub sop_graph_name: String,
    pub sop_dag: SopDag,
    pub sop_cache: SopCache,
    pub sop_node_ids: Vec<SopNodeId>,
    pub sop_node_positions: BTreeMap<SopNodeId, [f32; 2]>,
    pub selected_sop_node: Option<SopNodeId>,
    pub sop_target_scene_node: Option<NodeId>,
    pub last_sop_synced_hash: Option<String>,
    pub last_cook_report: Option<CookReport>,
    pub last_cooked_geo: Option<std::sync::Arc<GeoDetail>>,

    pub cop_graph_name: String,
    pub cop_graph: PolyCopGraph,
    pub cop_cache: PolyCopCache,
    pub cop_node_ids: Vec<CopNodeId>,
    pub cop_node_positions: BTreeMap<CopNodeId, [f32; 2]>,
    pub cop_target_node: Option<CopNodeId>,
    pub selected_cop_node: Option<CopNodeId>,
    pub cop_target_scene_node: Option<NodeId>,
    pub last_cop_synced_hash: Option<String>,
    pub last_cop_hash: Option<CopMerkleHash>,
    pub last_cop_output_kind: Option<CopCableKind>,
    pub last_cop_hit_ratio: f32,
    pub last_cop_preview_rgba: Vec<u8>,
    pub cop_preview_tex: Option<TextureHandle>,

    pub wrangle_name: String,
    pub wrangle_domain: AttrDomain,
    pub wrangle_source: String,
    pub wrangle_params: BTreeMap<String, f32>,
    pub wrangle_prev_params: BTreeMap<String, f32>,
    pub last_wrangle_ir: Option<WrangleIr>,
    pub last_wrangle_diff: Option<WrangleEGraphDiff>,
    pub last_wrangle_wgsl: String,
    pub last_wrangle_naga_ok: bool,
    pub last_wrangle_naga_msg: String,

    pub fhda_asset: FhdaAsset,
    pub fhda_overrides: BTreeMap<String, FhdaParamValue>,
    pub fhda_scene_node: Option<NodeId>,
    pub fhda_cooked_summary: String,

    pub pan: egui::Vec2,
    pub zoom: f32,
    pub last_batch_summary: Option<String>,
}

impl Default for MandalaGraphState {
    fn default() -> Self {
        let (sop_dag, sop_node_ids, sop_node_positions, fhda_asset) = build_default_sop_and_fhda();
        let (cop_graph, cop_node_ids, cop_node_positions, cop_target_node) =
            build_default_cop_graph();

        let mut sop_cache = SopCache::new();
        let ctx = WrangleEvalContext::default();
        let (last_cooked_geo, last_cook_report) = match sop_dag.display_node() {
            Some(disp) => match sop_dag.cook_node_with_report(disp, &mut sop_cache, &[], &ctx) {
                Ok((geo, rep)) => (Some(geo), Some(rep)),
                Err(_) => (None, None),
            },
            None => (None, None),
        };

        let mut fhda_overrides = BTreeMap::new();
        for p in &fhda_asset.params {
            fhda_overrides.insert(p.key.clone(), p.default.clone());
        }

        let mut wrangle_params = BTreeMap::new();
        wrangle_params.insert("amp".into(), 0.25);
        wrangle_params.insert("freq".into(), 2.0);
        let wrangle_source = concat!(
            "float wave = sin(@P.x * $freq + $Time) * $amp;\n",
            "@P.y = @P.y + wave + 0.0;\n",
            "@moisture = clamp(@P.y * 0.35 + 0.25, 0.0, 1.0);\n",
            "@pscale = clamp(1.0 + wave * 0.5, 0.2, 2.5);"
        )
        .to_string();

        let mut state = Self {
            active_subtab: MandalaSubTab::SopNetwork,
            sop_graph_name: "MandalaBasaltProc".into(),
            sop_dag,
            sop_cache,
            selected_sop_node: sop_node_ids.last().copied(),
            sop_node_ids,
            sop_node_positions,
            sop_target_scene_node: None,
            last_sop_synced_hash: None,
            last_cook_report,
            last_cooked_geo,

            cop_graph_name: "MandalaStrataCop".into(),
            cop_graph,
            cop_cache: PolyCopCache::new(),
            selected_cop_node: cop_target_node,
            cop_node_ids,
            cop_node_positions,
            cop_target_node,
            cop_target_scene_node: None,
            last_cop_synced_hash: None,
            last_cop_hash: None,
            last_cop_output_kind: None,
            last_cop_hit_ratio: 0.0,
            last_cop_preview_rgba: Vec::new(),
            cop_preview_tex: None,

            wrangle_name: "MandalaSurfaceWrangle".into(),
            wrangle_domain: AttrDomain::Point,
            wrangle_source,
            wrangle_params: wrangle_params.clone(),
            wrangle_prev_params: wrangle_params,
            last_wrangle_ir: None,
            last_wrangle_diff: None,
            last_wrangle_wgsl: String::new(),
            last_wrangle_naga_ok: false,
            last_wrangle_naga_msg: "Not compiled yet".into(),

            fhda_asset,
            fhda_overrides,
            fhda_scene_node: None,
            fhda_cooked_summary: "Ready to cook .fhda Proc3D asset".into(),

            pan: egui::Vec2::ZERO,
            zoom: 1.0,
            last_batch_summary: None,
        };
        let _ = state.evaluate_cop_preview();
        let _ = state.compile_wrangle_preview();
        state
    }
}

fn build_default_sop_and_fhda() -> (
    SopDag,
    Vec<SopNodeId>,
    BTreeMap<SopNodeId, [f32; 2]>,
    FhdaAsset,
) {
    let mut dag = SopDag::new();
    let n_rock = dag.add_node(
        "RockForge_Basalt",
        SopOp::RockForgeSop {
            archetype: RockArchetype::ColumnarBasalt,
            radius_m: 1.4,
            height_m: 2.2,
            subdivisions: 6,
            seed: 42,
            fractured: false,
        },
    );
    let n_frac = dag.add_node(
        "Voronoi_Shatter",
        SopOp::VoronoiFracture {
            cell_count: 5,
            seed: 99,
            interior_material_id: 2,
            explode_offset: 0.12,
        },
    );
    let n_wrangle = dag.add_node(
        "Wrangle_Weather",
        SopOp::AttrWrangle {
            domain: AttrDomain::Point,
            code: "@moisture = clamp(0.45 - @P.y * 0.15, 0.05, 0.95);\n@mineral = clamp(0.5 + @P.x * 0.2, 0.0, 1.0);\n@scree = clamp(1.0 - @P.y * 0.3, 0.0, 1.0);".into(),
        },
    );
    let n_uv = dag.add_node(
        "AutoUV_Pack",
        SopOp::AutoUv {
            scale: 1.0,
            padding: 0.04,
            mode: Default::default(),
        },
    );

    let _ = dag.connect(n_rock, 0, n_frac, 0);
    let _ = dag.connect(n_frac, 0, n_wrangle, 0);
    let _ = dag.connect(n_wrangle, 0, n_uv, 0);
    let _ = dag.set_display_node(n_uv);

    let ids = vec![n_rock, n_frac, n_wrangle, n_uv];
    let mut pos = BTreeMap::new();
    pos.insert(n_rock, [36.0, 80.0]);
    pos.insert(n_frac, [260.0, 80.0]);
    pos.insert(n_wrangle, [484.0, 80.0]);
    pos.insert(n_uv, [708.0, 80.0]);

    let mut asset = FhdaAsset::new("BasaltOutcropProc3D", dag.clone());
    asset.params.push(FhdaParamDef {
        key: "radius_m".into(),
        label: "Outcrop Radius (m)".into(),
        kind: FhdaParamType::Float,
        default: FhdaParamValue::Float(1.4),
        min: 0.4,
        max: 6.0,
        step: 0.05,
        semantic_hint: "Base geological outcrop radius".into(),
        target_node: n_rock,
        target_field: "radius_m".into(),
    });
    asset.params.push(FhdaParamDef {
        key: "height_m".into(),
        label: "Column Height (m)".into(),
        kind: FhdaParamType::Float,
        default: FhdaParamValue::Float(2.2),
        min: 0.5,
        max: 8.0,
        step: 0.1,
        semantic_hint: "Vertical basalt column height".into(),
        target_node: n_rock,
        target_field: "height_m".into(),
    });
    asset.params.push(FhdaParamDef {
        key: "cell_count".into(),
        label: "Voronoi Shards".into(),
        kind: FhdaParamType::Int,
        default: FhdaParamValue::Int(5),
        min: 2.0,
        max: 24.0,
        step: 1.0,
        semantic_hint: "Tectonic fracture cell count".into(),
        target_node: n_frac,
        target_field: "cell_count".into(),
    });
    asset.params.push(FhdaParamDef {
        key: "explode_offset".into(),
        label: "Shard Explode".into(),
        kind: FhdaParamType::Float,
        default: FhdaParamValue::Float(0.12),
        min: 0.0,
        max: 1.0,
        step: 0.01,
        semantic_hint: "Fracture piece separation offset".into(),
        target_node: n_frac,
        target_field: "explode_offset".into(),
    });

    (dag, ids, pos, asset)
}

fn build_default_cop_graph() -> (
    PolyCopGraph,
    Vec<CopNodeId>,
    BTreeMap<CopNodeId, [f32; 2]>,
    Option<CopNodeId>,
) {
    let mut g = PolyCopGraph::new(64, 64, Vec2::ZERO, 1.0);
    let hf = HeightField::from_data(64, 64, Vec2::ZERO, 1.0, vec![0.5; 64 * 64])
        .expect("default heightfield");

    let n_hf = g
        .add_node(
            "Terrain_HF",
            CopNodeKind::Input(CopInputConfig {
                slot_name: "height".into(),
                cable: CopCable::HeightField(hf),
            }),
        )
        .expect("input heightfield node");
    let n_worley = g
        .add_node(
            "Worley_Cells",
            CopNodeKind::WorleyCell(WorleyCellConfig {
                seed: 77,
                mode: WorleyMode::F2MinusF1,
                frequency: 0.08,
                jitter: 0.85,
                gain: 1.0,
                bias: 0.0,
            }),
        )
        .expect("worley node");
    let n_warp = g
        .add_node(
            "Curl_Warp",
            CopNodeKind::CurlWarp(CurlWarpConfig {
                seed: 19,
                frequency: 0.06,
                amplitude_m: 3.5,
                epsilon_m: 0.25,
            }),
        )
        .expect("curl warp node");
    let n_strata = g
        .add_node(
            "Strata_Ramp",
            CopNodeKind::StrataRamp(StrataRampConfig::default()),
        )
        .expect("strata ramp node");
    let n_norm = g
        .add_node(
            "Height_To_Normal",
            CopNodeKind::HeightToNormal(HeightToNormalConfig { strength: 1.8 }),
        )
        .expect("height to normal node");
    let n_pbr = g
        .add_node(
            "OpenPBR_Assemble",
            CopNodeKind::PbrAssemble(PbrAssembleConfig::default()),
        )
        .expect("pbr assemble node");
    let n_out = g
        .add_node("Cop_Output", CopNodeKind::Output)
        .expect("output node");

    let _ = g.connect(n_worley, n_warp, 0);
    let _ = g.connect(n_warp, n_strata, 0);
    let _ = g.connect(n_hf, n_strata, 1);
    let _ = g.connect(n_hf, n_norm, 0);
    let _ = g.connect(n_strata, n_pbr, 0);
    let _ = g.connect(n_norm, n_pbr, 1);
    let _ = g.connect(n_strata, n_out, 0);

    let ids = vec![n_hf, n_worley, n_warp, n_strata, n_norm, n_pbr, n_out];
    let mut pos = BTreeMap::new();
    pos.insert(n_worley, [36.0, 48.0]);
    pos.insert(n_hf, [36.0, 178.0]);
    pos.insert(n_warp, [252.0, 48.0]);
    pos.insert(n_strata, [468.0, 90.0]);
    pos.insert(n_norm, [252.0, 198.0]);
    pos.insert(n_pbr, [684.0, 190.0]);
    pos.insert(n_out, [684.0, 56.0]);

    (g, ids, pos, Some(n_out))
}

/// Color-coded wire palette for every [`CopCableKind`].
#[must_use]
pub const fn cop_cable_color(kind: CopCableKind) -> Color32 {
    match kind {
        CopCableKind::Mono => Color32::from_rgb(0xd8, 0xe0, 0xeb),
        CopCableKind::Rgb => CHROMA_CORAL_3D,
        CopCableKind::Rgba => CHROMA_VIOLET_ANIM,
        CopCableKind::Uvw => CHROMA_CYAN_2D,
        CopCableKind::GeoAttrRaster => CHROMA_MINT_UI,
        CopCableKind::HeightField => CHROMA_AMBER_AUDIO,
        CopCableKind::SdfBrickSlice => CHROMA_MAGENTA_AI,
        CopCableKind::PbrBundle => CHROMA_GOLD_POLYAMOUR,
    }
}

/// Human-readable short tag for [`CopCableKind`].
#[must_use]
pub const fn cop_cable_label(kind: CopCableKind) -> &'static str {
    match kind {
        CopCableKind::Mono => "Mono",
        CopCableKind::Rgb => "Rgb",
        CopCableKind::Rgba => "Rgba",
        CopCableKind::Uvw => "Uvw",
        CopCableKind::GeoAttrRaster => "GeoAttr",
        CopCableKind::HeightField => "HeightField",
        CopCableKind::SdfBrickSlice => "SdfBrickSlice",
        CopCableKind::PbrBundle => "PbrBundle",
    }
}

fn count_ast_ops(stmts: &[Stmt]) -> usize {
    fn count_expr(e: &foreplay_polyamour::wrangle_vm::Expr) -> usize {
        use foreplay_polyamour::wrangle_vm::Expr;
        match e {
            Expr::Float(_) | Expr::Int(_) | Expr::Var(_) | Expr::Attr(_) | Expr::Param(_) => 1,
            Expr::UnaryNeg(inner) | Expr::Swizzle(inner, _) => 1 + count_expr(inner),
            Expr::Binary(_, a, b) => 1 + count_expr(a) + count_expr(b),
            Expr::Call(_, args) => 1 + args.iter().map(count_expr).sum::<usize>(),
        }
    }
    let mut total = 0;
    for s in stmts {
        match s {
            Stmt::VarDecl { init, .. } => total += 1 + count_expr(init),
            Stmt::AssignVar { rhs, .. } | Stmt::AssignAttr { rhs, .. } => {
                total += 1 + count_expr(rhs);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                total += 1 + count_expr(cond) + count_ast_ops(then_body) + count_ast_ops(else_body);
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                total += 1
                    + count_ast_ops(init)
                    + count_expr(cond)
                    + count_ast_ops(step)
                    + count_ast_ops(body);
            }
            Stmt::Block(body) | Stmt::Group(body) | Stmt::Function { body, .. } => {
                total += count_ast_ops(body);
            }
            Stmt::Break | Stmt::Continue => total += 1,
            Stmt::Return(value) => total += 1 + value.as_ref().map_or(0, count_expr),
            Stmt::At { .. } => {}
            Stmt::ExprStmt(e) => total += count_expr(e),
        }
    }
    total
}

fn extract_sop_ids_from_dag(dag: &SopDag) -> Vec<SopNodeId> {
    let mut seen = BTreeSet::new();
    let mut ordered = Vec::new();
    if let Ok(val) = serde_json::to_value(dag)
        && let Some(slots) = val.get("slots").and_then(|v| v.as_array())
    {
        for slot in slots {
            if let Some(node) = slot.get("node").filter(|n| !n.is_null())
                && let Ok(id) =
                    serde_json::from_value::<SopNodeId>(node.get("id").cloned().unwrap_or_default())
                && dag.get_node(id).is_some()
                && seen.insert(id)
            {
                ordered.push(id);
            }
        }
    }
    for edge in dag.edges() {
        for id in [edge.from_node, edge.to_node] {
            if dag.get_node(id).is_some() && seen.insert(id) {
                ordered.push(id);
            }
        }
    }
    if let Some(disp) = dag.display_node()
        && dag.get_node(disp).is_some()
        && seen.insert(disp)
    {
        ordered.push(disp);
    }
    ordered
}

fn extract_cop_ids_from_graph(graph: &PolyCopGraph, target: Option<CopNodeId>) -> Vec<CopNodeId> {
    let mut seen = BTreeSet::new();
    let mut ordered = Vec::new();
    if let Ok(val) = serde_json::to_value(graph)
        && let Some(slots) = val.get("slots").and_then(|v| v.as_array())
    {
        for slot in slots {
            if let Some(node) = slot.get("node").filter(|n| !n.is_null())
                && let Ok(id) =
                    serde_json::from_value::<CopNodeId>(node.get("id").cloned().unwrap_or_default())
                && graph.get_node(id).is_ok()
                && seen.insert(id)
            {
                ordered.push(id);
            }
        }
    }
    if let Some(tgt) = target
        && let Ok(topo) = graph.topological_order(tgt)
    {
        for id in topo {
            if seen.insert(id) {
                ordered.push(id);
            }
        }
    }
    ordered
}

impl MandalaGraphState {
    /// Rebuilds node layout positions cleanly for any newly discovered SOP nodes.
    pub fn refresh_sop_layout(&mut self) {
        let ids = extract_sop_ids_from_dag(&self.sop_dag);
        self.sop_node_ids = ids;
        for (idx, &id) in self.sop_node_ids.iter().enumerate() {
            self.sop_node_positions.entry(id).or_insert_with(|| {
                let col = (idx % 4) as f32;
                let row = (idx / 4) as f32;
                [36.0 + col * 224.0, 60.0 + row * 145.0]
            });
        }
    }

    /// Rebuilds node layout positions cleanly for any newly discovered PolyCop nodes.
    pub fn refresh_cop_layout(&mut self) {
        let ids = extract_cop_ids_from_graph(&self.cop_graph, self.cop_target_node);
        self.cop_node_ids = ids;
        for (idx, &id) in self.cop_node_ids.iter().enumerate() {
            self.cop_node_positions.entry(id).or_insert_with(|| {
                let col = (idx % 4) as f32;
                let row = (idx / 4) as f32;
                [36.0 + col * 216.0, 56.0 + row * 140.0]
            });
        }
    }

    /// Evaluates the active `PolyCopGraph` via `PolyCopGpu::new_offline` and updates preview RGBA8.
    pub fn evaluate_cop_preview(&mut self) -> Result<(), String> {
        let target = self
            .cop_target_node
            .or_else(|| self.cop_node_ids.last().copied())
            .ok_or_else(|| "PolyCopGraph has no target output node".to_string())?;
        let mut gpu = PolyCopGpu::new_offline(self.cop_graph.width, self.cop_graph.height)
            .map_err(|e| e.to_string())?;
        let report = gpu
            .evaluate(&self.cop_graph, target, &mut self.cop_cache)
            .map_err(|e| e.to_string())?;
        let total = (report.cache_hits + report.cache_misses) as f32;
        self.last_cop_hit_ratio = if total > 0.0 {
            report.cache_hits as f32 / total
        } else {
            0.0
        };
        self.last_cop_hash = Some(report.target_hash);
        self.last_cop_output_kind = Some(report.output.kind());

        let rgba_f32 = report.output.to_rgba_f32();
        let mut rgba8 = Vec::with_capacity(rgba_f32.len() * 4);
        for px in rgba_f32 {
            rgba8.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        self.last_cop_preview_rgba = rgba8;
        self.cop_preview_tex = None;
        Ok(())
    }

    /// Compiles the current `WrangleVM` source, records the `EGraph` optimization diff,
    /// and validates the emitted WGSL shader through `wgpu::naga`.
    pub fn compile_wrangle_preview(&mut self) -> Result<WrangleIr, String> {
        let raw_stmts = parse_wrangle(&self.wrangle_source).map_err(|e| e.to_string())?;
        let raw_ast_op_count = count_ast_ops(&raw_stmts);
        let compiled = CompiledWrangle::compile(&self.wrangle_source, self.wrangle_domain)
            .map_err(|e| e.to_string())?;
        let wgsl = compiled.to_wgsl();
        match validate_wrangle_wgsl_naga(&wgsl) {
            Ok(v) => {
                self.last_wrangle_naga_ok = v.valid;
                self.last_wrangle_naga_msg = format!(
                    "Naga Valid ✓ (entry={}, fns={}, bindings={})",
                    v.entry_point, v.function_count, v.global_variable_count
                );
            }
            Err(err) => {
                self.last_wrangle_naga_ok = false;
                self.last_wrangle_naga_msg = format!("Naga Error: {err}");
            }
        }
        self.last_wrangle_diff = Some(WrangleEGraphDiff {
            raw_stmt_count: raw_stmts.len(),
            raw_ast_op_count,
            optimized_ssa_instrs: compiled.ir.instrs.len(),
            optimized_stores: compiled.ir.stores.len(),
            egraph_unions: compiled.ir.egraph_unions,
            is_pure_elementwise: compiled.ir.is_pure_elementwise,
            uses_spatial_query: compiled.ir.uses_spatial_query,
        });
        self.last_wrangle_wgsl = wgsl;
        self.last_wrangle_ir = Some(compiled.ir.clone());
        Ok(compiled.ir)
    }
}

/// Synchronizes `MandalaGraphState` when Undo/Redo changes `"sop_dag_json"` or `"cop_graph_json"`
/// on the bound procedural `IrScene` node.
pub fn sync_mandala_from_scene(app: &mut ForeplayEditorApp) {
    if let Some(sop_nid) = app.mandala_graph_state.sop_target_scene_node
        && let Some(node) = app.session.tree.active_scene.nodes.get(&sop_nid)
        && let Some(IrValue::String(dag_json)) = node.properties.get("sop_dag_json")
        && app.mandala_graph_state.last_sop_synced_hash.as_deref() != Some(dag_json.as_str())
        && let Ok(restored_dag) = serde_json::from_str::<SopDag>(dag_json)
    {
        app.mandala_graph_state.sop_dag = restored_dag;
        app.mandala_graph_state.last_sop_synced_hash = Some(dag_json.clone());
        app.mandala_graph_state.refresh_sop_layout();
        if let Some(disp) = app.mandala_graph_state.sop_dag.display_node()
            && let Ok((geo, rep)) = app.mandala_graph_state.sop_dag.cook_node_with_report(
                disp,
                &mut app.mandala_graph_state.sop_cache,
                &[],
                &WrangleEvalContext::default(),
            )
        {
            app.mandala_graph_state.last_cooked_geo = Some(geo);
            app.mandala_graph_state.last_cook_report = Some(rep);
        }
    }

    if let Some(cop_nid) = app.mandala_graph_state.cop_target_scene_node
        && let Some(node) = app.session.tree.active_scene.nodes.get(&cop_nid)
        && let Some(IrValue::String(cop_json)) = node.properties.get("cop_graph_json")
        && app.mandala_graph_state.last_cop_synced_hash.as_deref() != Some(cop_json.as_str())
        && let Ok(restored_cop) = serde_json::from_str::<PolyCopGraph>(cop_json)
    {
        app.mandala_graph_state.cop_graph = restored_cop;
        app.mandala_graph_state.last_cop_synced_hash = Some(cop_json.clone());
        app.mandala_graph_state.refresh_cop_layout();
        let _ = app.mandala_graph_state.evaluate_cop_preview();
    }
}

/// Applies one or more [`SopPatchAction`]s through `InsideOutBubbleIntent::SopGraphPatch` ->
/// `McpBubbleTransactionBatch` -> `ForeplayEditorApp::execute_command`.
pub fn dispatch_sop_patch(
    app: &mut ForeplayEditorApp,
    actions: Vec<SopPatchAction>,
) -> Result<GlassBoxBubbleReceipt, String> {
    sync_mandala_from_scene(app);

    let intent = InsideOutBubbleIntent::SopGraphPatch {
        target_scene_node: app
            .mandala_graph_state
            .sop_target_scene_node
            .filter(|id| app.session.tree.active_scene.nodes.contains_key(id)),
        graph_name: app.mandala_graph_state.sop_graph_name.clone(),
        initial_dag: Some(app.mandala_graph_state.sop_dag.clone()),
        actions: actions.clone(),
        spreadsheet_slice: Some(SpreadsheetSlice {
            domain: AttrDomain::Point,
            row_range: 0..32,
            columns: Vec::new(),
            group_filters: Vec::new(),
        }),
    };

    let batch = plan_inside_out_mcp_intent(&app.session.tree.active_scene, &intent)
        .map_err(|e| e.to_string())?;
    let target_node_id = batch.blast_radius_node_ids.first().copied();
    let batch_summary = batch.human_summary.clone();

    app.execute_command(batch.as_editor_batch());

    // Sync updated SopDag from committed IrNode property & cook into persistent SopCache
    if let Some(nid) = target_node_id {
        app.mandala_graph_state.sop_target_scene_node = Some(nid);
        if let Some(node) = app.session.tree.active_scene.nodes.get(&nid)
            && let Some(IrValue::String(dag_json)) = node.properties.get("sop_dag_json")
            && let Ok(updated_dag) = serde_json::from_str::<SopDag>(dag_json)
        {
            app.mandala_graph_state.sop_dag = updated_dag;
            app.mandala_graph_state.last_sop_synced_hash = Some(dag_json.clone());
        }
    }

    app.mandala_graph_state.refresh_sop_layout();
    let mut receipt_out = GlassBoxBubbleReceipt {
        mcp_tool_name: "foreplay/sop_graph_patch".into(),
        batch: foreplay_atlas::diegetic_mcp_director::McpBubbleTransactionBatch::from_commands(
            "SopGraphPatch",
            Vec::new(),
            batch_summary.clone(),
        ),
        sop_dag_snapshot: Some(app.mandala_graph_state.sop_dag.clone()),
        sop_spreadsheet: None,
        sop_cache_hit_ratio: None,
        sop_output_merkle_hash: None,
        wrangle_ir: None,
        wrangle_wgsl: None,
        wrangle_validation: None,
        wrangle_param_diff: Vec::new(),
        cop_graph_snapshot: None,
        cop_output_kind: None,
        cop_merkle_hash: None,
        cop_cache_hit_ratio: None,
        fhda_cooked_points: None,
        fhda_cooked_prims: None,
        fhda_output_hash: None,
        top_cook_stats: None,
        inverted_best_param: None,
        resolved_causal_targets: Vec::new(),
        world_field_digest_before: None,
        world_field_digest_after: None,
    };

    if let Some(disp) = app.mandala_graph_state.sop_dag.display_node() {
        let hits_before = app.mandala_graph_state.sop_cache.hits;
        let misses_before = app.mandala_graph_state.sop_cache.misses;
        let (geo, cook_rep) = app
            .mandala_graph_state
            .sop_dag
            .cook_node_with_report(
                disp,
                &mut app.mandala_graph_state.sop_cache,
                &[],
                &WrangleEvalContext::default(),
            )
            .map_err(|e| e.to_string())?;
        let dh = (app.mandala_graph_state.sop_cache.hits - hits_before) as f32;
        let dm = (app.mandala_graph_state.sop_cache.misses - misses_before) as f32;
        receipt_out.sop_cache_hit_ratio = Some(if dh + dm > 0.0 { dh / (dh + dm) } else { 0.0 });
        receipt_out.sop_output_merkle_hash = cook_rep.output_hash;
        app.mandala_graph_state.last_cooked_geo = Some(geo);
        app.mandala_graph_state.last_cook_report = Some(cook_rep);
    }

    app.mandala_graph_state.last_batch_summary = Some(batch_summary.clone());
    app.log(LogLevel::Command, format!("Mandala SOP: {batch_summary}"));
    Ok(receipt_out)
}

/// Toggles a `Display`, `Template`, `Bypass`, or `Lock` flag on a `SopDag` node atomically via
/// `McpBubbleTransactionBatch` + `EditorCommand`.
pub fn toggle_sop_flag(
    app: &mut ForeplayEditorApp,
    node_id: SopNodeId,
    flag: SopFlagKind,
) -> Result<(), String> {
    let cur_flags = app
        .mandala_graph_state
        .sop_dag
        .get_node(node_id)
        .map(|n| n.flags)
        .ok_or_else(|| format!("SOP node {node_id:?} not found"))?;

    let action = match flag {
        SopFlagKind::Display => SopPatchAction::SetFlags {
            target: SopPatchNodeRef::Existing(node_id),
            display: Some(true),
            template: None,
            bypass: None,
            lock: None,
        },
        SopFlagKind::Template => SopPatchAction::SetFlags {
            target: SopPatchNodeRef::Existing(node_id),
            display: None,
            template: Some(!cur_flags.template),
            bypass: None,
            lock: None,
        },
        SopFlagKind::Bypass => SopPatchAction::SetFlags {
            target: SopPatchNodeRef::Existing(node_id),
            display: None,
            template: None,
            bypass: Some(!cur_flags.bypass),
            lock: None,
        },
        SopFlagKind::Lock => SopPatchAction::SetFlags {
            target: SopPatchNodeRef::Existing(node_id),
            display: None,
            template: None,
            bypass: None,
            lock: Some(!cur_flags.lock),
        },
    };

    dispatch_sop_patch(app, vec![action])?;
    Ok(())
}

/// Applies [`CopPatchAction`]s through `InsideOutBubbleIntent::CopGraphPatch` ->
/// `McpBubbleTransactionBatch` -> `ForeplayEditorApp::execute_command`.
pub fn dispatch_cop_patch(
    app: &mut ForeplayEditorApp,
    actions: Vec<CopPatchAction>,
    target_override: Option<CopPatchNodeRef>,
) -> Result<CopMerkleHash, String> {
    sync_mandala_from_scene(app);

    let target_ref = target_override.or_else(|| {
        app.mandala_graph_state
            .cop_target_node
            .map(CopPatchNodeRef::Existing)
    });

    let intent = InsideOutBubbleIntent::CopGraphPatch {
        target_scene_node: app
            .mandala_graph_state
            .cop_target_scene_node
            .filter(|id| app.session.tree.active_scene.nodes.contains_key(id)),
        graph_name: app.mandala_graph_state.cop_graph_name.clone(),
        width: app.mandala_graph_state.cop_graph.width,
        height: app.mandala_graph_state.cop_graph.height,
        initial_graph: Some(app.mandala_graph_state.cop_graph.clone()),
        target_output_node: target_ref,
        actions,
    };

    let batch = plan_inside_out_mcp_intent(&app.session.tree.active_scene, &intent)
        .map_err(|e| e.to_string())?;
    let target_node_id = batch.blast_radius_node_ids.first().copied();
    let summary = batch.human_summary.clone();

    app.execute_command(batch.as_editor_batch());

    if let Some(nid) = target_node_id {
        app.mandala_graph_state.cop_target_scene_node = Some(nid);
        if let Some(node) = app.session.tree.active_scene.nodes.get(&nid)
            && let Some(IrValue::String(cop_json)) = node.properties.get("cop_graph_json")
            && let Ok(updated_cop) = serde_json::from_str::<PolyCopGraph>(cop_json)
        {
            app.mandala_graph_state.cop_graph = updated_cop;
            app.mandala_graph_state.last_cop_synced_hash = Some(cop_json.clone());
        }
    }

    app.mandala_graph_state.refresh_cop_layout();
    app.mandala_graph_state.evaluate_cop_preview()?;
    app.mandala_graph_state.last_batch_summary = Some(summary.clone());
    app.log(LogLevel::Command, format!("Mandala PolyCop: {summary}"));
    app.mandala_graph_state
        .last_cop_hash
        .ok_or_else(|| "PolyCop evaluation missing MerkleHash".into())
}

/// Compiles `WrangleVM` and commits `InsideOutBubbleIntent::WrangleCompileAndRun` via `EditorCommand`.
pub fn dispatch_wrangle_compile_and_commit(
    app: &mut ForeplayEditorApp,
) -> Result<WrangleIr, String> {
    let ir = app.mandala_graph_state.compile_wrangle_preview()?;
    let preview_geo = app.mandala_graph_state.last_cooked_geo.as_deref().cloned();

    let intent = InsideOutBubbleIntent::WrangleCompileAndRun {
        target_scene_node: app.selected_node,
        wrangle_name: app.mandala_graph_state.wrangle_name.clone(),
        domain: app.mandala_graph_state.wrangle_domain,
        source_code: app.mandala_graph_state.wrangle_source.clone(),
        params: app.mandala_graph_state.wrangle_params.clone(),
        previous_params: app.mandala_graph_state.wrangle_prev_params.clone(),
        time: app.animation_state.playhead_secs,
        seed: 42,
        validate_wgsl_with_naga: true,
        preview_geo: preview_geo.clone(),
    };

    let batch = plan_inside_out_mcp_intent(&app.session.tree.active_scene, &intent)
        .map_err(|e| e.to_string())?;
    let summary = batch.human_summary.clone();
    app.execute_command(batch.as_editor_batch());
    app.mandala_graph_state.wrangle_prev_params = app.mandala_graph_state.wrangle_params.clone();

    if let Some(mut geo) = preview_geo {
        let compiled = CompiledWrangle::compile(
            &app.mandala_graph_state.wrangle_source,
            app.mandala_graph_state.wrangle_domain,
        )
        .map_err(|e| e.to_string())?;
        let ctx = WrangleEvalContext {
            time: app.animation_state.playhead_secs,
            params: app.mandala_graph_state.wrangle_params.clone(),
            seed: 42,
        };
        compiled
            .execute(&mut geo, &ctx)
            .map_err(|e| e.to_string())?;
        app.mandala_graph_state.last_cooked_geo = Some(std::sync::Arc::new(geo));
    }

    app.mandala_graph_state.last_batch_summary = Some(summary.clone());
    app.log(LogLevel::Command, format!("Mandala WrangleVM: {summary}"));
    Ok(ir)
}

/// Instantiates or tunes the active `.fhda` `Proc3D` asset via `InsideOutBubbleIntent::FhdaInstantiateOrTune`
/// and `EditorCommand`.
pub fn dispatch_fhda_tune_or_instantiate(
    app: &mut ForeplayEditorApp,
    instantiate: bool,
) -> Result<(usize, usize), String> {
    let target_scene_node = if instantiate {
        None
    } else {
        app.mandala_graph_state
            .fhda_scene_node
            .filter(|id| app.session.tree.active_scene.nodes.contains_key(id))
    };

    let mode = if target_scene_node.is_some() {
        FhdaOperationMode::Tune
    } else {
        FhdaOperationMode::Instantiate
    };

    let intent = InsideOutBubbleIntent::FhdaInstantiateOrTune {
        target_scene_node,
        mode,
        asset: app.mandala_graph_state.fhda_asset.clone(),
        param_overrides: app.mandala_graph_state.fhda_overrides.clone(),
        world_position: Some([0.0, 0.0, 0.0]),
    };

    let batch = plan_inside_out_mcp_intent(&app.session.tree.active_scene, &intent)
        .map_err(|e| e.to_string())?;
    let summary = batch.human_summary.clone();
    let created_or_tuned = batch.blast_radius_node_ids.first().copied();
    app.execute_command(batch.as_editor_batch());

    if let Some(nid) = created_or_tuned {
        app.mandala_graph_state.fhda_scene_node = Some(nid);
    }

    let (geo, rep) = app
        .mandala_graph_state
        .fhda_asset
        .cook(
            &[],
            &app.mandala_graph_state.fhda_overrides,
            &mut app.mandala_graph_state.sop_cache,
        )
        .map_err(|e| e.to_string())?;

    let pts = geo.point_count;
    let prims = geo.prim_count;
    app.mandala_graph_state.last_cooked_geo = Some(geo);
    app.mandala_graph_state.last_cook_report = Some(rep);
    app.mandala_graph_state.fhda_cooked_summary = format!(
        "Cooked '{}' -> {} pts, {} prims",
        app.mandala_graph_state.fhda_asset.name, pts, prims
    );
    app.mandala_graph_state.last_batch_summary = Some(summary.clone());
    app.log(LogLevel::Command, format!("Mandala .fhda: {summary}"));
    Ok((pts, prims))
}

/// Renders the MandalaEffect `SopDag` + `PolyCopGpu` + `WrangleVM` + `.fhda` dock.
pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    sync_mandala_from_scene(app);

    // Top Studio Obsidian Header & Sub-tab Switcher
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("MANDALAEFFECT NODE STUDIO")
                .strong()
                .color(CHROMA_GOLD_POLYAMOUR),
        );
        ui.separator();

        for &tab in &MandalaSubTab::ALL {
            let active = app.mandala_graph_state.active_subtab == tab;
            if ui.selectable_label(active, tab.label()).clicked() {
                app.mandala_graph_state.active_subtab = tab;
            }
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("⟲ Reset View").clicked() {
                app.mandala_graph_state.pan = egui::Vec2::ZERO;
                app.mandala_graph_state.zoom = 1.0;
            }
            if let Some(ref summary) = app.mandala_graph_state.last_batch_summary {
                ui.colored_label(CHROMA_MINT_UI, summary);
            }
        });
    });

    ui.separator();

    match app.mandala_graph_state.active_subtab {
        MandalaSubTab::SopNetwork => render_sop_network_tab(app, ui),
        MandalaSubTab::PolyCopNetwork => render_polycop_network_tab(app, ui),
        MandalaSubTab::WrangleEditor => render_wrangle_editor_tab(app, ui),
        MandalaSubTab::FhdaKnobs => render_fhda_knobs_tab(app, ui),
    }
}

fn draw_grid_canvas(painter: &egui::Painter, rect: Rect, pan: egui::Vec2, zoom: f32) {
    painter.rect_filled(rect, 6.0, STUDIO_OBSIDIAN_CANVAS);
    let step = (28.0 * zoom).max(12.0);
    let stroke = Stroke::new(1.0, Color32::from_rgb(0x16, 0x1a, 0x24));
    let ox = pan.x.rem_euclid(step);
    let oy = pan.y.rem_euclid(step);
    let mut x = rect.min.x + ox;
    while x <= rect.max.x {
        painter.line_segment([Pos2::new(x, rect.min.y), Pos2::new(x, rect.max.y)], stroke);
        x += step;
    }
    let mut y = rect.min.y + oy;
    while y <= rect.max.y {
        painter.line_segment([Pos2::new(rect.min.x, y), Pos2::new(rect.max.x, y)], stroke);
        y += step;
    }
}

fn format_sop_hash_short(h: SopMerkleHash) -> String {
    format!("{:08x}", (h.0[0] & 0xFFFF_FFFF) as u32)
}

fn render_sop_network_tab(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    app.mandala_graph_state.refresh_sop_layout();

    // Action Bar
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Add SOP:").strong().color(CHROMA_CYAN_2D));
        for &preset in &SopPresetTemplate::ALL {
            if ui.small_button(preset.label()).clicked() {
                let (name, op) = preset.build_op();
                let mut actions = vec![SopPatchAction::AddNode {
                    temp_key: "new_sop".into(),
                    name: name.into(),
                    op,
                }];
                if let Some(sel) = app.mandala_graph_state.selected_sop_node {
                    actions.push(SopPatchAction::Connect {
                        from_node: SopPatchNodeRef::Existing(sel),
                        from_port: 0,
                        to_node: SopPatchNodeRef::Added("new_sop".into()),
                        to_port: 0,
                    });
                }
                actions.push(SopPatchAction::SetFlags {
                    target: SopPatchNodeRef::Added("new_sop".into()),
                    display: Some(true),
                    template: None,
                    bypass: None,
                    lock: None,
                });
                let _ = dispatch_sop_patch(app, actions);
                app.mandala_graph_state.selected_sop_node =
                    app.mandala_graph_state.sop_dag.display_node();
            }
        }

        ui.separator();

        if ui.button("🍳 Cook & Commit SOP").clicked() {
            let _ = dispatch_sop_patch(app, Vec::new());
        }
    });

    // Cook Telemetry Strip
    ui.horizontal_wrapped(|ui| {
        if let Some(ref rep) = app.mandala_graph_state.last_cook_report {
            let hash_str = rep
                .output_hash
                .map(|h| format!("{:016x}{:016x}", h.0[0], h.0[1]))
                .unwrap_or_else(|| "none".into());
            ui.colored_label(
                CHROMA_GOLD_POLYAMOUR,
                format!(
                    "Cooked: {} | CacheHits: {} | FusedChains: {} ({} nodes) | Merkle: {}",
                    rep.cooked_nodes, rep.cache_hits, rep.fused_chains, rep.fused_nodes, hash_str
                ),
            );
        }
        if let Some(ref geo) = app.mandala_graph_state.last_cooked_geo {
            ui.separator();
            ui.colored_label(
                CHROMA_MINT_UI,
                format!(
                    "GeoDetail: {} pts | {} verts | {} prims",
                    geo.point_count, geo.vertex_count, geo.prim_count
                ),
            );
        }
    });

    ui.separator();

    // Node Canvas + Selected SOP Node Flag/Inspector Strip
    let avail = ui.available_size();
    let canvas_h = (avail.y - 120.0).max(200.0);
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(avail.x, canvas_h), Sense::click_and_drag());
    if resp.dragged_by(egui::PointerButton::Secondary)
        || resp.dragged_by(egui::PointerButton::Middle)
    {
        app.mandala_graph_state.pan += resp.drag_delta();
    }

    let painter = ui.painter_at(rect);
    draw_grid_canvas(
        &painter,
        rect,
        app.mandala_graph_state.pan,
        app.mandala_graph_state.zoom,
    );

    let zoom = app.mandala_graph_state.zoom;
    let pan = app.mandala_graph_state.pan;
    let card_w = 192.0 * zoom;
    let card_h = 96.0 * zoom;

    let mut card_rects: BTreeMap<SopNodeId, Rect> = BTreeMap::new();
    for &id in &app.mandala_graph_state.sop_node_ids {
        if let Some(local) = app.mandala_graph_state.sop_node_positions.get(&id) {
            let p = Pos2::new(
                rect.min.x + local[0] * zoom + pan.x,
                rect.min.y + local[1] * zoom + pan.y,
            );
            card_rects.insert(id, Rect::from_min_size(p, egui::vec2(card_w, card_h)));
        }
    }

    // Draw SOP edges
    for edge in app.mandala_graph_state.sop_dag.edges() {
        let Some(&from_r) = card_rects.get(&edge.from_node) else {
            continue;
        };
        let Some(&to_r) = card_rects.get(&edge.to_node) else {
            continue;
        };
        let start = from_r.right_center();
        let end = to_r.left_center();
        let dx = ((end.x - start.x).abs() * 0.5).max(32.0);
        painter.add(CubicBezierShape::from_points_stroke(
            [
                start,
                start + egui::vec2(dx, 0.0),
                end - egui::vec2(dx, 0.0),
                end,
            ],
            false,
            Color32::TRANSPARENT,
            Stroke::new(2.2, CHROMA_CYAN_2D),
        ));
    }

    // Draw SOP cards + flag pills + click handling
    let mut clicked_node = None;
    let mut pending_flag_toggle: Option<(SopNodeId, SopFlagKind)> = None;
    let pointer_pos = ui.input(|i| i.pointer.interact_pos());
    let clicked_primary = resp.clicked_by(egui::PointerButton::Primary);

    for &id in &app.mandala_graph_state.sop_node_ids {
        let Some(&c_rect) = card_rects.get(&id) else {
            continue;
        };
        let Some(node) = app.mandala_graph_state.sop_dag.get_node(id) else {
            continue;
        };
        let is_selected = app.mandala_graph_state.selected_sop_node == Some(id);
        let merkle = app
            .mandala_graph_state
            .sop_dag
            .node_merkle_hash(id, &[])
            .unwrap_or(SopMerkleHash::ZERO);
        let is_cached = app
            .mandala_graph_state
            .sop_cache
            .contains(&merkle);

        let border_col = if node.flags.display {
            CHROMA_GOLD_POLYAMOUR
        } else if is_selected {
            STUDIO_OBSIDIAN_ACCENT
        } else {
            STUDIO_OBSIDIAN_BORDER
        };

        painter.rect(
            c_rect,
            6.0,
            STUDIO_OBSIDIAN_CARD,
            Stroke::new(
                if is_selected || node.flags.display {
                    2.0
                } else {
                    1.0
                },
                border_col,
            ),
            egui::StrokeKind::Inside,
        );

        let header_rect = Rect::from_min_size(c_rect.min, egui::vec2(card_w, 24.0 * zoom));
        painter.rect_filled(header_rect, 6.0, STUDIO_OBSIDIAN_PANEL);
        painter.text(
            header_rect.min + egui::vec2(8.0, 5.0),
            Align2::LEFT_TOP,
            &node.name,
            FontId::proportional(11.5 * zoom),
            STUDIO_OBSIDIAN_TEXT_NORMAL,
        );

        let op_tag = format!("{:?}", node.op)
            .split(['{', '('])
            .next()
            .unwrap_or("SopOp")
            .to_string();
        painter.text(
            c_rect.min + egui::vec2(8.0, 29.0 * zoom),
            Align2::LEFT_TOP,
            op_tag,
            FontId::proportional(10.5 * zoom),
            STUDIO_OBSIDIAN_TEXT_MUTED,
        );

        // Merkle cache indicator badge
        let cache_col = if is_cached {
            CHROMA_MINT_UI
        } else {
            CHROMA_AMBER_AUDIO
        };
        let cache_txt = format!(
            "{} #{}",
            if is_cached { "CACHED" } else { "DIRTY" },
            format_sop_hash_short(merkle)
        );
        painter.text(
            c_rect.min + egui::vec2(8.0, 47.0 * zoom),
            Align2::LEFT_TOP,
            cache_txt,
            FontId::monospace(9.5 * zoom),
            cache_col,
        );

        // D / T / B / L Flag Pills inside node bottom bar
        let flags_spec = [
            (
                SopFlagKind::Display,
                "D",
                node.flags.display,
                CHROMA_GOLD_POLYAMOUR,
            ),
            (
                SopFlagKind::Template,
                "T",
                node.flags.template,
                CHROMA_CYAN_2D,
            ),
            (SopFlagKind::Bypass, "B", node.flags.bypass, CHROMA_CORAL_3D),
            (SopFlagKind::Lock, "L", node.flags.lock, CHROMA_MAGENTA_AI),
        ];
        for (f_idx, (f_kind, f_lbl, active, col)) in flags_spec.into_iter().enumerate() {
            let pill_r = Rect::from_min_size(
                Pos2::new(
                    c_rect.min.x + (8.0 + f_idx as f32 * 26.0) * zoom,
                    c_rect.max.y - 24.0 * zoom,
                ),
                egui::vec2(22.0 * zoom, 18.0 * zoom),
            );
            let fill = if active {
                col.gamma_multiply(0.35)
            } else {
                STUDIO_OBSIDIAN_PANEL
            };
            painter.rect(
                pill_r,
                4.0,
                fill,
                Stroke::new(1.0, if active { col } else { STUDIO_OBSIDIAN_BORDER }),
                egui::StrokeKind::Inside,
            );
            painter.text(
                pill_r.center(),
                Align2::CENTER_CENTER,
                f_lbl,
                FontId::proportional(10.0 * zoom),
                if active {
                    col
                } else {
                    STUDIO_OBSIDIAN_TEXT_MUTED
                },
            );
            if clicked_primary && pointer_pos.is_some_and(|mp| pill_r.contains(mp)) {
                pending_flag_toggle = Some((id, f_kind));
            }
        }

        if clicked_primary && pointer_pos.is_some_and(|mp| c_rect.contains(mp)) {
            clicked_node = Some(id);
        }
    }

    if let Some(nid) = clicked_node {
        app.mandala_graph_state.selected_sop_node = Some(nid);
    }
    if let Some((nid, kind)) = pending_flag_toggle {
        let _ = toggle_sop_flag(app, nid, kind);
    }

    // Selected SOP Node Quick Controls Bar (accessible both via clicks and keyboard/UI)
    ui.separator();
    if let Some(sel_id) = app.mandala_graph_state.selected_sop_node
        && let Some(node) = app.mandala_graph_state.sop_dag.get_node(sel_id).cloned()
    {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("Selected SOP: {}", node.name)).strong());
            if ui
                .selectable_label(node.flags.display, "Display [D]")
                .clicked()
            {
                let _ = toggle_sop_flag(app, sel_id, SopFlagKind::Display);
            }
            if ui
                .selectable_label(node.flags.template, "Template [T]")
                .clicked()
            {
                let _ = toggle_sop_flag(app, sel_id, SopFlagKind::Template);
            }
            if ui
                .selectable_label(node.flags.bypass, "Bypass [B]")
                .clicked()
            {
                let _ = toggle_sop_flag(app, sel_id, SopFlagKind::Bypass);
            }
            if ui.selectable_label(node.flags.lock, "Lock [L]").clicked() {
                let _ = toggle_sop_flag(app, sel_id, SopFlagKind::Lock);
            }
        });
        draw_rock_sop_controls(app, ui, &node.op, sel_id);
    }
}

fn draw_rock_sop_controls(app: &mut ForeplayEditorApp, ui: &mut Ui, op: &SopOp, id: SopNodeId) {
    let base = match op {
        SopOp::RockRecipeSop { recipe } => recipe.clone(),
        SopOp::RockForgeSop {
            archetype,
            radius_m,
            height_m,
            subdivisions,
            seed,
            fractured,
        } => {
            let formation = match archetype {
                RockArchetype::ColumnarBasalt => RockFormation::ColumnarBasalt,
                RockArchetype::SlateSlabs => RockFormation::SlateSlabs,
                RockArchetype::BlockyGranite => RockFormation::BlockyGranite,
                RockArchetype::LayeredSandstone => RockFormation::LayeredSandstone,
                RockArchetype::RiverCobble => RockFormation::RiverCobble,
            };
            RockRecipe {
                subdivisions: (*subdivisions).clamp(4, 32) & !1,
                output: if *fractured {
                    RockOutput::FractureKit
                } else {
                    RockOutput::SingleStone
                },
                ..RockRecipe::preset(formation, radius_m * 2.0, *height_m, *seed)
            }
        }
        _ => return,
    };
    ui.collapsing("RockForge recipe", |ui| {
        let scene = app.open_scenes[app.active_scene_index].id;
        let key = ui.id().with(("rock_recipe", scene, id));
        let mut draft = ui.ctx().data_mut(|data| {
            data.get_temp::<(RockRecipe, RockRecipe)>(key)
                .filter(|(original, _)| original == &base)
                .map_or_else(|| base.clone(), |(_, draft)| draft)
        });
        super::rock_forge::recipe_controls(ui, &mut draft, false);
        let validation = draft.validate();
        if let Err(error) = &validation {
            ui.colored_label(crate::theme::COLOR_ERROR_RED, error);
        }
        let apply = ui
            .add_enabled(
                draft != base && validation.is_ok(),
                egui::Button::new("Apply recipe"),
            )
            .clicked();
        if apply {
            let action = SopPatchAction::UpdateOp {
                target: SopPatchNodeRef::Existing(id),
                new_op: SopOp::RockRecipeSop {
                    recipe: draft.clone(),
                },
            };
            match dispatch_sop_patch(app, vec![action]) {
                Ok(_) => return,
                Err(error) => app.log(LogLevel::Warn, error),
            }
        }
        ui.ctx()
            .data_mut(|data| data.insert_temp(key, (base, draft)));
    });
}

fn render_polycop_network_tab(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    app.mandala_graph_state.refresh_cop_layout();

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("PolyCopGpu Graph:")
                .strong()
                .color(CHROMA_GOLD_POLYAMOUR),
        );
        if ui.button("➕ Add CurvatureWear").clicked() {
            let mut actions = vec![CopPatchAction::AddNode {
                temp_key: "curv".into(),
                name: "Curvature_Wear".into(),
                kind: CopNodeKind::CurvatureWear(Default::default()),
            }];
            if let Some(sel) = app.mandala_graph_state.selected_cop_node {
                actions.push(CopPatchAction::Connect {
                    from: CopPatchNodeRef::Existing(sel),
                    to: CopPatchNodeRef::Added("curv".into()),
                    port: 0,
                });
            }
            let _ = dispatch_cop_patch(app, actions, Some(CopPatchNodeRef::Added("curv".into())));
        }
        if ui.button("⚡ Evaluate & Commit PolyCop").clicked() {
            let _ = dispatch_cop_patch(app, Vec::new(), None);
        }

        ui.separator();
        if let Some(h) = app.mandala_graph_state.last_cop_hash {
            ui.colored_label(
                CHROMA_MINT_UI,
                format!(
                    "Merkle: {} | Out: {:?} | CacheHit: {:.0}%",
                    &h.to_hex()[..16],
                    app.mandala_graph_state.last_cop_output_kind,
                    app.mandala_graph_state.last_cop_hit_ratio * 100.0
                ),
            );
        }
    });

    // Cable Color Legend
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("CopCable Legend:")
                .small()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        for kind in [
            CopCableKind::Mono,
            CopCableKind::Rgb,
            CopCableKind::Uvw,
            CopCableKind::HeightField,
            CopCableKind::SdfBrickSlice,
            CopCableKind::PbrBundle,
        ] {
            ui.colored_label(
                cop_cable_color(kind),
                format!("● {}", cop_cable_label(kind)),
            );
        }
    });

    ui.separator();

    ui.columns(2, |cols| {
        // Left: PolyCop Node Graph Canvas
        let avail = cols[0].available_size();
        let (rect, resp) = cols[0].allocate_exact_size(
            egui::vec2(avail.x, avail.y.max(220.0)),
            Sense::click_and_drag(),
        );
        if resp.dragged_by(egui::PointerButton::Secondary) {
            app.mandala_graph_state.pan += resp.drag_delta();
        }
        let painter = cols[0].painter_at(rect);
        draw_grid_canvas(
            &painter,
            rect,
            app.mandala_graph_state.pan,
            app.mandala_graph_state.zoom,
        );

        let slap_hash = SlapCompState::new(
            app.mandala_graph_state.cop_graph.width,
            app.mandala_graph_state.cop_graph.height,
        )
        .map(|s| s.merkle_hash())
        .unwrap_or_default();

        let hashes = app
            .mandala_graph_state
            .cop_target_node
            .and_then(|t| {
                app.mandala_graph_state
                    .cop_graph
                    .compute_merkle_hashes(t, slap_hash)
                    .ok()
            })
            .unwrap_or_default();

        let zoom = app.mandala_graph_state.zoom;
        let pan = app.mandala_graph_state.pan;
        let card_w = 184.0 * zoom;
        let card_h = 84.0 * zoom;
        let mut rects: BTreeMap<CopNodeId, Rect> = BTreeMap::new();
        for &cid in &app.mandala_graph_state.cop_node_ids {
            if let Some(pos) = app.mandala_graph_state.cop_node_positions.get(&cid) {
                let p = Pos2::new(
                    rect.min.x + pos[0] * zoom + pan.x,
                    rect.min.y + pos[1] * zoom + pan.y,
                );
                rects.insert(cid, Rect::from_min_size(p, egui::vec2(card_w, card_h)));
            }
        }

        // Draw color-coded CopCable wires
        for &cid in &app.mandala_graph_state.cop_node_ids {
            let Ok(node) = app.mandala_graph_state.cop_graph.get_node(cid) else {
                continue;
            };
            let Some(&to_r) = rects.get(&cid) else {
                continue;
            };
            for (port_idx, inp_opt) in node.inputs.iter().enumerate() {
                let Some(from_id) = inp_opt else {
                    continue;
                };
                let Some(&from_r) = rects.get(from_id) else {
                    continue;
                };
                let cable_kind = app
                    .mandala_graph_state
                    .cop_graph
                    .get_node(*from_id)
                    .map(|n| n.kind.output_kind())
                    .unwrap_or(CopCableKind::Rgba);
                let wire_col = cop_cable_color(cable_kind);
                let start = from_r.right_center();
                let end = Pos2::new(
                    to_r.left_center().x,
                    to_r.min.y + (28.0 + (port_idx as f32 * 12.0)) * zoom,
                );
                let dx = ((end.x - start.x).abs() * 0.5).max(28.0);
                painter.add(CubicBezierShape::from_points_stroke(
                    [
                        start,
                        start + egui::vec2(dx, 0.0),
                        end - egui::vec2(dx, 0.0),
                        end,
                    ],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(2.4, wire_col),
                ));
            }
        }

        // Draw PolyCop node cards
        let pointer_pos = cols[0].input(|i| i.pointer.interact_pos());
        let clicked = resp.clicked_by(egui::PointerButton::Primary);
        let mut clicked_cop = None;

        for &cid in &app.mandala_graph_state.cop_node_ids {
            let Some(&c_rect) = rects.get(&cid) else {
                continue;
            };
            let Ok(node) = app.mandala_graph_state.cop_graph.get_node(cid) else {
                continue;
            };
            let is_sel = app.mandala_graph_state.selected_cop_node == Some(cid);
            let out_kind = node.kind.output_kind();
            let out_col = cop_cable_color(out_kind);

            painter.rect(
                c_rect,
                6.0,
                STUDIO_OBSIDIAN_CARD,
                Stroke::new(
                    if is_sel { 2.0 } else { 1.0 },
                    if is_sel {
                        out_col
                    } else {
                        STUDIO_OBSIDIAN_BORDER
                    },
                ),
                egui::StrokeKind::Inside,
            );
            let hdr = Rect::from_min_size(c_rect.min, egui::vec2(card_w, 22.0 * zoom));
            painter.rect_filled(hdr, 6.0, STUDIO_OBSIDIAN_PANEL);
            painter.text(
                hdr.min + egui::vec2(8.0, 4.0),
                Align2::LEFT_TOP,
                &node.name,
                FontId::proportional(11.0 * zoom),
                STUDIO_OBSIDIAN_TEXT_NORMAL,
            );
            painter.text(
                c_rect.min + egui::vec2(8.0, 28.0 * zoom),
                Align2::LEFT_TOP,
                format!("Out: {}", cop_cable_label(out_kind)),
                FontId::proportional(10.0 * zoom),
                out_col,
            );
            let hash_hex = hashes
                .get(&cid)
                .map(|h| h.to_hex()[..10].to_string())
                .unwrap_or_else(|| "pending".into());
            let cached = hashes
                .get(&cid)
                .is_some_and(|h| app.mandala_graph_state.cop_cache.get(cid, *h).is_some());
            painter.text(
                c_rect.min + egui::vec2(8.0, 48.0 * zoom),
                Align2::LEFT_TOP,
                format!("{} #{hash_hex}", if cached { "CACHED" } else { "EVAL" }),
                FontId::monospace(9.5 * zoom),
                if cached {
                    CHROMA_MINT_UI
                } else {
                    CHROMA_AMBER_AUDIO
                },
            );
            if clicked && pointer_pos.is_some_and(|mp| c_rect.contains(mp)) {
                clicked_cop = Some(cid);
            }
        }
        if let Some(cid) = clicked_cop {
            app.mandala_graph_state.selected_cop_node = Some(cid);
        }

        // Right: Live COP Preview Raster + Selected Node Parameter Inspector
        cols[1].group(|ui| {
            ui.label(
                RichText::new("Live PolyCopGpu Preview")
                    .strong()
                    .color(CHROMA_CYAN_2D),
            );
            let w = app.mandala_graph_state.cop_graph.width as usize;
            let h = app.mandala_graph_state.cop_graph.height as usize;
            if app.mandala_graph_state.cop_preview_tex.is_none()
                && !app.mandala_graph_state.last_cop_preview_rgba.is_empty()
                && app.mandala_graph_state.last_cop_preview_rgba.len() == w * h * 4
            {
                let img = ColorImage::from_rgba_unmultiplied(
                    [w, h],
                    &app.mandala_graph_state.last_cop_preview_rgba,
                );
                app.mandala_graph_state.cop_preview_tex = Some(ui.ctx().load_texture(
                    "mandala_polycop_preview",
                    img,
                    TextureOptions::LINEAR,
                ));
            }
            if let Some(tex) = &app.mandala_graph_state.cop_preview_tex {
                ui.image((tex.id(), egui::vec2(192.0, 192.0)));
            }
        });
    });
}

fn render_wrangle_editor_tab(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("WrangleVM Domain:")
                .strong()
                .color(CHROMA_VIOLET_ANIM),
        );
        for (dom, lbl) in [
            (AttrDomain::Point, "Point"),
            (AttrDomain::Vertex, "Vertex"),
            (AttrDomain::Primitive, "Primitive"),
            (AttrDomain::Detail, "Detail"),
        ] {
            ui.selectable_value(&mut app.mandala_graph_state.wrangle_domain, dom, lbl);
        }
        ui.separator();
        if ui.button("🔍 Compile & EGraph Diff").clicked() {
            let _ = app.mandala_graph_state.compile_wrangle_preview();
        }
        if ui.button("⚡ Compile + Apply via EditorCommand").clicked() {
            let _ = dispatch_wrangle_compile_and_commit(app);
        }
    });

    ui.horizontal_wrapped(|ui| {
        let mut keys: Vec<String> = app
            .mandala_graph_state
            .wrangle_params
            .keys()
            .cloned()
            .collect();
        for k in keys.drain(..) {
            if let Some(val) = app.mandala_graph_state.wrangle_params.get_mut(&k) {
                ui.label(format!("${k}:"));
                ui.add(DragValue::new(val).speed(0.02));
            }
        }
    });

    ui.separator();

    ui.columns(2, |cols| {
        cols[0].label(RichText::new("VEX Wrangle Source").strong());
        ScrollArea::vertical()
            .max_height(220.0)
            .show(&mut cols[0], |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut app.mandala_graph_state.wrangle_source)
                        .code_editor()
                        .desired_width(f32::INFINITY)
                        .desired_rows(10),
                );
            });

        cols[1].group(|ui| {
            ui.label(
                RichText::new("EGraph M-003 Optimization Diff & Naga Status")
                    .strong()
                    .color(CHROMA_GOLD_POLYAMOUR),
            );
            let naga_col = if app.mandala_graph_state.last_wrangle_naga_ok {
                CHROMA_MINT_UI
            } else {
                CHROMA_CORAL_3D
            };
            ui.colored_label(naga_col, &app.mandala_graph_state.last_wrangle_naga_msg);

            if let Some(ref diff) = app.mandala_graph_state.last_wrangle_diff {
                ui.label(format!(
                    "Raw AST Ops: {} ({} stmts) -> Optimized SSA Instrs: {} ({} stores)",
                    diff.raw_ast_op_count,
                    diff.raw_stmt_count,
                    diff.optimized_ssa_instrs,
                    diff.optimized_stores
                ));
                ui.colored_label(
                    CHROMA_CYAN_2D,
                    format!(
                        "EGraph Unions: {} | PureElementwise: {} | SpatialQuery: {}",
                        diff.egraph_unions, diff.is_pure_elementwise, diff.uses_spatial_query
                    ),
                );
            }
            if let Some(ref ir) = app.mandala_graph_state.last_wrangle_ir {
                ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                    for (idx, instr) in ir.instrs.iter().enumerate() {
                        ui.label(
                            RichText::new(format!("r{idx:02} = {instr:?}"))
                                .monospace()
                                .size(10.5),
                        );
                    }
                });
            }
        });
    });
}

fn render_fhda_knobs_tab(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!(
                ".fhda Proc3D Asset: {}",
                app.mandala_graph_state.fhda_asset.name
            ))
            .strong()
            .color(CHROMA_GOLD_POLYAMOUR),
        );
        ui.separator();
        if ui.button("🚀 Instantiate .fhda Node").clicked() {
            let _ = dispatch_fhda_tune_or_instantiate(app, true);
        }
        if ui.button("🎛 Tune & Cook via EditorCommand").clicked() {
            let _ = dispatch_fhda_tune_or_instantiate(app, false);
        }
        ui.colored_label(CHROMA_MINT_UI, &app.mandala_graph_state.fhda_cooked_summary);
    });

    ui.separator();

    let params = app.mandala_graph_state.fhda_asset.params.clone();
    let mut changed = false;

    ui.horizontal_wrapped(|ui| {
        for pdef in &params {
            let cur = app
                .mandala_graph_state
                .fhda_overrides
                .entry(pdef.key.clone())
                .or_insert_with(|| pdef.default.clone());
            match (pdef.kind, cur) {
                (FhdaParamType::Float, FhdaParamValue::Float(v)) => {
                    let mut val_f64 = f64::from(*v);
                    if rotary_arc_knob_f64(
                        ui,
                        &pdef.label,
                        &mut val_f64,
                        f64::from(pdef.min),
                        f64::from(pdef.max),
                        CHROMA_GOLD_POLYAMOUR,
                    ) {
                        *v = val_f64 as f32;
                        changed = true;
                    }
                }
                (FhdaParamType::Int, FhdaParamValue::Int(v)) => {
                    ui.vertical(|ui| {
                        ui.label(&pdef.label);
                        if ui
                            .add(DragValue::new(v).range((pdef.min as i32)..=(pdef.max as i32)))
                            .changed()
                        {
                            changed = true;
                        }
                    });
                }
                (FhdaParamType::Bool, FhdaParamValue::Bool(b)) => {
                    if ui.checkbox(b, &pdef.label).changed() {
                        changed = true;
                    }
                }
                (FhdaParamType::Vec3, FhdaParamValue::Vec3(arr)) => {
                    ui.horizontal(|ui| {
                        ui.label(&pdef.label);
                        let rx = ui.add(DragValue::new(&mut arr[0]).speed(0.05));
                        let ry = ui.add(DragValue::new(&mut arr[1]).speed(0.05));
                        let rz = ui.add(DragValue::new(&mut arr[2]).speed(0.05));
                        if rx.changed() || ry.changed() || rz.changed() {
                            changed = true;
                        }
                    });
                }
                (FhdaParamType::String, FhdaParamValue::String(s)) => {
                    ui.horizontal(|ui| {
                        ui.label(&pdef.label);
                        if ui.text_edit_singleline(s).lost_focus() {
                            changed = true;
                        }
                    });
                }
                _ => {}
            }
        }
    });

    if changed {
        let _ = dispatch_fhda_tune_or_instantiate(app, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sop_dag_flags_and_merkle_hash_mutate_via_editor_command_with_undo_redo() {
        let mut app = ForeplayEditorApp::new("MandalaSopDagTest");
        app.populate_starter_scene();
        let receipt_initial =
            dispatch_sop_patch(&mut app, Vec::new()).expect("initial SOP sync patch");
        let h_initial = receipt_initial
            .sop_output_merkle_hash
            .expect("initial MerkleHash present");
        let target_node = app
            .mandala_graph_state
            .sop_target_scene_node
            .expect("SOP scene node assigned");

        // Toggle Bypass on a downstream node (skip index 0 source)
        let bypass_target = *app
            .mandala_graph_state
            .sop_node_ids
            .last()
            .expect("at least one SOP node");
        toggle_sop_flag(&mut app, bypass_target, SopFlagKind::Bypass).expect("toggle bypass flag");
        let h_bypassed = app
            .mandala_graph_state
            .last_cook_report
            .as_ref()
            .and_then(|r| r.output_hash)
            .expect("hash after bypass");
        assert_ne!(
            h_bypassed, h_initial,
            "bypassing downstream SOP must update 256-bit MerkleHash"
        );
        assert!(
            app.session
                .tree
                .active_scene
                .nodes
                .get(&target_node)
                .and_then(|n| n.properties.get("sop_dag_json"))
                .is_some(),
            "SopDag persisted via EditorCommand on IR node"
        );

        // Toggle Lock flag and test Undo/Redo
        toggle_sop_flag(&mut app, bypass_target, SopFlagKind::Lock).expect("toggle lock flag");
        assert!(
            app.mandala_graph_state
                .sop_dag
                .get_node(bypass_target)
                .expect("node exists")
                .flags
                .lock
        );
        app.undo();
        sync_mandala_from_scene(&mut app);
        assert!(
            !app.mandala_graph_state
                .sop_dag
                .get_node(bypass_target)
                .expect("node exists")
                .flags
                .lock,
            "Undo must clear Lock flag via IrScene rollback"
        );
        app.redo();
        sync_mandala_from_scene(&mut app);
        assert!(
            app.mandala_graph_state
                .sop_dag
                .get_node(bypass_target)
                .unwrap()
                .flags
                .lock
        );
    }

    #[test]
    fn poly_cop_cable_colors_and_evaluation_commit_via_editor_command() {
        let colors = [
            cop_cable_color(CopCableKind::Mono),
            cop_cable_color(CopCableKind::Rgb),
            cop_cable_color(CopCableKind::Uvw),
            cop_cable_color(CopCableKind::HeightField),
            cop_cable_color(CopCableKind::SdfBrickSlice),
            cop_cable_color(CopCableKind::PbrBundle),
        ];
        let unique: BTreeSet<[u8; 4]> = colors.iter().map(|c| c.to_array()).collect();
        assert_eq!(
            unique.len(),
            6,
            "each CopCableKind must have distinct wire color"
        );

        let mut app = ForeplayEditorApp::new("MandalaCopTest");
        app.populate_starter_scene();
        let hash = dispatch_cop_patch(&mut app, Vec::new(), None).expect("COP eval patch");
        assert_eq!(app.mandala_graph_state.last_cop_hash, Some(hash));
        assert!(!app.mandala_graph_state.last_cop_preview_rgba.is_empty());
        let cop_node = app
            .mandala_graph_state
            .cop_target_scene_node
            .expect("COP node persisted");
        assert!(
            app.session
                .tree
                .active_scene
                .nodes
                .get(&cop_node)
                .and_then(|n| n.properties.get("cop_graph_json"))
                .is_some()
        );
        app.undo();
        sync_mandala_from_scene(&mut app);
        assert!(!app.session.tree.active_scene.nodes.contains_key(&cop_node));
    }

    #[test]
    fn wrangle_vm_egraph_naga_and_fhda_instantiate_via_editor_command() {
        let mut app = ForeplayEditorApp::new("MandalaWrangleFhdaTest");
        app.populate_starter_scene();
        app.selected_node = app.session.tree.active_scene.nodes.keys().next().copied();

        let _ir = dispatch_wrangle_compile_and_commit(&mut app).expect("wrangle compile & commit");
        assert!(app.mandala_graph_state.last_wrangle_naga_ok);
        assert!(!app.mandala_graph_state.last_wrangle_wgsl.is_empty());
        assert!(app.mandala_graph_state.last_wrangle_diff.is_some());

        let (pts, prims) =
            dispatch_fhda_tune_or_instantiate(&mut app, true).expect("fhda instantiate");
        assert!(pts > 0 && prims > 0);
        assert!(app.mandala_graph_state.fhda_scene_node.is_some());
    }
}
