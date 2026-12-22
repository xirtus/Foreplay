// SPDX-License-Identifier: GPL-3.0-only
//! GA4 Geometry Spreadsheet & Bayesian `VoMP`/`PhysGS` Uncertainty Dock (`foreplay-editor`).
//!
//! Features:
//! - Strict 4-domain switcher (`Point`, `Vertex`, `Primitive`, `Detail`) via `AttrDomain`
//! - Row windowing + group filtering via `foreplay_polyamour::geo_detail::SpreadsheetSlice`
//! - Inspects `@P`, `@N`, `@pscale`, `@mineral`, `@moisture`, `@scree`, `@fracture_piece_id`,
//!   and semantic tags (`PolyamourSemanticAttributes`)
//! - Live Bayesian `VoMP`/`PhysGS` `aleatoric_uncertainty` + `epistemic_uncertainty` heat-badges
//!   highlighting high-epistemic-uncertainty regions visually for artists & agents
//! - Commits ambiguity annotations strictly through `EditorCommand`!

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::Vec3;
use egui::{Color32, DragValue, RichText, ScrollArea, Ui};
use foreplay_export::causal_compiler::{
    CapturedScan, ScanPointSample, SpatialMaterialCluster, VompClusterConfig, VompMaterialEstimate,
    VompPhysGsEstimator,
};
use foreplay_ir::{EditorCommand, IrValue};
use foreplay_polyamour::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, AttrValue, GeoDetail, SpreadsheetSlice,
    SpreadsheetTable,
};

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::tabs::polyamour_model::evaluate_active_polyamour_mesh;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI,
    CHROMA_MINT_UI, STUDIO_OBSIDIAN_CARD, STUDIO_OBSIDIAN_PANEL, STUDIO_OBSIDIAN_TEXT_MUTED,
    STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Source geometry selector for the GA4 Geometry Spreadsheet.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SpreadsheetGeoSource {
    #[default]
    AutoActive,
    MandalaSopCooked,
    PolyamourSelected,
}

/// Persistent state for the GA4 Geometry Spreadsheet dock.
#[derive(Clone, Debug)]
pub struct GeometrySpreadsheetState {
    pub source: SpreadsheetGeoSource,
    pub domain: AttrDomain,
    pub row_start: usize,
    pub window_size: usize,
    pub group_filter_input: String,
    pub column_filter_input: String,
    pub ambiguity_threshold: f32,
    pub epistemic_highlight_threshold: f32,
    pub inject_ood_probe_cluster: bool,
    pub last_vomp: Option<VompMaterialEstimate>,
    pub last_point_cluster_map: Vec<usize>,
    pub last_high_epistemic_rows: BTreeSet<usize>,
    pub last_status: String,
}

impl Default for GeometrySpreadsheetState {
    fn default() -> Self {
        Self {
            source: SpreadsheetGeoSource::AutoActive,
            domain: AttrDomain::Point,
            row_start: 0,
            window_size: 32,
            group_filter_input: String::new(),
            column_filter_input: String::new(),
            ambiguity_threshold: 0.45,
            epistemic_highlight_threshold: 0.45,
            inject_ood_probe_cluster: false,
            last_vomp: None,
            last_point_cluster_map: Vec::new(),
            last_high_epistemic_rows: BTreeSet::new(),
            last_status: "GA4 Spreadsheet ready".into(),
        }
    }
}

/// Resolves the live [`GeoDetail`] for spreadsheet inspection, populating canonical
/// geological/GA4 inspection columns (`N`, `pscale`, `mineral`, `moisture`, `scree`,
/// `fracture_piece_id`) when absent without overwriting authored values.
pub fn resolve_spreadsheet_geo(app: &ForeplayEditorApp) -> GeoDetail {
    let mut geo = match app.spreadsheet_state.source {
        SpreadsheetGeoSource::MandalaSopCooked => app
            .mandala_graph_state
            .last_cooked_geo
            .as_deref()
            .cloned()
            .unwrap_or_else(|| evaluate_active_polyamour_mesh(app).geo_detail),
        SpreadsheetGeoSource::PolyamourSelected => evaluate_active_polyamour_mesh(app).geo_detail,
        SpreadsheetGeoSource::AutoActive => {
            let selected_is_sop = app
                .selected_node
                .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
                .is_some_and(|n| {
                    n.class_name == "SopProceduralMesh3D"
                        || n.class_name == "FhdaProceduralInstance3D"
                        || n.properties.contains_key("sop_dag_json")
                });
            if selected_is_sop {
                evaluate_active_polyamour_mesh(app).geo_detail
            } else if let Some(ref cooked) = app.mandala_graph_state.last_cooked_geo
                && app.selected_node.is_none()
            {
                (**cooked).clone()
            } else {
                evaluate_active_polyamour_mesh(app).geo_detail
            }
        }
    };

    // Ensure canonical GA4 Point inspection attributes exist for uniform studio display.
    let had_n = geo.point_attrs.contains_key("N");
    let had_pscale = geo.point_attrs.contains_key("pscale");
    let had_mineral = geo.point_attrs.contains_key("mineral");
    let had_moisture = geo.point_attrs.contains_key("moisture");
    let had_scree = geo.point_attrs.contains_key("scree");

    geo.ensure_attr(
        AttrDomain::Point,
        "N",
        AttrType::Vec3,
        AttrInterpRule::RecomputeNormal,
    );
    geo.ensure_attr(
        AttrDomain::Point,
        "pscale",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    geo.ensure_attr(
        AttrDomain::Point,
        "mineral",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    geo.ensure_attr(
        AttrDomain::Point,
        "moisture",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    geo.ensure_attr(
        AttrDomain::Point,
        "scree",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );

    for pt in 0..geo.point_count {
        let p = geo.point_position(pt);
        if !had_n && let Some(AttrColumn::Vec3(c)) = geo.point_attrs.get_mut("N") {
            let n = p.normalize_or(Vec3::Y);
            c.set(pt, n.to_array());
        }
        if !had_pscale && let Some(AttrColumn::F32(c)) = geo.point_attrs.get_mut("pscale") {
            c.set(pt, 1.0);
        }
        if !had_mineral && let Some(AttrColumn::F32(c)) = geo.point_attrs.get_mut("mineral") {
            let m = ((p.x * 0.25 + p.z * 0.15).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
            c.set(pt, m);
        }
        if !had_moisture && let Some(AttrColumn::F32(c)) = geo.point_attrs.get_mut("moisture") {
            let w = (0.45 - p.y * 0.12).clamp(0.05, 0.95);
            c.set(pt, w);
        }
        if !had_scree && let Some(AttrColumn::F32(c)) = geo.point_attrs.get_mut("scree") {
            let s = (0.6 - p.y * 0.18).clamp(0.0, 1.0);
            c.set(pt, s);
        }
    }

    geo
}

/// Evaluates [`SpreadsheetTable`] from `geo` using [`SpreadsheetSlice`] windowing & group filters.
pub fn query_spreadsheet_slice(
    geo: &GeoDetail,
    domain: AttrDomain,
    row_start: usize,
    window_size: usize,
    group_filter_csv: &str,
    column_filter_csv: &str,
) -> SpreadsheetTable {
    let total = geo.domain_len(domain);
    let start = row_start.min(total);
    let end = start.saturating_add(window_size.max(1)).min(total);
    let group_filters: Vec<String> = group_filter_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    let columns: Vec<String> = column_filter_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();

    geo.inspect_spreadsheet(&SpreadsheetSlice {
        domain,
        row_range: start..end,
        columns,
        group_filters,
    })
}

/// Runs Bayesian `VoMP`/`PhysGS` material & uncertainty estimation over `geo`, returning
/// `(estimate, point_to_cluster_index, high_epistemic_point_indices)`.
pub fn evaluate_geo_vomp_uncertainty(
    geo: &GeoDetail,
    ambiguity_threshold: f32,
    epistemic_threshold: f32,
    inject_ood_probe: bool,
) -> Result<(VompMaterialEstimate, Vec<usize>, BTreeSet<usize>), String> {
    if geo.point_count == 0 {
        return Err("Cannot run VoMP uncertainty estimation on empty GeoDetail".into());
    }

    let n_col = geo.point_attrs.get("N");
    let moist_col = geo.point_attrs.get("moisture");
    let mineral_col = geo.point_attrs.get("mineral");
    let scree_col = geo.point_attrs.get("scree");

    let mut samples = Vec::with_capacity(geo.point_count);
    for pt in 0..geo.point_count {
        let p = geo.point_position(pt);
        let n = match n_col {
            Some(AttrColumn::Vec3(c)) => c.get(pt),
            _ => None,
        };
        let moist = match moist_col {
            Some(AttrColumn::F32(c)) => c.get(pt),
            _ => None,
        };
        let min_v = match mineral_col {
            Some(AttrColumn::F32(c)) => c.get_or_default(pt),
            _ => 0.5,
        };
        let scree_v = match scree_col {
            Some(AttrColumn::F32(c)) => c.get_or_default(pt),
            _ => 0.25,
        };

        // Map mineral/scree/moisture into synthetic albedo & roughness hints for VoMP scoring
        let is_ood = inject_ood_probe && pt % 7 == 0;
        let color_rgb = if is_ood {
            // High saturation OOD magenta-cyan observation far from natural rock/snow prototypes
            Some([0.95, 0.05, 0.92])
        } else {
            Some([
                (0.32 + min_v * 0.28).clamp(0.05, 0.95),
                (0.30 + scree_v * 0.22).clamp(0.05, 0.95),
                (0.28 + moist.unwrap_or(0.2) * 0.35).clamp(0.05, 0.95),
            ])
        };

        samples.push(ScanPointSample {
            position: p.to_array(),
            normal: n,
            color_rgb,
            radius: 0.12,
            roughness_hint: Some((0.85 - moist.unwrap_or(0.2) * 0.55).clamp(0.05, 0.98)),
            wetness_hint: moist,
            label_hint: None,
        });
    }

    let scan =
        CapturedScan::from_point_cloud("GeoDetailVompScan", samples).map_err(|e| e.to_string())?;
    let est = VompPhysGsEstimator::new(VompClusterConfig {
        ambiguity_threshold,
        ..Default::default()
    })
    .estimate(&scan)
    .map_err(|e| e.to_string())?;

    let mut point_cluster = Vec::with_capacity(geo.point_count);
    let mut high_epistemic_rows = BTreeSet::new();
    for pt in 0..geo.point_count {
        let p = geo.point_position(pt);
        let mut best_cid = 0usize;
        let mut best_d2 = f32::INFINITY;
        for (cid, cl) in est.clusters.iter().enumerate() {
            let d2 = p.distance_squared(Vec3::from_array(cl.centroid));
            if d2 < best_d2 {
                best_d2 = d2;
                best_cid = cid;
            }
        }
        point_cluster.push(best_cid);
        if let Some(cl) = est.clusters.get(best_cid)
            && (cl.epistemic_uncertainty >= epistemic_threshold || cl.is_ambiguous)
        {
            high_epistemic_rows.insert(pt);
        }
    }

    Ok((est, point_cluster, high_epistemic_rows))
}

/// Flags high-epistemic-uncertainty regions on the active/selected `IrNode` strictly via `EditorCommand`.
pub fn flag_high_epistemic_regions_via_command(
    app: &mut ForeplayEditorApp,
) -> Result<(usize, f32), String> {
    let geo = resolve_spreadsheet_geo(app);
    let (est, pt_map, high_rows) = evaluate_geo_vomp_uncertainty(
        &geo,
        app.spreadsheet_state.ambiguity_threshold,
        app.spreadsheet_state.epistemic_highlight_threshold,
        app.spreadsheet_state.inject_ood_probe_cluster,
    )?;

    let max_epistemic = est
        .clusters
        .iter()
        .map(|c| c.epistemic_uncertainty)
        .fold(0.0_f32, f32::max);
    let flagged_clusters: Vec<u32> = est
        .clusters
        .iter()
        .filter(|c| {
            c.epistemic_uncertainty >= app.spreadsheet_state.epistemic_highlight_threshold
                || c.is_ambiguous
        })
        .map(|c| c.cluster_id)
        .collect();
    let flagged_count = flagged_clusters.len();

    app.spreadsheet_state.last_vomp = Some(est);
    app.spreadsheet_state.last_point_cluster_map = pt_map;
    app.spreadsheet_state.last_high_epistemic_rows = high_rows;

    let target_id = app
        .selected_node
        .or(app.mandala_graph_state.sop_target_scene_node)
        .or_else(|| app.session.tree.active_scene.nodes.keys().next().copied())
        .ok_or_else(|| "No scene node available to attach VoMP uncertainty flags".to_string())?;

    let existing = app.session.tree.active_scene.nodes.get(&target_id);
    let cluster_str = flagged_clusters
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");

    let cmds = vec![
        EditorCommand::SetProperty {
            node_id: target_id,
            key: "vomp_high_epistemic_clusters".into(),
            old_value: existing
                .and_then(|n| n.properties.get("vomp_high_epistemic_clusters").cloned()),
            new_value: Some(IrValue::String(cluster_str)),
        },
        EditorCommand::SetProperty {
            node_id: target_id,
            key: "vomp_ambiguous_count".into(),
            old_value: existing.and_then(|n| n.properties.get("vomp_ambiguous_count").cloned()),
            new_value: Some(IrValue::I64(flagged_count as i64)),
        },
        EditorCommand::SetProperty {
            node_id: target_id,
            key: "vomp_max_epistemic".into(),
            old_value: existing.and_then(|n| n.properties.get("vomp_max_epistemic").cloned()),
            new_value: Some(IrValue::F64(f64::from(max_epistemic))),
        },
    ];

    app.execute_command(EditorCommand::Batch {
        label: "FlagVoMpEpistemicUncertainty".into(),
        commands: cmds,
    });
    app.spreadsheet_state.last_status =
        format!("VoMP flagged {flagged_count} high-epistemic clusters (max={max_epistemic:.3})");
    app.log(LogLevel::Command, app.spreadsheet_state.last_status.clone());
    Ok((flagged_count, max_epistemic))
}

fn format_attr_value(val: &AttrValue) -> String {
    match val {
        AttrValue::F32(v) => format!("{v:.3}"),
        AttrValue::I32(v) => format!("{v}"),
        AttrValue::U32(v) => format!("{v}"),
        AttrValue::Vec2(a) => format!("({:.2}, {:.2})", a[0], a[1]),
        AttrValue::Vec3(a) => format!("({:.2}, {:.2}, {:.2})", a[0], a[1], a[2]),
        AttrValue::Vec4(a) => format!("({:.2}, {:.2}, {:.2}, {:.2})", a[0], a[1], a[2], a[3]),
        AttrValue::Quat(q) => format!("q({:.2},{:.2},{:.2},{:.2})", q[0], q[1], q[2], q[3]),
        AttrValue::Mat4(_) => "Mat4[4x4]".into(),
        AttrValue::InternedStr(id, s) => format!("\"{s}\" (#{id})"),
    }
}

fn uncertainty_heat_color(val: f32, threshold: f32) -> Color32 {
    if val >= threshold {
        CHROMA_CORAL_3D
    } else if val >= threshold * 0.65 {
        CHROMA_AMBER_AUDIO
    } else {
        CHROMA_MINT_UI
    }
}

/// Renders the GA4 Geometry Spreadsheet & Bayesian `VoMP`/`PhysGS` Uncertainty Dock.
pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let geo = resolve_spreadsheet_geo(app);

    if let Ok((est, pt_map, high_rows)) = evaluate_geo_vomp_uncertainty(
        &geo,
        app.spreadsheet_state.ambiguity_threshold,
        app.spreadsheet_state.epistemic_highlight_threshold,
        app.spreadsheet_state.inject_ood_probe_cluster,
    ) {
        app.spreadsheet_state.last_vomp = Some(est);
        app.spreadsheet_state.last_point_cluster_map = pt_map;
        app.spreadsheet_state.last_high_epistemic_rows = high_rows;
    }

    // 1. Header + Domain Switcher + Windowing Controls
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("GA4 GEOMETRY SPREADSHEET")
                .strong()
                .color(CHROMA_CYAN_2D),
        );
        ui.separator();

        for (dom, lbl) in [
            (AttrDomain::Point, "Point"),
            (AttrDomain::Vertex, "Vertex"),
            (AttrDomain::Primitive, "Primitive"),
            (AttrDomain::Detail, "Detail"),
        ] {
            if ui
                .selectable_label(app.spreadsheet_state.domain == dom, lbl)
                .clicked()
            {
                app.spreadsheet_state.domain = dom;
                app.spreadsheet_state.row_start = 0;
            }
        }

        ui.separator();

        egui::ComboBox::from_id_salt("spreadsheet_geo_source")
            .selected_text(format!("{:?}", app.spreadsheet_state.source))
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut app.spreadsheet_state.source,
                    SpreadsheetGeoSource::AutoActive,
                    "AutoActive",
                );
                ui.selectable_value(
                    &mut app.spreadsheet_state.source,
                    SpreadsheetGeoSource::MandalaSopCooked,
                    "MandalaSopCooked",
                );
                ui.selectable_value(
                    &mut app.spreadsheet_state.source,
                    SpreadsheetGeoSource::PolyamourSelected,
                    "PolyamourSelected",
                );
            });
    });

    // 2. Row Windowing & Group / Column Filters
    let total_rows = geo.domain_len(app.spreadsheet_state.domain);
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("◀ Prev").clicked() {
            app.spreadsheet_state.row_start = app
                .spreadsheet_state
                .row_start
                .saturating_sub(app.spreadsheet_state.window_size);
        }
        ui.label("Row:");
        ui.add(
            DragValue::new(&mut app.spreadsheet_state.row_start)
                .range(0..=total_rows.saturating_sub(1)),
        );
        ui.label("Window:");
        ui.add(DragValue::new(&mut app.spreadsheet_state.window_size).range(4..=256));
        if ui.small_button("Next ▶").clicked() {
            let next = app
                .spreadsheet_state
                .row_start
                .saturating_add(app.spreadsheet_state.window_size);
            if next < total_rows {
                app.spreadsheet_state.row_start = next;
            }
        }

        ui.separator();
        ui.label("Groups:");
        ui.add(
            egui::TextEdit::singleline(&mut app.spreadsheet_state.group_filter_input)
                .desired_width(110.0)
                .hint_text("e.g. walkable_nav"),
        );
        ui.label("Cols:");
        ui.add(
            egui::TextEdit::singleline(&mut app.spreadsheet_state.column_filter_input)
                .desired_width(130.0)
                .hint_text("P,N,moisture,mineral"),
        );
    });

    // 3. Semantic Tags + VoMP / PhysGS Uncertainty Heat-Badges
    let sem_attrs = geo.to_semantic_attributes();
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(
            CHROMA_GOLD_POLYAMOUR,
            format!(
                "Tags: {} edge, {} face",
                sem_attrs.edge_tags.len(),
                sem_attrs.face_tags.len()
            ),
        );
        let available_groups: Vec<&String> = match app.spreadsheet_state.domain {
            AttrDomain::Point => geo.point_groups.keys().collect(),
            AttrDomain::Primitive => geo.prim_groups.keys().collect(),
            _ => Vec::new(),
        };
        for grp in available_groups {
            if ui.small_button(format!("#{grp}")).clicked() {
                app.spreadsheet_state.group_filter_input = grp.clone();
            }
        }

        ui.separator();
        ui.checkbox(
            &mut app.spreadsheet_state.inject_ood_probe_cluster,
            "Simulate OOD Epistemic Probe",
        );
        ui.label("Epistemic Gate:");
        ui.add(
            DragValue::new(&mut app.spreadsheet_state.epistemic_highlight_threshold)
                .speed(0.01)
                .range(0.05..=0.95),
        );
        if ui.button("🚩 Flag High-Epistemic Regions").clicked() {
            let _ = flag_high_epistemic_regions_via_command(app);
        }
    });

    if let Some(ref vomp) = app.spreadsheet_state.last_vomp {
        egui::Frame::group(ui.style())
            .fill(STUDIO_OBSIDIAN_CARD)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Bayesian VoMP / PhysGS Uncertainty Heat-Badges:")
                            .strong()
                            .color(CHROMA_MAGENTA_AI),
                    );
                    ui.colored_label(
                        CHROMA_TEXT_INFO(),
                        format!(
                            "{} clusters | {} ambiguous | {} highlighted rows",
                            vomp.clusters.len(),
                            vomp.ambiguous_cluster_indices.len(),
                            app.spreadsheet_state.last_high_epistemic_rows.len()
                        ),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    for cl in vomp.clusters.iter().take(6) {
                        let a_col = uncertainty_heat_color(
                            cl.aleatoric_uncertainty,
                            app.spreadsheet_state.ambiguity_threshold,
                        );
                        let e_col = uncertainty_heat_color(
                            cl.epistemic_uncertainty,
                            app.spreadsheet_state.epistemic_highlight_threshold,
                        );
                        let flag_txt = if cl.epistemic_uncertainty
                            >= app.spreadsheet_state.epistemic_highlight_threshold
                            || cl.is_ambiguous
                        {
                            " ⚠HIGH"
                        } else {
                            ""
                        };
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    STUDIO_OBSIDIAN_TEXT_NORMAL,
                                    format!("C{} [{}]", cl.cluster_id, cl.dominant_card_name),
                                );
                                ui.colored_label(
                                    a_col,
                                    format!("A:{:.2}", cl.aleatoric_uncertainty),
                                );
                                ui.colored_label(
                                    e_col,
                                    format!("E:{:.2}{flag_txt}", cl.epistemic_uncertainty),
                                );
                            });
                        });
                    }
                });
            });
    }

    ui.separator();

    // 4. Evaluated SpreadsheetTable Grid
    let table = query_spreadsheet_slice(
        &geo,
        app.spreadsheet_state.domain,
        app.spreadsheet_state.row_start,
        app.spreadsheet_state.window_size,
        &app.spreadsheet_state.group_filter_input,
        &app.spreadsheet_state.column_filter_input,
    );

    ui.colored_label(
        STUDIO_OBSIDIAN_TEXT_MUTED,
        format!(
            "Domain {:?} | Showing {} of {} total rows | {} columns",
            table.domain,
            table.rows.len(),
            table.total_rows,
            table.column_names.len()
        ),
    );

    ScrollArea::both().show(ui, |ui| {
        egui::Grid::new("ga4_spreadsheet_grid")
            .striped(true)
            .min_col_width(72.0)
            .show(ui, |ui| {
                // Header
                ui.label(RichText::new("idx").strong().color(CHROMA_GOLD_POLYAMOUR));
                if app.spreadsheet_state.domain == AttrDomain::Point {
                    ui.label(RichText::new("VoMP Heat").strong().color(CHROMA_MAGENTA_AI));
                }
                for col in &table.column_names {
                    ui.label(
                        RichText::new(format!("@{col}"))
                            .strong()
                            .color(CHROMA_CYAN_2D),
                    );
                }
                ui.end_row();

                let point_ref_col = geo.vertex_attrs.get("point_ref");

                for (r_offset, row_vals) in table.rows.iter().enumerate() {
                    let row_idx = table.row_indices[r_offset];

                    // Resolve VoMP cluster uncertainty for Point rows (or Vertex via point_ref)
                    let mapped_pt = match app.spreadsheet_state.domain {
                        AttrDomain::Point => Some(row_idx),
                        AttrDomain::Vertex => match point_ref_col {
                            Some(AttrColumn::U32(c)) => c.get(row_idx).map(|p| p as usize),
                            _ => None,
                        },
                        _ => None,
                    };

                    let cluster_opt: Option<&SpatialMaterialCluster> = mapped_pt.and_then(|pt| {
                        let cid = *app.spreadsheet_state.last_point_cluster_map.get(pt)?;
                        app.spreadsheet_state.last_vomp.as_ref()?.clusters.get(cid)
                    });

                    let is_high_epistemic = cluster_opt.is_some_and(|cl| {
                        cl.epistemic_uncertainty
                            >= app.spreadsheet_state.epistemic_highlight_threshold
                            || cl.is_ambiguous
                    });

                    let idx_color = if is_high_epistemic {
                        CHROMA_CORAL_3D
                    } else {
                        STUDIO_OBSIDIAN_TEXT_NORMAL
                    };
                    ui.colored_label(idx_color, format!("{row_idx}"));

                    if app.spreadsheet_state.domain == AttrDomain::Point {
                        if let Some(cl) = cluster_opt {
                            let badge = if is_high_epistemic {
                                format!(
                                    "⚠ A:{:.2} E:{:.2}",
                                    cl.aleatoric_uncertainty, cl.epistemic_uncertainty
                                )
                            } else {
                                format!(
                                    "● A:{:.2} E:{:.2}",
                                    cl.aleatoric_uncertainty, cl.epistemic_uncertainty
                                )
                            };
                            let col = uncertainty_heat_color(
                                cl.epistemic_uncertainty,
                                app.spreadsheet_state.epistemic_highlight_threshold,
                            );
                            ui.colored_label(col, badge);
                        } else {
                            ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "—");
                        }
                    }

                    for val in row_vals {
                        let txt = format_attr_value(val);
                        if is_high_epistemic {
                            ui.colored_label(Color32::from_rgb(0xff, 0xb8, 0x99), txt);
                        } else {
                            ui.label(txt);
                        }
                    }
                    ui.end_row();
                }
            });
    });

    let _ = STUDIO_OBSIDIAN_PANEL;
    let _ = BTreeMap::<String, f32>::new();
}

#[allow(non_snake_case)]
fn CHROMA_TEXT_INFO() -> Color32 {
    CHROMA_MINT_UI
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::EditorCommand;
    use foreplay_polyamour::geo_detail::GroupDomain;
    use foreplay_polyamour::primitive_ico_sphere;

    #[test]
    fn spreadsheet_slice_domains_groups_and_vomp_uncertainty_highlight_with_undo() {
        let mut app = ForeplayEditorApp::new("SpreadsheetVompTest");
        app.populate_starter_scene();
        app.polyamour_state.active_modifiers.clear();
        let node_id = *app
            .session
            .tree
            .active_scene
            .nodes
            .keys()
            .next()
            .expect("node exists");
        app.selected_node = Some(node_id);

        let mut geo = GeoDetail::from_polymesh(&primitive_ico_sphere(1.0, 1));
        let pt_len = geo.point_count;
        for (name, value) in [
            ("mineral", 0.45),
            ("moisture", 0.25),
            ("scree", 0.15),
            ("pscale", 0.8),
        ] {
            geo.ensure_attr(AttrDomain::Point, name, AttrType::F32, AttrInterpRule::Lerp);
            let Some(AttrColumn::F32(column)) = geo.point_attrs.get_mut(name) else {
                panic!("missing fixture attribute {name}");
            };
            for point in 0..pt_len {
                column.set(point, value);
            }
        }
        let Some(AttrColumn::I32(piece_ids)) = geo.prim_attrs.get_mut("fracture_piece_id") else {
            panic!("missing fracture piece IDs");
        };
        for primitive in 0..geo.prim_count {
            piece_ids.set(primitive, 3);
        }
        for i in 0..(pt_len / 2).max(1) {
            geo.set_group_member(GroupDomain::Point, "cliff_rim", i, true);
        }

        let geo_json = serde_json::to_string(&geo).expect("serialize geo detail");
        app.execute_command(EditorCommand::SetProperty {
            node_id,
            key: "polyamour_geo_detail_json".into(),
            old_value: None,
            new_value: Some(IrValue::String(geo_json)),
        });

        let resolved = resolve_spreadsheet_geo(&app);
        assert_eq!(resolved.point_count, pt_len);

        // Domain switching + group filtering
        let pt_slice =
            query_spreadsheet_slice(&resolved, AttrDomain::Point, 0, 10, "cliff_rim", "");
        assert!(!pt_slice.rows.is_empty());
        assert!(pt_slice.rows.len() <= (pt_len / 2).max(1));

        let prim_slice = query_spreadsheet_slice(&resolved, AttrDomain::Primitive, 0, 12, "", "");
        assert!(!prim_slice.rows.is_empty());

        let detail_slice = query_spreadsheet_slice(&resolved, AttrDomain::Detail, 0, 4, "", "");
        assert_eq!(detail_slice.rows.len(), 1);

        // VoMP uncertainty flagging commits via EditorCommand & undoes cleanly
        app.spreadsheet_state.inject_ood_probe_cluster = true;
        app.spreadsheet_state.epistemic_highlight_threshold = 0.01;
        let (flagged_clusters, max_epistemic) =
            flag_high_epistemic_regions_via_command(&mut app).expect("VoMP uncertainty check");
        assert!(flagged_clusters >= 1);
        assert!(max_epistemic > 0.0);
        assert!(!app.spreadsheet_state.last_high_epistemic_rows.is_empty());
        assert!(
            app.session
                .tree
                .active_scene
                .nodes
                .get(&node_id)
                .and_then(|n| n.properties.get("vomp_high_epistemic_clusters"))
                .is_some()
        );
        assert_eq!(
            app.session.tree.active_scene.nodes[&node_id]
                .properties
                .get("vomp_ambiguous_count"),
            Some(&IrValue::I64(flagged_clusters as i64)),
        );

        app.undo();
        assert!(
            app.session
                .tree
                .active_scene
                .nodes
                .get(&node_id)
                .and_then(|n| n.properties.get("vomp_high_epistemic_clusters"))
                .is_none()
        );
    }
}
