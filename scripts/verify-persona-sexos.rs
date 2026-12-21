// SPDX-License-Identifier: GPL-3.0-only
//! Offline Silk viewport and input check for Persona's production body controls.

#![allow(dead_code)]

#[cfg(not(feature = "portable"))]
#[path = "../crates/foreplay-persona/src/anatomy_phenotype.rs"]
mod anatomy_phenotype;
#[cfg(not(feature = "portable"))]
#[path = "../crates/foreplay-persona/src/body_controls.rs"]
mod body_controls;
#[cfg(not(feature = "portable"))]
#[path = "../crates/foreplay-persona/src/body_mhr.rs"]
mod body_mhr;
#[cfg(all(target_os = "hermit", feature = "portable"))]
#[path = "verify-persona-sexos-portable.rs"]
mod portable;
#[cfg(not(feature = "portable"))]
#[path = "../crates/foreplay-persona/src/skin_optics.rs"]
mod skin_optics;

use bevy_math::Vec3;
#[cfg(any(not(feature = "portable"), not(target_os = "hermit")))]
use body_controls::BodyControlState;
use body_controls::{BodyControlBase, BodyControlId, evaluate_body_controls};
use body_mhr::BodyMeasurements;
#[cfg(feature = "portable")]
use foreplay_persona::{body_controls, body_mhr};
#[cfg(target_os = "hermit")]
use sex_egui::egui::{self, Key, ViewportCommand};

const STARTER: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/Starter.mesh"));

struct StarterMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    colors: Vec<[f32; 4]>,
    triangles: Vec<[u32; 3]>,
}

impl StarterMesh {
    fn load() -> Option<Self> {
        if STARTER.is_empty() {
            return None;
        }
        fn u32_at(bytes: &[u8], offset: usize) -> u32 {
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("mesh word"))
        }

        let vertex_count = u32_at(STARTER, 0) as usize;
        let triangle_count = u32_at(STARTER, 4) as usize;
        let vertex_end = 8 + vertex_count * 40;
        assert_eq!(STARTER.len(), vertex_end + triangle_count * 12);
        let mut mesh = Self {
            positions: Vec::with_capacity(vertex_count),
            normals: Vec::with_capacity(vertex_count),
            colors: Vec::with_capacity(vertex_count),
            triangles: Vec::with_capacity(triangle_count),
        };
        for vertex in STARTER[8..vertex_end].chunks_exact(40) {
            let field = |index: usize| f32::from_bits(u32_at(vertex, index * 4));
            mesh.positions.push(Vec3::new(field(0), field(1), field(2)));
            mesh.normals.push(Vec3::new(field(3), field(4), field(5)));
            mesh.colors.push([field(6), field(7), field(8), field(9)]);
        }
        for triangle in STARTER[vertex_end..].chunks_exact(12) {
            let indices = [
                u32_at(triangle, 0),
                u32_at(triangle, 4),
                u32_at(triangle, 8),
            ];
            assert!(indices.iter().all(|&i| (i as usize) < vertex_count));
            mesh.triangles.push(indices);
        }
        assert!(!mesh.triangles.is_empty());
        Some(mesh)
    }

    #[cfg(target_os = "hermit")]
    fn paint(&self, painter: &egui::Painter, rect: egui::Rect, positions: &[Vec3], profile: bool) {
        let camera = |point: Vec3| {
            if profile {
                Vec3::new(point.z, point.y, -point.x)
            } else {
                point
            }
        };
        let scale = rect.height() / 1.95;
        let light = Vec3::new(0.35, 0.75, 0.55).normalize();
        let eyespace: Vec<_> = positions.iter().copied().map(camera).collect();
        let mut triangles = self.triangles.clone();
        let depth = |triangle: &[u32; 3]| {
            triangle
                .iter()
                .map(|&i| eyespace[i as usize].z)
                .sum::<f32>()
        };
        triangles.sort_by(|a, b| depth(a).total_cmp(&depth(b)));
        let mut mesh = egui::Mesh::default();
        for ((point, normal), [red, green, blue, _]) in
            eyespace.iter().zip(&self.normals).zip(&self.colors)
        {
            let luminance = 0.30 + 0.70 * camera(*normal).dot(light).clamp(0.0, 1.0);
            let color = egui::Rgba::from_rgb(red * luminance, green * luminance, blue * luminance);
            mesh.colored_vertex(
                egui::pos2(
                    rect.center().x + point.x * scale,
                    rect.bottom() - point.y * scale,
                ),
                color.into(),
            );
        }
        mesh.indices.extend(triangles.into_iter().flatten());
        painter.add(egui::Shape::mesh(mesh));
    }
}

fn starter_base(starter: &StarterMesh) -> BodyControlBase {
    let height = starter
        .positions
        .iter()
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max);
    let measurements = BodyMeasurements {
        height_cm: height * 100.0,
        ..BodyMeasurements::default()
    };
    BodyControlBase::new(starter.positions.clone(), measurements)
}

fn fixture() -> BodyControlBase {
    let measurements = BodyMeasurements::default();
    let height = measurements.height_cm / 100.0;
    let points = [
        (0.05, 0.12),
        (0.4, 0.10),
        (0.55, 0.16),
        (0.76, 0.2),
        (0.88, 0.06),
        (1.0, 0.02),
    ]
    .into_iter()
    .flat_map(|(level, width)| {
        [-1.0, 1.0].map(move |side| Vec3::new(side * width, height * level, 0.0))
    })
    .collect();
    BodyControlBase::new(points, measurements)
}

#[cfg(target_os = "hermit")]
fn main() {
    let starter = StarterMesh::load();
    let base = starter.as_ref().map_or_else(fixture, starter_base);
    #[cfg(not(feature = "portable"))]
    let mut state = BodyControlState::default();
    #[cfg(feature = "portable")]
    let (mut state, mut project_status) = match portable::open() {
        Ok(opened) => opened,
        Err(error) => {
            sex_egui::record(&format!("[persona.silk.project.error] {error}"));
            return;
        }
    };
    let height = BodyControlId::ProportionHeight;
    let mut evaluation = evaluate_body_controls(&base, &state).expect("valid body probe");
    let mut profile = false;
    if let Some(mesh) = &starter {
        sex_egui::record(&format!(
            "[persona.silk.mesh] vertices={} triangles={}",
            mesh.positions.len(),
            mesh.triangles.len()
        ));
    }
    let mut options = sex_egui::Options::new("Persona test");
    options.trace_frames = starter.is_some();
    sex_egui::run_ui(options, move |ui| {
        #[cfg(feature = "portable")]
        let viewport = ui.available_rect_before_wrap();
        let mut next = state.value(height);
        ui.heading("Persona body controls");
        ui.label("Height offset");
        ui.horizontal(|ui| {
            if ui.button("−5 cm").clicked() || ui.input(|i| i.key_pressed(Key::ArrowDown)) {
                next -= 5.0;
            }
            if ui.button("+5 cm").clicked() || ui.input(|i| i.key_pressed(Key::ArrowUp)) {
                next += 5.0;
            }
            if ui.button("Reset").clicked() {
                next = 0.0;
            }
        });
        let spec = height.spec();
        next = next.clamp(spec.min, spec.max);
        if next != state.value(height) {
            state.set(height, next).expect("clamped body control");
            evaluation = evaluate_body_controls(&base, &state).expect("valid body probe");
            if next == 0.0 {
                assert_eq!(evaluation.vertices, base.rest_vertices);
            }
            if next == 0.0 || evaluation.moved_vertices > 0 {
                ui.ctx()
                    .send_viewport_cmd(ViewportCommand::Title(format!("Persona {next:+.0} cm")));
            }
            sex_egui::record(&format!(
                "[persona.silk.edit] height_cm={next:+.0} moved_vertices={} max_displacement_mm={:.3}",
                evaluation.moved_vertices,
                evaluation.max_displacement_m * 1000.0,
            ));
        }
        ui.label(format!("{:+.0} cm", state.value(height)));
        ui.label(format!(
            "{} probe vertices moved",
            evaluation.moved_vertices
        ));
        #[cfg(feature = "portable")]
        {
            ui.label(&project_status);
            if ui.button("Save portable copy").clicked() || ui.input(|i| i.key_pressed(Key::S)) {
                project_status = match portable::save(&state) {
                    Ok(saved) => saved,
                    Err(error) => {
                        sex_egui::record(&format!("[persona.silk.project.error] {error}"));
                        format!("Save failed · {error}")
                    }
                };
            }
        }
        if let Some(starter) = &starter {
            if ui
                .button(if profile {
                    "Show front"
                } else {
                    "Show profile"
                })
                .clicked()
                || ui.input(|i| i.key_pressed(Key::ArrowRight))
            {
                profile = !profile;
                let name = if profile { "profile" } else { "front" };
                sex_egui::record(&format!("[persona.silk.view] {name}"));
            }
            #[cfg(not(feature = "portable"))]
            let (plot, _) = ui.allocate_exact_size(egui::vec2(360.0, 314.0), egui::Sense::hover());
            #[cfg(feature = "portable")]
            let plot = egui::Rect::from_min_max(
                viewport.left_top() + egui::vec2(234.0, 5.0),
                egui::pos2(
                    viewport.right().min(viewport.left() + 660.0) - 5.0,
                    viewport.bottom().min(viewport.top() + 420.0) - 5.0,
                ),
            );
            starter.paint(ui.painter(), plot, &evaluation.vertices, profile);
        } else {
            let (plot, _) = ui.allocate_exact_size(egui::vec2(180.0, 280.0), egui::Sense::hover());
            for point in &evaluation.vertices {
                let position = egui::pos2(
                    plot.center().x + point.x * 125.0,
                    plot.bottom() - point.y * 125.0,
                );
                ui.painter()
                    .circle_filled(position, 3.0, ui.visuals().selection.bg_fill);
            }
        }
    });
}

#[cfg(not(target_os = "hermit"))]
fn main() {
    let starter = StarterMesh::load();
    let base = starter.as_ref().map_or_else(fixture, starter_base);
    let mut state = BodyControlState::default();
    let neutral = evaluate_body_controls(&base, &state).expect("valid body probe");
    assert_eq!(neutral.vertices, base.rest_vertices);
    state
        .set(BodyControlId::ProportionHeight, 5.0)
        .expect("valid height edit");
    let edited = evaluate_body_controls(&base, &state).expect("valid body probe");
    if let Some(starter) = starter {
        assert!(edited.moved_vertices >= starter.positions.len() / 2);
        println!(
            "[persona.silk.mesh] vertices={} triangles={}",
            starter.positions.len(),
            starter.triangles.len()
        );
    } else {
        assert_eq!(edited.moved_vertices, 8);
    }
    assert_eq!(
        edited.measurements.height_cm,
        base.reference_measurements.height_cm + 5.0
    );
    println!(
        "Persona +5 cm moved {} vertices up to {:.3} mm",
        edited.moved_vertices,
        edited.max_displacement_m * 1000.0
    );
}
