//! Dockable tab definitions and viewer implementation (`foreplay-editor`).

pub mod ai_harness;
pub mod animation;
pub mod arbor_studio;
pub mod asset_lib;
pub mod atlas;
pub mod audio_mixer;
pub mod canvas_dock;
pub mod causal_strip;
pub mod console;
pub mod debugger;
pub mod filesystem;
pub mod florist;
pub mod hierarchy;
pub mod history_dock;
pub(crate) mod hornbeam;
pub mod inspector;
pub mod living_world_dock;
pub mod mandala_graph;
pub mod neptune_builder;
pub mod node_dock;
pub mod polyamour_model;
pub mod port_diff;
pub(crate) mod rock_cave;
pub(crate) mod rock_forge;
pub(crate) mod rock_terrain;
pub mod script;
pub mod shader_editor;
pub mod society_studio;
pub mod spreadsheet;
pub(crate) mod terrain_brush;
pub mod threejs_studio;
pub mod tilemap;
pub mod viewport_2d;
pub mod viewport_3d;
pub mod world_forge_dock;

use crate::ForeplayEditorApp;
use egui::{Id, WidgetText};
use egui_dock::{DockState, NodeIndex, TabViewer};

/// Dock tabs matching Godot 4 + 3JSE Atlas + RustPorts Differential Inspector + Polyamour + Three.js Studio.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum EditorTab {
    SceneHierarchy,
    FileSystem,
    Viewport3D,
    Viewport2D,
    Inspector,
    NodeSignalsGroups,
    History,
    FeelSpec,
    AtlasGraph,
    ScriptView,
    PortDiff,
    Console,
    AssetLib,
    Debugger,
    AudioMixer,
    Animation,
    ShaderEditor,
    TileMap,
    AiHarness,
    PolyamourModel,
    PersonaStudio,
    ThreeJsStudio,
    UniversalToolkit,
    WorldForge,
    MandalaGraph,
    GeometrySpreadsheet,
    NeptuneBuilder,
    Florist,
    ArborStudio,
    SocietyStudio,
}

impl EditorTab {
    pub fn title(self) -> &'static str {
        match self {
            Self::SceneHierarchy => "Scene Hierarchy",
            Self::FileSystem => "FileSystem",
            Self::Viewport3D => "3D Viewport",
            Self::Viewport2D => "2D Viewport",
            Self::Inspector => "Inspector",
            Self::NodeSignalsGroups => "Node (Signals/Groups)",
            Self::History => "History",
            Self::FeelSpec => "FeelSpec Live",
            Self::AtlasGraph => "Atlas Graph",
            Self::ScriptView => "Script & FSCN",
            Self::PortDiff => "Port Diff Oracle",
            Self::Console => "Console / Output",
            Self::AssetLib => "Asset Library",
            Self::Debugger => "Debugger & Profiler",
            Self::AudioMixer => "Audio Mixer",
            Self::Animation => "Animation",
            Self::ShaderEditor => "Shader Editor",
            Self::TileMap => "TileMap",
            Self::AiHarness => "AI Harness",
            Self::PolyamourModel => "Model (Polyamour 3D)",
            Self::PersonaStudio => "Persona Studio",
            Self::ThreeJsStudio => "Three.js Studio (3JSE)",
            Self::UniversalToolkit => "Universal Toolkit",
            Self::WorldForge => "WorldForge (Nanite/City/Fluids)",
            Self::MandalaGraph => "MandalaEffect (SOP / COP)",
            Self::GeometrySpreadsheet => "Geometry Spreadsheet",
            Self::NeptuneBuilder => "Neptune Shore Builder",
            Self::Florist => "Florist (place anything)",
            Self::ArborStudio => "Arbor Studio (2,237 Species)",
            Self::SocietyStudio => "Society Studio (Eris)",
        }
    }
}

/// Builds the default Godot 4 / Apple Pro-style dock layout:
/// - Left-Top: SceneHierarchy
/// - Left-Bottom: FileSystem (split below SceneHierarchy)
/// - Center: Viewport3D, Viewport2D, PolyamourModel, ScriptView, ThreeJsStudio, AtlasGraph, PortDiff, AssetLib
/// - Right: Inspector, NodeSignalsGroups, History, FeelSpec
/// - Bottom: Console, Debugger, AudioMixer, Animation, ShaderEditor, TileMap, AiHarness
pub fn build_default_dock_state() -> DockState<EditorTab> {
    // Start with Center tabs in root leaf
    let center_tabs = vec![
        EditorTab::Viewport3D,
        EditorTab::Viewport2D,
        EditorTab::PolyamourModel,
        EditorTab::MandalaGraph,
        EditorTab::Florist,
        EditorTab::ArborStudio,
        EditorTab::SocietyStudio,
        EditorTab::PersonaStudio,
        EditorTab::NeptuneBuilder,
        EditorTab::ScriptView,
        EditorTab::ThreeJsStudio,
        EditorTab::AtlasGraph,
        EditorTab::PortDiff,
        EditorTab::AssetLib,
    ];
    let mut state = DockState::new(center_tabs);

    // Split Left: SceneHierarchy (20% width)
    let [left_node, center_node] = state.main_surface_mut().split_left(
        NodeIndex::root(),
        0.20,
        vec![EditorTab::SceneHierarchy],
    );

    // Split Left-Bottom: FileSystem under SceneHierarchy (55% height of left dock)
    let [_hierarchy_node, _fs_node] =
        state
            .main_surface_mut()
            .split_below(left_node, 0.55, vec![EditorTab::FileSystem]);

    // Split Right off the center: Inspector, NodeSignalsGroups, History, FeelSpec (26% width of remaining)
    let [_center_node, _right_node] = state.main_surface_mut().split_right(
        center_node,
        0.72,
        vec![
            EditorTab::Inspector,
            EditorTab::NodeSignalsGroups,
            EditorTab::History,
            EditorTab::FeelSpec,
            EditorTab::UniversalToolkit,
            EditorTab::WorldForge,
        ],
    );

    // Split Bottom off the center: Console, Debugger, AudioMixer, Animation, ShaderEditor, TileMap, AiHarness (26% height)
    let [_center_node, _bottom_node] = state.main_surface_mut().split_below(
        center_node,
        0.74,
        vec![
            EditorTab::Console,
            EditorTab::GeometrySpreadsheet,
            EditorTab::Debugger,
            EditorTab::AudioMixer,
            EditorTab::Animation,
            EditorTab::ShaderEditor,
            EditorTab::TileMap,
            EditorTab::AiHarness,
        ],
    );

    state
}

/// TabViewer bridging egui_dock events to `ForeplayEditorApp`.
#[derive(Debug)]
pub struct EditorTabViewer<'a> {
    pub app: &'a mut ForeplayEditorApp,
}

impl<'a> EditorTabViewer<'a> {
    pub fn new(app: &'a mut ForeplayEditorApp) -> Self {
        Self { app }
    }
}

impl TabViewer for EditorTabViewer<'_> {
    type Tab = EditorTab;

    fn id(&mut self, tab: &mut Self::Tab) -> Id {
        Id::new(format!("tab_{tab:?}"))
    }

    fn title(&mut self, tab: &mut Self::Tab) -> WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            EditorTab::SceneHierarchy => hierarchy::show(self.app, ui),
            EditorTab::FileSystem => filesystem::show(self.app, ui),
            EditorTab::Viewport3D => viewport_3d::show(self.app, ui),
            EditorTab::Viewport2D => viewport_2d::show(self.app, ui),
            EditorTab::Inspector => inspector::show_inspector(self.app, ui),
            EditorTab::NodeSignalsGroups => node_dock::show(self.app, ui),
            EditorTab::History => history_dock::show(self.app, ui),
            EditorTab::FeelSpec => inspector::show_feel_spec(self.app, ui),
            EditorTab::AtlasGraph => atlas::show(self.app, ui),
            EditorTab::ScriptView => script::show(self.app, ui),
            EditorTab::PortDiff => port_diff::show(self.app, ui),
            EditorTab::Console => console::show(self.app, ui),
            EditorTab::AssetLib => asset_lib::show(self.app, ui),
            EditorTab::Debugger => debugger::show(self.app, ui),
            EditorTab::AudioMixer => audio_mixer::show(self.app, ui),
            EditorTab::Animation => animation::show(self.app, ui),
            EditorTab::ShaderEditor => shader_editor::show(self.app, ui),
            EditorTab::TileMap => tilemap::show(self.app, ui),
            EditorTab::AiHarness => ai_harness::show(self.app, ui),
            EditorTab::PolyamourModel => polyamour_model::show(self.app, ui),
            EditorTab::PersonaStudio => {
                self.app.persona_studio_panel.draw(ui);
                let _ = crate::persona_studio::consume_super_persona_scene_placement(self.app);
            }
            EditorTab::ThreeJsStudio => threejs_studio::show(self.app, ui),
            EditorTab::UniversalToolkit => {
                let cmds = self
                    .app
                    .toolkit_panel
                    .ui(ui, &self.app.session.tree.active_scene);
                for cmd in cmds {
                    self.app.execute_command(cmd);
                }
            }
            EditorTab::WorldForge => {
                let mut state = std::mem::take(&mut self.app.world_forge_state);
                world_forge_dock::show_world_forge_dock(ui, self.app, &mut state);
                self.app.world_forge_state = state;
            }
            EditorTab::MandalaGraph => {
                mandala_graph::show(self.app, ui);
            }
            EditorTab::GeometrySpreadsheet => {
                spreadsheet::show(self.app, ui);
            }
            EditorTab::NeptuneBuilder => {
                neptune_builder::show(self.app, ui);
            }
            EditorTab::Florist => florist::show(self.app, ui),
            EditorTab::ArborStudio => arbor_studio::show(self.app, ui),
            EditorTab::SocietyStudio => {
                self.app.society_studio.draw_ui(ui);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn florist_tab_says_what_it_needs_without_a_card() {
        let mut app = ForeplayEditorApp::new("FloristTabTest");
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            EditorTabViewer::new(&mut app).ui(ui, &mut EditorTab::Florist);
        });
        assert!(!out.shapes.is_empty());
        assert!(matches!(app.florist, florist::FloristTab::Closed));
        out.textures_delta.clear();
    }

    #[test]
    fn persona_studio_tab_renders_headlessly_via_tab_viewer() {
        let mut app = ForeplayEditorApp::new("PersonaTabTest");
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut viewer = EditorTabViewer::new(&mut app);
            let mut tab = EditorTab::PersonaStudio;
            viewer.ui(ui, &mut tab);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
    }

    #[test]
    fn world_forge_tab_renders_headlessly_via_tab_viewer() {
        let mut app = ForeplayEditorApp::new("WorldForgeTabTest");
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut viewer = EditorTabViewer::new(&mut app);
            let mut tab = EditorTab::WorldForge;
            assert_eq!(tab.title(), "WorldForge (Nanite/City/Fluids)");
            viewer.ui(ui, &mut tab);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
    }

    #[test]
    fn mandala_graph_and_spreadsheet_tabs_render_headlessly_via_tab_viewer() {
        let mut app = ForeplayEditorApp::new("MandalaSpreadsheetTabTest");
        app.populate_starter_scene();
        let ctx = egui::Context::default();
        for mut tab in [EditorTab::MandalaGraph, EditorTab::GeometrySpreadsheet] {
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                let mut viewer = EditorTabViewer::new(&mut app);
                viewer.ui(ui, &mut tab);
            });
            assert!(!out.shapes.is_empty(), "{tab:?} should render shapes");
            out.textures_delta.clear();
        }
    }

    #[test]
    fn neptune_builder_tab_is_registered_and_renders_headlessly() {
        let mut app = ForeplayEditorApp::new("NeptuneBuilderTabTest");
        let mut tab = EditorTab::NeptuneBuilder;
        assert_eq!(tab.title(), "Neptune Shore Builder");
        assert!(build_default_dock_state().find_tab(&tab).is_some());
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut viewer = EditorTabViewer::new(&mut app);
            viewer.ui(ui, &mut tab);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
    }

    #[test]
    fn society_studio_tab_is_registered_and_renders_headlessly() {
        let mut app = ForeplayEditorApp::new("SocietyStudioTabTest");
        let mut tab = EditorTab::SocietyStudio;
        assert_eq!(tab.title(), "Society Studio (Eris)");
        assert!(build_default_dock_state().find_tab(&tab).is_some());
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut viewer = EditorTabViewer::new(&mut app);
            viewer.ui(ui, &mut tab);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
    }
}
