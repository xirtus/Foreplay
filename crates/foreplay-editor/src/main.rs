//! Foreplay Game Engine Editor Executable (`foreplay-editor` / `Foreplay`).
//!
//! Smart dual-mode entrypoint:
//! - Desktop App Launch (when invoked as `Foreplay` inside macOS `Foreplay.app` or Linux AppDir,
//!   or when `--gui` / `FOREPLAY_GUI=1` is passed): Launches the native desktop `eframe` IDE window
//!   with embedded Studio Obsidian & Chroma app icon, Wayland/X11 `app_id`, and optional project or scene file open.
//! - CLI / CI Smoke Mode (default when invoked as `foreplay-editor` without `--gui`, or whenever
//!   `--headless` / `--smoke-test` is passed): Executes full headless verification across all 8 IDE workspaces,
//!   7 bottom docks, and 5 modal dialogs, and exits 0 cleanly.

mod persona_entry;

use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use bevy_math::Vec3;
use egui_dock::{DockState, NodeIndex};
use foreplay_editor::bottom_panel::BottomPanelTab;
use foreplay_editor::modals::ActiveModal;
use foreplay_editor::tabs::{EditorTab, viewport_3d::ViewMode3D};
use foreplay_editor::worldcraft::WorkspaceShell;
use foreplay_editor::{EditorWorkspace, ForeplayEditorApp};
use foreplay_ir::{IrScene, IrValue, flora_recipe::FloraRecipe};

/// Synthesizes the 64x64 RGBA8 "Studio Obsidian & Chroma" window/dock icon.
fn build_studio_icon_rgba64() -> egui::IconData {
    let size: usize = 64;
    let mut rgba = vec![0u8; size * size * 4];
    let center = (size as f32 - 1.0) * 0.5;

    for y in 0..size {
        for x in 0..size {
            let fx = x as f32;
            let fy = y as f32;
            let dx = (fx - center).abs();
            let dy = (fy - center).abs();

            // Squircle superellipse mask (macOS / modern Linux icon silhouette)
            let nx = dx / 29.5;
            let ny = dy / 29.5;
            let r4 = nx.powi(4) + ny.powi(4);
            if r4 > 1.0 {
                continue;
            }
            let edge_aa = ((1.0 - r4) * 14.0).clamp(0.0, 1.0);

            // Deep Studio Obsidian base (#0D0F14 -> #171B26 radial glow)
            let radial = ((fx - center).hypot(fy - center) / 32.0).clamp(0.0, 1.0);
            let mut r = 13.0 + (1.0 - radial) * 16.0;
            let mut g = 15.0 + (1.0 - radial) * 20.0;
            let mut b = 20.0 + (1.0 - radial) * 32.0;

            // Subtle jewel-chroma border rim
            if r4 > 0.82 {
                let rim = ((r4 - 0.82) / 0.18).clamp(0.0, 1.0);
                let angle = (fy - center).atan2(fx - center);
                let cyan_mix = (angle.cos() * 0.5 + 0.5).clamp(0.0, 1.0);
                r += rim * (56.0 * cyan_mix + 236.0 * (1.0 - cyan_mix));
                g += rim * (189.0 * cyan_mix + 72.0 * (1.0 - cyan_mix));
                b += rim * (248.0 * cyan_mix + 153.0 * (1.0 - cyan_mix));
            }

            // Stylized Chroma Play-Prism triangle in the center
            let px = (fx - 22.0) / 23.0;
            let py = (fy - center) / 18.0;
            if (0.0..=1.0).contains(&px) && py.abs() <= (1.0 - px * 0.92) {
                let t = px.clamp(0.0, 1.0);
                let v = (py * 0.5 + 0.5).clamp(0.0, 1.0);
                // Gradient: Electric Cyan (#38BDF8) -> Vivid Violet (#A855F7) -> Warm Amber (#F59E0B)
                r = 56.0 * (1.0 - t) + 168.0 * t + 70.0 * v * t;
                g = 189.0 * (1.0 - t) + 85.0 * t + 65.0 * (1.0 - v);
                b = 248.0 * (1.0 - t * 0.65) + 40.0 * (1.0 - v);
            }

            let idx = (y * size + x) * 4;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = (edge_aa * 255.0) as u8;
        }
    }

    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

fn should_launch_desktop_gui(args: &[String], persona_entry: bool) -> bool {
    if args
        .iter()
        .any(|a| a == "--headless" || a == "--smoke-test")
    {
        return false;
    }
    if persona_entry
        || args
            .iter()
            .any(|a| a == "--gui" || a == "--flora-workspace")
    {
        return true;
    }
    if env::var("FOREPLAY_GUI")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return true;
    }
    // When packaged as macOS `Foreplay.app/Contents/MacOS/Foreplay` or Linux desktop binary `Foreplay`,
    // double-clicking launches the binary without CLI flags — open the Studio GUI automatically!
    if let Ok(exe_path) = env::current_exe() {
        let path_str = exe_path.to_string_lossy();
        if path_str.contains(".app/Contents/MacOS/") {
            return true;
        }
        if let Some(stem) = exe_path.file_stem().and_then(|s| s.to_str())
            && stem.eq_ignore_ascii_case("foreplay")
        {
            return true;
        }
    }
    false
}

fn open_flora_workspace(path: &Path) -> Result<ForeplayEditorApp, std::io::Error> {
    let scene = IrScene::from_fscn_str(&fs::read_to_string(path)?)
        .map_err(|error| std::io::Error::other(format!("Invalid Flora scene: {error:?}")))?;
    let (id, recipe, position, scale) = scene
        .nodes
        .values()
        .find_map(|node| {
            let recipe = FloraRecipe::from_node(node).ok()??;
            let vector = |key, fallback| match node.properties.get(key) {
                Some(IrValue::Vec3(value)) => Vec3::from_array(*value),
                _ => fallback,
            };
            Some((
                node.id,
                recipe,
                vector("position", Vec3::ZERO),
                vector("scale", Vec3::ONE),
            ))
        })
        .ok_or_else(|| std::io::Error::other("The scene needs a Flora tree with a valid recipe"))?;
    let mut app = ForeplayEditorApp::from_scene(scene, Some(path.to_string_lossy().into_owned()));
    app.selected_node = Some(id);
    app.worldcraft.shell = WorkspaceShell::StudioObsidian;
    app.bottom_panel_state.is_expanded = false;
    app.view_mode_3d = ViewMode3D::LitPbrAgx;
    app.camera_3d.target = position + Vec3::Y * (recipe.height_m * scale.y * 0.51);
    app.camera_3d.distance = (recipe.height_m * scale.y.abs())
        .max(2.0 * recipe.crown_radius_m * scale.abs().max_element())
        * 1.38;
    app.camera_3d.pitch = 0.12;
    let mut docks = DockState::new(vec![EditorTab::Viewport3D]);
    docks.main_surface_mut().split_right(
        NodeIndex::root(),
        0.67,
        vec![EditorTab::WorldForge, EditorTab::Inspector],
    );
    app.dock_state = docks;
    Ok(app)
}

/// Removes `--strand-budget N` from `args` and returns N.
///
/// `None` keeps the Studio authored-groom default (20,000 sampled curves).
/// `Some(0)` renders the groomless reference; `Some(68005)` draws every
/// pinned curve in the same camera. The flag is consumed before the
/// `--persona-source` positional arity check.
fn extract_strand_budget_flag(args: &mut Vec<String>) -> Result<Option<usize>, String> {
    let Some(position) = args.iter().position(|arg| arg == "--strand-budget") else {
        return Ok(None);
    };
    let value = args
        .get(position + 1)
        .ok_or_else(|| "--strand-budget needs a non-negative integer".to_string())?;
    let budget = value
        .parse::<usize>()
        .map_err(|_| format!("--strand-budget needs a non-negative integer, got {value:?}"))?;
    args.drain(position..position + 2);
    Ok(Some(budget))
}

/// Removes a valueless presence flag (e.g. `--hair-self-shadow`) from `args`.
fn extract_presence_flag(args: &mut Vec<String>, flag: &str) -> bool {
    if let Some(position) = args.iter().position(|arg| arg == flag) {
        args.remove(position);
        true
    } else {
        false
    }
}

/// Round 9/10 authored-groom look: restores the legacy capture hashes.
fn hair_legacy_look() -> foreplay_editor::persona_studio::PersonaSourceHairLook {
    // Shared with the Player legacy look (AuthoredGroomLook::LEGACY).
    let legacy = foreplay_persona::authored_groom::AuthoredGroomLook::LEGACY;
    foreplay_editor::persona_studio::PersonaSourceHairLook {
        melanin: Some(legacy.melanin),
        pheomelanin_redness: Some(legacy.pheomelanin_redness),
        roughness_longitudinal: Some(legacy.roughness_longitudinal),
        roughness_azimuthal: Some(legacy.roughness_azimuthal),
        cuticle_tilt_rad: Some(legacy.cuticle_tilt_rad),
        dual_lobe_gain: Some(legacy.specular_scale),
        tint_rgb: Some(legacy.tint_rgb),
        dual_scatter_scale: Some(legacy.dual_scatter_scale),
        shadow_strength: None,
        shadow_fill: None,
        shadow_fill_chroma: None,
        shadow_normalize: None,
        hero_subdivisions: None,
    }
}

/// Round 12 default look: the previous default, reproducible with
/// `--hair-round12-look` after Round 14 changed the default tint/redness.
fn hair_round12_look() -> foreplay_editor::persona_studio::PersonaSourceHairLook {
    shared_hair_look(foreplay_persona::authored_groom::AuthoredGroomLook::ROUND12)
}

/// Round 14 default look (before the Round-15 dual-scatter pass).
fn hair_round14_look() -> foreplay_editor::persona_studio::PersonaSourceHairLook {
    shared_hair_look(foreplay_persona::authored_groom::AuthoredGroomLook::ROUND14)
}

fn shared_hair_look(
    shared: foreplay_persona::authored_groom::AuthoredGroomLook,
) -> foreplay_editor::persona_studio::PersonaSourceHairLook {
    foreplay_editor::persona_studio::PersonaSourceHairLook {
        melanin: Some(shared.melanin),
        pheomelanin_redness: Some(shared.pheomelanin_redness),
        roughness_longitudinal: Some(shared.roughness_longitudinal),
        roughness_azimuthal: Some(shared.roughness_azimuthal),
        cuticle_tilt_rad: Some(shared.cuticle_tilt_rad),
        dual_lobe_gain: Some(shared.specular_scale),
        tint_rgb: Some(shared.tint_rgb),
        dual_scatter_scale: Some(shared.dual_scatter_scale),
        shadow_strength: None,
        shadow_fill: None,
        shadow_fill_chroma: None,
        shadow_normalize: None,
        hero_subdivisions: None,
    }
}

/// Removes `--flag VALUE` from `args` and returns VALUE.
fn extract_value_flag(args: &mut Vec<String>, flag: &str) -> Result<Option<String>, String> {
    let Some(position) = args.iter().position(|arg| arg == flag) else {
        return Ok(None);
    };
    let value = args
        .get(position + 1)
        .cloned()
        .ok_or_else(|| format!("{flag} needs a value"))?;
    args.drain(position..position + 2);
    Ok(Some(value))
}

/// Parses `--hair-look melanin=0.8,redness=0.2,rough_long=0.22,rough_az=0.34,tilt=0.058,gain=1.15,tint=1/0.85/0.72`.
fn parse_hair_look(
    raw: &str,
) -> Result<foreplay_editor::persona_studio::PersonaSourceHairLook, String> {
    let mut look = foreplay_editor::persona_studio::PersonaSourceHairLook::default();
    for part in raw.split(',') {
        let (key, value) = part
            .split_once('=')
            .ok_or_else(|| format!("--hair-look expects key=value, got {part:?}"))?;
        if key == "subdiv" {
            let n: u32 = value
                .parse()
                .map_err(|_| format!("--hair-look subdiv needs 1..=4, got {value:?}"))?;
            if !(1..=4).contains(&n) {
                return Err(format!("--hair-look subdiv must be 1..=4, got {n}"));
            }
            look.hero_subdivisions = Some(n);
            continue;
        }
        if key == "tint" {
            // Round 14 hue calibration: r/g/b separated by `/` (commas split key=value pairs).
            let channels: Vec<&str> = value.split('/').collect();
            if channels.len() != 3 {
                return Err(format!("--hair-look tint needs r/g/b, got {value:?}"));
            }
            let mut rgb = [0.0_f32; 3];
            for (index, channel) in channels.iter().enumerate() {
                let value: f32 = channel.parse().map_err(|_| {
                    format!("--hair-look tint channel needs a number, got {channel:?}")
                })?;
                if !value.is_finite() || value < 0.0 {
                    return Err(format!(
                        "--hair-look tint needs finite non-negative channels"
                    ));
                }
                rgb[index] = value;
            }
            look.tint_rgb = Some(rgb);
            continue;
        }
        let value: f32 = value
            .parse()
            .map_err(|_| format!("--hair-look {key:?} needs a finite number, got {value:?}"))?;
        if !value.is_finite() {
            return Err(format!("--hair-look {key:?} needs a finite number"));
        }
        match key {
            "melanin" => look.melanin = Some(value),
            "redness" => look.pheomelanin_redness = Some(value),
            "rough_long" => look.roughness_longitudinal = Some(value),
            "rough_az" => look.roughness_azimuthal = Some(value),
            "tilt" => look.cuticle_tilt_rad = Some(value),
            "gain" => look.dual_lobe_gain = Some(value),
            "dual" => look.dual_scatter_scale = Some(value),
            "shadow_strength" => look.shadow_strength = Some(value),
            "shadow_fill" => look.shadow_fill = Some(value),
            "shadow_chroma" => look.shadow_fill_chroma = Some(value),
            "shadow_normalize" => look.shadow_normalize = Some(value),
            other => return Err(format!("unknown --hair-look key {other:?}")),
        }
    }
    Ok(look)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = env::args().collect();
    let strand_budget = extract_strand_budget_flag(&mut args)?;
    let hair_self_shadow = extract_presence_flag(&mut args, "--hair-self-shadow");
    let hair_vertex_colour = extract_value_flag(&mut args, "--hair-vertex-colour")?;
    let legacy_look = extract_presence_flag(&mut args, "--hair-legacy-look");
    let round12_look = extract_presence_flag(&mut args, "--hair-round12-look");
    let round14_look = extract_presence_flag(&mut args, "--hair-round14-look");
    let hair_look_arg = extract_value_flag(&mut args, "--hair-look")?;
    let hair_look = if legacy_look {
        hair_legacy_look()
    } else if round12_look {
        hair_round12_look()
    } else if round14_look {
        hair_round14_look()
    } else {
        match hair_look_arg {
            Some(raw) => parse_hair_look(&raw)?,
            None => foreplay_editor::persona_studio::PersonaSourceHairLook::default(),
        }
    };
    let executable = env::current_exe().ok();
    let persona_entry = persona_entry::requested(&args, executable.as_deref());
    if args
        .get(1)
        .is_some_and(|arg| arg == "--persona-export-portable")
    {
        let [_, _, scene_path, folder] = args.as_slice() else {
            return Err(
                "Usage: foreplay-editor --persona-export-portable SCENE.fscn NEW_FOLDER".into(),
            );
        };
        let scene_path = Path::new(scene_path).canonicalize()?;
        let scene = foreplay_ir::IrScene::from_fscn_str(&fs::read_to_string(&scene_path)?)
            .map_err(|error| std::io::Error::other(format!("Invalid Foreplay scene: {error:?}")))?;
        let app =
            ForeplayEditorApp::from_scene(scene, Some(scene_path.to_string_lossy().into_owned()));
        let output = app
            .export_portable_persona_scene(Path::new(folder))
            .map_err(std::io::Error::other)?;
        println!("{}", output.display());
        return Ok(());
    }
    if args.get(1).is_some_and(|arg| arg == "--persona-mcp") {
        let default = foreplay_editor::persona_live_protocol::COMMAND_PORT;
        let port = args
            .get(2)
            .map(|port| port.parse())
            .transpose()?
            .unwrap_or(default);
        foreplay_editor::persona_live_protocol::serve_mcp(port)?;
        return Ok(());
    }

    if args.get(1).is_some_and(|arg| arg == "--persona-source") {
        use foreplay_editor::persona_studio::{
            PersonaSourceAngle, PersonaSourceHair,
            inspect_character_source_comparison_with_strand_budget,
        };

        const USAGE: &str = "Usage: foreplay-editor --persona-source INPUT [NEW_PREVIEW.png [studio|front|profile [head [cards|cards:FRAME|legacy|strands|groom|groom:FRAME|perform:FRAME|clip:neck|clip:forearm|clip:wardrobe]]]] [--strand-budget N] [--hair-self-shadow] [--hair-vertex-colour FILE] [--hair-look k=v,...] [--hair-round12-look] [--hair-round14-look] [--hair-legacy-look]";
        let [_, _, source, optional @ ..] = args.as_slice() else {
            return Err(USAGE.into());
        };
        if optional.len() > 4 {
            return Err(USAGE.into());
        }
        let angle = match optional.get(1).map(String::as_str) {
            None | Some("studio") => PersonaSourceAngle::Studio,
            Some("front") => PersonaSourceAngle::Front,
            Some("profile") => PersonaSourceAngle::Profile,
            _ => return Err(USAGE.into()),
        };
        let focus_head = match optional.get(2).map(String::as_str) {
            None => false,
            Some("head") => true,
            _ => return Err(USAGE.into()),
        };
        let hair = match optional.get(3).map(String::as_str) {
            None | Some("cards") => PersonaSourceHair::Cards,
            Some("legacy") => PersonaSourceHair::LegacyCutout,
            Some("strands") => PersonaSourceHair::StrandDetail,
            Some("groom") => PersonaSourceHair::VolumetricGroom { frame: None },
            Some(mode) if mode.starts_with("cards:") => PersonaSourceHair::CardsTurn {
                frame: mode[6..].parse().map_err(|_| USAGE)?,
            },
            Some(mode) if mode.starts_with("groom:") => PersonaSourceHair::VolumetricGroom {
                frame: Some(mode[6..].parse().map_err(|_| USAGE)?),
            },
            Some(mode) if mode.starts_with("perform:") => PersonaSourceHair::FacialPerformance {
                frame: mode[8..].parse().map_err(|_| USAGE)?,
            },
            Some("clip:neck") => PersonaSourceHair::VolumetricGroomClip {
                clip: "Persona neck check",
                time: 0.6,
            },
            Some("clip:forearm") => PersonaSourceHair::VolumetricGroomClip {
                clip: "Persona forearm check",
                time: 0.6,
            },
            Some("clip:wardrobe") => PersonaSourceHair::VolumetricGroomClip {
                clip: "Persona wardrobe fit check",
                time: 0.5,
            },
            _ => return Err(USAGE.into()),
        };
        let capture_started = std::time::Instant::now();
        let details = inspect_character_source_comparison_with_strand_budget(
            Path::new(source),
            optional.first().map(Path::new),
            angle,
            focus_head,
            hair,
            strand_budget,
            hair_self_shadow,
            hair_vertex_colour.as_deref().map(Path::new),
            hair_look,
        )
        .map_err(std::io::Error::other)?;
        for line in details {
            println!("{line}");
        }
        println!(
            "Capture wall · {:.1} ms",
            capture_started.elapsed().as_secs_f64() * 1000.0
        );
        return Ok(());
    }

    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!(
            "{} v{} ({}/{})",
            if persona_entry {
                "Persona Studio"
            } else {
                "Foreplay Game Engine"
            },
            env!("CARGO_PKG_VERSION"),
            env::consts::OS,
            env::consts::ARCH
        );
        return Ok(());
    }

    let launch_gui = should_launch_desktop_gui(&args, persona_entry);
    let persona_studio = launch_gui
        .then(|| env::var("FOREPLAY_PERSONA_STUDIO_ID").ok())
        .flatten()
        .filter(|id| !id.is_empty())
        .or_else(|| (launch_gui && persona_entry).then(|| persona_entry::APP_ID.to_owned()));

    let inputs = args.iter().skip(1).filter(|arg| !arg.starts_with('-'));
    let flora_workspace = args.iter().any(|arg| arg == "--flora-workspace");
    let project_file = inputs.clone().map(Path::new).find(|path| {
        path.extension()
            .is_some_and(|extension| extension == "foreplay")
    });
    let fresh_sandbox = project_file.is_none()
        && !flora_workspace
        && !inputs
            .clone()
            .any(|path| path.ends_with(".fscn") || path.ends_with(".tscn"));
    let mut app = if flora_workspace {
        let path = inputs
            .clone()
            .map(Path::new)
            .find(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "fscn")
            })
            .ok_or_else(|| std::io::Error::other("--flora-workspace requires a .fscn scene"))?;
        open_flora_workspace(path)?
    } else if let Some(path) = project_file {
        let project = foreplay_ir::ProjectSettingsIr::from_toml_str(&fs::read_to_string(path)?)
            .map_err(std::io::Error::other)?;
        let scene_path = project
            .main_scene_path(path)
            .map_err(std::io::Error::other)?;
        let scene = foreplay_ir::IrScene::from_fscn_str(&fs::read_to_string(&scene_path)?)
            .map_err(|error| {
                std::io::Error::other(format!("Invalid Foreplay project scene: {error:?}"))
            })?;
        let mut app =
            ForeplayEditorApp::from_scene(scene, Some(scene_path.to_string_lossy().into_owned()));
        app.project_settings_state.app_name = project.name;
        app.project_settings_state.main_scene_path = project.main_scene;
        app.project_settings_state.physics_ticks_per_sec = project.physics_ticks_per_second;
        app.project_settings_state.window_width = project.window_width;
        app.project_settings_state.window_height = project.window_height;
        app
    } else if let Some(path) = inputs.clone().map(Path::new).find(|path| {
        path.extension()
            .is_some_and(|extension| extension == "fscn")
    }) {
        let path = path.canonicalize()?;
        let scene = foreplay_ir::IrScene::from_fscn_str(&fs::read_to_string(&path)?)
            .map_err(|error| std::io::Error::other(format!("Invalid Foreplay scene: {error:?}")))?;
        let mut app =
            ForeplayEditorApp::from_scene(scene, Some(path.to_string_lossy().into_owned()));
        app.focus_first_sandbox_person();
        app
    } else if fresh_sandbox && persona_studio.is_some() {
        ForeplayEditorApp::from_scene(IrScene::new("Persona Studio"), None)
    } else {
        let mut app = ForeplayEditorApp::new("ForeplayParkDemo");
        app.populate_starter_scene();
        // Preserve direct scene opening from Finder, desktop file associations and CLI.
        for arg in inputs {
            if let Ok(contents) = fs::read_to_string(arg) {
                if arg.ends_with(".tscn")
                    && let Ok(scene) = foreplay_porthost::parse_tscn_to_ir(&contents)
                {
                    app.session.tree.active_scene = scene;
                }
            }
        }
        app
    };

    if launch_gui {
        if fresh_sandbox {
            app.view_mode_3d = ViewMode3D::LitPbrAgx;
            app.worldcraft.symbolic = false;
            app.worldcraft.lenses.nav_flow_lanes = false;
            app.selected_node = None;
        }
        let starter = env::var("FOREPLAY_PERSONA_CHARACTER")
            .ok()
            .filter(|path| !path.trim().is_empty())
            .or_else(|| {
                let starter =
                    persona_entry::embedded_starter(executable.as_deref()?, persona_entry)?;
                Some(starter.to_string_lossy().into_owned())
            });
        app.set_sandbox_person_source(starter.unwrap_or_default());
        if let Some(folder) = env::var_os("FOREPLAY_PERSONA_LIBRARY") {
            app.set_sandbox_character_library(folder.into());
        }
        if persona_studio.is_some() && !flora_workspace {
            app.worldcraft.origin_axes = false;
            app.worldcraft.character_studio_lighting = true;
            if fresh_sandbox {
                app.worldcraft.outliner_open = false;
                app.start_sandbox_character_workspace();
            } else {
                app.focus_first_sandbox_person();
            }
        }
        let configured_port = |name, default| {
            env::var(name)
                .ok()
                .and_then(|value| value.parse::<u16>().ok())
                .filter(|&port| port != 0)
                .unwrap_or(default)
        };
        app.set_sandbox_persona_ports(
            configured_port(
                "FOREPLAY_PERSONA_OSC_PORT",
                foreplay_editor::persona_live_protocol::OSC_PORT,
            ),
            configured_port(
                "FOREPLAY_PERSONA_MCP_PORT",
                foreplay_editor::persona_live_protocol::COMMAND_PORT,
            ),
        );
        if persona_entry || env::var("FOREPLAY_PERSONA_LIVE").as_deref() == Ok("1") {
            app.enable_sandbox_live_controls();
        }
        let icon = Arc::new(build_studio_icon_rgba64());
        let window_title = if persona_studio.is_some() && !flora_workspace {
            "Persona Studio"
        } else if fresh_sandbox {
            "Foreplay Sandbox"
        } else {
            "Foreplay Game Engine — v1.1.0 (Studio Obsidian & Chroma Pro IDE)"
        };
        println!(
            "Launching {window_title} ({}/{})...",
            env::consts::OS,
            env::consts::ARCH
        );
        let mut native_options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_app_id(if flora_workspace {
                    "dev.sexos.foreplay.flora"
                } else {
                    persona_studio.as_deref().unwrap_or("dev.sexos.foreplay")
                })
                .with_inner_size([1440.0, 900.0])
                .with_min_inner_size([960.0, 600.0])
                .with_icon(icon)
                .with_title(window_title),
            ..Default::default()
        };
        // Wave F G3g: hand the editor's own wgpu instance/adapter/device/queue to eframe through
        // its public `WgpuSetup::Existing` (no second device). The stock host's egui-wgpu
        // renderer then shares the wgpu device that owns the Tessera VisBuf bridge texture, so
        // the viewport can present it zero-copy (`install_tessera_egui_wgpu_host` below).
        // Without this eframe creates a second device and Tessera only has the CPU copy route.
        if let Some(wgpu_config) = app.render_device.as_ref().and_then(
            foreplay_editor::tessera_eframe_host::existing_device_wgpu_configuration,
        ) {
            native_options.wgpu_options = wgpu_config;
        }

        eframe::run_native(
            window_title,
            native_options,
            Box::new(move |cc| {
                foreplay_editor::worldcraft::install_icons(&cc.egui_ctx);
                // The eframe render state now uses the editor's device when the handoff above
                // succeeded; install it so draw_tessera_visbuf_viewport registers the bridge
                // texture view and skips the CPU presentation copy. On a device mismatch the
                // install fails and the labelled CPU presentation path remains active.
                if let Some(render_state) = cc.wgpu_render_state.as_ref() {
                    match app.install_tessera_egui_wgpu_host(render_state) {
                        Ok(()) => eprintln!(
                            "Tessera zero-copy present: stock eframe host shares the editor wgpu device"
                        ),
                        Err(error) => eprintln!(
                            "Tessera zero-copy present unavailable ({error}); CPU presentation copy stays active"
                        ),
                    }
                }
                if fresh_sandbox || flora_workspace {
                    foreplay_editor::tabs::viewport_3d::configure_flora_workspace_preview(
                        &cc.egui_ctx,
                        &app,
                    );
                }
                Ok(Box::new(app))
            }),
        )?;
    } else {
        println!("Foreplay Game Engine Editor v1.1.0 (Headless Smoke Verification)");
        println!(
            "Project: '{}' | Nodes: {}",
            app.session.tree.active_scene.name,
            app.session.tree.active_scene.nodes.len()
        );
        println!("Active Theme: {:?}", app.theme_preset);

        // Select each shell explicitly. The Worldcraft default would otherwise
        // render the same viewport for every Studio tab in this smoke pass.
        use foreplay_editor::worldcraft::{StudioTrayTab, WorkspaceShell, WorldcraftMode};
        app.worldcraft.shell = WorkspaceShell::Worldcraft;
        for symbolic in [true, false] {
            app.worldcraft.symbolic = symbolic;
            for mode in WorldcraftMode::ALL {
                app.worldcraft.mode = mode;
                assert!(!app.run_headless_frame([960.0, 600.0]).shapes.is_empty());
            }
            for tab in StudioTrayTab::ALL {
                app.worldcraft.active_tray = Some(tab);
                assert!(!app.run_headless_frame([1440.0, 900.0]).shapes.is_empty());
            }
            app.worldcraft.active_tray = None;
            println!(
                "  ✓ Worldcraft modes and drawers in {}",
                if symbolic {
                    "symbols"
                } else {
                    "expanded labels"
                }
            );
        }
        app.worldcraft.shell = WorkspaceShell::StudioObsidian;
        // 1. Verify all 8 workspaces
        println!(
            "\n[1/3] Verifying 8 IDE Workspaces (3D, 2D, Model, Script, Three.js, Atlas, Port Diff, AssetLib):"
        );
        let workspaces = [
            EditorWorkspace::Workspace3D,
            EditorWorkspace::Workspace2D,
            EditorWorkspace::ModelPolyamour,
            EditorWorkspace::Script,
            EditorWorkspace::ThreeJsWeb,
            EditorWorkspace::AtlasGraph,
            EditorWorkspace::PortDiff,
            EditorWorkspace::AssetLib,
        ];

        for ws in workspaces {
            app.set_workspace(ws);
            let mut output = app.run_headless_frame([1280.0, 720.0]);
            let shapes_count = output.shapes.len();
            assert!(
                shapes_count > 0,
                "Workspace {ws:?} produced 0 shapes in headless frame"
            );
            println!("  ✓ Workspace {ws:?}: {shapes_count} clipped paint shapes rendered cleanly");
            output.textures_delta.clear();
        }

        // 2. Verify all 7 bottom panel tabs
        println!("\n[2/3] Verifying Bottom Panel Docks:");
        let bottom_tabs = [
            BottomPanelTab::Output,
            BottomPanelTab::Debugger,
            BottomPanelTab::AudioMixer,
            BottomPanelTab::Animation,
            BottomPanelTab::ShaderEditor,
            BottomPanelTab::TileMap,
            BottomPanelTab::AiHarness,
        ];

        for tab in bottom_tabs {
            app.bottom_panel_state.is_expanded = true;
            app.bottom_panel_state.active_tab = tab;
            let mut output = app.run_headless_frame([1280.0, 720.0]);
            let shapes_count = output.shapes.len();
            assert!(
                shapes_count > 0,
                "Bottom tab {tab:?} produced 0 shapes in headless frame"
            );
            println!(
                "  ✓ Bottom Dock {tab:?}: {shapes_count} clipped paint shapes rendered cleanly"
            );
            output.textures_delta.clear();
        }

        // 3. Verify all 5 active modals
        println!("\n[3/3] Verifying Modal Dialogs:");
        let modals = [
            ActiveModal::ProjectManager,
            ActiveModal::ProjectSettings,
            ActiveModal::ExportProject,
            ActiveModal::CommandPalette,
            ActiveModal::CreateNodeDialog,
        ];

        for modal in modals {
            app.active_modal = Some(modal);
            let mut output = app.run_headless_frame([1280.0, 720.0]);
            let shapes_count = output.shapes.len();
            assert!(
                shapes_count > 0,
                "Modal {modal:?} produced 0 shapes in headless frame"
            );
            println!("  ✓ Modal {modal:?}: {shapes_count} clipped paint shapes rendered cleanly");
            output.textures_delta.clear();
        }

        app.active_modal = None;
        println!(
            "\nHeadless smoke verification: 100% PASS across all 8 IDE workspaces, 7 bottom docks, and 5 modals."
        );
    }

    Ok(())
}

#[cfg(test)]
mod strand_budget_flag_tests {
    use super::extract_strand_budget_flag;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn strand_budget_flag_is_consumed_and_parsed() {
        let mut parsed = args(&[
            "foreplay-editor",
            "--persona-source",
            "Tina.persona.json",
            "out.png",
            "front",
            "head",
            "--strand-budget",
            "68005",
        ]);
        assert_eq!(
            extract_strand_budget_flag(&mut parsed).unwrap(),
            Some(68_005)
        );
        assert_eq!(parsed.len(), 6);
        assert_eq!(&parsed[1..3], ["--persona-source", "Tina.persona.json"]);
        assert!(!parsed.iter().any(|arg| arg == "--strand-budget"));
    }

    #[test]
    fn strand_budget_absent_keeps_the_studio_default() {
        let mut parsed = args(&["foreplay-editor", "--persona-source", "Tina.persona.json"]);
        assert_eq!(extract_strand_budget_flag(&mut parsed).unwrap(), None);
        assert_eq!(parsed.len(), 3);
    }

    #[test]
    fn strand_budget_zero_is_the_groomless_reference() {
        let mut parsed = args(&[
            "foreplay-editor",
            "--persona-source",
            "Tina.persona.json",
            "out.png",
            "--strand-budget",
            "0",
        ]);
        assert_eq!(extract_strand_budget_flag(&mut parsed).unwrap(), Some(0));
        assert_eq!(parsed.len(), 4);
    }

    #[test]
    fn strand_budget_rejects_missing_or_invalid_values() {
        let mut missing = args(&[
            "foreplay-editor",
            "--persona-source",
            "a",
            "--strand-budget",
        ]);
        assert!(extract_strand_budget_flag(&mut missing).is_err());
        let mut invalid = args(&[
            "foreplay-editor",
            "--persona-source",
            "a",
            "--strand-budget",
            "lots",
        ]);
        assert!(extract_strand_budget_flag(&mut invalid).is_err());
        let mut negative = args(&[
            "foreplay-editor",
            "--persona-source",
            "a",
            "--strand-budget",
            "-1",
        ]);
        assert!(extract_strand_budget_flag(&mut negative).is_err());
    }
}

#[cfg(test)]
mod hair_self_shadow_flag_tests {
    use super::extract_presence_flag;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn hair_self_shadow_flag_is_valueless_and_consumed() {
        let mut parsed = args(&[
            "foreplay-editor",
            "--persona-source",
            "Tina.persona.json",
            "out.png",
            "--hair-self-shadow",
        ]);
        assert!(extract_presence_flag(&mut parsed, "--hair-self-shadow"));
        assert_eq!(parsed.len(), 4);
        assert!(!parsed.iter().any(|arg| arg == "--hair-self-shadow"));
        assert!(!extract_presence_flag(&mut parsed, "--hair-self-shadow"));
    }

    #[test]
    fn h06_self_shadow_stays_opt_in_by_default() {
        // Round 23 decision: H06 is not the default (brightness/cost); the
        // presence flag must be off unless explicitly asked, and the default
        // look carries no shadow overrides.
        let mut parsed = args(&[
            "foreplay-editor",
            "--persona-source",
            "Tina.persona.json",
            "out.png",
        ]);
        assert!(!extract_presence_flag(&mut parsed, "--hair-self-shadow"));
        let look = foreplay_editor::persona_studio::PersonaSourceHairLook::default();
        assert_eq!(look.shadow_strength, None);
        assert_eq!(look.shadow_fill, None);
        assert_eq!(look.shadow_fill_chroma, None);
        assert_eq!(look.shadow_normalize, None);
    }
}

#[cfg(test)]
mod hair_look_flag_tests {
    use super::{extract_value_flag, parse_hair_look};

    #[test]
    fn hair_look_parses_all_six_fields_and_rejects_unknown_keys() {
        let look = parse_hair_look(
            "melanin=0.7,redness=0.12,rough_long=0.4,rough_az=0.55,tilt=0.1,gain=0.5",
        )
        .unwrap();
        assert_eq!(look.melanin, Some(0.7));
        assert_eq!(look.pheomelanin_redness, Some(0.12));
        assert_eq!(look.roughness_longitudinal, Some(0.4));
        assert_eq!(look.roughness_azimuthal, Some(0.55));
        assert_eq!(look.cuticle_tilt_rad, Some(0.1));
        assert_eq!(look.dual_lobe_gain, Some(0.5));
        assert_eq!(
            parse_hair_look("dual=1.5").unwrap().dual_scatter_scale,
            Some(1.5)
        );
        let shadow = parse_hair_look("shadow_strength=0.5,shadow_fill=3.0").unwrap();
        assert_eq!(shadow.shadow_strength, Some(0.5));
        assert_eq!(shadow.shadow_fill, Some(3.0));
        assert_eq!(
            parse_hair_look("shadow_chroma=0.5")
                .unwrap()
                .shadow_fill_chroma,
            Some(0.5)
        );
        assert_eq!(
            parse_hair_look("subdiv=1").unwrap().hero_subdivisions,
            Some(1)
        );
        assert!(parse_hair_look("subdiv=0").is_err());
        assert!(parse_hair_look("subdiv=5").is_err());
        let tinted = parse_hair_look("tint=1/0.85/0.72").unwrap();
        assert_eq!(tinted.tint_rgb, Some([1.0, 0.85, 0.72]));
        assert!(parse_hair_look("tint=1/0.85").is_err());
        assert!(parse_hair_look("tint=1/NaN/0.72").is_err());
        assert!(parse_hair_look("tint=1/-0.2/0.72").is_err());
        assert!(parse_hair_look("nope=1").is_err());
        assert!(parse_hair_look("melanin=NaN").is_err());
        let mut parsed = ["foreplay-editor", "--hair-look", "gain=0.5"]
            .iter()
            .map(|item| (*item).to_string())
            .collect::<Vec<_>>();
        assert_eq!(
            extract_value_flag(&mut parsed, "--hair-look")
                .unwrap()
                .as_deref(),
            Some("gain=0.5")
        );
        assert_eq!(parsed.len(), 1);
    }
}

#[cfg(test)]
mod hair_legacy_look_tests {
    use super::{hair_legacy_look, hair_round12_look, hair_round14_look};

    #[test]
    fn legacy_hair_look_restores_the_round10_fields() {
        let look = hair_legacy_look();
        assert_eq!(look.melanin, Some(0.83));
        assert_eq!(look.pheomelanin_redness, Some(0.24));
        assert_eq!(look.roughness_longitudinal, Some(0.22));
        assert_eq!(look.roughness_azimuthal, Some(0.34));
        assert_eq!(look.cuticle_tilt_rad, Some(0.058));
        assert_eq!(look.dual_lobe_gain, Some(1.15));
    }

    #[test]
    fn round14_look_restores_pre_dual_scatter_default_fields() {
        let look = hair_round14_look();
        assert_eq!(look.melanin, Some(0.83));
        assert_eq!(look.pheomelanin_redness, Some(0.60));
        assert_eq!(look.roughness_longitudinal, Some(0.55));
        assert_eq!(look.roughness_azimuthal, Some(0.75));
        assert_eq!(look.tint_rgb, Some([1.0, 0.85, 0.72]));
        assert_eq!(look.dual_scatter_scale, Some(1.0));
    }

    #[test]
    fn round12_look_restores_previous_default_fields() {
        let look = hair_round12_look();
        assert_eq!(look.melanin, Some(0.83));
        assert_eq!(look.pheomelanin_redness, Some(0.24));
        assert_eq!(look.roughness_longitudinal, Some(0.55));
        assert_eq!(look.roughness_azimuthal, Some(0.75));
        assert_eq!(look.cuticle_tilt_rad, Some(0.058));
        assert_eq!(look.dual_lobe_gain, Some(1.15));
        assert_eq!(look.tint_rgb, Some([1.0, 1.0, 1.0]));
    }
}
