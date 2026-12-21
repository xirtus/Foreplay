// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless Studio MHR preview artifact for the revisioned Super Persona
//! body controls.
//!
//! Usage:
//! `cargo run -p foreplay-editor --example super_persona_preview -- \
//!    <project.json|project-dir> "<MHR Full Body Starter.glb>" <output-dir> \
//!    [--set <control-id>=<value>] [--size 768] [--skin] [--skin-size 512] \
//!    [--humanoit-macro] [--rig <rig.npz>] [--lod1 <lod1.npz>] \
//!    [--set-humanoit-macro '<macro-json>']`
//!
//! The example opens the saved project through the editor-owned
//! `SuperPersonaSession`, optionally commits one canonical body-control
//! revision (`--set`, through `SuperPersonaProgram::apply`), loads the local
//! MHR starter GLB read-only and evaluates the project's current body
//! controls against its 19,455 rest-pose vertices.
//!
//! Outputs (all in the explicit `<output-dir>`):
//! * `preview.png`           — headless wgpu render of the deformed MHR mesh
//! * `preview-neutral.png`   — the same base with default body controls
//! * `preview.obj`           — evaluated triangle mesh (vertices + faces)
//! * `preview.json`          — revision, moved-vertex / max-displacement summary
//! * with `--skin`: `skin-albedo.png`, `skin-normal.png`, `skin-srmf.png` —
//!   the deterministic `foreplay-persona::skin_synthesis` tile that the
//!   textured render used (no external images)
//! * with `--humanoit-macro`: evaluates the persisted 29-control
//!   `humanoit_macro` state through the native MHR v1.2.2 static evaluator
//!   (`MhrStaticModel`), maps its 18,439 LOD1 vertices into the 19,455 Studio
//!   GLB order and renders through the same clay/skin renderer. The local
//!   official NPZ paths come from `--rig`/`--lod1` or
//!   `FOREPLAY_MHR_RIG_NPZ`/`FOREPLAY_MHR_LOD1_NPZ`; the assets are never
//!   shipped.
//!
//! The preview is derived: it is never written into the project JSON or its
//! revision ledger, and the base GLB is never modified. A missing project
//! path is created as a fresh authored project; `--set` is the only flag that
//! commits a revision and writes the project file.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use foreplay_editor::super_persona_preview::{
    MHR_LOD1_NPZ_ENV, MHR_RIG_NPZ_ENV, PREVIEW_RENDER_SIZE, PreviewLook, SKIN_PREVIEW_TEXTURE_SIZE,
    SKIN_PREVIEW_UV_TILE_REPEAT, evaluate_humanoit_macro_preview, mhr_static_env_paths,
    render_macro_preview_rgba_look, render_preview_rgba_look, skin_preview_textures,
    write_macro_preview_obj, write_preview_obj, write_preview_png,
};
use foreplay_editor::super_persona_session::{PreviewGeometrySource, SuperPersonaSession};
use foreplay_persona::body_controls::{BodyControlId, BodyControlState};
use foreplay_persona::humanoit_macro::HumanoitMacroState;
use super_persona::SuperPersonaProgram;

const USAGE: &str = "\
usage: super_persona_preview <project.json|project-dir> <MHR Full Body Starter.glb> <output-dir> \
[--set <control-id>=<value>] [--size <px>] [--skin] [--skin-size <px>] \
[--humanoit-macro] [--rig <rig.npz>] [--lod1 <lod1.npz>] \
[--set-humanoit-macro '<macro-json>']

  The project is created when the path does not exist. --set commits one
  canonical SetBodyControls revision (and saves the project); without it the
  project is only read. The MHR GLB is always read-only.
  --skin renders the procedural foreplay-persona skin look (albedo + normal +
  SRMF from skin_synthesis mapped through the MHR TEXCOORD_0 atlas, 16x
  repeat) and writes the generated maps; without it the round-5 clay look is
  used. --skin-size selects the generated tile edge (64..=1024, default 512).
  --humanoit-macro renders the persisted humanoit_macro state through the
  official MHR v1.2.2 static evaluator instead of body_controls; the NPZ paths
  come from --rig/--lod1 or FOREPLAY_MHR_RIG_NPZ/FOREPLAY_MHR_LOD1_NPZ (not
  shipped). --set-humanoit-macro commits a canonical SetHumanoitMacro revision
  from a JSON object such as '{\"schema\":\"foreplay.persona.humanoit-body-macro/1\",\"values\":{\"frame\":50}}'.";

struct Args {
    project: PathBuf,
    base: PathBuf,
    output: PathBuf,
    set: Option<(String, f32)>,
    size: u32,
    skin: bool,
    skin_size: u32,
    humanoit_macro: bool,
    rig: Option<PathBuf>,
    lod1: Option<PathBuf>,
    set_humanoit_macro: Option<String>,
}

fn parse_args() -> Result<Option<Args>, String> {
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut positional = Vec::new();
    let mut set = None;
    let mut size = PREVIEW_RENDER_SIZE;
    let mut skin = false;
    let mut skin_size = SKIN_PREVIEW_TEXTURE_SIZE;
    let mut humanoit_macro = false;
    let mut rig = None;
    let mut lod1 = None;
    let mut set_humanoit_macro = None;
    let mut index = 0usize;
    while index < argv.len() {
        match argv[index].as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "--set" => {
                index += 1;
                let spec = argv
                    .get(index)
                    .ok_or_else(|| "--set needs <control-id>=<value>".to_string())?;
                let (id, value) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("--set value '{spec}' is not <control-id>=<value>"))?;
                let id = id.trim();
                if id.is_empty() {
                    return Err("--set control id is empty".to_string());
                }
                let value: f32 = value
                    .trim()
                    .parse()
                    .map_err(|error| format!("--set value '{}': {error}", value.trim()))?;
                set = Some((id.to_string(), value));
            }
            "--size" => {
                index += 1;
                size = argv
                    .get(index)
                    .ok_or_else(|| "--size needs a pixel count".to_string())?
                    .parse()
                    .map_err(|error| format!("--size: {error}"))?;
                if size == 0 || size > 2048 {
                    return Err(format!("--size {size} is outside 1..=2048"));
                }
            }
            "--skin" => skin = true,
            "--skin-size" => {
                index += 1;
                skin_size = argv
                    .get(index)
                    .ok_or_else(|| "--skin-size needs a pixel count".to_string())?
                    .parse()
                    .map_err(|error| format!("--skin-size: {error}"))?;
                if !(64..=1024).contains(&skin_size) {
                    return Err(format!("--skin-size {skin_size} is outside 64..=1024"));
                }
            }
            "--humanoit-macro" => humanoit_macro = true,
            "--rig" => {
                index += 1;
                rig =
                    Some(PathBuf::from(argv.get(index).ok_or_else(|| {
                        "--rig needs a path to rig.npz".to_string()
                    })?));
            }
            "--lod1" => {
                index += 1;
                lod1 =
                    Some(PathBuf::from(argv.get(index).ok_or_else(|| {
                        "--lod1 needs a path to lod1.npz".to_string()
                    })?));
            }
            "--set-humanoit-macro" => {
                index += 1;
                set_humanoit_macro = Some(
                    argv.get(index)
                        .ok_or_else(|| "--set-humanoit-macro needs a JSON object".to_string())?
                        .clone(),
                );
            }
            argument if argument.starts_with("--") => {
                return Err(format!("unknown flag '{argument}'\n{USAGE}"));
            }
            argument => positional.push(argument.to_string()),
        }
        index += 1;
    }
    if positional.len() != 3 {
        return Err(format!("expected 3 positional arguments\n{USAGE}"));
    }
    Ok(Some(Args {
        project: PathBuf::from(&positional[0]),
        base: PathBuf::from(&positional[1]),
        output: PathBuf::from(&positional[2]),
        set,
        size,
        skin,
        skin_size,
        humanoit_macro,
        rig,
        lod1,
        set_humanoit_macro,
    }))
}

fn write_skin_maps(output: &Path, skin_size: u32) -> Result<serde_json::Value, String> {
    let textures = skin_preview_textures(skin_size)?;
    let albedo_png = output.join("skin-albedo.png");
    let normal_png = output.join("skin-normal.png");
    let srmf_png = output.join("skin-srmf.png");
    write_preview_png(
        &albedo_png,
        &textures.albedo_rgba,
        textures.size,
        textures.size,
    )?;
    write_preview_png(
        &normal_png,
        &textures.normal_rgba,
        textures.size,
        textures.size,
    )?;
    write_preview_png(&srmf_png, &textures.srmf_rgba, textures.size, textures.size)?;
    Ok(serde_json::json!({
        "synthesizer": "foreplay-persona::skin_synthesis (PersonaSkinSurfaceSpec, region Body)",
        "size_px": textures.size,
        "seed": textures.seed,
        "pore_grid": textures.pore_grid,
        "surface_digest_sha256": textures.surface_digest_sha256,
        "albedo_rgba_encoding": "sRGB RGBA8 from PersonaSkinAlbedoSwatch + melanin/flush/cavity masks",
        "normal_rgba_encoding": "linear RGBA8 OpenGL/glTF tangent space (+Y up), z in B",
        "srmf_rgba_encoding": "linear RGBA8: R specular, G roughness, B microcavity, A flush",
        "uv_mapping": format!(
            "MHR TEXCOORD_0 * {SKIN_PREVIEW_UV_TILE_REPEAT} on the Repeat sampler \
             (procedural tile over the authored UV atlas, not an authored atlas)"
        ),
        "albedo_png": albedo_png.display().to_string(),
        "normal_png": normal_png.display().to_string(),
        "srmf_png": srmf_png.display().to_string(),
    }))
}

fn run(args: Args) -> Result<(), String> {
    if !args.project.exists() {
        let program = SuperPersonaProgram::new_project("Super Persona MHR Preview Demo")
            .map_err(|error| error.to_string())?;
        program
            .save(&args.project)
            .map_err(|error| format!("create {}: {error}", args.project.display()))?;
        println!("created project {}", args.project.display());
    }
    let mut session = SuperPersonaSession::open(&args.project)?;
    if let Some((id, value)) = &args.set {
        let control: BodyControlId = id
            .parse()
            .map_err(|error| format!("--set control id '{id}': {error}"))?;
        let receipt =
            session.apply_body_control(control, *value, Some("super-persona-preview-example"))?;
        session.save()?;
        println!(
            "committed revision {} (from {}) via SetBodyControls; receipt {}",
            receipt.new_revision, receipt.previous_revision, receipt.evidence_id
        );
    }

    if let Some(json) = &args.set_humanoit_macro {
        let receipt = session.set_humanoit_macro_json(json)?;
        session.save()?;
        println!(
            "committed revision {} (from {}) via SetHumanoitMacro; receipt {}",
            receipt.new_revision, receipt.previous_revision, receipt.evidence_id
        );
    }

    session.load_preview_base(&args.base)?;

    if args.humanoit_macro {
        let (rig, lod1) = match (args.rig.as_ref(), args.lod1.as_ref()) {
            (Some(rig), Some(lod1)) => (rig.clone(), lod1.clone()),
            _ => mhr_static_env_paths().ok_or_else(|| {
                format!(
                    "--humanoit-macro needs the official MHR v1.2.2 NPZ files: set {} and {} \
                     (or pass --rig <rig.npz> --lod1 <lod1.npz>)",
                    MHR_RIG_NPZ_ENV, MHR_LOD1_NPZ_ENV
                )
            })?,
        };
        session.load_mhr_static_model(&rig, &lod1)?;
        session.set_preview_geometry_source(PreviewGeometrySource::HumanoitMacro)?;
        let base = session
            .preview_base()
            .ok_or_else(|| "preview base was not loaded".to_string())?;
        let model = session
            .mhr_static_model()
            .ok_or_else(|| "MHR static model was not loaded".to_string())?;
        let preview = session
            .macro_preview()
            .cloned()
            .ok_or_else(|| "no Humanoit macro preview frame".to_string())?;
        let neutral = evaluate_humanoit_macro_preview(
            base,
            model,
            &HumanoitMacroState::default(),
            preview.revision,
        )?;
        let look = if args.skin {
            PreviewLook::Skin
        } else {
            PreviewLook::Clay
        };
        println!(
            "base: {} ({} bytes, mesh '{}', {} verts, {} tris)",
            base.source_path().display(),
            base.source_bytes(),
            base.mesh_name(),
            base.vertex_count(),
            base.triangle_count()
        );
        println!(
            "Humanoit macro preview: revision {} · {} macro overrides · {} moved ({:.1}%) vs starter rest · max {:.3} mm · LOD1 {} → GLB {} order · map err {:.2e} m",
            preview.revision,
            preview.override_count,
            preview.moved_vertices,
            preview.moved_fraction() * 100.0,
            preview.max_displacement_mm(),
            preview.lod1_vertex_count,
            preview.vertices.len(),
            preview.mapping_max_error_m,
        );
        fs::create_dir_all(&args.output)
            .map_err(|error| format!("create {}: {error}", args.output.display()))?;
        let deformed_png = args.output.join("preview.png");
        let neutral_png = args.output.join("preview-neutral.png");
        let obj_path = args.output.join("preview.obj");
        let json_path = args.output.join("preview.json");
        if args.skin && !base.has_uvs() {
            return Err(
                "--skin needs TEXCOORD_0 UVs on the MHR preview base; omit --skin for the clay look"
                    .to_string(),
            );
        }
        let deformed_rgba = render_macro_preview_rgba_look(
            base,
            &preview,
            args.size,
            args.size,
            look,
            args.skin_size,
        )?;
        write_preview_png(&deformed_png, &deformed_rgba, args.size, args.size)?;
        let neutral_rgba = render_macro_preview_rgba_look(
            base,
            &neutral,
            args.size,
            args.size,
            look,
            args.skin_size,
        )?;
        write_preview_png(&neutral_png, &neutral_rgba, args.size, args.size)?;
        let changed_pixels = neutral_rgba
            .chunks_exact(4)
            .zip(deformed_rgba.chunks_exact(4))
            .filter(|(neutral, deformed)| neutral != deformed)
            .count();
        write_macro_preview_obj(base, &preview, &obj_path)?;
        let skin_maps = if args.skin {
            write_skin_maps(&args.output, args.skin_size)?
        } else {
            serde_json::Value::Null
        };
        let report = serde_json::json!({
            "schema": "foreplay.super-persona.mhr-preview/1",
            "derived": true,
            "note": "Derived editor preview; not authored Super Persona state. The base GLB and NPZ files are read-only.",
            "project": args.project.display().to_string(),
            "title": session.title(),
            "revision": preview.revision,
            "geometry_source": "humanoit_macro",
            "look": look.label(),
            "base": {
                "path": base.source_path().display().to_string(),
                "mesh_name": base.mesh_name(),
                "bytes": base.source_bytes(),
                "vertices": base.vertex_count(),
                "triangles": base.triangle_count(),
                "texcoord0_vertices": base.uvs().len(),
            },
            "preview": {
                "vertices": preview.vertices.len(),
                "triangles": preview.triangle_count,
                "moved_vertices": preview.moved_vertices,
                "moved_fraction": preview.moved_fraction(),
                "max_displacement_m": preview.max_displacement_m,
                "max_displacement_mm": preview.max_displacement_mm(),
                "override_count": preview.override_count,
                "lod1_vertex_count": preview.lod1_vertex_count,
                "uv_split_extra_vertices": preview.uv_split_extra_vertices,
                "mapping_max_error_m": preview.mapping_max_error_m,
                "bounds_min_m": preview.bounds_min.to_array(),
                "bounds_max_m": preview.bounds_max.to_array(),
            },
            "humanoit_macro": {
                "state_source": "program.humanoit_macro persisted snapshot",
                "evaluator": "foreplay_persona::mhr_static::MhrStaticModel::evaluate_mapping (same as CharacterDocument::evaluate_humanoit_macro)",
                "rig_npz": model.rig_npz().display().to_string(),
                "lod1_npz": model.lod1_npz().display().to_string(),
                "glb_order_map_max_position_error_m": model.glb_map().max_position_error_m(),
                "glb_order_map_neighbor_fallbacks": model.glb_map().neighbor_fallback_vertices(),
                "glb_order_map_method": "GLB vertex order -> official LOD1 order by rest positions (1e-5 m keys + neighbour fallback), validated against official triangle_indices; the official NPZ uv_split/texcoord order is not the starter GLB vertex order",
            },
            "neutral": {
                "state": "HumanoitMacroState::default()",
                "moved_vertices": neutral.moved_vertices,
                "max_displacement_m": neutral.max_displacement_m,
            },
            "render": {
                "size_px": args.size,
                "changed_pixels_vs_neutral": changed_pixels,
                "deformed_png": deformed_png.display().to_string(),
                "neutral_png": neutral_png.display().to_string(),
                "obj": obj_path.display().to_string(),
                "skin_maps": skin_maps,
            },
        });
        fs::write(
            &json_path,
            serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?,
        )
        .map_err(|error| format!("write {}: {error}", json_path.display()))?;
        println!(
            "rendered {}x{} with {} look ({} pixels differ from neutral); wrote {} {} {} {}",
            args.size,
            args.size,
            look.label(),
            changed_pixels,
            deformed_png.display(),
            neutral_png.display(),
            obj_path.display(),
            json_path.display()
        );
        return Ok(());
    }

    let base = session
        .preview_base()
        .ok_or_else(|| "preview base was not loaded".to_string())?;
    let preview = session
        .preview()
        .cloned()
        .ok_or_else(|| "no derived preview frame (open a project first)".to_string())?;
    println!(
        "base: {} ({} bytes, mesh '{}', {} verts, {} tris)",
        base.source_path().display(),
        base.source_bytes(),
        base.mesh_name(),
        base.vertex_count(),
        base.triangle_count()
    );
    println!(
        "derived preview: revision {} · {} moved ({:.1}%) · max {:.3} mm · {} overrides · bounds {:?}..{:?}",
        preview.revision,
        preview.moved_vertices,
        preview.moved_fraction() * 100.0,
        preview.max_displacement_mm(),
        preview.override_count,
        preview.bounds_min.to_array(),
        preview.bounds_max.to_array(),
    );

    let neutral_state = BodyControlState::default();
    let neutral = base.evaluate_preview(&neutral_state, preview.revision)?;

    fs::create_dir_all(&args.output)
        .map_err(|error| format!("create {}: {error}", args.output.display()))?;
    let deformed_png = args.output.join("preview.png");
    let neutral_png = args.output.join("preview-neutral.png");
    let obj_path = args.output.join("preview.obj");
    let json_path = args.output.join("preview.json");

    let look = if args.skin {
        PreviewLook::Skin
    } else {
        PreviewLook::Clay
    };
    if args.skin && !base.has_uvs() {
        return Err(
            "--skin needs TEXCOORD_0 UVs on the MHR preview base; omit --skin for the clay look"
                .to_string(),
        );
    }
    let deformed_rgba =
        render_preview_rgba_look(base, &preview, args.size, args.size, look, args.skin_size)?;
    write_preview_png(&deformed_png, &deformed_rgba, args.size, args.size)?;
    let neutral_rgba =
        render_preview_rgba_look(base, &neutral, args.size, args.size, look, args.skin_size)?;
    write_preview_png(&neutral_png, &neutral_rgba, args.size, args.size)?;
    let changed_pixels = neutral_rgba
        .chunks_exact(4)
        .zip(deformed_rgba.chunks_exact(4))
        .filter(|(neutral, deformed)| neutral != deformed)
        .count();
    write_preview_obj(base, &preview, &obj_path)?;

    let skin_maps = if args.skin {
        write_skin_maps(&args.output, args.skin_size)?
    } else {
        serde_json::Value::Null
    };

    let report = serde_json::json!({
        "schema": "foreplay.super-persona.mhr-preview/1",
        "derived": true,
        "note": "Derived editor preview; not authored Super Persona state. The base GLB is read-only.",
        "project": args.project.display().to_string(),
        "title": session.title(),
        "revision": preview.revision,
        "look": look.label(),
        "base": {
            "path": base.source_path().display().to_string(),
            "mesh_name": base.mesh_name(),
            "bytes": base.source_bytes(),
            "reference_measurements": "BodyMeasurements::default()",
            "vertices": base.vertex_count(),
            "triangles": base.triangle_count(),
            "normal_accessor_vertices": base.normals().len(),
            "texcoord0_vertices": base.uvs().len(),
            "uv_bounds": base.uv_bounds().map(|(min, max)| serde_json::json!([min.to_array(), max.to_array()])),
        },
        "preview": {
            "vertices": preview.vertices.len(),
            "triangles": preview.triangle_count,
            "moved_vertices": preview.moved_vertices,
            "moved_fraction": preview.moved_fraction(),
            "max_displacement_m": preview.max_displacement_m,
            "max_displacement_mm": preview.max_displacement_mm(),
            "override_count": preview.override_count,
            "symmetry": format!("{:?}", preview.symmetry),
            "bounds_min_m": preview.bounds_min.to_array(),
            "bounds_max_m": preview.bounds_max.to_array(),
        },
        "neutral": {
            "moved_vertices": neutral.moved_vertices,
            "max_displacement_m": neutral.max_displacement_m,
        },
        "render": {
            "size_px": args.size,
            "changed_pixels_vs_neutral": changed_pixels,
            "deformed_png": deformed_png.display().to_string(),
            "neutral_png": neutral_png.display().to_string(),
            "obj": obj_path.display().to_string(),
            "skin_maps": skin_maps,
        },
    });
    fs::write(
        &json_path,
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("write {}: {error}", json_path.display()))?;

    println!(
        "rendered {}x{} with {} look ({} pixels differ from neutral); wrote {} {} {} {}",
        args.size,
        args.size,
        look.label(),
        changed_pixels,
        deformed_png.display(),
        neutral_png.display(),
        obj_path.display(),
        json_path.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    match parse_args() {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(args)) => match run(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("super_persona_preview: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("super_persona_preview: {error}");
            ExitCode::FAILURE
        }
    }
}
