//! Face refinement diagnostic for the MC Tina DNA face.
//!
//! This is a companion to `persona_mc_tina_clay` that leaves that large example
//! untouched while another worker may still be editing it. It reproduces the
//! verified UE-default-light `is_eye:true` parity tile (the "before" panel) and
//! adds isolated material-path refinements:
//!
//! 1. **skin optics** — the parity tile neutralised all skin optics for clay
//!    comparison (`scatter_radius_mm = 0.06`, zero hemoglobin/oil/pores) and
//!    used the constant clay SRMF `[112,184,255,0]`. This example renders a
//!    variant with the engine's authored-skin-class complexion
//!    (`scatter_radius_mm = 2.0`, hemoglobin flush 0.30, oil sheen 0.22,
//!    pore scale 1.0) and an SRMF scalar sampled from the authored
//!    `T_Body_SRMF` source pixels (R specular mean, G roughness mean; the
//!    head SRMF is synthesised at runtime and is not in the package, so this
//!    is an authored-skin scalar prior, not a face mask).
//! 2. **micro normal** — composes the authored `T_SkinMicro3_N` normal map at
//!    the authored head tiling 44, strength 0.7 (`MF_skin_microSkinDetails`,
//!    `Micro Skin Tiling = 44`, `Micro Skin Normal Strength = 0.7` in
//!    `docs/persona/mhpkg-material-contract.md` §2.3) into the 4K face normal.
//!    The mesh textures have one mip level in this renderer, so the 44x-tiled
//!    1024^2 map aliases at 1280; the recommended `after` composes a 64x64
//!    prefiltered copy (a hand-built mip level) and the raw map is kept as an
//!    aliasing ablation (`micro-normal-unfiltered`).
//! 3. **authored eye look** — passes `MhpkgLookSpec.eyes_settings` values
//!    (pupil dilation 0.955, limbal ring size 0.775, sclera tint, iris
//!    shadow detail) through the additive `PersonaEyeLookOverride` instead of
//!    the legacy diagnostic defaults (0.22 / 0.28 / 0.71,0.68,0.63 / 0.35).
//!    That ablation is rendered (`eye-look-full`, `eye-look-limbus`) but is
//!    **not** part of the recommended `after`: it enlarges the bright sclera
//!    area and turns the procedural pupil into a near-black disc, while the
//!    reference has visible amber iris. `after` keeps the verified parity
//!    eye pass unchanged.
//!
//! Round 9 (eye-highlight gate): `eye-tone`, `eye-lid` and `eye-refined`
//! isolate the procedural eye changes — measured eyelid-aperture calibration
//! (`print_eye_aperture_envelope`), iris radial rim darkening and reduced
//! collarette, authored limbal-ring size / shadow detail, darker sclera tint
//! and reduced corneal specular gain. The example writes the
//! `face-refinement-eye-highlight-*` boards and eye-band statistics. The face
//! `after`/`before` tiles include mip filtering that landed after Round 8, so
//! the old byte-identical-to-parity check now reports a small mip delta.
//!
//! All source assets live only under the ignored `port_mounts/` directory;
//! nothing here copies geometry or textures into the repository.
//!
//! Usage:
//!   cargo run --locked -p foreplay-render --example persona_face_refinement -- \
//!     [output-directory]

use std::{env, fs, io, path::PathBuf};

use bevy_math::{Vec2, Vec3};
use foreplay_persona::{
    MhpkgLookSpec, PersonaLodTier, SkinComplexionParams,
    dna_v28::{DnaV28Document, DnaV28Geometry, DnaV28MeshGeometry},
    dna_v28_eval::DnaV28Evaluator,
    dna_v28_skin::{DnaV28SkinnedGeometry, skin_dna_v28},
    face_library::mesh_normals,
};
use foreplay_render::{
    PersonaCharacterSubmesh, PersonaEyeIrisAuthored, PersonaEyeLookOverride,
    PersonaGpuFrameDispatch, PersonaMeshInput, PersonaStudioLightingOverride, WgpuRenderDevice,
};

const TILE: u32 = 640;
const RENDER_SIZE: u32 = 1280;
const CM_TO_M: f32 = 0.01;
const PORTRAIT_Y_OFFSET: f32 = 0.131;
const PORTRAIT_Z_OFFSET: f32 = 0.024;

/// The constant placeholder SRMF used by the verified parity tile.
const CLAY_SRMF: [u8; 4] = [112, 184, 255, 0];
/// White-albedo fallback, only used for submeshes without a texture.
const CLAY_ALBEDO: [u8; 4] = [156, 158, 162, 255];

/// Constant linear-RGB keratin tint for the opaque eyelash submesh. There is
/// no authored lash colour/opacity texture among the decoded sources, so the
/// lash mesh is shaded through the existing hair/eyelash path with no texture
/// bound (the dark tint is the only colour input).
const LASH_KERATIN_TINT: [f32; 4] = [0.060, 0.035, 0.022, 1.0];

/// Slightly darker keratin tint used only by the owned procedural strands
/// (keeps the Round-10 opaque-card diagnostic tile byte-identical).
const LASH_STRAND_TINT: [f32; 4] = [0.040, 0.023, 0.015, 1.0];

/// Fixed 1280-frame eye-band ROI used since Round 9 (kept for continuity).
const EYE_BAND_X0: u32 = 380;
const EYE_BAND_Y0: u32 = 490;
const EYE_BAND_X1: u32 = 900;
const EYE_BAND_Y1: u32 = 600;
/// Viewer-right (lit) eye pixels are at or right of this midline; viewer-left
/// (shadow) eye pixels are left of it. Both eyes are clear of the midline in
/// the 1280 parity frame (P1 measured lit x 723..803, shadow x 481..543).
const EYE_BAND_MIDLINE: u32 = 640;
/// Eye-band v2 reports 4-connected components of at least this many pixels;
/// smaller fragments still count in the side totals but are not listed.
const EYE_COMPONENT_MIN_PIXELS: usize = 8;
/// Height of the lit-eye lid-strip luma band above its top sclera-like row.
const EYE_LID_STRIP_ROWS: u32 = 6;

// Authored ranges (see docs/persona/mhpkg-material-contract.md §2.3):
const MICRO_NORMAL_TILING: f32 = 44.0;
const MICRO_NORMAL_STRENGTH: f32 = 0.7;
/// Round 16: same raw-composed 4K micro-normal path, higher strength to test
/// the HF gap (0.7 left the cheek/forehead HF at 2.60/4.38 vs UE 5.79/9.24).
const MICRO_NORMAL_STRENGTH_V16: f32 = 1.50;

#[derive(Clone, Default)]
struct SurfaceMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut args = env::args().skip(1);
    let output = args.next().map(PathBuf::from).unwrap_or_else(|| {
        workspace.join("port_mounts/persona-mc-tina-visual-board/face-refinement")
    });
    fs::create_dir_all(&output)?;

    let face_path = workspace.join("port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna");
    let albedo_path = workspace
        .join("port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-Head.png");
    let normal_path = workspace
        .join("port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-2__5a7ff111.png");
    let micro_normal_path = workspace.join(
        "port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-T_SkinMicro3_N.png",
    );
    let body_srmf_path = workspace
        .join("port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-T_Body_SRMF.png");
    let teeth_albedo_path = workspace.join(
        "port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-T_Gray_Teeth_D.png",
    );
    let look_path = workspace.join("port_mounts/persona-mc-tina-look.json");
    let ue_path =
        workspace.join("port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched.png");
    let reference_tile_path = workspace.join(
        "port_mounts/persona-mc-tina-visual-board/mc-tina-parity-persona-matched-light-eyes.png",
    );

    // ---------- geometry ----------
    let bytes = fs::read(&face_path)?;
    let document = DnaV28Document::parse(&bytes)
        .map_err(|error| io::Error::other(format!("{}: {error}", face_path.display())))?;
    let (x_axis, y_axis, z_axis) = document.descriptor.coordinate_system.axis_names();
    if (x_axis, y_axis, z_axis) != ("left", "up", "front")
        || document.descriptor.translation_unit_name() != "cm"
    {
        return Err(io::Error::other("expected a left/up/front centimeter DNA").into());
    }
    let geometry = document
        .geometry
        .as_ref()
        .ok_or("DNA has no decoded geom layer")?;
    let lod0: Vec<usize> = document
        .definition
        .mesh_indices_for_lod(0)
        .ok_or("DNA has no LOD0 mesh mapping")?
        .iter()
        .map(|&index| usize::from(index))
        .collect();
    println!("face DNA: {}", face_path.display());
    for &mesh_index in &lod0 {
        let mesh = &geometry.meshes[mesh_index];
        let name = document
            .definition
            .mesh_names
            .get(mesh_index)
            .map_or("?", String::as_str);
        println!(
            "  lod0[{mesh_index}] {name}: positions={} layouts={} triangles={}",
            mesh.positions.len(),
            mesh.vertex_layouts.len(),
            mesh.faces
                .iter()
                .map(|f| f.layout_indices.len().saturating_sub(2))
                .sum::<usize>()
        );
    }

    let neutral_skinned = skin_dna_v28(&document, None, 0)
        .map_err(|error| io::Error::other(format!("neutral skinning failed: {error}")))?;

    let build_head = |reverse: bool| {
        build_surface(&document, geometry, &neutral_skinned, reverse, |name| {
            name.starts_with("head")
        })
    };
    // X mirroring flips the triangle winding; pick the order whose smooth
    // geometry normals agree with the DNA-authored normals (same sanity check
    // as persona_mc_tina_clay).
    let mut reverse = false;
    let mut head = build_head(reverse)?;
    let mut agreement = normal_agreement(&head);
    if agreement < 0.5 {
        reverse = true;
        head = build_head(reverse)?;
        agreement = normal_agreement(&head);
    }
    println!(
        "winding: {} (DNA normal agreement {:.1}%); head {} verts / {} tris",
        if reverse { "reversed" } else { "raw" },
        agreement * 100.0,
        head.positions.len(),
        head.indices.len() / 3
    );
    print_normals_summary(&head);
    print_boundary_loops(&head);

    let teeth = build_surface(&document, geometry, &neutral_skinned, reverse, |name| {
        name.starts_with("teeth")
    })?;
    let eye_left = build_surface(&document, geometry, &neutral_skinned, reverse, |name| {
        name.starts_with("eyeLeft")
    })?;
    let eye_right = build_surface(&document, geometry, &neutral_skinned, reverse, |name| {
        name.starts_with("eyeRight")
    })?;
    let eye_edge = build_surface(&document, geometry, &neutral_skinned, reverse, |name| {
        name.starts_with("eyeEdge")
    })?;
    let eyelashes = build_surface(&document, geometry, &neutral_skinned, reverse, |name| {
        name.starts_with("eyelashes")
    })?;
    let eyeshell = build_surface(&document, geometry, &neutral_skinned, reverse, |name| {
        name.starts_with("eyeshell")
    })?;
    // Round 38: jaw-open geometry for the authored teeth-atlas verification.
    // Same DNA controls as persona_mc_tina_clay ("jaw-open": .jawOpen 0.77).
    let evaluator = DnaV28Evaluator::new(&document)
        .map_err(|error| io::Error::other(format!("cannot build DNA 2.8 evaluator: {error}")))?;
    let mut jaw_raw = vec![0.0_f32; document.definition.raw_control_names.len()];
    let mut jaw_active = Vec::new();
    for (index, name) in document.definition.raw_control_names.iter().enumerate() {
        if name.ends_with(".jawOpen") {
            jaw_raw[index] = 0.77;
            jaw_active.push(format!("{name}=0.77"));
        }
    }
    let jaw_eval = evaluator
        .evaluate_lod(&jaw_raw, 0)
        .map_err(|error| io::Error::other(format!("cannot evaluate jaw-open: {error}")))?;
    let jaw_skinned = skin_dna_v28(&document, Some(&jaw_eval), 0)
        .map_err(|error| io::Error::other(format!("cannot skin jaw-open: {error}")))?;
    let jaw_head = build_surface(&document, geometry, &jaw_skinned, reverse, |name| {
        name.starts_with("head")
    })?;
    let jaw_teeth = build_surface(&document, geometry, &jaw_skinned, reverse, |name| {
        name.starts_with("teeth")
    })?;
    println!(
        "jaw-open pose (round 38): active {:?}; jaw head {} verts / {} tris; jaw teeth {} verts / {} tris",
        jaw_active,
        jaw_head.positions.len(),
        jaw_head.indices.len() / 3,
        jaw_teeth.positions.len(),
        jaw_teeth.indices.len() / 3
    );
    print_eye_aperture_envelope(&head, &eye_left, &eye_right);
    for (label, mesh) in [
        ("eyeEdge", &eye_edge),
        ("eyelashes", &eyelashes),
        ("eyeshell", &eyeshell),
    ] {
        println!(
            "  omitted-by-verified-parity part {label}: {} verts / {} tris, bounds {:?} .. {:?}",
            mesh.positions.len(),
            mesh.indices.len() / 3,
            bounds(&mesh.positions).map(|b| b.0.to_array()),
            bounds(&mesh.positions).map(|b| b.1.to_array()),
        );
    }
    // Round 11: owned procedural lash strands generated from the neutral
    // head's 52-vertex eye-aperture loops (no authored lash mesh or texture).
    let lash_strands = generate_lash_strands(&head, &eye_left, &eye_right);
    println!(
        "procedural lash strands (owned): {} verts / {} tris, bounds {:?} .. {:?}",
        lash_strands.positions.len(),
        lash_strands.indices.len() / 3,
        bounds(&lash_strands.positions).map(|b| b.0.to_array()),
        bounds(&lash_strands.positions).map(|b| b.1.to_array()),
    );
    let soft_lash_strands = generate_soft_lash_strands(&head, &eye_left, &eye_right);
    println!(
        "procedural soft lash strands (owned, Round 12): {} verts / {} tris, bounds {:?} .. {:?}",
        soft_lash_strands.positions.len(),
        soft_lash_strands.indices.len() / 3,
        bounds(&soft_lash_strands.positions).map(|b| b.0.to_array()),
        bounds(&soft_lash_strands.positions).map(|b| b.1.to_array()),
    );
    let soft_dense_lash_strands = generate_soft_dense_lash_strands(&head, &eye_left, &eye_right);
    println!(
        "procedural soft-dense lash strands (owned, Round 15): {} verts / {} tris, bounds {:?} .. {:?}",
        soft_dense_lash_strands.positions.len(),
        soft_dense_lash_strands.indices.len() / 3,
        bounds(&soft_dense_lash_strands.positions).map(|b| b.0.to_array()),
        bounds(&soft_dense_lash_strands.positions).map(|b| b.1.to_array()),
    );
    let (brow_strands, brow_stats) = generate_brow_strands(&head, &eye_left, &eye_right);
    println!(
        "procedural brow strands (owned, Round 13): {} verts / {} tris, strands={} attempts={}, min_clearance={:.4} mm, mean_clearance={:.4} mm, bounds {:?} .. {:?}",
        brow_strands.positions.len(),
        brow_strands.indices.len() / 3,
        brow_stats.strands,
        brow_stats.attempts,
        brow_stats.min_clearance_m * 1000.0,
        brow_stats.mean_clearance_m * 1000.0,
        bounds(&brow_strands.positions).map(|b| b.0.to_array()),
        bounds(&brow_strands.positions).map(|b| b.1.to_array()),
    );

    let (brow_strands_v16, brow_stats_v16) =
        generate_brow_strands_with_contour(&head, &eye_left, &eye_right, &BROW_CONTOUR_V16);
    println!(
        "procedural brow strands v16 contour (owned, Round 16): {} verts / {} tris, strands={} attempts={}, min_clearance={:.4} mm, mean_clearance={:.4} mm, bounds {:?} .. {:?}",
        brow_strands_v16.positions.len(),
        brow_strands_v16.indices.len() / 3,
        brow_stats_v16.strands,
        brow_stats_v16.attempts,
        brow_stats_v16.min_clearance_m * 1000.0,
        brow_stats_v16.mean_clearance_m * 1000.0,
        bounds(&brow_strands_v16.positions).map(|b| b.0.to_array()),
        bounds(&brow_strands_v16.positions).map(|b| b.1.to_array()),
    );

    // ---------- source textures ----------
    let albedo_img = image::open(&albedo_path)?.to_rgba8();
    let (tex_w, tex_h) = albedo_img.dimensions();
    let albedo = albedo_img.into_raw();
    let normal_source = image::open(&normal_path)?.to_rgba8().into_raw();
    if normal_source.len() != albedo.len() {
        return Err(io::Error::other("head normal size differs from head albedo").into());
    }
    // Same green-space as the verified parity tile (`FLIP_HEAD_NORMAL_GREEN =
    // true`): the shader negates map Y for top-left UVs, so feeding
    // green-inverted source bytes reproduces the source (DirectX) convention.
    let mut normal_flipped = normal_source.clone();
    for pixel in normal_flipped.chunks_exact_mut(4) {
        pixel[1] = 255 - pixel[1];
    }
    println!(
        "head albedo {tex_w}x{tex_h} sRGB; head normal {tex_w}x{tex_h} linear (green-inverted, verified parity convention)"
    );

    // ---------- Round 55: local authored eye maps (git-ignored, local validation only) ----------
    let eye_input_dir = output.join("round55-eye-inputs");
    let eye_left_base_img =
        image::open(eye_input_dir.join("eye_left_authored_basecolor.png"))?.to_rgba8();
    let eye_right_base_img =
        image::open(eye_input_dir.join("eye_right_authored_basecolor.png"))?.to_rgba8();
    let eye_left_normal_img =
        image::open(eye_input_dir.join("eye_left_authored_normal.png"))?.to_rgba8();
    let eye_right_normal_img =
        image::open(eye_input_dir.join("eye_right_authored_normal.png"))?.to_rgba8();
    let (eye_left_base_w, eye_left_base_h) = eye_left_base_img.dimensions();
    let (eye_right_base_w, eye_right_base_h) = eye_right_base_img.dimensions();
    let (eye_left_normal_w, eye_left_normal_h) = eye_left_normal_img.dimensions();
    let (eye_right_normal_w, eye_right_normal_h) = eye_right_normal_img.dimensions();
    let eye_left_base = eye_left_base_img.into_raw();
    let eye_right_base = eye_right_base_img.into_raw();
    let eye_left_normal = eye_left_normal_img.into_raw();
    let eye_right_normal = eye_right_normal_img.into_raw();
    println!(
        "round55 authored eye maps (local-only): basecolor L {eye_left_base_w}x{eye_left_base_h}, R {eye_right_base_w}x{eye_right_base_h}; normal L {eye_left_normal_w}x{eye_left_normal_h}, R {eye_right_normal_w}x{eye_right_normal_h} (adapted from raw T_EyeSclera_N + T_Iris_F_N; no SRMF/roughness map supplied)"
    );

    // ---------- authored-skin SRMF scalar prior ----------
    let body_srmf_img = image::open(&body_srmf_path)?.to_rgba8();
    let (srmf_w, srmf_h) = body_srmf_img.dimensions();
    let (spec_mean, rough_mean) = mean_srmf(&body_srmf_img);
    let skin_srmf: [u8; 4] = [
        (spec_mean * 255.0).round().clamp(0.0, 255.0) as u8,
        (rough_mean * 255.0).round().clamp(0.0, 255.0) as u8,
        255,
        0,
    ];
    println!(
        "T_Body_SRMF {srmf_w}x{srmf_h}: authored mean specular {:.3} / roughness {:.3} -> head scalar SRMF {:?} (R spec, G rough, B neutral cavity, A zero flush; the head face SRMF is runtime-synthesised and not in the package)",
        spec_mean, rough_mean, skin_srmf
    );

    // Round 37 G4-4: the supplied T_Gray_Teeth_D atlas is a real authored
    // 1024² RGBA albedo for the teeth/gum surface (mean ~0.51/0.47/0.49).
    // Bind it only on the v37-authored tile; all earlier tiles keep clay.
    let authored_teeth_img = image::open(&teeth_albedo_path)?.to_rgba8();
    let (authored_teeth_w, authored_teeth_h) = authored_teeth_img.dimensions();
    let authored_teeth = authored_teeth_img.into_raw();
    println!(
        "authored teeth atlas T_Gray_Teeth_D: {authored_teeth_w}x{authored_teeth_h}, {} bytes, bound only to eye-refined-v37-authored",
        authored_teeth.len()
    );

    // ---------- micro normal detail (authored T_SkinMicro3_N, tiling 44, 0.7) ----------
    let micro_normal_img = image::open(&micro_normal_path)?.to_rgba8();
    let (micro_w, micro_h) = micro_normal_img.dimensions();
    let micro_normal = micro_normal_img.into_raw();
    // The renderer uploads these Persona maps with a single mip level, so the
    // authored 1024^2 micro map tiled 44x is ~50 texels per screen pixel at
    // 1280 and aliases into grain. Prefilter the micro map by 16x (a hand-built
    // mip level: 1024 -> 64) to the footprint a trilinear lookup would use.
    let (micro_prefiltered, micro_pw, micro_ph) =
        prefilter_normal_map(&micro_normal, micro_w, micro_h, 16);
    let micro_cache = output.join("face-refine-micro-normal-4k.png");
    let refined_normal: Vec<u8> =
        if micro_cache.is_file() && env::var_os("FACE_REFINE_REBUILD_NORMAL").is_none() {
            let cached = image::open(&micro_cache)?.to_rgba8();
            if cached.dimensions() == (tex_w, tex_h) {
                println!("using cached composed normal {}", micro_cache.display());
                cached.into_raw()
            } else {
                let composed = compose_micro_normal(
                    &normal_flipped,
                    &micro_normal,
                    micro_w,
                    micro_h,
                    tex_w,
                    tex_h,
                    MICRO_NORMAL_TILING,
                    MICRO_NORMAL_STRENGTH,
                );
                image::RgbaImage::from_raw(tex_w, tex_h, composed.clone())
                    .ok_or("composed normal size mismatch")?
                    .save(&micro_cache)?;
                composed
            }
        } else {
            let composed = compose_micro_normal(
                &normal_flipped,
                &micro_normal,
                micro_w,
                micro_h,
                tex_w,
                tex_h,
                MICRO_NORMAL_TILING,
                MICRO_NORMAL_STRENGTH,
            );
            image::RgbaImage::from_raw(tex_w, tex_h, composed.clone())
                .ok_or("composed normal size mismatch")?
                .save(&micro_cache)?;
            println!("wrote composed 4K micro normal {}", micro_cache.display());
            composed
        };
    // Same composed normal, but from the 64x64 prefiltered copy of the micro map.
    let refined_normal_prefiltered = compose_micro_normal(
        &normal_flipped,
        &micro_prefiltered,
        micro_pw,
        micro_ph,
        tex_w,
        tex_h,
        MICRO_NORMAL_TILING,
        MICRO_NORMAL_STRENGTH,
    );
    // Round-16 HF path: same author-tiled micro map / raw composition, only
    // the XY strength is raised (1.15 vs 0.70). New tile only — v14/v15 keep
    // the 0.70 normal and their hashes.
    let refined_normal_v16 = compose_micro_normal(
        &normal_flipped,
        &micro_normal,
        micro_w,
        micro_h,
        tex_w,
        tex_h,
        MICRO_NORMAL_TILING,
        MICRO_NORMAL_STRENGTH_V16,
    );
    let (v16_rx, v16_ry) = {
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        for pixel in refined_normal_v16.chunks_exact(4) {
            sx += (pixel[0] as f64 / 127.5 - 1.0).abs();
            sy += (pixel[1] as f64 / 127.5 - 1.0).abs();
        }
        let n = refined_normal_v16.len() as f64 / 4.0;
        (sx / n, sy / n)
    };
    println!(
        "round16 strong micro normal (strength {MICRO_NORMAL_STRENGTH_V16:.2}) mean |x|/|y| {v16_rx:.4}/{v16_ry:.4}"
    );

    let mean_abs_xy = |rgba: &[u8]| -> (f64, f64) {
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        for pixel in rgba.chunks_exact(4) {
            sx += (pixel[0] as f64 / 127.5 - 1.0).abs();
            sy += (pixel[1] as f64 / 127.5 - 1.0).abs();
        }
        let n = rgba.len() as f64 / 4.0;
        (sx / n, sy / n)
    };
    let (bx, by) = mean_abs_xy(&normal_flipped);
    let (rx, ry) = mean_abs_xy(&refined_normal);
    let (px, py) = mean_abs_xy(&refined_normal_prefiltered);
    let normal_diff = diff_tiles(&refined_normal, &refined_normal_prefiltered);
    println!(
        "normal mean |x|/|y|: base {:.4}/{:.4}, composed(raw) {:.4}/{:.4}, composed(prefiltered 64x64) {:.4}/{:.4}; raw-vs-prefiltered changed {:.2}% px",
        bx,
        by,
        rx,
        ry,
        px,
        py,
        normal_diff.0 as f64 / (tex_w as f64 * tex_h as f64) * 100.0
    );

    // ---------- eye look ----------
    let look_text = fs::read_to_string(&look_path)?;
    let look = MhpkgLookSpec::from_json_str(&look_text).map_err(io::Error::other)?;
    let iris_rgb = look_iris_rgb(&look);
    let eye_look = eye_look_from(&look);
    println!(
        "eye look from {}: iris_rgb {:?}, pupil_dilation {:.4}, limbus_darkening {:.4}, sclera_tint {:?}, iris_fiber_contrast {:.4}",
        look_path.display(),
        iris_rgb,
        eye_look.pupil_dilation,
        eye_look.limbus_darkening,
        eye_look.sclera_tint_rgb,
        eye_look.iris_fiber_contrast
    );

    // ---------- render ----------
    let gpu = WgpuRenderDevice::new_or_fallback();
    println!("wgpu adapter: {}", gpu.adapter_summary());
    println!(
        "wgpu hardware accelerated: {}",
        gpu.is_hardware_accelerated()
    );
    let lighting = parity_lighting();
    let baseline_complexion = SkinComplexionParams {
        melanin: 0.24,
        hemoglobin_flush: 0.0,
        oil_sheen: 0.0,
        pore_scale: 0.0,
        scatter_radius_mm: 0.06,
        freckle_density: 0.0,
        ..Default::default()
    };
    // Authored-skin-class optics: the engine default complexion (SkinComplexionParams::default)
    // except freckles stay off (the authored face albedo has its own freckles and the
    // procedural 48-tile noise is not a source mask).
    let skin_complexion = SkinComplexionParams {
        melanin: 0.24,
        hemoglobin_flush: 0.30,
        oil_sheen: 0.22,
        pore_scale: 1.0,
        scatter_radius_mm: 2.0,
        freckle_density: 0.0,
        ..Default::default()
    };
    // Round 37 G4-4: the only authored SkinComplexionParams counterpart is
    // freckles.density (0.12000015 in MC Tina's look JSON via the typed
    // MhpkgLookSpec conversion). Keep the calibrated complexion but consume
    // that authored value instead of hardcoding 0.
    let mut authored_skin_complexion = skin_complexion;
    authored_skin_complexion.freckle_density = look.to_skin_complexion_params().freckle_density;
    let authored_teeth_tint = {
        let tint = &look.head_model_settings.teeth.teeth_color;
        [tint.r, tint.g, tint.b, tint.a]
    };

    struct TileRequest<'a> {
        label: &'a str,
        srmf: [u8; 4],
        complexion: &'a SkinComplexionParams,
        normal: &'a [u8],
        iris_rgb: [f32; 3],
        eye_look: Option<PersonaEyeLookOverride>,
        extra_eye_edge: bool,
        /// Submit the authored `eyelashes` surface as its own opaque
        /// keratin/fiber submesh (no albedo/normal/SRMF texture).
        lashes: bool,
        /// Submit the owned procedural lash strands from the lid-margin loops.
        strands: bool,
        /// Submit the Round-12 softer/lighter/thinner lash art pass instead.
        soft_strands: bool,
        /// Submit the Round-15 denser soft-keratin lash style.
        dense_strands: bool,
        /// S8: enable micro-normal variance -> roughness in the mesh shader.
        variance: bool,
        /// Submit the Round-13 owned procedural brow strands.
        brows: bool,
        /// Submit the Round-16 optional contoured/tapered brow variant.
        brow_v16: bool,
    }

    // Eye-highlight round: the measured eye aperture envelope of this neutral
    // head (see print_eye_aperture_envelope) in eyeball-radius units.
    let measured_aperture = [0.302_f32, -0.470, 0.387, 0.42];
    let legacy_aperture = [0.62_f32, -0.54, 0.24, 0.65];
    // A darker, less saturated diagnostic iris colour: the look-derived colour
    // reduced 0.6x (the source value rendered as a mustard-yellow iris on the
    // procedural path).
    let iris_rgb_refined = [iris_rgb[0] * 0.6, iris_rgb[1] * 0.6, iris_rgb[2] * 0.6];
    let eye_look_tone = PersonaEyeLookOverride {
        pupil_dilation: 0.22,
        limbus_darkening: eye_look.limbus_darkening,
        sclera_tint_rgb: [0.55, 0.47, 0.42],
        iris_fiber_contrast: eye_look.iris_fiber_contrast,
        eyelid_aperture: legacy_aperture,
        iris_rim_darkening: 0.5,
        iris_collarette: 0.15,
        cornea_specular_gain: 0.45,
        socket_ao: 0.0,
        shadow_occlusion: 0.0,
        iris_detail: 0.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
    };
    let eye_look_lid = PersonaEyeLookOverride {
        pupil_dilation: 0.22,
        limbus_darkening: 0.28,
        sclera_tint_rgb: [0.71, 0.68, 0.63],
        iris_fiber_contrast: 0.35,
        eyelid_aperture: measured_aperture,
        iris_rim_darkening: 0.0,
        iris_collarette: 0.44,
        cornea_specular_gain: 1.0,
        socket_ao: 0.0,
        shadow_occlusion: 0.0,
        iris_detail: 0.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
    };
    let eye_look_refined = PersonaEyeLookOverride {
        pupil_dilation: 0.22,
        limbus_darkening: eye_look.limbus_darkening,
        sclera_tint_rgb: [0.55, 0.47, 0.42],
        iris_fiber_contrast: eye_look.iris_fiber_contrast,
        eyelid_aperture: measured_aperture,
        iris_rim_darkening: 0.5,
        iris_collarette: 0.15,
        cornea_specular_gain: 0.45,
        socket_ao: 0.0,
        shadow_occlusion: 0.0,
        iris_detail: 0.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
    };
    // Round 12 socket-AO experiment: same look plus an extra upper-lid /
    // corner occlusion multiplier on the eye's existing shadow curves.
    let eye_look_v12_socket = PersonaEyeLookOverride {
        socket_ao: 0.90,
        shadow_occlusion: 0.0,
        iris_detail: 0.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
        ..eye_look_refined
    };
    // Round 14: same look plus real key-shadow-map occlusion for the eye pass.
    let eye_look_v14 = PersonaEyeLookOverride {
        shadow_occlusion: 1.0,
        iris_detail: 0.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
        ..eye_look_v12_socket
    };
    // Round 18: same look plus owned procedural iris detail (no authored map).
    let eye_look_v18 = PersonaEyeLookOverride {
        iris_detail: 1.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
        ..eye_look_v14
    };
    // Round 37 G4-4: transport the authored eye values directly (pupil
    // dilation 0.955, sclera tint 0.878/0.837/0.817, limbal ring 0.775,
    // iris shadow detail 0.99977), with the same measured aperture and the
    // round-14/18 geometry/detail settings. Previous tiles keep their
    // calibrated (non-authored) values and hashes.
    let eye_look_v37_authored = authored_eye_look(&look, measured_aperture);
    let authored_warnings = authored_channel_warnings(&look, spec_mean, rough_mean);
    for warning in &authored_warnings {
        println!("authored-optics WARN: {warning}");
    }
    println!(
        "authored-optics HERO GATE: {} ({} missing-channel blockers; hero/final output is blocked while any authored channel falls back)",
        if authored_hero_output_allowed(&authored_warnings) {
            "PASS"
        } else {
            "FAIL"
        },
        authored_warnings.len()
    );

    // Round 38 bounded calibration. Isolation: change only authored pupil or
    // only authored sclera. Candidate: authored pupil + authored sclera
    // chroma, with the sclera RGB luminance scaled back to the v18 target
    // (our sclera_tint_rgb is a direct multiplier, unlike UE's tint input).
    let authored_sclera = eye_look.sclera_tint_rgb;
    let v18_luma = luma3(eye_look_v18.sclera_tint_rgb);
    let (sclera_luma_gain, cal_sclera) =
        calibrate_sclera_tint_to_luma(authored_sclera, eye_look_v18.sclera_tint_rgb);
    let eye_look_v38_pupil_only = PersonaEyeLookOverride {
        pupil_dilation: eye_look.pupil_dilation,
        ..eye_look_v18
    };
    let eye_look_v38_sclera_only = PersonaEyeLookOverride {
        sclera_tint_rgb: authored_sclera,
        ..eye_look_v18
    };
    let eye_look_v38_cal = PersonaEyeLookOverride {
        pupil_dilation: eye_look.pupil_dilation,
        sclera_tint_rgb: cal_sclera,
        ..eye_look_v18
    };
    // Round 40: v38-cal + all authored iris numeric material fields.
    let authored_iris = authored_iris_from(&look);
    let eye_look_v40_authored_iris = PersonaEyeLookOverride {
        iris_authored: Some(authored_iris),
        eye_normal_strength: 0.0,
        iris_detail: 1.0,
        ..eye_look_v38_cal
    };
    // Iris pigment base BEFORE the authored global_tint/primary_v; the v40
    // shader path applies those authored fields itself. Equals the old
    // iris_rgb_refined on MC Tina if the look values are applied.
    let iris_rgb_v40_base = [0.24_f32 * 0.6, 0.08_f32 * 0.6, 0.02_f32 * 0.6];
    // Round 55: same authored iris/pupil fields + optional authored eye normal
    // map. Strength 0.35 is a bounded visual diagnostic; 0 = no normal map.
    let eye_look_v55_authored_eye = PersonaEyeLookOverride {
        eye_normal_strength: 0.35,
        ..eye_look_v40_authored_iris
    };
    println!(
        "v40 authored iris: pattern_id {} radial_blend {} primary_uv {:?} secondary_uv {:?} color_blend {:.4} softness {:.4} shadow_details {:.4} limbal_size {:.4} limbal_softness {:.4} global_saturation {:.2}",
        authored_iris.pattern_id,
        authored_iris.radial_blend,
        authored_iris.primary_color_uv,
        authored_iris.secondary_color_uv,
        authored_iris.color_blend,
        authored_iris.color_blend_softness,
        authored_iris.shadow_details,
        authored_iris.limbal_ring_size,
        authored_iris.limbal_ring_softness,
        authored_iris.global_saturation
    );
    println!(
        "v38 calibration: authored sclera {:?} luma {:.5} -> v18 luma {:.5} gain {:.5} => calibrated sclera {:?}; authored pupil {:.4}",
        authored_sclera,
        luma3(authored_sclera),
        v18_luma,
        sclera_luma_gain,
        cal_sclera,
        eye_look.pupil_dilation
    );
    println!(
        "authored v37 channels: eye pupil_dilation {:.4}, limbus_darkening {:.4}, sclera_tint {:?}, iris_fiber_contrast {:.5}; skin freckle_density {:.5}; teeth_color {:?}",
        eye_look_v37_authored.pupil_dilation,
        eye_look_v37_authored.limbus_darkening,
        eye_look_v37_authored.sclera_tint_rgb,
        eye_look_v37_authored.iris_fiber_contrast,
        authored_skin_complexion.freckle_density,
        authored_teeth_tint
    );
    let eye_look_limbus = PersonaEyeLookOverride {
        // Keep the legacy pupil diameter and sclera response; take only the
        // authored limbal ring size and iris shadow detail, which the legacy
        // hardcodes (0.28, 0.35) under-represented.
        pupil_dilation: 0.22,
        limbus_darkening: eye_look.limbus_darkening,
        sclera_tint_rgb: [0.71, 0.68, 0.63],
        iris_fiber_contrast: eye_look.iris_fiber_contrast,
        eyelid_aperture: [0.62, -0.54, 0.24, 0.65],
        iris_rim_darkening: 0.0,
        iris_collarette: 0.44,
        cornea_specular_gain: 1.0,
        socket_ao: 0.0,
        shadow_occlusion: 0.0,
        iris_detail: 0.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
    };
    let requests = [
        TileRequest {
            label: "before",
            srmf: CLAY_SRMF,
            complexion: &baseline_complexion,
            iris_rgb,
            normal: &normal_flipped,
            eye_look: None,
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "skin-optics",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb,
            normal: &normal_flipped,
            eye_look: None,
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "micro-normal-unfiltered",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb,
            normal: &refined_normal,
            eye_look: None,
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "micro-normal-prefiltered",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb,
            normal: &refined_normal_prefiltered,
            eye_look: None,
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "eye-look-full",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb,
            normal: &normal_flipped,
            eye_look: Some(eye_look),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "eye-look-limbus",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb,
            normal: &refined_normal_prefiltered,
            eye_look: Some(eye_look_limbus),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "after",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb,
            normal: &refined_normal_prefiltered,
            eye_look: None,
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "eye-tone",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_prefiltered,
            eye_look: Some(eye_look_tone),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "eye-lid",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb,
            normal: &refined_normal_prefiltered,
            eye_look: Some(eye_look_lid),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        TileRequest {
            label: "eye-refined",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_prefiltered,
            eye_look: Some(eye_look_refined),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        // Round 10: the only change from eye-refined is the authored
        // eyelashes surface as its own opaque keratin/fiber submesh.
        TileRequest {
            label: "eye-refined-lashes",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_prefiltered,
            eye_look: Some(eye_look_refined),
            extra_eye_edge: false,
            lashes: true,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        // Round 11: the only change from eye-refined is the owned procedural
        // lash-strand surface generated from the lid-margin loops.
        TileRequest {
            label: "eye-refined-strands",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_prefiltered,
            eye_look: Some(eye_look_refined),
            extra_eye_edge: false,
            lashes: false,
            strands: true,
            soft_strands: false,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        // Round 12: isolate the S8 micro-normal variance -> roughness change.
        TileRequest {
            label: "eye-refined-s8",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_prefiltered,
            eye_look: Some(eye_look_refined),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: false,
            variance: true,
            brows: false,
            brow_v16: false,
        },
        // Round 12: soft lash art only (prefiltered normal, no S8).
        TileRequest {
            label: "eye-refined-soft-strands",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_prefiltered,
            eye_look: Some(eye_look_refined),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: true,
            dense_strands: false,
            variance: false,
            brows: false,
            brow_v16: false,
        },
        // Round 12 candidate: soft lash pass + S8 + the raw composed micro
        // normal (the documented follow-up to the stale prefiltered `after`).
        TileRequest {
            label: "eye-refined-v12",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal,
            eye_look: Some(eye_look_refined),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: true,
            dense_strands: false,
            variance: true,
            brows: false,
            brow_v16: false,
        },
        // Round 12 socket-AO experiment on top of the v12 candidate.
        TileRequest {
            label: "eye-refined-v12-socket",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal,
            eye_look: Some(eye_look_v12_socket),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: true,
            dense_strands: false,
            variance: true,
            brows: false,
            brow_v16: false,
        },
        // Round 13: v12 + owned procedural brows (no socket AO).
        TileRequest {
            label: "eye-refined-v12-brows",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal,
            eye_look: Some(eye_look_refined),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: true,
            dense_strands: false,
            variance: true,
            brows: true,
            brow_v16: false,
        },
        // Round 13 candidate: v12-socket (socket_ao 0.9) + brows.
        TileRequest {
            label: "eye-refined-v13",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal,
            eye_look: Some(eye_look_v12_socket),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: true,
            dense_strands: false,
            variance: true,
            brows: true,
            brow_v16: false,
        },
        // Round 14: v13 + real key-light shadow-map occlusion (strength 1.0).
        TileRequest {
            label: "eye-refined-v14",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal,
            eye_look: Some(eye_look_v14),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: true,
            dense_strands: false,
            variance: true,
            brows: true,
            brow_v16: false,
        },
        // Round 15: v14 + denser soft upper-lash roots ("soft dense" style).
        TileRequest {
            label: "eye-refined-v15",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal,
            eye_look: Some(eye_look_v14),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: true,
            brow_v16: false,
        },
        // Round 16: v15 + contoured/tapered brows (standard 0.70 normal).
        TileRequest {
            label: "eye-refined-v16-brow",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal,
            eye_look: Some(eye_look_v14),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 16: v15 + stronger raw-composed micro normal (1.15) only.
        TileRequest {
            label: "eye-refined-v16-hf",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v14),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: true,
            brow_v16: false,
        },
        // Round 16 combined candidate: v15 + brow contour + stronger micro normal.
        TileRequest {
            label: "eye-refined-v16",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v14),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 18: v16 + owned procedural iris detail (no authored iris map).
        TileRequest {
            label: "eye-refined-v18",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v18),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 37 G4-4: authored eye values, same v18 geometry/light setup.
        TileRequest {
            label: "eye-refined-v37-authored-eye",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v37_authored),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 37 G4-4 full authored optics: + freckle density 0.12,
        // authored teeth tint and T_Gray_Teeth_D 1024² albedo atlas.
        TileRequest {
            label: "eye-refined-v37-authored",
            srmf: skin_srmf,
            complexion: &authored_skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v37_authored),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 38 isolation: authored pupil only (sclera stays v18 calibrated).
        TileRequest {
            label: "eye-refined-v38-pupil-only",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v38_pupil_only),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 38 isolation: authored sclera only (pupil stays .22).
        TileRequest {
            label: "eye-refined-v38-sclera-only",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v38_sclera_only),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 38 candidate: authored pupil + authored sclera chroma at the
        // bounded luma gain needed to meet the prior eye-band-v2 gates.
        TileRequest {
            label: "eye-refined-v38-cal",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v38_cal),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 40: authored iris material path on the v38-cal candidate.
        TileRequest {
            label: "eye-refined-v40-authored-iris",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_v40_base,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v40_authored_iris),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 55: actual authored eye basecolor map (UE 5.9 DCC eye bake).
        TileRequest {
            label: "eye-refined-v55-authored-bake",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_v40_base,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v40_authored_iris),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 55: + adapted authored eye normal map at strength 0.35.
        TileRequest {
            label: "eye-refined-v55-authored-bake-normal",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_v40_base,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v55_authored_eye),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        // Round 38 jaw-open (same v18 eye look): clay teeth vs authored atlas.
        TileRequest {
            label: "eye-refined-v38-jaw-clay",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v18),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
        TileRequest {
            label: "eye-refined-v38-jaw-authored-teeth",
            srmf: skin_srmf,
            complexion: &skin_complexion,
            iris_rgb: iris_rgb_refined,
            normal: &refined_normal_v16,
            eye_look: Some(eye_look_v18),
            extra_eye_edge: false,
            lashes: false,
            strands: false,
            soft_strands: false,
            dense_strands: true,
            variance: true,
            brows: false,
            brow_v16: true,
        },
    ];

    let mut tiles: Vec<(String, Vec<u8>)> = Vec::new();
    for request in &requests {
        let jaw_open = request.label.starts_with("eye-refined-v38-jaw");
        let (tile_head, tile_teeth) = if jaw_open {
            (&jaw_head, &jaw_teeth)
        } else {
            (&head, &teeth)
        };
        let authored_eye_maps = request.label.starts_with("eye-refined-v55-authored-bake");
        let with_eye_normal = request.label == "eye-refined-v55-authored-bake-normal";
        let rgba = render_tile(
            &gpu,
            tile_head,
            tile_teeth,
            &eye_left,
            &eye_right,
            if request.extra_eye_edge {
                Some(&eye_edge)
            } else {
                None
            },
            request.lashes.then_some(&eyelashes),
            request.strands.then_some(&lash_strands),
            request.soft_strands.then_some(&soft_lash_strands),
            request.dense_strands.then_some(&soft_dense_lash_strands),
            request.brows.then_some(&brow_strands),
            request.brow_v16.then_some(&brow_strands_v16),
            request.variance,
            &albedo,
            request.normal,
            tex_w,
            tex_h,
            &request.srmf,
            request.complexion,
            request.iris_rgb,
            request.eye_look,
            &lighting,
            uses_authored_teeth_atlas(request.label).then_some((
                authored_teeth.as_slice(),
                authored_teeth_w,
                authored_teeth_h,
            )),
            authored_teeth_tint,
            authored_eye_maps.then_some((
                eye_left_base.as_slice(),
                eye_left_base_w,
                eye_left_base_h,
            )),
            authored_eye_maps.then_some((
                eye_right_base.as_slice(),
                eye_right_base_w,
                eye_right_base_h,
            )),
            with_eye_normal.then_some((
                eye_left_normal.as_slice(),
                eye_left_normal_w,
                eye_left_normal_h,
            )),
            with_eye_normal.then_some((
                eye_right_normal.as_slice(),
                eye_right_normal_w,
                eye_right_normal_h,
            )),
        )
        .map_err(io::Error::other)?;
        let image = image::RgbaImage::from_raw(RENDER_SIZE, RENDER_SIZE, rgba.clone())
            .ok_or("wrong tile size")?;
        let path = output.join(format!("face-refinement-{}.png", request.label));
        image.save(&path)?;
        println!(
            "{}: {} ({} bytes) {}",
            request.label,
            path.display(),
            fs::metadata(&path)?.len(),
            describe(&rgba, RENDER_SIZE)
        );
        tiles.push((request.label.to_string(), rgba));
    }

    // Verify the "before" tile against the verified parity tile when present.
    if reference_tile_path.is_file() {
        let reference = image::open(&reference_tile_path)?.to_rgba8().into_raw();
        if reference.len() == tiles[0].1.len() {
            let (changed, mean_abs, max_abs) = diff_tiles(&reference, &tiles[0].1);
            println!(
                "before vs mc-tina-parity-persona-matched-light-eyes.png: changed pixels {} / {} ({:.3}%), mean |d| on changed {:.3}/255, max |d| {:.2}",
                changed,
                RENDER_SIZE as usize * RENDER_SIZE as usize,
                changed as f64 / (RENDER_SIZE as f64 * RENDER_SIZE as f64) * 100.0,
                mean_abs,
                max_abs
            );
        }
    }
    for (label, rgba) in tiles.iter().skip(1) {
        let (changed, mean_abs, max_abs) = diff_tiles(&tiles[0].1, rgba);
        println!(
            "before -> {label}: changed pixels {} ({:.2}%), mean |d| {:.3}/255, max |d| {:.2}",
            changed,
            changed as f64 / (RENDER_SIZE as f64 * RENDER_SIZE as f64) * 100.0,
            mean_abs,
            max_abs
        );
    }

    // ---------- boards ----------
    let find = |label: &str| -> &[u8] {
        &tiles
            .iter()
            .find(|(name, _)| name == label)
            .map(|(_, data)| data.as_slice())
            .expect("tile exists")
    };
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let small = |rgba: &[u8]| -> image::RgbaImage {
            let image =
                image::RgbaImage::from_raw(RENDER_SIZE, RENDER_SIZE, rgba.to_vec()).expect("tile");
            image::imageops::resize(&image, TILE, TILE, image::imageops::FilterType::Triangle)
        };
        let ue = image::open(&ue_path)?.to_rgba8();
        let ue_small = if ue.dimensions() == (RENDER_SIZE, RENDER_SIZE) {
            image::imageops::resize(&ue, TILE, TILE, image::imageops::FilterType::Triangle)
        } else {
            ue
        };

        // UE | before | after
        let mut board = image::RgbaImage::new(TILE * 3, TILE);
        image::imageops::replace(&mut board, &ue_small, 0, 0);
        image::imageops::replace(&mut board, &small(find("before")), i64::from(TILE), 0);
        image::imageops::replace(&mut board, &small(find("after")), i64::from(TILE * 2), 0);
        board.save(output.join("face-refinement-ue-before-after-board.png"))?;
        // before | skin-optics | micro-normal-prefiltered | after
        let mut stages = image::RgbaImage::new(TILE * 4, TILE);
        for (i, label) in ["before", "skin-optics", "micro-normal-prefiltered", "after"]
            .iter()
            .enumerate()
        {
            image::imageops::replace(
                &mut stages,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        stages.save(output.join("face-refinement-stages-board.png"))?;
        // before | eye-look-full | eye-look-limbus | after
        let mut eye_stages = image::RgbaImage::new(TILE * 4, TILE);
        for (i, label) in ["before", "eye-look-full", "eye-look-limbus", "after"]
            .iter()
            .enumerate()
        {
            image::imageops::replace(
                &mut eye_stages,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        eye_stages.save(output.join("face-refinement-eyelid-board.png"))?;
        // before | micro-normal-unfiltered | micro-normal-prefiltered | after
        let mut micro_board = image::RgbaImage::new(TILE * 4, TILE);
        for (i, label) in [
            "before",
            "micro-normal-unfiltered",
            "micro-normal-prefiltered",
            "after",
        ]
        .iter()
        .enumerate()
        {
            image::imageops::replace(
                &mut micro_board,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        micro_board.save(output.join("face-refinement-micro-detail-board.png"))?;

        // ---------- eye-highlight boards (UE | after-face baseline | eye-refined) ----------
        let mut eye_highlight = image::RgbaImage::new(TILE * 3, TILE);
        image::imageops::replace(&mut eye_highlight, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_highlight,
            &small(find("after")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_highlight,
            &small(find("eye-refined")),
            i64::from(TILE * 2),
            0,
        );
        eye_highlight.save(output.join("face-refinement-eye-highlight-board.png"))?;
        // Round 10 eye-v2 board: UE | eye-refined | eye-refined-lashes.
        let mut eye_v2_board = image::RgbaImage::new(TILE * 3, TILE);
        image::imageops::replace(&mut eye_v2_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v2_board,
            &small(find("eye-refined")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v2_board,
            &small(find("eye-refined-lashes")),
            i64::from(TILE * 2),
            0,
        );
        eye_v2_board.save(output.join("face-refinement-eye-v2-board.png"))?;
        // Round 11 eye-strands board: UE | eye-refined | eye-refined-strands.
        let mut eye_strands_board = image::RgbaImage::new(TILE * 3, TILE);
        image::imageops::replace(&mut eye_strands_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_strands_board,
            &small(find("eye-refined")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_strands_board,
            &small(find("eye-refined-strands")),
            i64::from(TILE * 2),
            0,
        );
        eye_strands_board.save(output.join("face-refinement-eye-strands-board.png"))?;
        // Round 12 candidate board: UE | eye-refined | eye-refined-v12.
        let mut eye_v12_board = image::RgbaImage::new(TILE * 3, TILE);
        image::imageops::replace(&mut eye_v12_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v12_board,
            &small(find("eye-refined")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v12_board,
            &small(find("eye-refined-v12")),
            i64::from(TILE * 2),
            0,
        );
        eye_v12_board.save(output.join("face-refinement-eye-v12-board.png"))?;
        // Round 12 socket comparison: UE | eye-refined | v12 | v12-socket.
        let mut eye_v12_socket_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v12_socket_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v12_socket_board,
            &small(find("eye-refined")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v12_socket_board,
            &small(find("eye-refined-v12")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v12_socket_board,
            &small(find("eye-refined-v12-socket")),
            i64::from(TILE * 3),
            0,
        );
        eye_v12_socket_board.save(output.join("face-refinement-eye-v12-socket-board.png"))?;
        // Round 13 brow board: UE | eye-refined | v12-socket | v13 (v13 = socket + brows).
        let mut eye_v13_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v13_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v13_board,
            &small(find("eye-refined")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v13_board,
            &small(find("eye-refined-v12-socket")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v13_board,
            &small(find("eye-refined-v13")),
            i64::from(TILE * 3),
            0,
        );
        eye_v13_board.save(output.join("face-refinement-eye-v13-board.png"))?;
        // Round 14 shadow-map eye AO: UE | eye-refined | v13 | v14.
        let mut eye_v14_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v14_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v14_board,
            &small(find("eye-refined")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v14_board,
            &small(find("eye-refined-v13")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v14_board,
            &small(find("eye-refined-v14")),
            i64::from(TILE * 3),
            0,
        );
        eye_v14_board.save(output.join("face-refinement-eye-v14-board.png"))?;
        // Round 15 dense soft lash pass: UE | eye-refined | v14 | v15.
        let mut eye_v15_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v15_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v15_board,
            &small(find("eye-refined")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v15_board,
            &small(find("eye-refined-v14")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v15_board,
            &small(find("eye-refined-v15")),
            i64::from(TILE * 3),
            0,
        );
        eye_v15_board.save(output.join("face-refinement-eye-v15-board.png"))?;
        // Round 16 comparison: UE | before | v15 | v16 (new combined candidate).
        let mut eye_v16_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v16_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v16_board,
            &small(find("before")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v16_board,
            &small(find("eye-refined-v15")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v16_board,
            &small(find("eye-refined-v16")),
            i64::from(TILE * 3),
            0,
        );
        eye_v16_board.save(output.join("face-refinement-eye-v16-board.png"))?;
        // Round 18 iris detail: UE | before | v16 | v18.
        let mut eye_v18_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v18_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v18_board,
            &small(find("before")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v18_board,
            &small(find("eye-refined-v16")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v18_board,
            &small(find("eye-refined-v18")),
            i64::from(TILE * 3),
            0,
        );
        eye_v18_board.save(output.join("face-refinement-eye-v18-board.png"))?;

        // Round 37 G4-4 authored eye/teeth/skin optics: UE | before | v18 | v37-authored.
        let mut eye_v37_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v37_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v37_board,
            &small(find("before")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v37_board,
            &small(find("eye-refined-v18")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v37_board,
            &small(find("eye-refined-v37-authored")),
            i64::from(TILE * 3),
            0,
        );
        eye_v37_board.save(output.join("face-refinement-eye-v37-authored-board.png"))?;
        // Round 37 ablation: v18 | authored-eye only | authored-eye+skin+teeth.
        let mut eye_v37_ablation = image::RgbaImage::new(TILE * 3, TILE);
        for (i, label) in [
            "eye-refined-v18",
            "eye-refined-v37-authored-eye",
            "eye-refined-v37-authored",
        ]
        .iter()
        .enumerate()
        {
            image::imageops::replace(
                &mut eye_v37_ablation,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        eye_v37_ablation
            .save(output.join("face-refinement-eye-v37-authored-ablation-board.png"))?;

        // Round 38 calibration: UE | before | v18 | calibrated-authored; plus isolation strip.
        let mut eye_v38_board = image::RgbaImage::new(TILE * 4, TILE);
        for (i, src) in [
            &ue_small,
            &small(find("before")),
            &small(find("eye-refined-v18")),
        ]
        .iter()
        .enumerate()
        {
            image::imageops::replace(&mut eye_v38_board, *src, i64::from(TILE) * i as i64, 0);
        }
        image::imageops::replace(
            &mut eye_v38_board,
            &small(find("eye-refined-v38-cal")),
            i64::from(TILE * 3),
            0,
        );
        eye_v38_board.save(output.join("face-refinement-eye-v38-board.png"))?;
        let mut eye_v38_ablation = image::RgbaImage::new(TILE * 3, TILE);
        for (i, label) in [
            "eye-refined-v38-pupil-only",
            "eye-refined-v38-sclera-only",
            "eye-refined-v38-cal",
        ]
        .iter()
        .enumerate()
        {
            image::imageops::replace(
                &mut eye_v38_ablation,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        eye_v38_ablation.save(output.join("face-refinement-eye-v38-ablation-board.png"))?;
        // Round 40 authored iris: v38-cal | v40-authored-iris plus UE reference.
        let mut eye_v40_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v40_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v40_board,
            &small(find("eye-refined-v38-cal")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v40_board,
            &small(find("eye-refined-v40-authored-iris")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v40_board,
            &small(find("eye-refined-v18")),
            i64::from(TILE * 3),
            0,
        );
        eye_v40_board.save(output.join("face-refinement-eye-v40-authored-iris-board.png"))?;

        // Round 55 actual authored eye basecolor (+ adapted normal):
        // UE | v40 authored numeric iris | v55 authored bake | v55 + normal.
        let mut eye_v55_board = image::RgbaImage::new(TILE * 4, TILE);
        image::imageops::replace(&mut eye_v55_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut eye_v55_board,
            &small(find("eye-refined-v40-authored-iris")),
            i64::from(TILE),
            0,
        );
        image::imageops::replace(
            &mut eye_v55_board,
            &small(find("eye-refined-v55-authored-bake")),
            i64::from(TILE * 2),
            0,
        );
        image::imageops::replace(
            &mut eye_v55_board,
            &small(find("eye-refined-v55-authored-bake-normal")),
            i64::from(TILE * 3),
            0,
        );
        eye_v55_board.save(output.join("face-refinement-eye-v55-authored-eye-board.png"))?;
        let mut eye_v55_ablation = image::RgbaImage::new(TILE * 3, TILE);
        for (i, label) in [
            "eye-refined-v40-authored-iris",
            "eye-refined-v55-authored-bake",
            "eye-refined-v55-authored-bake-normal",
        ]
        .iter()
        .enumerate()
        {
            image::imageops::replace(
                &mut eye_v55_ablation,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        eye_v55_ablation
            .save(output.join("face-refinement-eye-v55-authored-eye-ablation-board.png"))?;
        // Round 38 jaw-open teeth atlas board: clay teeth | authored T_Gray_Teeth_D.
        let mut jaw_teeth_board = image::RgbaImage::new(TILE * 2, TILE);
        for (i, label) in [
            "eye-refined-v38-jaw-clay",
            "eye-refined-v38-jaw-authored-teeth",
        ]
        .iter()
        .enumerate()
        {
            image::imageops::replace(
                &mut jaw_teeth_board,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        jaw_teeth_board.save(output.join("face-refinement-eye-v38-jaw-teeth-board.png"))?;

        // Round 16 ablation strip: v15 | v16-brow | v16-hf | v16.
        let mut eye_v16_ablation = image::RgbaImage::new(TILE * 4, TILE);
        for (i, label) in [
            "eye-refined-v15",
            "eye-refined-v16-brow",
            "eye-refined-v16-hf",
            "eye-refined-v16",
        ]
        .iter()
        .enumerate()
        {
            image::imageops::replace(
                &mut eye_v16_ablation,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        eye_v16_ablation.save(output.join("face-refinement-eye-v16-ablation-board.png"))?;
        // after | eye-lid | eye-tone | eye-refined full-face ablation strip
        let mut eye_ablation = image::RgbaImage::new(TILE * 4, TILE);
        for (i, label) in ["after", "eye-lid", "eye-tone", "eye-refined"]
            .iter()
            .enumerate()
        {
            image::imageops::replace(
                &mut eye_ablation,
                &small(find(label)),
                i64::from(TILE) * i as i64,
                0,
            );
        }
        eye_ablation.save(output.join("face-refinement-eye-highlight-ablation-board.png"))?;

        // Full-resolution crops: UE | before | after at 1280, cropped then hstacked.
        let ue_1280 = image::open(&ue_path)?.to_rgba8();
        if ue_1280.dimensions() == (RENDER_SIZE, RENDER_SIZE) {
            let crop_boxes: [(&str, (u32, u32, u32, u32)); 3] = [
                ("eyes", (340, 440, 600, 200)),
                ("cheek", (520, 520, 360, 240)),
                ("mouth", (450, 740, 360, 220)),
            ];
            let before_image = to_image(find("before"));
            let after_image = to_image(find("after"));
            let sources: [&image::RgbaImage; 3] = [&ue_1280, &before_image, &after_image];
            for (name, (x, y, w, h)) in crop_boxes {
                let mut strip = image::RgbaImage::new(w * 3, h);
                for (i, src) in sources.iter().enumerate() {
                    let crop = image::imageops::crop_imm(*src, x, y, w, h).to_image();
                    image::imageops::replace(&mut strip, &crop, (w * i as u32) as i64, 0);
                }
                strip.save(
                    output.join(format!("face-refinement-crop-{name}-ue-before-after.png")),
                )?;
            }

            // Eye-highlight crops: both eyes at 1280 (UE | after | eye-refined).
            let eye_sources: [&image::RgbaImage; 3] =
                [&ue_1280, &after_image, &to_image(find("eye-refined"))];
            let (ex, ey, ew, eh) = (360_u32, 470, 560, 150);
            let mut eye_strip = image::RgbaImage::new(ew * 3, eh);
            for (i, src) in eye_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut eye_strip, &crop, (ew * i as u32) as i64, 0);
            }
            eye_strip
                .save(output.join("face-refinement-eye-highlight-crops-ue-before-after.png"))?;

            // 4x zoom of the viewer-right eye: UE | after | eye-refined.
            let zoom = |src: &image::RgbaImage| -> image::RgbaImage {
                let crop = image::imageops::crop_imm(src, 690, 480, 180, 130).to_image();
                image::imageops::resize(&crop, 720, 520, image::imageops::FilterType::Lanczos3)
            };
            let mut eye_zoom = image::RgbaImage::new(720 * 3, 520);
            for (i, src) in eye_sources.iter().enumerate() {
                image::imageops::replace(&mut eye_zoom, &zoom(src), 720 * i as i64, 0);
            }
            eye_zoom.save(output.join("face-refinement-eye-highlight-zoom-ue-before-after.png"))?;

            // 4x zoom ablation: after | eye-lid | eye-tone | eye-refined.
            let mut eye_zoom_ablation = image::RgbaImage::new(720 * 4, 520);
            for (i, label) in ["after", "eye-lid", "eye-tone", "eye-refined"]
                .iter()
                .enumerate()
            {
                let src = to_image(find(label));
                image::imageops::replace(&mut eye_zoom_ablation, &zoom(&src), 720 * i as i64, 0);
            }
            eye_zoom_ablation
                .save(output.join("face-refinement-eye-highlight-zoom-ablation.png"))?;

            // Round 10 eye-v2 crops: UE | eye-refined | eye-refined-lashes,
            // both eyes at 1:1 and the viewer-right eye at 4x.
            let eye_refined_image = to_image(find("eye-refined"));
            let lashes_image = to_image(find("eye-refined-lashes"));
            let v2_sources: [&image::RgbaImage; 3] = [&ue_1280, &eye_refined_image, &lashes_image];
            let mut v2_crop = image::RgbaImage::new(ew * 3, eh);
            for (i, src) in v2_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut v2_crop, &crop, (ew * i as u32) as i64, 0);
            }
            v2_crop.save(output.join("face-refinement-eye-v2-crops.png"))?;
            let mut v2_zoom = image::RgbaImage::new(720 * 3, 520);
            for (i, src) in v2_sources.iter().enumerate() {
                image::imageops::replace(&mut v2_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v2_zoom.save(output.join("face-refinement-eye-v2-zoom.png"))?;

            // Round 11 eye-strands crops: UE | eye-refined | eye-refined-strands.
            let strands_image = to_image(find("eye-refined-strands"));
            let strand_sources: [&image::RgbaImage; 3] =
                [&ue_1280, &eye_refined_image, &strands_image];
            let mut strand_crop = image::RgbaImage::new(ew * 3, eh);
            for (i, src) in strand_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut strand_crop, &crop, (ew * i as u32) as i64, 0);
            }
            strand_crop.save(output.join("face-refinement-eye-strands-crops.png"))?;
            let mut strand_zoom = image::RgbaImage::new(720 * 3, 520);
            for (i, src) in strand_sources.iter().enumerate() {
                image::imageops::replace(&mut strand_zoom, &zoom(src), 720 * i as i64, 0);
            }
            strand_zoom.save(output.join("face-refinement-eye-strands-zoom.png"))?;

            // Round 12 eye-v12 crops: UE | eye-refined | eye-refined-v12.
            let v12_image = to_image(find("eye-refined-v12"));
            let v12_sources: [&image::RgbaImage; 3] = [&ue_1280, &eye_refined_image, &v12_image];
            let mut v12_crop = image::RgbaImage::new(ew * 3, eh);
            for (i, src) in v12_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut v12_crop, &crop, (ew * i as u32) as i64, 0);
            }
            v12_crop.save(output.join("face-refinement-eye-v12-crops.png"))?;
            let mut v12_zoom = image::RgbaImage::new(720 * 3, 520);
            for (i, src) in v12_sources.iter().enumerate() {
                image::imageops::replace(&mut v12_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v12_zoom.save(output.join("face-refinement-eye-v12-zoom.png"))?;

            // Round 12 socket AO: 4-panel crop UE | eye-refined | v12 | v12-socket.
            let socket_image = to_image(find("eye-refined-v12-socket"));
            let socket_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &eye_refined_image, &v12_image, &socket_image];
            let mut socket_crop = image::RgbaImage::new(ew * 4, eh);
            for (i, src) in socket_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut socket_crop, &crop, (ew * i as u32) as i64, 0);
            }
            socket_crop.save(output.join("face-refinement-eye-v12-socket-crops.png"))?;
            let mut socket_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in socket_sources.iter().enumerate() {
                image::imageops::replace(&mut socket_zoom, &zoom(src), 720 * i as i64, 0);
            }
            socket_zoom.save(output.join("face-refinement-eye-v12-socket-zoom.png"))?;

            // Round 13 v13 crops: UE | eye-refined | v12-socket | v13.
            let v13_image = to_image(find("eye-refined-v13"));
            let v13_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &eye_refined_image, &socket_image, &v13_image];
            let mut v13_crop = image::RgbaImage::new(ew * 4, eh);
            for (i, src) in v13_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut v13_crop, &crop, (ew * i as u32) as i64, 0);
            }
            v13_crop.save(output.join("face-refinement-eye-v13-crops.png"))?;
            let mut v13_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in v13_sources.iter().enumerate() {
                image::imageops::replace(&mut v13_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v13_zoom.save(output.join("face-refinement-eye-v13-zoom.png"))?;

            // Round 14 v14: UE | eye-refined | v13 | v14.
            let v14_image = to_image(find("eye-refined-v14"));
            let v14_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &eye_refined_image, &v13_image, &v14_image];
            let mut v14_crop = image::RgbaImage::new(ew * 4, eh);
            for (i, src) in v14_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut v14_crop, &crop, (ew * i as u32) as i64, 0);
            }
            v14_crop.save(output.join("face-refinement-eye-v14-crops.png"))?;
            let mut v14_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in v14_sources.iter().enumerate() {
                image::imageops::replace(&mut v14_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v14_zoom.save(output.join("face-refinement-eye-v14-zoom.png"))?;

            // Round 15 v15: UE | eye-refined | v14 | v15.
            let v15_image = to_image(find("eye-refined-v15"));
            let v15_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &eye_refined_image, &v14_image, &v15_image];
            let mut v15_crop = image::RgbaImage::new(ew * 4, eh);
            for (i, src) in v15_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut v15_crop, &crop, (ew * i as u32) as i64, 0);
            }
            v15_crop.save(output.join("face-refinement-eye-v15-crops.png"))?;
            let mut v15_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in v15_sources.iter().enumerate() {
                image::imageops::replace(&mut v15_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v15_zoom.save(output.join("face-refinement-eye-v15-zoom.png"))?;

            // Round 16: UE | before | v15 | v16.
            let before_image = to_image(find("before"));
            let v16_image = to_image(find("eye-refined-v16"));
            let v16_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &before_image, &v15_image, &v16_image];
            let mut v16_crop = image::RgbaImage::new(ew * 4, eh);
            for (i, src) in v16_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut v16_crop, &crop, (ew * i as u32) as i64, 0);
            }
            v16_crop.save(output.join("face-refinement-eye-v16-crops.png"))?;
            let mut v16_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in v16_sources.iter().enumerate() {
                image::imageops::replace(&mut v16_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v16_zoom.save(output.join("face-refinement-eye-v16-zoom.png"))?;

            // Round 18 iris detail: UE | before | v16 | v18.
            let v18_image = to_image(find("eye-refined-v18"));
            let v18_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &before_image, &v16_image, &v18_image];
            let mut v18_crop = image::RgbaImage::new(ew * 4, eh);
            for (i, src) in v18_sources.iter().enumerate() {
                let crop = image::imageops::crop_imm(*src, ex, ey, ew, eh).to_image();
                image::imageops::replace(&mut v18_crop, &crop, (ew * i as u32) as i64, 0);
            }
            v18_crop.save(output.join("face-refinement-eye-v18-crops.png"))?;
            let mut v18_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in v18_sources.iter().enumerate() {
                image::imageops::replace(&mut v18_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v18_zoom.save(output.join("face-refinement-eye-v18-zoom.png"))?;

            // Tight iris-detail zoom (viewer-right iris, 6x): v16 | v18.
            let iris_zoom = |src: &image::RgbaImage| -> image::RgbaImage {
                let crop = image::imageops::crop_imm(src, 716, 514, 116, 72).to_image();
                image::imageops::resize(&crop, 696, 432, image::imageops::FilterType::Lanczos3)
            };
            let mut iris_detail_zoom = image::RgbaImage::new(696 * 2, 432);
            image::imageops::replace(&mut iris_detail_zoom, &iris_zoom(&v16_image), 0, 0);
            image::imageops::replace(&mut iris_detail_zoom, &iris_zoom(&v18_image), 696, 0);
            iris_detail_zoom.save(output.join("face-refinement-eye-v18-iris-zoom.png"))?;

            // Round 37: UE | before | v18 | authored v37.
            let v37_image = to_image(find("eye-refined-v37-authored"));
            let v37_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &before_image, &v18_image, &v37_image];
            let mut v37_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in v37_sources.iter().enumerate() {
                image::imageops::replace(&mut v37_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v37_zoom.save(output.join("face-refinement-eye-v37-authored-zoom.png"))?;
            let v38_image = to_image(find("eye-refined-v38-cal"));
            let v38_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &before_image, &v18_image, &v38_image];
            let mut v38_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in v38_sources.iter().enumerate() {
                image::imageops::replace(&mut v38_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v38_zoom.save(output.join("face-refinement-eye-v38-zoom.png"))?;
            let v55_image = to_image(find("eye-refined-v55-authored-bake-normal"));
            let v40_image = to_image(find("eye-refined-v40-authored-iris"));
            let v55_sources: [&image::RgbaImage; 4] =
                [&ue_1280, &v18_image, &v40_image, &v55_image];
            let mut v55_zoom = image::RgbaImage::new(720 * 4, 520);
            for (i, src) in v55_sources.iter().enumerate() {
                image::imageops::replace(&mut v55_zoom, &zoom(src), 720 * i as i64, 0);
            }
            v55_zoom.save(output.join("face-refinement-eye-v55-authored-eye-zoom.png"))?;
            // Eye-band measurements: same boxes as the diagnosis in
            // docs/persona/face-refinement.md.
            print_eye_stats("UE", &ue_1280);
            for label in [
                "after",
                "eye-tone",
                "eye-lid",
                "eye-refined",
                "eye-refined-lashes",
                "eye-refined-strands",
                "eye-refined-s8",
                "eye-refined-soft-strands",
                "eye-refined-v12",
                "eye-refined-v12-socket",
                "eye-refined-v12-brows",
                "eye-refined-v13",
                "eye-refined-v14",
                "eye-refined-v15",
                "eye-refined-v16-brow",
                "eye-refined-v16-hf",
                "eye-refined-v16",
                "eye-refined-v18",
                "eye-refined-v37-authored-eye",
                "eye-refined-v37-authored",
            ] {
                print_eye_stats(label, &to_image(find(label)));
            }
            print_eye_band_v2("UE", &ue_1280);
            for label in [
                "after",
                "eye-refined",
                "eye-refined-lashes",
                "eye-refined-strands",
                "eye-refined-s8",
                "eye-refined-soft-strands",
                "eye-refined-v12",
                "eye-refined-v12-socket",
                "eye-refined-v12-brows",
                "eye-refined-v13",
                "eye-refined-v14",
                "eye-refined-v15",
                "eye-refined-v16-brow",
                "eye-refined-v16-hf",
                "eye-refined-v16",
                "eye-refined-v18",
                "eye-refined-v37-authored-eye",
                "eye-refined-v37-authored",
            ] {
                print_eye_band_v2(label, &to_image(find(label)));
            }
            print_hf_stats("UE", &ue_1280);
            for (label, rgba) in &tiles {
                print_hf_stats(label, &to_image(rgba));
            }
            print_brow_stats("UE", &ue_1280);
            for (label, rgba) in &tiles {
                print_brow_stats(label, &to_image(rgba));
            }
            print_iris_stats("UE", &ue_1280);
            for (label, rgba) in &tiles {
                print_iris_stats(label, &to_image(rgba));
            }
            for label in [
                "eye-refined-v38-pupil-only",
                "eye-refined-v38-sclera-only",
                "eye-refined-v38-cal",
                "eye-refined-v40-authored-iris",
                "eye-refined-v55-authored-bake",
                "eye-refined-v55-authored-bake-normal",
                "eye-refined-v38-jaw-clay",
                "eye-refined-v38-jaw-authored-teeth",
            ] {
                let image = to_image(find(label));
                print_eye_stats(label, &image);
                print_eye_band_v2(label, &image);
            }
        }
        Ok(())
    })();
    result?;

    println!("boards written under {}", output.display());
    Ok(())
}

/// Eye-band measurements used by the face-refinement docs: sclera-like area
/// (bright, low-chroma), its mean colour, and the near-white/clipped
/// catchlight footprint. All coordinates are in the 1280x1280 parity frame.
fn print_eye_stats(label: &str, image: &image::RgbaImage) {
    let w = RENDER_SIZE as usize;
    let raw = image.as_raw();
    let mut sclera_n = 0usize;
    let mut sclera_sum = [0u64; 3];
    let mut near_white = 0usize;
    let mut peak = (0u32, 0u32, 0u32);
    let mut band_sum = 0u64;
    let mut band_n = 0u64;
    for y in EYE_BAND_Y0..EYE_BAND_Y1 {
        for x in EYE_BAND_X0..EYE_BAND_X1 {
            let (y, x) = (y as usize, x as usize);
            let i = (y * w + x) * 4;
            let (r, g, b) = (raw[i], raw[i + 1], raw[i + 2]);
            let mn = r.min(g).min(b);
            band_sum += u64::from(r) + u64::from(g) + u64::from(b);
            band_n += 1;
            if is_sclera_like([r, g, b]) {
                sclera_n += 1;
                sclera_sum[0] += u64::from(r);
                sclera_sum[1] += u64::from(g);
                sclera_sum[2] += u64::from(b);
            }
            if mn >= 245 {
                near_white += 1;
            }
            let sum = u32::from(r) + u32::from(g) + u32::from(b);
            if sum > peak.0 {
                peak = (sum, x as u32, y as u32);
            }
        }
    }
    let mean = |sum: u64| {
        if sclera_n > 0 {
            sum as f64 / sclera_n as f64
        } else {
            0.0
        }
    };
    println!(
        "eye-band {label}: sclera-like n={sclera_n} mean=({:.1},{:.1},{:.1}), near-white(all>=245) n={near_white}, peak sum {}/765 at ({},{}), band mean RGB {:.1}",
        mean(sclera_sum[0]),
        mean(sclera_sum[1]),
        mean(sclera_sum[2]),
        peak.0,
        peak.1,
        peak.2,
        band_sum as f64 / (band_n as f64 * 3.0)
    );
}

/// The Round-9 eye-band "sclera-like" classifier: bright, low-chroma pixels.
fn is_sclera_like(rgb: [u8; 3]) -> bool {
    let mx = rgb[0].max(rgb[1]).max(rgb[2]);
    let mn = rgb[0].min(rgb[1]).min(rgb[2]);
    mx > 100 && mx - mn < 45
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EyeBandComponentV2 {
    pixels: usize,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl EyeBandComponentV2 {
    fn width(self) -> u32 {
        self.x1 - self.x0 + 1
    }

    fn height(self) -> u32 {
        self.y1 - self.y0 + 1
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct EyeBandSideV2 {
    /// All sclera-like pixels on this side, including fragments smaller than
    /// `EYE_COMPONENT_MIN_PIXELS`.
    sclera_like: usize,
    /// 4-connected components with at least `EYE_COMPONENT_MIN_PIXELS` pixels,
    /// ordered by descending size.
    components: Vec<EyeBandComponentV2>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct EyeLidStripV2 {
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    mean_luma: f64,
    fraction_below_60: f64,
}

/// Eye-band gate v2: the aggregate sclera-like count is shadow-confounded, so
/// it is split into the viewer-right (lit) and viewer-left (shadow) eyes and
/// resolved into connected components/bboxes. A lid-strip luma statistic sits
/// immediately above the lit-eye sclera (the missing lash-line signal).
#[derive(Clone, Debug, PartialEq)]
struct EyeBandV2 {
    lit_right: EyeBandSideV2,
    shadow_left: EyeBandSideV2,
    lit_lid_strip: Option<EyeLidStripV2>,
}

fn eye_band_v2(image: &image::RgbaImage) -> EyeBandV2 {
    let roi_w = (EYE_BAND_X1 - EYE_BAND_X0) as usize;
    let roi_h = (EYE_BAND_Y1 - EYE_BAND_Y0) as usize;
    let mut mask = vec![false; roi_w * roi_h];
    for ly in 0..roi_h {
        for lx in 0..roi_w {
            let p = image.get_pixel(EYE_BAND_X0 + lx as u32, EYE_BAND_Y0 + ly as u32);
            mask[ly * roi_w + lx] = is_sclera_like([p[0], p[1], p[2]]);
        }
    }

    let mut visited = vec![false; roi_w * roi_h];
    let mut components = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![start];
        let (mut pixels, mut x0, mut y0, mut x1, mut y1) = (0usize, u32::MAX, u32::MAX, 0u32, 0u32);
        while let Some(index) = stack.pop() {
            let lx = index % roi_w;
            let ly = index / roi_w;
            let gx = EYE_BAND_X0 + lx as u32;
            let gy = EYE_BAND_Y0 + ly as u32;
            pixels += 1;
            x0 = x0.min(gx);
            y0 = y0.min(gy);
            x1 = x1.max(gx);
            y1 = y1.max(gy);
            for (nx, ny) in [
                (lx.wrapping_sub(1), ly),
                (lx + 1, ly),
                (lx, ly.wrapping_sub(1)),
                (lx, ly + 1),
            ] {
                if nx >= roi_w || ny >= roi_h {
                    continue;
                }
                let next = ny * roi_w + nx;
                if mask[next] && !visited[next] {
                    visited[next] = true;
                    stack.push(next);
                }
            }
        }
        if pixels >= EYE_COMPONENT_MIN_PIXELS {
            components.push(EyeBandComponentV2 {
                pixels,
                x0,
                y0,
                x1,
                y1,
            });
        }
    }
    components.sort_by(|a, b| {
        b.pixels
            .cmp(&a.pixels)
            .then(a.y0.cmp(&b.y0))
            .then(a.x0.cmp(&b.x0))
    });

    let mut lit_right = EyeBandSideV2::default();
    let mut shadow_left = EyeBandSideV2::default();
    for (index, &is_sclera) in mask.iter().enumerate() {
        if !is_sclera {
            continue;
        }
        let gx = EYE_BAND_X0 + (index % roi_w) as u32;
        if gx >= EYE_BAND_MIDLINE {
            lit_right.sclera_like += 1;
        } else {
            shadow_left.sclera_like += 1;
        }
    }
    for component in components {
        if component.x0 + component.x1 >= EYE_BAND_MIDLINE * 2 {
            lit_right.components.push(component);
        } else {
            shadow_left.components.push(component);
        }
    }

    // The lid strip uses the sclera-like union's x span and top row on the lit
    // side: mean luma of the 6 rows immediately above the top sclera-like row.
    let mut lit_x0 = u32::MAX;
    let mut lit_x1 = 0u32;
    let mut lit_top = u32::MAX;
    for (index, &is_sclera) in mask.iter().enumerate() {
        if !is_sclera {
            continue;
        }
        let gx = EYE_BAND_X0 + (index % roi_w) as u32;
        if gx < EYE_BAND_MIDLINE {
            continue;
        }
        let gy = EYE_BAND_Y0 + (index / roi_w) as u32;
        lit_x0 = lit_x0.min(gx);
        lit_x1 = lit_x1.max(gx);
        lit_top = lit_top.min(gy);
    }
    let lit_lid_strip = (lit_top < u32::MAX).then(|| {
        let y1 = lit_top;
        let y0 = y1.saturating_sub(EYE_LID_STRIP_ROWS).max(EYE_BAND_Y0);
        let mut luma_sum = 0.0_f64;
        let mut below_60 = 0usize;
        let mut count = 0usize;
        for y in y0..y1 {
            for x in lit_x0..=lit_x1 {
                let p = image.get_pixel(x, y);
                let luma =
                    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
                luma_sum += luma;
                count += 1;
                if luma < 60.0 {
                    below_60 += 1;
                }
            }
        }
        EyeLidStripV2 {
            x0: lit_x0,
            x1: lit_x1,
            y0,
            y1,
            mean_luma: luma_sum / count.max(1) as f64,
            fraction_below_60: below_60 as f64 / count.max(1) as f64,
        }
    });

    EyeBandV2 {
        lit_right,
        shadow_left,
        lit_lid_strip,
    }
}

fn format_eye_side_v2(side: &EyeBandSideV2) -> String {
    let components = side
        .components
        .iter()
        .map(|c| {
            format!(
                "{}px {}x{}@({},{})-({},{})",
                c.pixels,
                c.width(),
                c.height(),
                c.x0,
                c.y0,
                c.x1,
                c.y1
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    format!("n={} comps=[{}]", side.sclera_like, components)
}

/// Prints the eye-band gate v2 line: per-eye totals/components/bboxes and the
/// lit-eye lid-strip luma. The old aggregate `eye-band` line is kept above it
/// for continuity, but the aggregate is shadow-confounded (see P1).
fn print_eye_band_v2(label: &str, image: &image::RgbaImage) {
    let v2 = eye_band_v2(image);
    let lid = match v2.lit_lid_strip {
        Some(s) => format!(
            "lid-strip ({} rows) mean={:.1} frac<60={:.2} box=({},{})-({},{})",
            s.y1 - s.y0,
            s.mean_luma,
            s.fraction_below_60,
            s.x0,
            s.y0,
            s.x1,
            s.y1
        ),
        None => "lid-strip n/a".to_string(),
    };
    println!(
        "eye-band-v2 {label}: lit-right {} shadow-left {} {}",
        format_eye_side_v2(&v2.lit_right),
        format_eye_side_v2(&v2.shadow_left),
        lid
    );
}

fn luma_at(image: &image::RgbaImage, x: u32, y: u32) -> f64 {
    let p = image.get_pixel(x, y);
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

/// Mean absolute 4-neighbour Laplacian of luma in a half-open box (the
/// documented HF metric, cheek (790,570)-(850,650), forehead (560,300)-(700,400)).
fn box_hf(image: &image::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let lap = 4.0 * luma_at(image, x, y)
                - luma_at(image, x - 1, y)
                - luma_at(image, x + 1, y)
                - luma_at(image, x, y - 1)
                - luma_at(image, x, y + 1);
            sum += lap.abs();
            count += 1;
        }
    }
    sum / count.max(1) as f64
}

fn print_hf_stats(label: &str, image: &image::RgbaImage) {
    println!(
        "eye-hf {label}: cheek {:.2} forehead {:.2}",
        box_hf(image, 790, 570, 850, 650),
        box_hf(image, 560, 300, 700, 400),
    );
}

/// Round-18 iris-detail proxy: fixed 28x31 px boxes over the two irises
/// (viewer-right 735,528-763,559; viewer-left 488,528-516,559). `HF` is the
/// same mean |4-neighbour Laplacian| luma as `box_hf`; not a UE-aligned gate.
fn print_iris_stats(label: &str, image: &image::RgbaImage) {
    for (side, x0, y0, x1, y1) in [
        ("lit-right", 735_u32, 528_u32, 763_u32, 559_u32),
        ("shadow-left", 488_u32, 528_u32, 516_u32, 559_u32),
    ] {
        let mut sum = 0.0_f64;
        let mut count = 0_usize;
        for y in y0..y1 {
            for x in x0..x1 {
                sum += luma_at(image, x, y);
                count += 1;
            }
        }
        println!(
            "iris-detail {label} {side}: mean={:.1} HF={:.2} box=({},{} )-({},{})",
            sum / count.max(1) as f64,
            box_hf(image, x0, y0, x1, y1),
            x0,
            y0,
            x1,
            y1
        );
    }
}

fn to_image(rgba: &[u8]) -> image::RgbaImage {
    image::RgbaImage::from_raw(RENDER_SIZE, RENDER_SIZE, rgba.to_vec()).expect("tile")
}

fn build_surface<F>(
    document: &DnaV28Document,
    geometry: &DnaV28Geometry,
    skinned: &DnaV28SkinnedGeometry,
    reverse: bool,
    select: F,
) -> Result<SurfaceMesh, Box<dyn std::error::Error>>
where
    F: Fn(&str) -> bool,
{
    let mut target = SurfaceMesh::default();
    for skinned_mesh in &skinned.meshes {
        let mesh_index = usize::from(skinned_mesh.mesh_index);
        let name = document
            .definition
            .mesh_names
            .get(mesh_index)
            .map_or("?", String::as_str);
        if !select(name) {
            continue;
        }
        let mesh = geometry
            .meshes
            .get(mesh_index)
            .ok_or("skinned mesh index out of range")?;
        let layout_positions = skinned_mesh.layout_positions(mesh);
        append_surface(
            &mut target,
            mesh,
            &layout_positions,
            &skinned_mesh.normals,
            reverse,
        )?;
    }
    Ok(target)
}

fn append_surface(
    target: &mut SurfaceMesh,
    mesh: &DnaV28MeshGeometry,
    layout_positions: &[[f32; 3]],
    layout_normals: &[[f32; 3]],
    reverse: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if layout_positions.len() != mesh.vertex_layouts.len()
        || layout_normals.len() != mesh.vertex_layouts.len()
    {
        return Err(io::Error::other("layout attribute count mismatch").into());
    }
    let base = u32::try_from(target.positions.len())?;
    for (index, layout) in mesh.vertex_layouts.iter().enumerate() {
        let position = layout_positions[index];
        target.positions.push(convert_position(position));
        let normal = layout_normals[index];
        target
            .normals
            .push(Vec3::new(-normal[0], normal[1], normal[2]).normalize_or(Vec3::Z));
        let uv = *mesh
            .texture_coordinates
            .get(layout.texture_coordinate_index as usize)
            .ok_or("vertex layout texture coordinate index out of range")?;
        target.uvs.push(Vec2::new(uv[0], 1.0 - uv[1]));
    }
    let layout_count = mesh.vertex_layouts.len() as u32;
    for face in &mesh.faces {
        let layout_indices = &face.layout_indices;
        if layout_indices.iter().any(|&index| index >= layout_count) {
            return Err(io::Error::other("DNA face layout index out of range").into());
        }
        for index in 2..layout_indices.len() {
            let mut triangle = [
                layout_indices[0],
                layout_indices[index - 1],
                layout_indices[index],
            ];
            if reverse {
                triangle.swap(1, 2);
            }
            target.indices.extend(triangle.map(|vertex| base + vertex));
        }
    }
    Ok(())
}

fn convert_position(position: [f32; 3]) -> Vec3 {
    Vec3::new(
        -position[0] * CM_TO_M,
        position[1] * CM_TO_M + PORTRAIT_Y_OFFSET,
        position[2] * CM_TO_M + PORTRAIT_Z_OFFSET,
    )
}

fn normal_agreement(surface: &SurfaceMesh) -> f32 {
    let computed = mesh_normals(&surface.positions, &surface.indices);
    let mut agreeing = 0usize;
    let mut total = 0usize;
    for (computed, authored) in computed.iter().zip(&surface.normals) {
        if computed.length_squared() > 0.0 && authored.length_squared() > 0.0 {
            total += 1;
            if computed.dot(*authored) > 0.0 {
                agreeing += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        agreeing as f32 / total as f32
    }
}

fn print_normals_summary(surface: &SurfaceMesh) {
    let computed = mesh_normals(&surface.positions, &surface.indices);
    let mut angles: Vec<f32> = computed
        .iter()
        .zip(&surface.normals)
        .filter_map(|(a, b)| {
            let (a, b) = (a.normalize_or_zero(), b.normalize_or_zero());
            if a.length_squared() > 0.0 && b.length_squared() > 0.0 {
                Some(a.dot(b).clamp(-1.0, 1.0).acos().to_degrees())
            } else {
                None
            }
        })
        .collect();
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f32| angles[((angles.len() - 1) as f32 * p) as usize];
    let mean = angles.iter().sum::<f32>() / angles.len() as f32;
    println!(
        "head authored-vs-smooth-normal angle: mean {:.2} deg, p50 {:.2}, p95 {:.2}, p99 {:.2}, max {:.2} (n={})",
        mean,
        pct(0.5),
        pct(0.95),
        pct(0.99),
        pct(1.0),
        angles.len()
    );
}

/// Print open boundary loops of the head mesh. The eye apertures are the two
/// loops in front of the eyeballs; their bounding box in the portrait plane is
/// the geometric eye opening this neutral bind pose gives the shader.
/// Fits the measured head eye-aperture boundary loops in eye-local normalized
/// coordinates (eyeball radius = 1) and prints the upper/lower envelope. This is
/// the geometry the eyelid cast-shadow arc in PERSONA_EYE_WGSL must match to put
/// the lid shadow on the visible eyeball instead of above the mesh opening.
fn print_eye_aperture_envelope(
    head: &SurfaceMesh,
    eye_left: &SurfaceMesh,
    eye_right: &SurfaceMesh,
) {
    use std::collections::{HashMap, HashSet};
    let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in head.indices.chunks_exact(3) {
        for i in 0..3 {
            let a = tri[i];
            let b = tri[(i + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(a, b), &count) in &counts {
        if count == 1 {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    let mut seen: HashSet<u32> = HashSet::new();
    let mut keys: Vec<u32> = adj.keys().copied().collect();
    keys.sort_unstable();
    let mut loops: Vec<Vec<u32>> = Vec::new();
    for start in keys {
        if !seen.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut comp = Vec::new();
        while let Some(v) = stack.pop() {
            comp.push(v);
            for &next in &adj[&v] {
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        loops.push(comp);
    }
    let eye_info = |mesh: &SurfaceMesh| -> (Vec3, f32) {
        let (min, max) = bounds(&mesh.positions).expect("eye bounds");
        let center = (min + max) * 0.5;
        let radius = mesh
            .positions
            .iter()
            .map(|p| (*p - center).length())
            .fold(0.0_f32, f32::max);
        (center, radius)
    };
    let (lc, lr) = eye_info(eye_left);
    let (rc, rr) = eye_info(eye_right);
    println!(
        "eye centres/radii (m): left {:?} {:.4}, right {:?} {:.4}",
        lc.to_array(),
        lr,
        rc.to_array(),
        rr
    );
    let mut printed = HashSet::new();
    for comp in &loops {
        if comp.len() != 52 {
            continue;
        }
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        );
        let mut sum_x = 0.0_f32;
        for &v in comp {
            let p = head.positions[v as usize];
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
            sum_x += p.x;
        }
        let side = if sum_x / comp.len() as f32 > 0.0 {
            1
        } else {
            -1
        };
        if !printed.insert(side) {
            continue;
        }
        let (center, radius) = if side > 0 { (rc, rr) } else { (lc, lr) };
        let mut pts: Vec<(f32, f32)> = comp
            .iter()
            .map(|&v| {
                let p = head.positions[v as usize];
                ((p.x - center.x) / radius, (p.y - center.y) / radius)
            })
            .collect();
        pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let upper = pts.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
        let lower = pts.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
        let xmax = pts.iter().map(|p| p.0.abs()).fold(0.0_f32, f32::max);
        println!(
            "eye aperture envelope (side {side}, radius {radius:.4} m): upper_y {:.3}, lower_y {:.3}, max |x| {:.3} (eyeball-radius units)",
            upper, lower, xmax
        );
        // Per-|x| bin envelopes, then a rough parabola fit for the arch.
        let mut bins: Vec<(f32, f32, f32)> = Vec::new();
        for b in 0..5 {
            let lo = 0.12 * b as f32;
            let hi = lo + 0.12;
            let mut hi_y = f32::NEG_INFINITY;
            let mut lo_y = f32::INFINITY;
            for p in &pts {
                if p.0.abs() >= lo && p.0.abs() < hi {
                    hi_y = hi_y.max(p.1);
                    lo_y = lo_y.min(p.1);
                }
            }
            if hi_y.is_finite() {
                bins.push((lo + 0.06, hi_y, lo_y));
            }
        }
        println!(
            "  |x| bin centre -> upper_y / lower_y: {}",
            bins.iter()
                .map(|(x, u, l)| format!("{x:.2}->{u:.3}/{l:.3}"))
                .collect::<Vec<_>>()
                .join("  ")
        );
    }
}

fn print_boundary_loops(surface: &SurfaceMesh) {
    use std::collections::{HashMap, HashSet};
    let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in surface.indices.chunks_exact(3) {
        for i in 0..3 {
            let a = tri[i];
            let b = tri[(i + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(a, b), &count) in &counts {
        if count == 1 {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    let mut seen: HashSet<u32> = HashSet::new();
    let mut loops: Vec<Vec<u32>> = Vec::new();
    let mut keys: Vec<u32> = adj.keys().copied().collect();
    keys.sort_unstable();
    for start in keys {
        if !seen.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut component = Vec::new();
        while let Some(v) = stack.pop() {
            component.push(v);
            for &next in &adj[&v] {
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        loops.push(component);
    }
    loops.sort_by_key(|c| std::cmp::Reverse(c.len()));
    let mut eye_loops = 0usize;
    for component in loops.iter().take(24) {
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut nz = 0.0_f32;
        let mut n = 0.0_f32;
        let mut is_loop = true;
        for &v in component {
            let p = surface.positions[v as usize];
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
            nz += p.z;
            n += 1.0;
            if adj.get(&v).map_or(0, Vec::len) != 2 {
                is_loop = false;
            }
        }
        let mid_x = (min_x + max_x) * 0.5;
        let mid_y = (min_y + max_y) * 0.5;
        let is_eye_region = mid_x.abs() < 0.06 && (1.59..1.66).contains(&mid_y) && nz / n > 0.05;
        if is_eye_region {
            eye_loops += 1;
        }
        println!(
            "  head boundary loop: {} verts, closed={}, bbox x {:.4}..{:.4} (w {:.1} mm), y {:.4}..{:.4} (h {:.1} mm), center ({:.4}, {:.4}, {:.4}), {}",
            component.len(),
            is_loop,
            min_x,
            max_x,
            (max_x - min_x) * 1000.0,
            min_y,
            max_y,
            (max_y - min_y) * 1000.0,
            mid_x,
            mid_y,
            nz / n,
            if is_eye_region { "eye aperture" } else { "" }
        );
    }
    println!(
        "head open boundary loops: {} total, {eye_loops} in the eye aperture region",
        loops.len()
    );
}

// ---------------------------------------------------------------------------
// Round 11 — owned procedural lash strands from the neutral lid-margin loops
// ---------------------------------------------------------------------------

/// Owned lash strands: deterministic, generated only from the neutral head's
/// eye-aperture boundary loops. No authored lash mesh or texture is used.
const LASH_STRAND_UPPER_PER_EYE: usize = 260;
const LASH_STRAND_LOWER_PER_EYE: usize = 80;
const LASH_STRAND_SEGMENTS: usize = 5;
const LASH_STRAND_UPPER_LENGTH_M: f32 = 0.0060;
const LASH_STRAND_LOWER_LENGTH_M: f32 = 0.0020;
const LASH_STRAND_UPPER_ROOT_WIDTH_M: f32 = 0.00062;
const LASH_STRAND_LOWER_ROOT_WIDTH_M: f32 = 0.00034;
const LASH_STRAND_TIP_WIDTH_M: f32 = 0.00004;
const LASH_STRAND_RADIUS_REF_M: f32 = 0.0133;

/// Tunable owned-strand style. Round-11 is kept as the reproducible dense
/// baseline; SOFT is the Round-12 art pass (fewer/thinner/lighter, more
/// length variation for a feathered tip edge).
#[derive(Clone, Copy)]
struct LashStrandStyle {
    upper_per_eye: usize,
    lower_per_eye: usize,
    upper_length_m: f32,
    lower_length_m: f32,
    upper_root_width_m: f32,
    lower_root_width_m: f32,
    tip_width_m: f32,
    taper_power: f32,
    upper_length_jitter_base: f32,
    upper_length_jitter_span: f32,
    lower_length_jitter_base: f32,
    lower_length_jitter_span: f32,
}

const LASH_STYLE_ROUND11: LashStrandStyle = LashStrandStyle {
    upper_per_eye: LASH_STRAND_UPPER_PER_EYE,
    lower_per_eye: LASH_STRAND_LOWER_PER_EYE,
    upper_length_m: LASH_STRAND_UPPER_LENGTH_M,
    lower_length_m: LASH_STRAND_LOWER_LENGTH_M,
    upper_root_width_m: LASH_STRAND_UPPER_ROOT_WIDTH_M,
    lower_root_width_m: LASH_STRAND_LOWER_ROOT_WIDTH_M,
    tip_width_m: LASH_STRAND_TIP_WIDTH_M,
    taper_power: 1.4,
    upper_length_jitter_base: 0.82,
    upper_length_jitter_span: 0.36,
    lower_length_jitter_base: 0.70,
    lower_length_jitter_span: 0.45,
};

const LASH_STYLE_SOFT: LashStrandStyle = LashStrandStyle {
    upper_per_eye: 170,
    lower_per_eye: 48,
    upper_length_m: 0.0052,
    lower_length_m: 0.0018,
    upper_root_width_m: 0.00034,
    lower_root_width_m: 0.00020,
    tip_width_m: 0.00003,
    taper_power: 1.2,
    upper_length_jitter_base: 0.62,
    upper_length_jitter_span: 0.58,
    lower_length_jitter_base: 0.60,
    lower_length_jitter_span: 0.65,
};

const LASH_SOFT_TINT: [f32; 4] = [0.075, 0.045, 0.030, 1.0];

/// Round-15: slightly darker than SOFT but still lighter than Round-11 keratin.
const LASH_SOFT_DENSE_TINT: [f32; 4] = [0.058, 0.034, 0.023, 1.0];

fn soft_dense_lash_submesh(strands: &SurfaceMesh) -> PersonaCharacterSubmesh<'_> {
    untextured_fiber_submesh(strands, LASH_SOFT_DENSE_TINT)
}

/// Round 15: keep the soft-feather length jitter but restore upper-lid root
/// coverage so the 6-row lid strip closes its mean gate. Denser than Round-11
/// (360 upper roots) yet with a lighter keratin tint and tapered tips.
const LASH_STYLE_SOFT_V15: LashStrandStyle = LashStrandStyle {
    upper_per_eye: 360,
    lower_per_eye: 48,
    upper_length_m: 0.0059,
    lower_length_m: 0.0018,
    upper_root_width_m: 0.00060,
    lower_root_width_m: 0.00020,
    tip_width_m: 0.00003,
    taper_power: 1.25,
    upper_length_jitter_base: 0.62,
    upper_length_jitter_span: 0.58,
    lower_length_jitter_base: 0.60,
    lower_length_jitter_span: 0.65,
};

fn lash_rand(state: &mut u64) -> f32 {
    // SplitMix64: deterministic across platforms/runs.
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Open boundary loop vertex lists of a surface: connected components of the
/// edges that belong to exactly one triangle.
fn head_boundary_loop_vertices(surface: &SurfaceMesh) -> Vec<Vec<u32>> {
    use std::collections::{HashMap, HashSet};
    let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in surface.indices.chunks_exact(3) {
        for i in 0..3 {
            let a = tri[i];
            let b = tri[(i + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_count.entry(key).or_insert(0) += 1;
        }
    }
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(a, b), &count) in &edge_count {
        if count == 1 {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    let mut seen: HashSet<u32> = HashSet::new();
    let mut keys: Vec<u32> = adj.keys().copied().collect();
    keys.sort_unstable();
    let mut loops = Vec::new();
    for start in keys {
        if !seen.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut component = Vec::new();
        while let Some(v) = stack.pop() {
            component.push(v);
            for &next in &adj[&v] {
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        loops.push(component);
    }
    loops
}

/// All vertices on the neutral head's eye-aperture boundary loop for one side
/// (the same 52-vertex loops printed by `print_eye_aperture_envelope`).
fn eye_aperture_points(surface: &SurfaceMesh, side_sign: f32) -> Vec<Vec3> {
    let mut points = Vec::new();
    for loop_vertices in head_boundary_loop_vertices(surface) {
        if loop_vertices.len() != 52 {
            continue;
        }
        let mut centroid = Vec3::ZERO;
        for &vertex in &loop_vertices {
            centroid += surface.positions[vertex as usize];
        }
        centroid /= loop_vertices.len() as f32;
        if centroid.x.abs() >= 0.06
            || !(1.59..1.66).contains(&centroid.y)
            || centroid.z <= 0.05
            || centroid.x.signum() != side_sign
        {
            continue;
        }
        points.extend(
            loop_vertices
                .iter()
                .map(|&vertex| surface.positions[vertex as usize]),
        );
    }
    points
}

/// A monotone x→y profile of the upper or lower lid margin: the max-y (upper)
/// or min-y (lower) loop point for each x. Returns the profile and mean z.
fn lid_margin_profile(points: &[Vec3], center: Vec3, upper: bool) -> (Vec<(f32, f32)>, f32) {
    let mut xy: Vec<(f32, f32)> = points
        .iter()
        .filter(|p| {
            if upper {
                p.y >= center.y
            } else {
                p.y <= center.y
            }
        })
        .map(|p| (p.x, p.y))
        .collect();
    xy.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut profile: Vec<(f32, f32)> = Vec::with_capacity(xy.len());
    for (x, y) in xy {
        if let Some(last) = profile.last_mut() {
            if (x - last.0).abs() < 0.00002 {
                if upper {
                    last.1 = last.1.max(y);
                } else {
                    last.1 = last.1.min(y);
                }
                continue;
            }
        }
        profile.push((x, y));
    }
    let z = points.iter().map(|p| p.z).sum::<f32>() / points.len().max(1) as f32;
    (profile, z)
}

fn sample_lid_y(profile: &[(f32, f32)], x: f32) -> Option<f32> {
    if profile.len() < 2 {
        return None;
    }
    let first = profile[0].0;
    let last = profile[profile.len() - 1].0;
    if x < first || x > last {
        return None;
    }
    let index = profile.partition_point(|p| p.0 <= x);
    if index == 0 {
        return Some(profile[0].1);
    }
    if index >= profile.len() {
        return Some(profile[profile.len() - 1].1);
    }
    let (x0, y0) = profile[index - 1];
    let (x1, y1) = profile[index];
    let t = ((x - x0) / (x1 - x0).max(1e-9)).clamp(0.0, 1.0);
    Some(y0 + (y1 - y0) * t)
}

/// One tapered ribbon along a quadratic curl. UVs are (u across, v along the
/// strand), so the existing hair path's bitangent tangent follows the strand.
fn append_lash_ribbon(
    out: &mut SurfaceMesh,
    root: Vec3,
    dir: Vec3,
    curl: Vec3,
    length: f32,
    root_width: f32,
    tip_width: f32,
    taper_power: f32,
    ribbon_normal: Vec3,
) {
    let base = out.positions.len() as u32;
    let mut centers = Vec::with_capacity(LASH_STRAND_SEGMENTS + 1);
    for k in 0..=LASH_STRAND_SEGMENTS {
        let s = k as f32 / LASH_STRAND_SEGMENTS as f32;
        centers.push(root + dir * (length * s) + curl * (length * s * s));
    }
    for k in 0..=LASH_STRAND_SEGMENTS {
        let s = k as f32 / LASH_STRAND_SEGMENTS as f32;
        let tangent = if k == 0 {
            centers[1] - centers[0]
        } else if k == LASH_STRAND_SEGMENTS {
            centers[k] - centers[k - 1]
        } else {
            centers[k + 1] - centers[k - 1]
        };
        let mut side = Vec3::new(-tangent.y, tangent.x, 0.0);
        if side.length_squared() < 1e-14 {
            side = Vec3::X;
        } else {
            side = side.normalize();
        }
        let half_width = 0.5 * (root_width + (tip_width - root_width) * s.powf(taper_power));
        let left = centers[k] - side * half_width;
        let right = centers[k] + side * half_width;
        out.positions.push(left);
        out.normals.push(ribbon_normal);
        out.uvs.push(Vec2::new(0.0, s));
        out.positions.push(right);
        out.normals.push(ribbon_normal);
        out.uvs.push(Vec2::new(1.0, s));
    }
    for k in 0..LASH_STRAND_SEGMENTS {
        let a = base + (k * 2) as u32;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        out.indices.extend_from_slice(&[a, c, b, b, c, d]);
    }
}

/// Generate upper and lower lash strands for one eye from its aperture loop
/// points. Roots are sampled across the lid margin's x profile; the strand
/// curves up (upper) or down (lower) and toward the viewer, fanning slightly
/// toward the outer canthus.
fn append_lash_strands_for_eye(
    out: &mut SurfaceMesh,
    points: &[Vec3],
    center: Vec3,
    radius: f32,
    side_sign: f32,
    seed: &mut u64,
) {
    append_lash_strands_for_eye_with_style(
        out,
        points,
        center,
        radius,
        side_sign,
        seed,
        &LASH_STYLE_ROUND11,
    );
}

fn append_lash_strands_for_eye_with_style(
    out: &mut SurfaceMesh,
    points: &[Vec3],
    center: Vec3,
    radius: f32,
    side_sign: f32,
    seed: &mut u64,
    style: &LashStrandStyle,
) {
    for upper in [true, false] {
        let (profile, _mean_z) = lid_margin_profile(points, center, upper);
        if profile.len() < 2 {
            continue;
        }
        // The aperture loop's z varies by ~9 mm; the frontmost loop z is the
        // eyelid rim. Roots must sit on that rim or the strand is buried in
        // the eyelid skin / behind the eyeball (measured in Round 11 debug).
        let rim_z = points.iter().map(|p| p.z).fold(f32::NEG_INFINITY, f32::max);
        let x_first = profile[0].0;
        let x_last = profile[profile.len() - 1].0;
        let n = if upper {
            style.upper_per_eye
        } else {
            style.lower_per_eye
        };
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32;
            let x_jitter = (lash_rand(seed) - 0.5) * (x_last - x_first) / n as f32 * 1.6;
            let x = (x_first + (x_last - x_first) * t + x_jitter).clamp(x_first, x_last);
            let Some(y) = sample_lid_y(&profile, x) else {
                continue;
            };
            let z_jitter = (lash_rand(seed) - 0.5) * 0.00025;
            let root = Vec3::new(
                x,
                y + if upper { 0.00005 } else { -0.00005 },
                rim_z + 0.0001 + z_jitter,
            );
            let center_weight = (2.0 * t - 1.0).abs();
            let outer = if side_sign > 0.0 { t } else { 1.0 - t };
            let (jitter_base, jitter_span) = if upper {
                (
                    style.upper_length_jitter_base,
                    style.upper_length_jitter_span,
                )
            } else {
                (
                    style.lower_length_jitter_base,
                    style.lower_length_jitter_span,
                )
            };
            let length_scale = if upper {
                (0.62 + 0.25 * outer + 0.18 * (1.0 - center_weight))
                    * (jitter_base + jitter_span * lash_rand(seed))
            } else {
                (0.60 + 0.20 * outer) * (jitter_base + jitter_span * lash_rand(seed))
            };
            let length = (if upper {
                style.upper_length_m
            } else {
                style.lower_length_m
            }) * length_scale
                * (radius / LASH_STRAND_RADIUS_REF_M).clamp(0.5, 2.0);
            let fan = (t - 0.5) * 2.0;
            // Round 11 geometry: an eyelash leaves the rim forward (+z)
            // first and only then curls up/down; a mostly-up start buried
            // the strand behind the eyelid skin (Round-11 debug z profile).
            let mut dir = if upper {
                Vec3::new(fan * 0.36, 0.28, 1.0)
            } else {
                Vec3::new(fan * 0.28, -0.28, 1.0)
            };
            dir.x += (lash_rand(seed) - 0.5) * 0.22;
            dir.z += (lash_rand(seed) - 0.5) * 0.18;
            let dir = dir.normalize_or(Vec3::Y);
            let curl = if upper {
                Vec3::new(0.0, 0.72, 0.22)
            } else {
                Vec3::new(0.0, -0.55, 0.16)
            };
            let width_scale = 0.80 + 0.40 * lash_rand(seed);
            let root_width = width_scale
                * if upper {
                    style.upper_root_width_m
                } else {
                    style.lower_root_width_m
                };
            append_lash_ribbon(
                out,
                root,
                dir,
                curl,
                length,
                root_width,
                style.tip_width_m,
                style.taper_power,
                Vec3::Z,
            );
        }
    }
}

/// Build the owned procedural lash strands for both eyes. This reads only the
/// neutral head's eye-aperture boundary loops and the eye meshes; there is no
/// authored lash texture or lash mesh input.
fn generate_lash_strands(
    head: &SurfaceMesh,
    eye_left: &SurfaceMesh,
    eye_right: &SurfaceMesh,
) -> SurfaceMesh {
    let mut out = SurfaceMesh::default();
    let mut seed: u64 = 0x5EED_1A54_0000_0001;
    for (eye, side_sign) in [(eye_left, -1.0_f32), (eye_right, 1.0_f32)] {
        let Some((min, max)) = bounds(&eye.positions) else {
            continue;
        };
        let center = (min + max) * 0.5;
        let radius = eye
            .positions
            .iter()
            .map(|p| (*p - center).length())
            .fold(0.0_f32, f32::max);
        let points = eye_aperture_points(head, side_sign);
        append_lash_strands_for_eye(&mut out, &points, center, radius, side_sign, &mut seed);
    }
    out
}

/// Round-12 art pass: the softer, lighter, fewer/ thinner-root strand style.
/// Same generator and seed as Round 11; only the LashStrandStyle differs, so
/// the Round-11 tile stays byte-identical.
fn generate_soft_lash_strands(
    head: &SurfaceMesh,
    eye_left: &SurfaceMesh,
    eye_right: &SurfaceMesh,
) -> SurfaceMesh {
    let mut out = SurfaceMesh::default();
    let mut seed: u64 = 0x5EED_1A54_0000_0001;
    for (eye, side_sign) in [(eye_left, -1.0_f32), (eye_right, 1.0_f32)] {
        let Some((min, max)) = bounds(&eye.positions) else {
            continue;
        };
        let center = (min + max) * 0.5;
        let radius = eye
            .positions
            .iter()
            .map(|p| (*p - center).length())
            .fold(0.0_f32, f32::max);
        let points = eye_aperture_points(head, side_sign);
        append_lash_strands_for_eye_with_style(
            &mut out,
            &points,
            center,
            radius,
            side_sign,
            &mut seed,
            &LASH_STYLE_SOFT,
        );
    }
    out
}

/// Round-15 upper-lash coverage pass: same generator/seed/tint as Round 12
/// SOFT, only the denser `LASH_STYLE_SOFT_V15` style differs.
fn generate_soft_dense_lash_strands(
    head: &SurfaceMesh,
    eye_left: &SurfaceMesh,
    eye_right: &SurfaceMesh,
) -> SurfaceMesh {
    let mut out = SurfaceMesh::default();
    let mut seed: u64 = 0x5EED_1A54_0000_0001;
    for (eye, side_sign) in [(eye_left, -1.0_f32), (eye_right, 1.0_f32)] {
        let Some((min, max)) = bounds(&eye.positions) else {
            continue;
        };
        let center = (min + max) * 0.5;
        let radius = eye
            .positions
            .iter()
            .map(|p| (*p - center).length())
            .fold(0.0_f32, f32::max);
        let points = eye_aperture_points(head, side_sign);
        append_lash_strands_for_eye_with_style(
            &mut out,
            &points,
            center,
            radius,
            side_sign,
            &mut seed,
            &LASH_STYLE_SOFT_V15,
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Round 13 — owned procedural eyebrow fibers from a geometric brow band
// ---------------------------------------------------------------------------

// The sampled 4K head albedo has no dark brow cluster in the band above the
// eyes (luma 118..131 across the geometric band), so Round 13 supplies both
// the brow shape and its pigment as original geometry.
const BROW_STRANDS_PER_BROW: usize = 260;
const BROW_LENGTH_M: f32 = 0.0042;
const BROW_ROOT_WIDTH_M: f32 = 0.00018;
const BROW_TIP_WIDTH_M: f32 = 0.000022;
const BROW_TAPER_POWER: f32 = 1.2;
const BROW_TINT: [f32; 4] = [0.043, 0.026, 0.016, 1.0];
const BROW_HALF_WIDTH_M: f32 = 0.0155;
const BROW_BASE_OFFSET_M: f32 = 0.0085;
const BROW_ARCH_M: f32 = 0.0028;
const BROW_HALF_THICKNESS_M: f32 = 0.0016;

/// Round-16 optional brow contour: shift the arch peak toward the outer third,
/// taper the half-thickness toward the tail, and shorten tail fibres.
#[derive(Clone, Copy)]
struct BrowContour {
    arch_shift_m: f32,
    outer_taper: f32,
    outer_length_scale: f32,
}

const BROW_CONTOUR_V13: BrowContour = BrowContour {
    arch_shift_m: 0.0,
    outer_taper: 0.0,
    outer_length_scale: 1.0,
};

const BROW_CONTOUR_V16: BrowContour = BrowContour {
    arch_shift_m: 0.0012,
    outer_taper: 0.42,
    outer_length_scale: 0.76,
};

const BROW_V16_TINT: [f32; 4] = [0.050, 0.029, 0.018, 1.0];

fn brow_outer_curve(u: f32) -> f32 {
    let t = ((u - 0.05) / 0.95).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn brow_half_thickness(u: f32, contour: &BrowContour) -> f32 {
    BROW_HALF_THICKNESS_M * (1.0 - contour.outer_taper * brow_outer_curve(u))
}

#[derive(Clone, Copy, Debug, Default)]
struct BrowStrandStats {
    strands: usize,
    attempts: usize,
    vertices: usize,
    min_clearance_m: f32,
    mean_clearance_m: f32,
}

fn brow_centerline_y_with(center: Vec3, side_sign: f32, x: f32, contour: &BrowContour) -> f32 {
    let u = ((x - center.x) * side_sign / BROW_HALF_WIDTH_M).clamp(-1.0, 1.0);
    center.y
        + BROW_BASE_OFFSET_M
        + BROW_ARCH_M * (1.0 - u * u)
        + contour.arch_shift_m * u * (1.0 - u * u)
}

fn brow_band_contains_with(p: Vec3, center: Vec3, side_sign: f32, contour: &BrowContour) -> bool {
    let u = (p.x - center.x) * side_sign / BROW_HALF_WIDTH_M;
    u.abs() <= 1.0
        && (p.y - brow_centerline_y_with(center, side_sign, p.x, contour)).abs()
            <= brow_half_thickness(u, contour)
}

fn brow_band_contains(p: Vec3, center: Vec3, side_sign: f32) -> bool {
    brow_band_contains_with(p, center, side_sign, &BROW_CONTOUR_V13)
}

/// Candidate front-facing head triangles overlapping the geometric brow band.
fn brow_band_triangle_candidates(
    head: &SurfaceMesh,
    center: Vec3,
    side_sign: f32,
    contour: &BrowContour,
) -> Vec<(usize, f32)> {
    let mut out = Vec::new();
    for (tri_index, tri) in head.indices.chunks_exact(3).enumerate() {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (head.positions[a], head.positions[b], head.positions[c]);
        let centroid = (p0 + p1 + p2) / 3.0;
        let u = (centroid.x - center.x) * side_sign;
        if u.abs() > BROW_HALF_WIDTH_M + 0.002 {
            continue;
        }
        if (centroid.y - brow_centerline_y_with(center, side_sign, centroid.x, contour)).abs()
            > brow_half_thickness(u / BROW_HALF_WIDTH_M, contour) + 0.003
        {
            continue;
        }
        if centroid.z < 0.05 {
            continue;
        }
        if (head.normals[a].z + head.normals[b].z + head.normals[c].z) / 3.0 < 0.25 {
            continue;
        }
        let area = (p1 - p0).cross(p2 - p0).length() * 0.5;
        if area > 1e-12 {
            out.push((tri_index, area));
        }
    }
    out
}

/// Generate one brow's worth of short keratin fibers by area-weighted sampling
/// of the brow-band surface triangles. Returns the mesh plus clearance stats:
/// each ribbon starts 0.12 mm above the root behind its own surface normal and
/// curls along it, so every vertex must have positive tangent-plane clearance.
fn generate_brow_strands(
    head: &SurfaceMesh,
    eye_left: &SurfaceMesh,
    eye_right: &SurfaceMesh,
) -> (SurfaceMesh, BrowStrandStats) {
    generate_brow_strands_with_contour(head, eye_left, eye_right, &BROW_CONTOUR_V13)
}

fn generate_brow_strands_with_contour(
    head: &SurfaceMesh,
    eye_left: &SurfaceMesh,
    eye_right: &SurfaceMesh,
    contour: &BrowContour,
) -> (SurfaceMesh, BrowStrandStats) {
    let mut out = SurfaceMesh::default();
    let mut stats = BrowStrandStats {
        min_clearance_m: f32::INFINITY,
        ..Default::default()
    };
    let mut seed: u64 = 0x0B20_0013_5EED_0001;
    let mut clearance_sum = 0.0_f64;
    for (eye, side_sign) in [(eye_left, -1.0_f32), (eye_right, 1.0_f32)] {
        let Some((min, max)) = bounds(&eye.positions) else {
            continue;
        };
        let center = (min + max) * 0.5;
        let candidates = brow_band_triangle_candidates(head, center, side_sign, contour);
        let total_area: f32 = candidates.iter().map(|(_, area)| area).sum();
        if total_area <= 0.0 {
            continue;
        }
        let mut accepted = 0usize;
        let mut attempts = 0usize;
        while accepted < BROW_STRANDS_PER_BROW && attempts < BROW_STRANDS_PER_BROW * 120 {
            attempts += 1;
            let mut pick = lash_rand(&mut seed) * total_area;
            let mut chosen = None;
            for &(tri_index, area) in &candidates {
                if pick <= area {
                    chosen = Some(tri_index);
                    break;
                }
                pick -= area;
            }
            let Some(tri_index) = chosen else {
                continue;
            };
            let tri = &head.indices[tri_index * 3..tri_index * 3 + 3];
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (p0, p1, p2) = (head.positions[a], head.positions[b], head.positions[c]);
            let (n0, n1, n2) = (head.normals[a], head.normals[b], head.normals[c]);
            let mut r1 = lash_rand(&mut seed);
            let mut r2 = lash_rand(&mut seed);
            if r1 + r2 > 1.0 {
                r1 = 1.0 - r1;
                r2 = 1.0 - r2;
            }
            let w0 = 1.0 - r1 - r2;
            let point = p0 * w0 + p1 * r1 + p2 * r2;
            if !brow_band_contains_with(point, center, side_sign, contour) {
                continue;
            }
            let mut normal = (n0 * w0 + n1 * r1 + n2 * r2).normalize_or(Vec3::Z);
            if normal.z < 0.0 {
                normal = -normal;
            }
            let u = ((point.x - center.x) * side_sign / BROW_HALF_WIDTH_M).clamp(-1.0, 1.0);
            let t = (u + 1.0) * 0.5;
            // Brow flow: inner hairs are more upright, the tail fans outward.
            let mut trend = Vec3::new(side_sign * (0.32 + 0.35 * t), 0.44 - 0.22 * t, 0.12);
            trend.x += (lash_rand(&mut seed) - 0.5) * 0.24;
            trend.y += (lash_rand(&mut seed) - 0.5) * 0.30;
            trend.z += (lash_rand(&mut seed) - 0.5) * 0.10;
            let mut tangent = trend - normal * trend.dot(normal);
            if tangent.length_squared() < 1e-8 {
                tangent = Vec3::X;
            } else {
                tangent = tangent.normalize();
            }
            let lift = 0.32 + (lash_rand(&mut seed) - 0.5) * 0.16;
            let dir = (tangent + normal * lift).normalize_or(Vec3::Z);
            let curl = normal * 0.12 + tangent * 0.08;
            let length = BROW_LENGTH_M
                * (0.60 + 0.65 * lash_rand(&mut seed))
                * (1.0 - (1.0 - contour.outer_length_scale) * brow_outer_curve(u));
            let root_width = BROW_ROOT_WIDTH_M * (0.75 + 0.50 * lash_rand(&mut seed));
            let root = point + normal * 0.00012;
            let first_vertex = out.positions.len();
            append_lash_ribbon(
                &mut out,
                root,
                dir,
                curl,
                length,
                root_width,
                BROW_TIP_WIDTH_M,
                BROW_TAPER_POWER,
                normal,
            );
            for vertex in &out.positions[first_vertex..] {
                // Clearance is measured from the sampled skin point (not the
                // lifted root), so the root row itself must show > 0.
                let clearance = (*vertex - point).dot(normal);
                stats.min_clearance_m = stats.min_clearance_m.min(clearance);
                clearance_sum += f64::from(clearance);
                stats.vertices += 1;
            }
            accepted += 1;
            stats.strands += 1;
        }
        stats.attempts += attempts;
    }
    stats.mean_clearance_m = if stats.vertices > 0 {
        (clearance_sum / stats.vertices as f64) as f32
    } else {
        0.0
    };
    if !stats.min_clearance_m.is_finite() {
        stats.min_clearance_m = 0.0;
    }
    (out, stats)
}

fn brow_submesh(brows: &SurfaceMesh) -> PersonaCharacterSubmesh<'_> {
    untextured_fiber_submesh(brows, BROW_TINT)
}

fn brow_v16_submesh(brows: &SurfaceMesh) -> PersonaCharacterSubmesh<'_> {
    untextured_fiber_submesh(brows, BROW_V16_TINT)
}

fn print_brow_stats(label: &str, image: &image::RgbaImage) {
    for (side, x0, y0, x1, y1) in [
        ("lit-right", 690_u32, 465_u32, 820_u32, 515_u32),
        ("shadow-left", 440_u32, 465_u32, 570_u32, 515_u32),
    ] {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        let mut dark = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let luma = luma_at(image, x, y);
                sum += luma;
                count += 1;
                if luma < 60.0 {
                    dark += 1;
                }
            }
        }
        println!(
            "brow-band {label} {side}: mean={:.1} frac<60={:.3} box=({},{} )-({},{})",
            sum / count.max(1) as f64,
            dark as f64 / count.max(1) as f64,
            x0,
            y0,
            x1,
            y1
        );
    }
}

fn bounds(positions: &[Vec3]) -> Option<(Vec3, Vec3)> {
    let mut iter = positions.iter();
    let first = *iter.next()?;
    let (mut min, mut max) = (first, first);
    for p in iter {
        min = min.min(*p);
        max = max.max(*p);
    }
    Some((min, max))
}

fn mean_srmf(image: &image::RgbaImage) -> (f32, f32) {
    let mut sum_r = 0.0_f64;
    let mut sum_g = 0.0_f64;
    let mut n = 0.0_f64;
    for pixel in image.pixels() {
        sum_r += pixel[0] as f64 / 255.0;
        sum_g += pixel[1] as f64 / 255.0;
        n += 1.0;
    }
    ((sum_r / n) as f32, (sum_g / n) as f32)
}

/// Compose the authored micro-normal detail into the green-inverted face normal.
///
/// The buffer encoding matches the shader contract of `persona_gpu.rs`: the
/// shader decodes `tex*2-1` and negates Y for top-left UVs, so a green-inverted
/// DirectX normal is the effective tangent-space normal used for shading. We
/// therefore decode both maps to effective tangent-space vectors (`+Y` = +V),
/// add `strength * micro.xy`, renormalize, and re-encode into the green-inverted
/// form the shader expects.
fn compose_micro_normal(
    base: &[u8],
    micro: &[u8],
    micro_w: u32,
    micro_h: u32,
    width: u32,
    height: u32,
    tiling: f32,
    strength: f32,
) -> Vec<u8> {
    let mut out = vec![0u8; base.len()];
    let mw = micro_w as usize;
    let mh = micro_h as usize;
    let mwf = micro_w as f32;
    let mhf = micro_h as f32;
    let w = width as usize;
    let h = height as usize;
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let bi = (y * w + x) * 4;
            let bx = base[bi] as f32 * (2.0 / 255.0) - 1.0;
            let by = 1.0 - base[bi + 1] as f32 * (2.0 / 255.0);
            let bz = base[bi + 2] as f32 * (2.0 / 255.0) - 1.0;

            let mut sx = (u * tiling * mwf).rem_euclid(mwf);
            let mut sy = (v * tiling * mhf).rem_euclid(mhf);
            let x0 = sx.floor() as usize % mw;
            let y0 = sy.floor() as usize % mh;
            sx -= sx.floor();
            sy -= sy.floor();
            let x1 = (x0 + 1) % mw;
            let y1 = (y0 + 1) % mh;
            let mut mx = 0.0_f32;
            let mut my = 0.0_f32;
            for (xi, wx) in [(x0, 1.0 - sx), (x1, sx)] {
                for (yi, wy) in [(y0, 1.0 - sy), (y1, sy)] {
                    let mi = (yi * mw + xi) * 4;
                    let weight = wx * wy;
                    mx += (micro[mi] as f32 * (2.0 / 255.0) - 1.0) * weight;
                    my += (micro[mi + 1] as f32 * (2.0 / 255.0) - 1.0) * weight;
                }
            }
            let nx = bx + strength * mx;
            let ny = by + strength * my;
            let nz = bz.max(0.08);
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            let nx = nx * inv;
            let ny = ny * inv;
            let nz = nz * inv;
            out[bi] = ((0.5 + 0.5 * nx) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[bi + 1] = ((0.5 - 0.5 * ny) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[bi + 2] = ((0.5 + 0.5 * nz) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[bi + 3] = 255;
        }
    }
    out
}

/// Box-average a normal map in vector space by `block`^2 (hand-built mip).
fn prefilter_normal_map(map: &[u8], width: u32, height: u32, block: u32) -> (Vec<u8>, u32, u32) {
    let ow = width / block;
    let oh = height / block;
    let mut out = vec![0u8; (ow * oh * 4) as usize];
    let area = (block * block) as f64;
    for by in 0..oh {
        for bx in 0..ow {
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            for y in by * block..(by + 1) * block {
                for x in bx * block..(bx + 1) * block {
                    let i = ((y * width + x) * 4) as usize;
                    sx += map[i] as f64 / 127.5 - 1.0;
                    sy += map[i + 1] as f64 / 127.5 - 1.0;
                }
            }
            let x = (sx / area) as f32;
            let y = (sy / area) as f32;
            let z = (1.0 - x * x - y * y).max(0.0).sqrt();
            let o = ((by * ow + bx) * 4) as usize;
            out[o] = ((0.5 + 0.5 * x) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[o + 1] = ((0.5 + 0.5 * y) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[o + 2] = ((0.5 + 0.5 * z) * 255.0).round().clamp(0.0, 255.0) as u8;
            out[o + 3] = 255;
        }
    }
    (out, ow, oh)
}

fn ue_directional_light_to_persona(pitch_deg: f32, yaw_deg: f32) -> [f32; 3] {
    let pitch = pitch_deg.to_radians();
    let yaw = yaw_deg.to_radians();
    let forward = [
        pitch.cos() * yaw.cos(),
        pitch.cos() * yaw.sin(),
        pitch.sin(),
    ];
    let mut direction = [-forward[0], -forward[2], -forward[1]];
    let length =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    if length > 0.0 {
        direction[0] /= length;
        direction[1] /= length;
        direction[2] /= length;
    }
    direction
}

/// The exact light rig of the verified `mc-tina-parity-light-eyes-board.png`
/// Persona panel (UE FThumbnailPreviewScene default-light approximation).
fn parity_lighting() -> PersonaStudioLightingOverride {
    PersonaStudioLightingOverride {
        key_direction: ue_directional_light_to_persona(-40.0, -144.678),
        key_intensity: 5.0,
        key_color: [1.0, 1.0, 1.0],
        fill_direction: ue_directional_light_to_persona(299.235, 144.993),
        fill_intensity: 1.0,
        fill_color: [1.0, 1.0, 1.0],
        rim_direction: ue_directional_light_to_persona(304.736, 39.84),
        rim_intensity: 0.2,
        rim_color: [1.0, 1.0, 1.0],
        ambient_scale: 1.69,
        exposure: 0.28,
        black_background: true,
    }
}

fn look_iris_rgb(look: &MhpkgLookSpec) -> [f32; 3] {
    let left = &look.eyes_settings.eye_left.iris;
    let right = &look.eyes_settings.eye_right.iris;
    let average = |l: f32, r: f32| (l + r) * 0.5;
    let tint = [
        average(left.global_tint.r, right.global_tint.r),
        average(left.global_tint.g, right.global_tint.g),
        average(left.global_tint.b, right.global_tint.b),
    ];
    let primary_value = average(left.primary_color_v, right.primary_color_v);
    let base = [0.24_f32, 0.08, 0.02];
    [
        (base[0] * tint[0] * primary_value).clamp(0.0, 1.0),
        (base[1] * tint[1] * primary_value).clamp(0.0, 1.0),
        (base[2] * tint[2] * primary_value).clamp(0.0, 1.0),
    ]
}

/// Round 38 bounded sclera calibration: preserve the authored sclera tint
/// chroma (R:G:B) but scale its Rec.709 luminance to the prior calibrated
/// target. Our `sclera_tint_rgb` is a direct multiplier, whereas the UE tint
/// input is not a direct screen-space gain, so absolute authored brightness
/// is not comparable. Returns `(gain, calibrated_rgb)`.
fn calibrate_sclera_tint_to_luma(authored: [f32; 3], target: [f32; 3]) -> (f32, [f32; 3]) {
    let gain = luma3(target) / luma3(authored).max(1e-6);
    let cal = [authored[0] * gain, authored[1] * gain, authored[2] * gain];
    (gain, cal)
}

fn luma3(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Round 40: map every numeric authored iris field (both eyes averaged) into
/// the renderer's raw authored iris uniform bundle. `pattern_id` is parsed from
/// the pattern label; `radial_blend` is the authored blend-method label.
/// 15 JSON keys / 21 leaves per iris are represented: 19 numeric components
/// (including two RGBA colours) plus the pattern and blend-method labels.
fn authored_iris_from(look: &MhpkgLookSpec) -> PersonaEyeIrisAuthored {
    let l = &look.eyes_settings.eye_left.iris;
    let r = &look.eyes_settings.eye_right.iris;
    let avg = |a: f32, b: f32| (a + b) * 0.5;
    let avg_rgba = |lc: &foreplay_persona::RgbaColor, rc: &foreplay_persona::RgbaColor| {
        [
            avg(lc.r, rc.r),
            avg(lc.g, rc.g),
            avg(lc.b, rc.b),
            avg(lc.a, rc.a),
        ]
    };
    let pattern_id = l
        .pattern
        .strip_prefix("Iris")
        .and_then(|digits| digits.parse::<u32>().ok())
        .unwrap_or(0);
    PersonaEyeIrisAuthored {
        primary_color_uv: [
            avg(l.primary_color_u, r.primary_color_u),
            avg(l.primary_color_v, r.primary_color_v),
        ],
        secondary_color_uv: [
            avg(l.secondary_color_u, r.secondary_color_u),
            avg(l.secondary_color_v, r.secondary_color_v),
        ],
        color_blend: avg(l.color_blend, r.color_blend),
        color_blend_softness: avg(l.color_blend_softness, r.color_blend_softness),
        rotation: avg(l.rotation, r.rotation),
        shadow_details: avg(l.shadow_details, r.shadow_details),
        limbal_ring_size: avg(l.limbal_ring_size, r.limbal_ring_size),
        limbal_ring_softness: avg(l.limbal_ring_softness, r.limbal_ring_softness),
        limbal_ring_color: avg_rgba(&l.limbal_ring_color, &r.limbal_ring_color),
        global_saturation: avg(l.global_saturation, r.global_saturation),
        global_tint: avg_rgba(&l.global_tint, &r.global_tint),
        pattern_id,
        radial_blend: l.blend_method.eq_ignore_ascii_case("Radial")
            && r.blend_method.eq_ignore_ascii_case("Radial"),
    }
}

/// Round 37 G4-4: transport the *authored* eye values (pupil dilation,
/// limbal ring size/darkening, sclera tint, iris shadow-detail contrast) with
/// the measured circular aperture and the round-14/18 geometry settings.
/// This is deliberately separate from the calibrated/clamped candidate look:
/// it shows what the authored look actually produces.
fn authored_eye_look(look: &MhpkgLookSpec, measured_aperture: [f32; 4]) -> PersonaEyeLookOverride {
    PersonaEyeLookOverride {
        eyelid_aperture: measured_aperture,
        iris_rim_darkening: 0.5,
        iris_collarette: 0.15,
        cornea_specular_gain: 0.45,
        socket_ao: 0.90,
        shadow_occlusion: 1.0,
        iris_detail: 1.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
        ..eye_look_from(look)
    }
}

/// Round 60: fail-closed hero-output gate. A non-empty authored missing-channel
/// warning list must not be treated as a final/hero surface. This is a pure
/// decision function (no default invents a missing source channel).
fn authored_hero_output_allowed(warnings: &[String]) -> bool {
    warnings.is_empty()
}

/// Round 37 G4-4: explicit missing-channel fallback warnings for MC Tina's
/// authored look. The values stay carried by the typed spec; the shader uses
/// the named fallback instead of inventing an authored map.
fn authored_channel_warnings(look: &MhpkgLookSpec, spec_mean: f32, rough_mean: f32) -> Vec<String> {
    let l = &look.eyes_settings.eye_left;
    vec![
        format!(
            "missing authored iris pattern map (pattern={:?}; primary UV {:?}/{:?} is a UE Iris006 picker, not an RGB/mask texture) -> procedural iris fallback with diagnostic iris_rgb from global tint + primary_color_v",
            l.iris.pattern, l.iris.primary_color_u, l.iris.primary_color_v
        ),
        "missing authored iris/cornea channel maps: color_blend, global_saturation, limbal_ring_color, limbus_color/softness, cornea.size, pupil.feather and sclera vascularity/transmission remain typed but are not consumed by the procedural eye shader".to_string(),
        "missing authored sclera/eye albedo: T_Gray_Eyes_D (1024x1024, mean gray ~155) is a generic gray default, not the Iris006 pattern; it is not bound and the procedural sclera/iris colors are used".to_string(),
        "missing authored eye normal/SRMF: no supplied eye normal or SRMF map -> no authored eye-channel texture is bound".to_string(),
        format!(
            "missing authored face SRMF map: runtime-synthesised head SRMF is not in the package; the authored T_Body_SRMF mean is used as a scalar prior (spec {:.3}/rough {:.3}); skin.roughness {:.3} applied as the roughness multiplier (no-op at 1.0)",
            spec_mean, rough_mean, look.skin_settings.skin.roughness
        ),
        "authored freckles.strength/saturation/tone_shift/mask and the eight accent regions have no per-region SkinComplexionParams counterpart; only freckles.density is carried into SkinComplexionParams (warnings retained)".to_string(),
        "missing authored teeth normal/SRMF/roughness maps -> supplied T_Gray_Teeth_D albedo is bound, with the existing neutral dielectric SRMF fallback; teeth_color and gum_color are white authored tints".to_string(),
        "T_Body_Scatter MFP map is compiled by mhpkg_material (mean ~0.511 RGB in source bytes) but the preview SSS still uses the scalar scatter_radius_mm; no per-texel MFP is shaded".to_string(),
    ]
}

fn eye_look_from(look: &MhpkgLookSpec) -> PersonaEyeLookOverride {
    let left = &look.eyes_settings.eye_left;
    let right = &look.eyes_settings.eye_right;
    let average = |l: f32, r: f32| (l + r) * 0.5;
    let sclera_tint = if left.sclera.use_custom_tint || right.sclera.use_custom_tint {
        [
            average(left.sclera.tint.r, right.sclera.tint.r),
            average(left.sclera.tint.g, right.sclera.tint.g),
            average(left.sclera.tint.b, right.sclera.tint.b),
        ]
    } else {
        [0.878, 0.837, 0.817]
    };
    PersonaEyeLookOverride {
        pupil_dilation: average(left.pupil.dilation, right.pupil.dilation),
        limbus_darkening: average(left.iris.limbal_ring_size, right.iris.limbal_ring_size),
        sclera_tint_rgb: sclera_tint,
        iris_fiber_contrast: average(left.iris.shadow_details, right.iris.shadow_details),
        eyelid_aperture: [0.62, -0.54, 0.24, 0.65],
        iris_rim_darkening: 0.0,
        iris_collarette: 0.44,
        cornea_specular_gain: 1.0,
        socket_ao: 0.0,
        shadow_occlusion: 0.0,
        iris_detail: 0.0,
        iris_authored: None,
        eye_normal_strength: 0.0,
    }
}

/// Round 38: explicit allowlist for tiles that bind the supplied authored
/// T_Gray_Teeth_D atlas. Keeping this pure helper prevents the earlier
/// label-scope miss (the jaw-authored tile fell back to clay and produced an
/// identical image).
fn uses_authored_teeth_atlas(label: &str) -> bool {
    matches!(
        label,
        "eye-refined-v37-authored" | "eye-refined-v38-jaw-authored-teeth"
    )
}

#[allow(clippy::too_many_arguments)]
fn render_tile(
    gpu: &WgpuRenderDevice,
    head: &SurfaceMesh,
    teeth: &SurfaceMesh,
    eye_left: &SurfaceMesh,
    eye_right: &SurfaceMesh,
    eye_edge: Option<&SurfaceMesh>,
    lashes: Option<&SurfaceMesh>,
    lash_strands: Option<&SurfaceMesh>,
    soft_lash_strands: Option<&SurfaceMesh>,
    dense_lash_strands: Option<&SurfaceMesh>,
    brows: Option<&SurfaceMesh>,
    brow_v16_strands: Option<&SurfaceMesh>,
    variance: bool,
    albedo: &[u8],
    normal: &[u8],
    tex_w: u32,
    tex_h: u32,
    srmf: &[u8; 4],
    complexion: &SkinComplexionParams,
    iris_rgb: [f32; 3],
    eye_look: Option<PersonaEyeLookOverride>,
    lighting: &PersonaStudioLightingOverride,
    authored_teeth_albedo: Option<(&[u8], u32, u32)>,
    teeth_tint: [f32; 4],
    eye_left_albedo: Option<(&[u8], u32, u32)>,
    eye_right_albedo: Option<(&[u8], u32, u32)>,
    eye_left_normal_map: Option<(&[u8], u32, u32)>,
    eye_right_normal_map: Option<(&[u8], u32, u32)>,
) -> Result<Vec<u8>, String> {
    let head_submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &head.positions,
            normals: &head.normals,
            uvs: &head.uvs,
            indices: &head.indices,
            albedo_rgba: Some((albedo, tex_w, tex_h)),
            normal_rgba: Some((normal, tex_w, tex_h)),
            srmf_rgba: Some((srmf, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };
    let teeth_submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &teeth.positions,
            normals: &teeth.normals,
            uvs: &teeth.uvs,
            indices: &teeth.indices,
            albedo_rgba: authored_teeth_albedo.or(Some((&CLAY_ALBEDO, 1, 1))),
            normal_rgba: None,
            srmf_rgba: Some((&CLAY_SRMF, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: teeth_tint,
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };
    let eye_edge_submesh = eye_edge.map(|edge| PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &edge.positions,
            normals: &edge.normals,
            uvs: &edge.uvs,
            indices: &edge.indices,
            albedo_rgba: Some((albedo, tex_w, tex_h)),
            normal_rgba: Some((normal, tex_w, tex_h)),
            srmf_rgba: Some((srmf, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    });
    // The authored lash surface is submitted unchanged. With no albedo/normal/
    // SRMF texture bound (`None`), it goes through `fs_persona_mesh_hair`
    // (Kajiya-Kay fiber lobes + shadowed ambient) with the constant keratin
    // tint above; this adds no fabricated texture and no new shader.
    let authored_lash_submesh = lashes.map(eyelash_submesh);
    let strand_lash_submesh = lash_strands.map(lash_strand_submesh);
    let soft_strand_submesh = soft_lash_strands.map(soft_lash_strand_submesh);
    let dense_strand_submesh = dense_lash_strands.map(soft_dense_lash_submesh);
    let brow_submesh = brows.map(brow_submesh);
    let brow_v16_submesh = brow_v16_strands.map(brow_v16_submesh);
    let mut submeshes = vec![
        head_submesh,
        teeth_submesh,
        eye_submesh(eye_left, eye_left_albedo, eye_left_normal_map),
        eye_submesh(eye_right, eye_right_albedo, eye_right_normal_map),
    ];
    if let Some(edge) = eye_edge_submesh {
        submeshes.push(edge);
    }
    if let Some(lashes) = authored_lash_submesh {
        submeshes.push(lashes);
    }
    if let Some(strands) = strand_lash_submesh {
        submeshes.push(strands);
    }
    if let Some(strands) = soft_strand_submesh {
        submeshes.push(strands);
    }
    if let Some(strands) = dense_strand_submesh {
        submeshes.push(strands);
    }
    if let Some(brows) = brow_submesh {
        submeshes.push(brows);
    }
    if let Some(brows) = brow_v16_submesh {
        submeshes.push(brows);
    }
    let mut dispatch =
        PersonaGpuFrameDispatch::from_persona(complexion, PersonaLodTier::HeroLod0, &[], &[]);
    dispatch.eye_iris_rgb = Some(iris_rgb);
    dispatch.eye_look = eye_look;
    dispatch.micro_normal_variance = variance;
    gpu.render_persona_comparison_with_lighting_rgba(
        &dispatch,
        &submeshes,
        RENDER_SIZE,
        RENDER_SIZE,
        lighting,
    )
}

fn eye_submesh<'a>(
    eye: &'a SurfaceMesh,
    albedo: Option<(&'a [u8], u32, u32)>,
    normal: Option<(&'a [u8], u32, u32)>,
) -> PersonaCharacterSubmesh<'a> {
    PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &eye.positions,
            normals: &eye.normals,
            uvs: &eye.uvs,
            indices: &eye.indices,
            albedo_rgba: albedo,
            normal_rgba: normal,
            srmf_rgba: None,
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: true,
    }
}

/// The authored `eyelashes` surface as its own opaque keratin/fiber submesh:
/// no albedo/normal/SRMF texture is bound, and the existing hair/eyelash
/// fragment path (`fs_persona_mesh_hair`) supplies the fiber shading.
fn eyelash_submesh(lashes: &SurfaceMesh) -> PersonaCharacterSubmesh<'_> {
    untextured_fiber_submesh(lashes, LASH_KERATIN_TINT)
}

/// Owned procedural lash strands: same untextured hair/fiber path, but the
/// strand-tuned keratin tint. No texture is bound.
fn lash_strand_submesh(strands: &SurfaceMesh) -> PersonaCharacterSubmesh<'_> {
    untextured_fiber_submesh(strands, LASH_STRAND_TINT)
}

/// Soft Round-12 lash strands: same hair/fiber path with the lighter keratin tint.
fn soft_lash_strand_submesh(strands: &SurfaceMesh) -> PersonaCharacterSubmesh<'_> {
    untextured_fiber_submesh(strands, LASH_SOFT_TINT)
}

fn untextured_fiber_submesh(
    mesh: &SurfaceMesh,
    base_color_tint: [f32; 4],
) -> PersonaCharacterSubmesh<'_> {
    PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &mesh.positions,
            normals: &mesh.normals,
            uvs: &mesh.uvs,
            indices: &mesh.indices,
            albedo_rgba: None,
            normal_rgba: None,
            srmf_rgba: None,
            authored_skin: None,
        },
        base_color_tint,
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: true,
        is_eye: false,
    }
}

fn describe(rgba: &[u8], size: u32) -> String {
    let mut lit = 0usize;
    let mut sum = 0u64;
    let mut sum2 = 0u64;
    for pixel in rgba.chunks_exact(4) {
        let luma = u64::from(pixel[0]) + u64::from(pixel[1]) + u64::from(pixel[2]);
        sum += luma;
        sum2 += luma * luma;
        if luma > 60 {
            lit += 1;
        }
    }
    let n = (size as usize * size as usize) as f64;
    let mean = sum as f64 / (n * 3.0);
    let var = (sum2 as f64 / (n * 3.0) - mean * mean).max(0.0);
    format!(
        "lit {:.1}%, mean RGB {:.1}, sd {:.1}",
        lit as f64 / n * 100.0,
        mean,
        var.sqrt()
    )
}

fn diff_tiles(a: &[u8], b: &[u8]) -> (usize, f64, f64) {
    let mut changed = 0usize;
    let mut sum = 0.0_f64;
    let mut max = 0.0_f64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let mut c = 0.0_f64;
        for channel in 0..3 {
            let d = (pa[channel] as f64 - pb[channel] as f64).abs();
            c += d;
            if d > max {
                max = d;
            }
        }
        if c > 6.0 {
            changed += 1;
            sum += c / 3.0;
        }
    }
    let mean = if changed > 0 {
        sum / changed as f64
    } else {
        0.0
    };
    (changed, mean, max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(image: &mut image::RgbaImage, x0: u32, y0: u32, w: u32, h: u32, rgb: [u8; 3]) {
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                image.put_pixel(x, y, image::Rgba([rgb[0], rgb[1], rgb[2], 255]));
            }
        }
    }

    #[test]
    fn sclera_classifier_matches_round9_thresholds() {
        assert!(is_sclera_like([101, 101, 101]));
        assert!(is_sclera_like([150, 120, 130]));
        assert!(!is_sclera_like([100, 100, 100]));
        assert!(!is_sclera_like([150, 100, 50]));
    }

    #[test]
    fn eye_band_v2_reports_per_eye_components_bboxes_and_lid_strip() {
        let mut image =
            image::RgbaImage::from_pixel(RENDER_SIZE, RENDER_SIZE, image::Rgba([0, 0, 0, 255]));
        // Lit (viewer-right) eye: 20x20 + 8x6 components, plus a 2x2 fragment
        // that counts in the side total but is not listed as a component.
        fill(&mut image, 700, 540, 20, 20, [200, 200, 200]);
        fill(&mut image, 724, 545, 8, 6, [200, 200, 200]);
        fill(&mut image, 740, 540, 2, 2, [180, 180, 180]);
        // Shadow (viewer-left) eye: one 20x10 component.
        fill(&mut image, 500, 545, 20, 10, [200, 200, 200]);
        // A warm block must not count as sclera-like.
        fill(&mut image, 750, 550, 10, 5, [150, 100, 50]);
        // Lid strip: the 6 rows above the lit top sclera row (540) over the
        // lit mask x span 700..=741. 12 pixels at 80, 240 pixels at 30.
        fill(&mut image, 700, 534, 42, 6, [30, 30, 30]);
        fill(&mut image, 700, 534, 12, 1, [80, 80, 80]);

        let v2 = eye_band_v2(&image);
        assert_eq!(v2.lit_right.sclera_like, 452);
        assert_eq!(v2.shadow_left.sclera_like, 200);
        assert_eq!(v2.lit_right.components.len(), 2);
        assert_eq!(
            v2.lit_right.components[0],
            EyeBandComponentV2 {
                pixels: 400,
                x0: 700,
                y0: 540,
                x1: 719,
                y1: 559,
            }
        );
        assert_eq!(v2.lit_right.components[0].width(), 20);
        assert_eq!(v2.lit_right.components[0].height(), 20);
        assert_eq!(
            v2.lit_right.components[1],
            EyeBandComponentV2 {
                pixels: 48,
                x0: 724,
                y0: 545,
                x1: 731,
                y1: 550,
            }
        );
        assert_eq!(
            v2.shadow_left.components,
            vec![EyeBandComponentV2 {
                pixels: 200,
                x0: 500,
                y0: 545,
                x1: 519,
                y1: 554,
            }]
        );

        let strip = v2.lit_lid_strip.expect("lit eye mask gives a lid strip");
        assert_eq!(
            (strip.x0, strip.x1, strip.y0, strip.y1),
            (700, 741, 534, 540)
        );
        let expected_mean = (12.0 * 80.0 + 240.0 * 30.0) / 252.0;
        assert!((strip.mean_luma - expected_mean).abs() < 1e-6);
        assert!((strip.fraction_below_60 - 240.0 / 252.0).abs() < 1e-6);
    }

    #[test]
    fn eyelash_submesh_is_opaque_hair_without_fabricated_textures() {
        let lash = SurfaceMesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            normals: vec![Vec3::Z, Vec3::Z, Vec3::Z],
            uvs: vec![Vec2::ZERO, Vec2::X, Vec2::Y],
            indices: vec![0, 1, 2],
        };
        let sub = eyelash_submesh(&lash);
        assert!(sub.is_hair_or_eyelash);
        assert!(!sub.is_eye);
        assert_eq!(sub.alpha_cutoff, 0.0);
        assert!(sub.mesh.albedo_rgba.is_none());
        assert!(sub.mesh.normal_rgba.is_none());
        assert!(sub.mesh.srmf_rgba.is_none());
        assert_eq!(sub.mesh.positions.len(), 3);
        assert_eq!(sub.mesh.indices, [0, 1, 2]);
        assert_eq!(sub.base_color_tint, LASH_KERATIN_TINT);
        assert!(sub.base_color_tint[0] < 0.1);
        assert_eq!(sub.base_color_tint[3], 1.0);
    }

    fn synthetic_eye_aperture(center: Vec3) -> Vec<Vec3> {
        (0..52)
            .map(|i| {
                let angle = i as f32 / 52.0 * std::f32::consts::TAU;
                center + Vec3::new(0.011 * angle.cos(), 0.0040 * angle.sin() + 0.0002, 0.0075)
            })
            .collect()
    }

    #[test]
    fn procedural_lash_strands_are_deterministic_bounded_and_taper_above_the_lid() {
        let center = Vec3::ZERO;
        let radius = LASH_STRAND_RADIUS_REF_M;
        let points = synthetic_eye_aperture(center);
        let mut output = SurfaceMesh::default();
        let mut seed = 0x5EED_1A54_0000_0001_u64;
        append_lash_strands_for_eye(&mut output, &points, center, radius, 1.0, &mut seed);

        let strands = LASH_STRAND_UPPER_PER_EYE + LASH_STRAND_LOWER_PER_EYE;
        let verts_per_strand = (LASH_STRAND_SEGMENTS + 1) * 2;
        let indices_per_strand = LASH_STRAND_SEGMENTS * 6;
        assert_eq!(output.positions.len(), strands * verts_per_strand);
        assert_eq!(output.normals.len(), output.positions.len());
        assert_eq!(output.uvs.len(), output.positions.len());
        assert_eq!(output.indices.len(), strands * indices_per_strand);
        assert!(
            output
                .indices
                .iter()
                .all(|&index| (index as usize) < output.positions.len())
        );
        assert!(output.positions.iter().all(|p| p.is_finite()));
        assert!(
            output
                .uvs
                .iter()
                .all(|uv| { (0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y) })
        );

        // First ribbon is the first upper-lid strand: its root is at/above the
        // lid and its tip curves further up and toward the viewer (+z).
        let root_center = (output.positions[0] + output.positions[1]) * 0.5;
        let tip_row = LASH_STRAND_SEGMENTS * 2;
        let tip_center = (output.positions[tip_row] + output.positions[tip_row + 1]) * 0.5;
        assert!(root_center.y > center.y);
        assert!(tip_center.y > root_center.y);
        assert!(tip_center.z > root_center.z);

        // Ribbon widths taper toward the tip.
        let root_width = (output.positions[0] - output.positions[1]).length();
        let tip_width = (output.positions[tip_row] - output.positions[tip_row + 1]).length();
        assert!(root_width > tip_width);
        assert!(root_width > 0.0 && tip_width > 0.0);

        // The lowest strand group is the lower-lid group: its roots sit below
        // the eye centre. (Upper 150 come first, then the lower 56.)
        let lower_root = strands - LASH_STRAND_LOWER_PER_EYE;
        let lower_vertex = lower_root * verts_per_strand;
        let lower_root_center =
            (output.positions[lower_vertex] + output.positions[lower_vertex + 1]) * 0.5;
        assert!(lower_root_center.y < center.y);

        // Same seed -> byte-identical geometry.
        let mut output_again = SurfaceMesh::default();
        let mut seed_again = 0x5EED_1A54_0000_0001_u64;
        append_lash_strands_for_eye(
            &mut output_again,
            &points,
            center,
            radius,
            1.0,
            &mut seed_again,
        );
        assert_eq!(output.positions, output_again.positions);
        assert_eq!(output.normals, output_again.normals);
        assert_eq!(output.uvs, output_again.uvs);
        assert_eq!(output.indices, output_again.indices);

        let sub = lash_strand_submesh(&output);
        assert!(sub.is_hair_or_eyelash);
        assert!(!sub.is_eye);
        assert_eq!(sub.base_color_tint, LASH_STRAND_TINT);
        assert!(sub.mesh.albedo_rgba.is_none());
        assert!(sub.mesh.normal_rgba.is_none());
        assert!(sub.mesh.srmf_rgba.is_none());
    }

    #[test]
    fn soft_lash_style_is_fewer_thinner_lighter_and_deterministic() {
        assert!(LASH_STYLE_SOFT.upper_per_eye < LASH_STYLE_ROUND11.upper_per_eye);
        assert!(LASH_STYLE_SOFT.upper_root_width_m < LASH_STYLE_ROUND11.upper_root_width_m);
        assert!(LASH_STYLE_SOFT.upper_length_m < LASH_STYLE_ROUND11.upper_length_m);
        assert!(LASH_SOFT_TINT[0] > LASH_STRAND_TINT[0]);
        assert!(LASH_SOFT_TINT[1] > LASH_STRAND_TINT[1]);
        assert!(LASH_SOFT_TINT[2] > LASH_STRAND_TINT[2]);

        let center = Vec3::ZERO;
        let points = synthetic_eye_aperture(center);
        let run = || -> SurfaceMesh {
            let mut out = SurfaceMesh::default();
            let mut seed = 0x5EED_1A54_0000_0001_u64;
            append_lash_strands_for_eye_with_style(
                &mut out,
                &points,
                center,
                LASH_STRAND_RADIUS_REF_M,
                1.0,
                &mut seed,
                &LASH_STYLE_SOFT,
            );
            out
        };
        let out = run();
        let strands = LASH_STYLE_SOFT.upper_per_eye + LASH_STYLE_SOFT.lower_per_eye;
        let verts_per_strand = (LASH_STRAND_SEGMENTS + 1) * 2;
        assert_eq!(out.positions.len(), strands * verts_per_strand);
        assert_eq!(out.indices.len(), strands * LASH_STRAND_SEGMENTS * 6);
        assert!(out.positions.iter().all(|p| p.is_finite()));
        assert_eq!(out.positions, run().positions);

        let sub = soft_lash_strand_submesh(&out);
        assert!(sub.is_hair_or_eyelash);
        assert_eq!(sub.base_color_tint, LASH_SOFT_TINT);
        assert!(sub.mesh.albedo_rgba.is_none());
    }

    #[test]
    fn v15_dense_soft_lash_style_is_deterministic_and_lighter_than_round11() {
        assert!(LASH_STYLE_SOFT_V15.upper_per_eye > LASH_STYLE_SOFT.upper_per_eye);
        assert!(LASH_STYLE_SOFT_V15.upper_root_width_m > LASH_STYLE_SOFT.upper_root_width_m);
        assert!(LASH_SOFT_DENSE_TINT[0] > LASH_STRAND_TINT[0]);
        assert!(LASH_SOFT_DENSE_TINT[0] < LASH_SOFT_TINT[0]);

        let center = Vec3::ZERO;
        let points = synthetic_eye_aperture(center);
        let run = || -> SurfaceMesh {
            let mut out = SurfaceMesh::default();
            let mut seed = 0x5EED_1A54_0000_0001_u64;
            append_lash_strands_for_eye_with_style(
                &mut out,
                &points,
                center,
                LASH_STRAND_RADIUS_REF_M,
                1.0,
                &mut seed,
                &LASH_STYLE_SOFT_V15,
            );
            out
        };
        let out = run();
        let strands = LASH_STYLE_SOFT_V15.upper_per_eye + LASH_STYLE_SOFT_V15.lower_per_eye;
        let verts_per_strand = (LASH_STRAND_SEGMENTS + 1) * 2;
        assert_eq!(out.positions.len(), strands * verts_per_strand);
        assert_eq!(out.indices.len(), strands * LASH_STRAND_SEGMENTS * 6);
        assert!(out.positions.iter().all(|p| p.is_finite()));
        assert_eq!(out.positions, run().positions);

        let sub = soft_dense_lash_submesh(&out);
        assert!(sub.is_hair_or_eyelash);
        assert_eq!(sub.base_color_tint, LASH_SOFT_DENSE_TINT);
        assert!(sub.mesh.albedo_rgba.is_none());
    }

    fn synthetic_brow_plane() -> SurfaceMesh {
        let (cols, rows) = (24_u32, 8_u32);
        let (x0, x1) = (-0.02_f32, 0.02_f32);
        let (y0, y1) = (0.004_f32, 0.018_f32);
        let mut out = SurfaceMesh::default();
        for row in 0..=rows {
            for col in 0..=cols {
                let fx = col as f32 / cols as f32;
                let fy = row as f32 / rows as f32;
                out.positions
                    .push(Vec3::new(x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy, 0.1));
                out.normals.push(Vec3::Z);
                out.uvs.push(Vec2::new(fx, fy));
            }
        }
        let stride = cols + 1;
        for row in 0..rows {
            for col in 0..cols {
                let a = row * stride + col;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                out.indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        out
    }

    #[test]
    fn procedural_brow_strands_are_deterministic_inside_band_and_never_penetrate() {
        let head = synthetic_brow_plane();
        // generate_brow_strands only reads the eye bounds for the eye centre.
        let eye = SurfaceMesh {
            positions: vec![Vec3::splat(-0.0133), Vec3::splat(0.0133)],
            ..Default::default()
        };
        let (brows, stats) = generate_brow_strands(&head, &eye, &eye);
        let expected = 2 * BROW_STRANDS_PER_BROW;
        assert_eq!(stats.strands, expected);
        assert!(stats.attempts >= stats.strands);
        assert_eq!(brows.positions.len(), stats.vertices);
        assert_eq!(brows.indices.len(), expected * LASH_STRAND_SEGMENTS * 6);
        assert!(brows.positions.iter().all(|p| p.is_finite()));
        assert!(
            brows
                .indices
                .iter()
                .all(|&index| (index as usize) < brows.positions.len())
        );
        // No-pierce proxy: every vertex is strictly in front of its root's
        // tangent plane at the sampled brow-band surface.
        assert!(
            stats.min_clearance_m > 0.0,
            "min clearance {} mm",
            stats.min_clearance_m * 1000.0
        );
        assert!(brows.positions.iter().all(|p| p.z > 0.1));
        // Roots (first ribbon row centres) stay within the geometric brow band.
        let verts_per_strand = (LASH_STRAND_SEGMENTS + 1) * 2;
        for eye_side in [-1.0_f32, 1.0_f32] {
            let center = Vec3::ZERO;
            for i in 0..BROW_STRANDS_PER_BROW {
                let start = (i + if eye_side > 0.0 {
                    BROW_STRANDS_PER_BROW
                } else {
                    0
                }) * verts_per_strand;
                let root_center = (brows.positions[start] + brows.positions[start + 1]) * 0.5;
                assert!(brow_band_contains(root_center, center, eye_side));
            }
        }
        // Determinism: same function again produces the same geometry.
        let (again, stats_again) = generate_brow_strands(&head, &eye, &eye);
        assert_eq!(brows.positions, again.positions);
        assert_eq!(brows.normals, again.normals);
        assert_eq!(brows.uvs, again.uvs);
        assert_eq!(brows.indices, again.indices);
        assert_eq!(stats_again.strands, stats.strands);

        let sub = brow_submesh(&brows);
        assert!(sub.is_hair_or_eyelash);
        assert_eq!(sub.base_color_tint, BROW_TINT);
        assert!(sub.mesh.albedo_rgba.is_none());
    }

    #[test]
    fn v16_brow_contour_moves_arch_outward_tapers_tail_and_stays_non_piercing() {
        let center = Vec3::ZERO;
        let x = 0.6 * BROW_HALF_WIDTH_M;
        let old_y = brow_centerline_y_with(center, 1.0, x, &BROW_CONTOUR_V13);
        let new_y = brow_centerline_y_with(center, 1.0, x, &BROW_CONTOUR_V16);
        assert!(new_y > old_y, "v16 arch should shift outward");
        assert!(
            brow_half_thickness(0.6, &BROW_CONTOUR_V16)
                < brow_half_thickness(0.6, &BROW_CONTOUR_V13)
        );
        assert!(
            (brow_half_thickness(-1.0, &BROW_CONTOUR_V16) - BROW_HALF_THICKNESS_M).abs() < 1e-6
        );
        assert!(BROW_V16_TINT[0] > BROW_TINT[0], "v16 brow tint is lighter");

        let head = synthetic_brow_plane();
        let eye = SurfaceMesh {
            positions: vec![Vec3::splat(-0.0133), Vec3::splat(0.0133)],
            ..Default::default()
        };
        let (base, _) = generate_brow_strands(&head, &eye, &eye);
        let (contoured, stats) =
            generate_brow_strands_with_contour(&head, &eye, &eye, &BROW_CONTOUR_V16);
        assert_eq!(stats.strands, 2 * BROW_STRANDS_PER_BROW);
        assert_eq!(contoured.positions.len(), stats.vertices);
        assert!(stats.min_clearance_m > 0.0);
        assert_ne!(base.positions, contoured.positions);
        assert!(contoured.positions.iter().all(|p| p.z > 0.1));
        let (again, _) = generate_brow_strands_with_contour(&head, &eye, &eye, &BROW_CONTOUR_V16);
        assert_eq!(contoured.positions, again.positions);
        assert_eq!(contoured.indices, again.indices);

        let verts_per_strand = (LASH_STRAND_SEGMENTS + 1) * 2;
        for eye_side in [-1.0_f32, 1.0_f32] {
            for i in 0..BROW_STRANDS_PER_BROW {
                let start = (i + if eye_side > 0.0 {
                    BROW_STRANDS_PER_BROW
                } else {
                    0
                }) * verts_per_strand;
                let root_center =
                    (contoured.positions[start] + contoured.positions[start + 1]) * 0.5;
                assert!(brow_band_contains_with(
                    root_center,
                    center,
                    eye_side,
                    &BROW_CONTOUR_V16
                ));
            }
        }
        let sub = brow_v16_submesh(&contoured);
        assert!(sub.is_hair_or_eyelash);
        assert_eq!(sub.base_color_tint, BROW_V16_TINT);
        assert!(sub.mesh.albedo_rgba.is_none());
    }

    #[test]
    fn lash_rand_is_deterministic_and_in_unit_interval() {
        let mut a = 7_u64;
        let mut b = 7_u64;
        for _ in 0..1000 {
            let x = lash_rand(&mut a);
            assert_eq!(x, lash_rand(&mut b));
            assert!((0.0..1.0).contains(&x));
        }
    }
    #[test]
    fn round37_authored_eye_transport_and_missing_channel_warnings() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-look.json");
        let Ok(text) = fs::read_to_string(&path) else {
            eprintln!("skipping round37 authored look test: local MC Tina look JSON is absent");
            return;
        };
        let look = MhpkgLookSpec::from_json_str(&text).expect("MC Tina look JSON parses");
        let aperture = [0.302_f32, -0.470, 0.387, 0.42];
        let eye = authored_eye_look(&look, aperture);
        assert!((eye.pupil_dilation - 0.955_000_05).abs() < 1e-5);
        assert!((eye.limbus_darkening - 0.775_000_04).abs() < 1e-5);
        assert!((eye.sclera_tint_rgb[0] - 0.878_124_9).abs() < 1e-4);
        assert!((eye.sclera_tint_rgb[1] - 0.837_268_05).abs() < 1e-4);
        assert!((eye.iris_fiber_contrast - 0.999_774_6).abs() < 1e-5);
        assert_eq!(eye.eyelid_aperture, aperture);
        assert_eq!(eye.iris_detail, 1.0);
        assert_eq!(
            look.to_skin_complexion_params().freckle_density,
            0.120_000_146_3
        );
        let teeth = &look.head_model_settings.teeth.teeth_color;
        assert_eq!([teeth.r, teeth.g, teeth.b, teeth.a], [1.0; 4]);

        let warnings = authored_channel_warnings(&look, 0.602, 0.718);
        assert!(warnings.len() >= 6);
        assert!(warnings[0].contains("Iris006"));
        assert!(warnings.iter().any(|w| w.contains("T_Gray_Eyes_D")));
        assert!(warnings.iter().any(|w| w.contains("T_Gray_Teeth_D")));
        assert!(warnings.iter().any(|w| w.contains("T_Body_Scatter")));
    }
    #[test]
    fn round38_jaw_authored_teeth_tile_uses_the_atlas_allowlist() {
        assert!(uses_authored_teeth_atlas(
            "eye-refined-v38-jaw-authored-teeth"
        ));
        assert!(uses_authored_teeth_atlas("eye-refined-v37-authored"));
        assert!(!uses_authored_teeth_atlas("eye-refined-v38-jaw-clay"));
        assert!(!uses_authored_teeth_atlas("eye-refined-v18"));
    }
    #[test]
    fn round38_sclera_luma_calibration_preserves_chroma_and_gain() {
        let authored = [0.878_124_9_f32, 0.837_268_05, 0.816_839_6];
        let v18 = [0.55_f32, 0.47, 0.42];
        let (gain, cal) = calibrate_sclera_tint_to_luma(authored, v18);
        assert!((gain - 0.572_42).abs() < 2e-4);
        assert!((luma3(cal) - luma3(v18)).abs() < 1e-5);
        assert!((cal[0] / cal[1] - authored[0] / authored[1]).abs() < 1e-6);
        assert!((cal[1] / cal[2] - authored[1] / authored[2]).abs() < 1e-6);
        assert!(cal[0] > cal[1] && cal[1] > cal[2]);
    }
    #[test]
    fn round40_authored_iris_transports_all_numeric_fields() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-look.json");
        let Ok(text) = fs::read_to_string(&path) else {
            eprintln!("skipping round40 authored iris test: local MC Tina look JSON is absent");
            return;
        };
        let look = MhpkgLookSpec::from_json_str(&text).expect("MC Tina look JSON parses");
        let iris = authored_iris_from(&look);
        assert_eq!(iris.pattern_id, 6);
        assert!(iris.radial_blend);
        assert!((iris.primary_color_uv[0] - 0.861_722_35).abs() < 1e-5);
        assert!((iris.primary_color_uv[1] - 0.807_812_7).abs() < 1e-5);
        assert!((iris.secondary_color_uv[0] - 0.985_645_95).abs() < 1e-5);
        assert!((iris.secondary_color_uv[1] - 1.0).abs() < 1e-6);
        assert!((iris.color_blend - 0.837_016_46).abs() < 1e-5);
        assert!((iris.color_blend_softness - 0.5).abs() < 1e-6);
        assert_eq!(iris.rotation, 0.0);
        assert!((iris.shadow_details - 0.999_774_6).abs() < 1e-5);
        assert!((iris.limbal_ring_size - 0.775_000_04).abs() < 1e-5);
        assert!((iris.limbal_ring_softness - 0.085_848_78).abs() < 1e-5);
        assert!((iris.limbal_ring_color[0] - 0.628_124_9).abs() < 1e-5);
        assert!((iris.global_saturation - 4.0).abs() < 1e-6);
        assert!((iris.global_tint[0] - 0.995_59).abs() < 1e-4);
        assert!((iris.global_tint[2] - 0.366_984).abs() < 1e-4);
        assert_eq!(iris.global_tint[3], 1.0);
    }
    #[test]
    fn round60_missing_channel_warnings_fail_closed_hero_gate() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-look.json");
        let Ok(text) = fs::read_to_string(&path) else {
            eprintln!("skipping round60 hero gate test: local MC Tina look JSON is absent");
            return;
        };
        let look = MhpkgLookSpec::from_json_str(&text).expect("MC Tina look JSON parses");
        let warnings = authored_channel_warnings(&look, 0.602, 0.718);
        assert!(!warnings.is_empty());
        assert!(!authored_hero_output_allowed(&warnings));
        assert!(authored_hero_output_allowed(&[]));
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("missing authored iris pattern"))
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("missing authored teeth normal/SRMF"))
        );
    }
}
