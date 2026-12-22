//! Matched-camera clay board for the decoded MC Tina face DNA.
//!
//! Usage:
//!   cargo run --locked -p foreplay-render --example persona_mc_tina_clay -- \
//!     [output-directory] [face-dna] [head-albedo-png] [head-normal-png]
//!
//! Defaults point at the ignored workspace mounts:
//!   port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna
//!   port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-Head.png
//!   port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-2__5a7ff111.png
//!   port_mounts/persona-mc-tina-visual-board/
//!
//! The example saves the original neutral geometry/library board, the 2x2 pose
//! board (neutral, blink, smile, jaw-open) produced by the DNA evaluator and
//! `skin_dna_v28`, a textured clay-shaded board using the real head UVs,
//! authored/skinned normals, and the two 4K authored skin override textures,
//! and a clay-vs-hair board using the decoded C++ groom guide strands through
//! `with_hero_strands`. A final neutral full-character assembly adds the body
//! DNA LOD0, face subset, selected `CA_ARCJ_SHORTS`/`CA_tt101` cloth render
//! meshes, and the selected MessyWavy guides in the full-body lineup camera.
//! A textured full-character diagnostic then applies the real head maps and
//! the character override body albedo `Tex/Body/Body` plus the flat override
//! normal `Tex/Body/2`, and saves baked/normal/green candidates. A final
//! diagnostic compares `sim_positions_3d` with render positions and applies
//! a clearly-heuristic local BVH body-surface push-out (3.0 mm measured
//! clearance, 3.5 mm push target) to cloned cloth vertices only, with a v2
//! 4-way subdivision refinement. The final follower diagnostic renders a
//! uniform 32,768 subset of the 67,290 non-guide MessyWavy strands through
//! the same hero-strand path. This remains a geometry/surface-preview
//! comparison, not a complete appearance result.
//!
//! Round 8 correction: guide/follower hair now uses the `FHairDescription`
//! vertex widths (diameter cm -> radius m = width_cm*0.5*0.01, with the
//! engine zero-guide fallback), per-strand mean linear vertex RGB for
//! `HairStrand.tint`, `root_normal = normalize(P1-P0)`, and the source root
//! positions with no Y seat shift. See
//! `docs/persona/mhpkg-visual-board.md` and `mhpkg-groom-attrs-round8.md`.

use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

use bevy_math::{Vec2, Vec3};
use foreplay_persona::{
    HairStrand, MhpkgLookSpec, PersonaLodTier, SkinComplexionParams,
    dna_v28::{DnaV28Document, DnaV28Geometry, DnaV28MeshGeometry},
    dna_v28_eval::DnaV28Evaluator,
    dna_v28_skin::{DnaV28SkinnedGeometry, skin_dna_v28},
    face_library::{PersonaFaceId, PersonaFaceMesh, PersonaFacePose, mesh_normals},
    mhpkg_material::{
        MC_TINA_SURFACE_CHANNEL_COVERAGE, compile_baked_skin_scatter_preview,
        compile_baked_skin_srmf_preview, mc_tina_unbacked_channel_warnings,
    },
};
use foreplay_render::{
    PersonaAuthoredSkinChannels, PersonaCharacterSubmesh, PersonaGpuFrameDispatch,
    PersonaLineupEntry, PersonaMeshInput, PersonaStudioLightingOverride, WgpuRenderDevice,
    persona_portrait::{render_comparison_clay, render_library_clay},
};

const TILE: u32 = 640;
const CM_TO_M: f32 = 0.01;
/// Same fixed portrait alignment used by `persona_face_board`'s reference row:
/// after the DNA's left/up/front -> right/up/front conversion and cm -> m.
const PORTRAIT_Y_OFFSET: f32 = 0.131;
const PORTRAIT_Z_OFFSET: f32 = 0.024;

/// Round 9 per-groom seat for the MessyWavy binding only. The MessyWavy
/// `SKM_MH_Groom_Head` target is a scalp-shaped proxy authored ~14 cm higher
/// (and ~1.8 cm left) than the decoded MC Tina head; Updo/High target roots
/// are already in the MC Tina basis and take zero offset. Derived by fitting
/// the raw GroomBindingAsset rest-triangle surface to the actual decoded
/// `head_lod0_mesh` (no head_top_y/anchor guess): translation component
/// (-0.0175,-0.1416,+0.0031) m, uniform scale 1.0 from the scale/translation
/// fit. Residual is a smooth proxy-vs-skin difference (median ~4.4 mm), not
/// a rigid-equality claim. See docs/persona/mhpkg-groom-attrs-round8.md.
const MESSY_WAVY_SEAT_M: Vec3 = Vec3::new(-0.0175, -0.1416, 0.0031);

/// Fixed bounds hard-coded by `render_persona_comparison_rgba` in
/// `foreplay_render::persona_gpu`.
const PORTRAIT_BOUNDS_MIN: Vec3 = Vec3::new(-0.125, 1.431, -0.072);
const PORTRAIT_BOUNDS_MAX: Vec3 = Vec3::new(0.125, 1.764, 0.153);

const POSES: [&str; 4] = ["neutral", "blink", "smile", "jaw-open"];
/// Count a vertex as moved when its LBS displacement is above 1 micrometre in
/// the DNA's native centimetre units.
const MOVED_EPSILON_CM: f32 = 1.0e-4;

/// Same one-texel clay values `render_comparison_clay` uses. The textured head
/// keeps this SRMF constant because no verified MC Tina face SRMF is available.
const CLAY_ALBEDO: [u8; 4] = [156, 158, 162, 255];
const CLAY_SRMF: [u8; 4] = [112, 184, 255, 0];
/// Chosen by comparing the two neutral candidates rendered by this example
/// (source green channel vs inverted green). The source is a UE `TC_NORMALMAP`.
const FLIP_HEAD_NORMAL_GREEN: bool = true;
const TEXTURED_POSES: [&str; 2] = ["neutral", "jaw-open"];
/// Bounds passed to `PersonaGpuFrameDispatch::hero_strand_radii_m` for the
/// Round 8 source vertex widths. The upper bound covers the largest source
/// radius (HighPonytail max 0.0002191 m). The hero pass has its own 1e-5 m
/// lower guard, so the smallest source radii are clamped there; there is no
/// synthetic root-to-tip taper.
const SOURCE_HAIR_RADIUS_BOUNDS_M: [f32; 2] = [0.00001, 0.00025];
/// `PersonaGpuFrameDispatch` substitutes `hair_sheen.base_color` only for
/// exactly-white strands (`tint == Vec3::ONE`). Keep that fallback white so
/// an actual source-white per-strand tint is not silently recoloured; all
/// non-white strands carry their own source-derived RGB tint.
const HAIR_BASE_FALLBACK_RGB: [f32; 3] = [1.0, 1.0, 1.0];
const FULL_BODY_W: u32 = 640;
const FULL_BODY_H: u32 = 960;
/// Flat diagnostic colors (not authored cloth materials).
const BODY_ALBEDO: [u8; 4] = [184, 148, 124, 255];
const SHORTS_ALBEDO: [u8; 4] = [48, 64, 92, 255];
const TOP_ALBEDO: [u8; 4] = [196, 184, 160, 255];
/// Linear RGBA `baseColorFactor` of the Creator GLB `Tina vivi tt101` material
/// slot (material 6). The slot has no base-colour texture: its albedo is this
/// factor, so the earlier cream `TOP_ALBEDO` diagnostic was not the look.
const TOP_BASE_COLOR_FACTOR: [f32; 4] = [0.034421, 0.029389, 0.057292, 1.0];
/// 1x1 white albedo multiplied by `TOP_BASE_COLOR_FACTOR`.
const WHITE_ALBEDO: [u8; 4] = [255, 255, 255, 255];
/// Garment SRMF for the top slot (glTF roughnessFactor 1.0, metallic 0).
const CLOTH_SRMF_TOP: [u8; 4] = [128, 255, 255, 0];

struct GroomSummary {
    name: String,
    guide_strands: usize,
    guide_vertices: usize,
    source_vertices: usize,
    root_min: Vec3,
    root_max: Vec3,
}

/// Raw-control pose weights identical to `scripts/persona_riglogic_mesh.cpp`
/// and `foreplay-persona/examples/skin_dna_v28.rs`.
fn pose_control_value(pose: &str, name: &str) -> f32 {
    match pose {
        "neutral" => 0.0,
        "blink" => {
            if name.ends_with(".eyeBlinkL") || name.ends_with(".eyeBlinkR") {
                1.0
            } else {
                0.0
            }
        }
        "smile" => {
            if name.ends_with(".mouthCornerPullL") {
                0.82
            } else if name.ends_with(".mouthCornerPullR") {
                0.76
            } else if name.ends_with(".jawOpen") {
                0.16
            } else {
                0.0
            }
        }
        "jaw-open" => {
            if name.ends_with(".jawOpen") {
                0.77
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

fn is_reference_part(name: &str) -> bool {
    name.starts_with("head")
        || name.starts_with("teeth")
        || name.starts_with("eyeLeft")
        || name.starts_with("eyeRight")
}

#[derive(Default)]
struct ClayMesh {
    positions: Vec<Vec3>,
    /// DNA-authored normals carried alongside positions for a winding check.
    dna_normals: Vec<Vec3>,
    indices: Vec<u32>,
}

/// Layout-vertex mesh carrying the authored/re-skinned normals and UVs that
/// Persona's textured skin shader samples.
#[derive(Clone, Default)]
struct SurfaceMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
    /// Number of UV sets the source vertex carries (0 for synthetic meshes).
    uv_set_count: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut args = env::args().skip(1);
    let output = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace.join("port_mounts/persona-mc-tina-visual-board"));
    let face_path = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace.join("port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna"));
    let albedo_path = args.next().map(PathBuf::from).unwrap_or_else(|| {
        workspace.join("port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-Head.png")
    });
    let normal_path = args.next().map(PathBuf::from).unwrap_or_else(|| {
        workspace.join(
            "port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-2__5a7ff111.png",
        )
    });
    fs::create_dir_all(&output)?;

    let head_albedo = image::open(&albedo_path)
        .map_err(|error| io::Error::other(format!("{}: {error}", albedo_path.display())))?
        .to_rgba8();
    let (texture_width, texture_height) = head_albedo.dimensions();
    let head_normal = image::open(&normal_path)
        .map_err(|error| io::Error::other(format!("{}: {error}", normal_path.display())))?
        .to_rgba8();
    if head_normal.dimensions() != (texture_width, texture_height) {
        return Err(io::Error::other(format!(
            "head albedo is {texture_width}x{texture_height} but normal is {}x{}",
            head_normal.width(),
            head_normal.height()
        ))
        .into());
    }
    let head_albedo = head_albedo.into_raw();
    let head_normal_source = head_normal.into_raw();
    println!(
        "head albedo texture: {} ({texture_width}x{texture_height}, RGBA8 sRGB)",
        albedo_path.display()
    );
    println!(
        "head normal texture: {} ({texture_width}x{texture_height}, RGBA8 linear, UE TC_NORMALMAP)",
        normal_path.display()
    );

    let bytes = fs::read(&face_path).map_err(|error| {
        io::Error::new(error.kind(), format!("{}: {error}", face_path.display()))
    })?;
    let document = DnaV28Document::parse(&bytes)
        .map_err(|error| io::Error::other(format!("{}: {error}", face_path.display())))?;
    let descriptor = &document.descriptor;
    println!("face DNA: {}", face_path.display());
    println!(
        "descriptor: name={:?} archetype={} gender={} age={} lod_count={} translation_unit={} ({})",
        descriptor.name,
        descriptor.archetype,
        descriptor.gender,
        descriptor.age,
        descriptor.lod_count,
        descriptor.translation_unit,
        descriptor.translation_unit_name(),
    );
    let (x_axis, y_axis, z_axis) = descriptor.coordinate_system.axis_names();
    println!("dna coordinate system: x={x_axis} y={y_axis} z={z_axis}");
    if (x_axis, y_axis, z_axis) != ("left", "up", "front") {
        return Err(io::Error::other(format!(
            "this board expects a left/up/front DNA; got {x_axis}/{y_axis}/{z_axis}"
        ))
        .into());
    }
    if descriptor.translation_unit_name() != "cm" {
        return Err(io::Error::other("this board expects a centimeter DNA").into());
    }
    let winding = document.descriptor_ext.as_ref().map_or("unknown", |ext| {
        if ext.face_winding_order == 0 {
            "ccw"
        } else {
            "cw"
        }
    });
    println!("dna face winding: {winding}");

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
    if lod0.is_empty() {
        return Err(io::Error::other("DNA LOD0 has no meshes").into());
    }

    let mut head_name = None;
    for &mesh_index in &lod0 {
        let mesh = geometry.meshes.get(mesh_index).ok_or_else(|| {
            io::Error::other(format!("LOD0 mesh index {mesh_index} is out of range"))
        })?;
        let name = document
            .definition
            .mesh_names
            .get(mesh_index)
            .map_or("?", String::as_str);
        if name.starts_with("head") {
            head_name = Some(name.to_string());
        }
        let triangles: usize = mesh
            .faces
            .iter()
            .map(|face| face.layout_indices.len().saturating_sub(2))
            .sum();
        println!(
            "lod0 mesh[{mesh_index}] {name}: positions={} layouts={} normals={} faces={} triangles={triangles}",
            mesh.positions.len(),
            mesh.vertex_layouts.len(),
            mesh.normals.len(),
            mesh.faces.len(),
        );
    }
    let head_name = head_name.ok_or("no head mesh in DNA LOD0")?;
    println!("head mesh: {head_name}");

    // DNA's descriptor is left/up/front; OpenRigLogic's preview export uses
    // right/up/front, which mirrors X. Reversing triangle order compensates for
    // the reflection so outward normals stay outward; verify against the DNA's
    // authored normals instead of assuming it.
    let mut reversed = false;
    let (mut head, mut reference_subset, mut all_parts) =
        build_meshes(&document, geometry, &lod0, reversed)?;
    let mut agreement = winding_agreement(&all_parts);
    if agreement < 0.5 {
        reversed = true;
        (head, reference_subset, all_parts) = build_meshes(&document, geometry, &lod0, reversed)?;
        agreement = winding_agreement(&all_parts);
    }
    println!(
        "triangle winding: x mirrored (left->right), {} (DNA-authored normals agree with computed geometry normals on {:.1}% of layout vertices)",
        if reversed {
            "triangle order reversed"
        } else {
            "raw triangle order kept"
        },
        agreement * 100.0
    );

    print_bounds("MC Tina LOD0 head (Persona meters)", &head.positions);
    print_bounds(
        "MC Tina LOD0 head+teeth+eyes (Persona meters)",
        &reference_subset.positions,
    );
    print_bounds(
        "MC Tina LOD0 all 9 face meshes (Persona meters)",
        &all_parts.positions,
    );
    println!(
        "mesh subsets: head only; head+teeth+eyeLeft+eyeRight (same four groups as persona_face_board's reference filter); all 9 LOD0 meshes for diagnostics"
    );
    println!(
        "portrait camera fixed bounds: min={} max={} (fov 35°, yaw 2°, pitch 0.5°, fit pad y 1.02/x 1.00, target_y_bias 0.0)",
        vector(PORTRAIT_BOUNDS_MIN),
        vector(PORTRAIT_BOUNDS_MAX),
    );
    println!(
        "alignment: dna meters = (x, y, z) * 0.01 with x mirrored to right/up/front; then y+{PORTRAIT_Y_OFFSET:.3}, z+{PORTRAIT_Z_OFFSET:.3} (same fixed translation as the persona_face_board reference row)"
    );

    let (groom_strands, groom_summaries) = load_groom_guides(&workspace)?;
    println!(
        "groom guides: {} guide strands / {} guide vertices (HeroLod0 max_hair_strands 32768)",
        groom_strands.len(),
        groom_summaries
            .iter()
            .map(|summary| summary.guide_vertices)
            .sum::<usize>()
    );
    for summary in &groom_summaries {
        println!(
            "  {}: {} guide strands, {} guide vertices; Persona root bounds x {}..{} y {}..{} z {}..{}",
            summary.name,
            summary.guide_strands,
            summary.guide_vertices,
            summary.root_min.x,
            summary.root_max.x,
            summary.root_min.y,
            summary.root_max.y,
            summary.root_min.z,
            summary.root_max.z,
        );
    }
    println!(
        "groom mapping: UE x forward -> DNA z front, UE y right -> -DNA x, UE z up -> DNA y; Persona base = (ue.y*0.01, ue.z*0.01+0.131, ue.x*0.01+0.024). Round 9 per-groom seat: MessyWavy += MESSY_WAVY_SEAT_M (-0.0175,-0.1416,+0.0031) m for both guides and followers; Updo/High remain unshifted because their targets already align with the decoded head"
    );
    println!(
        "groom source attributes: per-vertex Width is diameter in cm -> radius m = width_cm * 0.5 * 0.01; zero-width guide vertices use GroomBuilder's 0.01 cm fallback; root_normal = normalize(P1-P0); tint = arithmetic mean of each strand's linear vertex RGB; hero radius bounds {SOURCE_HAIR_RADIUS_BOUNDS_M:?} (renderer floor 1e-5 m)"
    );
    println!(
        "groom alignment basis: Round 8 GroomBindingAsset closest-triangle/barycentric check is true only in the binding's own source space. Round 9 compares the raw binding target triangles with the actual decoded head_lod0_mesh: MessyWavy needs a fitted (-0.0175,-0.1416,+0.0031) m seat (frame is not an MC Tina frame); Updo/High need zero. The Round-8 universal no-shift claim is retracted."
    );

    let neutral = PersonaFacePose::Neutral.weights();
    for identity in [PersonaFaceId::Dario, PersonaFaceId::Ellis] {
        let face = PersonaFaceMesh::evaluate(identity, &neutral);
        print_bounds(
            &format!(
                "library {} neutral face mesh (Persona meters)",
                identity.name()
            ),
            &face.positions,
        );
    }

    let gpu = WgpuRenderDevice::new_or_fallback();
    println!("wgpu adapter: {}", gpu.adapter_summary());
    println!(
        "wgpu hardware accelerated: {}",
        gpu.is_hardware_accelerated()
    );

    let mut groom_start = 0usize;
    for (index, summary) in groom_summaries.iter().enumerate() {
        let groom_end = groom_start + summary.guide_strands;
        let label = ["updo-dutch-braid", "high-ponytail", "messy-wavy"]
            .get(index)
            .copied()
            .unwrap_or("groom");
        let per_groom = render_clay_with_hair(
            &gpu,
            &reference_subset.positions,
            &reference_subset.indices,
            &groom_strands[groom_start..groom_end],
            32_768,
        )
        .map_err(io::Error::other)?;
        describe_tile(
            &format!("MC Tina groom-only guide diagnostics {label}"),
            &per_groom,
        );
        let per_groom_image = tile(&format!("MC Tina groom-only guides {label}"), per_groom)?;
        let per_groom_path = output.join(format!("mc-tina-groom-{label}-only.png"));
        per_groom_image.save(&per_groom_path)?;
        println!(
            "wrote {} ({} bytes)",
            per_groom_path.display(),
            fs::metadata(&per_groom_path)?.len()
        );
        groom_start = groom_end;
    }

    let head_rgba = render_comparison_clay(&gpu, &head.positions, &head.indices, TILE)
        .map_err(io::Error::other)?;
    let reference_rgba = render_comparison_clay(
        &gpu,
        &reference_subset.positions,
        &reference_subset.indices,
        TILE,
    )
    .map_err(io::Error::other)?;
    let all_parts_rgba =
        render_comparison_clay(&gpu, &all_parts.positions, &all_parts.indices, TILE)
            .map_err(io::Error::other)?;
    let dario_rgba = render_library_clay(&gpu, PersonaFaceId::Dario, &neutral, TILE)
        .map_err(io::Error::other)?;
    let ellis_rgba = render_library_clay(&gpu, PersonaFaceId::Ellis, &neutral, TILE)
        .map_err(io::Error::other)?;

    describe_tile("MC Tina LOD0 head", &head_rgba);
    describe_tile("MC Tina LOD0 head+teeth+eyes", &reference_rgba);
    describe_tile("MC Tina LOD0 all 9 meshes", &all_parts_rgba);
    describe_tile("Library Dario neutral clay", &dario_rgba);
    describe_tile("Library Ellis neutral clay", &ellis_rgba);

    let head_tile = tile("MC Tina head", head_rgba)?;
    let reference_tile = tile("MC Tina head+teeth+eyes", reference_rgba)?;
    let all_parts_tile = tile("MC Tina all 9 meshes", all_parts_rgba)?;
    let dario_tile = tile("Dario clay", dario_rgba)?;
    let ellis_tile = tile("Ellis clay", ellis_rgba)?;

    let mut board = image::RgbaImage::new(TILE * 2, TILE * 2);
    image::imageops::replace(&mut board, &head_tile, 0, 0);
    image::imageops::replace(&mut board, &reference_tile, i64::from(TILE), 0);
    image::imageops::replace(&mut board, &dario_tile, 0, i64::from(TILE));
    image::imageops::replace(&mut board, &ellis_tile, i64::from(TILE), i64::from(TILE));

    let paths = [
        ("mc-tina-lod0-head.png", &head_tile),
        ("mc-tina-lod0-head-teeth-eyes.png", &reference_tile),
        ("mc-tina-lod0-all-parts.png", &all_parts_tile),
        ("library-dario-neutral.png", &dario_tile),
        ("library-ellis-neutral.png", &ellis_tile),
        ("mc-tina-clay-board.png", &board),
    ];
    for (name, image) in paths {
        let path = output.join(name);
        image.save(&path)?;
        println!(
            "wrote {} ({} bytes)",
            path.display(),
            fs::metadata(&path)?.len()
        );
    }
    println!(
        "board layout: 2x2 at {TILE}x{TILE} per tile: top-left MC Tina LOD0 head; top-right MC Tina LOD0 head+teeth+eyeLeft+eyeRight; bottom-left library Dario neutral clay; bottom-right library Ellis neutral clay"
    );
    println!(
        "diagnostic tile (not in board): mc-tina-lod0-all-parts.png adds saliva, eyeshell, eyelashes, eyeEdge and cartilage; opaque single-clay overlap darkens the eye area"
    );

    println!("--- posed clay board (foreplay_persona::dna_v28_eval + dna_v28_skin) ---");
    let evaluator = DnaV28Evaluator::new(&document)
        .map_err(|error| io::Error::other(format!("cannot build DNA 2.8 evaluator: {error}")))?;
    let mut head_normal_inverted_green = head_normal_source.clone();
    for pixel in head_normal_inverted_green.chunks_exact_mut(4) {
        pixel[1] = 255 - pixel[1];
    }
    let chosen_head_normal: &[u8] = if FLIP_HEAD_NORMAL_GREEN {
        &head_normal_inverted_green
    } else {
        &head_normal_source
    };
    println!(
        "head normal green convention: {} (0x00 source green / 0xff inverted; Persona expects OpenGL +Y-up with top-left UV)",
        if FLIP_HEAD_NORMAL_GREEN {
            "inverted green channel"
        } else {
            "source green channel kept"
        }
    );
    let mut neutral_clay_tile: Option<image::RgbaImage> = None;
    let mut jaw_open_clay_tile: Option<image::RgbaImage> = None;
    let mut neutral_textured_tile: Option<image::RgbaImage> = None;
    let mut neutral_textured_other_green_tile: Option<image::RgbaImage> = None;
    let mut jaw_open_textured_tile: Option<image::RgbaImage> = None;
    let mut neutral_groom_tile: Option<image::RgbaImage> = None;
    let mut jaw_open_groom_tile: Option<image::RgbaImage> = None;
    let mut posed_board = image::RgbaImage::new(TILE * 2, TILE * 2);
    for (position_index, pose) in POSES.iter().enumerate() {
        let mut raw = vec![0.0_f32; document.definition.raw_control_names.len()];
        let mut active = Vec::new();
        for (index, name) in document.definition.raw_control_names.iter().enumerate() {
            let value = pose_control_value(pose, name);
            raw[index] = value;
            if value != 0.0 {
                active.push(format!("{name}={value}"));
            }
        }
        let evaluation = evaluator
            .evaluate_lod(&raw, 0)
            .map_err(|error| io::Error::other(format!("cannot evaluate {pose}: {error}")))?;
        let joint_outputs_nonzero = evaluation.joint_outputs.as_ref().map_or(0, |outputs| {
            outputs.iter().filter(|value| value.abs() > 1.0e-6).count()
        });
        let skinned = skin_dna_v28(&document, Some(&evaluation), 0)
            .map_err(|error| io::Error::other(format!("cannot skin {pose}: {error}")))?;
        let skinned_positions: usize = skinned.meshes.iter().map(|mesh| mesh.positions.len()).sum();
        let mut moved = 0usize;
        let mut max_displacement = 0.0_f32;
        let mut moved_groups = [0usize; 4];
        let mut total_groups = [0usize; 4];
        for skinned_mesh in &skinned.meshes {
            let mesh_index = usize::from(skinned_mesh.mesh_index);
            let raw_mesh = geometry
                .meshes
                .get(mesh_index)
                .ok_or("skinned mesh index out of range")?;
            let name = document
                .definition
                .mesh_names
                .get(mesh_index)
                .map_or("?", String::as_str);
            let group = if name.starts_with("head") {
                0
            } else if name.starts_with("teeth") {
                1
            } else if name.starts_with("eyeLeft") || name.starts_with("eyeRight") {
                2
            } else {
                3
            };
            for (rest, posed) in raw_mesh.positions.iter().zip(&skinned_mesh.positions) {
                total_groups[group] += 1;
                let delta = [posed[0] - rest[0], posed[1] - rest[1], posed[2] - rest[2]];
                let distance =
                    (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                if distance > MOVED_EPSILON_CM {
                    moved += 1;
                    moved_groups[group] += 1;
                }
                max_displacement = max_displacement.max(distance);
            }
        }
        let posed = build_posed_subset(&document, geometry, &skinned, reversed)?;
        println!(
            "pose {pose}: active_raw_controls=[{}] raw_nonzero={} joint_outputs_nonzero={joint_outputs_nonzero} skinned_meshes={} skinned_positions={skinned_positions}",
            active.join(", "),
            active.len(),
            skinned.meshes.len(),
        );
        println!(
            "  moved_vs_bind={moved}/{skinned_positions} max_displacement_cm={max_displacement:.4} moved_groups(head,teeth,eyes,other)={moved_groups:?} total_groups={total_groups:?} subset_layout_vertices={} subset_triangles={}",
            posed.positions.len(),
            posed.indices.len() / 3,
        );
        let rgba = render_comparison_clay(&gpu, &posed.positions, &posed.indices, TILE)
            .map_err(io::Error::other)?;
        describe_tile(&format!("MC Tina pose {pose}"), &rgba);
        let image = tile(&format!("MC Tina pose {pose}"), rgba)?;
        let path = output.join(format!("mc-tina-pose-{pose}.png"));
        image.save(&path)?;
        println!(
            "wrote {} ({} bytes)",
            path.display(),
            fs::metadata(&path)?.len()
        );
        let column = i64::from((position_index % 2) as u32);
        let row = i64::from((position_index / 2) as u32);
        image::imageops::replace(
            &mut posed_board,
            &image,
            column * i64::from(TILE),
            row * i64::from(TILE),
        );
        if *pose == "neutral" {
            neutral_clay_tile = Some(image);
        } else if *pose == "jaw-open" {
            jaw_open_clay_tile = Some(image);
        }

        if TEXTURED_POSES.contains(pose) {
            let head_surface = build_surface(&document, geometry, &skinned, reversed, |name| {
                name.starts_with("head")
            })?;
            let mut rest_surface =
                build_surface(&document, geometry, &skinned, reversed, |name| {
                    name.starts_with("teeth")
                        || name.starts_with("eyeLeft")
                        || name.starts_with("eyeRight")
                })?;
            rest_surface.normals = mesh_normals(&rest_surface.positions, &rest_surface.indices);
            let textured = render_textured_clay(
                &gpu,
                &head_surface,
                &rest_surface,
                &head_albedo,
                chosen_head_normal,
                texture_width,
                texture_height,
                None,
                TILE,
                TILE,
            )
            .map_err(io::Error::other)?;
            describe_tile(&format!("MC Tina textured {pose}"), &textured);
            let textured_image = tile(&format!("MC Tina textured {pose}"), textured)?;
            let textured_path = output.join(format!("mc-tina-textured-{pose}.png"));
            textured_image.save(&textured_path)?;
            println!(
                "wrote {} ({} bytes)",
                textured_path.display(),
                fs::metadata(&textured_path)?.len()
            );
            if *pose == "neutral" {
                let alternate_normal: &[u8] = if FLIP_HEAD_NORMAL_GREEN {
                    &head_normal_source
                } else {
                    &head_normal_inverted_green
                };
                let alternate = render_textured_clay(
                    &gpu,
                    &head_surface,
                    &rest_surface,
                    &head_albedo,
                    alternate_normal,
                    texture_width,
                    texture_height,
                    None,
                    TILE,
                    TILE,
                )
                .map_err(io::Error::other)?;
                let alternate_image = tile("MC Tina textured alternate green", alternate)?;
                neutral_textured_tile = Some(textured_image);
                neutral_textured_other_green_tile = Some(alternate_image);
            } else {
                jaw_open_textured_tile = Some(textured_image);
            }

            let groom_rgba = render_clay_with_hair(
                &gpu,
                &posed.positions,
                &posed.indices,
                &groom_strands,
                32_768,
            )
            .map_err(io::Error::other)?;
            describe_tile(&format!("MC Tina groom guides {pose}"), &groom_rgba);
            let groom_image = tile(&format!("MC Tina groom guides {pose}"), groom_rgba)?;
            let groom_path = output.join(format!("mc-tina-groom-{pose}.png"));
            groom_image.save(&groom_path)?;
            println!(
                "wrote {} ({} bytes)",
                groom_path.display(),
                fs::metadata(&groom_path)?.len()
            );
            if *pose == "neutral" {
                neutral_groom_tile = Some(groom_image);
            } else {
                jaw_open_groom_tile = Some(groom_image);
            }
        }
    }
    let posed_board_path = output.join("mc-tina-posed-clay-board.png");
    posed_board.save(&posed_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        posed_board_path.display(),
        fs::metadata(&posed_board_path)?.len()
    );
    println!(
        "posed board layout: 2x2 at {TILE}x{TILE} per tile: top-left neutral; top-right blink; bottom-left smile; bottom-right jaw-open (LOD0 head+teeth+eyeLeft+eyeRight, clay)"
    );

    if let (Some(neutral_clay), Some(neutral_textured), Some(jaw_clay), Some(jaw_textured)) = (
        &neutral_clay_tile,
        &neutral_textured_tile,
        &jaw_open_clay_tile,
        &jaw_open_textured_tile,
    ) {
        let mut textured_board = image::RgbaImage::new(TILE * 2, TILE * 2);
        image::imageops::replace(&mut textured_board, neutral_clay, 0, 0);
        image::imageops::replace(&mut textured_board, neutral_textured, i64::from(TILE), 0);
        image::imageops::replace(&mut textured_board, jaw_clay, 0, i64::from(TILE));
        image::imageops::replace(
            &mut textured_board,
            jaw_textured,
            i64::from(TILE),
            i64::from(TILE),
        );
        let textured_board_path = output.join("mc-tina-textured-board.png");
        textured_board.save(&textured_board_path)?;
        println!(
            "wrote {} ({} bytes)",
            textured_board_path.display(),
            fs::metadata(&textured_board_path)?.len()
        );
        println!(
            "textured board layout: 2x2 at {TILE}x{TILE}: top-left neutral clay, top-right neutral textured; bottom-left jaw-open clay, bottom-right jaw-open textured (textured head + clay teeth/eyes, constant clay SRMF)"
        );
    } else {
        return Err(io::Error::other("textured board tiles missing").into());
    }

    if let (Some(chosen_tile), Some(alternate_tile)) =
        (&neutral_textured_tile, &neutral_textured_other_green_tile)
    {
        let (source_green, inverted_green) = if FLIP_HEAD_NORMAL_GREEN {
            (alternate_tile, chosen_tile)
        } else {
            (chosen_tile, alternate_tile)
        };
        let mut green_check = image::RgbaImage::new(TILE * 2, TILE);
        image::imageops::replace(&mut green_check, source_green, 0, 0);
        image::imageops::replace(&mut green_check, inverted_green, i64::from(TILE), 0);
        let green_check_path = output.join("mc-tina-textured-green-check.png");
        green_check.save(&green_check_path)?;
        println!(
            "wrote {} ({} bytes)",
            green_check_path.display(),
            fs::metadata(&green_check_path)?.len()
        );
        println!(
            "green check layout: left source green channel; right inverted green channel; chosen={}",
            if FLIP_HEAD_NORMAL_GREEN {
                "inverted"
            } else {
                "source"
            }
        );
    } else {
        return Err(io::Error::other("normal green check tiles missing").into());
    }

    if let (Some(neutral_clay), Some(neutral_groom), Some(jaw_clay), Some(jaw_groom)) = (
        &neutral_clay_tile,
        &neutral_groom_tile,
        &jaw_open_clay_tile,
        &jaw_open_groom_tile,
    ) {
        let mut groom_board = image::RgbaImage::new(TILE * 2, TILE * 2);
        image::imageops::replace(&mut groom_board, neutral_clay, 0, 0);
        image::imageops::replace(&mut groom_board, neutral_groom, i64::from(TILE), 0);
        image::imageops::replace(&mut groom_board, jaw_clay, 0, i64::from(TILE));
        image::imageops::replace(
            &mut groom_board,
            jaw_groom,
            i64::from(TILE),
            i64::from(TILE),
        );
        let groom_board_path = output.join("mc-tina-groom-board.png");
        groom_board.save(&groom_board_path)?;
        println!(
            "wrote {} ({} bytes)",
            groom_board_path.display(),
            fs::metadata(&groom_board_path)?.len()
        );
        println!(
            "groom board layout: 2x2 at {TILE}x{TILE}: top-left neutral clay, top-right neutral clay+groom guides; bottom-left jaw-open clay, bottom-right jaw-open clay+groom guides (LOD0 head+teeth+eyeLeft+eyeRight, HeroLod0 hero strands)"
        );
    } else {
        return Err(io::Error::other("groom guide board tiles missing").into());
    }

    println!(
        "--- neutral full-character assembly (body DNA + face + selected cloth + selected MessyWavy guides) ---"
    );
    let body_path = workspace
        .join("port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna");
    let body_bytes = fs::read(&body_path).map_err(|error| {
        io::Error::new(error.kind(), format!("{}: {error}", body_path.display()))
    })?;
    let body_document = DnaV28Document::parse(&body_bytes)
        .map_err(|error| io::Error::other(format!("{}: {error}", body_path.display())))?;
    let (body_x, body_y, body_z) = body_document.descriptor.coordinate_system.axis_names();
    println!(
        "body DNA: {} descriptor axis={}/{}/{} translation_unit={} ({}) lods={}",
        body_path.display(),
        body_x,
        body_y,
        body_z,
        body_document.descriptor.translation_unit,
        body_document.descriptor.translation_unit_name(),
        body_document.descriptor.lod_count,
    );
    if (body_x, body_y, body_z) != ("left", "up", "front")
        || body_document.descriptor.translation_unit_name() != "cm"
    {
        return Err(io::Error::other("unexpected body DNA axes or translation unit").into());
    }
    let body_geometry = body_document
        .geometry
        .as_ref()
        .ok_or("body DNA has no decoded geom layer")?;
    let body_skinned = skin_dna_v28(&body_document, None, 0)
        .map_err(|error| io::Error::other(format!("cannot skin body DNA neutral: {error}")))?;
    let body_surface = build_surface(
        &body_document,
        body_geometry,
        &body_skinned,
        reversed,
        |_| true,
    )?;
    let body_position_count: usize = body_skinned
        .meshes
        .iter()
        .map(|mesh| mesh.positions.len())
        .sum();
    let (body_min, body_max) =
        bounds(&body_surface.positions).ok_or("body surface has no positions")?;
    println!(
        "body LOD0: {body_position_count} positions / {} layout vertices / {} triangles; Persona bounds min={} max={}; meshes={}",
        body_surface.positions.len(),
        body_surface.indices.len() / 3,
        vector(body_min),
        vector(body_max),
        body_skinned.meshes.len(),
    );

    let cloth_manifest_path = workspace.join("port_mounts/persona-mc-tina-cloth-cpp-manifest.json");
    let cloth_data_path = workspace.join("port_mounts/persona-mc-tina-cloth-cpp-data.bin");
    let cloth_manifest = fs::read_to_string(&cloth_manifest_path).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("{}: {error}", cloth_manifest_path.display()),
        )
    })?;
    let cloth_data = fs::read(&cloth_data_path)?;
    let shorts = load_cloth_surface(&cloth_manifest, &cloth_data, "CA_ARCJ_SHORTS")?;
    let top = load_cloth_surface(&cloth_manifest, &cloth_data, "CA_tt101")?;
    println!(
        "selected cloth: CA_ARCJ_SHORTS LOD0 + CA_tt101 LOD0; CA_Casual_M_Outfit ignored because not selected"
    );
    for (name, cloth) in [("CA_ARCJ_SHORTS", &shorts), ("CA_tt101", &top)] {
        let (min, max) = bounds(&cloth.positions).ok_or("cloth surface has no positions")?;
        let inside = min.x >= body_min.x
            && max.x <= body_max.x
            && min.y >= body_min.y
            && max.y <= body_max.y
            && min.z >= body_min.z
            && max.z <= body_max.z;
        let overlaps = min.x <= body_max.x
            && max.x >= body_min.x
            && min.y <= body_max.y
            && max.y >= body_min.y
            && min.z <= body_max.z
            && max.z >= body_min.z;
        println!(
            "cloth vs body: {name} overlaps_body_aabb={overlaps} contained_in_body_aabb={inside} (cloth min={} max={})",
            vector(min),
            vector(max)
        );
    }

    let face_surface = SurfaceMesh {
        positions: reference_subset.positions.clone(),
        normals: mesh_normals(&reference_subset.positions, &reference_subset.indices),
        uvs: vec![Vec2::ZERO; reference_subset.positions.len()],
        indices: reference_subset.indices.clone(),
        uv_set_count: 0,
    };
    println!(
        "full-body submesh counts: body {} vertices/{} tris; face {} vertices/{} tris; shorts {} vertices/{} tris; top {} vertices/{} tris; total {} vertices/{} triangles",
        body_surface.positions.len(),
        body_surface.indices.len() / 3,
        face_surface.positions.len(),
        face_surface.indices.len() / 3,
        shorts.positions.len(),
        shorts.indices.len() / 3,
        top.positions.len(),
        top.indices.len() / 3,
        body_surface.positions.len()
            + face_surface.positions.len()
            + shorts.positions.len()
            + top.positions.len(),
        body_surface.indices.len() / 3
            + face_surface.indices.len() / 3
            + shorts.indices.len() / 3
            + top.indices.len() / 3,
    );

    let messy_index = groom_summaries
        .iter()
        .position(|summary| summary.name.contains("MessyWavy"))
        .ok_or("MessyWavy groom not found")?;
    let messy_start: usize = groom_summaries[..messy_index]
        .iter()
        .map(|summary| summary.guide_strands)
        .sum();
    let messy_end = messy_start + groom_summaries[messy_index].guide_strands;
    let messy_strands = &groom_strands[messy_start..messy_end];
    println!(
        "full-body hair: selected look groom MessyWavy {} guide strands / {} guide vertices (source unshifted; Round 8 width/color/root-normal attributes)",
        messy_strands.len(),
        groom_summaries[messy_index].guide_vertices
    );

    let mut scene_min = Vec3::splat(f32::INFINITY);
    let mut scene_max = Vec3::splat(f32::NEG_INFINITY);
    for mesh in [&body_surface, &face_surface, &shorts, &top] {
        let (min, max) = bounds(&mesh.positions).ok_or("full-body surface has no positions")?;
        scene_min = scene_min.min(min);
        scene_max = scene_max.max(max);
    }
    println!(
        "full-body scene bounds (submesh positions; hair excluded, matching lineup auto bounds): min={} max={}",
        vector(scene_min),
        vector(scene_max)
    );

    let body_only = render_full_body_scene(
        &gpu,
        Some(&body_surface),
        None,
        None,
        None,
        None,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let body_face = render_full_body_scene(
        &gpu,
        Some(&body_surface),
        Some(&face_surface),
        None,
        None,
        None,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let clothed = render_full_body_scene(
        &gpu,
        Some(&body_surface),
        Some(&face_surface),
        Some(&shorts),
        Some(&top),
        None,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let full_assembly = render_full_body_scene(
        &gpu,
        Some(&body_surface),
        Some(&face_surface),
        Some(&shorts),
        Some(&top),
        Some(messy_strands),
        (scene_min, scene_max),
        true,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;

    let cloth_only = render_full_body_scene(
        &gpu,
        None,
        None,
        Some(&shorts),
        Some(&top),
        None,
        (scene_min, scene_max),
        true,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let shorts_only = render_full_body_scene(
        &gpu,
        None,
        None,
        Some(&shorts),
        None,
        None,
        (scene_min, scene_max),
        true,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let top_only = render_full_body_scene(
        &gpu,
        None,
        None,
        None,
        Some(&top),
        None,
        (scene_min, scene_max),
        true,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let cloth_only_tile = tile_sized("full body cloth-only", cloth_only, FULL_BODY_W, FULL_BODY_H)?;
    let shorts_only_tile = tile_sized(
        "full body shorts-only",
        shorts_only,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let top_only_tile = tile_sized("full body top-only", top_only, FULL_BODY_W, FULL_BODY_H)?;

    let body_only_tile = tile_sized("full body body-only", body_only, FULL_BODY_W, FULL_BODY_H)?;
    let body_face_tile = tile_sized("full body body+face", body_face, FULL_BODY_W, FULL_BODY_H)?;
    let clothed_tile = tile_sized("full body clothed", clothed, FULL_BODY_W, FULL_BODY_H)?;
    let assembly_tile = tile_sized(
        "full body assembly",
        full_assembly,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    for (label, tile) in [
        ("body-only", &body_only_tile),
        ("body+face", &body_face_tile),
        ("clothed", &clothed_tile),
        ("assembly", &assembly_tile),
        ("cloth-only", &cloth_only_tile),
        ("shorts-only", &shorts_only_tile),
        ("top-only", &top_only_tile),
    ] {
        describe_tile_sized(
            &format!("MC Tina full-body {label}"),
            tile.as_raw(),
            FULL_BODY_W,
            FULL_BODY_H,
        );
    }
    let full_body_paths = [
        ("mc-tina-full-body-body-only.png", &body_only_tile),
        ("mc-tina-full-body-body-face.png", &body_face_tile),
        ("mc-tina-full-body-clothed.png", &clothed_tile),
        ("mc-tina-full-body-assembly.png", &assembly_tile),
        ("mc-tina-full-body-cloth-only.png", &cloth_only_tile),
        ("mc-tina-full-body-shorts-only.png", &shorts_only_tile),
        ("mc-tina-full-body-top-only.png", &top_only_tile),
    ];
    for (name, tile) in full_body_paths {
        let path = output.join(name);
        tile.save(&path)?;
        println!(
            "wrote {} ({} bytes)",
            path.display(),
            fs::metadata(&path)?.len()
        );
    }
    let mut full_body_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H * 2);
    image::imageops::replace(&mut full_body_board, &body_only_tile, 0, 0);
    image::imageops::replace(
        &mut full_body_board,
        &body_face_tile,
        i64::from(FULL_BODY_W),
        0,
    );
    image::imageops::replace(
        &mut full_body_board,
        &clothed_tile,
        0,
        i64::from(FULL_BODY_H),
    );
    image::imageops::replace(
        &mut full_body_board,
        &assembly_tile,
        i64::from(FULL_BODY_W),
        i64::from(FULL_BODY_H),
    );
    let full_body_board_path = output.join("mc-tina-full-body-board.png");
    full_body_board.save(&full_body_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        full_body_board_path.display(),
        fs::metadata(&full_body_board_path)?.len()
    );
    println!(
        "full-body board layout: 2x2 at {FULL_BODY_W}x{FULL_BODY_H}: top-left body only; top-right body+face (head+teeth+eyes); bottom-left +selected shorts/top; bottom-right full assembly +MessyWavy guides (auto-bounds lineup camera; view diagnostics use the same scene bounds)"
    );

    println!("--- textured full-character diagnostic (real head + body maps) ---");
    let texture_dir = workspace.join("port_mounts/persona-mc-tina-texture-pixels");
    let (body_bc, body_bc_w, body_bc_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-T_Body_BC.png"))?;
    let (body_n_source, body_n_w, body_n_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-T_Body_N.png"))?;
    let (body_override, body_override_w, body_override_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-Body.png"))?;
    let (body_override_normal, body_override_normal_w, body_override_normal_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-2__7db508b9.png"))?;
    if (body_bc_w, body_bc_h) != (4096, 4096)
        || (body_n_w, body_n_h) != (4096, 4096)
        || (body_override_w, body_override_h) != (4096, 4096)
        || (body_override_normal_w, body_override_normal_h) != (4096, 4096)
    {
        return Err(io::Error::other("unexpected body texture dimensions").into());
    }
    let body_override_normal_flat = body_override_normal
        .chunks_exact(4)
        .all(|pixel| pixel[0] == 128 && pixel[1] == 128 && pixel[2] == 255);
    let mut body_n_inverted_green = body_n_source.clone();
    for pixel in body_n_inverted_green.chunks_exact_mut(4) {
        pixel[1] = 255 - pixel[1];
    }
    println!(
        "body textures: T_Body_BC {body_bc_w}x{body_bc_h}; T_Body_N {body_n_w}x{body_n_h}; character override Tex/Body/Body {body_override_w}x{body_override_h}; character override Tex/Body/2 {body_override_normal_w}x{body_override_normal_h} (flat_normal={body_override_normal_flat})"
    );
    println!(
        "body normal green: T_Body_N inverted green channel like the head (UE TC_NORMALMAP -> Persona OpenGL +Y-up); character override Tex/Body/2 is the constant flat normal seen in the pixel evidence"
    );
    let (body_srmf, body_srmf_w, body_srmf_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-T_Body_SRMF.png"))?;
    let body_srmf = compile_baked_skin_srmf_preview(&body_srmf)
        .ok_or_else(|| io::Error::other("invalid MC Tina Body SRMF texel payload"))?;
    if body_srmf.has_metallic || !body_srmf.has_fuzz {
        return Err(
            io::Error::other("MC Tina Body SRMF channels disagree with source evidence").into(),
        );
    }
    println!(
        "T_Body_SRMF at {body_srmf_w}x{body_srmf_h}: preview uses authored specular and roughness; neutral cavity and zero flush; authored per-texel metallic (B) min/max {}..{} nonzero {} and fuzz (A) min/max {}..{} nonzero {} are carried in the preview struct (Persona preview shader shades R/G only; metallic/fuzz are carried not fabricated)",
        body_srmf.source_stats[2].min,
        body_srmf.source_stats[2].max,
        body_srmf.source_stats[2].nonzero,
        body_srmf.source_stats[3].min,
        body_srmf.source_stats[3].max,
        body_srmf.source_stats[3].nonzero,
    );
    let (body_scatter_source, body_scatter_w, body_scatter_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-T_Body_Scatter.png"))?;
    let body_scatter = compile_baked_skin_scatter_preview(&body_scatter_source)
        .ok_or_else(|| io::Error::other("invalid MC Tina Body Scatter texel payload"))?;
    println!(
        "T_Body_Scatter at {body_scatter_w}x{body_scatter_h}: RGB -> MaterialAttributes Opacity -> Mean Free Path carried per texel as linear data (no sRGB decode); R min/max {}..{} mean {:.2}; anisotropy {:.1}; opaque scatter alpha ignored",
        body_scatter.stats[0].min,
        body_scatter.stats[0].max,
        body_scatter.stats[0].mean,
        body_scatter.anisotropy,
    );
    // Linear RGBA8 upload planes for the persona skin shader (R=metallic, R=fuzz,
    // RGB=MFP). Authored metallic=0 takes the dielectric path unchanged; defaults
    // (no authored planes) are still the legacy preview.
    let authored_metallic_rgba = body_srmf.metallic_rgba8();
    let authored_fuzz_rgba = body_srmf.fuzz_rgba8();
    let authored_mfp_rgba = body_scatter.mfp_rgba8();
    println!(
        "body-map choice: chosen assembly uses character override Tex/Body/Body (plain skin albedo without baked underwear) + flat Tex/Body/2 override normal; T_Body_N is kept as a green-flipped diagnostic because its baked underwear seam detail is visible when paired with the underwear-free override albedo"
    );

    // Authored garment material slots from the Creator-evaluated wardrobe GLB
    // (`Character.glb` materials 6/7, mirrored in `Connected Material Receipt.json`).
    //   material 6 "Tina vivi tt101": baseColorFactor (no base-colour texture) +
    //     normalTexture T_FabricCotton002_NRM_2K; UV0 (glTF TEXCOORD_0 default).
    //   material 7 "Tina ARCJ Shorts Black Denim": BaseColor_Black_Denim +
    //     Shorts_Normal + Shorts_Roughness (metallicRoughnessTexture); UV0.
    // The repo texture-pixel PNGs decode to exactly the same RGBA pixels as the
    // GLB images (PNG bytes differ only by re-encoding).
    let (shorts_albedo, shorts_albedo_w, shorts_albedo_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-BaseColor_Black_Denim.png"))?;
    let (shorts_normal_source, shorts_normal_w, shorts_normal_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-Shorts_Normal.png"))?;
    let (shorts_roughness, shorts_roughness_w, shorts_roughness_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-Shorts_Roughness.png"))?;
    let (top_normal_source, top_normal_w, top_normal_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-T_FabricCotton002_NRM_2K.png"))?;
    if (shorts_albedo_w, shorts_albedo_h) != (4096, 4096)
        || (shorts_normal_w, shorts_normal_h) != (4096, 4096)
        || (shorts_roughness_w, shorts_roughness_h) != (4096, 4096)
        || (top_normal_w, top_normal_h) != (2048, 2048)
    {
        return Err(io::Error::other("unexpected garment texture dimensions").into());
    }
    let shorts_normal = invert_green_channel(&shorts_normal_source);
    let top_normal = invert_green_channel(&top_normal_source);
    let shorts_srmf = garment_srmf_from_roughness(&shorts_roughness);
    println!(
        "garment slots (Character.glb material 6/7): vivi tt101 tint (linear) {:?} + T_FabricCotton002_NRM_2K {top_normal_w}x{top_normal_h}; ARCJ shorts BaseColor_Black_Denim {shorts_albedo_w}x{shorts_albedo_h} + Shorts_Normal + Shorts_Roughness; both normal maps green-inverted like the skin maps; cloth sampled with UV0",
        TOP_BASE_COLOR_FACTOR
    );

    let neutral_skinned = skin_dna_v28(&document, None, 0).map_err(|error| {
        io::Error::other(format!("cannot skin face neutral for textures: {error}"))
    })?;
    let texture_head_surface =
        build_surface(&document, geometry, &neutral_skinned, reversed, |name| {
            name.starts_with("head")
        })?;
    let mut texture_rest_surface =
        build_surface(&document, geometry, &neutral_skinned, reversed, |name| {
            name.starts_with("teeth") || name.starts_with("eyeLeft") || name.starts_with("eyeRight")
        })?;
    texture_rest_surface.normals = mesh_normals(
        &texture_rest_surface.positions,
        &texture_rest_surface.indices,
    );
    if texture_head_surface.positions.len() + texture_rest_surface.positions.len()
        != face_surface.positions.len()
    {
        return Err(io::Error::other("textured face partition does not match face subset").into());
    }
    println!(
        "textured face partitions: head {} layout vertices/{} tris; teeth+eyes rest {} vertices/{} tris; head uses real DNA UVs (v flipped from bottom-left DNA to top-left Persona) and chosen head albedo+normal",
        texture_head_surface.positions.len(),
        texture_head_surface.indices.len() / 3,
        texture_rest_surface.positions.len(),
        texture_rest_surface.indices.len() / 3,
    );

    println!(
        "--- MC Tina surface channel coverage (real assets; missing channels are warnings, not fabricated) ---"
    );
    for row in MC_TINA_SURFACE_CHANNEL_COVERAGE {
        println!(
            "channel coverage: surface={} channel={} kind={:?} asset=\"{}\" fallback=\"{}\"",
            row.surface, row.channel, row.kind, row.asset, row.fallback
        );
    }
    for warning in mc_tina_unbacked_channel_warnings() {
        println!("{warning}");
    }

    let head_tex = (head_albedo.as_slice(), texture_width, texture_height);
    let head_norm_tex = (chosen_head_normal, texture_width, texture_height);
    let head_only = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        FullBodyTextures {
            body_albedo: (&CLAY_ALBEDO[..], 1, 1),
            body_normal: None,
            body_srmf: None,
            body_authored: None,
            head_albedo: head_tex,
            head_normal: head_norm_tex,
            shorts: flat_shorts_garment(),
            top: flat_top_garment(),
        },
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let baked_body_textures = FullBodyTextures {
        body_albedo: (&body_bc[..], body_bc_w, body_bc_h),
        body_normal: Some((&body_n_inverted_green[..], body_n_w, body_n_h)),
        body_srmf: None,
        body_authored: None,
        head_albedo: head_tex,
        head_normal: head_norm_tex,
        shorts: flat_shorts_garment(),
        top: flat_top_garment(),
    };
    let baseline_baked_body = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        baked_body_textures,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let baked_body = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        FullBodyTextures {
            body_srmf: Some((&body_srmf.rgba, body_srmf_w, body_srmf_h)),
            body_authored: None,
            shorts: flat_shorts_garment(),
            top: flat_top_garment(),
            ..baked_body_textures
        },
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let changed_pixels = baseline_baked_body
        .chunks_exact(4)
        .zip(baked_body.chunks_exact(4))
        .filter(|(baseline, authored)| baseline[..3] != authored[..3])
        .count();
    if changed_pixels == 0 {
        return Err(
            io::Error::other("authored SRMF had no visible effect on the baked body").into(),
        );
    }
    println!("body SRMF A/B: {changed_pixels} pixels changed with the same camera and mesh");
    let override_body = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        FullBodyTextures {
            body_albedo: (&body_override[..], body_override_w, body_override_h),
            body_normal: Some((&body_n_inverted_green[..], body_n_w, body_n_h)),
            body_srmf: None,
            body_authored: None,
            head_albedo: head_tex,
            head_normal: head_norm_tex,
            shorts: flat_shorts_garment(),
            top: flat_top_garment(),
        },
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let flat_normal_body = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        FullBodyTextures {
            body_albedo: (&body_override[..], body_override_w, body_override_h),
            body_srmf: None,
            body_authored: None,
            body_normal: Some((
                &body_override_normal[..],
                body_override_normal_w,
                body_override_normal_h,
            )),
            head_albedo: head_tex,
            head_normal: head_norm_tex,
            shorts: flat_shorts_garment(),
            top: flat_top_garment(),
        },
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let green_kept_body = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        FullBodyTextures {
            body_albedo: (&body_override[..], body_override_w, body_override_h),
            body_normal: Some((&body_n_source[..], body_n_w, body_n_h)),
            body_srmf: None,
            body_authored: None,
            head_albedo: head_tex,
            head_normal: head_norm_tex,
            shorts: flat_shorts_garment(),
            top: flat_top_garment(),
        },
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;

    // --- Round 9 corrected textured path -----------------------------------
    // Cloth now uses the DCC outfit basis (see `convert_cloth_position`) and
    // the source UV0 set; these tiles use the Creator GLB garment material
    // slots: ARCJ Black Denim (albedo+normal+roughness) and vivi tt101
    // (baseColorFactor + cotton normal, roughness 1). The legacy tiles above
    // keep the flat diagnostic garment colors for comparison.
    let authored_shorts = GarmentTextures {
        albedo: (&shorts_albedo[..], shorts_albedo_w, shorts_albedo_h),
        normal: Some((&shorts_normal[..], shorts_normal_w, shorts_normal_h)),
        srmf: Some((&shorts_srmf, shorts_roughness_w, shorts_roughness_h)),
        tint: [1.0; 4],
    };
    let authored_top = GarmentTextures {
        albedo: (&WHITE_ALBEDO, 1, 1),
        normal: Some((&top_normal[..], top_normal_w, top_normal_h)),
        srmf: Some((&CLOTH_SRMF_TOP, 1, 1)),
        tint: TOP_BASE_COLOR_FACTOR,
    };
    let corrected_textures = FullBodyTextures {
        body_albedo: (&body_override[..], body_override_w, body_override_h),
        body_normal: Some((
            &body_override_normal[..],
            body_override_normal_w,
            body_override_normal_h,
        )),
        body_srmf: None,
        body_authored: Some(PersonaAuthoredSkinChannels {
            metallic_rgba: Some((&authored_metallic_rgba[..], body_srmf_w, body_srmf_h)),
            fuzz_rgba: Some((&authored_fuzz_rgba[..], body_srmf_w, body_srmf_h)),
            mean_free_path_rgba: Some((&authored_mfp_rgba[..], body_scatter_w, body_scatter_h)),
        }),
        head_albedo: head_tex,
        head_normal: head_norm_tex,
        shorts: authored_shorts,
        top: authored_top,
    };
    let albedo_only_garments = FullBodyTextures {
        shorts: GarmentTextures {
            normal: None,
            srmf: None,
            ..authored_shorts
        },
        top: GarmentTextures {
            normal: None,
            srmf: None,
            ..authored_top
        },
        ..corrected_textures
    };
    let flat_garment_textures = FullBodyTextures {
        shorts: flat_shorts_garment(),
        top: flat_top_garment(),
        ..corrected_textures
    };
    let corrected_full = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        corrected_textures,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let corrected_albedo_only = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        albedo_only_garments,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let corrected_flat_garments = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(messy_strands),
        flat_garment_textures,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;

    let head_only_tile = tile_sized(
        "full body textured head-only",
        head_only,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let baked_body_tile = tile_sized(
        "full body textured baked body",
        baked_body,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let baseline_baked_body_tile = tile_sized(
        "full body baked with constant SRMF",
        baseline_baked_body,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let mut srmf_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H);
    image::imageops::replace(&mut srmf_board, &baseline_baked_body_tile, 0, 0);
    image::imageops::replace(&mut srmf_board, &baked_body_tile, i64::from(FULL_BODY_W), 0);
    srmf_board.save(output.join("mc-tina-body-srmf-ab.png"))?;
    let override_body_tile = tile_sized(
        "full body textured override body",
        override_body,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let flat_normal_tile = tile_sized(
        "full body textured flat normal",
        flat_normal_body,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let green_kept_tile = tile_sized(
        "full body textured green kept",
        green_kept_body,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let textured_tiles = [
        ("textured-head-only", &head_only_tile),
        ("textured-baked-body", &baked_body_tile),
        ("textured-override-body-t-body-n", &override_body_tile),
        ("textured-override-flat-normal", &flat_normal_tile),
        ("textured-green-kept", &green_kept_tile),
    ];
    for (label, tile) in textured_tiles {
        describe_tile_sized(
            &format!("MC Tina full-body {label}"),
            tile.as_raw(),
            FULL_BODY_W,
            FULL_BODY_H,
        );
    }
    // The candidate tiles are assembled into comparison boards; only the
    // chosen tile also gets a dedicated single-image output.
    let textured_paths = [("mc-tina-full-body-textured.png", &flat_normal_tile)];
    for (name, tile) in textured_paths {
        let path = output.join(name);
        tile.save(&path)?;
        println!(
            "wrote {} ({} bytes)",
            path.display(),
            fs::metadata(&path)?.len()
        );
    }
    let mut textured_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H * 2);
    image::imageops::replace(&mut textured_board, &assembly_tile, 0, 0);
    image::imageops::replace(
        &mut textured_board,
        &head_only_tile,
        i64::from(FULL_BODY_W),
        0,
    );
    image::imageops::replace(
        &mut textured_board,
        &baked_body_tile,
        0,
        i64::from(FULL_BODY_H),
    );
    image::imageops::replace(
        &mut textured_board,
        &flat_normal_tile,
        i64::from(FULL_BODY_W),
        i64::from(FULL_BODY_H),
    );
    let textured_board_path = output.join("mc-tina-full-body-textured-board.png");
    textured_board.save(&textured_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        textured_board_path.display(),
        fs::metadata(&textured_board_path)?.len()
    );
    println!(
        "textured board layout: 2x2 at {FULL_BODY_W}x{FULL_BODY_H}: top-left untextured full assembly; top-right textured head only (body clay); bottom-left T_Body_BC+T_Body_N+SRMF specular/roughness baked body; bottom-right chosen character override Tex/Body/Body albedo + flat Tex/Body/2 override normal (full assembly)"
    );

    let mut texture_candidate_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H * 2);
    image::imageops::replace(&mut texture_candidate_board, &baked_body_tile, 0, 0);
    image::imageops::replace(
        &mut texture_candidate_board,
        &override_body_tile,
        i64::from(FULL_BODY_W),
        0,
    );
    image::imageops::replace(
        &mut texture_candidate_board,
        &flat_normal_tile,
        0,
        i64::from(FULL_BODY_H),
    );
    image::imageops::replace(
        &mut texture_candidate_board,
        &green_kept_tile,
        i64::from(FULL_BODY_W),
        i64::from(FULL_BODY_H),
    );
    let texture_candidate_path = output.join("mc-tina-full-body-textured-candidates-board.png");
    texture_candidate_board.save(&texture_candidate_path)?;
    println!(
        "wrote {} ({} bytes)",
        texture_candidate_path.display(),
        fs::metadata(&texture_candidate_path)?.len()
    );
    println!(
        "textured candidate board layout: top-left baked body; top-right override body+T_Body_N diagnostic; bottom-left override body+flat Tex/Body/2 (chosen final); bottom-right override body+T_Body_N green kept (not flipped)"
    );

    // Round 9 corrected textured board: same camera, meshes (with the fixed
    // cloth basis/UVs) and head/body maps in every tile. Only the garment
    // material stage changes so the reader can see placement -> slots -> maps.
    let corrected_full_tile = tile_sized(
        "full body corrected textured (authored garment slots)",
        corrected_full,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let corrected_albedo_only_tile = tile_sized(
        "full body corrected garment albedo only",
        corrected_albedo_only,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let corrected_flat_tile = tile_sized(
        "full body corrected flat diagnostic garments",
        corrected_flat_garments,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    for (label, tile) in [
        ("corrected garment albedo only", &corrected_albedo_only_tile),
        ("corrected flat diagnostic garments", &corrected_flat_tile),
        ("corrected authored garment slots", &corrected_full_tile),
    ] {
        describe_tile_sized(
            &format!("MC Tina full-body {label}"),
            tile.as_raw(),
            FULL_BODY_W,
            FULL_BODY_H,
        );
    }
    let mut corrected_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H * 2);
    image::imageops::replace(&mut corrected_board, &corrected_full_tile, 0, 0);
    image::imageops::replace(
        &mut corrected_board,
        &corrected_flat_tile,
        i64::from(FULL_BODY_W),
        0,
    );
    image::imageops::replace(
        &mut corrected_board,
        &corrected_albedo_only_tile,
        0,
        i64::from(FULL_BODY_H),
    );
    image::imageops::replace(
        &mut corrected_board,
        &baked_body_tile,
        i64::from(FULL_BODY_W),
        i64::from(FULL_BODY_H),
    );
    let corrected_board_path = output.join("mc-tina-outfit-material-diagnostic-board.png");
    corrected_board.save(&corrected_board_path)?;
    println!(
        "wrote {} ({} bytes) [round 9 corrected]",
        corrected_board_path.display(),
        fs::metadata(&corrected_board_path)?.len()
    );
    let corrected_single_path = output.join("mc-tina-outfit-material-diagnostic.png");
    corrected_full_tile.save(&corrected_single_path)?;
    println!(
        "wrote {} ({} bytes) [round 9 garment material diagnostic]",
        corrected_single_path.display(),
        fs::metadata(&corrected_single_path)?.len()
    );
    println!(
        "Round 9 garment-material diagnostic. Top-left uses the authored skin overrides and garment maps. Top-right shows the flat garment colors. Bottom-left isolates garment albedo. Bottom-right retains the baked body comparison. The garment study uses the DCC outfit basis (-x,z,y)*0.01 plus portrait translation and UV0."
    );

    println!(
        "--- heuristic garment seating diagnostic (local body-surface push-out; NOT Chaos simulation/authored fit) ---"
    );
    for (asset_name, render_positions) in [
        ("CA_ARCJ_SHORTS", &shorts.positions),
        ("CA_tt101", &top.positions),
    ] {
        let (sim_offset, sim_count) =
            cloth_block_offsets(&cloth_manifest, asset_name, "sim_positions_3d").ok_or_else(
                || io::Error::other(format!("missing sim_positions_3d for {asset_name}")),
            )?;
        let sim_bytes = sim_count
            .checked_mul(12)
            .and_then(|size| cloth_data.get(sim_offset..sim_offset + size))
            .ok_or_else(|| {
                io::Error::other(format!("out-of-range sim_positions_3d for {asset_name}"))
            })?;
        let mut sim_positions = Vec::with_capacity(sim_count);
        for chunk in sim_bytes.chunks_exact(12) {
            let ue = [
                f32::from_le_bytes(chunk[0..4].try_into().expect("four sim bytes")),
                f32::from_le_bytes(chunk[4..8].try_into().expect("four sim bytes")),
                f32::from_le_bytes(chunk[8..12].try_into().expect("four sim bytes")),
            ];
            sim_positions.push(convert_cloth_position(ue));
        }
        let cell = 1.0e-4_f32;
        let cell_key = |point: Vec3| -> (i32, i32, i32) {
            (
                (point.x / cell).floor() as i32,
                (point.y / cell).floor() as i32,
                (point.z / cell).floor() as i32,
            )
        };
        let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> =
            std::collections::HashMap::new();
        for (index, point) in render_positions.iter().enumerate() {
            grid.entry(cell_key(*point)).or_default().push(index);
        }
        let mut coincident = 0usize;
        let mut max_nearest = 0.0_f32;
        for point in &sim_positions {
            let key = cell_key(*point);
            let mut best = f32::INFINITY;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(indices) = grid.get(&(key.0 + dx, key.1 + dy, key.2 + dz)) {
                            for &index in indices {
                                best = best.min(point.distance_squared(render_positions[index]));
                            }
                        }
                    }
                }
            }
            if best <= 1.0e-8 {
                coincident += 1;
                max_nearest = max_nearest.max(best.sqrt());
            }
        }
        println!(
            "sim3d {asset_name}: {} sim3d vertices vs {} render vertices; {coincident}/{} coincide with a render vertex within the 0.1 mm lookup (max nearest {:.2e} m) -> sim3d is the same-position subset and does not change penetration",
            sim_positions.len(),
            render_positions.len(),
            sim_positions.len(),
            max_nearest,
        );
    }

    let seat_clearance = 0.0030_f32;
    let seat_push_target = seat_clearance + 0.0005_f32;
    let body_bvh = BodySurfaceBvh::from_surface(&body_surface);
    println!(
        "garment seating BVH: {} body triangles, measured clearance {:.1} mm, push target {:.1} mm (0.5 mm safety margin)",
        body_bvh.triangles.len(),
        seat_clearance * 1000.0,
        seat_push_target * 1000.0,
    );
    let before_shorts = garment_seat_stats(&body_bvh, &shorts.positions, seat_clearance);
    let before_top = garment_seat_stats(&body_bvh, &top.positions, seat_clearance);
    let before_total = merge_seat_stats(&before_shorts, &before_top);
    print_seat_stats("seat raw shorts", &before_shorts, seat_clearance);
    print_seat_stats("seat raw top", &before_top, seat_clearance);
    print_seat_stats("seat raw total", &before_total, seat_clearance);

    let mut fitted_shorts = shorts.clone();
    let mut fitted_top = top.clone();
    let mut after_shorts = before_shorts;
    let mut after_top = before_top;
    let mut after_total = before_total;
    let mut final_pass = 0usize;
    for pass in 1..=10 {
        let mut moved = 0usize;
        let mut max_step = 0.0_f32;
        for positions in [&mut fitted_shorts.positions, &mut fitted_top.positions] {
            for point in positions.iter_mut() {
                if let Some(hit) = body_bvh.closest_hit(*point) {
                    if hit.signed_distance < seat_push_target {
                        let target = hit.point + hit.normal * seat_push_target;
                        let step = target.distance(*point);
                        if step > 1.0e-9 {
                            *point = target;
                            moved += 1;
                            max_step = max_step.max(step);
                        }
                    }
                }
            }
        }
        after_shorts = garment_seat_stats(&body_bvh, &fitted_shorts.positions, seat_clearance);
        after_top = garment_seat_stats(&body_bvh, &fitted_top.positions, seat_clearance);
        after_total = merge_seat_stats(&after_shorts, &after_top);
        println!(
            "seat pass {pass}: moved {moved} vertices; max step {:.2} mm; after below-clearance total: {} ({:.2}%)",
            max_step * 1000.0,
            after_total.below_clearance,
            100.0 * after_total.below_clearance as f32 / after_total.vertices.max(1) as f32,
        );
        final_pass = pass;
        if moved == 0 || after_total.below_clearance == 0 {
            break;
        }
    }
    print_seat_stats("seat fitted shorts", &after_shorts, seat_clearance);
    print_seat_stats("seat fitted top", &after_top, seat_clearance);
    print_seat_stats("seat fitted total", &after_total, seat_clearance);
    let mut displaced_count = 0usize;
    let mut max_displacement = 0.0_f32;
    let mut sum_displacement = 0.0_f64;
    for (original, fitted) in shorts
        .positions
        .iter()
        .zip(&fitted_shorts.positions)
        .chain(top.positions.iter().zip(&fitted_top.positions))
    {
        let displacement = original.distance(*fitted);
        if displacement > 1.0e-7 {
            displaced_count += 1;
            max_displacement = max_displacement.max(displacement);
            sum_displacement += f64::from(displacement);
        }
    }
    println!(
        "seat displacement: {displaced_count} vertices moved after {final_pass} pass(es); max total displacement {:.2} mm; mean moved displacement {:.2} mm",
        max_displacement * 1000.0,
        sum_displacement / displaced_count.max(1) as f64 * 1000.0,
    );
    let mut fitted_centroids = Vec::new();
    for mesh in [&fitted_shorts, &fitted_top] {
        for triangle in mesh.indices.chunks_exact(3) {
            fitted_centroids.push(
                (mesh.positions[triangle[0] as usize]
                    + mesh.positions[triangle[1] as usize]
                    + mesh.positions[triangle[2] as usize])
                    / 3.0,
            );
        }
    }
    let centroid_stats = garment_seat_stats(&body_bvh, &fitted_centroids, seat_clearance);
    print_seat_stats(
        "seat fitted triangle-centroid sample",
        &centroid_stats,
        seat_clearance,
    );
    println!(
        "seat normals: recomputed from the displaced cloth geometry (authored cloth normals no longer apply after the heuristic movement)"
    );
    fitted_shorts.normals = mesh_normals(&fitted_shorts.positions, &fitted_shorts.indices);
    fitted_top.normals = mesh_normals(&fitted_top.positions, &fitted_top.indices);

    let fitted_clothed = render_full_body_scene(
        &gpu,
        Some(&body_surface),
        Some(&face_surface),
        Some(&fitted_shorts),
        Some(&fitted_top),
        None,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let fitted_textured = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &fitted_shorts,
        &fitted_top,
        Some(messy_strands),
        FullBodyTextures {
            body_albedo: (&body_override[..], body_override_w, body_override_h),
            body_srmf: None,
            body_authored: None,
            body_normal: Some((
                &body_override_normal[..],
                body_override_normal_w,
                body_override_normal_h,
            )),
            head_albedo: head_tex,
            head_normal: head_norm_tex,
            shorts: flat_shorts_garment(),
            top: flat_top_garment(),
        },
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let fitted_clothed_tile = tile_sized(
        "full body fitted clothed",
        fitted_clothed,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let fitted_tile = tile_sized(
        "full body fitted textured assembly",
        fitted_textured,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    for (label, tile) in [
        ("fitted-clothed", &fitted_clothed_tile),
        ("fitted-textured", &fitted_tile),
    ] {
        describe_tile_sized(
            &format!("MC Tina full-body {label}"),
            tile.as_raw(),
            FULL_BODY_W,
            FULL_BODY_H,
        );
    }
    for (name, tile) in [
        ("mc-tina-full-body-fitted-clothed.png", &fitted_clothed_tile),
        ("mc-tina-full-body-fitted.png", &fitted_tile),
    ] {
        let path = output.join(name);
        tile.save(&path)?;
        println!(
            "wrote {} ({} bytes)",
            path.display(),
            fs::metadata(&path)?.len()
        );
    }
    let mut fitted_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H * 2);
    image::imageops::replace(&mut fitted_board, &clothed_tile, 0, 0);
    image::imageops::replace(
        &mut fitted_board,
        &fitted_clothed_tile,
        i64::from(FULL_BODY_W),
        0,
    );
    image::imageops::replace(
        &mut fitted_board,
        &flat_normal_tile,
        0,
        i64::from(FULL_BODY_H),
    );
    image::imageops::replace(
        &mut fitted_board,
        &fitted_tile,
        i64::from(FULL_BODY_W),
        i64::from(FULL_BODY_H),
    );
    let fitted_board_path = output.join("mc-tina-full-body-fitted-board.png");
    fitted_board.save(&fitted_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        fitted_board_path.display(),
        fs::metadata(&fitted_board_path)?.len()
    );
    println!(
        "fitted board layout: 2x2 at {FULL_BODY_W}x{FULL_BODY_H}: top-left raw clothed (untextured); top-right heuristic fitted clothed; bottom-left raw textured full assembly; bottom-right heuristic fitted textured full assembly"
    );

    println!(
        "--- heuristic garment seating v2: triangle centroid + edge-midpoint clearance pass ---"
    );
    let (raw_centroids, raw_edges) = collect_cloth_triangle_samples(&[&shorts, &top]);
    let raw_centroid_stats = garment_seat_stats(&body_bvh, &raw_centroids, seat_clearance);
    let raw_edge_stats = garment_seat_stats(&body_bvh, &raw_edges, seat_clearance);
    print_seat_stats(
        "seat v2 raw triangle centroids",
        &raw_centroid_stats,
        seat_clearance,
    );
    print_seat_stats(
        "seat v2 raw edge midpoints",
        &raw_edge_stats,
        seat_clearance,
    );

    let mut v2_shorts = fitted_shorts.clone();
    let mut v2_top = fitted_top.clone();
    let mut v2_after_total = after_total;
    let mut v2_centroid_stats = garment_seat_stats(&body_bvh, &[], seat_clearance);
    let mut v2_edge_stats = garment_seat_stats(&body_bvh, &[], seat_clearance);
    let mut v2_levels = 0usize;
    let mut v2_level_passes = 0usize;
    let mut v2_max_step = 0.0_f32;
    for level in 1..=3 {
        let before_shorts_vertices = v2_shorts.positions.len();
        let before_top_vertices = v2_top.positions.len();
        let before_triangles = (v2_shorts.indices.len() + v2_top.indices.len()) / 3;
        v2_shorts = subdivide_surface_mesh(&v2_shorts);
        v2_top = subdivide_surface_mesh(&v2_top);
        v2_levels = level;
        v2_level_passes = 0;
        println!(
            "seat v2 subdiv level {level}: shorts {before_shorts_vertices}->{} verts / {before_triangles}->{} tris; top {before_top_vertices}->{} verts; total cloth verts {} tris {}",
            v2_shorts.positions.len(),
            (v2_shorts.indices.len() + v2_top.indices.len()) / 3,
            v2_top.positions.len(),
            v2_shorts.positions.len() + v2_top.positions.len(),
            (v2_shorts.indices.len() + v2_top.indices.len()) / 3,
        );
        for pass in 1..=10 {
            let mut vertex_pushed = 0usize;
            let mut pass_max_step = 0.0_f32;
            for positions in [&mut v2_shorts.positions, &mut v2_top.positions] {
                for point in positions.iter_mut() {
                    if let Some(hit) = body_bvh.closest_hit(*point) {
                        if hit.signed_distance < seat_push_target {
                            let target = hit.point + hit.normal * seat_push_target;
                            let step = target.distance(*point);
                            if step > 1.0e-9 {
                                *point = target;
                                vertex_pushed += 1;
                                pass_max_step = pass_max_step.max(step);
                                v2_max_step = v2_max_step.max(step);
                            }
                        }
                    }
                }
            }
            v2_after_total = merge_seat_stats(
                &garment_seat_stats(&body_bvh, &v2_shorts.positions, seat_clearance),
                &garment_seat_stats(&body_bvh, &v2_top.positions, seat_clearance),
            );
            println!(
                "seat v2 level {level} push pass {pass}: vertex pushed {vertex_pushed} (max step {:.2} mm); vertex below {}",
                pass_max_step * 1000.0,
                v2_after_total.below_clearance,
            );
            v2_level_passes += 1;
            if vertex_pushed == 0 || v2_after_total.below_clearance == 0 {
                break;
            }
        }
        let (centroids, edges) = collect_cloth_triangle_samples(&[&v2_shorts, &v2_top]);
        v2_centroid_stats = garment_seat_stats(&body_bvh, &centroids, seat_clearance);
        v2_edge_stats = garment_seat_stats(&body_bvh, &edges, seat_clearance);
        print_seat_stats(
            &format!("seat v2 level {level} vertex"),
            &v2_after_total,
            seat_clearance,
        );
        print_seat_stats(
            &format!("seat v2 level {level} triangle centroids"),
            &v2_centroid_stats,
            seat_clearance,
        );
        print_seat_stats(
            &format!("seat v2 level {level} edge midpoints"),
            &v2_edge_stats,
            seat_clearance,
        );
        if v2_after_total.below_clearance == 0
            && v2_centroid_stats.below_clearance == 0
            && v2_edge_stats.below_clearance == 0
        {
            break;
        }
    }
    print_seat_stats(
        "seat v2 raw vertex check (from v1 table)",
        &before_total,
        seat_clearance,
    );
    print_seat_stats("seat v2 fitted vertex", &v2_after_total, seat_clearance);
    print_seat_stats(
        "seat v2 fitted triangle centroids",
        &v2_centroid_stats,
        seat_clearance,
    );
    print_seat_stats(
        "seat v2 fitted edge midpoints",
        &v2_edge_stats,
        seat_clearance,
    );
    println!(
        "seat v2 geometry: levels={v2_levels}, vertex-push passes={v2_level_passes}, max single vertex step {:.2} mm; final cloth verts={} tris={}",
        v2_max_step * 1000.0,
        v2_shorts.positions.len() + v2_top.positions.len(),
        (v2_shorts.indices.len() + v2_top.indices.len()) / 3,
    );
    let mut v2_displaced_count = 0usize;
    let mut v2_max_displacement = 0.0_f32;
    let mut v2_sum_displacement = 0.0_f64;
    for (original, fitted) in shorts
        .positions
        .iter()
        .zip(&v2_shorts.positions)
        .chain(top.positions.iter().zip(&v2_top.positions))
    {
        // The original layout vertices keep their indices; subdivision only
        // appends new midpoint vertices after them, so this zips the originals.
        let displacement = original.distance(*fitted);
        if displacement > 1.0e-7 {
            v2_displaced_count += 1;
            v2_max_displacement = v2_max_displacement.max(displacement);
            v2_sum_displacement += f64::from(displacement);
        }
    }
    println!(
        "seat v2 original-vertex displacement: {v2_displaced_count} original vertices moved; max total displacement {:.2} mm; mean moved displacement {:.2} mm",
        v2_max_displacement * 1000.0,
        v2_sum_displacement / v2_displaced_count.max(1) as f64 * 1000.0,
    );
    v2_shorts.normals = mesh_normals(&v2_shorts.positions, &v2_shorts.indices);
    v2_top.normals = mesh_normals(&v2_top.positions, &v2_top.indices);

    let v2_clothed = render_full_body_scene(
        &gpu,
        Some(&body_surface),
        Some(&face_surface),
        Some(&v2_shorts),
        Some(&v2_top),
        None,
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let v2_textured = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &v2_shorts,
        &v2_top,
        Some(messy_strands),
        FullBodyTextures {
            body_albedo: (&body_override[..], body_override_w, body_override_h),
            body_srmf: None,
            body_authored: None,
            body_normal: Some((
                &body_override_normal[..],
                body_override_normal_w,
                body_override_normal_h,
            )),
            head_albedo: head_tex,
            head_normal: head_norm_tex,
            shorts: flat_shorts_garment(),
            top: flat_top_garment(),
        },
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let v2_clothed_tile = tile_sized(
        "full body fitted v2 clothed",
        v2_clothed,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let v2_tile = tile_sized(
        "full body fitted v2 textured assembly",
        v2_textured,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    for (label, tile) in [
        ("fitted-v2-clothed", &v2_clothed_tile),
        ("fitted-v2-textured", &v2_tile),
    ] {
        describe_tile_sized(
            &format!("MC Tina full-body {label}"),
            tile.as_raw(),
            FULL_BODY_W,
            FULL_BODY_H,
        );
    }
    for (name, tile) in [
        ("mc-tina-full-body-fitted-v2-clothed.png", &v2_clothed_tile),
        ("mc-tina-full-body-fitted-v2.png", &v2_tile),
    ] {
        let path = output.join(name);
        tile.save(&path)?;
        println!(
            "wrote {} ({} bytes)",
            path.display(),
            fs::metadata(&path)?.len()
        );
    }
    let mut v2_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H * 2);
    image::imageops::replace(&mut v2_board, &clothed_tile, 0, 0);
    image::imageops::replace(&mut v2_board, &v2_clothed_tile, i64::from(FULL_BODY_W), 0);
    image::imageops::replace(&mut v2_board, &flat_normal_tile, 0, i64::from(FULL_BODY_H));
    image::imageops::replace(
        &mut v2_board,
        &v2_tile,
        i64::from(FULL_BODY_W),
        i64::from(FULL_BODY_H),
    );
    let v2_board_path = output.join("mc-tina-full-body-fitted-v2-board.png");
    v2_board.save(&v2_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        v2_board_path.display(),
        fs::metadata(&v2_board_path)?.len()
    );
    println!(
        "fitted v2 board layout: 2x2 at {FULL_BODY_W}x{FULL_BODY_H}: top-left raw clothed (untextured); top-right heuristic fitted v2 clothed; bottom-left raw textured full assembly; bottom-right heuristic fitted v2 textured full assembly"
    );

    println!("--- follower-hair diagnostic: selected MessyWavy non-guide uniform 32768 subset ---");
    // Release the 4K texture copies before reading the 137 MB full strand binary.
    drop(body_bc);
    drop(body_n_source);
    drop(body_n_inverted_green);
    drop(body_override);
    drop(body_override_normal);
    drop(head_normal_inverted_green);
    drop(head_albedo);
    drop(head_normal_source);
    drop(v2_shorts);
    drop(v2_top);

    let strand_manifest_path =
        workspace.join("port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json");
    let strand_meta_path = workspace.join("port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin");
    let strand_vertices_path =
        workspace.join("port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin");
    let strand_manifest = fs::read_to_string(&strand_manifest_path)?;
    let (messy_strand_start, messy_strand_count) =
        groom_range_from_manifest(&strand_manifest, "MessyWavy").ok_or_else(|| {
            io::Error::other("MessyWavy groom range missing from strand manifest")
        })?;
    let strand_meta = fs::read(&strand_meta_path)?;
    let strand_vertex_bytes = fs::read(&strand_vertices_path)?;
    if strand_meta.len() % 12 != 0 || strand_vertex_bytes.len() % 12 != 0 {
        return Err(io::Error::other("full strand binary length is not a 12-byte multiple").into());
    }
    let total_strand_records = strand_meta.len() / 12;
    let total_strand_vertices = strand_vertex_bytes.len() / 12;
    if messy_strand_start
        .checked_add(messy_strand_count)
        .is_none_or(|end| end > total_strand_records)
    {
        return Err(io::Error::other("MessyWavy strand range out of bounds").into());
    }
    let mut vertex_cursor = 0usize;
    for record_index in 0..messy_strand_start {
        let record_offset = record_index * 12;
        let vertex_count = usize::try_from(i32::from_le_bytes(
            strand_meta[record_offset..record_offset + 4]
                .try_into()
                .expect("four strand-meta bytes"),
        ))
        .map_err(|_| io::Error::other("negative strand vertex count before MessyWavy"))?;
        vertex_cursor = vertex_cursor
            .checked_add(vertex_count)
            .ok_or("strand vertex offset overflow")?;
    }
    let mut non_guide_count = 0usize;
    for record_index in messy_strand_start..messy_strand_start + messy_strand_count {
        let record_offset = record_index * 12;
        let guide_flag = i32::from_le_bytes(
            strand_meta[record_offset + 4..record_offset + 8]
                .try_into()
                .expect("four strand-meta bytes"),
        );
        if guide_flag != 1 {
            non_guide_count += 1;
        }
    }
    let known_non_guide = messy_strand_count - groom_summaries[messy_index].guide_strands;
    if non_guide_count != known_non_guide {
        return Err(io::Error::other(format!(
            "MessyWavy non-guide count {non_guide_count} != {known_non_guide}"
        ))
        .into());
    }
    let follower_take = 32_768usize.min(non_guide_count);
    let mut chosen_non_guide = vec![false; non_guide_count];
    for k in 0..follower_take {
        let ordinal = (k * non_guide_count + non_guide_count / 2) / follower_take;
        chosen_non_guide[ordinal.min(non_guide_count.saturating_sub(1))] = true;
    }
    let chosen_count = chosen_non_guide.iter().filter(|chosen| **chosen).count();
    if chosen_count != follower_take {
        return Err(io::Error::other(format!(
            "uniform MessyWavy subset produced {chosen_count} unique strands, wanted {follower_take}"
        ))
        .into());
    }
    let messy_vertex_start = vertex_cursor;
    let messy_source_vertices = groom_summaries[messy_index].source_vertices;
    let messy_widths = read_f32_bin(
        &workspace.join("port_mounts/persona-mc-tina-groom-attrs-messy-vertex-width-f32.bin"),
        messy_source_vertices,
        "MessyWavy vertex width",
    )?;
    let messy_colors = read_f32_bin(
        &workspace.join("port_mounts/persona-mc-tina-groom-attrs-messy-vertex-color-f32.bin"),
        messy_source_vertices * 3,
        "MessyWavy vertex color",
    )?;
    let mut follower_strands = Vec::with_capacity(follower_take);
    let mut all_follower_strands = Vec::with_capacity(non_guide_count);
    let mut selected_vertices = 0usize;
    let mut all_follower_vertices = 0usize;
    let mut non_guide_ordinal = 0usize;
    for record_index in messy_strand_start..messy_strand_start + messy_strand_count {
        let record_offset = record_index * 12;
        let vertex_count = usize::try_from(i32::from_le_bytes(
            strand_meta[record_offset..record_offset + 4]
                .try_into()
                .expect("four strand-meta bytes"),
        ))
        .map_err(|_| io::Error::other("negative MessyWavy vertex count"))?;
        let guide_flag = i32::from_le_bytes(
            strand_meta[record_offset + 4..record_offset + 8]
                .try_into()
                .expect("four strand-meta bytes"),
        );
        if guide_flag == 1 {
            vertex_cursor += vertex_count;
            continue;
        }
        let chosen = chosen_non_guide[non_guide_ordinal];
        non_guide_ordinal += 1;
        let attribute_vertex_start = vertex_cursor - messy_vertex_start;
        let width_slice = messy_widths
            .get(attribute_vertex_start..attribute_vertex_start + vertex_count)
            .ok_or("follower width vertices out of range in MessyWavy attribute array")?;
        let start = vertex_cursor
            .checked_mul(12)
            .ok_or("strand vertex byte offset overflow")?;
        let byte_count = vertex_count
            .checked_mul(12)
            .ok_or("strand vertex byte count overflow")?;
        let slice = strand_vertex_bytes
            .get(start..start + byte_count)
            .ok_or("follower strand out of range in full vertex binary")?;
        let mut points = Vec::with_capacity(vertex_count);
        for chunk in slice.chunks_exact(12) {
            let ue = [
                f32::from_le_bytes(chunk[0..4].try_into().expect("four follower bytes")),
                f32::from_le_bytes(chunk[4..8].try_into().expect("four follower bytes")),
                f32::from_le_bytes(chunk[8..12].try_into().expect("four follower bytes")),
            ];
            // This branch is the MessyWavy follower data; use the same
            // per-groom seat as its guides (Updo/High are not this path).
            let point = convert_ue_guide_position(ue) + MESSY_WAVY_SEAT_M;
            if !point.is_finite() {
                return Err(io::Error::other("non-finite follower hair position").into());
            }
            points.push(point);
        }
        let root = points[0];
        let widths = width_slice
            .iter()
            .map(|&width_cm| source_hair_radius_m(width_cm, false))
            .collect();
        let root_normal = (points[1] - points[0]).normalize_or(Vec3::Y);
        let tint = mean_strand_linear_rgb(&messy_colors, attribute_vertex_start, vertex_count);
        let strand = HairStrand {
            root_pos: root,
            root_normal,
            control_points: points[1..].to_vec(),
            widths,
            tint,
        };
        if chosen {
            selected_vertices += vertex_count;
            follower_strands.push(strand.clone());
        }
        all_follower_vertices += vertex_count;
        all_follower_strands.push(strand);
        vertex_cursor += vertex_count;
    }
    if follower_strands.len() != follower_take
        || all_follower_strands.len() != non_guide_count
        || non_guide_ordinal != non_guide_count
        || vertex_cursor - messy_vertex_start != messy_source_vertices
    {
        return Err(io::Error::other(format!(
            "follower extraction mismatch: {} subset / {} all / {non_guide_ordinal} non-guide vs {follower_take}/{non_guide_count}; attribute vertices {} of {messy_source_vertices}",
            follower_strands.len(),
            all_follower_strands.len(),
            vertex_cursor - messy_vertex_start,
        ))
        .into());
    }
    println!(
        "follower subset: {follower_take} of {non_guide_count} MessyWavy non-guide strands (ordinary guide_flag=0; 0 guide strands included) selected uniformly by rounded k*n/32768 ordinal; {selected_vertices} vertices (avg {:.2} pts/strand); source vertex-width radii, per-strand mean linear vertex-color tint, root_normal=normalize(P1-P0), no Y shift; full binary {total_strand_vertices} vertices / {total_strand_records} metadata records",
        selected_vertices as f32 / follower_take as f32,
    );
    println!(
        "all follower candidates assembled: {non_guide_count} non-guide MessyWavy strands / {all_follower_vertices} vertices (avg {:.2} pts/strand); + {} source guide strands = {} full MessyWavy strands / {} vertices",
        all_follower_vertices as f32 / non_guide_count as f32,
        groom_summaries[messy_index].guide_strands,
        non_guide_count + groom_summaries[messy_index].guide_strands,
        all_follower_vertices + groom_summaries[messy_index].guide_vertices,
    );
    drop(strand_vertex_bytes);
    drop(strand_meta);
    drop(messy_widths);
    drop(messy_colors);

    let follower_rgba = render_clay_with_hair(
        &gpu,
        &reference_subset.positions,
        &reference_subset.indices,
        &follower_strands,
        32_768,
    )
    .map_err(io::Error::other)?;
    let guide_rgba = render_clay_with_hair(
        &gpu,
        &reference_subset.positions,
        &reference_subset.indices,
        messy_strands,
        32_768,
    )
    .map_err(io::Error::other)?;
    describe_tile(
        "MC Tina MessyWavy followers (32768 non-guide subset, source attributes)",
        &follower_rgba,
    );
    describe_tile(
        "MC Tina MessyWavy guides only (715, source attributes)",
        &guide_rgba,
    );
    let follower_tile = tile(
        "MC Tina MessyWavy followers (32768 non-guide subset, source attributes)",
        follower_rgba,
    )?;
    let guide_tile = tile(
        "MC Tina MessyWavy guides only (715, source attributes)",
        guide_rgba,
    )?;
    for (name, tile) in [
        ("mc-tina-groom-followers.png", &follower_tile),
        ("mc-tina-groom-guides-messy.png", &guide_tile),
    ] {
        let path = output.join(name);
        tile.save(&path)?;
        println!(
            "wrote {} ({} bytes)",
            path.display(),
            fs::metadata(&path)?.len()
        );
    }
    let mut follower_board = image::RgbaImage::new(TILE * 2, TILE);
    image::imageops::replace(&mut follower_board, &guide_tile, 0, 0);
    image::imageops::replace(&mut follower_board, &follower_tile, i64::from(TILE), 0);
    let follower_board_path = output.join("mc-tina-groom-followers-board.png");
    follower_board.save(&follower_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        follower_board_path.display(),
        fs::metadata(&follower_board_path)?.len()
    );
    println!(
        "follower comparison: left/guide-only tile = 715 source MessyWavy guides; right/follower tile = 32768 non-guide follower strands only, same 640x640 clay head camera, source vertex widths and per-strand mean linear vertex-color tints"
    );

    let all_hair_start = std::time::Instant::now();
    let all_follower_count = all_follower_strands.len();
    let mut all_messy_strands = Vec::with_capacity(all_follower_count + messy_strands.len());
    all_messy_strands.extend(all_follower_strands.drain(..));
    all_messy_strands.extend(messy_strands.iter().cloned());
    let all_messy_vertices = all_follower_vertices + groom_summaries[messy_index].guide_vertices;
    if all_messy_strands.len() != 68_005 {
        return Err(io::Error::other(format!(
            "full MessyWavy strand count {} != 68005",
            all_messy_strands.len()
        ))
        .into());
    }
    println!(
        "full MessyWavy hair: {all_follower_count} non-guide followers + {} guides = {} strands / {all_messy_vertices} vertices; HeroLod0 nominal max_hair_strands=32768; set public dispatch.lod_budget.max_hair_strands=68005 (renderer's hero pass does not clamp hero_strands by this field)",
        all_messy_strands.len() - all_follower_count,
        all_messy_strands.len(),
    );
    let all_followers_rgba = render_clay_with_hair(
        &gpu,
        &reference_subset.positions,
        &reference_subset.indices,
        &all_messy_strands,
        68_005,
    )
    .map_err(io::Error::other)?;
    let all_render_elapsed = all_hair_start.elapsed();
    println!(
        "all 68,005 MessyWavy strands rendered in {:.3} s wall (includes vector assembly + upload/render helper call; excludes metadata extraction)",
        all_render_elapsed.as_secs_f64()
    );
    describe_tile(
        "MC Tina MessyWavy ALL 68005 strands (67290 followers + 715 guides, source attributes)",
        &all_followers_rgba,
    );
    let all_followers_tile = tile("MC Tina MessyWavy ALL 68005 strands", all_followers_rgba)?;
    let all_followers_path = output.join("mc-tina-groom-all-followers.png");
    all_followers_tile.save(&all_followers_path)?;
    println!(
        "wrote {} ({} bytes)",
        all_followers_path.display(),
        fs::metadata(&all_followers_path)?.len()
    );
    println!(
        "all-followers tile: 640x640, all 67,290 non-guide MessyWavy followers + 715 source guides = 68,005 strands using source widths/colors/root tangents; nominal 32,768 budget overridden through public dispatch.lod_budget.max_hair_strands"
    );
    let mut followers_all_board = image::RgbaImage::new(TILE * 2, TILE);
    image::imageops::replace(&mut followers_all_board, &follower_tile, 0, 0);
    image::imageops::replace(
        &mut followers_all_board,
        &all_followers_tile,
        i64::from(TILE),
        0,
    );
    let followers_all_board_path = output.join("mc-tina-groom-followers-all-board.png");
    followers_all_board.save(&followers_all_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        followers_all_board_path.display(),
        fs::metadata(&followers_all_board_path)?.len()
    );
    println!(
        "followers-all board layout: left = 32,768 non-guide subset tile; right = all 68,005 MessyWavy strands (67,290 followers + 715 guides), same 640x640 clay head camera"
    );
    drop(follower_strands);

    println!("--- full-body assembly with all 68,005 MessyWavy strands ---");
    // The earlier texture buffers were dropped before reading the 137 MB hair
    // binary; reload the chosen four textures for this final textured render.
    let (fb_head_albedo, fb_head_w, fb_head_h) = load_png_rgba(&albedo_path)?;
    let (fb_head_normal_source, fb_head_nw, fb_head_nh) = load_png_rgba(&normal_path)?;
    let (fb_body_override, fb_body_w, fb_body_h) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-Body.png"))?;
    let (fb_body_override_normal, fb_body_nw, fb_body_nh) =
        load_png_rgba(&texture_dir.join("persona-mc-tina-source-2__7db508b9.png"))?;
    if (fb_head_w, fb_head_h) != (texture_width, texture_height)
        || (fb_head_nw, fb_head_nh) != (texture_width, texture_height)
        || (fb_body_w, fb_body_h) != (4096, 4096)
        || (fb_body_nw, fb_body_nh) != (4096, 4096)
    {
        return Err(io::Error::other("full-body followers texture dimension mismatch").into());
    }
    let mut fb_head_normal_inverted = fb_head_normal_source.clone();
    for pixel in fb_head_normal_inverted.chunks_exact_mut(4) {
        pixel[1] = 255 - pixel[1];
    }
    let fb_chosen_head_normal: &[u8] = if FLIP_HEAD_NORMAL_GREEN {
        &fb_head_normal_inverted
    } else {
        &fb_head_normal_source
    };
    let fb_start = std::time::Instant::now();
    let fb_clay = render_full_body_scene(
        &gpu,
        Some(&body_surface),
        Some(&face_surface),
        Some(&shorts),
        Some(&top),
        Some(&all_messy_strands),
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    let fb_textured = render_textured_full_body(
        &gpu,
        &body_surface,
        &texture_head_surface,
        &texture_rest_surface,
        &shorts,
        &top,
        Some(&all_messy_strands),
        FullBodyTextures {
            body_albedo: (&fb_body_override[..], fb_body_w, fb_body_h),
            body_normal: Some((&fb_body_override_normal[..], fb_body_nw, fb_body_nh)),
            body_srmf: None,
            body_authored: None,
            head_albedo: (&fb_head_albedo[..], texture_width, texture_height),
            head_normal: (fb_chosen_head_normal, texture_width, texture_height),
            shorts: flat_shorts_garment(),
            top: flat_top_garment(),
        },
        (scene_min, scene_max),
        false,
        FULL_BODY_W,
        FULL_BODY_H,
    )
    .map_err(io::Error::other)?;
    println!(
        "full-body all-followers renders: two 640x960 renders (neutral clay + textured) with 68,005 strands / 3,115,191 vertices took {:.3} s wall (includes both dispatches' hair vec clones/upload; excludes texture reload)",
        fb_start.elapsed().as_secs_f64()
    );
    let fb_clay_tile = tile_sized(
        "full body followers clay",
        fb_clay,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let fb_textured_tile = tile_sized(
        "full body followers textured",
        fb_textured,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    for (label, tile) in [
        ("followers-clay", &fb_clay_tile),
        ("followers-textured", &fb_textured_tile),
    ] {
        describe_tile_sized(
            &format!("MC Tina full-body {label}"),
            tile.as_raw(),
            FULL_BODY_W,
            FULL_BODY_H,
        );
    }
    for (name, tile) in [
        ("mc-tina-full-body-followers-clay.png", &fb_clay_tile),
        ("mc-tina-full-body-followers.png", &fb_textured_tile),
    ] {
        let path = output.join(name);
        tile.save(&path)?;
        println!(
            "wrote {} ({} bytes)",
            path.display(),
            fs::metadata(&path)?.len()
        );
    }
    let mut fb_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H * 2);
    image::imageops::replace(&mut fb_board, &assembly_tile, 0, 0);
    image::imageops::replace(&mut fb_board, &fb_clay_tile, i64::from(FULL_BODY_W), 0);
    image::imageops::replace(&mut fb_board, &flat_normal_tile, 0, i64::from(FULL_BODY_H));
    image::imageops::replace(
        &mut fb_board,
        &fb_textured_tile,
        i64::from(FULL_BODY_W),
        i64::from(FULL_BODY_H),
    );
    let fb_board_path = output.join("mc-tina-full-body-followers-board.png");
    fb_board.save(&fb_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        fb_board_path.display(),
        fs::metadata(&fb_board_path)?.len()
    );
    println!(
        "full-body followers board layout: 2x2 at {FULL_BODY_W}x{FULL_BODY_H}: top-left neutral clay GUIDE-only reference; top-right neutral clay with all 68,005 followers; bottom-left textured GUIDE-only reference; bottom-right textured with all 68,005 followers (same scene bounds/camera)"
    );
    println!("--- G5-1: all three source grooms at full follower counts, full-body assembly ---");
    {
        let g5_manifest = fs::read_to_string(&strand_manifest_path)?;
        let g5_meta = fs::read(&strand_meta_path)?;
        let g5_vertex_bytes = fs::read(&strand_vertices_path)?;
        let mut g5_tiles = Vec::new();
        for slug in ["updo-dutch-braid", "high-ponytail", "messy"] {
            let (name, groom_strands, count, guides, vertices, guide_vertices) =
                load_groom_full_strands(
                    &workspace,
                    slug,
                    &g5_manifest,
                    &g5_meta,
                    &g5_vertex_bytes,
                )?;
            let g5_start = std::time::Instant::now();
            let g5_rgba = render_full_body_scene_subdivided(
                &gpu,
                Some(&body_surface),
                Some(&face_surface),
                Some(&shorts),
                Some(&top),
                Some(&groom_strands),
                (scene_min, scene_max),
                false,
                FULL_BODY_W,
                FULL_BODY_H,
                1,
            )
            .map_err(io::Error::other)?;
            let g5_tile = tile_sized(
                &format!("G5 full-body {name}"),
                g5_rgba,
                FULL_BODY_W,
                FULL_BODY_H,
            )?;
            let g5_path = output.join(format!("g5-full-{slug}-fullbody.png"));
            g5_tile.save(&g5_path)?;
            println!(
                "wrote {} ({} bytes) · {name} · {count} strands / {guides} guides / {guide_vertices} guide vertices / {vertices} vertices · {:.2} s",
                g5_path.display(),
                fs::metadata(&g5_path)?.len(),
                g5_start.elapsed().as_secs_f64()
            );
            g5_tiles.push(g5_tile);
            drop(groom_strands);
        }
        let mut g5_board = image::RgbaImage::new(FULL_BODY_W * 3, FULL_BODY_H);
        for (i, tile) in g5_tiles.iter().enumerate() {
            image::imageops::replace(&mut g5_board, tile, (i as i64) * i64::from(FULL_BODY_W), 0);
        }
        let g5_board_path = output.join("g5-full-three-groom-fullbody-board.png");
        g5_board.save(&g5_board_path)?;
        println!(
            "wrote {} ({} bytes) · left→right UpdoDutchBraid | HighPonytail | MessyWavy, same full-body camera and lights",
            g5_board_path.display(),
            fs::metadata(&g5_board_path)?.len()
        );
    }
    println!("--- UE FThumbnailPreviewScene default-light matched Persona comparison ---");
    // UE light rays travel along FRotationMatrix(Pitch,Yaw,Roll).GetUnitAxis(X).
    // Persona x/y/z = UE x/z/y (the matched camera axis frame), and the shader
    // wants a direction toward the light, so use -forward with the axis remap.
    let ue_dir_2 = ue_directional_light_to_persona(-40.0, -144.678);
    let ue_dir_3 = ue_directional_light_to_persona(299.235, 144.993);
    let ue_dir_base = ue_directional_light_to_persona(304.736, 39.84);
    let parity_lighting = PersonaStudioLightingOverride {
        key_direction: ue_dir_2,
        key_intensity: 5.0,
        key_color: [1.0, 1.0, 1.0],
        fill_direction: ue_dir_3,
        fill_intensity: 1.0,
        fill_color: [1.0, 1.0, 1.0],
        rim_direction: ue_dir_base,
        rim_intensity: 0.2,
        rim_color: [1.0, 1.0, 1.0],
        ambient_scale: 1.69,
        exposure: 0.28,
        black_background: true,
    };
    println!(
        "UE default lights mapped: DirectionalLight2 (key, int 5.0, pitch -40 yaw -144.678) toward={:.6?}; DirectionalLight3 (fill, int 1.0, pitch 299.235 yaw 144.993) toward={:.6?}; base directional (rim, int 0.2, pitch 304.736 yaw 39.84) toward={:.6?}; colors = white, sky ambient scale 1.69, exposure 0.28 (calibrated to the UE matched mean luma 20.47; Persona normal comparison is 1.10), black background",
        ue_dir_2, ue_dir_3, ue_dir_base
    );
    let parity_size = 1280_u32;
    let parity_rgba = render_textured_clay(
        &gpu,
        &texture_head_surface,
        &texture_rest_surface,
        &fb_head_albedo,
        fb_chosen_head_normal,
        texture_width,
        texture_height,
        Some(&parity_lighting),
        parity_size,
        parity_size,
    )
    .map_err(io::Error::other)?;
    describe_tile_sized(
        "MC Tina parity Persona matched-light (neutral textured)",
        &parity_rgba,
        parity_size,
        parity_size,
    );
    let parity_tile = tile_sized(
        "MC Tina parity Persona matched-light",
        parity_rgba,
        parity_size,
        parity_size,
    )?;
    let parity_path = output.join("mc-tina-parity-persona-matched-light.png");
    parity_tile.save(&parity_path)?;
    println!(
        "wrote {} ({} bytes)",
        parity_path.display(),
        fs::metadata(&parity_path)?.len()
    );
    let ue_matched_path = output.join("mc-tina-ue-reference-matched.png");
    if ue_matched_path.is_file() {
        let ue_reference = image::open(&ue_matched_path)
            .map_err(|error| {
                io::Error::other(format!("cannot open UE matched reference: {error}"))
            })?
            .to_rgba8();
        let ue_small = image::imageops::resize(
            &ue_reference,
            TILE,
            TILE,
            image::imageops::FilterType::Triangle,
        );
        let parity_small = image::imageops::resize(
            &parity_tile,
            TILE,
            TILE,
            image::imageops::FilterType::Triangle,
        );
        let mut parity_board = image::RgbaImage::new(TILE * 2, TILE);
        image::imageops::replace(&mut parity_board, &ue_small, 0, 0);
        image::imageops::replace(&mut parity_board, &parity_small, i64::from(TILE), 0);
        let parity_board_path = output.join("mc-tina-parity-light-board.png");
        parity_board.save(&parity_board_path)?;
        println!(
            "wrote {} ({} bytes)",
            parity_board_path.display(),
            fs::metadata(&parity_board_path)?.len()
        );
        println!(
            "parity light board layout: 1280x640; left = UE 5.9 matched capture (1280->640 Triangle), right = same-camera Persona neutral textured tile with UE-default-light approximation (1280->640 Triangle); no labels"
        );
    } else {
        println!(
            "parity light board skipped: {} is absent (tile still written)",
            ue_matched_path.display()
        );
    }

    println!("--- parity eyes: is_eye=true with PersonaEyeGpuPass ---");
    let look_path = workspace.join("port_mounts/persona-mc-tina-look.json");
    let look_text = fs::read_to_string(&look_path)?;
    let look = MhpkgLookSpec::from_json_str(&look_text).map_err(io::Error::other)?;
    let iris_rgb = look_iris_rgb(&look);
    let look_iris = &look.eyes_settings.eye_left.iris;
    println!(
        "look iris settings: pattern={} primary_u={:.6} primary_v={:.6} secondary_u={:.6} secondary_v={:.6} color_blend={:.6} global_saturation={:.3} global_tint=({:.6},{:.6},{:.6}) -> diagnostic linear eye_iris_rgb=[{:.6},{:.6},{:.6}] (global tint + primary_v applied to a warm-amber base; U/V are not sRGB)",
        look_iris.pattern,
        look_iris.primary_color_u,
        look_iris.primary_color_v,
        look_iris.secondary_color_u,
        look_iris.secondary_color_v,
        look_iris.color_blend,
        look_iris.global_saturation,
        look_iris.global_tint.r,
        look_iris.global_tint.g,
        look_iris.global_tint.b,
        iris_rgb[0],
        iris_rgb[1],
        iris_rgb[2]
    );
    let eye_teeth_surface =
        build_surface(&document, geometry, &neutral_skinned, reversed, |name| {
            name.starts_with("teeth")
        })?;
    let eye_left_surface =
        build_surface(&document, geometry, &neutral_skinned, reversed, |name| {
            name.starts_with("eyeLeft")
        })?;
    let eye_right_surface =
        build_surface(&document, geometry, &neutral_skinned, reversed, |name| {
            name.starts_with("eyeRight")
        })?;
    let eye_center_radius = |surface: &SurfaceMesh| -> (Vec3, f32) {
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for &point in &surface.positions {
            min = min.min(point);
            max = max.max(point);
        }
        let center = (min + max) * 0.5;
        let radius = surface
            .positions
            .iter()
            .map(|&point| (point - center).length())
            .fold(0.0_f32, f32::max);
        (center, radius)
    };
    let (left_center, left_radius) = eye_center_radius(&eye_left_surface);
    let (right_center, right_radius) = eye_center_radius(&eye_right_surface);
    println!(
        "parity eye submeshes: teeth {} verts/{} tris; eyeLeft {} verts/{} tris (center {:?} radius {:.4} m); eyeRight {} verts/{} tris (center {:?} radius {:.4} m); eyes use glTF/DNA UVs and no eye albedo texture (alpha-zero fallback -> procedural iris)",
        eye_teeth_surface.positions.len(),
        eye_teeth_surface.indices.len() / 3,
        eye_left_surface.positions.len(),
        eye_left_surface.indices.len() / 3,
        left_center.to_array(),
        left_radius,
        eye_right_surface.positions.len(),
        eye_right_surface.indices.len() / 3,
        right_center.to_array(),
        right_radius,
    );
    let parity_eyes_rgba = render_textured_clay_with_eyes(
        &gpu,
        &texture_head_surface,
        &eye_teeth_surface,
        &eye_left_surface,
        &eye_right_surface,
        &fb_head_albedo,
        fb_chosen_head_normal,
        texture_width,
        texture_height,
        iris_rgb,
        &parity_lighting,
        parity_size,
        parity_size,
    )
    .map_err(io::Error::other)?;
    describe_tile_sized(
        "MC Tina parity Persona matched-light + is_eye pass",
        &parity_eyes_rgba,
        parity_size,
        parity_size,
    );
    let parity_eyes_tile = tile_sized(
        "MC Tina parity Persona matched-light + is_eye",
        parity_eyes_rgba,
        parity_size,
        parity_size,
    )?;
    let parity_eyes_path = output.join("mc-tina-parity-persona-matched-light-eyes.png");
    parity_eyes_tile.save(&parity_eyes_path)?;
    println!(
        "wrote {} ({} bytes)",
        parity_eyes_path.display(),
        fs::metadata(&parity_eyes_path)?.len()
    );
    if ue_matched_path.is_file() {
        let ue_reference = image::open(&ue_matched_path)
            .map_err(|error| {
                io::Error::other(format!("cannot open UE matched reference: {error}"))
            })?
            .to_rgba8();
        let ue_small = image::imageops::resize(
            &ue_reference,
            TILE,
            TILE,
            image::imageops::FilterType::Triangle,
        );
        let parity_eyes_small = image::imageops::resize(
            &parity_eyes_tile,
            TILE,
            TILE,
            image::imageops::FilterType::Triangle,
        );
        let mut parity_eyes_board = image::RgbaImage::new(TILE * 2, TILE);
        image::imageops::replace(&mut parity_eyes_board, &ue_small, 0, 0);
        image::imageops::replace(
            &mut parity_eyes_board,
            &parity_eyes_small,
            i64::from(TILE),
            0,
        );
        let parity_eyes_board_path = output.join("mc-tina-parity-light-eyes-board.png");
        parity_eyes_board.save(&parity_eyes_board_path)?;
        println!(
            "wrote {} ({} bytes)",
            parity_eyes_board_path.display(),
            fs::metadata(&parity_eyes_board_path)?.len()
        );
        println!(
            "parity eyes board layout: 1280x640; left = UE matched capture, right = same-camera Persona neutral textured tile with UE default light approximation plus is_eye=true eyeLeft/eyeRight submeshes and procedural eye shader; no labels"
        );
    } else {
        println!(
            "parity eyes board skipped: {} is absent (tile still written)",
            ue_matched_path.display()
        );
    }
    Ok(())
}

fn build_meshes(
    document: &DnaV28Document,
    geometry: &DnaV28Geometry,
    lod0: &[usize],
    reverse: bool,
) -> Result<(ClayMesh, ClayMesh, ClayMesh), Box<dyn std::error::Error>> {
    let mut head = ClayMesh::default();
    let mut reference_subset = ClayMesh::default();
    let mut all_parts = ClayMesh::default();
    for &mesh_index in lod0 {
        let mesh = geometry
            .meshes
            .get(mesh_index)
            .ok_or("LOD0 mesh index out of range")?;
        let name = document
            .definition
            .mesh_names
            .get(mesh_index)
            .map_or("?", String::as_str);
        append_mesh(&mut all_parts, mesh, reverse)?;
        let head_only = name.starts_with("head");
        if is_reference_part(name) {
            append_mesh(&mut reference_subset, mesh, reverse)?;
        }
        if head_only {
            append_mesh(&mut head, mesh, reverse)?;
        }
    }
    Ok((head, reference_subset, all_parts))
}

fn append_mesh(
    target: &mut ClayMesh,
    mesh: &DnaV28MeshGeometry,
    reverse: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let base = u32::try_from(target.positions.len())?;
    for layout in &mesh.vertex_layouts {
        let position = *mesh
            .positions
            .get(layout.position_index as usize)
            .ok_or("vertex layout position index out of range")?;
        if position.iter().any(|value| !value.is_finite()) {
            return Err(io::Error::other("non-finite DNA position").into());
        }
        target.positions.push(convert_position(position));
        let normal = *mesh
            .normals
            .get(layout.normal_index as usize)
            .ok_or("vertex layout normal index out of range")?;
        target
            .dna_normals
            .push(Vec3::new(-normal[0], normal[1], normal[2]).normalize_or(Vec3::Z));
    }
    append_faces(&mut target.indices, mesh, base, reverse)
}

fn append_faces(
    indices: &mut Vec<u32>,
    mesh: &DnaV28MeshGeometry,
    base: u32,
    reverse: bool,
) -> Result<(), Box<dyn std::error::Error>> {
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
            indices.extend(triangle.map(|vertex| base + vertex));
        }
    }
    Ok(())
}

/// Builds the same head + teeth + eyeLeft + eyeRight subset from an evaluated
/// and skinned LOD0 geometry. The topology matches `build_meshes`; only the
/// positions come from `skin_dna_v28`.
fn build_posed_subset(
    document: &DnaV28Document,
    geometry: &DnaV28Geometry,
    skinned: &DnaV28SkinnedGeometry,
    reverse: bool,
) -> Result<ClayMesh, Box<dyn std::error::Error>> {
    let mut target = ClayMesh::default();
    for skinned_mesh in &skinned.meshes {
        let mesh_index = usize::from(skinned_mesh.mesh_index);
        let name = document
            .definition
            .mesh_names
            .get(mesh_index)
            .map_or("?", String::as_str);
        if !is_reference_part(name) {
            continue;
        }
        let mesh = geometry
            .meshes
            .get(mesh_index)
            .ok_or("skinned mesh index out of range")?;
        let layout_positions = skinned_mesh.layout_positions(mesh);
        if layout_positions.len() != mesh.vertex_layouts.len() {
            return Err(io::Error::other(format!(
                "skinned mesh {mesh_index} has {} layout positions for {} layouts",
                layout_positions.len(),
                mesh.vertex_layouts.len()
            ))
            .into());
        }
        let base = u32::try_from(target.positions.len())?;
        for position in layout_positions {
            if position.iter().any(|value| !value.is_finite()) {
                return Err(io::Error::other("non-finite skinned DNA position").into());
            }
            target.positions.push(convert_position(position));
        }
        append_faces(&mut target.indices, mesh, base, reverse)?;
    }
    Ok(target)
}

/// Builds a layout-vertex surface from an evaluated/skinned LOD0 geometry,
/// carrying the authored (or re-skinned) normals and real per-layout UVs.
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
        return Err(io::Error::other(format!(
            "layout attribute count mismatch: positions={} normals={} layouts={}",
            layout_positions.len(),
            layout_normals.len(),
            mesh.vertex_layouts.len()
        ))
        .into());
    }
    let base = u32::try_from(target.positions.len())?;
    for (index, layout) in mesh.vertex_layouts.iter().enumerate() {
        let position = layout_positions[index];
        if position.iter().any(|value| !value.is_finite()) {
            return Err(io::Error::other("non-finite skinned DNA position").into());
        }
        target.positions.push(convert_position(position));
        let normal = layout_normals[index];
        if normal.iter().any(|value| !value.is_finite()) {
            return Err(io::Error::other("non-finite skinned DNA normal").into());
        }
        target
            .normals
            .push(Vec3::new(-normal[0], normal[1], normal[2]).normalize_or(Vec3::Z));
        let uv = *mesh
            .texture_coordinates
            .get(layout.texture_coordinate_index as usize)
            .ok_or("vertex layout texture coordinate index out of range")?;
        if uv.iter().any(|value| !value.is_finite()) {
            return Err(io::Error::other("non-finite DNA texture coordinate").into());
        }
        // The DNA stores bottom-left-origin UVs; Persona's sampled textures use
        // the top-left origin used by the OBJ/GLB exporter (`1 - v`).
        target.uvs.push(Vec2::new(uv[0], 1.0 - uv[1]));
    }
    append_faces(&mut target.indices, mesh, base, reverse)
}

/// Same fixed portrait camera/lights and clay SRMF as `render_comparison_clay`,
/// but with the authored 4K head albedo/normal textures on the head submesh.
/// Teeth and eye globes remain simple clay submeshes.
fn render_textured_clay(
    gpu: &WgpuRenderDevice,
    head: &SurfaceMesh,
    rest: &SurfaceMesh,
    albedo_rgba: &[u8],
    normal_rgba: &[u8],
    texture_width: u32,
    texture_height: u32,
    lighting: Option<&PersonaStudioLightingOverride>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let head_submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &head.positions,
            normals: &head.normals,
            uvs: &head.uvs,
            indices: &head.indices,
            albedo_rgba: Some((albedo_rgba, texture_width, texture_height)),
            normal_rgba: Some((normal_rgba, texture_width, texture_height)),
            srmf_rgba: Some((&CLAY_SRMF, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };
    let rest_submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &rest.positions,
            normals: &rest.normals,
            uvs: &rest.uvs,
            indices: &rest.indices,
            albedo_rgba: Some((&CLAY_ALBEDO, 1, 1)),
            normal_rgba: None,
            srmf_rgba: Some((&CLAY_SRMF, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };
    let dispatch = PersonaGpuFrameDispatch::from_persona(
        &SkinComplexionParams {
            melanin: 0.24,
            hemoglobin_flush: 0.0,
            oil_sheen: 0.0,
            pore_scale: 0.0,
            scatter_radius_mm: 0.06,
            freckle_density: 0.0,
            ..Default::default()
        },
        PersonaLodTier::HeroLod0,
        &[],
        &[],
    );
    if let Some(lighting) = lighting {
        gpu.render_persona_comparison_with_lighting_rgba(
            &dispatch,
            &[head_submesh, rest_submesh],
            width,
            height,
            lighting,
        )
    } else {
        gpu.render_persona_comparison_rgba(&dispatch, &[head_submesh, rest_submesh], width, height)
    }
}

fn eye_submesh_from_surface(eye: &SurfaceMesh) -> PersonaCharacterSubmesh<'_> {
    PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &eye.positions,
            normals: &eye.normals,
            uvs: &eye.uvs,
            indices: &eye.indices,
            // None selects the eye pass's 1x1 alpha-zero fallback, which disables
            // the optional iris texture blend and uses the procedural iris path.
            albedo_rgba: None,
            normal_rgba: None,
            srmf_rgba: None,
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_textured_clay_with_eyes(
    gpu: &WgpuRenderDevice,
    head: &SurfaceMesh,
    teeth: &SurfaceMesh,
    eye_left: &SurfaceMesh,
    eye_right: &SurfaceMesh,
    albedo_rgba: &[u8],
    normal_rgba: &[u8],
    texture_width: u32,
    texture_height: u32,
    iris_color: [f32; 3],
    lighting: &PersonaStudioLightingOverride,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let head_submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &head.positions,
            normals: &head.normals,
            uvs: &head.uvs,
            indices: &head.indices,
            albedo_rgba: Some((albedo_rgba, texture_width, texture_height)),
            normal_rgba: Some((normal_rgba, texture_width, texture_height)),
            srmf_rgba: Some((&CLAY_SRMF, 1, 1)),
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
            albedo_rgba: Some((&CLAY_ALBEDO, 1, 1)),
            normal_rgba: None,
            srmf_rgba: Some((&CLAY_SRMF, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };
    let mut dispatch = PersonaGpuFrameDispatch::from_persona(
        &SkinComplexionParams {
            melanin: 0.24,
            hemoglobin_flush: 0.0,
            oil_sheen: 0.0,
            pore_scale: 0.0,
            scatter_radius_mm: 0.06,
            freckle_density: 0.0,
            ..Default::default()
        },
        PersonaLodTier::HeroLod0,
        &[],
        &[],
    );
    dispatch.eye_iris_rgb = Some(iris_color);
    gpu.render_persona_comparison_with_lighting_rgba(
        &dispatch,
        &[
            head_submesh,
            teeth_submesh,
            eye_submesh_from_surface(eye_left),
            eye_submesh_from_surface(eye_right),
        ],
        width,
        height,
        lighting,
    )
}

/// Derive a diagnostic linear iris RGB from the authored MhpkgLookSpec.
/// MetaHuman's `primary_color_u/v` are UE iris color-picker coordinates, not
/// sRGB, and the look JSON carries no literal iris RGB. We use the authored
/// global tint and primary value, applied to a warm-amber diagnostic base.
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

fn cloth_block_offsets(
    manifest: &str,
    asset_name: &str,
    block_name: &str,
) -> Option<(usize, usize)> {
    let asset_marker = format!("\"asset_name\": \"{asset_name}\"");
    let start = manifest.find(&asset_marker)?;
    let rest = &manifest[start..];
    let next_asset = rest[asset_marker.len()..].find("\"asset_name\": \"");
    let section = match next_asset {
        Some(offset) => &rest[..asset_marker.len() + offset],
        None => rest,
    };
    let block_marker = format!("\"{block_name}\": {{");
    let block_start = section.find(&block_marker)?;
    let block = &section[block_start..];
    Some((
        json_usize_after(block, &["offset"])?,
        json_usize_after(block, &["count"])?,
    ))
}

fn normal_agreement(positions: &[Vec3], indices: &[u32], normals: &[Vec3]) -> f32 {
    let computed = mesh_normals(positions, indices);
    let mut agreeing = 0usize;
    let mut total = 0usize;
    for (computed, authored) in computed.iter().zip(normals) {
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

/// Loads one selected cloth render mesh from the flat C++ ChaosClothAsset
/// blocks. UE positions/normals use the same axis mapping as the groom guides;
/// the index winding is checked against the authored normals (UE's winding is
/// opposite the Persona front face after the axis permutation).
fn load_cloth_surface(
    manifest: &str,
    data: &[u8],
    asset_name: &str,
) -> Result<SurfaceMesh, Box<dyn std::error::Error>> {
    let (position_offset, position_count) =
        cloth_block_offsets(manifest, asset_name, "render_positions")
            .ok_or("cloth render_positions block missing")?;
    let (normal_offset, normal_count) = cloth_block_offsets(manifest, asset_name, "render_normals")
        .ok_or("cloth render_normals block missing")?;
    let (index_offset, index_count) = cloth_block_offsets(manifest, asset_name, "render_indices")
        .ok_or("cloth render_indices block missing")?;
    let (uv_offset, uv_count) = cloth_block_offsets(manifest, asset_name, "render_uvs")
        .ok_or("cloth render_uvs block missing")?;
    let (uv_channel_count_offset, uv_channel_count_len) =
        cloth_block_offsets(manifest, asset_name, "render_uv_channel_counts")
            .ok_or("cloth render_uv_channel_counts block missing")?;
    if position_count == 0 || position_count != normal_count || index_count == 0 {
        return Err(io::Error::other(format!(
            "{asset_name} invalid cloth counts: positions={position_count} normals={normal_count} triangles={index_count}"
        ))
        .into());
    }
    if uv_channel_count_len != position_count {
        return Err(io::Error::other(format!(
            "{asset_name} UV channel-count array has {uv_channel_count_len} entries for {position_count} vertices"
        ))
        .into());
    }
    let position_bytes = position_count
        .checked_mul(12)
        .ok_or("cloth position byte size overflow")?;
    let normal_bytes = normal_count
        .checked_mul(12)
        .ok_or("cloth normal byte size overflow")?;
    let index_bytes = index_count
        .checked_mul(12)
        .ok_or("cloth index byte size overflow")?;
    let position_slice = data
        .get(position_offset..position_offset + position_bytes)
        .ok_or("cloth render_positions block out of range")?;
    let normal_slice = data
        .get(normal_offset..normal_offset + normal_bytes)
        .ok_or("cloth render_normals block out of range")?;
    let index_slice = data
        .get(index_offset..index_offset + index_bytes)
        .ok_or("cloth render_indices block out of range")?;
    let uv_bytes = uv_count
        .checked_mul(8)
        .ok_or("cloth UV byte size overflow")?;
    let uv_channel_count_bytes = uv_channel_count_len
        .checked_mul(4)
        .ok_or("cloth UV channel-count byte size overflow")?;
    let uv_slice = data
        .get(uv_offset..uv_offset + uv_bytes)
        .ok_or("cloth render_uvs block out of range")?;
    let uv_channel_count_slice = data
        .get(uv_channel_count_offset..uv_channel_count_offset + uv_channel_count_bytes)
        .ok_or("cloth render_uv_channel_counts block out of range")?;

    let mut mesh = SurfaceMesh::default();
    for chunk in position_slice.chunks_exact(12) {
        let ue = [
            f32::from_le_bytes(chunk[0..4].try_into().expect("four cloth bytes")),
            f32::from_le_bytes(chunk[4..8].try_into().expect("four cloth bytes")),
            f32::from_le_bytes(chunk[8..12].try_into().expect("four cloth bytes")),
        ];
        let point = convert_cloth_position(ue);
        if !point.is_finite() {
            return Err(io::Error::other("non-finite cloth position").into());
        }
        mesh.positions.push(point);
    }
    for chunk in normal_slice.chunks_exact(12) {
        let n = [
            f32::from_le_bytes(chunk[0..4].try_into().expect("four cloth bytes")),
            f32::from_le_bytes(chunk[4..8].try_into().expect("four cloth bytes")),
            f32::from_le_bytes(chunk[8..12].try_into().expect("four cloth bytes")),
        ];
        let normal = convert_cloth_normal(n);
        if !normal.is_finite() {
            return Err(io::Error::other("non-finite cloth normal").into());
        }
        mesh.normals.push(normal.normalize_or(Vec3::Z));
    }
    // Render UV sets are concatenated per vertex: channel counts give the
    // per-vertex prefix sums into the flat f32x2 array. CA_tt101 carries three
    // sets (its UE graph blends cotton/knit/fishnet across them); the shorts
    // carry one. The glTF material slot samples UV0 (glTF TEXCOORD_0 default),
    // and the source UVs are already top-left/down like glTF (no v flip).
    let mut uv_sets: Vec<Vec<Vec2>> = Vec::new();
    let mut uv_cursor = 0usize;
    let mut channel_histogram = [0usize; 8];
    for (vertex, chunk) in uv_channel_count_slice.chunks_exact(4).enumerate() {
        let channels = i32::from_le_bytes(chunk.try_into().expect("four cloth bytes"));
        let channels = usize::try_from(channels).map_err(|_| {
            io::Error::other(format!(
                "{asset_name} vertex {vertex} negative UV channel count"
            ))
        })?;
        if channels == 0 || channels > channel_histogram.len() {
            return Err(io::Error::other(format!(
                "{asset_name} vertex {vertex} has unsupported UV channel count {channels}"
            ))
            .into());
        }
        channel_histogram[channels - 1] += 1;
        for channel in 0..channels {
            let entry = uv_slice
                .get(uv_cursor * 8..(uv_cursor + 1) * 8)
                .ok_or("cloth render_uvs block shorter than channel counts")?;
            let u = f32::from_le_bytes(entry[0..4].try_into().expect("four cloth bytes"));
            let v = f32::from_le_bytes(entry[4..8].try_into().expect("four cloth bytes"));
            if !u.is_finite() || !v.is_finite() {
                return Err(io::Error::other("non-finite cloth texture coordinate").into());
            }
            if uv_sets.len() <= channel {
                uv_sets.push(Vec::with_capacity(position_count));
            }
            uv_sets[channel].push(Vec2::new(u, v));
            uv_cursor += 1;
        }
    }
    if uv_cursor != uv_count {
        return Err(io::Error::other(format!(
            "{asset_name} UV channel counts consumed {uv_cursor} of {uv_count} UV components"
        ))
        .into());
    }
    if uv_sets.is_empty() || uv_sets.iter().any(|set| set.len() != position_count) {
        return Err(io::Error::other(format!(
            "{asset_name} UV sets are inhomogeneous across vertices"
        ))
        .into());
    }
    for (channel, set) in uv_sets.iter().enumerate() {
        let mut min = Vec2::splat(f32::INFINITY);
        let mut max = Vec2::splat(f32::NEG_INFINITY);
        let mut outside = 0usize;
        for uv in set {
            min = min.min(*uv);
            max = max.max(*uv);
            if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 {
                outside += 1;
            }
        }
        println!(
            "cloth {asset_name} UV{channel}: {} coords, u[{:.3},{:.3}] v[{:.3},{:.3}], outside [0,1]: {} ({:.2}%)",
            set.len(),
            min.x,
            max.x,
            min.y,
            max.y,
            outside,
            100.0 * outside as f32 / set.len() as f32
        );
    }
    println!(
        "cloth {asset_name} UV sets: {} (vertex channel-count histogram {}..{}), material samples UV0; source UV orientation = glTF top-left (no flip)",
        uv_sets.len(),
        channel_histogram
            .iter()
            .position(|count| *count > 0)
            .map_or(0, |index| index + 1),
        channel_histogram
            .iter()
            .rposition(|count| *count > 0)
            .map_or(0, |index| index + 1),
    );
    mesh.uv_set_count = uv_sets.len();
    mesh.uvs = uv_sets[0].clone();
    let mut raw_indices = Vec::with_capacity(index_count * 3);
    for chunk in index_slice.chunks_exact(12) {
        for value in chunk.chunks_exact(4) {
            let index = i32::from_le_bytes(value.try_into().expect("four cloth bytes"));
            if index < 0 || index as usize >= position_count {
                return Err(io::Error::other("cloth index out of range").into());
            }
            raw_indices.push(index as u32);
        }
    }
    let agreement_before = normal_agreement(&mesh.positions, &raw_indices, &mesh.normals);
    if agreement_before < 0.5 {
        for triangle in raw_indices.chunks_exact(3) {
            mesh.indices.extend([triangle[0], triangle[2], triangle[1]]);
        }
    } else {
        mesh.indices = raw_indices;
    }
    let agreement_after = normal_agreement(&mesh.positions, &mesh.indices, &mesh.normals);
    let (min, max) = bounds(&mesh.positions).ok_or("cloth mesh has no positions")?;
    println!(
        "cloth {asset_name}: {position_count} render vertices / {index_count} triangles; authored-normal agreement {:.1}% raw -> {:.1}% after {} winding; Persona bounds min={} max={}",
        agreement_before * 100.0,
        agreement_after * 100.0,
        if agreement_before < 0.5 {
            "reversed"
        } else {
            "kept"
        },
        vector(min),
        vector(max),
    );
    Ok(mesh)
}

fn full_body_submesh<'a>(
    mesh: &'a SurfaceMesh,
    albedo: &'static [u8; 4],
) -> PersonaCharacterSubmesh<'a> {
    PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &mesh.positions,
            normals: &mesh.normals,
            uvs: &mesh.uvs,
            indices: &mesh.indices,
            albedo_rgba: Some((albedo, 1, 1)),
            normal_rgba: None,
            srmf_rgba: Some((&CLAY_SRMF, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    }
}

/// Neutral full-character assembly in the public auto-bounds lineup camera.
/// `auto_bounds` uses `render_persona_lineup_offscreen_rgba`; the other stage
/// diagnostics reuse the full scene bounds through
/// `render_persona_character_view_rgba` so their framing is identical.
#[allow(clippy::too_many_arguments)]
fn render_full_body_scene(
    gpu: &WgpuRenderDevice,
    body: Option<&SurfaceMesh>,
    face: Option<&SurfaceMesh>,
    shorts: Option<&SurfaceMesh>,
    top: Option<&SurfaceMesh>,
    hair: Option<&[HairStrand]>,
    bounds: (Vec3, Vec3),
    auto_bounds: bool,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    render_full_body_scene_subdivided(
        gpu,
        body,
        face,
        shorts,
        top,
        hair,
        bounds,
        auto_bounds,
        width,
        height,
        2,
    )
}

/// Round 42: the full-source grooms exceed the 1 GiB storage binding limit at
/// subdivisions=2 (Updo: next_power_of_two segments × 96 B = 1.5 GB). The
/// Round-24 compact tier (subdivisions=1) halves the segments and fits.
fn render_full_body_scene_subdivided(
    gpu: &WgpuRenderDevice,
    body: Option<&SurfaceMesh>,
    face: Option<&SurfaceMesh>,
    shorts: Option<&SurfaceMesh>,
    top: Option<&SurfaceMesh>,
    hair: Option<&[HairStrand]>,
    bounds: (Vec3, Vec3),
    auto_bounds: bool,
    width: u32,
    height: u32,
    subdivisions: u32,
) -> Result<Vec<u8>, String> {
    let mut submeshes = Vec::new();
    if let Some(mesh) = body {
        submeshes.push(full_body_submesh(mesh, &BODY_ALBEDO));
    }
    if let Some(mesh) = face {
        submeshes.push(full_body_submesh(mesh, &CLAY_ALBEDO));
    }
    if let Some(mesh) = shorts {
        submeshes.push(full_body_submesh(mesh, &SHORTS_ALBEDO));
    }
    if let Some(mesh) = top {
        submeshes.push(full_body_submesh(mesh, &TOP_ALBEDO));
    }
    if submeshes.is_empty() {
        return Err("full-body scene has no submeshes".into());
    }
    let mut dispatch = PersonaGpuFrameDispatch::from_persona(
        &SkinComplexionParams {
            melanin: 0.24,
            hemoglobin_flush: 0.0,
            oil_sheen: 0.0,
            pore_scale: 0.0,
            scatter_radius_mm: 0.06,
            freckle_density: 0.0,
            ..Default::default()
        },
        PersonaLodTier::HeroLod0,
        &[],
        &[],
    )
    .with_hair_appearance(HAIR_BASE_FALLBACK_RGB, 0.83, 0.24);
    if let Some(hair) = hair {
        dispatch.lod_budget.max_hair_strands =
            dispatch.lod_budget.max_hair_strands.max(hair.len() as u32);
        dispatch = dispatch.with_hero_strands(hair.to_vec(), None);
        dispatch.hero_strand_radii_m = SOURCE_HAIR_RADIUS_BOUNDS_M;
    }
    dispatch.hero_strand_subdivisions = subdivisions.clamp(1, 2);
    if auto_bounds {
        let entry = PersonaLineupEntry {
            dispatch: &dispatch,
            submeshes: &submeshes,
        };
        gpu.render_persona_lineup_offscreen_rgba(&[entry], width, height)
    } else {
        gpu.render_persona_character_view_rgba(
            &dispatch,
            &submeshes,
            [width, height],
            [7.0, 2.0],
            Some(bounds),
            &[],
        )
    }
}

/// One garment's authored material slot (albedo / normal / SRMF) plus the
/// linear base-colour factor. `tint` is the glTF `baseColorFactor` for the
/// `vivi tt101` top, whose slot has no base-colour texture.
#[derive(Clone, Copy)]
struct GarmentTextures<'a> {
    albedo: (&'a [u8], u32, u32),
    normal: Option<(&'a [u8], u32, u32)>,
    srmf: Option<(&'a [u8], u32, u32)>,
    tint: [f32; 4],
}

fn flat_shorts_garment() -> GarmentTextures<'static> {
    GarmentTextures {
        albedo: (&SHORTS_ALBEDO, 1, 1),
        normal: None,
        srmf: None,
        tint: [1.0; 4],
    }
}

fn flat_top_garment() -> GarmentTextures<'static> {
    GarmentTextures {
        albedo: (&TOP_ALBEDO, 1, 1),
        normal: None,
        srmf: None,
        tint: [1.0; 4],
    }
}

#[derive(Clone, Copy)]
struct FullBodyTextures<'a> {
    body_albedo: (&'a [u8], u32, u32),
    body_normal: Option<(&'a [u8], u32, u32)>,
    body_srmf: Option<(&'a [u8], u32, u32)>,
    /// Authored metallic/fuzz/MFP planes finally consumed by the skin shader.
    body_authored: Option<PersonaAuthoredSkinChannels<'a>>,
    head_albedo: (&'a [u8], u32, u32),
    head_normal: (&'a [u8], u32, u32),
    /// Authored garment material slots sampled with the cloth UV0 set.
    shorts: GarmentTextures<'a>,
    top: GarmentTextures<'a>,
}

fn textured_full_body_submesh<'a>(
    mesh: &'a SurfaceMesh,
    albedo: (&'a [u8], u32, u32),
    normal: Option<(&'a [u8], u32, u32)>,
    srmf: Option<(&'a [u8], u32, u32)>,
    tint: [f32; 4],
    authored_skin: Option<PersonaAuthoredSkinChannels<'a>>,
) -> PersonaCharacterSubmesh<'a> {
    PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &mesh.positions,
            normals: &mesh.normals,
            uvs: &mesh.uvs,
            indices: &mesh.indices,
            albedo_rgba: Some(albedo),
            normal_rgba: normal,
            srmf_rgba: Some(srmf.unwrap_or((&CLAY_SRMF, 1, 1))),
            authored_skin,
        },
        base_color_tint: tint,
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_textured_full_body(
    gpu: &WgpuRenderDevice,
    body: &SurfaceMesh,
    head: &SurfaceMesh,
    rest: &SurfaceMesh,
    shorts: &SurfaceMesh,
    top: &SurfaceMesh,
    hair: Option<&[HairStrand]>,
    textures: FullBodyTextures<'_>,
    bounds: (Vec3, Vec3),
    auto_bounds: bool,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let submeshes = vec![
        textured_full_body_submesh(
            body,
            textures.body_albedo,
            textures.body_normal,
            textures.body_srmf,
            [1.0; 4],
            textures.body_authored,
        ),
        textured_full_body_submesh(
            head,
            textures.head_albedo,
            Some(textures.head_normal),
            None,
            [1.0; 4],
            None,
        ),
        full_body_submesh(rest, &CLAY_ALBEDO),
        textured_full_body_submesh(
            shorts,
            textures.shorts.albedo,
            textures.shorts.normal,
            textures.shorts.srmf,
            textures.shorts.tint,
            None,
        ),
        textured_full_body_submesh(
            top,
            textures.top.albedo,
            textures.top.normal,
            textures.top.srmf,
            textures.top.tint,
            None,
        ),
    ];
    let mut dispatch = PersonaGpuFrameDispatch::from_persona(
        &SkinComplexionParams {
            melanin: 0.24,
            hemoglobin_flush: 0.0,
            oil_sheen: 0.0,
            pore_scale: 0.0,
            scatter_radius_mm: 0.06,
            freckle_density: 0.0,
            ..Default::default()
        },
        PersonaLodTier::HeroLod0,
        &[],
        &[],
    )
    .with_hair_appearance(HAIR_BASE_FALLBACK_RGB, 0.83, 0.24);
    if let Some(hair) = hair {
        dispatch.lod_budget.max_hair_strands =
            dispatch.lod_budget.max_hair_strands.max(hair.len() as u32);
        dispatch = dispatch.with_hero_strands(hair.to_vec(), None);
        dispatch.hero_strand_radii_m = SOURCE_HAIR_RADIUS_BOUNDS_M;
    }
    if auto_bounds {
        let entry = PersonaLineupEntry {
            dispatch: &dispatch,
            submeshes: &submeshes,
        };
        gpu.render_persona_lineup_offscreen_rgba(&[entry], width, height)
    } else {
        gpu.render_persona_character_view_rgba(
            &dispatch,
            &submeshes,
            [width, height],
            [7.0, 2.0],
            Some(bounds),
            &[],
        )
    }
}

#[derive(Clone, Copy)]
struct SurfaceHit {
    point: Vec3,
    normal: Vec3,
    signed_distance: f32,
}

#[derive(Clone, Copy)]
struct BodyBvhTriangle {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    na: Vec3,
    nb: Vec3,
    nc: Vec3,
    face_normal: Vec3,
    centroid: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

#[derive(Clone, Copy)]
struct BodyBvhNode {
    aabb_min: Vec3,
    aabb_max: Vec3,
    /// Leaf: `count > 0` with triangles in `order[first..first + count]`.
    /// Interior: `count == 0` and child nodes at `first` and `first + 1`.
    first: usize,
    count: usize,
}

/// A small AABB BVH over the neutral body's layout triangles. This is only
/// used by the clearly-heuristic seating diagnostic, not by the raw boards.
struct BodySurfaceBvh {
    triangles: Vec<BodyBvhTriangle>,
    order: Vec<usize>,
    nodes: Vec<BodyBvhNode>,
}

impl BodySurfaceBvh {
    fn from_surface(mesh: &SurfaceMesh) -> Self {
        let mut triangles = Vec::new();
        for triangle in mesh.indices.chunks_exact(3) {
            let (i0, i1, i2) = (
                triangle[0] as usize,
                triangle[1] as usize,
                triangle[2] as usize,
            );
            let (a, b, c) = (mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]);
            let cross = (b - a).cross(c - a);
            if cross.length_squared() <= 1.0e-20 || !cross.is_finite() {
                continue;
            }
            let face_normal = cross.normalize();
            let centroid = (a + b + c) / 3.0;
            triangles.push(BodyBvhTriangle {
                a,
                b,
                c,
                na: mesh.normals[i0].normalize_or_zero(),
                nb: mesh.normals[i1].normalize_or_zero(),
                nc: mesh.normals[i2].normalize_or_zero(),
                face_normal,
                centroid,
                aabb_min: a.min(b).min(c),
                aabb_max: a.max(b).max(c),
            });
        }
        let order = (0..triangles.len()).collect();
        let mut bvh = Self {
            triangles,
            order,
            nodes: Vec::new(),
        };
        if !bvh.triangles.is_empty() {
            let count = bvh.triangles.len();
            bvh.nodes.push(BodyBvhNode {
                aabb_min: Vec3::ZERO,
                aabb_max: Vec3::ZERO,
                first: 0,
                count,
            });
            bvh.subdivide(0);
        }
        bvh
    }

    fn subdivide(&mut self, node_index: usize) {
        let first = self.nodes[node_index].first;
        let count = self.nodes[node_index].count;
        let end = first + count;
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let mut centroid_min = Vec3::splat(f32::INFINITY);
        let mut centroid_max = Vec3::splat(f32::NEG_INFINITY);
        for &triangle_index in &self.order[first..end] {
            let triangle = &self.triangles[triangle_index];
            aabb_min = aabb_min.min(triangle.aabb_min);
            aabb_max = aabb_max.max(triangle.aabb_max);
            centroid_min = centroid_min.min(triangle.centroid);
            centroid_max = centroid_max.max(triangle.centroid);
        }
        self.nodes[node_index].aabb_min = aabb_min;
        self.nodes[node_index].aabb_max = aabb_max;
        if count <= 8 {
            return;
        }
        let extent = centroid_max - centroid_min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        if extent[axis] <= 1.0e-12 {
            return;
        }
        let mid = first + count / 2;
        self.order[first..end].select_nth_unstable_by(count / 2, |&left, &right| {
            self.triangles[left].centroid[axis].total_cmp(&self.triangles[right].centroid[axis])
        });
        let left_index = self.nodes.len();
        self.nodes.push(BodyBvhNode {
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            first,
            count: mid - first,
        });
        self.nodes.push(BodyBvhNode {
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            first: mid,
            count: end - mid,
        });
        self.nodes[node_index].first = left_index;
        self.nodes[node_index].count = 0;
        self.subdivide(left_index);
        self.subdivide(left_index + 1);
    }

    fn closest_hit(&self, query: Vec3) -> Option<SurfaceHit> {
        if self.nodes.is_empty() || !query.is_finite() {
            return None;
        }
        let mut best_distance_sq = f32::INFINITY;
        let mut best: Option<(usize, Vec3, [f32; 3])> = None;
        let mut stack = vec![0usize];
        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index];
            if body_aabb_distance_sq(query, node.aabb_min, node.aabb_max) > best_distance_sq {
                continue;
            }
            if node.count > 0 {
                for &triangle_index in &self.order[node.first..node.first + node.count] {
                    let triangle = &self.triangles[triangle_index];
                    if body_aabb_distance_sq(query, triangle.aabb_min, triangle.aabb_max)
                        > best_distance_sq
                    {
                        continue;
                    }
                    let (point, barycentric) = garment_closest_point_on_triangle(
                        query, triangle.a, triangle.b, triangle.c,
                    );
                    let distance_sq = query.distance_squared(point);
                    if distance_sq < best_distance_sq {
                        best_distance_sq = distance_sq;
                        best = Some((triangle_index, point, barycentric));
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let left_distance = body_aabb_distance_sq(
                    query,
                    self.nodes[left].aabb_min,
                    self.nodes[left].aabb_max,
                );
                let right_distance = body_aabb_distance_sq(
                    query,
                    self.nodes[right].aabb_min,
                    self.nodes[right].aabb_max,
                );
                if left_distance <= right_distance {
                    if right_distance <= best_distance_sq {
                        stack.push(right);
                    }
                    if left_distance <= best_distance_sq {
                        stack.push(left);
                    }
                } else {
                    if left_distance <= best_distance_sq {
                        stack.push(left);
                    }
                    if right_distance <= best_distance_sq {
                        stack.push(right);
                    }
                }
            }
        }
        let (triangle_index, point, barycentric) = best?;
        let triangle = &self.triangles[triangle_index];
        let interpolated = triangle.na * barycentric[0]
            + triangle.nb * barycentric[1]
            + triangle.nc * barycentric[2];
        let mut normal = if interpolated.length_squared() > 1.0e-8 {
            interpolated.normalize()
        } else {
            triangle.face_normal
        };
        if normal.dot(triangle.face_normal) < 0.0 {
            normal = triangle.face_normal;
        }
        let signed_distance = (query - point).dot(normal);
        Some(SurfaceHit {
            point,
            normal,
            signed_distance,
        })
    }
}

fn body_aabb_distance_sq(point: Vec3, aabb_min: Vec3, aabb_max: Vec3) -> f32 {
    let clamped = point.clamp(aabb_min, aabb_max);
    point.distance_squared(clamped)
}

/// Ericson, Real-Time Collision Detection 5.1.5; returns closest point and
/// barycentric coordinates `[u, v, w]` for triangle `(a, b, c)`.
fn garment_closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1.0e-20 {
            d1 / denom
        } else {
            0.0
        };
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1.0e-20 {
            d2 / denom
        } else {
            0.0
        };
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1.0e-20 {
            (d4 - d3) / denom
        } else {
            0.0
        };
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let sum = va + vb + vc;
    if sum.abs() <= 1.0e-20 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, [u, v, w])
}

#[derive(Clone, Copy, Debug, Default)]
struct GarmentSeatStats {
    vertices: usize,
    inside: usize,
    below_clearance: usize,
    min_signed: f32,
    max_signed: f32,
    sum_signed: f64,
}

fn garment_seat_stats(
    bvh: &BodySurfaceBvh,
    positions: &[Vec3],
    clearance: f32,
) -> GarmentSeatStats {
    let mut stats = GarmentSeatStats {
        vertices: positions.len(),
        min_signed: f32::INFINITY,
        max_signed: f32::NEG_INFINITY,
        ..Default::default()
    };
    for point in positions {
        if let Some(hit) = bvh.closest_hit(*point) {
            if hit.signed_distance < 0.0 {
                stats.inside += 1;
            }
            if hit.signed_distance < clearance {
                stats.below_clearance += 1;
            }
            stats.min_signed = stats.min_signed.min(hit.signed_distance);
            stats.max_signed = stats.max_signed.max(hit.signed_distance);
            stats.sum_signed += f64::from(hit.signed_distance);
        }
    }
    stats
}

fn merge_seat_stats(left: &GarmentSeatStats, right: &GarmentSeatStats) -> GarmentSeatStats {
    GarmentSeatStats {
        vertices: left.vertices + right.vertices,
        inside: left.inside + right.inside,
        below_clearance: left.below_clearance + right.below_clearance,
        min_signed: left.min_signed.min(right.min_signed),
        max_signed: left.max_signed.max(right.max_signed),
        sum_signed: left.sum_signed + right.sum_signed,
    }
}

fn print_seat_stats(label: &str, stats: &GarmentSeatStats, clearance: f32) {
    let percentage = |value: usize| 100.0 * value as f32 / stats.vertices.max(1) as f32;
    println!(
        "{label}: {} verts; inside signed<0: {} ({:.2}%); below {:.1}mm clearance: {} ({:.2}%); signed min {:.2}mm max {:.2}mm mean {:.2}mm",
        stats.vertices,
        stats.inside,
        percentage(stats.inside),
        clearance * 1000.0,
        stats.below_clearance,
        percentage(stats.below_clearance),
        stats.min_signed * 1000.0,
        stats.max_signed * 1000.0,
        stats.sum_signed / stats.vertices.max(1) as f64 * 1000.0,
    );
}

/// All triangle centroid samples and all 3-per-triangle edge-midpoint samples
/// (duplicate seam vertices/edges included). Used for the stronger v2 clearance
/// check; centroids and edge midpoints are not added to the mesh.
fn collect_cloth_triangle_samples(meshes: &[&SurfaceMesh]) -> (Vec<Vec3>, Vec<Vec3>) {
    let mut centroids = Vec::new();
    let mut edge_midpoints = Vec::new();
    for mesh in meshes {
        for triangle in mesh.indices.chunks_exact(3) {
            let a = mesh.positions[triangle[0] as usize];
            let b = mesh.positions[triangle[1] as usize];
            let c = mesh.positions[triangle[2] as usize];
            centroids.push((a + b + c) / 3.0);
            edge_midpoints.push((a + b) * 0.5);
            edge_midpoints.push((a + c) * 0.5);
            edge_midpoints.push((b + c) * 0.5);
        }
    }
    (centroids, edge_midpoints)
}

/// One uniform 4-way midpoint subdivision of a cloth SurfaceMesh. Original
/// vertices keep their indices; unique edge midpoints are appended once and
/// shared by both adjacent triangles. Positions are midpoint averages of the
/// already-seated v1 cloth and still need the subsequent body-surface push.
fn subdivide_surface_mesh(mesh: &SurfaceMesh) -> SurfaceMesh {
    use std::collections::HashMap;
    let mut positions = mesh.positions.clone();
    let mut edge_midpoints: HashMap<(u32, u32), u32> = HashMap::new();
    let mut indices = Vec::with_capacity(mesh.indices.len() * 4);
    for triangle in mesh.indices.chunks_exact(3) {
        let a = triangle[0];
        let b = triangle[1];
        let c = triangle[2];
        let pa = positions[a as usize];
        let pb = positions[b as usize];
        let pc = positions[c as usize];
        let mut edge_midpoint = |left: u32, right: u32, p_left: Vec3, p_right: Vec3| -> u32 {
            let key = if left < right {
                (left, right)
            } else {
                (right, left)
            };
            if let Some(&index) = edge_midpoints.get(&key) {
                return index;
            }
            let index = positions.len() as u32;
            positions.push((p_left + p_right) * 0.5);
            edge_midpoints.insert(key, index);
            index
        };
        let ab = edge_midpoint(a, b, pa, pb);
        let ac = edge_midpoint(a, c, pa, pc);
        let bc = edge_midpoint(b, c, pb, pc);
        indices.extend_from_slice(&[a, ab, ac, ab, b, bc, ac, bc, c, ab, bc, ac]);
    }
    let uv_count = positions.len();
    SurfaceMesh {
        positions,
        normals: vec![Vec3::ZERO; uv_count],
        uvs: vec![Vec2::ZERO; uv_count],
        indices,
        uv_set_count: 0,
    }
}

fn load_png_rgba(path: &Path) -> Result<(Vec<u8>, u32, u32), Box<dyn std::error::Error>> {
    let image = image::open(path)
        .map_err(|error| io::Error::other(format!("{}: {error}", path.display())))?
        .to_rgba8();
    let (width, height) = image.dimensions();
    Ok((image.into_raw(), width, height))
}

/// UE `TC_NORMALMAP` textures are DirectX (-Y); `PersonaMeshInput::normal_rgba`
/// documents OpenGL (+Y) tangent space, so the source green channel is
/// inverted like the head/T_Body normal diagnostics.
fn invert_green_channel(rgba: &[u8]) -> Vec<u8> {
    let mut inverted = rgba.to_vec();
    for pixel in inverted.chunks_exact_mut(4) {
        pixel[1] = 255 - pixel[1];
    }
    inverted
}

/// A linear-roughness garment SRMF: constant specular 0.5, cavity 1, no skin
/// flush; `G` is filled from the authored roughness map when one exists.
fn garment_srmf_from_roughness(roughness_rgba: &[u8]) -> Vec<u8> {
    let mut srmf = Vec::with_capacity(roughness_rgba.len());
    for pixel in roughness_rgba.chunks_exact(4) {
        srmf.extend_from_slice(&[128, pixel[0], 255, 0]);
    }
    srmf
}

/// UE (X forward, Y right, Z up) -> DNA -> Persona preview basis, with the same
/// fixed portrait offsets used for the face geometry. This is the groom guide
/// mapping; cloth render arrays use [`convert_cloth_position`] instead.
fn convert_ue_guide_position(position: [f32; 3]) -> Vec3 {
    Vec3::new(
        position[1] * 0.01,
        position[2] * 0.01 + PORTRAIT_Y_OFFSET,
        position[0] * 0.01 + PORTRAIT_Z_OFFSET,
    )
}

/// ChaosClothAsset render arrays (the standalone `CA_tt101` top and
/// `CA_ARCJ_SHORTS` shorts) are in the DCC centimetre basis, not the UE
/// forward/right/up basis used by the groom guides. The outfit basis verified
/// against the Creator-evaluated `Character.glb` slots is
/// `(x, y, z) -> (-x, z, y) * 0.01 m`
/// (`docs/persona/authored-wardrobe-import.md`). The same portrait offsets as
/// the DNA body (`convert_position`) are added so cloth stays in the
/// full-body scene frame.
///
/// Round 8 and earlier used the groom mapping `(y, z, x)` plus the offsets:
/// that is a 90-degree yaw rotation of the garment around the body, which is
/// why the top strap climbed the neck and the shorts read as one side panel.
fn convert_cloth_position(position: [f32; 3]) -> Vec3 {
    Vec3::new(
        -position[0] * CM_TO_M,
        position[2] * CM_TO_M + PORTRAIT_Y_OFFSET,
        position[1] * CM_TO_M + PORTRAIT_Z_OFFSET,
    )
}

/// Vector form of the cloth basis `(-x, z, y)` (no translation).
fn convert_cloth_normal(normal: [f32; 3]) -> Vec3 {
    Vec3::new(-normal[0], normal[2], normal[1])
}

fn groom_range_from_manifest(manifest: &str, name_contains: &str) -> Option<(usize, usize)> {
    let grooms_section = manifest.split("\"grooms\"").nth(1)?;
    for part in grooms_section.split("\"groom\":").skip(1) {
        let name = json_string_after(part)?;
        if name.contains(name_contains) {
            let start = json_usize_after(part, &["strand_start_index"])?;
            let count = json_usize_after(part, &["strand_count"])?;
            return Some((start, count));
        }
    }
    None
}

fn json_string_after(text: &str) -> Option<String> {
    let start = text.find('"')?;
    let rest = &text[start + 1..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// Minimal scalar reader for the flat fields in the strand manifest (the
/// render example crate does not depend on `serde_json`). Keys are followed in
/// sequence so nested fields such as `guide_vertices_file.float32_triples`
/// resolve to the intended object.
fn json_usize_after(text: &str, keys: &[&str]) -> Option<usize> {
    let mut scope = text;
    for (index, key) in keys.iter().enumerate() {
        let needle = format!("\"{key}\"");
        let position = scope.find(&needle)?;
        if index + 1 == keys.len() {
            let rest = scope[position + needle.len()..].trim_start();
            let rest = rest.strip_prefix(':')?.trim_start();
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            return digits.parse().ok();
        }
        scope = &scope[position + needle.len()..];
    }
    None
}

fn source_hair_radius_m(width_cm: f32, is_guide: bool) -> f32 {
    // `GroomBuilder` stores `PointsRadius = Width * 0.5`; FHairDescription
    // widths are diameters in UE centimetres. A zero-width guide is forced to
    // 0.01 cm by GroomBuilder.cpp:2390 before that conversion.
    let effective_width_cm = if is_guide && width_cm == 0.0 {
        0.01
    } else {
        width_cm
    };
    effective_width_cm * 0.5 * CM_TO_M
}

/// `HairStrand.tint` is one linear RGB multiplier per strand while the source
/// `Vertex::Color` is per control point. Use the arithmetic mean of the
/// strand's linear FVector3f samples as the least-squares constant per-strand
/// approximation; no gamma conversion or renormalisation is applied.
fn mean_strand_linear_rgb(colors: &[f32], vertex_start: usize, vertex_count: usize) -> Vec3 {
    let slice = &colors[vertex_start * 3..(vertex_start + vertex_count) * 3];
    let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
    for rgb in slice.chunks_exact(3) {
        r += f64::from(rgb[0]);
        g += f64::from(rgb[1]);
        b += f64::from(rgb[2]);
    }
    let inv = 1.0 / vertex_count as f64;
    Vec3::new((r * inv) as f32, (g * inv) as f32, (b * inv) as f32)
}

fn read_f32_bin(
    path: &Path,
    expected_elements: usize,
    label: &str,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))?;
    if bytes.len() != expected_elements.saturating_mul(4) {
        return Err(io::Error::other(format!(
            "{label} {} has {} bytes, expected {expected_elements} float32 values",
            path.display(),
            bytes.len()
        ))
        .into());
    }
    let mut out = Vec::with_capacity(expected_elements);
    for chunk in bytes.chunks_exact(4) {
        let value = f32::from_le_bytes(chunk.try_into().expect("four attribute bytes"));
        if !value.is_finite() {
            return Err(
                io::Error::other(format!("non-finite {label} in {}", path.display())).into(),
            );
        }
        out.push(value);
    }
    Ok(out)
}

/// Loads the guide-flagged strands from the C++ `FHairDescription` dump and
/// applies the Round 8 source attributes. The guide-only position binary order
/// matches ascending guide strands after filtering the full metadata by
/// `guide_flag == 1`; per-groom manifest totals are verified. Widths are the
/// source vertex diameters, root normals are normalize(P1-P0), and tints are
/// the per-strand mean of the source linear vertex colours. Roots are NOT
/// vertically shifted (the binding asset attaches them at their source rest
/// positions).
/// Round-41 G5-1: build ALL source strands (guide + follower) for one groom
/// from the authenticated C++ probe dump (vertex positions, strand meta with
/// vertex_count/guide_flag/group_index, Round-8 widths/colours). The
/// per-groom seat is the same as `load_groom_guides`: Updo/HighPonytail use
/// source positions, MessyWavy adds MESSY_WAVY_SEAT_M (clay diagnostic).
fn load_groom_full_strands(
    workspace: &Path,
    slug: &str,
    manifest: &str,
    meta: &[u8],
    vertex_bytes: &[u8],
) -> Result<(String, Vec<HairStrand>, usize, usize, usize, usize), Box<dyn std::error::Error>> {
    let grooms_section = manifest
        .split("\"grooms\"")
        .nth(1)
        .ok_or("groom manifest has no grooms array")?;
    let groom_parts: Vec<&str> = grooms_section.split("\"groom\":").skip(1).collect();
    for groom in groom_parts {
        let name = json_string_after(groom).unwrap_or_default();
        let matches = name.contains("UpdoDutchBraid") && slug == "updo-dutch-braid"
            || name.contains("HighPonytail") && slug == "high-ponytail"
            || name.contains("MessyWavy") && slug == "messy";
        if !matches {
            continue;
        }
        let start =
            json_usize_after(groom, &["strand_start_index"]).ok_or("strand_start_index missing")?;
        let count = json_usize_after(groom, &["strand_count"]).ok_or("strand_count missing")?;
        let vertex_start =
            json_usize_after(groom, &["vertex_start_index"]).ok_or("vertex_start_index missing")?;
        let vertex_count_expected =
            json_usize_after(groom, &["vertex_count"]).ok_or("vertex_count missing")?;
        let guide_expected =
            json_usize_after(groom, &["guide_strands"]).ok_or("guide_strands missing")?;
        let guide_vertices_expected =
            json_usize_after(groom, &["guide_vertices"]).ok_or("guide_vertices missing")?;
        if start.checked_add(count).is_none_or(|e| e > meta.len() / 12)
            || vertex_start
                .checked_add(vertex_count_expected)
                .is_none_or(|e| e > vertex_bytes.len() / 12)
        {
            return Err(io::Error::other(format!("groom {name} range out of bounds")).into());
        }
        let widths_path = workspace.join(format!(
            "port_mounts/persona-mc-tina-groom-attrs-{slug}-vertex-width-f32.bin"
        ));
        let colors_path = workspace.join(format!(
            "port_mounts/persona-mc-tina-groom-attrs-{slug}-vertex-color-f32.bin"
        ));
        let widths = read_f32_bin(&widths_path, vertex_count_expected, "vertex width")?;
        let colors = read_f32_bin(&colors_path, vertex_count_expected * 3, "vertex color")?;
        let mut strands = Vec::with_capacity(count);
        let mut local = 0usize; // index into width/colour arrays for this groom
        let mut guides = 0usize;
        let mut guide_vertices = 0usize;
        let mut vertices = 0usize;
        for record_index in start..start + count {
            let record_offset = record_index * 12;
            let vertex_count = usize::try_from(i32::from_le_bytes(
                meta[record_offset..record_offset + 4]
                    .try_into()
                    .expect("meta vertex count"),
            ))
            .map_err(|_| io::Error::other("negative vertex count"))?;
            let guide_flag = i32::from_le_bytes(
                meta[record_offset + 4..record_offset + 8]
                    .try_into()
                    .expect("meta guide flag"),
            );
            if vertex_count < 2 {
                return Err(io::Error::other(format!(
                    "groom {name} record {record_index} has {vertex_count} vertices"
                ))
                .into());
            }
            let mut points = Vec::with_capacity(vertex_count);
            for offset in 0..vertex_count {
                let global = vertex_start + local + offset;
                let po = global * 12;
                let ue = [
                    f32::from_le_bytes(vertex_bytes[po..po + 4].try_into().expect("vertex x")),
                    f32::from_le_bytes(vertex_bytes[po + 4..po + 8].try_into().expect("vertex y")),
                    f32::from_le_bytes(vertex_bytes[po + 8..po + 12].try_into().expect("vertex z")),
                ];
                let mut point = convert_ue_guide_position(ue);
                if name.contains("MessyWavy") {
                    point += MESSY_WAVY_SEAT_M;
                }
                if !point.is_finite() {
                    return Err(io::Error::other("non-finite full-groom position").into());
                }
                points.push(point);
            }
            let width_slice = widths
                .get(local..local + vertex_count)
                .ok_or("width slice")?;
            let tint = mean_strand_linear_rgb(&colors, local, vertex_count);
            let root_normal = (points[1] - points[0]).normalize_or(Vec3::Y);
            strands.push(HairStrand {
                root_pos: points[0],
                root_normal,
                control_points: points[1..].to_vec(),
                widths: width_slice
                    .iter()
                    .map(|&w| source_hair_radius_m(w, guide_flag == 1))
                    .collect(),
                tint,
            });
            local += vertex_count;
            vertices += vertex_count;
            if guide_flag == 1 {
                guides += 1;
                guide_vertices += vertex_count;
            }
        }
        if local != vertex_count_expected
            || vertices != vertex_count_expected
            || strands.len() != count
            || guides != guide_expected
            || guide_vertices != guide_vertices_expected
        {
            return Err(io::Error::other(format!(
                "groom {name} full count mismatch: {} strands / {} guides / {} vertices vs {count}/{guide_expected}/{vertex_count_expected} (guide vertices {guide_vertices} vs {guide_vertices_expected})",
                strands.len(), guides, vertices
            ))
            .into());
        }
        println!(
            "G5 full-count groom: {name} · {count} strands ({} guides, {} guide vertices) · {vertices} vertices · slug {slug}",
            guides, guide_vertices
        );
        return Ok((name, strands, count, guides, vertices, guide_vertices));
    }
    Err(io::Error::other(format!("groom slug {slug} not found")).into())
}

fn load_groom_guides(
    workspace: &Path,
) -> Result<(Vec<HairStrand>, Vec<GroomSummary>), Box<dyn std::error::Error>> {
    let manifest_path =
        workspace.join("port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json");
    let meta_path = workspace.join("port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin");
    let guide_path = workspace.join("port_mounts/persona-mc-tina-groom-cpp-guides.bin");
    let manifest = fs::read_to_string(&manifest_path).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("{}: {error}", manifest_path.display()),
        )
    })?;
    let meta = fs::read(&meta_path)?;
    let guide_bytes = fs::read(&guide_path)?;
    if meta.len() % 12 != 0 || guide_bytes.len() % 12 != 0 {
        return Err(
            io::Error::other("groom strand binary length is not a 12-byte multiple").into(),
        );
    }
    let record_count = meta.len() / 12;
    let guide_point_count = guide_bytes.len() / 12;
    if let Some(expected) = json_usize_after(&manifest, &["strand_metadata", "record_count"])
        && expected != record_count
    {
        return Err(io::Error::other(format!(
            "groom metadata has {record_count} records, manifest says {expected}"
        ))
        .into());
    }
    if let Some(expected) = json_usize_after(&manifest, &["guide_vertices_file", "float32_triples"])
        && expected != guide_point_count
    {
        return Err(io::Error::other(format!(
            "guide binary has {guide_point_count} points, manifest says {expected}"
        ))
        .into());
    }
    let grooms_section = manifest
        .split("\"grooms\"")
        .nth(1)
        .ok_or("groom manifest has no grooms array")?;
    let groom_parts: Vec<&str> = grooms_section.split("\"groom\":").skip(1).collect();
    if groom_parts.is_empty() {
        return Err(io::Error::other("groom manifest has no groom records").into());
    }
    let mut strands = Vec::new();
    let mut summaries = Vec::new();
    let mut guide_cursor = 0usize;

    for groom in groom_parts {
        let name = json_string_after(groom).unwrap_or_else(|| "?".to_string());
        let start = json_usize_after(groom, &["strand_start_index"])
            .ok_or("groom manifest strand_start_index missing")?;
        let count = json_usize_after(groom, &["strand_count"])
            .ok_or("groom manifest strand_count missing")?;
        let vertex_count_expected = json_usize_after(groom, &["vertex_count"])
            .ok_or("groom manifest vertex_count missing")?;
        let expected_guides = json_usize_after(groom, &["guide_strands"])
            .ok_or("groom manifest guide_strands missing")?;
        let expected_vertices = json_usize_after(groom, &["guide_vertices"])
            .ok_or("groom manifest guide_vertices missing")?;
        let slug = if name.contains("UpdoDutchBraid") {
            "updo-dutch-braid"
        } else if name.contains("HighPonytail") {
            "high-ponytail"
        } else if name.contains("MessyWavy") {
            "messy"
        } else {
            return Err(io::Error::other(format!("no Round 8 attribute slug for {name}")).into());
        };
        if start
            .checked_add(count)
            .is_none_or(|end| end > record_count)
        {
            return Err(
                io::Error::other(format!("groom {name} strand range is out of bounds")).into(),
            );
        }
        let widths_path = workspace.join(format!(
            "port_mounts/persona-mc-tina-groom-attrs-{slug}-vertex-width-f32.bin"
        ));
        let colors_path = workspace.join(format!(
            "port_mounts/persona-mc-tina-groom-attrs-{slug}-vertex-color-f32.bin"
        ));
        let vertex_widths = read_f32_bin(&widths_path, vertex_count_expected, "vertex width")?;
        let vertex_colors = read_f32_bin(&colors_path, vertex_count_expected * 3, "vertex color")?;
        let mut guides_in_groom = 0usize;
        let mut vertices_in_groom = 0usize;
        let mut local_vertex_cursor = 0usize;
        let mut root_min = Vec3::splat(f32::INFINITY);
        let mut root_max = Vec3::splat(f32::NEG_INFINITY);

        for record_index in start..start + count {
            let record_offset = record_index * 12;
            let vertex_count_signed = i32::from_le_bytes(
                meta[record_offset..record_offset + 4]
                    .try_into()
                    .expect("four metadata bytes"),
            );
            let guide_flag = i32::from_le_bytes(
                meta[record_offset + 4..record_offset + 8]
                    .try_into()
                    .expect("four metadata bytes"),
            );
            let vertex_count = usize::try_from(vertex_count_signed)
                .map_err(|_| io::Error::other(format!("negative guide vertex count in {name}")))?;
            if guide_flag != 1 {
                local_vertex_cursor += vertex_count;
                continue;
            }
            if vertex_count < 2 {
                return Err(io::Error::other(format!(
                    "groom {name} has a guide strand with {vertex_count} vertex/vertices"
                ))
                .into());
            }
            if guide_cursor
                .checked_add(vertex_count)
                .is_none_or(|end| end > guide_point_count)
            {
                return Err(io::Error::other(format!(
                    "groom {name} guide vertices exceed guide binary"
                ))
                .into());
            }
            let width_slice = vertex_widths
                .get(local_vertex_cursor..local_vertex_cursor + vertex_count)
                .ok_or_else(|| {
                    io::Error::other(format!(
                        "{name} guide width vertices exceed attribute array"
                    ))
                })?;
            let mut points = Vec::with_capacity(vertex_count);
            for offset in 0..vertex_count {
                let point_offset = (guide_cursor + offset) * 12;
                let ue = [
                    f32::from_le_bytes(
                        guide_bytes[point_offset..point_offset + 4]
                            .try_into()
                            .expect("four guide bytes"),
                    ),
                    f32::from_le_bytes(
                        guide_bytes[point_offset + 4..point_offset + 8]
                            .try_into()
                            .expect("four guide bytes"),
                    ),
                    f32::from_le_bytes(
                        guide_bytes[point_offset + 8..point_offset + 12]
                            .try_into()
                            .expect("four guide bytes"),
                    ),
                ];
                let mut point = convert_ue_guide_position(ue);
                if name.contains("MessyWavy") {
                    point += MESSY_WAVY_SEAT_M;
                }
                if !point.is_finite() {
                    return Err(io::Error::other("non-finite groom guide position").into());
                }
                points.push(point);
            }
            guide_cursor += vertex_count;
            vertices_in_groom += vertex_count;
            guides_in_groom += 1;

            let root = points[0];
            root_min = root_min.min(root);
            root_max = root_max.max(root);
            let widths = width_slice
                .iter()
                .map(|&width_cm| source_hair_radius_m(width_cm, true))
                .collect();
            let root_normal = (points[1] - points[0]).normalize_or(Vec3::Y);
            let tint = mean_strand_linear_rgb(&vertex_colors, local_vertex_cursor, vertex_count);
            strands.push(HairStrand {
                root_pos: root,
                root_normal,
                control_points: points[1..].to_vec(),
                widths,
                tint,
            });
            local_vertex_cursor += vertex_count;
        }

        if guides_in_groom != expected_guides || vertices_in_groom != expected_vertices {
            return Err(io::Error::other(format!(
                "groom {name} guides mismatch: {guides_in_groom} strands/{vertices_in_groom} vertices vs manifest {expected_guides}/{expected_vertices}"
            ))
            .into());
        }
        if local_vertex_cursor != vertex_count_expected {
            return Err(io::Error::other(format!(
                "groom {name} attribute vertex cursor consumed {local_vertex_cursor} of {vertex_count_expected}"
            ))
            .into());
        }
        summaries.push(GroomSummary {
            name,
            guide_strands: guides_in_groom,
            guide_vertices: vertices_in_groom,
            source_vertices: vertex_count_expected,
            root_min,
            root_max,
        });
    }
    if guide_cursor != guide_point_count {
        return Err(io::Error::other(format!(
            "groom guide cursor consumed {guide_cursor} of {guide_point_count} points"
        ))
        .into());
    }
    Ok((strands, summaries))
}

/// Same clay head/camera/lights as `render_comparison_clay`, with the decoded
/// guides attached through `PersonaGpuFrameDispatch::with_hero_strands`.
fn render_clay_with_hair(
    gpu: &WgpuRenderDevice,
    positions: &[Vec3],
    indices: &[u32],
    strands: &[HairStrand],
    max_hair_strands: u32,
) -> Result<Vec<u8>, String> {
    let normals = mesh_normals(positions, indices);
    let uvs = positions
        .iter()
        .map(|point| Vec2::new(point.x * 4.0 + 0.5, point.y * 4.0))
        .collect::<Vec<_>>();
    let mesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions,
            normals: &normals,
            uvs: &uvs,
            indices,
            albedo_rgba: Some((&CLAY_ALBEDO, 1, 1)),
            normal_rgba: None,
            srmf_rgba: Some((&CLAY_SRMF, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };
    let mut dispatch = PersonaGpuFrameDispatch::from_persona(
        &SkinComplexionParams {
            melanin: 0.24,
            hemoglobin_flush: 0.0,
            oil_sheen: 0.0,
            pore_scale: 0.0,
            scatter_radius_mm: 0.06,
            freckle_density: 0.0,
            ..Default::default()
        },
        PersonaLodTier::HeroLod0,
        &[],
        &[],
    )
    .with_hair_appearance(HAIR_BASE_FALLBACK_RGB, 0.83, 0.24)
    .with_hero_strands(strands.to_vec(), None);
    dispatch.hero_strand_radii_m = SOURCE_HAIR_RADIUS_BOUNDS_M;
    // PersonaLodBudget is a public struct and max_hair_strands is a public
    // field. HeroLod0's nominal 32,768 is overridden here for the all-strand
    // diagnostic; the hero pass itself does not clamp hero_strands by this.
    dispatch.lod_budget.max_hair_strands = max_hair_strands;
    gpu.render_persona_comparison_rgba(&dispatch, &[mesh], TILE, TILE)
}

fn convert_position(position: [f32; 3]) -> Vec3 {
    Vec3::new(
        -position[0] * CM_TO_M,
        position[1] * CM_TO_M + PORTRAIT_Y_OFFSET,
        position[2] * CM_TO_M + PORTRAIT_Z_OFFSET,
    )
}

fn winding_agreement(mesh: &ClayMesh) -> f32 {
    let computed = mesh_normals(&mesh.positions, &mesh.indices);
    let mut agreeing = 0usize;
    let mut total = 0usize;
    for (computed, authored) in computed.iter().zip(&mesh.dna_normals) {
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

fn bounds(positions: &[Vec3]) -> Option<(Vec3, Vec3)> {
    let mut iter = positions.iter();
    let first = *iter.next()?;
    let (mut min, mut max) = (first, first);
    for position in iter {
        min = min.min(*position);
        max = max.max(*position);
    }
    Some((min, max))
}

fn vector(value: Vec3) -> String {
    format!("({:.4}, {:.4}, {:.4})", value.x, value.y, value.z)
}

fn print_bounds(label: &str, positions: &[Vec3]) {
    match bounds(positions) {
        Some((min, max)) => {
            println!("{label}: min={} max={}", vector(min), vector(max));
            println!(
                "  AABB fits portrait bounds: x={} y={} z={}",
                min.x >= PORTRAIT_BOUNDS_MIN.x && max.x <= PORTRAIT_BOUNDS_MAX.x,
                min.y >= PORTRAIT_BOUNDS_MIN.y && max.y <= PORTRAIT_BOUNDS_MAX.y,
                min.z >= PORTRAIT_BOUNDS_MIN.z && max.z <= PORTRAIT_BOUNDS_MAX.z,
            );
        }
        None => println!("{label}: empty"),
    }
}

/// Converts a UE FRotator (pitch, yaw in degrees; roll 0) directional-light
/// rotation to a Persona-space direction *toward* the light. The UE light
/// propagates along the rotator forward X axis; the matched camera frame maps
/// UE (x,y,z) to Persona (x,z,y), and diffuse shading wants L=-forward.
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

fn describe_tile(label: &str, rgba: &[u8]) {
    describe_tile_sized(label, rgba, TILE, TILE);
}

fn describe_tile_sized(label: &str, rgba: &[u8], width: u32, height: u32) {
    if let Some(tile) = image::RgbaImage::from_raw(width, height, rgba.to_vec()) {
        let mut lit = 0usize;
        let mut sum = 0u64;
        for pixel in tile.pixels() {
            let luma = u64::from(pixel[0]) + u64::from(pixel[1]) + u64::from(pixel[2]);
            sum += luma;
            if luma > 60 {
                lit += 1;
            }
        }
        println!(
            "{label}: {width}x{height} RGBA, lit pixels {:.1}%, mean RGB {:.1}",
            lit as f32 / (width * height) as f32 * 100.0,
            sum as f32 / (width * height * 3) as f32,
        );
    } else {
        println!("{label}: invalid RGBA tile length {}", rgba.len());
    }
}

fn tile(label: &str, rgba: Vec<u8>) -> Result<image::RgbaImage, Box<dyn std::error::Error>> {
    tile_sized(label, rgba, TILE, TILE)
}

fn tile_sized(
    label: &str,
    rgba: Vec<u8>,
    width: u32,
    height: u32,
) -> Result<image::RgbaImage, Box<dyn std::error::Error>> {
    image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| io::Error::other(format!("{label}: wrong RGBA tile length")).into())
}

#[cfg(test)]
mod textured_regression {
    use super::*;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn load_cloth(asset: &str) -> Option<SurfaceMesh> {
        let manifest = std::fs::read_to_string(
            workspace_root().join("port_mounts/persona-mc-tina-cloth-cpp-manifest.json"),
        )
        .ok()?;
        let data =
            std::fs::read(workspace_root().join("port_mounts/persona-mc-tina-cloth-cpp-data.bin"))
                .ok()?;
        Some(load_cloth_surface(&manifest, &data, asset).expect("cloth surface should load"))
    }

    /// Round 9 regression: cloth must carry the source UV0 set (not the old
    /// zero UVs) and sit in the DCC outfit basis, not the groom (y,z,x) basis
    /// that yawed both garments 90 degrees around the body.
    #[test]
    fn cloth_uses_source_uv0_and_centred_dcc_outfit_basis() {
        let Some(top) = load_cloth("CA_tt101") else {
            eprintln!("skip: local persona-mc-tina-cloth-cpp mounts not present");
            return;
        };
        let shorts = load_cloth("CA_ARCJ_SHORTS").expect("shorts surface should load");
        assert_eq!(top.uv_set_count, 3, "vivi tt101 carries 3 source UV sets");
        assert_eq!(shorts.uv_set_count, 1, "ARCJ shorts carry 1 source UV set");
        for (name, mesh) in [("CA_tt101", &top), ("CA_ARCJ_SHORTS", &shorts)] {
            assert_eq!(
                mesh.uvs.len(),
                mesh.positions.len(),
                "{name} UV / vertex count"
            );
            assert!(
                mesh.uvs.iter().any(|uv| uv.x != 0.0 || uv.y != 0.0),
                "{name} UVs are the old all-zero placeholder"
            );
            assert!(
                mesh.uvs.iter().all(|uv| uv.x >= -1.0e-5
                    && uv.x <= 1.0 + 1.0e-5
                    && uv.y >= -1.0e-5
                    && uv.y <= 1.0 + 1.0e-5),
                "{name} UV0 outside the [0,1] source atlas bounds"
            );
            let (min, max) = bounds(&mesh.positions).expect("cloth bounds");
            let centroid_x = mesh.positions.iter().map(|point| point.x).sum::<f32>()
                / mesh.positions.len() as f32;
            assert!(
                centroid_x.abs() < 0.005,
                "{name} centroid x={centroid_x} is not on the body centreline (rotated cloth basis?)"
            );
            assert!(
                (min.x + max.x).abs() < 0.003,
                "{name} x bounds {min:?}..{max:?} are not left/right symmetric"
            );
            // The DCC basis is (-x, z, y) * 0.01 + portrait translation; the old
            // (y, z, x) basis put the top centroid at x=+0.0138 / shorts at
            // x=-0.0123 and shifted the z range by ~5 cm.
            assert!(
                min.y > 0.9 && max.y < 1.7,
                "{name} vertical extent {min:?}..{max:?} is not in the torso/hip scene frame"
            );
        }
    }

    /// Round 9 regression: the authored garment material slots exist and are
    /// not flat placeholder colours: dark denim albedo, a non-flat normal map
    /// and the navy linear vivi tt101 base-colour factor.
    #[test]
    fn garment_slots_are_textured_dark_denim_and_navy() {
        let dir = workspace_root().join("port_mounts/persona-mc-tina-texture-pixels");
        let Ok(shorts) = image::open(dir.join("persona-mc-tina-source-BaseColor_Black_Denim.png"))
        else {
            eprintln!("skip: local persona-mc-tina-texture-pixels mounts not present");
            return;
        };
        let shorts = shorts.to_rgba8();
        let (w, h) = shorts.dimensions();
        assert_eq!((w, h), (4096, 4096));
        let pixels = shorts.as_raw();
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut count = 0.0_f64;
        for pixel in pixels.chunks_exact(4).step_by(37) {
            let luma = 0.2126 * f64::from(pixel[0])
                + 0.7152 * f64::from(pixel[1])
                + 0.0722 * f64::from(pixel[2]);
            sum += luma;
            sum_sq += luma * luma;
            count += 1.0;
        }
        let mean = sum / count;
        let variance = (sum_sq / count - mean * mean).max(0.0);
        assert!(
            mean < 100.0,
            "shorts albedo mean luma {mean:.1} is not black denim"
        );
        assert!(
            variance.sqrt() > 5.0,
            "shorts albedo is a flat placeholder (std {:.1})",
            variance.sqrt()
        );

        let normal = image::open(dir.join("persona-mc-tina-source-Shorts_Normal.png"))
            .expect("Shorts_Normal.png")
            .to_rgba8();
        let normals = normal.as_raw();
        let mut blue_sum = 0.0_f64;
        let mut blue_sq = 0.0_f64;
        let mut n = 0.0_f64;
        for pixel in normals.chunks_exact(4).step_by(53) {
            let b = f64::from(pixel[2]);
            blue_sum += b;
            blue_sq += b * b;
            n += 1.0;
        }
        let blue_mean = blue_sum / n;
        let blue_std = (blue_sq / n - blue_mean * blue_mean).max(0.0).sqrt();
        assert!(
            blue_mean > 180.0,
            "Shorts_Normal is not a tangent-space normal map"
        );
        assert!(blue_std > 1.0, "Shorts_Normal is flat");

        let top_luma = 0.2126 * f64::from(TOP_BASE_COLOR_FACTOR[0])
            + 0.7152 * f64::from(TOP_BASE_COLOR_FACTOR[1])
            + 0.0722 * f64::from(TOP_BASE_COLOR_FACTOR[2]);
        assert!(
            top_luma < 0.1,
            "vivi tt101 baseColorFactor is not the dark navy slot colour"
        );
        assert!(
            TOP_BASE_COLOR_FACTOR[2] > TOP_BASE_COLOR_FACTOR[0],
            "vivi tt101 baseColorFactor should be blue-dominant"
        );
    }
}
