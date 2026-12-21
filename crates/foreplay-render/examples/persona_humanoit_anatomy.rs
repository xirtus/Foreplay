//! Geometry/readability review helper for Humanoit body GLBs.
//!
//! Parses just enough GLB JSON + binary accessors locally (no new Cargo
//! dependencies) to pull a named body surface out of the character, report
//! counts/bounds/weld topology, and render body-only clay tiles through the
//! same WGPU Persona comparison path used by `persona_mc_tina_clay`.
//!
//! ```sh
//! cargo run --locked -p foreplay-render --example persona_humanoit_anatomy -- \
//!   port_mounts/persona-humanoit-anatomy \
//!   "/Users/xmacbookm5/Projects/persona/Persona-Tripo-Cast/Lean Athletic Woman - Humanoit skin and eyes.glb" \
//!   /Users/xmacbookm5/Projects/persona/humanoit/Petite-01.glb \
//!   port_mounts/persona-mc-tina-visual-board/mc-tina-full-body-body-face.png
//! ```
//!
//! The Humanoit body is scaled uniformly (height matched) to the MetaHuman
//! body+face baseline and placed at the same floor/center to make the
//! side-by-side a shape comparison rather than a scale comparison. The
//! high-density Petite body is separately framed because its source pose is a
//! T-pose while the Lean Athletic and MC Tina are an A-pose.

use std::{
    collections::HashMap,
    env, fs, io,
    path::{Path, PathBuf},
};

use bevy_math::{Vec2, Vec3};
use foreplay_persona::{PersonaLodTier, SkinComplexionParams};
use foreplay_render::{
    PersonaCharacterSubmesh, PersonaGpuFrameDispatch, PersonaMeshInput, WgpuRenderDevice,
};

const FULL_BODY_W: u32 = 640;
const FULL_BODY_H: u32 = 960;
const BODY_ALBEDO: [u8; 4] = [184, 148, 124, 255];
const CLAY_SRMF: [u8; 4] = [112, 184, 255, 0];

// Existing MC Tina full-body body+face camera/bounds (the baseline tile
// already in port_mounts/persona-mc-tina-visual-board). These bounds include
// body+face and the unclothed scene's empty cloth extents; the baseline image
// was rendered with exactly these bounds at yaw 7, pitch 2, 640x960.
const METAHUMAN_SCENE_MIN: Vec3 = Vec3::new(-0.4769, 0.1301, -0.1421);
const METAHUMAN_SCENE_MAX: Vec3 = Vec3::new(0.4770, 1.7284, 0.2628);

const LEAN_DEFAULT: &str = "/Users/xmacbookm5/Projects/persona/Persona-Tripo-Cast/Lean Athletic Woman - Humanoit skin and eyes.glb";
const PETITE_DEFAULT: &str = "/Users/xmacbookm5/Projects/persona/humanoit/Petite-01.glb";
const MHR_DEFAULT: &str =
    "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb";
const BASELINE_DEFAULT: &str =
    "port_mounts/persona-mc-tina-visual-board/mc-tina-full-body-body-face.png";

fn main() {
    if let Err(error) = run() {
        eprintln!("persona_humanoit_anatomy: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out_dir = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace.join("port_mounts/persona-humanoit-anatomy"));
    let lean_path = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(LEAN_DEFAULT));
    let petite_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(PETITE_DEFAULT));
    let baseline_path = args
        .get(3)
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace.join(BASELINE_DEFAULT));
    let mhr_path = args
        .get(4)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(MHR_DEFAULT));
    fs::create_dir_all(&out_dir)?;
    println!("out_dir={}", out_dir.display());
    println!("lean_glb={}", lean_path.display());
    println!("petite_glb={}", petite_path.display());
    println!("metahuman_baseline={}", baseline_path.display());
    println!("mhr_starter_glb={}", mhr_path.display());

    let lean_doc = GlbDocument::read(&lean_path)?;
    let petite_doc = GlbDocument::read(&petite_path)?;
    let mhr_doc = GlbDocument::read(&mhr_path)?;
    println!(
        "GLB inventory: lean nodes={} meshes={} materials={} skins={} animations={}; petite nodes={} meshes={} materials={} skins={} animations={}; mhr nodes={} meshes={} materials={} skins={} animations={}",
        lean_doc.node_count()?,
        lean_doc.mesh_count()?,
        lean_doc.material_count(),
        lean_doc.skin_count(),
        lean_doc.animation_count(),
        petite_doc.node_count()?,
        petite_doc.mesh_count()?,
        petite_doc.material_count(),
        petite_doc.skin_count(),
        petite_doc.animation_count(),
        mhr_doc.node_count()?,
        mhr_doc.mesh_count()?,
        mhr_doc.material_count(),
        mhr_doc.skin_count(),
        mhr_doc.animation_count(),
    );

    // Lean Athletic GLB is a single low-density Tripo/Humanoit body mesh.
    let mut lean = lean_doc.load_body(BodySelection::FirstPrimitive)?;
    println!(
        "lean source material: {}",
        lean_doc.material_name_of_first_primitive()?
    );
    report_geometry("Lean Athletic source (native 1.0 m)", &lean);
    report_topology("Lean Athletic source", &lean);

    // Petite-01's body is separately named 'Fitted body' and uses the
    // 'Character surface' material; clothing/hair/teeth/eyes are other nodes.
    let mut petite = petite_doc.load_body(BodySelection::Material("Character surface"))?;
    println!("petite source material: Character surface (Fitted body node)");
    report_geometry("Petite-01 Fitted body (native 1.6885 m, T-pose)", &petite);
    report_topology("Petite-01 Fitted body", &petite);

    let gpu = WgpuRenderDevice::new_or_fallback();
    if gpu.device().is_none() {
        println!(
            "WARNING: no hardware WGPU device; using the software fallback, so the clay images are not a hardware-visual comparison"
        );
    }

    // Uniformly match the Lean body's vertical extent to the MC body+face
    // baseline and place its center at the MetaHuman scene center.
    fit_height_to_target(
        &mut lean.positions,
        METAHUMAN_SCENE_MIN,
        METAHUMAN_SCENE_MAX,
    );
    report_geometry(
        "Lean Athletic height-normalized to MetaHuman baseline bounds",
        &lean,
    );
    let lean_rgba = render_body_clay(
        &gpu,
        &lean,
        Some((METAHUMAN_SCENE_MIN, METAHUMAN_SCENE_MAX)),
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let lean_tile = tile(
        "humanoit Lean Athletic body-only clay",
        lean_rgba,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let lean_path_out = out_dir.join("humanoit-lean-body-clay.png");
    lean_tile.save(&lean_path_out)?;
    println!(
        "wrote {} ({} bytes)",
        lean_path_out.display(),
        fs::metadata(&lean_path_out)?.len()
    );

    // Petite is a T-pose; normalize its height to the same target but frame
    // its own AABB so both hands remain visible. Do not compare its arms to
    // the A-pose baseline without accounting for pose.
    fit_height_to_target(
        &mut petite.positions,
        METAHUMAN_SCENE_MIN,
        METAHUMAN_SCENE_MAX,
    );
    let petite_bounds = bounds(&petite.positions).ok_or("petite body has no positions")?;
    report_geometry(
        "Petite Fitted body height-normalized, own T-pose framing",
        &petite,
    );
    let petite_rgba = render_body_clay(&gpu, &petite, Some(petite_bounds), 1024, 1024)?;
    let petite_tile = tile("humanoit Petite body-only clay", petite_rgba, 1024, 1024)?;
    let petite_out = out_dir.join("humanoit-petite-body-clay.png");
    petite_tile.save(&petite_out)?;
    println!(
        "wrote {} ({} bytes)",
        petite_out.display(),
        fs::metadata(&petite_out)?.len()
    );

    // MHR's owned full-body starter: one skinned body mesh plus 117 named
    // morph slots, in the same A-pose. Normalize its height the same way and
    // render it with the Humanoit Lean body on a shared union-bounds camera.
    let mut mhr = mhr_doc.load_body(BodySelection::FirstPrimitive)?;
    report_geometry("MHR Full Body Starter (native 1.7268 m, A-pose)", &mhr);
    report_topology("MHR Full Body Starter", &mhr);
    fit_height_to_target(&mut mhr.positions, METAHUMAN_SCENE_MIN, METAHUMAN_SCENE_MAX);
    report_geometry(
        "MHR Full Body Starter height-normalized to MetaHuman baseline bounds",
        &mhr,
    );
    let (mhr_min, mhr_max) = bounds(&mhr.positions).ok_or("MHR body has no positions")?;
    let (lean_min, lean_max) = bounds(&lean.positions).ok_or("Lean body has no positions")?;
    let union_min = lean_min.min(mhr_min);
    let union_max = lean_max.max(mhr_max);
    let mhr_rgba = render_body_clay(
        &gpu,
        &mhr,
        Some((union_min, union_max)),
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let mhr_tile = tile(
        "MHR Full Body Starter body-only clay",
        mhr_rgba,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let mhr_out = out_dir.join("mhr-full-body-starter-clay.png");
    mhr_tile.save(&mhr_out)?;
    println!(
        "wrote {} ({} bytes)",
        mhr_out.display(),
        fs::metadata(&mhr_out)?.len()
    );
    let lean_union_rgba = render_body_clay(
        &gpu,
        &lean,
        Some((union_min, union_max)),
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let lean_union_tile = tile(
        "Humanoit Lean on shared MHR/Lean union bounds",
        lean_union_rgba,
        FULL_BODY_W,
        FULL_BODY_H,
    )?;
    let mut mhr_board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H);
    image::imageops::replace(&mut mhr_board, &mhr_tile, 0, 0);
    image::imageops::replace(&mut mhr_board, &lean_union_tile, i64::from(FULL_BODY_W), 0);
    let mhr_board_path = out_dir.join("mhr-starter-vs-humanoit-body-board.png");
    mhr_board.save(&mhr_board_path)?;
    println!(
        "wrote {} ({} bytes)",
        mhr_board_path.display(),
        fs::metadata(&mhr_board_path)?.len()
    );
    println!(
        "MHR comparison board layout: 1280x960 (two 640x960 tiles), shared union-bounds camera, yaw 7 pitch 2, heights matched to 1.5983 m: left = MHR Full Body Starter body-only clay; right = Humanoit Lean Athletic body-only clay. No labels."
    );

    let baseline = image::open(&baseline_path)
        .map_err(|error| {
            io::Error::other(format!(
                "cannot open baseline {}: {error}",
                baseline_path.display()
            ))
        })?
        .to_rgba8();
    if baseline.dimensions() != (FULL_BODY_W, FULL_BODY_H) {
        return Err(io::Error::other(format!(
            "MetaHuman body+face baseline is {}x{}, expected {}x{}",
            baseline.width(),
            baseline.height(),
            FULL_BODY_W,
            FULL_BODY_H
        ))
        .into());
    }
    let mut board = image::RgbaImage::new(FULL_BODY_W * 2, FULL_BODY_H);
    image::imageops::replace(&mut board, &baseline, 0, 0);
    image::imageops::replace(&mut board, &lean_tile, i64::from(FULL_BODY_W), 0);
    let board_path = out_dir.join("humanoit-vs-metahuman-body-board.png");
    board.save(&board_path)?;
    println!(
        "wrote {} ({} bytes)",
        board_path.display(),
        fs::metadata(&board_path)?.len()
    );
    println!(
        "body comparison board layout: 1280x960 (two 640x960 tiles): left = existing MC Tina body+face clay baseline; right = Humanoit Lean Athletic body-only clay scaled to the same vertical extent/center with the same yaw 7, pitch 2 camera. No labels."
    );
    Ok(())
}

fn tile(
    label: &str,
    rgba: Vec<u8>,
    width: u32,
    height: u32,
) -> Result<image::RgbaImage, Box<dyn std::error::Error>> {
    if rgba.len() != (width as usize * height as usize * 4) {
        return Err(
            io::Error::other(format!("{label}: invalid RGBA byte length {}", rgba.len())).into(),
        );
    }
    let mut lit = 0usize;
    let mut sum = 0u64;
    for pixel in rgba.chunks_exact(4) {
        let luma = u64::from(pixel[0]) + u64::from(pixel[1]) + u64::from(pixel[2]);
        sum += luma;
        if luma > 60 {
            lit += 1;
        }
    }
    println!(
        "{label}: {width}x{height} RGBA, lit pixels {:.1}%, mean RGB {:.1}",
        lit as f32 / (width * height) as f32 * 100.0,
        sum as f32 / (width * height * 3) as f32
    );
    image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| io::Error::other("RGBA buffer mismatch").into())
}

struct BodyMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

fn bounds(points: &[Vec3]) -> Option<(Vec3, Vec3)> {
    let mut iter = points.iter();
    let first = *iter.next()?;
    let mut min = first;
    let mut max = first;
    for &p in iter {
        min = min.min(p);
        max = max.max(p);
    }
    Some((min, max))
}

fn fmt(v: Vec3) -> String {
    format!("({:.4},{:.4},{:.4})", v.x, v.y, v.z)
}

fn report_geometry(label: &str, mesh: &BodyMesh) {
    if let Some((min, max)) = bounds(&mesh.positions) {
        let size = max - min;
        println!(
            "GEOMETRY {label}: vertices={} tris={} bbox_min={} bbox_max={} size={} height={:.4} height/armspan={:.3} height/depth={:.3}",
            mesh.positions.len(),
            mesh.indices.len() / 3,
            fmt(min),
            fmt(max),
            fmt(size),
            size.y,
            size.y / size.x.max(1e-6),
            size.y / size.z.max(1e-6),
        );
    }
    let uv_min = mesh
        .uvs
        .iter()
        .fold(Vec2::splat(f32::INFINITY), |a, b| a.min(*b));
    let uv_max = mesh
        .uvs
        .iter()
        .fold(Vec2::splat(f32::NEG_INFINITY), |a, b| a.max(*b));
    println!(
        "  UV: count={} min=({:.4},{:.4}) max=({:.4},{:.4}) uniform_normals_nonzero={}",
        mesh.uvs.len(),
        uv_min.x,
        uv_min.y,
        uv_max.x,
        uv_max.y,
        mesh.normals
            .iter()
            .filter(|n| n.length_squared() > 1.0e-10)
            .count()
    );
}

fn report_topology(label: &str, mesh: &BodyMesh) {
    let n = mesh.positions.len();
    let mut position_map: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut welded = vec![0u32; n];
    for (i, p) in mesh.positions.iter().enumerate() {
        let key = (
            (p.x * 1.0e6).round() as i64,
            (p.y * 1.0e6).round() as i64,
            (p.z * 1.0e6).round() as i64,
        );
        let next = position_map.len() as u32;
        welded[i] = *position_map.entry(key).or_insert(next);
    }
    let welded_count = position_map.len();
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    let mut parent: Vec<u32> = (0..welded_count as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        let mut root = x;
        while parent[root as usize] != root {
            root = parent[root as usize];
        }
        while parent[x as usize] != x {
            let next = parent[x as usize];
            parent[x as usize] = root;
            x = next;
        }
        root
    }
    for tri in mesh.indices.chunks_exact(3) {
        let a = welded[tri[0] as usize];
        let b = welded[tri[1] as usize];
        let c = welded[tri[2] as usize];
        for (mut u, mut v) in [(a, b), (b, c), (c, a)] {
            if u > v {
                std::mem::swap(&mut u, &mut v);
            }
            *edges.entry((u, v)).or_default() += 1;
            let ru = find(&mut parent, u);
            let rv = find(&mut parent, v);
            if ru != rv {
                parent[rv as usize] = ru;
            }
        }
    }
    let boundary = edges.values().filter(|&&count| count == 1).count();
    let nonmanifold = edges.values().filter(|&&count| count > 2).count();
    let mut component_sizes: HashMap<u32, u32> = HashMap::new();
    for i in 0..welded_count as u32 {
        let root = find(&mut parent, i);
        *component_sizes.entry(root).or_default() += 1;
    }
    let mut sizes: Vec<u32> = component_sizes.into_values().collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    println!(
        "TOPOLOGY {label}: raw_gltf_verts={} welded_by_1e-6m_positions={} split_duplicates={} welded_components={} largest_component_sizes={:?} welded_boundary_edges={} welded_nonmanifold_edges={}",
        n,
        welded_count,
        n - welded_count,
        sizes.len(),
        &sizes[..sizes.len().min(6)],
        boundary,
        nonmanifold
    );
}

fn fit_height_to_target(positions: &mut [Vec3], target_min: Vec3, target_max: Vec3) {
    let (src_min, src_max) = bounds(positions).expect("body has positions");
    let src_h = (src_max.y - src_min.y).max(1.0e-6);
    let dst_h = target_max.y - target_min.y;
    let scale = dst_h / src_h;
    let src_center = (src_min + src_max) * 0.5;
    let dst_center = (target_min + target_max) * 0.5;
    for p in positions {
        *p = dst_center + (*p - src_center) * scale;
    }
}

fn render_body_clay(
    gpu: &WgpuRenderDevice,
    mesh: &BodyMesh,
    bounds: Option<(Vec3, Vec3)>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &mesh.positions,
            normals: &mesh.normals,
            uvs: &mesh.uvs,
            indices: &mesh.indices,
            albedo_rgba: Some((&BODY_ALBEDO, 1, 1)),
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
    gpu.render_persona_character_view_rgba(
        &dispatch,
        &[submesh],
        [width, height],
        [7.0, 2.0],
        bounds,
        &[],
    )
}

// ---------------------------------------------------------------------------
// Minimal, dependency-free GLB JSON + accessor reader (just what this review
// needs: POSITION/NORMAL/TEXCOORD_0 float accessors and index accessors).
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Object(entries) = self {
            entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
    fn array(&self) -> Option<&[Json]> {
        if let Json::Array(values) = self {
            Some(values)
        } else {
            None
        }
    }
    fn text(&self) -> Option<&str> {
        if let Json::String(s) = self {
            Some(s)
        } else {
            None
        }
    }
    fn usize(&self) -> Option<usize> {
        match self {
            Json::Number(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => Some(*n as usize),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    index: usize,
}

impl<'a> JsonParser<'a> {
    fn whitespace(&mut self) {
        while self.index < self.bytes.len()
            && matches!(self.bytes[self.index], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.index += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }
    fn value(&mut self) -> Result<Json, String> {
        self.whitespace();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b't') => self.literal(b"true", Json::Bool(true)),
            Some(b'f') => self.literal(b"false", Json::Bool(false)),
            Some(b'n') => self.literal(b"null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            other => Err(format!("JSON value error at {}: {other:?}", self.index)),
        }
    }
    fn literal(&mut self, word: &[u8], value: Json) -> Result<Json, String> {
        if self.bytes.get(self.index..self.index + word.len()) == Some(word) {
            self.index += word.len();
            Ok(value)
        } else {
            Err(format!("JSON literal error at {}", self.index))
        }
    }
    fn number(&mut self) -> Result<Json, String> {
        let start = self.index;
        while let Some(b) = self.peek() {
            if matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                self.index += 1;
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.index])
            .map_err(|error| format!("JSON number UTF-8: {error}"))?;
        text.parse::<f64>()
            .map(Json::Number)
            .map_err(|error| format!("JSON number {text:?}: {error}"))
    }
    fn string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("JSON string expected at {}", self.index));
        }
        self.index += 1;
        let mut out = String::new();
        loop {
            let byte = self.peek().ok_or("JSON unterminated string")?;
            match byte {
                b'"' => {
                    self.index += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.index += 1;
                    let escape = self.peek().ok_or("JSON bad escape")?;
                    self.index += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.hex4()?;
                            out.push(
                                char::from_u32(u32::from(code))
                                    .ok_or_else(|| format!("JSON invalid \\u{code:04x}"))?,
                            );
                        }
                        _ => return Err(format!("JSON unsupported escape \\{}", escape as char)),
                    }
                }
                _ => {
                    let rest = std::str::from_utf8(&self.bytes[self.index..])
                        .map_err(|error| format!("JSON string UTF-8: {error}"))?;
                    let ch = rest.chars().next().ok_or("JSON string char missing")?;
                    out.push(ch);
                    self.index += ch.len_utf8();
                }
            }
        }
    }
    fn hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.index..self.index + 4)
            .ok_or("JSON truncated unicode escape")?;
        self.index += 4;
        std::str::from_utf8(slice)
            .ok()
            .and_then(|text| u16::from_str_radix(text, 16).ok())
            .ok_or_else(|| "JSON invalid unicode escape".to_string())
    }
    fn array(&mut self) -> Result<Json, String> {
        self.index += 1;
        let mut values = Vec::new();
        self.whitespace();
        if self.peek() == Some(b']') {
            self.index += 1;
            return Ok(Json::Array(values));
        }
        loop {
            values.push(self.value()?);
            self.whitespace();
            match self.peek() {
                Some(b',') => {
                    self.index += 1;
                    self.whitespace();
                }
                Some(b']') => {
                    self.index += 1;
                    return Ok(Json::Array(values));
                }
                other => {
                    return Err(format!(
                        "JSON array delimiter error at {}: {other:?}",
                        self.index
                    ));
                }
            }
        }
    }
    fn object(&mut self) -> Result<Json, String> {
        self.index += 1;
        let mut entries = Vec::new();
        self.whitespace();
        if self.peek() == Some(b'}') {
            self.index += 1;
            return Ok(Json::Object(entries));
        }
        loop {
            self.whitespace();
            let key = self.string()?;
            self.whitespace();
            if self.peek() != Some(b':') {
                return Err(format!("JSON colon expected at {}", self.index));
            }
            self.index += 1;
            let value = self.value()?;
            entries.push((key, value));
            self.whitespace();
            match self.peek() {
                Some(b',') => {
                    self.index += 1;
                }
                Some(b'}') => {
                    self.index += 1;
                    return Ok(Json::Object(entries));
                }
                other => {
                    return Err(format!(
                        "JSON object delimiter error at {}: {other:?}",
                        self.index
                    ));
                }
            }
        }
    }
}

struct GlbDocument {
    json: Json,
    binary: Vec<u8>,
}

enum BodySelection {
    FirstPrimitive,
    Material(&'static str),
}

struct AccessorView<'a> {
    bytes: &'a [u8],
    stride: usize,
    count: usize,
    components: usize,
    component_type: u32,
}

impl GlbDocument {
    fn read(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let data = fs::read(path).map_err(|error| {
            io::Error::other(format!("cannot read {}: {error}", path.display()))
        })?;
        if data.len() < 12 || &data[0..4] != b"glTF" {
            return Err(io::Error::other(format!("{} is not a GLB", path.display())).into());
        }
        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if version != 2 {
            return Err(io::Error::other(format!("GLB version {version} unsupported")).into());
        }
        let mut index = 12usize;
        let mut json_bytes: Option<&[u8]> = None;
        let mut binary: Option<&[u8]> = None;
        while index + 8 <= data.len() {
            let len = u32::from_le_bytes(data[index..index + 4].try_into().unwrap()) as usize;
            let kind = &data[index + 4..index + 8];
            index += 8;
            if index + len > data.len() {
                return Err(io::Error::other("GLB chunk exceeds file").into());
            }
            match kind {
                b"JSON" => json_bytes = Some(&data[index..index + len]),
                [b'B', b'I', b'N', 0] => binary = Some(&data[index..index + len]),
                _ => {}
            }
            index += len;
        }
        let json_bytes = json_bytes.ok_or("GLB has no JSON chunk")?;
        let mut parser = JsonParser {
            bytes: json_bytes,
            index: 0,
        };
        let json = parser.value()?;
        parser.whitespace();
        if parser.index != json_bytes.len() {
            return Err(io::Error::other("trailing bytes in GLB JSON").into());
        }
        Ok(Self {
            json,
            binary: binary.unwrap_or_default().to_vec(),
        })
    }

    fn node_count(&self) -> Result<usize, String> {
        Ok(self
            .json
            .get("nodes")
            .and_then(Json::array)
            .map_or(0, <[Json]>::len))
    }
    fn mesh_count(&self) -> Result<usize, String> {
        Ok(self
            .json
            .get("meshes")
            .and_then(Json::array)
            .map_or(0, <[Json]>::len))
    }
    fn material_count(&self) -> usize {
        self.json
            .get("materials")
            .and_then(Json::array)
            .map_or(0, <[Json]>::len)
    }
    fn skin_count(&self) -> usize {
        self.json
            .get("skins")
            .and_then(Json::array)
            .map_or(0, <[Json]>::len)
    }
    fn animation_count(&self) -> usize {
        self.json
            .get("animations")
            .and_then(Json::array)
            .map_or(0, <[Json]>::len)
    }

    fn material_name(&self, primitive: &Json) -> Option<&str> {
        let index = primitive.get("material")?.usize()?;
        let material = self.json.get("materials")?.array()?.get(index)?;
        material.get("name")?.text()
    }

    fn material_name_of_first_primitive(&self) -> Result<String, String> {
        let mesh = self
            .json
            .get("meshes")
            .and_then(Json::array)
            .and_then(|m| m.first())
            .ok_or("GLB has no first mesh")?;
        let primitive = mesh
            .get("primitives")
            .and_then(Json::array)
            .and_then(|p| p.first())
            .ok_or("mesh has no primitive")?;
        Ok(self
            .material_name(primitive)
            .unwrap_or("<none>")
            .to_string())
    }

    fn find_primitive(&self, selection: &BodySelection) -> Result<(usize, usize), String> {
        let meshes = self
            .json
            .get("meshes")
            .and_then(Json::array)
            .ok_or("GLB has no meshes array")?;
        match selection {
            BodySelection::FirstPrimitive => Ok((0, 0)),
            BodySelection::Material(wanted) => {
                for (mesh_index, mesh) in meshes.iter().enumerate() {
                    let primitives = mesh
                        .get("primitives")
                        .and_then(Json::array)
                        .ok_or("mesh has no primitives")?;
                    for (primitive_index, primitive) in primitives.iter().enumerate() {
                        if self.material_name(primitive) == Some(*wanted) {
                            return Ok((mesh_index, primitive_index));
                        }
                    }
                }
                Err(format!("no GLB primitive uses material {wanted:?}"))
            }
        }
    }

    fn load_body(&self, selection: BodySelection) -> Result<BodyMesh, String> {
        let (mesh_index, primitive_index) = self.find_primitive(&selection)?;
        let mesh = self
            .json
            .get("meshes")
            .and_then(Json::array)
            .and_then(|m| m.get(mesh_index))
            .ok_or("mesh index out of range")?;
        let primitive = mesh
            .get("primitives")
            .and_then(Json::array)
            .and_then(|p| p.get(primitive_index))
            .ok_or("primitive index out of range")?;
        let attributes = primitive
            .get("attributes")
            .ok_or("primitive has no attributes")?;
        let position_acc = attributes
            .get("POSITION")
            .and_then(Json::usize)
            .ok_or("POSITION accessor missing")?;
        let normal_acc = attributes.get("NORMAL").and_then(Json::usize);
        let uv_acc = attributes.get("TEXCOORD_0").and_then(Json::usize);
        let index_acc = primitive
            .get("indices")
            .and_then(Json::usize)
            .ok_or("indices accessor missing")?;
        let positions = self.read_f32_vec3(position_acc)?;
        let mut normals = match normal_acc {
            Some(accessor) => self.read_f32_vec3(accessor)?,
            None => vec![Vec3::Z; positions.len()],
        };
        for normal in &mut normals {
            *normal = normal.normalize_or(Vec3::Z);
        }
        let uvs = match uv_acc {
            Some(accessor) => self.read_f32_vec2(accessor)?,
            None => vec![Vec2::ZERO; positions.len()],
        };
        let indices = self.read_indices(index_acc)?;
        if normals.len() != positions.len() || uvs.len() != positions.len() {
            return Err(format!(
                "body attribute length mismatch: positions {}, normals {}, uvs {}",
                positions.len(),
                normals.len(),
                uvs.len()
            ));
        }
        if indices
            .iter()
            .any(|&index| index as usize >= positions.len())
        {
            return Err("body index out of range".into());
        }
        if indices.len() % 3 != 0 {
            return Err("body index count is not a multiple of 3".into());
        }
        println!(
            "loaded body GLB mesh {mesh_index} primitive {primitive_index}: {} vertices, {} triangles, stride-free accessor decode",
            positions.len(),
            indices.len() / 3
        );
        Ok(BodyMesh {
            positions,
            normals,
            uvs,
            indices,
        })
    }

    fn accessor(&self, accessor_index: usize) -> Result<AccessorView<'_>, String> {
        let accessor = self
            .json
            .get("accessors")
            .and_then(Json::array)
            .and_then(|a| a.get(accessor_index))
            .ok_or("accessor out of range")?;
        let buffer_view_index = accessor
            .get("bufferView")
            .and_then(Json::usize)
            .ok_or("accessor has no bufferView")?;
        let buffer_view = self
            .json
            .get("bufferViews")
            .and_then(Json::array)
            .and_then(|b| b.get(buffer_view_index))
            .ok_or("bufferView out of range")?;
        let view_offset = buffer_view
            .get("byteOffset")
            .and_then(Json::usize)
            .unwrap_or(0);
        let view_length = buffer_view
            .get("byteLength")
            .and_then(Json::usize)
            .ok_or("bufferView no byteLength")?;
        let accessor_offset = accessor
            .get("byteOffset")
            .and_then(Json::usize)
            .unwrap_or(0);
        let component_type = accessor
            .get("componentType")
            .and_then(Json::usize)
            .ok_or("accessor no componentType")? as u32;
        let count = accessor
            .get("count")
            .and_then(Json::usize)
            .ok_or("accessor no count")?;
        let components = match accessor.get("type").and_then(Json::text) {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            _ => return Err("unsupported accessor type".into()),
        };
        let component_size = match component_type {
            5126 => 4,
            5125 => 4,
            5123 => 2,
            5121 => 1,
            _ => return Err("unsupported accessor componentType".into()),
        };
        let stride = buffer_view
            .get("byteStride")
            .and_then(Json::usize)
            .unwrap_or(component_size * components);
        if count > 0
            && accessor_offset + stride * (count - 1) + component_size * components > view_length
        {
            return Err("accessor exceeds bufferView".into());
        }
        let offset = view_offset + accessor_offset;
        if offset + view_length > self.binary.len() {
            return Err("bufferView exceeds GLB BIN chunk".into());
        }
        Ok(AccessorView {
            bytes: &self.binary[offset..offset + view_length],
            stride,
            count,
            components,
            component_type,
        })
    }

    fn read_f32_vec3(&self, accessor_index: usize) -> Result<Vec<Vec3>, String> {
        let accessor = self.accessor(accessor_index)?;
        if accessor.component_type != 5126 || accessor.components != 3 {
            return Err("POSITION/NORMAL is not float VEC3".into());
        }
        let mut out = Vec::with_capacity(accessor.count);
        for i in 0..accessor.count {
            let base = i * accessor.stride;
            let f = |c: usize| {
                f32::from_le_bytes(
                    accessor.bytes[base + c * 4..base + c * 4 + 4]
                        .try_into()
                        .unwrap(),
                )
            };
            out.push(Vec3::new(f(0), f(1), f(2)));
        }
        Ok(out)
    }

    fn read_f32_vec2(&self, accessor_index: usize) -> Result<Vec<Vec2>, String> {
        let accessor = self.accessor(accessor_index)?;
        if accessor.component_type != 5126 || accessor.components != 2 {
            return Err("TEXCOORD_0 is not float VEC2".into());
        }
        let mut out = Vec::with_capacity(accessor.count);
        for i in 0..accessor.count {
            let base = i * accessor.stride;
            let f = |c: usize| {
                f32::from_le_bytes(
                    accessor.bytes[base + c * 4..base + c * 4 + 4]
                        .try_into()
                        .unwrap(),
                )
            };
            out.push(Vec2::new(f(0), f(1)));
        }
        Ok(out)
    }

    fn read_indices(&self, accessor_index: usize) -> Result<Vec<u32>, String> {
        let accessor = self.accessor(accessor_index)?;
        if accessor.components != 1 || !matches!(accessor.component_type, 5121 | 5123 | 5125) {
            return Err("indices are not unsigned scalar".into());
        }
        let mut out = Vec::with_capacity(accessor.count);
        for i in 0..accessor.count {
            let base = i * accessor.stride;
            let value = match accessor.component_type {
                5121 => accessor.bytes[base] as u32,
                5123 => {
                    u16::from_le_bytes(accessor.bytes[base..base + 2].try_into().unwrap()) as u32
                }
                5125 => u32::from_le_bytes(accessor.bytes[base..base + 4].try_into().unwrap()),
                _ => unreachable!(),
            };
            out.push(value);
        }
        Ok(out)
    }
}
