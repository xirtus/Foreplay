// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless CPU body-view gallery for generated `foreplay_people::Person`
//! bodies built from numeric `.fpbody` presets.
//!
//! `cargo run --release -p foreplay-persona --example persona_body_benchmark -- \
//!     --out docs/people/figures/body-views --seed 7 \
//!     vicky=docs/people/presets/vicky.fpbody ...`
//!
//! A preset with `scan = ...` is built through `BodyPreset::person(seed)`
//! (`Person::from_body_coefficients` applies its 20 MHR body-shape
//! components); a slider-only preset falls back to
//! `persona_person(&preset.recipe(seed))`. `scripts/people/render_body_views.sh`
//! renders all six committed presets.
//!
//! Each person gets the same eight shots at one scale, camera and light:
//! full-body front / back / side (700 x 1000), chest front / three-quarter,
//! pelvis front / three-quarter and rear close-ups (700 x 700). Positions are
//! the real `Person::mesh(&person.rest_skin())` output (external genitalia
//! layer on, real hands, bare feet), rendered with `common/closeup_raster.rs`
//! and `Look::Skin`. The subject turns for each view, so the key, fill and
//! rim lights stay fixed relative to the camera. Views are framed by the
//! camera, never by clipping the mesh; the chest view is framed below the
//! head. PPMs plus a `manifest.json` are written for the gallery page and the
//! PPM -> PNG conversion step (`scripts/people/render_body_views.sh`).

#[path = "common/closeup_raster.rs"]
mod raster;

use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::{Quat, Vec3};
use foreplay_people::body_fit::BodyPreset;
use foreplay_people::{Hair, Person, Sleeves};
use foreplay_persona::people_bridge::persona_person;
use raster::{Camera, Frame, Look, Mesh, write_ppm};
use sha2::{Digest, Sha256};

const FULL_W: usize = 700;
const FULL_H: usize = 1000;
const CLOSE_W: usize = 700;
const CLOSE_H: usize = 700;
/// Camera distance for every view (metres). A long lens keeps the body drawing
/// flat and leaves the entire mesh in front of the near plane.
const CAMERA_DISTANCE: f32 = 10.0;
/// The close-up frames cover this fraction of the tallest loaded body.
const CLOSEUP_SPAN_FRACTION: f32 = 0.28;
/// Extra room around the fitted full-body bounds so nothing touches an edge.
const FULL_MARGIN: f32 = 1.06;
const DEFAULT_SEED: u64 = 7;

struct Shot {
    /// Stable file-name suffix.
    key: &'static str,
    label: &'static str,
    group: &'static str,
    /// The subject is turned by this angle about Y: 0 = front, 90 = side,
    /// 180 = back. The camera and lights never move.
    turn_deg: f32,
    /// Full-body shots use the fitted common frame; close-ups use this
    /// fraction of the person's rest height as the frame centre.
    closeup_height_fraction: Option<f32>,
}

const SHOTS: [Shot; 8] = [
    Shot {
        key: "full-front",
        label: "Full body · front",
        group: "full",
        turn_deg: 0.0,
        closeup_height_fraction: None,
    },
    Shot {
        key: "full-back",
        label: "Full body · back",
        group: "full",
        turn_deg: 180.0,
        closeup_height_fraction: None,
    },
    Shot {
        key: "full-side",
        label: "Full body · side",
        group: "full",
        turn_deg: 90.0,
        closeup_height_fraction: None,
    },
    Shot {
        key: "chest-front",
        label: "Chest · front",
        group: "chest",
        turn_deg: 0.0,
        closeup_height_fraction: Some(0.695),
    },
    Shot {
        key: "chest-three-quarter",
        label: "Chest · three-quarter",
        group: "chest",
        turn_deg: 35.0,
        closeup_height_fraction: Some(0.695),
    },
    Shot {
        key: "pelvis-front",
        label: "Pelvis · front",
        group: "pelvis",
        turn_deg: 0.0,
        closeup_height_fraction: Some(0.515),
    },
    Shot {
        key: "pelvis-three-quarter",
        label: "Pelvis · three-quarter",
        group: "pelvis",
        turn_deg: 35.0,
        closeup_height_fraction: Some(0.515),
    },
    Shot {
        key: "rear-closeup",
        label: "Rear / buttocks",
        group: "rear",
        turn_deg: 180.0,
        closeup_height_fraction: Some(0.54),
    },
];

struct LoadedPerson {
    name: String,
    slug: String,
    preset_path: String,
    preset_sha256: String,
    uses_scan: bool,
    scan_components: usize,
    seed: u64,
    height_m: f32,
    mass_kg: f32,
    body_fat: f32,
    sex: f32,
    mesh_vertices: usize,
    mesh_triangles: usize,
    pelvic_vertices: usize,
    /// Mesh-space bounds of the rest mesh (metres).
    min: Vec3,
    max: Vec3,
    pos: Vec<Vec3>,
    idx: Vec<u32>,
}

impl LoadedPerson {
    fn rest_height(&self) -> f32 {
        self.max.y - self.min.y
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: persona_body_benchmark --out OUT_DIR [--seed N] NAME=PRESET.fpbody ...\n\
         \n\
         Builds scan-bearing presets with BodyPreset::person(seed) (slider-only fallback:\
         persona_person(&preset.recipe(seed))), turns the outfit to bare skin, and writes\
         eight PPM views per person plus manifest.json."
    );
    std::process::exit(2);
}

fn slug(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    s.trim_matches('-').to_string()
}

/// The pelvic_study bare-skin setup: the painted clothes get the skin albedo,
/// hair is shaved, the feet use their real toes and nails, and real hands are
/// kept. `real_genitalia` stays at its default `true`.
fn nude(p: &mut Person) {
    let skin = p.skin_albedo();
    let mut o = p.outfit;
    o.top = skin;
    o.bottom = skin;
    o.shoes = skin;
    o.hair_color = [0.05, 0.035, 0.025];
    o.hair = Hair::Shaved;
    o.sleeves = Sleeves::Short;
    o.barefoot = true;
    p.set_outfit(o);
    p.real_hands = false;
}

fn hex_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Vertical span (metres at the target plane) needed to keep every vertex of
/// the three full-body turns inside the 700 x 1000 frame under the shared
/// perspective camera.
fn fit_full_span(people: &[LoadedPerson], target_y: f32) -> f32 {
    let aspect = FULL_W as f32 / FULL_H as f32;
    let mut need = 0.0_f32;
    for p in people {
        for turn_deg in [0.0_f32, 90.0, 180.0] {
            let turn = Quat::from_rotation_y(-turn_deg.to_radians());
            for &v in &p.pos {
                let q = turn * v;
                let depth = CAMERA_DISTANCE - q.z;
                if depth <= 0.01 {
                    continue;
                }
                let sy = 2.0 * (q.y - target_y).abs() * CAMERA_DISTANCE / depth;
                let sx = 2.0 * q.x.abs() * CAMERA_DISTANCE / (depth * aspect);
                need = need.max(sy).max(sx);
            }
        }
    }
    need * FULL_MARGIN
}

fn rounded(v: f32, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (f64::from(v) * scale).round() / scale
}

fn fov_for_span(span_m: f32) -> f32 {
    2.0 * (span_m / (2.0 * CAMERA_DISTANCE)).atan().to_degrees()
}

#[allow(clippy::too_many_arguments)]
fn render_shot(
    path: &Path,
    person: &LoadedPerson,
    shot: &Shot,
    full_span_m: f32,
    closeup_span_m: f32,
    full_target_y: f32,
    shadow_center: Vec3,
    shadow_radius: f32,
) -> (usize, usize, f32) {
    let (w, h, span_m, target_y) = match shot.closeup_height_fraction {
        None => (FULL_W, FULL_H, full_span_m, full_target_y),
        Some(fraction) => (
            CLOSE_W,
            CLOSE_H,
            closeup_span_m,
            person.min.y + fraction * person.rest_height(),
        ),
    };
    let target = Vec3::new(0.0, target_y, 0.0);
    let eye = target + Vec3::new(0.0, 0.0, CAMERA_DISTANCE);
    let cam = Camera::look(eye, target, fov_for_span(span_m));
    let turn = Quat::from_rotation_y(-shot.turn_deg.to_radians());
    let pos: Vec<Vec3> = person.pos.iter().map(|&p| turn * p).collect();
    // One shadow map for the whole loaded group: cropped views must still
    // shadow as they do in the full-body frame (no per-close-up lighting).
    let mut frame = Frame::new(w, h, cam, shadow_center, shadow_radius);
    frame.add(&Mesh {
        pos: &pos,
        idx: &person.idx,
        look: Look::Skin,
    });
    let rgb = frame.resolve();
    write_ppm(&path.to_string_lossy(), w, h, &rgb);
    (w, h, span_m)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out: Option<PathBuf> = None;
    let mut seed = DEFAULT_SEED;
    let mut jobs: Vec<(String, String)> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--help" || a == "-h" {
            usage();
        } else if a == "--out" || a == "-o" {
            out = Some(PathBuf::from(args.get(i + 1).unwrap_or_else(|| usage())));
            i += 2;
        } else if let Some(v) = a.strip_prefix("--out=") {
            out = Some(PathBuf::from(v));
            i += 1;
        } else if a == "--seed" {
            seed = args
                .get(i + 1)
                .unwrap_or_else(|| usage())
                .parse()
                .unwrap_or_else(|_| usage());
            i += 2;
        } else if let Some(v) = a.strip_prefix("--seed=") {
            seed = v.parse().unwrap_or_else(|_| usage());
            i += 1;
        } else if let Some((name, path)) = a.split_once('=') {
            if name.is_empty() || path.is_empty() {
                usage();
            }
            jobs.push((name.to_string(), path.to_string()));
            i += 1;
        } else if out.is_none() && jobs.is_empty() {
            // Older examples take OUT_DIR first; keep that form working.
            out = Some(PathBuf::from(a));
            i += 1;
        } else {
            usage();
        }
    }
    let out = out.unwrap_or_else(|| PathBuf::from("docs/people/figures/body-views"));
    if jobs.is_empty() {
        usage();
    }
    std::fs::create_dir_all(&out).expect("create output directory");

    let mut people: Vec<LoadedPerson> = Vec::new();
    for (name, preset_path) in &jobs {
        let slug = slug(name);
        if slug.is_empty() {
            panic!("person name {name:?} has no usable file-name characters");
        }
        if people.iter().any(|p| p.slug == slug) {
            panic!("duplicate person slug {slug:?}; names must differ in letters or digits");
        }
        let text = std::fs::read_to_string(preset_path)
            .unwrap_or_else(|e| panic!("read preset {preset_path}: {e}"));
        // `.load` also reads the optional NAME.fpwrap DENSE-BODY offset file
        // next to the numeric preset.  The present gallery must show the
        // same fitted wrapped body that `BodyPreset::load`/`.person` builds.
        let preset = BodyPreset::load(Path::new(preset_path))
            .unwrap_or_else(|e| panic!("read preset {preset_path}: {e}"));
        let uses_scan = preset.scan.is_some();
        let scan_components = preset.scan.as_ref().map_or(0, |c| c.len());
        let t0 = Instant::now();
        let built = if uses_scan {
            // Scan-bearing preset: apply its 20 MHR body-shape components.
            preset.person(seed)
        } else {
            // Slider-only fallback, unchanged from the earlier gallery.
            persona_person(&preset.recipe(seed))
        };
        let mut person = built.unwrap_or_else(|e| {
            panic!("build person {name:?} from {preset_path}: {e}");
        });
        nude(&mut person);
        assert!(
            person.real_genitalia,
            "the external pelvic anatomy layer must stay on"
        );
        let skin = person.rest_skin();
        let mesh = person.mesh(&skin);
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let pos: Vec<Vec3> = mesh
            .positions
            .iter()
            .map(|&p| {
                let v = Vec3::from(p);
                min = min.min(v);
                max = max.max(v);
                v
            })
            .collect();
        let loaded = LoadedPerson {
            name: name.clone(),
            slug,
            preset_path: preset_path.clone(),
            preset_sha256: hex_sha256(text.as_bytes()),
            uses_scan,
            scan_components,
            seed,
            height_m: person.height_m,
            mass_kg: person.mass_kg,
            body_fat: person.recipe.body_fat,
            sex: person.recipe.sex,
            mesh_vertices: mesh.positions.len(),
            mesh_triangles: mesh.indices.len() / 3,
            pelvic_vertices: person.pelvic.vertex_count(),
            min,
            max,
            pos,
            idx: mesh.indices,
        };
        println!(
            "{}: preset {:?} ({}), {:.3} m, {:.1} kg, fat {:.3}, sex {:.3}; mesh {} verts / {} tris, \
             pelvic layer {} verts, bbox x {:.3}..{:.3} y {:.3}..{:.3} z {:.3}..{:.3}; {:.1} s",
            loaded.name,
            preset.name,
            if uses_scan {
                format!("scan, {scan_components} components")
            } else {
                "slider-only".to_string()
            },
            loaded.height_m,
            loaded.mass_kg,
            loaded.body_fat,
            loaded.sex,
            loaded.mesh_vertices,
            loaded.mesh_triangles,
            loaded.pelvic_vertices,
            min.x,
            max.x,
            min.y,
            max.y,
            min.z,
            max.z,
            t0.elapsed().as_secs_f32()
        );
        people.push(loaded);
    }

    // One full-body frame and one lighting rig for everybody in this run.
    let mut union_min = Vec3::splat(f32::INFINITY);
    let mut union_max = Vec3::splat(f32::NEG_INFINITY);
    for p in &people {
        union_min = union_min.min(p.min);
        union_max = union_max.max(p.max);
    }
    let full_target_y = 0.5 * (union_min.y + union_max.y);
    let full_span_m = fit_full_span(&people, full_target_y);
    let tallest = people
        .iter()
        .map(LoadedPerson::rest_height)
        .fold(0.0_f32, f32::max);
    let closeup_span_m = CLOSEUP_SPAN_FRACTION * tallest;
    let shadow_center = 0.5 * (union_min + union_max);
    let shadow_radius = 0.55 * (union_max - union_min).length().max(tallest);
    println!(
        "frame: full span {:.3} m (target y {:.3}), close-up span {:.3} m, camera {:.1} m, \
         shadow radius {:.3} m",
        full_span_m, full_target_y, closeup_span_m, CAMERA_DISTANCE, shadow_radius
    );

    let mut view_entries = Vec::new();
    for p in &people {
        for shot in &SHOTS {
            let ppm_name = format!("{}-{}.ppm", p.slug, shot.key);
            let png_name = format!("{}-{}.png", p.slug, shot.key);
            let path = out.join(&ppm_name);
            let t0 = Instant::now();
            let (w, h, span_m) = render_shot(
                &path,
                p,
                shot,
                full_span_m,
                closeup_span_m,
                full_target_y,
                shadow_center,
                shadow_radius,
            );
            println!(
                "wrote {} ({} x {}, span {:.3} m, {:.2} s)",
                path.display(),
                w,
                h,
                span_m,
                t0.elapsed().as_secs_f32()
            );
            view_entries.push(serde_json::json!({
                "person": p.name.clone(),
                "slug": p.slug.clone(),
                "group": shot.group,
                "key": shot.key,
                "label": shot.label,
                "turn_deg": shot.turn_deg,
                "width": w,
                "height": h,
                "span_m": rounded(span_m, 3),
                "focus_height_fraction": shot.closeup_height_fraction.map(|f| rounded(f, 3)),
                "ppm": ppm_name,
                "png": png_name,
            }));
        }
    }

    let person_entries: Vec<_> = people
        .iter()
        .map(|p| {
            serde_json::json!({
                "name": p.name.clone(),
                "slug": p.slug.clone(),
                "preset": p.preset_path.clone(),
                "preset_sha256": p.preset_sha256.clone(),
                "uses_scan": p.uses_scan,
                "scan_components": p.scan_components,
                "build": if p.uses_scan {
                    "preset.person(seed) -> Person::from_body_coefficients(scan)"
                } else {
                    "persona_person(&preset.recipe(seed))"
                },
                "seed": p.seed,
                "height_m": rounded(p.height_m, 3),
                "mass_kg": rounded(p.mass_kg, 1),
                "body_fat": rounded(p.body_fat, 3),
                "sex": rounded(p.sex, 3),
                "mesh_vertices": p.mesh_vertices,
                "mesh_triangles": p.mesh_triangles,
                "pelvic_layer_vertices": p.pelvic_vertices,
                "real_genitalia": true,
                "bbox_min": [rounded(p.min.x, 4), rounded(p.min.y, 4), rounded(p.min.z, 4)],
                "bbox_max": [rounded(p.max.x, 4), rounded(p.max.y, 4), rounded(p.max.z, 4)],
            })
        })
        .collect();

    let manifest = serde_json::json!({
        "schema": "genny.generated-body-views/1",
        "about": "Generated Genny Person bodies from numeric .fpbody presets; no reference pixels or meshes.",
        "generator": "crates/foreplay-persona/examples/persona_body_benchmark.rs",
        "renderer": "crates/foreplay-persona/examples/common/closeup_raster.rs, Look::Skin, 2x supersampling",
        "mesh": "Person::mesh(&person.rest_skin()) - rest (T) pose, real hands, bare feet, real_genitalia=true",
        "seed": seed,
        "camera_distance_m": CAMERA_DISTANCE,
        "full_body_span_m": rounded(full_span_m, 3),
        "full_body_target_y_m": rounded(full_target_y, 3),
        "full_body_margin": rounded(FULL_MARGIN, 3),
        "closeup_span_m": rounded(closeup_span_m, 3),
        "closeup_span_fraction_of_tallest": rounded(CLOSEUP_SPAN_FRACTION, 3),
        "views": view_entries,
        "people": person_entries,
    });
    let manifest_path = out.join("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).expect("manifest JSON") + "\n",
    )
    .expect("write manifest");
    println!("wrote {}", manifest_path.display());
}
