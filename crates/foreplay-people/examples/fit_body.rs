// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Fit our procedural body to a body model and write a preset.
//!
//! Most people run `python3 scripts/people/fit_body.py` instead, which reads
//! any format (OBJ, glTF, GLB, FBX, PLY, STL) and calls this.
//!
//! ```text
//! cargo run --release -p foreplay-people --example fit_body -- MODEL.obj|MODEL.fpm OUT_DIR
//!     [--name NAME] [--sex woman|man|0..1] [--height METRES] [--fat 0.25] [--auto-layers]
//!     [--wrap] [--keep-head] [--keep-feet] [--reach-m M] [--rounds LIST|N]
//!     [--min-cos C] [--along-normal A] [--face] [--face-warp]
//!     [--surface-assets DIR] [--bake-maps [SIZE]]
//! ```
//!
//! `--wrap` also lays our body onto the model's skin
//! ([`foreplay_people::body_wrap`]) and writes `OUT_DIR/NAME.fpwrap` and
//! `OUT_DIR/NAME-wrap-compare.png`. A wrap is close to a copy of the
//! model's shape: only wrap your own, CC0 or permitted adult models.
//!
//! `--face` also reads the face ([`foreplay_people::face_fit`]) and writes the whole person,
//! body and face, to `OUT_DIR/NAME.fpperson`. `--face-warp` layers a bounded dense residual
//! warp onto `OUT_DIR/NAME.fpfacewarp`. When `--face` and `--wrap` are both passed in one
//! run, `keep_head` is enabled automatically and the wrap is computed on top of the fitted
//! face person so outputs compose cleanly without overwriting each other.
//!
//! `--surface-assets DIR --bake-maps SIZE` loads `surface_mesh.fpsm` and PBR textures
//! extracted from a glTF/GLB source, aligns them into `BodyFit` space, bakes them onto
//! the final composed `Person` (with `face` + `face_warp` + `wrap`), and writes
//! `NAME-albedo.png`, `NAME-normal.png`, `NAME-srmf.png`, `NAME-disp16.png`
//! (16-bit grayscale `L16`, `u16 = i16 + 32768`, `0.01 mm` units, zero = `32768`),
//! `NAME-disp16-preview.png` (false-color 8-bit RGBA preview), `NAME-disp16.raw`,
//! and `NAME-bake-sheet.png` (2×2 visual contact sheet). Multi-material surface
//! assets are explicitly rejected instead of baking mismatched material maps.
//!
//! Writes `OUT_DIR/NAME.fpbody` (the preset), `OUT_DIR/NAME-compare.png`
//! (the model and our body side by side, front, side and back, and both outlines
//! on top of each other), `OUT_DIR/NAME-report.txt`, `OUT_DIR/NAME-report.json`
//! (including a non-breaking `physiology` profile), and `OUT_DIR/NAME-physiology.json`.

use foreplay_anatomy::landmarks::{LANDMARK_DEFS, LandmarkId};
use foreplay_anatomy::soa::fixed_name_str;
use foreplay_people::BodyArea;
use foreplay_people::body_fit::{
    BodyFit, FitMesh, FitOptions, Profile, align, estimate_body_layers_from_profile, fit,
    fit_with_body_layers, read_fpm, read_obj,
};
use foreplay_people::body_layers::{BodyLayers, Bone, FatPad, Muscle};
use foreplay_people::body_wrap::{WrapOptions, silhouette_iou, wrap, wrap_person, write_wrap};
use foreplay_people::face_fit::{FaceOptions, Likeness, fit_face, fit_face_aligned, fit_face_warp};
use foreplay_people::scan_bake::{
    BakeOptions, BakedImage, HeadAlignment, SourceSurface, align_head_pose_for_fit,
    bake_person_surface_maps, encode_disp16_visual, render_bake_contact_sheet,
};
use foreplay_people::scan_face::ScanFaces;
use foreplay_people::Person;
use image::{Luma, Rgb, RgbImage, RgbaImage};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

const PELVIS_BONES: &[&str] = &[
    "sacrum",
    "coccyx",
    "ilium.L",
    "ilium.R",
    "ischium.L",
    "ischium.R",
    "pubis.L",
    "pubis.R",
    "femur.L",
    "femur.R",
];

const PELVIS_LANDMARKS: &[LandmarkId] = &[
    LandmarkId::SacrumDorsum,
    LandmarkId::Coccyx,
    LandmarkId::IliacCrest,
    LandmarkId::AnteriorSuperiorIliacSpine,
    LandmarkId::PosteriorSuperiorIliacSpine,
    LandmarkId::AnteriorInferiorIliacSpine,
    LandmarkId::GlutealSurfaceIlium,
    LandmarkId::PubicCrest,
    LandmarkId::IschialTuberosity,
    LandmarkId::GreaterTrochanter,
];

fn main() {
    if let Err(e) = run() {
        eprintln!("fit_body: {e}");
        std::process::exit(1);
    }
}

fn parse_rounds(spec: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("--rounds cannot be empty".into());
    }
    if !trimmed.contains(',') {
        if let Ok(count) = trimmed.parse::<usize>() {
            if count == 0 || count > 64 {
                return Err("--rounds count must be in 1..=64".into());
            }
            if count == 1 {
                return Ok(vec![40.0]);
            }
            let start = 40.0f32;
            let end = 0.3f32;
            return Ok((0..count)
                .map(|i| {
                    let t = i as f32 / (count - 1) as f32;
                    start * (end / start).powf(t)
                })
                .collect());
        }
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let v: f32 = part.trim().parse()?;
        if !v.is_finite() || v <= 0.0 {
            return Err(format!("invalid --rounds stiffness value: {part}").into());
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err("--rounds cannot be empty".into());
    }
    Ok(out)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = Vec::new();
    let mut opt = FitOptions::default();
    let mut wrap_opt = WrapOptions::default();
    let mut name = None;
    let mut auto_layers = false;
    let mut fat_explicit = false;
    let mut do_wrap = false;
    let mut do_face = false;
    let mut do_face_warp = false;
    let mut surface_assets_dir: Option<PathBuf> = None;
    let mut bake_maps_size: Option<u32> = None;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let val = || args.get(i + 1).cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--name" => name = Some(val()?),
            "--sex" => {
                opt.sex = Some(match val()?.as_str() {
                    "woman" | "female" | "f" => 0.0,
                    "man" | "male" | "m" => 1.0,
                    v => v.parse()?,
                })
            }
            "--height" => opt.height_m = Some(val()?.parse()?),
            "--fat" => {
                let v: f32 = val()?.parse()?;
                if !v.is_finite() || !(0.04..=0.55).contains(&v) {
                    return Err("--fat must be in 0.04..=0.55".into());
                }
                opt.body_fat = v;
                fat_explicit = true;
            }
            "--auto-layers" => {
                auto_layers = true;
                i += 1;
                continue;
            }
            "--threads" => opt.threads = val()?.parse()?,
            "--reach-m" => {
                let v: f32 = val()?.parse()?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--reach-m must be a positive number".into());
                }
                wrap_opt.reach_m = v;
            }
            "--rounds" => wrap_opt.rounds = parse_rounds(&val()?)?,
            "--min-cos" => {
                let v: f32 = val()?.parse()?;
                if !v.is_finite() || !(-1.0..=1.0).contains(&v) {
                    return Err("--min-cos must be in -1..=1".into());
                }
                wrap_opt.min_cos = v;
            }
            "--along-normal" => {
                let v: f32 = val()?.parse()?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err("--along-normal must be in 0..=1".into());
                }
                wrap_opt.along_normal = v;
            }
            "--surface-assets" => surface_assets_dir = Some(PathBuf::from(val()?)),
            "--bake-maps" => {
                if let Some(next) = args.get(i + 1)
                    && !next.starts_with("--")
                {
                    if let Ok(sz) = next.parse::<u32>() {
                        if !(16..=4096).contains(&sz) {
                            return Err("--bake-maps SIZE must be in 16..=4096".into());
                        }
                        bake_maps_size = Some(sz);
                        i += 2;
                        continue;
                    }
                    if pos.len() >= 2 {
                        return Err(format!("invalid --bake-maps size: {next}").into());
                    }
                }
                bake_maps_size = Some(512);
                i += 1;
                continue;
            }
            "--keep-head" => {
                wrap_opt.keep_head = true;
                i += 1;
                continue;
            }
            "--keep-feet" => {
                wrap_opt.keep_feet = true;
                i += 1;
                continue;
            }
            "--face" => {
                do_face = true;
                i += 1;
                continue;
            }
            "--face-warp" => {
                do_face = true;
                do_face_warp = true;
                i += 1;
                continue;
            }
            "--wrap" => {
                do_wrap = true;
                i += 1;
                continue;
            }
            _ => {
                pos.push(a.clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    if bake_maps_size.is_some() && surface_assets_dir.is_none() {
        return Err("--bake-maps requires --surface-assets DIR (with surface_mesh.fpsm)".into());
    }
    if pos.len() != 2 {
        return Err("usage: fit_body MODEL.obj|MODEL.fpm OUT_DIR [--name N] [--sex woman|man] [--height M] [--fat F] [--auto-layers] [--wrap] [--keep-head] [--keep-feet] [--reach-m M] [--rounds LIST|N] [--min-cos C] [--along-normal A] [--face] [--face-warp] [--surface-assets DIR] [--bake-maps [SIZE]]".into());
    }
    let input = PathBuf::from(&pos[0]);
    let out = PathBuf::from(&pos[1]);
    std::fs::create_dir_all(&out)?;
    let name = name.unwrap_or_else(|| {
        input
            .file_stem()
            .map_or("body".into(), |s| s.to_string_lossy().into_owned())
    });
    let bytes = std::fs::read(&input)?;
    let mesh: FitMesh = if bytes.starts_with(b"FPM1") {
        read_fpm(&bytes)?
    } else {
        read_obj(&String::from_utf8_lossy(&bytes))
    };
    let t = Instant::now();
    let mut estimated_layers: Option<BodyLayers> = None;
    let mut f = if auto_layers && !fat_explicit {
        let (fit_res, layers) = fit_with_body_layers(&mesh, &opt)?;
        estimated_layers = Some(layers);
        fit_res
    } else {
        let fit_res = fit(&mesh, &opt)?;
        if auto_layers {
            let (est_fat, layers) =
                estimate_body_layers_from_profile(&fit_res.source_profile, fit_res.preset.sex);
            println!(
                "auto-layers: explicit --fat {:.3} overrides estimated body_fat {:.3}",
                opt.body_fat, est_fat
            );
            estimated_layers = Some(layers);
        }
        fit_res
    };
    f.preset.name = name.clone();
    let secs = t.elapsed().as_secs_f32();
    let mut fpbody_text = f.preset.to_text();
    if let Some(layers) = estimated_layers.as_ref() {
        fpbody_text.push_str(&format_body_layers_text(layers));
    }
    std::fs::write(out.join(format!("{name}.fpbody")), fpbody_text)?;
    let mut report = report(&f, secs, estimated_layers.as_ref());
    std::fs::write(out.join(format!("{name}-report.txt")), &report)?;
    picture(&f).save(out.join(format!("{name}-compare.png")))?;
    print!("{report}");
    println!("wrote {}", out.join(format!("{name}.fpbody")).display());

    // Compose face + optional face_warp first so wrap runs cleanly on top of it
    // without overwriting outputs or fighting a mismatched default face.
    let mut composed_person: Option<Person> = None;
    let mut composed_likeness: Option<Likeness> = None;
    let mut applied_face_warp = None;
    let mut face_pose_json: Option<String> = None;
    if do_face {
        let t = Instant::now();
        let face_opt = FaceOptions::default();
        let (face, head_align) = if mesh_max_extent(&f.source.positions) <= 0.55 {
            fit_face_aligned(&f.source, f.preset.sex, &face_opt)?
        } else {
            let face = fit_face(&f, &face_opt)?;
            let xf = align_head_for_report(&f);
            (face, xf)
        };
        let (yaw_deg, pitch_deg, roll_deg) = head_alignment_ypr_deg(&head_align);
        let align_res_mm = if head_align.residual_m.is_finite() {
            head_align.residual_m * 1000.0
        } else {
            f32::NAN
        };
        let align_res_label = if align_res_mm.is_finite() {
            format!("{align_res_mm:.2} mm")
        } else {
            "n/a".to_string()
        };
        println!(
            "face: {:.2} mm from the model with the average face, {:.2} mm with its own; head {:.0} % of ours; pose yaw={yaw_deg:+.1} deg, pitch={pitch_deg:+.1} deg, roll={roll_deg:+.1} deg (align res {align_res_label}) ({:.1} s){}",
            face.before_mm,
            face.after_mm,
            100.0 * face.size,
            t.elapsed().as_secs_f32(),
            if face.unusual > 1.5 { "\n  this face is far from real ones, so the likeness is loose" } else { "" }
        );
        face_pose_json = Some(format!(
            "{{\"yaw_deg\": {yaw_deg:.2}, \"pitch_deg\": {pitch_deg:.2}, \"roll_deg\": {roll_deg:.2}, \"align_residual_mm\": {}, \"before_mm\": {:.3}, \"after_mm\": {:.3}, \"head_size\": {:.3}}}",
            if align_res_mm.is_finite() {
                format!("{align_res_mm:.3}")
            } else {
                "null".to_string()
            },
            face.before_mm,
            face.after_mm,
            face.size
        ));
        let likeness = Likeness::new(&f.preset, &face);
        let path = out.join(format!("{name}.fpperson"));
        let mut fpperson_text = likeness.to_text();
        if let Some(layers) = estimated_layers.as_ref() {
            fpperson_text.push_str(&format_body_layers_text(layers));
        }
        std::fs::write(&path, fpperson_text)?;
        println!("wrote {}", path.display());
        let mut person =
            build_person_with_layers(&f.preset, Some(&likeness), estimated_layers.as_ref(), 1)?;
        if do_face_warp {
            let t = Instant::now();
            let (fw, before_mm, after_mm) = fit_face_warp(&f, &person, 0.015)?;
            let fw_path = out.join(format!("{name}.fpfacewarp"));
            std::fs::write(&fw_path, fw.to_bytes())?;
            fw.apply(&mut person)?;
            println!(
                "face_warp: {:.2} mm before, {:.2} mm after ({} vertices, {:.1} s)",
                before_mm,
                after_mm,
                fw.index.len(),
                t.elapsed().as_secs_f32()
            );
            println!("wrote {}", fw_path.display());
            applied_face_warp = Some(fw);
        }
        composed_likeness = Some(likeness);
        composed_person = Some(person);
    }

    let anchor_person = match composed_person.as_ref() {
        Some(p) => p.clone(),
        None => build_person_with_layers(&f.preset, None, estimated_layers.as_ref(), 1)?,
    };
    let phys_json = physiology_json(&f, &anchor_person);
    let phys_path = out.join(format!("{name}-physiology.json"));
    std::fs::write(&phys_path, format!("{phys_json}\n"))?;
    println!("wrote {}", phys_path.display());

    let mut applied_wrap_offsets: Option<Vec<[f32; 3]>> = None;
    if do_wrap {
        println!(
            "wrap: this copies the model's own shape; only wrap your own, CC0 or permitted adult models"
        );
        if do_face && !wrap_opt.keep_head {
            wrap_opt.keep_head = true;
            println!("wrap: enabling --keep-head automatically to preserve fitted face");
        }
        let t = Instant::now();
        let w = match composed_person.as_ref() {
            Some(p) => wrap_person(&f, p, &wrap_opt)?,
            None => wrap(&f, &wrap_opt)?,
        };
        let path = out.join(format!("{name}.fpwrap"));
        std::fs::write(&path, write_wrap(&w.offsets))?;
        let prof = Profile::measure(&w.wrapped.positions, &w.wrapped.triangles);
        let r = prof.residuals(&f.source_profile);
        let rms = (r.iter().map(|e| e * e).sum::<f32>() / r.len().max(1) as f32).sqrt();
        let iou_before = silhouette_iou(&w.unwrapped, &f.source, 0.002);
        let iou_after = silhouette_iou(&w.wrapped, &f.source, 0.002);
        let mut s = String::new();
        let _ = writeln!(s, "Wrap ({:.1} s):", t.elapsed().as_secs_f32());
        let _ = writeln!(
            s,
            "  options: keep_head={}, keep_hands={}, keep_feet={}, reach_m={:.4}, min_cos={:.3}, along_normal={:.3}, rounds={:?}",
            wrap_opt.keep_head,
            wrap_opt.keep_hands,
            wrap_opt.keep_feet,
            wrap_opt.reach_m,
            wrap_opt.min_cos,
            wrap_opt.along_normal,
            wrap_opt.rounds
        );
        let _ = writeln!(
            s,
            "  our skin to the model's: {:.1} mm average before, {:.1} mm after",
            w.before_mm, w.after_mm
        );
        let _ = writeln!(
            s,
            "  the model's skin to ours: {:.1} mm before, {:.1} mm after",
            w.back_before_mm, w.back_after_mm
        );
        let _ = writeln!(
            s,
            "  silhouette IoU (7 views, 2 mm): mean {:.5} -> {:.5}, min {:.5} -> {:.5}",
            iou_before.mean, iou_after.mean, iou_before.min, iou_after.min
        );
        let _ = writeln!(s, "  tape rms: {:.2} cm before, {rms:.2} cm after", f.rms_cm);
        let _ = writeln!(s, "  held smooth between the legs: {} vertices", w.held_smooth);
        let _ = writeln!(s, "  tape            model  sliders  wrapped (cm)");
        for (((n, a), (_, b)), (_, c)) in f
            .source_profile
            .tape
            .iter()
            .zip(&f.fitted_profile.tape)
            .zip(&prof.tape)
        {
            let _ = writeln!(s, "    {n:<14}{a:>6.1}  {b:>6.1}  {c:>6.1}");
        }
        // Played back: the composed person (or preset) with its wrap, rebuilt and posed.
        {
            let person = if let Some(likeness) = composed_likeness.as_ref() {
                let mut l = likeness.clone();
                l.body.wrap = None;
                let mut p = build_person_with_layers(
                    &f.preset,
                    Some(&l),
                    estimated_layers.as_ref(),
                    1,
                )?;
                if let Some(fw) = applied_face_warp.as_ref() {
                    fw.apply(&mut p)?;
                }
                p.add_rest_offsets(&w.offsets);
                p
            } else {
                let mut p = f.preset.clone();
                p.wrap = Some(std::sync::Arc::new(w.offsets.clone()));
                build_person_with_layers(&p, None, estimated_layers.as_ref(), 1)?
            };
            let back = person.pose(&w.pose)?;
            let mut worst = 0.0f32;
            let mut sum = 0.0f32;
            for (a, b) in back.iter().zip(&w.wrapped.positions) {
                let d = ((0..3).map(|k| (a[k] + f.shift[k] - b[k]).powi(2)).sum::<f32>()).sqrt();
                worst = worst.max(d);
                sum += d;
            }
            let _ = writeln!(
                s,
                "  rebuilt from the preset: {:.2} mm average from the wrap, {:.1} mm at most",
                1000.0 * sum / back.len() as f32,
                1000.0 * worst
            );
            let mut big: Vec<f32> = w
                .offsets
                .iter()
                .map(|o| 1000.0 * (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt())
                .collect();
            big.sort_by(f32::total_cmp);
            let q = |t: f32| big[((big.len() - 1) as f32 * t) as usize];
            let _ = writeln!(
                s,
                "  offsets (mm): median {:.1}, 95% {:.1}, 99% {:.1}, max {:.1}",
                q(0.5),
                q(0.95),
                q(0.99),
                q(1.0)
            );
        }
        print!("{s}");
        std::fs::write(out.join(format!("{name}-wrap-report.txt")), &s)?;
        let mut g = f.clone();
        g.fitted = w.wrapped;
        g.fitted_profile = prof;
        picture(&g).save(out.join(format!("{name}-wrap-compare.png")))?;
        println!("wrote {}", path.display());
        applied_wrap_offsets = Some(w.offsets);
    }

    let mut bake_json: Option<String> = None;
    if let Some(bake_size) = bake_maps_size {
        let assets_dir = surface_assets_dir
            .as_deref()
            .ok_or("--bake-maps requires --surface-assets DIR")?;
        let t_load = Instant::now();
        let mut surface = read_surface_assets(assets_dir)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        align_surface_to_body_fit(&mut surface, &mesh.positions, &f.source.positions, opt.height_m)?;

        let mut bake_person = anchor_person.clone();
        if let Some(offsets) = applied_wrap_offsets.as_ref() {
            bake_person.add_rest_offsets(offsets);
        }
        let posed_positions: Vec<[f32; 3]> = bake_person
            .pose(&f.pose)?
            .into_iter()
            .map(|p| [p[0] + f.shift[0], p[1] + f.shift[1], p[2] + f.shift[2]])
            .collect();
        bake_person.body.rest_positions = posed_positions;

        let t_bake = Instant::now();
        let maps = bake_person_surface_maps(
            &bake_person,
            &surface,
            BakeOptions {
                size: bake_size,
                ..BakeOptions::default()
            },
        );
        let bake_ms = t_bake.elapsed().as_secs_f64() * 1000.0;
        let disp_l16 = encode_disp16_l16(&maps.disp_mm_i16, maps.size)?;
        let disp_vis = encode_disp16_visual(&maps.disp_mm_i16, maps.size);
        let sheet = render_bake_contact_sheet(&maps);

        let albedo_path = out.join(format!("{name}-albedo.png"));
        let normal_path = out.join(format!("{name}-normal.png"));
        let srmf_path = out.join(format!("{name}-srmf.png"));
        let disp_png_path = out.join(format!("{name}-disp16.png"));
        let disp_preview_path = out.join(format!("{name}-disp16-preview.png"));
        let disp_raw_path = out.join(format!("{name}-disp16.raw"));
        let sheet_path = out.join(format!("{name}-bake-sheet.png"));

        save_baked_png(&maps.albedo, &albedo_path)?;
        save_baked_png(&maps.normal, &normal_path)?;
        save_baked_png(&maps.srmf, &srmf_path)?;
        disp_l16.save(&disp_png_path)?;
        save_baked_png(&disp_vis, &disp_preview_path)?;
        let mut raw_bytes = Vec::with_capacity(maps.disp_mm_i16.len() * 2);
        for &d in &maps.disp_mm_i16 {
            raw_bytes.extend_from_slice(&d.to_le_bytes());
        }
        std::fs::write(&disp_raw_path, raw_bytes)?;
        save_baked_png(&sheet, &sheet_path)?;

        let cov_pct = maps.coverage * 100.0;
        let mut bs = String::new();
        let _ = writeln!(bs, "Surface bake ({bake_size}x{bake_size}):");
        let _ = writeln!(
            bs,
            "  coverage: {cov_pct:.2}%, mean |disp|: {:.3} mm, max |disp|: {:.3} mm",
            maps.mean_abs_disp_mm, maps.max_abs_disp_mm
        );
        let _ = writeln!(
            bs,
            "  disp16.png: L16 grayscale, u16 = disp_i16 + 32768 (0.01 mm/unit, zero=32768, range=[-327.68, +327.67] mm)"
        );
        let _ = writeln!(bs, "  elapsed: load {load_ms:.1} ms, bake {bake_ms:.1} ms");
        let _ = writeln!(bs, "  sheet: {}", sheet_path.display());
        print!("{bs}");
        report.push_str(&bs);
        std::fs::write(out.join(format!("{name}-report.txt")), &report)?;

        println!("wrote {}", albedo_path.display());
        println!("wrote {}", normal_path.display());
        println!("wrote {}", srmf_path.display());
        println!("wrote {}", disp_png_path.display());
        println!("wrote {}", disp_preview_path.display());
        println!("wrote {}", disp_raw_path.display());
        println!("wrote {}", sheet_path.display());

        bake_json = Some(format!(
            "{{\"size\": {bake_size}, \"coverage_pct\": {cov_pct:.3}, \"mean_abs_disp_mm\": {:.4}, \"max_abs_disp_mm\": {:.4}, \"disp16_encoding\": \"l16_offset_32768_unit_0.01mm\", \"disp16_zero_u16\": 32768, \"disp16_scale_mm\": 0.01, \"load_ms\": {load_ms:.2}, \"bake_ms\": {bake_ms:.2}, \"files\": {{\"albedo\": {}, \"normal\": {}, \"srmf\": {}, \"disp16_png\": {}, \"disp16_preview_png\": {}, \"disp16_raw\": {}, \"bake_sheet\": {}}}}}",
            maps.mean_abs_disp_mm,
            maps.max_abs_disp_mm,
            json_escape_str(&albedo_path.to_string_lossy()),
            json_escape_str(&normal_path.to_string_lossy()),
            json_escape_str(&srmf_path.to_string_lossy()),
            json_escape_str(&disp_png_path.to_string_lossy()),
            json_escape_str(&disp_preview_path.to_string_lossy()),
            json_escape_str(&disp_raw_path.to_string_lossy()),
            json_escape_str(&sheet_path.to_string_lossy()),
        ));
    }

    std::fs::write(
        out.join(format!("{name}-report.json")),
        json(
            &f,
            &phys_json,
            bake_json.as_deref(),
            estimated_layers.as_ref(),
            face_pose_json.as_deref(),
        ),
    )?;
    Ok(())
}

fn mesh_max_extent(positions: &[[f32; 3]]) -> f32 {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    let mut any = false;
    for p in positions {
        if p.iter().all(|v| v.is_finite()) {
            any = true;
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    if !any {
        return 0.0;
    }
    (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max)
}

fn align_head_for_report(f: &BodyFit) -> HeadAlignment {
    let index = &ScanFaces::builtin().identity.index;
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    let mut any = false;
    for &vi in index {
        if let Some(p) = f.fitted.positions.get(vi as usize)
            && p.iter().all(|v| v.is_finite())
        {
            any = true;
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    if !any {
        return HeadAlignment::default();
    }
    let crop_lo = [lo[0] - 0.10, lo[1] - 0.02, lo[2] - 0.10];
    let crop_hi = [hi[0] + 0.10, hi[1] + 0.10, hi[2] + 0.10];
    let src = &f.source;
    let in_box = |idx: u32| {
        src.positions.get(idx as usize).is_some_and(|p| {
            p.iter().all(|v| v.is_finite())
                && (0..3).all(|k| p[k] >= crop_lo[k] && p[k] <= crop_hi[k])
        })
    };
    let tris: Vec<[u32; 3]> = src
        .triangles
        .iter()
        .copied()
        .filter(|t| t.iter().all(|&i| in_box(i)))
        .collect();
    let mut remap = vec![u32::MAX; src.positions.len()];
    let mut positions = Vec::new();
    let mut compact_tris = Vec::with_capacity(tris.len());
    for t in tris {
        let mut out = [0u32; 3];
        for (slot, &vi) in out.iter_mut().zip(&t) {
            let idx = vi as usize;
            if remap[idx] == u32::MAX {
                remap[idx] = positions.len() as u32;
                positions.push(src.positions[idx]);
            }
            *slot = remap[idx];
        }
        compact_tris.push(out);
    }
    align_head_pose_for_fit(&positions, &compact_tris)
}

/// Converts [`HeadAlignment::rotation`] (`source -> basis`) into the source
/// head's pose `(yaw_deg, pitch_deg, roll_deg)` relative to canonical upright
/// basis space using intrinsic `Y-X-Z` Euler angles.
fn head_alignment_ypr_deg(xf: &HeadAlignment) -> (f32, f32, f32) {
    let [x, y, z, w] = xf.rotation;
    let norm = (x * x + y * y + z * z + w * w).sqrt();
    if !norm.is_finite() || norm <= 1e-6 {
        return (0.0, 0.0, 0.0);
    }
    // Invert `source -> basis` to express source head tilt relative to upright.
    let (x, y, z, w) = (-x / norm, -y / norm, -z / norm, w / norm);
    let r00 = 1.0 - 2.0 * (y * y + z * z);
    let r02 = 2.0 * (x * z + w * y);
    let r10 = 2.0 * (x * y + w * z);
    let r11 = 1.0 - 2.0 * (x * x + z * z);
    let r12 = 2.0 * (y * z - w * x);
    let r20 = 2.0 * (x * z - w * y);
    let r22 = 1.0 - 2.0 * (x * x + y * y);
    let sin_pitch = (-r12).clamp(-1.0, 1.0);
    let pitch = sin_pitch.asin();
    let (yaw, roll) = if pitch.cos().abs() < 1e-5 {
        ((-r20).atan2(r00), 0.0)
    } else {
        (r02.atan2(r22), r10.atan2(r11))
    };
    (yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees())
}

fn format_body_layers_text(layers: &BodyLayers) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# Estimated body layers (--auto-layers)");
    let _ = writeln!(s, "tone = {:.3}", layers.tone);
    let _ = writeln!(s, "brawn = {:.3}", layers.brawn);
    let _ = writeln!(s, "flesh = {:.3}", layers.flesh);
    for m in Muscle::ALL {
        let v = layers.muscle(m)[0];
        if v.abs() >= 0.01 {
            let _ = writeln!(s, "{} = {:.3}", m.name(), v);
        }
    }
    for p in FatPad::ALL {
        let v = layers.fat(p);
        if v.abs() >= 0.01 {
            let _ = writeln!(s, "{} = {:.3}", p.name(), v);
        }
    }
    for b in Bone::ALL {
        let v = layers.bone(b);
        if v.abs() >= 0.01 {
            let _ = writeln!(s, "{} = {:.3}", b.name(), v);
        }
    }
    s
}

fn body_layers_json(layers: &BodyLayers) -> String {
    let muscles = Muscle::ALL
        .iter()
        .map(|&m| format!("{}: {:.3}", json_escape_str(m.name()), layers.muscle(m)[0]))
        .collect::<Vec<_>>()
        .join(", ");
    let fat_pads = FatPad::ALL
        .iter()
        .map(|&p| format!("{}: {:.3}", json_escape_str(p.name()), layers.fat(p)))
        .collect::<Vec<_>>()
        .join(", ");
    let bones = Bone::ALL
        .iter()
        .map(|&b| format!("{}: {:.3}", json_escape_str(b.name()), layers.bone(b)))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "{{\"tone\": {:.3}, \"brawn\": {:.3}, \"flesh\": {:.3}, \"muscles\": {{{muscles}}}, \"fat_pads\": {{{fat_pads}}}, \"bones\": {{{bones}}}}}",
        layers.tone, layers.brawn, layers.flesh
    )
}

fn build_person_with_layers(
    preset: &foreplay_people::body_fit::BodyPreset,
    likeness: Option<&Likeness>,
    layers: Option<&BodyLayers>,
    seed: u64,
) -> Result<Person, foreplay_people::person::PersonError> {
    if let Some(l) = likeness {
        if let Some(ly) = layers {
            let mut r = l.recipe(seed);
            r.layers = *ly;
            let mut p = if l.face.is_empty() {
                match l.body.scan {
                    Some(c) => Person::from_measured(&r, c)?,
                    None => Person::new(&r)?,
                }
            } else {
                match l.body.scan {
                    Some(c) => Person::from_body_and_scan_face(&r, c, &l.face)?,
                    None => Person::with_scan_face(&r, &l.face)?,
                }
            };
            if let Some(w) = l
                .body
                .wrap
                .as_ref()
                .filter(|w| w.len() == p.body.rest_positions.len())
            {
                p.add_rest_offsets(w);
            }
            if let Some(fw) = &l.face_warp {
                fw.apply(&mut p).map_err(|e| {
                    foreplay_people::person::PersonError::Pose(format!("face_warp: {e}"))
                })?;
            }
            Ok(p)
        } else {
            l.person(seed)
        }
    } else if let Some(ly) = layers {
        let mut r = preset.recipe(seed);
        r.layers = *ly;
        let mut p = match preset.scan {
            Some(c) => Person::from_measured(&r, c)?,
            None => Person::new(&r)?,
        };
        if let Some(w) = preset
            .wrap
            .as_ref()
            .filter(|w| w.len() == p.body.rest_positions.len())
        {
            p.add_rest_offsets(w);
        }
        Ok(p)
    } else {
        preset.person(seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn resolve_texture_path_handles_relative_legacy_and_fallback_without_duplication() {
        let root = std::env::temp_dir().join(format!("fp_fit_body_tex_{}", std::process::id()));
        let _guard = TempDirGuard(root.clone());
        let _ = std::fs::remove_dir_all(&root);
        let tex_dir = root.join("out").join("hero-textures");
        std::fs::create_dir_all(&tex_dir).unwrap();
        let tex_file = tex_dir.join("baseColorTexture.png");
        std::fs::write(&tex_file, b"png").unwrap();
        let escape_file = root.join("escape.png");
        std::fs::write(&escape_file, b"bad").unwrap();
        let expected = tex_file.canonicalize().unwrap();

        // 1. Bare filename relative to manifest dir.
        let m_rel = r#"{"textures": {"baseColorTexture": "baseColorTexture.png"}}"#;
        assert_eq!(
            resolve_texture_path(&tex_dir, "baseColorTexture", Some(m_rel)).unwrap(),
            Some(expected.clone())
        );

        // 2. Fallback discovery when manifest is absent (no dir/dir duplication).
        assert_eq!(
            resolve_texture_path(&tex_dir, "baseColorTexture", None).unwrap(),
            Some(expected.clone())
        );

        // 3. Legacy cwd-prefixed manifest path (`dir` joined directly when cwd == `root`).
        let legacy_prefixed = tex_dir.to_string_lossy().replace('\\', "/");
        let m_abs = format!(r#"{{"textures": {{"baseColorTexture": "{legacy_prefixed}/baseColorTexture.png"}}}}"#);
        assert_eq!(
            resolve_texture_path(&tex_dir, "baseColorTexture", Some(&m_abs)).unwrap(),
            Some(expected)
        );

        // 4. Path escaping surface-assets directory must still fail.
        let m_esc = r#"{"textures": {"baseColorTexture": "../../escape.png"}}"#;
        assert!(resolve_texture_path(&tex_dir, "baseColorTexture", Some(m_esc)).is_err());
    }

    #[test]
    fn reject_multi_material_surface_blocks_corrupted_bakes() {
        let root = std::env::temp_dir().join(format!("fp_fit_body_mat_{}", std::process::id()));
        let _guard = TempDirGuard(root.clone());
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let single = r#"{"material_count": 1, "texture_files": [{"slot": "baseColorTexture", "path": "baseColorTexture.png"}]}"#;
        assert!(reject_multi_material_surface(&root, Some(single)).is_ok());

        let multi_count = r#"{"material_count": 2, "texture_files": []}"#;
        assert!(reject_multi_material_surface(&root, Some(multi_count)).is_err());

        let multi_slot = r#"{"texture_files": [{"slot": "baseColorTexture", "path": "baseColorTexture.png"}, {"slot": "baseColorTexture", "path": "baseColorTexture_1.png"}]}"#;
        assert!(reject_multi_material_surface(&root, Some(multi_slot)).is_err());

        // Suffixed duplicate texture file on disk is rejected even without manifest.
        std::fs::write(root.join("baseColorTexture_1.png"), b"dup").unwrap();
        assert!(reject_multi_material_surface(&root, None).is_err());
    }

    #[test]
    fn encode_disp16_l16_preserves_exact_signed_heights() {
        let raw = vec![i16::MIN, -125, 0, 450, i16::MAX, 0, 0, 0, 0];
        let img = encode_disp16_l16(&raw, 3).unwrap();
        assert_eq!(img.get_pixel(0, 0)[0], 0);
        assert_eq!(img.get_pixel(1, 0)[0], 32_643);
        assert_eq!(img.get_pixel(2, 0)[0], 32_768);
        assert_eq!(img.get_pixel(0, 1)[0], 33_218);
        assert_eq!(img.get_pixel(1, 1)[0], 65_535);

        let root = std::env::temp_dir().join(format!("fp_fit_body_disp_{}", std::process::id()));
        let _guard = TempDirGuard(root.clone());
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("disp16.png");
        img.save(&path).unwrap();
        let loaded = image::open(&path).unwrap().into_luma16();
        for (i, &want_i16) in raw.iter().enumerate() {
            let x = (i % 3) as u32;
            let y = (i / 3) as u32;
            let got_i16 = (i32::from(loaded.get_pixel(x, y)[0]) - 32_768) as i16;
            assert_eq!(got_i16, want_i16, "disp16 mismatch at ({x},{y})");
        }
    }

    #[test]
    fn head_alignment_ypr_recovers_yaw_pitch_roll() {
        let (yaw_t, pitch_t, roll_t) = (25.0f32.to_radians(), (-15.0f32).to_radians(), 8.0f32.to_radians());
        let (sy, cy) = (0.5 * yaw_t).sin_cos();
        let (sp, cp) = (0.5 * pitch_t).sin_cos();
        let (sr, cr) = (0.5 * roll_t).sin_cos();
        // q_src = q_y * q_x * q_z; HeadAlignment stores inverse (source -> basis).
        let w = cy * cp * cr + sy * sp * sr;
        let x = cy * sp * cr + sy * cp * sr;
        let y = sy * cp * cr - cy * sp * sr;
        let z = cy * cp * sr - sy * sp * cr;
        let xf = HeadAlignment {
            scale: 1.0,
            rotation: [-x, -y, -z, w],
            translation: [0.0; 3],
            residual_m: 0.002,
        };
        let (yaw, pitch, roll) = head_alignment_ypr_deg(&xf);
        assert!((yaw - 25.0).abs() < 0.05, "yaw={yaw}");
        assert!((pitch + 15.0).abs() < 0.05, "pitch={pitch}");
        assert!((roll - 8.0).abs() < 0.05, "roll={roll}");
    }

    #[test]
    fn body_layers_text_and_json_emit_expected_keys() {
        let mut layers = BodyLayers::NONE;
        layers.tone = 1.45;
        layers.brawn = 0.35;
        layers.flesh = -0.15;
        layers.set_fat(FatPad::Flanks, -0.4);
        layers.set_muscle(Muscle::Quads, 0.9);
        layers.set_bone(Bone::Collarbones, 0.6);
        let text = format_body_layers_text(&layers);
        assert!(text.contains("tone = 1.450"));
        assert!(text.contains("flank_fat = -0.400"));
        assert!(text.contains("quads = 0.900"));
        assert!(text.contains("collarbones = 0.600"));
        let js = body_layers_json(&layers);
        assert!(js.contains("\"tone\": 1.450"));
        assert!(js.contains("\"fat_pads\""));
        assert!(js.contains("\"muscles\""));
        assert!(js.contains("\"bones\""));
        // Verify BodyPreset::from_text remains backwards-compatible with appended layer lines.
        let p = foreplay_people::body_fit::BodyPreset::from_text(&format!(
            "sex = 0.0\nheight_m = 1.68\nbody_fat = 0.14\n{text}"
        ));
        assert!((p.body_fat - 0.14).abs() < 1e-4);
    }
}

fn report(f: &BodyFit, secs: f32, layers: Option<&BodyLayers>) -> String {
    let p = &f.preset;
    let mut s = String::new();
    let _ = writeln!(s, "Body fit: {}", p.name);
    let _ = writeln!(
        s,
        "  model stood up: up was {}, facing {}, {} units per metre{}",
        f.alignment.up,
        f.alignment.facing,
        f.alignment.units_per_metre,
        if f.alignment.facing_from_feet {
            ""
        } else {
            " (facing guessed from the hips: check the picture)"
        }
    );
    let _ = writeln!(
        s,
        "  pose: arms {:.0} deg below level, legs {:.0} deg apart",
        f.source_profile.arm_drop_deg, f.source_profile.leg_spread_deg
    );
    let _ = writeln!(
        s,
        "  closeness: {:.2} cm average tape difference (average body of that height: {:.2} cm); {} bodies built in {:.1} s",
        f.rms_cm, f.start_rms_cm, f.builds, secs
    );
    let _ = writeln!(
        s,
        "  sex {:.2} (0 woman .. 1 man), height {:.3} m, mass {:.1} kg, body_fat {:.3}",
        p.sex, p.height_m, p.mass_kg, p.body_fat
    );
    if let Some(ly) = layers {
        let _ = writeln!(
            s,
            "  body layers (auto): tone {:.2}, brawn {:+.2}, flesh {:+.2}",
            ly.tone, ly.brawn, ly.flesh
        );
        let _ = writeln!(
            s,
            "    fat pads (cm): flank {:+.2}, belly {:+.2}/{:+.2}, hip {:+.2}, buttock {:+.2}, chest {:+.2}",
            ly.fat(FatPad::Flanks),
            ly.fat(FatPad::UpperBelly),
            ly.fat(FatPad::LowerBelly),
            ly.fat(FatPad::Hips),
            ly.fat(FatPad::Buttocks),
            ly.fat(FatPad::Chest),
        );
        let _ = writeln!(
            s,
            "    muscles: quads {:+.2}, glutes {:+.2}, calves {:+.2}, delts {:+.2}, lats {:+.2}, pecs {:+.2}",
            ly.muscle(Muscle::Quads)[0],
            ly.muscle(Muscle::Glutes)[0],
            ly.muscle(Muscle::Calves)[0],
            ly.muscle(Muscle::Delts)[0],
            ly.muscle(Muscle::Lats)[0],
            ly.muscle(Muscle::Pecs)[0],
        );
        let _ = writeln!(
            s,
            "    bones (sd): collarbones {:+.2}, ribcage_w {:+.2}, ribcage_d {:+.2}, pelvis {:+.2}",
            ly.bone(Bone::Collarbones),
            ly.bone(Bone::RibcageWidth),
            ly.bone(Bone::RibcageDepth),
            ly.bone(Bone::Pelvis),
        );
    }
    let _ = writeln!(s, "  tape            model    ours   (cm)");
    for ((n, a), (_, b)) in f.source_profile.tape.iter().zip(&f.fitted_profile.tape) {
        if *a <= 0.0 {
            continue;
        }
        let _ = writeln!(s, "    {n:<14}{a:>6.1}  {b:>6.1}");
    }
    let _ = writeln!(
        s,
        "  where our body can't follow (cm, average difference per region):"
    );
    for (n, g) in &f.gaps {
        let _ = writeln!(
            s,
            "    {n:<20}{g:>6.2}{}",
            if *g > 1.0 {
                "   <- beyond our controls"
            } else {
                ""
            }
        );
    }
    if !f.at_limit.is_empty() {
        let _ = writeln!(s, "  at the end of their range: {}", f.at_limit.join(", "));
    }
    let _ = writeln!(s, "  sliders (standard deviations among adults):");
    for a in BodyArea::ALL {
        let v = p.shape.get(a);
        if v.abs() >= 0.05 {
            let _ = writeln!(s, "    {:<14}{v:>+6.2}", a.name());
        }
    }
    s
}

// ------------------------------------------------------------ picture

const H: u32 = 600;

/// Shaded orthographic view: `side` false = from the front, true = from the
/// person's left. Returns colour and a coverage mask.
fn view(m: &FitMesh, side: bool, s: f32, w: u32, tint: [f32; 3]) -> (RgbImage, Vec<bool>) {
    #[allow(non_snake_case)]
    let W = w;
    let to = |v: [f32; 3]| {
        let (u, d) = if side { (-v[2], v[0]) } else { (v[0], v[2]) };
        (W as f32 * 0.5 + u * s, H as f32 * 0.96 - v[1] * s, d)
    };
    let mut img = RgbImage::from_pixel(W, H, Rgb([246, 246, 244]));
    let mut z = vec![f32::MIN; (W * H) as usize];
    let mut nrm = vec![[0.0f32; 3]; (W * H) as usize];
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| m.positions[i as usize]);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let mut n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        n = n.map(|x| x / l);
        let (pa, pb, pc) = (to(a), to(b), to(c));
        let x0 = pa.0.min(pb.0).min(pc.0).floor().max(0.0) as i32;
        let x1 = pa.0.max(pb.0).max(pc.0).ceil().min(W as f32 - 1.0) as i32;
        let y0 = pa.1.min(pb.1).min(pc.1).floor().max(0.0) as i32;
        let y1 = pa.1.max(pb.1).max(pc.1).ceil().min(H as f32 - 1.0) as i32;
        let area = (pb.0 - pa.0) * (pc.1 - pa.1) - (pb.1 - pa.1) * (pc.0 - pa.0);
        if area.abs() < 1e-9 {
            continue;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((pb.0 - px) * (pc.1 - py) - (pb.1 - py) * (pc.0 - px)) / area;
                let w1 = ((pc.0 - px) * (pa.1 - py) - (pc.1 - py) * (pa.0 - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let d = w0 * pa.2 + w1 * pb.2 + w2 * pc.2;
                let k = (y as u32 * W + x as u32) as usize;
                if d > z[k] {
                    z[k] = d;
                    nrm[k] = n;
                }
            }
        }
    }
    // Light from the camera side, up and over the shoulder; both windings.
    let light: [f32; 3] = if side {
        [0.75, 0.5, -0.4]
    } else {
        [0.4, 0.5, 0.75]
    };
    let ll = light.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut mask = vec![false; (W * H) as usize];
    for k in 0..(W * H) as usize {
        if z[k] > f32::MIN {
            mask[k] = true;
            let n = nrm[k];
            let d = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).abs() / ll;
            let v = 0.3 + 0.7 * d;
            let c = tint.map(|t| (255.0 * (t * v).clamp(0.0, 1.0)) as u8);
            img.put_pixel(k as u32 % W, k as u32 / W, Rgb(c));
        }
    }
    (img, mask)
}

fn outline(img: &mut RgbImage, mask: &[bool], colour: [u8; 3]) {
    #[allow(non_snake_case)]
    let W = img.width();
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let k = (y * W + x) as usize;
            if mask[k]
                && (!mask[k - 1] || !mask[k + 1] || !mask[k - W as usize] || !mask[k + W as usize])
            {
                for (dx, dy) in [(0, 0), (1, 0), (0, 1)] {
                    img.put_pixel(x + dx, y + dy, Rgb(colour));
                }
            }
        }
    }
}

/// Model | ours | outlines: front, side and back rows.
fn picture(f: &BodyFit) -> RgbImage {
    // One scale for all six views, set by height; panels widen for a
    // T-pose's arm span.
    let reach = f
        .source
        .positions
        .iter()
        .chain(&f.fitted.positions)
        .fold(0.0f32, |m, v| m.max(v[0].abs()));
    let h = f.source_profile.height_m.max(f.fitted_profile.height_m);
    let s = H as f32 * 0.92 / h;
    let w = ((2.0 * reach * s / 0.96).ceil() as u32).max(300);
    let mut img = RgbImage::from_pixel(3 * w, 3 * H, Rgb([246, 246, 244]));
    // Turned round for the back row.
    let back = |m: &FitMesh| FitMesh {
        positions: m.positions.iter().map(|v| [-v[0], v[1], -v[2]]).collect(),
        triangles: m.triangles.clone(),
    };
    let (src_back, fit_back) = (back(&f.source), back(&f.fitted));
    for (row, side) in [false, true, false].into_iter().enumerate() {
        let (src, fitted) = if row == 2 { (&src_back, &fit_back) } else { (&f.source, &f.fitted) };
        let (a, ma) = view(src, side, s, w, [0.78, 0.78, 0.78]);
        let (b, mb) = view(fitted, side, s, w, [0.62, 0.74, 0.92]);
        let mut both = RgbImage::from_pixel(w, H, Rgb([255, 255, 255]));
        outline(&mut both, &ma, [40, 40, 40]);
        outline(&mut both, &mb, [30, 110, 230]);
        for (col, im) in [a, b, both].into_iter().enumerate() {
            image::imageops::overlay(
                &mut img,
                &im,
                i64::from(col as u32 * w),
                i64::from(row as u32 * H),
            );
        }
    }
    img
}

/// Baseline physiology defaults matching `foreplay_physiology::Subject`
/// (computed directly so `foreplay-people` stays permissive with zero
/// GPL-3.0-only dependency), plus live `genny-pelvis` anchor verification.
fn physiology_json(f: &BodyFit, person: &Person) -> String {
    let p = &f.preset;
    let sex = p.sex.clamp(0.0, 1.0);
    let h = p.height_m;
    let w = p.mass_kg;
    let fat = p.body_fat.clamp(0.04, 0.55);
    let age_years = 30.0f32;
    let fitness = 0.45f32;
    let area_m2 = 0.202 * w.powf(0.425) * h.powf(0.725);
    let hb_g_dl = 13.6 + 1.6 * sex;
    let blood_man = 0.3669 * h * h * h + 0.032_19 * w + 0.6041;
    let blood_woman = 0.3561 * h * h * h + 0.033_08 * w + 0.1833;
    let blood_volume_l = (blood_woman + (blood_man - blood_woman) * sex)
        * (1.0 + 0.12 * (fitness - 0.45).max(0.0));
    let vo2_max_ml_kg = (30.0 + 34.0 * fitness + 6.0 * (sex - 0.5))
        * (1.0 - 0.006 * (age_years - 30.0).max(0.0));
    let vo2_max_l = vo2_max_ml_kg * w * 1.0e-3;
    let lean = w * (1.0 - fat);
    let vo2_rest_l = (3.9 * lean + 1.0 * (w - lean)) * 1.0e-3;
    let muscle_kg = lean * 0.52;
    let resting_hr_bpm = 76.0 - 26.0 * fitness.clamp(0.0, 1.0);
    let max_hr_bpm = 208.0 - 0.7 * age_years;
    let cardiac_output_rest_l = 3.0 * area_m2;
    let lung_vital_capacity_l = (3.7 + 1.5 * sex) * (h / 1.70).powi(2);

    let bones: HashSet<&str> = person
        .anatomy
        .bone_names()
        .iter()
        .filter_map(|n| fixed_name_str(n))
        .collect();
    let mut bones_present = Vec::new();
    let mut bones_missing = Vec::new();
    for &b in PELVIS_BONES {
        if bones.contains(b) {
            bones_present.push(b);
        } else {
            bones_missing.push(b);
        }
    }

    let landmark_ids: HashSet<u32> = person
        .anatomy
        .landmarks()
        .iter()
        .map(|l| l.landmark_id)
        .collect();
    let mut lm_present = Vec::new();
    let mut lm_missing = Vec::new();
    for &id in PELVIS_LANDMARKS {
        let name = LANDMARK_DEFS[id as usize].name;
        if landmark_ids.contains(&(id as u32)) {
            lm_present.push(name);
        } else {
            lm_missing.push(name);
        }
    }
    let ready = bones_missing.is_empty() && lm_missing.is_empty();
    let qlist = |xs: &[&str]| {
        xs.iter()
            .map(|s| json_escape_str(s))
            .collect::<Vec<_>>()
            .join(", ")
    };

    format!(
        "{{\"schema\": \"foreplay.physiology-profile.v1\", \"source\": \"foreplay_physiology::Subject defaults\", \"sex\": {sex:.3}, \"height_m\": {h:.3}, \"mass_kg\": {w:.1}, \"body_fat\": {fat:.3}, \"age_years\": {age_years:.1}, \"fitness\": {fitness:.2}, \"body_surface_area_m2\": {area_m2:.3}, \"muscle_kg\": {muscle_kg:.2}, \"resting_hr_bpm\": {resting_hr_bpm:.1}, \"max_hr_bpm\": {max_hr_bpm:.1}, \"vo2_max_ml_kg_min\": {vo2_max_ml_kg:.2}, \"vo2_max_l_min\": {vo2_max_l:.3}, \"vo2_rest_l_min\": {vo2_rest_l:.3}, \"blood_volume_l\": {blood_volume_l:.3}, \"haemoglobin_g_dl\": {hb_g_dl:.2}, \"cardiac_output_rest_l_min\": {cardiac_output_rest_l:.3}, \"lung_vital_capacity_l\": {lung_vital_capacity_l:.3}, \"genny_pelvis_anchors\": {{\"ready\": {ready}, \"bones_present\": [{}], \"bones_missing\": [{}], \"landmarks_present\": [{}], \"landmarks_missing\": [{}]}}}}",
        qlist(&bones_present),
        qlist(&bones_missing),
        qlist(&lm_present),
        qlist(&lm_missing),
    )
}

// ------------------------------------------------------------ surface assets & bake

fn read_fpsm(bytes: &[u8]) -> Result<SourceSurface, Box<dyn std::error::Error>> {
    if bytes.len() < 20 || &bytes[..8] != b"FPSM0001" {
        return Err("surface_mesh.fpsm: invalid FPSM0001 header".into());
    }
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let f32_at = |o: usize| -> Result<f32, Box<dyn std::error::Error>> {
        let v = f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        if !v.is_finite() {
            return Err("non-finite float in FPSM mesh".into());
        }
        Ok(v)
    };
    let nv = u32_at(8) as usize;
    let nt = u32_at(12) as usize;
    let flags = u32_at(16);
    let has_normals = (flags & 1) != 0;
    let has_uvs = (flags & 2) != 0;

    let pos_bytes = nv.checked_mul(12).ok_or("surface_mesh.fpsm: vertex overflow")?;
    let nrm_bytes = if has_normals { pos_bytes } else { 0 };
    let uv_bytes = if has_uvs {
        nv.checked_mul(8).ok_or("surface_mesh.fpsm: uv overflow")?
    } else {
        0
    };
    let tri_bytes = nt.checked_mul(12).ok_or("surface_mesh.fpsm: triangle overflow")?;
    let expected = 20usize
        .checked_add(pos_bytes)
        .and_then(|s| s.checked_add(nrm_bytes))
        .and_then(|s| s.checked_add(uv_bytes))
        .and_then(|s| s.checked_add(tri_bytes))
        .ok_or("surface_mesh.fpsm: size overflow")?;
    if bytes.len() < expected {
        return Err(format!("surface_mesh.fpsm: truncated ({} < {expected})", bytes.len()).into());
    }
    let mut off = 20usize;
    let mut positions = Vec::with_capacity(nv);
    for i in 0..nv {
        let o = off + i * 12;
        positions.push([f32_at(o)?, f32_at(o + 4)?, f32_at(o + 8)?]);
    }
    off += pos_bytes;
    let normals: Vec<[f32; 3]> = if has_normals {
        let mut v = Vec::with_capacity(nv);
        for i in 0..nv {
            let o = off + i * 12;
            v.push([f32_at(o)?, f32_at(o + 4)?, f32_at(o + 8)?]);
        }
        off += nrm_bytes;
        v
    } else {
        Vec::new()
    };
    let uvs: Vec<[f32; 2]> = if has_uvs {
        let mut v = Vec::with_capacity(nv);
        for i in 0..nv {
            let o = off + i * 8;
            v.push([f32_at(o)?, f32_at(o + 4)?]);
        }
        off += uv_bytes;
        v
    } else {
        Vec::new()
    };
    let mut triangles = Vec::with_capacity(nt);
    for i in 0..nt {
        let o = off + i * 12;
        let t = [u32_at(o), u32_at(o + 4), u32_at(o + 8)];
        if t.iter().any(|&idx| idx as usize >= nv) {
            return Err(format!("surface_mesh.fpsm: triangle {i} index out of range").into());
        }
        triangles.push(t);
    }
    Ok(SourceSurface {
        positions,
        triangles,
        normals,
        uvs,
        ..Default::default()
    })
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn skip_json_ws(s: &str) -> &str {
    s.trim_start_matches([' ', '\t', '\r', '\n'])
}

fn parse_json_string(s: &str) -> Option<(String, &str)> {
    let body = s.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = body.char_indices();
    let read_hex4 = |cs: &mut std::str::CharIndices<'_>| -> Option<u32> {
        let mut hex = 0u32;
        for _ in 0..4 {
            let (_, h) = cs.next()?;
            hex = (hex << 4) | h.to_digit(16)?;
        }
        Some(hex)
    };
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Some((out, &body[idx + 1..])),
            '\\' => {
                let (_, esc) = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let code = read_hex4(&mut chars)?;
                        let scalar = if (0xD800..=0xDBFF).contains(&code) {
                            let (_, slash) = chars.next()?;
                            let (_, u_ch) = chars.next()?;
                            if slash != '\\' || u_ch != 'u' {
                                return None;
                            }
                            let low = read_hex4(&mut chars)?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00))
                        } else {
                            code
                        };
                        out.push(char::from_u32(scalar)?);
                    }
                    _ => return None,
                }
            }
            c => out.push(c),
        }
    }
    None
}

fn skip_json_value(s: &str) -> Option<&str> {
    let s = skip_json_ws(s);
    if s.starts_with('"') {
        return parse_json_string(s).map(|(_, rest)| rest);
    }
    if s.starts_with('{') || s.starts_with('[') {
        let mut depth = 0usize;
        let mut in_str = false;
        let mut escaped = false;
        for (idx, ch) in s.char_indices() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_str = false;
                }
                continue;
            }
            match ch {
                '"' => in_str = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        return Some(&s[idx + ch.len_utf8()..]);
                    }
                }
                _ => {}
            }
        }
        return None;
    }
    let end = s
        .find(|c: char| matches!(c, ' ' | '\t' | '\r' | '\n' | ',' | '}' | ']'))
        .unwrap_or(s.len());
    if end == 0 {
        return None;
    }
    Some(&s[end..])
}

fn find_json_object_member<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let mut s = skip_json_ws(obj).strip_prefix('{')?;
    loop {
        s = skip_json_ws(s);
        if s.starts_with('}') {
            return None;
        }
        let (k, rest) = parse_json_string(s)?;
        let val_start = skip_json_ws(skip_json_ws(rest).strip_prefix(':')?);
        if k == key {
            return Some(val_start);
        }
        let after_val = skip_json_ws(skip_json_value(val_start)?);
        s = after_val.strip_prefix(',')?;
    }
}

fn parse_manifest_texture(manifest: &str, slot: &str) -> Option<String> {
    let root = manifest.trim_start_matches('\u{feff}');
    let textures_val = find_json_object_member(root, "textures")?;
    let slot_val = find_json_object_member(textures_val, slot)?;
    let (path, _) = parse_json_string(slot_val)?;
    Some(path)
}

fn parse_json_u64(s: &str) -> Option<u64> {
    let s = skip_json_ws(s);
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    if end == 0 {
        return None;
    }
    s[..end].parse::<u64>().ok()
}

fn parse_json_object_array_slots(arr: &str) -> Vec<String> {
    let mut slots = Vec::new();
    let Some(mut s) = skip_json_ws(arr).strip_prefix('[') else {
        return slots;
    };
    loop {
        s = skip_json_ws(s);
        if s.starts_with(']') || s.is_empty() {
            break;
        }
        if let Some(slot_val) = find_json_object_member(s, "slot")
            && let Some((slot, _)) = parse_json_string(slot_val)
        {
            slots.push(slot);
        }
        let Some(after) = skip_json_value(s) else {
            break;
        };
        s = skip_json_ws(after);
        if let Some(rest) = s.strip_prefix(',') {
            s = rest;
        } else {
            break;
        }
    }
    slots
}

fn reject_multi_material_surface(dir: &Path, manifest: Option<&str>) -> Result<(), String> {
    const SLOTS: [&str; 3] = [
        "baseColorTexture",
        "normalTexture",
        "metallicRoughnessTexture",
    ];
    if let Some(m) = manifest {
        let root = m.trim_start_matches('\u{feff}');
        if let Some(mc_val) = find_json_object_member(root, "material_count")
            && let Some(mc) = parse_json_u64(mc_val)
            && mc > 1
        {
            return Err(format!(
                "multi-material surface assets are not supported for --bake-maps (material_count={mc}); merge or bake to a single material first"
            ));
        }
        if let Some(tf_val) = find_json_object_member(root, "texture_files") {
            let mut counts = std::collections::HashMap::<String, usize>::new();
            for slot in parse_json_object_array_slots(tf_val) {
                if SLOTS.contains(&slot.as_str()) {
                    *counts.entry(slot).or_insert(0) += 1;
                }
            }
            for slot in SLOTS {
                if let Some(&n) = counts.get(slot)
                    && n > 1
                {
                    return Err(format!(
                        "multi-material surface assets are not supported for --bake-maps (slot '{slot}' has {n} textures); merge or bake to a single material first"
                    ));
                }
            }
        }
    }
    for slot in SLOTS {
        for ext in ["png", "jpg", "jpeg", "webp"] {
            let dup = dir.join(format!("{slot}_1.{ext}"));
            if dup.exists() {
                return Err(format!(
                    "multi-material surface assets are not supported for --bake-maps (found {}); merge or bake to a single material first",
                    dup.display()
                ));
            }
        }
    }
    Ok(())
}

fn resolve_texture_path(
    dir: &Path,
    slot: &str,
    manifest: Option<&str>,
) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let dir_canon = dir.canonicalize()?;
    let candidate = manifest
        .and_then(|m| parse_manifest_texture(m, slot))
        .map(PathBuf::from)
        .or_else(|| {
            ["png", "jpg", "jpeg", "webp"]
                .into_iter()
                .map(|ext| PathBuf::from(format!("{slot}.{ext}")))
                .find(|p| dir.join(p).exists())
        });
    let Some(path) = candidate else {
        return Ok(None);
    };
    let resolved = if path.is_absolute() {
        path
    } else {
        let joined = dir.join(&path);
        // Accept legacy manifests that recorded a cwd-relative path already prefixed with `dir`.
        if joined.exists() || !path.exists() {
            joined
        } else {
            path
        }
    };
    let canon = resolved.canonicalize()?;
    if !canon.starts_with(&dir_canon) {
        return Err(format!("texture path escapes surface-assets dir: {}", resolved.display()).into());
    }
    Ok(Some(canon))
}

fn load_texture_image(
    dir: &Path,
    slot: &str,
    manifest: Option<&str>,
) -> Result<Option<BakedImage>, Box<dyn std::error::Error>> {
    let Some(canon) = resolve_texture_path(dir, slot, manifest)? else {
        return Ok(None);
    };
    let img = image::open(&canon)?.to_rgba8();
    Ok(Some(BakedImage {
        width: img.width(),
        height: img.height(),
        rgba: img.into_raw(),
    }))
}

fn read_surface_assets(dir: &Path) -> Result<SourceSurface, Box<dyn std::error::Error>> {
    let mesh_path = dir.join("surface_mesh.fpsm");
    let bytes = std::fs::read(&mesh_path)
        .map_err(|e| format!("failed reading {}: {e}", mesh_path.display()))?;
    let mut surface = read_fpsm(&bytes)?;
    let manifest_path = dir.join("surface_assets.json");
    let manifest = std::fs::read_to_string(&manifest_path).ok();
    reject_multi_material_surface(dir, manifest.as_deref())?;
    surface.albedo_rgba = load_texture_image(dir, "baseColorTexture", manifest.as_deref())?;
    surface.normal_rgba = load_texture_image(dir, "normalTexture", manifest.as_deref())?;
    surface.roughness_rgba = load_texture_image(dir, "metallicRoughnessTexture", manifest.as_deref())?;
    Ok(surface)
}

/// Encode signed displacement (`0.01 mm` units, `i16`) as a lossless 16-bit grayscale PNG.
///
/// Mapping: `u16 = disp_i16 + 32768`, so `-327.68 mm` maps to `0`, `0.00 mm` maps to
/// `32768`, and `+327.67 mm` maps to `65535`. Decode with `((u16 as i32) - 32768) * 0.01` mm.
fn encode_disp16_l16(
    disp_mm_i16: &[i16],
    size: u32,
) -> Result<image::ImageBuffer<Luma<u16>, Vec<u16>>, String> {
    let total = (size as usize)
        .checked_mul(size as usize)
        .ok_or_else(|| "disp16 size overflow".to_string())?;
    if disp_mm_i16.len() < total {
        return Err(format!(
            "disp16 buffer too short: {} < {total}",
            disp_mm_i16.len()
        ));
    }
    let pixels: Vec<u16> = disp_mm_i16[..total]
        .iter()
        .map(|&d| (i32::from(d) + 32_768) as u16)
        .collect();
    image::ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(size, size, pixels)
        .ok_or_else(|| format!("invalid L16 image buffer for {size}x{size}"))
}

fn save_baked_png(img: &BakedImage, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let out = RgbaImage::from_raw(img.width, img.height, img.rgba.clone())
        .ok_or_else(|| format!("invalid RGBA buffer for {}", path.display()))?;
    out.save(path)?;
    Ok(())
}

fn jacobi_sym4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [[0.0f64; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _ in 0..64 {
        let (mut p, mut q, mut max_off) = (0usize, 1usize, 0.0f64);
        for i in 0..4 {
            for j in (i + 1)..4 {
                if a[i][j].abs() > max_off {
                    max_off = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let diff = a[q][q] - a[p][p];
        let t = if a[p][q].abs() < diff.abs() * 1e-18 {
            a[p][q] / diff
        } else {
            let phi = diff / (2.0 * a[p][q]);
            let root = (phi * phi + 1.0).sqrt();
            if phi >= 0.0 {
                1.0 / (phi + root)
            } else {
                -1.0 / (-phi + root)
            }
        };
        let c = (1.0 + t * t).sqrt().recip();
        let s = t * c;
        let (app, aqq, apq) = (a[p][p], a[q][q], a[p][q]);
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..4 {
            if k != p && k != q {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
            let (vkp, vkq) = (v[k][p], v[k][q]);
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

fn similarity_transform(src: &[[f32; 3]], dst: &[[f32; 3]]) -> Option<(f64, [f64; 4], [f64; 3])> {
    if src.len() != dst.len() || src.len() < 3 {
        return None;
    }
    let step = (src.len() / 2048).max(1);
    let (mut mp, mut mq) = ([0.0f64; 3], [0.0f64; 3]);
    let mut count = 0.0f64;
    for i in (0..src.len()).step_by(step) {
        for k in 0..3 {
            mp[k] += f64::from(src[i][k]);
            mq[k] += f64::from(dst[i][k]);
        }
        count += 1.0;
    }
    for k in 0..3 {
        mp[k] /= count;
        mq[k] /= count;
    }
    let mut s = [[0.0f64; 3]; 3];
    let mut p_var = 0.0f64;
    for i in (0..src.len()).step_by(step) {
        let dp = [
            f64::from(src[i][0]) - mp[0],
            f64::from(src[i][1]) - mp[1],
            f64::from(src[i][2]) - mp[2],
        ];
        let dq = [
            f64::from(dst[i][0]) - mq[0],
            f64::from(dst[i][1]) - mq[1],
            f64::from(dst[i][2]) - mq[2],
        ];
        p_var += dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        for r in 0..3 {
            for c in 0..3 {
                s[r][c] += dp[r] * dq[c];
            }
        }
    }
    if p_var <= 1e-18 {
        return None;
    }
    let n_mat = [
        [s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]],
        [s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
        [s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]],
        [s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2]],
    ];
    let (evals, evecs) = jacobi_sym4(n_mat);
    let best = (0..4).max_by(|&a, &b| evals[a].total_cmp(&evals[b])).unwrap_or(0);
    let mut q = [evecs[0][best], evecs[1][best], evecs[2][best], evecs[3][best]];
    let ql = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-18);
    for c in &mut q {
        *c /= ql;
    }
    let mut cross = 0.0f64;
    for i in (0..src.len()).step_by(step) {
        let dp = [
            f64::from(src[i][0]) - mp[0],
            f64::from(src[i][1]) - mp[1],
            f64::from(src[i][2]) - mp[2],
        ];
        let dq = [
            f64::from(dst[i][0]) - mq[0],
            f64::from(dst[i][1]) - mq[1],
            f64::from(dst[i][2]) - mq[2],
        ];
        let rp = quat_rotate(q, dp);
        cross += rp[0] * dq[0] + rp[1] * dq[1] + rp[2] * dq[2];
    }
    if !cross.is_finite() || !p_var.is_finite() || cross <= 1e-12 {
        return None;
    }
    let scale = cross / p_var;
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let rmp = quat_rotate(q, mp);
    let t = [mq[0] - scale * rmp[0], mq[1] - scale * rmp[1], mq[2] - scale * rmp[2]];
    if !t.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((scale, q, t))
}

fn align_surface_to_body_fit(
    surface: &mut SourceSurface,
    raw_fit_positions: &[[f32; 3]],
    aligned_fit_positions: &[[f32; 3]],
    height_m: Option<f32>,
) -> Result<(), Box<dyn std::error::Error>> {
    let apply_xf = |surface: &mut SourceSurface, scale: f64, q: [f64; 4], t: [f64; 3]| {
        for p in &mut surface.positions {
            let rp = quat_rotate(q, [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
            *p = [
                (scale * rp[0] + t[0]) as f32,
                (scale * rp[1] + t[1]) as f32,
                (scale * rp[2] + t[2]) as f32,
            ];
        }
        for n in &mut surface.normals {
            let rn = quat_rotate(q, [f64::from(n[0]), f64::from(n[1]), f64::from(n[2])]);
            let l = (rn[0] * rn[0] + rn[1] * rn[1] + rn[2] * rn[2]).sqrt().max(1e-12);
            *n = [(rn[0] / l) as f32, (rn[1] / l) as f32, (rn[2] / l) as f32];
        }
    };

    if surface.positions.len() == raw_fit_positions.len()
        && raw_fit_positions.len() == aligned_fit_positions.len()
        && let Some((scale, q, t)) = similarity_transform(raw_fit_positions, aligned_fit_positions)
    {
        apply_xf(surface, scale, q, t);
        return Ok(());
    }

    let (aligned, _) = align(
        &FitMesh {
            positions: surface.positions.clone(),
            triangles: surface.triangles.clone(),
        },
        height_m,
    )?;
    let prof = Profile::measure(&aligned.positions, &aligned.triangles);
    let mut dst = aligned.positions;
    for p in &mut dst {
        p[2] -= prof.mid_z;
    }
    if let Some((scale, q, t)) = similarity_transform(&surface.positions, &dst) {
        apply_xf(surface, scale, q, t);
    } else {
        surface.positions = dst;
        surface.normals.clear();
    }
    Ok(())
}

/// Numbers only, for batch summaries.
fn json(
    f: &BodyFit,
    phys_json: &str,
    bake_json: Option<&str>,
    layers: Option<&BodyLayers>,
    face_pose_json: Option<&str>,
) -> String {
    let pairs = |v: &[(&str, f32)]| {
        v.iter()
            .map(|(n, x)| format!("{}: {x:.3}", json_escape_str(n)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let sliders = BodyArea::ALL
        .iter()
        .map(|a| format!("{}: {:.3}", json_escape_str(a.name()), f.preset.shape.get(*a)))
        .collect::<Vec<_>>()
        .join(", ");
    let scan = f.preset.scan.map_or(String::new(), |c| {
        c.iter()
            .map(|x| format!("{x:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    });
    let bake_field = bake_json.map_or(String::new(), |b| format!(", \"bake\": {b}"));
    let layers_field = layers.map_or(String::new(), |ly| {
        format!(", \"body_layers\": {}", body_layers_json(ly))
    });
    let face_pose_field = face_pose_json.map_or(String::new(), |fp| {
        format!(", \"face_pose\": {fp}")
    });
    format!(
        "{{\"name\": {}, \"sex\": {:.3}, \"height_m\": {:.3}, \"mass_kg\": {:.1}, \"body_fat\": {:.3}, \"rms_cm\": {:.3}, \"start_rms_cm\": {:.3}, \"model\": {{{}}}, \"ours\": {{{}}}, \"gaps\": {{{}}}, \"at_limit\": [{}], \"sliders\": {{{}}}, \"scan\": [{}], \"physiology\": {phys_json}{layers_field}{face_pose_field}{bake_field}}}\n",
        json_escape_str(&f.preset.name),
        f.preset.sex,
        f.preset.height_m,
        f.preset.mass_kg,
        f.preset.body_fat,
        f.rms_cm,
        f.start_rms_cm,
        pairs(&f.source_profile.tape),
        pairs(&f.fitted_profile.tape),
        pairs(&f.gaps),
        f.at_limit
            .iter()
            .map(|s| json_escape_str(s))
            .collect::<Vec<_>>()
            .join(", "),
        sliders,
        scan
    )
}
