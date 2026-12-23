// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Dump the aligned source, unwrapped fit and wrapped skin from the new
//! sculpted-body fit + wrap path so a scoreboard can measure silhouette IoU
//! and surface distance.
//!
//! `cargo run --release -p foreplay-people --example body_wrap_metrics -- REF_CLEAN.fpm OUT_DIR [--sex woman|man|0..1] [--passes N]`
//!
//! Writes `source.fpm`, `unwrapped.fpm`, `wrapped.fpm` and prints the fit and
//! wrap's own mm summaries. FPM is the fitter's plain float mesh format.
use foreplay_people::body_fit::{fit, read_fpm, BodyPreset, FitOptions, FitMesh};
use foreplay_people::body_wrap::{wrap, WrapOptions};
use std::fmt::Write as _;
use std::io::Write as _;

fn write_fpm(path: &std::path::Path, m: &FitMesh) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"FPM1")?;
    f.write_all(&(m.positions.len() as u32).to_le_bytes())?;
    f.write_all(&(m.triangles.len() as u32).to_le_bytes())?;
    for p in &m.positions { for x in p { f.write_all(&x.to_le_bytes())?; } }
    for t in &m.triangles { for i in t { f.write_all(&i.to_le_bytes())?; } }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut opt = FitOptions::default();
    if let Some(i) = a.iter().position(|x| x == "--sex") {
        opt.sex = Some(match a[i + 1].as_str() {
            "woman" | "female" | "f" => 0.0,
            "man" | "male" | "m" => 1.0,
            v => v.parse()?,
        });
    }
    let passes = a.iter().position(|x| x == "--passes")
        .map_or(1, |i| a[i + 1].parse::<usize>().unwrap_or(1).max(1));
    let out = std::path::Path::new(&a[1]);
    std::fs::create_dir_all(out)?;
    let mut wopt = WrapOptions::default();
    wopt.keep_head = a.iter().any(|x| x == "--keep-head");
    let face_from_path = a.iter().position(|x| x == "--face-from").map(|i| a[i + 1].clone());
    let face_from = face_from_path
        .as_ref()
        .map(|p| std::fs::read_to_string(p).map(|s| BodyPreset::from_text(&s)).map_err(|e| e.to_string()));
    let mesh = read_fpm(&std::fs::read(&a[0])?)?;
    let mut f = fit(&mesh, &opt)?;
    if let Some(t) = face_from {
        let t = t?;
        // The body fitter does not produce a face.  Keep the fitted face that
        // came with the branch's existing reference preset.
        f.preset.face = t.face;
        f.preset.face_warp = t.face_warp;
    }
    let mut total = Vec::new();
    let mut w = wrap(&f, &wopt)?;
    total = w.offsets.clone();
    for pass in 1..passes {
        f.preset.wrap = Some(std::sync::Arc::new(total.clone()));
        let w2 = wrap(&f, &wopt)?;
        eprintln!("pass {} after {} mm / back {} mm", pass + 1, w2.after_mm, w2.back_after_mm);
        for (t, d) in total.iter_mut().zip(&w2.offsets) { for k in 0..3 { t[k] += d[k]; } }
        w = w2;
        // Keep each pass's accumulated state so a later pass can be
        // inspected / resumed without repeating the whole run.
        let mut partial = f.preset.clone();
        partial.wrap = Some(std::sync::Arc::new(total.clone()));
        std::fs::write(out.join(format!("partial-{}.fpbody", pass + 1)), partial.to_text())?;
        std::fs::write(out.join(format!("partial-{}.fpwrap", pass + 1)), foreplay_people::body_wrap::write_wrap(&total))?;
    }
    let mut preset = f.preset.clone();
    preset.wrap = Some(std::sync::Arc::new(total.clone()));
    std::fs::write(out.join("metric-preset.fpbody"), preset.to_text())?;
    std::fs::write(out.join("metric-preset.fpwrap"), foreplay_people::body_wrap::write_wrap(&total))?;
    write_fpm(&out.join("source.fpm"), &f.source)?;
    write_fpm(&out.join("unwrapped.fpm"), &f.fitted)?;
    write_fpm(&out.join("wrapped.fpm"), &w.wrapped)?;
    // Keep every option the gate needs to describe this run honestly.  The
    // gate never infers a missing flag; it prints `?` when an old run did not
    // record one.
    let face_name = face_from_path
        .as_deref()
        .map(std::path::Path::new)
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let src_name = std::path::Path::new(&a[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    std::fs::write(
        out.join("metric-options.txt"),
        format!(
            "passes={passes}\nkeep_head={}\nkeep_hands={}\nsex={:.3}\nface_from={face_name}\nsource={src_name}\n",
            wopt.keep_head, wopt.keep_hands, f.preset.sex
        ),
    )?;
    eprintln!("wrap: before {} mm -> after {} mm; model->ours {} -> {} mm; held_smooth {}",
        w.before_mm, w.after_mm, w.back_before_mm, w.back_after_mm, w.held_smooth);
    let mut s = String::new();
    let _ = writeln!(s, "fit rms {:.3} cm start {:.3} sex {:.3} h {:.3} mass {:.1} builds {}",
        f.rms_cm, f.start_rms_cm, f.preset.sex, f.preset.height_m, f.preset.mass_kg, f.builds);
    let _ = write!(s, "gap"); for (n, v) in &f.gaps { let _ = write!(s, " {n}={v:.3}"); } s.push('\n');
    let _ = writeln!(s, "at_limit {:?}", f.at_limit);
    let _ = writeln!(s, "wrapped_profile_rms {:.4} cm",
        { let p = foreplay_people::body_fit::Profile::measure(&w.wrapped.positions, &w.wrapped.triangles);
          let r = p.residuals(&f.source_profile);
          (r.iter().map(|x| x * x).sum::<f32>() / r.len().max(1) as f32).sqrt() });
    print!("{s}");
    std::fs::write(out.join("metrics.txt"), s)?;
    Ok(())
}
