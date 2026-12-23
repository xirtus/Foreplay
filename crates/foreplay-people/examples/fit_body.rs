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
//!     [--name NAME] [--sex woman|man|0..1] [--height METRES] [--fat 0.25]
//! ```
//!
//! Writes `OUT_DIR/NAME.fpbody` (the preset), `OUT_DIR/NAME-compare.png`
//! (the model and our body side by side, front and side, and both outlines
//! on top of each other) and `OUT_DIR/NAME-report.txt`.

use foreplay_people::BodyArea;
use foreplay_people::body_fit::{BodyFit, FitMesh, FitOptions, fit, read_fpm, read_obj};
use image::{Rgb, RgbImage};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    if let Err(e) = run() {
        eprintln!("fit_body: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = Vec::new();
    let mut opt = FitOptions::default();
    let mut name = None;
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
            "--fat" => opt.body_fat = val()?.parse()?,
            "--threads" => opt.threads = val()?.parse()?,
            _ => {
                pos.push(a.clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    if pos.len() != 2 {
        return Err("usage: fit_body MODEL.obj|MODEL.fpm OUT_DIR [--name N] [--sex woman|man] [--height M] [--fat F]".into());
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
    let mut f = fit(&mesh, &opt)?;
    f.preset.name = name.clone();
    let secs = t.elapsed().as_secs_f32();
    std::fs::write(out.join(format!("{name}.fpbody")), f.preset.to_text())?;
    let report = report(&f, secs);
    std::fs::write(out.join(format!("{name}-report.txt")), &report)?;
    std::fs::write(out.join(format!("{name}-report.json")), json(&f))?;
    picture(&f).save(out.join(format!("{name}-compare.png")))?;
    print!("{report}");
    println!("wrote {}", out.join(format!("{name}.fpbody")).display());
    Ok(())
}

fn report(f: &BodyFit, secs: f32) -> String {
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
        "  sex {:.2} (0 woman .. 1 man), height {:.3} m, mass {:.1} kg",
        p.sex, p.height_m, p.mass_kg
    );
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

/// Model | ours | outlines, front row and side row.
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
    let mut img = RgbImage::from_pixel(3 * w, 2 * H, Rgb([246, 246, 244]));
    for (row, side) in [false, true].into_iter().enumerate() {
        let (a, ma) = view(&f.source, side, s, w, [0.78, 0.78, 0.78]);
        let (b, mb) = view(&f.fitted, side, s, w, [0.62, 0.74, 0.92]);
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

/// Numbers only, for batch summaries.
fn json(f: &BodyFit) -> String {
    let pairs = |v: &[(&str, f32)]| {
        v.iter()
            .map(|(n, x)| format!("{n:?}: {x:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let sliders = BodyArea::ALL
        .iter()
        .map(|a| format!("{:?}: {:.3}", a.name(), f.preset.shape.get(*a)))
        .collect::<Vec<_>>()
        .join(", ");
    let scan = f.preset.scan.map_or(String::new(), |c| {
        c.iter()
            .map(|x| format!("{x:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    });
    format!(
        "{{\"name\": {:?}, \"sex\": {:.3}, \"height_m\": {:.3}, \"mass_kg\": {:.1}, \"rms_cm\": {:.3}, \"start_rms_cm\": {:.3}, \"model\": {{{}}}, \"ours\": {{{}}}, \"gaps\": {{{}}}, \"at_limit\": [{}], \"sliders\": {{{}}}, \"scan\": [{}]}}\n",
        f.preset.name,
        f.preset.sex,
        f.preset.height_m,
        f.preset.mass_kg,
        f.rms_cm,
        f.start_rms_cm,
        pairs(&f.source_profile.tape),
        pairs(&f.fitted_profile.tape),
        pairs(&f.gaps),
        f.at_limit
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", "),
        sliders,
        scan
    )
}
