//! Matsynth command line.
//!
//! `matsynth gen [--mats a,b] [--size 1024] [--seed 7] --out DIR`
//!     grow materials and write Poly Haven-named maps (`<scan>_diff_1k.png` ...).
//! `matsynth ab --refs DIR --out DIR [--mats a,b] [--fit]`
//!     grow, (re)fit the tone curves to the scans with --fit, write side-by-side sheets and
//!     a markdown score table (`ab.md`).
use foreplay_matsynth::*;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let size: usize = get("--size").and_then(|s| s.parse().ok()).unwrap_or(1024);
    let seed: u64 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(7);
    let out = PathBuf::from(get("--out").unwrap_or_else(|| "matsynth-out".into()));
    let mats: Vec<Entry> = match get("--mats") {
        Some(l) => l.split(',').map(|n| *MATERIALS.iter().find(|e| e.name == n).unwrap_or_else(|| panic!("unknown material {n}"))).collect(),
        None => MATERIALS.to_vec(),
    };
    let cmd = args.get(1).map(String::as_str).unwrap_or("gen");
    std::fs::create_dir_all(&out).expect("out dir");
    let mut md = String::from("# Matsynth A/B against Poly Haven scans\n\n");
    for e in mats {
        let t = std::time::Instant::now();
        let Some(mut m) = (if cmd == "ab" && has("--fit") { grow_raw(e.name, size, seed) } else { grow(e.name, size, seed) }) else {
            eprintln!("{}: not grown yet", e.name);
            continue;
        };
        let grow_s = t.elapsed().as_secs_f32();
        if cmd == "ab" {
            let refs = PathBuf::from(get("--refs").expect("--refs DIR"));
            let mut scan = ab::Layers::load(&refs, e.scan);
            if e.align_grain {
                let (theta, _) = ab::grain(&scan.lum());
                // Features run perpendicular to the mean gradient; turn them to run along y.
                scan = scan.rotated(theta);
                eprintln!("{}: scan grain turned by {:.1} deg", e.name, theta.to_degrees());
            }
            if has("--fit") {
                let c = calib::Calib::fit(&m.albedo, &m.rough, &scan.albedo, &scan.rough);
                let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fits");
                std::fs::create_dir_all(&dir).expect("fits dir");
                std::fs::write(dir.join(format!("{}.calib", e.name)), c.to_text()).expect("write calib");
                c.apply(&mut m);
            }
            let synth = ab::Layers::from_material(&m);
            ab::sheet(&scan, &synth, &out.join(format!("ab_{}.png", e.name)), e.name);
            let rs = ab::stats(&scan);
            let ss = ab::stats(&synth);
            md += &ab::report(&format!("{} vs {} (grown in {grow_s:.2} s)", e.name, e.scan), &ss, &rs);
            md += "\n";
        }
        m.write(&out, e.scan).expect("write maps");
        eprintln!("{}: {size}^2 grown in {grow_s:.2}s", e.name);
    }
    if cmd == "ab" {
        std::fs::write(out.join("ab.md"), &md).expect("write ab.md");
        println!("{md}");
    }
}
