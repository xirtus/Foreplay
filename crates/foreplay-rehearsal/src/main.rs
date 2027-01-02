// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Rehearsal: point it at a folder of animations and it studies and trains.
//!
//! ```text
//! cargo run --release -p foreplay-rehearsal -- FOLDER [OUT] [--minutes 2] [--size 128] [--against instinct.bin] [--study] [--animals] [--swimmers] [--swings]
//! cargo run --release -p foreplay-rehearsal -- pack --name NAME [--author AUTHOR] [--description DESC] [--version VER] [--license open|private] --out OUT_DIR [--minutes 2] [--size 128] [--against BASE] [--include PAT] [--exclude PAT] FOLDER...
//! cargo run --release -p foreplay-rehearsal -- inspect PACK.fipack
//! ```
//!
//! OUT must lie outside any git repository, because what is learned from a
//! bought pack stays ours alone; see `rights` for how a folder says what is
//! allowed.

use foreplay_motion::{comfort::Body, instinct::Instinct, own};
use foreplay_motion::pack::PackLicense;
use foreplay_rehearsal::pack::{
    PackConfig, RigMode, ScanOptions, inspect_pack, in_a_repository, kin, scan_and_fit,
    train_and_export, without_copies,
};
use foreplay_rehearsal::rights::{Right, Rights};
use foreplay_rehearsal::{animal, fit, learn, measure, read, report, swimmer, swings, torture};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("pack") => run_pack(&args[1..]),
        Some("inspect") => run_inspect(&args[1..]),
        Some("torture") => run_torture(&args[1..]),
        Some("--help" | "-h" | "help") => {
            print_usage();
            Ok(())
        }
        _ => run_legacy(&args),
    }
}

fn print_usage() {
    println!(
        "usage:\n  rehearse FOLDER [OUT] [--minutes 2] [--size 128] [--against instinct.bin] [--study] [--animals] [--swimmers] [--swings]\n  rehearse pack --name NAME [--author AUTHOR] [--description DESC] [--version VER] [--license open|private] --out OUT_DIR [--minutes 2] [--size 128] [--against BASE] [--rig auto|humanoid|universal] [--aux-bones CSV] [--tips CSV] [--include PAT] [--exclude PAT] [--created-utc ISO8601] FOLDER...\n  rehearse inspect PACK.fipack\n  rehearse torture [--json] [--strict] [--max-skate MPS] [--max-pen M] [--max-jerk MPS3] [--max-drift M]"
    );
}

fn run_torture(args: &[String]) -> Result<(), String> {
    let mut thresholds = torture::TortureThresholds::default();
    let mut as_json = false;
    let mut strict = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next_f32 = |i: &mut usize, flag: &str| -> Result<f32, String> {
            *i += 1;
            let raw = args
                .get(*i)
                .ok_or_else(|| format!("{flag} needs a numeric value"))?;
            raw.parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| format!("{flag} needs a non-negative finite number, got {raw}"))
        };
        match a {
            "--json" => as_json = true,
            "--strict" | "--gate" => strict = true,
            "--max-skate" => thresholds.peak_skate_mps = next_f32(&mut i, "--max-skate")?,
            "--max-pen" => thresholds.max_penetration_m = next_f32(&mut i, "--max-pen")?,
            "--max-jerk" => thresholds.peak_jerk_mps3 = next_f32(&mut i, "--max-jerk")?,
            "--max-drift" => thresholds.endurance_drift_m = next_f32(&mut i, "--max-drift")?,
            other => return Err(format!("unknown torture option {other}")),
        }
        i += 1;
    }

    let suite = torture::TortureSuite::new(thresholds);
    let report = suite.run_all();
    if as_json {
        println!("{}", report.to_json()?);
    } else {
        for r in &report.results {
            let status = if r.passed { "PASS" } else { "FAIL" };
            println!(
                "[{status}] {:<24} frames={:>5} skate={:.4} m/s pen={:.4} m jerk={:.1} m/s3 drift={:.4} m",
                r.maneuver.slug(),
                r.frames,
                r.peak_skate_mps,
                r.max_penetration_m,
                r.peak_jerk_mps3,
                r.drift_m,
            );
            if let Some(reason) = &r.failure_reason {
                println!("       reason: {reason}");
            }
        }
        println!(
            "torture summary: {}/{} passed, {} failed, promote_pack={}",
            report.passed, report.total, report.failed, report.promote_pack
        );
    }
    if strict && !report.promote_pack {
        return Err(format!(
            "torture gate failed: {}/{} maneuvers failed (promote_pack=false)",
            report.failed, report.total
        ));
    }
    Ok(())
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or("usage: rehearse inspect PACK.fipack")?;
    let report = inspect_pack(Path::new(path))?;
    print!("{report}");
    Ok(())
}

fn run_pack(args: &[String]) -> Result<(), String> {
    let mut name: Option<String> = None;
    let mut author = String::new();
    let mut description = String::new();
    let mut version = "1.0.0".to_string();
    let mut license = PackLicense::Private;
    let mut out_dir: Option<PathBuf> = None;
    let mut minutes = 2.0f32;
    let mut size = 128usize;
    let mut against: Option<PathBuf> = None;
    let mut include: Vec<String> = Vec::new();
    let mut exclude: Vec<String> = Vec::new();
    let mut rig_mode = RigMode::Auto;
    let mut aux_bones: Vec<String> = Vec::new();
    let mut tips: Vec<String> = Vec::new();
    let mut created_utc: Option<String> = None;
    let mut folders: Vec<PathBuf> = Vec::new();

    let parse_csv = |s: &str| -> Vec<String> {
        s.split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    };

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match a {
            "--name" => name = Some(next(&mut i, "--name")?),
            "--author" => author = next(&mut i, "--author")?,
            "--description" | "--desc" => description = next(&mut i, "--description")?,
            "--version" => version = next(&mut i, "--version")?,
            "--license" => {
                let raw = next(&mut i, "--license")?;
                license = PackLicense::parse(&raw).map_err(|e| e.to_string())?;
            }
            "--out" => out_dir = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--minutes" => {
                minutes = next(&mut i, "--minutes")?
                    .parse()
                    .ok()
                    .filter(|m| *m > 0.0)
                    .ok_or("--minutes needs a positive number")?;
            }
            "--size" => {
                size = next(&mut i, "--size")?
                    .parse()
                    .ok()
                    .filter(|m| (8..=1024).contains(m))
                    .ok_or("--size needs a number from 8 to 1024")?;
            }
            "--against" => against = Some(PathBuf::from(next(&mut i, "--against")?)),
            "--rig" => {
                let raw = next(&mut i, "--rig")?;
                rig_mode = RigMode::parse(&raw)?;
            }
            "--aux-bones" => aux_bones.extend(parse_csv(&next(&mut i, "--aux-bones")?)),
            "--tips" => tips.extend(parse_csv(&next(&mut i, "--tips")?)),
            "--include" => include.push(next(&mut i, "--include")?),
            "--exclude" => exclude.push(next(&mut i, "--exclude")?),
            "--created-utc" => created_utc = Some(next(&mut i, "--created-utc")?),
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => folders.push(PathBuf::from(a)),
        }
        i += 1;
    }

    let name = name.ok_or("rehearse pack requires --name <NAME>")?;
    let out_dir = out_dir.ok_or("rehearse pack requires --out <OUT_DIR>")?;
    if folders.is_empty() {
        return Err("rehearse pack requires at least one input FOLDER".into());
    }
    if in_a_repository(&out_dir) {
        return Err(format!(
            "{} is inside a git repository. What is learned from packs must not end up there; give a folder outside it.",
            out_dir.display()
        ));
    }

    let began = std::time::Instant::now();
    let scan_opts = ScanOptions {
        include: include.clone(),
        exclude: exclude.clone(),
        rig_mode,
        aux_bones: aux_bones.clone(),
        tips: tips.clone(),
    };
    let scan = scan_and_fit(&folders, &scan_opts, |p| {
        eprintln!("[{}] {}", p.stage.label(), p.message);
    })?;
    println!(
        "{} move(s) found ({} fitted, {} trainable across {} skeleton kind(s), rig={})",
        scan.clips.len(),
        scan.ready_count(),
        scan.trainable_count(),
        scan.families,
        scan.rig_mode
    );
    let selected = scan.default_selection();
    let config = PackConfig {
        name,
        author,
        version,
        description,
        license,
        out_dir,
        minutes,
        size,
        against,
        include,
        exclude,
        rig_mode,
        aux_bones,
        tips,
        created_utc,
        ..PackConfig::default()
    };
    let out = train_and_export(&scan, &selected, &config, None, |p| {
        eprintln!("[{}] {}", p.stage.label(), p.message);
    })?;
    for w in &out.manifest.warnings {
        eprintln!("WARNING: {w}");
    }
    println!("Pack:     {}", out.pack_path.display());
    println!("Instinct: {}", out.instinct_path.display());
    println!("Manifest: {}", out.manifest_path.display());
    println!("Report:   {}", out.report_path.display());
    println!("Rig mode: {}", out.pack.metadata().rig_summary());
    if !out.manifest.buses.is_empty() {
        for b in &out.manifest.buses {
            println!(
                "  Bus {} [class={}, schema={}, root={}, tips={}, ch={}, err={:.2}°]",
                b.namespace, b.rig_class, b.schema_hash, b.root, b.tip_count, b.channel_count, b.holdout_err_deg
            );
        }
    }
    println!(
        "Clips: {} unique ({} train / {} holdout), {} frames, hidden={}, core_err={:.2}°, buses={}, shareable={}",
        out.manifest.unique_clip_count,
        out.manifest.train_clip_count,
        out.manifest.holdout_clip_count,
        out.manifest.frame_count,
        out.manifest.hidden_width,
        out.manifest.holdout_err_deg,
        out.manifest.buses.len(),
        out.manifest.shareable
    );
    println!("Done in {:.1} s", began.elapsed().as_secs_f32());
    Ok(())
}

fn run_legacy(raw_args: &[String]) -> Result<(), String> {
    let mut words = vec![];
    let (mut minutes, mut train, mut animals) = (2.0f32, true, false);
    let mut swimmers = false;
    let mut weapons = false;
    let (mut size, mut against) = (128, None);
    let mut args = raw_args.iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--minutes" => {
                minutes = args
                    .next()
                    .and_then(|m| m.parse().ok())
                    .filter(|m| *m > 0.0)
                    .ok_or("--minutes needs a number")?
            }
            "--size" => {
                size = args
                    .next()
                    .and_then(|m| m.parse().ok())
                    .filter(|m| (8..=1024).contains(m))
                    .ok_or("--size needs a number from 8 to 1024")?
            }
            "--against" => {
                let p = args.next().ok_or("--against needs an instinct.bin")?;
                let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
                against =
                    Some(Instinct::from_bytes(&b).ok_or(format!("{p} is no trained network"))?);
            }
            "--study" => train = false,
            "--animals" => animals = true,
            "--swimmers" => swimmers = true,
            "--swings" => weapons = true,
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => words.push(PathBuf::from(a)),
        }
    }
    let folder = words.first().ok_or(
        "usage: rehearse FOLDER [OUT] [--minutes 2] [--size 128] [--against instinct.bin] [--study] [--animals] [--swimmers] [--swings]",
    )?;
    if !folder.is_dir() {
        return Err(format!("{} is not a folder", folder.display()));
    }
    if swimmers {
        let rights = Rights::read(folder)?;
        swimmer::study(folder, &rights);
        return Ok(());
    }
    if animals {
        let rights = Rights::read(folder)?;
        return animal::study(folder, &rights);
    }
    let out = words
        .get(1)
        .cloned()
        .unwrap_or_else(|| PathBuf::from("../rehearsal"));
    if in_a_repository(&out) {
        return Err(format!(
            "{} is inside a git repository. What is learned from packs must not end up there; give a folder outside it.",
            out.display()
        ));
    }
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let rights = Rights::read(folder)?;
    let began = std::time::Instant::now();

    let files = read::find(folder);
    let mut skipped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut takes = vec![];
    let name_of = |p: &Path| {
        p.strip_prefix(folder)
            .unwrap_or(p)
            .to_string_lossy()
            .into_owned()
    };
    for (f, r) in files
        .par_iter()
        .map(|f| (f, read::read(f)))
        .collect::<Vec<_>>()
    {
        match r {
            Ok(v) => takes.extend(v),
            Err(e) => skipped.entry(e).or_default().push(name_of(f)),
        }
    }
    println!("{} files, {} moves", files.len(), takes.len());

    let mut known = vec![];
    let mut families: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, t) in takes.iter().enumerate() {
        let parts = fit::Parts::of(&t.joints, &t.parents).or_else(|e| {
            let bare: Vec<String> = t
                .joints
                .iter()
                .map(|j| {
                    j.rsplit_once('_')
                        .filter(|x| x.1.parse::<u32>().is_ok())
                        .map_or(j.as_str(), |x| x.0)
                        .into()
                })
                .collect();
            fit::Parts::of(&bare, &t.parents).map_err(|_| e)
        });
        match parts {
            Ok(p) => {
                families.entry(fit::family(t, &p)).or_default().push(i);
                known.push(Some(p));
            }
            Err(e) => {
                skipped.entry(e).or_default().push(t.name.clone());
                known.push(None);
            }
        }
    }
    let mut habits = BTreeMap::new();
    for (f, v) in &families {
        let own = v
            .iter()
            .find_map(|i| fit::Habit::of(known[*i].as_ref()?, takes[*i].rest.as_ref()?));
        let h = own.or_else(|| {
            let same: Vec<&read::Take> = v
                .iter()
                .map(|i| &takes[*i])
                .filter(|t| t.joints == takes[v[0]].joints)
                .collect();
            fit::Habit::guess(known[v[0]].as_ref()?, &same)
        });
        if let Some(h) = h {
            habits.insert(f.clone(), h);
        }
    }

    let sk = own::skeleton();
    let body = Body::human(&sk);
    let ours = measure::Ours::new(&sk);
    let fitted: Vec<Result<report::Row, (String, String)>> = takes
        .par_iter()
        .zip(&known)
        .filter_map(|(t, p)| {
            let p = p.as_ref()?;
            let own = t.rest.as_ref().and_then(|r| fit::Habit::of(p, r));
            let Some(h) = own.or_else(|| habits.get(&fit::family(t, p)).cloned()) else {
                return Some(Err((
                    "its bone axes could not be worked out".into(),
                    t.name.clone(),
                )));
            };
            let Some(f) = fit::fit(t, p, &h, &sk).filter(|f| f.off < 0.2) else {
                return Some(Err(("it does not fit a person".into(), t.name.clone())));
            };
            let path = name_of(&t.file);
            let several = takes.iter().filter(|o| o.file == t.file).take(2).count() > 1;
            let group = if several {
                path.clone()
            } else {
                Path::new(&path)
                    .parent()
                    .map(|x| x.to_string_lossy().into_owned())
                    .unwrap_or_default()
            };
            let card = measure::card(&sk, &f.clip, &body, &ours);
            Some(Ok(report::Row {
                group,
                name: t.name.clone(),
                right: rights.of(&path, &t.joints),
                off: f.off,
                clip: f.clip,
                card,
            }))
        })
        .collect();
    let mut rows = vec![];
    for r in fitted {
        match r {
            Ok(r) => rows.push(r),
            Err((why, name)) => skipped.entry(why).or_default().push(name),
        }
    }
    rows.sort_by(|a, b| (&a.group, &a.name).cmp(&(&b.group, &b.name)));
    if rows.is_empty() {
        return Err("no move of a person found".into());
    }
    if weapons {
        let kept = without_copies(&sk, rows.iter().collect());
        swings::study(&sk, &kept, std::env::var_os("EACH_SWING").is_some());
        return Ok(());
    }
    let mean = rows.iter().map(|r| r.off).sum::<f32>() / rows.len() as f32;
    let count = |r: Right| rows.iter().filter(|x| x.right == r).count();
    let mut notes = vec![
        format!(
            "{} moves on our skeleton, joints within {:.1} cm on average. {} kinds of skeleton.",
            rows.len(),
            mean * 100.0,
            families.len()
        ),
        format!(
            "{} may train and be given away, {} may train but stay private, {} are measured only.",
            count(Right::Open),
            count(Right::Private),
            count(Right::Study)
        ),
    ];
    for (why, v) in &skipped {
        notes.push(format!(
            "Left out {}: {why} ({}{})",
            v.len(),
            v[..v.len().min(5)].join(", "),
            if v.len() > 5 { ", ..." } else { "" }
        ));
    }

    let school: Vec<&report::Row> = rows.iter().filter(|r| r.right > Right::Study).collect();
    let all = school.len();
    let school = if train {
        without_copies(&sk, school)
    } else {
        school
    };
    if school.len() < all {
        notes.push(format!(
            "{} of the moves are copies of another one (also mirrored) and train only once.",
            all - school.len()
        ));
    }
    if train && school.len() >= 10 {
        let mut kins: Vec<String> = school.iter().map(|r| kin(&r.name)).collect();
        kins.sort();
        kins.dedup();
        let test = |r: &report::Row| kins.binary_search(&kin(&r.name)).is_ok_and(|k| k % 7 == 3);
        let (exam, class): (Vec<&report::Row>, Vec<&report::Row>) =
            school.iter().copied().partition(|r| test(r));
        let (data, linked): (Vec<_>, Vec<_>) = class
            .par_iter()
            .flat_map_iter(|r| learn::sequence(&sk, &r.clip, 200))
            .unzip();
        println!(
            "training on {} poses from {} moves for {minutes} min, testing on {} others",
            data.len(),
            class.len(),
            exam.len()
        );
        let open = class.iter().all(|r| r.right == Right::Open);
        let mut from: Vec<String> = class
            .iter()
            .map(|r| format!("{:?} {}", r.right, r.group))
            .collect();
        from.sort();
        from.dedup();
        let head = if open {
            "open: may be given away"
        } else {
            "private: do not publish"
        };
        let net = learn::learn_sequence(
            &data,
            &linked,
            &[size, size],
            minutes * 60.0,
            format!("{head}\n{}", from.join("\n")),
            None,
            |part, loss| eprintln!("  {:.0} %: error {:.4}", part * 100.0, loss),
        );
        let clips: Vec<_> = exam.iter().map(|r| &r.clip).collect();
        let e = learn::exam(&net, &sk, &body, &clips);
        let bytes = net.to_bytes();
        assert!(Instinct::from_bytes(&bytes).is_some(), "wrote something unreadable");
        std::fs::write(out.join("instinct.bin"), bytes).map_err(|e| e.to_string())?;
        notes.push(format!(
            "Tested on {} moves it never saw, told only where hips, hands, feet and head are: elbows {:.1} cm off (without it {:.1}), knees {:.1} ({:.1}), shoulders {:.1} ({:.1}).",
            exam.len(),
            e[1][0],
            e[0][0],
            e[1][1],
            e[0][1],
            e[1][2],
            e[0][2]
        ));
        if let Some(old) = &against {
            let o = learn::exam(old, &sk, &body, &clips)[1];
            notes.push(format!(
                "The other network on the same moves: elbows {:.1}, knees {:.1}, shoulders {:.1}. It may have learned some of them.",
                o[0], o[1], o[2]
            ));
        }
        notes.push(format!("instinct.bin is {head}."));
    } else if train {
        notes.push("Not trained: fewer than 10 moves may be used for it.".into());
    }
    let title = format!(
        "Rehearsal of {}",
        folder
            .file_name()
            .map_or("moves".into(), |n| n.to_string_lossy())
    );
    std::fs::write(
        out.join("report.html"),
        report::page(&title, &sk, &rows, &notes),
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(out.join("moves.tsv"), report::table(&rows)).map_err(|e| e.to_string())?;
    notes.iter().for_each(|n| println!("{n}"));
    println!(
        "{} in {:.0} s",
        out.join("report.html").display(),
        began.elapsed().as_secs_f32()
    );
    Ok(())
}
