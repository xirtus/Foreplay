// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Rehearsal: point it at a folder of animations and it studies and trains.
//!
//! ```text
//! cargo run --release -p foreplay-rehearsal -- FOLDER [OUT] [--minutes 2] [--study]
//! ```
//!
//! 1. Reads every GLB, glTF and BVH, whatever the skeleton is called.
//! 2. Puts each move on our skeleton (`fit`).
//! 3. Measures it and finds how much of it our own moves cover (`measure`).
//! 4. Trains the instinct that fills in a natural body between hands, feet
//!    and head (`learn`), and tests it on moves it never saw.
//!
//! OUT gets `report.html`, `moves.tsv` and `instinct.bin`. It must lie outside
//! any git repository, because what is learned from a bought pack stays ours
//! alone; see `rights` for how a folder says what is allowed.

mod fit;
mod learn;
mod measure;
mod read;
mod report;
mod rights;

use foreplay_motion::{comfort::Body, instinct::Instinct, own};
use rayon::prelude::*;
use rights::{Right, Rights};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// The name without numbers and sides: takes of one move belong together, so
/// that a test never holds the twin of something that was learned.
fn kin(name: &str) -> String {
    let n: String = name.to_lowercase().chars().filter(|c| c.is_alphabetic() || *c == '_').collect();
    let n = n.trim_end_matches('_');
    ["_left", "_right", "_l", "_r"].iter().find_map(|s| n.strip_suffix(s)).unwrap_or(n).to_string()
}

fn in_a_repository(p: &Path) -> bool {
    let p = std::path::absolute(p).unwrap_or(p.into());
    p.ancestors().any(|a| a.join(".git").exists())
}

fn run() -> Result<(), String> {
    let mut words = vec![];
    let (mut minutes, mut train) = (2.0f32, true);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--minutes" => minutes = args.next().and_then(|m| m.parse().ok()).filter(|m| *m > 0.0).ok_or("--minutes needs a number")?,
            "--study" => train = false,
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => words.push(PathBuf::from(a)),
        }
    }
    let folder = words.first().ok_or("usage: rehearse FOLDER [OUT] [--minutes 2] [--study]")?;
    if !folder.is_dir() { return Err(format!("{} is not a folder", folder.display())) }
    let out = words.get(1).cloned().unwrap_or_else(|| PathBuf::from("../rehearsal"));
    if in_a_repository(&out) {
        return Err(format!("{} is inside a git repository. What is learned from packs must not end up there; give a folder outside it.", out.display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let rights = Rights::read(folder)?;
    let began = std::time::Instant::now();

    let files = read::find(folder);
    let mut skipped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut takes = vec![];
    let name_of = |p: &Path| p.strip_prefix(folder).unwrap_or(p).to_string_lossy().into_owned();
    for (f, r) in files.par_iter().map(|f| (f, read::read(f))).collect::<Vec<_>>() {
        match r {
            Ok(v) => takes.extend(v),
            Err(e) => skipped.entry(e).or_default().push(name_of(f)),
        }
    }
    println!("{} files, {} moves", files.len(), takes.len());

    // How each kind of skeleton turns its bones: from a rest pose if a file
    // has one, else worked out from all moves on that kind of skeleton.
    let mut known = vec![];
    let mut families: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, t) in takes.iter().enumerate() {
        match fit::Parts::of(&t.joints, &t.parents) {
            Ok(p) => {
                families.entry(fit::family(&t.joints, &p)).or_default().push(i);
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
        let own = v.iter().find_map(|i| fit::Habit::of(known[*i].as_ref()?, takes[*i].rest.as_ref()?));
        let h = own.or_else(|| {
            let same: Vec<&read::Take> = v.iter().map(|i| &takes[*i]).filter(|t| t.joints == takes[v[0]].joints).collect();
            fit::Habit::guess(known[v[0]].as_ref()?, &same)
        });
        if let Some(h) = h { habits.insert(f.clone(), h); }
    }

    let sk = own::skeleton();
    let body = Body::human(&sk);
    let ours = measure::Ours::new(&sk);
    let fitted: Vec<Result<report::Row, (String, String)>> = takes.par_iter().zip(&known).filter_map(|(t, p)| {
        let p = p.as_ref()?;
        let own = t.rest.as_ref().and_then(|r| fit::Habit::of(p, r));
        let Some(h) = own.or_else(|| habits.get(&fit::family(&t.joints, p)).cloned()) else {
            return Some(Err(("its bone axes could not be worked out".into(), t.name.clone())));
        };
        let Some(f) = fit::fit(t, p, &h, &sk).filter(|f| f.off < 0.2) else {
            return Some(Err(("it does not fit a person".into(), t.name.clone())));
        };
        let path = name_of(&t.file);
        let several = takes.iter().filter(|o| o.file == t.file).take(2).count() > 1;
        let group = if several { path.clone() } else { Path::new(&path).parent().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default() };
        let card = measure::card(&sk, &f.clip, &body, &ours);
        Some(Ok(report::Row { group, name: t.name.clone(), right: rights.of(&path, &t.joints), off: f.off, clip: f.clip, card }))
    }).collect();
    let mut rows = vec![];
    for r in fitted {
        match r {
            Ok(r) => rows.push(r),
            Err((why, name)) => skipped.entry(why).or_default().push(name),
        }
    }
    rows.sort_by(|a, b| (&a.group, &a.name).cmp(&(&b.group, &b.name)));
    if rows.is_empty() { return Err("no move of a person found".into()) }
    let mean = rows.iter().map(|r| r.off).sum::<f32>() / rows.len() as f32;
    let count = |r: Right| rows.iter().filter(|x| x.right == r).count();
    let mut notes = vec![
        format!("{} moves on our skeleton, joints within {:.1} cm on average. {} kinds of skeleton.", rows.len(), mean * 100.0, families.len()),
        format!("{} may train and be given away, {} may train but stay private, {} are measured only.", count(Right::Open), count(Right::Private), count(Right::Study)),
    ];
    for (why, v) in &skipped {
        notes.push(format!("Left out {}: {why} ({}{})", v.len(), v[..v.len().min(5)].join(", "), if v.len() > 5 { ", ..." } else { "" }));
    }

    let school: Vec<&report::Row> = rows.iter().filter(|r| r.right > Right::Study).collect();
    if train && school.len() >= 10 {
        let mut kins: Vec<String> = school.iter().map(|r| kin(&r.name)).collect();
        kins.sort();
        kins.dedup();
        // Every seventh kind of move is kept for the test.
        let test = |r: &report::Row| kins.binary_search(&kin(&r.name)).is_ok_and(|k| k % 7 == 3);
        let (exam, class): (Vec<&report::Row>, Vec<&report::Row>) = school.iter().copied().partition(|r| test(r));
        let data: Vec<learn::Pair> = class.par_iter().flat_map_iter(|r| learn::pairs(&sk, &r.clip, 200)).collect();
        println!("training on {} poses from {} moves for {minutes} min, testing on {} others", data.len(), class.len(), exam.len());
        let open = class.iter().all(|r| r.right == Right::Open);
        let mut from: Vec<String> = class.iter().map(|r| format!("{:?} {}", r.right, r.group)).collect();
        from.dedup();
        let head = if open { "open: may be given away" } else { "private: do not publish" };
        let net = learn::learn(&data, &[128, 128], minutes * 60.0, format!("{head}\n{}", from.join("\n")));
        let e = learn::exam(&net, &sk, &body, &exam.iter().map(|r| &r.clip).collect::<Vec<_>>());
        let bytes = net.to_bytes();
        assert!(Instinct::from_bytes(&bytes).is_some(), "wrote something unreadable");
        std::fs::write(out.join("instinct.bin"), bytes).map_err(|e| e.to_string())?;
        notes.push(format!("Tested on {} moves it never saw, told only where hips, hands, feet and head are: elbows {:.1} cm off (without it {:.1}), knees {:.1} ({:.1}), shoulders {:.1} ({:.1}).", exam.len(), e[1][0], e[0][0], e[1][1], e[0][1], e[1][2], e[0][2]));
        notes.push(format!("instinct.bin is {head}."));
    } else if train {
        notes.push("Not trained: fewer than 10 moves may be used for it.".into());
    }
    let title = format!("Rehearsal of {}", folder.file_name().map_or("moves".into(), |n| n.to_string_lossy()));
    std::fs::write(out.join("report.html"), report::page(&title, &sk, &rows, &notes)).map_err(|e| e.to_string())?;
    std::fs::write(out.join("moves.tsv"), report::table(&rows)).map_err(|e| e.to_string())?;
    notes.iter().for_each(|n| println!("{n}"));
    println!("{} in {:.0} s", out.join("report.html").display(), began.elapsed().as_secs_f32());
    Ok(())
}
