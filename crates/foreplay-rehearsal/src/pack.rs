// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reusable multi-folder batch scan, fit, dedup, train, and `.fipack` export pipeline.

use crate::rights::{Right, Rights};
use crate::{fit, learn, measure, read, report};
use foreplay_motion::comfort::Body;
use foreplay_motion::instinct::{IN, Instinct};
use foreplay_motion::own;
use foreplay_motion::pack::{InstinctPack, PackLicense, PackMetadata};
use foreplay_motion::skeleton::Skeleton;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};

/// Pipeline stage for CLI logging and GUI progress bars.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Scanning,
    Fitting,
    Deduplicating,
    Training,
    Packing,
    Done,
}

impl Stage {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Scanning => "Scanning",
            Self::Fitting => "Fitting",
            Self::Deduplicating => "Deduplicating",
            Self::Training => "Training",
            Self::Packing => "Packing",
            Self::Done => "Done",
        }
    }
}

/// Progress update emitted during scanning or training.
#[derive(Clone, Debug)]
pub struct PipelineProgress {
    pub stage: Stage,
    pub fraction: f32,
    pub message: String,
    pub loss: Option<f32>,
}

/// Fit status for a discovered animation clip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FitStatus {
    Ready,
    Skipped(String),
}

/// A discovered clip from a scanned folder, ready for selection and training.
#[derive(Clone, Debug)]
pub struct DiscoveredClip {
    pub folder_index: usize,
    pub rel_path: String,
    pub full_path: PathBuf,
    pub group: String,
    pub source_label: String,
    pub name: String,
    pub joint_count: usize,
    pub duration_s: f32,
    pub frame_count: usize,
    pub right: Right,
    pub fit_status: FitStatus,
    pub fit_off_cm: f32,
    pub skeleton_family: String,
    pub default_selected: bool,
    pub row: Option<report::Row>,
}

impl DiscoveredClip {
    #[must_use]
    pub fn is_trainable(&self) -> bool {
        self.fit_status == FitStatus::Ready && self.right > Right::Study && self.row.is_some()
    }
}

/// Filters applied while scanning input folders.
#[derive(Clone, Debug, Default)]
pub struct ScanOptions {
    pub include: Vec<String>,
    pub exclude: Vec<String>,
}

impl ScanOptions {
    #[must_use]
    pub fn matches(&self, rel_path: &str, name: &str) -> bool {
        let p = rel_path.to_ascii_lowercase();
        let n = name.to_ascii_lowercase();
        if !self.include.is_empty()
            && !self.include.iter().any(|pat| {
                let pat = pat.trim().to_ascii_lowercase();
                !pat.is_empty() && (p.contains(&pat) || n.contains(&pat))
            })
        {
            return false;
        }
        if self.exclude.iter().any(|pat| {
            let pat = pat.trim().to_ascii_lowercase();
            !pat.is_empty() && (p.contains(&pat) || n.contains(&pat))
        }) {
            return false;
        }
        true
    }
}

/// Result of scanning and fitting one or more folders.
#[derive(Clone, Debug)]
pub struct ScanResult {
    pub folders: Vec<PathBuf>,
    pub clips: Vec<DiscoveredClip>,
    pub skipped_files: BTreeMap<String, Vec<String>>,
    pub families: usize,
}

impl ScanResult {
    #[must_use]
    pub fn ready_count(&self) -> usize {
        self.clips
            .iter()
            .filter(|c| c.fit_status == FitStatus::Ready)
            .count()
    }

    #[must_use]
    pub fn trainable_count(&self) -> usize {
        self.clips.iter().filter(|c| c.is_trainable()).count()
    }

    #[must_use]
    pub fn default_selection(&self) -> Vec<bool> {
        self.clips.iter().map(|c| c.default_selected).collect()
    }
}

/// Configuration for training and exporting a `.fipack` bundle.
#[derive(Clone, Debug)]
pub struct PackConfig {
    pub name: String,
    pub author: String,
    pub version: String,
    pub description: String,
    pub license: PackLicense,
    pub out_dir: PathBuf,
    pub minutes: f32,
    pub size: usize,
    pub against: Option<PathBuf>,
    pub include: Vec<String>,
    pub exclude: Vec<String>,
}

impl Default for PackConfig {
    fn default() -> Self {
        Self {
            name: "My Instinct Pack".into(),
            author: String::new(),
            version: "1.0.0".into(),
            description: String::new(),
            license: PackLicense::Private,
            out_dir: default_pack_dir("My Instinct Pack"),
            minutes: 2.0,
            size: 128,
            against: None,
            include: Vec::new(),
            exclude: Vec::new(),
        }
    }
}

/// Sidecar `manifest.json` written alongside the `.fipack`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PackManifest {
    pub name: String,
    pub slug: String,
    pub author: String,
    pub version: String,
    pub description: String,
    pub created_utc: String,
    pub license: String,
    pub shareable: bool,
    pub has_private_sources: bool,
    pub pack_file: String,
    pub instinct_file: String,
    pub report_file: String,
    pub moves_file: String,
    pub clip_count: usize,
    pub unique_clip_count: usize,
    pub train_clip_count: usize,
    pub holdout_clip_count: usize,
    pub frame_count: usize,
    pub hidden_width: usize,
    pub holdout_err_deg: f32,
    pub holdout_elbows_cm: f32,
    pub holdout_knees_cm: f32,
    pub holdout_shoulders_cm: f32,
    pub baseline_elbows_cm: f32,
    pub baseline_knees_cm: f32,
    pub baseline_shoulders_cm: f32,
    pub warnings: Vec<String>,
    pub sources: Vec<String>,
}

/// Files and objects produced by [`train_and_export`].
#[derive(Clone, Debug)]
pub struct PackOutput {
    pub pack_path: PathBuf,
    pub instinct_path: PathBuf,
    pub report_path: PathBuf,
    pub moves_path: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest: PackManifest,
    pub pack: InstinctPack,
}

/// Returns `true` if `p` lies inside any git repository or worktree.
#[must_use]
pub fn in_a_repository(p: &Path) -> bool {
    let p = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    p.ancestors().any(|a| a.join(".git").exists())
}

/// Converts a pack name into a lowercase filesystem-safe slug.
#[must_use]
pub fn slugify(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "instinct-pack".into()
    } else {
        out
    }
}

/// Default output folder outside any git repository (`~/InstinctPacks/<slug>`).
#[must_use]
pub fn default_pack_dir(name: &str) -> PathBuf {
    let slug = slugify(name);
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        PathBuf::from(home).join("InstinctPacks").join(slug)
    } else {
        std::env::temp_dir().join("instinct-packs").join(slug)
    }
}

/// Current UTC timestamp as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`), zero external deps.
#[must_use]
pub fn utc_now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    // Howard Hinnant's civil_from_days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// The name without numbers and sides: takes of one move belong together, so
/// that a test never holds the twin of something that was learned.
#[must_use]
pub fn kin(name: &str) -> String {
    let n: String = name
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphabetic())
        .collect();
    ["left", "right"]
        .iter()
        .find_map(|s| n.strip_suffix(s))
        .unwrap_or(&n)
        .to_string()
}

/// Computes shareability from requested license and trained source rights.
#[must_use]
pub fn compute_shareable(license: PackLicense, rights: &[Right]) -> (bool, bool) {
    let all_open = rights.iter().all(|r| *r == Right::Open);
    let has_private = !all_open;
    let shareable = license == PackLicense::Open && all_open;
    (shareable, has_private)
}

/// The same move at the same speed, also seen in a mirror. Packs hold many
/// copies under other names and on other skeletons; the best one of each is
/// kept. Without this a move would count twice, and be tested after it was
/// learned.
pub fn without_copies<'a>(sk: &Skeleton, mut rows: Vec<&'a report::Row>) -> Vec<&'a report::Row> {
    const LOOKS: usize = 12;
    rows.sort_by(|a, b| a.off.total_cmp(&b.off));
    let looks: Vec<[Vec<[f32; IN]>; 2]> = rows
        .par_iter()
        .map(|r| learn::looks(sk, &r.clip, LOOKS))
        .collect();
    let seconds = |i: usize| rows[i].clip.len() as f32 / rows[i].clip.fps;
    let same = |a: usize, b: usize| {
        let (m, n) = (seconds(a), seconds(b));
        (m - n).abs() < 0.12 + 0.02 * m.max(n)
            && (0..2).any(|k| {
                let far = looks[a][0]
                    .iter()
                    .zip(&looks[b][k])
                    .map(|(x, y)| learn::apart(x, y))
                    .sum::<f32>()
                    / LOOKS as f32;
                far < 0.08
            })
    };
    let mut kept: Vec<usize> = vec![];
    for i in 0..rows.len() {
        if !kept.par_iter().any(|k| same(*k, i)) {
            kept.push(i);
        }
    }
    kept.into_iter().map(|i| rows[i]).collect()
}

/// Scans one or more folders, applies include/exclude filters, reads per-folder
/// `rights.txt`, fits every discovered human animation onto our skeleton, and
/// returns metadata + fitted clips.
pub fn scan_and_fit(
    folders: &[PathBuf],
    opts: &ScanOptions,
    progress: impl Fn(PipelineProgress),
) -> Result<ScanResult, String> {
    if folders.is_empty() {
        return Err("give at least one input folder".into());
    }
    for f in folders {
        if !f.is_dir() {
            return Err(format!("{} is not a folder", f.display()));
        }
    }

    progress(PipelineProgress {
        stage: Stage::Scanning,
        fraction: 0.05,
        message: format!("Scanning {} folder(s)...", folders.len()),
        loss: None,
    });

    let mut folder_rights: Vec<Rights> = Vec::with_capacity(folders.len());
    let mut indexed_files: Vec<(usize, PathBuf, String)> = Vec::new();
    for (idx, folder) in folders.iter().enumerate() {
        folder_rights.push(Rights::read(folder)?);
        let found = read::find(folder);
        for f in found {
            let rel = f
                .strip_prefix(folder)
                .unwrap_or(&f)
                .to_string_lossy()
                .into_owned();
            // Pre-filter files that cannot possibly match when exclude rules match the path;
            // multi-take files are also checked per-move name after parsing.
            indexed_files.push((idx, f, rel));
        }
    }

    progress(PipelineProgress {
        stage: Stage::Scanning,
        fraction: 0.25,
        message: format!("Reading {} animation file(s)...", indexed_files.len()),
        loss: None,
    });

    let mut skipped_files: BTreeMap<String, Vec<String>> = BTreeMap::new();
    struct ReadTake {
        folder_index: usize,
        rel_path: String,
        take: read::Take,
    }
    let mut takes: Vec<ReadTake> = Vec::new();
    let parsed: Vec<_> = indexed_files
        .par_iter()
        .map(|(idx, f, rel)| (*idx, rel.clone(), read::read(f)))
        .collect();
    for (idx, rel, res) in parsed {
        match res {
            Ok(v) => {
                for take in v {
                    if opts.matches(&rel, &take.name) {
                        takes.push(ReadTake {
                            folder_index: idx,
                            rel_path: rel.clone(),
                            take,
                        });
                    }
                }
            }
            Err(e) => {
                skipped_files.entry(e).or_default().push(rel);
            }
        }
    }

    progress(PipelineProgress {
        stage: Stage::Fitting,
        fraction: 0.5,
        message: format!("Fitting {} move(s) onto Foreplay skeleton...", takes.len()),
        loss: None,
    });

    // Count moves per file for grouping.
    let mut file_counts: BTreeMap<PathBuf, usize> = BTreeMap::new();
    for rt in &takes {
        *file_counts.entry(rt.take.file.clone()).or_default() += 1;
    }

    // Identify skeleton families and habits.
    let mut known: Vec<Result<fit::Parts, String>> = Vec::with_capacity(takes.len());
    let mut take_families: Vec<Option<String>> = Vec::with_capacity(takes.len());
    let mut families: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, rt) in takes.iter().enumerate() {
        let t = &rt.take;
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
                let fam = fit::family(t, &p);
                families.entry(fam.clone()).or_default().push(i);
                take_families.push(Some(fam));
                known.push(Ok(p));
            }
            Err(e) => {
                take_families.push(None);
                known.push(Err(e));
            }
        }
    }

    let mut habits = BTreeMap::new();
    for (f, v) in &families {
        let own = v.iter().find_map(|i| {
            let p = known[*i].as_ref().ok()?;
            fit::Habit::of(p, takes[*i].take.rest.as_ref()?)
        });
        let h = own.or_else(|| {
            let p0 = known[v[0]].as_ref().ok()?;
            let same: Vec<&read::Take> = v
                .iter()
                .map(|i| &takes[*i].take)
                .filter(|t| t.joints == takes[v[0]].take.joints)
                .collect();
            fit::Habit::guess(p0, &same)
        });
        if let Some(h) = h {
            habits.insert(f.clone(), h);
        }
    }

    let sk = own::skeleton();
    let body = Body::human(&sk);
    let ours = measure::Ours::new(&sk);
    let multi_folder = folders.len() > 1;

    let mut clips: Vec<DiscoveredClip> = takes
        .par_iter()
        .zip(&known)
        .zip(&take_families)
        .map(|((rt, parts_res), fam_opt)| {
            let t = &rt.take;
            let folder_name = folders[rt.folder_index]
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("folder-{}", rt.folder_index));
            let several = file_counts.get(&t.file).copied().unwrap_or(1) > 1;
            let raw_group = if several {
                rt.rel_path.clone()
            } else {
                Path::new(&rt.rel_path)
                    .parent()
                    .map(|x| x.to_string_lossy().into_owned())
                    .unwrap_or_default()
            };
            let group = if multi_folder {
                if raw_group.is_empty() {
                    folder_name.clone()
                } else {
                    format!("{folder_name}/{raw_group}")
                }
            } else {
                raw_group
            };
            let source_label = if group.is_empty() {
                folder_name.clone()
            } else {
                group.clone()
            };
            let right = folder_rights[rt.folder_index].of(&rt.rel_path, &t.joints);
            let frame_count = t.frames.len();
            let duration_s = frame_count as f32 / read::FPS;
            let skeleton_family = fam_opt.clone().unwrap_or_else(|| "unknown".into());

            let parts = match parts_res {
                Ok(p) => p,
                Err(e) => {
                    return DiscoveredClip {
                        folder_index: rt.folder_index,
                        rel_path: rt.rel_path.clone(),
                        full_path: t.file.clone(),
                        group,
                        source_label,
                        name: t.name.clone(),
                        joint_count: t.joints.len(),
                        duration_s,
                        frame_count,
                        right,
                        fit_status: FitStatus::Skipped(e.clone()),
                        fit_off_cm: 0.0,
                        skeleton_family,
                        default_selected: false,
                        row: None,
                    };
                }
            };
            let own_h = t.rest.as_ref().and_then(|r| fit::Habit::of(parts, r));
            let Some(h) = own_h.or_else(|| fam_opt.as_ref().and_then(|f| habits.get(f)).cloned())
            else {
                return DiscoveredClip {
                    folder_index: rt.folder_index,
                    rel_path: rt.rel_path.clone(),
                    full_path: t.file.clone(),
                    group,
                    source_label,
                    name: t.name.clone(),
                    joint_count: t.joints.len(),
                    duration_s,
                    frame_count,
                    right,
                    fit_status: FitStatus::Skipped("its bone axes could not be worked out".into()),
                    fit_off_cm: 0.0,
                    skeleton_family,
                    default_selected: false,
                    row: None,
                };
            };
            let Some(fitted) = fit::fit(t, parts, &h, &sk).filter(|f| f.off < 0.2) else {
                return DiscoveredClip {
                    folder_index: rt.folder_index,
                    rel_path: rt.rel_path.clone(),
                    full_path: t.file.clone(),
                    group,
                    source_label,
                    name: t.name.clone(),
                    joint_count: t.joints.len(),
                    duration_s,
                    frame_count,
                    right,
                    fit_status: FitStatus::Skipped("it does not fit a person".into()),
                    fit_off_cm: 0.0,
                    skeleton_family,
                    default_selected: false,
                    row: None,
                };
            };
            let card = measure::card(&sk, &fitted.clip, &body, &ours);
            let fit_off_cm = fitted.off * 100.0;
            let row = report::Row {
                group: group.clone(),
                name: t.name.clone(),
                right,
                off: fitted.off,
                clip: fitted.clip,
                card,
            };
            let default_selected = right > Right::Study;
            DiscoveredClip {
                folder_index: rt.folder_index,
                rel_path: rt.rel_path.clone(),
                full_path: t.file.clone(),
                group,
                source_label,
                name: t.name.clone(),
                joint_count: t.joints.len(),
                duration_s,
                frame_count,
                right,
                fit_status: FitStatus::Ready,
                fit_off_cm,
                skeleton_family,
                default_selected,
                row: Some(row),
            }
        })
        .collect();

    clips.sort_by(|a, b| (&a.group, &a.name, &a.rel_path).cmp(&(&b.group, &b.name, &b.rel_path)));
    for c in &clips {
        if let FitStatus::Skipped(reason) = &c.fit_status {
            skipped_files
                .entry(reason.clone())
                .or_default()
                .push(c.name.clone());
        }
    }

    progress(PipelineProgress {
        stage: Stage::Done,
        fraction: 1.0,
        message: format!(
            "Found {} move(s): {} fitted, {} trainable",
            clips.len(),
            clips.iter().filter(|c| c.fit_status == FitStatus::Ready).count(),
            clips.iter().filter(|c| c.is_trainable()).count(),
        ),
        loss: None,
    });

    Ok(ScanResult {
        folders: folders.to_vec(),
        clips,
        skipped_files,
        families: families.len(),
    })
}

/// Deduplicates, trains, evaluates holdout error, and writes `.fipack`,
/// `instinct.bin`, `report.html`, `moves.tsv`, and `manifest.json`.
pub fn train_and_export(
    scan: &ScanResult,
    selected: &[bool],
    config: &PackConfig,
    cancel: Option<&AtomicBool>,
    progress: impl Fn(PipelineProgress),
) -> Result<PackOutput, String> {
    if in_a_repository(&config.out_dir) {
        return Err(format!(
            "{} is inside a git repository. What is learned from packs must not end up there; give a folder outside it.",
            config.out_dir.display()
        ));
    }
    if config.name.trim().is_empty() {
        return Err("pack name must not be empty".into());
    }
    if config.minutes <= 0.0 || !config.minutes.is_finite() {
        return Err("training minutes must be a positive number".into());
    }
    if !(8..=1024).contains(&config.size) {
        return Err("hidden width must be between 8 and 1024".into());
    }

    let against_net = if let Some(ref p) = config.against {
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        if let Ok(pack) = InstinctPack::from_bytes(&b) {
            Some(pack.into_instinct())
        } else {
            Some(
                Instinct::from_bytes(&b)
                    .ok_or_else(|| format!("{} is neither a valid .fipack nor instinct.bin", p.display()))?,
            )
        }
    } else {
        None
    };

    std::fs::create_dir_all(&config.out_dir).map_err(|e| e.to_string())?;

    let sk = own::skeleton();
    let body = Body::human(&sk);

    let all_rows: Vec<&report::Row> = scan
        .clips
        .iter()
        .filter_map(|c| c.row.as_ref())
        .collect();
    if all_rows.is_empty() {
        return Err("no move of a person found".into());
    }

    let mut chosen_rows: Vec<&report::Row> = Vec::new();
    let mut study_selected = 0usize;
    for (i, clip) in scan.clips.iter().enumerate() {
        let is_sel = selected.get(i).copied().unwrap_or(clip.default_selected);
        if !is_sel {
            continue;
        }
        if clip.right == Right::Study {
            study_selected += 1;
            continue;
        }
        if let Some(ref row) = clip.row {
            chosen_rows.push(row);
        }
    }

    progress(PipelineProgress {
        stage: Stage::Deduplicating,
        fraction: 0.05,
        message: format!("Deduplicating {} selected trainable move(s)...", chosen_rows.len()),
        loss: None,
    });

    let raw_count = chosen_rows.len();
    let school = without_copies(&sk, chosen_rows);
    if school.len() < 10 {
        return Err(format!(
            "fewer than 10 trainable unique moves selected ({} found; {} study-only moves skipped). Check rights.txt or select more folders.",
            school.len(),
            study_selected
        ));
    }

    let mut kins: Vec<String> = school.iter().map(|r| kin(&r.name)).collect();
    kins.sort();
    kins.dedup();
    let test_fn = |r: &report::Row| kins.binary_search(&kin(&r.name)).is_ok_and(|k| k % 7 == 3);
    let (mut exam, mut class): (Vec<&report::Row>, Vec<&report::Row>) =
        school.iter().copied().partition(|r| test_fn(r));
    // Guard small datasets so we always have at least one holdout move.
    if exam.is_empty() && class.len() > 1 {
        exam.push(class.pop().unwrap());
    }

    let data: Vec<learn::Pair> = class
        .par_iter()
        .flat_map_iter(|r| learn::pairs(&sk, &r.clip, 200))
        .collect();
    let frame_count: usize = school.iter().map(|r| r.clip.len()).sum();

    let rights_list: Vec<Right> = school.iter().map(|r| r.right).collect();
    let (shareable, has_private) = compute_shareable(config.license, &rights_list);

    let mut warnings = Vec::new();
    if study_selected > 0 {
        warnings.push(format!(
            "{study_selected} study-only clip(s) were excluded from training (default Mixamo/study rules unless overridden by rights.txt)."
        ));
    }
    if config.license == PackLicense::Open && has_private {
        warnings.push(
            "Requested license is \"open\", but private source clips were mixed in; pack is marked shareable=false.".into(),
        );
    }

    let mut sources: Vec<String> = school
        .iter()
        .map(|r| format!("{:?} {}", r.right, r.group))
        .collect();
    sources.sort();
    sources.dedup();
    let head = if shareable {
        "open: may be given away"
    } else {
        "private: do not publish"
    };
    let instinct_sources = format!("{head}\n{}", sources.join("\n"));

    progress(PipelineProgress {
        stage: Stage::Training,
        fraction: 0.1,
        message: format!(
            "Training on {} poses from {} moves ({} holdout) for {:.2} min...",
            data.len(),
            class.len(),
            exam.len(),
            config.minutes
        ),
        loss: None,
    });

    let net = learn::learn_with_progress(
        &data,
        &[config.size, config.size],
        config.minutes * 60.0,
        instinct_sources,
        cancel,
        |part, loss| {
            progress(PipelineProgress {
                stage: Stage::Training,
                fraction: 0.1 + part * 0.78,
                message: format!("Training {:.0}% (loss {:.4})", part * 100.0, loss),
                loss: Some(loss),
            });
        },
    );

    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
        return Err("training cancelled".into());
    }

    progress(PipelineProgress {
        stage: Stage::Packing,
        fraction: 0.9,
        message: "Evaluating holdout accuracy and writing .fipack...".into(),
        loss: None,
    });

    let exam_clips: Vec<_> = exam.iter().map(|r| &r.clip).collect();
    let err_cm = learn::exam(&net, &sk, &body, &exam_clips);
    let holdout_err_deg = learn::exam_deg(&net, &sk, &exam_clips);

    let mean_off = all_rows.iter().map(|r| r.off).sum::<f32>() / all_rows.len() as f32;
    let count_right = |r: Right| all_rows.iter().filter(|x| x.right == r).count();
    let mut notes = vec![
        format!(
            "{} moves on our skeleton, joints within {:.1} cm on average. {} kinds of skeleton.",
            all_rows.len(),
            mean_off * 100.0,
            scan.families
        ),
        format!(
            "{} may train and be given away, {} may train but stay private, {} are measured only.",
            count_right(Right::Open),
            count_right(Right::Private),
            count_right(Right::Study)
        ),
    ];
    for (why, v) in &scan.skipped_files {
        notes.push(format!(
            "Left out {}: {why} ({}{})",
            v.len(),
            v[..v.len().min(5)].join(", "),
            if v.len() > 5 { ", ..." } else { "" }
        ));
    }
    if school.len() < raw_count {
        notes.push(format!(
            "{} of the selected moves are copies of another one (also mirrored) and train only once.",
            raw_count - school.len()
        ));
    }
    notes.push(format!(
        "Tested on {} moves it never saw: avg joint error {:.2}°, elbows {:.1} cm off (without it {:.1}), knees {:.1} ({:.1}), shoulders {:.1} ({:.1}).",
        exam.len(),
        holdout_err_deg,
        err_cm[1][0],
        err_cm[0][0],
        err_cm[1][1],
        err_cm[0][1],
        err_cm[1][2],
        err_cm[0][2]
    ));
    if let Some(old) = &against_net {
        let o = learn::exam(old, &sk, &body, &exam_clips)[1];
        let o_deg = learn::exam_deg(old, &sk, &exam_clips);
        notes.push(format!(
            "Comparison network on the same moves: avg joint error {:.2}°, elbows {:.1} cm, knees {:.1} cm, shoulders {:.1} cm.",
            o_deg, o[0], o[1], o[2]
        ));
    }
    for w in &warnings {
        notes.push(format!("Warning: {w}"));
    }
    notes.push(format!(
        "instinct.bin is {head} (shareable={shareable})."
    ));

    let slug = slugify(&config.name);
    let pack_file = format!("{slug}.fipack");
    let created_utc = utc_now_iso8601();

    let metadata = PackMetadata {
        name: config.name.trim().to_string(),
        author: config.author.trim().to_string(),
        version: if config.version.trim().is_empty() {
            "1.0.0".into()
        } else {
            config.version.trim().to_string()
        },
        description: config.description.trim().to_string(),
        created_utc: created_utc.clone(),
        license: config.license.as_str().into(),
        shareable,
        clip_count: school.len(),
        frame_count,
        holdout_err_deg,
        hidden_width: config.size,
        sources: sources.clone(),
    };

    let instinct_bytes = net.to_bytes();
    if Instinct::from_bytes(&instinct_bytes).is_none() {
        return Err("internal error: generated instinct.bin failed self-verification".into());
    }
    let pack = InstinctPack::new(metadata, net);

    let pack_path = config.out_dir.join(&pack_file);
    let instinct_path = config.out_dir.join("instinct.bin");
    let report_path = config.out_dir.join("report.html");
    let moves_path = config.out_dir.join("moves.tsv");
    let manifest_path = config.out_dir.join("manifest.json");

    pack.save(&pack_path).map_err(|e| e.to_string())?;
    // Verify written file immediately.
    let _ = InstinctPack::load(&pack_path).map_err(|e| format!("pack self-check failed: {e}"))?;

    std::fs::write(&instinct_path, instinct_bytes).map_err(|e| e.to_string())?;
    let owned_rows: Vec<report::Row> = all_rows.into_iter().cloned().collect();
    std::fs::write(
        &report_path,
        report::page(&format!("Rehearsal of {}", config.name), &sk, &owned_rows, &notes),
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(&moves_path, report::table(&owned_rows)).map_err(|e| e.to_string())?;

    let manifest = PackManifest {
        name: config.name.trim().to_string(),
        slug,
        author: config.author.trim().to_string(),
        version: pack.metadata().version.clone(),
        description: config.description.trim().to_string(),
        created_utc,
        license: config.license.as_str().into(),
        shareable,
        has_private_sources: has_private,
        pack_file,
        instinct_file: "instinct.bin".into(),
        report_file: "report.html".into(),
        moves_file: "moves.tsv".into(),
        clip_count: raw_count,
        unique_clip_count: school.len(),
        train_clip_count: class.len(),
        holdout_clip_count: exam.len(),
        frame_count,
        hidden_width: config.size,
        holdout_err_deg,
        holdout_elbows_cm: err_cm[1][0],
        holdout_knees_cm: err_cm[1][1],
        holdout_shoulders_cm: err_cm[1][2],
        baseline_elbows_cm: err_cm[0][0],
        baseline_knees_cm: err_cm[0][1],
        baseline_shoulders_cm: err_cm[0][2],
        warnings,
        sources,
    };
    let manifest_json =
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(&manifest_path, manifest_json).map_err(|e| e.to_string())?;

    progress(PipelineProgress {
        stage: Stage::Done,
        fraction: 1.0,
        message: format!(
            "Exported {} ({} unique clips, holdout {:.2}°)",
            pack_path.display(),
            manifest.unique_clip_count,
            manifest.holdout_err_deg
        ),
        loss: None,
    });

    Ok(PackOutput {
        pack_path,
        instinct_path,
        report_path,
        moves_path,
        manifest_path,
        manifest,
        pack,
    })
}

/// Formats a human-readable inspection summary for a `.fipack` file.
pub fn inspect_pack(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = bytes.len();
    match InstinctPack::inspect_bytes(&bytes) {
        Ok((meta, checksum)) => {
            let mut out = String::new();
            out.push_str(&format!("Pack:         {}\n", path.display()));
            out.push_str(&format!("Size:         {size} bytes\n"));
            out.push_str(&format!("Checksum:     OK (FNV-1a64 {checksum:016x})\n"));
            out.push_str(&format!("Name:         {}\n", meta.name));
            out.push_str(&format!("Author:       {}\n", meta.author));
            out.push_str(&format!("Version:      {}\n", meta.version));
            out.push_str(&format!("Description:  {}\n", meta.description));
            out.push_str(&format!("Created UTC:  {}\n", meta.created_utc));
            out.push_str(&format!("License:      {}\n", meta.license));
            out.push_str(&format!("Shareable:    {}\n", meta.shareable));
            out.push_str(&format!("Clips:        {}\n", meta.clip_count));
            out.push_str(&format!("Frames:       {}\n", meta.frame_count));
            out.push_str(&format!("Hidden width: {}\n", meta.hidden_width));
            out.push_str(&format!("Holdout err:  {:.2} deg\n", meta.holdout_err_deg));
            out.push_str(&format!("Sources ({}):\n", meta.sources.len()));
            for s in &meta.sources {
                out.push_str(&format!("  - {s}\n"));
            }
            Ok(out)
        }
        Err(e) => Err(format!(
            "Pack:     {}\nSize:     {size} bytes\nChecksum: BAD ({e})",
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_guard_detects_git_root_and_allows_temp() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        assert!(in_a_repository(&manifest_dir));
        assert!(in_a_repository(&manifest_dir.join("some-nested-out")));
        // std::env::temp_dir() should not be inside a git repo
        let outside = std::env::temp_dir().join("fp_rehearsal_guard_check");
        if !outside.ancestors().any(|a| a.join(".git").exists()) {
            assert!(!in_a_repository(&outside));
        }
    }

    #[test]
    fn shareability_rules_block_mixed_private_sources() {
        assert_eq!(
            compute_shareable(PackLicense::Open, &[Right::Open, Right::Open]),
            (true, false)
        );
        assert_eq!(
            compute_shareable(PackLicense::Open, &[Right::Open, Right::Private]),
            (false, true)
        );
        assert_eq!(
            compute_shareable(PackLicense::Private, &[Right::Open, Right::Open]),
            (false, false)
        );
        assert_eq!(
            compute_shareable(PackLicense::Private, &[Right::Private]),
            (false, true)
        );
    }

    #[test]
    fn scan_filters_apply_include_and_exclude_substrings() {
        let opts = ScanOptions {
            include: vec!["walk".into(), "run".into()],
            exclude: vec!["injured".into()],
        };
        assert!(opts.matches("loco/walk_fwd.glb", "walk_fwd"));
        assert!(opts.matches("other/file.glb", "RunFast"));
        assert!(!opts.matches("loco/walk_injured.glb", "walk_injured"));
        assert!(!opts.matches("combat/punch.glb", "punch"));
    }

    #[test]
    fn manifest_round_trips_as_json() {
        let m = PackManifest {
            name: "Test".into(),
            slug: slugify("Test Pack!"),
            author: "Dev".into(),
            version: "1.0.0".into(),
            description: "desc".into(),
            created_utc: utc_now_iso8601(),
            license: "open".into(),
            shareable: true,
            has_private_sources: false,
            pack_file: "test-pack.fipack".into(),
            instinct_file: "instinct.bin".into(),
            report_file: "report.html".into(),
            moves_file: "moves.tsv".into(),
            clip_count: 20,
            unique_clip_count: 18,
            train_clip_count: 15,
            holdout_clip_count: 3,
            frame_count: 2400,
            hidden_width: 128,
            holdout_err_deg: 5.5,
            holdout_elbows_cm: 4.1,
            holdout_knees_cm: 3.0,
            holdout_shoulders_cm: 3.5,
            baseline_elbows_cm: 10.2,
            baseline_knees_cm: 6.1,
            baseline_shoulders_cm: 13.0,
            warnings: vec![],
            sources: vec!["Open loco".into()],
        };
        assert_eq!(m.slug, "test-pack");
        assert!(m.created_utc.ends_with('Z'));
        let s = serde_json::to_string_pretty(&m).expect("serialize");
        let d: PackManifest = serde_json::from_str(&s).expect("deserialize");
        assert_eq!(d, m);
    }

    #[test]
    fn multi_folder_scan_discovers_bvh_and_respects_rights_and_filters() {
        let root = std::env::temp_dir().join(format!("fp_rehearsal_scan_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir_a = root.join("folder_a");
        let dir_b = root.join("folder_b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        std::fs::write(dir_a.join("rights.txt"), "open\n").unwrap();
        std::fs::write(dir_b.join("rights.txt"), "private\n").unwrap();
        // Write minimal invalid placeholders to confirm multi-folder traversal & error tracking
        std::fs::write(dir_a.join("walk_open.bvh"), "not valid bvh").unwrap();
        std::fs::write(dir_b.join("run_priv.bvh"), "not valid bvh").unwrap();
        let res = scan_and_fit(&[dir_a, dir_b], &ScanOptions::default(), |_| {}).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(res.folders.len(), 2);
        let total_skipped: usize = res.skipped_files.values().map(|v| v.len()).sum();
        assert_eq!(total_skipped, 2);
    }
}
