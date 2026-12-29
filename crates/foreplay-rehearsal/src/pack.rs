// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reusable multi-folder batch scan, fit, dedup, train, and multi-bus `.fipack`
//! export pipeline with strict OSC/MIDI-style [`RigClass`] isolation.
//!
//! Mixed folders (humans + anatomy + horses + spiders) are strictly partitioned
//! by `(RigClass, namespace, schema_hash)` — frames and weights are **never**
//! pooled across different rig classes.

use crate::rights::{Right, Rights};
use crate::{fit, learn, measure, read, report};
use foreplay_motion::comfort::Body;
use foreplay_motion::face_instinct::FaceInstinct;
use foreplay_motion::instinct::{IN, Instinct, OUT, TIPS, axes, bend};
use foreplay_motion::own;
use foreplay_motion::pack::{InstinctPack, PackBusInfo, PackLicense, PackMetadata};
use foreplay_motion::rig_instinct::{
    RigChannel, RigClass, RigInstinct, RigSchema, is_biped_anatomy_bone,
};
use foreplay_motion::skeleton::{Globals, Skeleton};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};

/// Rig discovery mode for scanning and training.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RigMode {
    /// Detect humanoid rigs (partitioning `BipedCore`, `BipedAnatomy`, and
    /// `BipedAux`) AND automatically partition every non-humanoid skeleton
    /// into its own isolated universal rig bus (`Quadruped`, `Arachnid`,
    /// `Avian`, `Custom(...)`).
    #[default]
    Auto,
    /// Only train humanoid rigs (`BipedCore` + isolated `BipedAnatomy`/`BipedAux`).
    Humanoid,
    /// Treat every skeleton as an arbitrary articulated rig partitioned by
    /// `(RigClass, namespace, schema_hash)`.
    Universal,
}

impl RigMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Humanoid => "humanoid",
            Self::Universal => "universal",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "humanoid" => Ok(Self::Humanoid),
            "universal" => Ok(Self::Universal),
            other => Err(format!(
                "invalid --rig mode \"{other}\" (expected auto, humanoid, or universal)"
            )),
        }
    }
}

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

/// A discovered clip from a scanned folder, tagged with its isolated rig bus.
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
    /// Extracted parent-relative trajectories for non-core bones on humanoid clips.
    pub aux_tracks: Vec<fit::AuxChannelClip>,
    /// Retained raw take for non-humanoid universal rig clips.
    pub universal_take: Option<read::Take>,
    /// Index into `ScanResult::universal_specs` isolating this clip to one exact rig bus.
    pub universal_group: Option<usize>,
    /// `true` when this clip belongs to a universal non-humanoid rig bus.
    pub is_universal: bool,
}

impl DiscoveredClip {
    #[must_use]
    pub fn is_trainable(&self) -> bool {
        self.fit_status == FitStatus::Ready
            && self.right > Right::Study
            && (self.row.is_some() || self.universal_take.is_some())
    }
}

/// Filters and rig routing options applied while scanning input folders.
#[derive(Clone, Debug, Default)]
pub struct ScanOptions {
    pub include: Vec<String>,
    pub exclude: Vec<String>,
    pub rig_mode: RigMode,
    /// Optional explicit bone names to force-include as auxiliary/anatomy channels.
    pub aux_bones: Vec<String>,
    /// Optional explicit end-effector tip bone names for universal rigs.
    pub tips: Vec<String>,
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

/// Result of scanning and partitioning one or more folders into isolated rig buses.
#[derive(Clone, Debug)]
pub struct ScanResult {
    pub folders: Vec<PathBuf>,
    pub clips: Vec<DiscoveredClip>,
    pub skipped_files: BTreeMap<String, Vec<String>>,
    pub families: usize,
    /// Summary rig mode: `"humanoid"`, `"humanoid+aux"`, `"universal"`, or `"multi-bus"`.
    pub rig_mode: String,
    /// Union of discovered animated non-core humanoid bone names (anatomy + aux).
    pub aux_channel_names: Vec<String>,
    /// Isolated universal rig bus specs (one per distinct non-humanoid skeleton signature).
    pub universal_specs: Vec<fit::UniversalSpec>,
    /// First universal spec (convenience accessor for single-universal-rig callers).
    pub universal_spec: Option<fit::UniversalSpec>,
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

/// Configuration for training and exporting a multi-bus `.fipack` bundle.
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
    pub rig_mode: RigMode,
    pub aux_bones: Vec<String>,
    pub tips: Vec<String>,
    /// Optional explicit ISO-8601 UTC timestamp for deterministic `.fipack`
    /// output. `None` uses [`utc_now_iso8601`].
    pub created_utc: Option<String>,
    /// Optional isolated facial-muscle controller (`FPFACE01`,
    /// `/rig/biped/face`) attached as `SECTION_FACE` in the exported `FPACK02`
    /// container.
    pub face_instinct: Option<FaceInstinct>,
    /// Optional deterministic RNG seed switching training to fixed-step
    /// sequential Adam (no wall-clock or parallel reduction jitter). `None`
    /// keeps the wall-clock `learn` trainer.
    pub seed: Option<u64>,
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
            rig_mode: RigMode::Auto,
            aux_bones: Vec::new(),
            tips: Vec::new(),
            created_utc: None,
            face_instinct: None,
            seed: None,
        }
    }
}

/// Per-bus summary serialized into `manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ManifestBusInfo {
    pub rig_class: String,
    pub namespace: String,
    pub schema_hash: String,
    pub root: String,
    pub tip_count: usize,
    pub channel_count: usize,
    pub holdout_err_deg: f32,
    pub tips: Vec<String>,
    pub channels: Vec<String>,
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
    #[serde(default)]
    pub rig_mode: String,
    #[serde(default)]
    pub aux_channel_count: usize,
    #[serde(default)]
    pub aux_holdout_err_deg: f32,
    #[serde(default)]
    pub aux_channels: Vec<String>,
    #[serde(default)]
    pub universal_tip_count: usize,
    #[serde(default)]
    pub universal_channel_count: usize,
    #[serde(default)]
    pub universal_holdout_err_deg: f32,
    #[serde(default)]
    pub universal_tips: Vec<String>,
    #[serde(default)]
    pub buses: Vec<ManifestBusInfo>,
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

/// The name without numbers and sides: takes of one move belong together.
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

/// Removes duplicate/mirrored copies of the same move, keeping the best fit.
pub fn without_copies<'a>(sk: &Skeleton, rows: Vec<&'a report::Row>) -> Vec<&'a report::Row> {
    let indexed: Vec<(usize, &'a report::Row)> = rows.iter().copied().enumerate().collect();
    let keep = without_copies_indexed(sk, indexed);
    keep.into_iter().map(|i| rows[i]).collect()
}

/// Same deduplication as [`without_copies`], returning caller indices.
pub fn without_copies_indexed<'a>(
    sk: &Skeleton,
    mut rows: Vec<(usize, &'a report::Row)>,
) -> Vec<usize> {
    const LOOKS: usize = 12;
    rows.sort_by(|a, b| a.1.off.total_cmp(&b.1.off));
    let looks: Vec<[Vec<[f32; IN]>; 2]> = rows
        .par_iter()
        .map(|(_, r)| learn::looks(sk, &r.clip, LOOKS))
        .collect();
    let seconds = |i: usize| rows[i].1.clip.len() as f32 / rows[i].1.clip.fps;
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
    kept.into_iter().map(|i| rows[i].0).collect()
}

fn skeleton_signature(t: &read::Take) -> String {
    format!(
        "{}|{}",
        t.joints.join("\x1f"),
        t.parents
            .iter()
            .map(|p| p.map_or("-".into(), |x| x.to_string()))
            .collect::<Vec<_>>()
            .join(",")
    )
}

/// Scans one or more folders and partitions clips strictly by rig class:
/// - humanoid clips -> `BipedCore` + separated `BipedAnatomy` / `BipedAux` buses
/// - non-humanoid clips -> one isolated universal bus per distinct skeleton topology
///   tagged with its auto-detected [`RigClass`] (`Quadruped`, `Arachnid`, `Avian`, `Custom`).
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

    if takes.is_empty() {
        let rig_mode = if opts.rig_mode == RigMode::Universal {
            "universal"
        } else {
            "humanoid"
        };
        progress(PipelineProgress {
            stage: Stage::Done,
            fraction: 1.0,
            message: "No animation clips found in folder".to_string(),
            loss: None,
        });
        return Ok(ScanResult {
            folders: folders.to_vec(),
            clips: Vec::new(),
            skipped_files,
            families: 0,
            rig_mode: rig_mode.to_string(),
            aux_channel_names: Vec::new(),
            universal_specs: Vec::new(),
            universal_spec: None,
        });
    }

    progress(PipelineProgress {
        stage: Stage::Fitting,
        fraction: 0.5,
        message: format!(
            "Partitioning {} move(s) by rig class...",
            takes.len()
        ),
        loss: None,
    });

    let mut file_counts: BTreeMap<PathBuf, usize> = BTreeMap::new();
    for rt in &takes {
        *file_counts.entry(rt.take.file.clone()).or_default() += 1;
    }
    let multi_folder = folders.len() > 1;
    let make_group = |rt: &ReadTake| -> (String, String) {
        let folder_name = folders[rt.folder_index]
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("folder-{}", rt.folder_index));
        let several = file_counts.get(&rt.take.file).copied().unwrap_or(1) > 1;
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
            folder_name
        } else {
            group.clone()
        };
        (group, source_label)
    };

    // Helper: discover one isolated universal bus per distinct skeleton topology.
    let partition_universal = |indices: &[usize],
                               skipped: &mut BTreeMap<String, Vec<String>>|
     -> (Vec<fit::UniversalSpec>, Vec<DiscoveredClip>) {
        let mut sig_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut out_clips = Vec::new();
        for &i in indices {
            let rt = &takes[i];
            let t = &rt.take;
            if t.joints.len() < 2 || t.frames.len() < 2 {
                let (group, source_label) = make_group(rt);
                let right = folder_rights[rt.folder_index].of(&rt.rel_path, &t.joints);
                let reason = "skeleton has fewer than 2 joints or frames".to_string();
                skipped.entry(reason.clone()).or_default().push(t.name.clone());
                out_clips.push(DiscoveredClip {
                    folder_index: rt.folder_index,
                    rel_path: rt.rel_path.clone(),
                    full_path: t.file.clone(),
                    group,
                    source_label,
                    name: t.name.clone(),
                    joint_count: t.joints.len(),
                    duration_s: t.frames.len() as f32 / read::FPS,
                    frame_count: t.frames.len(),
                    right,
                    fit_status: FitStatus::Skipped(reason),
                    fit_off_cm: 0.0,
                    skeleton_family: "unknown".into(),
                    default_selected: false,
                    row: None,
                    aux_tracks: Vec::new(),
                    universal_take: None,
                    universal_group: None,
                    is_universal: true,
                });
                continue;
            }
            sig_groups.entry(skeleton_signature(t)).or_default().push(i);
        }

        let mut specs = Vec::new();
        for (_sig, idxs) in sig_groups {
            let group_takes: Vec<&read::Take> = idxs.iter().map(|&i| &takes[i].take).collect();
            match fit::discover_universal_schema(&group_takes, &opts.tips) {
                Ok(spec) => {
                    let group_id = specs.len();
                    let fam = format!("{}", spec.schema.namespace);
                    for &i in &idxs {
                        let rt = &takes[i];
                        let t = &rt.take;
                        let (group, source_label) = make_group(rt);
                        let right = folder_rights[rt.folder_index].of(&rt.rel_path, &t.joints);
                        out_clips.push(DiscoveredClip {
                            folder_index: rt.folder_index,
                            rel_path: rt.rel_path.clone(),
                            full_path: t.file.clone(),
                            group,
                            source_label,
                            name: t.name.clone(),
                            joint_count: t.joints.len(),
                            duration_s: t.frames.len() as f32 / read::FPS,
                            frame_count: t.frames.len(),
                            right,
                            fit_status: FitStatus::Ready,
                            fit_off_cm: 0.0,
                            skeleton_family: fam.clone(),
                            default_selected: right > Right::Study,
                            row: None,
                            aux_tracks: Vec::new(),
                            universal_take: Some(t.clone()),
                            universal_group: Some(group_id),
                            is_universal: true,
                        });
                    }
                    specs.push(spec);
                }
                Err(reason) => {
                    for &i in &idxs {
                        let rt = &takes[i];
                        let t = &rt.take;
                        let (group, source_label) = make_group(rt);
                        let right = folder_rights[rt.folder_index].of(&rt.rel_path, &t.joints);
                        skipped.entry(reason.clone()).or_default().push(t.name.clone());
                        out_clips.push(DiscoveredClip {
                            folder_index: rt.folder_index,
                            rel_path: rt.rel_path.clone(),
                            full_path: t.file.clone(),
                            group,
                            source_label,
                            name: t.name.clone(),
                            joint_count: t.joints.len(),
                            duration_s: t.frames.len() as f32 / read::FPS,
                            frame_count: t.frames.len(),
                            right,
                            fit_status: FitStatus::Skipped(reason.clone()),
                            fit_off_cm: 0.0,
                            skeleton_family: "unknown".into(),
                            default_selected: false,
                            row: None,
                            aux_tracks: Vec::new(),
                            universal_take: None,
                            universal_group: None,
                            is_universal: true,
                        });
                    }
                }
            }
        }
        (specs, out_clips)
    };

    if opts.rig_mode == RigMode::Universal {
        let all_idx: Vec<usize> = (0..takes.len()).collect();
        let (universal_specs, mut clips) = partition_universal(&all_idx, &mut skipped_files);
        clips.sort_by(|a, b| (&a.group, &a.name, &a.rel_path).cmp(&(&b.group, &b.name, &b.rel_path)));
        let families = universal_specs.len();
        let ready = clips.iter().filter(|c| c.fit_status == FitStatus::Ready).count();
        let trainable = clips.iter().filter(|c| c.is_trainable()).count();
        let rig_mode = if universal_specs.len() > 1 {
            "multi-bus".to_string()
        } else {
            "universal".to_string()
        };
        let universal_spec = universal_specs.first().cloned();
        progress(PipelineProgress {
            stage: Stage::Done,
            fraction: 1.0,
            message: format!(
                "Universal scan: {} bus(es), {} ready, {} trainable",
                universal_specs.len(),
                ready,
                trainable
            ),
            loss: None,
        });
        return Ok(ScanResult {
            folders: folders.to_vec(),
            clips,
            skipped_files,
            families,
            rig_mode,
            aux_channel_names: Vec::new(),
            universal_specs,
            universal_spec,
        });
    }

    // Attempt humanoid mapping first.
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
    let force_aux = &opts.aux_bones;

    let mut clips: Vec<DiscoveredClip> = Vec::new();
    let mut non_humanoid_indices: Vec<usize> = Vec::new();

    let humanoid_results: Vec<Option<DiscoveredClip>> = takes
        .par_iter()
        .zip(&known)
        .zip(&take_families)
        .map(|((rt, parts_res), fam_opt)| {
            let t = &rt.take;
            let (group, source_label) = make_group(rt);
            let right = folder_rights[rt.folder_index].of(&rt.rel_path, &t.joints);
            let frame_count = t.frames.len();
            let duration_s = frame_count as f32 / read::FPS;
            let skeleton_family = fam_opt.clone().unwrap_or_else(|| "unknown".into());

            let parts = match parts_res {
                Ok(p) => p,
                Err(e) => {
                    if opts.rig_mode == RigMode::Auto {
                        // Defer to universal rig bus partitioning so mixed folders work seamlessly!
                        return None;
                    }
                    return Some(DiscoveredClip {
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
                        aux_tracks: Vec::new(),
                        universal_take: None,
                        universal_group: None,
                        is_universal: false,
                    });
                }
            };
            let own_h = t.rest.as_ref().and_then(|r| fit::Habit::of(parts, r));
            let Some(h) = own_h.or_else(|| fam_opt.as_ref().and_then(|f| habits.get(f)).cloned())
            else {
                return Some(DiscoveredClip {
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
                    aux_tracks: Vec::new(),
                    universal_take: None,
                    universal_group: None,
                    is_universal: false,
                });
            };
            let Some(fitted) = fit::fit(t, parts, &h, &sk).filter(|f| f.off < 0.2) else {
                return Some(DiscoveredClip {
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
                    aux_tracks: Vec::new(),
                    universal_take: None,
                    universal_group: None,
                    is_universal: false,
                });
            };
            let aux_tracks = fit::extract_aux_tracks(t, parts, fitted.scale, force_aux);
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
            Some(DiscoveredClip {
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
                aux_tracks,
                universal_take: None,
                universal_group: None,
                is_universal: false,
            })
        })
        .collect();

    for (i, item) in humanoid_results.into_iter().enumerate() {
        match item {
            Some(dc) => clips.push(dc),
            None => non_humanoid_indices.push(i),
        }
    }

    // Strictly partition any non-humanoid clips into isolated universal buses!
    let (universal_specs, univ_clips) = if !non_humanoid_indices.is_empty() {
        partition_universal(&non_humanoid_indices, &mut skipped_files)
    } else {
        (Vec::new(), Vec::new())
    };
    clips.extend(univ_clips);

    clips.sort_by(|a, b| (&a.group, &a.name, &a.rel_path).cmp(&(&b.group, &b.name, &b.rel_path)));
    for c in &clips {
        if !c.is_universal {
            if let FitStatus::Skipped(reason) = &c.fit_status {
                skipped_files
                    .entry(reason.clone())
                    .or_default()
                    .push(c.name.clone());
            }
        }
    }

    let humanoid_ready = clips
        .iter()
        .filter(|c| !c.is_universal && c.fit_status == FitStatus::Ready)
        .count();
    let aux_schemas = discover_aux_schemas(&clips, &opts.aux_bones);
    let aux_channel_names: Vec<String> = aux_schemas
        .iter()
        .flat_map(|s| s.channels.iter().map(|c| c.name.clone()))
        .collect();
    let total_buses = aux_schemas.len() + universal_specs.len();
    let rig_mode = if humanoid_ready > 0 && !universal_specs.is_empty() {
        "multi-bus".to_string()
    } else if humanoid_ready == 0 && universal_specs.len() > 1 {
        "multi-bus".to_string()
    } else if humanoid_ready == 0 && universal_specs.len() == 1 {
        "universal".to_string()
    } else if !aux_schemas.is_empty() {
        if aux_schemas.len() > 1 {
            "multi-bus".to_string()
        } else {
            "humanoid+aux".to_string()
        }
    } else {
        "humanoid".to_string()
    };
    let universal_spec = universal_specs.first().cloned();
    let fam_count = families.len() + universal_specs.len();

    progress(PipelineProgress {
        stage: Stage::Done,
        fraction: 1.0,
        message: format!(
            "Found {} move(s): {} fitted ({} humanoid, {} universal bus(es), {} aux/anatomy bone(s), mode={})",
            clips.len(),
            clips.iter().filter(|c| c.fit_status == FitStatus::Ready).count(),
            humanoid_ready,
            universal_specs.len(),
            aux_channel_names.len(),
            rig_mode
        ),
        loss: None,
    });
    let _ = total_buses;

    Ok(ScanResult {
        folders: folders.to_vec(),
        clips,
        skipped_files,
        families: fam_count,
        rig_mode,
        aux_channel_names,
        universal_specs,
        universal_spec,
    })
}

/// Returns `true` if `name` is a standard facial rig bone that belongs in
/// [`RigClass::BipedFace`] (`/rig/biped/face`) rather than `BipedAux` or
/// `BipedAnatomy`. Core body bones (`head`, `neck`) and anatomy bones
/// (`butt_cheek`, `glute`, `vulva`, `labia`, etc.) always return `false`.
#[must_use]
pub fn is_biped_face_bone(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if n.contains("nasolabial") || n.contains("eyeball") {
        return true;
    }
    const ANATOMY_EXCLUSIONS: &[&str] = &[
        "butt_cheek", "butt", "glute", "vulva", "labia", "clit", "vagina", "anus",
        "rectum", "pelvic", "perine", "penis", "shaft", "glans", "testis", "testicle",
        "scrot", "dick", "cock", "breast", "boob", "nipple", "areola", "pubic",
        "pectoral", "groin", "jiggle", "ball_", "balls",
    ];
    if ANATOMY_EXCLUSIONS.iter().any(|tok| n.contains(tok)) {
        return false;
    }
    if foreplay_motion::rig_instinct::is_biped_face_bone(name) {
        return true;
    }
    const FACE_SUBSTRINGS: &[&str] = &[
        "eyebrow", "eyelid", "upperlid", "lowerlid", "nose", "nostril",
        "orbicularis", "jawbone", "cheekbone", "nasolabial", "zygomatic",
        "frontalis", "corrugator", "mentalis", "tongue", "mouth", "cheek",
        "brow", "chin", "jaw", "lip",
    ];
    if FACE_SUBSTRINGS.iter().any(|tok| n.contains(tok)) {
        return true;
    }
    has_ascii_word_token(name, &["lid", "lids", "eye", "eyes"])
}

fn has_ascii_word_token(name: &str, targets: &[&str]) -> bool {
    let bytes = name.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            if i > start {
                let prev = bytes[i - 1];
                let cur = bytes[i];
                let next_lower = bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase);
                if (prev.is_ascii_lowercase() && cur.is_ascii_uppercase())
                    || (prev.is_ascii_uppercase() && cur.is_ascii_uppercase() && next_lower)
                {
                    break;
                }
            }
            i += 1;
        }
        let tok = &bytes[start..i];
        if targets
            .iter()
            .any(|t| tok.eq_ignore_ascii_case(t.as_bytes()))
        {
            return true;
        }
    }
    false
}

/// Escapes text for safe interpolation into HTML content and quoted attributes.
#[must_use]
pub fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn render_universal_report_html(
    name: &str,
    author: &str,
    clip_paths: &[&str],
    notes: &[String],
) -> String {
    let esc_name = html_escape(name);
    let author_html = if author.trim().is_empty() {
        String::new()
    } else {
        format!("<p>Author: {}</p>", html_escape(author.trim()))
    };
    let notes_html = notes
        .iter()
        .map(|n| format!("<li>{}</li>", html_escape(n)))
        .collect::<Vec<_>>()
        .join("");
    let clips_html = if clip_paths.is_empty() {
        String::new()
    } else {
        let items = clip_paths
            .iter()
            .map(|p| format!("<li>{}</li>", html_escape(p)))
            .collect::<Vec<_>>()
            .join("");
        format!("<h2>Clips</h2><ul>{items}</ul>")
    };
    format!(
        "<!doctype html><html><meta charset=utf-8><title>{esc_name}</title><body><h1>{esc_name}</h1>{author_html}<ul>{notes_html}</ul>{clips_html}</body></html>"
    )
}

/// Strictly partitions animated non-core humanoid bones into separate isolated
/// schemas: [`RigClass::BipedFace`] (`/rig/biped/face`),
/// [`RigClass::BipedAnatomy`] (`/rig/biped/anatomy`), and
/// [`RigClass::BipedAux`] (`/rig/biped/aux`).
fn discover_aux_schemas(clips: &[DiscoveredClip], force_bones: &[String]) -> Vec<RigSchema> {
    struct Agg {
        name: String,
        parent: String,
        rest_pos: foreplay_motion::Vec3,
        rest_rot: foreplay_motion::Quat,
        max_rot_deg: f32,
        max_pos_m: f32,
        forced: bool,
    }
    let forced_lc: HashSet<String> = force_bones
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut map: BTreeMap<String, Agg> = BTreeMap::new();
    for clip in clips {
        if clip.fit_status != FitStatus::Ready || clip.is_universal {
            continue;
        }
        for tr in &clip.aux_tracks {
            if tr.local_rot.is_empty() {
                continue;
            }
            let key = tr.name.to_ascii_lowercase();
            let forced = forced_lc.contains(&key);
            let r0_rot = tr.local_rot[0];
            let r0_pos = tr.local_pos[0];
            let mut max_rot = 0.0f32;
            let mut max_pos = 0.0f32;
            for (lp, lr) in tr.local_pos.iter().zip(&tr.local_rot) {
                max_rot = max_rot.max(lr.angle_between(r0_rot).to_degrees());
                max_pos = max_pos.max(lp.distance(r0_pos));
            }
            let entry = map.entry(key).or_insert_with(|| Agg {
                name: tr.name.clone(),
                parent: tr.parent.clone(),
                rest_pos: tr.rest_local_pos,
                rest_rot: tr.rest_local_rot,
                max_rot_deg: 0.0,
                max_pos_m: 0.0,
                forced,
            });
            entry.max_rot_deg = entry.max_rot_deg.max(max_rot);
            entry.max_pos_m = entry.max_pos_m.max(max_pos);
            entry.forced |= forced;
        }
    }

    let mut face_channels = Vec::new();
    let mut anatomy_channels = Vec::new();
    let mut aux_channels = Vec::new();
    for a in map.into_values() {
        if !(a.forced
            || a.max_rot_deg >= fit::AUX_ROT_VAR_DEG
            || a.max_pos_m >= fit::AUX_POS_VAR_M)
        {
            continue;
        }
        let predict_pos = a.max_pos_m >= fit::AUX_POS_VAR_M;
        if is_biped_face_bone(&a.name) {
            face_channels.push(RigChannel::new(
                &RigClass::BipedFace,
                a.name,
                a.parent,
                predict_pos,
                a.rest_pos.to_array(),
                a.rest_rot.to_array(),
            ));
        } else if is_biped_anatomy_bone(&a.name) {
            anatomy_channels.push(RigChannel::new(
                &RigClass::BipedAnatomy,
                a.name,
                a.parent,
                predict_pos,
                a.rest_pos.to_array(),
                a.rest_rot.to_array(),
            ));
        } else {
            aux_channels.push(RigChannel::new(
                &RigClass::BipedAux,
                a.name,
                a.parent,
                predict_pos,
                a.rest_pos.to_array(),
                a.rest_rot.to_array(),
            ));
        }
    }

    let tips: Vec<String> = TIPS.iter().map(|s| (*s).to_string()).collect();
    let mut schemas = Vec::new();
    if !face_channels.is_empty() {
        let s = RigSchema::new(
            RigClass::BipedFace,
            "Hips".into(),
            0.84,
            tips.clone(),
            face_channels,
        );
        if s.is_valid() {
            schemas.push(s);
        }
    }
    if !anatomy_channels.is_empty() {
        let s = RigSchema::new(
            RigClass::BipedAnatomy,
            "Hips".into(),
            0.84,
            tips.clone(),
            anatomy_channels,
        );
        if s.is_valid() {
            schemas.push(s);
        }
    }
    if !aux_channels.is_empty() {
        let s = RigSchema::new(RigClass::BipedAux, "Hips".into(), 0.84, tips, aux_channels);
        if s.is_valid() {
            schemas.push(s);
        }
    }
    schemas
}

fn build_aux_pairs(
    sk: &Skeleton,
    schema: &RigSchema,
    clips: &[&DiscoveredClip],
    most_per_clip: usize,
) -> Vec<learn::RigPair> {
    let tip_ids = TIPS.map(|n| sk.find(&[n]).unwrap());
    let offsets = schema.channel_offsets();
    let out_dim = schema.output_dim();
    let mut name_to_ch: BTreeMap<String, usize> = BTreeMap::new();
    for (ci, ch) in schema.channels.iter().enumerate() {
        name_to_ch.insert(ch.name.to_ascii_lowercase(), ci);
    }
    clips
        .par_iter()
        .flat_map_iter(|dc| {
            let Some(ref row) = dc.row else {
                return Vec::new();
            };
            let clip = &row.clip;
            let frame_count = clip.len();
            if frame_count == 0 {
                return Vec::new();
            }
            let mut present: Vec<(usize, &fit::AuxChannelClip)> = Vec::new();
            for tr in &dc.aux_tracks {
                if tr.local_rot.len() != frame_count || tr.local_pos.len() != frame_count {
                    continue;
                }
                if let Some(&ci) = name_to_ch.get(&tr.name.to_ascii_lowercase()) {
                    present.push((ci, tr));
                }
            }
            if present.is_empty() {
                return Vec::new();
            }
            let step = frame_count.div_ceil(most_per_clip).max(1);
            let mut g = Globals::default();
            let mut out = Vec::new();
            for i in (0..frame_count).step_by(step) {
                sk.fk(clip.root[i], &clip.rot[i], &mut g);
                let tip_pos = tip_ids.map(|t| g.pos[t]);
                let x = schema.encode_query((g.pos[0], g.rot[0]), &tip_pos);
                let mut y = vec![0.0f32; out_dim];
                let mut mask = vec![false; schema.channels.len()];
                for &(ci, tr) in &present {
                    let ch = &schema.channels[ci];
                    let off = offsets[ci];
                    y[off..off + 6].copy_from_slice(&axes(tr.local_rot[i]));
                    if ch.predict_pos {
                        let d = (tr.local_pos[i] - ch.rest_pos()) / schema.scale_m.max(1e-5);
                        y[off + 6..off + 9].copy_from_slice(&d.to_array());
                    }
                    mask[ci] = true;
                }
                out.push(learn::RigPair { x, y, mask });
            }
            out
        })
        .collect()
}

fn build_universal_pairs(
    spec: &fit::UniversalSpec,
    takes: &[&read::Take],
    most_per_clip: usize,
) -> Vec<learn::RigPair> {
    let schema = &spec.schema;
    let offsets = schema.channel_offsets();
    let out_dim = schema.output_dim();
    let mask_all = vec![true; schema.channels.len()];
    takes
        .par_iter()
        .flat_map_iter(|t| {
            let frame_count = t.frames.len();
            if frame_count == 0 {
                return Vec::new();
            }
            let step = frame_count.div_ceil(most_per_clip).max(1);
            let mut out = Vec::new();
            let mut tips_pos = Vec::with_capacity(spec.tip_indices.len());
            for i in (0..frame_count).step_by(step) {
                let f = &t.frames[i];
                tips_pos.clear();
                for &ti in &spec.tip_indices {
                    tips_pos.push(f.pos[ti]);
                }
                let root = (f.pos[spec.root_idx], f.rot[spec.root_idx]);
                let x = schema.encode_query(root, &tips_pos);
                let mut y = vec![0.0f32; out_dim];
                for (ci, &ji) in spec.channel_indices.iter().enumerate() {
                    let ch = &schema.channels[ci];
                    let off = offsets[ci];
                    let (lp, lr) = fit::local_transform(f, &t.parents, ji, 1.0);
                    y[off..off + 6].copy_from_slice(&axes(lr));
                    if ch.predict_pos {
                        let d = (lp - ch.rest_pos()) / schema.scale_m.max(1e-5);
                        y[off + 6..off + 9].copy_from_slice(&d.to_array());
                    }
                }
                out.push(learn::RigPair {
                    x,
                    y,
                    mask: mask_all.clone(),
                });
            }
            out
        })
        .collect()
}

struct DetDice(u64);
impl DetDice {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn det_steps(seconds: f32) -> usize {
    (seconds * 20.0).round().clamp(1.0, 20_000.0) as usize
}

fn det_adam_update(
    w: &mut [f32],
    g: &[f32],
    m1: &mut [f32],
    m2: &mut [f32],
    denom: f32,
    rate: f32,
    c1: f32,
    c2: f32,
    keep: f32,
) {
    for i in 0..w.len() {
        let gi = g[i] / denom;
        m1[i] = 0.9 * m1[i] + 0.1 * gi;
        m2[i] = 0.999 * m2[i] + 0.001 * gi * gi;
        w[i] -= rate * (m1[i] / c1 / ((m2[i] / c2).sqrt() + 1e-8) + keep * w[i]);
    }
}

fn det_learn_core(
    data: &[learn::Pair],
    linked: &[bool],
    hidden: &[usize],
    seconds: f32,
    seed: u64,
    sources: String,
    cancel: Option<&AtomicBool>,
    on_progress: impl Fn(f32, f32),
) -> Instinct {
    let mut d = DetDice::new(seed);
    let n = data.len().max(1) as f32;
    let (mut mean, mut scale) = ([0.0f32; IN], [0.0f32; IN]);
    if !data.is_empty() {
        for p in data {
            for i in 0..IN {
                mean[i] += p.x[i] / n;
            }
        }
        for p in data {
            for i in 0..IN {
                scale[i] += (p.x[i] - mean[i]).powi(2) / n;
            }
        }
        for s in &mut scale {
            *s = 1.0 / s.sqrt().max(0.05);
        }
    } else {
        scale.fill(1.0);
    }
    let sizes: Vec<usize> = [IN].iter().chain(hidden).chain(&[OUT]).copied().collect();
    let mut layers: Vec<(Vec<f32>, Vec<f32>)> = sizes
        .windows(2)
        .map(|s| {
            let k = (3.0 / s[0].max(1) as f32).sqrt();
            (
                (0..s[0] * s[1]).map(|_| (d.next() * 2.0 - 1.0) * k).collect(),
                vec![0.0; s[1]],
            )
        })
        .collect();
    let end = layers.len() - 1;
    layers[end].0.iter_mut().for_each(|w| *w *= 0.1);
    for p in data {
        for i in 0..OUT {
            layers[end].1[i] += p.y[i] / n;
        }
    }
    let mut net = Instinct {
        mean,
        scale,
        sizes,
        layers,
        sources,
    };
    if data.is_empty() {
        return net;
    }
    let zero = |net: &Instinct| {
        net.layers
            .iter()
            .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
            .collect::<Vec<_>>()
    };
    let (mut m1, mut m2) = (zero(&net), zero(&net));
    let batch_size = data.len().min(64).max(1);
    let steps = det_steps(seconds);
    let mut last_loss = 0.0f32;
    for step in 1..=steps {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        let mut g = zero(&net);
        let mut loss = 0.0f32;
        for slot in 0..batch_size {
            let idx = (d.next() * n) as usize % data.len();
            loss += learn::sample(&net, data, linked, idx, slot, &mut g);
        }
        let part = (step - 1) as f32 / steps as f32;
        let rate = 2e-3 * (0.5 + 0.5 * (part * std::f32::consts::PI).cos()) + 1e-5;
        let (c1, c2) = (
            1.0 - 0.9f32.powi(step as i32),
            1.0 - 0.999f32.powi(step as i32),
        );
        let denom = batch_size as f32;
        for l in 0..net.layers.len() {
            det_adam_update(&mut net.layers[l].0, &g[l].0, &mut m1[l].0, &mut m2[l].0, denom, rate, c1, c2, 1e-3);
            det_adam_update(&mut net.layers[l].1, &g[l].1, &mut m1[l].1, &mut m2[l].1, denom, rate, c1, c2, 0.0);
        }
        last_loss = loss / denom;
        if step == steps || step % 10 == 0 {
            on_progress(step as f32 / steps as f32, last_loss);
        }
    }
    on_progress(1.0, last_loss);
    net
}

fn det_learn_rig(
    schema: RigSchema,
    data: &[learn::RigPair],
    hidden: &[usize],
    seconds: f32,
    seed: u64,
    sources: String,
    cancel: Option<&AtomicBool>,
    on_progress: impl Fn(f32, f32),
) -> RigInstinct {
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    let offsets = schema.channel_offsets();
    let mut d = DetDice::new(seed);
    let n = data.len().max(1) as f32;
    let mut mean = vec![0.0f32; in_dim];
    let mut scale = vec![0.0f32; in_dim];
    if !data.is_empty() {
        for p in data {
            for i in 0..in_dim {
                mean[i] += p.x[i] / n;
            }
        }
        for p in data {
            for i in 0..in_dim {
                scale[i] += (p.x[i] - mean[i]).powi(2) / n;
            }
        }
        for s in &mut scale {
            *s = 1.0 / s.sqrt().max(0.05);
        }
    } else {
        scale.fill(1.0);
    }
    let sizes: Vec<usize> = [in_dim]
        .iter()
        .chain(hidden)
        .chain(&[out_dim])
        .copied()
        .collect();
    let mut layers: Vec<(Vec<f32>, Vec<f32>)> = sizes
        .windows(2)
        .map(|s| {
            let k = (3.0 / s[0].max(1) as f32).sqrt();
            (
                (0..s[0] * s[1]).map(|_| (d.next() * 2.0 - 1.0) * k).collect(),
                vec![0.0; s[1]],
            )
        })
        .collect();
    let end = layers.len() - 1;
    layers[end].0.iter_mut().for_each(|w| *w *= 0.1);
    let mut sum_y = vec![0.0f32; out_dim];
    let mut cnt_y = vec![0usize; out_dim];
    for p in data {
        for (ci, ch) in schema.channels.iter().enumerate() {
            if !p.mask.get(ci).copied().unwrap_or(false) {
                continue;
            }
            let off = offsets[ci];
            for k in 0..ch.output_width() {
                sum_y[off + k] += p.y[off + k];
                cnt_y[off + k] += 1;
            }
        }
    }
    for i in 0..out_dim {
        if cnt_y[i] > 0 {
            layers[end].1[i] = sum_y[i] / cnt_y[i] as f32;
        }
    }
    let mut net = RigInstinct {
        schema,
        mean,
        scale,
        sizes,
        layers,
        sources,
    };
    if data.is_empty() {
        return net;
    }
    let zero = |net: &RigInstinct| {
        net.layers
            .iter()
            .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
            .collect::<Vec<_>>()
    };
    let (mut m1, mut m2) = (zero(&net), zero(&net));
    let batch_size = data.len().min(64).max(1);
    let steps = det_steps(seconds);
    let mut last_loss = 0.0f32;
    for step in 1..=steps {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        let mut g = zero(&net);
        let mut loss = 0.0f32;
        for _ in 0..batch_size {
            let idx = (d.next() * n) as usize % data.len();
            let p = &data[idx];
            let mut v: Vec<Vec<f32>> = vec![
                (0..in_dim)
                    .map(|i| (p.x[i] - net.mean[i]) * net.scale[i])
                    .collect(),
            ];
            let mut slope: Vec<Vec<f32>> = Vec::with_capacity(net.layers.len());
            let last = net.layers.len() - 1;
            for (l, (w, b)) in net.layers.iter().enumerate() {
                let x = &v[l];
                let (mut o, mut s) = (Vec::with_capacity(b.len()), Vec::with_capacity(b.len()));
                for (row, bias) in w.chunks_exact(x.len()).zip(b) {
                    let z = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + bias;
                    let (y, dy) = if l == last { (z, 1.0) } else { bend(z) };
                    o.push(y);
                    s.push(dy);
                }
                v.push(o);
                slope.push(s);
            }
            let mut active_dims = 0usize;
            for (ci, ch) in net.schema.channels.iter().enumerate() {
                if p.mask.get(ci).copied().unwrap_or(false) {
                    active_dims += ch.output_width();
                }
            }
            if active_dims == 0 {
                continue;
            }
            let inv_n = 1.0 / active_dims as f32;
            let mut e = vec![0.0f32; out_dim];
            for (ci, ch) in net.schema.channels.iter().enumerate() {
                if !p.mask.get(ci).copied().unwrap_or(false) {
                    continue;
                }
                let off = offsets[ci];
                for k in 0..ch.output_width() {
                    let i = off + k;
                    let diff = v[last + 1][i] - p.y[i];
                    let w = if k < 6 { 1.0 } else { 1.5 };
                    loss += w * diff * diff * inv_n;
                    e[i] = 2.0 * w * diff * inv_n;
                }
            }
            for l in (0..=last).rev() {
                let x = &v[l];
                let (w, _) = &net.layers[l];
                let mut next = vec![0.0; x.len()];
                for (r, s) in slope[l].iter().enumerate() {
                    let dy = e[r] * s;
                    if dy == 0.0 {
                        continue;
                    }
                    g[l].1[r] += dy;
                    let row = &w[r * x.len()..(r + 1) * x.len()];
                    let grow = &mut g[l].0[r * x.len()..(r + 1) * x.len()];
                    for i in 0..x.len() {
                        grow[i] += dy * x[i];
                        next[i] += dy * row[i];
                    }
                }
                e = next;
            }
        }
        let part = (step - 1) as f32 / steps as f32;
        let rate = 2e-3 * (0.5 + 0.5 * (part * std::f32::consts::PI).cos()) + 1e-5;
        let (c1, c2) = (
            1.0 - 0.9f32.powi(step as i32),
            1.0 - 0.999f32.powi(step as i32),
        );
        let denom = batch_size as f32;
        for l in 0..net.layers.len() {
            det_adam_update(&mut net.layers[l].0, &g[l].0, &mut m1[l].0, &mut m2[l].0, denom, rate, c1, c2, 1e-3);
            det_adam_update(&mut net.layers[l].1, &g[l].1, &mut m1[l].1, &mut m2[l].1, denom, rate, c1, c2, 0.0);
        }
        last_loss = loss / denom;
        if step == steps || step % 10 == 0 {
            on_progress(step as f32 / steps as f32, last_loss);
        }
    }
    on_progress(1.0, last_loss);
    net
}

fn det_exam_rig_deg(net: &RigInstinct, data: &[learn::RigPair]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let offsets = net.schema.channel_offsets();
    let mut err_sum = 0.0f32;
    let mut count = 0usize;
    for p in data {
        let pred = net.answer(&p.x);
        for (ci, _) in net.schema.channels.iter().enumerate() {
            if !p.mask.get(ci).copied().unwrap_or(false) {
                continue;
            }
            let off = offsets[ci];
            let q_pred = foreplay_motion::instinct::turn(&pred[off..off + 6]);
            let q_real = foreplay_motion::instinct::turn(&p.y[off..off + 6]);
            err_sum += q_pred.angle_between(q_real).to_degrees();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        err_sum / count as f32
    }
}

/// Clip disposition for the local audit. Universal buses with one family
/// split sampled pairs, so no member is a clean clip-level holdout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Split {
    Excluded,
    Study,
    Skipped,
    Duplicate,
    Train,
    Holdout,
    PairSplit,
}

/// Preserve the original training order and fallback, with exactly one
/// source of truth for both fitting and reporting.
fn clip_splits<'a>(names: impl Iterator<Item = &'a str>, universal: bool) -> Vec<Split> {
    let families: Vec<_> = names.map(kin).collect();
    let mut kins: Vec<_> = families.iter().collect();
    kins.sort();
    kins.dedup();
    if universal && kins.len() < 2 {
        return vec![Split::PairSplit; families.len()];
    }
    let mut splits: Vec<_> = families.iter().map(|name| {
        if kins.binary_search(&name).is_ok_and(|k| k % 7 == 3) {
            Split::Holdout
        } else {
            Split::Train
        }
    }).collect();
    if splits.len() > 1 && !splits.contains(&Split::Holdout) {
        *splits.last_mut().unwrap() = Split::Holdout;
    }
    splits
}

fn write_splits(dir: &Path, clips: &[DiscoveredClip], splits: &[Split], pack: &[u8]) -> Result<(), String> {
    assert_eq!(clips.len(), splits.len());
    let rows: Vec<_> = clips.iter().zip(splits).map(|(c, split)| {
        serde_json::json!({
            "folder_index": c.folder_index,
            "relative_path": c.rel_path,
            "move": c.name,
            "family": kin(&c.name),
            "frames": c.frame_count,
            "right": format!("{:?}", c.right),
            "universal_group": c.universal_group,
            "split": split,
        })
    }).collect();
    let receipt = serde_json::json!({
        "version": 1,
        "pack_fnv1a64": format!("{:016x}", foreplay_motion::pack::fnv1a_64(pack)),
        "clips": rows,
    });
    std::fs::write(dir.join("splits.json"), receipt.to_string()).map_err(|e| e.to_string())
}

fn train_universal_bus(
    spec: &fit::UniversalSpec,
    clips: &[&DiscoveredClip],
    splits: &[Split],
    seconds: f32,
    hidden_width: usize,
    sources_str: String,
    seed: Option<u64>,
    cancel: Option<&AtomicBool>,
    progress: &impl Fn(PipelineProgress),
    base_frac: f32,
    span_frac: f32,
) -> Result<(RigInstinct, f32, usize, usize), String> {
    let (train_pairs, exam_pairs, train_clips_n, exam_clips_n) = if !splits.contains(&Split::PairSplit) {
        let (train_clips, exam_clips): (Vec<_>, Vec<_>) = clips.iter().zip(splits)
            .partition::<Vec<_>, _>(|(_, split)| **split == Split::Train);
        let train_takes: Vec<&read::Take> = train_clips
            .iter()
            .filter_map(|(c, _)| c.universal_take.as_ref())
            .collect();
        let exam_takes: Vec<&read::Take> = exam_clips
            .iter()
            .filter_map(|(c, _)| c.universal_take.as_ref())
            .collect();
        (
            build_universal_pairs(spec, &train_takes, 200),
            build_universal_pairs(spec, &exam_takes, 120),
            train_clips.len(),
            exam_clips.len(),
        )
    } else {
        let all_takes: Vec<&read::Take> = clips
            .iter()
            .filter_map(|c| c.universal_take.as_ref())
            .collect();
        let all_pairs = build_universal_pairs(spec, &all_takes, 400);
        let mut train = Vec::new();
        let mut exam = Vec::new();
        for (idx, p) in all_pairs.into_iter().enumerate() {
            if idx % 7 == 3 {
                exam.push(p);
            } else {
                train.push(p);
            }
        }
        (train, exam, clips.len(), clips.len())
    };

    let ns = spec.schema.namespace.clone();
    let on_prog = |part: f32, loss: f32| {
        progress(PipelineProgress {
            stage: Stage::Training,
            fraction: base_frac + part * span_frac,
            message: format!("Training bus {ns} {:.0}% (loss {:.4})", part * 100.0, loss),
            loss: Some(loss),
        });
    };
    let net = if let Some(s) = seed {
        det_learn_rig(
            spec.schema.clone(),
            &train_pairs,
            &[hidden_width, hidden_width],
            seconds,
            s,
            sources_str,
            cancel,
            on_prog,
        )
    } else {
        learn::learn_rig_with_progress(
            spec.schema.clone(),
            &train_pairs,
            &[hidden_width, hidden_width],
            seconds,
            sources_str,
            cancel,
            on_prog,
        )
    };
    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
        return Err("training cancelled".into());
    }
    let err_deg = if seed.is_some() {
        det_exam_rig_deg(&net, &exam_pairs)
    } else {
        learn::exam_rig_deg(&net, &exam_pairs)
    };
    if RigInstinct::from_bytes(&net.to_bytes()).is_none() {
        return Err(format!(
            "internal error: bus {ns} FPINST02 payload failed self-verification"
        ));
    }
    Ok((net, err_deg, train_clips_n, exam_clips_n))
}

/// Strictly partitions selected clips by `(RigClass, namespace, schema_hash)`,
/// trains each bus completely independently (zero shared weights!), and writes
/// a verified multi-bus `FPACK02` `.fipack` bundle.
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
            Some(
                pack.into_instinct()
                    .ok_or_else(|| format!("{} has no core humanoid Instinct section", p.display()))?,
            )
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

    // Partition selected trainable clips strictly by class/bus.
    let mut chosen_humanoid: Vec<(usize, &DiscoveredClip, &report::Row)> = Vec::new();
    let mut splits = vec![Split::Excluded; scan.clips.len()];
    let mut chosen_univ_by_group: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut all_selected_rights: Vec<Right> = Vec::new();
    let mut all_sources: Vec<String> = Vec::new();
    let mut study_selected = 0usize;

    for (i, clip) in scan.clips.iter().enumerate() {
        let is_sel = selected.get(i).copied().unwrap_or(clip.default_selected);
        if clip.right == Right::Study {
            splits[i] = Split::Study;
        } else if !clip.is_trainable() {
            splits[i] = Split::Skipped;
        }
        if !is_sel {
            continue;
        }
        if clip.right == Right::Study {
            study_selected += 1;
            continue;
        }
        if clip.is_universal {
            if let (Some(gid), Some(_)) = (clip.universal_group, clip.universal_take.as_ref()) {
                chosen_univ_by_group.entry(gid).or_default().push(i);
                all_selected_rights.push(clip.right);
                all_sources.push(format!("{:?} {}", clip.right, clip.group));
            }
        } else if let Some(ref row) = clip.row {
            splits[i] = Split::Duplicate; // Retained rows are assigned after deduplication.
            chosen_humanoid.push((i, clip, row));
            all_selected_rights.push(clip.right);
            all_sources.push(format!("{:?} {}", clip.right, clip.group));
        }
    }

    if chosen_humanoid.is_empty() && chosen_univ_by_group.is_empty() {
        return Err(format!(
            "no trainable clips selected ({study_selected} study-only moves skipped)"
        ));
    }

    progress(PipelineProgress {
        stage: Stage::Deduplicating,
        fraction: 0.05,
        message: format!(
            "Deduplicating {} humanoid move(s) and preparing {} universal bus(es)...",
            chosen_humanoid.len(),
            chosen_univ_by_group.len()
        ),
        loss: None,
    });

    // Deduplicate humanoid clips (keeping aux tracks aligned).
    let mut school_indices = Vec::new();
    let (school_clips, school): (Vec<&DiscoveredClip>, Vec<&report::Row>) =
        if !chosen_humanoid.is_empty() {
            let indexed_rows: Vec<(usize, &report::Row)> = chosen_humanoid
                .iter()
                .enumerate()
                .map(|(pos, (_, _, r))| (pos, *r))
                .collect();
            let kept = without_copies_indexed(&sk, indexed_rows);
            school_indices.extend(kept.iter().map(|&p| chosen_humanoid[p].0));
            let s_clips: Vec<&DiscoveredClip> = kept.iter().map(|&p| chosen_humanoid[p].1).collect();
            let s_rows: Vec<&report::Row> = kept.iter().map(|&p| chosen_humanoid[p].2).collect();
            (s_clips, s_rows)
        } else {
            (Vec::new(), Vec::new())
        };

    // Only enforce the 10-clip minimum for humanoid-only packs.
    if chosen_univ_by_group.is_empty() && school.len() < 10 {
        return Err(format!(
            "fewer than 10 trainable unique humanoid moves selected ({} found; {} study-only moves skipped). Check rights.txt or select more folders.",
            school.len(),
            study_selected
        ));
    }

    let (shareable, has_private) = compute_shareable(config.license, &all_selected_rights);
    let mut warnings = Vec::new();
    if study_selected > 0 {
        warnings.push(format!(
            "{study_selected} study-only clip(s) were excluded from training."
        ));
    }
    if config.license == PackLicense::Open && has_private {
        warnings.push(
            "Requested license is \"open\", but private source clips were mixed in; pack is marked shareable=false.".into(),
        );
    }

    all_sources.sort();
    all_sources.dedup();
    let head = if shareable {
        "open: may be given away"
    } else {
        "private: do not publish"
    };
    let instinct_sources = format!("{head}\n{}", all_sources.join("\n"));

    // Split humanoid train/holdout and discover separated BipedAnatomy / BipedAux schemas.
    let train_humanoid = !school.is_empty();
    let mut exam_rows: Vec<&report::Row> = Vec::new();
    let mut class_rows: Vec<&report::Row> = Vec::new();
    let mut exam_dcs: Vec<&DiscoveredClip> = Vec::new();
    let mut class_dcs: Vec<&DiscoveredClip> = Vec::new();
    let aux_schemas: Vec<RigSchema> = if train_humanoid {
        let assignments = clip_splits(school.iter().map(|r| r.name.as_str()), false);
        for (k, split) in assignments.into_iter().enumerate() {
            splits[school_indices[k]] = split;
            if split == Split::Holdout {
                exam_rows.push(school[k]);
                exam_dcs.push(school_clips[k]);
            } else {
                class_rows.push(school[k]);
                class_dcs.push(school_clips[k]);
            }
        }
        let owned: Vec<DiscoveredClip> = school_clips
            .iter()
            .filter(|dc| !dc.aux_tracks.is_empty())
            .map(|dc| (*dc).clone())
            .collect();
        discover_aux_schemas(&owned, &config.aux_bones)
    } else {
        Vec::new()
    };

    // Allocate training time budget across isolated buses.
    let total_secs = config.minutes * 60.0;
    let rig_bus_count = aux_schemas.len() + chosen_univ_by_group.len();
    let (core_secs, per_bus_secs) = match (train_humanoid, rig_bus_count) {
        (true, 0) => (total_secs, 0.0),
        (true, k) => (total_secs * 0.55, (total_secs * 0.45) / k as f32),
        (false, k) => (0.0, total_secs / k.max(1) as f32),
    };

    let mut total_train_clips = 0usize;
    let mut total_holdout_clips = 0usize;
    let mut total_frames: usize = school.iter().map(|r| r.clip.len()).sum();
    for cs in chosen_univ_by_group.values() {
        total_frames += cs.iter().map(|&i| scan.clips[i].frame_count).sum::<usize>();
    }
    let raw_count = chosen_humanoid.len()
        + chosen_univ_by_group
            .values()
            .map(Vec::len)
            .sum::<usize>();
    let unique_count = school.len()
        + chosen_univ_by_group
            .values()
            .map(Vec::len)
            .sum::<usize>();

    let mut core_net: Option<Instinct> = None;
    let mut holdout_err_deg = 0.0f32;
    let mut err_cm = [[0.0f32; 3]; 2];
    let mut trained_buses: Vec<RigInstinct> = Vec::new();
    let mut bus_infos: Vec<PackBusInfo> = Vec::new();
    let mut manifest_buses: Vec<ManifestBusInfo> = Vec::new();

    // 1. Train isolated `/rig/biped/core` (`FPINST01`).
    let mut progress_cursor = 0.1f32;
    if train_humanoid {
        let (data, linked): (Vec<_>, Vec<_>) = class_rows
            .par_iter()
            .flat_map_iter(|r| learn::sequence(&sk, &r.clip, 200))
            .unzip();
        let span = if rig_bus_count == 0 { 0.78 } else { 0.35 };
        progress(PipelineProgress {
            stage: Stage::Training,
            fraction: progress_cursor,
            message: format!(
                "Training /rig/biped/core on {} poses from {} moves...",
                data.len(),
                class_rows.len()
            ),
            loss: None,
        });
        let core_prog = |part: f32, loss: f32| {
            progress(PipelineProgress {
                stage: Stage::Training,
                fraction: progress_cursor + part * span,
                message: format!("Training /rig/biped/core {:.0}% (loss {:.4})", part * 100.0, loss),
                loss: Some(loss),
            });
        };
        let net = if let Some(seed) = config.seed {
            det_learn_core(
                &data,
                &linked,
                &[config.size, config.size],
                core_secs,
                seed,
                instinct_sources.clone(),
                cancel,
                core_prog,
            )
        } else {
            learn::learn_sequence(
                &data,
                &linked,
                &[config.size, config.size],
                core_secs,
                instinct_sources.clone(),
                cancel,
                core_prog,
            )
        };
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err("training cancelled".into());
        }
        let exam_clips: Vec<_> = exam_rows.iter().map(|r| &r.clip).collect();
        err_cm = learn::exam(&net, &sk, &body, &exam_clips);
        holdout_err_deg = learn::exam_deg(&net, &sk, &exam_clips);
        if Instinct::from_bytes(&net.to_bytes()).is_none() {
            return Err("internal error: generated FPINST01 core failed self-verification".into());
        }
        total_train_clips += class_rows.len();
        total_holdout_clips += exam_rows.len();
        core_net = Some(net);
        progress_cursor += span;
    }

    let remaining_span = (0.88 - progress_cursor).max(0.05);
    let bus_span = if rig_bus_count > 0 {
        remaining_span / rig_bus_count as f32
    } else {
        0.0
    };

    let mut bus_seed_idx = 1u64;
    // 2. Train each separated humanoid extra bus (`/rig/biped/face`, `/rig/biped/anatomy`, `/rig/biped/aux`).
    let mut aux_channel_accum = Vec::new();
    let mut aux_err_accum = 0.0f32;
    let mut aux_bus_count = 0usize;
    for schema in aux_schemas {
        let aux_train = build_aux_pairs(&sk, &schema, &class_dcs, 200);
        let aux_exam = build_aux_pairs(&sk, &schema, &exam_dcs, 120);
        let ns = schema.namespace.clone();
        let aux_hidden = config.size.min(128).max(32);
        let bus_seed = config
            .seed
            .map(|s| s ^ bus_seed_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        bus_seed_idx += 1;
        let bus_prog = |part: f32, loss: f32| {
            progress(PipelineProgress {
                stage: Stage::Training,
                fraction: progress_cursor + part * bus_span,
                message: format!("Training bus {ns} {:.0}% (loss {:.4})", part * 100.0, loss),
                loss: Some(loss),
            });
        };
        let net = if let Some(s) = bus_seed {
            det_learn_rig(
                schema.clone(),
                &aux_train,
                &[aux_hidden, aux_hidden],
                per_bus_secs,
                s,
                instinct_sources.clone(),
                cancel,
                bus_prog,
            )
        } else {
            learn::learn_rig_with_progress(
                schema.clone(),
                &aux_train,
                &[aux_hidden, aux_hidden],
                per_bus_secs,
                instinct_sources.clone(),
                cancel,
                bus_prog,
            )
        };
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err("training cancelled".into());
        }
        let err_deg = if bus_seed.is_some() {
            det_exam_rig_deg(&net, &aux_exam)
        } else {
            learn::exam_rig_deg(&net, &aux_exam)
        };
        if RigInstinct::from_bytes(&net.to_bytes()).is_none() {
            return Err(format!("internal error: bus {ns} failed self-verification"));
        }
        let hash = net.schema_hash();
        let ch_names: Vec<String> = net.schema.channels.iter().map(|c| c.name.clone()).collect();
        aux_channel_accum.extend(ch_names.clone());
        aux_err_accum += err_deg;
        aux_bus_count += 1;
        bus_infos.push(PackBusInfo {
            rig_class: net.rig_class().as_label(),
            namespace: net.namespace().to_string(),
            schema_hash: hash,
            root: net.schema.root.clone(),
            tip_count: net.schema.tips.len(),
            channel_count: ch_names.len(),
            holdout_err_deg: err_deg,
            tips: net.schema.tips.clone(),
            channels: ch_names.clone(),
        });
        manifest_buses.push(ManifestBusInfo {
            rig_class: net.rig_class().as_label(),
            namespace: net.namespace().to_string(),
            schema_hash: format!("{hash:016x}"),
            root: net.schema.root.clone(),
            tip_count: net.schema.tips.len(),
            channel_count: ch_names.len(),
            holdout_err_deg: err_deg,
            tips: net.schema.tips.clone(),
            channels: ch_names,
        });
        trained_buses.push(net);
        progress_cursor += bus_span;
    }

    // 3. Train each isolated non-humanoid universal bus (`/rig/quadruped`, `/rig/arachnid`, ...).
    let mut first_univ_tip_count = 0usize;
    let mut first_univ_ch_count = 0usize;
    let mut first_univ_err = 0.0f32;
    let mut first_univ_tips: Vec<String> = Vec::new();
    for (gid, indices) in chosen_univ_by_group {
        let u_clips: Vec<_> = indices.iter().map(|&i| &scan.clips[i]).collect();
        let assignments = clip_splits(u_clips.iter().map(|c| c.name.as_str()), true);
        for (&i, &split) in indices.iter().zip(&assignments) {
            splits[i] = split;
        }
        let spec = &scan.universal_specs[gid];
        let bus_seed = config
            .seed
            .map(|s| s ^ bus_seed_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        bus_seed_idx += 1;
        let (net, err_deg, tr_n, ex_n) = train_universal_bus(
            spec,
            &u_clips,
            &assignments,
            per_bus_secs,
            config.size,
            instinct_sources.clone(),
            bus_seed,
            cancel,
            &progress,
            progress_cursor,
            bus_span,
        )?;
        total_train_clips += tr_n;
        total_holdout_clips += ex_n;
        let hash = net.schema_hash();
        let ch_names: Vec<String> = net.schema.channels.iter().map(|c| c.name.clone()).collect();
        if first_univ_ch_count == 0 {
            first_univ_tip_count = net.schema.tips.len();
            first_univ_ch_count = ch_names.len();
            first_univ_err = err_deg;
            first_univ_tips = net.schema.tips.clone();
        }
        if core_net.is_none() && trained_buses.is_empty() {
            holdout_err_deg = err_deg;
        }
        bus_infos.push(PackBusInfo {
            rig_class: net.rig_class().as_label(),
            namespace: net.namespace().to_string(),
            schema_hash: hash,
            root: net.schema.root.clone(),
            tip_count: net.schema.tips.len(),
            channel_count: ch_names.len(),
            holdout_err_deg: err_deg,
            tips: net.schema.tips.clone(),
            channels: ch_names.clone(),
        });
        manifest_buses.push(ManifestBusInfo {
            rig_class: net.rig_class().as_label(),
            namespace: net.namespace().to_string(),
            schema_hash: format!("{hash:016x}"),
            root: net.schema.root.clone(),
            tip_count: net.schema.tips.len(),
            channel_count: ch_names.len(),
            holdout_err_deg: err_deg,
            tips: net.schema.tips.clone(),
            channels: ch_names,
        });
        trained_buses.push(net);
        progress_cursor += bus_span;
    }

    let aux_holdout_err_deg = if aux_bus_count > 0 {
        aux_err_accum / aux_bus_count as f32
    } else {
        0.0
    };
    let rig_mode = match (core_net.is_some(), trained_buses.len(), config.face_instinct.is_some()) {
        (true, 0, false) => "humanoid".to_string(),
        (true, 0, true) => "humanoid+face".to_string(),
        (true, 1, false)
            if matches!(
                trained_buses[0].rig_class(),
                RigClass::BipedAnatomy | RigClass::BipedAux | RigClass::BipedFace
            ) =>
        {
            "humanoid+aux".to_string()
        }
        (false, 1, false) => "universal".to_string(),
        _ => "multi-bus".to_string(),
    };

    progress(PipelineProgress {
        stage: Stage::Packing,
        fraction: 0.9,
        message: format!(
            "Packing {} isolated bus(es) into .fipack...",
            trained_buses.len()
                + usize::from(core_net.is_some())
                + usize::from(config.face_instinct.is_some())
        ),
        loss: None,
    });

    let slug = slugify(&config.name);
    let pack_file = format!("{slug}.fipack");
    let created_utc = config
        .created_utc
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(utc_now_iso8601);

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
        clip_count: unique_count,
        frame_count: total_frames,
        holdout_err_deg,
        hidden_width: config.size,
        sources: all_sources.clone(),
        rig_mode: rig_mode.clone(),
        aux_channel_count: aux_channel_accum.len(),
        aux_holdout_err_deg,
        aux_channels: aux_channel_accum.clone(),
        universal_tip_count: first_univ_tip_count,
        universal_channel_count: first_univ_ch_count,
        universal_holdout_err_deg: first_univ_err,
        universal_tips: first_univ_tips.clone(),
        buses: bus_infos,
    };

    let instinct_bytes = if let Some(ref c) = core_net {
        c.to_bytes()
    } else {
        trained_buses[0].to_bytes()
    };
    let mut pack = InstinctPack::new_multi_bus(metadata, core_net, trained_buses);
    if let Some(face) = config.face_instinct.clone() {
        pack = pack.with_face(face);
    }

    let pack_path = config.out_dir.join(&pack_file);
    let instinct_path = config.out_dir.join("instinct.bin");
    let report_path = config.out_dir.join("report.html");
    let moves_path = config.out_dir.join("moves.tsv");
    let manifest_path = config.out_dir.join("manifest.json");

    pack.save(&pack_path).map_err(|e| e.to_string())?;
    let _ = InstinctPack::load(&pack_path).map_err(|e| format!("pack self-check failed: {e}"))?;
    std::fs::write(&instinct_path, instinct_bytes).map_err(|e| e.to_string())?;

    let all_rows: Vec<report::Row> = scan
        .clips
        .iter()
        .filter_map(|c| c.row.clone())
        .collect();
    let mut notes = vec![format!(
        "Pack rig mode: {} ({} isolated FPINST02 bus(es)).",
        rig_mode,
        manifest_buses.len()
    )];
    if !all_rows.is_empty() {
        let exam_clips: Vec<_> = exam_rows.iter().map(|r| &r.clip).collect();
        notes.push(format!(
            "Humanoid /rig/biped/core: avg {:.2}°, elbows {:.1} cm (baseline {:.1}), knees {:.1} ({:.1}), shoulders {:.1} ({:.1}).",
            holdout_err_deg, err_cm[1][0], err_cm[0][0], err_cm[1][1], err_cm[0][1], err_cm[1][2], err_cm[0][2]
        ));
        if let Some(old) = &against_net {
            let o = learn::exam(old, &sk, &body, &exam_clips)[1];
            let o_deg = learn::exam_deg(old, &sk, &exam_clips);
            notes.push(format!(
                "Comparison network: avg {:.2}°, elbows {:.1} cm, knees {:.1} cm, shoulders {:.1} cm.",
                o_deg, o[0], o[1], o[2]
            ));
        }
    }
    for b in &manifest_buses {
        notes.push(format!(
            "Bus {} (class={}, schema={}, root={}): {} tips, {} channels, holdout {:.2}°.",
            b.namespace, b.rig_class, b.schema_hash, b.root, b.tip_count, b.channel_count, b.holdout_err_deg
        ));
    }
    for w in &warnings {
        notes.push(format!("Warning: {w}"));
    }

    if !all_rows.is_empty() {
        std::fs::write(
            &report_path,
            report::page(&format!("Rehearsal of {}", config.name), &sk, &all_rows, &notes),
        )
        .map_err(|e| e.to_string())?;
        std::fs::write(&moves_path, report::table(&all_rows)).map_err(|e| e.to_string())?;
    } else {
        let mut tsv = String::from("group\tname\tright\tframes\tduration_s\tjoints\tbus\n");
        for c in &scan.clips {
            tsv.push_str(&format!(
                "{}\t{}\t{:?}\t{}\t{:.2}\t{}\t{}\n",
                c.group, c.name, c.right, c.frame_count, c.duration_s, c.joint_count, c.skeleton_family
            ));
        }
        std::fs::write(&moves_path, tsv).map_err(|e| e.to_string())?;
        let clip_paths: Vec<&str> = scan.clips.iter().map(|c| c.rel_path.as_str()).collect();
        let html = render_universal_report_html(&config.name, &config.author, &clip_paths, &notes);
        std::fs::write(&report_path, html).map_err(|e| e.to_string())?;
    }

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
        unique_clip_count: unique_count,
        train_clip_count: total_train_clips,
        holdout_clip_count: total_holdout_clips,
        frame_count: total_frames,
        hidden_width: config.size,
        holdout_err_deg,
        holdout_elbows_cm: err_cm[1][0],
        holdout_knees_cm: err_cm[1][1],
        holdout_shoulders_cm: err_cm[1][2],
        baseline_elbows_cm: err_cm[0][0],
        baseline_knees_cm: err_cm[0][1],
        baseline_shoulders_cm: err_cm[0][2],
        rig_mode,
        aux_channel_count: aux_channel_accum.len(),
        aux_holdout_err_deg,
        aux_channels: aux_channel_accum,
        universal_tip_count: first_univ_tip_count,
        universal_channel_count: first_univ_ch_count,
        universal_holdout_err_deg: first_univ_err,
        universal_tips: first_univ_tips,
        buses: manifest_buses,
        warnings,
        sources: all_sources,
    };
    write_splits(&config.out_dir, &scan.clips, &splits, &pack.to_bytes())?;
    let manifest_json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(&manifest_path, manifest_json).map_err(|e| e.to_string())?;

    progress(PipelineProgress {
        stage: Stage::Done,
        fraction: 1.0,
        message: format!(
            "Exported {} ({}, {} bus(es), {} frames)",
            pack_path.display(),
            manifest.rig_mode,
            manifest.buses.len() + usize::from(pack.core().is_some()),
            manifest.frame_count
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

/// Formats a human-readable inspection summary for a `.fipack` (`FPACK01` or `FPACK02`).
pub fn inspect_pack(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = bytes.len();
    let format_tag = if bytes.starts_with(b"FPACK01") {
        "FPACK01"
    } else if bytes.starts_with(b"FPACK02") {
        "FPACK02"
    } else {
        "unknown"
    };
    match InstinctPack::inspect_bytes(&bytes) {
        Ok((meta, checksum)) => {
            let mut out = String::new();
            out.push_str(&format!("Pack:         {}\n", path.display()));
            out.push_str(&format!("Format:       {format_tag}\n"));
            out.push_str(&format!("Size:         {size} bytes\n"));
            out.push_str(&format!("Checksum:     OK (FNV-1a64 {checksum:016x})\n"));
            out.push_str(&format!("Rig mode:     {}\n", meta.rig_summary()));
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
            if !meta.buses.is_empty() {
                out.push_str(&format!("Buses ({}):\n", meta.buses.len()));
                for b in &meta.buses {
                    out.push_str(&format!(
                        "  - {} [class={}, schema={:016x}, root={}, tips={}, channels={}, err={:.2} deg]\n",
                        b.namespace,
                        b.rig_class,
                        b.schema_hash,
                        b.root,
                        b.tip_count,
                        b.channel_count,
                        b.holdout_err_deg
                    ));
                    out.push_str(&format!("      channels: {}\n", b.channels.join(", ")));
                    out.push_str(&format!("      tips:     {}\n", b.tips.join(", ")));
                }
            } else if meta.aux_channel_count > 0 {
                out.push_str(&format!(
                    "Aux err:      {:.2} deg ({} channels)\n",
                    meta.aux_holdout_err_deg, meta.aux_channel_count
                ));
                out.push_str(&format!("Aux channels: {}\n", meta.aux_channels.join(", ")));
            } else if meta.universal_channel_count > 0 {
                out.push_str(&format!(
                    "Univ err:     {:.2} deg ({} tips, {} channels)\n",
                    meta.universal_holdout_err_deg,
                    meta.universal_tip_count,
                    meta.universal_channel_count
                ));
                out.push_str(&format!("Univ tips:    {}\n", meta.universal_tips.join(", ")));
            }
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

    /// Same initial weights and samples, changing only the temporal term.
    #[test]
    fn temporal_holdout_on_unseen_run_speed() {
        use foreplay_motion::own::{self, Style};
        let sk = own::skeleton();
        let style = Style::default();
        let (rows, links): (Vec<_>, Vec<_>) = [
            own::walk(&style), own::run(&style, 2.8), own::run(&style, 4.5),
        ].iter().flat_map(|c| learn::sequence(&sk, c, 200)).unzip();
        let exam = learn::pairs(&sk, &own::run(&style, 3.6), 200);
        let errors = |linked: &[bool]| {
            let net = det_learn_core(&rows, linked, &[24], 6.0, 17, String::new(), None, |_, _| {});
            let residuals: Vec<Vec<_>> = exam.iter().map(|p| {
                net.answer(&p.x).iter().zip(p.y).map(|(a, b)| a - b).collect()
            }).collect();
            let mut pose = 0.0;
            let mut delta = 0.0;
            for pair in residuals.windows(3) {
                for (now, prev) in pair[2].iter().zip(&pair[0]) {
                    pose += now * now;
                    delta += (now - prev).powi(2);
                }
            }
            let n = ((exam.len() - 2) * OUT) as f32;
            (pose / n, delta / n)
        };
        let plain = errors(&[]);
        let paired = errors(&links);
        println!("holdout (pose MSE, change MSE) independent {plain:?}, paired {paired:?}");
        assert!(paired.0 <= plain.0 * 1.05 && paired.1 < plain.1);
    }

    #[test]
    fn clip_split_uses_families_and_records_fallbacks() {
        use Split::*;
        assert_eq!(clip_splits(["a", "b", "c", "d_left", "d_right"].into_iter(), false),
            [Train, Train, Train, Holdout, Holdout]);
        assert_eq!(clip_splits(["a", "b"].into_iter(), true), [Train, Holdout]);
        assert_eq!(clip_splits(["a1", "a2"].into_iter(), true), [PairSplit, PairSplit]);
        assert_eq!(clip_splits(["a1", "a2"].into_iter(), false), [Train, Holdout]);
    }

    #[test]
    fn repo_guard_detects_git_root_and_allows_temp() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        assert!(in_a_repository(&manifest_dir));
        assert!(in_a_repository(&manifest_dir.join("some-nested-out")));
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
    }

    #[test]
    fn scan_filters_apply_include_and_exclude_substrings() {
        let opts = ScanOptions {
            include: vec!["walk".into(), "run".into()],
            exclude: vec!["injured".into()],
            ..ScanOptions::default()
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
            rig_mode: "multi-bus".into(),
            aux_channel_count: 2,
            aux_holdout_err_deg: 3.1,
            aux_channels: vec!["Vulva".into(), "Breast.L".into()],
            universal_tip_count: 6,
            universal_channel_count: 8,
            universal_holdout_err_deg: 2.8,
            universal_tips: vec!["FL_Hoof".into()],
            buses: vec![ManifestBusInfo {
                rig_class: "biped_anatomy".into(),
                namespace: "/rig/biped/anatomy".into(),
                schema_hash: "0123456789abcdef".into(),
                root: "Hips".into(),
                tip_count: 5,
                channel_count: 2,
                holdout_err_deg: 3.1,
                tips: vec!["LeftHand".into()],
                channels: vec!["Vulva".into(), "Breast.L".into()],
            }],
            warnings: vec![],
            sources: vec!["Open loco".into()],
        };
        assert_eq!(m.slug, "test-pack");
        let s = serde_json::to_string_pretty(&m).expect("serialize");
        let d: PackManifest = serde_json::from_str(&s).expect("deserialize");
        assert_eq!(d, m);
    }

    fn make_aux_track(name: &str, parent: &str, frames: usize, amp_rad: f32) -> fit::AuxChannelClip {
        let local_rot = (0..frames)
            .map(|i| {
                let phase = i as f32 / frames.max(1) as f32 * std::f32::consts::TAU;
                foreplay_motion::Quat::from_rotation_x(phase.sin() * amp_rad)
            })
            .collect();
        fit::AuxChannelClip {
            name: name.into(),
            parent: parent.into(),
            rest_local_pos: foreplay_motion::Vec3::ZERO,
            rest_local_rot: foreplay_motion::Quat::IDENTITY,
            local_pos: vec![foreplay_motion::Vec3::ZERO; frames],
            local_rot,
        }
    }

    fn make_humanoid_clip(name: &str, clip: foreplay_motion::skeleton::Clip, aux_tracks: Vec<fit::AuxChannelClip>) -> DiscoveredClip {
        let sk = own::skeleton();
        let last = clip.len().saturating_sub(1);
        let card = measure::Card {
            seconds: clip.len() as f32 / clip.fps,
            beat: None,
            speed: 1.5,
            rise: 0.0,
            hips: [0.85, 0.90, 0.95],
            lean: 5.0,
            tips: [(1.0, 0.5); 5],
            planted: [0.4, 0.4],
            strain: (0.1, "Hips".into()),
            covered: 0.8,
            keys: [0, last / 2, last],
        };
        DiscoveredClip {
            folder_index: 0,
            rel_path: format!("loco/{name}.glb"),
            full_path: PathBuf::from(format!("{name}.glb")),
            group: "loco".into(),
            source_label: "loco".into(),
            name: name.into(),
            joint_count: sk.len(),
            duration_s: clip.len() as f32 / clip.fps,
            frame_count: clip.len(),
            right: Right::Open,
            fit_status: FitStatus::Ready,
            fit_off_cm: 0.0,
            skeleton_family: "humanoid".into(),
            default_selected: true,
            row: Some(report::Row {
                group: "loco".into(),
                name: name.into(),
                right: Right::Open,
                off: 0.0,
                clip,
                card,
            }),
            aux_tracks,
            universal_take: None,
            universal_group: None,
            is_universal: false,
        }
    }

    fn synthetic_humanoid_scan_with_mixed_bones() -> ScanResult {
        let style = own::Style::default();
        let names = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
            "golf", "hotel", "india", "juliet", "kilo", "lima",
        ];
        let clips: Vec<DiscoveredClip> = names
            .iter()
            .enumerate()
            .map(|(i, nm)| {
                let clip = if i % 2 == 0 {
                    own::run(&own::Style {
                        arm_swing: 15.0 + i as f32 * 8.0,
                        elbow: 40.0 + i as f32 * 7.0,
                        stride_s: 0.55 + i as f32 * 0.14,
                        ..style
                    }, 1.8 + i as f32 * 0.45)
                } else {
                    own::walk(&own::Style {
                        walk_speed: 0.8 + i as f32 * 0.25,
                        stride_s: 0.75 + i as f32 * 0.22,
                        arm_swing: 10.0 + i as f32 * 9.0,
                        elbow: 15.0 + i as f32 * 8.0,
                        bounce: 0.015 + i as f32 * 0.012,
                        ..style
                    })
                };
                let n = clip.len();
                let aux = vec![
                    make_aux_track("Jaw", "Head", n, 0.35),
                    make_aux_track("UpperLid.L", "Head", n, 0.4),
                    make_aux_track("LeftEye", "Head", n, 0.25),
                    make_aux_track("cheek_L", "Head", n, 0.2),
                    make_aux_track("Vulva", "Hips", n, 0.3),
                    make_aux_track("butt_cheek.L", "Hips", n, 0.25),
                    make_aux_track("Hair_Front", "Head", n, 0.45),
                    make_aux_track("Cape_01", "Chest", n, 0.35),
                ];
                make_humanoid_clip(nm, clip, aux)
            })
            .collect();
        ScanResult {
            folders: vec![PathBuf::from("synthetic")],
            clips,
            skipped_files: BTreeMap::new(),
            families: 1,
            rig_mode: "multi-bus".into(),
            aux_channel_names: Vec::new(),
            universal_specs: Vec::new(),
            universal_spec: None,
        }
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("fp_rehearsal_{tag}_{}_{stamp}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn face_bone_partition_three_way_zero_leakage_and_section_face_round_trip() {
        for bone in [
            "jaw", "Jaw_01", "chin", "brow_inner_L", "eyebrow.R", "eyelid_upper_L",
            "lid_lower_R", "UpperLid.L", "LeftEye", "RightEye", "eye_L", "cheek.L",
            "lip_upper", "mouth_corner.L", "nose", "nose_tip", "nostril_R", "tongue_01",
            "nasolabial_L", "eyeballs", "zygomatic_R", "orbicularis_oris", "orbicularis_oculi_L",
            "frontalis_L", "corrugator_R", "mentalis",
        ] {
            assert!(is_biped_face_bone(bone), "expected face bone: {bone}");
        }
        for bone in [
            "Head", "HeadEnd", "Neck", "Neck1", "Hips", "Chest",
            "Slide_01", "Solid_Ref", "Valid_Bone",
            "butt_cheek.L", "glute_R", "Vulva", "labia_majora", "Breast.L",
            "pelvic_floor", "Hair_Front", "Cape_01", "LeftHandIndex1",
        ] {
            assert!(!is_biped_face_bone(bone), "expected non-face bone: {bone}");
        }

        let scan = synthetic_humanoid_scan_with_mixed_bones();
        let schemas = discover_aux_schemas(&scan.clips, &[]);
        assert_eq!(schemas.len(), 3, "expected Face, Anatomy, Aux schemas");
        let by_class = |cls: RigClass| -> Vec<String> {
            schemas
                .iter()
                .find(|s| s.rig_class == cls)
                .unwrap_or_else(|| panic!("missing schema for {cls:?}"))
                .channels
                .iter()
                .map(|c| c.name.clone())
                .collect()
        };
        let face = by_class(RigClass::BipedFace);
        let anat = by_class(RigClass::BipedAnatomy);
        let aux = by_class(RigClass::BipedAux);
        assert_eq!(face, vec!["cheek_L", "Jaw", "LeftEye", "UpperLid.L"]);
        assert_eq!(anat, vec!["butt_cheek.L", "Vulva"]);
        assert_eq!(aux, vec!["Cape_01", "Hair_Front"]);
        assert!(face.iter().all(|b| !anat.contains(b) && !aux.contains(b)));
        assert!(anat.iter().all(|b| !aux.contains(b)));

        let out_dir = unique_temp_dir("face_rt");
        let face_ctrl = FaceInstinct::neutral("section-face-test");
        let cfg = PackConfig {
            name: "Multi Section Face Pack".into(),
            author: "Tester".into(),
            license: PackLicense::Open,
            out_dir: out_dir.clone(),
            minutes: 0.01,
            size: 32,
            created_utc: Some("2026-01-01T00:00:00Z".into()),
            face_instinct: Some(face_ctrl.clone()),
            seed: Some(42),
            ..PackConfig::default()
        };
        let selected = vec![true; scan.clips.len()];
        let out = train_and_export(&scan, &selected, &cfg, None, |_| {}).expect("export");
        let reloaded = InstinctPack::load(&out.pack_path).expect("reload");
        assert!(reloaded.core().is_some());
        assert_eq!(reloaded.buses().len(), 3);
        assert!(reloaded.bus("/rig/biped/face").is_some());
        assert!(reloaded.bus("/rig/biped/anatomy").is_some());
        assert!(reloaded.bus("/rig/biped/aux").is_some());
        assert_eq!(reloaded.face(), Some(&face_ctrl));
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn train_and_export_is_bit_exact_deterministic_with_seed_and_created_utc() {
        let scan = synthetic_humanoid_scan_with_mixed_bones();
        let selected = vec![true; scan.clips.len()];
        let dir_a = unique_temp_dir("det_a");
        let dir_b = unique_temp_dir("det_b");
        let face_ctrl = FaceInstinct::neutral("det-face");
        let make_cfg = |out_dir: PathBuf| PackConfig {
            name: "Determinism Test".into(),
            author: "CI".into(),
            description: "bit-exact check".into(),
            license: PackLicense::Open,
            out_dir,
            minutes: 0.01,
            size: 32,
            created_utc: Some("2026-01-01T00:00:00Z".into()),
            face_instinct: Some(face_ctrl.clone()),
            seed: Some(0xDEAD_BEEF_1234_5678),
            ..PackConfig::default()
        };
        let out_a = train_and_export(&scan, &selected, &make_cfg(dir_a.clone()), None, |_| {})
            .expect("run a");
        let out_b = train_and_export(&scan, &selected, &make_cfg(dir_b.clone()), None, |_| {})
            .expect("run b");
        let bytes_a = std::fs::read(&out_a.pack_path).expect("read a");
        let bytes_b = std::fs::read(&out_b.pack_path).expect("read b");
        let ledger: serde_json::Value = serde_json::from_slice(&std::fs::read(dir_a.join("splits.json")).unwrap()).unwrap();
        assert_eq!(ledger["pack_fnv1a64"], format!("{:016x}", foreplay_motion::pack::fnv1a_64(&bytes_a)));
        let rows = ledger["clips"].as_array().unwrap();
        assert_eq!(rows.iter().filter(|c| c["split"] == "train").count(), out_a.manifest.train_clip_count);
        assert_eq!(rows.iter().filter(|c| c["split"] == "holdout").count(), out_a.manifest.holdout_clip_count);
        assert_eq!(bytes_a, bytes_b, ".fipack bytes must be bit-exact identical");
        assert_eq!(
            foreplay_motion::pack::fnv1a_64(&bytes_a),
            foreplay_motion::pack::fnv1a_64(&bytes_b),
            "FNV-1a checksums must match"
        );
        assert_eq!(out_a.manifest.created_utc, "2026-01-01T00:00:00Z");
        assert_eq!(out_a.pack.metadata().created_utc, "2026-01-01T00:00:00Z");
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[test]
    fn report_html_escapes_name_author_and_clip_paths() {
        assert_eq!(
            html_escape("&<>\"'"),
            "&amp;&lt;&gt;&quot;&#39;"
        );
        let xss_name = "<script>alert('xss')</script>";
        let xss_author = "Eve & \"Co\" <img src=x onerror='1'>";
        let xss_path = "clips/<svg onload=\"boom\">'.glb";
        let notes = vec!["note <tag> & 'quote' \"d\"".to_string()];
        let html = render_universal_report_html(xss_name, xss_author, &[xss_path], &notes);
        assert!(!html.contains("<script>"));
        assert!(!html.contains("<img"));
        assert!(!html.contains("<svg"));
        assert!(html.contains("&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;"));
        assert!(html.contains("Eve &amp; &quot;Co&quot; &lt;img src=x onerror=&#39;1&#39;&gt;"));
        assert!(html.contains("clips/&lt;svg onload=&quot;boom&quot;&gt;&#39;.glb"));
        assert!(html.contains("note &lt;tag&gt; &amp; &#39;quote&#39; &quot;d&quot;"));
    }

    #[test]
    fn multi_species_quadruped_avian_arachnid_fpack02_and_crowd_bank_strict_isolation() {
        use crate::animal::{FaunaSkeletonDesc, build_multi_species_scan};
        use foreplay_motion::crowd_instinct::{CrowdInstinctBank, CrowdLod};
        use foreplay_motion::face_instinct::FaceContext;
        use foreplay_motion::rig_instinct::{InstinctBus, RigError};

        // 1. Synthesize distinct multi-species takes: equine/canine quadruped,
        //    winged avian, and 8-legged arachnid.
        let quad_desc = FaunaSkeletonDesc::quadruped("equine_horse", 1.15);
        let avian_desc = FaunaSkeletonDesc::avian("peregrine_falcon", 1.10);
        let arach_desc = FaunaSkeletonDesc::arachnid("widow_spider", 0.38);

        let quad_takes = quad_desc
            .synthesize_training_takes(3, 24, 11)
            .expect("quad takes");
        let avian_takes = avian_desc
            .synthesize_training_takes(3, 24, 22)
            .expect("avian takes");
        let arach_takes = arach_desc
            .synthesize_training_takes(3, 24, 33)
            .expect("arach takes");

        // Under RigMode::Auto, non-humanoid skeletons fail humanoid Parts::of and
        // route automatically into discover_universal_schema -> isolated RigClasses.
        for take in [&quad_takes[0], &avian_takes[0], &arach_takes[0]] {
            assert!(
                fit::Parts::of(&take.joints, &take.parents).is_err(),
                "non-humanoid skeleton '{}' must not misclassify as humanoid",
                take.name
            );
        }

        let q_refs: Vec<&read::Take> = quad_takes.iter().collect();
        let a_refs: Vec<&read::Take> = avian_takes.iter().collect();
        let s_refs: Vec<&read::Take> = arach_takes.iter().collect();
        assert_eq!(
            fit::discover_universal_schema(&q_refs, &[])
                .expect("discover quad")
                .schema
                .rig_class,
            RigClass::Quadruped
        );
        assert_eq!(
            fit::discover_universal_schema(&a_refs, &[])
                .expect("discover avian")
                .schema
                .rig_class,
            RigClass::Avian
        );
        assert_eq!(
            fit::discover_universal_schema(&s_refs, &[])
                .expect("discover arach")
                .schema
                .rig_class,
            RigClass::Arachnid
        );

        // 2. Train each species independently and export FPACK02 via
        //    train_and_export (which packs with InstinctPack::new_multi_bus).
        let scan = build_multi_species_scan(&[
            (&quad_desc, quad_takes),
            (&avian_desc, avian_takes),
            (&arach_desc, arach_takes),
        ])
        .expect("build scan");
        let out_dir = unique_temp_dir("multi_species_fpack02");
        let cfg = PackConfig {
            name: "Multi Species FPACK02 Pack".into(),
            author: "Rehearsal".into(),
            license: PackLicense::Open,
            out_dir: out_dir.clone(),
            minutes: 0.01,
            size: 24,
            rig_mode: RigMode::Auto,
            created_utc: Some("2026-01-01T00:00:00Z".into()),
            seed: Some(0x50EC_1E50),
            ..PackConfig::default()
        };
        let selected = vec![true; scan.clips.len()];
        let exported =
            train_and_export(&scan, &selected, &cfg, None, |_| {}).expect("train_and_export");

        // 3. Reload strictly from raw FPACK02 bytes via InstinctPack::from_bytes.
        let raw_bytes = std::fs::read(&exported.pack_path).expect("read exported .fipack");
        assert!(raw_bytes.starts_with(b"FPACK02"), "expected FPACK02 magic");
        let reloaded = InstinctPack::from_bytes(&raw_bytes).expect("InstinctPack::from_bytes");
        assert_eq!(reloaded.buses().len(), 3);

        let bus_quad = reloaded.bus("/rig/quadruped").expect("quadruped bus");
        let bus_avian = reloaded.bus("/rig/avian").expect("avian bus");
        let bus_arach = reloaded.bus("/rig/arachnid").expect("arachnid bus");
        assert_eq!(bus_quad.rig_class(), &RigClass::Quadruped);
        assert_eq!(bus_avian.rig_class(), &RigClass::Avian);
        assert_eq!(bus_arach.rig_class(), &RigClass::Arachnid);

        // Also verify InstinctBus direct checked routing + cross-class ClassMismatch.
        let instinct_bus = InstinctBus::new(reloaded.buses().to_vec());
        let root_pose = (foreplay_motion::Vec3::new(0.0, 0.8, 0.0), foreplay_motion::Quat::IDENTITY);
        for (ns, cls, wrong_cls, rig) in [
            ("/rig/quadruped", RigClass::Quadruped, RigClass::Avian, bus_quad),
            ("/rig/avian", RigClass::Avian, RigClass::Arachnid, bus_avian),
            ("/rig/arachnid", RigClass::Arachnid, RigClass::Quadruped, bus_arach),
        ] {
            let tips = vec![foreplay_motion::Vec3::new(0.2, 0.2, 0.2); rig.schema.tips.len()];
            let mut out = vec![0.0f32; rig.schema.output_dim()];
            let written = instinct_bus
                .route_and_predict_into(ns, &cls, Some(rig.schema_hash()), root_pose, &tips, &mut out)
                .expect("matching species route must succeed");
            assert_eq!(written, rig.schema.output_dim());
            assert!(out.iter().all(|v| v.is_finite()));

            assert_eq!(
                instinct_bus.route_and_predict_into(ns, &wrong_cls, None, root_pose, &tips, &mut out),
                Err(RigError::ClassMismatch {
                    expected: cls.clone(),
                    got: wrong_cls,
                })
            );
        }

        // 4. Mount all 3 species into CrowdInstinctBank and verify finite posed
        //    outputs per species + strict zero cross-talk (RigError::ClassMismatch).
        let mut bank = CrowdInstinctBank::new(&FaceInstinct::neutral("multi-species-test"));
        let sp_quad = bank.register_rig_species(bus_quad);
        let sp_avian = bank.register_rig_species(bus_avian);
        let sp_arach = bank.register_rig_species(bus_arach);

        let h_quad = bank.species_schema_hash(sp_quad).expect("quad hash");
        let h_avian = bank.species_schema_hash(sp_avian).expect("avian hash");
        let h_arach = bank.species_schema_hash(sp_arach).expect("arach hash");

        let in_quad = vec![0.25f32; bus_quad.schema.input_dim()];
        let in_avian = vec![0.35f32; bus_avian.schema.input_dim()];
        let in_arach = vec![0.15f32; bus_arach.schema.input_dim()];

        let a_quad = bank
            .add_agent_checked(sp_quad, &RigClass::Quadruped, CrowdLod::HeroLod0, &in_quad, FaceContext::default(), 1)
            .expect("add quadruped agent");
        let a_avian = bank
            .add_agent_checked(sp_avian, &RigClass::Avian, CrowdLod::HeroLod0, &in_avian, FaceContext::default(), 2)
            .expect("add avian agent");
        let a_arach = bank
            .add_agent_checked(sp_arach, &RigClass::Arachnid, CrowdLod::HeroLod0, &in_arach, FaceContext::default(), 3)
            .expect("add arachnid agent");

        // Cross-class add_agent_checked must fail with ClassMismatch.
        assert_eq!(
            bank.add_agent_checked(sp_quad, &RigClass::Avian, CrowdLod::HeroLod0, &in_quad, FaceContext::default(), 4),
            Err(RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::Avian,
            })
        );
        assert_eq!(
            bank.add_agent_checked(sp_avian, &RigClass::Arachnid, CrowdLod::HeroLod0, &in_avian, FaceContext::default(), 5),
            Err(RigError::ClassMismatch {
                expected: RigClass::Avian,
                got: RigClass::Arachnid,
            })
        );
        assert_eq!(
            bank.add_agent_checked(sp_arach, &RigClass::BipedCore, CrowdLod::HeroLod0, &in_arach, FaceContext::default(), 6),
            Err(RigError::ClassMismatch {
                expected: RigClass::Arachnid,
                got: RigClass::BipedCore,
            })
        );

        // Step all 3 species cleanly through checked multi-species routes.
        let routes = [
            (sp_quad, "/rig/quadruped", &RigClass::Quadruped, Some(h_quad)),
            (sp_avian, "/rig/avian", &RigClass::Avian, Some(h_avian)),
            (sp_arach, "/rig/arachnid", &RigClass::Arachnid, Some(h_arach)),
        ];
        let stats = bank
            .step_multi_species_checked(1.0 / 60.0, &routes)
            .expect("multi-species crowd step");
        assert_eq!(stats.body_evaluated, 3);

        for (agent, expected_cls, expected_out_dim) in [
            (a_quad, RigClass::Quadruped, bus_quad.schema.output_dim()),
            (a_avian, RigClass::Avian, bus_avian.schema.output_dim()),
            (a_arach, RigClass::Arachnid, bus_arach.schema.output_dim()),
        ] {
            assert_eq!(bank.agent_rig_class(agent), Some(&expected_cls));
            let posed = bank.agent_body_output(agent).expect("agent output");
            assert_eq!(posed.len(), expected_out_dim);
            assert!(
                posed.iter().all(|v| v.is_finite()),
                "expected all-finite posed output for {expected_cls:?}"
            );
            assert!(
                posed.iter().any(|v| v.abs() > 1e-6),
                "expected non-trivial posed output for {expected_cls:?}"
            );
        }

        // Cross-class routing, input mutation, and species stepping must strictly
        // fail with RigError::ClassMismatch (zero cross-talk).
        assert_eq!(
            bank.route_agent_checked(a_quad, "/rig/avian", &RigClass::Quadruped, None),
            Err(RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::Avian,
            })
        );
        assert_eq!(
            bank.route_agent_checked(a_avian, "/rig/arachnid", &RigClass::Avian, None),
            Err(RigError::ClassMismatch {
                expected: RigClass::Avian,
                got: RigClass::Arachnid,
            })
        );
        assert_eq!(
            bank.route_agent_checked(a_arach, "/rig/quadruped", &RigClass::Arachnid, None),
            Err(RigError::ClassMismatch {
                expected: RigClass::Arachnid,
                got: RigClass::Quadruped,
            })
        );
        assert_eq!(
            bank.set_agent_input_checked(a_quad, &RigClass::Arachnid, &in_arach),
            Err(RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::Arachnid,
            })
        );
        assert_eq!(
            bank.step_species_checked(sp_avian, &RigClass::Quadruped, 1.0 / 60.0),
            Err(RigError::ClassMismatch {
                expected: RigClass::Avian,
                got: RigClass::Quadruped,
            })
        );
        let bad_routes = [
            (sp_quad, "/rig/quadruped", &RigClass::Avian, None),
        ];
        assert_eq!(
            bank.step_multi_species_checked(1.0 / 60.0, &bad_routes),
            Err(RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::Avian,
            })
        );

        let _ = std::fs::remove_dir_all(&out_dir);
    }
}

#[cfg(test)]
#[path = "temporal_pilot.rs"]
mod temporal_pilot;
