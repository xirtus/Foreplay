// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What may be done with a pack. A folder says so in a `rights.txt`: one line
//! per part of it, `<word> <start of the path>  # why`, where the word is
//! `open` (train, and the result may be given away), `private` (train, the
//! result stays with us), or `study` / `gated_academic` (measure only).
//! The longest path that fits counts; a line with only a word speaks for the
//! whole folder. Missing or unreadable `rights.txt` fails closed to `Study`.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// Maximum ancestor directories walked upward when searching for `rights.txt`.
const MAX_PARENT_LEVELS: usize = 6;

/// Folder/path hints for common non-commercial or academic datasets that must
/// default/cap to at most `Right::Study` unless explicitly overridden with a
/// `# verified-license` comment on the matching rule.
const NC_DATASET_HINTS: &[&str] = &[
    "amass",
    "smpl",
    "grab",
    "lafan1",
    "gvhmr",
    "humanml3d",
    "omomo",
    "arctic",
    "physfauna",
    "3ddogs",
    "pferd",
    "mads",
    "sfu_mocap",
    "motion-x",
    "motion_x",
    "bones-seed",
    "bones_seed",
    "seed_metadata",
    "soma_uniform",
    "soma_proportional",
    "expi",
    "chi3d",
    "embody3d",
    "embody-3d",
    "prox",
    "egobody",
    "vocaset",
    "humoto",
    "hot3d",
    "interhand",
    "interact",
    "acinoset",
    "deformingthings4d",
    "animal-kingdom",
    "animal_kingdom",
    "aim3d",
    "kirin",
    "athletepose3d",
    "sportsmot",
    "soccernet",
    "wham",
    "slahmr",
    "fmpose3d",
    "kimodo",
    "mi-motion",
    "mi_motion",
    "multi-tpc",
    "multi_tpc",
    "multitpc",
    "crowddirector",
    // Verified NC / form-gated traps (2026-12-27 primary-source audit, #1016):
    "core4d",
    "trumans",
    "interhuman",
    "bandai",
    "zeroeggs",
    "motorica",
    "sportspose",
    "worldpose",
    "harmony4d",
    "openbiomechanics",
    "fs-jump3d",
    "fsjump3d",
    "duolando",
    "dd100",
    "compas3d",
    "hiphi",
    "motiondecode",
    "animal3d",
    "ai4animation",
    "disfa",
    "bp4d",
    "mead",
    "multiface",
    "eth-xgaze",
    "moyo",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Right {
    Study,
    Private,
    Open,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Rule {
    prefix: String,
    right: Right,
    verified_license: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Rights {
    rules: Vec<Rule>,
    base_prefix: String,
    folder_hint: String,
    scan_root: Option<PathBuf>,
    rights_root: Option<PathBuf>,
}

fn normalize_rel(raw: &str) -> Option<String> {
    let mut stack: Vec<&str> = Vec::new();
    for seg in raw.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop()?;
            }
            s => stack.push(s),
        }
    }
    Some(stack.join("/"))
}

fn path_matches(rule_prefix: &str, rel_path: &str) -> bool {
    if rule_prefix.is_empty() {
        return true;
    }
    let rule_lower = rule_prefix.to_ascii_lowercase();
    let rel_lower = rel_path.to_ascii_lowercase();
    if let Some(pat) = rule_lower.strip_prefix('*') {
        if pat.is_empty() {
            return true;
        }
        if let Some(exact_name) = pat.strip_prefix('/') {
            return rel_lower == exact_name || rel_lower.ends_with(pat);
        }
        let base = rel_lower.rsplit('/').next().unwrap_or(&rel_lower);
        return base.ends_with(pat);
    }
    rel_lower == rule_lower
        || rel_lower
            .strip_prefix(&rule_lower)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn has_verified_license(comment: &str) -> bool {
    let lower = comment.trim().to_ascii_lowercase();
    let tokens: Vec<&str> = lower.split_whitespace().collect();
    for (idx, &tok) in tokens.iter().enumerate() {
        let is_exact_tag = tok == "verified-license" || tok.starts_with("verified-license:");
        if !is_exact_tag {
            continue;
        }
        let negated_before = tokens[..idx].iter().any(|&prev| {
            let p = prev.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            matches!(
                p,
                "not" | "no" | "un" | "non" | "never" | "without" | "unverified"
            )
        });
        if negated_before {
            return false;
        }
        if let Some(after_colon) = tok.strip_prefix("verified-license:") {
            if matches!(
                after_colon,
                "false" | "no" | "none" | "pending" | "unverified"
            ) {
                return false;
            }
        }
        if let Some(&next) = tokens.get(idx + 1) {
            let n = next.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if matches!(n, "false" | "no" | "none" | "pending" | "unverified") {
                return false;
            }
        }
        return true;
    }
    false
}

fn resolve_canonical_on_disk(scan_root: &Path, clean: &str) -> Option<PathBuf> {
    let joined = if clean.is_empty() {
        scan_root.to_path_buf()
    } else {
        scan_root.join(clean)
    };
    if let Ok(meta) = std::fs::symlink_metadata(&joined) {
        if meta.file_type().is_symlink() && std::fs::canonicalize(&joined).is_err() {
            return None;
        }
    }
    if let Ok(canon) = std::fs::canonicalize(&joined) {
        return Some(canon);
    }
    for anc in joined.ancestors().skip(1) {
        if let Ok(meta) = std::fs::symlink_metadata(anc) {
            if meta.file_type().is_symlink() && std::fs::canonicalize(anc).is_err() {
                return None;
            }
            if let Ok(canon_anc) = std::fs::canonicalize(anc) {
                let tail = joined.strip_prefix(anc).ok()?;
                return Some(canon_anc.join(tail));
            }
        }
    }
    None
}

fn segment_has_token(lower_seg: &str, hint: &str) -> bool {
    if lower_seg == hint {
        return true;
    }
    lower_seg
        .split(['_', '-', '.', ' ', '+'])
        .any(|tok| tok == hint || (hint == "smpl" && tok.starts_with("smpl")))
}

fn detect_nc_hint_in(path: &str, all_segments_are_dirs: bool) -> Option<&'static str> {
    let norm = path.replace('\\', "/");
    let segments: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
    for (idx, seg) in segments.iter().enumerate() {
        let lower = seg.to_ascii_lowercase();
        let is_dir = all_segments_are_dirs || idx + 1 < segments.len();
        for &hint in NC_DATASET_HINTS {
            if matches!(hint, "grab" | "mads" | "arctic" | "interact") {
                let stem = lower.split('.').next().unwrap_or(&lower);
                if lower == hint || stem == hint || (is_dir && segment_has_token(&lower, hint)) {
                    return Some(hint);
                }
            } else if matches!(hint, "expi" | "prox" | "wham") {
                let stem = lower.split('.').next().unwrap_or(&lower);
                if lower == hint || stem == hint || segment_has_token(&lower, hint) {
                    return Some(hint);
                }
            } else if lower.contains(hint) || segment_has_token(&lower, hint) {
                return Some(hint);
            }
        }
    }
    None
}

impl Rights {
    /// Reads `rights.txt` from `folder` or up to `MAX_PARENT_LEVELS` parent
    /// directories (stopping at repo/volume root). Missing or unreadable files
    /// fail closed to `Right::Study`.
    pub fn read(folder: &Path) -> Result<Rights, String> {
        let abs = std::fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
        let folder_hint = abs.to_string_lossy().into_owned();

        for (depth, dir) in abs.ancestors().take(MAX_PARENT_LEVELS + 1).enumerate() {
            let candidate = dir.join("rights.txt");
            match std::fs::read_to_string(&candidate) {
                Ok(text) => {
                    let mut rights = Rights::parse(&text)?;
                    rights.base_prefix = if depth == 0 {
                        String::new()
                    } else {
                        let Some(rel) = abs
                            .strip_prefix(dir)
                            .ok()
                            .and_then(|p| normalize_rel(&p.to_string_lossy()))
                        else {
                            return Ok(Rights {
                                rules: Vec::new(),
                                base_prefix: String::new(),
                                folder_hint,
                                scan_root: Some(abs),
                                rights_root: None,
                            });
                        };
                        rel
                    };
                    rights.folder_hint = folder_hint;
                    rights.rights_root = Some(dir.to_path_buf());
                    rights.scan_root = Some(abs);
                    if let Some(hint) = detect_nc_hint_in(&rights.folder_hint, true) {
                        if rights
                            .rules
                            .iter()
                            .any(|r| r.right == Right::Open && !r.verified_license)
                        {
                            eprintln!(
                                "WARNING: {} declares `open` in folder matching NC/academic dataset hint `{hint}`; capping unmatched overrides to `study` unless `# verified-license` is present.",
                                candidate.display()
                            );
                        }
                    }
                    return Ok(rights);
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    if dir.join(".git").exists() {
                        break;
                    }
                }
                Err(e) => {
                    eprintln!(
                        "WARNING: could not read {} ({e}); failing closed to `study`.",
                        candidate.display()
                    );
                    return Ok(Rights {
                        rules: Vec::new(),
                        base_prefix: String::new(),
                        folder_hint,
                        scan_root: Some(abs),
                        rights_root: None,
                    });
                }
            }
        }

        Ok(Rights {
            rules: Vec::new(),
            base_prefix: String::new(),
            folder_hint,
            scan_root: Some(abs),
            rights_root: None,
        })
    }

    pub fn parse(text: &str) -> Result<Rights, String> {
        let mut rules = Vec::new();
        for (n, raw_line) in text.lines().enumerate() {
            let (code, comment) = raw_line.split_once('#').unwrap_or((raw_line, ""));
            let line = code.trim();
            if line.is_empty() {
                continue;
            }
            let verified_license = has_verified_license(comment);
            let (word, path) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            let right = match word.to_ascii_lowercase().as_str() {
                "open" => Right::Open,
                "private" => Right::Private,
                "study" | "gated_academic" => Right::Study,
                w => {
                    return Err(format!(
                        "rights.txt line {}: \"{w}\" is not open, private, study or gated_academic",
                        n + 1
                    ));
                }
            };
            let prefix = normalize_rel(path.trim()).ok_or_else(|| {
                format!(
                    "rights.txt line {}: escaping `..` in path `{}`",
                    n + 1,
                    path.trim()
                )
            })?;
            rules.push(Rule {
                prefix,
                right,
                verified_license,
            });
        }
        rules.sort_by_key(|r| (std::cmp::Reverse(r.prefix.len()), r.right));
        Ok(Rights {
            rules,
            base_prefix: String::new(),
            folder_hint: String::new(),
            scan_root: None,
            rights_root: None,
        })
    }

    fn match_effective(&self, effective: &str) -> Right {
        let Some(rule) = self
            .rules
            .iter()
            .find(|r| path_matches(&r.prefix, effective))
        else {
            return Right::Study;
        };

        if rule.right > Right::Study
            && !rule.prefix.starts_with('*')
            && self
                .rules
                .iter()
                .any(|r| r.right == Right::Study && r.prefix.starts_with('*') && path_matches(&r.prefix, effective))
        {
            return Right::Study;
        }

        if rule.right > Right::Study && !rule.verified_license {
            if let Some(hint) = detect_nc_hint_in(&self.folder_hint, true)
                .or_else(|| detect_nc_hint_in(effective, false))
            {
                if rule.right == Right::Open {
                    eprintln!(
                        "WARNING: `open` declared for `{effective}` matching NC/academic hint `{hint}`; capping to `study`."
                    );
                }
                return Right::Study;
            }
        }

        rule.right
    }

    /// `path` is relative to the scanned folder. Fails closed to `Right::Study`
    /// when `rights.txt` is missing/unreadable or no rule matches, when a
    /// relative path escapes via `..`, when any joint contains `mixamorig`
    /// (case-insensitive), when symlinks resolve outside the scanned/open root
    /// or into an NC/academic path, or when an NC/academic dataset path hint
    /// is matched without `# verified-license`.
    pub fn of(&self, path: &str, joints: &[String]) -> Right {
        if joints
            .iter()
            .any(|j| j.to_ascii_lowercase().contains("mixamorig"))
        {
            return Right::Study;
        }

        let Some(clean) = normalize_rel(path) else {
            return Right::Study;
        };
        let effective = if self.base_prefix.is_empty() {
            clean.clone()
        } else if clean.is_empty() {
            self.base_prefix.clone()
        } else {
            format!("{}/{}", self.base_prefix, clean)
        };

        let declared = self.match_effective(&effective);
        if declared == Right::Study {
            return Right::Study;
        }

        if let Some(scan_root) = &self.scan_root {
            let Some(canonical) = resolve_canonical_on_disk(scan_root, &clean) else {
                return Right::Study;
            };
            if !canonical.starts_with(scan_root) {
                return Right::Study;
            }
            let canon_str = canonical.to_string_lossy();
            let Some(rule) = self
                .rules
                .iter()
                .find(|r| path_matches(&r.prefix, &effective))
            else {
                return Right::Study;
            };
            if !rule.verified_license && detect_nc_hint_in(&canon_str, false).is_some() {
                return Right::Study;
            }
            if let Some(rights_root) = &self.rights_root {
                let Ok(rel_canon) = canonical.strip_prefix(rights_root) else {
                    return Right::Study;
                };
                let Some(canon_effective) = normalize_rel(&rel_canon.to_string_lossy()) else {
                    return Right::Study;
                };
                let canon_right = self.match_effective(&canon_effective);
                if canon_right < declared {
                    if declared == Right::Open {
                        return Right::Study;
                    }
                    return canon_right;
                }
            } else {
                return Right::Study;
            }
        }

        declared
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "foreplay_rights_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn fail_closed_default_is_study() {
        assert_eq!(Rights::default().of("a.glb", &[]), Right::Study);
        let missing = temp_dir("missing");
        let r = Rights::read(&missing).unwrap();
        assert_eq!(r.of("clip.fbx", &[]), Right::Study);
        let partial = Rights::parse("open ours/\n").unwrap();
        assert_eq!(partial.of("unmatched/clip.fbx", &[]), Right::Study);
        let _ = std::fs::remove_dir_all(&missing);
    }

    #[test]
    fn prefix_collision_requires_boundary() {
        let r = Rights::parse("open a\n").unwrap();
        assert_eq!(r.of("a/clip.fbx", &[]), Right::Open);
        assert_eq!(r.of("a", &[]), Right::Open);
        assert_eq!(r.of("a_private/clip.fbx", &[]), Right::Study);
        assert_eq!(r.of("ab/clip.fbx", &[]), Right::Study);

        let r2 = Rights::parse("private\nopen ours/  # made here\nstudy ours/old\n").unwrap();
        assert_eq!(r2.of("pack/a.glb", &[]), Right::Private);
        assert_eq!(r2.of("ours/a.glb", &[]), Right::Open);
        assert_eq!(r2.of("ours_secret/a.glb", &[]), Right::Private);
        assert_eq!(r2.of("ours/old/a.glb", &[]), Right::Study);
        assert_eq!(r2.of("ours/old_v2/a.glb", &[]), Right::Open);
    }

    #[test]
    fn mixamorig_is_case_insensitive_and_caps_open_and_private() {
        let r = Rights::parse("open  # verified-license: self\n").unwrap();
        for joint in ["mixamorig:Hips", "MixamoRig:Hips", "MIXAMORIG_Spine"] {
            assert_eq!(r.of("walk.fbx", &[joint.to_string()]), Right::Study);
        }
        assert_eq!(r.of("walk.fbx", &["Hips".to_string()]), Right::Open);
    }

    #[test]
    fn gated_academic_parses_as_study_and_invalid_fails() {
        let r = Rights::parse("gated_academic amass/\nopen cmu/\n").unwrap();
        assert_eq!(r.of("amass/walk.npz", &[]), Right::Study);
        assert_eq!(r.of("cmu/walk.bvh", &[]), Right::Open);
        assert!(Rights::parse("yes all").is_err());
    }

    #[test]
    fn parent_directory_walk_resolves_rights_bounded() {
        let root = temp_dir("parent_walk");
        // Put a .git marker so parent walk stops at root and doesn't leak above.
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join("rights.txt"), "open cmu/\nstudy lafan1/\n").unwrap();
        let nested = root.join("cmu/subj01/takes");
        std::fs::create_dir_all(&nested).unwrap();

        let r = Rights::read(&nested).unwrap();
        assert_eq!(r.of("01_01.bvh", &[]), Right::Open);

        let too_deep = root.join("a/b/c/d/e/f/g");
        std::fs::create_dir_all(&too_deep).unwrap();
        // 7 levels deep exceeds MAX_PARENT_LEVELS=6 -> fails closed to Study.
        let r_deep = Rights::read(&too_deep).unwrap();
        assert_eq!(r_deep.of("clip.bvh", &[]), Right::Study);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn nc_dataset_hints_cap_to_study_unless_verified_license() {
        let r_open = Rights::parse("open\n").unwrap();
        for nc_path in [
            "amass/CMU/01.npz",
            "GRAB/s1/cup.npz",
            "lafan1/walk1.bvh",
            "smplx/dance.npz",
            "Motion-X++/seq.npz",
            "sfu_mocap/001.bvh",
            "3DDogs/dog.fbx",
            "physfauna/wolf.npz",
        ] {
            assert_eq!(r_open.of(nc_path, &[]), Right::Study, "failed for {nc_path}");
        }
        // Legitimate non-NC action name with "grab" in filename is not false-flagged.
        assert_eq!(r_open.of("ours/hero_grab_sword.fbx", &[]), Right::Open);
        assert_eq!(r_open.of("cmu/01_01.bvh", &[]), Right::Open);

        // Explicit verified-license override works for non-Mixamo datasets.
        let r_verified =
            Rights::parse("open smplx/  # verified-license: commercial agreement #42\n").unwrap();
        assert_eq!(r_verified.of("smplx/dance.npz", &[]), Right::Open);
    }

    #[test]
    fn unreadable_rights_file_fails_closed_to_study() {
        let dir = temp_dir("unreadable_dir");
        // Make `rights.txt` a directory so read_to_string fails with IsADirectory.
        std::fs::create_dir_all(dir.join("rights.txt")).unwrap();
        let r = Rights::read(&dir).unwrap();
        assert_eq!(r.of("clip.bvh", &[]), Right::Study);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dotdot_traversal_fails_closed_to_study() {
        let r_sub = Rights::parse("open cmu/\n").unwrap();
        assert_eq!(r_sub.of("cmu/../private_pack/a.fbx", &[]), Right::Study);
        assert_eq!(r_sub.of("cmu/./sub/../01.bvh", &[]), Right::Open);

        let r_root = Rights::parse("open\n").unwrap();
        assert_eq!(r_root.of("../private_pack/a.fbx", &[]), Right::Study);
        assert_eq!(r_root.of("cmu/../../private_pack/a.fbx", &[]), Right::Study);
        assert!(Rights::parse("open ../escape/\n").is_err());
    }

    #[test]
    fn negated_verified_license_cannot_bypass_nc_cap() {
        for bad_rule in [
            "open amass/  # not verified-license\n",
            "open amass/  # unverified-license\n",
            "open smplx/  # no verified-license: pending\n",
            "open lafan1/ # do not treat as verified-license\n",
            "open grab/   # verified-license: false\n",
            "open grab/   # verified-license: pending\n",
            "open mads/   # fake-verified-license\n",
        ] {
            let r = Rights::parse(bad_rule).unwrap();
            assert_eq!(
                r.of("amass/walk.npz", &[]),
                Right::Study,
                "bypass allowed for {bad_rule}"
            );
            assert_eq!(
                r.of("smplx/walk.npz", &[]),
                Right::Study,
                "bypass allowed for {bad_rule}"
            );
            assert_eq!(
                r.of("lafan1/walk.bvh", &[]),
                Right::Study,
                "bypass allowed for {bad_rule}"
            );
            assert_eq!(
                r.of("grab/cup.npz", &[]),
                Right::Study,
                "bypass allowed for {bad_rule}"
            );
            assert_eq!(
                r.of("mads/clip.bvh", &[]),
                Right::Study,
                "bypass allowed for {bad_rule}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_nc_or_outside_dir_downgrades_to_study() {
        use std::os::unix::fs::symlink;

        let root = temp_dir("symlink_escape");
        let outside = temp_dir("symlink_outside");
        std::fs::create_dir_all(root.join("cmu")).unwrap();
        std::fs::create_dir_all(root.join("amass")).unwrap();
        std::fs::create_dir_all(root.join("priv")).unwrap();
        std::fs::write(root.join("rights.txt"), "open cmu/\nprivate priv/\n").unwrap();
        std::fs::write(root.join("amass/walk.bvh"), b"HIERARCHY").unwrap();
        std::fs::write(root.join("priv/secret.bvh"), b"HIERARCHY").unwrap();
        std::fs::write(outside.join("ext.bvh"), b"HIERARCHY").unwrap();

        symlink(root.join("amass"), root.join("cmu/link_amass")).unwrap();
        symlink(root.join("amass/walk.bvh"), root.join("cmu/link_walk.bvh")).unwrap();
        symlink(root.join("priv/secret.bvh"), root.join("cmu/link_priv.bvh")).unwrap();
        symlink(outside.join("ext.bvh"), root.join("cmu/link_ext.bvh")).unwrap();
        symlink(outside.join("missing.bvh"), root.join("cmu/broken.bvh")).unwrap();

        let r = Rights::read(&root).unwrap();
        assert_eq!(r.of("cmu/normal.bvh", &[]), Right::Open);
        assert_eq!(r.of("cmu/link_amass/walk.bvh", &[]), Right::Study);
        assert_eq!(r.of("cmu/link_amass/uncreated.bvh", &[]), Right::Study);
        assert_eq!(r.of("cmu/link_walk.bvh", &[]), Right::Study);
        assert_eq!(r.of("cmu/link_priv.bvh", &[]), Right::Study);
        assert_eq!(r.of("cmu/link_ext.bvh", &[]), Right::Study);
        assert_eq!(r.of("cmu/broken.bvh", &[]), Right::Study);

        let r_cmu = Rights::read(&root.join("cmu")).unwrap();
        assert_eq!(r_cmu.of("link_amass/walk.bvh", &[]), Right::Study);
        assert_eq!(r_cmu.of("link_ext.bvh", &[]), Right::Study);

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn wildcard_geno_fbx_exclusion_is_case_insensitive_and_nested() {
        let r = Rights::parse("open 100STYLE/FBX/\nstudy *geno.fbx\n").unwrap();
        assert_eq!(r.of("100STYLE/FBX/Geno.fbx", &[]), Right::Study);
        assert_eq!(r.of("100STYLE/FBX/GENO.FBX", &[]), Right::Study);
        assert_eq!(r.of("100STYLE/FBX/Walk.fbx", &[]), Right::Open);
    }

    #[test]
    fn synced_catalog_nc_hints_cap_to_study_while_open_corpora_stay_open() {
        let r_open = Rights::parse("open\n").unwrap();
        for nc_path in [
            "bones-seed/walk.bvh",
            "bones_seed/run.npz",
            "seed_metadata/clip.json",
            "soma_uniform/seq.npz",
            "soma_proportional/seq.npz",
            "expi/couple1/jump.npz",
            "chi3d/s02/hug.npz",
            "embody3d/s01/chat.npz",
            "embody-3d/s01/chat.npz",
            "prox/MPH112/sit.npz",
            "egobody/seq01/walk.npz",
            "vocaset/face_01.npz",
            "humoto/chair/lift.fbx",
            "hot3d/aria_01.vrs",
            "InterHand2.6M/train/hand.json",
            "InterAct-X/seq01/cup.npz",
            "acinoset/cheetah_01.h5",
            "deformingthings4d/deer_run.npz",
            "animal-kingdom/bird_01.json",
            "animal_kingdom/fish_02.json",
            "aim3d/canine/trot.npz",
            "kirin/equine/gallop.npz",
            "athletepose3d/sprint.pkl",
            "sportsmot/clip_01.npy",
            "soccernet/match_01.npy",
            "wham/clip_01.pkl",
            "slahmr/scene_01.pkl",
            "fmpose3d/dog_01.npz",
            "kimodo/seq_01.npz",
            "mi-motion/triad_01.npz",
            "multi-tpc/conv_01.c3d",
            "multitpc/conv_02.c3d",
            "core4d/carry_table_01.npz",
            "trumans/living_room_sit.npz",
            "interhuman/hug_01.pkl",
            "bandai/walk.bvh",
            "zeroeggs/happy.bvh",
            "motorica/jazz.bvh",
            "sportspose/soccer.npy",
            "worldpose/match.npz",
            "fs-jump3d/axel.c3d",
            "compas3d/seq.npz",
            "animal3d/dog.json",
            "disfa/s01.csv",
            "moyo/yoga.npz",
        ] {
            assert_eq!(
                r_open.of(nc_path, &[]),
                Right::Study,
                "expected Right::Study cap for NC/gated path {nc_path}"
            );
        }

        for open_path in [
            "100style/Walk_BR.bvh",
            "cmu/01_01.bvh",
            "beat2/1_wayne_0_1_1.npz",
            "aist++/gBR_sBM_cAll_d04_mBR0_ch01.pkl",
            "aistplusplus/gHO_sBM_cAll.pkl",
            "oakink2/bimanual_pour.pkl",
            "accad/Female1_Walk.bvh",
            "g1-moves/karate_01.bvh",
            "parkour-mocap-glb/back-flip-146.glb",
            "rocketbox-motions-glb/f-cheer-01.glb",
            "sign-language-mocap-glb/adhd-1.glb",
            "hockeyai/shl_frame_001.txt",
            // Common action/test filenames must not false-trigger short NC hints.
            "ours/hero_interact_door.fbx",
            "ours/approx_pose.fbx",
            "ours/expire_idle.fbx",
        ] {
            assert_eq!(
                r_open.of(open_path, &[]),
                Right::Open,
                "expected Right::Open for open/non-NC path {open_path}"
            );
        }
    }
}
