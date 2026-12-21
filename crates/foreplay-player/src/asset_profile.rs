// SPDX-License-Identifier: MPL-2.0
//! Asset profile and Fernbank override resolution contract.
//!
//! Track H (`AssetProfile::Hyper`) always resolves directly to the mounted
//! Hyper archive and source root, ignoring any override manifest or
//! environment variables.
//!
//! Track F (`AssetProfile::Fernbank`) layers an optional `fernbank_overrides.json`
//! manifest on top of the source archive (`Fernbank override -> source archive fallback`),
//! enforcing strict containment inside the canonicalized override root.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// Manifest filename expected inside a Fernbank override directory.
pub const OVERRIDE_MANIFEST_FILE: &str = "fernbank_overrides.json";

/// Maximum manifest size accepted from disk (16 MiB).
const MAX_MANIFEST_BYTES: u64 = 16 << 20;

/// Active asset profile selecting between Track H (Hyper) and Track F (Fernbank).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetProfile {
    /// Track H — source-faithful Hyper assets unchanged.
    Hyper,
    /// Track F — Fernbank remastered assets with source-archive fallback.
    Fernbank,
}

impl AssetProfile {
    /// Window title for the active profile.
    pub fn window_title(self) -> &'static str {
        match self {
            Self::Hyper => "Hyper  •  Foreplay",
            Self::Fernbank => "Fernbank  •  Foreplay",
        }
    }
}

/// Serde JSON schema for `fernbank_overrides.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OverrideManifest {
    /// Resident body IDs (`"2855"`–`"2858"`) mapped to override descriptors.
    #[serde(default)]
    pub bodies: BTreeMap<String, BodyOverride>,
    /// Optional per-clip relative path overrides.
    #[serde(default)]
    pub clips: BTreeMap<String, String>,
}

/// Per-body override entry inside `fernbank_overrides.json`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BodyOverride {
    /// Relative `.fpa` filename inside the resolved motion directory.
    pub fpa: String,
    /// Relative `.json` metadata filename inside the resolved motion directory.
    pub json: String,
    /// Optional relative directory inside `override_root` holding motion files.
    #[serde(default)]
    pub motion_root: Option<String>,
    /// Optional relative directory inside `override_root` holding native clips.
    #[serde(default)]
    pub native_root: Option<String>,
    /// Optional relative directory inside `override_root` holding materials.
    #[serde(default)]
    pub materials_dir: Option<String>,
    /// Optional SHA-256 provenance digest of the remastered body asset.
    #[serde(default)]
    pub sha256: Option<String>,
}

/// Resolved filesystem paths for loading a resident body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedBodyPaths {
    pub motion_dir: PathBuf,
    pub source_dir: PathBuf,
    pub fpa_name: String,
    pub json_name: String,
    pub materials_dir: PathBuf,
    pub is_override: bool,
}

/// Resolves asset paths according to the active [`AssetProfile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetResolver {
    profile: AssetProfile,
    override_root: Option<PathBuf>,
    manifest: OverrideManifest,
}

impl AssetResolver {
    /// Track H resolver: always uses source archive paths and never reads any
    /// override directory, manifest, or environment variable.
    pub fn hyper() -> Self {
        Self {
            profile: AssetProfile::Hyper,
            override_root: None,
            manifest: OverrideManifest::default(),
        }
    }

    /// Track F resolver: loads `fernbank_overrides.json` if `override_root`
    /// exists and contains it, then resolves `Fernbank override -> source archive fallback`.
    pub fn fernbank(override_root: Option<PathBuf>) -> Result<Self, String> {
        let Some(root) = override_root else {
            return Ok(Self {
                profile: AssetProfile::Fernbank,
                override_root: None,
                manifest: OverrideManifest::default(),
            });
        };
        if !root.exists() {
            return Ok(Self {
                profile: AssetProfile::Fernbank,
                override_root: None,
                manifest: OverrideManifest::default(),
            });
        }
        let canonical_root = root
            .canonicalize()
            .map_err(|e| format!("Invalid Fernbank override root {}: {e}", root.display()))?;
        if !canonical_root.is_dir() {
            return Err(format!(
                "Fernbank override root is not a directory: {}",
                canonical_root.display()
            ));
        }
        let manifest_path = canonical_root.join(OVERRIDE_MANIFEST_FILE);
        if !manifest_path.exists() {
            return Ok(Self {
                profile: AssetProfile::Fernbank,
                override_root: Some(canonical_root),
                manifest: OverrideManifest::default(),
            });
        }
        let canonical_manifest = manifest_path
            .canonicalize()
            .map_err(|e| format!("Invalid Fernbank override manifest: {e}"))?;
        if !canonical_manifest.starts_with(&canonical_root) {
            return Err("Fernbank override manifest escapes override root".into());
        }
        let meta = canonical_manifest
            .metadata()
            .map_err(|e| format!("Cannot inspect Fernbank override manifest: {e}"))?;
        if !meta.is_file() || meta.len() > MAX_MANIFEST_BYTES {
            return Err("Invalid Fernbank override manifest file".into());
        }
        let bytes = std::fs::read(&canonical_manifest)
            .map_err(|e| format!("Failed to read Fernbank override manifest: {e}"))?;
        let manifest: OverrideManifest = serde_json::from_slice(&bytes)
            .map_err(|e| format!("Invalid Fernbank override manifest JSON: {e}"))?;
        validate_manifest_paths(&manifest)?;
        Ok(Self {
            profile: AssetProfile::Fernbank,
            override_root: Some(canonical_root),
            manifest,
        })
    }

    /// Returns the active asset profile.
    pub fn profile(&self) -> AssetProfile {
        self.profile
    }

    /// Returns the canonicalized override root directory, if active.
    pub fn override_root(&self) -> Option<&Path> {
        self.override_root.as_deref()
    }

    /// Returns the loaded override manifest (always empty for `Hyper`).
    pub fn manifest(&self) -> &OverrideManifest {
        &self.manifest
    }

    /// Resolves a resident body ID (`"2855"`–`"2858"`, etc.) to concrete paths.
    pub fn resolve_resident_body(
        &self,
        body_id: &str,
        archive: &Path,
        source_root: &Path,
    ) -> Result<ResolvedBodyPaths, String> {
        let fallback = || ResolvedBodyPaths {
            motion_dir: archive.join("motion"),
            source_dir: source_root.to_path_buf(),
            fpa_name: format!("{body_id}.fpa"),
            json_name: format!("{body_id}.json"),
            materials_dir: archive.join("scene/meshes"),
            is_override: false,
        };

        if self.profile == AssetProfile::Hyper {
            return Ok(fallback());
        }

        let Some(root) = &self.override_root else {
            return Ok(fallback());
        };
        let Some(entry) = self.manifest.bodies.get(body_id) else {
            return Ok(fallback());
        };

        let motion_dir = match &entry.motion_root {
            Some(rel) => resolve_contained_dir(root, rel)?,
            None => root.clone(),
        };
        let source_dir = match &entry.native_root {
            Some(rel) => resolve_contained_dir(root, rel)?,
            None => source_root.to_path_buf(),
        };
        let materials_dir = match &entry.materials_dir {
            Some(rel) => resolve_contained_dir(root, rel)?,
            None => archive.join("scene/meshes"),
        };

        resolve_contained_file(&motion_dir, &entry.fpa, root)?;
        resolve_contained_file(&motion_dir, &entry.json, root)?;

        Ok(ResolvedBodyPaths {
            motion_dir,
            source_dir,
            fpa_name: entry.fpa.clone(),
            json_name: entry.json.clone(),
            materials_dir,
            is_override: true,
        })
    }
}

fn validate_relative_path(raw: &str) -> Result<&Path, String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("Override path must not be empty".into());
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(format!("Override path must be relative: {raw}"));
    }
    for component in path.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "Override path must not traverse or escape root: {raw}"
                ));
            }
        }
    }
    Ok(path)
}

fn validate_manifest_paths(manifest: &OverrideManifest) -> Result<(), String> {
    for (body_id, entry) in &manifest.bodies {
        if body_id.is_empty() {
            return Err("Override body ID must not be empty".into());
        }
        validate_relative_path(&entry.fpa)?;
        validate_relative_path(&entry.json)?;
        if let Some(motion_root) = &entry.motion_root {
            validate_relative_path(motion_root)?;
        }
        if let Some(native_root) = &entry.native_root {
            validate_relative_path(native_root)?;
        }
        if let Some(materials_dir) = &entry.materials_dir {
            validate_relative_path(materials_dir)?;
        }
    }
    for (clip_id, rel) in &manifest.clips {
        if clip_id.is_empty() {
            return Err("Override clip ID must not be empty".into());
        }
        validate_relative_path(rel)?;
    }
    Ok(())
}

fn resolve_contained_dir(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let rel_path = validate_relative_path(rel)?;
    let joined = root.join(rel_path);
    let canonical = joined
        .canonicalize()
        .map_err(|e| format!("Invalid override directory '{rel}': {e}"))?;
    if !canonical.starts_with(root) || !canonical.is_dir() {
        return Err(format!("Override directory escapes root: {rel}"));
    }
    Ok(canonical)
}

fn resolve_contained_file(base: &Path, rel: &str, root: &Path) -> Result<PathBuf, String> {
    let rel_path = validate_relative_path(rel)?;
    let joined = base.join(rel_path);
    let canonical = joined
        .canonicalize()
        .map_err(|e| format!("Invalid override file '{rel}': {e}"))?;
    if !canonical.starts_with(root) || !canonical.starts_with(base) || !canonical.is_file() {
        return Err(format!("Override file escapes root: {rel}"));
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "foreplay_asset_profile_{label}_{}_{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn hyper_profile_ignores_override_manifest_and_env() {
        let dir = TempDir::new("hyper_ignores");
        let motion = dir.path().join("motion");
        std::fs::create_dir_all(&motion).unwrap();
        std::fs::write(motion.join("2855_fb.fpa"), b"FPSKIN01").unwrap();
        std::fs::write(motion.join("2855_fb.json"), b"{}").unwrap();
        std::fs::write(
            dir.path().join(OVERRIDE_MANIFEST_FILE),
            serde_json::to_vec(&serde_json::json!({
                "bodies": {
                    "2855": {
                        "fpa": "2855_fb.fpa",
                        "json": "2855_fb.json",
                        "motion_root": "motion"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let resolver = AssetResolver::hyper();
        assert_eq!(resolver.profile(), AssetProfile::Hyper);
        assert!(resolver.override_root().is_none());
        assert!(resolver.manifest().bodies.is_empty());

        let archive = Path::new("/archive/hyper");
        let source = Path::new("/source/gds");
        let resolved = resolver
            .resolve_resident_body("2855", archive, source)
            .expect("hyper resolves to source archive");
        assert!(!resolved.is_override);
        assert_eq!(resolved.motion_dir, archive.join("motion"));
        assert_eq!(resolved.source_dir, source);
        assert_eq!(resolved.fpa_name, "2855.fpa");
        assert_eq!(resolved.json_name, "2855.json");
        assert_eq!(resolved.materials_dir, archive.join("scene/meshes"));
    }

    #[test]
    fn fernbank_profile_resolves_override_then_falls_back() {
        let dir = TempDir::new("fernbank_override");
        let motion = dir.path().join("bodies/mannequin");
        let native = dir.path().join("native");
        let materials = dir.path().join("materials");
        std::fs::create_dir_all(&motion).unwrap();
        std::fs::create_dir_all(&native).unwrap();
        std::fs::create_dir_all(&materials).unwrap();
        std::fs::write(motion.join("resident_2855.fpa"), b"FPSKIN02").unwrap();
        std::fs::write(motion.join("resident_2855.json"), b"{}").unwrap();
        std::fs::write(
            dir.path().join(OVERRIDE_MANIFEST_FILE),
            serde_json::to_vec(&serde_json::json!({
                "bodies": {
                    "2855": {
                        "fpa": "resident_2855.fpa",
                        "json": "resident_2855.json",
                        "motion_root": "bodies/mannequin",
                        "native_root": "native",
                        "materials_dir": "materials",
                        "sha256": "deadbeef"
                    }
                },
                "clips": {
                    "idle": "native/idle.fp"
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let resolver =
            AssetResolver::fernbank(Some(dir.path().to_path_buf())).expect("load manifest");
        assert_eq!(resolver.profile(), AssetProfile::Fernbank);
        assert_eq!(
            resolver.manifest().clips.get("idle").map(String::as_str),
            Some("native/idle.fp")
        );

        let archive = Path::new("/archive/hyper");
        let source = Path::new("/source/gds");

        // Overridden body 2855 resolves into the Fernbank override directory.
        let overridden = resolver
            .resolve_resident_body("2855", archive, source)
            .expect("resolve overridden body");
        assert!(overridden.is_override);
        assert_eq!(overridden.motion_dir, motion.canonicalize().unwrap());
        assert_eq!(overridden.source_dir, native.canonicalize().unwrap());
        assert_eq!(overridden.materials_dir, materials.canonicalize().unwrap());
        assert_eq!(overridden.fpa_name, "resident_2855.fpa");
        assert_eq!(overridden.json_name, "resident_2855.json");

        // Non-overridden body 2856 falls back cleanly to the source archive.
        let fallback = resolver
            .resolve_resident_body("2856", archive, source)
            .expect("resolve fallback body");
        assert!(!fallback.is_override);
        assert_eq!(fallback.motion_dir, archive.join("motion"));
        assert_eq!(fallback.source_dir, source);
        assert_eq!(fallback.materials_dir, archive.join("scene/meshes"));
        assert_eq!(fallback.fpa_name, "2856.fpa");
        assert_eq!(fallback.json_name, "2856.json");

        // Missing override directory also falls back cleanly.
        let missing = AssetResolver::fernbank(Some(dir.path().join("nonexistent")))
            .expect("missing dir falls back");
        let fallback2 = missing
            .resolve_resident_body("2855", archive, source)
            .expect("fallback");
        assert!(!fallback2.is_override);
    }

    #[test]
    fn override_paths_reject_traversal() {
        let dir = TempDir::new("traversal");
        let outside = TempDir::new("outside");
        std::fs::write(outside.path().join("escape.fpa"), b"FPSKIN01").unwrap();
        std::fs::write(outside.path().join("escape.json"), b"{}").unwrap();

        // 1. Parent traversal (`..`) rejected on load.
        std::fs::write(
            dir.path().join(OVERRIDE_MANIFEST_FILE),
            serde_json::to_vec(&serde_json::json!({
                "bodies": {
                    "2855": {
                        "fpa": "../escape.fpa",
                        "json": "2855.json"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(AssetResolver::fernbank(Some(dir.path().to_path_buf())).is_err());

        // 2. Absolute path inside manifest rejected on load.
        std::fs::write(
            dir.path().join(OVERRIDE_MANIFEST_FILE),
            serde_json::to_vec(&serde_json::json!({
                "bodies": {
                    "2855": {
                        "fpa": outside.path().join("escape.fpa"),
                        "json": "2855.json"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(AssetResolver::fernbank(Some(dir.path().to_path_buf())).is_err());

        // 3. Traversal in motion_root / materials_dir / clips rejected on load.
        std::fs::write(
            dir.path().join(OVERRIDE_MANIFEST_FILE),
            serde_json::to_vec(&serde_json::json!({
                "bodies": {
                    "2855": {
                        "fpa": "2855.fpa",
                        "json": "2855.json",
                        "materials_dir": "../../etc"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(AssetResolver::fernbank(Some(dir.path().to_path_buf())).is_err());

        // 4. Symlink escaping override_root rejected on resolve.
        #[cfg(unix)]
        {
            let link_fpa = dir.path().join("link.fpa");
            let link_json = dir.path().join("link.json");
            std::os::unix::fs::symlink(outside.path().join("escape.fpa"), &link_fpa).unwrap();
            std::os::unix::fs::symlink(outside.path().join("escape.json"), &link_json).unwrap();
            std::fs::write(
                dir.path().join(OVERRIDE_MANIFEST_FILE),
                serde_json::to_vec(&serde_json::json!({
                    "bodies": {
                        "2855": {
                            "fpa": "link.fpa",
                            "json": "link.json"
                        }
                    }
                }))
                .unwrap(),
            )
            .unwrap();
            let resolver = AssetResolver::fernbank(Some(dir.path().to_path_buf()))
                .expect("syntactically valid manifest");
            assert!(
                resolver
                    .resolve_resident_body("2855", Path::new("/a"), Path::new("/s"))
                    .is_err()
            );
        }
    }
}
