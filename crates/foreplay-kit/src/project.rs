//! Inspect the plugin selections saved by `fpkit new`.

use crate::systems::{Integration, SourcePins};
use crate::{Plugin, canonical_plugin_id, load_plugin_cards};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Deserialize)]
struct ProjectPlugins {
    file_version: Option<u32>,
    plugins: Option<BTreeSet<String>>,
}

#[derive(Deserialize)]
struct ProjectMapInput {
    #[serde(flatten)]
    selection: ProjectPlugins,
    name: Option<String>,
    template: Option<String>,
    launch: Option<serde_json::Value>,
    engine_source: Option<EngineSource>,
    #[serde(default)]
    system_sources: SourcePins,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct EngineSource {
    pub repo: String,
    pub revision: String,
    pub version: String,
    pub dirty: bool,
}

#[derive(Serialize)]
struct DeclaredSystem {
    origin: &'static str,
    #[serde(flatten)]
    plugin: Plugin,
}

#[derive(Serialize)]
struct SystemMap {
    schema_version: u32,
    project: Option<String>,
    template: Option<String>,
    launch: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    engine_source: Option<EngineSource>,
    declared_plugins: Vec<DeclaredSystem>,
    #[serde(skip_serializing_if = "SourcePins::is_empty")]
    bundled_sources: SourcePins,
}

/// Changes in the declared plugin IDs from one game to another, sorted by ID.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct ProjectPluginDiff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub retained: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub source_changed: Vec<String>,
}

fn read_project<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    serde_json::from_str(&text).map_err(|error| {
        format!(
            "{}: expected a .fpproject JSON manifest: {error}",
            path.display()
        )
    })
}

fn explicit_plugins(project: ProjectPlugins, path: &Path) -> Result<BTreeSet<String>, String> {
    if let Some(version) = project.file_version
        && version != 1
    {
        return Err(format!(
            "{}: unsupported project file version {version}",
            path.display()
        ));
    }
    let plugins = project.plugins.ok_or_else(|| {
        format!(
            "{}: an explicit plugin list is required; this project leaves plugin selection to the runtime",
            path.display()
        )
    })?;
    Ok(plugins
        .into_iter()
        .map(|id| canonical_plugin_id(&id).to_owned())
        .collect())
}

pub(crate) fn engine_source(root: &Path) -> Option<EngineSource> {
    if !root.join(".git").exists() {
        return None;
    }
    let git = |args: &[&str]| {
        let output = std::process::Command::new("git")
            .current_dir(root)
            .args(args)
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    let remote = git(&["remote", "get-url", "origin"])?;
    let repo = remote
        .strip_prefix("git@github.com:")
        .map(|path| format!("https://github.com/{path}"))
        .unwrap_or(remote);
    Some(EngineSource {
        repo,
        revision: git(&["rev-parse", "HEAD"])?,
        version: env!("CARGO_PKG_VERSION").into(),
        dirty: !git(&["status", "--porcelain", "--untracked-files=normal"])
            .is_some_and(|s| s.is_empty()),
    })
}

pub(crate) fn read_pins(path: &Path) -> Result<SourcePins, String> {
    let mut project: ProjectMapInput = read_project(path)?;
    let selected = explicit_plugins(project.selection, path)?;
    project
        .system_sources
        .retain(|id, git| selected.contains(id) || git.source.integration == Integration::Starter);
    for (id, pin) in &project.system_sources {
        pin.validate(id)?;
    }
    Ok(project.system_sources)
}

/// Build a deterministic inventory of project declarations and their catalog records.
/// Paths in an entry are relative to the catalog origin, or to the pinned
/// checkout for a source reference.
pub fn system_map(project_path: &Path, engine_root: &Path) -> Result<String, String> {
    let project: ProjectMapInput = read_project(project_path)?;
    let plugins = explicit_plugins(project.selection, project_path)?;
    let project_root = project_path.parent().unwrap_or_else(|| Path::new("."));
    let engine = load_plugin_cards(&engine_root.join("plugins"))?;
    let local = load_plugin_cards(&project_root.join("plugins"))?;
    let mut catalog = BTreeMap::new();
    for (origin, cards) in [("engine", &engine), ("project", &local)] {
        for plugin in cards {
            let entry = (origin, plugin);
            if catalog.insert(plugin.id.as_str(), entry).is_some() {
                return Err(format!(
                    "{}: plugin \"{}\" appears in both the engine and project catalogs",
                    project_path.display(),
                    plugin.id
                ));
            }
        }
    }
    let declared_plugins = plugins
        .iter()
        .map(|id| {
            let (origin, card) = catalog.remove(id.as_str()).ok_or_else(|| {
                format!(
                    "{}: declared plugin \"{id}\" has no engine or project catalog card",
                    project_path.display()
                )
            })?;
            let mut plugin = card.clone();
            // The catalog can move forward after this game was generated.
            // Print the game's saved pins instead of today's catalog defaults.
            plugin.source = None;
            if let Some(pin) = project.system_sources.get(id) {
                pin.validate(id)?;
                plugin.repo.clone_from(&pin.repo);
                plugin.source = Some(pin.source.clone());
            }
            Ok(DeclaredSystem { origin, plugin })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let map = SystemMap {
        schema_version: 1,
        project: project.name,
        template: project.template,
        launch: project.launch,
        engine_source: project.engine_source,
        declared_plugins,
        bundled_sources: project
            .system_sources
            .into_iter()
            .filter(|(id, git)| {
                !plugins.contains(id) && git.source.integration == Integration::Starter
            })
            .collect(),
    };
    serde_json::to_string_pretty(&map)
        .map(|json| json + "\n")
        .map_err(|error| error.to_string())
}

/// Compare explicit selections even if some IDs have disappeared from this checkout's catalog.
pub fn diff_plugins(previous: &Path, next: &Path) -> Result<ProjectPluginDiff, String> {
    let old: ProjectMapInput = read_project(previous)?;
    let new: ProjectMapInput = read_project(next)?;
    let previous = explicit_plugins(old.selection, previous)?;
    let next = explicit_plugins(new.selection, next)?;
    let retained: Vec<_> = previous.intersection(&next).cloned().collect();
    Ok(ProjectPluginDiff {
        added: next.difference(&previous).cloned().collect(),
        removed: previous.difference(&next).cloned().collect(),
        source_changed: retained
            .iter()
            .filter(|id| old.system_sources.get(*id) != new.system_sources.get(*id))
            .cloned()
            .collect(),
        retained,
    })
}
