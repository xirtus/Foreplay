//! Inspect the plugin selections saved by `fpkit new`.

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
}

#[derive(Serialize)]
struct DeclaredSystem<'a> {
    origin: &'static str,
    #[serde(flatten)]
    plugin: &'a Plugin,
}

#[derive(Serialize)]
struct SystemMap<'a> {
    schema_version: u32,
    project: Option<String>,
    template: Option<String>,
    launch: Option<serde_json::Value>,
    declared_plugins: Vec<DeclaredSystem<'a>>,
}

/// Changes in the declared plugin IDs from one game to another, sorted by ID.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct ProjectPluginDiff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub retained: Vec<String>,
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

/// Build a deterministic inventory of project declarations and their catalog records.
/// Paths in an entry are relative to its engine or project origin.
pub fn system_map(project_path: &Path, engine_root: &Path) -> Result<String, String> {
    let project: ProjectMapInput = read_project(project_path)?;
    let plugins = explicit_plugins(project.selection, project_path)?;
    let project_root = project_path.parent().unwrap_or_else(|| Path::new("."));
    let engine = load_plugin_cards(&engine_root.join("plugins"))?;
    let local = load_plugin_cards(&project_root.join("plugins"))?;
    let mut catalog = BTreeMap::new();
    for (origin, cards) in [("engine", &engine), ("project", &local)] {
        for plugin in cards {
            let entry = DeclaredSystem { origin, plugin };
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
            catalog.remove(id.as_str()).ok_or_else(|| {
                format!(
                    "{}: declared plugin \"{id}\" has no engine or project catalog card",
                    project_path.display()
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let map = SystemMap {
        schema_version: 1,
        project: project.name,
        template: project.template,
        launch: project.launch,
        declared_plugins,
    };
    serde_json::to_string_pretty(&map)
        .map(|json| json + "\n")
        .map_err(|error| error.to_string())
}

/// Compare explicit selections even if some IDs have disappeared from this checkout's catalog.
pub fn diff_plugins(previous: &Path, next: &Path) -> Result<ProjectPluginDiff, String> {
    let previous = explicit_plugins(read_project(previous)?, previous)?;
    let next = explicit_plugins(read_project(next)?, next)?;
    Ok(ProjectPluginDiff {
        added: next.difference(&previous).cloned().collect(),
        removed: previous.difference(&next).cloned().collect(),
        retained: previous.intersection(&next).cloned().collect(),
    })
}
