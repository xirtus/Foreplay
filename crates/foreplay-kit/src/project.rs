//! Compare the plugin selections saved by `fpkit new`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Deserialize)]
struct ProjectPlugins {
    file_version: Option<u32>,
    plugins: Option<BTreeSet<String>>,
}

/// Changes in the declared plugin IDs from one game to another, sorted by ID.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct ProjectPluginDiff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub retained: Vec<String>,
}

fn read_plugins(path: &Path) -> Result<BTreeSet<String>, String> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let project: ProjectPlugins = serde_json::from_str(&text).map_err(|error| {
        format!(
            "{}: expected a .fpproject JSON manifest: {error}",
            path.display()
        )
    })?;
    if let Some(version) = project.file_version
        && version != 1
    {
        return Err(format!(
            "{}: unsupported project file version {version}",
            path.display()
        ));
    }
    project.plugins.ok_or_else(|| {
        format!(
            "{}: comparison requires an explicit plugin list; this project leaves plugin selection to the runtime",
            path.display()
        )
    })
}

/// Compare explicit selections even if some IDs have disappeared from this checkout's catalog.
pub fn diff_plugins(previous: &Path, next: &Path) -> Result<ProjectPluginDiff, String> {
    let previous = read_plugins(previous)?;
    let next = read_plugins(next)?;
    Ok(ProjectPluginDiff {
        added: next.difference(&previous).cloned().collect(),
        removed: previous.difference(&next).cloned().collect(),
        retained: previous.intersection(&next).cloned().collect(),
    })
}
