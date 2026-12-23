//! Catalog of local GLBs explicitly offered to artists and the live Persona agent.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CharacterEntry {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
}

pub(super) fn catalog(default: &str, folder: Option<&Path>) -> Vec<CharacterEntry> {
    let mut entries = Vec::new();
    if let Ok(path) = Path::new(default).canonicalize()
        && is_glb(&path)
    {
        entries.push(CharacterEntry {
            id: "starter".into(),
            name: label(&path),
            path,
        });
    }
    let Some(root) = folder.and_then(|path| path.canonicalize().ok()) else {
        return entries;
    };
    let Ok(children) = std::fs::read_dir(&root) else {
        return entries;
    };
    let mut paths = Vec::new();
    for child in children.flatten() {
        let Ok(kind) = child.file_type() else {
            continue;
        };
        if kind.is_file() {
            paths.push(child.path());
        } else if kind.is_dir()
            && let Ok(files) = std::fs::read_dir(child.path())
        {
            paths.extend(
                files
                    .flatten()
                    .filter_map(|file| file.file_type().ok()?.is_file().then(|| file.path())),
            );
        }
    }
    paths.sort();
    for path in paths.into_iter().filter(|path| is_glb(path)) {
        if entries.iter().any(|entry| entry.path == path) {
            continue;
        }
        let Ok(relative) = path.strip_prefix(&root) else {
            continue;
        };
        let Some(parts) = relative
            .iter()
            .map(|part| part.to_str())
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        entries.push(CharacterEntry {
            id: format!("library/{}", parts.join("/")),
            name: label(&path),
            path,
        });
    }
    entries
}

fn is_glb(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
}

fn label(path: &Path) -> String {
    path.file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("Person")
        .into()
}
