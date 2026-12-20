//! Source pins and the system choices shared by Studio and fpkit.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Integration {
    /// A crate available to the game's Rust code.
    Library,
    /// A crate already consumed by the starter's runtime.
    Starter,
    /// A pinned source and integration guide.
    Reference,
}

impl Integration {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Library => "Rust library",
            Self::Starter => "Starter integration",
            Self::Reference => "Source reference",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub revision: String,
    pub version: String,
    pub package: String,
    pub integration: Integration,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_features: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitSource {
    pub repo: String,
    #[serde(flatten)]
    pub source: Source,
}

impl GitSource {
    pub(crate) fn validate(&self, id: &str) -> Result<(), String> {
        let source = &self.source;
        if !self.repo.starts_with("https://")
            || self.repo.chars().any(char::is_whitespace)
            || !source.revision.bytes().all(|b| b.is_ascii_hexdigit())
            || source.revision.len() != 40
            || source.version.is_empty()
            || source.package.is_empty()
            || !source
                .package
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(format!(
                "system {id} needs a valid Git URL, full revision, package, and version"
            ));
        }
        Ok(())
    }
}

pub type SourcePins = BTreeMap<String, GitSource>;

#[derive(Debug)]
pub struct Choice {
    pub id: &'static str,
    pub name: &'static str,
    /// Presence of this plugin indicates the template includes the choice.
    pub primary: &'static str,
    pub plugins: &'static [&'static str],
    pub source: &'static str,
}

pub const FEATURED: &[Choice] = &[
    Choice {
        id: "flora",
        name: "Flora",
        primary: "flora",
        plugins: &["flora"],
        source: "flora",
    },
    Choice {
        id: "neptune",
        name: "Neptune",
        primary: "neptune-water",
        plugins: &["neptune-water"],
        source: "neptune",
    },
    Choice {
        id: "sisko",
        name: "Sisko Combat",
        primary: "combat",
        plugins: &["combat", "first-person"],
        source: "tactical-weapons",
    },
    Choice {
        id: "oxide",
        name: "Oxide",
        primary: "oxide-mst",
        plugins: &["oxide-mst"],
        source: "oxide-mst",
    },
    Choice {
        id: "rockforge",
        name: "RockForge",
        primary: "rockforge",
        plugins: &["rockforge"],
        source: "rockforge",
    },
    Choice {
        id: "causeway",
        name: "Causeway",
        primary: "causeway",
        plugins: &["causeway"],
        source: "causeway",
    },
    Choice {
        id: "kotor-drive",
        name: "Kotor Driving",
        primary: "kotor-drive",
        plugins: &["kotor-drive"],
        source: "kotor-drive",
    },
    Choice {
        id: "gaussian",
        name: "Gaussian Causal Fields",
        primary: "causal-fields",
        plugins: &["causal-fields"],
        source: "causal-fields",
    },
    Choice {
        id: "xverse",
        name: "Xverse",
        primary: "xverse",
        plugins: &["xverse"],
        source: "xverse",
    },
];

pub(crate) fn selector_ids(id: &str, remove: bool) -> &[&str] {
    match (id, remove) {
        ("neptune", true) => &["neptune-water", "neptune"],
        ("sisko", true) => &["combat", "first-person", "tactical-weapons"],
        ("kotor", _) => &["kotor-drive"],
        _ => FEATURED
            .iter()
            .find(|choice| choice.id == id)
            .map_or(&[], |choice| choice.plugins),
    }
}

pub(crate) fn rust_dependencies(pins: &SourcePins) -> String {
    let mut out = String::new();
    for git in pins
        .values()
        .filter(|git| git.source.integration != Integration::Reference)
    {
        let source = &git.source;
        let _ = write!(
            out,
            "{} = {{ git = {}, rev = {:?}",
            source.package,
            serde_json::to_string(&git.repo).expect("string serialization"),
            source.revision
        );
        if let Some(default_features) = source.default_features {
            let _ = write!(out, ", default-features = {default_features}");
        }
        out.push_str(" }\n");
    }
    out
}

pub(crate) fn rust_exports(pins: &SourcePins) -> String {
    let mut docs = String::new();
    let mut exports = String::new();
    for (id, git) in pins {
        if git.source.integration == Integration::Reference {
            let _ = writeln!(
                docs,
                "//! {id}: {}/tree/{}",
                git.repo.trim_end_matches(".git"),
                git.source.revision
            );
        } else {
            let package = git.source.package.replace('-', "_");
            let _ = writeln!(exports, "pub use {package};");
        }
    }
    // Module docs precede items, independent of the order of the system IDs.
    docs + &exports
}

/// Check recorded Cargo sources against the actual game resolution.
pub fn verify_cargo_pins(project: &Path, lockfile: &Path) -> Result<(), String> {
    let pins = crate::project::read_pins(project)?;
    if pins
        .values()
        .all(|git| git.source.integration == Integration::Reference)
    {
        return Ok(());
    }
    let lock = std::fs::read_to_string(lockfile)
        .map_err(|error| format!("{}: {error}", lockfile.display()))?;
    let document = lock
        .parse::<toml_edit::DocumentMut>()
        .map_err(|error| format!("{}: {error}", lockfile.display()))?;
    let packages = document
        .get("package")
        .and_then(toml_edit::Item::as_array_of_tables)
        .ok_or_else(|| format!("{} has no Cargo packages", lockfile.display()))?;
    for (id, git) in pins {
        let source = git.source;
        if source.integration == Integration::Reference {
            continue;
        }
        let mut named = packages.iter().filter(|p| {
            p.get("name").and_then(toml_edit::Item::as_str) == Some(source.package.as_str())
        });
        let matches = named.next().is_some_and(|p| {
            p.get("version").and_then(toml_edit::Item::as_str) == Some(source.version.as_str())
                && p.get("source")
                    .and_then(toml_edit::Item::as_str)
                    .and_then(|s| s.strip_prefix("git+"))
                    .and_then(|s| s.rsplit_once('#'))
                    .is_some_and(|(url, rev)| {
                        let repo = url.split('?').next().unwrap_or(url);
                        repo.trim_end_matches(".git") == git.repo.trim_end_matches(".git")
                            && rev == source.revision
                    })
        });
        if !matches || named.next().is_some() {
            return Err(format!(
                "{}: system {id} needs a single {} {} resolution at {}. Update the dependency and the project pin together.",
                lockfile.display(),
                source.package,
                source.version,
                source.revision
            ));
        }
    }
    Ok(())
}
