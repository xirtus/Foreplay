//! fpkit: Foreplay's plugin catalog and project templates.
//!
//! Foreplay's systems (skate, jetpack, Neptune water, Persona humans, cloth,
//! survival, first-person combat...) are described as **plugins**: one
//! `plugins/<id>.fplugin` JSON file each, like an Unreal `.uplugin`. A plugin
//! names the code it lives in, its entry types, its controls and its tags.
//!
//! **Templates** (`templates/<id>/template.fptemplate`) pick plugins by id or
//! by tag (`"tag:sandbox"`). The default sandbox names its selections explicitly.
//!
//! The catalog keeps itself honest: [`scan`] checks every plugin's files and
//! entry types against the code, reports plugins whose code moved or is not in
//! this checkout, and lists big modules and crates no plugin covers yet, so
//! new systems (Gemini's, Claude's, anyone's) surface on the next scan.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub mod project;
pub mod scaffold;
pub mod systems;

pub(crate) fn canonical_plugin_id(id: &str) -> &str {
    match id {
        "voyager-weapons" => "tactical-weapons",
        "voyager-fps-app" => "tactical-reference",
        _ => id,
    }
}

/// Where a plugin's code is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
pub enum Status {
    /// In the workspace, tested, used by a game.
    #[default]
    Shipping,
    /// In the workspace, works, still moving.
    Experimental,
    /// Exists on the Mac working tree but is not committed yet (Gemini's live work).
    MacOnly,
    /// A separate repository (pulled in as a git dependency when used).
    External,
}

impl Status {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Status::Shipping => "shipping",
            Status::Experimental => "experimental",
            Status::MacOnly => "mac-only",
            Status::External => "external",
        }
    }
}

/// One `plugins/<id>.fplugin` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Plugin {
    /// Short id, kebab-case, same as the file name.
    pub id: String,
    /// Human name.
    pub name: String,
    /// gameplay | character | world | water | render | physics | audio | ai | net | tools | ...
    pub category: String,
    /// One or two sentences: what it gives a game.
    pub summary: String,
    pub status: Status,
    /// Cargo package that holds it (empty for external).
    #[serde(rename = "crate")]
    pub krate: String,
    /// Files or folders (repo-relative) that are this plugin's code.
    pub paths: Vec<String>,
    /// Main types / functions a game uses (checked by `fpkit scan`).
    pub entry: Vec<String>,
    /// Where a game already wires it (good example code to copy).
    pub used_by: Vec<String>,
    /// Key -> action, for the player-facing ones.
    pub controls: BTreeMap<String, String>,
    /// Other plugin ids it needs.
    pub depends: Vec<String>,
    /// Free tags for discovery and tag-based template selectors.
    pub tags: Vec<String>,
    pub license: String,
    /// Specs, reports, design notes.
    pub docs: Vec<String>,
    /// Git URL for `external` plugins.
    pub repo: String,
    /// The published source used by a new project, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<systems::Source>,
    /// Honest notes: limits, what is next.
    pub notes: String,
}

/// One `templates/<id>/template.fptemplate` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Template {
    pub id: String,
    pub name: String,
    pub summary: String,
    /// Plugin selectors: `"skate"`, `"tag:sandbox"`, `"category:water"`, `"!jetpack"` (remove).
    pub plugins: Vec<String>,
    /// Git-backed systems linked by the runner even when editing a selection.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub bundled_sources: Vec<String>,
    /// Folder (relative to the template) copied into a new game.
    pub files: String,
    /// Level the game starts on.
    pub level: String,
    pub spawn: String,
    /// Launcher defaults copied into newly scaffolded projects.
    pub launch: TemplateLaunch,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TemplateLaunch {
    pub width: u32,
    pub height: u32,
    pub render_scale: f64,
    pub frame_budget_ms: f64,
    pub vehicle: Option<String>,
}

impl Default for TemplateLaunch {
    fn default() -> Self {
        Self {
            width: 1600,
            height: 900,
            render_scale: 1.0,
            frame_budget_ms: 16.7,
            vehicle: None,
        }
    }
}

/// Every plugin and template of a checkout.
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    pub root: PathBuf,
    pub plugins: Vec<Plugin>,
    pub templates: Vec<Template>,
    /// Templates folders without a `template.fptemplate` (data-only presets).
    pub legacy_templates: Vec<String>,
}

/// Walk up from `start` to the folder holding `plugins/` and `Cargo.toml`.
#[must_use]
pub fn find_root(start: &Path) -> Option<PathBuf> {
    let mut d = Some(start);
    while let Some(p) = d {
        if p.join("plugins").is_dir() && p.join("Cargo.toml").is_file() {
            return Some(p.to_path_buf());
        }
        d = p.parent();
    }
    None
}

impl Catalog {
    /// Load `plugins/*.fplugin` and `templates/*/template.fptemplate`.
    pub fn load(root: &Path) -> Result<Self, String> {
        let mut c = Catalog {
            root: root.to_path_buf(),
            plugins: load_plugin_cards(&root.join("plugins"))?,
            ..Default::default()
        };
        for d in read_dir_sorted(&root.join("templates"))? {
            if !d.is_dir() {
                continue;
            }
            let m = d.join("template.fptemplate");
            let name = d.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
            if m.is_file() {
                let text = std::fs::read_to_string(&m).map_err(|e| format!("{}: {e}", m.display()))?;
                let t: Template = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", m.display()))?;
                c.templates.push(t);
            } else {
                c.legacy_templates.push(name);
            }
        }
        Ok(c)
    }

    #[must_use]
    pub fn plugin(&self, id: &str) -> Option<&Plugin> {
        self.plugins.iter().find(|p| p.id == canonical_plugin_id(id))
    }

    #[must_use]
    pub fn template(&self, id: &str) -> Option<&Template> {
        self.templates.iter().find(|t| t.id == id)
    }

    /// True if the plugin's code is in this checkout (every path exists).
    #[must_use]
    pub fn present(&self, p: &Plugin) -> bool {
        p.status != Status::External && !p.paths.is_empty() && p.paths.iter().all(|x| self.root.join(x).exists())
    }

    /// Resolve template selectors to plugin ids, adding dependencies, keeping
    /// catalog order. Plugins whose code is not in this checkout are skipped
    /// and returned in the second list.
    pub fn resolve(&self, selectors: &[String]) -> Result<(Vec<String>, Vec<String>), String> {
        let mut want: Vec<String> = Vec::new();
        let mut drop: Vec<String> = Vec::new();
        for s in selectors {
            if let Some(id) = s.strip_prefix('!') {
                drop.push(canonical_plugin_id(id).to_string());
            } else if let Some(tag) = s.strip_prefix("tag:") {
                want.extend(self.plugins.iter().filter(|p| p.tags.iter().any(|t| t == tag)).map(|p| p.id.clone()));
            } else if let Some(cat) = s.strip_prefix("category:") {
                want.extend(self.plugins.iter().filter(|p| p.category == cat).map(|p| p.id.clone()));
            } else if self.plugin(s).is_some() {
                want.push(canonical_plugin_id(s).to_string());
            } else {
                return Err(format!("unknown plugin \"{s}\" (see `fpkit plugins`)"));
            }
        }
        // dependencies, transitively
        let mut i = 0;
        while i < want.len() {
            if let Some(p) = self.plugin(&want[i]) {
                for d in &p.depends {
                    if self.plugin(d).is_none() {
                        return Err(format!("plugin \"{}\" depends on unknown \"{d}\"", p.id));
                    }
                    let canonical = canonical_plugin_id(d);
                    if !want.iter().any(|id| id == canonical) {
                        want.push(canonical.to_owned());
                    }
                }
            }
            i += 1;
        }
        want.retain(|id| !drop.contains(id));
        let mut on = Vec::new();
        let mut missing = Vec::new();
        for p in &self.plugins {
            if want.contains(&p.id) {
                if self.present(p) || p.status == Status::External {
                    on.push(p.id.clone());
                } else {
                    missing.push(p.id.clone());
                }
            }
        }
        Ok((on, missing))
    }
}

fn load_plugin_cards(dir: &Path) -> Result<Vec<Plugin>, String> {
    let mut plugins = Vec::new();
    for path in read_dir_sorted(dir)? {
        if path.extension().is_none_or(|extension| extension != "fplugin") {
            continue;
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let plugin: Plugin = serde_json::from_str(&text)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        if path.file_stem().and_then(|stem| stem.to_str()) != Some(plugin.id.as_str()) {
            return Err(format!(
                "{}: id \"{}\" must match the file name",
                path.display(),
                plugin.id
            ));
        }
        plugins.push(plugin);
    }
    Ok(plugins)
}

fn read_dir_sorted(d: &Path) -> Result<Vec<PathBuf>, String> {
    if !d.is_dir() {
        return Ok(Vec::new());
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(d).map_err(|e| format!("{}: {e}", d.display()))?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    v.sort();
    Ok(v)
}

// ------------------------------------------------------------------ scan

/// Something wrong (or worth knowing) about one plugin.
#[derive(Clone, Debug, PartialEq)]
pub struct PluginIssue {
    pub plugin: String,
    pub error: bool,
    pub text: String,
}

/// Code nobody has catalogued yet.
#[derive(Clone, Debug, PartialEq)]
pub struct Uncovered {
    /// Repo-relative path of a module file or a crate folder.
    pub path: String,
    pub lines: usize,
    /// Crate folder present but not a workspace member (often fresh, uncommitted work).
    pub outside_workspace: bool,
}

/// Result of [`scan`].
#[derive(Clone, Debug, Default)]
pub struct ScanReport {
    pub issues: Vec<PluginIssue>,
    pub uncovered: Vec<Uncovered>,
    /// Plugin id -> lines of code it covers in this checkout.
    pub lines: BTreeMap<String, usize>,
}

impl ScanReport {
    #[must_use]
    pub fn errors(&self) -> usize {
        self.issues.iter().filter(|i| i.error).count()
    }
}

/// Modules smaller than this are not reported as uncatalogued.
pub const UNCOVERED_MIN_LINES: usize = 400;

/// Check plugins against the code and find uncatalogued systems.
#[must_use]
pub fn scan(c: &Catalog) -> ScanReport {
    let mut r = ScanReport::default();
    let issue = |r: &mut ScanReport, p: &Plugin, error: bool, text: String| r.issues.push(PluginIssue { plugin: p.id.clone(), error, text });
    for p in &c.plugins {
        if p.name.is_empty() || p.summary.is_empty() || p.category.is_empty() {
            issue(&mut r, p, true, "needs name, category and summary".into());
        }
        for d in &p.depends {
            if c.plugin(d).is_none() {
                issue(&mut r, p, true, format!("depends on unknown plugin \"{d}\""));
            }
        }
        if p.status == Status::External {
            if p.repo.is_empty() {
                issue(&mut r, p, true, "external plugin needs a repo".into());
            }
            continue;
        }
        if p.paths.is_empty() {
            issue(&mut r, p, true, "lists no paths".into());
            continue;
        }
        let missing: Vec<&String> = p.paths.iter().filter(|x| !c.root.join(x).exists()).collect();
        if !missing.is_empty() {
            // Mac-only work is expected to be absent from a GitHub checkout
            let err = p.status != Status::MacOnly;
            issue(&mut r, p, err, format!("not in this checkout: {}", missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
            continue;
        }
        if p.status == Status::MacOnly {
            issue(&mut r, p, false, "code is here now: change status from mac-only to experimental or shipping".into());
        }
        let mut src = String::new();
        let mut lines = 0;
        for x in &p.paths {
            for f in rust_files(&c.root.join(x)) {
                if let Ok(t) = std::fs::read_to_string(&f) {
                    lines += t.lines().count();
                    src.push_str(&t);
                    src.push('\n');
                }
            }
        }
        r.lines.insert(p.id.clone(), lines);
        for e in &p.entry {
            if !defines(&src, e) {
                issue(&mut r, p, p.status == Status::Shipping, format!("entry `{e}` is not defined in its paths (renamed or moved?)"));
            }
        }
        for u in &p.used_by {
            if !c.root.join(u).exists() {
                issue(&mut r, p, false, format!("used_by {u} no longer exists"));
            }
        }
    }
    r.uncovered = uncovered(c);
    r
}

/// Does `src` define `name` (struct / enum / trait / fn / type / const / static / mod / macro)?
#[must_use]
pub fn defines(src: &str, name: &str) -> bool {
    const KW: [&str; 9] = ["struct ", "enum ", "trait ", "fn ", "type ", "const ", "static ", "mod ", "macro_rules! "];
    let is_ident = |ch: char| ch.is_alphanumeric() || ch == '_';
    for kw in KW {
        let pat = format!("{kw}{name}");
        let mut from = 0;
        while let Some(i) = src[from..].find(&pat) {
            let at = from + i;
            let before_ok = at == 0 || !src[..at].chars().next_back().is_some_and(is_ident);
            let after = &src[at + pat.len()..];
            let after_ok = !after.chars().next().is_some_and(is_ident);
            if before_ok && after_ok {
                return true;
            }
            from = at + pat.len();
        }
    }
    false
}

fn rust_files(p: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if p.is_file() {
        if p.extension().is_some_and(|e| e == "rs" || e == "wgsl") {
            out.push(p.to_path_buf());
        }
        return out;
    }
    let mut stack = vec![p.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                let q = e.path();
                if q.is_dir() {
                    if q.file_name().is_some_and(|n| n != "target") {
                        stack.push(q);
                    }
                } else if q.extension().is_some_and(|e| e == "rs" || e == "wgsl") {
                    out.push(q);
                }
            }
        }
    }
    out.sort();
    out
}

fn count_lines(files: &[PathBuf]) -> usize {
    files.iter().filter_map(|f| std::fs::read_to_string(f).ok()).map(|t| t.lines().count()).sum()
}

/// Big modules (top-level `src/*.rs` + their folders, `src/bin/*`) and whole
/// crates that no plugin path covers.
fn uncovered(c: &Catalog) -> Vec<Uncovered> {
    let covered: Vec<PathBuf> = c.plugins.iter().flat_map(|p| p.paths.iter().map(|x| c.root.join(x))).collect();
    let is_covered = |p: &Path| covered.iter().any(|cv| p.starts_with(cv));
    let members = workspace_members(&c.root);
    let mut out = Vec::new();
    for krate in read_dir_sorted(&c.root.join("crates")).unwrap_or_default() {
        if !krate.join("Cargo.toml").is_file() {
            continue;
        }
        let rel = |p: &Path| p.strip_prefix(&c.root).unwrap_or(p).to_string_lossy().replace('\\', "/");
        let outside = !members.iter().any(|m| c.root.join(m) == krate);
        let crate_covered = covered.iter().any(|cv| cv == &krate);
        if crate_covered {
            continue;
        }
        if outside {
            out.push(Uncovered { path: rel(&krate), lines: count_lines(&rust_files(&krate.join("src"))), outside_workspace: true });
            continue;
        }
        let src = krate.join("src");
        let mut units: Vec<(PathBuf, Vec<PathBuf>)> = Vec::new();
        for e in read_dir_sorted(&src).unwrap_or_default() {
            let name = e.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
            if e.is_file() && name.ends_with(".rs") {
                if name == "lib.rs" || name == "main.rs" {
                    continue;
                }
                let mut files = vec![e.clone()];
                let dir = src.join(name.trim_end_matches(".rs"));
                if dir.is_dir() {
                    files.extend(rust_files(&dir));
                }
                units.push((e, files));
            } else if e.is_dir() && name == "bin" {
                for b in read_dir_sorted(&e).unwrap_or_default() {
                    let files = rust_files(&b);
                    units.push((b, files));
                }
            } else if e.is_dir() && !src.join(format!("{name}.rs")).exists() {
                let files = rust_files(&e);
                units.push((e, files));
            }
        }
        for (unit, files) in units {
            if is_covered(&unit) {
                continue;
            }
            // a folder partly covered by plugins: count only the files nobody claims
            let files: Vec<PathBuf> = files.into_iter().filter(|f| !is_covered(f)).collect();
            let n = count_lines(&files);
            if n >= UNCOVERED_MIN_LINES {
                out.push(Uncovered { path: rel(&unit), lines: n, outside_workspace: false });
            }
        }
    }
    out.sort_by(|a, b| b.lines.cmp(&a.lines).then(a.path.cmp(&b.path)));
    out
}

/// `members = [...]` of the root Cargo.toml (plain string scan, no toml crate).
fn workspace_members(root: &Path) -> Vec<String> {
    let Ok(t) = std::fs::read_to_string(root.join("Cargo.toml")) else { return Vec::new() };
    let Some(i) = t.find("members") else { return Vec::new() };
    let rest = &t[i..];
    let (Some(a), Some(b)) = (rest.find('['), rest.find(']')) else { return Vec::new() };
    rest[a + 1..b].split(',').map(|s| s.trim().trim_matches('"').to_string()).filter(|s| !s.is_empty() && !s.starts_with('#')).collect()
}

// ------------------------------------------------------------------ docs

/// `docs/PLUGINS.md`: the catalog for people and agents.
#[must_use]
pub fn catalog_markdown(c: &Catalog, r: &ScanReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# Foreplay plugins\n");
    let _ = writeln!(
        s,
        "Generated by `cargo run -p foreplay-kit --bin fpkit -- scan --write`. Do not edit by hand: edit `plugins/<id>.fplugin` and rescan.\n\n\
         Start with the default sandbox: `cargo run -p foreplay-kit --bin fpkit -- new my-game` (see `docs/MAKING_A_GAME.md`).\n"
    );
    let mut cats: BTreeMap<&str, Vec<&Plugin>> = BTreeMap::new();
    for p in &c.plugins {
        cats.entry(p.category.as_str()).or_default().push(p);
    }
    let _ = writeln!(s, "{} plugins in {} categories, {} project templates.\n", c.plugins.len(), cats.len(), c.templates.len());
    for (cat, ps) in &cats {
        let _ = writeln!(s, "## {cat}\n");
        let _ = writeln!(s, "| Plugin | Status | What it gives a game | Code | Entry |");
        let _ = writeln!(s, "|---|---|---|---|---|");
        for p in ps {
            let code = if p.status == Status::External { p.repo.clone() } else { p.paths.iter().map(|x| format!("`{x}`")).collect::<Vec<_>>().join("<br>") };
            let lines = r.lines.get(&p.id).map(|n| format!(" ({n} lines)")).unwrap_or_default();
            let _ = writeln!(
                s,
                "| **{}** `{}` | {}{} | {} | {} | {} |",
                p.name,
                p.id,
                p.status.label(),
                lines,
                p.summary.replace('|', "/"),
                code,
                p.entry.iter().map(|e| format!("`{e}`")).collect::<Vec<_>>().join(", ")
            );
        }
        s.push('\n');
    }
    let _ = writeln!(s, "## Controls (sandbox)\n");
    let _ = writeln!(s, "| Key | Action | Plugin |");
    let _ = writeln!(s, "|---|---|---|");
    for p in &c.plugins {
        for (k, a) in &p.controls {
            let _ = writeln!(s, "| {k} | {a} | `{}` |", p.id);
        }
    }
    s.push('\n');
    let _ = writeln!(s, "## Templates\n");
    for t in &c.templates {
        let (on, missing) = c.resolve(&t.plugins).unwrap_or_default();
        let _ = writeln!(s, "- **{}** `{}`: {} ({} plugins on{})", t.name, t.id, t.summary, on.len(), if missing.is_empty() { String::new() } else { format!(", {} not in this checkout", missing.len()) });
    }
    if !c.legacy_templates.is_empty() {
        let _ = writeln!(s, "\nData-only presets (no `template.fptemplate` yet, cannot be used with `fpkit new`): {}.\n", c.legacy_templates.join(", "));
    }
    let _ = writeln!(s, "## Scan\n");
    if r.issues.is_empty() {
        let _ = writeln!(s, "Every plugin's files and entry types were found.\n");
    } else {
        for i in &r.issues {
            let _ = writeln!(s, "- {} `{}`: {}", if i.error { "ERROR" } else { "note" }, i.plugin, i.text);
        }
        s.push('\n');
    }
    let _ = writeln!(s, "## Not catalogued yet\n");
    let _ = writeln!(s, "Modules of {UNCOVERED_MIN_LINES}+ lines and crates that no plugin covers. Each is either a system to catalogue (add a `.fplugin`) or plumbing that belongs inside an existing plugin's paths.\n");
    for u in &r.uncovered {
        let _ = writeln!(s, "- `{}` ({} lines){}", u.path, u.lines, if u.outside_workspace { ", crate not in the workspace yet" } else { "" });
    }
    s
}

#[cfg(test)]
mod tests;
