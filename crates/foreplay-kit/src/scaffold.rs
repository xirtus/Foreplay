//! `fpkit new`: make a game folder from a template.
//!
//! The template's `files/` folder is copied with `{{name}}`, `{{crate}}`,
//! `{{engine}}`, `{{level}}` and `{{spawn}}` filled in (`.fptmpl` files lose
//! that suffix). fpkit then writes the parts that come from the catalog:
//! `Game.fpproject` (resolved plugin list) and `AGENTS.md` / `CLAUDE.md`, a
//! guide for the game listing every plugin it has, its entry types, example
//! code and controls, so any agent opening the game knows what it has.

use crate::{Catalog, Plugin, Status, project, systems};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

/// What `new_game` made.
#[derive(Clone, Debug)]
pub struct NewGame {
    pub dir: PathBuf,
    pub plugins: Vec<String>,
    /// Asked for by the template but not in this checkout.
    pub missing: Vec<String>,
    pub files: Vec<PathBuf>,
}

/// `my game` -> `my-game` (Cargo package name).
#[must_use]
pub fn crate_name(name: &str) -> String {
    let mut s = String::new();
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
    }
    let s = s.trim_end_matches('-').to_string();
    if s.is_empty() || s.chars().next().is_some_and(|c| c.is_ascii_digit()) { format!("game-{s}") } else { s }
}

/// Path from `from` (a folder) to `to`, relative when they share a root.
#[must_use]
pub fn relative(from: &Path, to: &Path) -> PathBuf {
    let a: Vec<Component> = from.components().collect();
    let b: Vec<Component> = to.components().collect();
    let common = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    if common == 0 {
        return to.to_path_buf();
    }
    let mut p = PathBuf::new();
    for _ in common..a.len() {
        p.push("..");
    }
    for c in &b[common..] {
        p.push(c.as_os_str());
    }
    if p.as_os_str().is_empty() { PathBuf::from(".") } else { p }
}

fn absolute(p: &Path) -> PathBuf {
    let p = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(p) };
    // normalise `..` without touching the disk (the folder may not exist yet)
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn physical_path(path: &Path) -> std::io::Result<PathBuf> {
    match path.canonicalize() {
        Ok(path) => Ok(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
                return Err(error);
            };
            Ok(physical_path(parent)?.join(name))
        }
        Err(error) => Err(error),
    }
}

/// Make a game. `dest` must not exist or be empty.
pub fn new_game(c: &Catalog, template: &str, name: &str, dest: &Path) -> Result<NewGame, String> {
    new_game_with(c, template, name, dest, &[])
}

/// Scaffold a game from a template and additional system selections.
pub fn new_game_with(
    c: &Catalog,
    template: &str,
    name: &str,
    dest: &Path,
    additions: &[String],
) -> Result<NewGame, String> {
    new_game_with_selection(c, template, name, dest, additions, &[])
}

/// Create the same Rust project from Studio or the command line.
pub fn new_game_with_selection(
    c: &Catalog,
    template: &str,
    name: &str,
    dest: &Path,
    additions: &[String],
    removals: &[String],
) -> Result<NewGame, String> {
    let t = c.template(template).ok_or_else(|| {
        format!("no template \"{template}\" (have: {})", c.templates.iter().map(|t| t.id.as_str()).collect::<Vec<_>>().join(", "))
    })?;
    let mut selectors = t.plugins.clone();
    for system in additions {
        let id = system.as_str();
        let aliases = systems::selector_ids(id, false);
        let ids = if aliases.is_empty() { std::slice::from_ref(&id) } else { aliases };
        for id in ids {
            let plugin = c.plugin(id).ok_or_else(|| format!("unknown system \"{id}\""))?;
            if plugin.status != Status::External && !c.present(plugin) {
                return Err(format!("system \"{id}\" is absent from this checkout"));
            }
            selectors.push(plugin.id.clone());
        }
    }
    let mut disabled = BTreeSet::new();
    for system in removals {
        let id = system.as_str();
        let aliases = systems::selector_ids(id, true);
        let ids = if aliases.is_empty() { std::slice::from_ref(&id) } else { aliases };
        for id in ids {
            let plugin = c.plugin(id).ok_or_else(|| format!("unknown system \"{id}\""))?;
            disabled.insert(plugin.id.as_str());
        }
    }
    // Resolve roots first so dependencies unique to a disabled choice are
    // pruned. Keep other filters defined inside the template.
    selectors.retain(|id| !disabled.contains(crate::canonical_plugin_id(id)));
    selectors.extend(disabled.iter().map(|id| format!("!{id}")));
    let (plugins, missing) = c.resolve(&selectors)?;
    for id in &plugins {
        let p = c.plugin(id).expect("resolved plugin");
        if let Some(dep) = p.depends.iter().find(|id| disabled.contains(crate::canonical_plugin_id(id))) {
            return Err(format!("cannot remove {dep} while {id} requires it"));
        }
    }
    let mut pins = systems::SourcePins::new();
    for id in plugins.iter().chain(&t.bundled_sources) {
        let p = c.plugin(id).ok_or_else(|| format!("unknown bundled system \"{id}\""))?;
        if let Some(source) = &p.source {
            let git = systems::GitSource { repo: p.repo.clone(), source: source.clone() };
            git.validate(id)?;
            pins.insert(id.clone(), git);
        }
    }
    let dest = absolute(dest);
    if dest.exists() && std::fs::read_dir(&dest).map_err(|e| e.to_string())?.next().is_some() {
        return Err(format!("{} already exists and is not empty", dest.display()));
    }
    let root = c.root.canonicalize().map_err(|error| format!("{}: {error}", c.root.display()))?;
    let engine_source = project::engine_source(&root);
    let physical_dest = physical_path(&dest).map_err(|error| format!("{}: {error}", dest.display()))?;
    let engine = relative(&physical_dest, &root);
    let engine = engine.to_string_lossy().replace('\\', "/");
    let krate = crate_name(name);
    let selected_pins = pins.iter()
        .filter(|(id, _)| plugins.contains(id))
        .map(|(id, pin)| (id.clone(), pin.clone()))
        .collect();
    let deps = systems::rust_dependencies(&selected_pins);
    let exports = systems::rust_exports(&selected_pins);
    let fill = |s: &str| {
        s.replace("{{name}}", name)
            .replace("{{crate}}", &krate)
            .replace("{{engine}}", &engine)
            .replace("{{level}}", &t.level)
            .replace("{{spawn}}", &t.spawn)
            .replace("{{template}}", &t.id)
            .replace("{{system_dependencies}}", &deps)
            .replace("{{system_exports}}", &exports)
    };
    let src = c.root.join("templates").join(&t.id).join(if t.files.is_empty() { "files" } else { &t.files });
    let mut made = Vec::new();
    copy_tree(&src, &dest, &fill, &mut made)?;

    let project_file = dest.join("Game.fpproject");
    let manifest = project_json(name, t, &plugins, &pins, engine_source);
    write(&project_file, &manifest, &mut made)?;
    let map = project::system_map(&project_file, &root)?;
    write(&dest.join("Game.system-map.json"), &map, &mut made)?;
    let engine_lock = root.join("Cargo.lock");
    if engine_lock.is_file() && !dest.join("Cargo.lock").exists() {
        let lock = std::fs::read_to_string(&engine_lock)
            .map_err(|error| format!("{}: {error}", engine_lock.display()))?;
        write(&dest.join("Cargo.lock"), &lock, &mut made)?;
    }
    let guide = agent_guide(c, name, t.id.as_str(), &engine, &plugins, &missing);
    write(&dest.join("AGENTS.md"), &guide, &mut made)?;
    write(
        &dest.join("CLAUDE.md"),
        "# CLAUDE.md\n\nThis game is built on Foreplay, our Rust engine. Read `AGENTS.md` first: it lists every engine plugin this game has and where its code is.\n\n@AGENTS.md\n",
        &mut made,
    )?;
    Ok(NewGame { dir: dest, plugins, missing, files: made })
}

fn write(p: &Path, text: &str, made: &mut Vec<PathBuf>) -> Result<(), String> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::write(p, text).map_err(|e| format!("{}: {e}", p.display()))?;
    made.push(p.to_path_buf());
    Ok(())
}

fn copy_tree(src: &Path, dst: &Path, fill: &dyn Fn(&str) -> String, made: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = std::fs::read_dir(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for e in entries {
        let name = e.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
        if e.is_dir() {
            copy_tree(&e, &dst.join(&name), fill, made)?;
        } else if let Some(base) = name.strip_suffix(".fptmpl") {
            let text = std::fs::read_to_string(&e).map_err(|x| format!("{}: {x}", e.display()))?;
            write(&dst.join(fill(base)), &fill(&text), made)?;
        } else {
            std::fs::create_dir_all(dst).map_err(|x| format!("{}: {x}", dst.display()))?;
            let to = dst.join(&name);
            std::fs::copy(&e, &to).map_err(|x| format!("{}: {x}", e.display()))?;
            made.push(to);
        }
    }
    Ok(())
}

fn project_json(
    name: &str,
    t: &crate::Template,
    plugins: &[String],
    pins: &systems::SourcePins,
    engine: Option<project::EngineSource>,
) -> String {
    let v = serde_json::json!({
        "file_version": 1,
        "name": name,
        "template": t.id,
        "engine": "foreplay",
        "launch": {
            "level": t.level,
            "spawn": t.spawn,
            "width": t.launch.width,
            "height": t.launch.height,
            "render_scale": t.launch.render_scale,
            "frame_budget_ms": t.launch.frame_budget_ms,
            "vehicle": t.launch.vehicle
        },
        "plugins": plugins,
        "engine_source": engine,
        "system_sources": pins,
    });
    let mut s = serde_json::to_string_pretty(&v).unwrap_or_default();
    s.push('\n');
    s
}

fn plugin_line(p: &Plugin, engine: &str) -> String {
    let mut s = format!("- **{}** (`{}`, {}): {}", p.name, p.id, p.status.label(), p.summary);
    if p.status == Status::External {
        let _ = write!(s, " Repo: {}.", p.repo);
    } else if !p.paths.is_empty() {
        let _ = write!(s, " Code: {}.", p.paths.iter().map(|x| format!("`{engine}/{x}`")).collect::<Vec<_>>().join(", "));
    }
    if let Some(source) = &p.source {
        let _ = write!(s, " Source: {} at `{}`.", source.integration.label(), source.revision);
    }
    if !p.entry.is_empty() {
        let _ = write!(s, " Entry: {}.", p.entry.iter().map(|e| format!("`{e}`")).collect::<Vec<_>>().join(", "));
    }
    if !p.used_by.is_empty() {
        let _ = write!(s, " Example: {}.", p.used_by.iter().map(|x| format!("`{engine}/{x}`")).collect::<Vec<_>>().join(", "));
    }
    s
}

/// The game's `AGENTS.md`.
#[must_use]
pub fn agent_guide(c: &Catalog, name: &str, template: &str, engine: &str, plugins: &[String], missing: &[String]) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# {name}: guide for agents\n");
    let _ = writeln!(
        s,
        "This is a Rust game built on **Foreplay** (fp-engine), our open source Rust engine, from the `{template}` template. \
         The engine checkout is at `{engine}` (relative to this folder).\n\n\
         Rules:\n\
         - Build on the engine's systems listed below. Never write a toy version of something a plugin already does (movement, swimming, wingsuit, jetpack, skate, cars, guns, water, humans, cloth, terrain...). If a plugin is missing a feature, improve the plugin in the engine, so every game gets it.\n\
         - Look first: `cargo run --manifest-path {engine}/Cargo.toml -p foreplay-kit --bin fpkit -- plugins` lists every engine plugin, and `{engine}/docs/PLUGINS.md` is the full catalog. Plugins this game does not have yet can be added to `Game.fpproject`.\n\
         - Game code lives in `src/`. Engine changes go in the engine repo on their own branch.\n\
         - Keep the entry point as runner setup. Put new game-owned mechanics in their own Rust modules, and keep tuning profiles, scene bindings, and assets in project data. Reuse documented engine contracts for provider selection and keep a runnable check with each reusable mechanic.\n\
         - Run: `cargo run --release` (window). Headless check: `cargo run --release -- --play-script play-scripts/smoke.json --capture captures`.\n\
         - Read `Game.system-map.json` for system pins and `src/systems.rs` for the Rust entry points. Inspect the build's map with `cargo run --release -- --system-map`. Commit `Cargo.lock` after the first build, then use `--locked` for repeat builds.\n\
         - For Fernbank art and playtest changes, run `cargo run -- --asset-receipt loaded-assets.json --export-map island.png` from this project. Compare the loaded assets and providers with the project map. Keep the same flags on scripted runs to record what the capture used. Use `{engine}/docs/design/fernbank-primitive-audit.md` to track remaining legacy assets and preserve approved defaults.\n\
         - Our code is GPL-3.0 (engine runtime crates MPL-2.0). Only our own or CC0 assets; never commit third-party game assets.\n"
    );
    let _ = writeln!(s, "## Plugins in this game\n");
    let mut by_cat: std::collections::BTreeMap<&str, Vec<&Plugin>> = Default::default();
    for id in plugins {
        if let Some(p) = c.plugin(id) {
            by_cat.entry(p.category.as_str()).or_default().push(p);
        }
    }
    for (cat, ps) in by_cat {
        let _ = writeln!(s, "### {cat}\n");
        for p in ps {
            let _ = writeln!(s, "{}", plugin_line(p, engine));
        }
        s.push('\n');
    }
    let controls: Vec<(String, String)> = plugins.iter().filter_map(|id| c.plugin(id)).flat_map(|p| p.controls.iter().map(|(k, a)| (k.clone(), a.clone()))).collect();
    if !controls.is_empty() {
        let _ = writeln!(s, "## Controls\n");
        for (k, a) in controls {
            let _ = writeln!(s, "- {k}: {a}");
        }
        s.push('\n');
    }
    if !missing.is_empty() {
        let _ = writeln!(s, "## Asked for but not in the engine checkout yet\n");
        for id in missing {
            if let Some(p) = c.plugin(id) {
                let _ = writeln!(s, "{}", plugin_line(p, engine));
            }
        }
        s.push('\n');
    }
    s
}
