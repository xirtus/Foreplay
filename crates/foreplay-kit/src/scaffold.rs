//! `fpkit new`: make a game folder from a template.
//!
//! The template's `files/` folder is copied with `{{name}}`, `{{crate}}`,
//! `{{engine}}`, `{{level}}` and `{{spawn}}` filled in (`.fptmpl` files lose
//! that suffix). fpkit then writes the parts that come from the catalog:
//! `Game.fpproject` (resolved plugin list) and `AGENTS.md` / `CLAUDE.md`, a
//! guide for the game listing every plugin it has, its entry types, example
//! code and controls, so any agent opening the game knows what it has.

use crate::{Catalog, Plugin, Status};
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
    // The title is kept verbatim in Game.fpproject. The package doubles
    // as the default binary, so it must also avoid Cargo's build folders.
    if s.is_empty() {
        return "game".into();
    }
    let reserved = matches!(
        s.as_str(),
        "build" | "deps" | "examples" | "incremental" | "test" | "std" | "core" | "proc-macro"
            | "as" | "break" | "const" | "continue" | "crate" | "else" | "enum" | "extern" | "false"
            | "fn" | "for" | "if" | "impl" | "in" | "let" | "loop" | "match" | "mod" | "move"
            | "mut" | "pub" | "ref" | "return" | "self" | "static" | "struct" | "super" | "trait"
            | "true" | "type" | "unsafe" | "use" | "where" | "while" | "async" | "await" | "dyn"
            | "abstract" | "become" | "box" | "do" | "final" | "gen" | "macro" | "override" | "priv"
            | "try" | "typeof" | "unsized" | "virtual" | "yield"
    );
    if reserved || s.as_bytes()[0].is_ascii_digit() { format!("game-{s}") } else { s }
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

/// The CLI, editor and harness all select the same full-game template.
pub const DEFAULT_TEMPLATE: &str = "sandbox";

fn single_name(s: &str) -> bool {
    !s.trim().is_empty() && !s.contains(['/', '\\']) && !s.chars().any(char::is_control)
        && matches!(Path::new(s).components().next(), Some(Component::Normal(_)))
}

/// Make a game. Accept an unused path or an existing empty directory.
/// Never follow a final symlink or overwrite a file from a concurrent creator.
pub fn new_game(c: &Catalog, template: &str, name: &str, dest: &Path) -> Result<NewGame, String> {
    let t = c.template(template).ok_or_else(|| {
        format!("no template \"{template}\" (have: {})", c.templates.iter().map(|t| t.id.as_str()).collect::<Vec<_>>().join(", "))
    })?;
    let name = name.trim();
    if !single_name(name) {
        return Err("Use a game title without path separators or control characters".into());
    }
    if dest.file_name().is_none() {
        return Err("Choose a game directory".into());
    }
    let (plugins, missing) = c.resolve(&t.plugins)?;
    let root = c.root.canonicalize().map_err(|e| e.to_string())?;
    let src = root.join("templates").join(&t.id).join(if t.files.is_empty() { "files" } else { &t.files });
    let src = src.canonicalize().map_err(|e| format!("{}: {e}", src.display()))?;
    if !src.is_dir() || !src.starts_with(root.join("templates")) {
        return Err("Template files must be inside the templates folder".into());
    }
    std::fs::create_dir_all(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    if !dest.symlink_metadata().map_err(|e| e.to_string())?.is_dir() {
        return Err(format!("{} must be a directory, not a symbolic link", dest.display()));
    }
    if std::fs::read_dir(dest).map_err(|e| e.to_string())?.next().is_some() {
        return Err(format!("{} already exists and is not empty", dest.display()));
    }
    // Resolve symlinked parents (e.g. /tmp on macOS) before computing Cargo paths.
    let dest = dest.canonicalize().map_err(|e| e.to_string())?;
    if dest.starts_with(&src) {
        return Err("Cannot scaffold inside template files".into());
    }
    let engine = relative(&dest, &root);
    let engine = engine.to_str().ok_or("Cargo requires a UTF-8 path to the engine")?.replace(std::path::MAIN_SEPARATOR, "/");
    let krate = crate_name(name);
    let fill = |s: &str, toml: bool| {
        let escape = |s: &str| if toml { s.replace('\\', "\\\\").replace('"', "\\\"") } else { s.to_owned() };
        s.replace("{{crate}}", &krate)
            .replace("{{level}}", &t.level)
            .replace("{{spawn}}", &t.spawn)
            .replace("{{template}}", &t.id)
            .replace("{{engine}}", &escape(&engine))
            .replace("{{name}}", &escape(name))
    };
    let mut made = Vec::new();
    // Every creator exclusively claims the same file first. Publish the
    // launch manifest last, after the project's entry point is ready.
    let guide = agent_guide(c, name, t.id.as_str(), &engine, &plugins, &missing);
    write(&dest.join("AGENTS.md"), guide.as_bytes(), &mut made)?;
    copy_tree(&src, &dest, &fill, &mut made)?;
    // A fresh standalone workspace would otherwise resolve git tags and
    // transitive versions again. Cargo prunes unused entries on first build.
    let lock = root.join("Cargo.lock");
    if dest.join("Cargo.toml").is_file() && !dest.join("Cargo.lock").exists() && lock.is_file() {
        write(&dest.join("Cargo.lock"), &std::fs::read(lock).map_err(|e| e.to_string())?, &mut made)?;
    }
    write(
        &dest.join("CLAUDE.md"),
        b"# CLAUDE.md\n\nThis game is built on Foreplay, our Rust engine. Read `AGENTS.md` first for the plugin list and code locations.\n\n@AGENTS.md\n",
        &mut made,
    )?;
    let project = project_json(name, t, &plugins);
    write(&dest.join("Game.fpproject"), project.as_bytes(), &mut made)?;
    Ok(NewGame { dir: dest, plugins, missing, files: made })
}

fn write(p: &Path, bytes: &[u8], made: &mut Vec<PathBuf>) -> Result<(), String> {
    use std::io::Write;
    std::fs::File::create_new(p).and_then(|mut f| f.write_all(bytes)).map_err(|e| format!("{}: {e}", p.display()))?;
    made.push(p.to_path_buf());
    Ok(())
}

fn copy_tree(src: &Path, dst: &Path, fill: &dyn Fn(&str, bool) -> String, made: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let mut entries = entries.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let e = entry.path();
        let kind = entry.file_type().map_err(|x| x.to_string())?;
        let name = e.file_name().and_then(|s| s.to_str()).ok_or("Non-UTF8 template file")?;
        if kind.is_dir() {
            let sub = dst.join(name);
            std::fs::create_dir(&sub).map_err(|x| format!("{}: {x}", sub.display()))?;
            copy_tree(&e, &sub, fill, made)?;
        } else if !kind.is_file() {
            return Err(format!("Expected a regular file in the template: {}", e.display()));
        } else if let Some(base) = name.strip_suffix(".fptmpl") {
            let text = std::fs::read_to_string(&e).map_err(|x| format!("{}: {x}", e.display()))?;
            let base = fill(base, false);
            if !single_name(&base) {
                return Err(format!("Invalid template filename {base:?}"));
            }
            write(&dst.join(&base), fill(&text, base.ends_with(".toml")).as_bytes(), made)?;
        } else {
            let bytes = std::fs::read(&e).map_err(|x| format!("{}: {x}", e.display()))?;
            write(&dst.join(name), &bytes, made)?;
        }
    }
    Ok(())
}

fn project_json(name: &str, t: &crate::Template, plugins: &[String]) -> String {
    let mut v = serde_json::json!({
        "file_version": 1,
        "name": name,
        "template": t.id,
        "engine": "foreplay",
        "launch": {
            "level": t.level,
            "spawn": t.spawn,
            "width": 1600,
            "height": 900,
            "render_scale": 1.0,
            "frame_budget_ms": 16.7
        },
        "plugins": plugins,
    });
    if !t.graphics.is_empty() {
        v["launch"]["graphics"] = serde_json::Value::Object(t.graphics.clone());
    }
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
    if !p.entry.is_empty() {
        let _ = write!(s, " Entry: {}.", p.entry.iter().map(|e| format!("`{e}`")).collect::<Vec<_>>().join(", "));
    }
    if !p.used_by.is_empty() {
        let _ = write!(s, " Example: {}.", p.used_by.iter().map(|x| format!("`{engine}/{x}`")).collect::<Vec<_>>().join(", "));
    }
    if !p.docs.is_empty() {
        let _ = write!(s, " Docs: {}.", p.docs.iter().map(|x| format!("`{engine}/{x}`")).collect::<Vec<_>>().join(", "));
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
         - Every map starts from TerrainForge land, never from a flat plane or bare noise: `foreplay_terrain::landform::MapConfig::new(MapPlace::Highland).grow()` gives rock, dirt roads, bike trails and ledges to climb, and `grow_on` takes a shape of your own. See \"The land\" in `{engine}/docs/MAKING_A_GAME.md`.\n\
         - Before changing a system, read the field guide `{engine}/docs/ai/README.md`: it names the one owner of each kind of state (water, survival, hits, surfaces) and the GAME vs ENGINE R&D rules.\n\
         - Game code lives in `src/`. Engine changes go in the engine repo on their own branch, as a PR into `master`.\n\
         - Run: `cargo run --release` (window). Headless check: `cargo run --release -- --play-script play-scripts/smoke.json --capture captures`.\n\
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
    let others: Vec<&Plugin> = c.plugins.iter().filter(|p| !plugins.contains(&p.id) && !missing.contains(&p.id)).collect();
    if !others.is_empty() {
        let _ = writeln!(s, "## Also in the engine (add to `Game.fpproject` to use)\n");
        for p in others {
            let _ = writeln!(s, "- `{}` ({}): {}", p.id, p.status.label(), p.name);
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
