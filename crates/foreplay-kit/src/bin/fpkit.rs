//! fpkit: Foreplay's plugin catalog, templates and game scaffolding.
//!
//!   fpkit plugins [--category C] [--tag T] [--json]   list plugins
//!   fpkit show ID                                      one plugin in full
//!   fpkit templates                                    list project templates
//!   fpkit scan [--write] [--strict]                    check plugins against the code,
//!                                                      list uncatalogued systems,
//!                                                      --write regenerates docs/PLUGINS.md
//!                                                      and plugins/catalog.json
//!   fpkit new NAME [--template sandbox] [--with IDS] [--without IDS] [--dir DIR]
//!   fpkit project map PROJECT [--write]                print or refresh the project map
//!   fpkit project diff OLD NEW [--deny-removed] [--json]  compare declared plugins
//!
//! Run from anywhere inside the engine checkout:
//!   cargo run -p foreplay-kit --bin fpkit -- <command>
use foreplay_kit::{catalog_markdown, find_root, project, scaffold, scan, Catalog, Status};
use std::path::{Path, PathBuf};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        eprintln!("fpkit: {e}");
        std::process::exit(1);
    }
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn system_options(args: &[String], option: &str) -> Result<Vec<String>, String> {
    let mut systems = Vec::new();
    for (index, flag) in args.iter().enumerate() {
        if flag != option {
            continue;
        }
        let value = args
            .get(index + 1)
            .filter(|value| !value.starts_with('-'))
            .ok_or_else(|| format!("{option} requires a comma-separated list of system IDs"))?;
        for id in value.split(',').map(str::trim) {
            if id.is_empty() {
                return Err(format!("{option} contains an empty system ID"));
            }
            systems.push(id.to_owned());
        }
    }
    Ok(systems)
}

fn run(args: &[String]) -> Result<(), String> {
    if let [command, rest @ ..] = args
        && command == "project"
    {
        return project_command(rest);
    }
    let here = std::env::current_dir().map_err(|e| e.to_string())?;
    let root = find_root(&here)
        .or_else(|| find_root(&PathBuf::from(env!("CARGO_MANIFEST_DIR"))))
        .ok_or("run fpkit inside the Foreplay checkout (no plugins/ folder found)")?;
    let c = Catalog::load(&root)?;
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    match cmd {
        "plugins" | "list" => {
            let cat = flag(args, "--category");
            let tag = flag(args, "--tag");
            let ps: Vec<_> = c
                .plugins
                .iter()
                .filter(|p| cat.as_ref().is_none_or(|x| &p.category == x))
                .filter(|p| tag.as_ref().is_none_or(|x| p.tags.contains(x)))
                .collect();
            if args.iter().any(|a| a == "--json") {
                println!("{}", serde_json::to_string_pretty(&ps).map_err(|e| e.to_string())?);
                return Ok(());
            }
            let mut last = "";
            for p in ps {
                if p.category != last {
                    println!("\n{}", p.category.to_uppercase());
                    last = &p.category;
                }
                let here = if p.status == Status::External || c.present(p) { "" } else { "  [not in this checkout]" };
                println!("  {:<22} {:<12} {}{here}", p.id, p.status.label(), p.name);
            }
            println!("\n{} plugins. `fpkit show ID` for details, docs/PLUGINS.md for the full catalog.", c.plugins.len());
        }
        "show" => {
            let id = args.get(1).ok_or("show needs a plugin id")?;
            let p = c.plugin(id).ok_or_else(|| format!("no plugin \"{id}\""))?;
            println!("{}", serde_json::to_string_pretty(p).map_err(|e| e.to_string())?);
        }
        "templates" => {
            for t in &c.templates {
                let (on, missing) = c.resolve(&t.plugins)?;
                println!("{:<16} {} ({} plugins{})\n                 {}", t.id, t.name, on.len(), if missing.is_empty() { String::new() } else { format!(", {} not in this checkout", missing.len()) }, t.summary);
            }
            if !c.legacy_templates.is_empty() {
                println!("\nData-only presets (not usable with `fpkit new` yet): {}", c.legacy_templates.join(", "));
            }
        }
        "scan" | "doctor" => {
            let r = scan(&c);
            for i in &r.issues {
                println!("{} {:<20} {}", if i.error { "ERROR" } else { "note " }, i.plugin, i.text);
            }
            let fresh: Vec<_> = r.uncovered.iter().filter(|u| u.outside_workspace).collect();
            println!(
                "\n{} plugins checked: {} errors, {} notes. {} uncatalogued modules/crates of {}+ lines{}.",
                c.plugins.len(),
                r.errors(),
                r.issues.len() - r.errors(),
                r.uncovered.len(),
                foreplay_kit::UNCOVERED_MIN_LINES,
                if fresh.is_empty() { String::new() } else { format!(" ({} crates not in the workspace yet)", fresh.len()) }
            );
            for u in r.uncovered.iter().take(if args.iter().any(|a| a == "--all") { usize::MAX } else { 25 }) {
                println!("  {:>6}  {}{}", u.lines, u.path, if u.outside_workspace { "  (crate not in workspace)" } else { "" });
            }
            if r.uncovered.len() > 25 && !args.iter().any(|a| a == "--all") {
                println!("  ... `fpkit scan --all` for the rest");
            }
            if args.iter().any(|a| a == "--write") {
                let md = catalog_markdown(&c, &r);
                std::fs::write(root.join("docs/PLUGINS.md"), md).map_err(|e| e.to_string())?;
                let json = serde_json::to_string_pretty(&c.plugins).map_err(|e| e.to_string())?;
                std::fs::write(root.join("plugins/catalog.json"), json + "\n").map_err(|e| e.to_string())?;
                println!("wrote docs/PLUGINS.md and plugins/catalog.json");
            }
            if args.iter().any(|a| a == "--strict") && r.errors() > 0 {
                return Err(format!("{} plugin errors", r.errors()));
            }
        }
        "new" => {
            let name = args.get(1).filter(|a| !a.starts_with("--")).ok_or("new needs a game name: fpkit new my-game")?;
            let template = flag(args, "--template").unwrap_or_else(|| "sandbox".into());
            let dir = flag(args, "--dir").map(PathBuf::from).unwrap_or_else(|| root.join("games").join(scaffold::crate_name(name)));
            let g = scaffold::new_game_with_selection(
                &c, &template, name, &dir,
                &system_options(args, "--with")?,
                &system_options(args, "--without")?,
            )?;
            println!("made {} from template \"{template}\" with {} plugins:", g.dir.display(), g.plugins.len());
            println!("  {}", g.plugins.join(", "));
            if !g.missing.is_empty() {
                println!("not in this checkout yet (left out): {}", g.missing.join(", "));
            }
            println!("\nnext:\n  cd {}\n  cargo run --release            # play\n  cat AGENTS.md                  # what the game has, for you and your agents", g.dir.display());
        }
        _ => {
            println!(
                "fpkit: Foreplay plugins and templates\n\n  plugins [--category C] [--tag T] [--json]\n  show ID\n  templates\n  scan [--write] [--strict] [--all]\n  new NAME [--template sandbox] [--with IDS] [--without IDS] [--dir DIR]\n  project map PROJECT [--write]\n  project diff OLD NEW [--deny-removed] [--json]"
            );
        }
    }
    Ok(())
}

fn project_command(args: &[String]) -> Result<(), String> {
    if let [command, path, options @ ..] = args
        && command == "map"
    {
        let root = find_root(Path::new(env!("CARGO_MANIFEST_DIR")))
            .ok_or("could not locate the Foreplay checkout")?;
        let path = Path::new(path);
        let map = project::system_map(path, &root)?;
        match options {
            [] => print!("{map}"),
            [flag] if flag == "--write" => {
                let output = path.with_file_name("Game.system-map.json");
                std::fs::write(&output, map).map_err(|error| format!("{}: {error}", output.display()))?;
                println!("wrote {}", output.display());
            }
            _ => return Err("usage: fpkit project map PROJECT [--write]".into()),
        }
        return Ok(());
    }
    const USAGE: &str = "usage: fpkit project diff OLD NEW [--deny-removed] [--json]";
    let [command, previous, next, options @ ..] = args else {
        return Err(USAGE.into());
    };
    if command != "diff" || previous.starts_with("--") || next.starts_with("--") {
        return Err(USAGE.into());
    }

    let mut json = false;
    let mut deny_removed = false;
    for option in options {
        match option.as_str() {
            "--json" => json = true,
            "--deny-removed" => deny_removed = true,
            _ => return Err(format!("unknown project diff option {option}")),
        }
    }

    let diff = project::diff_plugins(Path::new(previous), Path::new(next))?;
    if json {
        let report = serde_json::to_string_pretty(&diff).map_err(|error| error.to_string())?;
        println!("{report}");
    } else {
        println!(
            "{} retained, {} added, {} removed",
            diff.retained.len(),
            diff.added.len(),
            diff.removed.len()
        );
        for id in &diff.added {
            println!("+ {id}");
        }
        for id in &diff.removed {
            println!("- {id}");
        }
        for id in &diff.source_changed {
            println!("~ {id} (source pin changed)");
        }
    }
    if deny_removed && !diff.removed.is_empty() {
        return Err("the new project omits plugins declared by the old project".into());
    }
    Ok(())
}
