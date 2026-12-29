//! fpkit: Foreplay's plugin catalog, templates and game scaffolding.
//!
//!   fpkit plugins [--category C] [--tag T] [--json]   list plugins
//!   fpkit show ID                                      one plugin in full
//!   fpkit templates                                    list project templates
//!   fpkit scan [--write] [--strict]                    check plugins against the code,
//!                                                      list uncatalogued systems,
//!                                                      --write regenerates docs/PLUGINS.md
//!                                                      and plugins/catalog.json
//!   fpkit new NAME [--template sandbox] [--dir DIR]    make a game (default games/NAME)
//!
//! Run from anywhere inside the engine checkout:
//!   cargo run -p foreplay-kit --bin fpkit -- <command>
use foreplay_kit::{catalog_markdown, find_root, scaffold, scan, Catalog, Status};
use std::path::PathBuf;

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

fn run(args: &[String]) -> Result<(), String> {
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
            let mut template = scaffold::DEFAULT_TEMPLATE;
            let mut dir = root.join("games").join(scaffold::crate_name(name));
            for pair in args[2..].chunks(2) {
                let value = pair.get(1).filter(|s| !s.starts_with("--") && !s.trim().is_empty())
                    .ok_or_else(|| format!("{} needs a value", pair[0]))?;
                match pair[0].as_str() {
                    "--template" => template = value,
                    "--dir" => dir = PathBuf::from(value),
                    key => return Err(format!("unknown option for new: {key}")),
                }
            }
            let g = scaffold::new_game(&c, template, name, &dir)?;
            println!("made {} from template \"{template}\" with {} plugins:", g.dir.display(), g.plugins.len());
            println!("  {}", g.plugins.join(", "));
            if !g.missing.is_empty() {
                println!("not in this checkout yet (left out): {}", g.missing.join(", "));
            }
            println!("\nnext:\n  cd {}\n  cargo run --release            # play\n  cat AGENTS.md                  # what the game has, for you and your agents", g.dir.display());
        }
        _ => {
            println!(
                "fpkit: Foreplay plugins and templates\n\n  plugins [--category C] [--tag T] [--json]\n  show ID\n  templates\n  scan [--write] [--strict] [--all]\n  new NAME [--template sandbox] [--dir DIR]"
            );
        }
    }
    Ok(())
}
