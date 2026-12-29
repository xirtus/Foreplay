use super::*;
use std::fs;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fpkit-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn put(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, text).unwrap();
}

fn plugin(id: &str, paths: &[&str], entry: &[&str], tags: &[&str], depends: &[&str], status: &str) -> String {
    serde_json::json!({
        "id": id, "name": id, "category": "gameplay", "summary": "s", "status": status, "crate": "c",
        "paths": paths, "entry": entry, "tags": tags, "depends": depends,
        "controls": {"J": "go"}
    })
    .to_string()
}

fn fixture(name: &str) -> PathBuf {
    let r = tmp(name);
    put(&r, "Cargo.toml", "[workspace]\nmembers = [\n    \"crates/a\",\n]\n");
    put(&r, "crates/a/Cargo.toml", "[package]\nname=\"a\"\n");
    put(&r, "crates/a/src/lib.rs", "pub mod jet;\n");
    put(&r, "crates/a/src/jet.rs", "pub struct Jetpack;\npub fn fly() {}\n");
    put(&r, "crates/a/src/big.rs", &"// line\n".repeat(UNCOVERED_MIN_LINES + 5));
    put(&r, "crates/fresh/Cargo.toml", "[package]\nname=\"fresh\"\n");
    put(&r, "crates/fresh/src/lib.rs", "pub struct New;\n");
    put(&r, "plugins/jet.fplugin", &plugin("jet", &["crates/a/src/jet.rs"], &["Jetpack", "fly"], &["sandbox"], &["base"], "shipping"));
    put(&r, "plugins/base.fplugin", &plugin("base", &["crates/a/src/lib.rs"], &[], &[], &[], "shipping"));
    put(&r, "plugins/cloth.fplugin", &plugin("cloth", &["crates/cloth"], &["Cloth"], &["sandbox"], &[], "mac-only"));
    put(&r, "templates/sandbox/template.fptemplate", r#"{"id":"sandbox","name":"S","summary":"s","plugins":["tag:sandbox"],"files":"files","level":"lvl","spawn":"plaza"}"#);
    put(&r, "templates/sandbox/files/Cargo.toml.fptmpl", "name = \"{{crate}}\"\npath = \"{{engine}}/crates/a\"\n");
    put(&r, "templates/sandbox/files/src/main.rs", "fn main() {}\n");
    put(&r, "templates/old-preset/README.md", "data only\n");
    r
}

#[test]
fn loads_resolves_tags_and_dependencies() {
    let r = fixture("resolve");
    let c = Catalog::load(&r).unwrap();
    assert_eq!(c.plugins.len(), 3);
    assert_eq!(c.legacy_templates, vec!["old-preset".to_string()]);
    let (on, missing) = c.resolve(&["tag:sandbox".into()]).unwrap();
    assert_eq!(on, vec!["base".to_string(), "jet".to_string()], "dependency pulled in, catalog order");
    assert_eq!(missing, vec!["cloth".to_string()], "mac-only code is not in this checkout");
    let (on, _) = c.resolve(&["tag:sandbox".into(), "!jet".into()]).unwrap();
    assert_eq!(on, vec!["base".to_string()]);
    assert!(c.resolve(&["nope".into()]).is_err());
}

#[test]
fn scan_finds_moved_entries_and_new_systems() {
    let r = fixture("scan");
    let c = Catalog::load(&r).unwrap();
    let rep = scan(&c);
    assert_eq!(rep.errors(), 0, "{:?}", rep.issues);
    assert!(rep.issues.iter().any(|i| i.plugin == "cloth" && !i.error));
    let paths: Vec<&str> = rep.uncovered.iter().map(|u| u.path.as_str()).collect();
    assert!(paths.contains(&"crates/a/src/big.rs"), "{paths:?}");
    assert!(rep.uncovered.iter().any(|u| u.path == "crates/fresh" && u.outside_workspace));
    // rename the entry: shipping plugin turns into an error
    put(&r, "crates/a/src/jet.rs", "pub struct Rocketpack;\npub fn fly() {}\n");
    let rep = scan(&Catalog::load(&r).unwrap());
    assert!(rep.issues.iter().any(|i| i.plugin == "jet" && i.error && i.text.contains("Jetpack")));
    // the mac-only work lands: the scan says to promote it
    put(&r, "crates/cloth/src/lib.rs", "pub struct Cloth;\n");
    let rep = scan(&Catalog::load(&r).unwrap());
    assert!(rep.issues.iter().any(|i| i.plugin == "cloth" && i.text.contains("change status")));
    let md = catalog_markdown(&Catalog::load(&r).unwrap(), &rep);
    assert!(md.contains("## gameplay") && md.contains("| J | go |"));
}

#[test]
fn defines_matches_whole_names_only() {
    assert!(defines("pub struct Jetpack {", "Jetpack"));
    assert!(defines("pub(crate) fn fly(x: u8)", "fly"));
    assert!(!defines("pub struct JetpackTuning;", "Jetpack"));
    assert!(!defines("fn superfly()", "fly"));
}

#[test]
fn new_game_writes_project_and_agent_guide() {
    let r = fixture("new");
    let c = Catalog::load(&r).unwrap();
    let dest = r.join("games/my-game");
    let g = scaffold::new_game(&c, "sandbox", "My Game!", &dest).unwrap();
    assert_eq!(g.plugins, vec!["base".to_string(), "jet".to_string()]);
    let cargo = fs::read_to_string(dest.join("Cargo.toml")).unwrap();
    assert!(cargo.contains("name = \"my-game\"") && cargo.contains("path = \"../../crates/a\""), "{cargo}");
    let proj: serde_json::Value = serde_json::from_str(&fs::read_to_string(dest.join("Game.fpproject")).unwrap()).unwrap();
    assert_eq!(proj["plugins"], serde_json::json!(["base", "jet"]));
    assert_eq!(proj["launch"]["level"], "lvl");
    let guide = fs::read_to_string(dest.join("AGENTS.md")).unwrap();
    assert!(guide.contains("Foreplay") && guide.contains("`Jetpack`") && guide.contains("J: go") && guide.contains("cloth"));
    assert!(dest.join("CLAUDE.md").is_file() && dest.join("src/main.rs").is_file());
    assert!(scaffold::new_game(&c, "sandbox", "My Game!", &dest).is_err(), "never overwrites a game");
}

#[test]
fn names_and_paths() {
    assert_eq!(scaffold::crate_name("My Game!"), "my-game");
    assert_eq!(scaffold::crate_name("3D Run"), "game-3d-run");
    assert_eq!(scaffold::crate_name("雪"), "game");
    for title in ["Test", "Build", "deps", "examples", "incremental", "self", "gen", "loop"] {
        assert_eq!(scaffold::crate_name(title), format!("game-{}", title.to_ascii_lowercase()));
    }
    assert_eq!(scaffold::relative(Path::new("/a/games/x"), Path::new("/a")), PathBuf::from("../.."));
    assert_eq!(scaffold::relative(Path::new("/a/b"), Path::new("/a/c/d")), PathBuf::from("../c/d"));
}

#[test]
fn a_renamed_plugin_answers_to_its_old_id() {
    let c = Catalog {
        plugins: vec![
            Plugin { id: "iguazu".into(), formerly: vec!["continuum".into()], status: Status::External, ..Default::default() },
            Plugin { id: "rain".into(), depends: vec!["continuum".into()], status: Status::External, ..Default::default() },
        ],
        ..Default::default()
    };
    assert_eq!(c.plugin("continuum").map(|p| p.id.as_str()), Some("iguazu"));
    let on = |s: &[&str]| c.resolve(&s.iter().map(|x| (*x).to_string()).collect::<Vec<_>>()).unwrap().0;
    assert_eq!(on(&["continuum"]), ["iguazu"]);
    assert_eq!(on(&["iguazu", "continuum", "rain"]), ["iguazu", "rain"]);
    assert_eq!(on(&["rain", "!continuum"]), ["rain"]);
}

#[test]
fn every_game_template_generates_an_independent_runnable_package() {
    let root = find_root(Path::new(env!("CARGO_MANIFEST_DIR"))).expect("engine checkout");
    let catalog = Catalog::load(&root).unwrap();
    assert!(catalog.template(scaffold::DEFAULT_TEMPLATE).is_some());
    let games = tmp("all-templates");
    for template in &catalog.templates {
        let title = "Winter \"Snow\"";
        let game = scaffold::new_game(&catalog, &template.id, title, &games.join(&template.id)).unwrap();
        let read = |name: &str| fs::read_to_string(game.dir.join(name)).unwrap();
        let project: serde_json::Value = serde_json::from_str(&read("Game.fpproject")).unwrap();
        assert_eq!(project["name"], title);
        assert_eq!(project["engine"], "foreplay");
        assert_eq!(project["template"], template.id);
        assert_eq!(project["plugins"], serde_json::json!(catalog.resolve(&template.plugins).unwrap().0));
        assert_eq!(project["launch"]["level"], template.level);
        assert_eq!(project["launch"]["spawn"], template.spawn);
        assert!(read("AGENTS.md").contains(&template.id));
        assert_eq!(read("Cargo.lock"), fs::read_to_string(root.join("Cargo.lock")).unwrap());
        let metadata = std::process::Command::new(env!("CARGO"))
            .current_dir(&game.dir)
            .args(["metadata", "--offline", "--format-version", "1", "--no-deps"])
            .output().unwrap();
        assert!(metadata.status.success(), "{}", String::from_utf8_lossy(&metadata.stderr));
        let metadata: serde_json::Value = serde_json::from_slice(&metadata.stdout).unwrap();
        let package = &metadata["packages"][0];
        assert_eq!(package["name"], "winter-snow");
        for target in package["targets"].as_array().unwrap() {
            assert!(Path::new(target["src_path"].as_str().unwrap()).is_file(), "{target}");
        }
        if template.id == scaffold::DEFAULT_TEMPLATE {
            let launch = &project["launch"];
            assert_eq!(launch["level"], "trail-island");
            assert_eq!(launch["spawn"], "trail");
            assert_eq!(launch["graphics"]["floor"], "full");
            assert_eq!(launch["graphics"]["falls"], "gemini");
            for quality in ["fine_shadows", "corner_shade", "bright_woods"] {
                assert_eq!(launch["graphics"][quality], true, "{quality}");
            }
            for id in ["terrain", "rockforge", "flora", "tessera-scatter", "genny", "polyamour", "matsynth",
                "neptune", "foreplay-snow", "island-renderer", "learned-motion", "eris"] {
                assert!(game.plugins.iter().any(|p| p == id), "missing {id}");
            }
            assert_eq!(package["default_run"], "winter-snow");
            assert!(package["targets"].as_array().unwrap().iter().any(|t| t["name"] == "winter-snow-snow"));
            assert!(read("src/main.rs").contains("foreplay_showcase::launch::run_project"));
            assert!(read("play-scripts/smoke.json").contains("\"shot\""));
        }
    }
    fs::remove_dir_all(games).unwrap();
}

#[test]
fn only_one_creator_can_claim_an_empty_directory() {
    let r = fixture("concurrent");
    let catalog = Catalog::load(&r).unwrap();
    let dir = r.join("existing");
    fs::create_dir(&dir).unwrap();
    for name in ["", " ", "..", "a/b", "folder\\game", "line\nbreak"] {
        assert!(scaffold::new_game(&catalog, "sandbox", name, &dir).is_err());
        assert!(dir.read_dir().unwrap().next().is_none());
    }
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let create = |title: &'static str| {
            start.wait();
            scaffold::new_game(&catalog, "sandbox", title, &dir).map(|_| title)
        };
        let one = scope.spawn(move || create("First"));
        let two = scope.spawn(move || create("Second"));
        let winners: Vec<_> = [one.join().unwrap(), two.join().unwrap()].into_iter().flatten().collect();
        assert_eq!(winners.len(), 1);
        let project: serde_json::Value = serde_json::from_str(&fs::read_to_string(dir.join("Game.fpproject")).unwrap()).unwrap();
        assert_eq!(project["name"], winners[0]);
        assert!(fs::read_to_string(dir.join("AGENTS.md")).unwrap().starts_with(&format!("# {}", winners[0])));
    });
}

#[cfg(unix)]
#[test]
fn resolves_parent_aliases_but_does_not_write_through_a_symlink_destination() {
    use std::os::unix::fs::symlink;
    let r = fixture("aliases");
    let catalog = Catalog::load(&r).unwrap();
    let parent = r.join("external/games");
    fs::create_dir_all(&parent).unwrap();
    let link = r.join("alias");
    symlink(&parent, &link).unwrap();
    assert!(scaffold::new_game(&catalog, "sandbox", "No", &link).is_err());
    assert!(parent.read_dir().unwrap().next().is_none());
    let game = scaffold::new_game(&catalog, "sandbox", "Yes", &link.join("My Game")).unwrap();
    assert_eq!(game.dir, parent.join("My Game").canonicalize().unwrap());
    assert!(fs::read_to_string(game.dir.join("Cargo.toml")).unwrap().contains("../../../crates/a"));
}
