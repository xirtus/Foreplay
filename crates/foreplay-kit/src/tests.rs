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
    put(&r, "templates/sandbox/template.fptemplate", r#"{"id":"sandbox","name":"S","summary":"s","plugins":["tag:sandbox"],"files":"files","level":"lvl","spawn":"plaza","launch":{"width":1280,"render_scale":0.75}}"#);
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
    assert_eq!(proj["launch"]["width"], 1280);
    assert_eq!(proj["launch"]["height"], 900);
    assert_eq!(proj["launch"]["render_scale"], 0.75);
    let guide = fs::read_to_string(dest.join("AGENTS.md")).unwrap();
    assert!(guide.contains("Foreplay") && guide.contains("`Jetpack`") && guide.contains("J: go") && guide.contains("cloth"));
    assert!(dest.join("CLAUDE.md").is_file() && dest.join("src/main.rs").is_file());
    assert!(scaffold::new_game(&c, "sandbox", "My Game!", &dest).is_err(), "never overwrites a game");
}

#[test]
fn names_and_paths() {
    assert_eq!(scaffold::crate_name("My Game!"), "my-game");
    assert_eq!(scaffold::crate_name("3D Run"), "game-3d-run");
    assert_eq!(scaffold::relative(Path::new("/a/games/x"), Path::new("/a")), PathBuf::from("../.."));
    assert_eq!(scaffold::relative(Path::new("/a/b"), Path::new("/a/c/d")), PathBuf::from("../c/d"));
}

#[test]
fn project_diff_detects_missing_mechanics_even_when_the_catalog_has_changed() {
    let root = tmp("project-diff");
    let old = "old/Game.fpproject";
    let new = "new/Game.fpproject";
    put(
        &root,
        old,
        r#"{"file_version":1,"plugins":["swim","old-skate","jetpack","jetpack"]}"#,
    );
    put(
        &root,
        new,
        r#"{"file_version":1,"plugins":["jetpack","new-renderer","swim"]}"#,
    );
    let diff = project::diff_plugins(&root.join(old), &root.join(new)).unwrap();
    assert_eq!(diff.added, ["new-renderer"]);
    assert_eq!(diff.removed, ["old-skate"]);
    assert_eq!(diff.retained, ["jetpack", "swim"]);
}

#[test]
fn project_diff_distinguishes_an_empty_selection_from_runtime_defaults() {
    let root = tmp("project-diff-defaults");
    let old = root.join("old.fpproject");
    let new = root.join("new.fpproject");
    put(&root, "new.fpproject", r#"{"plugins":[]}"#);
    for manifest in [r#"{}"#, r#"{"plugins":null}"#] {
        put(&root, "old.fpproject", manifest);
        let error = project::diff_plugins(&old, &new).unwrap_err();
        assert!(error.contains("old.fpproject") && error.contains("explicit plugin list"));
    }
    put(&root, "old.fpproject", r#"{"file_version":2,"plugins":[]}"#);
    assert!(
        project::diff_plugins(&old, &new)
            .unwrap_err()
            .contains("unsupported project file version 2")
    );
    assert!(project::diff_plugins(&new, &new).unwrap().removed.is_empty());
}

#[test]
fn build_system_map_describes_engine_and_local_systems_in_stable_order() {
    let root = fixture("system-map");
    let game = root.join("games/map-game");
    let project_file = game.join("Game.fpproject");
    put(
        &game,
        "plugins/arena.fplugin",
        r#"{"id":"arena","paths":["src/arena.rs"],"entry":["Arena"]}"#,
    );
    put(
        &game,
        "Game.fpproject",
        r#"{"file_version":1,"name":"Map Game","template":"sandbox","launch":{"spawn":"plaza"},"plugins":["jet","arena"]}"#,
    );
    let map: serde_json::Value =
        serde_json::from_str(&project::system_map(&project_file, &root).unwrap()).unwrap();
    assert_eq!(map["schema_version"], 1);
    assert_eq!(map["project"], "Map Game");
    assert_eq!(map["launch"]["spawn"], "plaza");
    let systems = map["declared_plugins"].as_array().unwrap();
    assert_eq!(systems.len(), 2);
    assert_eq!(systems[0]["id"], "arena");
    assert_eq!(systems[0]["origin"], "project");
    assert_eq!(systems[0]["paths"][0], "src/arena.rs");
    assert_eq!(systems[1]["id"], "jet");
    assert_eq!(systems[1]["origin"], "engine");
    assert_eq!(systems[1]["depends"][0], "base");
}

#[test]
fn build_system_map_fails_on_unknown_or_ambiguous_declarations() {
    let root = fixture("bad-system-map");
    let game = root.join("games/map-game");
    let project_file = game.join("Game.fpproject");
    put(&game, "Game.fpproject", r#"{"plugins":["unknown"]}"#);
    assert!(
        project::system_map(&project_file, &root)
            .unwrap_err()
            .contains("plugin \"unknown\" has no engine or project catalog card")
    );
    put(&game, "plugins/jet.fplugin", r#"{"id":"jet"}"#);
    put(&game, "Game.fpproject", r#"{"plugins":["jet"]}"#);
    assert!(
        project::system_map(&project_file, &root)
            .unwrap_err()
            .contains("plugin \"jet\" appears in both the engine and project catalogs")
    );
}

#[test]
fn renamed_combat_plugin_keeps_existing_projects_and_comparisons_working() {
    let root = fixture("combat-alias");
    let game = root.join("games/compat");
    put(&root, "plugins/tactical-weapons.fplugin", r#"{"id":"tactical-weapons"}"#);
    put(&game, "before.fpproject", r#"{"plugins":["voyager-weapons"]}"#);
    put(&game, "after.fpproject", r#"{"plugins":["tactical-weapons"]}"#);
    let before = game.join("before.fpproject");
    let after = game.join("after.fpproject");
    let diff = project::diff_plugins(&before, &after).unwrap();
    assert_eq!(diff.retained, ["tactical-weapons"]);
    assert!(diff.added.is_empty() && diff.removed.is_empty());
    let map = project::system_map(&before, &root).unwrap();
    assert!(map.contains("tactical-weapons"));
    assert!(!map.contains("voyager-weapons"));
}

#[test]
fn starter_keeps_selection_and_git_pins_across_catalog_updates() {
    let root = fixture("pinned-starter");
    let old_revision = "1111111111111111111111111111111111111111";
    let new_revision = "2222222222222222222222222222222222222222";
    let card = serde_json::json!({
        "id": "flora",
        "status": "external",
        "repo": "https://github.com/example/flora.git",
        "source": {
            "revision": old_revision, "version": "0.1.0",
            "package": "foreplay-flora", "integration": "library"
        }
    }).to_string();
    put(&root, "plugins/flora.fplugin", &card);
    put(&root, "templates/sandbox/files/Cargo.toml.fptmpl", "[dependencies]\n{{system_dependencies}}");
    put(&root, "templates/sandbox/files/src/systems.rs.fptmpl", "{{system_exports}}");
    let catalog = Catalog::load(&root).unwrap();
    let game = root.join("first");
    scaffold::new_game_with_selection(
        &catalog, "sandbox", "First", &game, &["flora".into()], &["jet".into()],
    ).unwrap();

    let manifest = game.join("Game.fpproject");
    let cargo = fs::read_to_string(game.join("Cargo.toml")).unwrap();
    assert!(cargo.contains(&format!("rev = \"{old_revision}\"")));
    assert!(fs::read_to_string(game.join("src/systems.rs")).unwrap().contains("pub use foreplay_flora;"));
    let map: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(game.join("Game.system-map.json")).unwrap()).unwrap();
    let plugins = map["declared_plugins"].as_array().unwrap();
    assert!(plugins.iter().all(|p| p["id"] != "jet"));
    assert!(plugins.iter().any(|p| p["id"] == "flora" && p["source"]["revision"] == old_revision));

    let lock = format!(
        "[[package]]\nname = \"foreplay-flora\"\nversion = \"0.1.0\"\nsource = \"git+https://github.com/example/flora.git?rev={old_revision}#{old_revision}\"\n"
    );
    put(&game, "Cargo.lock", &lock);
    systems::verify_cargo_pins(&manifest, &game.join("Cargo.lock")).unwrap();
    put(&game, "Cargo.lock", &lock.replace(old_revision, new_revision));
    assert!(systems::verify_cargo_pins(&manifest, &game.join("Cargo.lock")).is_err());

    put(&root, "plugins/flora.fplugin", &card.replace(old_revision, new_revision));
    let old_map = project::system_map(&manifest, &root).unwrap();
    assert!(old_map.contains(old_revision) && !old_map.contains(new_revision));
    let next = root.join("next");
    scaffold::new_game_with(&Catalog::load(&root).unwrap(), "sandbox", "Next", &next, &["flora".into()]).unwrap();
    let diff = project::diff_plugins(&manifest, &next.join("Game.fpproject")).unwrap();
    assert_eq!(diff.source_changed, ["flora"]);
}

#[cfg(unix)]
#[test]
fn new_game_writes_engine_paths_relative_to_the_physical_destination() {
    let root = fixture("linked-project");
    let physical = root.join("games/actual");
    fs::create_dir_all(&physical).unwrap();
    std::os::unix::fs::symlink(&physical, root.join("shortcut")).unwrap();
    let game = root.join("shortcut/through-link");
    let catalog = Catalog::load(&root).unwrap();
    scaffold::new_game(&catalog, "sandbox", "Relative Path", &game).unwrap();
    let cargo = fs::read_to_string(game.join("Cargo.toml")).unwrap();
    assert!(cargo.contains("../../../crates/a"), "{cargo}");
    assert!(game.canonicalize().unwrap().join("../../../crates/a").is_dir());
}
