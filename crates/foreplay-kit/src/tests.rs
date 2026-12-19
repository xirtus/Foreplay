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
