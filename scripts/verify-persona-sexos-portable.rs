// SPDX-License-Identifier: GPL-3.0-only
//! Production character document round trip in the probe's private SexOS folder.

use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use foreplay_ir::{IrScene, IrValue, ProjectSettingsIr};
use foreplay_persona::body_controls::{BodyControlId, BodyControlState};
use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

const GLB: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/Starter.glb"));
const SOURCE: &str = "assets/Starter.glb";
const CHARACTER: &str = "Character.persona.json";
const BLINK: &str = "face/blink_left";
const CLIP: &str = "Forearm flex";
const SEED: &str = "/Seed";
const EXPORTED: &str = "/Exported";
const RELOCATED: &str = "/Relocated";

type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

pub fn open() -> TestResult<(BodyControlState, String)> {
    let relocated = Path::new(RELOCATED);
    let seed = Path::new(SEED);
    let cold = relocated.join("Persona.foreplay").try_exists()?;
    let folder = if cold { relocated } else { seed };
    if !cold && !seed.join("Persona.foreplay").try_exists()? {
        fs::create_dir_all(seed.join("assets"))?;
        write_file(&seed.join(SOURCE), GLB)?;
        CharacterDocument::create(
            &seed.join(CHARACTER),
            &seed.join(SOURCE),
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Persona,
                label: "Licensed clothed MHR starter".into(),
            },
        )?;
        CharacterDocument::publish_controls(
            &seed.join(CHARACTER),
            0,
            BTreeMap::from([(BLINK.into(), 0.25)]),
        )?;
        write_project(seed, 1)?;
    }
    let (document, _) = open_project(folder)?;
    let state = document.body_controls().cloned().unwrap_or_default();
    let height = state.value(BodyControlId::ProportionHeight);
    let revision = document.revision();
    assert_eq!(document.controls().get(BLINK), Some(&0.25));
    if cold {
        assert_eq!(revision, 2);
        assert_eq!(height, 5.0);
        verify_history(relocated, &document)?;
    } else {
        assert_eq!(revision, 1);
        assert_eq!(height, 0.0);
    }
    sex_egui::record(&format!(
        "[persona.silk.project.open] relocated={cold} revision={revision} height_cm={height:+.0} authored_blink=0.25 instance_blink=0.625 source={}",
        document.source().sha256
    ));
    let label = if cold {
        "Relocated project"
    } else {
        "Seed project"
    };
    Ok((state, format!("{label} · revision {revision}")))
}

pub fn save(state: &BodyControlState) -> TestResult<String> {
    let seed = Path::new(SEED);
    let exported = Path::new(EXPORTED);
    let relocated = Path::new(RELOCATED);
    if relocated.try_exists()? {
        return Err("The relocated project already exists".into());
    }
    let (original, _) = open_project(seed)?;
    let document_path = CharacterDocument::copy_history_to(&seed.join(CHARACTER), exported)?;
    let saved = CharacterDocument::publish_body_controls(
        &document_path,
        original.revision(),
        state.clone(),
    )?;
    assert_eq!(saved.body_controls(), Some(state));
    assert_eq!(saved.source(), original.source());
    assert_eq!(saved.controls(), original.controls());
    assert_eq!(open_project(seed)?.0, original);
    write_project(exported, saved.revision())?;
    fs::rename(exported, relocated)?;
    let (reopened, asset) = open_project(relocated)?;
    assert_eq!(reopened, saved);
    verify_history(relocated, &reopened)?;

    let held = asset.with_extension("held");
    fs::rename(&asset, &held)?;
    let missing = open_project(relocated).is_err();
    fs::rename(&held, &asset)?;
    assert!(missing);
    assert_eq!(open_project(relocated)?.0, saved);
    fs::File::open(relocated.join("Persona.foreplay"))?.sync_all()?;
    sex_egui::record(&format!(
        "[persona.silk.project.saved] revision={} height_cm={:+.0} original_preserved=1 history_preserved=1 missing_refused=1 source={}",
        saved.revision(),
        state.value(BodyControlId::ProportionHeight),
        saved.source().sha256
    ));
    Ok(format!(
        "Relocated project saved · revision {}",
        saved.revision()
    ))
}

fn verify_history(folder: &Path, latest: &CharacterDocument) -> TestResult<()> {
    let scene = folder.join("Scene.fscn");
    for (revision, authored) in [(0, None), (1, Some(&0.25))] {
        let (old, _) = CharacterDocument::resolve_scene_reference(&scene, CHARACTER, revision)?;
        assert_eq!(old.source(), latest.source());
        assert_eq!(old.controls().get(BLINK), authored);
        assert!(old.body_controls().is_none());
    }
    Ok(())
}

fn open_project(folder: &Path) -> TestResult<(CharacterDocument, PathBuf)> {
    let project = folder.join("Persona.foreplay");
    let settings = ProjectSettingsIr::from_toml_str(&fs::read_to_string(&project)?)?;
    let scene = settings.main_scene_path(&project)?;
    let ir = IrScene::from_fscn_str(&fs::read_to_string(&scene)?)
        .map_err(|e| format!("scene: {e:?}"))?;
    let node = ir.nodes.values().next().ok_or("Missing Persona node")?;
    let Some(IrValue::String(reference)) = node.properties.get("persona_document") else {
        return Err("Missing relative Persona document".into());
    };
    let Some(IrValue::I64(revision)) = node.properties.get("persona_document_revision") else {
        return Err("Missing pinned Persona revision".into());
    };
    let (document, source) =
        CharacterDocument::resolve_scene_reference(&scene, reference, (*revision).try_into()?)?;
    assert_eq!(document.source().relative_path, SOURCE);
    assert_eq!(
        node.properties.get("persona_clip"),
        Some(&IrValue::String(CLIP.into()))
    );
    let Some(IrValue::Map(controls)) = node.properties.get("persona_live_controls") else {
        return Err("Missing per-instance controls".into());
    };
    assert_eq!(controls.get(BLINK), Some(&IrValue::F64(0.625)));
    Ok((document, source))
}

fn write_project(root: &Path, revision: u64) -> TestResult<()> {
    let mut project = ProjectSettingsIr::default_project("Persona Silk portability check");
    project.main_scene = "res://Scene.fscn".into();
    write_file(
        &root.join("Persona.foreplay"),
        project.to_toml_string().as_bytes(),
    )?;
    let mut scene = IrScene::from_fscn_str("[foreplay_scene name=\"MHR silhouette\" format=1]\n\n[node id=\"1:1\" name=\"MHR\" type=\"MeshInstance3D\" groups=[\"persona\"]]\n").map_err(|e| format!("scene: {e:?}"))?;
    let node = scene
        .nodes
        .values_mut()
        .next()
        .ok_or("Missing Persona node")?;
    node.properties.extend([
        ("persona_document".into(), IrValue::String(CHARACTER.into())),
        (
            "persona_document_revision".into(),
            IrValue::I64(revision.try_into()?),
        ),
        ("persona_clip".into(), IrValue::String(CLIP.into())),
        (
            "persona_live_controls".into(),
            IrValue::Map(BTreeMap::from([(BLINK.into(), IrValue::F64(0.625))])),
        ),
    ]);
    write_file(&root.join("Scene.fscn"), scene.to_fscn_string().as_bytes())
}

fn write_file(path: &Path, bytes: &[u8]) -> TestResult<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}
