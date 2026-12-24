//! Character placement in the Worldcraft scene and handoff to Persona.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, TryRecvError},
};

use bevy_math::{Mat4, Vec3};
use foreplay_ir::{EditorCommand, IrNode, IrScene, IrValue, NodeId};
use foreplay_render::{HardwareDrawItem3D, ImportedPbrTextures};
use std::sync::Arc;
use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

use super::persona_library::{self, CharacterEntry};
use super::persona_live::{self, PersonaLive};
use super::persona_take;
use super::persona_wizard::WizardPanel;
use crate::{
    ForeplayEditorApp,
    persona_live_protocol::Controls,
    persona_studio::{SceneControl, ScenePerson, load_scene_person},
    tabs::viewport_3d::ViewMode3D,
};

const SOURCE: &str = "persona_glb";
pub(crate) const DOCUMENT: &str = "persona_document";
pub(crate) const DOCUMENT_REVISION: &str = "persona_document_revision";
const HEIGHT: f32 = 1.78;

#[derive(Debug, Default)]
pub(crate) struct PersonaSandbox {
    pub default_source: String,
    pub library_folder: Option<PathBuf>,
    library: Vec<CharacterEntry>,
    library_open: bool,
    library_filter: String,
    custom_source: String,
    scene_file_open: bool,
    scene_file: String,
    portable_folder: String,
    scene_file_status: Option<Result<String, String>>,
    inspect_source_open: bool,
    wizard: WizardPanel,
    add_open: bool,
    editing: Option<NodeId>,
    error: Option<String>,
    loading_mesh: Option<(PathBuf, Receiver<Result<ScenePerson, String>>)>,
    queued_person: Option<(usize, PathBuf)>,
    meshes: RefCell<BTreeMap<PathBuf, Result<ScenePerson, String>>>,
    documents: RefCell<BTreeMap<(PathBuf, String, u64), Result<Arc<PersonSource>, String>>>,
    pub live: PersonaLive,
}

#[derive(Debug)]
pub(super) struct PersonSource {
    pub path: PathBuf,
    pub defaults: Controls,
    pub revision: Option<u64>,
}

pub(crate) fn source(node: &IrNode) -> Option<&Path> {
    match node.properties.get(SOURCE) {
        Some(IrValue::String(path)) => Some(Path::new(path)),
        _ => None,
    }
}

pub(crate) fn is_person(node: &IrNode) -> bool {
    node.properties.contains_key(DOCUMENT) || source(node).is_some()
}

pub(crate) fn active_scene_file(app: &ForeplayEditorApp) -> Option<&Path> {
    app.open_scenes
        .get(app.active_scene_index)?
        .file_path
        .as_deref()
        .map(Path::new)
}

pub(super) fn live_inspector_visible(app: &ForeplayEditorApp) -> bool {
    app.persona_sandbox.live.open
        && !app.play_in_editor_running
        && app.persona_sandbox.editing.is_none()
        && app
            .selected_node
            .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
            .is_some_and(is_person)
}

impl PersonaSandbox {
    pub(super) fn resolve(
        &self,
        node: &IrNode,
        scene_file: Option<&Path>,
    ) -> Result<Arc<PersonSource>, String> {
        if let Some(binding) = node.properties.get(DOCUMENT) {
            let IrValue::String(relative) = binding else {
                return Err("Invalid Persona document path.".into());
            };
            let Some(IrValue::I64(revision)) = node.properties.get(DOCUMENT_REVISION) else {
                return Err("The Persona document revision is missing.".into());
            };
            let revision =
                u64::try_from(*revision).map_err(|_| "Invalid Persona document revision.")?;
            let scene_file =
                scene_file.ok_or("Save the scene before using a relative Persona document.")?;
            let key = (scene_file.to_owned(), relative.clone(), revision);
            return self
                .documents
                .borrow_mut()
                .entry(key)
                .or_insert_with(|| {
                    CharacterDocument::resolve_scene_reference(scene_file, relative, revision)
                        .map(|(document, path)| {
                            Arc::new(PersonSource {
                                path,
                                defaults: document.controls().clone(),
                                revision: Some(revision),
                            })
                        })
                        .map_err(|error| format!("Open Persona document {relative}: {error}"))
                })
                .clone();
        }
        let path = source(node).ok_or("The node has no Persona source GLB.")?;
        Ok(Arc::new(PersonSource {
            path: path.to_owned(),
            defaults: BTreeMap::new(),
            revision: None,
        }))
    }

    pub(crate) fn close_character_editor(&mut self) {
        self.editing = None;
    }

    pub(crate) fn refresh_library(&mut self) {
        self.library =
            persona_library::catalog(&self.default_source, self.library_folder.as_deref());
    }

    pub(super) fn library(&self) -> &[CharacterEntry] {
        &self.library
    }

    fn load(&self, path: &Path) -> Result<(), String> {
        self.meshes
            .borrow_mut()
            .entry(path.to_owned())
            .or_insert_with(|| load_scene_person(path))
            .as_ref()
            .map(|_| ())
            .map_err(Clone::clone)
    }

    fn prepare(&mut self, path: &Path, ctx: &egui::Context) -> Result<bool, String> {
        if let Some(result) = self.meshes.get_mut().get(path) {
            return result.as_ref().map(|_| true).map_err(Clone::clone);
        }
        if self.loading_mesh.is_none() {
            let path = path.to_owned();
            let decode_path = path.clone();
            let (send, receive) = mpsc::sync_channel(1);
            let ctx = ctx.clone();
            std::thread::Builder::new()
                .name("persona-character-load".into())
                .spawn(move || {
                    let _ = send.send(load_scene_person(&decode_path));
                    ctx.request_repaint();
                })
                .map_err(|error| format!("Start character import: {error}"))?;
            self.loading_mesh = Some((path, receive));
        }
        Ok(false)
    }

    fn collect_mesh(&mut self) {
        let Some((_, receive)) = &self.loading_mesh else {
            return;
        };
        let result = match receive.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err("Character import stopped unexpectedly.".into()),
        };
        if let Some((path, _)) = self.loading_mesh.take() {
            self.meshes.get_mut().insert(path, result);
        }
    }

    pub(super) fn controls(&self, path: &Path) -> Result<BTreeMap<String, SceneControl>, String> {
        self.load(path)?;
        Ok(self.meshes.borrow()[path]
            .as_ref()
            .map_err(Clone::clone)?
            .controls
            .clone())
    }

    pub(super) fn source_rig(&self, path: &Path) -> Result<(usize, usize), String> {
        self.load(path)?;
        let meshes = self.meshes.borrow();
        let person = meshes[path].as_ref().map_err(Clone::clone)?;
        Ok((person.source_skins, person.source_clips))
    }

    pub(super) fn source_clips(&self, path: &Path) -> Result<Vec<String>, String> {
        self.load(path)?;
        Ok(self.meshes.borrow()[path]
            .as_ref()
            .map_err(Clone::clone)?
            .clip_names
            .clone())
    }

    pub(crate) fn clip_preview_frame(
        &self,
        node: &IrNode,
        scene: usize,
    ) -> Option<&foreplay_player::portable_persona::PersonaClipFrame> {
        self.live
            .clip_review
            .as_ref()?
            .frame(scene, node.id, self.live.revision)
    }

    pub(crate) fn draw_items(
        &self,
        node: &IrNode,
        scene: usize,
        scene_file: Option<&Path>,
        transform: Mat4,
    ) -> Vec<HardwareDrawItem3D> {
        if let Some(frame) = self.clip_preview_frame(node, scene) {
            return frame.meshes.iter().map(|(item, _)| item.clone()).collect();
        }
        let Ok(source) = self.resolve(node, scene_file) else {
            return Vec::new();
        };
        if self.load(&source.path).is_err() {
            return Vec::new();
        }
        self.meshes
            .borrow()
            .get(&source.path)
            .and_then(|mesh| mesh.as_ref().ok())
            .map(|mesh| mesh.draw(transform, &self.live.for_node(scene, node, &source)))
            .unwrap_or_default()
    }

    pub(crate) fn draw_textured_items(
        &self,
        node: &IrNode,
        scene: usize,
        scene_file: Option<&Path>,
        transform: Mat4,
    ) -> Vec<(HardwareDrawItem3D, Option<Arc<ImportedPbrTextures>>)> {
        if let Some(frame) = self.clip_preview_frame(node, scene) {
            return frame.meshes.clone();
        }
        let Ok(source) = self.resolve(node, scene_file) else {
            return Vec::new();
        };
        if self.load(&source.path).is_err() {
            return Vec::new();
        }
        self.meshes
            .borrow()
            .get(&source.path)
            .and_then(|mesh| mesh.as_ref().ok())
            .map(|mesh| mesh.draw_textured(transform, &self.live.for_node(scene, node, &source)))
            .unwrap_or_default()
    }
}

fn library_person_path(app: &ForeplayEditorApp, id: &str) -> Result<PathBuf, String> {
    let path = app
        .persona_sandbox
        .library()
        .iter()
        .find(|entry| entry.id == id)
        .map(|entry| &entry.path)
        .ok_or("Character isn't in this sandbox's library.")?;
    canonical_glb(path)
}

pub(super) fn prepare_library_person(
    app: &mut ForeplayEditorApp,
    id: &str,
    ctx: &egui::Context,
) -> Result<bool, String> {
    if app.play_in_editor_running {
        return Err("Stop Play to place another person.".into());
    }
    let path = library_person_path(app, id)?;
    app.persona_sandbox.prepare(&path, ctx)
}

pub(super) fn place_library_person(
    app: &mut ForeplayEditorApp,
    id: &str,
    ctx: &egui::Context,
) -> Result<NodeId, String> {
    if !prepare_library_person(app, id, ctx)? {
        return Err("Wait for the character to finish loading.".into());
    }
    add_person(app, &library_person_path(app, id)?)
}

fn canonical_glb(path: &Path) -> Result<PathBuf, String> {
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
    {
        return Err("Choose a character GLB.".into());
    }
    let path = path
        .canonicalize()
        .map_err(|error| format!("Open character {}: {error}", path.display()))?;
    if !path.is_file() {
        return Err(format!("Character {} is not a file.", path.display()));
    }
    Ok(path)
}

pub(crate) fn add_person(app: &mut ForeplayEditorApp, path: &Path) -> Result<NodeId, String> {
    let path = canonical_glb(path)?;
    app.persona_sandbox.load(&path)?;
    let name = path
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("Person")
        .to_owned();
    insert_person(
        app,
        name,
        BTreeMap::from([(
            SOURCE.into(),
            IrValue::String(path.to_string_lossy().into_owned()),
        )]),
    )
}

fn add_published_person(app: &mut ForeplayEditorApp, path: &Path) -> Result<NodeId, String> {
    let scene_file = active_scene_file(app).ok_or("Open a saved Foreplay scene first.")?;
    let directory = scene_file
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()
        .map_err(|_| "Open a saved Foreplay scene first.")?;
    let path = path
        .canonicalize()
        .map_err(|error| format!("Open Persona character: {error}"))?;
    let relative = path.strip_prefix(directory).map_err(|_| {
        "Place the character document and its assets in the scene folder to keep the reference portable."
    })?;
    let relative = relative
        .iter()
        .map(|part| part.to_str())
        .collect::<Option<Vec<_>>>()
        .ok_or("The character path must be valid Unicode.")?
        .join("/");
    let document = CharacterDocument::open(&path).map_err(|error| error.to_string())?;
    let (document, source) =
        CharacterDocument::resolve_scene_reference(scene_file, &relative, document.revision())
            .map_err(|error| error.to_string())?;
    app.persona_sandbox.load(&source)?;
    let revision = i64::try_from(document.revision())
        .map_err(|_| "The published revision exceeds the scene format.")?;
    insert_person(
        app,
        document.source().provenance.label.clone(),
        BTreeMap::from([
            (DOCUMENT.into(), IrValue::String(relative)),
            (DOCUMENT_REVISION.into(), IrValue::I64(revision)),
        ]),
    )
}

fn insert_person(
    app: &mut ForeplayEditorApp,
    name: String,
    mut properties: BTreeMap<String, IrValue>,
) -> Result<NodeId, String> {
    let scene = &app.session.tree.active_scene;
    let index = scene
        .nodes
        .keys()
        .map(|node| node.index)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or("Scene has no free node IDs")?;
    let id = NodeId::new(index, 1).ok_or("Invalid character node ID")?;
    let offset = scene.nodes.values().filter(|node| is_person(node)).count() as f32 * 1.3;
    let position = [offset, HEIGHT * 0.5, 1.5];
    properties.insert("position".into(), IrValue::Vec3(position));
    properties.insert("scale".into(), IrValue::Vec3([HEIGHT; 3]));
    app.execute_command(EditorCommand::InsertNode {
        node: IrNode {
            id,
            name,
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            properties,
            groups: vec!["persona".into()],
        },
    });
    if !app.session.tree.active_scene.nodes.contains_key(&id) {
        return Err("Could not place the person in the scene.".into());
    }
    app.selected_node = Some(id);
    frame_character(app, id);
    Ok(id)
}

fn apply_copy(
    app: &mut ForeplayEditorApp,
    id: NodeId,
    path: &Path,
    preserve_controls: bool,
) -> Result<(), String> {
    let path = path
        .canonicalize()
        .map_err(|e| format!("Open edited character: {e}"))?;
    app.persona_sandbox.load(&path)?;
    let scene = &app.session.tree.active_scene;
    let node = scene
        .nodes
        .get(&id)
        .filter(|node| is_person(node))
        .ok_or("The person is no longer in this scene.")?;
    let old_value = node.properties.get(SOURCE).cloned();
    let has_document = node.properties.contains_key(DOCUMENT);
    if old_value.is_none() && !has_document {
        return Err("The person is no longer in this scene.".into());
    }
    let new_value = Some(IrValue::String(path.to_string_lossy().into_owned()));
    if old_value != new_value || has_document {
        let override_property = persona_live::override_property();
        let old_weights = scene.nodes[&id].properties.get(override_property).cloned();
        let new_weights = if preserve_controls {
            let source = app.persona_sandbox.resolve(node, active_scene_file(app))?;
            let weights = persona_live::values_with_document(node, &source)
                .into_iter()
                .map(|(key, value)| (key, IrValue::F64(f64::from(value))))
                .collect::<BTreeMap<_, _>>();
            (!weights.is_empty()).then_some(IrValue::Map(weights))
        } else {
            None
        };
        let mut commands = vec![EditorCommand::SetProperty {
            node_id: id,
            key: SOURCE.into(),
            old_value,
            new_value,
        }];
        for key in [DOCUMENT, DOCUMENT_REVISION] {
            if let Some(old_value) = node.properties.get(key).cloned() {
                commands.push(EditorCommand::SetProperty {
                    node_id: id,
                    key: key.into(),
                    old_value: Some(old_value),
                    new_value: None,
                });
            }
        }
        if old_weights != new_weights {
            commands.push(EditorCommand::SetProperty {
                node_id: id,
                key: override_property.into(),
                old_value: old_weights,
                new_value: new_weights,
            });
        }
        app.execute_command(EditorCommand::Batch {
            label: "Apply Persona copy".into(),
            commands,
        });
    }
    Ok(())
}

pub(super) fn apply_sculpt_copy(
    app: &mut ForeplayEditorApp,
    id: NodeId,
    path: &Path,
) -> Result<(), String> {
    apply_copy(app, id, path, true)
}

fn check_scene_extension(path: &Path) -> Result<(), String> {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("fscn"))
    {
        Ok(())
    } else {
        Err("Choose a Foreplay scene file ending in .fscn.".into())
    }
}

fn save_scene_copy(scene: &IrScene, path: &Path) -> Result<(), String> {
    check_scene_extension(path)?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("Save scene copy: {error}"))?;
    let result = file
        .write_all(scene.to_fscn_string().as_bytes())
        .and_then(|()| file.sync_all());
    if let Err(error) = result {
        drop(file);
        return Err(match std::fs::remove_file(path) {
            Ok(()) => format!("Save scene copy: {error}"),
            Err(cleanup) => {
                format!("Save scene copy: {error}. Removing the incomplete copy failed: {cleanup}")
            }
        });
    }
    Ok(())
}

fn save_active_scene_copy(app: &ForeplayEditorApp, path: &Path) -> Result<(), String> {
    let scene = &app.session.tree.active_scene;
    if scene.nodes.values().any(|node| {
        node.properties.contains_key(DOCUMENT) || node.properties.contains_key(persona_take::TAKE)
    }) {
        let directory = |path: &Path| {
            path.parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
                .canonicalize()
                .ok()
        };
        let original = active_scene_file(app).and_then(directory);
        if original.is_none() || original != directory(path) {
            return Err(
                "Export a portable folder to put this scene and its characters in a new location."
                    .into(),
            );
        }
    }
    save_scene_copy(scene, path)
}

pub(crate) fn export_portable_scene(
    app: &ForeplayEditorApp,
    folder: &Path,
) -> Result<PathBuf, String> {
    let mut scene = app.session.tree.active_scene.clone();
    if !scene.nodes.values().any(is_person) {
        return Err("Add a Persona character before exporting.".into());
    }
    std::fs::create_dir(folder).map_err(|error| format!("Create new portable folder: {error}"))?;
    let result = (|| {
        let scene_path = folder.join("Scene.fscn");
        let assets = folder.join("characters");
        std::fs::create_dir(&assets).map_err(|error| error.to_string())?;
        let mut copied_sources = BTreeMap::<PathBuf, PathBuf>::new();
        let mut copied_documents = BTreeMap::<PathBuf, String>::new();
        for node in scene.nodes.values_mut().filter(|node| is_person(node)) {
            let source = app.persona_sandbox.resolve(node, active_scene_file(app))?;
            persona_take::copy_scene_take(node, active_scene_file(app), &scene_path)?;
            let stem = format!("character-{}-{}", node.id.index, node.id.generation);
            if let Some(IrValue::String(relative)) = node.properties.get(DOCUMENT) {
                let scene_path = active_scene_file(app)
                    .ok_or("Save the scene before exporting its character documents.")?;
                let base = scene_path
                    .parent()
                    .filter(|path| !path.as_os_str().is_empty())
                    .unwrap_or(Path::new("."))
                    .canonicalize()
                    .map_err(|error| format!("Open published character: {error}"))?;
                let path = base.join(relative);
                let exported = if let Some(exported) = copied_documents.get(&path) {
                    exported.clone()
                } else {
                    let document = CharacterDocument::copy_history_to(&path, &assets.join(&stem))
                        .map_err(|error| error.to_string())?;
                    let filename = document
                        .file_name()
                        .and_then(|name| name.to_str())
                        .ok_or("The exported character document needs a valid filename.")?;
                    let exported = format!("characters/{stem}/{filename}");
                    copied_documents.insert(path, exported.clone());
                    exported
                };
                node.properties.remove(SOURCE);
                node.properties
                    .insert(DOCUMENT.into(), IrValue::String(exported));
                continue;
            }
            let asset = if let Some(asset) = copied_sources.get(&source.path) {
                asset.clone()
            } else {
                let asset = assets.join(format!("{stem}.glb"));
                std::fs::copy(&source.path, &asset).map_err(|error| error.to_string())?;
                copied_sources.insert(source.path.clone(), asset.clone());
                asset
            };
            let filename = format!("{stem}.persona.json");
            let document = assets.join(&filename);
            let mut snapshot = CharacterDocument::create(
                &document,
                &asset,
                CharacterSourceProvenance {
                    origin: CharacterSourceOrigin::Local,
                    label: node.name.clone(),
                },
            )
            .map_err(|error| error.to_string())?;
            if !source.defaults.is_empty() {
                snapshot = CharacterDocument::publish_controls(
                    &document,
                    snapshot.revision(),
                    source.defaults.clone(),
                )
                .map_err(|error| error.to_string())?;
            }
            node.properties.remove(SOURCE);
            node.properties.insert(
                DOCUMENT.into(),
                IrValue::String(format!("characters/{filename}")),
            );
            node.properties.insert(
                DOCUMENT_REVISION.into(),
                IrValue::I64(snapshot.revision() as i64),
            );
        }
        save_scene_copy(&scene, &scene_path)?;
        let mut project = foreplay_ir::ProjectSettingsIr::default_project("Persona Scene");
        project.main_scene = "res://Scene.fscn".into();
        std::fs::write(folder.join("Persona.foreplay"), project.to_toml_string())
            .map_err(|error| error.to_string())?;
        Ok(scene_path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(folder);
    }
    result
}

fn check_character_files(
    sandbox: &PersonaSandbox,
    scene: &IrScene,
    scene_path: Option<&Path>,
) -> Result<usize, String> {
    if let Some(path) = scene_path {
        sandbox
            .documents
            .borrow_mut()
            .retain(|(scene_file, _, _), _| scene_file != path);
    }
    let mut checked = 0;
    for node in scene.nodes.values().filter(|node| is_person(node)) {
        let check = || -> Result<(), String> {
            let person = sandbox.resolve(node, scene_path)?;
            canonical_glb(&person.path)?;
            let mut meshes = sandbox.meshes.borrow_mut();
            if meshes.get(&person.path).is_some_and(Result::is_err) {
                meshes.remove(&person.path);
            }
            drop(meshes);
            if let Some(path) = scene_path {
                persona_take::validate_scene_take(node, path)?;
            }
            Ok(())
        };
        check().map_err(|error| format!("{}: {error}", node.name))?;
        checked += 1;
    }
    Ok(checked)
}

pub(super) fn recheck_active_character_files(
    app: &mut ForeplayEditorApp,
    ctx: &egui::Context,
) -> Result<usize, String> {
    let result = check_character_files(
        &app.persona_sandbox,
        &app.session.tree.active_scene,
        active_scene_file(app),
    );
    app.viewport_history_revision = app.viewport_history_revision.wrapping_add(1);
    ctx.request_repaint();
    result
}

pub(super) fn open_scene_copy(app: &mut ForeplayEditorApp, path: &Path) -> Result<usize, String> {
    check_scene_extension(path)?;
    let path = path
        .canonicalize()
        .map_err(|error| format!("Open scene: {error}"))?;
    let path_text = path
        .to_str()
        .ok_or("The scene path must be valid Unicode.")?;
    if let Some(index) = app
        .open_scenes
        .iter()
        .position(|doc| doc.file_path.as_deref() == Some(path_text))
    {
        let scene = if index == app.active_scene_index {
            &app.session.tree.active_scene
        } else {
            &app.open_scenes[index].session.tree.active_scene
        };
        let checked = check_character_files(&app.persona_sandbox, scene, Some(&path))?;
        app.viewport_history_revision = app.viewport_history_revision.wrapping_add(1);
        if app.active_scene_index != index {
            app.switch_to_scene_index(index);
        }
        return Ok(checked);
    }
    let contents =
        std::fs::read_to_string(&path).map_err(|error| format!("Open scene: {error}"))?;
    let scene =
        IrScene::from_fscn_str(&contents).map_err(|error| format!("Open scene: {error:?}"))?;
    let checked = check_character_files(&app.persona_sandbox, &scene, Some(&path))?;
    let index = app.open_scenes.len();
    let mut doc = crate::scene_doc::OpenSceneDoc::new(index, scene, Some(path_text.into()));
    let selected = app
        .selected_node
        .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
        .filter(|node| is_person(node));
    let people = &doc.session.tree.active_scene.nodes;
    doc.selected_node = selected
        .and_then(|node| {
            people
                .get(&node.id)
                .filter(|candidate| is_person(candidate) && candidate.name == node.name)
                .map(|candidate| candidate.id)
        })
        .or_else(|| {
            people
                .values()
                .find(|node| is_person(node))
                .map(|node| node.id)
        });
    app.open_scenes.push(doc);
    app.switch_to_scene_index(index);
    app.view_mode_3d = ViewMode3D::LitPbrAgx;
    if let Some(id) = app.selected_node {
        frame_character(app, id);
    }
    Ok(checked)
}

fn frame_character(app: &mut ForeplayEditorApp, id: NodeId) {
    let Some(node) = app.session.tree.active_scene.nodes.get(&id) else {
        return;
    };
    let Some(IrValue::Vec3(position)) = node.properties.get("position") else {
        return;
    };
    let scale = match node.properties.get("scale") {
        Some(IrValue::Vec3(scale)) if Vec3::from_array(*scale).is_finite() => {
            Vec3::from_array(*scale).abs().max_element()
        }
        _ => HEIGHT,
    };
    app.camera_3d.target = Vec3::from_array(*position);
    app.camera_3d.yaw = 1.28;
    app.camera_3d.pitch = 0.13;
    app.camera_3d.distance = (scale * (2.85 / HEIGHT)).max(1.5);
    app.view_mode_3d = ViewMode3D::LitPbrAgx;
    app.gizmo_mode = crate::camera::GizmoMode::Select;
}

pub(crate) fn focus_first_person(app: &mut ForeplayEditorApp) {
    let target = app
        .session
        .tree
        .active_scene
        .nodes
        .values()
        .filter(|node| is_person(node))
        .find(|node| matches!(node.properties.get("position"), Some(IrValue::Vec3(_))))
        .map(|node| node.id);
    if let Some(id) = target {
        app.selected_node = Some(id);
        frame_character(app, id);
    }
}

pub(crate) fn start_character_workspace(app: &mut ForeplayEditorApp) {
    let starter = app.persona_sandbox.default_source.clone();
    if !starter.is_empty() {
        match canonical_glb(Path::new(&starter)) {
            Ok(path) => {
                app.persona_sandbox.queued_person = Some((app.active_scene_index, path));
                return;
            }
            Err(error) => app.persona_sandbox.error = Some(error),
        }
    }
    app.persona_sandbox.library_open = !app.persona_sandbox.library().is_empty();
    app.persona_sandbox.add_open = !app.persona_sandbox.library_open;
}

pub(super) fn pump_loading(app: &mut ForeplayEditorApp, ctx: &egui::Context) {
    app.persona_sandbox.collect_mesh();
    let Some((scene, path)) = app.persona_sandbox.queued_person.clone() else {
        return;
    };
    if scene != app.active_scene_index || app.play_in_editor_running {
        app.persona_sandbox.queued_person = None;
        return;
    }
    let result = match app.persona_sandbox.prepare(&path, ctx) {
        Ok(false) => return,
        Ok(true) => add_person(app, &path).map(|_| ()),
        Err(error) => Err(error),
    };
    app.persona_sandbox.queued_person = None;
    app.persona_sandbox.error = result.err();
    if app.persona_sandbox.error.is_none() {
        app.persona_sandbox.library_open = false;
        app.persona_sandbox.add_open = false;
    }
}

fn sandbox_dialog<'a>(
    title: &'static str,
    id: &'static str,
    canvas: egui::Rect,
) -> egui::Window<'a> {
    egui::Window::new(title)
        .id(egui::Id::new(id))
        .order(egui::Order::Foreground)
        .pivot(egui::Align2::CENTER_TOP)
        .default_pos(egui::pos2(
            canvas.center().x,
            canvas.top() + canvas.height() * 0.22,
        ))
}

pub(super) fn draw(app: &mut ForeplayEditorApp, ui: &egui::Ui, canvas: egui::Rect) {
    if app.play_in_editor_running {
        return;
    }
    let ctx = ui.ctx();
    let selected = app.selected_node.and_then(|id| {
        let node = app.session.tree.active_scene.nodes.get(&id)?;
        is_person(node).then(|| {
            (
                id,
                app.persona_sandbox.resolve(node, active_scene_file(app)),
            )
        })
    });
    egui::Area::new(egui::Id::new("worldcraft_add_person"))
        .fixed_pos(canvas.left_top() + egui::vec2(8.0, 52.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            super::symbolic_widgets::sexos_glass_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if app.persona_sandbox.queued_person.is_some() {
                        ui.spinner();
                        ui.label("Loading character…");
                    }
                    if ui.button("Add Person").clicked() {
                        app.persona_sandbox.refresh_library();
                        app.persona_sandbox.error = None;
                        app.persona_sandbox.inspect_source_open = false;
                        app.persona_sandbox.library_open =
                            !app.persona_sandbox.library().is_empty();
                        app.persona_sandbox.add_open = !app.persona_sandbox.library_open;
                    }
                    if ui.button("Import Character").clicked() {
                        app.persona_sandbox.error = None;
                        app.persona_sandbox.library_open = false;
                        app.persona_sandbox.inspect_source_open = false;
                        app.persona_sandbox.add_open = true;
                    }
                    if ui.button("Inspect source").clicked() {
                        app.persona_sandbox.editing = None;
                        app.persona_sandbox.library_open = false;
                        app.persona_sandbox.add_open = false;
                        app.persona_sandbox.inspect_source_open = true;
                    }
                    if ui.button("Character Wizard").clicked() {
                        app.persona_sandbox.wizard.open = true;
                    }
                    if ui.button("Frame scene").clicked() {
                        app.camera_3d = crate::camera::Camera3D::default();
                    }
                    if let Some((id, _)) = selected.as_ref()
                        && ui.button("Frame person").clicked()
                    {
                        frame_character(app, *id);
                    }
                    if ui.button("Scene files").clicked() {
                        app.persona_sandbox.scene_file_open = true;
                        app.persona_sandbox.scene_file_status = None;
                    }
                    if selected.is_some() && ui.button("Live Controls").clicked() {
                        app.persona_sandbox.live.open = !app.persona_sandbox.live.open;
                    }
                    if let Some((id, source)) = selected {
                        match source {
                            Ok(source) if ui.button("Edit in Persona").clicked() => {
                                app.persona_sandbox.error = None;
                                app.persona_sandbox.inspect_source_open = false;
                                app.persona_sandbox.editing = Some(id);
                                app.persona_studio_panel
                                    .open_for_scene(source.path.clone(), ctx);
                            }
                            Err(error) => {
                                ui.colored_label(ui.visuals().error_fg_color, error);
                            }
                            _ => {}
                        }
                    }
                    if !app.persona_sandbox.library_open
                        && !app.persona_sandbox.add_open
                        && let Some(error) = &app.persona_sandbox.error
                    {
                        ui.colored_label(ui.visuals().error_fg_color, error);
                    }
                });
            });
        });
    if app.persona_sandbox.library_open {
        let mut open = true;
        let mut selection = None;
        sandbox_dialog("Character Library", "persona_character_library", canvas)
            .open(&mut open)
            .default_width(390.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut app.persona_sandbox.library_filter)
                            .hint_text("Find a character"),
                    );
                    if ui.button("Import Character").clicked() {
                        ui.close();
                        app.persona_sandbox.library_open = false;
                        app.persona_sandbox.add_open = true;
                    }
                });
                let filter = app.persona_sandbox.library_filter.trim().to_lowercase();
                egui::ScrollArea::vertical()
                    .max_height(360.0)
                    .show(ui, |ui| {
                        let mut visible = false;
                        for entry in app
                            .persona_sandbox
                            .library()
                            .iter()
                            .filter(|entry| entry.name.to_lowercase().contains(&filter))
                        {
                            visible = true;
                            if ui
                                .push_id(&entry.id, |ui| {
                                    ui.add_enabled(
                                        app.persona_sandbox.queued_person.is_none(),
                                        egui::Button::new(&entry.name),
                                    )
                                })
                                .inner
                                .clicked()
                            {
                                selection = Some(entry.id.clone());
                            }
                        }
                        if !visible {
                            ui.label("No characters match this search.");
                        }
                    });
                if let Some(error) = &app.persona_sandbox.error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
            });
        if let Some(id) = selection {
            match library_person_path(app, &id) {
                Ok(path) => {
                    app.persona_sandbox.error = None;
                    app.persona_sandbox.queued_person = Some((app.active_scene_index, path));
                    ctx.request_repaint();
                }
                Err(error) => app.persona_sandbox.error = Some(error),
            }
        }
        app.persona_sandbox.library_open &= open;
    }
    if app.persona_sandbox.add_open {
        let mut open = true;
        sandbox_dialog("Add Person", "add_person_picker", canvas)
            .open(&mut open)
            .collapsible(false)
            .default_width(400.0)
            .show(ctx, |ui| {
                ui.label("Drop a character GLB or a published Persona document here.");
                if let Some(path) = ctx.input(|input| {
                    input
                        .raw
                        .dropped_files
                        .iter()
                        .map(|file| file.path())
                        .find(|path| {
                            is_character_document(path)
                                || path
                                    .extension()
                                    .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
                        })
                        .map(Path::to_owned)
                }) {
                    app.persona_sandbox.custom_source = path.to_string_lossy().into_owned();
                }
                let source = ui.add(
                    egui::TextEdit::singleline(&mut app.persona_sandbox.custom_source)
                        .hint_text("Character GLB or .persona.json path")
                        .desired_width(f32::INFINITY),
                );
                let submit =
                    source.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
                let ready = app.persona_sandbox.queued_person.is_none()
                    && !app.persona_sandbox.custom_source.trim().is_empty();
                let place = ui.add_enabled(ready, egui::Button::new("Place in scene"));
                if ready && (place.clicked() || submit) {
                    let path = PathBuf::from(app.persona_sandbox.custom_source.trim());
                    if is_character_document(&path) {
                        app.persona_sandbox.error = add_published_person(app, &path).err();
                        if app.persona_sandbox.error.is_none() {
                            ui.close();
                            app.persona_sandbox.add_open = false;
                        }
                    } else {
                        match canonical_glb(&path) {
                            Ok(path) => {
                                app.persona_sandbox.error = None;
                                app.persona_sandbox.queued_person =
                                    Some((app.active_scene_index, path));
                                ctx.request_repaint();
                            }
                            Err(error) => app.persona_sandbox.error = Some(error),
                        }
                    }
                }
                if let Some(error) = &app.persona_sandbox.error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
            });
        app.persona_sandbox.add_open &= open;
    }
    if app.persona_sandbox.scene_file_open {
        let mut open = true;
        sandbox_dialog("Sandbox Scene Files", "persona_scene_files", canvas)
            .open(&mut open)
            .default_width(410.0)
            .show(ctx, |ui| {
                ui.label(
                    "Save a scene copy with your applied edits and links to its character GLBs.",
                );
                ui.add(
                    egui::TextEdit::singleline(&mut app.persona_sandbox.scene_file)
                        .hint_text("Foreplay scene path (.fscn)")
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    if ui.button("Save scene copy").clicked() {
                        let path = Path::new(app.persona_sandbox.scene_file.trim());
                        app.persona_sandbox.scene_file_status = Some(
                            save_active_scene_copy(app, path).map(|()| "Saved scene copy.".into()),
                        );
                    }
                    if ui.button("Open scene").clicked() {
                        let path = PathBuf::from(app.persona_sandbox.scene_file.trim());
                        app.persona_sandbox.scene_file_status =
                            Some(open_scene_copy(app, &path).map(|_| "Opened scene.".into()));
                    }
                });
                ui.separator();
                ui.add(
                    egui::TextEdit::singleline(&mut app.persona_sandbox.portable_folder)
                        .hint_text("New portable folder path")
                        .desired_width(f32::INFINITY),
                );
                if ui.button("Export scene with characters").clicked() {
                    let folder = Path::new(app.persona_sandbox.portable_folder.trim());
                    app.persona_sandbox.scene_file_status = Some(
                        export_portable_scene(app, folder)
                            .map(|path| format!("Exported {}.", path.display())),
                    );
                }
                if ui.button("Check character files").clicked() {
                    app.persona_sandbox.scene_file_status = Some(
                        recheck_active_character_files(app, ctx).map(|count| match count {
                            0 => "The scene has no characters to check.".into(),
                            1 => "Checked the character's files.".into(),
                            _ => format!("Checked files for {count} characters."),
                        }),
                    );
                }
                if let Some(status) = &app.persona_sandbox.scene_file_status {
                    match status {
                        Ok(message) => {
                            ui.label(message);
                        }
                        Err(message) => {
                            ui.colored_label(ui.visuals().error_fg_color, message);
                        }
                    }
                }
            });
        app.persona_sandbox.scene_file_open = open;
    }
    if let Some(id) = app.persona_sandbox.editing {
        let mut open = true;
        egui::Window::new("Persona")
            .id(egui::Id::new("persona_sandbox_editor"))
            .open(&mut open)
            .default_width(470.0)
            .vscroll(true)
            .show(ctx, |ui| {
                if let Some(path) = app.persona_studio_panel.saved_scene_copy()
                    && ui.button("Apply saved copy to scene").clicked()
                {
                    app.persona_sandbox.error = apply_copy(app, id, &path, false).err();
                }
                if let Some(error) = &app.persona_sandbox.error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
                app.persona_studio_panel.draw_scene_source(ui);
            });
        if !open {
            app.persona_sandbox.editing = None;
        }
    }
    if app.persona_sandbox.inspect_source_open {
        let mut open = true;
        egui::Window::new("Persona Source")
            .id(egui::Id::new("sandbox_persona_source"))
            .open(&mut open)
            .default_width(470.0)
            .vscroll(true)
            .show(ctx, |ui| {
                app.persona_studio_panel.draw_sandbox_source(ui);
            });
        app.persona_sandbox.inspect_source_open = open;
    }
    if app.persona_sandbox.editing.is_none() {
        persona_live::draw(app, ctx);
    }
    if let Some(path) = app.persona_sandbox.wizard.draw(ctx) {
        let result =
            add_published_person(app, &path).map(|_| "Placed the published character.".into());
        app.persona_sandbox.wizard.set_status(result);
    }
}

fn is_character_document(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".persona.json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    fn click_persona_control(ctx: &egui::Context, app: &mut ForeplayEditorApp, label: &str) {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let mut frame = |events| {
            super::super::run_test_ui(
                ctx,
                egui::RawInput {
                    screen_rect: Some(rect),
                    events,
                    ..Default::default()
                },
                |ui| {
                    super::super::hud_chrome::render_top_transport_bar(app, ui, rect);
                    draw(app, ui, rect);
                },
            )
        };
        let mut bounds = None;
        for _ in 0..3 {
            let output = frame(vec![]);
            if let Some(update) = output.platform_output.accesskit_update {
                bounds = update
                    .nodes
                    .iter()
                    .filter(|(_, node)| node.label().is_some_and(|value| value.starts_with(label)))
                    .find_map(|(_, node)| node.bounds());
            }
            if bounds.is_some() {
                break;
            }
        }
        let bounds = bounds.unwrap_or_else(|| panic!("Missing control {label}"));
        let pos = egui::pos2(
            (bounds.x0 + bounds.x1) as f32 * 0.5,
            (bounds.y0 + bounds.y1) as f32 * 0.5,
        );
        frame(vec![egui::Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            frame(vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            }]);
        }
    }

    #[test]
    fn character_library_accepts_accessibility_activation() {
        use egui::accesskit::{Action, ActionRequest, TreeId};

        let mut app = ForeplayEditorApp::new("Persona Studio");
        app.worldcraft.symbolic = false;
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let mut frame = |events| {
            super::super::run_test_ui(
                &ctx,
                egui::RawInput {
                    screen_rect: Some(rect),
                    events,
                    ..Default::default()
                },
                |ui| draw(&mut app, ui, rect),
            )
        };
        let add_person = (0..3)
            .find_map(|_| {
                frame(vec![])
                    .platform_output
                    .accesskit_update?
                    .nodes
                    .into_iter()
                    .find(|(_, node)| node.label() == Some("Add Person"))
                    .map(|(id, _)| id)
            })
            .expect("Add Person in the accessibility tree");
        frame(vec![egui::Event::AccessKitActionRequest(ActionRequest {
            action: Action::Click,
            target_tree: TreeId::ROOT,
            target_node: add_person,
            data: None,
        })]);
        assert!(app.persona_sandbox.add_open);
    }

    #[test]
    fn addition_and_edited_copy_are_undoable_scene_changes() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("foreplay-person-{stamp}"));
        std::fs::create_dir(&dir).unwrap();
        let source_path = dir.join("Person.glb");
        let edited_path = dir.join("Person.edited.glb");
        let json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,2,0]}]}"#;
        let positions = [0.0_f32, 0., 0., 1., 0., 0., 0., 2., 0.];
        let glb = gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Borrowed(json),
            bin: Some(Cow::Owned(
                positions.into_iter().flat_map(f32::to_le_bytes).collect(),
            )),
        };
        std::fs::write(&source_path, glb.to_vec().unwrap()).unwrap();
        std::fs::copy(&source_path, &edited_path).unwrap();

        let mut app = ForeplayEditorApp::new("Sandbox");
        assert!(add_person(&mut app, &dir.join("missing.glb")).is_err());
        assert!(app.session.tree.active_scene.nodes.is_empty());
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        app.worldcraft.symbolic = false;
        click_persona_control(&ctx, &mut app, "Import Character");
        assert!(app.persona_sandbox.add_open);
        app.persona_sandbox.custom_source = source_path.to_string_lossy().into_owned();
        click_persona_control(&ctx, &mut app, "Place in scene");
        assert_eq!(
            app.persona_sandbox.queued_person.as_ref().unwrap().1,
            source_path.canonicalize().unwrap()
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.persona_sandbox.queued_person.is_some() && std::time::Instant::now() < deadline {
            pump_loading(&mut app, &ctx);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let id = app
            .selected_node
            .expect("Imported character should be selected");
        assert_eq!(app.selected_node, Some(id));
        assert_eq!(app.view_mode_3d, ViewMode3D::LitPbrAgx);
        let framed = app.camera_3d;
        app.camera_3d = crate::camera::Camera3D::default();
        click_persona_control(&ctx, &mut app, "Frame person");
        assert_eq!(app.camera_3d, framed);
        let items = app.persona_sandbox.draw_items(
            &app.session.tree.active_scene.nodes[&id],
            app.active_scene_index,
            None,
            Mat4::IDENTITY,
        );
        assert_eq!(items[0].indices, [0, 1, 2]);
        apply_copy(&mut app, id, &edited_path, false).unwrap();
        assert_eq!(
            source(&app.session.tree.active_scene.nodes[&id]),
            Some(edited_path.canonicalize().unwrap().as_path())
        );
        let snapshot = dir.join("Sandbox.fscn");
        let expected_source = edited_path.canonicalize().unwrap();
        app.execute_command(EditorCommand::SetProperty {
            node_id: id,
            key: persona_live::override_property().into(),
            old_value: None,
            new_value: Some(IrValue::Map(BTreeMap::from([(
                "body/waist".into(),
                IrValue::F64(0.25),
            )]))),
        });
        app.execute_command(EditorCommand::SetProperty {
            node_id: id,
            key: persona_live::override_property().into(),
            old_value: Some(IrValue::Map(BTreeMap::from([(
                "body/waist".into(),
                IrValue::F64(0.25),
            )]))),
            new_value: Some(IrValue::Map(BTreeMap::from([(
                "body/waist".into(),
                IrValue::F64(0.75),
            )]))),
        });
        click_persona_control(&ctx, &mut app, "Undo");
        app.persona_sandbox.scene_file = snapshot.to_string_lossy().into_owned();
        click_persona_control(&ctx, &mut app, "Scene files");
        click_persona_control(&ctx, &mut app, "Save scene copy");
        assert!(matches!(
            &app.persona_sandbox.scene_file_status,
            Some(Ok(_))
        ));
        assert!(save_scene_copy(&IrScene::new("Different"), &snapshot).is_err());
        click_persona_control(&ctx, &mut app, "Open scene");
        assert!(matches!(
            &app.persona_sandbox.scene_file_status,
            Some(Ok(_))
        ));
        let saved_node = &app.session.tree.active_scene.nodes[&id];
        assert_eq!(app.selected_node, Some(id));
        assert_eq!(source(saved_node), Some(expected_source.as_path()));
        let saved_source = app
            .persona_sandbox
            .resolve(saved_node, Some(&snapshot))
            .unwrap();
        assert_eq!(
            app.persona_sandbox
                .live
                .for_node(app.active_scene_index, saved_node, &saved_source)["body/waist"],
            0.25
        );
        let scene_count = app.open_scenes.len();
        open_scene_copy(&mut app, &snapshot).unwrap();
        assert_eq!(app.open_scenes.len(), scene_count);
        let take_fixture = dir.join("Original Take.json");
        let take_bytes = br#"{"schema":"persona.houdini.control-take/1","fps":24,"first_frame":-2,"samples":[{"body/waist":0.1},{"body/waist":0.7}]}"#;
        std::fs::write(&take_fixture, take_bytes).unwrap();
        let take = persona_take::LoadedTake::open(&take_fixture).unwrap();
        let (relative, digest) = take.pin(&snapshot).unwrap();
        persona_take::attach(&mut app, id, Some((relative.clone(), digest.clone(), true))).unwrap();
        assert_eq!(
            persona_take::scene_take(&app.session.tree.active_scene.nodes[&id]).unwrap(),
            Some((relative.as_str(), digest.as_str()))
        );
        persona_take::attach(&mut app, id, None).unwrap();
        assert_eq!(
            persona_take::scene_take(&app.session.tree.active_scene.nodes[&id]).unwrap(),
            None
        );
        app.undo();
        assert_eq!(
            persona_take::scene_take(&app.session.tree.active_scene.nodes[&id]).unwrap(),
            Some((relative.as_str(), digest.as_str()))
        );
        let portable = dir.join("Bundle");
        export_portable_scene(&app, &portable).unwrap();
        let relocated = dir.join("Relocated");
        std::fs::rename(&portable, &relocated).unwrap();
        let moved_scene = relocated.join("Scene.fscn");
        open_scene_copy(&mut app, &moved_scene).unwrap();
        let published = &app.session.tree.active_scene.nodes[&id];
        assert_eq!(
            persona_take::scene_take(published).unwrap(),
            Some((relative.as_str(), digest.as_str()))
        );
        assert_eq!(
            published.properties[persona_take::TAKE_LOOP],
            IrValue::Bool(true)
        );
        assert_eq!(
            std::fs::read(relocated.join(&relative)).unwrap(),
            take_bytes
        );
        assert_eq!(std::fs::read(&take_fixture).unwrap(), take_bytes);
        assert!(!published.properties.contains_key(SOURCE));
        let pinned = app
            .persona_sandbox
            .resolve(published, Some(&moved_scene))
            .unwrap();
        assert_eq!(pinned.revision, Some(0));
        assert_eq!(
            std::fs::read(&pinned.path).unwrap(),
            std::fs::read(&edited_path).unwrap()
        );
        assert_eq!(
            app.persona_sandbox
                .live
                .for_node(app.active_scene_index, published, &pinned)["body/waist"],
            0.25
        );
        let items = app.persona_sandbox.draw_items(
            published,
            app.active_scene_index,
            Some(&moved_scene),
            Mat4::IDENTITY,
        );
        assert_eq!(items[0].indices, [0, 1, 2]);
        // Even an already-open tab should detect a missing or changed pinned asset.
        let held_source = relocated.join("Temporarily missing.glb");
        let expected_bytes = std::fs::read(&pinned.path).unwrap();
        std::fs::rename(&pinned.path, &held_source).unwrap();
        assert!(open_scene_copy(&mut app, &moved_scene).is_err());
        click_persona_control(&ctx, &mut app, "Check character files");
        assert!(matches!(
            &app.persona_sandbox.scene_file_status,
            Some(Err(_))
        ));
        std::fs::write(&pinned.path, b"wrong character bytes").unwrap();
        click_persona_control(&ctx, &mut app, "Check character files");
        assert!(matches!(
            &app.persona_sandbox.scene_file_status,
            Some(Err(_))
        ));
        std::fs::copy(&held_source, &pinned.path).unwrap();
        click_persona_control(&ctx, &mut app, "Check character files");
        assert_eq!(
            app.persona_sandbox
                .scene_file_status
                .as_ref()
                .unwrap()
                .as_deref(),
            Ok("Checked the character's files.")
        );
        assert_eq!(app.selected_node, Some(id));
        assert_eq!(std::fs::read(&pinned.path).unwrap(), expected_bytes);
        let published = &app.session.tree.active_scene.nodes[&id];
        assert_eq!(
            app.persona_sandbox
                .live
                .for_node(app.active_scene_index, published, &pinned)["body/waist"],
            0.25
        );
        let IrValue::String(document) = &published.properties[DOCUMENT] else {
            panic!("Missing published document")
        };
        let updated = CharacterDocument::publish_controls(
            &relocated.join(document),
            0,
            BTreeMap::from([("body/waist".into(), 0.75)]),
        )
        .unwrap();
        let exported = dir.join("Re-export");
        let exported_scene = export_portable_scene(&app, &exported).unwrap();
        let exported_scene_ir =
            IrScene::from_fscn_str(&std::fs::read_to_string(&exported_scene).unwrap()).unwrap();
        let exported_node = &exported_scene_ir.nodes[&id];
        let IrValue::String(exported_doc) = &exported_node.properties[DOCUMENT] else {
            panic!("Missing re-exported document")
        };
        assert_eq!(exported_node.properties[DOCUMENT_REVISION], IrValue::I64(0));
        assert_eq!(
            CharacterDocument::open(&exported.join(exported_doc)).unwrap(),
            updated
        );
        let (exported_pin, exported_glb) =
            CharacterDocument::resolve_scene_reference(&exported_scene, exported_doc, 0).unwrap();
        assert!(exported_pin.controls().is_empty());
        assert_eq!(
            std::fs::read(exported_glb).unwrap(),
            std::fs::read(&pinned.path).unwrap()
        );
        std::fs::write(exported.join(&relative), b"edited after export").unwrap();
        let original_scene_index = app.active_scene_index;
        assert!(
            open_scene_copy(&mut app, &exported_scene)
                .unwrap_err()
                .contains("SHA-256")
        );
        assert_eq!(app.active_scene_index, original_scene_index);
        assert!(save_active_scene_copy(&app, &dir.join("Dangling.fscn")).is_err());
        let reference = std::fs::read(&pinned.path).unwrap();
        let checkout =
            foreplay_polyamour::persona_bridge::PersonaSculpt::open(&reference, 0, 0, 0).unwrap();
        let proposal = foreplay_polyamour::persona_bridge::SculptProposal {
            origin: checkout.origin().clone(),
            offsets: vec![foreplay_polyamour::persona_bridge::VertexOffset {
                vertex: 1,
                offset: [0.1, 0.0, 0.0],
            }],
        };
        let proposal_path = relocated.join("sculpt.json");
        let sculpt_path = relocated.join("sculpt.glb");
        std::fs::write(&proposal_path, serde_json::to_vec(&proposal).unwrap()).unwrap();
        assert_eq!(
            super::super::persona_sculpt::bring_back(&mut app, id, &proposal_path, &sculpt_path)
                .unwrap(),
            1
        );
        let sculpted = &app.session.tree.active_scene.nodes[&id];
        let sculpted_source = app
            .persona_sandbox
            .resolve(sculpted, Some(&moved_scene))
            .unwrap();
        assert_eq!(sculpted_source.path, sculpt_path.canonicalize().unwrap());
        assert_eq!(
            persona_live::values_with_document(sculpted, &sculpted_source)["body/waist"],
            0.25
        );
        assert_eq!(std::fs::read(&pinned.path).unwrap(), reference);
        app.undo();
        let restored = &app.session.tree.active_scene.nodes[&id];
        assert_eq!(
            app.persona_sandbox
                .resolve(restored, Some(&moved_scene))
                .unwrap()
                .path,
            pinned.path
        );
        app.switch_to_scene_index(0);
        app.undo();
        app.undo();
        assert_eq!(
            source(&app.session.tree.active_scene.nodes[&id]),
            Some(source_path.canonicalize().unwrap().as_path())
        );
        app.undo();
        assert!(!app.session.tree.active_scene.nodes.contains_key(&id));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn capture_local_sandbox_character() {
        let (Some(source), Some(output)) = (
            std::env::var_os("FOREPLAY_SANDBOX_CAPTURE_SOURCE"),
            std::env::var_os("FOREPLAY_SANDBOX_CAPTURE_PNG"),
        ) else {
            return;
        };
        let mut app = ForeplayEditorApp::new("Sandbox");
        app.populate_starter_scene();
        add_person(&mut app, Path::new(&source)).unwrap();
        let canvas = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(960.0, 600.0));
        let (width, height) = crate::tabs::viewport_3d::pbr_viewport_size(&app, canvas, 2.0);
        let mut gpu =
            crate::tabs::viewport_3d::Viewport3dResidentState::new(app.render_device.as_ref());
        gpu.rays_tier = crate::tabs::viewport_3d::RaysHouseTier::OffForwardPlus;
        let camera = foreplay_render::PerspectiveCamera3D {
            position: app.camera_3d.eye(),
            rotation: bevy_math::Quat::from_rotation_arc(Vec3::NEG_Z, app.camera_3d.forward()),
            fov_y_radians: app.camera_3d.fov_y,
            aspect_ratio: 1.6,
            near: 0.1,
            far: 1000.0,
        };
        let now = std::time::Instant::now();
        gpu.render_viewport_frame(&app, camera, 480, 300);
        let baseline_ms = now.elapsed().as_secs_f64() * 1000.0;
        let now = std::time::Instant::now();
        let frame = gpu
            .render_viewport_frame(&app, camera, width, height)
            .to_vec();
        let detail_ms = now.elapsed().as_secs_f64() * 1000.0;
        if app
            .render_device
            .as_ref()
            .is_some_and(|device| device.is_hardware_accelerated())
        {
            assert_eq!((width, height), (1120, 700));
        }
        println!(
            "Persona viewport 480×300 {baseline_ms:.1} ms, {width}×{height} {detail_ms:.1} ms, GPU={}",
            gpu.used_hardware_gpu
        );
        drop(gpu);
        app.undo();
        let mut gpu =
            crate::tabs::viewport_3d::Viewport3dResidentState::new(app.render_device.as_ref());
        gpu.rays_tier = crate::tabs::viewport_3d::RaysHouseTier::OffForwardPlus;
        let empty = gpu.render_viewport_frame(&app, camera, width, height);
        let changed_pixels = frame
            .chunks_exact(4)
            .zip(empty.chunks_exact(4))
            .filter(|(a, b)| a[..3] != b[..3])
            .count();
        assert!(
            changed_pixels > 2_000,
            "Person only changed {changed_pixels} pixels"
        );
        image::save_buffer(output, &frame, width, height, image::ColorType::Rgba8).unwrap();
    }

    #[test]
    #[ignore = "native GPU capture and timing for a local character GLB"]
    fn capture_character_studio_lighting() {
        use crate::tabs::viewport_3d::{RaysHouseTier, Viewport3dResidentState};
        use foreplay_render::unified_pipeline::UnifiedReadbackMode;

        let source = std::env::var_os("FOREPLAY_SANDBOX_CAPTURE_SOURCE").unwrap();
        let output = PathBuf::from(std::env::var_os("FOREPLAY_SANDBOX_CAPTURE_FOLDER").unwrap());
        std::fs::create_dir(&output).unwrap();
        let mut app = ForeplayEditorApp::new("Character lighting comparison");
        let person = add_person(&mut app, Path::new(&source)).unwrap();
        assert!(
            app.render_device
                .as_ref()
                .unwrap()
                .is_hardware_accelerated()
        );
        let full_body_camera = app.camera_3d;
        let head_camera = crate::camera::Camera3D {
            target: Vec3::new(0.0, 1.55, 1.5),
            distance: 0.84,
            ..full_body_camera
        };
        let mut receipt = BTreeMap::new();
        let node = &app.session.tree.active_scene.nodes[&person];
        let source_parts = app
            .persona_sandbox
            .draw_textured_items(node, 0, None, Mat4::IDENTITY)
            .len();
        for (shot_name, pose, width, height) in [
            ("full body", full_body_camera, 640, 400),
            ("head study", head_camera, 1120, 700),
        ] {
            for (lighting_name, studio) in [("world", false), ("studio", true)] {
                app.worldcraft.character_studio_lighting = studio;
                let mut gpu = Viewport3dResidentState::new(app.render_device.as_ref());
                gpu.rays_tier = RaysHouseTier::OffForwardPlus;
                let camera = foreplay_render::PerspectiveCamera3D {
                    position: pose.eye(),
                    rotation: bevy_math::Quat::from_rotation_arc(Vec3::NEG_Z, pose.forward()),
                    fov_y_radians: pose.fov_y,
                    aspect_ratio: width as f32 / height as f32,
                    near: 0.1,
                    far: 1000.0,
                };
                let frame = gpu.render_viewport_frame(&app, camera, width, height);
                image::save_buffer(
                    output.join(format!("{shot_name} - {lighting_name}.png")),
                    frame,
                    width,
                    height,
                    image::ColorType::Rgba8,
                )
                .unwrap();
                assert!(gpu.used_hardware_gpu);
                assert_eq!(gpu.frame_input.draw_items.len(), source_parts);
                gpu.frame_input.config.readback_mode = UnifiedReadbackMode::BlockingCapture;

                let mut samples = Vec::new();
                let mut first_sample: Option<Vec<u8>> = None;
                let mut max_changed_pixels = 0;
                for frame_index in 1..=12 {
                    gpu.frame_input.config.frame_index = frame_index;
                    let start = std::time::Instant::now();
                    let frame = gpu
                        .renderer
                        .render_frame(app.render_device.as_ref(), &gpu.frame_input)
                        .unwrap();
                    let millis = start.elapsed().as_secs_f64() * 1000.0;
                    assert!(frame.used_hardware_gpu);
                    assert_eq!(frame.rgba8.len(), width as usize * height as usize * 4);
                    if frame_index > 2 {
                        samples.push(millis);
                        if let Some(first) = &first_sample {
                            let changed = first
                                .chunks_exact(4)
                                .zip(frame.rgba8.chunks_exact(4))
                                .filter(|(initial, current)| {
                                    (0..3).any(|channel| {
                                        initial[channel].abs_diff(current[channel]) > 2
                                    })
                                })
                                .count();
                            max_changed_pixels = max_changed_pixels.max(changed);
                        } else {
                            first_sample = Some(frame.rgba8);
                        }
                    }
                }
                samples.sort_by(f64::total_cmp);
                receipt.insert(
                    format!("{shot_name} - {lighting_name}"),
                    serde_json::json!({
                        "width": width,
                        "height": height,
                        "draw_items": source_parts,
                        "median_ms": (samples[4] + samples[5]) * 0.5,
                        "slowest_ms": samples[9],
                        "max_static_pixels_changed_over_2_levels": max_changed_pixels,
                        "sorted_frame_times_ms": samples,
                    }),
                );
            }
        }
        let receipt = serde_json::json!({
            "measurement": "warm native renderer wall time including blocking GPU readback, excluding asset decode and UI",
            "adapter": app.adapter_summary(),
            "frames": receipt,
        });
        std::fs::write(
            output.join("render timing.json"),
            serde_json::to_vec_pretty(&receipt).unwrap(),
        )
        .unwrap();
        println!("{receipt}");
    }
}
