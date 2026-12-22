//! Scene-side authoring and export of sampled Persona controls.

use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use super_persona::ControlTake;

use crate::ForeplayEditorApp;

pub(super) const TAKE: &str = "persona_take";
pub(super) const TAKE_DIGEST: &str = "persona_take_sha256";
pub(super) const TAKE_LOOP: &str = "persona_take_loop";

#[derive(Debug)]
pub(super) struct LoadedTake {
    pub controls: ControlTake,
    pub name: String,
    bytes: Vec<u8>,
}

impl LoadedTake {
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes = ControlTake::read_bytes(path)?;
        let controls = ControlTake::from_bytes(&bytes)?;
        Ok(Self {
            controls,
            name: path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("Control take")
                .into(),
            bytes,
        })
    }

    pub fn open_attached(scene_file: &Path, relative: &str, digest: &str) -> Result<Self, String> {
        let (_, source) = ControlTake::resolve_scene_reference(scene_file, relative, digest)?;
        let bytes = ControlTake::read_bytes(&source)?;
        let controls = ControlTake::from_verified_bytes(&bytes, digest)?;
        Ok(Self {
            controls,
            name: relative.into(),
            bytes,
        })
    }

    pub fn pin(&self, scene_file: &Path) -> Result<(String, String), String> {
        let digest = ControlTake::sha256(&self.bytes);
        let relative = write_pinned_take(scene_file, &self.bytes, &digest)?;
        Ok((relative, digest))
    }

    pub fn with_sample(&self, frame: usize, values: BTreeMap<String, f32>) -> Result<Self, String> {
        let mut controls = self.controls.clone();
        let sample = controls
            .samples
            .get_mut(frame)
            .ok_or("No sample at that frame.")?;
        if sample.keys().ne(values.keys()) {
            return Err("A recorded frame must use the original take's channels.".into());
        }
        if *sample == values {
            return Ok(Self {
                controls,
                name: self.name.clone(),
                bytes: self.bytes.clone(),
            });
        }
        *sample = values;
        let bytes = controls.to_bytes()?;
        Ok(Self {
            controls,
            name: self.name.clone(),
            bytes,
        })
    }
}

pub(super) fn scene_take(node: &IrNode) -> Result<Option<(&str, &str)>, String> {
    let repeat = node.properties.get(TAKE_LOOP);
    if !matches!(repeat, None | Some(IrValue::Bool(_))) {
        return Err("The Persona take loop flag must be a boolean.".into());
    }
    match (node.properties.get(TAKE), node.properties.get(TAKE_DIGEST)) {
        (None, None) if repeat.is_none() => Ok(None),
        (Some(IrValue::String(relative)), Some(IrValue::String(digest))) => {
            Ok(Some((relative, digest)))
        }
        _ => Err("A Persona take must have a relative path and SHA-256 digest.".into()),
    }
}

pub(super) fn validate_scene_take(node: &IrNode, scene_file: &Path) -> Result<(), String> {
    if let Some((relative, digest)) = scene_take(node)? {
        ControlTake::resolve_scene_reference(scene_file, relative, digest)?;
    }
    Ok(())
}

pub(super) fn copy_scene_take(
    node: &mut IrNode,
    from_scene: Option<&Path>,
    to_scene: &Path,
) -> Result<(), String> {
    let Some((relative, digest)) = scene_take(node)? else {
        return Ok(());
    };
    let scene_file =
        from_scene.ok_or("Open the source scene before exporting its Persona take.")?;
    let (_, source) = ControlTake::resolve_scene_reference(scene_file, relative, digest)?;
    let bytes = ControlTake::read_bytes(&source)?;
    let output = write_pinned_take(to_scene, &bytes, digest)?;
    node.properties.insert(TAKE.into(), IrValue::String(output));
    Ok(())
}

pub(super) fn attach(
    app: &mut ForeplayEditorApp,
    id: NodeId,
    take: Option<(String, String, bool)>,
) -> Result<(), String> {
    let node = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&id)
        .ok_or("Select a Persona character first.")?;
    let changes = if let Some((relative, digest, repeat)) = take {
        [
            (TAKE, Some(IrValue::String(relative))),
            (TAKE_DIGEST, Some(IrValue::String(digest))),
            (TAKE_LOOP, Some(IrValue::Bool(repeat))),
        ]
    } else {
        [(TAKE, None), (TAKE_DIGEST, None), (TAKE_LOOP, None)]
    };
    let commands: Vec<_> = changes
        .into_iter()
        .filter_map(|(key, new_value)| {
            let old_value = node.properties.get(key).cloned();
            (old_value != new_value).then(|| EditorCommand::SetProperty {
                node_id: id,
                key: key.into(),
                old_value,
                new_value,
            })
        })
        .collect();
    if !commands.is_empty() {
        app.execute_command(EditorCommand::Batch {
            label: "Change Persona take".into(),
            commands,
        });
    }
    Ok(())
}

fn write_pinned_take(scene_file: &Path, bytes: &[u8], digest: &str) -> Result<String, String> {
    ControlTake::from_verified_bytes(bytes, digest)?;
    let root = scene_file
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()
        .map_err(|error| error.to_string())?;
    let directory = root.join("takes");
    match fs::create_dir(&directory) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(format!("Create scene take folder: {error}")),
    }
    let directory = directory
        .canonicalize()
        .map_err(|error| error.to_string())?;
    if !directory.starts_with(&root) {
        return Err("The scene take folder must stay inside the scene folder.".into());
    }
    let filename = format!("{digest}.json");
    let relative = format!("takes/{filename}");
    let output: PathBuf = directory.join(filename);
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output)
    {
        Ok(mut file) => {
            if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
                drop(file);
                let _ = fs::remove_file(&output);
                return Err(format!("Write Persona take: {error}"));
            }
        }
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            ControlTake::resolve_scene_reference(scene_file, &relative, digest)?;
        }
        Err(error) => return Err(format!("Write Persona take: {error}")),
    }
    Ok(relative)
}
