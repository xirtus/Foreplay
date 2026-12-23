// SPDX-License-Identifier: MPL-2.0
//! Versioned local Rainline project checkpoint.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_ir::NodeId;
use foreplay_ir::rainline_bank::RainlineBankRecipe;
use foreplay_polyamour::RainlineCavePortalId;
use serde::{Deserialize, Serialize};

use super::water::CreekCheckpoint;

const VERSION: u32 = 1;
const MAX_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CaveSceneSource {
    pub fingerprint: u64,
    pub source: NodeId,
    pub passage: usize,
    pub end: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SavedCavePortal {
    pub id: RainlineCavePortalId,
    pub xz_m: [f32; 2],
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Checkpoint {
    version: u32,
    pub revision: u64,
    pub boulder_xz_m: [f32; 2],
    pub ditch_receiver_xz_m: [f32; 2],
    #[serde(default, skip_serializing_if = "bank_is_default")]
    pub bank_recipe: RainlineBankRecipe,
    #[serde(default)]
    pub cave_portal_xz_m: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cave_scene: Option<CaveSceneSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cave_portals: Option<Vec<SavedCavePortal>>,
    pub creek: CreekCheckpoint,
}

impl Checkpoint {
    pub fn new(
        revision: u64,
        boulder_xz_m: [f32; 2],
        ditch_receiver_xz_m: [f32; 2],
        cave_portal_xz_m: [f32; 2],
        creek: CreekCheckpoint,
    ) -> Self {
        Self {
            version: VERSION,
            revision,
            boulder_xz_m,
            ditch_receiver_xz_m,
            bank_recipe: RainlineBankRecipe::default(),
            cave_portal_xz_m: Some(cave_portal_xz_m),
            cave_scene: None,
            cave_portals: None,
            creek,
        }
    }

    pub fn read(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        if !file.metadata()?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected a Rainline project file",
            ));
        }
        let mut bytes = Vec::new();
        file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Rainline project exceeds the file size limit",
            ));
        }
        let checkpoint: Self = serde_json::from_slice(&bytes)?;
        if checkpoint.version != VERSION || checkpoint.revision == u64::MAX {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported Rainline project version or revision",
            ));
        }
        checkpoint
            .bank_recipe
            .validate()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        if checkpoint.cave_portal_xz_m.is_some() != checkpoint.creek.has_cave() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Rainline cave placement and Neptune state must be saved together",
            ));
        }
        if checkpoint.cave_scene.is_some() != checkpoint.creek.has_stacked_cave() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Rainline FSCN placement and stacked Neptune state must be saved together",
            ));
        }
        if checkpoint.cave_portals.is_some() && checkpoint.cave_scene.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "saved cave portal edits require an FSCN source",
            ));
        }
        Ok(checkpoint)
    }

    pub fn write(&self, path: &Path) -> io::Result<()> {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let parent = path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = path.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Rainline project path needs a file name",
            )
        })?;
        fs::create_dir_all(parent)?;
        let (temp, file) = loop {
            let mut name = name.to_os_string();
            let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            name.push(format!(".{}.{}.tmp", std::process::id(), sequence));
            let temp = parent.join(name);
            match OpenOptions::new().create_new(true).write(true).open(&temp) {
                Ok(file) => break (temp, file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        };
        let result = (|| {
            let mut writer = BufWriter::new(file);
            serde_json::to_writer(&mut writer, self)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            drop(writer);
            fs::rename(&temp, path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }
}

fn bank_is_default(recipe: &RainlineBankRecipe) -> bool {
    recipe == &RainlineBankRecipe::default()
}
