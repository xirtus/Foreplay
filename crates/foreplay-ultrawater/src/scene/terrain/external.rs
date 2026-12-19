//! Builders `TerrainSystem` imports that other workers port (uw2-props,
//! uw2-jetski). Each stub has the Rust signature the terrain expects and
//! returns empty geometry, so the lead can swap the real ones in at merge.
//! The tiny `routes.js` functions the rock eye cells read are reproduced
//! exactly (they are three constants), so the rock index buffer already
//! matches upstream.

use super::Mesh;

/// A deposit tile of a tiled shore mesh (`{ firstIndex, indexCount, bounds }`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshTile {
    pub first_index: u32,
    pub index_count: u32,
    pub bounds: [f64; 6],
}

/// A mesh with culling tiles (pebbles, wrack, intertidal colonies).
#[derive(Clone, Debug, Default)]
pub struct TiledMesh {
    pub mesh: Mesh,
    pub tiles: Vec<MeshTile>,
}

/// A planted instance (`{ x, y, z, yaw, size, height, bracken? }`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Plant {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f64,
    pub size: f64,
    pub height: f64,
    pub bracken: bool,
}

/// `buildGroves` / `buildRiverGroves` result: instance lists and the templates
/// (detailed + proxy) they draw with.
#[derive(Clone, Debug, Default)]
pub struct Groves {
    pub palms: Vec<Plant>,
    pub scrub: Vec<Plant>,
    pub grass: Vec<Plant>,
    pub close: Mesh,
    pub distant: Mesh,
    pub thicket: Mesh,
    pub low_thicket: Mesh,
    pub bracken: Option<Mesh>,
    pub low_bracken: Option<Mesh>,
    pub marram: Mesh,
}

/// STUB for `buildGroves(heightAt, footprints)` (`src/scene/groves.js`, uw2-props).
pub fn build_groves(_height_at: &dyn Fn(f64, f64) -> f64, _footprints: &[(f64, f64, f64)]) -> Groves {
    Groves::default()
}

/// STUB for `buildRiverGroves(heightAt, riverCenter, riverHalfWidth)` (`src/scene/groves.js`, uw2-props).
pub fn build_river_groves(_height_at: &dyn Fn(f64, f64) -> f64) -> Groves {
    Groves::default()
}

/// STUB for `settleGroves(groves, heightAt, rockPositions, rockModels, inland, meshes)` (`src/scene/groves.js`, uw2-props).
pub fn settle_groves(_groves: &mut Groves, _height_at: &dyn Fn(f64, f64) -> f64, _rock_positions: &[f32], _rock_models: &[f32], _inland: bool, _meshes: Option<&[&[f32]]>) {}

/// STUB for `groveContact(groves, inland)` (`src/scene/groves.js`, uw2-props):
/// 256 x 128 RGBA f32 plant contacts for layer 5 of `uw-rock-boundaries`.
pub fn grove_contact(_groves: &Groves, _inland: bool) -> Vec<f32> {
    vec![0.0; 256 * 128 * 4]
}

/// STUB for `buildPebbles(heightAt, inland, rockField)` (`src/scene/pebbles.js`, uw2-props).
pub fn build_pebbles(_height_at: &dyn Fn(f64, f64) -> f64, _inland: bool, _rock_field: Option<&[f32]>) -> TiledMesh {
    TiledMesh::default()
}

/// STUB for `buildWrack(heightAt, rockField)` (`src/scene/wrack.js`, uw2-props).
pub fn build_wrack(_height_at: &dyn Fn(f64, f64) -> f64, _rock_field: Option<&[f32]>) -> TiledMesh {
    TiledMesh::default()
}

/// STUB for `buildIntertidal(high, models, slots)` (`src/scene/intertidal.js`, uw2-props).
pub fn build_intertidal(_rock: &Mesh, _models: &[f32], _slots: &[usize]) -> TiledMesh {
    TiledMesh::default()
}

/// STUB for `buildReef(heightAt)` + `applyReefVisibility(reef)`
/// (`src/scene/reef.js`, `reefVisibility.js`, uw2-props).
pub fn build_reef(_height_at: &dyn Fn(f64, f64) -> f64) -> Mesh {
    Mesh::default()
}

/// A floater template (`getFloaterTemplate(kind)`: `{ mesh, rough, metal }`).
#[derive(Clone, Debug, Default)]
pub struct FloaterTemplate {
    pub mesh: Mesh,
    /// `mesh.indices` is optional upstream (only the jet ski is indexed).
    pub indexed: bool,
    pub rough: f32,
    pub metal: f32,
}

/// `FLOATER_KINDS` (`src/scene/floaterMeshes.js`).
pub const FLOATER_KINDS: [&str; 4] = ["crate", "barrel", "buoy", "jetski"];

/// STUB for `getFloaterTemplate(kind)` (`src/scene/floaterMeshes.js`, uw2-props/uw2-jetski).
pub fn get_floater_template(_kind: &str) -> FloaterTemplate {
    FloaterTemplate { mesh: Mesh::default(), indexed: false, rough: 0.8, metal: 0.0 }
}

/// STUB for `markJetSkiFabric(mesh, vdata)` (`src/scene/jetSkiFinish.js`, uw2-jetski).
pub fn mark_jet_ski_fabric(_mesh: &Mesh, _vdata: &mut [f32]) {}

/// `surfRockEye(rock)` (`src/scene/routes.js`, owned by uw2-jetski; exact copy).
pub fn surf_rock_eye(x: f64, z: f64) -> [f64; 3] {
    let length = super::js::hypot2(x, z);
    let length = if length == 0.0 { 1.0 } else { length };
    let (ux, uz) = (x / length, z / length);
    [x + ux * 13.0 - uz * 23.0, 7.3, z + uz * 13.0 + ux * 23.0]
}

/// `trackBounds('Beach walk')` (`src/scene/routes.js`, owned by uw2-jetski; exact constant).
pub fn track_bounds_beach_walk() -> [f64; 4] {
    [-38.0, 129.55, 6.0, 129.75]
}

/// `trackPose('Beach walk', time).eye` (`src/scene/routes.js`, owned by uw2-jetski).
/// Only `eye[1]` (1.99, the walking eye height) is used by the terrain; x and z
/// follow upstream's path formula.
pub fn track_pose_beach_walk_eye(time: f64) -> [f64; 3] {
    const BEACH_WALK_SECONDS: f64 = 76.0;
    let rate = std::f64::consts::TAU / BEACH_WALK_SECONDS;
    let phase = (time + 2.0) * rate;
    let x = -16.0 - 22.0 * (0.98 * phase.cos()).asin() / 0.98f64.asin();
    let z = 129.65 - 0.1 * phase.sin();
    [x, 1.99, z]
}
