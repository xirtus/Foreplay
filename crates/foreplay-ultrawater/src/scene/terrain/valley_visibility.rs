//! Port of `src/scene/valleyVisibility.js` (+ `valleyVisibilityData.js`,
//! decoded into `data/valley_*.bin` by `tools/rec/terrain_data.mjs`): baked
//! 4-bit occlusion for the inland ground and the cliff plates, written into
//! the green vertex channel.

static GROUND: &[u8] = include_bytes!("data/valley_ground.bin");
static WALLS: &[u8] = include_bytes!("data/valley_walls.bin");

/// `unpack(colors, data, strength)`.
fn unpack(colors: &mut [f32], data: &[u8], strength: f64) {
    assert_eq!(colors.len().div_ceil(6), data.len(), "Rebake valley visibility after changing the meshes");
    for v in 0..colors.len() / 3 {
        let blocked = (data[v >> 1] >> ((v & 1) * 4)) & 15;
        colors[3 * v + 1] = (1.0 - blocked as f64 * (strength / 15.0)) as f32;
    }
}

/// `applyValleyVisibility(valley, crags)`.
pub fn apply_valley_visibility(valley_colors: &mut [f32], crag_colors: &mut [f32]) {
    unpack(valley_colors, GROUND, 0.44);
    unpack(crag_colors, WALLS, 0.32);
}

/// uw5-rocks: the live build replaces `valleyVisibilityData.js`
/// `walls` with a bake for the live crags (scripts/island/bake-outcrop.mjs,
/// web stage `outcrop` bake, decoded by `tools/live/rocks.mjs` into `data/valley_walls_live.bin`).
static WALLS_LIVE: &[u8] = include_bytes!("data/valley_walls_live.bin");

/// uw5-rocks: `applyValleyVisibility(valley, crags)` of either build. The
/// live valley mesh (web stage `watershed`) is not ported, so the ground
/// keeps the src bake; the live crags take the live wall bake.
pub fn apply_valley_visibility_for(valley_colors: &mut [f32], crag_colors: &mut [f32], build: crate::build::Build) {
    unpack(valley_colors, GROUND, 0.44);
    unpack(crag_colors, if build.is_live() { WALLS_LIVE } else { WALLS }, 0.32);
}
