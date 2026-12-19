//! Port of `src/scene/ridgeRunoff.js` (+ `ridgeRunoffData.js`, decoded into
//! `data/ridge_runoff.bin` by `tools/rec/terrain_data.mjs`): baked runoff
//! moisture that darkens indirect light in the highland gullies.

/// `side`: grid points per row.
pub const SIDE: usize = 193;
/// `cellSize` (m).
pub const CELL_SIZE: f64 = 4.0;
/// `runoff`: one unsigned byte per grid point.
pub static RUNOFF: &[u8] = include_bytes!("data/ridge_runoff.bin");

/// `ridgeRunoffVisibility(x, y, z, sky)`.
pub fn ridge_runoff_visibility(x: f64, y: f64, z: f64, sky: f64) -> f64 {
    if y <= 12.0 || sky <= 0.5 {
        return sky;
    }
    let half = (SIDE as f64 - 1.0) / 2.0;
    let u = x / CELL_SIZE + half;
    let v = z / CELL_SIZE + half;
    let edge = SIDE as f64 - 1.0;
    if u < 0.0 || u >= edge || v < 0.0 || v >= edge {
        return sky;
    }
    let (col, row) = (u.floor(), v.floor());
    let (fx, fz) = (u - col, v - row);
    let i = row as usize * SIDE + col as usize;
    let r = |k: usize| RUNOFF[k] as f64;
    let a = r(i) * (1.0 - fx) + r(i + 1) * fx;
    let b = r(i + SIDE) * (1.0 - fx) + r(i + SIDE + 1) * fx;
    let moisture = (a * (1.0 - fz) + b * fz) / 255.0;
    let t = ((y - 12.0) / 8.0).min(1.0);
    sky - (sky - 0.5) * 0.4 * moisture * (t * t * (3.0 - 2.0 * t))
}
