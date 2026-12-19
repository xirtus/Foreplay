//! The `WaterShared` uniform slab: a typed port of `packSharedUniforms(cam)`
//! (src/main.js) and of `JetWake` (src/water/JetWake.js), whose `pack()` writes
//! the wake block at [`WAKE_OFFSET`].
//!
//! Float offsets (vec4 = 4 floats), from `WATER_SHARED_WGSL`:
//!
//! | floats | field |
//! | --- | --- |
//! | 0 / 16 / 32 / 48 / 64 / 80 | viewProj, invViewProj, viewMat, projMat, invProjMat, camWorld |
//! | 96 / 112 / 128 | reflMatrix, sunShadowMatrix, floatShadowMatrix |
//! | 144 | camPosTime: eye, elapsed % 3600 |
//! | 148 | camFwdSide: forward, camSide |
//! | 152 | resolutionNearFar |
//! | 156 / 160 | sunDirBias (sun dir, sun shadow bias) / sunColorFloatBias |
//! | 164 | cascadeLengths |
//! | 168 / 172 | shoreWave / shoreParams (extent, wind, -cos swell, -sin swell) |
//! | 176 | waveDampGrid (swell damp, chop damp, gridScale, cellStep) |
//! | 180 / 184 / 188 | absorptionSkyLod / scatterGlint / foamTintCaustic |
//! | 192 / 196 / 200 / 204 | sssParams (w = debug) / foamParams / rockParams (w = impacts flag, -1 inland) / opticsParams |
//! | 208 / 212 / 216 | sprayParams / underParams / underFlags |
//! | 220..252 | impacts[8]: x, z, age, amplitude |
//! | 252..260 | impactSizes: 8 splash radii |
//! | 260..532 | jet wake: jet, jetTrack[33], jetNozzle[17], jetAttitude[17] |

use crate::engine::mat4::{invert, CameraState, Mat4};
pub use crate::water::water_wgsl::{SPRAY_HZ, TRACK_SEGMENTS, WAKE_FLOATS, WAKE_OFFSET, WATER_SHARED_BYTES, WATER_SHARED_FLOATS};

/// The CPU copy of the slab (`sharedF32`). Persistent across frames like the JS
/// array: an inactive wake writes only its flag and leaves the rest stale.
pub type SharedSlab = [f32; WATER_SHARED_FLOATS];

/// A zero-filled slab (`new Float32Array(WATER_SHARED_FLOATS)`).
pub fn new_slab() -> Box<SharedSlab> {
    Box::new([0.0; WATER_SHARED_FLOATS])
}

/// `OceanSurface.params` (the GUI-facing surface parameters). Defaults are the
/// constructor's values; `selectView` and the water presets then modify them.
#[derive(Clone, Debug)]
pub struct SurfaceParams {
    pub shore_wave: [f32; 4],
    pub wave_damp: [f32; 2],
    pub absorption: [f32; 3],
    pub scatter_color: [f32; 3],
    pub foam_tint: [f32; 3],
    pub sss: [f32; 3],
    pub foam: [f32; 4],
    pub rock: [f32; 4],
    pub optics: [f32; 4],
    pub glint: f32,
    pub debug: f32,
    /// -1 above water, 1 below, 0 crossing (main.js sets it from the eye height each frame).
    pub cam_side: f32,
}

impl Default for SurfaceParams {
    fn default() -> Self {
        Self {
            shore_wave: [0.55, 30.0, 1.0, 1.0],
            wave_damp: [26.0, 0.55],
            absorption: [0.40, 0.062, 0.032],
            scatter_color: [0.0, 0.05, 0.08],
            foam_tint: [0.62, 0.78, 0.82],
            sss: [1.6, 0.06, 0.05],
            foam: [0.05, 1.3, 0.2, 0.72],
            rock: [0.0, 0.0, 8.5, 0.0],
            optics: [0.02, 0.06, 0.073, 0.00112],
            glint: 0.6,
            debug: 0.0,
            cam_side: -1.0,
        }
    }
}

/// `surface.getGridParams(camY)` result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridParams {
    pub grid_scale: f32,
    pub cell_step: f32,
}

/// `spray.params` (Spray.js defaults: amount 1, size 1, distance 350).
#[derive(Clone, Copy, Debug)]
pub struct SprayParams {
    pub amount: f32,
    pub size: f32,
    pub distance: f32,
}
impl Default for SprayParams {
    fn default() -> Self { Self { amount: 1.0, size: 1.0, distance: 350.0 } }
}

/// `underwater.params`: one definition lives in [`crate::water::underwater_pass`].
pub use crate::water::underwater_pass::UnderwaterParams;

/// One `floaters.impacts[i]` entry: splash at (x, z) at time `t` (floater clock).
#[derive(Clone, Copy, Debug)]
pub struct Impact {
    pub x: f32,
    pub z: f32,
    pub t: f64,
    pub amp: f32,
    pub size: f32,
}

/// Everything `packSharedUniforms(cam)` reads from the other systems.
#[derive(Clone, Debug)]
pub struct SharedInputs<'a> {
    pub cam: &'a CameraState,
    /// `curW`, `curH`: render size in pixels.
    pub width: f32,
    pub height: f32,
    /// Seconds since the view was selected (`elapsed`).
    pub elapsed: f64,
    /// `sky.sunDir`, `sky.sunColor`, `sky.maxLod` (log2 of the 1024 cube = 10).
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub sky_max_lod: f32,
    /// `shadows.sunMatrix`, `shadows.floatMatrix`, `shadows.sunBias`, `shadows.floatBias`
    /// (floatBias 0 disables the floater shadow).
    pub sun_shadow_matrix: Mat4,
    pub float_shadow_matrix: Mat4,
    pub sun_bias: f32,
    pub float_bias: f32,
    /// `reflection.textureMatrix`, `reflection.active`.
    pub refl_matrix: Mat4,
    pub reflection_active: bool,
    /// `ocean.lengths`, `ocean.params.windSpeed`, `ocean.params.swellDirection` (degrees).
    pub ocean_lengths: [f32; 4],
    pub wind_speed: f32,
    pub swell_direction_deg: f32,
    pub surface: &'a SurfaceParams,
    /// `surface.getGridParams(eye[1])` (call it once per frame before packing).
    pub grid: GridParams,
    /// `shore.extent` (1800 on the island).
    pub shore_extent: f32,
    /// `terrain.causticStrength` and whether the inspected view is Lagoon or inland
    /// (scales it by 0.52, else 0.89).
    pub caustic_strength: f32,
    pub lagoon_or_inland: bool,
    /// `terrain.inland` (rockParams.w = -1).
    pub inland: bool,
    pub spray: SprayParams,
    pub underwater: UnderwaterParams,
    /// `frameFullSubmerged ? camWater - eye[1] : 0`.
    pub full_submerged_depth: f32,
    pub frame_mod64: f32,
    pub near_surface: bool,
    /// `floaters.impacts` and `floaters.time`.
    pub impacts: [Option<Impact>; 8],
    pub impact_time: f64,
}

/// `packSharedUniforms(cam)` minus the final `wake.pack(f)` and upload.
/// Returns `frameHasImpacts`. Call [`JetWake::pack`] afterwards, then upload.
pub fn pack_shared_uniforms(f: &mut SharedSlab, i: &SharedInputs<'_>) -> bool {
    let cam = i.cam;
    let vp = cam.view_proj_reversed_z;
    let view = cam.view;
    let proj = cam.proj_reversed_z;
    let put = |f: &mut SharedSlab, m: &Mat4, o: usize| f[o..o + 16].copy_from_slice(m);
    put(f, &vp, 0);
    put(f, &invert(&vp), 16);
    put(f, &view, 32);
    put(f, &proj, 48);
    put(f, &invert(&proj), 64);
    put(f, &invert(&view), 80);
    put(f, &i.refl_matrix, 96);
    put(f, &i.sun_shadow_matrix, 112);
    put(f, &i.float_shadow_matrix, 128);

    let eye = cam.eye;
    let fwd = cam.forward;
    let grid = i.grid;
    let swell_rad = i.swell_direction_deg as f64 * std::f64::consts::PI / 180.0;
    let sp = i.surface;
    let up = &i.underwater;

    let v = |x: f64| x as f32;
    f[144] = v(eye[0]); f[145] = v(eye[1]); f[146] = v(eye[2]); f[147] = v(i.elapsed % 3600.0);
    f[148] = v(fwd[0]); f[149] = v(fwd[1]); f[150] = v(fwd[2]); f[151] = sp.cam_side;
    f[152] = i.width; f[153] = i.height; f[154] = v(cam.near); f[155] = v(cam.far);
    f[156] = i.sun_dir[0]; f[157] = i.sun_dir[1]; f[158] = i.sun_dir[2]; f[159] = i.sun_bias;
    f[160] = i.sun_color[0]; f[161] = i.sun_color[1]; f[162] = i.sun_color[2]; f[163] = i.float_bias;
    f[164..168].copy_from_slice(&i.ocean_lengths);
    f[168..172].copy_from_slice(&sp.shore_wave);
    f[172] = i.shore_extent; f[173] = i.wind_speed; f[174] = v(-swell_rad.cos()); f[175] = v(-swell_rad.sin());
    f[176] = sp.wave_damp[0]; f[177] = sp.wave_damp[1]; f[178] = grid.grid_scale; f[179] = grid.cell_step;
    f[180] = sp.absorption[0]; f[181] = sp.absorption[1]; f[182] = sp.absorption[2]; f[183] = i.sky_max_lod;
    f[184] = sp.scatter_color[0]; f[185] = sp.scatter_color[1]; f[186] = sp.scatter_color[2]; f[187] = sp.glint;
    f[188] = sp.foam_tint[0]; f[189] = sp.foam_tint[1]; f[190] = sp.foam_tint[2];
    f[191] = v(i.caustic_strength as f64 * if i.lagoon_or_inland { 0.52 } else { 0.89 });
    f[192] = sp.sss[0]; f[193] = sp.sss[1]; f[194] = sp.sss[2]; f[195] = sp.debug;
    f[196..200].copy_from_slice(&sp.foam);
    f[200..204].copy_from_slice(&sp.rock);
    f[204] = sp.optics[0]; f[205] = sp.optics[1]; f[206] = sp.optics[2];
    // The aerial view crosses only a small fraction of the sea mist.
    f[207] = v(sp.optics[3] as f64 / (1.0 + eye[1].max(0.0) * 0.024));
    let px_scale = (i.height as f64 * 0.5) / (cam.fov_y * 0.5).tan();
    f[208] = i.spray.amount; f[209] = i.spray.size; f[210] = i.spray.distance; f[211] = v(px_scale);
    f[212] = up.scattering; f[213] = up.shafts; f[214] = up.shaft_range; f[215] = up.meniscus;
    f[216] = i.full_submerged_depth;
    f[217] = i.frame_mod64; f[218] = if i.near_surface { 1.0 } else { 0.0 }; f[219] = if i.reflection_active { 1.0 } else { 0.0 };

    let mut has_impacts = false;
    let mut impact_end = 0.0; // uw5-surf: live `hasImpacts = i + 1` (the WGSL loops to it)
    for (k, e) in i.impacts.iter().enumerate() {
        let age = e.map_or(1e9, |e| i.impact_time - e.t);
        let amp = if age < 30.0 { e.map_or(0.0, |e| e.amp) } else { 0.0 };
        if amp > 0.0 {
            has_impacts = true;
            impact_end = (k + 1) as f32;
        }
        let base = 220 + k * 4;
        f[base] = e.map_or(0.0, |e| e.x);
        f[base + 1] = e.map_or(0.0, |e| e.z);
        f[base + 2] = v(age);
        f[base + 3] = amp;
        f[252 + k] = e.map_or(1.0, |e| e.size);
    }
    f[203] = if i.inland { -1.0 } else if has_impacts { if crate::build::current().is_live() { impact_end } else { 1.0 } } else { 0.0 };
    has_impacts
}

/// Fixed-distance track spacing (m), `TRACK_STEP`.
pub const TRACK_STEP: f64 = 1.5;

/// `Trail`: samples at fixed intervals, interpolated across every crossed
/// interval, output shifted by the fractional head step. Storage is f32 like
/// the JS `Float32Array`s; the fraction is an f64 like a JS number.
#[derive(Clone, Debug)]
pub struct Trail {
    pub knots: Vec<f32>,
    pub latest: [f32; 4],
    pub fraction: f64,
}

impl Trail {
    pub fn new(segments: usize) -> Self {
        Self { knots: vec![0.0; (segments + 1) * 4], latest: [0.0; 4], fraction: 0.0 }
    }

    /// `seed(x, y, z, w, dx, dz)`.
    pub fn seed(&mut self, x: f64, y: f64, z: f64, w: f64, dx: f64, dz: f64) {
        self.fraction = 0.0;
        for i in (0..self.knots.len()).step_by(4) {
            let n = (i / 4) as f64;
            self.knots[i] = (x - dx * n) as f32;
            self.knots[i + 1] = (y - dz * n) as f32;
            self.knots[i + 2] = z as f32;
            self.knots[i + 3] = w as f32;
        }
        self.latest.copy_from_slice(&self.knots[0..4]);
    }

    /// `advance(steps, x, y, z, w)`.
    pub fn advance(&mut self, steps: f64, x: f64, y: f64, z: f64, w: f64) {
        let p = self.latest.map(f64::from);
        self.fraction += steps;
        while self.fraction >= 1.0 {
            self.fraction -= 1.0;
            let t = 1.0 - self.fraction / steps;
            let n = self.knots.len();
            self.knots.copy_within(0..n - 4, 4);
            self.knots[0] = (p[0] + (x - p[0]) * t) as f32;
            self.knots[1] = (p[1] + (y - p[1]) * t) as f32;
            self.knots[2] = (p[2] + (z - p[2]) * t) as f32;
            self.knots[3] = (p[3] + (w - p[3]) * t) as f32;
        }
        self.latest = [x as f32, y as f32, z as f32, w as f32];
    }

    /// `write(out, offset)`.
    pub fn write(&self, out: &mut [f32], offset: usize) {
        out[offset..offset + 4].copy_from_slice(&self.latest);
        let k = &self.knots;
        for i in 4..k.len() {
            out[offset + i] = (k[i] as f64 + (k[i - 4] as f64 - k[i] as f64) * self.fraction) as f32;
        }
    }
}

/// `JetWake`: the curved jet-ski wake track, nozzle spray history and hull
/// attitude history, packed into the shared slab. A default (never updated)
/// wake packs `jet.x = 0`, which every consumer treats as "no wake".
#[derive(Clone, Debug)]
pub struct JetWake {
    pub track: Trail,
    pub nozzle: Trail,
    pub attitude: Trail,
    /// uw5-surf: live `this.water` (sea y, slope along, slope across, pressure).
    pub water: Trail,
    pub active: bool,
    pub spraying: bool,
    pub last_motion: f64,
    pub last_spray: f64,
    /// `this.time` (undefined until the first active update).
    pub time: f64,
    pub speed: f64,
    pub fx: f64,
    pub fz: f64,
}

impl Default for JetWake {
    fn default() -> Self { Self::new() }
}

impl JetWake {
    pub fn new() -> Self {
        let mut w = Self {
            track: Trail::new(TRACK_SEGMENTS),
            nozzle: Trail::new(SPRAY_HZ),
            attitude: Trail::new(SPRAY_HZ),
            water: Trail::new(SPRAY_HZ), // uw5-surf
            active: false,
            spraying: false,
            last_motion: f64::NEG_INFINITY,
            last_spray: f64::NEG_INFINITY,
            time: f64::NAN,
            speed: 0.0,
            fx: 0.0,
            fz: 0.0,
        };
        w.clear();
        w
    }

    /// `clear()`.
    pub fn clear(&mut self) {
        self.active = false;
        self.spraying = false;
        self.last_motion = f64::NEG_INFINITY;
        self.last_spray = f64::NEG_INFINITY;
    }

    /// `update(time, pos, matrix, speed, contact, throttle)`. `matrix` is the
    /// hull's column-major world matrix (Float32Array upstream).
    pub fn update(&mut self, time: f64, pos: [f64; 3], matrix: &Mat4, speed: f64, contact: f64, throttle: f64) {
        self.update_hull(time, pos, matrix, speed, contact, throttle, None);
    }

    /// uw5-surf: live `update(time, pos, matrix, speed, contact, throttle, hull)`
    /// (photo `wake`): with a hull, fits the water plane under the paired hull
    /// stations (`hull.desc.samples`, `hull.water`, `hull.vel[1]`) and boosts
    /// the spray pressure on a closing face. `None` is the src update.
    #[allow(clippy::too_many_arguments)]
    pub fn update_hull(&mut self, time: f64, pos: [f64; 3], matrix: &Mat4, speed: f64, contact: f64, throttle: f64, hull: Option<HullWater<'_>>) {
        let m = matrix.map(f64::from);
        let len = m[8].hypot(m[10]);
        let moving = speed > 1.0;
        if len < 1e-4 || (!moving && (!self.active || time - self.last_motion > 7.0)) {
            self.clear();
            return;
        }
        let (x, z, fx, fz) = (pos[0], pos[2], m[8] / len, m[10] / len);
        let power = contact.clamp(0.0, 1.0) * ((speed - 1.0) / 11.0).clamp(0.0, 1.0).max(0.0).sqrt();
        let spray_power = power * (throttle * 1.5).clamp(0.0, 1.0);
        // Keep a unit direction even while airborne. Excess length stores wet contact.
        let (tx, tz) = (fx * (1.0 + power), fz * (1.0 + power));
        // Transform the nozzle centre from jetSkiMesh local coordinates.
        let nx = x + 0.018 * m[4] - 1.675 * m[8];
        let nz = z + 0.018 * m[6] - 1.675 * m[10];
        let ny = pos[1] + 0.018 * m[5] - 1.675 * m[9];

        // Fit on paired hull stations, centred around the saddle. Use local
        // slopes, not world XZ slopes, because samples turn with the rider.
        let (mut sea_y, mut along, mut across, mut pressure) = (pos[1], 0.0, 0.0, spray_power);
        if let Some(h) = hull {
            let (mut zz, mut xx, mut rise) = (0.0, 0.0, 0.0);
            sea_y = 0.0;
            for (i, p) in h.samples.iter().enumerate() {
                let (sx, sz, y) = (p[0], p[2], h.water[4 * i] as f64);
                sea_y += y;
                along += sz * y;
                across += sx * y;
                zz += sz * sz;
                xx += sx * sx;
                rise += h.water[4 * i + 2] as f64;
            }
            let n = h.samples.len() as f64;
            sea_y /= n;
            along = (-0.81f64).max(0.81f64.min(along / zz));
            across = (-0.88f64).max(0.88f64.min(across / xx));
            // Incidence relative to the approaching face and the hull's heave.
            // Coasting still drives spray along the chines after a throttle cut.
            let closing = 0.63 * along * speed + 0.37 * rise / n - h.vel_y;
            pressure = power * (1.0 + 0.51 * 0f64.max(1f64.min(closing * 0.31)));
        }
        let dt = time - self.time;
        let l = self.track.latest;
        let ds = (x - l[0] as f64).hypot(z - l[1] as f64);
        // `dt < 0 || dt > 0.5` is false for NaN (first update), as in JS; a
        // range `contains` would flip that, so keep the comparisons.
        #[allow(clippy::manual_range_contains)]
        let restart = !self.active || dt < 0.0 || dt > 0.5 || ds > 10.0;
        if restart {
            // Start mid-run without connecting teleports or the previous camera shot.
            self.clear();
            if !moving { return; }
            let running = speed >= 4.0;
            self.track.seed(x, z, if running { tx } else { fx }, if running { tz } else { fz }, fx * TRACK_STEP, fz * TRACK_STEP);
            let hz = SPRAY_HZ as f64;
            self.nozzle.seed(nx, nz, ny, if running { spray_power } else { 0.0 }, fx * speed / hz, fz * speed / hz);
            self.attitude.seed(fx, fz, m[9], m[1], 0.0, 0.0);
            self.water.seed(sea_y, along, across, if running { pressure } else { 0.0 }, 0.0, 0.0);
        } else {
            // Stored points do not rotate with the hull at idle. Fade only their
            // strength (length above one), leaving position and direction intact.
            let keep = (-dt * (0.12 + 0.38 * (1.0 - speed / 9.0).max(0.0))).exp();
            let knots = &mut self.track.knots;
            for i in (2..knots.len()).step_by(4) {
                let (a, b) = (knots[i] as f64, knots[i + 1] as f64);
                let length = (a * a + b * b).sqrt();
                let factor = keep + (1.0 - keep) / length.max(1e-6);
                knots[i] = (a * factor) as f32;
                knots[i + 1] = (b * factor) as f32;
            }
            if moving {
                self.track.advance(ds / TRACK_STEP, x, z, tx, tz);
            } else {
                let p = &mut self.track.latest;
                let factor = keep + (1.0 - keep) / (p[2] as f64).hypot(p[3] as f64).max(1e-6);
                p[2] = (p[2] as f64 * factor) as f32;
                p[3] = (p[3] as f64 * factor) as f32;
            }
            let hz = SPRAY_HZ as f64;
            self.nozzle.advance(dt * hz, nx, nz, ny, spray_power);
            self.attitude.advance(dt * hz, fx, fz, m[9], m[1]);
            self.water.advance(dt * hz, sea_y, along, across, pressure);
        }
        if moving { self.last_motion = time; }
        if spray_power.max(pressure) > 0.03 { self.last_spray = time; }
        self.spraying = time - self.last_spray < 1.0;
        self.active = true;
        self.time = time;
        self.speed = speed;
        if moving {
            self.fx = fx;
            self.fz = fz;
        }
    }

    /// `pack(out)`: the wake block at `WAKE_OFFSET`.
    pub fn pack(&self, out: &mut SharedSlab) {
        out[WAKE_OFFSET] = if self.active { 1.0 } else { 0.0 };
        if !self.active { return; }
        out[WAKE_OFFSET + 1] = self.speed as f32;
        out[WAKE_OFFSET + 2] = self.fx as f32;
        out[WAKE_OFFSET + 3] = self.fz as f32;
        self.track.write(out, WAKE_OFFSET + 4);
        let nozzle = WAKE_OFFSET + 4 + self.track.knots.len();
        self.nozzle.write(out, nozzle);
        self.attitude.write(out, nozzle + self.nozzle.knots.len());
    }

    /// uw5-surf: the live `pack` tail, `this.water.write(...)` into
    /// `jetWater` (the [`LIVE_WATER_FLOATS`] floats after the src slab, byte
    /// offset [`WATER_SHARED_BYTES`]). Like `pack`, inactive wakes leave it stale.
    pub fn pack_water(&self, out: &mut [f32; LIVE_WATER_FLOATS]) {
        if self.active {
            self.water.write(out, 0);
        }
    }
}

/// uw5-surf: `jetWater: array<vec4f, SPRAY_HZ + 1>` of the live `WaterShared`.
pub const LIVE_WATER_FLOATS: usize = 4 * (SPRAY_HZ + 1);

/// uw5-surf: the live `hull` argument of `JetWake.update` (`pilot.body`).
#[derive(Clone, Copy)]
pub struct HullWater<'a> {
    /// `hull.desc.samples` (hull-local probe positions).
    pub samples: &'a [[f64; 3]],
    /// `hull.water`: per probe (height, velX, velY, velZ).
    pub water: &'a [f32],
    /// `hull.vel[1]`.
    pub vel_y: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_block_fills_the_slab_exactly() {
        let w = JetWake::new();
        assert_eq!(4 + w.track.knots.len() + w.nozzle.knots.len() + w.attitude.knots.len(), WAKE_FLOATS);
    }

    #[test]
    fn wake_pack_after_two_updates() {
        // Reference from node (src/water/JetWake.js), a hull heading +z at 10 m/s.
        let mut m = crate::engine::mat4::identity();
        m[8] = 0.0; m[10] = 1.0;
        let mut w = JetWake::new();
        w.update(1.0, [0.0, 0.0, 0.0], &m, 10.0, 1.0, 1.0);
        w.update(1.1, [0.0, 0.0, 1.0], &m, 10.0, 1.0, 1.0);
        let mut f = new_slab();
        w.pack(&mut f);
        let o = WAKE_OFFSET;
        let head = [1.0, 10.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.904_534, 0.0, -0.5, 0.0, 1.893_744_5, 0.0, -2.0, 0.0, 1.893_744_5];
        let nozzle = [0.0, -0.675, 0.018, 0.904_534, 0.0, -1.3, 0.018, 0.904_534];
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        assert!(close(&f[o..o + 16], &head), "{:?}", &f[o..o + 16]);
        assert!(close(&f[o + 136..o + 144], &nozzle), "{:?}", &f[o + 136..o + 144]);
        assert!(close(&f[464..472], &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]));
        let sum: f64 = (o..WATER_SHARED_FLOATS).map(|i| f[i] as f64 * (i % 7 + 1) as f64).sum();
        assert!((sum - -2_929.827_491_432_428_4).abs() < 1e-3, "{sum}");
    }
}
