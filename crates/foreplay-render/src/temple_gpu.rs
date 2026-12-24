//! Coastal Temple Island benchmark, Z-4 in docs/ports/04_console_magic_and_symbolic_math_moonshots.md.
//! The 32 KiB entry stages all six banks. Two 16 KiB entries communicate via a
//! transient hit record. No texture or sampler binding is used in either path.
//! Dispatch `temple` using [temple_workgroups]. One 16×16 group covers 16×16 pixels.
//! Group 0 bindings: 0 packed scene (read storage), 1 frame (uniform), 2 RGBA8
//! output, 3 transient hits, 4 mono audio. Bind only those present in the pass.
mod fit;
mod pack;
pub use pack::{pack_banks, pack_reference};

pub const BANK_BYTES: [usize; 6] = [4096, 6144, 4096, 8192, 8192, 2048];
pub const HIT_BYTES: usize = 48;
pub const AUDIO_SAMPLES: usize = 256;

/// Pixel extent of one workgroup, shared by native dispatch and browser exports.
pub const TILE_SIZE: u32 = 16;

pub const fn temple_workgroups(width: u32, height: u32) -> [u32; 3] {
    [width.div_ceil(TILE_SIZE), height.div_ceil(TILE_SIZE), 1]
}

/// Camera tracks the hero. Coordinates in metres relative to the pier start
/// (0, 2, 24). Yaw is in radians, time in seconds and drive/impact in [0,1].
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct TempleFrame {
    pub width: u32,
    pub height: u32,
    pub time: f32,
    pub yaw: f32,
    pub hero_x: f32,
    pub hero_z: f32,
    pub drive: f32,
    pub impact: f32,
}

macro_rules! shader {
    ($($file:literal),+) => {
        concat!(include_str!("temple_gpu/common.wgsl"), $("\n", include_str!(concat!("temple_gpu/", $file, ".wgsl")),)+ "\n", include_str!("temple_gpu/tile.wgsl"))
    };
}
/// 32 KiB. Bind 0, 1, 2, 4.
pub const FULL_WGSL: &str = shader!("packed_geometry", "geometry", "compressed", "shade", "full");
/// 16 KiB pass one. Bind 0, 1, 3.
pub const GEOMETRY_WGSL: &str = shader!("packed_geometry", "geometry", "trace");
/// 16 KiB pass two. Bind 0, 1, 2, 3, 4.
pub const SHADE_WGSL: &str = shader!("compressed", "shade", "resolve");
/// 16 KiB f32 FFT grid and unquantized scene inputs in storage. Bind
/// `pack_reference` at 0, then 1, 2, 4 as for FULL_WGSL.
pub const REFERENCE_WGSL: &str = shader!("geometry", "reference", "shade", "full");

#[cfg(test)]
mod tests;
