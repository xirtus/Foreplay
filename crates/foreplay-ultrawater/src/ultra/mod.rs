//! The Ultra tier (uw4-beyond): what a native wgpu build can afford that the
//! browser original (Ultra Water, MIT, (c) 2026 Humpalumps) cannot, with no
//! 16 ms JS frame, no WebGPU default limits and no tab memory budget.
//!
//! Desktop stays the faithful port. [`Quality::ultra`](crate::app::frame::Quality::ultra)
//! turns these on; every hook in the upstream ports is marked `// uw4-beyond`.
//!
//! Shipped (each one visibly changes the A/B captures, see the README):
//! - [`Ultra::ocean_angular`]: the camera-centred polar grid gets 2x the
//!   angular and radial steps (4x vertices). Vertex spacing falls from
//!   1.6 % to 0.8 % of the range, so the vertex shader picks one mip finer of
//!   every displacement cascade (`lod` follows the cell size) and the 85 m and
//!   12 m cascades' short crests become geometry instead of normal-map
//!   shading: sharper chop silhouettes and crest/trough asymmetry from the
//!   choppy (Gerstner) offsets. Upstream's shore waves fade their breaker
//!   pitch and orbit compression where `k * cell` gets large, so the steep
//!   breaker face also survives twice as far from the camera.
//! - [`Ultra::supersample`]: the whole frame renders at k x k the output size
//!   and a gamma-correct box filter averages it down. Sun glitter, foam lace
//!   and crest normals are sub-pixel signals that MSAA (opaque pass only)
//!   never touches; upstream also gates its centimetre ripples and foam cells
//!   on the pixel footprint, so a smaller footprint resolves more of them.
//! - [`Ultra::whitecaps`]: deep-water whitecap coverage follows the measured
//!   wind law of Monahan & O'Muircheartaigh (1980) instead of a fixed bias
//!   ([`whitecaps`]): 0.69 % at the island's 9 m/s wind (upstream ~0.1 %).
//!
//! Measured and left at upstream values (no visible change on the water in
//! any of the six A/B views; kept as `--ultra` overrides):
//! [`Ultra::reflection_scale`] (full-size planar reflection),
//! [`Ultra::sun_shadow`] / [`Ultra::float_shadow`] (8192 / 2048 maps) and
//! [`Ultra::spray_emitters`] (400 000 emitters).

pub mod supersample;
pub mod whitecaps;

/// The Ultra tier's settings (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ultra {
    /// Angular steps of the fine ocean grid (upstream `ANGULAR` = 384).
    pub ocean_angular: u32,
    /// Supersampling factor per axis (1 = off).
    pub supersample: u32,
    /// Planar reflection scale (upstream desktop 0.5).
    pub reflection_scale: f32,
    /// Sun shadow map size (upstream desktop 4096).
    pub sun_shadow: u32,
    /// Floater (jet ski) shadow map size (upstream 1024).
    pub float_shadow: u32,
    /// Breaker spray emitters (upstream 150 000).
    pub spray_emitters: usize,
    /// Wind-calibrated deep-water whitecaps ([`whitecaps`]).
    pub whitecaps: bool,
}

impl Ultra {
    /// The shipped Ultra settings.
    pub fn standard() -> Self {
        Self { ocean_angular: 768, supersample: 2, reflection_scale: 0.5, sun_shadow: 4096, float_shadow: 1024, spray_emitters: 150_000, whitecaps: true }
    }
}
