//! Kotor's MatSynth road layers and CausalField cards share the gutter weight.
//! The card's output feeds tire dynamics and the existing Gaussian contact FX.
use super::world::Edge;
use bevy_math::Vec2;
use foreplay_core::causal_field::{
    ResponseCardGpu128, ResponseCardId, ResponseEnv, ResponsePalette, WorldFieldCell32,
};
use foreplay_gameplay::{ContactPatch, FieldState, Material, MaterialMix, SurfaceResponse};
use std::sync::OnceLock;

static PALETTE: OnceLock<[ResponseCardGpu128; 2]> = OnceLock::new();

pub(super) fn kerb_weight(rim: f32) -> f32 {
    let t = ((rim - 0.70) / 0.30).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn tire(edge: Edge, distance: f32, t: f32, patch: &ContactPatch) -> SurfaceResponse {
    let w = kerb_weight(distance / edge.width(t));
    let station = edge.station(t);
    let seam = 0.35 + 0.65 * (0.5 + 0.5 * (station * 0.37).sin());
    let damp = (0.26 + 0.11 * (station * 0.14 + 0.7).sin()) + w * 0.53;
    let depth = w * w * seam * 0.016;
    let cards = PALETTE.get_or_init(|| {
        let base = ResponsePalette::curated_default();
        let mut road = base.get(ResponseCardId::Granite.as_u16()).gpu;
        road.mech_params[0] = 0.99;
        road.optical_wet = [0.46, 0.092, 0.0, 0.10];
        let mut stone = base.get(ResponseCardId::WetBasalt.as_u16()).gpu;
        stone.mech_params[0] = 0.76;
        stone.optical_wet = [0.68, 0.048, 0.0, 0.11];
        [road, stone]
    });
    let mut cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 16.2);
    cell.set_moisture(damp);
    cell.set_liquid_fraction(w * 0.34);
    cell.set_water_depth_m(depth);
    cell.set_compaction(0.99 - 0.10 * w);
    cell.set_looseness(0.012 + 0.15 * w * (1.0 - damp));
    let env = ResponseEnv {
        humidity: 0.71,
        wind_speed_mps: 2.1,
        precip_rate: 0.09,
        ..Default::default()
    };
    let asphalt = cards[0].evaluate(&cell, &env);
    let stone = cards[1].evaluate(&cell, &env);
    let blend = |a: f32, b: f32| a + (b - a) * w;
    let evaluated_wet = blend(asphalt.wetness, stone.wetness);
    let mut response = SurfaceResponse::evaluate(
        &FieldState {
            mix: MaterialMix::from_pairs(&[(Material::Asphalt, 1.0 - w), (Material::Cobble, w)]),
            moisture: evaluated_wet,
            water_depth: depth,
            water_flow: Vec2::ZERO,
            compaction: cell.compaction(),
            roughness: 0.12 + 0.30 * w,
            ..Default::default()
        },
        patch,
    );
    let grip = blend(asphalt.friction_mu, stone.friction_mu).clamp(0.27, 1.16);
    let scale = grip / response.mu_static_long.max(0.26);
    response.mu_static_long = grip;
    response.mu_static_lat *= scale;
    response.mu_dyn_long *= scale;
    response.mu_dyn_lat *= scale;
    response.shear_strength_pa = blend(asphalt.shear_limit_pa, stone.shear_limit_pa);
    response.support_strength_pa = blend(asphalt.bearing_strength_pa, stone.bearing_strength_pa);
    response.tint = response
        .tint
        .map(|c| c * blend(asphalt.porosity_darken, stone.porosity_darken));
    response.splash = (depth / 0.035).clamp(0.0, 0.75);
    response.dust =
        (response.dust + cell.looseness() * (1.0 - evaluated_wet) * 0.28).clamp(0.0, 1.0);
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kotor_bay::world::Track;
    use bevy_math::Vec3;

    #[test]
    fn wet_limestone_gutter_has_less_grip_and_more_causal_spray() {
        let edge = Edge {
            a: Vec3::ZERO,
            b: Vec3::Z * 6.0,
            kind: Track::Lane,
            distance: 35.2,
            half: 1.7,
            bridge: false,
            tunnel: false,
        };
        let patch = ContactPatch::tire(Vec3::ZERO, 2_900.0, 0.055);
        let crown = tire(edge, 0.0, 0.45, &patch);
        let gutter = tire(edge, edge.width(0.45) * 0.98, 0.45, &patch);
        assert!(gutter.mu_static_long < crown.mu_static_long);
        assert!(gutter.water_depth_m > 0.006 && gutter.splash > 0.17);
        let shallower = Edge {
            distance: 27.0,
            ..edge
        };
        let gutter_at_seam = tire(shallower, shallower.width(0.45) * 0.98, 0.45, &patch);
        assert!(gutter_at_seam.water_depth_m > 0.0 && gutter_at_seam.splash < gutter.splash);
        assert!(gutter.moisture > crown.moisture);
        assert!(gutter.shear_strength_pa > 0.0 && gutter.tint.into_iter().all(f32::is_finite));
    }
}
