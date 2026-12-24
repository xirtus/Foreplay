// SPDX-License-Identifier: MPL-2.0
//! Local optical and gameplay consumers of the authored inlet's committed bank film.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_core::causal_field::{ResponseEnv, ResponsePalette, WorldField};
use foreplay_gameplay::WorldQuery;
use foreplay_gameplay::surface::{ContactKind, ContactPatch, SurfaceResponse};
use foreplay_player::arbor_showcase::{
    AuthoredCanopyTree, CanopySolarDrying, CanopySolarExposureReceipt, CanopySolarFrame,
    CanopySolarReceiver, GaussianCanopyField,
};

use super::{MstMapJson, OxideCollisionWorld, ParsedFpmMesh, avatar, water};

const RECEIVER_SUN_INTERVAL_S: u64 = 24;
const INLET: Vec2 = Vec2::new(-61.0, 47.4);

#[derive(Debug, Default)]
pub(super) struct Site {
    trees: Vec<AuthoredCanopyTree>,
    to_sun: Vec3,
}

impl Site {
    pub(super) fn has_canopy_solar_input(&self) -> bool {
        !self.trees.is_empty() && self.to_sun.y > 0.0
    }

    pub(super) fn from_map(map: &MstMapJson, meshes: &HashMap<u32, Arc<ParsedFpmMesh>>) -> Self {
        let Some(to_sun) = map
            .lights
            .iter()
            .find(|light| light.light_type == "DirectionalLight")
            .map(|light| Vec3::from_array(light.direction_fp))
            .map(|d| if d.y < 0.0 { -d } else { d })
            .and_then(Vec3::try_normalize)
        else {
            return Self::default();
        };
        if !map.instances.iter().any(|instance| {
            instance.role == "tree" && is_near_inlet(Vec3::from_array(instance.world_pos))
        }) {
            return Self::default();
        }

        let trees = map
            .instances
            .iter()
            .filter_map(|instance| {
                let base = Vec3::from_array(instance.world_pos);
                if instance.role != "tree"
                    || !is_near_inlet(base)
                    || !instance
                        .mesh_name
                        .as_bytes()
                        .windows(4)
                        .any(|segment| segment.eq_ignore_ascii_case(b"pine"))
                {
                    return None;
                }
                let mesh = meshes.get(&instance.mesh_id)?;
                let matrix = Mat4::from_cols_array_2d(&instance.matrix_fp);
                let height = mesh.positions.iter().fold(0.0_f32, |maximum, vertex| {
                    maximum.max(matrix.transform_point3(Vec3::from_array(*vertex)).y - base.y)
                });
                let axis = matrix.transform_vector3(Vec3::Z);
                (height.is_finite() && (1.0..=55.0).contains(&height)).then_some(
                    AuthoredCanopyTree {
                        base_m: base,
                        height_m: height,
                        yaw_rad: axis.x.atan2(axis.z),
                    },
                )
            })
            .take(32)
            .collect();
        Self { trees, to_sun }
    }
}

fn is_near_inlet(point: Vec3) -> bool {
    point.is_finite() && (Vec2::new(point.x, point.z) - INLET).length_squared() < 65.0_f32.powi(2)
}

#[derive(Debug)]
pub(super) struct Watershed {
    canopy: GaussianCanopyField,
    drying: CanopySolarDrying,
    to_sun: Vec3,
    receivers: Vec<CanopySolarReceiver>,
    ticks: u64,
    #[cfg(test)]
    pub(super) last_exposure: Vec<CanopySolarExposureReceipt>,
}

impl Watershed {
    pub(super) fn new(
        collider: &OxideCollisionWorld,
        field: &WorldField,
        wetting: &water::WaterfallWetting,
    ) -> Option<Self> {
        let site = &collider.watershed_site;
        if !site.has_canopy_solar_input() || wetting.receivers().is_empty() {
            return None;
        }
        let species = &foreplay_flora::species::PINE;
        static PINE: OnceLock<foreplay_flora::grow::TreeModel> = OnceLock::new();
        let model = PINE.get_or_init(|| foreplay_flora::grow::grow(species, 71));
        let canopy = GaussianCanopyField::from_authored_trees(&site.trees, model, species, 0.5)?;
        let sample = |point: Vec3| collider.heightfield.sample_height(point.x, point.z);
        let receivers = wetting
            .receivers()
            .iter()
            .filter_map(|&cell| {
                let center = field.cell_center(cell);
                let dx = 0.5 * field.cell_size_m;
                let east = sample(center + dx * Vec3::X)?;
                let west = sample(center - dx * Vec3::X)?;
                let north = sample(center + dx * Vec3::Z)?;
                let south = sample(center - dx * Vec3::Z)?;
                let normal = Vec3::new(west - east, 2.0 * dx, south - north).normalize();
                Some(CanopySolarReceiver {
                    cell,
                    surface_normal: normal,
                    dry_albedo: 0.36,
                })
            })
            .collect();
        Some(Self {
            canopy,
            drying: CanopySolarDrying::new(RECEIVER_SUN_INTERVAL_S as f64, 0.60)?
                .with_subquantum_carry(),
            to_sun: site.to_sun,
            receivers,
            ticks: 0,
            #[cfg(test)]
            last_exposure: Vec::new(),
        })
    }

    /// Called once per local garage tick after any spray transfer. The caller
    /// only enables this clock while Watershed Response is active.
    pub(super) fn advance(
        &mut self,
        field: &mut WorldField,
        palette: &ResponsePalette,
        weather: &ResponseEnv,
    ) -> Option<Vec<CanopySolarExposureReceipt>> {
        self.ticks += 1;
        if !self
            .ticks
            .is_multiple_of(RECEIVER_SUN_INTERVAL_S * foreplay_gameplay::SIM_HZ as u64)
        {
            return None;
        }
        // Use the baked directional sun and current host rain intensity. The
        // irradiance endpoints are authored coefficients, not radiometer data.
        let sunlight = CanopySolarFrame {
            direction_to_sun: self.to_sun,
            direct_normal_irradiance_w_m2: 850.0 * f64::from(1.0 - 0.75 * weather.precip_rate),
            sun_segment_length_m: 75.0,
            year_phase: 0.30,
        };
        self.drying.apply_tick_with_skylight(
            self.ticks,
            &self.canopy,
            field,
            palette,
            weather,
            sunlight,
            150.0 - 95.0 * f64::from(weather.precip_rate),
            &self.receivers,
        )
    }

    #[cfg(test)]
    pub(super) fn crown_count(&self) -> usize {
        self.canopy.crown_count()
    }

    #[cfg(test)]
    pub(super) fn minimum_crown_transmittance(&self, collider: &OxideCollisionWorld) -> f64 {
        collider
            .watershed_site
            .trees
            .iter()
            .filter_map(|tree| {
                self.canopy
                    .sample_segment(tree.base_m, tree.base_m + Vec3::Y * 75.0, 0.30)
            })
            .map(|sample| sample.transmittance)
            .fold(1.0, f64::min)
    }
}

#[derive(Clone, Copy)]
pub(super) struct BankFooting<'a> {
    pub(super) wetting: &'a water::WaterfallWetting,
    pub(super) field: &'a WorldField,
    pub(super) palette: &'a ResponsePalette,
}

impl BankFooting<'_> {
    pub(super) fn acceleration_scale(
        self,
        world: &avatar::World<'_>,
        foot: Vec3,
        speed: Vec3,
    ) -> f32 {
        let Some(ground) = world.collision.heightfield.sample_height(foot.x, foot.z) else {
            return 1.0;
        };
        if (ground - foot.y).abs() > 0.10 {
            return 1.0;
        }
        let coord = self.field.world_to_cell(foot.with_y(ground));
        if self.wetting.receivers().binary_search(&coord).is_err() {
            return 1.0;
        }
        let Some(wet) = self
            .field
            .get_cell(coord)
            .filter(|cell| cell.water_depth_m() > 0.0)
        else {
            return 1.0;
        };
        if (world.ground_below(foot) - ground).abs() > 0.04 {
            return 1.0;
        }
        let patch = ContactPatch {
            center: foot,
            normal: world.normal(foot.x, foot.z),
            area_m2: 0.04,
            load_n: 650.0,
            velocity: speed,
            kind: ContactKind::Foot,
        };
        let mut dry = *wet;
        dry.set_water_depth_m(0.0);
        let wet = SurfaceResponse::evaluate_from_causal_cell(wet, self.palette, &patch).mu_static;
        let dry = SurfaceResponse::evaluate_from_causal_cell(&dry, self.palette, &patch).mu_static;
        (wet / dry.max(0.04)).clamp(0.35, 1.0)
    }
}
