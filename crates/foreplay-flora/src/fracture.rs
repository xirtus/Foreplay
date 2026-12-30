// SPDX-License-Identifier: MPL-2.0
//! Dynamic timber fracture and windthrow simulation using circular-section
//! cantilever bending mechanics and `parry3d` 0.31.1 capsule colliders.

use std::f32::consts::PI;

use bevy_math::{Vec2, Vec3};
use parry3d::math::Vector;
use parry3d::shape::Capsule;

use crate::species::{Form, Species};
use crate::world::TrunkCollider;

/// Standard sea-level air density (kg/m³).
const AIR_DENSITY_KG_M3: f32 = 1.225;
/// Dynamic gust amplification factor for flexible cantilevered tree crowns.
const GUST_AMPLIFICATION: f32 = 2.2;
/// Minimum safe trunk radius (m) to guard section-modulus division.
const MIN_RADIUS_M: f32 = 0.01;
/// Safe lower bound on drought-weakened rupture stress relative to green MOR.
const MIN_DROUGHT_FACTOR: f32 = 0.55;

/// Green-wood mechanical properties used for bending fracture evaluation.
#[derive(Clone, Copy, Debug)]
pub struct WoodMechanicalProps {
    /// Modulus of rupture in bending (Pa).
    pub modulus_of_rupture_pa: f32,
    /// Fresh (green) timber density (kg/m³).
    pub density_kg_m3: f32,
    /// Modulus of elasticity in bending (Pa).
    pub elasticity_pa: f32,
    /// Normalized sap hydration in `[0, 1]`.
    pub sap_hydration: f32,
    /// Effective aerodynamic crown drag coefficient.
    pub drag_coeff: f32,
}

impl WoodMechanicalProps {
    /// Mechanical defaults for a botanical [`Species`].
    ///
    /// Dense hardwoods (oak, beech, maple, olive) carry higher bending rupture
    /// strength than lighter softwoods (spruce, pine, fir, birch).
    #[must_use]
    pub fn for_species(sp: &Species) -> Self {
        Self::from_name_and_form(sp.name, sp.form)
    }

    /// Lookup mechanical defaults by lowercase species name (matching
    /// [`TrunkCollider::species`]).
    #[must_use]
    pub fn for_species_name(name: &str) -> Self {
        Self::from_name_and_form(name, Form::Broadleaf)
    }

    fn from_name_and_form(name: &str, fallback_form: Form) -> Self {
        match name {
            "olive" => Self {
                modulus_of_rupture_pa: 70.0e6,
                density_kg_m3: 850.0,
                elasticity_pa: 12.0e9,
                sap_hydration: 0.55,
                drag_coeff: 0.72,
            },
            "beech" => Self {
                modulus_of_rupture_pa: 65.0e6,
                density_kg_m3: 720.0,
                elasticity_pa: 13.0e9,
                sap_hydration: 0.66,
                drag_coeff: 0.82,
            },
            "maple" => Self {
                modulus_of_rupture_pa: 62.0e6,
                density_kg_m3: 660.0,
                elasticity_pa: 11.0e9,
                sap_hydration: 0.65,
                drag_coeff: 0.80,
            },
            "oak" => Self {
                modulus_of_rupture_pa: 60.0e6,
                density_kg_m3: 750.0,
                elasticity_pa: 11.5e9,
                sap_hydration: 0.68,
                drag_coeff: 0.85,
            },
            "douglas fir" => Self {
                modulus_of_rupture_pa: 52.0e6,
                density_kg_m3: 530.0,
                elasticity_pa: 12.0e9,
                sap_hydration: 0.60,
                drag_coeff: 0.78,
            },
            "birch" => Self {
                modulus_of_rupture_pa: 50.0e6,
                density_kg_m3: 620.0,
                elasticity_pa: 10.5e9,
                sap_hydration: 0.64,
                drag_coeff: 0.68,
            },
            "cypress" => Self {
                modulus_of_rupture_pa: 46.0e6,
                density_kg_m3: 510.0,
                elasticity_pa: 9.5e9,
                sap_hydration: 0.58,
                drag_coeff: 0.55,
            },
            "pine" | "stone pine" => Self {
                modulus_of_rupture_pa: 42.0e6,
                density_kg_m3: 500.0,
                elasticity_pa: 9.0e9,
                sap_hydration: 0.62,
                drag_coeff: 0.75,
            },
            "redwood" => Self {
                modulus_of_rupture_pa: 41.0e6,
                density_kg_m3: 450.0,
                elasticity_pa: 8.2e9,
                sap_hydration: 0.72,
                drag_coeff: 0.76,
            },
            "spruce" | "conifer" => Self {
                modulus_of_rupture_pa: 39.0e6,
                density_kg_m3: 450.0,
                elasticity_pa: 8.8e9,
                sap_hydration: 0.64,
                drag_coeff: 0.82,
            },
            "fir" => Self {
                modulus_of_rupture_pa: 38.0e6,
                density_kg_m3: 440.0,
                elasticity_pa: 8.5e9,
                sap_hydration: 0.64,
                drag_coeff: 0.80,
            },
            "hazel" | "bougainvillea" | "hibiscus" | "mastic" | "shrub" => Self {
                modulus_of_rupture_pa: 34.0e6,
                density_kg_m3: 540.0,
                elasticity_pa: 7.0e9,
                sap_hydration: 0.60,
                drag_coeff: 0.65,
            },
            "fern" => Self {
                modulus_of_rupture_pa: 8.0e6,
                density_kg_m3: 300.0,
                elasticity_pa: 1.5e9,
                sap_hydration: 0.80,
                drag_coeff: 0.45,
            },
            _ => match fallback_form {
                Form::Broadleaf => Self {
                    modulus_of_rupture_pa: 55.0e6,
                    density_kg_m3: 680.0,
                    elasticity_pa: 11.0e9,
                    sap_hydration: 0.65,
                    drag_coeff: 0.80,
                },
                Form::Conifer => Self {
                    modulus_of_rupture_pa: 41.0e6,
                    density_kg_m3: 470.0,
                    elasticity_pa: 8.8e9,
                    sap_hydration: 0.63,
                    drag_coeff: 0.78,
                },
                Form::Shrub => Self {
                    modulus_of_rupture_pa: 34.0e6,
                    density_kg_m3: 540.0,
                    elasticity_pa: 7.0e9,
                    sap_hydration: 0.60,
                    drag_coeff: 0.65,
                },
                Form::Fern => Self {
                    modulus_of_rupture_pa: 8.0e6,
                    density_kg_m3: 300.0,
                    elasticity_pa: 1.5e9,
                    sap_hydration: 0.80,
                    drag_coeff: 0.45,
                },
            },
        }
    }
}

/// Effective bending rupture stress (Pa) after drought-driven loss of sap
/// hydration makes the timber more brittle. Always positive and safely bounded
/// to `[0.55, 1.0]` times the base modulus of rupture.
#[must_use]
pub fn effective_rupture_stress(props: &WoodMechanicalProps, drought: f32) -> f32 {
    let base_mor = if props.modulus_of_rupture_pa.is_finite() {
        props.modulus_of_rupture_pa.max(1.0)
    } else {
        1.0
    };
    let d = if drought.is_finite() {
        drought.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sap = if props.sap_hydration.is_finite() {
        props.sap_hydration.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let effective_hydration = sap * (1.0 - 0.70 * d);
    let hydration_deficit = sap - effective_hydration;
    let factor = (1.0 - 0.22 * d - 0.18 * hydration_deficit).clamp(MIN_DROUGHT_FACTOR, 1.0);
    base_mor * factor
}

/// Peak outer-fiber bending stress (Pa) at the trunk base for a circular timber
/// cantilever beam: `sigma = 4.0 * M / (PI * r^3)`.
///
/// Combines gust-amplified aerodynamic crown drag, eccentric snow loading, and
/// lateral impact forces. `radius_m` is safely clamped to `>= 0.01`.
#[must_use]
pub fn cantilever_bending_stress_pa(
    radius_m: f32,
    height_m: f32,
    wind_mps: f32,
    snow_load: f32,
    impact_force_n: f32,
    props: &WoodMechanicalProps,
) -> f32 {
    let r = if radius_m.is_finite() {
        radius_m.max(MIN_RADIUS_M)
    } else {
        MIN_RADIUS_M
    };
    let h = if height_m.is_finite() {
        height_m.max(0.0)
    } else {
        0.0
    };
    let w = if wind_mps.is_finite() {
        wind_mps.max(0.0)
    } else {
        0.0
    };
    let snow = if snow_load.is_finite() {
        snow_load.max(0.0)
    } else {
        0.0
    };
    let impact = if impact_force_n.is_finite() {
        impact_force_n.abs()
    } else {
        0.0
    };
    let cd = if props.drag_coeff.is_finite() {
        props.drag_coeff.clamp(0.1, 2.5)
    } else {
        0.8
    };

    let crown_area = (0.16 * h * h).max(2.0 * r * h);
    let snow_drag_mul = 1.0 + 0.35 * snow.min(4.0);
    let dynamic_pressure = 0.5 * AIR_DENSITY_KG_M3 * w * w;
    let wind_force_n = GUST_AMPLIFICATION * dynamic_pressure * cd * crown_area * snow_drag_mul;
    let moment_wind = wind_force_n * (0.65 * h);

    let snow_weight_n = 140.0 * snow * crown_area;
    let snow_eccentricity = (0.12 * h).max(2.0 * r);
    let moment_snow = snow_weight_n * snow_eccentricity;

    let moment_impact = impact * (0.50 * h);

    let total_moment = moment_wind + moment_snow + moment_impact;
    4.0 * total_moment / (PI * r * r * r)
}

#[inline]
fn to_parry(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

#[inline]
fn from_parry(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// World-space capsule collider and cached AABB for a stump or fallen log.
#[derive(Clone, Copy, Debug)]
pub struct FractureLogCollider {
    pub capsule: Capsule,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub base: Vec3,
    pub tip: Vec3,
    pub radius: f32,
}

impl FractureLogCollider {
    /// Construct a capsule collider and exact enclosing AABB from world-space
    /// endpoints and radius.
    #[must_use]
    pub fn from_endpoints(base: Vec3, tip: Vec3, radius: f32) -> Self {
        let r = if radius.is_finite() {
            radius.max(MIN_RADIUS_M)
        } else {
            MIN_RADIUS_M
        };
        let capsule = Capsule::new(to_parry(base), to_parry(tip), r);
        let aabb = capsule.local_aabb();
        Self {
            capsule,
            aabb_min: from_parry(aabb.mins),
            aabb_max: from_parry(aabb.maxs),
            base,
            tip,
            radius: r,
        }
    }

    /// Returns `true` when this log is wide enough (`2 * radius >= min_width_m`)
    /// and shallow enough (`slope <= max_slope_deg`) to serve as a walkable
    /// natural bridge. Vertical stumps always return `false`.
    #[must_use]
    pub fn is_walkable_bridge(&self, max_slope_deg: f32, min_width_m: f32) -> bool {
        if !max_slope_deg.is_finite() || !min_width_m.is_finite() || !self.radius.is_finite() {
            return false;
        }
        let span = self.tip - self.base;
        if !span.is_finite() || span.length_squared() <= 1e-8 {
            return false;
        }
        let horiz = Vec2::new(span.x, span.z).length();
        if horiz <= 1e-4 {
            return false;
        }
        let diameter = 2.0 * self.radius;
        let slope_deg = span.y.abs().atan2(horiz).to_degrees();
        diameter >= min_width_m && slope_deg <= max_slope_deg.max(0.0)
    }
}

/// Deterministic fracture outcome for a single snapped trunk.
#[derive(Clone, Copy, Debug)]
pub struct FractureEvent {
    pub tree_id: u32,
    pub break_height_m: f32,
    pub snap_dir_xz: Vec2,
    pub peak_stress_pa: f32,
    pub strength_ratio: f32,
    pub stump: FractureLogCollider,
    pub fallen_log: FractureLogCollider,
    pub canopy_porosity_delta: f32,
}

#[inline]
fn deterministic_unit_01(id: u32) -> f32 {
    let mut x = id.wrapping_mul(0x9E37_79B1);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    (x as f32) / (u32::MAX as f32)
}

#[inline]
fn resolve_snap_dir(wind_dir_xz: Vec2, tree_id: u32) -> Vec2 {
    if wind_dir_xz.is_finite() && wind_dir_xz.length_squared() > 1e-8 {
        wind_dir_xz.normalize()
    } else {
        let angle = (tree_id as f32) * 2.399_963_2;
        Vec2::new(angle.cos(), angle.sin())
    }
}

/// Evaluate whether a standing trunk snaps under the combined wind, snow,
/// drought, and lateral impact loads.
///
/// Returns `None` for already-fallen trunks, degenerate dimensions, or loads
/// below the drought-adjusted rupture threshold.
#[must_use]
pub fn evaluate_fracture(
    trunk: &TrunkCollider,
    props: &WoodMechanicalProps,
    wind_dir_xz: Vec2,
    wind_mps: f32,
    snow_load: f32,
    drought: f32,
    impact_force_n: f32,
) -> Option<FractureEvent> {
    if trunk.fallen || !trunk.height.is_finite() || !trunk.radius.is_finite() || trunk.height <= 0.05
    {
        return None;
    }
    if !trunk.base.is_finite() {
        return None;
    }

    let peak_stress_pa = cantilever_bending_stress_pa(
        trunk.radius,
        trunk.height,
        wind_mps,
        snow_load,
        impact_force_n,
        props,
    );
    let rupture_pa = effective_rupture_stress(props, drought);
    let strength_ratio = peak_stress_pa / rupture_pa;
    if !(strength_ratio >= 1.0) {
        return None;
    }

    let snap_dir_xz = resolve_snap_dir(wind_dir_xz, trunk.id);
    let stress_shift = ((strength_ratio - 1.0) * 0.06).clamp(0.0, 0.12);
    let frac = (0.12 + 0.16 * deterministic_unit_01(trunk.id) + stress_shift).clamp(0.08, 0.40);
    let break_height_m = (trunk.height * frac)
        .min(trunk.height * 0.5)
        .max(0.02);

    let axis = if trunk.axis.is_finite() && trunk.axis.length_squared() > 1e-8 {
        trunk.axis.normalize()
    } else {
        Vec3::Y
    };
    let stump_radius = trunk.radius.max(MIN_RADIUS_M);
    let stump_tip = trunk.base + axis * break_height_m;
    let stump = FractureLogCollider::from_endpoints(trunk.base, stump_tip, stump_radius);

    let fallen_len = (trunk.height - break_height_m).max(0.1);
    let fallen_radius = (stump_radius * 0.90).max(MIN_RADIUS_M);
    let dir3 = Vec3::new(snap_dir_xz.x, 0.0, snap_dir_xz.y);
    let log_base = Vec3::new(
        trunk.base.x,
        trunk.base.y + fallen_radius,
        trunk.base.z,
    ) + dir3 * (stump_radius + fallen_radius * 0.5);
    let log_tip = log_base + dir3 * fallen_len;
    let fallen_log = FractureLogCollider::from_endpoints(log_base, log_tip, fallen_radius);

    let canopy_porosity_delta =
        (0.15 + 0.018 * trunk.height + 0.25 * stump_radius).clamp(0.15, 0.95);

    Some(FractureEvent {
        tree_id: trunk.id,
        break_height_m,
        snap_dir_xz,
        peak_stress_pa,
        strength_ratio,
        stump,
        fallen_log,
        canopy_porosity_delta,
    })
}

/// Evaluate windthrow and snow-breakage fracture deterministically across a
/// slice of trunks using each trunk's species mechanical defaults.
#[must_use]
pub fn resolve_fracture_batch(
    trunks: &[TrunkCollider],
    wind_dir_xz: Vec2,
    wind_mps: f32,
    snow_load: f32,
    drought: f32,
) -> Vec<FractureEvent> {
    let mut events = Vec::new();
    for trunk in trunks {
        let props = WoodMechanicalProps::for_species_name(trunk.species);
        if let Some(ev) =
            evaluate_fracture(trunk, &props, wind_dir_xz, wind_mps, snow_load, drought, 0.0)
        {
            events.push(ev);
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::species;

    fn sample_trunk(id: u32, species: &'static str, radius: f32, height: f32) -> TrunkCollider {
        TrunkCollider {
            id,
            base: Vec3::new(10.0, 2.0, -5.0),
            axis: Vec3::Y,
            radius,
            height,
            species,
            fallen: false,
        }
    }

    #[test]
    fn calm_wind_never_snaps_healthy_oak() {
        let oak = WoodMechanicalProps::for_species(&species::OAK);
        let beech = WoodMechanicalProps::for_species(&species::BEECH);
        let birch = WoodMechanicalProps::for_species(&species::BIRCH);
        let pine = WoodMechanicalProps::for_species(&species::PINE);
        let spruce = WoodMechanicalProps::for_species(&species::SPRUCE);

        assert!(oak.modulus_of_rupture_pa > spruce.modulus_of_rupture_pa);
        assert!(oak.modulus_of_rupture_pa > pine.modulus_of_rupture_pa);
        assert!(oak.modulus_of_rupture_pa > birch.modulus_of_rupture_pa);
        assert!(beech.modulus_of_rupture_pa > spruce.modulus_of_rupture_pa);

        let trunk = sample_trunk(7, "oak", 0.42, 22.0);
        for wind in [0.0, 5.0, 10.0] {
            let ev = evaluate_fracture(&trunk, &oak, Vec2::X, wind, 0.0, 0.0, 0.0);
            assert!(ev.is_none(), "healthy oak snapped at calm wind {wind} m/s");
        }
    }

    #[test]
    fn extreme_storm_or_impact_fractures_deterministically() {
        let oak = WoodMechanicalProps::for_species(&species::OAK);
        let trunk = sample_trunk(42, "oak", 0.40, 20.0);
        let wind_dir = Vec2::new(3.0, 4.0);

        let storm_a = evaluate_fracture(&trunk, &oak, wind_dir, 75.0, 0.0, 0.0, 0.0)
            .expect("extreme storm should snap oak");
        let storm_b = evaluate_fracture(&trunk, &oak, wind_dir, 75.0, 0.0, 0.0, 0.0)
            .expect("fracture must be deterministic");

        assert_eq!(storm_a.tree_id, 42);
        assert_eq!(storm_a.break_height_m, storm_b.break_height_m);
        assert_eq!(storm_a.snap_dir_xz, storm_b.snap_dir_xz);
        assert_eq!(storm_a.peak_stress_pa, storm_b.peak_stress_pa);
        assert_eq!(storm_a.strength_ratio, storm_b.strength_ratio);
        assert_eq!(storm_a.canopy_porosity_delta, storm_b.canopy_porosity_delta);
        assert!(storm_a.strength_ratio >= 1.0);
        assert!((storm_a.snap_dir_xz - wind_dir.normalize()).length() < 1e-5);
        assert!(storm_a.canopy_porosity_delta > 0.0 && storm_a.canopy_porosity_delta <= 1.0);

        let impact = evaluate_fracture(&trunk, &oak, Vec2::ZERO, 0.0, 0.0, 0.0, 600_000.0)
            .expect("massive lateral impact should snap oak even in calm wind");
        assert!(impact.strength_ratio >= 1.0);
        assert!((impact.snap_dir_xz.length() - 1.0).abs() < 1e-5);

        let mut already_fallen = trunk;
        already_fallen.fallen = true;
        assert!(
            evaluate_fracture(&already_fallen, &oak, wind_dir, 90.0, 1.0, 1.0, 1.0e6).is_none()
        );

        let batch = resolve_fracture_batch(
            &[trunk, already_fallen, sample_trunk(99, "spruce", 0.30, 26.0)],
            wind_dir,
            75.0,
            0.0,
            0.0,
        );
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].tree_id, 42);
        assert_eq!(batch[1].tree_id, 99);
    }

    #[test]
    fn drought_lowers_rupture_threshold_and_increases_risk() {
        let oak = WoodMechanicalProps::for_species(&species::OAK);
        let wet = effective_rupture_stress(&oak, 0.0);
        let mid = effective_rupture_stress(&oak, 0.5);
        let dry = effective_rupture_stress(&oak, 1.0);
        assert!(wet > mid && mid > dry && dry > 0.0);
        assert!(dry >= oak.modulus_of_rupture_pa * MIN_DROUGHT_FACTOR - 1.0);

        // Out-of-range drought inputs stay safely clamped and finite.
        assert_eq!(effective_rupture_stress(&oak, -2.0), wet);
        assert_eq!(effective_rupture_stress(&oak, 5.0), dry);

        let trunk = sample_trunk(13, "oak", 0.40, 20.0);
        assert!(evaluate_fracture(&trunk, &oak, Vec2::X, 50.0, 0.0, 0.0, 0.0).is_none());
        let dry_ev = evaluate_fracture(&trunk, &oak, Vec2::X, 50.0, 0.0, 1.0, 0.0)
            .expect("drought-weakened oak should snap at 50 m/s");
        assert!(dry_ev.strength_ratio >= 1.0);
    }

    #[test]
    fn parry3d_stump_and_fallen_log_capsules_have_valid_aabbs_and_bridge_check() {
        let oak = WoodMechanicalProps::for_species(&species::OAK);
        let trunk = sample_trunk(21, "oak", 0.42, 22.0);
        let ev = evaluate_fracture(&trunk, &oak, Vec2::new(1.0, 0.0), 80.0, 0.0, 0.0, 0.0)
            .expect("80 m/s wind should snap oak");

        for col in [ev.stump, ev.fallen_log] {
            assert!(col.aabb_min.is_finite() && col.aabb_max.is_finite());
            assert!(col.aabb_min.x < col.aabb_max.x);
            assert!(col.aabb_min.y < col.aabb_max.y);
            assert!(col.aabb_min.z < col.aabb_max.z);

            let local = col.capsule.local_aabb();
            assert!((from_parry(local.mins) - col.aabb_min).length() < 1e-5);
            assert!((from_parry(local.maxs) - col.aabb_max).length() < 1e-5);

            for pt in [col.base, col.tip] {
                assert!(pt.x >= col.aabb_min.x + col.radius - 1e-4);
                assert!(pt.y >= col.aabb_min.y + col.radius - 1e-4);
                assert!(pt.z >= col.aabb_min.z + col.radius - 1e-4);
                assert!(pt.x <= col.aabb_max.x - col.radius + 1e-4);
                assert!(pt.y <= col.aabb_max.y - col.radius + 1e-4);
                assert!(pt.z <= col.aabb_max.z - col.radius + 1e-4);
            }
        }

        // Vertical stump is never a walkable bridge.
        assert!(!ev.stump.is_walkable_bridge(35.0, 0.3));
        // Wide horizontal fallen log is walkable at 0.4 m min width, not at 2.0 m.
        assert!(ev.fallen_log.is_walkable_bridge(35.0, 0.4));
        assert!(!ev.fallen_log.is_walkable_bridge(35.0, 2.0));

        // Steep inclined log fails a 35 deg cap and passes a 65 deg cap.
        let steep = FractureLogCollider::from_endpoints(
            Vec3::ZERO,
            Vec3::new(1.0, 3.0_f32.sqrt(), 0.0),
            0.35,
        );
        assert!(!steep.is_walkable_bridge(35.0, 0.4));
        assert!(steep.is_walkable_bridge(65.0, 0.4));
    }
}
