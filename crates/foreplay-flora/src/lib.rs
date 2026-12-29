// SPDX-License-Identifier: MPL-2.0
//! # Flora: forests of real trees, grown from a seed
//!
//! See `docs/FLORA.md` for the design. Modules:
//! - [`species`], [`grow`]: growth recipes and the tree grower.
pub mod dynamics;
pub mod env;
pub mod far_horizon;
pub mod floor;
pub mod fracture;
pub mod garden;
pub mod flowers;
pub mod grass;
pub mod grow;
pub mod hornbeam;
pub mod omm;
pub mod particles;
pub mod patch;
pub mod plant_lod;
pub mod materials;
pub mod render;
pub mod rng;
pub mod rocks;
pub mod species;
pub mod stones;
pub mod splat;
pub mod understory;
#[cfg(not(target_os = "hermit"))]
pub mod viewer;
pub mod views;
pub mod wave_fruit;
pub mod wave_ground;
pub mod wave_woody;
pub mod wind_lbm;
pub mod world;

/// Plants under water: sea grass, sargassum, reef algae. The crate is light, games may use it alone.
pub use foreplay_seaflora as sea;

pub use dynamics::{
    CausalEnvSample, FloraCausalResponse, FloraDynamicState, FoliageMotionOutput,
    GPU_INSTANCE_CUTOUT_OMM, GPU_INSTANCE_LEANS, GPU_INSTANCE_MOVING_CASTER, KoopmanWind64,
};
pub use omm::{
    LeafCardOmmGrid, LeafQuadOmm256Gpu, LeafQuadOmmGpu, OmmMicroState, SOFTWARE_OMM_256_MICROTRIS,
    SoftwareOmm4State, SoftwareOmm64, SoftwareOmm256, WGSL_SOFTWARE_OMM_256,
    bake_all_species_card_omm, bake_all_species_omm, bake_all_species_omm_256,
    bake_alpha_card_omm, bake_alpha_card_omm_256, bake_leaf_shape_omm, bake_leaf_shape_omm_256,
    bake_software_omm_4state, bake_software_omm_64, bake_software_omm_256,
    bary_to_microtri_256_cpu, eval_software_omm_256, microtri_256_index_to_bary_center,
    microtri_256_subsamples,
};
pub use splat::{
    FarCanopyAggregate64, FarCanopyHierarchy, FoliageTier, IMPOSTOR_OUTLINE_NEAR,
    IMPOSTOR_OUTLINE_REACH, IMPOSTOR_OUTLINE_ROWS, IMPOSTOR_OUTLINE_STRIPS, IMPOSTOR_OUTLINE_TURNS,
    ImpostorOutlineLut, ImpostorOutlineLutTreeExt, ImpostorParallaxHit, ImpostorSilhouetteStrip,
    LightFieldKan2KiB, RelightableFloraSplat48, WGSL_IMPOSTOR_SILHOUETTE_STRIP,
    bake_all_species_light_field_kan, bake_tree_canopy_splats, blue_noise_lod_transition,
    blue_noise_rank_keep, blue_noise_splat_blend, intersect_relightable_splat,
    reconstruct_impostor_parallax_cpu, relight_flora_splat, select_foliage_tier,
};

use grow::TreeModel;

/// Grow every archetype (all species, all variants) for a world seed, on all cores.
#[must_use]
pub fn grow_all(seed: u64) -> Vec<TreeModel> {
    let mut jobs = Vec::new();
    for (si, sp) in species::ALL.iter().enumerate() {
        for v in 0..species::VARIANTS[si] {
            let grown = species::VARIANTS[si] - species::YOUNG[si];
            jobs.push((
                if v < grown { *sp } else { species::young(sp) },
                seed.wrapping_mul(1_000_003)
                    .wrapping_add((si * 64 + v) as u64),
            ));
        }
    }
    std::thread::scope(|s| {
        let handles: Vec<_> = jobs
            .iter()
            .map(|(sp, sd)| s.spawn(move || grow::grow(sp, *sd)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("grow thread"))
            .collect()
    })
}

/// Build the world for a seed: archetypes and the planted forest.
#[must_use]
pub fn build_world(cfg: world::WorldConfig) -> (Vec<TreeModel>, world::Forest) {
    let models = grow_all(cfg.seed);
    let mut archs = Vec::new();
    let mut a = 0;
    for (si, n) in species::VARIANTS.iter().enumerate() {
        for _ in 0..*n {
            archs.push(world::ArchInfo::of(si as u8, &models[a]));
            a += 1;
        }
    }
    let forest = match std::env::var("FLORA_SOLO")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(a) => world::Forest::solo(cfg, archs, a),
        None => world::Forest::new(cfg, archs),
    };
    (models, forest)
}
