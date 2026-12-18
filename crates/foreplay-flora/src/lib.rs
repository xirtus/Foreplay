// SPDX-License-Identifier: MPL-2.0
//! # Flora: forests of real trees, grown from a seed
//!
//! See `docs/FLORA.md` for the design. Modules:
//! - [`species`], [`grow`]: growth recipes and the tree grower.
pub mod env;
pub mod grow;
pub mod materials;
pub mod render;
pub mod rng;
pub mod rocks;
pub mod species;
pub mod world;
pub mod viewer;
pub mod views;

use grow::TreeModel;

/// Grow every archetype (all species, all variants) for a world seed, on all cores.
#[must_use]
pub fn grow_all(seed: u64) -> Vec<TreeModel> {
    let mut jobs = Vec::new();
    for (si, sp) in species::ALL.iter().enumerate() {
        for v in 0..species::VARIANTS[si] {
            jobs.push((*sp, seed.wrapping_mul(1_000_003).wrapping_add((si * 64 + v) as u64)));
        }
    }
    std::thread::scope(|s| {
        let handles: Vec<_> = jobs.iter().map(|(sp, sd)| s.spawn(move || grow::grow(sp, *sd))).collect();
        handles.into_iter().map(|h| h.join().expect("grow thread")).collect()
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
    let forest = match std::env::var("FLORA_SOLO").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(a) => world::Forest::solo(cfg, archs, a),
        None => world::Forest::new(cfg, archs),
    };
    (models, forest)
}
