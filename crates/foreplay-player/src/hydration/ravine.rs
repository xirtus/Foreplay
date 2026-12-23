// SPDX-License-Identifier: MPL-2.0
//! Original near-field interpretation of the forest ravine IR. Generate one
//! 96 m square around the starting drone, clipped to world bounds. Scene asset
//! paths are metadata only. The rocky assemblies use the engine's own preset.
use super::{
    FIXED_DT_120HZ, fnv1a_bytes, fnv1a_f32, fnv1a_u64, fnv1a_vec3, has_group, prop_bool, prop_f32,
    prop_string_array, prop_vec3, prop_vec3_array,
};
use crate::arbor_showcase::ArborShowcaseBridge;
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_core::{
    AssemblyExpansionConfig, AssemblyScatterPlacement, BiomePcgGraphConfig, BiomeScatterOutput,
    CatmullRomSpline3D, ExpandedAssemblyBatch, NaniteAssemblyCatalog, PcgPoint,
    PcgWaterRiverSampler, SplineCorridorConfig, SurfaceGridConfig, WaterClassificationConfig,
    WaterSplineNodeMeta, execute_biome_pcg_pipeline, expand_nanite_assemblies, sample_surface_grid,
};
use foreplay_ir::{IrNode, IrScene, IrValue};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Ravine {
    biome: Arc<BiomeScatterOutput>,
    cliffs: Arc<ExpandedAssemblyBatch>,
    puddles: Arc<[PcgPoint]>,
    mist: Vec<PcgPoint>,
    mist_base: Vec<f32>,
    arbor_bridge: Box<ArborShowcaseBridge>,
    arbor_tick: u64,
    placement_hash: u64,
}

fn pair(n: &IrNode, key: &str) -> Option<Vec2> {
    match n.properties.get(key)? {
        IrValue::Vec2(v) if v.iter().all(|x| x.is_finite()) => Some(Vec2::from(*v)),
        _ => None,
    }
}

// Keep scatter radii commensurate with the 96 m tile. Extreme ratios
// would make a large object's spatial query visit millions of tiny cells.
fn scale_range(n: &IrNode, key: &str) -> Option<[f32; 2]> {
    let r = pair(n, key)?;
    (r.x >= 0.1 && r.x <= r.y && r.y <= 8.).then_some(r.to_array())
}

fn seed(n: &IrNode, key: &str) -> Option<u64> {
    match n.properties.get(key)? {
        IrValue::I64(v) => Some(*v as u64),
        _ => None,
    }
}

fn knob(scene: &IrScene, name: &str, default: f32) -> f32 {
    scene
        .feel_overrides
        .get(name)
        .map(|n| *n as f32)
        .filter(|n| n.is_finite())
        .unwrap_or(default)
}

// One independent threshold per cell. Reducing the wetness or mist knob
// removes points without moving survivors or changing any other layer.
fn select(p: &PcgPoint, density: f32) -> bool {
    let u = (p.seed >> 40) as f32 / 16_777_216.;
    u < density
}

impl Ravine {
    pub(super) fn hydrate(scene: &IrScene) -> Option<Self> {
        let find = |group: &str| scene.nodes.values().find(|n| has_group(n, group));
        let world = find("electric_dreams")?;
        let graph = |kind: &str| {
            scene
                .nodes
                .values()
                .find(|n| has_group(n, "pcg_graph") && has_group(n, kind))
        };
        let forest = graph("forest")?;
        let ditch = graph("ditch")?;
        let assembly = graph("assembly")?;
        let ground = graph("ground")?;
        let emitter = find("fog")?;
        let IrValue::NodePath(path) = ditch.properties.get("spline_ref")? else {
            return None;
        };
        let path = scene
            .nodes
            .values()
            .find(|n| n.name == *path && has_group(n, "ravine"))?;
        let mut controls = prop_vec3_array(path, "control_points");
        let IrValue::Array(raw) = path.properties.get("control_points")? else {
            return None;
        };
        if controls.len() != raw.len() {
            return None;
        }
        if !(2..=256).contains(&controls.len()) {
            return None;
        }
        let offset = prop_vec3(path, "position").unwrap_or_default();
        for p in &mut controls {
            *p += offset;
        }
        let closed = prop_bool(path, "closed_loop")?;
        let curve = CatmullRomSpline3D::new(controls.clone(), closed);
        if !(0.01..=8192.).contains(&curve.total_length()) {
            return None;
        }
        let core = prop_f32(path, "corridor_core_radius_m")?;
        let outer = prop_f32(path, "corridor_falloff_radius_m")?;
        if core < 0.05 || core >= outer {
            return None;
        }
        let center = prop_vec3(find("hover_drone")?, "position")?.xz();
        let min = pair(world, "world_bounds_min_xz")?.max(center - Vec2::splat(48.));
        let max = pair(world, "world_bounds_max_xz")?.min(center + Vec2::splat(48.));
        if !min.cmplt(max).all() || min.abs().max_element().max(max.abs().max_element()) > 1e6 {
            return None;
        }
        let root_seed = seed(world, "deterministic_seed")?;
        // Both the terrain and biome stages sample the same arc-length polyline.
        let step = (curve.total_length() / 192.).max(1.);
        let water = PcgWaterRiverSampler::uniform(
            controls.clone(),
            closed,
            WaterSplineNodeMeta {
                river_half_width: core,
                ..Default::default()
            },
            WaterClassificationConfig {
                sample_step_m: step,
                wetness_falloff_distance_m: outer - core,
                ..Default::default()
            },
        );
        let surface = |x: f32, z: f32| {
            let query = Vec3::new(x, 0., z);
            let wet = water.sample_point(query);
            let axis = curve.sample_position(wet.spline_distance_m);
            let away = (query - axis).with_y(0.).normalize_or_zero();
            let t = wet.shore_signed_distance.clamp(0., outer - core);
            // A steep inner bank levels into a shallow upland shelf.
            let rise = 0.52 * t + 0.06 * (wet.shore_signed_distance - t).max(0.);
            let gradient = if wet.shore_signed_distance < 0. {
                0.
            } else if t < outer - core {
                0.52
            } else {
                0.06
            };
            (axis.y + rise, Vec3::Y - away * gradient)
        };
        let corridor = SplineCorridorConfig {
            core_half_width: core,
            embankment_width: outer - core,
            sample_step: step,
            embankment_scale_min: 1.,
            ..Default::default()
        };
        let mut cfg = BiomePcgGraphConfig::island_groundcover_preset(
            root_seed,
            min.to_array(),
            max.to_array(),
            vec![(controls, closed, corridor)],
        );
        let clutter = knob(
            scene,
            "ed.pcg.forest.clutter_density",
            prop_f32(forest, "clutter_density")?,
        );
        let trees = knob(scene, "ed.pcg.forest.hero_trees_density", 1.);
        let reeds = knob(scene, "ed.pcg.ditch.clutter_density", 1.);
        let mut presets = std::mem::take(&mut cfg.layers);
        let mut shrubs = presets
            .iter()
            .find(|l| l.layer_id == "groundcover_ferns")?
            .clone();
        shrubs.layer_id = "understory_shrubs".into();
        shrubs.biome_tag = "Biome.Forest.Shrub".into();
        shrubs.cell_size = 3.1;
        shrubs.bounds_radius = 0.88;
        shrubs.seed_offset = 41;
        shrubs.scale_range = scale_range(assembly, "plants_scale_range")?;
        if let Some(noise) = &mut shrubs.fbm {
            noise.seed ^= 41;
            noise.scale_influence = 0.;
        }
        presets.push(shrubs);
        for layer in &mut presets {
            layer.parent_clearance_scale = 1.;
            layer.prune_against_parent_layers = true;
            match layer.layer_id.as_str() {
                "canopy_trees" | "cliff_boulders" => {
                    let tree = layer.layer_id == "canopy_trees";
                    let density = prop_f32(
                        forest,
                        if tree {
                            "hero_trees_per_sqm"
                        } else {
                            "hero_rocks_per_sqm"
                        },
                    )?;
                    let density = density * if tree { trees } else { 1. };
                    // The grid sets candidate intensity. Biome noise, slopes,
                    // canopy radii and earlier layers reduce the final count.
                    if density > 0. {
                        layer.cell_size = density.min(1.).sqrt().recip();
                    } else {
                        layer.base_density = 0.;
                    }
                    if tree {
                        layer.scale_range = scale_range(forest, "hero_trees_scale_range")?;
                        if let Some(noise) = &mut layer.fbm {
                            noise.scale_influence = 0.;
                        }
                    }
                }
                "embankment_reeds" => {
                    layer.layer_id = "bank_reeds".into();
                    layer.seed_offset ^= seed(ditch, "embankment_seed")?;
                    layer.base_density = reeds;
                    if reeds > 0. {
                        layer.cell_size /= reeds.clamp(0.01, 2.).sqrt();
                    }
                }
                _ => {
                    layer.base_density = clutter;
                    if clutter > 1. {
                        layer.cell_size /= clutter.min(2.).sqrt();
                    }
                }
            }
        }
        for id in prop_string_array(forest, "biome_layer_order") {
            let index = presets.iter().position(|l| l.layer_id == id)?;
            cfg.layers.push(presets.swap_remove(index));
        }
        if cfg.layers.is_empty() {
            return None;
        }
        let biome = execute_biome_pcg_pipeline(&cfg, surface);
        let cliffs = if prop_bool(assembly, "enable_cliff")? {
            let placements: Vec<_> = biome
                .layer_points("cliff_boulders")
                .iter()
                .cloned()
                .map(|p| AssemblyScatterPlacement::from_pcg_point(p, "CliffOutcropAssembly"))
                .collect();
            expand_nanite_assemblies(
                &placements,
                &NaniteAssemblyCatalog::with_default_presets(),
                &AssemblyExpansionConfig {
                    max_hierarchy_depth: prop_f32(assembly, "max_hierarchy_depth")?.clamp(1., 8.)
                        as usize,
                    ..Default::default()
                },
            )
        } else {
            ExpandedAssemblyBatch::default()
        };

        let grid = |cell_size, tag: &str, stream| SurfaceGridConfig {
            bounds_min_xz: min.to_array(),
            bounds_max_xz: max.to_array(),
            biome_tag: tag.into(),
            cell_size,
            seed: root_seed ^ stream,
            ..Default::default()
        };
        let coverage = knob(scene, "ed.pcg.ground.puddle_coverage", 0.);
        let cull = knob(
            scene,
            "ed.pcg.ditch.cull_z_height_m",
            prop_f32(ditch, "cull_ground_z_height_m")?,
        );
        // Interpret the source vertical cull distance in Y-up metres
        // below the channel surface. Keep the entire footprint inside the bed.
        let mut puddles = sample_surface_grid(
            &grid(2.5, &ground.name, seed(ditch, "embankment_360_seed")?),
            surface,
        );
        puddles.retain(|p| {
            if !select(p, coverage) {
                return false;
            }
            let wet = water.sample_point(p.position);
            wet.water_depth > 0.
                && wet.water_depth <= cull
                && wet.shore_signed_distance <= -p.bounds_radius
        });
        let fog = knob(scene, "ed.pcg.fog_cards.density", 0.);
        let mut mist = sample_surface_grid(&grid(8., &emitter.name, 0x464f47), surface);
        mist.retain(|p| select(p, fog) && water.sample_point(p.position).wetness > 0.);
        let lift = prop_vec3(emitter, "position")?.y;
        for p in &mut mist {
            p.position.y += lift;
        }
        let mist_base = mist.iter().map(|p| p.position.y).collect();
        let mut hash = 0xcbf29ce484222325;
        for id in &biome.layer_order {
            fnv1a_bytes(&mut hash, id.as_bytes());
        }
        for p in biome.layers.values().flatten().chain(&puddles).chain(&mist) {
            fnv1a_bytes(&mut hash, p.biome_tag.as_bytes());
            fnv1a_u64(&mut hash, p.seed);
            fnv1a_vec3(&mut hash, p.position);
            fnv1a_f32(&mut hash, p.rotation_yaw);
            fnv1a_vec3(&mut hash, p.scale);
            fnv1a_f32(&mut hash, p.density);
            fnv1a_f32(&mut hash, p.bounds_radius);
        }
        fnv1a_u64(&mut hash, cliffs.total_instances as u64);
        let arbor_bridge = Box::new(ArborShowcaseBridge::from_ravine(scene, &biome, &cliffs));
        fnv1a_u64(&mut hash, arbor_bridge.placement_digest);
        Some(Self {
            biome: Arc::new(biome),
            cliffs: Arc::new(cliffs),
            puddles: puddles.into(),
            mist,
            mist_base,
            arbor_bridge,
            arbor_tick: 0,
            placement_hash: hash,
        })
    }

    pub fn biome(&self) -> &BiomeScatterOutput {
        &self.biome
    }
    pub fn cliffs(&self) -> &ExpandedAssemblyBatch {
        &self.cliffs
    }
    pub fn puddles(&self) -> &[PcgPoint] {
        &self.puddles
    }
    pub fn mist(&self) -> &[PcgPoint] {
        &self.mist
    }
    pub fn arbor_bridge(&self) -> &ArborShowcaseBridge {
        &self.arbor_bridge
    }
    pub fn placement_hash(&self) -> u64 {
        self.placement_hash
    }

    pub(super) fn step(&mut self, tick: u64) {
        // Tick-addressable vertical mist drift, independent of frame cadence.
        let phase = (tick % 1440) as f32 * FIXED_DT_120HZ * std::f32::consts::TAU / 12.;
        for (p, base) in self.mist.iter_mut().zip(&self.mist_base) {
            p.position.y = base + 0.28 * ((phase + p.rotation_yaw).sin() - p.rotation_yaw.sin());
        }
        self.arbor_tick = tick % 1440;
        self.arbor_bridge.step(tick);
    }
    pub(super) fn hash_into(&self, hash: &mut u64) {
        fnv1a_u64(hash, self.placement_hash);
        for p in &self.mist {
            fnv1a_f32(hash, p.position.y);
        }
        fnv1a_vec3(
            hash,
            self.arbor_bridge.evaluate_cyclic_wind_sway(self.arbor_tick),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> IrScene {
        IrScene::from_fscn_str(include_str!(
            "../../../../templates/electric-dreams-pcg/electric_dreams_forest_ravine.fscn"
        ))
        .unwrap()
    }

    fn state(r: &Ravine) -> u64 {
        let mut h = 0xcbf29ce484222325;
        r.hash_into(&mut h);
        h
    }

    #[test]
    fn hierarchy_and_bank_placement() {
        let ir = scene();
        let r = Ravine::hydrate(&ir).unwrap();
        let path = ir.nodes.values().find(|n| has_group(n, "ravine")).unwrap();
        let reference = PcgWaterRiverSampler::uniform(
            prop_vec3_array(path, "control_points"),
            false,
            WaterSplineNodeMeta {
                river_half_width: 6.5,
                ..Default::default()
            },
            Default::default(),
        );
        let out = r.biome();
        eprintln!(
            "Ravine {:016x}: {:?}, {} cliff parts, {} puddles, {} mist cards",
            r.placement_hash(),
            out.stats,
            r.cliffs().total_instances,
            r.puddles().len(),
            r.mist().len()
        );
        assert_eq!(out.seed, 42059);
        assert_eq!(
            out.layer_order,
            [
                "canopy_trees",
                "cliff_boulders",
                "understory_shrubs",
                "groundcover_ferns",
                "bank_reeds"
            ]
        );
        let mut seen: Vec<&PcgPoint> = Vec::new();
        for id in &out.layer_order {
            let layer = out.layer_points(id);
            assert!(!layer.is_empty(), "{id}");
            assert_eq!(layer.len(), out.stats[id].final_count);
            for p in layer {
                assert!(
                    (-66.0..=30.).contains(&p.position.x) && (-6.0..=90.).contains(&p.position.z)
                );
                let shore = reference.sample_point(p.position).shore_signed_distance;
                assert!(shore >= -0.02);
                if id == "bank_reeds" {
                    assert!(shore <= 7.52);
                }
                if id == "canopy_trees" {
                    assert!((0.85..=1.35).contains(&p.scale.x));
                }
                for prior in &seen {
                    assert!(
                        prior.position.xz().distance(p.position.xz()) + 1e-4
                            >= prior.bounds_radius + p.bounds_radius
                    );
                }
                seen.push(p);
            }
        }
        assert_eq!(out.total_points, seen.len());
        assert!(r.cliffs().total_instances > out.layer_points("cliff_boulders").len());
        assert_eq!(r.cliffs().skipped_points, 0);
        assert!(!r.puddles().is_empty() && !r.mist().is_empty());
        for p in r.puddles() {
            assert!(
                reference.sample_point(p.position).shore_signed_distance <= -p.bounds_radius + 0.02
            );
        }
    }

    #[test]
    fn repeat_and_seek_mist() {
        let ir = scene();
        let mut first = Ravine::hydrate(&ir).unwrap();
        let mut second = Ravine::hydrate(&ir).unwrap();
        assert_eq!(first.biome(), second.biome());
        assert_eq!(first.cliffs(), second.cliffs());
        let start = state(&first);
        for tick in 1..=1000 {
            first.step(tick);
        }
        second.step(1000);
        assert_eq!(state(&first), state(&second));
        assert_ne!(state(&first), start);
        first.step(1440);
        assert_eq!(state(&first), start);
    }

    #[test]
    fn scene_drives_scatter() {
        let mut ir = scene();
        let original = Ravine::hydrate(&ir).unwrap();
        ir.nodes
            .values_mut()
            .find(|n| has_group(n, "electric_dreams"))
            .unwrap()
            .properties
            .insert("deterministic_seed".into(), IrValue::I64(42));
        let other = Ravine::hydrate(&ir).unwrap();
        assert_ne!(original.placement_hash(), other.placement_hash());
        assert_ne!(
            original.biome().layer_points("canopy_trees")[0].position,
            other.biome().layer_points("canopy_trees")[0].position
        );
        for key in [
            "forest.hero_trees_density",
            "forest.clutter_density",
            "ditch.clutter_density",
            "ground.puddle_coverage",
            "fog_cards.density",
        ] {
            ir.feel_overrides.insert(format!("ed.pcg.{key}"), 0.);
        }
        let sparse = Ravine::hydrate(&ir).unwrap();
        assert_eq!(
            sparse.biome().total_points,
            sparse.biome().layer_points("cliff_boulders").len()
        );
        assert!(sparse.mist().is_empty() && sparse.puddles().is_empty());
        assert!(sparse.cliffs().total_instances > 0);
    }

    #[test]
    fn ground_changes_do_not_reseed_the_forest() {
        let mut ir = scene();
        let default = Ravine::hydrate(&ir).unwrap();
        ir.feel_overrides
            .insert("ed.pcg.ground.puddle_coverage".into(), 1.);
        let wet = Ravine::hydrate(&ir).unwrap();
        assert_eq!(wet.biome(), default.biome());
        assert_eq!(wet.mist(), default.mist());
        assert!(wet.puddles().len() > default.puddles().len());
        assert!(default.puddles().iter().all(|p| wet.puddles().contains(p)));
        ir.feel_overrides
            .insert("ed.pcg.ditch.cull_z_height_m".into(), 0.);
        let dry = Ravine::hydrate(&ir).unwrap();
        assert!(dry.puddles().is_empty());
        assert_eq!(wet.cliffs(), dry.cliffs());
        assert_ne!(dry.placement_hash(), wet.placement_hash());
    }

    #[test]
    fn disabled_cliffs_and_invalid_spline() {
        let mut ir = scene();
        ir.nodes
            .values_mut()
            .find(|n| has_group(n, "assembly"))
            .unwrap()
            .properties
            .insert("enable_cliff".into(), IrValue::Bool(false));
        assert_eq!(Ravine::hydrate(&ir).unwrap().cliffs().total_instances, 0);
        ir.nodes
            .values_mut()
            .find(|n| has_group(n, "ravine"))
            .unwrap()
            .properties
            .insert("control_points".into(), IrValue::Array(vec![]));
        assert!(Ravine::hydrate(&ir).is_none());
        assert!(Ravine::hydrate(&IrScene::default()).is_none());
    }
}
