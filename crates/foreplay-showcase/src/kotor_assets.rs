//! Kotor mounts the actual RainGame and Graphene donors. Keep the GLBs out of git.
//!
//! The vehicles are local exports from RainGame Berlin's `scripts/cars.py`
//! (601 saloon and Touring) and `scripts/bus.py` (Transporter T2b). Graphene
//! Andreas is the existing rig at SupraSurfer's `game/public/models/andreas_graphene.glb`.
//! The art stays intact through Foreplay's shared GLB, vehicle and hero adapters.

use crate::play::{
    drive::{
        Garage,
        fit::{self, CarDef, CarModel, Family},
        glb, parts,
    },
    hero::{Hero, anim::Gait, rig::Proportions},
    models::{
        CharacterAsset, bake_standard,
        import::{self, Opts},
    },
};
use bevy_math::{Vec3, Vec4};
use foreplay_gameplay::WorldQuery;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

const GRAPHENE_ANDREAS: &str = "characters/andreas_graphene.glb";

// Blender's Y-up export puts RainGame's nose along -Z and X toward the
// passenger side. Foreplay's car-local nose is +Z and +X is driver-side.
const DONORS: [CarDef; 3] = [
    CarDef {
        id: "raingame-601-saloon",
        file: "vehicles/car.glb",
        label: "601 Saloon",
        family: Family::LightRwd,
        target_len: None,
        yaw_quarters: 2,
    },
    CarDef {
        id: "raingame-601-touring",
        file: "vehicles/car2.glb",
        label: "601 Touring",
        family: Family::LightRwd,
        target_len: None,
        yaw_quarters: 2,
    },
    CarDef {
        id: "raingame-transporter",
        file: "vehicles/bus.glb",
        label: "Transporter T2b",
        family: Family::Van,
        target_len: None,
        yaw_quarters: 2,
    },
];

pub(crate) fn asset_root() -> PathBuf {
    std::env::var_os("FP_KOTOR_ASSETS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets-local/kotor"))
}

/// Are the local models there? They are not in git. Without them the levels use the engine's own
/// cars, player, yacht and ground.
pub(crate) fn mounted() -> bool {
    asset_root().is_dir()
}

fn load_car(root: &Path, def: &CarDef) -> Result<Arc<CarModel>, String> {
    let path = root.join(def.file);
    let source = glb::load_cached(&path)?;
    // The RainGame wheel pivots have an origin at the rear bumper. Centre
    // their axle midpoint so the shared fitter can distinguish all four
    // wheel quadrants, then let it rotate the model and derive the wheel
    // geometry, mirror clearance, damage regions and collision dimensions.
    let axle = |left: &str, right: &str| -> Result<f32, String> {
        match (source.node(left), source.node(right)) {
            (Some(left), Some(right)) => Ok((left.world.w_axis.z + right.world.w_axis.z) * 0.5),
            _ => Err(format!(
                "{}: missing {left}/{right} wheel pivots",
                path.display()
            )),
        }
    };
    let front = axle("WheelFL", "WheelFR")?;
    let rear = axle("WheelRL", "WheelRR")?;
    if !front.is_finite() || !rear.is_finite() || front >= rear {
        return Err(format!(
            "{}: expected the front axle along -Z",
            path.display()
        ));
    }

    let mut centered = (*source).clone();
    let midpoint = (front + rear) * 0.5;
    // RainGame uses alpha-blended, factor-only glass. Bind neutral albedo
    // for the shared transparent pass, whose textured draws carry blend
    // state. The original tint, opacity, normals and PBR factors survive.
    let neutral_albedo = Arc::new(image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])));
    for prim in &mut centered.prims {
        if prim.material.blend && prim.material.albedo.is_none() {
            prim.material.albedo = Some(neutral_albedo.clone());
        }
        for position in &mut prim.positions {
            position.z -= midpoint;
        }
    }
    for node in &mut centered.nodes {
        node.world.w_axis -= Vec4::Z * midpoint;
    }

    let mut model = fit::fit(&centered, def)?;
    let fitted = Arc::get_mut(&mut model).ok_or("freshly fitted Kotor donor is already shared")?;
    let (min, max) = source.bounds();
    // Keep clearances conservative at the narrow pass by including the
    // widest modeled points, which are the donor's wing mirrors.
    fitted.spec.half_extents[0] = (max.x - min.x) * 0.5;
    if def.family == Family::LightRwd {
        // The 601 donors are front-wheel-drive. Preserve the fitted springs
        // and tyre dimensions and use compact-city acceleration for playback.
        fitted.spec.front_drive_bias = 1.0;
        fitted.spec.top_speed_mps = 27.0;
        fitted.spec.peak_drive_force_n = 4_500.0;
        fitted.spec.redline_rpm = 5_000.0;
    }
    eprintln!(
        "[kotor] {}: {} triangles, {:.3} m mirror width, {:.3} m wheelbase",
        def.label,
        fitted.triangles,
        max.x - min.x,
        2.0 * fitted.spec.wheelbase_half_z,
    );
    Ok(model)
}

/// Spawn the player saloon, oncoming Touring and parked Transporter, in that
/// order. Without the donors three cars of the engine stand there; a broken donor is an error.
pub(crate) fn garage(world: &dyn WorldQuery, spawns: [(Vec3, f32); 3]) -> Result<Garage, String> {
    let root = asset_root();
    let mut garage = Garage::new();
    if !mounted() {
        eprintln!("[kotor] no models at {}: the engine's own cars, player and boats", root.display());
        // the small saloons of the coast and a small bus, as narrow as the donors
        for (name, (position, yaw)) in ["muslin", "chambray", "calico"].into_iter().zip(spawns) {
            garage.push(parts::of_parts(name, position, yaw, world), [1.0; 4]);
        }
        return Ok(garage);
    }
    for (def, (position, yaw)) in DONORS.iter().zip(spawns) {
        garage.push_model(load_car(&root, def)?, position, yaw, world);
    }
    Ok(garage)
}

/// Import the SupraSurfer Graphene rig through the shared skinned hero path.
pub(crate) fn hero() -> Result<Hero, String> {
    if !mounted() {
        return Ok(Hero::andreas());
    }
    let path = asset_root().join(GRAPHENE_ANDREAS);
    let model = import::load(
        &path,
        Opts {
            max_tex: 2048,
            textures: true,
        },
    )?;
    let triangles = model.triangle_count();
    let mut asset = CharacterAsset::from_model(model).ok_or_else(|| {
        format!(
            "{}: Graphene Andreas has no importable skin",
            path.display()
        )
    })?;
    bake_standard(&mut asset, true);
    let proportions = Proportions::andreas();
    let height = proportions.height;
    eprintln!(
        "[kotor] Graphene Andreas: {triangles} triangles, {} clips",
        asset.clips.len()
    );
    Ok(Hero::from_model(
        Arc::new(asset),
        proportions,
        Gait::BRAWLER,
        height,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_gameplay::testworld::TestWorld;

    #[test]
    fn mounted_donors_keep_their_geometry_and_axes() {
        if !asset_root().is_dir() {
            eprintln!("no mounted Kotor donors");
            return;
        }

        let world = TestWorld::flat();
        let spawns = [
            (Vec3::ZERO, 0.0),
            (Vec3::Z * 10.0, 0.0),
            (Vec3::Z * 20.0, 0.0),
        ];
        let garage = garage(&world, spawns).expect("mount the complete RainGame donor set");
        for (index, wheelbase) in [2.02, 2.02, 2.40].into_iter().enumerate() {
            let car = garage
                .model(index)
                .expect("an imported donor body, not a stand-in");
            assert_eq!(car.def.id, DONORS[index].id);
            assert!(car.triangles > 25_000);
            assert!(car.wheels.iter().all(|pieces| !pieces.is_empty()));
            assert!((2.0 * car.spec.wheelbase_half_z - wheelbase).abs() < 0.01);
        }
        let (_, textured) = garage.draws_all(None);
        assert!(textured.iter().any(|draw| {
            draw.blend
                && draw
                    .mesh
                    .vertices
                    .iter()
                    .any(|vertex| (vertex.color[3] - 0.445).abs() < 0.001)
        }));
        assert!(hero().expect("mount Graphene Andreas").body_model.is_some());
    }
}
