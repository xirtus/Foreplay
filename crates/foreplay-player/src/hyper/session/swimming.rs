// SPDX-License-Identifier: MPL-2.0
//! Mirrors LI_Swimming water-tagged PhysicsVolume and overlapping
//! BP_HyperWater_C placement. No collision proxy is added for the fluid.
use super::*;
use crate::hyper::{basis, read_matrix};
use bevy_math::Mat4;

#[derive(Debug, Clone, Copy)]
pub(super) struct Pool {
    inverse: Mat4,
    surface: f32,
    plane: Mat4,
}

pub(super) fn bind(world: &World) -> Result<Vec<Pool>, String> {
    let mut pools = Vec::new();
    for node in world
        .scene
        .nodes
        .values()
        .filter(|n| n.class_name == "PhysicsVolume")
    {
        let Some(IrValue::Array(tags)) = node.properties.get("tags") else {
            continue;
        };
        if !tags
            .iter()
            .any(|v| matches!(v,IrValue::String(name) if name=="Water"))
        {
            continue;
        }
        // Supplied builder box is 200 cm on each axis before scale. Require
        // agreement with the visible 100 cm plane on all four top corners,
        // including heading and sublevel basis, before enabling fluid.
        let model = basis()
            * read_matrix(
                node.properties
                    .get("world_cm")
                    .ok_or("Water volume without transform")?,
            )?;
        let inverse = model.inverse();
        if !inverse.is_finite() || model.z_axis.truncate().normalize().dot(Vec3::Y) < 0.99999 {
            return Err("Water volume must be invertible and upright".into());
        }
        let mut plane = None;
        for owner in world.scene.nodes.values().filter(|n| {
            n.class_name == "BP_HyperWater_C"
                && n.properties.get("map_id") == node.properties.get("map_id")
                && n.properties.get("hidden") == Some(&IrValue::Bool(false))
        }) {
            let water = basis()
                * read_matrix(
                    owner
                        .properties
                        .get("world_cm")
                        .ok_or("Water surface without transform")?,
                )?;
            if [-1., 1.].into_iter().all(|x| {
                [-1., 1.].into_iter().all(|y| {
                    let top = model.transform_point3(Vec3::new(x, y, 1.) * 100.);
                    let point = water.transform_point3(Vec3::new(x, y, 0.) * 50.);
                    point.distance(top) < 0.01
                })
            }) && plane.replace(water).is_some()
            {
                return Err("Ambiguous swimming surface".into());
            }
        }
        if let Some(plane) = plane {
            pools.push(Pool {
                inverse,
                // Physics and rendering share the same f32 rounding.
                surface: plane.w_axis.y,
                plane,
            });
        }
    }
    Ok(pools)
}

impl Campaign {
    /// Waterline at a world-space position in metres. Pool footprints
    /// rotate with their level. Outside them use the coastal waterline.
    pub fn water_surface_at(&self, feet: Vec3) -> Option<f32> {
        self.pools
            .iter()
            .find(|pool| {
                let p = pool.inverse.transform_point3(feet);
                p.x.abs() <= 100. && p.y.abs() <= 100. && p.z >= -100.
            })
            .map(|pool| pool.surface)
            .or_else(|| self.water.map(|(_, surface, _)| surface))
    }
    /// Local water transforms from [-1,1]² in XZ. BP_HyperWater_C has no
    /// static mesh, and its optional translucent alternative is hidden.
    pub fn pools(&self) -> impl Iterator<Item = Mat4> + '_ {
        self.pools.iter().map(|pool| {
            let m = pool.plane;
            Mat4::from_cols(m.x_axis * 50., Vec3::Y.extend(0.), m.y_axis * 50., m.w_axis)
        })
    }
}

/// Cross the deck, jump past the entry piles, dive, resurface, sprint-swim
/// and climb out via the ramp. The tape uses ordinary 120 Hz controls only.
pub fn swimming_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    let [m]: [Mat4; 1] = c
        .pools()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "Requires one matched pool")?;
    let at = |g: &Campaign| m.inverse().transform_point3(g.player.position);
    if c.tick != 0 || at(c).distance(Vec3::new(0.636, 0.2, -2.04)) > 0.15 {
        return Err("Start at the LI_Swimming player start".into());
    }
    let mut tape = Vec::new();
    let oxygen = |g: &Campaign| g.play.attribute_values("Oxygen").map_or(0., |p| p.0);
    let initial = oxygen(c);
    if initial <= 0. {
        return Err("Missing starting oxygen".into());
    }
    let mut stroke = |g: &mut Campaign, ticks, axis: Vec3, buttons| {
        for n in 0..ticks {
            let command = Command {
                movement: axis.to_array(),
                buttons: if n == 0 { buttons } else { buttons & !JUMP },
                ..Default::default()
            };
            let previous = g.player.position;
            g.step(command)?;
            if previous.distance(g.player.position) > 0.35
                || g.floor.blocked(g.player.position, RADIUS)
            {
                return Err(format!("Unsupported swimming move at tick {}", g.tick));
            }
            tape.push(command);
        }
        Ok::<_, String>(())
    };
    stroke(c, 105, Vec3::Z, 0)?;
    stroke(c, 130, Vec3::X, 0)?;
    inspect(c, "deck");
    stroke(c, 205, Vec3::Z, JUMP)?;
    if c.player.mode != Mode::Swimming || oxygen(c) != initial {
        return Err("Pool entry missed".into());
    }
    inspect(c, "swim");
    stroke(c, 165, Vec3::NEG_Y, 0)?;
    stroke(c, 360, Vec3::ZERO, 0)?;
    let spent = initial - oxygen(c);
    if at(c).y > -3. || spent < initial * 0.12 {
        return Err("Dive failed to consume oxygen".into());
    }
    inspect(c, "dive");
    stroke(c, 205, Vec3::Y, 0)?;
    if at(c).y < -1.6 || initial - oxygen(c) >= spent {
        return Err("Did not resurface".into());
    }
    inspect(c, "surface");
    let reserve = c.player.stamina;
    stroke(c, 136, Vec3::Z, SPRINT)?;
    if c.player.mode != Mode::Swimming || c.player.stamina >= reserve {
        return Err("Sprint swim failed".into());
    }
    inspect(c, "sprint");
    stroke(c, 130, Vec3::Z, 0)?;
    stroke(c, 240, Vec3::ZERO, 0)?;
    if c.player.mode != Mode::Grounded
        || at(c).z < 1.
        || c.player.stamina < reserve
        || oxygen(c) != initial
    {
        return Err("Pool exit or recovery failed".into());
    }
    inspect(c, "ramp");
    Ok(tape)
}

#[test]
#[ignore = "requires mounted project"]
fn mounted_pool_crossing_and_exposure() -> Result<(), String> {
    use std::time::{SystemTime, UNIX_EPOCH};
    let dir = PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ARCHIVE").unwrap());
    let p = Project::mount(&dir)?;
    let level = p.resolve("LI_Swimming")?;
    let id = level.to_string();
    let open = || Campaign::open(&dir, &p, p.showcase, Some(&id));
    let mut c = open()?;
    let local = Campaign::open(&dir, &p, level, None)?;
    for g in [&c, &local] {
        let [m]: [Mat4; 1] = g.pools().collect::<Vec<_>>().try_into().unwrap();
        let center = m.w_axis.truncate();
        assert_eq!(g.water_surface_at(center), Some(center.y));
        for pt in [Vec3::X * 1.02, Vec3::NEG_Z * 1.02, Vec3::NEG_Y * 5.1] {
            assert_eq!(
                g.water_surface_at(m.transform_point3(pt)),
                g.water.map(|w| w.1)
            );
        }
    }
    let mut points = Vec::new();
    let tape = swimming_tour(&mut c, |run, s| points.push((s.to_owned(), run.tick)))?;
    assert_eq!(points.len(), 6);
    let dive = points[2].1 as usize;
    assert_eq!(c.verify_replay(&c.export_replay()?)?.digest(), c.digest());
    let mut underwater = open()?;
    for &cmd in &tape[..dive] {
        underwater.step(cmd)?;
    }
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("fp-pool-{nonce}")),
        "dive",
    )
    .unwrap();
    underwater.save(&slot)?;
    let (mut continued, backup) = underwater.load(&slot)?;
    assert!(!backup);
    assert_eq!(continued.digest(), underwater.digest());
    for &cmd in &tape[dive..] {
        continued.step(cmd)?;
    }
    assert_eq!(continued.digest(), c.digest());
    let value = |g: &Campaign, k: &str| g.play.attribute_values(k).unwrap().0;
    let before = value(&underwater, "Oxygen");
    for _ in 0..120 {
        underwater.step(Command::default())?;
    }
    assert!((before - value(&underwater, "Oxygen") - 4.).abs() < 1e-6);
    for _ in 0..2550 {
        underwater.step(Command::default())?;
    }
    assert_eq!(value(&underwater, "Oxygen"), 0.);
    let hp = value(&underwater, "Health");
    for _ in 0..120 {
        underwater.step(Command::default())?;
    }
    assert!((hp - value(&underwater, "Health") - 3.8).abs() < 0.01);
    for &cmd in &tape[dive..] {
        underwater.step(cmd)?;
    }
    assert_eq!(value(&underwater, "Oxygen"), 100.);
    let hp = value(&underwater, "Health");
    for _ in 0..120 {
        underwater.step(Command::default())?;
    }
    assert!(value(&underwater, "Health") > hp);
    eprintln!(
        "{points:?}, {} ticks, digest {:016x}",
        tape.len(),
        c.digest()
    );
    Ok(())
}
