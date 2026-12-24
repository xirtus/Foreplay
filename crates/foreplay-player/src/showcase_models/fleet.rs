// SPDX-License-Identifier: MPL-2.0
//! Local RainGame vehicle mounts for Golden. Mirrors the four axle pivots
//! in build_caiman_4x4 and build_condor_sedan (tools/blender/build_vehicles.py).
//! One vertex/index upload per model, one independent pose per visible car.
use super::*;
use bevy_math::{Mat3, Quat, vec3};
use foreplay_player::showcase::harbor::{Street, Traveler, ground};

pub(super) struct Fleet {
    pub(super) actors: [Actor; 2],
    pub(super) drivers: [Option<(Mat4, f32)>; 4],
}
const JEEP: usize = 0;
const SEDAN: usize = 1;
impl Fleet {
    pub(super) fn new(
        models: &Models,
        device: &Device,
        queue: &Queue,
        root: &Path,
    ) -> Result<Self, String> {
        if root.as_os_str().is_empty() {
            return Err(
                "Set FOREPLAY_TRAFFIC_MODELS to the RainGame model folder or unset it".into(),
            );
        }
        let load = |name: &str, triangles: u32| {
            let path = root.join(name);
            let actor = models
                .upload_actor(device, queue, Game::Driving, Shape::Car, &path, 4)
                .map_err(|e| format!("FOREPLAY_TRAFFIC_MODELS {}: {e}", path.display()))?;
            if actor.source.vehicle.is_none() || actor.count != 3 * triangles {
                return Err(format!(
                    "{name}: expected RainGame four-wheel rig and {triangles} triangles"
                ));
            }
            Ok(actor)
        };
        Ok(Self {
            drivers: [None; 4],
            actors: [
                load("caiman_4x4.glb", 42824)?,
                load("condor_sedan.glb", 21058)?,
            ],
        })
    }

    pub(super) fn prepare(
        &mut self,
        queue: &Queue,
        street: &Street,
        player: Option<&Item>,
        time: f32,
    ) -> Result<(), String> {
        self.drivers.fill(None);
        for actor in &mut self.actors {
            actor.active = 0;
        }
        if let Some(car) = player {
            let actor = &mut self.actors[JEEP];
            let mut obj = actor.source.pose(car, time, 0.)?;
            let turn = if car.wheels[0].abs() > 0.062 && (time * 1.65).fract() < 0.55 {
                -car.wheels[0].signum()
            } else {
                0.
            };
            obj.effect = [0., 3., u8::from(street.braking()) as f32, turn];
            let angle = car.wheels[0] * 2.65;
            let hub = Mat4::from_translation(vec3(-0.38, 1., -0.08))
                * Mat4::from_rotation_x(-28f32.to_radians());
            obj.bones[5] = (hub * Mat4::from_rotation_z(angle) * hub.inverse()).to_cols_array_2d();
            self.drivers[actor.active] = Some((Mat4::from_cols_array_2d(&obj.model), angle));
            write(actor, queue, obj)?;
        }
        for a in street.travelers().filter(|a| !a.walker) {
            let kind = if matches!(a.id, 1 | 4 | 6) {
                JEEP
            } else {
                SEDAN
            };
            let actor = &mut self.actors[kind];
            let obj = courier(&actor.source, a)?;
            if kind == JEEP {
                *self
                    .drivers
                    .get_mut(actor.active)
                    .ok_or("Unexpected driver count")? =
                    Some((Mat4::from_cols_array_2d(&obj.model), 0.));
            }
            write(actor, queue, obj)?;
        }
        Ok(())
    }
}

fn write(actor: &mut Actor, queue: &Queue, mut obj: Object) -> Result<(), String> {
    seat_wheels(&actor.source, &mut obj)?;
    let slot = actor
        .instances
        .get(actor.active)
        .ok_or("Unexpected Windward traffic population")?;
    queue.write_buffer(&slot.object, 0, bytemuck::bytes_of(&obj));
    actor.active += 1;
    Ok(())
}

fn courier(source: &Source, a: Traveler) -> Result<Object, String> {
    let rig = source.vehicle.as_ref().ok_or("Traffic wheel rig missing")?;
    // Preserve aspect ratios. Validate both body overhangs against the lane
    // solver's 4.1 m stop gap and 1 m lateral clearance.
    let extent = source.min.abs().max(source.max.abs());
    let scale = (1.97 / extent.z).min(0.96 / extent.x);
    let p = a.feet;
    let [lf, rf, lb, rb] = rig
        .hubs
        .map(|h| ground(p.x - h.x * scale, p.z - h.z * scale));
    let track = (rig.hubs[1].x - rig.hubs[0].x) * scale;
    let span = (rig.hubs[2].z - rig.hubs[0].z) * scale;
    let front = vec3(0., (lf + rf - lb - rb) * 0.5, span).normalize();
    let up = vec3(-track, (rf + rb - lf - lb) * 0.5, 0.)
        .cross(front)
        .normalize();
    let q = Quat::from_mat3(&Mat3::from_cols(front.cross(up), up, -front));
    let anchor = p.with_y((lf + rf + lb + rb) * 0.25);
    let model = Mat4::from_scale_rotation_translation(Vec3::splat(scale), q, anchor);
    let mut bones = [Mat4::IDENTITY.to_cols_array_2d(); JOINTS];
    let radius = rig.hubs[0].y * scale;
    for (b, m) in bones.iter_mut().zip(rig.pose(0., a.travel / radius)) {
        *b = m.to_cols_array_2d();
    }
    Ok(Object {
        model: model.to_cols_array_2d(),
        normal: model.inverse().transpose().to_cols_array_2d(),
        effect: [0., 4. + a.id as f32, u8::from(a.speed < 0.45) as f32, 0.],
        bones,
    })
}

// CPU suspension drives the player's chassis. Seat each rendered tire on
// its own road triangle without altering simulation, controls or the replay.
fn seat_wheels(source: &Source, obj: &mut Object) -> Result<(), String> {
    let model = Mat4::from_cols_array_2d(&obj.model);
    let inv = model.inverse();
    let scale = model.y_axis.truncate().length();
    let rig = source.vehicle.as_ref().ok_or("Missing road wheels")?;
    for (b, h) in obj.bones[1..5].iter_mut().zip(rig.hubs) {
        let p = model.transform_point3(h);
        let delta = (ground(p.x, p.z) + h.y * scale - p.y).clamp(-0.16, 0.16);
        let shift = Mat4::from_translation(inv.transform_vector3(Vec3::Y * delta));
        *b = (shift * Mat4::from_cols_array_2d(b)).to_cols_array_2d();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::showcase::{api::LabInput, harbor::SERVICE_X};

    #[test]
    fn signals_follow_pedal_and_handbrake() {
        let mut session = Session::new(Game::Driving, false).unwrap();
        for (primary, modifier) in [(true, false), (false, false), (false, true), (false, false)] {
            session.step(LabInput {
                primary,
                modifier,
                ..Default::default()
            });
            assert_eq!(session.harbor().unwrap().braking(), primary || modifier);
        }
    }

    #[test]
    #[ignore = "requires both local RainGame GLBs"]
    fn contact_and_mesh_clearance() -> Result<(), String> {
        let root = std::env::var_os("FOREPLAY_TRAFFIC_MODELS")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("FOREPLAY_CAIMAN_GLB").and_then(|p| {
                    PathBuf::from(p)
                        .canonicalize()
                        .ok()?
                        .parent()
                        .map(Path::to_owned)
                })
            })
            .ok_or("set FOREPLAY_TRAFFIC_MODELS")?;
        let mut session = Session::new(Game::Driving, true)?;
        let sources = ["caiman_4x4.glb", "condor_sedan.glb"]
            .map(|n| Source::load(Shape::Car, &root.join(n)).unwrap());
        for (i, s) in sources.iter().enumerate() {
            assert_eq!(s.indices.len() / 3, [42824, 21058][i]);
            for finish in [5., 6., 8., 10., 11.] {
                assert!(
                    s.vertices.iter().any(|p| p.uv[0] == finish),
                    "{i} finish {finish}"
                );
            }
        }
        for frame in 0..1040 {
            session.step(Default::default());
            if frame % 64 != 0 {
                continue;
            }
            for a in session.harbor().unwrap().travelers().filter(|a| !a.walker) {
                let source = &sources[usize::from(!matches!(a.id, 1 | 4 | 6))];
                let mut pose = courier(source, a)?;
                seat_wheels(source, &mut pose)?;
                let model = Mat4::from_cols_array_2d(&pose.model);
                let bones: [Mat4; 6] =
                    std::array::from_fn(|i| model * Mat4::from_cols_array_2d(&pose.bones[i]));
                for (b, h) in bones[1..].iter().zip(source.vehicle.as_ref().unwrap().hubs) {
                    let p = b.transform_point3(h);
                    assert!(
                        (p.y - ground(p.x, p.z) - h.y * model.y_axis.truncate().length()).abs()
                            < 0.001
                    );
                }
                for v in &source.vertices {
                    let p = bones[v.joint[0] as usize].transform_point3(v.position.into());
                    assert!(
                        (p.x - SERVICE_X).abs() < 1. && (p.z - a.feet.z).abs() < 2.04,
                        "{p:?} vs {:?}",
                        a.feet
                    );
                }
            }
        }
        Ok(())
    }
}
