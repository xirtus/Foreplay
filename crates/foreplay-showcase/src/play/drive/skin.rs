//! Draw an imported car ([`CarModel`]) on a live [`Vehicle`]: the body and
//! attached panels deformed by the rig's crush zones and dents (normals
//! re-derived from the bent surface), bent panels sprung off their seams,
//! detached panels riding their debris bodies, glass that cracks (darker,
//! crazed normals) then disappears, and the model's own wheels spinning,
//! steering and riding the suspension.

use super::fit::{CarModel, Piece, Region};
use crate::mesh::{mat, Mesh, Vertex};
use crate::play::{DynDraw, TexturedDraw};
use bevy_math::{Mat4, Vec3};
use foreplay_gameplay::vehicle::{Attach, GlassState, PartKind};
use foreplay_gameplay::Vehicle;
use std::sync::Arc;

/// Per-car cache of the deformed meshes.
pub struct CarSkin {
    pub model: Arc<CarModel>,
    /// Damage revision (and burnt state) the cached body meshes were built for.
    rev: Option<(u32, bool, u8)>,
    body: Vec<Arc<Mesh>>,
    wheels: [Vec<Arc<Mesh>>; 4],
    /// Per piece: the area-weighted vertex normals of the undeformed mesh.
    rest_acc: Vec<Vec<Vec3>>,
}

impl std::fmt::Debug for CarSkin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CarSkin").field("model", &self.model.def.id).field("rev", &self.rev).finish()
    }
}

fn acc_normals(pos: &[Vec3], idx: &[u32]) -> Vec<Vec3> {
    let mut acc = vec![Vec3::ZERO; pos.len()];
    for t in idx.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| pos[i as usize]);
        let n = (b - a).cross(c - a);
        for &i in t {
            acc[i as usize] += n;
        }
    }
    for n in &mut acc {
        *n = n.normalize_or_zero();
    }
    acc
}

fn hash3(p: Vec3) -> Vec3 {
    let h = |x: f32| (x.sin() * 43_758.547).fract();
    Vec3::new(h(p.x * 127.1 + p.y * 311.7 + p.z * 74.7), h(p.x * 269.5 + p.y * 183.3 + p.z * 246.1), h(p.x * 113.5 + p.y * 271.9 + p.z * 124.6)) * 2.0 - 1.0
}

/// Convert a piece (positions / normals given) to an island mesh.
/// Mud coat level quantised for mesh rebuilds (0 clean .. 10 caked, +16 wet).
fn mud_key(car: &Vehicle) -> u8 {
    let g = car.grime;
    (g.mud * 10.0).round() as u8 + if g.wet > 0.5 { 16 } else { 0 }
}

/// Mud splashed up the body from the sills: caked low down and behind the
/// wheels, spattered higher as the coat builds. `lo`/`hi` = body y range.
fn mud_at(p: Vec3, level: f32, lo: f32, hi: f32) -> f32 {
    if level <= 0.0 {
        return 0.0;
    }
    let reach = lo + (hi - lo) * (0.25 + 0.45 * level);
    let h = ((reach - p.y) / (reach - lo).max(0.05)).clamp(0.0, 1.0);
    let spatter = hash3((p * 7.0).floor()).x * 0.5 + 0.5;
    (h * h * (3.0 - 2.0 * h) * (0.55 + 0.45 * level) * (0.7 + 0.6 * spatter)).min(1.0) * level.sqrt()
}

fn to_mesh(pc: &Piece, pos: &[Vec3], nrm: &[Vec3], tint: Option<[f32; 4]>, crazed: bool) -> Mesh {
    to_mesh_mud(pc, pos, nrm, tint, crazed, None)
}

fn to_mesh_mud(pc: &Piece, pos: &[Vec3], nrm: &[Vec3], tint: Option<[f32; 4]>, crazed: bool, mud: Option<(f32, bool, f32, f32)>) -> Mesh {
    let textured = pc.textured();
    let vertices = (0..pos.len())
        .map(|i| {
            let mut n = nrm[i];
            if crazed {
                // crazing: cell-wise random facets over the pane
                let cell = (pos[i] * 9.0).floor();
                n = (n + hash3(cell) * 0.35).normalize_or(n);
            }
            let mut color = pc.colors[i];
            if let Some(t) = tint {
                color = [color[0] * t[0], color[1] * t[1], color[2] * t[2], (color[3] * t[3]).min(1.0)];
            }
            let (m, mut aux, mut wind) = if textured {
                (mat::GLOSS_PAINT, pc.material.metallic, pc.material.roughness)
            } else {
                (pc.mat, pc.aux, 0.0)
            };
            if let Some((level, wet, lo, hi)) = mud {
                let a = mud_at(pos[i], level, lo, hi);
                if a > 0.0 {
                    let c = if wet { [0.20, 0.155, 0.11] } else { [0.47, 0.40, 0.31] };
                    for k in 0..3 {
                        color[k] += (c[k] - color[k]) * a;
                    }
                    if textured {
                        aux *= 1.0 - a;
                        wind += (if wet { 0.35 } else { 0.95 } - wind) * a;
                    }
                }
            }
            Vertex { pos: pos[i].to_array(), normal: n.to_array(), uv: pc.uvs[i], color, mat: m, aux, wind, ao: 1.0 }
        })
        .collect();
    Mesh { vertices, indices: pc.indices.clone() }
}

impl CarSkin {
    #[must_use]
    pub fn new(model: Arc<CarModel>) -> Self {
        let rest_acc = model.pieces.iter().map(|p| acc_normals(&p.positions, &p.indices)).collect();
        let wheels = std::array::from_fn(|k| model.wheels[k].iter().map(|p| Arc::new(to_mesh(p, &p.positions, &p.normals, None, false))).collect());
        Self { model, rev: None, body: Vec::new(), wheels, rest_acc }
    }

    fn rebuild(&mut self, car: &Vehicle) {
        let dmg = &car.damage;
        let spec = &car.spec;
        let fresh = dmg.revision == 0 && dmg.impacts == 0;
        // a burnt-out shell: charred paint, soot-black trim, no gloss
        let burnt = car.wrecked;
        let mud_level = f32::from(mud_key(car) & 15) / 10.0;
        let mud_wet = mud_key(car) >= 16;
        let (lo, hi) = (-spec.half_extents[1] - 0.1, spec.half_extents[1] * 0.9 + spec.cabin_height_m);
        self.body = self
            .model
            .pieces
            .iter()
            .zip(&self.rest_acc)
            .map(|(pc, rest)| {
                let (pos, nrm) = if fresh {
                    (pc.positions.clone(), pc.normals.clone())
                } else {
                    let pos: Vec<Vec3> = pc.positions.iter().map(|p| dmg.deform(*p, spec)).collect();
                    let acc = acc_normals(&pos, &pc.indices);
                    // keep the authored shading, add the change of the surface
                    let nrm = pc.normals.iter().zip(acc.iter().zip(rest)).map(|(n, (a, r))| (*n + *a - *r).normalize_or(*n)).collect();
                    (pos, nrm)
                };
                let (tint, crazed) = match pc.region {
                    Region::Glass(p) if dmg.glass[p as usize] == GlassState::Cracked => (Some([0.55, 0.57, 0.6, 1.35]), true),
                    _ if burnt => (Some([0.075, 0.068, 0.062, 1.0]), false),
                    _ => (None, false),
                };
                let mud = (!matches!(pc.region, Region::Glass(_)) && !burnt).then_some((mud_level, mud_wet, lo, hi));
                Arc::new(to_mesh_mud(pc, &pos, &nrm, tint, crazed, mud))
            })
            .collect();
        self.rev = Some((dmg.revision, burnt, mud_key(car)));
    }

    /// Everything to draw for `car` this frame: island meshes and textured meshes.
    pub fn draws(&mut self, car: &Vehicle, dyn_out: &mut Vec<DynDraw>, tex_out: &mut Vec<TexturedDraw>) {
        if self.rev != Some((car.damage.revision, car.wrecked, mud_key(car))) {
            self.rebuild(car);
        }
        let model = self.model.clone();
        let car_m = Mat4::from_rotation_translation(car.rot, car.pos);
        let mut emit = |pc: &Piece, mesh: &Arc<Mesh>, m: Mat4| {
            if let Some(albedo) = &pc.material.albedo {
                tex_out.push(TexturedDraw {
                    mesh: mesh.clone(),
                    model: m,
                    albedo: albedo.clone(),
                    normal: pc.material.normal.clone(),
                    metal_rough: pc.material.metal_rough.clone(),
                    blend: pc.material.blend,
                    wet: car.grime.wet,
                });
            } else {
                dyn_out.push(DynDraw { mesh: mesh.clone(), model: m });
            }
        };
        for (pc, mesh) in model.pieces.iter().zip(&self.body) {
            let m = match pc.region {
                Region::Body => car_m,
                Region::K10(part) => car_m * car.k10.as_ref().map_or(Mat4::IDENTITY, |rig| rig.part_transform(part)),
                Region::Glass(p) => {
                    if car.damage.glass[p as usize] == GlassState::Shattered {
                        continue;
                    }
                    car_m
                }
                Region::Panel(pk) => match car.damage.parts[pk.index()] {
                    Attach::Detached => continue,
                    Attach::Intact => car_m,
                    Attach::Bent => car_m * bent_offset(pk, model.part_boxes[pk.index()], car.hinge(pk).map_or(0.0, |h| h.angle)),
                },
            };
            emit(pc, mesh, m);
        }
        let r_mean = car.spec.wheel_radius_m;
        let inv = car.rot.inverse();
        for (i, w) in car.wheels.iter().enumerate() {
            if !w.attached {
                continue;
            }
            let hub_local = inv * (w.hub - car.pos) + Vec3::Y * (model.wheel_radius[i] - r_mean);
            let m = car_m * Mat4::from_translation(hub_local) * Mat4::from_rotation_y(-w.steer) * Mat4::from_rotation_x(w.spin);
            for (pc, mesh) in model.wheels[i].iter().zip(&self.wheels[i]) {
                emit(pc, mesh, m);
            }
        }
        for d in &car.debris {
            let part = d.body.part;
            let m = Mat4::from_rotation_translation(d.body.rot, d.body.pos);
            if part.is_wheel() {
                let k = part.index() - PartKind::WheelFL.index();
                let spin = Mat4::from_rotation_x(d.body.age * 3.0);
                for (pc, mesh) in model.wheels[k].iter().zip(&self.wheels[k]) {
                    emit(pc, mesh, m * spin);
                }
            } else {
                let m = m * Mat4::from_translation(-d.center_local);
                for (pc, mesh) in model.pieces.iter().zip(&self.body) {
                    if pc.region == Region::Panel(part) {
                        emit(pc, mesh, m);
                    }
                }
            }
        }
    }
}

/// A bent panel springs off its seam and hangs on its hinge: the hood and
/// trunk lift at the free edge, doors swing open, bumpers sag; `swing` is
/// the live hinge angle from the rig (0 = resting on the seam).
fn bent_offset(pk: PartKind, (c, h): (Vec3, Vec3), swing: f32) -> Mat4 {
    let about = |pivot: Vec3, axis: Vec3, ang: f32| Mat4::from_translation(pivot) * Mat4::from_axis_angle(axis, ang) * Mat4::from_translation(-pivot);
    match pk {
        // hinged at the windscreen end, front edge pops up
        PartKind::Hood => about(c - Vec3::Z * h.z, Vec3::X, -0.12 - swing),
        PartKind::Trunk => about(c + Vec3::Z * h.z, Vec3::X, 0.12 + swing),
        // front-hinged doors swing out about their leading edge
        PartKind::DoorLeft => about(c + Vec3::Z * h.z + Vec3::X * h.x, Vec3::Y, -0.1 - swing),
        PartKind::DoorRight => about(c + Vec3::Z * h.z - Vec3::X * h.x, Vec3::Y, 0.1 + swing),
        // hanging by the left mount, the right end drops
        PartKind::BumperFront => about(c + Vec3::X * h.x, Vec3::Z, 0.08 + swing) * Mat4::from_translation(Vec3::new(0.0, -0.03, 0.0)),
        PartKind::BumperRear => about(c + Vec3::X * h.x, Vec3::Z, 0.08 + swing) * Mat4::from_translation(Vec3::new(0.0, -0.03, 0.0)),
        _ => Mat4::IDENTITY,
    }
}
