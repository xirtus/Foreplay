// SPDX-License-Identifier: MPL-2.0
//! The car of the block, drawn from its real parts (`foreplay-crumple`) as they stand: bent, torn
//! off, hanging on a bolt or lying in the street.

use std::sync::{Arc, OnceLock};

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_crumple::kit::{Finish, Trim};
use foreplay_crumple::live::Pattern;
use foreplay_gameplay::Vehicle;
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

use crate::action::instance;
use crate::house::Scene;
use crate::kit::packed;
use crate::life::{BODY, DULL, GLOSS, METAL, finish};
use crate::render::{Renderer, Res};

/// Our 2000 saloon.
const MODEL: &str = "poplin";

/// The parts of the car as new. Working them out takes some ten seconds, so it is done once.
pub fn pattern() -> Arc<Pattern> {
    static MADE: OnceLock<Arc<Pattern>> = OnceLock::new();
    MADE.get_or_init(|| Arc::new(Pattern::new(foreplay_crumple::CARS.iter().find(|c| c.name == MODEL).expect("it is in our garage")))).clone()
}

/// How a part looks, also what shows only through a broken pane or under a torn hood.
fn look(f: Finish, t: &Trim) -> (f32, [f32; 3]) {
    match f {
        Finish::Paint => (GLOSS, t.paint),
        Finish::Leather | Finish::Weave | Finish::Fascia => (DULL, t.seats),
        Finish::Carpet | Finish::FasciaDark => (DULL, t.carpet),
        Finish::Lining => (DULL, [0.40, 0.38, 0.34]),
        Finish::Iron | Finish::Tube => (DULL, [0.10; 3]),
        Finish::Copper => (METAL, [0.72, 0.38, 0.23]),
        Finish::Gold => (METAL, [0.80, 0.52, 0.17]),
        Finish::Walnut => (GLOSS, [0.085, 0.038, 0.017]),
        f => finish(f, t).unwrap_or((DULL, [0.03; 3])),
    }
}

/// The meshes of the car and what they show at the moment.
#[derive(Debug)]
pub struct Shape {
    pattern: Arc<Pattern>,
    looks: Vec<(f32, f32)>,
    /// The body with everything that can come off it, then the four wheels.
    protos: [u32; 5],
    /// Parts of the body, and where the points of each begin in its mesh.
    body: Vec<(usize, usize)>,
    points: usize,
    revision: u32,
    moving: bool,
}

impl Shape {
    pub fn new(s: &mut Scene, car: &Vehicle) -> Self {
        let origin = car.shell().map_or(Vec3::ZERO, |s| s.origin());
        let pattern = pattern();
        let looks = pattern.parts.iter().map(|p| look(p.finish, &pattern.trim)).map(|(aux, c)| (aux, packed(c))).collect();
        let mut out = Self { pattern: pattern.clone(), looks, protos: [0; 5], body: Vec::new(), points: 0, revision: 0, moving: false };
        for slot in 0..5 {
            let (mut vertices, mut indices) = (Vec::new(), Vec::new());
            for (k, p) in pattern.parts.iter().enumerate().filter(|(_, p)| p.wheel.map_or(0, |w| w as usize + 1) == slot) {
                let n = vertices.len() as u32;
                let (hub, r) = (if slot > 0 { pattern.hubs[slot - 1] } else { origin }, p.points.start as usize..p.points.end as usize);
                vertices.extend(pattern.skin.points[r.clone()].iter().zip(&pattern.skin.normals[r]).map(|(x, m)| out.vertex(k, *x - hub, *m)));
                indices.extend(pattern.skin.tris[p.tris.start as usize..p.tris.end as usize].iter().flatten().map(|i| i - p.points.start + n));
                if slot == 0 {
                    out.body.push((k, n as usize));
                }
            }
            if slot == 0 {
                out.points = vertices.len();
            }
            out.protos[slot] = s.protos.len() as u32;
            s.protos.push(ScatterPrototype { lods: vec![ScatterLod { vertices, indices, min_px: 0.0 }], material: BODY, two_sided: true });
        }
        out
    }

    fn vertex(&self, part: usize, at: Vec3, normal: Vec3) -> ScatterVertex {
        let (aux, colour) = self.looks[part];
        ScatterVertex { pos: at.to_array(), normal: normal.to_array(), uv: [colour, 0.0], aux }
    }

    /// Draws the car as new again.
    pub fn renew(&mut self) {
        self.revision = u32::MAX;
    }

    /// Hands the renderer the metal as it is bent now, if that has changed.
    pub fn follow(&mut self, car: &Vehicle, r: &Renderer) -> Res<()> {
        let Some(shell) = car.shell() else { return Ok(()) };
        // what swings or flies has to be drawn anew each time, and once more when it has come to rest
        let moving = shell.dangling().iter().any(|d| !d.asleep()) || shell.scraps.iter().any(|x| x.body.vel.length_squared() > 0.01) || !shell.scraps.is_empty() && car.vel.length_squared() > 0.01;
        if self.revision == shell.revision() && !moving && !self.moving {
            return Ok(());
        }
        (self.revision, self.moving) = (shell.revision(), moving);
        r.reshape(self.protos[0], &self.bent(car))
    }

    fn bent(&self, car: &Vehicle) -> Vec<ScatterVertex> {
        let Some(shell) = car.shell() else { return Vec::new() };
        let (points, normals) = shell.skin(car.pos, car.rot);
        // what is gone shrinks to a point inside the car
        let mut out = vec![ScatterVertex { pos: [0.0; 3], normal: [0.0, 1.0, 0.0], uv: [0.0; 2], aux: DULL }; self.points];
        let origin = shell.origin();
        for &(k, first) in &self.body {
            if !shell.wreck().drawn(k) {
                continue;
            }
            let p = &self.pattern.parts[k];
            let (turn, by) = shell.dangling().iter().find(|d| d.bodies.contains(&p.body)).map_or((Quat::IDENTITY, Vec3::ZERO), |d| {
                let (q, m) = d.place();
                (q, q * origin + m - origin)
            });
            for (o, i) in out[first..].iter_mut().zip(p.points.start as usize..p.points.end as usize) {
                *o = self.vertex(k, turn * points[i] + by, turn * normals[i]);
            }
        }
        // pieces that came off lie where they fell
        let back = car.rot.inverse();
        for x in &shell.scraps {
            let m = &x.scrap.mesh;
            for (k, r, _) in &x.scrap.parts {
                let Some(&(k, first)) = self.body.iter().find(|b| b.0 == *k as usize) else { continue };
                for (o, i) in out[first..].iter_mut().zip(r.start as usize..r.end as usize) {
                    *o = self.vertex(k, back * (x.body.pos + x.body.rot * m.points[i] - car.pos), back * (x.body.rot * m.normals[i]));
                }
            }
        }
        out
    }

    /// Where everything is on the island, for a car of the block at `site`.
    pub fn lay(&self, car: &Vehicle, site: Mat4) -> [ScatterInstance; 5] {
        let frame = site * Mat4::from_rotation_translation(car.rot, car.pos);
        std::array::from_fn(|slot| {
            let m = match (slot.checked_sub(1), car.shell()) {
                (None, _) => frame,
                (Some(w), Some(shell)) => {
                    let there = self.pattern.parts.iter().enumerate().any(|(k, p)| p.wheel == Some(w as u8) && shell.wreck().drawn(k));
                    let wheel = &car.wheels[w];
                    let bent = shell.wheel(w, car.pos, car.rot).1;
                    let turn = bent * Quat::from_rotation_y(-wheel.steer) * Quat::from_rotation_z(car.corners[w].camber) * Quat::from_rotation_x(wheel.spin);
                    if there { frame * Mat4::from_rotation_translation(turn, car.rot.inverse() * (wheel.hub - car.pos)) } else { Mat4::ZERO }
                }
                _ => Mat4::ZERO,
            };
            instance(m, self.protos[slot], 1, 0.0)
        })
    }
}
