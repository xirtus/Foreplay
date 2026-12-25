// SPDX-License-Identifier: MPL-2.0
//! What grows and lies on open ground round the viewer: blades of grass, sorrel, ferns, fallen
//! leaves and twigs, each a thing of its own. The patch goes along with the eyes, and every plant
//! has its place on the island, so it is there again when they come back.

use bevy_math::{Vec2, Vec3, Vec3Swizzles as _};
use foreplay_tessera_scatter::undergrowth::{Rng, UNDERGROWTH_WGSL, fern, grass, leaf, noise, oak_leaf, place, sorrel, twig};
use foreplay_tessera_scatter::{ScatterInstance, Sway};

use crate::house::Scene;
use crate::render::{Renderer, Res};
use crate::walls::Walls;

/// The undergrowth's materials come after those of the city.
const FIRST: u32 = 70;
/// Most plants at once.
const ROOM: usize = 90_000;
/// Of these, most of each kind: grass, sorrel, fern, leaf, oak leaf, twig.
const KINDS: [u32; 6] = [ROOM as u32, 4000, 1000, 2500, 3500, 1000];
/// How far they reach, metres, and how far the eyes go before the patch follows.
const FAR: f32 = 30.0;
const FOLLOW: f32 = 2.5;
/// Rings round the eyes: out to where, how far plants stand apart, and how much larger they are to
/// cover the same ground.
const RINGS: [(f32, f32, f32); 3] = [(6.5, 0.085, 1.0), (14.0, 0.15, 1.3), (FAR, 0.24, 1.9)];

/// The city's material with the near ground in it.
pub fn material(city: &str) -> String {
    // these stand in one file, and some have names in common
    let own = |text: &str, names: &[&str], with: &str| names.iter().fold(text.to_owned(), |t, n| t.replace(&format!("{n}("), &format!("{with}{n}(")));
    let hook = "fn close_up(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, dist: f32) {}";
    let side = "fn lit_side(s: ScatterSurface, n: vec3f) -> vec3f { return n; }";
    let skin = ["fn skin_sun(dye: vec3f, n: vec3f, l: vec3f, open: f32) -> vec3f { return dye * max(dot(n, l), 0.0) * open; }", "fn skin_sky(dye: vec3f, sky: vec3f) -> vec3f { return dye * sky; }"];
    let hair = "fn hair_sun(dye: vec3f, n: vec3f, v: vec3f, l: vec3f, open: f32) -> vec3f { return dye * max(dot(n, l), 0.0) * open; }";
    assert!(city.contains(hook) && city.contains(side) && city.contains(hair) && skin.iter().all(|f| city.contains(f)), "the city's material has lost its place for the near ground or for people");
    [
        &own(UNDERGROWTH_WGSL, &["vnoise3", "fbm3", "h1", "h3"], "plant_"),
        foreplay_soil::SOIL_LOOK_WGSL,
        &own(foreplay_soil::PIECE_LOOK_WGSL, &["bump"], "piece_"),
        foreplay_causeway::ROAD_STONE_WGSL,
        foreplay_persona::finished::HAIR_WGSL,
        foreplay_persona::finished::SKIN_WGSL,
        &city.replace(hook, "").replace(side, "").replace(hair, "").replace(skin[0], "").replace(skin[1], ""),
        include_str!("closeup.wgsl"),
    ]
    .join("\n")
}

pub struct Yard {
    /// Its first piece in the list of everything drawn.
    pub first: usize,
    protos: u32,
    at: Option<Vec2>,
    pub instances: Vec<ScatterInstance>,
}

impl Yard {
    /// Adds the plants, and room for the patch, to the scene.
    pub fn new(s: &mut Scene) -> Self {
        let protos = s.protos.len() as u32;
        for mut p in [grass(), sorrel(), fern(3), leaf(), oak_leaf(), twig()] {
            p.material += FIRST;
            s.protos.push(p);
        }
        let first = s.instances.len();
        let mut own = Self { first, protos, at: None, instances: Vec::new() };
        own.fill();
        s.instances.extend_from_slice(&own.instances);
        own
    }

    /// How the plants bend in the wind; nothing else does.
    pub fn sways(&self, protos: usize) -> Vec<Sway> {
        let mut s = vec![Sway::default(); protos];
        for (k, bend) in [7.0, 9.0, 1.1].into_iter().enumerate() {
            s[self.protos as usize + k].bend = bend;
        }
        s
    }

    /// Adds to `room` how many of each plant the renderer must have space for.
    pub fn claim(&self, room: &mut Vec<u32>) {
        let first = self.protos as usize;
        room.resize(room.len().max(first + KINDS.len()), 0);
        room[first..first + KINDS.len()].copy_from_slice(&KINDS);
    }

    fn fill(&mut self) {
        self.instances.resize(ROOM, ScatterInstance { proto: self.protos, ..Default::default() });
    }

    /// Lays the patch round the eyes, but not where it is `covered`. False if it still lies well.
    pub fn lay(&mut self, eye: Vec3, walls: &Walls, covered: impl Fn(Vec2) -> bool) -> bool {
        let e = eye.xz();
        if self.at.is_some_and(|a| a.distance(e) < FOLLOW) || !walls.ready(e, FAR + 1.0) {
            return false;
        }
        self.at = Some(e);
        self.instances.clear();
        let mut from = 0.0;
        let mut stand = [0; KINDS.len()];
        for (ring, (to, step, grown)) in RINGS.into_iter().enumerate() {
            let n = (to / step).ceil() as i32;
            let mid = (e / step).floor().as_ivec2();
            for (j, i) in (-n..=n).flat_map(|j| (-n..=n).map(move |i| (mid.y + j, mid.x + i))) {
                let key = (i as u32).wrapping_mul(0x9E37_79B1) ^ (j as u32).wrapping_mul(0x85EB_CA77) ^ ring as u32;
                let mut r = Rng::new(u64::from(key) + 1);
                let p = Vec2::new(i as f32 + r.f(), j as f32 + r.f()) * step;
                let far = p.distance(e);
                if far < from || far >= to || self.instances.len() >= ROOM || covered(p) {
                    continue;
                }
                let Some((y, grows)) = walls.green(p) else { continue };
                // in some places it stands thick, in others the earth shows
                let thick = noise([p.x * 0.55, 5.0, p.y * 0.55]) + 0.5 * noise([p.x * 2.1, 1.0, p.y * 2.1]);
                let wild = noise([p.x * 0.09, 9.0, p.y * 0.09]);
                if y > eye.y + 6.0 || r.f() > grows * 1.5 * (0.45 + 0.9 * thick) {
                    continue;
                }
                let kind = r.f();
                let (proto, size) = match kind {
                    k if k < 0.955 => (0, 0.60 + 0.5 * r.f() + 1.1 * wild * wild * wild),
                    k if k < 0.975 && thick > 0.7 => (1, 0.6 + 0.5 * r.f()),
                    k if k < 0.9755 && wild > 0.55 => (2, 0.35 + 0.4 * r.f()),
                    k if k < 0.984 => (3, 0.8 + 0.5 * r.f()),
                    k if k < 0.997 => (4, 0.8 + 0.5 * r.f()),
                    k if k < 0.998 => (5, 0.7 + 0.6 * r.f()),
                    _ => (0, 0.7),
                };
                // more than there is space for would come out as pieces of something else
                if stand[proto as usize] >= KINDS[proto as usize] {
                    continue;
                }
                stand[proto as usize] += 1;
                let grown = if proto < 2 { grown } else { 1.0 };
                let up = Vec3::new(r.f() - 0.5, 2.6, r.f() - 0.5).normalize();
                let m = place(up.to_array(), r.f() * std::f32::consts::TAU, size * grown, [p.x, y + if proto > 2 { 0.012 } else { -0.004 }, p.y]);
                self.instances.push(ScatterInstance { m, proto: self.protos + proto, seed: key, a: r.f(), sat: 0.0 });
            }
            from = to;
        }
        self.fill();
        true
    }

    /// The patch follows the eyes, and the renderer hears of it.
    pub fn step(&mut self, eye: Vec3, walls: &Walls, covered: impl Fn(Vec2) -> bool, r: &Renderer, shown: &mut [ScatterInstance]) -> Res<()> {
        if !self.lay(eye, walls, covered) {
            return Ok(());
        }
        shown[self.first..self.first + self.instances.len()].copy_from_slice(&self.instances);
        r.instances(self.first, &self.instances)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shaders_share_no_names() {
        let text = material(include_str!("../skyline/material.wgsl"));
        let mut names: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("fn ")).map(|l| l.split('(').next().unwrap_or(l)).collect();
        let all = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), all);
        assert!(names.contains(&"close_up") && names.contains(&"lit_side"));
    }

    #[test]
    fn grass_stands_on_open_ground_only() {
        use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};
        // a meadow 80 m square, and a slab of road along half of it
        let sheet = |x0: f32, x1: f32, y: f32, material: u32| ScatterPrototype {
            lods: vec![ScatterLod {
                vertices: [(x0, 0.0), (x1, 0.0), (x1, 80.0), (x0, 80.0)].map(|(x, z)| ScatterVertex { pos: [x, y, z], normal: [0.0, 1.0, 0.0], uv: [1.0, 0.0], aux: 0.0 }).to_vec(),
                indices: vec![0, 2, 1, 0, 3, 2],
                min_px: 0.0,
            }],
            material,
            two_sided: true,
        };
        let protos = [sheet(0.0, 80.0, 5.0, crate::land::LAND), sheet(40.0, 80.0, 5.1, 35)];
        let put = |proto| ScatterInstance { m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], proto, ..Default::default() };
        let all = [put(0), put(1)];
        let mut walls = Walls::new(&protos, &all, &[]);
        let eye = Vec3::new(40.0, 6.7, 40.0);
        let mut yard = Yard::new(&mut Scene::default());
        assert!(!yard.lay(eye, &walls, |_| false), "nothing has been read yet");
        walls.come(eye.xz(), 40.0);
        assert!(yard.lay(eye, &walls, |p| p.y < 30.0));
        let up: Vec<_> = yard.instances.iter().filter(|i| i.m[1][1] != 0.0).collect();
        assert!(up.len() > 5000, "{}", up.len());
        assert!(up.iter().all(|i| i.m[0][3] < 40.0 && i.m[2][3] >= 30.0 && (i.m[1][3] - 5.0).abs() < 0.05));
        assert!(!yard.lay(eye + Vec3::X, &walls, |_| false), "it lies well a step further");
    }
}
