// SPDX-License-Identifier: MPL-2.0
//! The forest's rocks: a few shapes quarried by RockForge, drawn at any distance by Tessera's
//! scatter renderer in Flora's light.

use foreplay_quarry::{Lithology, Lod, StoneSpec, Vertex, quarry};
use foreplay_tessera_scatter::undergrowth::Rng;
use foreplay_tessera_scatter::{
    ScatterCamera, ScatterError, ScatterInstance, ScatterLight, ScatterLod, ScatterPrototype,
    ScatterRenderer, ScatterVertex,
};

use crate::floor::SharedLight;
use crate::rocks::{ARCHS, Rock};

/// Share of a shape's height that is below ground.
const BURIED: f32 = 0.28;
/// Full height of the shapes along with that share, for a length of 1.
const TALL: [f32; ARCHS] = [0.72, 0.95, 0.52, 0.80, 0.60, 0.78, 0.50, 0.88];
const DEEP: [f32; ARCHS] = [0.80, 0.74, 0.76, 0.92, 0.70, 0.84, 0.90, 0.78];

fn spec(k: usize) -> StoneSpec {
    // one hillside, one kind of bedrock, with bands of gneiss through it
    let rock = if k % 3 == 2 { Lithology::Gneiss } else { Lithology::Granite };
    StoneSpec {
        buried: BURIED,
        wear: 0.30 + 0.05 * (k % 4) as f32,
        cells: 120,
        ..StoneSpec::new(rock, [1.0, TALL[k], DEEP[k]].into(), 11 + k as u64)
    }
}

/// A place on the surface of a shape where moss can root.
#[derive(Clone, Copy, Debug)]
pub struct Perch {
    pub at: [f32; 3],
    pub normal: [f32; 3],
}

/// The quarried shapes, one metre long, their origin on the ground.
#[derive(Clone, Debug, Default)]
pub struct Shapes {
    protos: Vec<ScatterPrototype>,
    /// Points spread evenly over the part of each shape that shows, in no order.
    pub perches: Vec<Vec<Perch>>,
}

/// How many points [`Shapes::perches`] has for each shape.
const PERCHES: usize = 9000;

fn perches(lods: &[Lod], seed: u64) -> Vec<Perch> {
    let lod = &lods[1.min(lods.len() - 1)];
    let corner = |i: u32| bevy_math::Vec3::from(lod.vertices[i as usize].pos);
    let mut sum = 0.0;
    let upto: Vec<f32> = lod
        .indices
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(corner);
            sum += (b - a).cross(c - a).length() * if (a.y + b.y + c.y) > 0.0 { 1.0 } else { 0.0 };
            sum
        })
        .collect();
    let mut r = Rng::new(seed);
    (0..PERCHES)
        .map(|_| {
            let want = r.f() * sum;
            let t = upto.partition_point(|&s| s <= want).min(upto.len() - 1) * 3;
            let [a, b, c] = [0, 1, 2].map(|k| corner(lod.indices[t + k]));
            let (mut u, mut v) = (r.f(), r.f());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            Perch {
                at: (a + (b - a) * u + (c - a) * v).to_array(),
                normal: (b - a).cross(c - a).normalize_or(bevy_math::Vec3::Y).to_array(),
            }
        })
        .collect()
}

impl Shapes {
    /// The quarried rocks, one prototype each, finest level first; any renderer can place them.
    #[must_use]
    pub fn protos(&self) -> &[ScatterPrototype] {
        &self.protos
    }

    /// Quarries every shape, side by side. That takes many seconds the first time; after that the
    /// shapes come from the computer's folder for temporary files.
    #[must_use]
    pub fn quarry() -> Self {
        let store = std::env::temp_dir().join("foreplay-flora");
        let stamp = stamp();
        let done: Vec<(ScatterPrototype, Vec<Perch>)> = std::thread::scope(|s| {
            let jobs: Vec<_> = (0..ARCHS)
                .map(|k| {
                    let file = store.join(format!("rock-{stamp:016x}-{k}.bin"));
                    s.spawn(move || {
                        let kept = std::fs::read(&file).ok().and_then(|b| unpack(&b));
                        let levels = kept.unwrap_or_else(|| {
                            let rock = quarry(&spec(k)).expect("the forest's rock specs are in range");
                            keep(&file, &pack(&rock.lods));
                            rock.lods
                        });
                        // a level is left when the next one would show its triangles
                        let sizes = levels.iter().skip(1).map(|l| 2.6 * (l.indices.len() as f32 / 3.0).sqrt()).chain([3.0]);
                        let lods = levels
                            .iter()
                            .zip(sizes)
                            .map(|(l, min_px)| ScatterLod {
                                vertices: l.vertices.iter().map(|v| ScatterVertex { pos: v.pos, normal: v.normal, uv: v.uv, aux: v.aux }).collect(),
                                indices: l.indices.clone(),
                                min_px,
                            })
                            .collect();
                        let material = if k % 3 == 2 { MATERIAL + 5 } else { MATERIAL };
                        (ScatterPrototype { lods, material, two_sided: false }, perches(&levels, k as u64 + 1))
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().expect("a rock")).collect()
        });
        let (protos, perches) = done.into_iter().unzip();
        Self { protos, perches }
    }
}

/// Changes whenever RockForge would make these rocks differently: a hash of all the specs and of
/// one very coarse rock made on the spot.
fn stamp() -> u64 {
    let small = StoneSpec { cells: 24, ..spec(0) };
    let mut bytes = pack(&quarry(&small).expect("a small rock").lods);
    for k in 0..ARCHS {
        bytes.extend(format!("{:?}", spec(k)).bytes());
    }
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Writes a file whole or not at all. Without one the next start is only slower.
fn keep(file: &std::path::Path, bytes: &[u8]) {
    let part = file.with_extension(format!("{}.part", std::process::id()));
    let made = file.parent().is_some_and(|d| std::fs::create_dir_all(d).is_ok());
    if made && std::fs::write(&part, bytes).is_ok() {
        let _ = std::fs::rename(&part, file);
    }
}

/// Levels of a rock as little-endian words: how many, then for each its vertices and indices.
fn pack(lods: &[Lod]) -> Vec<u8> {
    let mut words = vec![lods.len() as u32];
    for l in lods {
        words.extend([l.vertices.len() as u32, l.indices.len() as u32]);
        for v in &l.vertices {
            words.extend(v.pos.iter().chain(&v.normal).chain(&v.uv).chain([&v.aux]).map(|f| f.to_bits()));
        }
        words.extend(&l.indices);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The reverse of [`pack`]; nothing when the bytes are not a whole rock.
fn unpack(bytes: &[u8]) -> Option<Vec<Lod>> {
    let mut words = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    let count = words.next().filter(|n| (1..=16).contains(n))?;
    let mut lods = Vec::new();
    for _ in 0..count {
        let (nv, ni) = (words.next()? as usize, words.next()? as usize);
        if nv * 36 + ni * 4 > bytes.len() || ni == 0 {
            return None;
        }
        let mut vertices = Vec::with_capacity(nv);
        for _ in 0..nv {
            let mut f = [0.0; 9];
            for v in &mut f {
                *v = f32::from_bits(words.next()?);
            }
            vertices.push(Vertex { pos: [f[0], f[1], f[2]], normal: [f[3], f[4], f[5]], uv: [f[6], f[7]], aux: f[8] });
        }
        let indices: Vec<u32> = words.by_ref().take(ni).collect();
        if indices.len() != ni || indices.iter().any(|&i| i as usize >= nv) {
            return None;
        }
        lods.push(Lod { vertices, indices });
    }
    words.next().is_none().then_some(lods)
}

/// Materials from here on are rock: this plus the lithology's number (floor.wgsl).
const MATERIAL: u32 = 100;

/// Object-to-world rows of a rock whose foot is `lift` above where the coarse ground has it.
#[must_use]
pub fn stand(r: &Rock, lift: f32) -> [[f32; 4]; 3] {
    let (c, s) = (r.yaw.cos(), r.yaw.sin());
    let wide = 2.0 * r.radius;
    let tall = r.height / (TALL[usize::from(r.arch)] * (1.0 - BURIED));
    [
        [wide * c, 0.0, wide * s, r.pos.x],
        [0.0, tall, 0.0, r.pos.y + lift],
        [-wide * s, 0.0, wide * c, r.pos.z],
    ]
}

/// Every rock of the world on the graphics card.
pub struct Stones {
    scatter: ScatterRenderer,
    rocks: Vec<Rock>,
    /// Rocks that stand higher than on the coarse ground now.
    raised: Vec<usize>,
}

impl std::fmt::Debug for Stones {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stones").field("rocks", &self.rocks.len()).finish_non_exhaustive()
    }
}

fn instance(i: usize, r: &Rock, lift: f32) -> ScatterInstance {
    ScatterInstance {
        m: stand(r, lift),
        proto: u32::from(r.arch),
        seed: (i as u32).wrapping_mul(2_654_435_761),
        a: 0.0,
        sat: 0.0,
    }
}

impl Stones {
    pub fn new(
        device: &wgpu::Device,
        shapes: &Shapes,
        rocks: &[Rock],
        light: &SharedLight,
    ) -> Result<Self, ScatterError> {
        // both sun maps see the rocks
        let mut scatter = light.renderer(device, &shapes.protos, 2)?;
        let list: Vec<ScatterInstance> = rocks.iter().enumerate().map(|(i, r)| instance(i, r, 0.0)).collect();
        scatter.set_instances(device, &list)?;
        Ok(Self { scatter, rocks: rocks.to_vec(), raised: Vec::new() })
    }

    /// Stands the rocks near the eye on the ground that is drawn there: `lift(x, z, radius)`
    /// says how much higher that is, and nothing where it is not.
    pub fn raise(&mut self, queue: &wgpu::Queue, eye: [f32; 3], lift: impl Fn(f32, f32, f32) -> f32) {
        let near: Vec<usize> = (0..self.rocks.len())
            .filter(|&i| (self.rocks[i].pos.x - eye[0]).hypot(self.rocks[i].pos.z - eye[2]) < 60.0)
            .collect();
        for &i in self.raised.iter().filter(|i| near.binary_search(i).is_err()).chain(&near) {
            let r = &self.rocks[i];
            let up = lift(r.pos.x, r.pos.z, r.radius * 0.7);
            let moved = self.scatter.move_instances(queue, i as u32, &[instance(i, r, up)]);
            moved.expect("the rock is one of those set");
        }
        self.raised = near;
    }

    /// Picks what the camera and the two sun maps see.
    pub fn encode_cull(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, camera: &ScatterCamera, suns: [[[f32; 4]; 4]; 2]) {
        self.scatter.encode_cull(queue, enc, camera, &ScatterLight::default());
        for (view, view_proj) in (1..).zip(suns) {
            let shade = ScatterCamera { view_proj, ..*camera };
            self.scatter.encode_cull_view(queue, enc, view, &shade, view as f32);
        }
    }

    /// Draws into the main pass. Every bind group must be set again after it.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, light: &SharedLight) {
        light.bind(pass);
        self.scatter.draw(pass);
    }

    /// Draws into sun map `cascade`. Every bind group must be set again after it.
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, cascade: u32) {
        self.scatter.draw_depth(pass, cascade + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kept_rock_comes_back_whole_or_not_at_all() {
        let rock = quarry(&StoneSpec { cells: 24, ..spec(0) }).expect("in range");
        let bytes = pack(&rock.lods);
        assert_eq!(unpack(&bytes), Some(rock.lods));
        assert_eq!(unpack(&bytes[..bytes.len() - 4]), None);
        let mut bad = bytes.clone();
        let end = bad.len();
        bad[end - 4..].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(unpack(&bad), None, "an index past the last vertex");
        assert_eq!(unpack(&[]), None);
    }

    #[test]
    fn a_rock_stands_as_wide_and_tall_as_the_world_says() {
        let r = Rock { pos: [3.0, 5.0, -2.0].into(), yaw: 0.7, radius: 2.0, height: 1.2, arch: 1 };
        let m = stand(&r, 0.25);
        let lods = quarry(&StoneSpec { cells: 32, ..spec(1) }).expect("in range").lods;
        let top = lods[0].vertices.iter().map(|v| m[1][1] * v.pos[1] + m[1][3]).fold(f32::MIN, f32::max);
        assert!((top - (5.25 + 1.2)).abs() < 0.2, "top at {top}");
        assert!(perches(&lods, 3).iter().all(|p| p.at[1] > -0.1));
    }
}
