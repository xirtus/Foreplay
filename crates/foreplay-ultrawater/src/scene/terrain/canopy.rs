//! Grove helpers of the live build's `src/scene/terrain.js` (worker
//! uw5-canopy): forest contact shade on the island mesh, the leaf and bark
//! vertex packing of `uploadScenery`, the root-shade bits of the contact
//! strip and the distance bands of the close/mid/far foliage cuts.
//! Ultra Water (MIT, (c) 2026 Humpalumps / Ian Cadle).

use crate::scene::groves::{Groves, HeightAt, Plant, PlantMesh};
use crate::scene::js_math::{cos, pow, round, sin};
use std::collections::HashMap;
use std::f64::consts::PI;

/// `forestContact(positions, packed, scrub)`: darkens the island's baked
/// occlusion (packed red, `9 * vertex + 6`) under cloud-forest crowns.
pub fn forest_contact(positions: &[f32], packed: &mut [f32], scrub: &[Plant]) {
    let mut cells: HashMap<i64, Vec<&Plant>> = HashMap::new();
    for p in scrub.iter().filter(|p| p.forest) {
        let r = 2.14 * p.size;
        let mut u = ((p.x - r) / 12.0).floor();
        while u <= ((p.x + r) / 12.0).floor() {
            let mut v = ((p.z - r) / 12.0).floor();
            while v <= ((p.z + r) / 12.0).floor() {
                cells.entry(u as i64 + v as i64 * 192).or_default().push(p);
                v += 1.0;
            }
            u += 1.0;
        }
    }
    for i in (0..positions.len()).step_by(3) {
        let y = positions[i + 1] as f64;
        if y < 5.0 {
            continue;
        }
        let x = positions[i] as f64;
        let z = positions[i + 2] as f64;
        let Some(list) = cells.get(&((x / 12.0).floor() as i64 + 192 * (z / 12.0).floor() as i64)) else { continue };
        let mut light = 1.0;
        for p in list {
            let t = 1.0 - (pow(p.x - x, 2.0) + pow(p.z - z, 2.0) + 0.52 * pow(p.y - y, 2.0)) / pow(2.14 * p.size, 2.0);
            if t > 0.0 {
                light *= 1.0 - 0.53 * t * t;
            }
        }
        let k = 3 * i + 6;
        packed[k] = (packed[k] as f64 * 0.33f64.max(light)) as f32;
    }
}

/// `packLeaves(mesh, vertices, base)`: leaf vertices carry
/// `(-1 - t, side + 2 + 4 * red, green + 1024 * blue + 2^20 * seed)` with
/// the linear colour quantised to 1/1536.
pub fn pack_leaves(mesh: &PlantMesh, vertices: &mut [f32], base: usize) {
    let uv = &mesh.leaf_uv;
    for j in (0..uv.len()).step_by(4) {
        let d = 9 * (uv[j] as usize + base) + 6;
        let r = 1023f64.min(round(1536.0 * vertices[d] as f64));
        let g = 1023f64.min(round(1536.0 * vertices[d + 1] as f64));
        let b = 1023f64.min(round(1536.0 * vertices[d + 2] as f64));
        let seed = round(15.0 * uv[j + 3]);
        vertices[d] = (-1.0 - uv[j + 1]) as f32;
        vertices[d + 1] = (uv[j + 2] + 2.0 + 4.0 * r) as f32;
        vertices[d + 2] = (g + 1024.0 * b + 1048576.0 * seed) as f32;
    }
}

/// The `barkUV` branch of `uploadScenery`'s `pack(mesh)`: `(1 + u, v, -tone / .243)`.
pub fn pack_bark(mesh: &PlantMesh, vertices: &mut [f32], base: usize) {
    let coords = &mesh.bark_uv;
    for i in 0..coords.len() / 2 {
        let at = 9 * (base + i) + 6;
        vertices[at] = (1.0 + coords[2 * i] as f64) as f32;
        vertices[at + 1] = coords[2 * i + 1];
        vertices[at + 2] = (-(mesh.colors[3 * i] as f64) / 0.243) as f32;
    }
}

/// `packRootShade(mask, groves, heightAt)`: folds 3x3 sub-texel root
/// contacts (grass and shrub blades crossing the soil, leaf litter, palm
/// collars) into the f16 mantissa of the coast contact strip; the exponent
/// keeps the broad shade (`rootShade` in the live `GROVE_AO_WGSL`).
pub fn pack_root_shade(mask: &mut [f32], groves: &Groves, height_at: HeightAt) {
    let mut coverage = vec![0u16; mask.len()];
    let mut mark = |x: f64, z: f64, radius: f64| {
        if x < -50.5 || x > 50.5 || z < 112.25 || z > 130.75 {
            return;
        }
        let dz = 19.0 / 378.0;
        let dx = 25.4 / 762.0;
        for layer in 0..4usize {
            let u = 3.0 + (x + 50.8 - 25.4 * layer as f64) / dx - 0.5;
            let v = 3.0 + (z - 112.0) / dz - 0.5;
            if u < -2.0 || u > 769.0 {
                continue;
            }
            let mut y = 0f64.max(v.floor() - 1.0);
            while y <= 383f64.min(v.ceil() + 1.0) {
                let mut i = 0f64.max(u.floor() - 1.0);
                while i <= 767f64.min(u.ceil() + 1.0) {
                    if pow((i - u) * dx, 2.0) + pow((y - v) * dz, 2.0) <= radius * radius {
                        let index = ((y / 3.0).floor() as usize * 256 + (i / 3.0).floor() as usize) * 4 + layer;
                        coverage[index] |= 1 << ((i as u32 % 3) + 3 * (y as u32 % 3));
                    }
                    i += 1.0;
                }
                y += 1.0;
            }
        }
    };
    let stamp = |mark: &mut dyn FnMut(f64, f64, f64), p: &Plant, mesh: &PlantMesh, grass: bool| {
        if p.z < 110.0 || p.z > 133.0 || p.x.abs() > 53.0 || p.y > 8.0 {
            return;
        }
        let v = &mesh.positions;
        let uv = &mesh.leaf_uv;
        let c = cos(p.yaw) * p.size;
        let s = sin(p.yaw) * p.size;
        // `undefined` compares false either way, like NaN.
        let (mut x, mut z, mut d) = (f64::NAN, f64::NAN, f64::NAN);
        let (mut root_x, mut root_z, mut root_d) = (f64::NAN, f64::NAN, f64::NAN);
        for j in (0..uv.len()).step_by(4) {
            let at = uv[j] as usize * 3;
            let t = uv[j + 1];
            if !grass && t == 1.0 {
                x = root_x;
                z = root_z;
                d = root_d;
                continue;
            }
            if if grass { uv[j + 2] >= 0.0 || t > 0.6 } else { uv[j + 2] != 0.0 || t > 0.39 } {
                continue;
            }
            if t > 0.0 && d >= 0.0 {
                continue;
            }
            let (vx, vy, vz) = (v[at] as f64, v[at + 1] as f64, v[at + 2] as f64);
            let u = p.x + c * vx + s * vz;
            let w = p.z - s * vx + c * vz;
            let h = p.y + vy * p.height - height_at(u, w);
            if t > 0.0 && d < 0.0 && h >= 0.0 {
                let f = d / (d - h);
                mark(x + f * (u - x), z + f * (w - z), if grass { 0.033 } else { 0.055 });
            }
            x = u;
            z = w;
            d = h;
            if t == 0.0 {
                root_x = x;
                root_z = z;
                root_d = d;
            }
        }
    };
    let marram = groves.marram.close_leaves.as_deref().expect("live marram");
    for p in &groves.grass {
        stamp(&mut mark, p, marram, true);
    }
    if let Some(fallen) = &groves.fallen {
        for j in (0..fallen.len()).step_by(3) {
            mark(fallen[j], fallen[j + 1], fallen[j + 2]);
        }
    }
    for palm in &groves.palms {
        if palm.z < 111.0 || palm.z > 132.0 || palm.x.abs() > 52.0 {
            continue;
        }
        let x = palm.x + 0.16 * palm.size * cos(palm.yaw);
        let z = palm.z - 0.16 * palm.size * sin(palm.yaw);
        for j in 0..36 {
            let a = j as f64 * PI / 18.0 - palm.yaw;
            let r = (0.41 + 0.057 * sin(5.0 * a)) * palm.size;
            mark(x + r * cos(a), z + r * sin(a), 0.061 * palm.size);
        }
    }
    let thicket = groves.thicket.close_leaves.as_deref().expect("live thicket");
    let bracken = groves.bracken.close_leaves.as_deref().expect("live sea grape");
    for p in &groves.scrub {
        stamp(&mut mark, p, if p.bracken == Some(true) { bracken } else { thicket }, false);
    }
    for i in 0..mask.len() {
        mask[i] = ((1.0 + coverage[i] as f64 / 1024.0) * pow(2.0, round(32.0 * mask[i] as f64) - 12.0)) as f32;
    }
}

/// What `groveBands` reads of a clump (`patch`).
#[derive(Clone, Copy, Debug)]
pub struct BandPatch {
    pub center: [f64; 3],
    pub radius: f64,
    /// `template.leafRange` (the cloud forest: 22 m close cut).
    pub leaf_range: bool,
    pub close_leaves: bool,
    pub proxy: bool,
    /// `template === proxy` (the leaf litter).
    pub single: bool,
}

/// `groveBands(eye, patch)`: bit 1 close leaves, 2 template, 4 proxy,
/// 8 fade the template out to nothing (proxy-less grass).
pub fn grove_bands(eye: Option<[f64; 3]>, patch: &BandPatch) -> u32 {
    let Some(eye) = eye else { return 2 };
    if patch.single {
        return 2;
    }
    let x = eye[0] - patch.center[0];
    let y = eye[1] - patch.center[1];
    let z = eye[2] - patch.center[2];
    let d = (x * x + y * y + z * z).sqrt();
    let near = d - patch.radius;
    let far = d + patch.radius;
    let a = if patch.leaf_range { 22.0 } else { 14.0 };
    let close = patch.close_leaves;
    let high = close && near < a + 13.0;
    let mid = (!close || far > a) && near < (if patch.proxy { 150.0 } else { 91.0 });
    let low = patch.proxy && far > 104.0;
    (high as u32) | ((mid as u32) << 1) | ((low as u32) << 2) | (if !patch.proxy && far > 67.0 && mid { 8 } else { 0 })
}

/// `rootBounds(group, instances)`: centroid and radius of a clump's roots.
pub fn root_bounds(instances: &[Plant]) -> ([f64; 3], f64) {
    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
    for p in instances {
        x += p.x;
        y += p.y;
        z += p.z;
    }
    let n = instances.len() as f64;
    x /= n;
    y /= n;
    z /= n;
    let mut r: f64 = 0.0;
    for p in instances {
        r = r.max(pow(p.x - x, 2.0) + pow(p.y - y, 2.0) + pow(p.z - z, 2.0));
    }
    ([x, y, z], r.sqrt() + 0.01)
}
