// SPDX-License-Identifier: MPL-2.0
//! Knotted carpets on the rugs of the set: every cloth piece with a tint of 100 or more (see
//! `handmade_kit::carpet_tint`) is woven by Matsynth's `carpet::weave` at its own size and baked
//! to one page of a texture array. Rugs of the same design, dyeing and size share a page.
//!
//! The designs are Persian and Turkish, not Berber.

use std::collections::HashMap;
use std::sync::Mutex;

use foreplay_polyamour::building_model::BuildingModel;
use matsynth::carpet::{Design, FRINGE, weave};
use matsynth::material::to_srgb;

use crate::house::Scene;
use crate::render::Pages;

/// Texels along each side of a page.
const SIDE: usize = 1024;

/// One carpet page: its design, dyeing and size in metres (across, along the warp).
#[derive(Clone, Copy)]
struct Rug {
    design: Design,
    colourway: u32,
    size: [f32; 2],
}

static RUGS: Mutex<Vec<Rug>> = Mutex::new(Vec::new());

/// Gives every carpet of `m` (whose pieces were just added to `s`, from instance `base` on) its
/// page number, `100 + page`, and keeps the list for [`pages`].
pub fn mark(s: &mut Scene, m: &BuildingModel, base: usize) {
    let mut rugs = Vec::new();
    let mut seen: HashMap<(u32, i32, i32), usize> = HashMap::new();
    for (i, p) in m.pieces.iter().enumerate() {
        if p.tint < 99.5 {
            continue;
        }
        let code = (p.tint - 100.0).round() as u32;
        let (design, colourway) = (Design::ALL[(code % 4) as usize], code / 4);
        // slab() lays its uv in metres from the corner: across, then along the warp
        let mesh = &m.shapes[p.shape as usize].lods[0].mesh;
        let size = mesh.vertices.iter().fold([0.0f32; 2], |a, v| [a[0].max(v.uv[0]), a[1].max(v.uv[1])]);
        let key = (code, (size[0] * 50.0).round() as i32, (size[1] * 50.0).round() as i32);
        let page = *seen.entry(key).or_insert_with(|| {
            rugs.push(Rug { design, colourway, size });
            rugs.len() - 1
        });
        s.instances[base + i].a = 100.0 + page as f32;
    }
    *RUGS.lock().unwrap() = rugs;
}

/// The WGSL that tells `carpet.wgsl` the size of each page, and the pages themselves; one blank
/// page when the scene has no carpets.
pub fn pages() -> (String, Pages) {
    let rugs = RUGS.lock().unwrap().clone();
    if rugs.is_empty() {
        let blank = vec![vec![0u8; 4 * 4 * 4], vec![0u8; 2 * 2 * 4], vec![0u8; 4]];
        return ("var<private> RUG_SIZE: array<vec2f, 1> = array<vec2f, 1>(vec2f(1.0, 1.0));\n".into(), Pages { size: [4, 4], endless: false, layers: vec![blank] });
    }
    let sizes: Vec<String> = rugs.iter().map(|r| format!("vec2f({:?}, {:?})", r.size[0], r.size[1])).collect();
    let wgsl = format!("var<private> RUG_SIZE: array<vec2f, {n}> = array<vec2f, {n}>({});\n", sizes.join(", "), n = rugs.len());
    let layers = rugs.iter().map(bake).collect();
    (wgsl, Pages { size: [SIDE as u32; 2], endless: false, layers })
}

/// Weaves one carpet so that it fills its rug, the fringe on the rug's two ends, and returns the
/// page with its halvings: colour in sRGB, how much wool covers in alpha.
fn bake(r: &Rug) -> Vec<Vec<u8>> {
    let carpet = weave(r.design, [r.size[0], (r.size[1] - 2.0 * FRINGE).max(0.3)], 17 + r.colourway * 7919);
    let [w, l] = r.size;
    let px = w.max(l) / SIDE as f32;
    let mut full = vec![[0.0f32; 4]; SIDE * SIDE];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let rows = SIDE.div_ceil(threads);
    std::thread::scope(|sc| {
        for (k, chunk) in full.chunks_mut(rows * SIDE).enumerate() {
            let carpet = &carpet;
            sc.spawn(move || {
                for (n, o) in chunk.iter_mut().enumerate() {
                    let (i, j) = (n % SIDE, k * rows + n / SIDE);
                    let p = [((i as f32 + 0.5) / SIDE as f32 - 0.5) * w, ((j as f32 + 0.5) / SIDE as f32 - 0.5) * l];
                    let d = carpet.look(p, px);
                    *o = [d.albedo[0], d.albedo[1], d.albedo[2], d.cover];
                }
            });
        }
    });
    let mut levels = Vec::new();
    let mut side = SIDE;
    let mut cur = full;
    loop {
        levels.push(cur.iter().flat_map(|c| [to_srgb(c[0]), to_srgb(c[1]), to_srgb(c[2]), c[3]].map(|x| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect());
        if side == 1 {
            break;
        }
        let half = side / 2;
        let mut next = vec![[0.0f32; 4]; half * half];
        for j in 0..half {
            for i in 0..half {
                let mut a = [0.0; 4];
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let c = cur[(2 * j + dj) * side + 2 * i + di];
                    for q in 0..4 {
                        a[q] += c[q] * 0.25;
                    }
                }
                next[j * half + i] = a;
            }
        }
        cur = next;
        side = half;
    }
    levels
}
