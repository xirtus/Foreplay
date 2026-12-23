// SPDX-License-Identifier: MPL-2.0
//! Paintings for the high vaults: every web gets one that was composed for its own outline.

use foreplay_polyamour::building_model::BuildingModel;
use foreplay_polyamour::gothic::{RIB_TINT, WEB_TINT, WebPlan};
use foreplay_polyamour::gothic_landmarks::{CathedralSpec, high_vaults};
use matsynth::mural::{Page, Style, Web, grow};

use crate::render::Pages;

/// Metres to the texel.
const STEP: f32 = 0.010;
/// Bays of one shape take turns with this many sets of paintings.
const SETS: usize = 2;

/// Linear to sRGB, 8 bits.
fn byte(c: f32) -> u8 {
    (matsynth::material::to_srgb(c) * 255.0 + 0.5) as u8
}

/// Halves a layer until one side is 1. Colours are averaged as light, the gold in alpha as it is.
pub fn halvings(size: [u32; 2], full: Vec<u8>) -> Vec<Vec<u8>> {
    let lin: Vec<f32> = (0..256).map(|i| matsynth::material::from_srgb(i as f32 / 255.0)).collect();
    let mut out = vec![full];
    let mut level = 0;
    while (size[0] >> level).max(size[1] >> level) > 1 {
        let [w, h] = size.map(|n| (n >> level).max(1) as usize);
        let [a, b] = size.map(|n| (n >> (level + 1)).max(1) as usize);
        let up = &out[level];
        let mut next = vec![0u8; a * b * 4];
        for (n, o) in next.chunks_exact_mut(4).enumerate() {
            let (x, y) = (n % a * 2, n / a * 2);
            let four = [(x, y), ((x + 1).min(w - 1), y), (x, (y + 1).min(h - 1)), ((x + 1).min(w - 1), (y + 1).min(h - 1))].map(|(x, y)| (y * w + x) * 4);
            for k in 0..3 {
                o[k] = byte(four.iter().map(|i| lin[up[i + k] as usize]).sum::<f32>() * 0.25);
            }
            o[3] = (four.iter().map(|i| u32::from(up[i + 3])).sum::<u32>() / 4) as u8;
        }
        out.push(next);
        level += 1;
    }
    out
}

fn same(a: &WebPlan, b: &WebPlan) -> bool {
    a.number == b.number && a.outline.len() == b.outline.len() && a.outline.iter().zip(&b.outline).all(|(p, q)| p.distance(*q) < 0.01)
}

/// Paints the high vaults: tells their pieces which layer they show, and gives the layers. The size
/// of a layer in metres comes with them. Vaults lower down stay bare stone.
pub fn paint(m: &mut BuildingModel, spec: &CathedralSpec, style: Style) -> (Pages, [f32; 2]) {
    let vaults = high_vaults(spec);
    let foot = vaults.iter().flat_map(|v| &v.supports).map(|p| p.y).fold(f64::MAX, f64::min) - 0.5;
    // which plan each web of each vault shares, and with which set
    let mut plans: Vec<(WebPlan, usize)> = Vec::new();
    let layers: Vec<Vec<usize>> = vaults.iter().enumerate().map(|(n, v)| {
        v.webs().into_iter().map(|w| {
            let set = n % SETS;
            plans.iter().position(|(p, s)| *s == set && same(p, &w)).unwrap_or_else(|| { plans.push((w, set)); plans.len() - 1 })
        }).collect()
    }).collect();
    // the pieces come vault by vault and web by web; a boss closes each vault
    let mut vault = 0;
    for p in &mut m.pieces {
        if p.tint < RIB_TINT {
            continue;
        }
        if f64::from(p.m[1][3]) < foot {
            p.tint = 0.0;
        } else if p.tint >= WEB_TINT {
            let web = (p.tint - WEB_TINT) as usize;
            p.tint = layers.get(vault).and_then(|l| l.get(web)).map_or(0.0, |l| WEB_TINT + *l as f32);
        } else if p.tint > RIB_TINT {
            vault += 1;
        }
    }
    assert_eq!(vault, vaults.len(), "every high vault has its boss");
    let pages: Vec<Page> = plans.iter().enumerate().map(|(n, (w, set))| {
        let f = |p: &bevy_math::DVec2| [p.x as f32, p.y as f32];
        // the panels round one boss belong together
        grow(&Web { edge: w.outline.iter().map(f).collect(), root: f(&w.springing), heart: f(&w.boss), seed: n as u32 + 1, note: *set as u32 }, style).paint(STEP)
    }).collect();
    let size = [0, 1].map(|k| (pages.iter().map(|p| p.size[k]).max().unwrap_or(1) as u32).div_ceil(4) * 4);
    let layers = pages.iter().map(|p| {
        // plaster where a course reaches past the painting
        let mut full = [byte(0.42), byte(0.36), byte(0.27), 0].repeat((size[0] * size[1]) as usize);
        for (n, d) in p.dots.iter().enumerate().filter(|(_, d)| d.cover > 0.0) {
            let i = ((n / p.size[0]) * size[0] as usize + n % p.size[0]) * 4;
            full[i..i + 4].copy_from_slice(&[byte(d.albedo[0]), byte(d.albedo[1]), byte(d.albedo[2]), (d.metal * 255.0) as u8]);
        }
        halvings(size, full)
    }).collect::<Vec<_>>();
    println!("{} vaults, {} paintings of {}x{} texels", vaults.len(), layers.len(), size[0], size[1]);
    (Pages { size, endless: false, layers }, size.map(|n| n as f32 * STEP))
}
